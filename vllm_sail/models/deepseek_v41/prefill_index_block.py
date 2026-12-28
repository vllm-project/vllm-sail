# SPDX-License-Identifier: Apache-2.0
"""Isolated 1017 Prefill experiment. Group 64 Index Q rows while preserving vLLM's MXFP4 conversion."""

from vllm.models.deepseek_v4.common.ops.fused_indexer_q import _fp32x2_to_fp4x2
from vllm.triton_utils import tl, triton

FULL = (4224, 8448, 16896, 33792, 67584)
TAIL = (128, 256, 512, 1024, 2048)


@triton.jit
def _q64(pos, q, cache, weights, softmax_scale, head_scale, payload, scales, folded):
    # Logical blocks 0..127 address NoPE. 128..255 address the rotary half.
    pid = tl.program_id(0)
    slot = tl.arange(0, 256)
    rows = (slot % 128) // 2
    tok = pid * 2 + rows // 32
    block = slot // 128 * 2 + slot % 2
    group = pid * 256 + rows * 4 + block
    offsets = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    values = tl.load(q + offsets)
    even, odd = tl.split(tl.reshape(values, (256, 16, 2)))
    lo = even.to(tl.float32)
    hi = odd.to(tl.float32)
    # The native table stores [cos[32],sin[32]], not interleaved complex numbers.
    position = tl.load(pos + tok)
    first = position * 64 + (slot % 2) * 16
    freq = first[:, None] + tl.arange(0, 16)[None, :]
    rotary = (slot >= 128)[:, None]
    cosine = tl.load(cache + freq, mask=rotary, other=0.0).to(tl.float32)
    sine = tl.load(cache + freq + 32, mask=rotary, other=0.0).to(tl.float32)
    x = lo * cosine - hi * sine
    y = tl.fma(lo, sine, hi * cosine)
    low = tl.where(rotary, x.to(tl.bfloat16).to(tl.float32), lo)
    high = tl.where(rotary, y.to(tl.bfloat16).to(tl.float32), hi)
    # Preserve the original log2 and one E2M1 pack. Do not change exponent or signed-zero semantics.
    largest = tl.max(tl.maximum(tl.abs(low), tl.abs(high)), axis=1)
    largest = tl.maximum(largest, 6.0 * (2**-126))
    exponent = tl.math.ceil(tl.math.log2(largest * (1.0 / 6.0)))
    exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
    inv = 1.0 / tl.math.exp2(exponent)
    packed = _fp32x2_to_fp4x2(low * inv[:, None], high * inv[:, None])
    tl.store(payload + group[:, None] * 16 + tl.arange(0, 16)[None, :], packed)
    tl.store(scales + group, (exponent + 127.0).to(tl.uint8))
    unique = pid * 64 + tl.arange(0, 64)
    head_weight = tl.load(weights + unique).to(tl.float32)
    head_weight *= softmax_scale
    head_weight *= head_scale
    tl.store(folded + unique, head_weight)


def eligible(t, positions, q, cache, weights, dtype, window):
    if window not in ("full", "replay") or q.ndim != 3:
        return False
    n, h, d = q.shape
    return (
        n in (FULL if window == "full" else TAIL)
        and (h, d) == (32, 128)
        and n * 32 >= 8192
        and n % 2 == 0
        and positions.shape == (n,)
        and positions.dtype in (t.int32, t.int64)
        and cache.ndim == 2
        and cache.shape[1] == 64
        and 0 < cache.shape[0] < 2**25
        and cache.dtype == t.float32
        and weights.shape == (n, 32)
        and q.dtype == weights.dtype == dtype == t.bfloat16
        and all(
            a.is_contiguous() and a.device == q.device and a.is_cuda
            for a in (positions, q, cache, weights)
        )
        and all(a.data_ptr() % 16 == 0 for a in (q, cache, weights))
    )


def run(t, positions, q, cache, weights, softmax_scale, head_scale, dtype, window):
    assert __debug__ and eligible(t, positions, q, cache, weights, dtype, window)
    n = q.shape[0]
    payload = t.empty((n, 32, 64), dtype=t.uint8, device=q.device)
    scales = t.empty((n, 32, 4), dtype=t.uint8, device=q.device)
    folded = t.empty_like(weights, dtype=dtype)
    assert all(
        a.is_contiguous() and a.data_ptr() % 16 == 0 for a in (payload, scales, folded)
    )
    _q64[(n // 2,)](
        positions,
        q,
        cache,
        weights,
        softmax_scale,
        head_scale,
        payload,
        scales,
        folded,
        enable_fp_fusion=True,
        num_warps=8,
    )
    return (payload, scales.view(t.int32).squeeze(-1)), folded
