# SPDX-License-Identifier: Apache-2.0
"""Device comparison only. Two-head Index Q candidate. Preserve the pinned MXFP4 conversion, packing, scale and BF16 round trip."""

import torch
from vllm.models.deepseek_v4.common.ops.fused_indexer_q import _fp32x2_to_fp4x2
from vllm.triton_utils import tl, triton


@triton.jit
def _index_vec26(
    P, Q, C, W, D, S, Y, qs0, qs1, cs, ws, a, b, H: tl.constexpr, ROPE: tl.constexpr
):
    tok = tl.program_id(0)
    g = tl.program_id(1)
    head = g * H + tl.arange(0, H)
    rows = tl.arange(0, H * 4)
    # A row is one 32-value scale group. It must never be reduced across heads.
    h = g * H + rows // 4
    pair = (rows[:, None] % 4) * 16 + tl.arange(0, 16)[None, :]
    rot = pair - (64 - ROPE // 2)
    cache_idx = tl.maximum(rot, 0)
    pos = tl.load(P + tok)
    c = tl.load(C + pos * cs + cache_idx).to(tl.float32)
    s = tl.load(C + pos * cs + cache_idx + ROPE // 2).to(tl.float32)
    q = Q + tok * qs0 + h[:, None] * qs1 + pair * 2
    lo = tl.load(q).to(tl.float32)
    hi = tl.load(q + 1).to(tl.float32)
    x = tl.where(rot >= 0, (lo * c - hi * s).to(tl.bfloat16).to(tl.float32), lo)
    y = tl.where(rot >= 0, (hi * c + lo * s).to(tl.bfloat16).to(tl.float32), hi)
    m = tl.maximum(tl.max(tl.abs(x), axis=1), tl.max(tl.abs(y), axis=1))
    m = tl.maximum(m, 6.0 * (2**-126))
    e = tl.minimum(
        127.0, tl.maximum(-127.0, tl.math.ceil(tl.math.log2(m * (1.0 / 6.0))))
    )
    inv = 1.0 / tl.math.exp2(e)
    packed = _fp32x2_to_fp4x2(x * inv[:, None], y * inv[:, None])
    tl.store(D + (tok * 32 + h[:, None]) * 64 + pair, packed)
    tl.store(S + (tok * 32 + g * H) * 4 + rows, (e + 127.0).to(tl.uint8))
    w = tl.load(W + tok * ws + head).to(tl.float32)
    tl.store(Y + tok * 32 + head, (w * a) * b)


def eligible(p, q, c, w, dtype):
    return (
        q.ndim == 3
        and q.shape[0] > 0
        and tuple(q.shape[1:]) == (32, 128)
        and q.dtype == torch.bfloat16
        and q.stride(-1) == 1
        and p.ndim == 1
        and p.shape[0] == q.shape[0]
        and p.is_contiguous()
        and p.dtype in (torch.int32, torch.int64)
        and c.ndim == 2
        and c.shape[1] in (32, 64, 96, 128)
        and c.stride(-1) == 1
        and c.dtype in (torch.bfloat16, torch.float32)
        and w.shape == q.shape[:2]
        and w.dtype == torch.bfloat16
        and w.stride(-1) == 1
        and dtype in (torch.bfloat16, torch.float32)
        and q.is_cuda
        and p.device == q.device == c.device == w.device
    )


def vector(p, q, c, w, a, b, dtype, heads, warps):
    assert eligible(p, q, c, w, dtype) and heads in (1, 2, 4, 8) and warps in (1, 2, 4)
    t = q.shape[0]
    packed = torch.empty((t, 32, 64), dtype=torch.uint8, device=q.device)
    sf = torch.empty((t, 32, 4), dtype=torch.uint8, device=q.device)
    y = torch.empty((t, 32), dtype=dtype, device=q.device)
    _index_vec26[(t, 32 // heads)](
        p,
        q,
        c,
        w,
        packed,
        sf,
        y,
        q.stride(0),
        q.stride(1),
        c.stride(0),
        w.stride(0),
        a,
        b,
        H=heads,
        ROPE=c.shape[1],
        num_warps=warps,
        enable_fp_fusion=True,
    )
    return (packed, sf.view(torch.int32).squeeze(-1)), y
