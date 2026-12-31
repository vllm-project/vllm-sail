# SPDX-License-Identifier: Apache-2.0
"""Q/KV RMSNorm with a per-row E4M3 output for a packed Q/KV projection."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _qkv_rows(
    Q,
    KV,
    QW,
    KW,
    QOUT,
    KOUT,
    Q8,
    SCALE,
    QS,
    KS,
    EPS,
    QDIM: tl.constexpr,
    KDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    if branch == 0:
        size = QDIM
        inp = Q + row * QS
        weight = QW
        out = QOUT + row * QDIM
    else:
        size = KDIM
        inp = KV + row * KS
        weight = KW
        out = KOUT + row * KDIM
    offsets = tl.arange(0, BLOCK)
    mask = offsets < size
    w = tl.load(weight + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(inp + offsets, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / size
    rrms = tl.rsqrt(variance + EPS)
    y = (x * rrms * w).to(tl.bfloat16)
    tl.store(out + offsets, y, mask=mask)
    if branch == 0:
        values = y.to(tl.float32)
        maximum = tl.max(tl.abs(values), axis=0)
        scale = tl.div_rn(maximum, 448.0)
        divisor = tl.where(scale == 0.0, 1.0, scale)
        inv = tl.where(scale == 0.0, 0.0, tl.div_rn(1.0, divisor))
        codes = tl.maximum(-448.0, tl.minimum(448.0, values * inv))
        tl.store(Q8 + row * QDIM + offsets, codes.to(Q8.dtype.element_ty), mask=mask)
        tl.store(SCALE + row, scale)


def fused(raw, qw, kw, eps):
    n = raw.shape[0]
    qdim, kdim = qw.numel(), kw.numel()
    assert qw.ndim == kw.ndim == 1 and min(qdim, kdim) > 0
    assert raw.shape == (n, qdim + kdim) and n > 0
    assert raw.stride(1) == 1 and raw.stride(0) >= qdim + kdim
    assert qw.is_contiguous() and kw.is_contiguous()
    assert raw.device == qw.device == kw.device and raw.is_cuda
    assert raw.dtype == qw.dtype == kw.dtype == torch.bfloat16
    assert torch.cuda.get_device_capability(raw.device) == (8, 9) and eps > 0
    qr, kv = raw.split((qdim, kdim), dim=-1)
    q = raw.new_empty((n, qdim))
    k = raw.new_empty((n, kdim))
    q8 = raw.new_empty((n, qdim), dtype=torch.float8_e4m3fn)
    scale = raw.new_empty((n, 1), dtype=torch.float32)
    _qkv_rows[(n, 2)](
        qr,
        kv,
        qw,
        kw,
        q,
        k,
        q8,
        scale,
        qr.stride(0),
        kv.stride(0),
        eps,
        QDIM=qdim,
        KDIM=kdim,
        BLOCK=triton.next_power_of_2(max(qdim, kdim)),
        num_warps=8,
    )
    return q, k, q8, scale
