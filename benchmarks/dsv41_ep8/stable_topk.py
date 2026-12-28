# SPDX-License-Identifier: Apache-2.0
"""Experimental BF16 K512. Choose lowest tied positions, strong positions first.
Use unsorted DeepSelect and sort only K within the repair CTA.
No assumptions on the order of the cutoff ties. Does not change scores.
"""

import torch
import triton
import triton.language as tl
from deep_select import interface


@triton.jit
def _compact26(X, Ends, Ids, Y, sx, si, sy, W, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    n = tl.minimum(tl.maximum(tl.load(Ends + row), 0), W)
    a = tl.arange(0, K)
    dst = Y + row * sy
    if n <= K:
        tl.store(dst + a, tl.where(a < n, a, -1))
    else:
        src = X + row.to(tl.int64) * sx
        idx = tl.load(Ids + row * si + a).to(tl.int32)
        score = tl.load(src + idx, mask=(idx >= 0) & (idx < n), other=-float("inf")).to(
            tl.float32
        )
        cut = tl.min(score, axis=0)
        strong = score > cut
        strong_ids = tl.sort(tl.where(strong, idx, 2147483647), dim=0)
        tl.store(dst + a, strong_ids, mask=strong_ids < 2147483647)
        base = tl.sum(strong.to(tl.int32), 0)
        start = 0
        while (base < K) & (start < n):
            col = start + tl.arange(0, B)
            match = (
                tl.load(src + col, mask=col < n, other=-float("inf")).to(tl.float32)
                == cut
            ) & (col < n)
            take = tl.sum(match.to(tl.int32), 0)
            if take > 0:
                write = base + tl.cumsum(match.to(tl.int32), 0) - 1
                tl.store(dst + write, col, mask=match & (write < K))
            base += take
            start += B


def aligned(logits):
    rows, w = logits.shape
    step = interface.get_stride_requirement()[0] // logits.element_size()
    if logits.stride(1) != 1 or logits.stride(0) % step or logits.data_ptr() % 16:
        a = logits.new_empty((rows, ((w + step - 1) // step) * step))
        a[:, :w].copy_(logits)
        return a[:, :w]
    return logits


def selected(x, k, ends):
    return interface.topk(
        x,
        k,
        sorted=False,
        end=ends,
        indices_type=torch.int32,
        sorted_index=False,
        output_idx=None,
        output_idx_offset=None,
        idx_oob_fill_value=-1,
        return_value=False,
        abort_when_nan_found=False,
    )[1]


def canonical(
    logits,
    topk,
    end=None,
    output_idx=None,
    indices_dtype=None,
    *,
    return_details=False,
    block=2048,
    warps=4,
):
    r, w = logits.shape
    assert (
        logits.dtype == torch.bfloat16 and topk == 512 and w >= topk and end is not None
    )
    x = aligned(logits)
    ends = end.reshape(-1).to(torch.int32).clamp(0, w).contiguous()
    assert ends.numel() == r and ends.device == x.device
    dtype = indices_dtype or (
        output_idx.dtype if output_idx is not None else torch.int32
    )
    y = (
        output_idx
        if output_idx is not None
        else torch.empty((r, topk), device=x.device, dtype=dtype)
    )
    assert (
        y.shape == (r, topk)
        and y.dtype == dtype
        and y.device == x.device
        and dtype in (torch.int32, torch.int64)
        and y.stride(1) == 1
        and y.stride(0) >= topk
    )
    ids = selected(x, topk, ends)
    if r:
        _compact26[(r,)](
            x,
            ends,
            ids,
            y,
            x.stride(0),
            ids.stride(0),
            y.stride(0),
            w,
            topk,
            block,
            num_warps=warps,
        )
    return (y, ids) if return_details else y
