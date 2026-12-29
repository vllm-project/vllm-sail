# SPDX-License-Identifier: Apache-2.0
"""Skip only pages rejected by the existing DSA candidate mask."""

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from vllm_sail import envs as sail_envs

_log = init_logger(__name__)


@triton.jit
def _mark(ids, bits, stride, P: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(ids + row * stride + tl.arange(0, K))
    page = tl.minimum(tl.maximum(x, 0) // 8, P - 1)
    # Candidate overflow retains just the last column of the original width.
    flag = tl.where(x >= P * 8, 256, 1 << (x & 7))
    tl.atomic_or(bits + row * P + page, flag, mask=x >= 0, sem="relaxed")


@triton.jit
def _pack(tables, ends, bits, packed, compact, back, P: tl.constexpr):
    row = tl.program_id(0)
    page = tl.arange(0, P)
    i = row * P + page
    end = tl.load(ends + row)
    live = (page * 64 < end) & ((tl.load(bits + i) != 0) | (page == 0))
    slot = tl.cumsum(live.to(tl.int32), axis=0) - 1
    tl.store(packed + row * P + slot, tl.load(tables + i), mask=live)
    tl.store(back + i, tl.where(live, slot, 0))
    size = tl.where(live, 64 * slot + tl.minimum(end - page * 64, 64), 0)
    tl.store(compact + row, tl.max(size, axis=0))


@triton.jit
def _reverse(scores, ends, bits, back, stride, P: tl.constexpr, B: tl.constexpr):
    # One program owns the entire row. A live page maps to itself or an
    # earlier page. Read the whole tile before expanding it rightward.
    row = tl.program_id(0)
    end = tl.minimum(tl.load(ends + row), P * 64)
    start = ((end - 1) // B) * B
    while (end > 0) & (start >= 0):
        x = start + tl.arange(0, B)
        p = row * P + x // 64
        flags = tl.load(bits + p)
        idx = tl.load(back + p) * 64 + x % 64
        keep = (flags & (1 << ((x // 8) & 7))) != 0
        keep = keep | ((x == P * 64 - 1) & ((flags & 256) != 0))
        addr = scores + row.to(tl.int64) * stride
        vals = tl.load(addr + idx, mask=keep & (x < end), other=-float("inf"))
        tl.debug_barrier()
        tl.store(addr + x, vals, mask=x < end)
        tl.debug_barrier()
        start -= B


def _restore_scores(scores, ctx, bits, back):
    # Each program writes the visible part of one row in place. Check
    # the native output even when Python runs with assertions disabled.
    rows, pages = bits.shape
    width = pages * 64
    if (
        scores.shape != (rows, width)
        or scores.device != ctx.device
        or scores.dtype != torch.float32
        or scores.stride(1) != 1
        or (rows > 1 and scores.stride(0) < width)
    ):
        raise RuntimeError(
            "INT8 paged MQA requires non-overlapping FP32 score rows of "
            f"shape {(rows, width)} on {ctx.device} with unit column stride. "
            f"Got {scores.shape}, {scores.dtype}, {scores.device}, "
            f"strides {scores.stride()}."
        )
    _reverse[(rows,)](
        scores, ctx, bits, back, scores.stride(0), pages, 2048, num_warps=8
    )


def score_pages(q, cache, weights, ctx, tables, choices, bs, width, topk, backend):
    if (
        not sail_envs.VLLM_SAIL_DSA_PAGE_PRUNE
        or bs != 8
        or choices is None
        or not q.is_cuda
    ):
        return None
    if tables.ndim != 2 or q.ndim != 4 or weights.shape[0] != q.shape[0]:
        return None
    rows, pages = tables.shape
    if (
        not rows
        or pages < 64
        or pages > 8192
        or pages & (pages - 1)
        or width != pages * 64
        or cache.shape[1] != 64
        or q.shape[:2] != (rows, 1)
        or q.dtype != torch.int8
        or ctx.shape != (rows, 1)
        or choices.ndim != 2
        or choices.shape[0] < rows
        or choices.stride(1) != 1
        or not ctx.is_contiguous()
        or not tables.is_contiguous()
        or any(
            t.dtype != torch.int32 or t.device != q.device
            for t in (choices, tables, ctx)
        )
    ):
        return None
    n = choices.shape[1]
    if not n or n > 4096 or n & (n - 1):
        return None
    from vllm_sail.utils.deep_gemm import (
        get_num_sms,
        get_paged_mqa_logits_metadata,
        int8_paged_mqa_logits,
    )

    if backend == "auto":
        from vllm_sail.utils.deep_select import can_use_deep_select

        # Check FP32 dispatch on a zero-storage view before scoring any pages.
        if can_use_deep_select(weights.new_empty((0, width)), topk):
            return None

    bits = torch.zeros_like(tables)
    packed = torch.zeros_like(tables)
    back = torch.empty_like(tables)
    lengths = torch.empty_like(ctx)
    _mark[(rows,)](choices, bits, choices.stride(0), pages, n)
    _pack[(rows,)](tables, ctx, bits, packed, lengths, back, pages, num_warps=8)
    geom = (1, q.shape[-2], q.shape[-1], q.dtype)
    plan = get_paged_mqa_logits_metadata(lengths, 64, get_num_sms(), geom, indices=None)
    scores = int8_paged_mqa_logits(
        q,
        cache,
        weights,
        lengths,
        packed,
        plan,
        max_model_len=width,
        clean_logits=False,
    )
    _restore_scores(scores, ctx, bits, back)
    _log.info_once(
        "SAIL exact page pruning active inplace width=%d choices=%d", width, n
    )
    return scores
