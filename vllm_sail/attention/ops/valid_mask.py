# SPDX-License-Identifier: Apache-2.0
"""Mask only the observable prefix of decode logits consumed by length-aware top-k."""

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from vllm_sail import envs as sail_envs

_log = init_logger(__name__)


@triton.jit
def _valid_mask_kernel(
    scores, ends, flags, stride, width, blocks, BS: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    lo = tl.program_id(1) * TILE
    end = tl.minimum(tl.load(ends + row), width)
    if lo < end:
        marks = flags + row * (blocks + 1)
        ids = lo // BS + tl.arange(0, TILE // BS)
        keep = tl.load(marks + ids, ids < blocks, other=0)
        edge = tl.load(marks + blocks)
        cols = lo + tl.arange(0, TILE)
        live = (
            tl.reshape(tl.broadcast_to(keep[:, None], (TILE // BS, BS)), (TILE,)) != 0
        )
        live = live | ((cols == width - 1) & (edge != 0))
        tl.store(scores + row * stride + cols, -float("inf"), (cols < end) & ~live)


def try_valid_mask(scores, ends, choices, bs, row_repeat, k):
    # This is an internal fast path. The caller discards logits after top-k.
    if (
        not sail_envs.VLLM_SAIL_DSA_VALID_MASK
        or scores.dtype != torch.float32
        or not scores.is_cuda
        or scores.stride(1) != 1
        or row_repeat != 1
        or ends.ndim != 1
        or not ends.is_contiguous()
        or ends.dtype != torch.int32
        or bs not in (8, 16, 32)
        or k not in (512, 1024, 2048)
    ):
        return False
    rows, width = scores.shape
    if (
        not rows
        or not width
        or ends.numel() != rows
        or choices.ndim != 2
        or choices.shape[0] != rows
        or choices.dtype != torch.int32
        or not choices.shape[1]
        or choices.device != scores.device
        or ends.device != scores.device
    ):
        return False
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        _candidate_flags_kernel,
    )

    blocks = triton.cdiv(width, bs)
    flags = torch.empty((rows, blocks + 1), device=scores.device, dtype=torch.uint8)
    _candidate_flags_kernel[(rows,)](
        choices,
        None,
        flags,
        *choices.stride(),
        0,
        width,
        blocks,
        bs,
        choices.shape[1],
        False,
        1,
    )
    tile = 4096
    _valid_mask_kernel[(rows, triton.cdiv(width, tile))](
        scores, ends, flags, scores.stride(0), width, blocks, bs, tile, num_warps=4
    )
    _log.info_once("SAIL decode valid mask active width=%d block=%d", width, bs)
    return True
