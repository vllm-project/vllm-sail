# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This file contains code adapted from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
"""Tuned Kimi-K3 AttnRes Triton fallback.

``vllm/models/kimi_k3/nvidia/ops/attn_res.py`` ships two implementations: a
native CUDA kernel that is SM100-only, and a Triton kernel used everywhere else.
``csrc/upstream/excluded_ops.toml`` excludes ``kimi_k3_attn_res`` from the PPU
build, so on PPU the Triton kernel *is* the production path and its launch
configuration and memory traffic decide what the operator costs.

Four functionally equivalent changes:

1. ``_attn_res_kernel`` seeds the online softmax with the bf16-rounded prefix
   instead of re-reading it as the last source of the loop. That value is
   already live in the register tile, so the reload, the per-tile
   ``tl.where`` pointer select, the ``tl.debug_barrier`` that keeps it alive and
   one whole loop iteration disappear. With only the prefix source the softmax
   is exactly one, so the seed is also the answer.
2. The output RMSNorm's softmax denominator cancels algebraically against the
   normalisation, so the fused epilogue folds it into the epsilon term
   (``eps * denom**2``) instead of dividing the mixed vector first.
3. ``AttnResLaunch`` takes ``(BLOCK_L, num_warps, num_stages)`` from
   ``attn_res_triton_config``, a table measured on GB300 over 42
   ``(num_tokens, num_blocks)`` shapes, instead of one hardcoded config with
   ``num_stages=2``. Decode is latency bound on the per-row reduction chain and
   wants wide CTAs with a deeper prefetch pipeline; prefill is DRAM bound and
   only needs enough CTAs resident, so narrow CTAs win. Source tiling only pays
   off once there are several sources to fill the tile.
4. The block-source loop is software-pipelined (ZW-M890P measurement): the
   source loop is fully unrolled with ``tl.static_range`` and the next source
   tile's ``tl.load`` is emitted before the current tile's reductions, so the
   memory latency of the next 14 KB row overlaps the current row's
   FMA/reduce chains. The prefetch tile stays in bf16 so the register
   footprint of the extra tile is half a row. Without this, the whole-row
   serial chain (load -> 8192-wide reduce -> next load) keeps the kernel
   1.6-1.8x off the copy roofline at num_blocks 4/8; with it the gap drops to
   1.46-1.59 and prefill gains another 1.07-1.10x on top of changes 1-2.

Measured end to end on GB300: 1.12x geometric mean over the pre-tuning
heuristic, 1.38x on the worst decode batch, 1.16-1.69x over the original
upstream configuration. Change 4 measured on ZW-M890P: prefill shapes
``num_blocks`` 4/8 at 8k-32k tokens gain 1.07-1.10x over changes 1-2 alone
((1, 8, 2) launch), so cumulatively 1.24-1.48x over upstream.
"""

from __future__ import annotations

from vllm.triton_utils import tl, triton


def attn_res_triton_config(num_tokens: int, num_blocks: int) -> tuple[int, int, int]:
    """Pick ``(BLOCK_L, num_warps, num_stages)`` for the Triton fallback.

    The ``num_blocks >= 2`` prefill row is re-measured on ZW-M890P for the
    software-pipelined kernel: its extra register pressure (one more live tile)
    needs num_warps=8 -- at num_warps=4 the register file starves and the kernel
    runs ~2x slower than the un-pipelined body.
    """
    if num_blocks <= 1:
        # num_blocks <= 1 has no source loop (num_tiles == 1, no prefetch), so
        # the GB300 table's num_warps=4 stays optimal for large prefill.
        if num_tokens < 128:
            return 1, 16, 3
        if 256 <= num_tokens < 4096:
            return 1, 8, 2
        return 1, 4, 2
    if num_tokens < 64:
        return 4, 16, 2
    if num_tokens < 128:
        return 4, 8, 2
    return 1, 8, 2


@triton.jit
def _attn_res_kernel(
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    hidden_size: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    d_offsets = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
    d_mask = d_offsets < hidden_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    updated_prefix = tl.load(
        prefix_ptr + row_idx * stride_prefix_m + d_offsets,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_DELTA:
        delta = tl.load(
            delta_ptr + row_idx * stride_delta_m + d_offsets,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        updated_prefix += delta
        # Match the BF16 prefix-add result before using it as a residual source.
        updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(tl.float32)
        tl.store(
            prefix_ptr + row_idx * stride_prefix_m + d_offsets,
            updated_prefix,
            mask=d_mask,
        )
    if WRITE_BLOCK:
        tl.store(
            blocks_ptr
            + row_idx * stride_block_m
            + block_write_idx * stride_block_r
            + d_offsets,
            updated_prefix,
            mask=d_mask,
        )
    # PPU MODIFICATION: begin — the prefix is one of the AttnRes sources and its
    # bf16-rounded value is already live in `updated_prefix`, so it seeds the
    # online softmax directly instead of being re-read as the last source of the
    # loop. That removes the reload, the `tl.where` pointer select and the
    # `tl.debug_barrier` that keeps the prefix tile alive across the loop. With
    # only the prefix source the AttnRes softmax is exactly one, i.e. this seed
    # is the result.
    mixed = updated_prefix
    denominator = tl.full((), 1.0, tl.float32)
    if num_blocks > 0:
        input_qk_weight = tl.load(
            norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32) * tl.load(
            qk_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        max_logit = tl.sum(mixed * input_qk_weight, axis=0) * tl.rsqrt(
            tl.sum(mixed * mixed, axis=0) * (1.0 / hidden_size) + eps
        )

        # The loop only covers the block sources now, so it never straddles the
        # prefix and needs no mask-based source selection.
        # PPU MODIFICATION: begin — software-pipeline the source loop: fully
        # unroll with tl.static_range and emit source t+1's load before source
        # t's reductions, so the next 14 KB row's memory latency overlaps the
        # current row's FMA/reduce chains. The prefetch tile stays in bf16 (half
        # the register footprint) and is converted on the swap; num_blocks <= 8
        # so the unroll adds at most 8 bodies. Measured on ZW-M890P: this closes
        # part of the whole-row serial chain that kept the kernel 1.6-1.8x off
        # the copy roofline at num_blocks 4/8.
        num_tiles: tl.constexpr = (num_blocks + BLOCK_L - 1) // BLOCK_L

        tile0 = tl.load(
            blocks_ptr
            + row_idx * stride_block_m
            + (tl.arange(0, BLOCK_L)[:, None]) * stride_block_r
            + d_offsets[None, :],
            mask=(tl.arange(0, BLOCK_L) < num_blocks)[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        for t in tl.static_range(num_tiles):
            if t + 1 < num_tiles:
                tile_next = tl.load(
                    blocks_ptr
                    + row_idx * stride_block_m
                    + ((t + 1) * BLOCK_L + tl.arange(0, BLOCK_L))[:, None]
                    * stride_block_r
                    + d_offsets[None, :],
                    mask=(((t + 1) * BLOCK_L + tl.arange(0, BLOCK_L)) < num_blocks)[
                        :, None
                    ]
                    & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            values = tile0
            source_offsets = t * BLOCK_L + tl.arange(0, BLOCK_L)
            source_mask = source_offsets < num_blocks
            # PPU MODIFICATION: end
            reciprocal_std = tl.rsqrt(
                tl.sum(values * values, axis=1) * (1.0 / hidden_size) + eps
            )
            logits = tl.sum(values * input_qk_weight[None, :], axis=1) * reciprocal_std
            scores = tl.where(source_mask, logits, -float("inf"))

            new_max_logit = tl.maximum(max_logit, tl.max(scores, axis=0))
            old_scale = tl.exp(max_logit - new_max_logit)
            block_scales = tl.exp(scores - new_max_logit)
            denominator = denominator * old_scale + tl.sum(block_scales, axis=0)
            mixed = mixed * old_scale + tl.sum(block_scales[:, None] * values, axis=0)
            max_logit = new_max_logit
            # PPU MODIFICATION: begin — swap in the prefetched tile.
            if t + 1 < num_tiles:
                tile0 = tile_next.to(tl.float32)
            # PPU MODIFICATION: end

    # PPU MODIFICATION: begin — upstream divides here (`mixed /= denominator;
    # output = mixed`) because the un-normalised denominator is about to be
    # discarded. Keeping `mixed` un-divided lets the fused output RMSNorm fold
    # the denominator into its epsilon term instead:
    # (mixed / denom) * rsqrt(mean((mixed / denom)^2) + eps)
    #   = mixed * rsqrt(mean(mixed^2) + eps * denom^2).
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if APPLY_OUTPUT_NORM:
        output_reciprocal_std = tl.rsqrt(
            tl.sum(tl.where(d_mask, mixed * mixed, 0.0), axis=0) * (1.0 / hidden_size)
            + output_norm_eps * denominator * denominator
        )
        output_norm_weight = tl.load(
            output_norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        output = mixed * output_reciprocal_std * output_norm_weight
    elif num_blocks == 0:
        output = mixed
    else:
        output = mixed / denominator
    # PPU MODIFICATION: end

    tl.store(
        output_ptr + row_idx * stride_output_m + d_offsets,
        output,
        mask=d_mask,
    )


class AttnResLaunch:
    """Apply the same PPU tuning at launch and compile-only warmup.

    Upstream passes BLOCK_L and the launch options explicitly, so they
    cannot be changed via override_kernel_heuristics. Keeping its wrapper
    also keeps the native path and all model and warmup imports intact.
    """

    @staticmethod
    def _configure(grid, num_blocks, kwargs):
        block_l, warps, stages = attn_res_triton_config(grid[0], num_blocks)
        kwargs.update(BLOCK_L=block_l, num_warps=warps, num_stages=stages)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            # The upstream wrapper passes num_blocks positionally.
            num_blocks = (
                kwargs["num_blocks"]
                if "num_blocks" in kwargs
                else args[_attn_res_kernel.arg_names.index("num_blocks")]
            )
            self._configure(grid, num_blocks, kwargs)
            return _attn_res_kernel[grid](*args, **kwargs)

        return launch

    def warmup(self, grid, **kwargs):
        self._configure(grid, kwargs["num_blocks"], kwargs)
        return _attn_res_kernel.warmup(grid=grid, **kwargs)
