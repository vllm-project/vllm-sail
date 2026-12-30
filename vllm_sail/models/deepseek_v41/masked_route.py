# SPDX-License-Identifier: Apache-2.0
"""Merge the padding mask and MegaMoE's int32 conversion for native expert layouts."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _masked_i32_26(
    Ids, Padding, Out, NUM: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < NUM
    idx = tl.load(Ids + i, mask=live, other=-1)
    pad = tl.load(Padding + i // TOPK, mask=live, other=1)
    tl.store(Out + i, tl.where(pad, -1, idx).to(tl.int32), mask=live)


def convert(torch, ids, padding):
    out = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    count = ids.numel()
    _masked_i32_26[((count + 127) // 128,)](
        ids, padding, out, count, ids.shape[1], 128, num_warps=4
    )
    return out


def mask_route(experts, x, weights, ids, padding):
    n = x.shape[0]
    if (
        0 < n
        and ids.numel() < 2**31
        and experts.mma_type == "fp4xfp4"
        and 0 < experts.num_experts == experts.num_logical_experts < 2**31
        and 0 < experts.num_local_experts
        and experts.num_experts % experts.num_local_experts == 0
        and 0 < experts.top_k <= experts.num_experts
        and experts.eplb_state.logical_to_physical_map is None
        and experts._workspace_tokens >= n
        and not hasattr(x, "_sail_mxfp4")
        and x.shape == (n, experts.hidden_size)
        and x.dtype == torch.bfloat16
        and ids.shape == weights.shape == (n, experts.top_k)
        and ids.dtype == torch.int64
        and weights.dtype == torch.float32
        and padding.ndim == 1
        and padding.shape[0] >= n
        and padding.dtype == torch.bool
        and ids.is_cuda
        and all(
            t.device == ids.device and t.is_contiguous()
            for t in (x, ids, weights, padding)
        )
    ):
        return convert(torch, ids, padding)
    return torch.where(padding[:n, None], -1, ids)


def bind_mask_route(model, config):
    """Bind only native target experts, independently of shared MLP scheduling."""
    from .flash_dispatch import flash_target

    if not flash_target(config):
        return
    parallel = config.parallel_config
    if not parallel.enable_expert_parallel or parallel.enable_eplb:
        return
    for layer in model.layers:
        ffn = getattr(layer, "ffn", None)
        if (
            getattr(ffn, "use_native_mega_moe", False)
            and not ffn.use_mega_gate
            and ffn.gate.tid2eid is None
            and ffn.experts.mma_type == "fp4xfp4"
        ):
            ffn.experts._sail_mask_route = mask_route
