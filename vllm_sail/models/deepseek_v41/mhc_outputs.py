# SPDX-License-Identifier: Apache-2.0
"""Single-consumer mHC outputs tied to the originating BF16 activation."""

import weakref


def bind_consumers(model):
    from .deep_gemm_abi import mhc_fp4_output, mhc_token_scales

    for block in getattr(model, "layers", ()):
        layer = getattr(block, "attn", None)
        target = getattr(layer, "_sail_flash_target", False)
        if not target or getattr(block, "use_sequence_parallel", True):
            continue
        if getattr(block, "ffn", None) is not None and mhc_fp4_output():
            from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
                PPUDeepGemmMegaMoEExperts,
            )

            expert = getattr(block.ffn, "experts", None)
            if (
                isinstance(expert, PPUDeepGemmMegaMoEExperts)
                and expert.mma_type == "fp4xfp4"
                and 0 < expert.num_experts < 2**31
                and expert.top_k > 0
                and expert.hidden_size == 5120
                and expert.num_local_experts > 0
            ):
                block.hc_ffn_fn._sail_expert = weakref.ref(expert)
        if mhc_token_scales():
            block.hc_attn_fn._sail_attention = weakref.ref(layer)
        elif layer.compress_ratio and getattr(block, "engram", None) is None:
            from .deep_gemm_abi import legacy_mhc_scales

            if legacy_mhc_scales():
                block.hc_attn_fn._sail_attention = weakref.ref(layer)
                block.hc_attn_fn._sail_legacy_scales = True


def take(tensor, name, owner, stream):
    """Tensor ownership prevents pointer reuse across requests or graph captures."""
    item = getattr(tensor, name, None)
    if item is None:
        return None
    delattr(tensor, name)
    ref, source_stream, value = item
    if ref() is owner and stream == source_stream:
        return value
    return None


def emit(kwargs):
    import torch

    y = kwargs.get("y_bf16")
    fn = kwargs.get("fn")
    if (
        y is None
        or fn is None
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or y.dtype != torch.bfloat16
        or y.ndim != 2
        or y.shape[1] != 5120
        or not y.is_contiguous()
    ):
        return
    if hasattr(fn, "_sail_expert"):
        _stage_mxfp4(fn._sail_expert, y, kwargs)
        return
    ref = getattr(fn, "_sail_attention", None)
    if ref is None or "y_fp8" in kwargs or "y_token_sf" in kwargs:
        return
    layer = ref()
    if layer is None or layer.shard_fused_wqa_wkv:
        return
    from .flash_dispatch import verification_batch
    from .flash_projection import channelwise

    n = y.shape[0]
    if n <= 0 or (
        getattr(fn, "_sail_legacy_scales", False) and not verification_batch(layer, n)
    ):
        return
    params = channelwise(
        layer.fused_wqa_wkv, (layer.q_lora_rank + layer.head_dim, y.shape[1])
    )
    if params is None:
        return
    q = torch.empty_like(y, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n, 1), dtype=torch.float32, device=y.device)
    kwargs.update(y_fp8=q, y_token_sf=scale)
    y._sail_qkv = (ref, torch.cuda.current_stream(), (params[0], q, scale))


def qkv(layer, x):
    import torch
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    item = take(x, "_sail_qkv", layer, torch.cuda.current_stream())
    if item is None:
        return None
    kernel, q, scale = item
    qa = QuantizedActivation(q, scale, x.dtype, x.shape, kFp8DynamicTokenSym)
    return kernel.apply_weights(layer.fused_wqa_wkv, qa, None)


def _stage_mxfp4(ref, y, kwargs):
    import torch

    expert = ref()
    rows = y.shape[0]
    if (
        expert is None
        or "y_fp4" in kwargs
        or "y_fp4_sf" in kwargs
        or rows <= 0
        or expert.eplb_state.logical_to_physical_map is not None
        or expert.capture_fn is not None
        or rows > expert.max_num_tokens
        or expert._workspace_tokens < expert.max_num_tokens
    ):
        return
    buffer = expert.get_symm_buffer()
    x, sc = buffer.x, buffer.x_sf
    if (
        x.dtype != torch.uint8
        or x.device != y.device
        or sc.device != y.device
        or x.ndim != 2
        or x.shape[1] != 2560
        or x.shape[0] < rows
        or not x.is_contiguous()
        or sc.ndim != 4
        or sc.dtype != torch.uint16
        or expert.num_local_experts <= 0
        or expert.num_experts != sc.shape[1] * expert.num_local_experts
        or sc.shape != (2, sc.shape[1], x.shape[0], 80)
        or not sc.is_contiguous()
    ):
        return
    sf = sc[0, 0, :rows].view(torch.uint8)
    if sf.shape != (rows, 160) or not sf.is_contiguous():
        return
    kwargs.update(y_fp4=x[:rows], y_fp4_sf=sf)
    y._sail_mxfp4 = (ref, torch.cuda.current_stream(), buffer)


def stage_if_ready(expert, x, ids, weights, buffer):
    import torch

    ready = take(x, "_sail_mxfp4", expert, torch.cuda.current_stream())
    if (
        ready is not buffer
        or expert.capture_fn is not None
        or expert.eplb_state.logical_to_physical_map is not None
        or expert._workspace_tokens < expert.max_num_tokens
    ):
        return False
    bi, bw = buffer.topk_idx, buffer.topk_weights
    if (
        not 0 < expert.num_experts < 2**31
        or expert.top_k <= 0
        or expert.num_experts != getattr(buffer, "num_experts", expert.num_experts)
        or ids.shape != (x.shape[0], expert.top_k)
        or weights.shape != ids.shape
        or ids.dtype not in (torch.int32, torch.int64)
        or weights.dtype != torch.float32
        or bi.dtype != torch.int64
        or bw.dtype != torch.float32
        or ids.numel() > bi.numel()
        or bi.numel() != buffer.x.shape[0] * expert.top_k
        or bi.numel() >= 2**31
        or bw.numel() != bi.numel()
        or not all(
            t.device == x.device and t.is_contiguous() for t in (ids, weights, bi, bw)
        )
    ):
        return False
    from .ops.mxfp4_routes import stage_routes

    stage_routes[((bi.numel() + 255) // 256,)](
        ids, weights, bi, bw, ids.numel(), bi.numel(), expert.num_experts, 256
    )
    return True
