# SPDX-License-Identifier: Apache-2.0
"""Single-consumer mHC outputs tied to the originating BF16 activation."""

import weakref


def bind_consumers(model):
    from .deep_gemm_abi import mhc_token_scales

    for block in getattr(model, "layers", ()):
        layer = getattr(block, "attn", None)
        target = getattr(layer, "_sail_flash_target", False)
        if not target or getattr(block, "use_sequence_parallel", True):
            continue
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
