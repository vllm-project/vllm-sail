# SPDX-License-Identifier: Apache-2.0
"""Projection and metadata reuse scoped to a single verified target traversal."""

import torch

from .flash_dispatch import verification_batch
from .flash_projection import channelwise
from .joint_query import ProjectedQueries


def cast_rows(layer, tensor, kind):
    from vllm.forward_context import get_forward_context

    if not torch.cuda.is_current_stream_capturing() or not verification_batch(
        layer, tensor.numel()
    ):
        return tensor.int()
    extra = get_forward_context().additional_kwargs
    if not isinstance(extra, dict):
        return tensor.int()
    stream = torch.cuda.current_stream(tensor.device).cuda_stream
    key = f"_sail_dsv41_rows_{kind}_{stream}"
    layer_id = layer.layer_id
    state = extra.pop(key, None)
    if layer_id == 0:
        state = (0, {})
    if state is None or state[0] != layer_id:
        return tensor.int()
    views = state[1]
    identity = (
        tensor.device,
        tensor.data_ptr(),
        tensor.storage_offset(),
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
    )
    if identity not in views:
        views[identity] = (tensor, tensor.int())
    if layer_id + 1 < layer._sail_target_layers:
        extra[key] = (layer_id + 1, views)
    return views[identity][1]


def quantized_queries(layer, raw):
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    from .verify_qnorm import fused

    n = raw.shape[0]
    params = getattr(layer, "_sail_joint_weights", None)
    qw, kw = layer.q_norm.weight.data, layer.kv_norm.weight.data
    if not (
        verification_batch(layer, n)
        and layer._sail_flash_target
        and (layer.indexer is None or params is not None)
        and channelwise(
            layer.wq_b, (layer.n_local_heads * layer.head_dim, layer.q_lora_rank)
        )
        is not None
        and qw.shape == (layer.q_lora_rank,)
        and kw.shape == (layer.head_dim,)
        and min(layer.q_lora_rank, layer.head_dim) > 0
        and max(layer.q_lora_rank, layer.head_dim)
        <= 2048  # validated one-CTA reduction
        and 0 < layer.eps < float("inf")
        and all(
            w.device == raw.device and w.dtype == raw.dtype and w.is_contiguous()
            for w in (qw, kw)
        )
        and torch.cuda.get_device_capability(raw.device) == (8, 9)
    ):
        return None
    q, kv, data, scale = fused(raw, qw, kw, layer.eps)
    if params is None:
        return (
            QuantizedActivation(data, scale, q.dtype, q.shape, kFp8DynamicTokenSym),
            None,
            kv,
        )
    kernel, weight, ws, splits = params
    y = kernel.apply_scaled_mm(
        A=data,
        B=weight,
        As=scale,
        Bs=ws,
        out_dtype=q.dtype,
        bias=None,
        output_shape=[n, sum(splits)],
    )
    return ProjectedQueries(*y.split(splits, dim=1)), None, kv
