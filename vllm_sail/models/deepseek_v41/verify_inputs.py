# SPDX-License-Identifier: Apache-2.0
"""Projection and metadata reuse scoped to a single verified target traversal."""

import torch

from .flash_dispatch import verification_batch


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
