# SPDX-License-Identifier: Apache-2.0
"""Forward-local prefill metadata with explicit ownership of the source views."""

from .fused_decode_metadata import tensor_key


def reuse(state, name, layer, key, views, build):
    slot = "vllm_sail.dsv41.prefill." + name
    prev = state.get(slot)
    if (
        prev is not None
        and prev[0] + 1 == layer.layer_id
        and prev[1] == key
        and (name == "positions" or not (layer.is_index_source or layer.is_kv_source))
    ):
        value = prev[3]
    else:
        value = build()
    # Retain views until the final reader to prevent allocator address recycling.
    state[slot] = (layer.layer_id, key, views, value)
    return value


def scope(layer, swa, token_base, q):
    import torch
    from vllm.forward_context import get_forward_context

    if (
        token_base
        or swa.num_decodes
        or not swa.num_prefills
        or layer.use_pcp
        or swa.prefill_left_visible is not None
        or swa.prefill_right_visible is not None
        or swa.num_prefill_tokens != q.shape[0]
        or swa.query_start_loc is None
        or swa.seq_lens is None
        or not torch.cuda.is_current_stream_capturing()
    ):
        return None
    state = get_forward_context().additional_kwargs
    key = (
        torch.cuda.current_stream().cuda_stream,
        swa.num_prefill_tokens,
        tensor_key(swa.query_start_loc),
        tensor_key(swa.seq_lens),
    )
    return state, key


def positions(view, layer, pos):
    import torch

    state, key = view
    return reuse(
        state,
        "positions",
        layer,
        (key, tensor_key(pos)),
        pos,
        lambda: pos.to(torch.int32),
    )


def pages(view, layer, mapper, ids, requests, table, stride, valid):
    tensors = (ids, requests, table, valid)
    state, key = view
    signature = (
        key,
        layer.index_source_layer_id,
        layer.kv_source_layer_id,
        layer.compress_ratio,
        stride,
        tuple(map(tensor_key, tensors)),
    )
    return reuse(
        state,
        "pages",
        layer,
        signature,
        tensors,
        lambda: mapper(ids, requests, table, stride, valid),
    )
