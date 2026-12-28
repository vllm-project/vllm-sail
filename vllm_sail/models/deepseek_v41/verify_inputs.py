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


def grouped_parameters(layer):
    from .deep_gemm_abi import grouped_qkv

    if grouped_qkv() is None:
        return None
    if not (
        layer._sail_flash_target
        and 0 < layer.eps < float("inf")
        # v41f_qkv_lora has fixed fused projection tiles in the SDK.
        and layer.hidden_size == 5120
        and layer.q_lora_rank == 1280
        and (
            layer.indexer is None
            or (
                layer._sail_joint_weights is not None
                and layer._sail_joint_weights[3] == (32768, 4096)
            )
        )
        and not layer.use_pcp
        and not layer.shard_fused_wqa_wkv
        and layer.accepts_unnormed_unroped_query
        and (layer.n_local_heads, layer.padded_heads, layer.head_dim) == (64, 64, 512)
    ):
        return None
    a = channelwise(layer.fused_wqa_wkv, (1792, 5120))
    b = (
        layer._sail_joint_weights
        if layer.indexer is not None
        else channelwise(layer.wq_b, (32768, 1280))
    )
    q = layer.q_norm.weight.data
    k = layer.kv_norm.weight.data
    if not (
        a
        and b
        and q.shape == (1280,)
        and k.shape == (512,)
        and q.dtype == k.dtype == torch.bfloat16
        and q.device == k.device == a[1].device == b[1].device
        and q.is_cuda
        and k.is_contiguous()
        and torch.cuda.get_device_capability(q.device) == (8, 9)
    ):
        return None
    half = (q * 0.5).contiguous()
    if not torch.equal(half * 2, q):
        return None
    return a[1:3], b[1:3], half, k


class FusedInput:
    """Bind the two upstream orchestration functions for one invocation. Do not retain any activation on the layer."""

    def __init__(self, layer, positions, project):
        self.layer = layer
        self.positions = positions
        self.project = project
        self.used = []

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def _fused_wqa_wkv_gemm(self, x):
        assert not self.used
        self.used.append("qkv")
        return self.project(x, self.positions)

    def _wq_b_proj(self, queries, qr_scale=None):
        assert self.used == ["qkv"] and qr_scale is None and queries is self.queries
        self.used.append("main")
        return queries.main

    def _fused_qnorm_rope_kv_insert(self, q, kv, pos, metadata):
        # The SDK has already published the SWA record. Mega Attention accepts the raw, interleaved Q.
        assert self.used == ["qkv", "main"] and kv is None and pos is self.positions
        assert self.layer.accepts_unnormed_unroped_query and q.shape == (
            len(pos),
            64,
            512,
        )
        assert q.data_ptr() == self.queries.main.data_ptr()
        self.used.append("swa")
        return q

    def apply(self, base, x):
        layer = self.layer
        out = layer._alloc_attn_out(x.shape[0], x)
        self.queries, score, weights = base._run_parallel_input_projections(self, x)
        assert self.used == ["qkv"] and (self.queries.index is not None) == (
            layer.indexer is not None
        )
        assert (score is not None) == (layer.compressor is not None) and (
            weights is not None
        ) == (layer.indexer is not None)
        # Unused in a pure decode. The KV lives in the live SWA buffer, never a dummy latent.
        base._prepare_and_attn(
            self, x, self.queries, None, None, score, weights, self.positions, out
        )
        assert self.used == ["qkv", "main", "swa"]
        return layer._o_proj(out, self.positions)


def compatible_cache(cache, block_size):
    """The SDK takes the actual page size and byte pitch, with word-aligned writes."""
    if cache.ndim != 3 or cache.shape[1:] != (block_size, 528) or block_size <= 0:
        return False
    pages, height, width = cache.shape
    pitch = cache.stride(0)
    return (
        0 < pages * height < 2**31
        and cache.element_size() == 1
        and cache.stride()[1:] == (width, 1)
        and height * width <= pitch < 2**31
        and pitch % 16 == 0
        and cache.data_ptr() % 16 == 0
        and cache.storage_offset() + (pages - 1) * pitch + height * width
        <= cache.untyped_storage().nbytes()
    )


def grouped(layer, positions, x):
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    from vllm_sail._custom_ops import can_row_quant, row_quant_fp8

    from .mhc_outputs import take

    n = x.shape[0]
    if not (
        0 < n < 2**31 // 36864
        and x.shape == (n, 5120)
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and positions.shape == (n,)
        and positions.dtype == torch.int64
        and positions.is_contiguous()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and verification_batch(layer, n)
        and can_row_quant(x)
    ):
        return None
    md = get_forward_context().attn_metadata[layer.swa_cache_layer.prefix]
    cache = layer.swa_cache_layer.kv_cache
    cs = layer.rotary_emb.cos_sin_cache
    slots = md.slot_mapping
    if not (
        not md.pcp_partitioned
        and slots is not None
        and slots.shape == (n,)
        and slots.dtype == torch.int64
        and slots.is_contiguous()
        and cache.dtype == torch.uint8
        and compatible_cache(cache, layer.swa_cache_layer.block_size)
        and cs.dtype == torch.float32
        and cs.ndim == 2
        and cs.shape[1] == 64
        and cs.is_contiguous()
        and x.device == positions.device == cache.device == slots.device == cs.device
    ):
        return None
    from .deep_gemm_abi import grouped_qkv

    v41f_qkv_lora = grouped_qkv()

    def project(u, pos):
        item = take(u, "_sail_qkv", layer, torch.cuda.current_stream(u.device))
        xp = item[1:] if item is not None else row_quant_fp8(u, None)
        a, b, half, k = layer._sail_grouped
        out = u.new_empty((n, b[0].shape[0]))
        v41f_qkv_lora(
            xp,
            a,
            b,
            half,
            k,
            cast_rows(layer, pos, "qkv"),
            cs,
            cast_rows(layer, slots, "slots"),
            out,
            cache.unsqueeze(2),
            layer.eps,
        )
        if layer.indexer is not None:
            return ProjectedQueries(*out.split(layer._sail_joint_weights[3], dim=1))
        return ProjectedQueries(out, None)

    return FusedInput(layer, positions, project).apply(DeepseekV4Attention, x)
