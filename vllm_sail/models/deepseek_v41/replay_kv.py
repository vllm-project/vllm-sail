# SPDX-License-Identifier: Apache-2.0
"""Only compute the KV projections needed to seed a complete replay."""

import torch

from .flash_projection import channelwise


def _normalize(layer, kv):
    # Same reduction block and warp count as fused_q_kv_rmsnorm for Q=1280.
    # A one-task grid with the KV arguments in slot zero skips the Q reduction.
    from vllm.models.common.ops.fused_qk_rmsnorm import FusedQKVRMSNormKernel

    w = layer.kv_norm.weight.data
    assert kv.ndim == 2 and kv.shape[1] == w.numel() == 512 and w.is_contiguous()
    assert kv.dtype == torch.bfloat16 and kv.is_contiguous()
    out = torch.empty_like(kv)
    args = (kv, out, w, kv.stride(0), out.stride(0))
    FusedQKVRMSNormKernel.kernel[(len(kv), 1)](
        *args,
        *args,
        layer.eps,
        Q_SIZE=512,
        KV_SIZE=512,
        BLOCK_SIZE=2048,
        launch_pdl=False,
        num_warps=8,
    )
    return out


def write_replay_kv(layer, hidden, positions):
    """Skip the unused Q slice and indexer logits on a full replay-source write."""
    from vllm.forward_context import get_forward_context

    from .flash_dispatch import PREFILL_ROWS

    if (
        layer.layer_id != 20
        or layer._decoder_replay is None
        or layer.use_pcp
        or layer.shard_fused_wqa_wkv
        or layer._can_fuse_query_quant
        or layer.q_lora_rank != 1280
        or layer.head_dim != 512
        or layer.indexer is None
        or not layer.indexer.owns_k
        or layer.compressor is None
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 2
        or hidden.shape[1] != 5120
        or hidden.shape[0] not in PREFILL_ROWS
        or not hidden.is_contiguous()
        or positions.numel() != hidden.shape[0]
        or not layer.kv_norm.weight.is_contiguous()
    ):
        return False
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return False
    swa = metadata.get(layer.swa_cache_layer.prefix)
    if (
        swa is None
        or swa.pcp_partitioned
        or swa.num_decodes
        or swa.num_decode_tokens
        or swa.num_prefills * 4224 != hidden.shape[0]
        or swa.num_prefill_tokens != hidden.shape[0]
    ):
        return False
    params = channelwise(layer.fused_wqa_wkv, (1792, 5120))
    if params is None:
        return False
    k, w, s = params
    q, sc = k.quant_fp8(hidden, None, None)
    kv = k.apply_scaled_mm(
        A=q,
        B=w[1280:],
        As=sc,
        Bs=s[1280:],
        out_dtype=hidden.dtype,
        bias=None,
        output_shape=[hidden.shape[0], 512],
    )
    score = layer.compressor.fused_wkv_wgate(hidden)
    cache = layer.swa_cache_layer.kv_cache
    # The PPU KV-only op writes 584-byte records. Match the existing
    # V4.1 SWA writer for 528-byte MXFP8 and INT8 bindings.
    if (
        layer.kv_mxfp8
        and cache.dtype in (torch.uint8, torch.int8)
        and cache.ndim == 3
        and cache.shape[-1] == 528
    ):
        from .ops.latent_store import write_swa_kv

        write_swa_kv(
            _normalize(layer, kv),
            cache,
            swa.slot_mapping,
            positions,
            layer.rotary_emb.cos_sin_cache,
        )
    else:
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            _normalize(layer, kv),
            cache,
            swa.slot_mapping,
            positions,
            layer.rotary_emb.cos_sin_cache,
            layer.swa_cache_layer.block_size,
            layer._flashinfer_fp8_kv_scale
            if cache.dtype == torch.float8_e4m3fn
            else None,
            layer.kv_mxfp8,
        )
    latent = layer.compressor(score, positions)
    layer.compressor.insert_cache(latent, positions, layer.rotary_emb)
    layer.indexer._produce_k(latent, positions, layer.indexer_rotary_emb)
    return True
