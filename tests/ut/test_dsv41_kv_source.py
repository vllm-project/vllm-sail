# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.source import function


def _source():
    return NS(
        layer_id=20,
        _sail_replay_start=20,
        _decoder_replay=object(),
        use_pcp=False,
        shard_fused_wqa_wkv=False,
        _can_fuse_query_quant=False,
        q_lora_rank=1280,
        head_dim=512,
        indexer=Mock(owns_k=True),
        compressor=Mock(),
        kv_norm=NS(weight=NS(is_contiguous=lambda: True)),
    )


def _writer(torch, **helpers):
    return function(
        "vllm_sail/models/deepseek_v41/replay_kv.py",
        "write_replay_kv",
        dict(__package__="vllm_sail.models.deepseek_v41", torch=torch, **helpers),
    )


def test_partial_source_write_falls_back_before_gemm(modules):
    modules("vllm.forward_context", get_forward_context=lambda: NS(attn_metadata=None))
    writer = _writer(NS(bfloat16="bf16"))
    layer = _source()
    x = NS(dtype="bf16", ndim=2, shape=(4224, 5120), is_contiguous=lambda: True)
    assert not writer(layer, x, NS(numel=lambda: 4224))
    x.shape = (4223, 5120)
    assert not writer(layer, x, NS(numel=lambda: 4223))


@pytest.mark.parametrize("dtype,width", [("uint8", 528), ("int8", 528), ("uint8", 584)])
def test_replay_kv_selects_swa_record_writer(modules, dtype, width):
    swa = NS(
        pcp_partitioned=False,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=4224,
        slot_mapping=object(),
    )
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: NS(attn_metadata={"swa": swa}),
    )
    store = Mock()
    modules("vllm_sail.models.deepseek_v41.ops.latent_store", write_swa_kv=store)
    torch = Mock(bfloat16="bf16", uint8="uint8", int8="int8")
    fused = torch.ops._C.fused_deepseek_v4_kv_rope_insert
    layer = _source()
    layer.kv_mxfp8 = width == 528
    cache = NS(dtype=dtype, ndim=3, shape=(8, 128, width))
    layer.swa_cache_layer = NS(prefix="swa", kv_cache=cache, block_size=128)
    layer.rotary_emb = NS(cos_sin_cache=object())
    layer.indexer_rotary_emb = layer.fused_wqa_wkv = object()
    kernel = Mock()
    kernel.quant_fp8.return_value = (object(), object())
    norm = Mock()
    writer = _writer(
        torch,
        channelwise=lambda *args: (kernel, range(1792), range(1792)),
        _normalize=norm,
    )
    x = NS(dtype="bf16", ndim=2, shape=(4224, 5120), is_contiguous=lambda: True)
    positions = NS(numel=lambda: 4224)
    assert writer(layer, x, positions)
    if width == 528:
        store.assert_called_once_with(
            norm.return_value,
            cache,
            swa.slot_mapping,
            positions,
            layer.rotary_emb.cos_sin_cache,
        )
        fused.assert_not_called()
    else:
        store.assert_not_called()
        fused.assert_called_once()
    layer.compressor.insert_cache.assert_called_once()
    layer.indexer._produce_k.assert_called_once()
