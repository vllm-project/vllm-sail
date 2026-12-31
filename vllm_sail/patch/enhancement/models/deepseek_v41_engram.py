# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preserve V4.1 Engram lookup semantics for PPU FP32 per-row scales."""

import re
from functools import cache

import torch
from vllm.config import get_current_vllm_config
from vllm.platforms import current_platform

from vllm_sail.models.deepseek_v41.config import int8_w8a8_enabled
from vllm_sail.patch.utils import PATCH_MARKER, patch
from vllm_sail.platform_utils import is_ppu

_FACTORY = "vllm.models.deepseek_v41.common.engram"


@patch(
    _FACTORY,
    "Engram._create_embedding",
    reason="Select FP32 row-scale storage for channelwise Engram while reusing CUDA offload and prefetch.",
    remove_when="The Engram embedding factory exposes quantization-aware backend registration.",
)
def _create_embedding(self, layout, layer_hash_index):
    vllm_config = get_current_vllm_config()
    quant = (
        getattr(vllm_config.model_config.hf_config, "quantization_config", None) or {}
    )
    name = f"layers.{layout.layer_ids[layer_hash_index]}.engram.embed"
    if is_ppu(current_platform):
        # INT8 reuses the decision DeepseekV41ForCausalLM published before
        # building layers, unless the checkpoint kept this table in MXFP8;
        # FP8 channelwise tables are listed per layer.
        int8 = int8_w8a8_enabled() and _checkpoint_table_dtype(
            vllm_config.model_config, name
        ) in (None, "I8")
        if int8 or name in (quant.get("fp8_channelwise_layers") or []):
            from vllm_sail.models.deepseek_v41.engram import ChannelwiseEngramEmbedding

            # Standalone model construction can bypass WorkerWrapperBase.
            # The upstream lookup interprets FP32 row scales as exponent bytes.
            current_platform.register_triton_kernel_overrides()
            config = vllm_config.engram_config
            # FP8 channelwise keeps the defaults: E4M3 values, no THP packing.
            int8_storage = (
                dict(use_thp=config.use_thp, weight_dtype=torch.int8) if int8 else {}
            )
            return ChannelwiseEngramEmbedding(
                layout.num_embeddings[layer_hash_index], layout.head_dim,
                tuple(size for order in layout.primes[layer_hash_index] for size in order),
                cpu_offload=config.cpu_offload, dp_shared_memory=bool(config.dp_shared_memory),
                **int8_storage,
            )
    original = getattr(_create_embedding, PATCH_MARKER)[f"{_FACTORY}.Engram._create_embedding"]
    return original(self, layout, layer_hash_index)


_ENGRAM_TABLE = re.compile(r"(layers\.\d+\.engram\.embed)\.weight$")


@cache
def _checkpoint_table_dtypes(model, revision):
    """Safetensors dtypes of the Engram tables, read from headers only."""
    from vllm.transformers_utils.config import get_safetensors_params_metadata

    metadata = get_safetensors_params_metadata(model, revision=revision)
    return {
        match[1]: info.get("dtype")
        for key, info in metadata.items()
        if (match := _ENGRAM_TABLE.search(key))
    }


def _checkpoint_table_dtype(model_config, name):
    """W8A8 exports may keep Engram in MXFP8; None when headers are unavailable."""
    return _checkpoint_table_dtypes(model_config.model, model_config.revision).get(name)


@patch(
    "vllm.models.deepseek_v41.common.engram", "ParallelEngramEmbedding.lookup",
    reason="PPU Engram uses INT8/FP32 lookup or software E4M3 decoding without changing upstream offload and prefetch.",
    remove_when="Upstream Engram lookup supports PPU software E4M3 and INT8 per-row scales.",
)
def lookup(self, indices, out, background=False):
    if is_ppu(current_platform):
        # INT8 tables exist only when the construction-time W8A8 factory chose
        # ChannelwiseEngramEmbedding(weight_dtype=int8); no runtime config query.
        if getattr(self, "weight_dtype", None) == torch.int8 or (
            self.weight.dtype != torch.int8
            and current_platform.is_device_capability((8, 0))
            and not getattr(self, "peer_rows", 0)
            and out.dtype == torch.bfloat16
        ):
            from vllm_sail.models.deepseek_v41.ops.engram_lookup import lookup as ppu_lookup

            return ppu_lookup(self, indices, out, background)
    original = getattr(lookup, PATCH_MARKER)[
        "vllm.models.deepseek_v41.common.engram.ParallelEngramEmbedding.lookup"
    ]
    return original(self, indices, out, background)


@patch(
    _FACTORY,
    reason="Serialize large M890 host lookups before decoder compute.",
    remove_when="Upstream provides an M890 inline lookup threshold.",
)
@cache
def _engram_lookup_thresholds(device):
    original = getattr(_engram_lookup_thresholds, PATCH_MARKER)[
        f"{_FACTORY}._engram_lookup_thresholds"
    ]
    sort_rows, inline_tokens = original(device)
    # The tensor's visible CUDA ordinal can differ from vLLM's logical ID.
    if is_ppu(current_platform) and "M890" in torch.cuda.get_device_name(device):
        return sort_rows, 4096
    return sort_rows, inline_tokens
