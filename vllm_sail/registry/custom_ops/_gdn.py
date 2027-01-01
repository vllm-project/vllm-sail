# SPDX-License-Identifier: Apache-2.0
"""Select PPU GDN decode before upstream chooses a fused execution path."""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn import (
    OlmoHybridGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    ChunkGatedDeltaRule,
    QwenGatedDeltaNetAttention,
)
from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.attention.gdn_decode import (
    has_fused_gdn_kernel,
    resolve_gdn_decode_backend,
)
from vllm_sail.patch.enhancement.attention import gdn
from vllm_sail.platform_utils import is_ppu

logger = init_logger(__name__)


def _pla_unsupported_reason(layer):
    if layer.beta_scale != 1.0:
        return "PLA decode requires unscaled beta"
    if layer.head_k_dim != 128 or layer.head_v_dim != 128:
        return "PLA decode requires K=V=128"
    if layer.model_config.dtype not in (torch.float16, torch.bfloat16):
        return (
            "PLA decode requires float16 or bfloat16 QKV activations, "
            f"got {layer.model_config.dtype}"
        )
    # PLA accumulates the recurrence in FP32 for either SSM state dtype.
    if layer.get_state_dtype()[1] not in (torch.float32, torch.bfloat16):
        return "PLA decode requires float32 or bfloat16 SSM state"
    from vllm_sail.attention.pla_decode import (
        get_sail_cuda_pla_k_last,
        get_sail_cuda_pla_k_last_packed,
    )

    try:
        if (
            get_sail_cuda_pla_k_last() is not None
            and get_sail_cuda_pla_k_last_packed() is not None
        ):
            return None
    except ImportError as exc:
        return str(exc)
    return "PLA decode kernels are unavailable; install a compatible PLA library"


@ChunkGatedDeltaRule.register_oot
class PPUChunkGatedDeltaRule(ChunkGatedDeltaRule):
    __init__ = gdn.chunk_gated_delta_rule_init
    forward_pla = gdn.forward_pla


@QwenGatedDeltaNetAttention.register_oot
class PPUQwenGatedDeltaNetAttention(QwenGatedDeltaNetAttention):
    _warmup_prefill_kernels = gdn._warmup_prefill_kernels

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not is_ppu(current_platform):
            return
        requested = self.gdn_decode_kernel
        # Upstream __init__ has already validated an explicit CUDA request. Avoid
        # optional PLA imports for cuda/triton or a legacy opt-out.
        use_pla = envs.VLLM_SAIL_USE_PLA
        pla_reason = "PLA disabled by VLLM_SAIL_USE_PLA"
        if requested == "pla" or (requested == "auto" and use_pla):
            pla_reason = _pla_unsupported_reason(self)
        cuda_reason = None
        if requested == "auto":
            vllm_config = kwargs.get("vllm_config", args[1] if len(args) > 1 else None)
            cuda_reason = self._fused_gdn_decode_unsupported_reason(vllm_config)
        choice = resolve_gdn_decode_backend(
            requested, use_pla=use_pla, pla_reason=pla_reason, cuda_reason=cuda_reason
        )
        self.gdn_decode_kernel = choice.active
        self.enable_fused_gdn_spec_decode = (
            choice.active == "cuda" and self.speculative_config is not None
        )
        logger.info_once(
            "PPU GDN decode: requested=%s, active=%s, fallback_reason=%s",
            choice.requested,
            choice.active,
            choice.reason,
        )

    def _fused_gdn_decode_unsupported_reason(self, vllm_config):
        if is_ppu(current_platform) and not has_fused_gdn_kernel():
            return "_C::fused_gdn_decode_post_conv_mtp has no CUDA implementation (a schema or stub does not provide one)"
        return super()._fused_gdn_decode_unsupported_reason(vllm_config)

    def _can_use_fused_gdn_mtp_decode(self, attn_metadata):
        if is_ppu(current_platform) and not has_fused_gdn_kernel():
            return False
        return super()._can_use_fused_gdn_mtp_decode(attn_metadata)


# OOT lookup is by exact class name. OLMo calls super() to initialize its
# Qwen base, so keep its projection overrides ahead of the PPU Qwen layer.
@OlmoHybridGatedDeltaNetAttention.register_oot
class PPUOlmoHybridGatedDeltaNetAttention(
    OlmoHybridGatedDeltaNetAttention, PPUQwenGatedDeltaNetAttention
):
    """Apply the same decode choices and prefill warmup to OLMo Hybrid."""
