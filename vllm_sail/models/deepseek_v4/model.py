# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PPU-specific DeepSeek V4 model.

Inherits from the NVIDIA implementation and configures weight mapping
to support PPU-specific quantization schemes (INT8/INT4 channelwise,
FP8 channelwise dense + FP4 MoE mixed-precision).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.deepseek_v4.nvidia.model import (
    DeepseekV4ForCausalLM as NvidiaDeepseekV4ForCausalLM,
)
from vllm.platforms import current_platform

from vllm_sail.models.deepseek_v4.indexer import graph_warmup

if TYPE_CHECKING:
    import torch
    from vllm.sequence import IntermediateTensors

    from vllm_sail.models.deepseek_v4.model_state import DeepseekV4ModelState


def _make_deepseek_v4_weights_mapper(
    expert_dtype: str,
    fp8_channelwise_layers: list[str] | None = None,
) -> WeightsMapper:
    """Fork's extended mapper (upstream lacks the int8/int4 branches).

    INT8/INT4 checkpoints store scales that must land on ``weight_scale``
    (no ``_inv`` suffix); the upstream mapper would send them to
    ``weight_scale_inv`` and weight loading dies with a KeyError.
    """
    if expert_dtype == "fp4":
        if fp8_channelwise_layers:
            # Mixed-precision checkpoint (mxfp4 MoE + fp8 channelwise dense):
            # both register ``weight_scale`` (no ``_inv`` suffix).
            scale_regex: dict[re.Pattern, str] = {
                re.compile(r"\.scale$"): ".weight_scale",
            }
        else:
            # MXFP4 experts register ``w{1,2,3}_weight_scale``; FP8 linear and
            # shared experts register ``weight_scale_inv``.
            scale_regex = {
                re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): (r"\1.weight_scale"),
                re.compile(r"\.scale$"): ".weight_scale_inv",
            }
    elif expert_dtype == "fp8":
        scale_regex = {
            re.compile(r"\.scale$"): ".weight_scale_inv",
        }
    elif expert_dtype in ("int8", "int4"):
        scale_regex = {
            re.compile(r"\.scale$"): ".weight_scale",
        }
    else:
        raise ValueError(f"Invalid expert_dtype: {expert_dtype}")
    return WeightsMapper(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "hc_head": "model.hc_head",
            "mtp.": "model.mtp.",
        },
        orig_to_new_regex=scale_regex,
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            # Draft weights are loaded separately by the MTP/DSpark model.
            "mtp.": None,
        },
    )


class DeepseekV4ForCausalLM(NvidiaDeepseekV4ForCausalLM):
    """PPU-specific DeepSeek V4 model.

    Differences from NVIDIA version:
    1. Adds packed_modules_mapping for fused weight loading
    2. Detects fp8_channelwise_layers and int8/int4 expert_dtype for mapper
    """

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        expert_dtype = getattr(config, "expert_dtype", "fp4")

        # Detect fp8 channelwise layers from quantization config
        fp8_channelwise_layers: list[str] = []
        quant_cfg = getattr(config, "quantization_config", {}) or {}
        fp8_channelwise_layers = quant_cfg.get("fp8_channelwise_layers", []) or []

        # Detect full channelwise model → use int8 mapper
        is_full_channelwise = False
        quant_config = getattr(vllm_config, "quant_config", None)
        target_scheme_map = getattr(quant_config, "target_scheme_map", None)
        if target_scheme_map:
            for scheme_dict in target_scheme_map.values():
                weights_args = scheme_dict.get("weights")
                strategy = getattr(weights_args, "strategy", None)
                if strategy is not None and "channel" in str(strategy).lower():
                    is_full_channelwise = True
                    break

        # Select the mapper now, but install it on this instance only after the
        # NVIDIA initializer. Mutating ``self.__class__`` leaks one model's
        # quantization scheme into later instances in the same process.
        selected_mapper = None
        if is_full_channelwise:
            selected_mapper = _make_deepseek_v4_weights_mapper("int8")
        elif expert_dtype != "fp4" or fp8_channelwise_layers:
            selected_mapper = _make_deepseek_v4_weights_mapper(
                expert_dtype,
                fp8_channelwise_layers=(
                    fp8_channelwise_layers if expert_dtype == "fp4" else None
                ),
            )

        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if selected_mapper is not None:
            self.hf_to_vllm_mapper = selected_mapper

    @staticmethod
    def get_model_state_cls() -> type[DeepseekV4ModelState]:
        from vllm_sail.models.deepseek_v4.model_state import DeepseekV4ModelState

        return DeepseekV4ModelState

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        *,
        is_graph_capture_input: bool = False,
    ) -> torch.Tensor | IntermediateTensors:
        forward = super().forward
        if (
            not is_graph_capture_input
            or not current_platform.is_ppu()
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
        ):
            return forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        with graph_warmup():
            return forward(input_ids, positions, intermediate_tensors, inputs_embeds)
