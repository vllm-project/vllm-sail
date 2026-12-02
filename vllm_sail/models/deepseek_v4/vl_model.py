# SPDX-License-Identifier: Apache-2.0
"""Forward the MRV2 capture marker through the DeepSeek V4 VL wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.models.deepseek_v4.common.vl_model import (
    DeepseekV4ForConditionalGeneration as UpstreamDeepseekV4ForConditionalGeneration,
)

if TYPE_CHECKING:
    import torch
    from vllm.sequence import IntermediateTensors

    from vllm_sail.models.deepseek_v4.model_state import DeepseekV4ModelState


class DeepseekV4ForConditionalGeneration(UpstreamDeepseekV4ForConditionalGeneration):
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
        **kwargs,
    ) -> torch.Tensor:
        if is_graph_capture_input:
            return self.language_model(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                is_graph_capture_input=True,
            )
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
