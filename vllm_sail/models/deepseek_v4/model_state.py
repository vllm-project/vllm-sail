# SPDX-License-Identifier: Apache-2.0
"""MRV2 input preparation for the PPU DeepSeek V4 model."""

from typing import Any

from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class DeepseekV4ModelState(DefaultModelState):
    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        # The graph manager shares these inputs between eager warmup and capture.
        # The model uses the runtime graph mode to distinguish the two passes.
        return {
            **super().prepare_dummy_inputs(num_reqs, num_tokens),
            "is_graph_capture_input": True,
        }
