# SPDX-License-Identifier: Apache-2.0
"""Overlap the four-token shared MLP with routing on the DeepEP LL path.

The modular kernel normally starts the shared MLP during combine. On Zhenwu
M890 with SAIL SDK 2.3 this can leave its gate/up projection on the critical
path. Select the runner's existing auxiliary stream schedule instead. The
runner still owns both events, the single launch and the wait before addition.
"""

from __future__ import annotations

from vllm_sail import envs

_installed = False


def install() -> None:
    """Leave the original method untouched unless the worker opts in."""
    global _installed
    if _installed or not envs.VLLM_SAIL_EARLY_SHARED_EXPERTS:
        return

    import torch
    from vllm import envs as vllm_envs
    from vllm.logger import init_logger
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts,
        SharedExpertsOrder,
    )
    from vllm.platforms import current_platform

    from vllm_sail.patch.utils import patch

    logger = init_logger(__name__)
    original = SharedExperts._determine_shared_experts_order

    @patch(
        "vllm.model_executor.layers.fused_moe.runner.shared_experts",
        "SharedExperts._determine_shared_experts_order",
        reason="Avoid delaying the BF16 shared gate/up projection until DeepEP LL combine.",
        affected_versions="vLLM 0.34.0 with SAIL SDK 2.3",
        remove_when="The runner supports selecting early overlap for DeepEP LL on PPU.",
    )
    def _determine_shared_experts_order(
        self: SharedExperts, hidden_states: torch.Tensor
    ) -> SharedExpertsOrder:
        # Respect upstream overlap vetoes (including EPLB and sharded LoRA).
        order = original(self, hidden_states)
        if order != SharedExpertsOrder.MK_INTERNAL_OVERLAPPED:
            return order
        if (
            not current_platform.is_ppu()
            or self._stream is None
            or self.enable_dbo
            or hidden_states.shape != (4, 2560)
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device.type != "cuda"
            or hidden_states.device != self._stream.device
            or vllm_envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD < 4
            or envs.VLLM_DEEPEPLL_RECV_HOOK
        ):
            return order

        # Limit this to the measured shape and a local MLP. A second
        # collective on the auxiliary stream could change collective order.
        config = self._moe_config
        layer = self._layer
        if (
            config.moe_backend != "ppu_deep_gemm"
            or not config.use_deepep_ll_kernels
            or config.is_lora_enabled
            or config.is_sequence_parallel
            or (config.tp_size, config.dp_size, config.ep_size) != (1, 8, 8)
            or config.pcp_size != 1
            or config.num_experts != 512
            or config.experts_per_token != 10
            or config.hidden_dim != 2560
            or config.in_dtype != torch.bfloat16
            or type(layer).__name__ != "Qwen2MoeMLP"
        ):
            return order

        down = getattr(layer, "down_proj", None)
        up_weight = getattr(getattr(layer, "gate_up_proj", None), "weight", None)
        down_weight = getattr(down, "weight", None)
        if (
            getattr(down, "reduce_results", True)
            or up_weight is None
            or up_weight.shape != (1280, 2560)
            or up_weight.dtype != torch.bfloat16
            or down_weight is None
            or down_weight.shape != (2560, 640)
            or down_weight.dtype != torch.bfloat16
        ):
            return order

        logger.info_once("SAIL: shared experts before DeepEP routing (M=4)")
        return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED

    _installed = True
