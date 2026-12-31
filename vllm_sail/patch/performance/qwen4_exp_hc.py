# SPDX-License-Identifier: Apache-2.0
"""Prefer a separate BF16 up projection for large Qwen4Exp HC batches on M890."""

import torch
from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

_upstream_up_gate_mix = hc.GatedResidual._up_gate_mix


@patch(
    "vllm.models.qwen4_exp.nvidia.hyperconnection",
    "GatedResidual._up_gate_mix",
    reason="M890 runs the large BF16 HC up projection faster through the linear backend.",
    remove_when="Upstream selects the split path on M890 or its fused kernel matches it.",
)
def _up_gate_mix(self, lowrank, xn):
    # M890 reports SM89, so upstream selects the SM8x Triton kernel. Keep
    # upstream dispatch below the smallest measured batch and for LoRA.
    up = self.input_mix_weight_up
    if (
        xn.shape[0] >= 512
        and self._use_hc_up_gate_mix_triton
        and self.hc_count == 4
        and isinstance(up, hc.ReplicatedLinear)
        and up.weight.shape == (32768, 1024)
        and up.weight.dtype == torch.bfloat16
        and current_platform.is_ppu()
        and current_platform.is_device_capability(89)
    ):
        return hc.hc_gate_mix(xn, up(lowrank), self.hc_count)
    return _upstream_up_gate_mix(self, lowrank, xn)
