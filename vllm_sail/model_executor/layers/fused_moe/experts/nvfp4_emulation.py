# SPDX-License-Identifier: Apache-2.0
"""Preserve dynamic per-token outer scales in the NVFP4 Triton fallback."""

from types import ModuleType

import torch
from vllm.model_executor.layers.fused_moe.experts import nvfp4_emulation_moe
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _round_to_fp4,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.triton_utils import tl, triton

from vllm_sail.patch.bodies import bind_body

_Base = nvfp4_emulation_moe.Nvfp4QuantizationEmulationTritonExperts


@triton.jit
def _per_token_qdq(x, out, peak, K: tl.constexpr, TILE: tl.constexpr):
    # Follow the per-token recipe in vLLM's prepare_megamoe. A reciprocal
    # multiply can round a midpoint to the other side of an E2M1 bin.
    row = tl.program_id(0)
    token_scale = tl.maximum(tl.load(peak + row).to(tl.float32), 1.0e-12) * (
        1.0 / 2688.0
    )
    blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
    cols = blocks[:, None] * 16 + tl.arange(0, 16)[None, :]
    offset = row.to(tl.int64) * K + cols
    value = tl.load(x + offset, mask=cols < K, other=0.0).to(tl.float32)
    scaled = tl.div_rn(value, token_scale)
    block_scale = tl.max(tl.abs(scaled), axis=1) * (1.0 / 6.0)
    block_scale = tl.clamp(block_scale, 2.0**-9, 448.0).to(tl.float8e4nv)
    scale = block_scale.to(tl.float32)[:, None]
    rounded = _round_to_fp4(tl.div_rn(scaled, scale))
    tl.store(out + offset, rounded * scale * token_scale, mask=cols < K)


def _quantize_input(
    *, A, A_scale, quant_dtype, per_act_token_quant, quantization_emulation
):
    if quant_dtype != "nvfp4" or not quantization_emulation or per_act_token_quant:
        raise ValueError("Expected emulated NVFP4 activations")
    rows, width = A.shape
    if not A.is_contiguous() or width % 16 or not width:
        raise ValueError("NVFP4 needs contiguous rows of complete 16-element blocks")
    if not rows:
        return A, None
    # The checkpoint's activation scale is a placeholder for both projections.
    peak = A.abs().amax(dim=1)
    out = torch.empty_like(A)
    tile = min(64, triton.next_power_of_2(width // 16))
    _per_token_qdq[(rows, triton.cdiv(width // 16, tile))](A, out, peak, width, tile)
    return out, None


def _bind_apply():
    # The pinned apply() uses the same module-level helper for both GEMMs.
    # Bind a private copy so scalar-scale layers and other devices are untouched.
    provider = ModuleType(__name__)
    vars(provider).update(vars(nvfp4_emulation_moe))
    provider.moe_kernel_quantize_input = _quantize_input
    return bind_body(_Base.apply, provider)


class PerTokenNvfp4Experts(_Base):
    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return (weight_key, activation_key) == (kNvfp4Static, kNvfp4DynamicToken)

    apply = _bind_apply()
