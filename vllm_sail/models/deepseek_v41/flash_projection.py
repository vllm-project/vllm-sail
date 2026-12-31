# SPDX-License-Identifier: Apache-2.0
"""Channelwise Flash projections for Zhenwu M890."""

import torch
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)

from vllm_sail.model_executor.kernels.linear.scaled_mm.ppu import (
    PPUDeepGemmFP8ScaledMMLinearKernel,
)


def channelwise(linear, shape):
    if linear.bias is not None:
        return None
    for owner in (
        getattr(linear, "scheme", None),
        getattr(linear, "quant_method", None),
        linear,
    ):
        kernel = getattr(owner, "fp8_linear", None)
        if kernel is not None:
            break
    if (
        type(kernel) is not PPUDeepGemmFP8ScaledMMLinearKernel
        or kernel.input_quant_key() != kFp8DynamicTokenSym
    ):
        return None
    weight, scale, fixed, upper = kernel._get_layer_params(linear)
    if (
        fixed is not None
        or upper is not None
        or scale is None
        or weight.shape != shape
        or scale.shape not in ((shape[0],), (shape[0], 1))
        or weight.dtype != torch.float8_e4m3fn
        or scale.dtype != torch.float32
        or weight.device != scale.device
        or not weight.is_contiguous()
        or not scale.is_contiguous()
    ):
        return None
    return kernel, weight, scale.view(-1, 1)
