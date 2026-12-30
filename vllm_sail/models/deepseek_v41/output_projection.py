# SPDX-License-Identifier: Apache-2.0
"""Fused WO-A/WO-B with a fixed output address."""

import torch

from .flash_projection import channelwise


def wv_parameters(layer):
    from .deep_gemm_abi import output_projection

    if (
        not layer._uses_channelwise_o_proj
        or layer.use_pcp
        or layer.gemm_rs is not None
        # v41f_wv_o_proj requires these fixed weight tiles even for dynamic M.
        or layer.n_local_groups != 8
        or layer.n_wv_group != 8
        or layer.o_lora_rank != 1024
        or layer.wo_a.bias is not None
        or layer.wo_a.weight.numel() != 8 * 1024 * 4096
        or layer.wo_a.weight_scale.numel() != 8 * 1024
        or layer.wo_a.weight.dtype != torch.float8_e4m3fn
        or layer.wo_a.weight_scale.dtype != torch.float32
        or layer.wo_a.weight_scale.device != layer.wo_a.weight.device
        or not layer.wo_a.weight.is_contiguous()
        or not layer.wo_a.weight_scale.is_contiguous()
    ):
        return None
    b = channelwise(layer.wo_b, (5120, 8192))
    if not b or layer.wo_a.weight.device != b[1].device:
        return None
    op = output_projection()
    if op is None:
        return None
    a = (
        layer.wo_a.weight.view(8, 1024, 4096),
        layer.wo_a.weight_scale.view(8, 1024, 1),
    )
    return op, a, (b[1], b[2])


def project_output(layer, data, scale, out):
    """Always fill the same output buffer, including on layout fallback."""
    rows = out.shape[0]
    op, a, b = layer._sail_wv
    if (
        data.shape == (rows, 8, 4096)
        and scale.shape == (rows, 8, 1)
        and data.dtype == torch.float8_e4m3fn
        and scale.dtype == torch.float32
        and data.is_contiguous()
        and scale.is_contiguous()
    ):
        op((data, scale), a, b, out)
        return
    intermediate = out.new_empty((rows, 8, 1024))
    layer._channelwise_wo_a_into(data, scale, intermediate)
    out.copy_(layer._wo_b_proj(intermediate.flatten(1)))
