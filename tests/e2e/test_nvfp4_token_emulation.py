# SPDX-License-Identifier: Apache-2.0
"""Numerical regression for per-token outer and per-block inner scales."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.parametrize("width", [16, 384, 1040])
def test_nvfp4_per_token_emulation(width):
    import torch

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm_sail.utils.deep_gemm import is_ppu_17

    if not is_ppu_17():
        pytest.skip("The per-token fallback targets V900")

    from vllm_sail.model_executor.layers.fused_moe.experts.nvfp4_emulation import (
        _quantize_input,
    )

    x = torch.randn(8, width, generator=torch.Generator().manual_seed(82))
    x = x.bfloat16()
    x[0].zero_()
    x[1, 0] = 2448
    x[1, 1] = 1020  # Scaled magnitude 2.5 rounds to even (2).
    x[2] = x[1] * (2.0**-16)
    x[3, :16].zero_()

    actual, unused = _quantize_input(
        A=x.cuda(),
        A_scale=None,
        quant_dtype="nvfp4",
        per_act_token_quant=False,
        quantization_emulation=True,
    )
    assert unused is None
    # Independent reference using the per-token scale and the E2M1 codebook.
    peak = x.float().abs().amax(dim=1).clamp_min(1e-12)
    outer = peak[:, None, None] * (1.0 / 2688.0)
    rows = x.float().view(len(x), -1, 16) / outer
    scale = rows.abs().amax(dim=-1, keepdim=True) * (1.0 / 6.0)
    scale = scale.clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn).float()
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    distance = ((rows / scale).abs().unsqueeze(-1) - grid).abs()
    lower = distance.argmin(dim=-1)
    upper = 7 - distance.flip(-1).argmin(dim=-1)
    code = torch.where(lower % 2 == 0, lower, upper)
    expected = (grid[code] * rows.sign() * scale * outer).view_as(x).bfloat16()
    assert expected[1, 1] == 816
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
