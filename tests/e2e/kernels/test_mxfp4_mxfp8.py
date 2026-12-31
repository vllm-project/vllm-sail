# SPDX-License-Identifier: Apache-2.0
"""Numerical coverage for native mixed MX grouped GEMM."""

import pytest

pytestmark = pytest.mark.ppu


def test_grouped_mxfp4_mxfp8():
    import torch

    from vllm_sail.utils.deep_gemm import (
        dg_has_renamed_entries,
        is_ppu_17,
        mxfp4_scales_to_ppu17_packed,
    )

    if not is_ppu_17() or not dg_has_renamed_entries():
        pytest.skip("Requires native MXFP4 with MXFP8 activations")

    from deep_gemm import preprocess_mxfp4_scales

    from vllm_sail.model_executor.layers.fused_moe.deep_gemm_utils import (
        deepgemm_moe_permute,
    )
    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        PPUDeepGemmExpertsMXFP4MXFP8,
    )

    # Both halves of each E2M1 byte encode +1 for expert 0 and -1 for
    # expert 1. Different scales per group catch accidental per-token casts.
    m, n, k = 256, 256, 256
    weight = torch.full((2, n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    weight[1].fill_(0xAA)
    exponents = torch.arange(k // 32) - 4
    scales = (127 - exponents).byte().expand(2, n, -1).contiguous().cuda()
    packed = mxfp4_scales_to_ppu17_packed(preprocess_mxfp4_scales(scales), weight)
    x = torch.exp2(exponents.float()).repeat_interleave(32).repeat(m, 1)
    x[::2] = 0
    x = x.bfloat16().cuda()
    ids = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(m // 2)
    # Route 128 rows to each expert through the production scatter. Testing
    # a single expert or only full tiles would hide cross-expert reads.
    experts = PPUDeepGemmExpertsMXFP4MXFP8
    routed, _, row_ids, inverse, _ = deepgemm_moe_permute(
        x,
        None,
        ids[:, None],
        2,
        None,
        None,
        is_block_wise_quant=False,
        row_alignment=experts._row_alignment(),
    )
    expected = torch.full((m, n), k, dtype=torch.bfloat16)
    expected[m // 2 :] *= -1
    expected[::2] = 0
    # The gate projection uses a separate buffer. The down projection
    # reclaims the input after quantization, so exercise that layout last.
    for out in (x.new_empty((routed.shape[0], n)), routed):
        experts._gemm(routed, weight, packed, out, row_ids)
        actual = out[inverse.flatten().long()]
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
