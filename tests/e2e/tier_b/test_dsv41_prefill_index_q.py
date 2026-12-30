# SPDX-License-Identifier: Apache-2.0
import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("n", [1, 2, 63, 128, 4096])
def test_index_q_packing_matches_upstream(n):
    import torch
    from vllm.models.deepseek_v41.attention import fused_indexer_q_rope_quant

    from tests.e2e.tier_b._dsv41_index_q_candidate import vector
    from vllm_sail.models.deepseek_v41 import prefill_index_block, prefill_index_pair

    kw = dict(device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(n, device="cuda", dtype=torch.int64)
    q = torch.randn(n, 32, 128, **kw)
    q[0].zero_()
    phase = torch.randn(n, 32, device="cuda")
    cache = torch.cat((phase.cos(), phase.sin()), dim=1)
    weights = torch.randn(n, 32, **kw)
    args = (positions, q, cache, weights, 0.125, 32**-0.5)
    expected = fused_indexer_q_rope_quant(
        *args, use_fp4=True, weights_out_dtype=q.dtype
    )
    outputs = [
        prefill_index_pair.run(torch, *args, q.dtype),
        vector(*args, q.dtype, heads=2, warps=1),
    ]
    if n % 2 == 0:
        outputs.append(prefill_index_block.run(torch, *args, q.dtype, "full"))
    for (payload, scales), folded in outputs:
        assert torch.equal(payload.view(torch.uint8), expected[0][0].view(torch.uint8))
        assert torch.equal(scales.view(torch.uint8), expected[0][1].view(torch.uint8))
        assert torch.equal(folded, expected[1])
