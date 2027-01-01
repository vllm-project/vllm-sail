# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the Step5 pipeline receive buffer."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.parametrize("fp32_residual", [False, True])
@pytest.mark.parametrize("sequence_parallel,rows", [(False, 3), (True, 2)])
def test_step5_pipeline_preserves_residual_dtype(
    monkeypatch, fp32_residual, sequence_parallel, rows
):
    from types import SimpleNamespace

    import torch
    from vllm.platforms import current_platform

    import vllm_sail
    from vllm_sail.platform_utils import is_ppu

    if not is_ppu(current_platform):
        pytest.skip("Requires PPU")
    vllm_sail.register_out_of_tree()
    from vllm.models.step5.nvidia import model as step5

    # Three tokens split over two TP ranks require a padded receive row.
    monkeypatch.setattr(step5, "get_tensor_model_parallel_world_size", lambda: 2)
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        fp32_residual_connection=fp32_residual,
        use_sequence_parallel=sequence_parallel,
    )
    buffer = step5.Step5Model.make_empty_intermediate_tensors(
        model, 3, torch.bfloat16, torch.device("cuda")
    )["hidden_states"]
    assert buffer.shape == (rows, 8)
    assert buffer.dtype == (torch.float32 if fp32_residual else torch.bfloat16)
    sent = torch.full((rows, 8), 1.001, device="cuda", dtype=torch.float32)
    buffer.copy_(sent)
    torch.testing.assert_close(buffer, sent.to(buffer.dtype), atol=0, rtol=0)
