# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from vllm_sail.models.deepseek_v41.flash_dispatch import flash_role, verify_rows


def config():
    return NS(
        model_config=NS(
            hf_config=NS(
                model_type="deepseek_v41",
                hidden_size=5120,
                num_hidden_layers=40,
                n_routed_experts=384,
                num_experts_per_tok=6,
            )
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=32,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_dbo=False,
            enable_eplb=False,
        ),
        lora_config=None,
        speculative_config=NS(
            use_dspark=lambda: True,
            num_speculative_tokens=3,
            enable_adaptive_verification=False,
        ),
    )


def test_roles():
    c = config()
    assert flash_role(c) == "verify"
    c.speculative_config.enable_adaptive_verification = True
    assert flash_role(c) is None
    c.speculative_config = None
    assert flash_role(c) is None
    c.parallel_config.data_parallel_size = 8
    assert flash_role(c) == "prefill"
    c.parallel_config.enable_eplb = True
    assert flash_role(c) is None


@pytest.mark.parametrize("rows", [32, 64, 128, 256, 512, 1024])
def test_exact_verification_rows(rows):
    swa = NS(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=rows // 4,
        num_decode_tokens=rows,
        pcp_partitioned=False,
        prefill_left_visible=None,
        prefill_right_visible=None,
    )
    assert verify_rows(swa, rows)
    for change in (
        {"num_prefills": 1},
        {"num_prefill_tokens": 1},
        {"num_decodes": 1},
        {"num_decode_tokens": rows - 1},
        {"pcp_partitioned": True},
        {"prefill_left_visible": 0},
    ):
        assert not verify_rows(NS(**(vars(swa) | change)), rows)
    assert not verify_rows(swa, rows + 1)
