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


@pytest.mark.parametrize("dp", [32, 64])
def test_roles(dp):
    c = config()
    c.parallel_config.data_parallel_size = dp
    assert flash_role(c) == "verify"
    c.speculative_config.enable_adaptive_verification = True
    assert flash_role(c) is None
    c.speculative_config = None
    assert flash_role(c) is None
    c.parallel_config.data_parallel_size = 8
    assert flash_role(c) == "prefill"
    c.parallel_config.enable_eplb = True
    assert flash_role(c) is None


@pytest.mark.parametrize("dp", [1, 8, 16, 128])
def test_unsupported_verification_world(dp):
    c = config()
    c.parallel_config.data_parallel_size = dp
    assert flash_role(c) is None


@pytest.mark.parametrize(
    "group, field, value",
    [
        ("parallel_config", "enable_expert_parallel", False),
        ("parallel_config", "enable_eplb", True),
        ("parallel_config", "tensor_parallel_size", 2),
        ("speculative_config", "num_speculative_tokens", 2),
        ("speculative_config", "use_dspark", lambda: False),
    ],
)
def test_dp64_verification_guards(group, field, value):
    c = config()
    c.parallel_config.data_parallel_size = 64
    setattr(getattr(c, group), field, value)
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


@pytest.mark.parametrize("rows", [128, 256, 512, 1024, 2048])
def test_short_prefill_tail_only(rows):
    from vllm_sail.models.deepseek_v41.flash_dispatch import shared_schedule

    swa = NS(
        num_prefills=rows // 128,
        num_prefill_tokens=rows,
        num_decodes=0,
        num_decode_tokens=0,
    )
    assert shared_schedule("tail", rows, swa) == ("full" if rows <= 512 else None)
    swa.num_decodes = 1
    assert shared_schedule("tail", rows, swa) is None


@pytest.mark.parametrize("requests", [8, 16, 32, 64, 128, 256])
def test_three_row_draft_only(requests):
    from vllm_sail.models.deepseek_v41.flash_dispatch import shared_schedule

    swa = NS(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=requests,
        num_decode_tokens=3 * requests,
    )
    assert shared_schedule("draft", 3 * requests, swa) == (
        "full" if requests in (32, 64) else None
    )
    swa.num_prefills = 1
    assert shared_schedule("draft", 3 * requests, swa) is None


def test_early_up_excludes_padded_verification():
    from vllm_sail.models.deepseek_v41.flash_dispatch import shared_schedule

    swa = NS(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=256,
        num_decode_tokens=1024,
        pcp_partitioned=False,
        prefill_left_visible=None,
        prefill_right_visible=None,
    )
    assert shared_schedule("target", 1024, swa) == "up"
    swa.num_decodes = 255
    assert shared_schedule("target", 1024, swa) is None


@pytest.mark.parametrize(
    "slot,valid",
    [
        (0, False),
        (32, False),
        (64, False),
        (128, True),
        (192, False),
        (1024, True),
        (4224, True),
        (67584, True),
    ],
)
def test_packed_wire_selection_uses_common_slot(slot, valid):
    from vllm_sail.models.deepseek_v41.flash_dispatch import packed_slot

    table = NS(
        dp_size=8,
        tp_size=1,
        cpu_offload=True,
        dp_shared_memory=False,
        peer_rows=0,
        n_hash_cols=24,
        part_n_hash_cols=3,
        head_start=9,
        dim=256,
        _num_sms=80,
    )
    group = NS(world_size=8, rank_in_group=3)
    assert packed_slot(table, group, slot) == valid
    table.dp_shared_memory = True
    assert not packed_slot(table, group, slot)
