# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp PCP policy stays fail-closed without torch, vLLM or a device.

Covers :mod:`vllm_sail.models.qwen4_exp.pcp_policy`: the first-milestone
enablement gate (ported from upstream PR #70326, narrowed to native BF16),
the dummy-run token budget, the global-metadata key rule and the FA3 verdict
composition.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from vllm_sail.models.qwen4_exp.pcp_policy import (
    PCP_GLOBAL_METADATA_SUFFIX,
    PCP_REPLICATED_BACKENDS,
    QWEN4_EXP_PCP_ARCHITECTURES,
    fa3_pcp_reason,
    global_metadata_key,
    is_qwen4_max_pcp,
    num_tokens_for_dummy_run,
    qwen4_exp_pcp_unsupported_reason,
)

# The supported first milestone: PCP4+EP, eager, native BF16, text-only.
_SUPPORTED = dict(
    architecture="Qwen4ExpForCausalLM",
    pcp_size=4,
    tp_size=1,
    dp_size=1,
    dcp_size=1,
    cudagraph_mode="NONE",
    dtype="bfloat16",
    kv_cache_dtype="auto",
    indexer_kv_dtype="auto",
    quantization=None,
    speculative=False,
    enable_lora=False,
    multimodal=False,
    hisparse=False,
    dbo=False,
)


def test_supported_milestone_passes():
    assert qwen4_exp_pcp_unsupported_reason(**_SUPPORTED) is None


@pytest.mark.parametrize("architecture", QWEN4_EXP_PCP_ARCHITECTURES)
def test_both_architectures_pass(architecture):
    assert (
        qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, "architecture": architecture})
        is None
    )


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "bfloat16"])
def test_bf16_main_cache_spellings_pass(kv_cache_dtype):
    assert (
        qwen4_exp_pcp_unsupported_reason(
            **{**_SUPPORTED, "kv_cache_dtype": kv_cache_dtype}
        )
        is None
    )


def test_offline_fp8_quantization_passes():
    assert (
        qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, "quantization": "fp8"})
        is None
    )


@pytest.fixture
def max_config():
    return NS(
        model_config=NS(
            architecture="Qwen4ExpForConditionalGeneration",
            quantization="mxfp4",
            hf_text_config=NS(
                hidden_size=8192,
                num_hidden_layers=60,
                num_experts=768,
                num_attention_heads=64,
                num_key_value_heads=4,
                head_dim=256,
                linear_num_key_heads=16,
                linear_num_value_heads=128,
                split_ngram_parts=128,
                ple_embed_dim=8192,
                ple_layer_ids=[2],
            ),
        ),
        parallel_config=NS(
            prefill_context_parallel_size=8,
            pipeline_parallel_size=4,
            tensor_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
        ),
        engram_config=NS(
            cpu_offload=True,
            disk_offload=False,
            dp_shared_memory=False,
            peer_group_size=0,
            embedding_across_dp=False,
        ),
        kernel_config=NS(moe_backend="ppu_deep_gemm"),
    )


def test_max_requires_opt_in_and_keeps_common_guards(max_config):
    assert not is_qwen4_max_pcp(None, enabled=True)
    assert not is_qwen4_max_pcp(max_config, enabled=False)
    assert is_qwen4_max_pcp(max_config, enabled=True)
    args = dict(
        _SUPPORTED,
        architecture=max_config.model_config.architecture,
        pcp_size=8,
        quantization="mxfp4",
    )
    assert qwen4_exp_pcp_unsupported_reason(**args)
    args["max_mxfp4"] = True
    assert qwen4_exp_pcp_unsupported_reason(**args) is None
    for override in (
        {"pcp_size": 4},
        {"quantization": "awq"},
        {"indexer_kv_dtype": "fp8"},
        {"multimodal": True},
        {"speculative": True},
        {"cudagraph_mode": "FULL"},
    ):
        assert qwen4_exp_pcp_unsupported_reason(**(args | override))


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_config.quantization", "fp8"),
        ("model_config.architecture", "Qwen4ExpForCausalLM"),
        ("model_config.hf_text_config.num_experts", 256),
        ("model_config.hf_text_config.ple_layer_ids", [2, 33]),
        ("parallel_config.pipeline_parallel_size", 1),
        ("parallel_config.prefill_context_parallel_size", 4),
        ("parallel_config.tensor_parallel_size", 8),
        ("parallel_config.enable_expert_parallel", False),
        ("parallel_config.all2all_backend", "deepep_high_throughput"),
        ("kernel_config.moe_backend", "auto"),
        ("engram_config", None),
        ("engram_config.cpu_offload", False),
        ("engram_config.disk_offload", True),
        ("engram_config.dp_shared_memory", True),
        ("engram_config.embedding_across_dp", True),
        ("engram_config.peer_group_size", 2),
    ],
)
def test_max_opt_in_rejects_other_layouts(max_config, field, value):
    owner = max_config
    *parents, name = field.split(".")
    for parent in parents:
        owner = getattr(owner, parent)
    setattr(owner, name, value)
    assert not is_qwen4_max_pcp(max_config, enabled=True)


def test_max_profile_covers_mixed_short_and_long_requests():
    # Fifteen replicated 7-token requests plus a split 8087-token prefill.
    # The busiest rank owns two ceil(8087 / 16) chunks of the latter.
    budget = num_tokens_for_dummy_run(8192, 8, 16, replicate_short_queries=True)
    assert 15 * 7 + 2 * 506 <= budget < 8192
    assert num_tokens_for_dummy_run(7, 8, 1, replicate_short_queries=True) == 7


@pytest.mark.parametrize(
    "override,fragment",
    [
        ({"architecture": "DeepseekV4ForCausalLM"}, "Qwen4Exp"),
        ({"tp_size": 4}, "TP=1, DP=1 and DCP=1"),
        ({"dp_size": 2}, "TP=1, DP=1 and DCP=1"),
        ({"dcp_size": 2}, "TP=1, DP=1 and DCP=1"),
        ({"cudagraph_mode": "PIECEWISE"}, "cudagraph_mode=NONE"),
        ({"cudagraph_mode": "FULL_DECODE_ONLY"}, "cudagraph_mode=NONE"),
        ({"dtype": "float16"}, "BF16 weights"),
        ({"kv_cache_dtype": "fp8"}, "BF16 main KV cache"),
        ({"kv_cache_dtype": "fp8_e4m3"}, "BF16 main KV cache"),
        ({"indexer_kv_dtype": "fp8"}, "BF16 indexer cache"),
        ({"indexer_kv_dtype": "nvfp4"}, "BF16 indexer cache"),
        ({"quantization": "modelopt_fp4"}, "quantization scheme"),
        ({"quantization": "mxfp4"}, "quantization scheme"),
        ({"speculative": True}, "speculative"),
        ({"enable_lora": True}, "LoRA"),
        ({"multimodal": True}, "text-only"),
        ({"hisparse": True}, "HiSparse"),
        ({"dbo": True}, "dual batch overlap"),
    ],
)
def test_unsupported_combinations_fail_closed(override, fragment):
    reason = qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, **override})
    assert reason is not None
    assert fragment in reason


@pytest.mark.parametrize("pcp_size", [0, 1])
def test_gate_is_inert_without_pcp(pcp_size):
    # Even an otherwise unsupported config passes: without PCP the ordinary
    # TP/FP8 paths own the decision, not this gate.
    assert (
        qwen4_exp_pcp_unsupported_reason(
            **{
                **_SUPPORTED,
                "pcp_size": pcp_size,
                "tp_size": 4,
                "kv_cache_dtype": "fp8",
                "quantization": "fp8",
            }
        )
        is None
    )


def test_reason_names_the_offending_value():
    reason = qwen4_exp_pcp_unsupported_reason(**{**_SUPPORTED, "tp_size": 2})
    assert "TP=2" in reason


# ---------------------------------------------------------------------------
# num_tokens_for_dummy_run
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "budget,pcp,max_num_reqs,expected",
    [
        # ceil(8192/4) + 2*8 = 2064, well under the global budget.
        (8192, 4, 8, 2064),
        # Rounding up: ceil(8191/4) = 2048.
        (8191, 4, 8, 2064),
        # The per-request slack can exceed the budget on tiny runs; the
        # global budget stays the cap.
        (16, 4, 8, 16),
        # pcp=1 keeps the full budget (no PCP partitioning).
        (8192, 1, 8, 8192),
        (8192, 0, 8, 8192),
        # Larger world sizes shrink the local share further.
        (655360, 8, 256, 82432),
    ],
)
def test_dummy_run_budget(budget, pcp, max_num_reqs, expected):
    assert num_tokens_for_dummy_run(budget, pcp, max_num_reqs) == expected


def test_dummy_run_budget_matches_upstream_formula():
    import math

    for budget in (1, 7, 4096, 327680, 655360):
        for pcp in (2, 4, 8, 16):
            for reqs in (1, 8, 256):
                expected = min(budget, math.ceil(budget / pcp) + 2 * reqs)
                assert num_tokens_for_dummy_run(budget, pcp, reqs) == expected


# ---------------------------------------------------------------------------
# metadata key rule
# ---------------------------------------------------------------------------
def test_global_metadata_key():
    assert PCP_GLOBAL_METADATA_SUFFIX == ".pcp_global"
    assert (
        global_metadata_key("model.layers.3.self_attn")
        == "model.layers.3.self_attn.pcp_global"
    )


def test_replicated_backends_are_the_recurrent_pair():
    # GDN and PLE short-conv metadata replaces the local entry; every other
    # backend's global metadata lands under the suffix.
    assert PCP_REPLICATED_BACKENDS == {"GDN_ATTN", "PLE_SHORT_CONV_ATTN"}


# ---------------------------------------------------------------------------
# fa3_pcp_reason
# ---------------------------------------------------------------------------
def test_fa3_accepts_the_qwen4_exp_shape_under_pcp():
    # Qwen3.8-Flash-Next QSA: head dim 256, 32 query heads over 2 KV heads.
    assert fa3_pcp_reason(256, 32, 2, "auto") is None
    assert fa3_pcp_reason(256, 32, 2, "bfloat16") is None


@pytest.mark.parametrize(
    "args,fragment",
    [
        ((128, 32, 2, "auto"), "head dim"),
        ((256, 64, 1, "auto"), "query heads"),
        ((256, 32, 2, "fp8"), "BF16 main KV cache"),
    ],
)
def test_fa3_rejects_what_it_rejects_without_pcp(args, fragment):
    reason = fa3_pcp_reason(*args)
    assert reason is not None
    assert fragment in reason
