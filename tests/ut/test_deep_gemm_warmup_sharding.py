# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM warmup coverage and rank-cache tests without runtime dependencies."""

import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def warmup(monkeypatch):
    def stub(name, symbols="", **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(dict.fromkeys(symbols.split(), object()), **attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub(
        "torch",
        Size=tuple,
        Tensor=object,
        device=object,
        nn=types.SimpleNamespace(Module=object),
    )
    stub("tqdm", tqdm=object)
    stub("vllm")
    stub("vllm.envs")
    stub(
        "vllm.distributed.parallel_state",
        "get_dp_group get_node_count get_world_group is_global_first_rank",
    )
    stub("vllm.logger", init_logger=logging.getLogger)
    stub("vllm.model_executor.layers.fused_moe", "MoERunner")
    stub("vllm.model_executor.layers.fused_moe.deep_gemm_utils", "compute_aligned_M")
    stub("vllm.model_executor.layers.linear", "LinearBase UnquantizedLinearMethod")
    stub(
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
        "CompressedTensorsLinearMethod",
    )
    stub("vllm.model_executor.layers.quantization.fp8", "Fp8LinearMethod")
    stub("vllm.platforms", "current_platform")
    stub("vllm.tracing", instrument=lambda *args, **kwargs: lambda fn: fn)
    stub("vllm.utils.import_utils", "has_deep_gemm")
    stub("vllm.utils.math_utils", "cdiv")
    stub("vllm.utils.platform_utils", "num_compute_units")
    stub("vllm_sail")
    stub("vllm_sail.envs")
    stub(
        "vllm_sail.model_executor.layers.fused_moe.deep_gemm_utils", "compute_aligned_M"
    )
    stub(
        "vllm_sail.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe",
        "PPUBatchedDeepGemmExperts PPUBatchedDeepGemmExpertsMXFP4 "
        "PPUBatchedDeepGemmExpertsMXFP4W4A8",
    )
    stub(
        "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_moe",
        "PPUDeepGemmExperts PPUDeepGemmExpertsMXFP4 PPUDeepGemmExpertsMXFP4W4A8",
    )
    stub(
        "vllm_sail.utils.deep_gemm",
        """
        bf16_gemm_nt fp4_m_grouped_gemm_nt_masked fp8_fp4_m_grouped_gemm_nt_masked
        fp8_gemm_nt get_compile_mode get_deep_gemm_config
        get_mk_alignment_for_contiguous_layout int8_gemm_nt is_ppu_15
        m_grouped_bf16_gemm_nt_nopad m_grouped_fp4_gemm_nt_nopad m_grouped_fp8_fp4_gemm_nt_nopad
        m_grouped_fp8_gemm_nt_nopad m_grouped_int8_gemm_nt_nopad
        m_grouped_w4a16_gemm_nt_nopad set_compile_mode w4a16_m_grouped_gemm_nt_masked
        """,
    )
    path = (
        Path(__file__).parents[2]
        / "vllm_sail/model_executor/warmup/deep_gemm_warmup.py"
    )
    spec = importlib.util.spec_from_file_location("_test_deep_gemm_warmup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("n_items", "world_size"),
    [(0, 8), (1, 8), (3, 8), (8, 8), (15, 8), (19, 8), (5, 4)],
)
def test_shards_cover_all_values_in_order(warmup, monkeypatch, n_items, world_size):
    m_values = list(range(1, n_items + 1))
    shards = []
    for rank in range(world_size):
        monkeypatch.setattr(
            warmup, "_get_local_rank_and_size", lambda r=rank: (r, world_size)
        )
        shards.append(warmup._shard_m_values_chunked(m_values))

    assert [m for shard in shards for m in shard] == m_values
    sizes = [len(shard) for shard in shards]
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize(
    ("m_values", "rank_info"),
    [([1, 2], (0, 1)), ([], (0, 8)), ([1, 2], (-1, 8)), ([1, 2], (8, 8))],
)
def test_sharding_returns_input_unchanged(warmup, monkeypatch, m_values, rank_info):
    monkeypatch.setattr(warmup, "_get_local_rank_and_size", lambda: rank_info)
    assert warmup._shard_m_values_chunked(m_values) is m_values


@pytest.mark.parametrize(
    ("world_size", "node_count", "local_rank", "expected_cache"),
    [
        (16, 2, 5, (5, 8)),
        (10, 4, 0, None),
        (16, 0, 0, None),
        (16, -2, 0, None),
        (0, 2, 0, None),
        (-16, 2, 0, None),
        (16, 2, -1, None),
        (16, 2, 8, None),
        (16, 2, None, None),
        (16, 2, 5.0, None),
        (16.0, 2, 5, None),
        (16, 2.0, 5, None),
    ],
)
def test_local_rank_only_caches_valid_layout(
    warmup, monkeypatch, world_size, node_count, local_rank, expected_cache
):
    world = types.SimpleNamespace(world_size=world_size, local_rank=local_rank)
    monkeypatch.setattr(warmup, "get_world_group", lambda: world)
    monkeypatch.setattr(warmup, "get_node_count", lambda: node_count)

    assert warmup._get_local_rank_and_size() == (expected_cache or (0, 1))
    assert warmup._LOCAL_RANK_INFO == expected_cache


def test_local_rank_recovers_after_distributed_init(warmup, monkeypatch):
    def uninitialized():
        raise RuntimeError("distributed not initialized")

    monkeypatch.setattr(warmup, "get_world_group", uninitialized)
    assert warmup._get_local_rank_and_size() == (0, 1)
    assert warmup._LOCAL_RANK_INFO is None

    world = types.SimpleNamespace(world_size=16, local_rank=3)
    monkeypatch.setattr(warmup, "get_world_group", lambda: world)
    monkeypatch.setattr(warmup, "get_node_count", lambda: 2)
    assert warmup._get_local_rank_and_size() == (3, 8)
    assert warmup._LOCAL_RANK_INFO == (3, 8)

    monkeypatch.setattr(warmup, "get_world_group", uninitialized)
    assert warmup._get_local_rank_and_size() == (3, 8)
