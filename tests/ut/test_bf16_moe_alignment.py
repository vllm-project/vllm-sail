# SPDX-License-Identifier: Apache-2.0
"""Check local BF16 expert shapes without importing device code."""

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function


@pytest.mark.parametrize(
    "module,cls",
    [
        ("deep_gemm_moe", "PPUDeepGemmExperts"),
        ("batched_deep_gemm_moe", "PPUBatchedDeepGemmExperts"),
    ],
)
@pytest.mark.parametrize(
    "v900,hidden,shard,weight,expected",
    [
        (True, 2560, 80, None, False),
        (True, 2560, 128, None, True),
        (True, 2576, 128, None, False),
        (False, 2560, 80, None, True),
        (True, 2560, 80, "quantized", True),
    ],
)
def test_local_gemm_alignment(module, cls, v900, hidden, shard, weight, expected):
    base = NS(is_supported_config=lambda *_: (True, None))
    root = "vllm_sail/model_executor/layers/fused_moe"
    namespace = {
        "mk": NS(FusedMoEExperts=base),
        "torch": NS(bfloat16="bf16"),
        "MoEActivation": NS(SWIGLUSTEP="swiglustep"),
        "is_ppu_17": lambda: v900,
    }
    function(f"{root}/deep_gemm_utils.py", "check_bf16_moe_alignment", namespace)
    check = function(
        f"{root}/experts/{module}.py", f"{cls}.is_supported_config", namespace
    )
    config = NS(
        activation="silu",
        in_dtype="bf16",
        hidden_dim=hidden,
        intermediate_size_per_partition=shard,
    )
    assert check(None, config, weight, None, None)[0] is expected
    base.is_supported_config = lambda *_: (False, "unsupported format")
    assert check(None, config, weight, None, None) == (False, "unsupported format")
