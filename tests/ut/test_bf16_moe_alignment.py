# SPDX-License-Identifier: Apache-2.0
"""Check local BF16 expert shapes without importing device code."""

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

MOE = "vllm_sail/model_executor/layers/fused_moe"


@pytest.mark.parametrize(
    "module,expert",
    [
        ("deep_gemm_moe", "PPUDeepGemmExperts"),
        ("batched_deep_gemm_moe", "PPUBatchedDeepGemmExperts"),
    ],
)
@pytest.mark.parametrize(
    "v900,hidden,shard,dtype,weight,activation,expected",
    [
        (True, 2560, 80, "bf16", None, None, False),
        (True, 2560, 128, "bf16", None, None, True),
        (True, 2576, 128, "bf16", None, None, False),
        (False, 2560, 80, "bf16", None, None, True),
        (True, 2560, 80, "fp16", None, None, True),
        (True, 2560, 80, "bf16", "quantized", None, True),
        (True, 2560, 80, "bf16", None, "quantized", True),
    ],
)
def test_local_gemm_alignment(
    module, expert, v900, hidden, shard, dtype, weight, activation, expected
):
    base = NS(is_supported_config=lambda *_: (True, None))
    support = function(
        f"{MOE}/deep_gemm_utils.py",
        "is_deep_gemm_moe_supported_config",
        {
            "mk": NS(FusedMoEExperts=base),
            "torch": NS(bfloat16="bf16"),
            "is_ppu_17": lambda: v900,
        },
    )
    check = function(
        f"{MOE}/experts/{module}.py",
        f"{expert}.is_supported_config",
        {"is_deep_gemm_moe_supported_config": support},
    )
    config = NS(
        in_dtype=dtype, hidden_dim=hidden, intermediate_size_per_partition=shard
    )
    args = (expert, config, weight, activation, None)
    assert check(*args)[0] is expected
    base.is_supported_config = lambda *_: (False, "unsupported format")
    assert check(*args) == (False, "unsupported format")
