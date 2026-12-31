# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function


@pytest.mark.parametrize("lane", ["full", "replay", "unknown"])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 64, 128])
def test_block_requires_full_pairs(lane, n):
    t = NS(bfloat16="bf16", float32="fp32", int32="i32", int64="i64")

    def tensor(shape, dtype):
        return NS(
            shape=shape,
            ndim=len(shape),
            dtype=dtype,
            device=0,
            is_cuda=True,
            is_contiguous=lambda: True,
            data_ptr=lambda: 16,
        )

    args = (
        t,
        tensor((n,), t.int64),
        tensor((n, 32, 128), t.bfloat16),
        tensor((128, 64), t.float32),
        tensor((n, 32), t.bfloat16),
        t.bfloat16,
        lane,
    )
    eligible = function(
        "vllm_sail/models/deepseek_v41/prefill_index_block.py", "eligible", {}
    )
    assert eligible(*args) is (lane != "unknown" and n > 0 and n % 2 == 0)
    args[2].data_ptr = lambda: 1
    assert not eligible(*args)
