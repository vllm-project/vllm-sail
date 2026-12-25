# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock

from tests.support.source import function

PROJECTION = "vllm_sail/models/deepseek_v41/joint_query.py"


def test_single_quantizer_and_strided_views():
    kernel = Mock()
    kernel.quant_fp8.return_value = ("packed", "scales")
    result = kernel.apply_scaled_mm.return_value
    result.split.return_value = ("query", "index")
    qr = NS(shape=(256, 1280), dtype="bf16")
    project = function(
        PROJECTION, "project_queries", {"ProjectedQueries": lambda a, b: (a, b)}
    )
    assert project((kernel, "joint", "weight-scales"), qr) == ("query", "index")
    kernel.quant_fp8.assert_called_once_with(qr, None, None)
    kernel.apply_scaled_mm.assert_called_once_with(
        A="packed",
        B="joint",
        As="scales",
        Bs="weight-scales",
        out_dtype="bf16",
        bias=None,
        output_shape=[256, 36864],
    )
    result.split.assert_called_once_with((32768, 4096), dim=1)
