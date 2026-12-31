# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.source import function

PROJECTION = "vllm_sail/models/deepseek_v41/joint_query.py"


@pytest.mark.parametrize("splits", [(32768, 4096), (16384, 2048)])
def test_single_quantizer_and_strided_views(splits):
    kernel = Mock()
    kernel.quant_fp8.return_value = ("packed", "scales")
    result = kernel.apply_scaled_mm.return_value
    result.split.return_value = ("query", "index")
    qr = NS(shape=(256, 1280), dtype="bf16")
    project = function(
        PROJECTION, "project_queries", {"ProjectedQueries": lambda a, b: (a, b)}
    )
    assert project((kernel, "joint", "weight-scales", splits), qr) == ("query", "index")
    kernel.quant_fp8.assert_called_once_with(qr, None, None)
    kernel.apply_scaled_mm.assert_called_once_with(
        A="packed",
        B="joint",
        As="scales",
        Bs="weight-scales",
        out_dtype="bf16",
        bias=None,
        output_shape=[256, sum(splits)],
    )
    result.split.assert_called_once_with(splits, dim=1)
