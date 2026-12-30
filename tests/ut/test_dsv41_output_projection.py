# SPDX-License-Identifier: Apache-2.0
def test_native_and_fallback_write_the_same_destination():
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from tests.support.source import function

    project = function(
        "vllm_sail/models/deepseek_v41/output_projection.py",
        "project_output",
        {"torch": NS(float8_e4m3fn="fp8", float32="fp32")},
    )
    op = Mock()
    layer = Mock(_sail_wv=(op, "a", "b"))
    out = Mock(shape=(32, 5120))
    data = NS(dtype="fp8", shape=(32, 8, 4096), is_contiguous=lambda: True)
    scales = NS(dtype="fp32", shape=(32, 8, 1), is_contiguous=lambda: True)
    project(layer, data, scales, out)
    op.assert_called_once_with((data, scales), "a", "b", out)
    out.new_empty.assert_not_called()
    data.is_contiguous = lambda: False
    project(layer, data, scales, out)
    op.assert_called_once()
    out.new_empty.assert_called_once_with((32, 8, 1024))
    intermediate = out.new_empty.return_value
    layer._channelwise_wo_a_into.assert_called_once_with(data, scales, intermediate)
    layer._wo_b_proj.assert_called_once_with(intermediate.flatten.return_value)
    out.copy_.assert_called_once_with(layer._wo_b_proj.return_value)
