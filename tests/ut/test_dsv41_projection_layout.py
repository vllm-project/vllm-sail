# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

from tests.support.source import function

PROJECTION = "vllm_sail/models/deepseek_v41/flash_projection.py"


def test_channelwise_requires_exact_kernel_weight_and_scale_layout():
    class Kernel:
        def input_quant_key(self):
            return "token"

        def _get_layer_params(self, layer):
            return layer.weight, layer.scale, layer.fixed, None

    check = function(
        PROJECTION,
        "channelwise",
        {
            "PPUDeepGemmFP8ScaledMMLinearKernel": Kernel,
            "kFp8DynamicTokenSym": "token",
            "torch": NS(float8_e4m3fn="fp8", float32="fp32"),
        },
    )
    weight = NS(device=0, dtype="fp8", shape=(4096, 1280), is_contiguous=lambda: True)
    scale = NS(
        device=0,
        dtype="fp32",
        shape=(4096,),
        is_contiguous=lambda: True,
        view=lambda *args: args,
    )
    linear = NS(
        bias=None,
        weight=weight,
        scale=scale,
        fixed=None,
        scheme=NS(fp8_linear=Kernel()),
    )
    assert check(linear, weight.shape) == (linear.scheme.fp8_linear, weight, (-1, 1))
    for key, bad in (
        ("shape", (1,)),
        ("device", 1),
        ("dtype", "fp16"),
        ("is_contiguous", lambda: False),
    ):
        old = getattr(scale, key)
        setattr(scale, key, bad)
        assert check(linear, weight.shape) is None
        setattr(scale, key, old)
    linear.fixed = 1
    assert check(linear, weight.shape) is None
