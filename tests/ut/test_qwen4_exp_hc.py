# SPDX-License-Identifier: Apache-2.0
"""Exercise Qwen4Exp HC dispatch without importing torch or vLLM."""

from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch

_PROVIDER = "vllm.models.qwen4_exp.nvidia.hyperconnection"
_PATCH = "vllm_sail/patch/performance/qwen4_exp_hc.py"


@pytest.fixture
def hc(modules):
    class ReplicatedLinear:
        def __init__(self):
            self.weight = SimpleNamespace(shape=(32768, 1024), dtype="bf16")

        def __call__(self, lowrank):
            return "gate", lowrank

    class GatedResidual:
        hc_count = 4
        _use_hc_up_gate_mix_triton = True

        def _up_gate_mix(self, lowrank, xn):
            return "upstream", lowrank, xn

    platform = SimpleNamespace(
        is_ppu=lambda: True, is_device_capability=lambda n: n == 89
    )
    modules("torch", bfloat16="bf16")
    modules("vllm.platforms", current_platform=platform)
    modules(
        _PROVIDER,
        GatedResidual=GatedResidual,
        ReplicatedLinear=ReplicatedLinear,
        hc_gate_mix=lambda xn, gate, count: ("split", xn, gate, count),
    )
    original = GatedResidual._up_gate_mix
    replacement = load_patch(_PATCH)._up_gate_mix
    layer = GatedResidual()
    layer.input_mix_weight_up = ReplicatedLinear()
    return layer, platform, original, replacement


def test_install_once(hc, patch_utils_module):
    layer, _, original, replacement = hc
    assert type(layer)._up_gate_mix is replacement
    target = f"{_PROVIDER}.GatedResidual._up_gate_mix"
    assert getattr(replacement, patch_utils_module.PATCH_MARKER)[target] is original
    with pytest.raises(RuntimeError, match="already patched"):
        load_patch(_PATCH)


@pytest.mark.parametrize("rows", [512, 1024, 4096, 8192])
def test_m890_large_batch_uses_linear_then_gate_mix(hc, rows):
    layer, *_ = hc
    xn = SimpleNamespace(shape=(rows, 32768))
    assert layer._up_gate_mix("z", xn) == ("split", xn, ("gate", "z"), 4)


@pytest.mark.parametrize(
    "case", ["cuda", "810e", "disabled", "lora", "fp16", "shape", "streams", "small"]
)
def test_other_paths_delegate_to_upstream(hc, case):
    layer, platform, *_ = hc
    xn = SimpleNamespace(shape=(4096, 32768))
    up = layer.input_mix_weight_up
    if case == "cuda":
        platform.is_ppu = lambda: False
    elif case == "810e":
        platform.is_device_capability = lambda n: n == 80
    elif case == "disabled":
        layer._use_hc_up_gate_mix_triton = False
    elif case == "lora":
        layer.input_mix_weight_up = SimpleNamespace(weight=up.weight)
    elif case == "fp16":
        up.weight.dtype = "fp16"
    elif case == "shape":
        up.weight.shape = (32768, 512)
    elif case == "streams":
        layer.hc_count = 2
    elif case == "small":
        xn.shape = (511, 32768)
    assert layer._up_gate_mix("z", xn) == ("upstream", "z", xn)
