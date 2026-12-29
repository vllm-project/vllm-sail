# SPDX-License-Identifier: Apache-2.0
"""Expert oracles can probe the device without checking the packed layout."""

from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch


@pytest.mark.parametrize("ppu,enabled", [(True, False), (True, True), (False, False)])
def test_marlin_expert_selection_respects_gate(modules, ppu, enabled):
    class Base:
        @staticmethod
        def _supports_current_device():
            return device_supported

    class Standard(Base):
        pass

    class Batched(Base):
        pass

    modules("vllm.platforms", current_platform=SimpleNamespace(is_ppu=lambda: ppu))
    modules("vllm_sail.envs", VLLM_SAIL_ENABLE_MOE_MARLIN=enabled)
    modules(
        "vllm.model_executor.layers.fused_moe.experts.marlin_moe",
        MarlinExpertsBase=Base,
    )
    utils = modules(
        "vllm.model_executor.layers.quantization.utils.marlin_utils",
        check_moe_marlin_supports_config=lambda _: True,
    )
    gate = load_patch("vllm_sail/patch/enhancement/models/moe_marlin_gate.py")
    allowed = not ppu or enabled
    assert gate.supports_marlin_layout(None)
    assert utils.check_moe_marlin_supports_config(None) is allowed
    for device_supported in (True, False):
        for experts in (Standard, Batched):
            assert experts._supports_current_device() is (allowed and device_supported)
