# SPDX-License-Identifier: Apache-2.0
"""Exercise mixed-W4 routing without importing torch or device libraries."""

import sys
from types import SimpleNamespace

import pytest

from tests.support.source import function


class LinearBase:
    pass


class RoutedExperts:
    moe_config = SimpleNamespace(activation="silu")


def route(ignored, channelwise, matcher, layer=None):
    prefix = "model.mtp.layers.0.mlp.experts"
    config = SimpleNamespace(
        ignored_layers=ignored,
        int8_channelwise_layers=channelwise,
        packed_modules_mapping={},
        get_int8_channelwise_quant_method=lambda *args: "int8",
    )
    method = function(
        "vllm_sail/model_executor/layers/quantization/mixed_precision_w4.py",
        "MixedPrecisionW4Config.get_quant_method",
        {
            "LinearBase": LinearBase,
            "RoutedExperts": RoutedExperts,
            "is_layer_skipped": matcher,
            "should_ignore_layer": lambda prefix, ignore, fused_mapping: prefix
            in ignore,
            "UnquantizedFusedMoEMethod": lambda moe: ("unquantized", moe),
            "W4AInt8MoEMethod": lambda config, moe: ("int4", moe),
            "MoEActivation": SimpleNamespace(SITU="situ"),
            "SituW4AInt8MoEMethod": lambda config, moe: ("situ_int4", moe),
            "logger": SimpleNamespace(info_once=lambda *args: None),
        },
    )
    return method(config, layer or RoutedExperts(), prefix)


def test_situ_uses_packed_w4a8_experts():
    layer = RoutedExperts()
    layer.moe_config = SimpleNamespace(activation="situ")
    assert route([], [], lambda **kwargs: False, layer) == (
        "situ_int4",
        layer.moe_config,
    )


def test_situ_backend_guard(monkeypatch):
    platform = SimpleNamespace(
        is_ppu=lambda: True, is_device_capability=lambda cap: cap == (8, 0)
    )
    sdk = SimpleNamespace(has_int8_int4_grouped_gemm=lambda: True)
    monkeypatch.setitem(
        sys.modules, "vllm.platforms", SimpleNamespace(current_platform=platform)
    )
    monkeypatch.setitem(sys.modules, "vllm_sail.utils.deep_gemm", sdk)
    monkeypatch.delenv("VLLM_SAIL_MOE_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_PPU_MOE_BACKEND", raising=False)
    init = function(
        "vllm_sail/model_executor/layers/quantization/mixed_precision_w4.py",
        "SituW4AInt8MoEMethod.__init__",
        {
            "super": lambda: SimpleNamespace(__init__=lambda *args: None),
            "torch": SimpleNamespace(bfloat16="bf16"),
            "MoEActivation": SimpleNamespace(SITU="situ"),
            "logger": SimpleNamespace(info_once=lambda *args: None),
        },
    )
    quant = SimpleNamespace(weight_block_size=None)
    moe = SimpleNamespace(
        in_dtype="bf16",
        activation="situ",
        activation_situ_beta=4.0,
        use_ep=False,
        use_batched_activation_format=False,
        has_bias=False,
        is_lora_enabled=False,
        hidden_dim=3584,
        intermediate_size_per_partition=768,
        moe_backend="ppu_deep_gemm",
    )
    init(None, quant, moe)
    for name, value in (
        ("in_dtype", "fp16"),
        ("activation", "silu"),
        ("activation_situ_beta", None),
        ("use_ep", True),
        ("intermediate_size_per_partition", 767),
        ("moe_backend", "ppu_deep_gemm_w4a16"),
    ):
        with pytest.raises(ValueError, match="mixed_precision_w4"):
            init(None, quant, SimpleNamespace(**{**vars(moe), name: value}))
    with pytest.raises(ValueError, match="mixed_precision_w4"):
        init(None, SimpleNamespace(weight_block_size=[128, 128]), moe)
    sdk.has_int8_int4_grouped_gemm = lambda: False
    with pytest.raises(RuntimeError, match="preprocess_a8w4_weight"):
        init(None, quant, moe)
    platform.is_device_capability = lambda cap: cap == (8, 9)
    with pytest.raises(ValueError, match="810E"):
        init(None, quant, moe)


@pytest.mark.parametrize("channelwise", [False, True])
def test_ignored_moe_takes_priority(channelwise):
    prefix = "model.mtp.layers.0.mlp.experts"
    result = route(
        [prefix],
        [prefix] if channelwise else [],
        lambda prefix, ignored_layers, fused_mapping: prefix in ignored_layers,
    )
    assert result == ("unquantized", RoutedExperts.moe_config)


@pytest.mark.parametrize("channelwise", [False, True])
def test_nonignored_moe_preserves_quantization(channelwise):
    prefix = "model.mtp.layers.0.mlp.experts"
    result = route(
        ["model.layers.0.mlp.experts"],
        [prefix] if channelwise else [],
        lambda prefix, ignored_layers, fused_mapping: prefix in ignored_layers,
    )
    assert result == ("int8" if channelwise else ("int4", RoutedExperts.moe_config))


@pytest.mark.upstream_source
def test_expert_checkpoint_path_with_upstream_matcher(upstream_source_root):
    matcher = function(
        upstream_source_root
        / "vllm/model_executor/layers/quantization/utils/quant_utils.py",
        "is_layer_skipped",
        {"MappingProxyType": dict},
    )
    result = route(["model.mtp.layers.0.mlp.experts.0.gate_proj"], [], matcher)
    assert result == ("unquantized", RoutedExperts.moe_config)
