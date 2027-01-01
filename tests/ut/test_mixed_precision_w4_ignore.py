# SPDX-License-Identifier: Apache-2.0
"""Exercise mixed-W4 routing and checkpoint layout without a device."""

from types import SimpleNamespace

import pytest

from tests.support.source import function

W4 = "vllm_sail/model_executor/layers/quantization/mixed_precision_w4.py"


def test_checkpoint_byte_order():
    torch = pytest.importorskip("torch")
    unpack = function(W4, "_plain_int4_weights", {"torch": torch})
    # A checkpoint's first 16 bytes encode four pairs from each half of K32.
    order = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]
    plain = torch.arange(256).to(torch.uint8).reshape(2, 4, 32)
    packed = plain.view(-1, 16)[:, order].reshape_as(plain).view(torch.int8)
    actual = unpack(packed)
    assert actual.dtype == torch.uint8 and actual.is_contiguous()
    assert torch.equal(actual, plain)
    for bad in (plain, packed[..., :-1]):
        with pytest.raises(ValueError, match="mixed_precision_w4"):
            unpack(bad)


def test_w4a8_backend_gates(modules):
    platform = SimpleNamespace(
        is_ppu=lambda: True, is_device_capability=lambda c: c == (8, 0)
    )
    modules("vllm.platforms", current_platform=platform)
    modules(
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        FusedMoEActivationFormat=SimpleNamespace(Standard="standard"),
    )
    envs = modules("vllm_sail.envs", VLLM_SAIL_MOE_BACKEND=None)
    available = {"preprocess_a8w4_weight", "m_grouped_int8_int4_gemm_nt_nopad"}
    modules(
        "vllm_sail.utils.deep_gemm",
        has_deep_gemm_api=available.__contains__,
        is_deep_gemm_supported=lambda: True,
    )
    validate = function(
        W4,
        "_validate_w4a8_backend",
        {
            "torch": SimpleNamespace(bfloat16="bf16"),
            "MoEActivation": SimpleNamespace(SILU="silu"),
        },
    )
    config = SimpleNamespace(
        in_dtype="bf16",
        activation_format="standard",
        activation="silu",
        has_bias=False,
        is_lora_enabled=False,
        dp_size=1,
        ep_size=1,
    )
    validate(config)
    for field, value in (
        ("in_dtype", "fp16"),
        ("activation_format", "batched"),
        ("activation_format", "padded_standard"),
        ("has_bias", True),
        ("activation", "gelu"),
        ("is_lora_enabled", True),
        ("dp_size", 2),
        ("ep_size", 2),
    ):
        with pytest.raises(ValueError, match="mixed_precision_w4"):
            validate(SimpleNamespace(**{**vars(config), field: value}))
    envs.VLLM_SAIL_MOE_BACKEND = "triton"
    with pytest.raises(ValueError, match="DeepGEMM"):
        validate(config)
    envs.VLLM_SAIL_MOE_BACKEND = "deepgemm"
    validate(config)
    for symbol in sorted(available):
        available.remove(symbol)
        with pytest.raises(RuntimeError, match="mixed_precision_w4"):
            validate(config)
        available.add(symbol)
    platform.is_device_capability = lambda c: c == (8, 9)
    with pytest.raises(ValueError, match="810E"):
        validate(config)


def test_w4a8_deepgemm_is_explicit():
    class MethodBase:
        def __init__(self, moe):
            self.moe = moe

    validated = []
    method_cls = function(
        W4,
        "W4AInt8MoEMethod",
        {
            "FusedMoEMethodBase": MethodBase,
            "_validate_w4a8_backend": validated.append,
        },
    )
    legacy = SimpleNamespace(ep_size=1, ep_rank=0, moe_backend="auto")
    explicit = SimpleNamespace(ep_size=1, ep_rank=0, moe_backend="ppu_deep_gemm")
    assert method_cls(None, legacy).use_deep_gemm is False
    assert method_cls(None, explicit).use_deep_gemm is True
    assert validated == [explicit]


def test_w4a8_initializes_both_packed_weights(modules):
    calls = []
    kernel = object()
    experts = object()
    modules(
        "vllm.model_executor.layers.fused_moe.oracle.base",
        make_moe_kernel=lambda *args, **kwargs: calls.append((args, kwargs)) or kernel,
    )
    modules(
        "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_moe",
        PPUDeepGemmExperts=experts,
    )
    modules(
        "vllm_sail.utils.deep_gemm",
        preprocess_a8w4_weight=lambda weight: ("preprocessed", weight),
    )
    initialize = function(
        W4,
        "W4AInt8MoEMethod._init_deep_gemm_kernel",
        {
            "_plain_int4_weights": lambda weight: ("plain", weight),
            "replace_parameter": setattr,
        },
    )
    method = SimpleNamespace(moe=object(), get_fused_moe_quant_config=lambda layer: 1)
    layer = SimpleNamespace(
        w13_weight=13, w2_weight=2, _expert_routing_tables=lambda: None
    )
    initialize(method, layer)
    assert calls == [((1, method.moe, experts), {"routing_tables": None})]
    assert method.moe_kernel is kernel
    assert layer.w13_weight == ("preprocessed", ("plain", 13))
    assert layer.w2_weight == ("preprocessed", ("plain", 2))


class LinearBase:
    pass


class RoutedExperts:
    moe_config = object()


def route(ignored, channelwise, matcher):
    prefix = "model.mtp.layers.0.mlp.experts"
    config = SimpleNamespace(
        ignored_layers=ignored,
        int8_channelwise_layers=channelwise,
        packed_modules_mapping={},
        get_int8_channelwise_quant_method=lambda *args: "int8",
    )
    method = function(
        W4,
        "MixedPrecisionW4Config.get_quant_method",
        {
            "LinearBase": LinearBase,
            "RoutedExperts": RoutedExperts,
            "is_layer_skipped": matcher,
            "should_ignore_layer": lambda prefix, ignore, fused_mapping: (
                prefix in ignore
            ),
            "UnquantizedFusedMoEMethod": lambda moe: ("unquantized", moe),
            "W4AInt8MoEMethod": lambda config, moe: ("int4", moe),
            "logger": SimpleNamespace(info_once=lambda *args: None),
        },
    )
    return method(config, RoutedExperts(), prefix)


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
