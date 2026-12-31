# SPDX-License-Identifier: Apache-2.0
"""Exercise the PPU registration entry point without torch or vLLM."""

import importlib
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from tests.support.source import function


@pytest.fixture
def operators(modules):
    # Use fresh decorator modules even when the test runner preloaded vLLM.
    package = "vllm_sail.registry.custom_ops"
    modules("vllm_sail.registry")
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == package or name.startswith(package + "."):
                del sys.modules[name]
        custom_ops = importlib.import_module(package)
        platform = NS(device_name="cuda", is_ppu=lambda: True)
        modules("vllm.platforms", current_platform=platform)
        install = Mock()
        modules("vllm_sail.patch", install=install)
        custom_ops.register()
        install.assert_not_called()
        assert not any(name.startswith(package + ".") for name in sys.modules)

        registered = {}

        class Base:
            @classmethod
            def register_oot(cls, impl):
                install.assert_called()
                assert cls.__name__ not in registered
                registered[cls.__name__] = impl
                return impl

            def forward_cuda(self, x):
                return "upstream", x

        def provider(path, *names):
            return modules(
                "vllm.model_executor.layers." + path,
                **{name: type(name, (Base,), {}) for name in names},
            )

        act = provider("activation", "SiluAndMul", "SituAndMul")
        modules(
            "vllm.model_executor.layers.fusion.fused_act_quant",
            _FUSED_ACT_QUANT={},
            _FUSED_ACT_QUANT_SUPPORT={},
        )
        provider("mhc", "MHCPreOp", "MHCPostOp", "MHCFusedPostPreOp")
        provider("quantization.input_quant_fp8", "QuantFP8")
        provider("sparse_attn_indexer", "SparseAttnIndexer")
        qwen = provider(
            "mamba.gdn.qwen_gdn_linear_attn",
            "QwenGatedDeltaNetAttention",
            "ChunkGatedDeltaRule",
        )
        modules(
            "vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn",
            OlmoHybridGatedDeltaNetAttention=type(
                "OlmoHybridGatedDeltaNetAttention",
                (qwen.QwenGatedDeltaNetAttention,),
                {},
            ),
        )
        modules(
            "vllm_sail.patch.enhancement.attention",
            sparse_attn_indexer=NS(
                sparse_attn_indexer_init=lambda self: None,
                sparse_attn_indexer_forward_ppu=lambda self: "cuda",
                sparse_attn_indexer_forward_native=lambda self: "native",
            ),
            sparse_attn_indexer_kpool=NS(_unavailable=True),
            gdn=NS(
                chunk_gated_delta_rule_init=lambda self: None,
                forward_pla=lambda self: "pla",
                _warmup_prefill_kernels=lambda self: None,
            ),
        )
        kernels = NS(
            ppu_mhc_pre_tilelang=Mock(), ppu_mhc_fused_post_pre_tilelang=Mock()
        )
        modules("torch", ops=NS(vllm=kernels))
        modules("vllm.logger", init_logger=lambda _: Mock())
        modules("vllm_sail.envs")
        modules("vllm_sail._custom_ops", can_row_quant=Mock(), row_quant_fp8=Mock())
        modules(
            "vllm_sail.attention.gdn_decode",
            has_fused_gdn_kernel=Mock(),
            resolve_gdn_decode_backend=Mock(),
        )
        modules(
            "vllm_sail.utils.deep_gemm",
            activation_and_mul=Mock(),
            get_activation_mode=Mock(),
            get_quant_mode=Mock(),
            has_fused_act_quant=Mock(),
            is_ppu_15=Mock(),
        )
        platform.device_name = "ppu"
        custom_ops.register()
        custom_ops.register()
        assert (
            act.SiluAndMul.forward_cuda
            is act.SituAndMul.forward_cuda
            is Base.forward_cuda
        )
        yield registered, custom_ops._fused_act, kernels


def test_ppu_registration_skips_unavailable_glm(operators):
    registered, _, _ = operators
    assert set(registered) == {
        "SiluAndMul",
        "SituAndMul",
        "QuantFP8",
        "MHCPreOp",
        "MHCPostOp",
        "MHCFusedPostPreOp",
        "SparseAttnIndexer",
        "ChunkGatedDeltaRule",
        "QwenGatedDeltaNetAttention",
        "OlmoHybridGatedDeltaNetAttention",
    }
    assert registered["ChunkGatedDeltaRule"]().forward_pla() == "pla"
    dense = registered["SparseAttnIndexer"]()
    assert dense.forward_cuda() == "cuda"
    assert dense.forward_native() == "native"


@pytest.mark.upstream_source
def test_pla_prefill_bare_op_uses_registered_class(
    operators, modules, upstream_source_root
):
    registered, _, _ = operators
    gdn = modules("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
    resolve = function(
        upstream_source_root / "vllm/model_executor/custom_op.py",
        "maybe_get_oot_by_class",
        {"op_registry_oot": registered},
    )
    bare_op = function(
        "tests/e2e/gdn/test_gdn_pla_prefill.py",
        "_bare_op",
        {"gdn_mod": gdn, "maybe_get_oot_by_class": resolve},
    )
    op = bare_op()
    assert type(op) is registered["ChunkGatedDeltaRule"]
    assert op.forward_pla() == "pla"


@pytest.mark.parametrize(
    "name,mode,kwargs",
    [
        ("SiluAndMul", "silu", {"swiglu_limit": None}),
        ("SituAndMul", "situ", {"beta": 2.0, "linear_beta": None}),
    ],
)
def test_fused_activation_and_upstream_fallback(operators, name, mode, kwargs):
    registered, activation, _ = operators
    layer = registered[name]()
    layer.beta, layer.linear_beta = 2, -1
    activation._bf16_activation_modes = lambda: ("silu", "situ", "bf16")
    kernel = activation._fused_act_bf16 = Mock(side_effect=["fused", None])
    assert layer.forward_cuda("x") == "fused"
    kernel.assert_called_once_with(mode + "_and_mul", "x", mode, "bf16", **kwargs)
    assert layer.forward_cuda("x") == ("upstream", "x")


@pytest.mark.upstream_source
def test_registered_silu_keeps_upstream_fused_quant_dispatch(
    operators, modules, upstream_source_root
):
    _, activation, _ = operators
    layers = upstream_source_root / "vllm/model_executor/layers"
    config = NS(custom_ops=["all"], enabled_custom_ops=set(), disabled_custom_ops=set())
    namespace = dict(
        nn=NS(Module=object),
        current_platform=Mock(
            is_rocm=lambda: False,
            is_cpu=lambda: False,
            is_tpu=lambda: False,
            is_xpu=lambda: False,
            is_out_of_tree=lambda: False,
            is_cuda_alike=lambda: True,
        ),
        logger=Mock(),
        torch=Mock(),
        op_registry={},
        op_registry_oot={},
        get_cached_compilation_config=lambda: config,
    )
    base = function(layers.parent / "custom_op.py", "CustomOp", namespace)
    silu = base.register("silu_and_mul")(
        function(layers / "activation.py", "SiluAndMul", namespace)
    )
    modules(
        "vllm.model_executor.layers.activation",
        SiluAndMul=silu,
        SituAndMul=type("SituAndMul", (base,), {}),
    )
    producer = Mock()
    support = Mock(return_value=True)
    fusion = modules(
        "vllm.model_executor.layers.fusion.fused_act_quant",
        _FUSED_ACT_QUANT={(silu, "fp8"): producer},
        _FUSED_ACT_QUANT_SUPPORT={(silu, "fp8"): support},
        get_input_quant_key=lambda linear: "fp8",
        maybe_humming_act_quant=lambda *args: "unfused",
    )
    importlib.reload(activation)
    op = silu()
    assert type(op) is activation.PPUSiluAndMul
    assert config.enabled_custom_ops == {"silu_and_mul"}
    assert op._forward_method == op.forward_cuda
    fuse = function(
        layers / "fusion/fused_act_quant.py", "maybe_fused_act_quant", vars(fusion)
    )
    assert fuse(op, "x", "linear") is producer.return_value
    support.return_value = False
    assert fuse(op, "x", "linear") == "unfused"
    producer.assert_called_once_with("x", "linear")


def test_mhc_dispatch_preserves_tilelang_arguments(operators):
    registered, _, kernels = operators
    pre = registered["MHCPreOp"]()
    args = tuple(range(9))
    pre.forward_cuda(*args, norm_weight="w")
    kernels.ppu_mhc_pre_tilelang.assert_called_once_with(*args, 1, "w", 0.0)
    fused = registered["MHCFusedPostPreOp"]()
    args = tuple(range(12))
    fused.forward_cuda(*args, n_splits=3, tile_n=4)
    kernels.ppu_mhc_fused_post_pre_tilelang.assert_called_once_with(
        *args, 3, 4, None, 0.0
    )
    assert registered["MHCPostOp"]().forward_cuda("x") == ("upstream", "x")
