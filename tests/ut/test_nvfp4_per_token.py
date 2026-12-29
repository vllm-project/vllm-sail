# SPDX-License-Identifier: Apache-2.0
"""Exercise compressed-tensors selection without importing torch or vLLM."""

from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch

FUSED = "vllm.model_executor.layers.fused_moe"
QUANT = "vllm.model_executor.layers.quantization"


@pytest.fixture
def fallback(modules):
    state = NS(ppu=True, v900=True, supported=True, source=False)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: state.ppu))
    state.env = modules("vllm_sail.envs", VLLM_SAIL_ENABLE_MOE_MARLIN=False)
    modules("vllm_sail.utils.deep_gemm", is_ppu_17=lambda: state.v900)
    modules(
        f"{QUANT}.online.requantization",
        is_requantization_source=lambda: state.source,
    )
    modules(f"{FUSED}.oracle.nvfp4", NvFp4MoeBackend=NS(EMULATION="emulated"))
    modules(
        f"{FUSED}.oracle.base",
        make_moe_kernel=lambda *args, **kw: (args, kw),
    )
    state.consumer = modules(
        f"{QUANT}.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4",
        select_nvfp4_moe_backend=lambda *args: ("selected", args),
        make_nvfp4_moe_kernel=lambda *args: ("made", args),
    )
    state.provider = modules(
        f"{FUSED}.experts.nvfp4_emulation_moe",
        Nvfp4QuantizationEmulationTritonExperts=type(
            "Emulation",
            (),
            {"is_supported_config": staticmethod(lambda *_: (state.supported, None))},
        ),
        moe_kernel_quantize_input=lambda **kw: "scalar",
    )
    exec(
        "def apply(self, x): return moe_kernel_quantize_input(A=x)",
        vars(state.provider),
    )
    state.provider.Nvfp4QuantizationEmulationTritonExperts.apply = state.provider.apply
    modules("torch")
    modules("vllm.triton_utils", tl=NS(constexpr=int), triton=NS(jit=lambda f: f))
    modules(
        f"{QUANT}.utils.nvfp4_emulation_utils",
        _round_to_fp4=None,
    )
    modules(
        f"{QUANT}.utils.quant_utils",
        kNvfp4Static="static",
        kNvfp4DynamicToken="token",
    )
    impl = load_patch(
        "vllm_sail/model_executor/layers/fused_moe/experts/nvfp4_emulation.py"
    )
    state.cls = impl.PerTokenNvfp4Experts
    state.qdq = impl._quantize_input
    modules(
        "vllm_sail.model_executor.layers.fused_moe.experts.nvfp4_emulation",
        PerTokenNvfp4Experts=state.cls,
    )
    state.config = NS(moe_backend="auto", in_dtype="bf16", activation_format="standard")
    state.patch = load_patch("vllm_sail/patch/enhancement/nvfp4.py")
    return state


def test_token_activations_only_after_dispatch(fallback):
    s = fallback
    s.patch.install()
    fn = s.consumer.select_nvfp4_moe_backend
    s.patch.install()
    assert s.consumer.select_nvfp4_moe_backend is fn
    assert fn(s.config, "static", "token") == ("emulated", s.cls)
    args, kw = s.consumer.make_nvfp4_moe_kernel(
        "q", s.config, s.cls, "emulated", "table", True
    )
    assert args == ("q", s.config, s.cls, "table")
    assert kw["prepare_finalize_kwargs"] == {"input_dtype": "bf16"}
    assert s.cls.apply.__globals__["moe_kernel_quantize_input"] is s.qdq
    assert s.provider.apply(None, 1) == "scalar"
    with pytest.raises(ValueError, match="per-token"):
        s.consumer.make_nvfp4_moe_kernel("q", s.config, s.cls, "emulated")


@pytest.mark.parametrize(
    "case",
    [
        "non-ppu",
        "other",
        "marlin",
        "forced",
        "source",
        "unsupported",
        "scalar",
        "weight",
    ],
)
def test_other_configurations_are_preserved(fallback, case):
    s = fallback
    s.ppu = case != "non-ppu"
    s.v900 = case != "other"
    s.env.VLLM_SAIL_ENABLE_MOE_MARLIN = case == "marlin"
    s.config.moe_backend = "marlin" if case == "forced" else "auto"
    s.source = case == "source"
    s.supported = case != "unsupported"
    s.patch.install()
    weight = None if case == "weight" else "static"
    act = "scalar" if case == "scalar" else "token"
    args = (s.config, weight, act)
    assert s.consumer.select_nvfp4_moe_backend(*args) == ("selected", args)
    factory = ("q", s.config, object(), "native", "routing", True)
    assert s.consumer.make_nvfp4_moe_kernel(*factory) == ("made", factory)
