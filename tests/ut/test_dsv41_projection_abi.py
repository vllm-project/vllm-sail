# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from vllm_sail.models.deepseek_v41 import deep_gemm_abi as abi


def test_binding_requires_expected_arguments():
    assert abi._accepts(lambda x, y: None, ("x", "y"))
    assert not abi._accepts(lambda y, x: None, ("x", "y"))
    assert not abi._accepts(None, ("x", "y"))


def test_unknown_rounding_does_not_enable_fusion():
    assert abi._rounding("") is None
    assert abi._rounding("foo(1e-10f)") is None
    assert (
        abi._rounding("scale=amax/448.0f;inverse=scale==0.0f?0.0f:1.0f/scale;")
        == "exact"
    )


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("invalid", ["missing", "binding", "unknown", "cache", None])
def test_legacy_rounding_only_for_explicit_consumer(
    tmp_path, monkeypatch, opt_in, invalid
):
    root = tmp_path / "include/deep_gemm/impls"
    root.mkdir(parents=True)

    def op(x, wv_weight, o_weight, y):
        return None

    module = NS(
        __file__=str(tmp_path / "__init__.py"),
        _C=NS(experimental=NS(v41f_wv_o_proj=object() if invalid == "binding" else op)),
    )
    monkeypatch.setattr(abi, "_sdk", lambda: module)
    monkeypatch.setattr(abi, "envs", NS(VLLM_SAIL_DSV41_WV_O=opt_in))
    monkeypatch.setenv(
        "DG_JIT_DISABLE_SHORTCUT_CACHE", "0" if invalid == "cache" else "1"
    )
    if invalid != "missing":
        (root / "v41f_wv_o_proj.cuh").write_text("template<typename T>")
    (root / "v41f_wv_o_tile.cuh").write_text(
        "unknown"
        if invalid == "unknown"
        else "const float amax = fmaxf(max_abs, 1e-10f); float scale = amax * (1.0f / 448.0f); inv=__fdividef(448.f,amax);"
    )
    for fn in (abi._header, abi.output_projection, abi._mhc_policy):
        fn.cache_clear()
    try:
        assert abi.output_projection() is (op if opt_in and invalid is None else None)
        assert not abi.mhc_token_scales()
    finally:
        for fn in (abi._header, abi.output_projection, abi._mhc_policy):
            fn.cache_clear()


def test_mhc_binding_and_storage_use_different_names(monkeypatch):
    # The public keyword is y_token_sf. The native kernel stores it via primary_sf.
    header = (
        "void store_token_fp8(){a.y_fp8;a.primary_sf;}"
        "void compute_token_fp8_scale(float x){"
        "amax=fmaxf(x,1e-10f);scale=amax*(1.f/448.f);inv=__fdividef(448.f,amax);}"
    )
    monkeypatch.setattr(abi, "_header", lambda name: header)
    sdk = NS(mega_mhc=lambda *, y_fp8=None, y_token_sf=None: None)
    monkeypatch.setattr(abi, "_sdk", lambda: sdk)
    try:
        abi._mhc_policy.cache_clear()
        assert abi._mhc_policy() == "legacy"
        sdk.mega_mhc = lambda *, y_fp8=None: None
        abi._mhc_policy.cache_clear()
        assert abi._mhc_policy() is None
    finally:
        abi._mhc_policy.cache_clear()


@pytest.fixture
def mhc_sdk(tmp_path, monkeypatch):
    root = tmp_path / "include/deep_gemm/impls"
    root.mkdir(parents=True)
    sdk = NS(__file__=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(abi, "_sdk", lambda: sdk)
    monkeypatch.setenv("DG_JIT_DISABLE_SHORTCUT_CACHE", "1")
    abi._header.cache_clear()
    abi._mhc_policy.cache_clear()
    try:
        yield root, sdk
    finally:
        abi._header.cache_clear()
        abi._mhc_policy.cache_clear()


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize(
    "policy", ["exact", "legacy", "unknown", "no_kernel", "no_common"]
)
def test_split_mhc_fp8_rounding(mhc_sdk, monkeypatch, opt_in, policy):
    root, sdk = mhc_sdk
    sdk.mega_mhc = (
        lambda *, y_fp8=None, y_token_sf=None, y_fp4=None, y_fp4_sf=None: None
    )
    monkeypatch.setattr(abi, "envs", NS(VLLM_SAIL_DSV41_MHC_FP8=opt_in))
    if policy != "no_kernel":
        (root / "ppu0015_mega_mhc.cuh").write_text(
            "void store_token_fp8(){compute_token_fp8_scale(a.y_fp8);}"
            "void store_fp4(){write(a.y_fp4,a.y_fp4_sf);}"
        )
    if policy != "no_common":
        scale = {
            "exact": "scale=x/448.f;inv=scale==0.f?0.f:1.f/scale;",
            "legacy": "x=fmaxf(x,1e-10f);scale=x*(1.f/448.f);inv=__fdividef(448.f,x);",
        }.get(policy, "scale=x;")
        (root / "ppu0015_mega_mhc_common.cuh").write_text(
            "void compute_token_fp8_scale(float x){" + scale + "}"
        )
    assert abi.mhc_token_scales() is (policy == "exact")
    assert abi.legacy_mhc_scales() is (opt_in and policy == "legacy")
    assert abi.mhc_fp4_output() is (policy not in ("no_kernel", "no_common"))


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(
    "missing", [None, "data", "scale", "data_arg", "scale_arg", "cache"]
)
def test_mhc_fp4_independent_of_token_fp8(mhc_sdk, monkeypatch, split, missing):
    root, sdk = mhc_sdk
    sdk.mega_mhc = lambda *, y_fp4=None, y_fp4_sf=None: None
    if missing == "data_arg":
        sdk.mega_mhc = lambda *, y_fp4_sf=None: None
    if missing == "scale_arg":
        sdk.mega_mhc = lambda *, y_fp4=None: None
    if missing == "cache":
        monkeypatch.setenv("DG_JIT_DISABLE_SHORTCUT_CACHE", "0")
    kernel = "ppu0015_mega_mhc.cuh" if split else "ppu_mega_mhc.cuh"
    if split:
        (root / "ppu0015_mega_mhc_common.cuh").write_text("struct Args {};")
    data = "a.y_fp4;" if missing != "data" else ""
    scale = "a.y_fp4_sf;" if missing != "scale" else ""
    (root / kernel).write_text(f"void store(){{{data}{scale}}}")
    assert not abi.mhc_token_scales()
    assert abi.mhc_fp4_output() is (missing is None)
