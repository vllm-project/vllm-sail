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
    for fn in (abi._header, abi.output_projection):
        fn.cache_clear()
    try:
        assert abi.output_projection() is (op if opt_in and invalid is None else None)
    finally:
        for fn in (abi._header, abi.output_projection):
            fn.cache_clear()
