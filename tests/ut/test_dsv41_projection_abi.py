# SPDX-License-Identifier: Apache-2.0
import hashlib
import sys
from types import SimpleNamespace

import pytest

from vllm_sail.models.deepseek_v41 import deep_gemm_abi as abi


def test_old_missing_or_mixed_headers_never_fuse(tmp_path, monkeypatch):
    monkeypatch.setattr(abi, "_supported_extension", lambda: tmp_path)
    headers = {
        "a": hashlib.sha256(b"aligned").hexdigest(),
        "b": hashlib.sha256(b"tile").hexdigest(),
    }
    monkeypatch.setenv("DG_JIT_DISABLE_SHORTCUT_CACHE", "1")
    (tmp_path / "a").write_bytes(b"aligned")
    assert not abi._has_scales(headers)
    (tmp_path / "b").write_bytes(b"legacy")
    assert not abi._has_scales(headers)
    (tmp_path / "b").write_bytes(b"tile")
    assert abi._has_scales(headers)
    monkeypatch.delenv("DG_JIT_DISABLE_SHORTCUT_CACHE")
    assert not abi._has_scales(headers)


@pytest.mark.parametrize("flag", [None, "0", "1"])
@pytest.mark.parametrize("invalid", ["", "binary", "tile", "proj", "cache", "binding"])
def test_sglang_wv_does_not_enable_other_consumers(
    tmp_path, monkeypatch, flag, invalid
):
    root = tmp_path / "include/deep_gemm/impls"
    root.mkdir(parents=True)
    entry = object() if invalid == "binding" else lambda *args: None
    ext = SimpleNamespace(
        __file__=str(tmp_path / "lib.so"),
        experimental=SimpleNamespace(v41f_wv_o_proj=entry),
    )
    mod = SimpleNamespace(__file__=str(tmp_path / "__init__.py"), _C=ext)
    monkeypatch.setitem(sys.modules, "deep_gemm", mod)
    for key in ("SAIL", "PPU"):
        monkeypatch.delenv(f"VLLM_{key}_DSV41_SGL_WV_O", raising=False)
    if flag is not None:
        monkeypatch.setenv("VLLM_SAIL_DSV41_SGL_WV_O", flag)
    monkeypatch.setenv(
        "DG_JIT_DISABLE_SHORTCUT_CACHE", "0" if invalid == "cache" else "1"
    )
    digests = {tmp_path / "lib.so": abi._SGL_WV_EXTENSION}
    digests.update({root / name: digest for name, digest in abi._SGL_WV.items()})
    for name in list(digests):
        if (invalid == "binary" and name.name == "lib.so") or (
            invalid in ("tile", "proj") and name.stem.endswith("_" + invalid)
        ):
            digests.pop(name)
    monkeypatch.setattr(
        abi, "_matches", lambda path, digest: digests.get(path) == digest
    )
    for fn in (abi._supported_extension, abi.output_projection, abi.mhc_token_scales):
        fn.cache_clear()
    try:
        expected = entry if flag == "1" and not invalid else None
        assert abi.output_projection() is expected
        assert not abi.mhc_token_scales()
    finally:
        for fn in (
            abi._supported_extension,
            abi.output_projection,
            abi.mhc_token_scales,
        ):
            fn.cache_clear()
