# SPDX-License-Identifier: Apache-2.0
import hashlib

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
