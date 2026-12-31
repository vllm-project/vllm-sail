# SPDX-License-Identifier: Apache-2.0
import importlib.metadata
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pytest

from scripts.ci import ppu_k8s_dgcache_path as selector


@pytest.fixture
def image(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    monkeypatch.setenv("PPU_SDK", str(sdk))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    versions = {"sdk": "2.2.2", "dg": "1.1.0"}

    def preprocess(args, *, input, text, stderr, timeout):
        assert args[0] == sdk / "bin/hgcc" and "-E" in args
        assert "__HGGCCC_VER_BUILD__" in input
        assert text and timeout > 0
        return (
            '# 1 "/dev/stdin"\nPPU_VERSION ' + versions["sdk"].replace(".", " ") + "\n"
        )

    def metadata(name):
        assert name == "deep-gemm"
        return versions["dg"]

    monkeypatch.setattr(subprocess, "check_output", preprocess)
    monkeypatch.setattr(importlib.metadata, "version", metadata)
    return versions


def test_version_pairs_are_isolated_and_reusable_after_rollback(tmp_path, image):
    nas = tmp_path / "nas"
    nas.mkdir()
    (nas / "cache").mkdir()  # Legacy exports are never a fallback.
    pairs = list(product(("2.2.2", "2.3.0"), ("1.1.0", "1.2.0")))
    for sdk, dg in pairs:
        image.update(sdk=sdk, dg=dg)
        expected = nas / f"sdk-{sdk}" / f"dg-{dg}"
        assert selector.cache_path(nas, read_only=True) == expected
        assert not expected.exists()
        writer = selector.cache_path(nas, read_only=False)
        assert writer == expected
        (writer / "cache").mkdir()
        (writer / "cache/key").write_text(f"{sdk}/{dg}")

    for sdk, dg in reversed(pairs):
        image.update(sdk=sdk, dg=dg)
        reader = selector.cache_path(nas, read_only=True)
        assert (reader / "cache/key").read_text() == f"{sdk}/{dg}"
    assert not list((nas / "cache").iterdir())


def test_preserve_build_identity_and_allow_concurrent_writers(tmp_path, image):
    image["dg"] = "1.1.0.dev320+v1.1.0.ppu2.2.1.g0f9756f2"
    with ThreadPoolExecutor(4) as pool:
        paths = set(
            pool.map(lambda _: selector.cache_path(tmp_path, read_only=False), range(8))
        )
    expected = tmp_path / "sdk-2.2.2" / f"dg-{image['dg']}"
    assert paths == {expected} and expected.is_dir()
    image["dg"] = "1.1.0.dev320+v1.1.0.ppu2.2.1.gabcdef12"
    assert not selector.cache_path(tmp_path, read_only=True).exists()


@pytest.mark.parametrize("read_only", [True, False])
@pytest.mark.parametrize("alias", ["sdk", "dg", "cache", "tmp"])
def test_never_follow_version_aliases(tmp_path, image, read_only, alias):
    nas = tmp_path / "nas"
    old = tmp_path / "old"
    old.mkdir()
    path = nas / "sdk-2.2.2"
    if alias != "sdk":
        path /= "dg-1.1.0"
    if alias in {"cache", "tmp"}:
        path /= alias
    path.parent.mkdir(parents=True)
    path.symlink_to(old)
    private = selector.cache_path(nas, read_only=read_only)
    assert private.is_dir() and private.parent == tmp_path
    assert not list(old.iterdir())


@pytest.mark.parametrize("read_only", [True, False])
@pytest.mark.parametrize(
    "problem", ["missing-sdk", "timeout", "unexpanded", "zero", "missing-dg", "unsafe"]
)
def test_unusable_version_gets_fresh_private_cache(
    tmp_path, image, monkeypatch, capsys, read_only, problem
):
    def fail(*args, **kwargs):
        if problem == "timeout":
            raise subprocess.TimeoutExpired("hgcc", 10)
        if problem == "missing-sdk":
            raise FileNotFoundError
        raise importlib.metadata.PackageNotFoundError("deep-gemm")

    if problem in {"missing-sdk", "timeout"}:
        monkeypatch.setattr(subprocess, "check_output", fail)
    elif problem == "missing-dg":
        monkeypatch.setattr(importlib.metadata, "version", fail)
    elif problem == "unsafe":
        image["dg"] = "1.1.0/../../other"
    else:
        image["sdk"] = "0.0.0" if problem == "zero" else "__HGGCCC_VER_MAJOR__"
    nas = tmp_path / "nas"
    nas.mkdir()
    first = selector.cache_path(nas, read_only=read_only)
    second = selector.cache_path(nas, read_only=read_only)
    assert first != second and first.is_dir() and second.is_dir()
    assert first.parent == second.parent == tmp_path
    assert not list(nas.iterdir())
    assert "private fallback" in capsys.readouterr().err
