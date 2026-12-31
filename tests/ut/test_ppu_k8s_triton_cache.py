# SPDX-License-Identifier: Apache-2.0
import importlib.metadata
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from scripts.ci import ppu_k8s_triton_cache as cache

TRITON = "3.7.1+v0.1.0.ppu2.2.0"


@pytest.fixture
def stack(tmp_path, monkeypatch):
    versions = {"sdk": "2.2.2", "triton": TRITON}
    monkeypatch.setattr(cache.versions, "sdk_version", lambda: versions["sdk"])
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return versions


def test_only_sdk_and_full_wheel_version_select_directory(tmp_path, stack, monkeypatch):
    root = tmp_path / "mount"
    root.mkdir()
    original = cache.prepare(root)
    assert original == root / "sdk-2.2.2" / f"triton-{TRITON}"
    (original / "warm").touch()
    for change in ({"sdk": "2.3.0"}, {"triton": "3.8.0"}, {"triton": TRITON + ".1"}):
        stack.update(change)
        assert not (cache.prepare(root) / "warm").exists()
        stack.update(sdk="2.2.2", triton=TRITON)
        assert (cache.prepare(root) / "warm").is_file()
    monkeypatch.setenv("PPU_CI_RECIPE_HARDWARE", "zhenwu_810e")
    monkeypatch.setenv("PPU_CI_RUNTIME_IMAGE_DIGEST", "@sha256:" + "b" * 64)
    assert cache.prepare(root) == original


@pytest.mark.parametrize("alias", ["root", "sdk", "wheel"])
@pytest.mark.parametrize("dangling", [True, False])
def test_reject_directory_aliases(tmp_path, stack, alias, dangling):
    root = tmp_path / "mount"
    old = tmp_path / "other"
    if not dangling:
        old.mkdir()
    leaf = root / cache.partition()
    link = {"root": root, "sdk": leaf.parent, "wheel": leaf}[alias]
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(old)
    assert cache.prepare(root).parent == tmp_path
    assert not old.exists() or not list(old.iterdir())


@pytest.mark.parametrize("failure", ["metadata", "hgcc", "path", "mount", "write"])
def test_failed_preflight_uses_fresh_private_directory(
    tmp_path, stack, failure, monkeypatch, capsys
):
    root = tmp_path / "mount"
    if failure != "mount":
        root.mkdir()

    def fail(*args, **kwargs):
        if failure == "metadata":
            raise importlib.metadata.PackageNotFoundError("triton")
        if failure == "hgcc":
            raise subprocess.TimeoutExpired("hgcc", 10)
        raise PermissionError

    if failure == "path":
        stack["triton"] = "3.7/../../other"
    elif failure == "metadata":
        monkeypatch.setattr(importlib.metadata, "version", fail)
    elif failure == "hgcc":
        monkeypatch.setattr(cache.versions, "sdk_version", fail)
    elif failure == "write":
        monkeypatch.setattr(tempfile, "TemporaryFile", fail)
    a, b = cache.prepare(root), cache.prepare(root)
    assert a != b and a.is_dir() and b.is_dir()
    assert a.parent == b.parent == tmp_path
    assert root.exists() == (failure != "mount")
    assert str(tmp_path) not in capsys.readouterr().err


def test_isolated_helper_uses_trusted_sibling(tmp_path):
    # No package installation required. The real worker image supplies hgcc.
    script = Path(cache.__file__)
    (tmp_path / "ppu_k8s_dgcache_path.py").write_text("raise AssertionError")
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(script),
            "shared",
            "zhenwu_m890",
            str(tmp_path),
            str(tmp_path / "absent"),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        env={
            **os.environ,
            "PPU_SDK": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": str(tmp_path),
        },
    )
    assert Path(result.stdout.strip()).is_dir()
    assert "private phase=versions" in result.stderr


def test_reader_prepares_empty_local_version_without_creating_nas(tmp_path, stack):
    root, nas = tmp_path / "local", tmp_path / "nas"
    local = cache.prepare(root, source=nas)
    assert local == root / cache.partition()
    assert not list(local.iterdir()) and not nas.exists()
    (local / "stale").touch()
    assert cache.prepare(root, source=nas).parent == tmp_path
    assert not nas.exists()
    assert cache.prepare(nas, source=nas).parent == tmp_path


@pytest.mark.parametrize("alias", ["root", "sdk"])
def test_local_path_cannot_redirect_writes_to_source(tmp_path, stack, alias):
    root, nas = tmp_path / "local", tmp_path / "nas"
    nas.mkdir()
    link = root if alias == "root" else (root / cache.partition()).parent
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(nas)
    assert cache.prepare(root, source=nas).parent == tmp_path
    assert not list(nas.iterdir())


@pytest.mark.parametrize("hardware, arch", [("zhenwu_m890", 89), ("zhenwu_810e", 80)])
def test_seed_selects_groups_for_current_board(tmp_path, stack, hardware, arch):
    from tests.ut.test_ppu_k8s_triton_seed import _group

    nas, root = tmp_path / "nas", tmp_path / "local"
    source = nas / cache.partition()
    dest = root / cache.partition()
    groups = {a: _group(source, dest, tag=a, arch=a) for a in (89, 80)}
    selected = cache.prepare(root, source=nas, hardware=hardware)
    assert selected == dest
    assert [entry.name for entry in selected.iterdir()] == [groups[arch].name]
    assert len(list(source.iterdir())) == 2


@pytest.mark.parametrize("failure", ["alias", "timeout", "budget"])
def test_seed_failure_never_exposes_existing_groups(
    tmp_path, stack, monkeypatch, failure
):
    root, nas = tmp_path / "local", tmp_path / "nas"
    source = nas / cache.partition()
    source.parent.mkdir(parents=True)
    if failure == "alias":
        source.symlink_to(tmp_path)
    else:
        source.mkdir()

    def failed(*args, **kwargs):
        assert failure != "alias"
        if failure == "timeout":
            raise TimeoutError
        raise OSError

    monkeypatch.setattr(cache, "seed", failed)
    selected = cache.prepare(root, source=nas, hardware="zhenwu_m890")
    assert selected.parent == tmp_path and not list(selected.iterdir())
