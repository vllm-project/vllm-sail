# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the native Triton PPU cache layout and PR staging."""

import base64
import errno
import json
import os
from types import SimpleNamespace

import pytest

from scripts.ci import ppu_k8s_triton_seed as triton


def _group(source, destination, tag=1, arch=89):
    # FileCacheManager writes the index last. PPU's .cubin alias is not indexed.
    digest = bytes([tag]) * 32
    key = base64.b32encode(digest).decode().rstrip("=")
    group = source / key
    group.mkdir(parents=True)
    final = destination / key
    metadata = {
        "cache_dir": str(final),
        "cache_file_name": "add",
        "hash": digest.hex(),
        "backend_name": "ppu",
        "target": {"backend": "cuda", "arch": arch, "warp_size": 32},
        "arch": f"sm{arch}",
        "name": "add_01",
        "num_warps": 4,
        "num_ctas": 1,
        "shared": 0,
        "global_scratch_size": 0,
        "global_scratch_align": 1,
        "profile_scratch_size": 0,
        "profile_scratch_align": 1,
        "launch_cooperative_grid": False,
        "launch_pdl": False,
    }
    (group / "add.json").write_text(json.dumps(metadata))
    (group / "add.source").write_text("ir")
    (group / "add.hgbin").write_bytes(b"kernel")
    (group / "add.cubin").symlink_to("add.hgbin")
    _index(group, final, ["add.source", "add.hgbin", "add.json"])
    return group


def _index(group, final, names):
    paths = {name: str(final / name) for name in names}
    (group / "__grp__add.json").write_text(json.dumps({"child_paths": paths}))


def _seed(source, destination, budget=1 << 20):
    triton.seed(
        source, destination, target=("cuda", 89, 32), max_bytes=budget, timeout_s=10
    )


def _size(group):
    return sum(p.stat().st_size for p in group.iterdir() if not p.is_symlink())


def test_mixed_directory_only_seeds_local_target_at_exact_budget(tmp_path, capsys):
    source, local = tmp_path / "nas", tmp_path / "local"
    first = _group(source, local)
    second = _group(source, local, 2)
    _group(source, local, 3, arch=80)
    budget = _size(first) + _size(second)
    (first / "host.so").write_bytes(b"host")
    (first / "add.autotune.json").write_text("{}")
    (first / "tmp.pid_123").mkdir()
    (first / "tmp.pid_123" / "add.hgbin").write_bytes(b"partial")
    (source / "tmp.pid_999").mkdir()
    (source / ("A" * 52)).symlink_to(first)

    _seed(source, local, budget)
    assert {p.name for p in local.iterdir()} == {first.name, second.name}
    for group in (first, second):
        staged = local / group.name
        index = staged / "__grp__add.json"
        children = json.loads(index.read_text())["child_paths"]
        assert {p.name for p in staged.iterdir()} == {
            *children,
            "add.cubin",
            index.name,
        }
        for name, path in children.items():
            assert path == str(staged / name)
            assert (staged / name).read_bytes() == (group / name).read_bytes()
        assert os.readlink(staged / "add.cubin") == "add.hgbin"
    (local / first.name / "add.hgbin").write_bytes(b"pr")
    assert (first / "add.hgbin").read_bytes() == b"kernel"
    log = capsys.readouterr().err
    assert f"copied_bytes={budget}" in log and "other_target=1" in log
    assert str(source) not in log and first.name not in log


def _assert_only_valid_sibling(tmp_path):
    source, local = tmp_path / "nas", tmp_path / "local"
    good = _group(source, local, 2)
    _seed(source, local)
    assert list(local.iterdir()) == [local / good.name]


@pytest.mark.parametrize(
    "field",
    [
        "cache_dir",
        "cache_file_name",
        "hash",
        "target",
        "arch",
        "backend_name",
        "shared",
    ],
)
def test_invalid_metadata(tmp_path, field):
    bad = _group(tmp_path / "nas", tmp_path / "local")
    meta = bad / "add.json"
    data = json.loads(meta.read_text())
    if field == "shared":
        del data[field]
    else:
        data[field] = "wrong"
    meta.write_text(json.dumps(data))
    _assert_only_valid_sibling(tmp_path)


@pytest.mark.parametrize(
    "field, value",
    [
        ("shared", None),
        ("shared", -1),
        ("num_warps", "4"),
        ("num_ctas", 0),
        ("num_warps", True),
        ("invalid-field", 0),
    ],
)
def test_malformed_launch_metadata_skips_only_that_group(tmp_path, field, value):
    group = _group(tmp_path / "nas", tmp_path / "local")
    meta = group / "add.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), field: value}))
    _assert_only_valid_sibling(tmp_path)


@pytest.mark.parametrize(
    "extra", ["add.so", "add.autotune.json", "../target", "add.xyz"]
)
def test_reject_unexpected_group_members(tmp_path, extra):
    source, local = tmp_path / "nas", tmp_path / "local"
    bad = _group(source, local)
    (bad / extra).write_text("secret")
    _index(bad, local / bad.name, ["add.hgbin", "add.json", extra])
    _assert_only_valid_sibling(tmp_path)


@pytest.mark.parametrize(
    "damage",
    "missing empty index metadata link absolute alias directory index_link missing_input fifo path".split(),
)
def test_reject_incomplete_or_aliased_groups(tmp_path, damage):
    bad = _group(tmp_path / "nas", tmp_path / "local")
    index = bad / "__grp__add.json"
    binary = bad / "add.hgbin"
    if damage == "missing":
        binary.unlink()
    elif damage == "missing_input":
        (bad / "add.source").unlink()
    elif damage == "empty":
        binary.write_bytes(b"")
    elif damage == "index":
        index.write_text("{")
    elif damage == "metadata":
        (bad / "add.json").write_text("[]")
    elif damage == "path":
        data = json.loads(index.read_text())
        data["child_paths"]["add.hgbin"] = str(binary)
        index.write_text(json.dumps(data))
    elif damage in ("link", "index_link"):
        item = binary if damage == "link" else index
        real = item.rename(bad / "original")
        item.symlink_to(real)
    elif damage in ("absolute", "alias"):
        link = bad / "add.cubin"
        link.unlink()
        link.symlink_to(binary if damage == "absolute" else "../other.hgbin")
    elif damage == "directory":
        binary.unlink()
        binary.mkdir()
    elif damage == "fifo":
        binary.unlink()
        os.mkfifo(binary)
    _assert_only_valid_sibling(tmp_path)


@pytest.mark.parametrize("change", ["index", "binary", "key", "new_sibling"])
def test_rechecks_after_copy_without_invalidating_unrelated_groups(
    tmp_path, monkeypatch, change
):
    source, local = tmp_path / "nas", tmp_path / "local"
    group = _group(source, local)
    other = _group(source, local, 2)
    original = triton._copy

    def mutate(file, path, size):
        original(file, path, size)
        assert not local.exists()
        if path.parent.name == group.name and path.name == "add.hgbin":
            if change == "index":
                index = group / "__grp__add.json"
                fresh = group / "tmp"
                fresh.write_bytes(index.read_bytes())
                fresh.replace(index)
            elif change == "binary":
                (group / "add.hgbin").write_bytes(b"changed")
            elif change == "key":
                group.rename(source / "old")
                group.mkdir()
            else:
                (source / "tmp.pid_123").mkdir()

    monkeypatch.setattr(triton, "_copy", mutate)
    _seed(source, local)
    assert (local / other.name).is_dir()
    assert (local / group.name).exists() == (change == "new_sibling")


@pytest.mark.parametrize("problem", ["bytes", "disk", "timeout", "error", "interrupt"])
def test_failed_seed_leaves_no_publish_or_partial_staging(
    tmp_path, monkeypatch, problem
):
    source, local = tmp_path / "nas", tmp_path / "local"
    a, b = _group(source, local), _group(source, local, 2)
    budget = _size(a) + _size(b)
    expected = OSError
    if problem == "bytes":
        budget -= 1
    elif problem == "disk":
        monkeypatch.setattr(
            triton.shutil, "disk_usage", lambda _: SimpleNamespace(free=0)
        )
    elif problem == "timeout":
        ticks = iter([0, 1, 2, 3, 4, 5, 20])
        monkeypatch.setattr(triton.time, "monotonic", lambda: next(ticks, 20))
        expected = TimeoutError
    else:

        def fail(*args):
            if problem == "interrupt":
                raise KeyboardInterrupt
            raise OSError(errno.EIO, "read failed")

        monkeypatch.setattr(triton, "_copy", fail)
        if problem == "interrupt":
            expected = KeyboardInterrupt
    with pytest.raises(expected):
        _seed(source, local, budget)
    assert list(tmp_path.iterdir()) == [source]


def test_never_follows_source_alias_or_replaces_existing_local(tmp_path):
    source, local = tmp_path / "nas", tmp_path / "local"
    _group(source, local)
    alias = tmp_path / "alias"
    alias.symlink_to(source)
    with pytest.raises(OSError):
        _seed(alias, local)
    assert not local.exists()
    local.mkdir()
    with pytest.raises(FileExistsError):
        _seed(source, local)
    assert not list(local.iterdir())
