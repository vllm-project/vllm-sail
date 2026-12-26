# SPDX-License-Identifier: Apache-2.0
"""Read and publish framework-independent DeepGEMM snapshots."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import deepgemm_snapshot as dg
from scripts.ci import publish_deepgemm_snapshot as writer
from scripts.ci import restore_deepgemm_snapshot as recipe

KEY = "kernel.fp8_deep_gemm." + "a" * 32


def make_snapshot(root: Path, binary: str = "kernel.cubin") -> Path:
    store = root / "v1/2.2.2-build/1.0+custom/ZW-M890P"
    revision = store / "snapshots/v000000000001"
    kernel = revision / "cache" / KEY
    kernel.mkdir(parents=True)
    files = {"kernel.cu": b"src", binary: b"compiled"}
    for name, data in files.items():
        (kernel / name).write_bytes(data)
    manifest = {KEY: {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
    (revision / "manifest.json").write_text(json.dumps(manifest))
    (store / "current").symlink_to("snapshots/v000000000001")
    return store


@pytest.mark.parametrize("binary", ["kernel.cubin", "kernel.hgbin"])
def test_shared_snapshot_is_private_after_restore(tmp_path, monkeypatch, binary):
    store = make_snapshot(tmp_path, binary)
    monkeypatch.setattr(recipe, "version", lambda name: "1.0+custom")
    monkeypatch.setattr(
        recipe.subprocess,
        "check_output",
        lambda *a, **kw: "Release version 2.2.2-build\n",
    )
    assert recipe.runtime_namespace(tmp_path, "zhenwu_m890") == store
    assert recipe.runtime_namespace(tmp_path, "zhenwu_810e") != store
    private = tmp_path / "work"
    assert dg.restore(store, private) == 1
    file = private / "cache" / KEY / binary
    assert file.read_bytes() == b"compiled"
    file.write_bytes(b"private")
    assert (store / "current/cache" / KEY / binary).read_bytes() == b"compiled"
    assert set(private.iterdir()) == {private / "cache"}


@pytest.mark.parametrize("problem", ["content", "symlink", "pointer", "traversal"])
def test_bad_snapshot_never_exposes_partial_cache(tmp_path, problem):
    store = make_snapshot(tmp_path)
    entry = store / "current/cache" / KEY
    if problem == "content":
        (entry / "kernel.cubin").write_bytes(b"corrupt")
    elif problem == "symlink":
        (entry / "kernel.cubin").unlink()
        (entry / "kernel.cubin").symlink_to(entry / "kernel.cu")
    elif problem == "pointer":
        (store / "current").unlink()
        (store / "current").symlink_to("../another")
    else:
        (store / "current/manifest.json").write_text(json.dumps({"../outside": {}}))
    private = tmp_path / "private"
    with pytest.raises(ValueError):
        dg.restore(store, private)
    assert not (private / "cache").exists()


def warmup(tmp_path, index):
    source = tmp_path / str(index)
    kernel = source / "cache" / f"kernel.fp8_deep_gemm.{index:032x}"
    kernel.mkdir(parents=True)
    (kernel / "kernel.cu").write_text(f"source-{index}")
    (kernel / "kernel.cubin").write_text(f"binary-{index}")
    return source


def test_extend_foreign_snapshot_and_roll_back(tmp_path):
    # The existing fixture models a snapshot published outside this repository.
    store = make_snapshot(tmp_path)
    original = store / "snapshots/v000000000001/cache" / KEY / "kernel.cubin"
    second = writer.publish(store, warmup(tmp_path, 2))
    current = store / "current/cache" / KEY / "kernel.cubin"
    assert os.path.samefile(original, current)
    assert dg.restore(store, tmp_path / "second") == 2
    assert writer.rollback(store, "v000000000001") == "v000000000001"
    assert dg.restore(store, tmp_path / "first") == 1
    writer.rollback(store, second)
    for index in (3, 4, 5):
        writer.publish(store, warmup(tmp_path, index))
    assert writer.revisions(store / "snapshots") == [
        "v000000000003",
        "v000000000004",
        "v000000000005",
    ]
    assert dg.restore(store, tmp_path / "final") == 5
    assert current.read_bytes() == b"compiled"
    with pytest.raises(FileNotFoundError):
        writer.rollback(store, second)
    assert dg.current(store) == "v000000000005"


@pytest.mark.parametrize("same_source", [True, False])
def test_existing_key_never_overwrites_or_blocks_new_keys(
    tmp_path, capsys, same_source
):
    store = make_snapshot(tmp_path)
    head = dg.current(store)
    old, manifest = dg.manifest(store, head)
    incoming = warmup(tmp_path, 1)
    common = next((incoming / "cache").iterdir())
    common = common.rename(common.with_name(KEY))
    if same_source:
        (common / "kernel.cu").write_bytes(b"src")
    assert writer.publish(store, incoming) == head
    warning = f"source mismatch for {KEY}"
    assert (warning in capsys.readouterr().err) == (not same_source)
    new_key = next((warmup(tmp_path, 2) / "cache").iterdir())
    new_key.rename(common.with_name(new_key.name))
    latest = writer.publish(store, incoming)
    assert (warning in capsys.readouterr().err) == (not same_source)
    assert writer.revisions(store / "snapshots") == [head, latest]
    path, merged = dg.manifest(store, latest)
    assert set(merged) == {KEY, new_key.name}
    assert merged[KEY] == manifest[KEY]
    for name in manifest[KEY]:
        assert (path / KEY / name).samefile(old / KEY / name)
    assert dg.restore(store, tmp_path / "private") == 2


def test_corrupt_published_binary_blocks_incremental_publish(tmp_path):
    store = make_snapshot(tmp_path)
    head = dg.current(store)
    (store / "current/cache" / KEY / "kernel.cubin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="verification failed"):
        writer.publish(store, warmup(tmp_path, 1))
    assert dg.current(store) == head
    assert writer.revisions(store / "snapshots") == [head]


def test_untrusted_input_cannot_replace_current(tmp_path):
    store = make_snapshot(tmp_path)
    before = dg.current(store)
    conflict = warmup(tmp_path, 1)
    kernel = next((conflict / "cache").iterdir())
    kernel = kernel.rename(kernel.with_name(KEY))
    (kernel / "kernel.cubin").unlink()
    (kernel / "kernel.cubin").symlink_to(kernel / "kernel.cu")
    with pytest.raises(ValueError):
        writer.publish(store, conflict)
    with (
        writer.writer(store),
        pytest.raises(TimeoutError),
        writer.writer(store, timeout=0),
    ):
        pytest.fail("a second publisher acquired the namespace lock")
    assert dg.current(store) == before
    assert dg.restore(store, tmp_path / "unchanged") == 1


def test_failed_switches_preserve_last_three_commits(tmp_path, monkeypatch):
    store = dg.namespace(tmp_path, "sdk", "lib", "board")
    versions = store / "snapshots"
    inputs = [warmup(tmp_path, i) for i in range(4)]

    def fail_switch(*args):
        raise OSError("switch failed")

    with monkeypatch.context() as fault:
        fault.setattr(writer, "select", fail_switch)
        with pytest.raises(OSError):
            writer.publish(store, inputs[0])
    assert writer.revisions(versions) == []
    names = [writer.publish(store, source) for source in inputs[:3]]
    with monkeypatch.context() as fault:
        fault.setattr(writer, "select", fail_switch)
        for _ in range(2):
            with pytest.raises(OSError):
                writer.publish(store, inputs[3])
    assert writer.revisions(versions) == names
    assert dg.current(store) == names[-1]
    latest = writer.publish(store, inputs[3])
    assert writer.revisions(versions) == [*names[1:], latest]
    assert dg.restore(store, tmp_path / "restored") == 4


def test_reconcile_interrupted_update_and_retry_gc(tmp_path, monkeypatch):
    store = make_snapshot(tmp_path)
    versions = store / "snapshots"
    active = versions / dg.current(store) / ".pending"
    active.touch()
    orphan = versions / "v000000000002"
    orphan.mkdir()
    (orphan / ".pending").touch()
    (versions / ".building").mkdir()
    with writer.writer(store):
        assert not active.exists() and not orphan.exists()
        assert not (versions / ".building").exists()

    def busy(path):
        raise OSError("busy")

    sources = [warmup(tmp_path, i) for i in range(3)]
    writer.publish(store, sources[0])
    writer.publish(store, sources[1])
    with monkeypatch.context() as fault:
        fault.setattr(writer.shutil, "rmtree", busy)
        latest = writer.publish(store, sources[2])
    assert dg.current(store) == latest
    assert (versions / ".expired").exists()
    assert len(writer.revisions(versions)) == 3
    assert dg.restore(store, tmp_path / "private") == 4
    assert writer.publish(store, sources[2]) == latest
    assert not (versions / ".expired").exists()


def test_offline_cli_merges_concurrent_publishers(tmp_path):
    cli = [
        sys.executable,
        "-IB",
        writer.__file__,
        "--root",
        str(tmp_path),
        "--sdk",
        "sdk",
        "--version",
        "lib+1",
        "--board",
        "ZW-M890P",
    ]
    first, second = warmup(tmp_path, 1), warmup(tmp_path, 2)
    for source in (first, second):
        common = source / "cache" / KEY
        common.mkdir()
        (common / "kernel.cu").write_text("shared source")
        (common / "kernel.cubin").write_text(source.name)
    with subprocess.Popen([*cli, "--publish", first]) as proc:
        subprocess.run([*cli, "--publish", second], check=True)
        assert proc.wait(timeout=15) == 0
    store = dg.namespace(tmp_path, "sdk", "lib+1", "ZW-M890P")
    assert dg.restore(store, tmp_path / "full") == 3
    original = store / "snapshots/v000000000001/cache" / KEY / "kernel.cubin"
    assert original.samefile(store / "current/cache" / KEY / "kernel.cubin")
    subprocess.run([*cli, "--rollback", "v000000000001"], check=True)
    assert dg.restore(store, tmp_path / "rolled-back") == 2


def test_recipe_restore_precedes_platform_import():
    ci = Path(__file__).resolve().parents[2] / "scripts/ci"
    pod = (ci / "ppu_k8s_pod_entrypoint.sh").read_text()
    entry = (ci / "ppu_e2e_recipe_sanity.sh").read_text()
    assert "dg_cache_root=$(mktemp -d /tmp/recipe-deepgemm." in pod
    assert 'DG_JIT_CACHE_DIR="${dg_cache_root}" DG_CACHE_DIR="${dg_cache_root}"' in pod
    assert entry.index("restore_deepgemm_snapshot.py") < entry.index(
        "record_phase platform_check"
    )
