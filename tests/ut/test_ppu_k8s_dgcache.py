# SPDX-License-Identifier: Apache-2.0
import os
import struct
import sys

import pytest

from scripts.ci import ppu_k8s_dgcache as dgcache

IN_CREATE = 0x100
IN_MOVED_TO = 0x80
IN_ISDIR = 0x40000000


def _kernel(source, name, mtime, size=4096, binary="kernel.hgbin"):
    entry = source / "cache" / f"kernel.gemm.{name}"
    entry.mkdir(parents=True)
    (entry / "kernel.cu").write_bytes(b"code")
    (entry / binary).write_bytes(b"x" * (size - 4))
    os.utime(entry, (mtime, mtime))
    return entry


def test_nested_seed_fits_individual_kernels_and_preserves_layout(tmp_path, capsys):
    source, cache = tmp_path / "nas", tmp_path / "local"
    warm = cache / "warm" / "cache"
    warm.parent.mkdir(parents=True)
    _kernel(source, "z-old", 1)
    keep = [_kernel(source, "b", 2), _kernel(source, "a", 3, binary="kernel.cubin")]
    _kernel(source, "oversize", 4, size=8193)
    (source / "cache" / "kernel.link").symlink_to(keep[0])
    (source / "cache" / "other").mkdir()
    (source / "unrelated").write_text("ignored")

    dgcache.seed(source, cache, budget=8192)

    assert list(warm.parent.iterdir()) == [warm]
    assert {p.name for p in warm.iterdir()} == {p.name for p in keep}
    for entry in keep:
        for path in entry.iterdir():
            assert (warm / entry.name / path.name).read_bytes() == path.read_bytes()
    log = capsys.readouterr().err
    assert "status=ok phase=done scanned=4 copied=2 copied_bytes=8192" in log
    assert "skipped_budget=2 invalid=0 errors=0" in log
    assert "elapsed_ms=" in log and str(source) not in log and keep[0].name not in log


@pytest.mark.parametrize("binary", ["kernel.cubin", "kernel.hgbin"])
def test_nested_seed_skips_incomplete_kernels_and_symlinked_cache(
    tmp_path, capsys, binary
):
    source, cache = tmp_path / "nas", tmp_path / "local"
    warm = cache / "warm"
    warm.mkdir(parents=True)
    good = _kernel(source, "good", 1, binary=binary)
    bad = _kernel(source, "broken", 2, binary=binary)
    (bad / "kernel.cu").unlink()
    (bad / "kernel.cu").symlink_to(good / "kernel.cu")
    (_kernel(source, "empty", 3, binary=binary) / binary).write_bytes(b"")
    (_kernel(source, "missing", 4, binary=binary) / binary).unlink()
    link = _kernel(source, "linked", 5, binary=binary) / binary
    link.unlink()
    link.symlink_to(good / binary)
    (_kernel(source, "no-code", 6, binary=binary) / "kernel.cu").write_bytes(b"")
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / "cache").symlink_to(source / "cache")
    dgcache.seed(alias, cache)
    assert not list(warm.iterdir())
    assert "status=unavailable" in capsys.readouterr().err

    dgcache.seed(source, cache)
    assert list((warm / "cache").iterdir()) == [warm / "cache" / good.name]
    assert "invalid=5" in capsys.readouterr().err


def test_scan_timeout_reports_partial_inventory(tmp_path, monkeypatch, capsys):
    def interrupt(source, nested):
        yield 1, source / "kernel.first"
        raise dgcache._SeedTimeout

    monkeypatch.setattr(dgcache, "_candidates", interrupt)
    dgcache.seed(tmp_path, tmp_path / "local")
    assert "status=timeout phase=scan scanned=1 copied=0" in capsys.readouterr().err


def test_timeout_retains_published_kernel_and_reports_progress(
    tmp_path, monkeypatch, capsys
):
    source, cache = tmp_path / "nas", tmp_path / "local"
    warm = cache / "warm" / "cache"
    warm.parent.mkdir(parents=True)
    interrupted = _kernel(source, "interrupted", 1)
    good = _kernel(source, "good", 2)
    copyfile = dgcache.shutil.copyfile

    def interrupt(path, target, **kwargs):
        copyfile(path, target, **kwargs)
        if path.parent == interrupted:
            dgcache._on_timeout(None, None)

    monkeypatch.setattr(dgcache.shutil, "copyfile", interrupt)
    dgcache.seed(source, cache)
    assert list(warm.iterdir()) == [warm / good.name]
    assert not (cache / "pending_dir").exists()
    assert (
        "status=timeout phase=copy scanned=2 copied=1 copied_bytes=4096"
        in capsys.readouterr().err
    )


def _event(wd, mask, name=b""):
    # Linux struct inotify_event includes the padded name in len.
    payload = name.ljust((len(name) // 16 + 1) * 16, b"\0") if name else b""
    return struct.pack("=iIII", wd, mask, 0, len(payload)) + payload


@pytest.fixture
def queue():
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb"), os.fdopen(writer, "wb"):
        os.set_blocking(reader, False)
        yield reader, writer


def test_jit_counts_drain_padded_events_and_ignore_noise(queue):
    reader, writer = queue
    attempt = b"123-deadbeef-01234567-89abcdef"
    os.write(
        writer,
        _event(1, IN_CREATE | IN_ISDIR, attempt)
        + _event(1, IN_CREATE | IN_ISDIR, b"456-cafebabe-01234567-89abcdef")
        + _event(1, IN_CREATE, attempt)
        + _event(1, IN_CREATE | IN_ISDIR, attempt + b".bak")
        + _event(2, IN_MOVED_TO, b"kernel.file")
        + _event(2, IN_MOVED_TO | IN_ISDIR, b"other")
        + _event(2, IN_MOVED_TO | IN_ISDIR, b"kernel.good"),
    )
    assert dgcache._jit_counts(reader) == (2, 1)
    assert dgcache._jit_counts(reader) == (0, 0)


@pytest.mark.parametrize(
    "wd,mask", [(-1, 0x4000), (1, 0x8000)], ids=["overflow", "ignored"]
)
def test_jit_counts_reject_incomplete_queue(queue, wd, mask):
    reader, writer = queue
    os.write(writer, _event(wd, mask))
    with pytest.raises(OSError):
        dgcache._jit_counts(reader)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux inotify")
def test_jit_stats_count_two_ranks_publishing_one_kernel(tmp_path, capsys):
    code = """
from pathlib import Path
import sys
root = Path(sys.argv[1])
for pid in (101, 102):
    work = root / "tmp" / f"{pid}-deadbeef-01234567-89abcdef"
    work.mkdir()
work.rename(root / "cache" / "kernel.fused.hash")
"""
    command = [sys.executable, "-c", code, str(tmp_path)]
    assert dgcache.run_with_jit_stats(tmp_path, command) == 0
    assert "jit_attempts=2 published=1" in capsys.readouterr().err


@pytest.mark.parametrize("failure", ["watch", "read"])
def test_jit_failure_preserves_single_execution_and_exit_code(
    tmp_path, monkeypatch, capsys, failure
):
    def fail(_):
        raise OSError("private detail")

    watch = fail if failure == "watch" else lambda _: os.open(os.devnull, os.O_RDONLY)
    monkeypatch.setattr(dgcache, "_watch_jit", watch)
    monkeypatch.setattr(dgcache, "_jit_counts", fail)
    marker = tmp_path / "runs"
    code = 'import sys; open(sys.argv[1], "a").write("x"); sys.exit(23)'
    command = [sys.executable, "-c", code, str(marker)]
    assert dgcache.run_with_jit_stats(tmp_path, command) == 23
    assert marker.read_text() == "x"
    err = capsys.readouterr().err
    assert "jit_attempts=unknown" in err
    assert "private detail" not in err
