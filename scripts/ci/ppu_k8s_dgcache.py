# SPDX-License-Identifier: Apache-2.0
"""Seed and observe the private DeepGEMM cache in a PR Fast Sanity pod."""

import os
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path


def _entries(directory):
    with os.scandir(directory) as entries:
        for entry in entries:
            if not entry.name.startswith((".", "tmp")):
                yield Path(entry.path)


def _inventory(path):
    info = path.lstat()
    if stat.S_ISREG(info.st_mode):
        yield path, info
    elif stat.S_ISDIR(info.st_mode):
        yield path, info
        for child in _entries(path):
            yield from _inventory(child)


class _SeedTimeout(Exception):
    pass


def _on_timeout(signum, frame):
    raise _SeedTimeout


def _candidates(source: Path, nested: bool):
    with os.scandir(source) as entries:
        for entry in entries:
            if entry.name.startswith((".", "tmp")) or entry.name == "cache":
                continue
            if nested and not entry.name.startswith("kernel."):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode) or (
                not nested and stat.S_ISREG(info.st_mode)
            ):
                yield info.st_mtime_ns, Path(entry.path)


def _publish(entry, plan, pending, destination):
    # Build privately and publish just this entry. A sibling can be replaced
    # on the NAS without invalidating this kernel.
    for path, info in plan:
        target = pending / path.relative_to(entry)
        if stat.S_ISDIR(info.st_mode):
            target.mkdir()
        else:
            shutil.copyfile(path, target, follow_symlinks=False)
            if target.is_symlink() or target.stat().st_size != info.st_size:
                raise OSError("cache file changed while copying")
    for path, info in plan:
        current = path.lstat()
        if current.st_ino != info.st_ino or current.st_mtime_ns != info.st_mtime_ns:
            raise OSError("cache entry changed while copying")
    pending.replace(destination / entry.name)


def seed(source: Path, cache: Path, budget: int = 512 * 1024 * 1024) -> None:
    start = time.monotonic()
    candidates = []
    copied = copied_bytes = over_budget = invalid = errors = 0
    status, phase = "ok", "scan"
    pending = cache / "pending_dir"
    try:
        # DeepGEMM looks up $DG_JIT_CACHE_DIR/cache/kernel.<name>.<digest>.
        # Keep the flat layout for older exports without a cache/ directory.
        destination = cache / "warm"
        if not stat.S_ISDIR(source.lstat().st_mode):
            raise NotADirectoryError
        try:
            mode = (source / "cache").lstat().st_mode
        except FileNotFoundError:
            nested = False
        else:
            if not stat.S_ISDIR(mode):
                raise NotADirectoryError
            nested = True
            source /= "cache"
            destination /= "cache"
            destination.mkdir()
        candidates.extend(_candidates(source, nested))
        candidates.sort(reverse=True)
        for index, (_, entry) in enumerate(candidates):
            if copied_bytes == budget:
                over_budget += len(candidates) - index
                break
            try:
                phase = "inventory"
                plan = list(_inventory(entry))
                files = {p: s.st_size for p, s in plan if stat.S_ISREG(s.st_mode)}
                size = sum(files.values())
                # DeepGEMM wheels use either binary name alongside kernel.cu.
                if not size or (
                    nested
                    and not (
                        files.get(entry / "kernel.cu")
                        and (
                            files.get(entry / "kernel.cubin")
                            or files.get(entry / "kernel.hgbin")
                        )
                    )
                ):
                    invalid += 1
                    continue
                if size > budget - copied_bytes:
                    over_budget += 1
                    continue
                phase = "copy"
                pending.mkdir(exist_ok=True)
                _publish(entry, plan, pending / entry.name, destination)
                copied += 1
                copied_bytes += size
            except OSError:
                # A concurrent writer may have changed or evicted this entry.
                errors += 1
                shutil.rmtree(pending, ignore_errors=True)
        phase = "done"
    except _SeedTimeout:
        status = "timeout"
    except OSError:
        status = "unavailable"
    finally:
        shutil.rmtree(pending, ignore_errors=True)
        print(
            f"[dgcache] seed status={status} phase={phase} scanned={len(candidates)} "
            f"copied={copied} copied_bytes={copied_bytes} budget_bytes={budget} "
            f"skipped_budget={over_budget} invalid={invalid} errors={errors} "
            f"elapsed_ms={int((time.monotonic() - start) * 1000)}",
            file=sys.stderr,
        )


# Linux inotify events on the two pod-local directories. Install the watches
# after seeding so the atomic moves made above never count as JIT builds.
IN_MOVED_TO = 0x80
IN_CREATE = 0x100
IN_Q_OVERFLOW = 0x4000
IN_IGNORED = 0x8000
IN_DONT_FOLLOW = 0x02000000
IN_ISDIR = 0x40000000


def _watch_jit(cache: Path) -> int:
    import ctypes

    libc = ctypes.CDLL(None)
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError
    try:
        for name, event in (("tmp", IN_CREATE), ("cache", IN_MOVED_TO)):
            path = cache / name
            path.mkdir(exist_ok=True)
            watch = libc.inotify_add_watch(
                fd, os.fsencode(path), event | IN_DONT_FOLLOW
            )
            if watch < 0:
                raise OSError
    except OSError:
        os.close(fd)
        raise
    return fd


def _jit_counts(fd: int) -> tuple[int, int]:
    # DeepGEMM Compiler::build creates tmp/<pid>-<hex>-<hex>-<hex> before
    # each compile. Ranks racing on a miss can only publish one kernel.
    header = struct.Struct("=iIII")
    attempts = published = 0
    while True:
        try:
            events = os.read(fd, 65536)
        except BlockingIOError:
            return attempts, published
        if not events:
            raise OSError
        offset = 0
        while offset < len(events):
            _, mask, _, length = header.unpack_from(events, offset)
            offset += header.size
            name = events[offset : offset + length].rstrip(b"\0")
            offset += length
            if mask & (IN_Q_OVERFLOW | IN_IGNORED):
                raise OSError
            if not mask & IN_ISDIR:
                continue
            if mask & IN_CREATE and re.fullmatch(rb"[0-9]+(?:-[0-9a-f]{8}){3}", name):
                attempts += 1
            elif mask & IN_MOVED_TO and name.startswith(b"kernel."):
                published += 1


def run_with_jit_stats(cache: Path, command: list[str]) -> int:
    try:
        fd = _watch_jit(cache)
    except (AttributeError, ImportError, OSError):
        fd = None

    attempts = published = "unknown"
    try:
        result = subprocess.run(command, check=False)
        return result.returncode if result.returncode >= 0 else 128 - result.returncode
    finally:
        if fd is not None:
            try:
                attempts, published = _jit_counts(fd)
            except OSError:
                pass
            finally:
                os.close(fd)
        print(
            f"[dgcache] jit_attempts={attempts} published={published}", file=sys.stderr
        )


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        sys.exit(run_with_jit_stats(Path(sys.argv[2]), sys.argv[3:]))
    signal.signal(signal.SIGTERM, _on_timeout)
    seed(Path(sys.argv[1]), Path(sys.argv[2]))
