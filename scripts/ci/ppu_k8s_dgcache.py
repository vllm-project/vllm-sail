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
from contextlib import suppress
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


def _candidates(source: Path):
    if not stat.S_ISDIR(source.lstat().st_mode):
        raise NotADirectoryError
    folder = source / "cache"
    try:
        info = folder.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError
        yield info.st_mtime_ns, folder
        return

    # Older flat exports have no cache/ folder.
    for entry in _entries(source):
        try:
            info = entry.lstat()
        except OSError:
            continue
        if stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode):
            yield info.st_mtime_ns, entry


def _folder_plan(folder):
    # Validate both wheel formats before budgeting and publishing cache/ as a
    # single unit. Do not let an incomplete kernel shadow a local JIT miss.
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError
    plan = [(folder, info)]
    kernels = invalid = 0
    for child in _entries(folder):
        items = list(_inventory(child))
        if not items:
            continue
        if child.name.startswith("kernel."):
            files = {p: s.st_size for p, s in items if stat.S_ISREG(s.st_mode)}
            if not files.get(child / "kernel.cu") or not (
                files.get(child / "kernel.cubin") or files.get(child / "kernel.hgbin")
            ):
                invalid += 1
                continue
            kernels += 1
        plan.extend(items)
    return plan, kernels, invalid


def _publish(entry, plan, pending, destination):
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
        if not os.path.samestat(current, info) or current.st_mode != info.st_mode:
            raise OSError("cache entry replaced while copying")
        # A concurrent writer can publish a sibling kernel under cache/.
        # Keep the original inventory and strictly recheck every entry in it.
        if path == entry and entry.name == "cache":
            continue
        if current.st_mtime_ns != info.st_mtime_ns or current.st_size != info.st_size:
            raise OSError("cache entry changed while copying")
    pending.replace(destination / entry.name)


def seed(source: Path, cache: Path, budget: int = 1024 * 1024 * 1024) -> None:
    start = time.monotonic()
    candidates = []
    copied = copied_bytes = copied_kernels = over_budget = invalid = errors = 0
    status, phase = "ok", "scan"
    pending = cache / "pending_dir"
    try:
        destination = cache / "warm"
        candidates.extend(_candidates(source))
        candidates.sort(reverse=True)
        for index, (_, entry) in enumerate(candidates):
            if copied_bytes == budget:
                over_budget += len(candidates) - index
                break
            try:
                phase = "inventory"
                if entry.name == "cache":
                    plan, kernels, skipped = _folder_plan(entry)
                    invalid += skipped
                else:
                    plan, kernels = list(_inventory(entry)), 0
                size = sum(s.st_size for _, s in plan if stat.S_ISREG(s.st_mode))
                if not size:
                    continue
                if size > budget - copied_bytes:
                    over_budget += 1
                    continue
                phase = "copy"
                pending.mkdir(exist_ok=True)
                _publish(entry, plan, pending / entry.name, destination)
                copied += 1
                copied_bytes += size
                copied_kernels += kernels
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
        # timeout -k can kill the process during a large staging cleanup.
        print(
            f"[dgcache] seed status={status} phase={phase} scanned={len(candidates)} "
            f"copied={copied} copied_bytes={copied_bytes} budget_bytes={budget} "
            f"copied_kernels={copied_kernels} "
            f"skipped_budget={over_budget} invalid={invalid} errors={errors} "
            f"elapsed_ms={int((time.monotonic() - start) * 1000)}",
            file=sys.stderr,
            flush=True,
        )
        shutil.rmtree(pending, ignore_errors=True)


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
    proc = None
    pending_signal = None

    def forward(signum, _frame):
        nonlocal pending_signal
        if proc is None:
            pending_signal = signum
        elif proc.returncode is None:
            # The recipe shell runs the Python runner in the foreground.
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signum)

    previous = {
        sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT)
    }
    fd = None
    attempts = published = "unknown"
    try:
        with suppress(AttributeError, ImportError, OSError):
            fd = _watch_jit(cache)
        with subprocess.Popen(command, start_new_session=True) as proc:
            if pending_signal is not None:
                forward(pending_signal, None)
            rc = proc.wait()
        return rc if rc >= 0 else 128 - rc
    finally:
        if fd is not None:
            try:
                attempts, published = _jit_counts(fd)
            except OSError:
                pass
            finally:
                os.close(fd)
        print(
            f"[dgcache] jit_attempts={attempts} published={published}",
            file=sys.stderr,
            flush=True,
        )
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        sys.exit(run_with_jit_stats(Path(sys.argv[2]), sys.argv[3:]))
    signal.signal(signal.SIGTERM, _on_timeout)
    seed(Path(sys.argv[1]), Path(sys.argv[2]))
