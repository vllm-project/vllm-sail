# SPDX-License-Identifier: Apache-2.0
"""Stage only complete native PPU Triton JIT groups in a fresh PR pod."""

import base64
import errno
import json
import keyword
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

# FileCacheManager uses the unpadded base32 encoding of the kernel's SHA-256.
_KEY = re.compile(r"[A-Z2-7]{52}")
_INDEX = re.compile(r"__grp__(@?[A-Za-z_][A-Za-z0-9_]{0,149})\.json")
_STAGES = {"source", "ttir", "ttgir", "llir", "hgbin", "json"}
# Consumed by CompiledKernel, PPUBackend.pack_metadata and HggcLauncher.
_LAUNCH_FIELDS = {
    "global_scratch_size",
    "global_scratch_align",
    "profile_scratch_size",
    "profile_scratch_align",
    "launch_cooperative_grid",
    "launch_pdl",
}
_MAX_JSON_BYTES = 1 << 20


class _InvalidGroup(Exception):
    pass


class _OtherTarget(Exception):
    pass


@contextmanager
def _directory(name, parent=None):
    # Pin each directory while checking its members. Never traverse NAS links.
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _snapshot(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_json(file):
    raw = file.read(_MAX_JSON_BYTES + 1)
    file.seek(0)
    if len(raw) > _MAX_JSON_BYTES:
        raise _InvalidGroup
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise _InvalidGroup from exc
    if not isinstance(data, dict):
        raise _InvalidGroup
    return data


def _members(directory, final, target, stack):
    # One kernel per native key. Ignore directories for host extensions,
    # autotuning and Triton's atomic-write staging area.
    with os.scandir(directory) as entries:
        indexes = (e.name for e in entries if e.name.startswith("__grp__"))
        index = next(indexes, "")
        match = _INDEX.fullmatch(index)
        if not match or next(indexes, None) is not None:
            raise _InvalidGroup
    stem = match[1]
    files = {}

    def member(name):
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(name, flags, dir_fd=directory)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise _InvalidGroup
        file = stack.enter_context(os.fdopen(fd, "rb", closefd=False))
        files[name] = file, info
        return file

    paths = _read_json(member(index)).get("child_paths")
    metadata = stem + ".json"
    binary = stem + ".hgbin"
    if (
        not isinstance(paths, dict)
        or not {metadata, binary} <= paths.keys() <= {f"{stem}.{s}" for s in _STAGES}
        or any(path != str(final / name) for name, path in paths.items())
    ):
        raise _InvalidGroup

    meta = _read_json(member(metadata))
    backend, arch, warp_size = target
    if not isinstance(meta.get("target"), dict):
        raise _InvalidGroup
    if meta["target"] != {"backend": backend, "arch": arch, "warp_size": warp_size}:
        raise _OtherTarget
    digest = meta.get("hash")
    # CompiledKernel builds a namedtuple and uses these launch limits
    # directly. Reject malformed values before publishing the group.
    if any(
        not field.isidentifier() or field.startswith("_") or keyword.iskeyword(field)
        for field in meta
    ):
        raise _InvalidGroup
    for field in ("num_warps", "num_ctas", "shared"):
        value = meta.get(field)
        if type(value) is not int or value < (0 if field == "shared" else 1):
            raise _InvalidGroup
    if (
        meta.get("backend_name") != "ppu"
        or meta.get("arch") != f"sm{arch}"
        or meta.get("cache_file_name") != stem
        or meta.get("cache_dir") != str(final)
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or base64.b32encode(bytes.fromhex(digest)).decode().rstrip("=") != final.name
        or not isinstance(meta.get("name"), str)
        or not meta["name"]
        or not _LAUNCH_FIELDS <= meta.keys()
    ):
        raise _InvalidGroup
    for name in paths.keys() - {metadata}:
        member(name)
    # The PPU compiler creates this alias outside child_paths.
    alias = stem + ".cubin"
    if os.readlink(alias, dir_fd=directory) != binary:
        raise _InvalidGroup
    return files, alias, binary


def _copy(file, path, size):
    with path.open("xb") as out:
        while size:
            chunk = file.read(min(size, 1 << 20))
            if not chunk:
                raise _InvalidGroup
            out.write(chunk)
            size -= len(chunk)


def _check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError


def _stage_group(directory, folder, files, alias, binary, deadline):
    folder.mkdir()
    for name, (file, info) in files.items():
        _check_time(deadline)
        _copy(file, folder / name, info.st_size)
    # Writers use atomic replace per file, not per group.
    for name, (_, info) in files.items():
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if _snapshot(current) != _snapshot(info):
            raise _InvalidGroup
    if os.readlink(alias, dir_fd=directory) != binary:
        raise _InvalidGroup
    (folder / alias).symlink_to(binary)


def seed(
    source: Path,
    destination: Path,
    *,
    target: tuple[str, str | int, int],
    max_bytes: int,
    timeout_s: int,
) -> None:
    """Publish a complete private directory or raise for a private cold start."""
    start = time.monotonic()
    deadline = start + timeout_s
    scanned = copied = invalid = mismatch = spent = copied_bytes = file_count = 0
    status = "failed"
    try:
        if not destination.is_absolute() or os.path.lexists(destination):
            raise FileExistsError
        with (
            _directory(source) as root,
            os.scandir(root) as entries,
            tempfile.TemporaryDirectory(dir=destination.parent) as tmp,
        ):
            stage = Path(tmp)
            for entry in entries:
                _check_time(deadline)
                key = entry.name
                if not _KEY.fullmatch(key) or not entry.is_dir(follow_symlinks=False):
                    continue
                scanned += 1
                folder = stage / key
                try:
                    with _directory(key, root) as directory, ExitStack() as stack:
                        files, alias, binary = _members(
                            directory, destination / key, target, stack
                        )
                        size = sum(info.st_size for _, info in files.values())
                        spent += size
                        if spent > max_bytes:
                            raise OSError(errno.EFBIG, "seed byte limit exceeded")
                        if size > shutil.disk_usage(stage).free:
                            raise OSError(errno.ENOSPC, "insufficient local space")
                        _stage_group(directory, folder, files, alias, binary, deadline)
                        current = os.stat(key, dir_fd=root, follow_symlinks=False)
                        if not os.path.samestat(os.fstat(directory), current):
                            raise _InvalidGroup
                        copied += 1
                        copied_bytes += size
                        file_count += len(files)
                except _OtherTarget:
                    mismatch += 1
                except (_InvalidGroup, OSError) as exc:
                    if isinstance(exc, OSError) and exc.errno not in {
                        errno.ENOENT,
                        errno.ENOTDIR,
                        errno.ELOOP,
                        errno.EINVAL,
                        errno.ENXIO,
                    }:
                        raise
                    invalid += 1
                    if folder.exists():
                        shutil.rmtree(folder)
            _check_time(deadline)
            if not os.path.samestat(os.fstat(root), source.lstat()) or os.path.lexists(
                destination
            ):
                raise OSError("cache directory changed")
            stage.rename(destination)
            status = "ok"
    finally:
        print(
            f"[triton-cache] seed status={status} scanned={scanned} copied={copied} "
            f"invalid={invalid} other_target={mismatch} files={file_count} "
            f"copied_bytes={copied_bytes} budget_bytes={max_bytes} "
            f"elapsed_ms={int((time.monotonic() - start) * 1000)}",
            file=sys.stderr,
            flush=True,
        )
