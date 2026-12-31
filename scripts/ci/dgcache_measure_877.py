# SPDX-License-Identifier: Apache-2.0
"""Validation only. Compare seeded keys with loaded keys in the private worker."""

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

mode, cache = sys.argv[1], Path(sys.argv[2])
scratch = Path(os.environ["DG_MEASURE_DIR"])
snapshot = scratch / "seeded.json"
shared = scratch / "shared.json"
stage = os.environ["DG_STAGE"]
reader = stage in ("read", "rollback")
root = Path(os.environ["DG_ROOT"])

if mode == "mount":
    ro = bool(os.statvfs(root).f_flag & os.ST_RDONLY)
    print(f"[dg-ab] stage={stage} nas_read_only={ro}")
    mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    assert ro == reader and any(line.split()[4] == str(root) for line in mounts)
    if not reader:
        assert not any(root.iterdir()), "refuse to write into an existing cache"
    sys.exit(0)

selected = Path(os.environ["DG_SELECTED"])
assert selected.parent.parent == root and selected.is_dir()
assert (selected != cache) == reader
assert str(cache) == os.environ["DG_JIT_CACHE_DIR"] == os.environ["DG_CACHE_DIR"]


def fingerprint(path):
    digest = hashlib.sha256()
    for file in sorted((path / "cache").rglob("*")):
        assert not file.is_symlink()
        if file.is_file():
            digest.update(os.fsencode(file.relative_to(path)))
            digest.update(b"\0")
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def emit_keys(kind, names):
    digests = sorted({hashlib.sha256(os.fsencode(k)).hexdigest()[:24] for k in names})
    for start in range(0, max(1, len(digests)), 30):
        print("[dg-keys]", kind, *digests[start : start + 30], flush=True)


IN_OPEN = 0x20
IN_DELETE_SELF = 0x400
IN_MOVE_SELF = 0x800
IN_Q_OVERFLOW = 0x4000
IN_IGNORED = 0x8000
IN_ONLYDIR = 0x01000000
IN_DONT_FOLLOW = 0x02000000
IN_ISDIR = 0x40000000
EVENT = struct.Struct("=iIII")
BINARIES = {b"kernel.cubin", b"kernel.hgbin"}


def watch_seeded():
    import ctypes

    libc = ctypes.CDLL(None)
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError
    watched = {}
    try:
        mask = IN_OPEN | IN_ONLYDIR | IN_DONT_FOLLOW | IN_DELETE_SELF | IN_MOVE_SELF
        for name in json.loads(snapshot.read_text()):
            path = cache / "cache" / name
            wd = libc.inotify_add_watch(fd, os.fsencode(path), mask)
            if wd < 0 or wd in watched:
                raise OSError
            watched[wd] = name
    except Exception:
        os.close(fd)
        raise
    return fd, watched


def drain(fd, watched, opened):
    while True:
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            return
        if not data:
            raise OSError
        offset = 0
        while offset < len(data):
            wd, mask, _, length = EVENT.unpack_from(data, offset)
            offset += EVENT.size
            if mask & (IN_Q_OVERFLOW | IN_IGNORED | IN_DELETE_SELF | IN_MOVE_SELF):
                raise OSError
            if wd not in watched or offset + length > len(data):
                raise OSError
            name = data[offset : offset + length].rstrip(b"\0")
            offset += length
            if mask & IN_OPEN and not mask & IN_ISDIR and name in BINARIES:
                opened.add(watched[wd])


def run_watched(command):
    opened = set()
    try:
        fd, watched = watch_seeded()
    except (AttributeError, ImportError, OSError, ValueError):
        fd = None
    try:
        with subprocess.Popen(command) as proc:
            # Drain during the run as several ranks can open each binary.
            while fd is not None:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    drain(fd, watched, opened)
                except (OSError, struct.error):
                    os.close(fd)
                    fd = None
                    break
                if proc.returncode is not None:
                    break
            rc = proc.wait()
    finally:
        if fd is not None:
            os.close(fd)
    if fd is None:
        print("[dg-ab] opened=unknown", flush=True)
    else:
        print(f"[dg-ab] watched={len(watched)} opened={len(opened)}", flush=True)
        emit_keys("opened", opened)
    return rc if rc >= 0 else 128 - rc


def formats(root, names):
    return {
        suffix: sum((root / name / ("kernel." + suffix)).is_file() for name in names)
        for suffix in ("cu", "hgbin", "cubin")
    }


if mode == "watch":
    sys.exit(run_watched(sys.argv[3:]))

directory = Path(sys.argv[3])
keys = {
    p.name
    for p in (cache / "cache").glob("kernel.*")
    if not p.is_symlink() and p.is_dir()
}
if mode == "seed":
    assert bool(keys) == reader
    print(f"[dg-ab] pod_local={reader} version={selected.parent.name}/{selected.name}")
    if reader:
        before = fingerprint(selected)
        print(f"[dg-ab] nas_before={before} seed_digest={fingerprint(cache)}")
        (scratch / "before").write_text(before)
        assert before == fingerprint(cache)
    snapshot.write_text(json.dumps(sorted(keys)))
    size = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())
    print(f"[dg-ab] seeded={len(keys)} bytes={size}", flush=True)
    print(f"[dg-ab] seed_formats={formats(cache / 'cache', keys)}")
    emit_keys("seeded", keys)
    if not reader:
        sys.exit(0)
    try:
        with os.scandir(directory / "cache") as entries:
            names = [
                p.name
                for p in entries
                if p.name.startswith("kernel.") and p.is_dir(follow_symlinks=False)
            ]
        shared.write_text(json.dumps(names))
        sample = names[:16]
        counts = formats(directory / "cache", sample)
        print(f"[dg-ab] shared={len(names)} sample={len(sample)} formats={counts}")
    except OSError:
        print("[dg-ab] unavailable")
else:
    seeded = set(json.loads(snapshot.read_text()))
    added = keys - seeded
    if shared.exists():
        available = set(json.loads(shared.read_text()))
        print(
            f"[dg-ab] new_present_on_nas={len(added & available)} "
            f"new_absent_from_nas={len(added - available)}"
        )
    print(
        f"[dg-ab] local={len(keys)} new={len(added)} formats={formats(cache / 'cache', added)}"
    )
    emit_keys("added", added)
    valid = set()
    markers = valid_events = 0
    for log in directory.glob("vllm_serve_fast*.log"):
        text = log.read_bytes()
        commands = re.findall(rb"Running (?:NVCC|HGCC) command:", text)
        loaded = re.findall(rb"Load time \([^)\n]*/(kernel\.[^)/\n]+)\):", text)
        names = {os.fsdecode(k) for k in loaded}
        print(
            f"[dg-ab] compiler_calls={len(commands)} load_events={len(loaded)} "
            f"unique_loaded={len(names)} loaded_from_seed={len(names & seeded)} "
            f"loaded_new={len(names & added)}"
        )
        # Rank output may interleave before the key. Recover complete suffixes
        # independently of the prefix, but only accept real local cache keys.
        markers += text.count(b"Load time (")
        for match in re.finditer(rb"/(kernel\.[^()/\s]+)\):", text):
            key = os.fsdecode(match[1])
            if key in keys:
                valid.add(key)
                valid_events += 1
        # Retain only aggregate compiler diagnostics and ordinary serving logs.
        text = re.sub(rb"Running (?:NVCC|HGCC) command:[^\n]*", b"[compile]", text)
        text = re.sub(rb"Load time \([^)\n]*\):", b"Load time:", text)
        log.write_bytes(re.sub(rb"/kernel\.[^()/\s]+\):", b"/[key]):", text))
    print(
        f"[dg-ab] load_markers={markers} valid_load_events={valid_events} "
        f"valid_loaded={len(valid)} valid_seed={len(valid & seeded)} "
        f"valid_new={len(valid & added)}"
    )
    emit_keys("loaded", valid)
    after = fingerprint(selected)
    print(f"[dg-ab] nas_after={after}")
    assert keys and valid
    if reader:
        assert after == (scratch / "before").read_text()
        assert not added and valid <= seeded
