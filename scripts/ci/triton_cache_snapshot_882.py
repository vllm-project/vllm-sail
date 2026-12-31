# SPDX-License-Identifier: Apache-2.0
"""Fingerprint only the small, isolated NAS fixture, including before seeding."""

import hashlib
import json
import os
import re
import sys
import traceback
from pathlib import Path


def validation_root():
    root = Path(os.environ["TEST_ROOT"])
    assert re.fullmatch(r"/nas_aisw/vllmci_validation/triton-882-\d+-\d+", str(root))
    assert os.statvfs(root).f_flag & os.ST_RDONLY
    return root


def snapshot(root):
    # Record names, types, contents and link targets without following links.
    entries = []
    for folder, dirs, files in os.walk(root, onerror=raise_walk_error):
        for name in dirs + files:
            path = Path(folder, name)
            if path.is_symlink():
                kind, value = "link", os.readlink(path)
            elif path.is_dir():
                kind, value = "dir", ""
            else:
                assert path.is_file()
                kind, value = "file", hashlib.sha256(path.read_bytes()).hexdigest()
            entries.append((str(path.relative_to(root)), kind, value))
    assert entries
    return hashlib.sha256(json.dumps(sorted(entries)).encode()).hexdigest()


def raise_walk_error(exc):
    raise exc


def report_error(exc, stage):
    # Audit callbacks can re-enter the probe through pathlib or Triton frames.
    frames = traceback.extract_tb(exc.__traceback__)
    frame = next(
        f for f in reversed(frames) if Path(f.filename).name.startswith("triton_cache_")
    )
    print(
        f"[triton-probe] phase={os.environ['PHASE']} stage={stage} "
        f"error={type(exc).__name__} function={frame.name} line={frame.lineno}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    try:
        assert os.environ["PHASE"] == "seed"
        print(snapshot(validation_root()))
    except Exception as exc:
        report_error(exc, "snapshot_before_copy")
        raise
