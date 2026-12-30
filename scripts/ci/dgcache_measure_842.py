# SPDX-License-Identifier: Apache-2.0
"""Validation only. Compare seeded keys with loaded keys in the private worker."""

import json
import os
import re
import sys
from pathlib import Path

mode, cache, directory = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
snapshot = cache.parent / "seeded.json"
shared = cache.parent / "shared.json"
keys = {p.name for p in (cache / "cache").glob("kernel.*") if p.is_dir()}


def formats(root, names):
    return {
        suffix: sum((root / name / ("kernel." + suffix)).is_file() for name in names)
        for suffix in ("cu", "hgbin", "cubin")
    }


if mode == "seed":
    snapshot.write_text(json.dumps(sorted(keys)))
    size = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())
    print(f"[dg-ab] seeded={len(keys)} bytes={size}", flush=True)
    print(f"[dg-ab] seed_formats={formats(cache / 'cache', keys)}")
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
        # Retain only aggregate compiler diagnostics and ordinary serving logs.
        text = re.sub(rb"Running (?:NVCC|HGCC) command:[^\n]*", b"[compile]", text)
        log.write_bytes(re.sub(rb"Load time \([^)\n]*\):", b"Load time:", text))
