# SPDX-License-Identifier: Apache-2.0
"""Validation branch only. Run once per fresh PPU pod, with the cache set."""

import json
import os
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

# Python isolated mode omits the validation scripts' directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from triton_cache_snapshot_882 import report_error, snapshot, validation_root

stage = "setup"


@triton.autotune(
    configs=[triton.Config({"BLOCK": x}) for x in (128, 256)],
    key=["n"],
    cache_results=True,
)
@triton.jit
def probe_882(x, y, n, add: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + i, tl.load(x + i, i < n, other=0.0) + add, i < n)


def groups(root):
    by_arch = {}
    for path in root.glob("*/probe_882.json"):
        data = json.loads(path.read_text())
        target = data["target"]
        assert target["backend"] == "cuda" and target["warp_size"] == 32
        assert data["backend_name"] == "ppu"
        assert path.with_suffix(".cubin").readlink() == Path("probe_882.hgbin")
        assert path.with_suffix(".hgbin").stat().st_size
        by_arch.setdefault(target["arch"], set()).add(data["hash"])
    return by_arch


def main():
    global stage
    phase = os.environ["PHASE"]
    arch = {"zhenwu_m890": 89, "zhenwu_810e": 80}[os.environ["BOARD"]]
    root = validation_root()
    mount = Path("/var/cache/vllm-ci/triton")
    directory = Path(os.environ["TRITON_CACHE_DIR"])
    assert directory.parent.parent == mount and Path(knobs.cache.dir) == directory
    assert directory.parent.name.startswith("sdk-") and directory.name.startswith(
        "triton-"
    )
    source = root / directory.relative_to(mount)
    assert source.is_dir() and directory.is_dir()
    seed = phase == "seed"
    assert os.path.samefile(directory, source) != seed
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == divmod(arch, 10)

    stage = "check_initial_groups"
    original = groups(source)
    expected = {"cold": set(), "mixed": {89}, "warm": {80, 89}, "seed": {80, 89}}
    assert set(original) == expected[phase]
    before = groups(directory)
    if seed:
        assert before == {arch: original[arch]}
        assert not list(directory.glob("*/*.autotune.json"))
        assert not list(directory.glob("*/*.so"))
        frozen = os.environ["TRITON_NAS_BEFORE"]
    old_keys = before.get(arch, set())
    old_extensions = {p: p.stat().st_mtime_ns for p in directory.glob("*/*.so")}
    target = driver.active.get_current_target()
    assert (target.backend, target.arch, target.warp_size) == ("cuda", arch, 32)

    compiled, hits, loaded, tuned = set(), set(), set(), set()

    def listener(*, metadata, cache_hit, **kwargs):
        if metadata["cache_file_name"] == "probe_882":
            (hits if cache_hit else compiled).add(metadata["hash"])

    def on_load(module, function, name, files, key):
        if "probe_882.hgbin" in files:
            assert Path(files["probe_882.hgbin"]).parent.parent == directory
            loaded.add(key)

    auditing = False

    def on_file(event, args):
        if auditing and event == "open" and isinstance(args[0], str):
            path = Path(args[0])
            if path.name == "probe_882.autotune.json" and args[1] == "r":
                assert path.parent.parent == directory
                tuned.add(path)

    knobs.compilation.listener = listener
    knobs.runtime.kernel_load_end_hook.add(on_load)
    sys.addaudithook(on_file)
    x = torch.arange(1024, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)

    def run(add):
        nonlocal auditing
        # Observe only kernel activity, never the probe's own NAS reads.
        auditing = True
        try:
            probe_882[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK"]),)](
                x, y, x.numel(), add
            )
            torch.cuda.synchronize()
        finally:
            auditing = False
        assert torch.equal(y, x + add)

    stage = "first_launch"
    run(1)
    stage = "check_reuse"
    assert loaded and loaded == hits | compiled
    assert loaded <= groups(directory)[arch]
    assert list(directory.glob("*/probe_882.autotune.json"))
    assert bool(tuned) == (phase == "warm")
    if old_keys:
        assert hits == loaded and hits <= old_keys and not compiled
    else:
        assert not hits and len(compiled) == 2
    maps = Path("/proc/self/maps").read_text()
    launchers = [p for p in directory.glob("*/__triton_launcher*.so") if str(p) in maps]
    assert launchers
    if phase == "warm":
        assert all(p.stat().st_mtime_ns == old_extensions[p] for p in launchers)
    if seed:
        stage = "local_compile"
        run(2)
        assert compiled - old_keys and compiled <= loaded
        stage = "snapshot_after_run"
        assert snapshot(root) == frozen
    print(
        f"[triton-probe] phase={phase} arch={arch} sdk={directory.parent.name[4:]} "
        f"triton={directory.name[7:]} targets_before={len(original)} "
        f"loaded={len(loaded)} old_hits={len(hits & old_keys)} "
        f"compiled={len(compiled)} autotune_reads={len(tuned)} "
        f"mapped_launchers={len(launchers)} "
        + ("nas_unchanged=1 " if seed else "")
        + "verified=1",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        report_error(exc, stage)
        raise
