# SPDX-License-Identifier: Apache-2.0
"""Prepare a Recipe worker's Triton cache before any candidate code runs."""

import argparse
import importlib.metadata
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from . import ppu_k8s_dgcache_path as versions
    from .ppu_k8s_triton_seed import seed
else:
    # The entrypoint runs this trusted checkout with Python isolated mode.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ppu_k8s_dgcache_path as versions
    from ppu_k8s_triton_seed import seed


def partition() -> Path:
    sdk = versions.sdk_version()
    triton = versions.package_version("triton")
    return Path(f"sdk-{sdk}", f"triton-{triton}")


def _shared_directory(root: Path, suffix: Path) -> Path:
    # The workflow mounts the dedicated NAS subtree here. Never create a
    # missing mount or follow aliases into another version.
    versions.check_directory(root, allow_missing=False)
    path = root / suffix
    for directory in (path.parent, path):
        directory.mkdir(exist_ok=True)
        versions.check_directory(directory, allow_missing=False)
    fs = os.statvfs(path)
    if not fs.f_bavail or fs.f_flag & getattr(os, "ST_NOEXEC", 0):
        raise OSError("unsuitable cache filesystem")
    # Triton stores loadable host extensions alongside JIT groups.
    with tempfile.TemporaryFile(dir=path) as probe:
        probe.write(b"1")
        probe.flush()
    return path


def _local_directory(root: Path, source: Path, suffix: Path, hardware: str) -> Path:
    # Only the reader has a pod-local execution root. The NAS is mounted
    # elsewhere, read-only. Never merge a seed with a pre-existing directory.
    if root.resolve() != root or root.is_mount() or root == source:
        raise ValueError("invalid local root")
    root.mkdir(parents=True, exist_ok=True)
    versions.check_directory(root, allow_missing=False)
    path = root / suffix
    path.parent.mkdir(exist_ok=True)
    versions.check_directory(path.parent, allow_missing=False)
    for directory in (source, source / suffix.parent, source / suffix):
        try:
            versions.check_directory(directory, allow_missing=False)
        except FileNotFoundError:
            path.mkdir()
            print("[triton-cache] seed status=unavailable", file=sys.stderr)
            return path
    # The entrypoint has already verified the visible devices with Torch.
    # PPUDriver.get_current_target uses the CUDA capability and a 32-lane warp.
    arch = {"zhenwu_m890": 89, "zhenwu_810e": 80}.get(hardware)
    if arch is None:
        raise ValueError("unknown PPU target")
    # Conservative trial limits until measured startup savings justify rollout.
    seed(
        source / suffix,
        path,
        target=("cuda", arch, 32),
        max_bytes=256 << 20,
        timeout_s=30,
    )
    return path


def prepare(root: Path, *, source: Path | None = None, hardware: str = "") -> Path:
    start = time.monotonic()
    phase = "versions"
    try:
        suffix = partition()
        if source is None:
            phase = "shared"
            path = _shared_directory(root, suffix)
        else:
            phase = "seed"
            path = _local_directory(root, source, suffix, hardware)
        status = f"{phase} partition={suffix}"
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        importlib.metadata.PackageNotFoundError,
    ) as exc:
        status = f"private phase={phase} reason={type(exc).__name__}"
        path = Path(tempfile.mkdtemp(prefix="ppu-triton-private."))
    print(
        f"[triton-cache] {status} node={os.getenv('NODE_RANK', '0')} "
        f"elapsed_ms={int((time.monotonic() - start) * 1000)}",
        file=sys.stderr,
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("shared", "seed"))
    parser.add_argument("hardware", choices=("zhenwu_m890", "zhenwu_810e"))
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(
        prepare(
            args.root,
            source=args.source if args.mode == "seed" else None,
            hardware=args.hardware,
        )
    )
