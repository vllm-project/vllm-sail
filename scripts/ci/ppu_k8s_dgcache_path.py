# SPDX-License-Identifier: Apache-2.0
"""Select the shared DeepGEMM cache for the worker image before running a recipe."""

import argparse
import importlib.metadata
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def sdk_version() -> str:
    # Use the same compiler macros as the DeepGEMM wheel build. The wheel's
    # local version identifies its build SDK, which can differ from this SDK.
    sdk = (
        os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or "/usr/local/PPU_SDK"
    )
    output = subprocess.check_output(
        [Path(sdk) / "bin/hgcc", "-E", "-x", "cu", "/dev/stdin", "-o", "/dev/stdout"],
        input=(
            "PPU_VERSION __HGGCCC_VER_MAJOR__ __HGGCCC_VER_MINOR__ "
            "__HGGCCC_VER_BUILD__\n"
        ),
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=10,
    )
    match = re.search(
        r"^PPU_VERSION\s+([0-9]+)\s+([0-9]+)\s+([0-9]+)\s*$", output, re.M
    )
    if not match or match.groups() == ("0", "0", "0"):
        raise ValueError("unrecognized SDK version")
    return ".".join(match.groups())


def package_version(distribution: str) -> str:
    # Preserve the full installed version, including dev and local build tags.
    version = importlib.metadata.version(distribution)
    if not version or not re.fullmatch(r"[0-9][a-zA-Z0-9._+!-]{0,127}", version):
        raise ValueError(f"unrecognized {distribution} version")
    return version


def check_directory(path: Path, *, allow_missing: bool) -> None:
    # Reject aliases to another version, including dangling symlinks.
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if allow_missing:
            return
        raise
    if not stat.S_ISDIR(mode):
        raise NotADirectoryError


def cache_path(root: Path, *, read_only: bool) -> Path:
    phase = "sdk"
    try:
        sdk = sdk_version()
        phase = "deep-gemm"
        dg = package_version("deep-gemm")
        phase = "directory"
        path = root / f"sdk-{sdk}" / f"dg-{dg}"
        # PR workers can pass a missing source to the existing cold-start path.
        check_directory(root, allow_missing=read_only)
        for directory in (path.parent, path):
            if not read_only:
                directory.mkdir(exist_ok=True)
            check_directory(directory, allow_missing=read_only)
        for name in ("cache", "tmp"):
            check_directory(path / name, allow_missing=True)
    except (
        OSError,
        ValueError,
        subprocess.SubprocessError,
        importlib.metadata.PackageNotFoundError,
    ) as exc:
        # A new or unidentifiable stack must never inherit the legacy cache.
        print(
            f"[dgcache] private fallback phase={phase} reason={type(exc).__name__}",
            file=sys.stderr,
        )
        return Path(tempfile.mkdtemp(prefix="ppu-dgcache-private."))
    print(f"[dgcache] sdk={sdk} deep_gemm={dg} read_only={read_only}", file=sys.stderr)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("access", choices=("read-only", "writable"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(cache_path(args.root, read_only=args.access == "read-only"))
