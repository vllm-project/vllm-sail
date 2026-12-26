# SPDX-License-Identifier: Apache-2.0
"""Resolve the installed SAIL SDK and DeepGEMM builds for Recipe CI."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepgemm_snapshot as dg


def runtime_namespace(root: Path, hardware: str) -> Path:
    """Match the trusted publisher's complete SDK and distribution builds."""
    board = {"zhenwu_m890": "ZW-M890P", "zhenwu_810e": "OAM-810E"}[hardware]
    compiler = subprocess.check_output(
        ["hgcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=10
    )
    match = re.search(r"(?m)^Release version (\S+)", compiler)
    if not match:
        raise ValueError("unrecognized SAIL SDK build")
    return dg.namespace(root, match[1], version("deep-gemm"), board)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--hardware", required=True)
    cli.add_argument("private", type=Path)
    args = cli.parse_args()
    try:
        count = dg.restore(runtime_namespace(args.root, args.hardware), args.private)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        PackageNotFoundError,
        subprocess.SubprocessError,
    ):
        raise SystemExit("Shared DeepGEMM snapshot unavailable") from None
    print(f"DeepGEMM snapshot restored_keys={count}")
