# SPDX-License-Identifier: Apache-2.0
"""Validation branch only. An older image may not understand the new layout."""

import os
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def switch_882(x, output):
    idx = tl.arange(0, 128)
    tl.store(output + idx, tl.load(x + idx) + 1)


def main():
    root = Path(os.environ["TEST_ROOT"])
    assert os.statvfs(root).f_flag & os.ST_RDONLY
    (first,) = root.glob("sdk-*/triton-*")
    assert list(first.glob("*/probe_882.hgbin"))
    mount = Path("/var/cache/vllm-ci/triton")
    local = Path(os.environ["TRITON_CACHE_DIR"])
    assert local.parent.parent == mount
    other = root / local.relative_to(mount)
    assert other != first and not other.exists()
    assert not list(local.iterdir())
    x = torch.arange(128, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    switch_882[(1,)](x, out)
    assert torch.equal(out, x + 1)
    assert list(local.glob("*/switch_882.hgbin")) and not other.exists()
    print(
        f"[triton-probe] phase=switch sdk={local.parent.name[4:]} "
        f"triton={local.name[7:]} cold=1 verified=1",
        flush=True,
    )


if __name__ == "__main__":
    main()
