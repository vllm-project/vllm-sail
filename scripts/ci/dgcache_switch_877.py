# SPDX-License-Identifier: Apache-2.0
"""Validation only. Probe a different real runtime before returning to A."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppu_k8s_dgcache import seed
from ppu_k8s_dgcache_path import cache_path


def main():
    root = Path("/nas_aisw/vllmci_dgcache")
    assert os.statvfs(root).f_flag & os.ST_RDONLY
    (first,) = list(root.glob("sdk-*/dg-*"))
    count = len(list((first / "cache").glob("kernel.*")))
    assert count > 0
    other = cache_path(root, read_only=True)
    assert other.parent.parent == root and other != first
    print(
        f"[dg-switch] sdk={other.parent.name[4:]} dg={other.name[3:]} "
        f"source_kernels={count} read_only=True other_exists={other.exists()}",
        flush=True,
    )
    assert not other.exists()
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        warm = staging / "warm"
        warm.mkdir()
        seed(other, staging)
        assert not any(warm.iterdir())
        os.environ["DG_JIT_CACHE_DIR"] = os.environ["DG_CACHE_DIR"] = str(warm)
        import torch

        assert torch.cuda.get_device_capability() == (8, 9)
        import deep_gemm

        fn = (
            getattr(deep_gemm, "gemm_bf16_bf16_bf16_nt", None) or deep_gemm.bf16_gemm_nt
        )
        x = torch.ones((128, 2048), device="cuda", dtype=torch.bfloat16)
        weight = torch.ones((7168, 2048), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((128, 7168), device="cuda", dtype=torch.bfloat16)
        fn(x, weight, out)
        torch.cuda.synchronize()
        assert (out == 2048).all().item()
        binaries = [
            p
            for p in (warm / "cache").glob("kernel.*/kernel.*")
            if p.suffix in (".hgbin", ".cubin")
        ]
        print(
            f"[dg-switch] seeded=0 compiled_binaries={len(binaries)} "
            f"gemm_ok=True other_exists={other.exists()}",
            flush=True,
        )
        assert binaries and not other.exists()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[dg-switch] error={type(exc).__name__}", flush=True)
        raise
