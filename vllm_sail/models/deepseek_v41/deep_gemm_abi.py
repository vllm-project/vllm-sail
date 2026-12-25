# SPDX-License-Identifier: Apache-2.0
"""Compatibility checks for DeepGEMM's optional fused projection API.

Legacy JIT kernels use reciprocal multiplication and clamp all-zero rows.
They cannot replace SAIL's per-token quantizer. Never rewrite installed headers.
"""

import hashlib
import os
from functools import cache
from pathlib import Path

_WV = {
    "v41f_wv_o_proj.cuh": "9745d8836dd8810007c9bbb7ac32974d877cbdf9333a298e62ceae987d9e8e9b",
    "v41f_wv_o_tile.cuh": "b3bd0d6d43f3001da108b640cfe08557d050ca2d7aaa183bf537c5d26929a3a8",
}
_EXTENSION = "666605884c504d843b537d5c4b277aa5c2666df9c539cff91362fce3685dc886"


def _matches(path, digest):
    try:
        with path.open("rb") as file:
            h = hashlib.sha256()
            for block in iter(lambda: file.read(1 << 20), b""):
                h.update(block)
            return h.hexdigest() == digest
    except OSError:
        return False


@cache
def _supported_extension():
    try:
        import deep_gemm
    except (ImportError, OSError):
        return None
    package = getattr(deep_gemm, "__file__", None)
    binary = getattr(getattr(deep_gemm, "_C", None), "__file__", None)
    if not package or not binary or not _matches(Path(binary), _EXTENSION):
        return None
    return Path(package).parent / "include/deep_gemm/impls"


def _has_scales(headers):
    # DeepGEMM's shortcut cache can otherwise reuse a legacy kernel.
    if os.environ.get("DG_JIT_DISABLE_SHORTCUT_CACHE") != "1":
        return False
    root = _supported_extension()
    return root is not None and all(
        _matches(root / name, sha) for name, sha in headers.items()
    )


@cache
def output_projection():
    if not _has_scales(_WV):
        return None
    import deep_gemm

    # This binding lives under _C in the pinned SAIL SDK.
    namespace = getattr(deep_gemm._C, "experimental", None)
    op = getattr(namespace, "v41f_wv_o_proj", None)
    return op if callable(op) else None


@cache
def mhc_token_scales():
    return _has_scales(
        {
            "ppu_mega_mhc.cuh": "269972e671ecadfd2bba91d562cb51e39e8bce1b0994c0829df9ae1e230222db"
        }
    )
