# SPDX-License-Identifier: Apache-2.0
"""Compatibility checks for DeepGEMM's optional fused projection API.

Legacy JIT kernels use reciprocal multiplication and clamp all-zero rows.
Only opt in to the legacy SGLang rounding for individually verified consumers.
Never rewrite the installed headers.
"""

import hashlib
import os
from functools import cache
from pathlib import Path

from vllm_sail import envs

_WV = {
    "v41f_wv_o_proj.cuh": "9745d8836dd8810007c9bbb7ac32974d877cbdf9333a298e62ceae987d9e8e9b",
    "v41f_wv_o_tile.cuh": "b3bd0d6d43f3001da108b640cfe08557d050ca2d7aaa183bf537c5d26929a3a8",
}
_EXTENSION = "666605884c504d843b537d5c4b277aa5c2666df9c539cff91362fce3685dc886"

# The 1224 SAIL wheel exposes the same binding with different FP8 rounding.
# A match here must never enable token-scale fusion for other consumers.
_SGL_WV_EXTENSION = "416aafc333c82eb65addcda972577cf1b2472cfe81cc6a9f27092d96e9fffb0d"
_SGL_WV = {
    "v41f_wv_o_proj.cuh": "b56fd9105614bd318e6cf3e53a313f9528ead5b23ede5abb09ba8bf6831eba3b",
    "v41f_wv_o_tile.cuh": "9c6069c3c11cc820e63c4a2da48181a5b85262614c7345965fbed6fe63aaefbb",
}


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
def _supported_extension(digest=_EXTENSION):
    try:
        import deep_gemm
    except (ImportError, OSError):
        return None
    package = getattr(deep_gemm, "__file__", None)
    binary = getattr(getattr(deep_gemm, "_C", None), "__file__", None)
    if not package or not binary or not _matches(Path(binary), digest):
        return None
    return Path(package).parent / "include/deep_gemm/impls"


def _has_scales(headers, *, extension=None):
    # DeepGEMM's shortcut cache can otherwise reuse a legacy kernel.
    if os.environ.get("DG_JIT_DISABLE_SHORTCUT_CACHE") != "1":
        return False
    root = (
        _supported_extension() if extension is None else _supported_extension(extension)
    )
    return root is not None and all(
        _matches(root / name, sha) for name, sha in headers.items()
    )


@cache
def output_projection():
    if not _has_scales(_WV) and not (
        envs.VLLM_SAIL_DSV41_SGL_WV_O
        and _has_scales(_SGL_WV, extension=_SGL_WV_EXTENSION)
    ):
        return None
    import deep_gemm

    # This binding lives under _C in the pinned SAIL SDK.
    namespace = getattr(deep_gemm._C, "experimental", None)
    op = getattr(namespace, "v41f_wv_o_proj", None)
    return op if callable(op) else None


@cache
def legacy_mhc_scales():
    return envs.VLLM_SAIL_DSV41_SGL_MHC_FP8 and _has_scales(
        {
            "ppu_mega_mhc.cuh": "a8574e6df7fa884524cca76009ed59d5af9956f8d9edcca5562871bcdb2e69e0"
        },
        extension=_SGL_WV_EXTENSION,
    )


@cache
def mhc_token_scales():
    return _has_scales(
        {
            "ppu_mega_mhc.cuh": "269972e671ecadfd2bba91d562cb51e39e8bce1b0994c0829df9ae1e230222db"
        }
    )
