# SPDX-License-Identifier: Apache-2.0
"""Probe optional DeepGEMM operations without pinning the build or modifying it."""

import inspect
import os
import re
from functools import cache
from pathlib import Path

from vllm_sail import envs


@cache
def _sdk():
    try:
        import deep_gemm
    except (ImportError, OSError):
        return None
    return deep_gemm


@cache
def _header(name):
    """JIT source is evidence of rounding only with shortcut reuse disabled."""
    if os.environ.get("DG_JIT_DISABLE_SHORTCUT_CACHE") != "1":
        return ""
    package = getattr(_sdk(), "__file__", None)
    if not package:
        return ""
    try:
        text = (Path(package).parent / "include/deep_gemm/impls" / name).read_text()
    except (OSError, UnicodeError):
        return ""
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S))


def _accepts(op, names):
    if not callable(op):
        return False
    try:
        params = inspect.signature(op)
    except (ValueError, TypeError):
        # Pybind may expose the overload signature only through __doc__.
        doc = getattr(op, "__doc__", "") or ""
        return any(
            re.search(r"\b" + r"\b.*\b".join(names) + r"\b", line)
            for line in doc.splitlines()
            if "(" in line
        )
    try:
        params.bind(*([None] * len(names)))
    except TypeError:
        return False
    return tuple(params.parameters)[: len(names)] == names


def _op(name, names):
    sdk = _sdk()
    for owner in (getattr(sdk, "_C", None), sdk):
        op = getattr(getattr(owner, "experimental", None), name, None)
        if _accepts(op, names):
            return op
    return None


def _rounding(code):
    if not code:
        return None
    # Multiplying by a reciprocal changes FP8 ties. Never infer this from an
    # importable symbol or a wheel version. Unknown policies stay on the baseline.
    reciprocal = re.search(r"\*\(1(?:\.0?)?f/448(?:\.0?)?f\)", code)
    if reciprocal and "__fdividef(448" in code and "1e-10f" in code:
        return "legacy"
    if (
        not reciprocal
        and re.search(r"(?<!1\.0f)/448(?:\.0?)?f", code)
        and re.search(r"==0(?:\.0?)?f\?0(?:\.0?)?f:", code)
    ):
        return "exact"
    return None


@cache
def output_projection():
    source = _header("v41f_wv_o_proj.cuh")
    tile = _header("v41f_wv_o_tile.cuh")
    if not source or not tile:
        return None
    policy = _rounding(source + tile)
    if policy != "exact" and not (policy == "legacy" and envs.VLLM_SAIL_DSV41_WV_O):
        return None
    return _op("v41f_wv_o_proj", ("x", "wv_weight", "o_weight", "y"))


def _mhc_outputs(*names):
    """Check keyword arguments on the binding, not member names in the device code."""
    op = getattr(_sdk(), "mega_mhc", None)
    if not callable(op):
        return False
    try:
        params = inspect.signature(op).parameters
    except (TypeError, ValueError):
        doc = getattr(op, "__doc__", "") or ""
        return any(
            all(re.search(r"\b" + name + r"\s*[:=]", line) for name in names)
            for line in doc.splitlines()
            if "(" in line
        )
    return all(
        name in params
        and params[name].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        for name in names
    )


def _mhc_headers():
    """Return the kernel and the header defining its helpers as a matched pair."""
    source = _header("ppu_mega_mhc.cuh")
    if source:
        return source, source
    kernel = _header("ppu0015_mega_mhc.cuh")
    common = _header("ppu0015_mega_mhc_common.cuh")
    return (kernel, common) if kernel and common else ("", "")


@cache
def _mhc_policy():
    kernel, helpers = _mhc_headers()
    if not (
        _mhc_outputs("y_fp8", "y_token_sf")
        and "store_token_fp8" in kernel
        and "y_fp8" in kernel
    ):
        return None
    match = re.search(r"compute_token_fp8_scale\([^{}]*\)\{([^{}]+)\}", helpers)
    return _rounding(match[1]) if match else None


def mhc_token_scales():
    return _mhc_policy() == "exact"


def mhc_fp4_output():
    # MXFP4 block scales do not use the per-token FP8 rounding policy.
    kernel, _ = _mhc_headers()
    return (
        _mhc_outputs("y_fp4", "y_fp4_sf")
        and re.search(r"y_fp4\b", kernel) is not None
        and re.search(r"y_fp4_sf\b", kernel) is not None
    )


def legacy_mhc_scales():
    return envs.VLLM_SAIL_DSV41_MHC_FP8 and _mhc_policy() == "legacy"


@cache
def grouped_qkv():
    source = _header("ppu_v41f_qkv_lora.cuh")
    if not all(
        token in source
        for token in ("page_stride", "args.eps", "q_a_scale", "kV41SlotBytes")
    ):
        return None
    if _rounding(source) not in ("legacy", "exact"):
        return None
    return _op(
        "v41f_qkv_lora",
        (
            "x",
            "qkv_weight",
            "q_b_weight",
            "q_norm_weight",
            "kv_norm_weight",
            "positions",
            "cos_sin",
            "slots",
            "q",
            "cache",
            "eps",
        ),
    )
