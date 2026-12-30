# SPDX-License-Identifier: Apache-2.0
"""Exercise the ACEXT availability check and DeepGEMM gates on CPU.

The ACEXT import runs with a simulated platform and SDK. The BF16 dense
gate reads the real environment settings, including the host default.
"""

from __future__ import annotations

import ast
import sys
import types

import pytest

from tests.conftest import CHIP_PROFILES
from tests.support.source import PACKAGE_ROOT, definition, function
from vllm_sail import envs as ppu_envs

CHIPS = sorted(CHIP_PROFILES)
ACEXT_PATH = "vllm_sail/model_executor/layers/fused_moe/experts/acext.py"
DEEP_GEMM_PATH = "vllm_sail/utils/deep_gemm.py"


def _future_import() -> ast.ImportFrom:
    return ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )


def platform_double(chip: str) -> types.SimpleNamespace:
    capability = tuple(CHIP_PROFILES[chip].capability)

    def is_device_capability(value) -> bool:
        if isinstance(value, tuple):
            return capability == tuple(value)
        return capability[0] * 10 + capability[1] >= value

    def has_device_capability(value) -> bool:
        if isinstance(value, tuple):
            return capability >= tuple(value)
        return capability[0] * 10 + capability[1] >= value

    return types.SimpleNamespace(
        is_ppu=lambda: True,
        is_cuda=lambda: True,
        get_device_capability=lambda device_id=0: capability,
        get_device_name=lambda device_id=0: CHIP_PROFILES[chip].name,
        is_device_capability=is_device_capability,
        has_device_capability=has_device_capability,
    )


_TORCH = types.SimpleNamespace(bfloat16="bf16")


# ---------------------------------------------------------------------------
# ACEXT availability: run the real module-level gate + is_acext_supported().
# ---------------------------------------------------------------------------
def _acext_availability(
    monkeypatch: pytest.MonkeyPatch, chip: str, *, importable: bool, is_ppu: bool
) -> tuple[bool, bool]:
    """Execute acext.py's availability gate; return (flag, is_acext_supported())."""
    if importable:
        # Declare exactly the two names the gate imports so a strict stub module
        # (from ppu_sdk_stubs) or a fresh module both satisfy the `from acext`.
        module = sys.modules.get("acext")
        if module is None:
            module = types.ModuleType("acext")
            monkeypatch.setitem(sys.modules, "acext", module)
        module.fusedmoe_wrapper = lambda *a, **k: None
        module.get_enum_from_booleans = lambda *a, **k: None
    else:
        # A sys.modules entry of None makes `from acext import ...` raise
        # ImportError, exercising the gate's except branch.
        monkeypatch.setitem(sys.modules, "acext", None)

    tree = ast.parse((PACKAGE_ROOT / ACEXT_PATH).read_text())
    gate = next(n for n in tree.body if isinstance(n, ast.If))
    predicate = definition(PACKAGE_ROOT / ACEXT_PATH, "is_acext_supported")
    predicate.decorator_list = []
    platform = platform_double(chip)
    platform.is_ppu = lambda: is_ppu
    namespace = {"current_platform": platform}
    module_ast = ast.Module(body=[_future_import(), gate, predicate], type_ignores=[])
    ast.fix_missing_locations(module_ast)
    exec(compile(module_ast, str(PACKAGE_ROOT / ACEXT_PATH), "exec"), namespace)
    return bool(namespace["_ACEXT_AVAILABLE"]), bool(namespace["is_acext_supported"]())


# ---------------------------------------------------------------------------
# DeepGEMM gates.
# ---------------------------------------------------------------------------
def _deep_gemm_base_supported(chip: str) -> bool:
    fn = function(
        DEEP_GEMM_PATH,
        "is_deep_gemm_supported",
        {
            "envs": types.SimpleNamespace(VLLM_USE_DEEP_GEMM=True),
            "has_deep_gemm": lambda: True,
            "current_platform": platform_double(chip),
        },
    )
    return bool(fn())


def _should_use_bf16_linear(
    monkeypatch: pytest.MonkeyPatch,
    chip: str,
    *,
    bf16_env: bool,
    bias: bool,
    n: int = 64,
    k: int = 16,
    misaligned: bool = False,
    dtype: str = "bf16",
    contiguous: bool = True,
    env_unset: bool = False,
    x_cuda: bool = True,
    weight_cuda: bool = True,
) -> bool:
    """Run the real gate for one operand pair.

    ``bf16_env`` sets the switch to ``1``/``0``; ``env_unset`` leaves it unset so
    the host's hardware default decides.
    """
    if env_unset:
        monkeypatch.delenv("VLLM_SAIL_DENSE_BF16_DEEPGEMM", raising=False)
        monkeypatch.delenv("VLLM_PPU_DENSE_BF16_DEEPGEMM", raising=False)
    elif bf16_env:
        monkeypatch.setenv("VLLM_SAIL_DENSE_BF16_DEEPGEMM", "1")
    else:
        monkeypatch.setenv("VLLM_SAIL_DENSE_BF16_DEEPGEMM", "0")
    platform = platform_double(chip)
    x_ptr = 0x1008 if misaligned else 0x1000  # 0x1008 % 16 != 0
    weight_ptr = 0x2008 if misaligned else 0x2000
    x = types.SimpleNamespace(
        dtype=dtype,
        is_cuda=x_cuda,
        is_contiguous=lambda: contiguous,
        data_ptr=lambda: x_ptr,
    )
    weight = types.SimpleNamespace(
        dtype=dtype,
        is_cuda=weight_cuda,
        dim=lambda: 2,
        shape=(n, k),
        is_contiguous=lambda: contiguous,
        data_ptr=lambda: weight_ptr,
    )
    fn = function(
        DEEP_GEMM_PATH,
        "should_use_deepgemm_for_bf16_linear",
        {
            "ppu_envs": ppu_envs,
            "torch": _TORCH,
            # The extracted gate reads the module-level V900 probe bool;
            # both test chips are pre-1.7, so the double is False.
            "_IS_PPU_17": False,
            "_BF16_DENSE_DEEPGEMM_AVAILABLE": True,
            "_BF16_DENSE_ANY_N": platform.has_device_capability((8, 9)),
        },
    )
    return fn(x, weight, object() if bias else None)


@pytest.mark.parametrize(
    ("x_cuda", "weight_cuda", "expected"),
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_bf16_dense_requires_cuda_operands(monkeypatch, x_cuda, weight_cuda, expected):
    assert (
        _should_use_bf16_linear(
            monkeypatch,
            "890p",
            bf16_env=True,
            bias=False,
            x_cuda=x_cuda,
            weight_cuda=weight_cuda,
        )
        is expected
    )


def _host_deepgemm_hw_default() -> bool:
    """The real ``_default_on_m890_plus()`` verdict on this host.

    Mirrors the production fail-closed probe: hosts without an importable
    ``vllm`` (bare CPU CI) or a non-PPU platform default to off.
    """
    try:
        from vllm.platforms import current_platform

        return bool(
            current_platform.is_ppu() and current_platform.has_device_capability((8, 9))
        )
    except Exception:
        return False


# =====================================================================
# ACEXT availability gating.
# =====================================================================
@pytest.mark.parametrize("importable", [True, False])
@pytest.mark.parametrize(
    "chip, is_ppu", [("810e", True), ("890p", True), ("810e", False)]
)
def test_acext_availability_requires_810e_and_importable(
    monkeypatch, ppu_sdk_stubs, chip, is_ppu, importable
) -> None:
    flag, predicate = _acext_availability(
        monkeypatch, chip, importable=importable, is_ppu=is_ppu
    )
    expected = is_ppu and chip == "810e" and importable
    assert flag is expected, (chip, importable, flag)
    # is_acext_supported() is the public read of the same gate.
    assert predicate is expected, (chip, importable, predicate)


def test_acext_supports_bf16_and_int8_schemes() -> None:
    """The ACEXT quant-scheme whitelist is exactly bf16 and w8a8-int8."""
    int8_w = object()
    int8_a = object()
    fn = function(
        ACEXT_PATH,
        "AcextExperts._supports_quant_scheme",
        {
            "QuantKey": object,
            "kInt8StaticChannelSym": int8_w,
            "kInt8DynamicTokenSym": int8_a,
        },
    )
    assert fn(None, None) is True  # bf16
    assert fn(int8_w, int8_a) is True  # w8a8-int8
    assert fn(object(), object()) is False  # anything else


@pytest.mark.parametrize("chip", CHIPS)
def test_is_ppu_15_only_on_890p(chip: str) -> None:
    namespace = {"current_platform": platform_double(chip)}
    function(DEEP_GEMM_PATH, "_is_ppu_15", namespace)
    is_ppu_15 = function(DEEP_GEMM_PATH, "is_ppu_15", namespace)
    assert is_ppu_15() is (chip == "890p")


@pytest.mark.parametrize("chip", CHIPS)
def test_deep_gemm_base_support_is_capability_independent(chip: str) -> None:
    assert _deep_gemm_base_supported(chip) is True


@pytest.mark.parametrize("chip", CHIPS)
def test_bf16_dense_env_opts_in_on_both_chips(monkeypatch, chip) -> None:
    """The dense switch is a pure env gate; the host decides the default.

    With the env unset the lazy default comes from the *host* platform
    (``_default_on_m890_plus``): on an M890+ host it defaults on, elsewhere
    off. An explicit ``=1`` opts in on both chips -- the per-chip N support
    then applies (the N-rule tests below).
    """
    # Env unset: the result is whatever the host's hardware default is.
    assert (
        _should_use_bf16_linear(
            monkeypatch, chip, bf16_env=False, env_unset=True, bias=False
        )
        is _host_deepgemm_hw_default()
    )
    # An explicit ``=1`` opts in on both chips (N=64 is even, accepted
    # everywhere).
    assert _should_use_bf16_linear(monkeypatch, chip, bf16_env=True, bias=False) is True
    # A present bias always forces the acblas/F.linear fallback.
    assert _should_use_bf16_linear(monkeypatch, chip, bf16_env=True, bias=True) is False


@pytest.mark.parametrize("n", [1, 2, 3, 5, 64, 129, 4096])
def test_bf16_dense_accepts_any_n_on_890p(monkeypatch, n) -> None:
    """DeepGEMM-for-sail bf16_gemm_nt runs any N on 890P+.

    Odd N (Kimi-K3 AttnRes scalar projections included) and the optimized
    N=1 GEMV path are all accepted without alignment preconditions.
    """
    assert (
        _should_use_bf16_linear(monkeypatch, "890p", bf16_env=True, bias=False, n=n)
        is True
    )


@pytest.mark.parametrize(
    ("n", "k", "misaligned", "expected"),
    [
        (64, 16, False, True),  # even N: no constraints
        (1, 16, False, True),  # N=1 GEMV: K%8==0, aligned operands
        (1, 16, True, False),  # N=1 GEMV: unaligned x/weight rejected
        (1, 12, False, False),  # N=1 GEMV: K%8!=0 rejected
        (3, 16, False, False),  # odd N>1: rejected, falls back to acblas
        (129, 16, False, False),
    ],
)
def test_bf16_dense_810e_n_rule(monkeypatch, n, k, misaligned, expected) -> None:
    """On pre-890P (810E) dense accepts even N, or the N=1 GEMV path.

    The GEMV exception additionally requires K % 8 == 0 and 16-byte-aligned
    operands; anything else falls back to acblas instead of failing inside
    the JIT kernel (the PPU "BF16 dense GEMM requires even N" assertion).
    """
    assert (
        _should_use_bf16_linear(
            monkeypatch,
            "810e",
            bf16_env=True,
            bias=False,
            n=n,
            k=k,
            misaligned=misaligned,
        )
        is expected
    )


# =====================================================================
# Kimi-K3 DSA packed projections: the raw-weight caller of the BF16 dense gate.
# =====================================================================
# `KimiK3DSAAttention.pack_projections` concatenates
# [fused_qkv_a_proj 2112 | indexer.wkv_index 160] -> 2272x7168 and
# [q_b_proj 2304 (12 heads x 192 at TP8) | indexer.wq_index 4096 (32 x 128)]
# -> 6400x1536, and `_fused_attention` multiplies both through
# `low_latency_linear` as bare weights: no linear layer, no bias. The vllm-sail
# patch routes that helper through the same gate, so both shapes must be admitted
# on both chips (even N) and follow VLLM_SAIL_DENSE_BF16_DEEPGEMM like the layers.
_DSA_PACKED_SHAPES = [(2272, 7168), (6400, 1536)]


@pytest.mark.parametrize("n,k", _DSA_PACKED_SHAPES)
@pytest.mark.parametrize("chip", CHIPS)
def test_kimi_k3_dsa_packed_weights_follow_the_bf16_dense_switch(
    monkeypatch, chip, n, k
) -> None:
    """Admitted when on, refused when explicitly off, host default when unset."""
    shape = {"n": n, "k": k}
    assert (
        _should_use_bf16_linear(monkeypatch, chip, bf16_env=True, bias=False, **shape)
        is True
    )
    assert (
        _should_use_bf16_linear(monkeypatch, chip, bf16_env=False, bias=False, **shape)
        is False
    )
    assert (
        _should_use_bf16_linear(
            monkeypatch, chip, bf16_env=False, env_unset=True, bias=False, **shape
        )
        is _host_deepgemm_hw_default()
    )


@pytest.mark.parametrize("n,k", _DSA_PACKED_SHAPES)
@pytest.mark.parametrize("operand", [{"dtype": "fp8"}, {"contiguous": False}])
def test_kimi_k3_dsa_packed_weights_reject_unsupported_operands(
    monkeypatch, n, k, operand
) -> None:
    """pack_projections only packs UnquantizedLinearMethod BF16 weights.

    Anything the gate rejects keeps upstream behaviour (try_low_latency_gemm,
    then F.linear) instead of failing inside the JIT kernel.
    """
    assert (
        _should_use_bf16_linear(
            monkeypatch, "890p", bf16_env=True, bias=False, n=n, k=k, **operand
        )
        is False
    )
