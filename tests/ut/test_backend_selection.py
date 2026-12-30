# SPDX-License-Identifier: Apache-2.0
"""Exercise per-chip backend priorities, kernel support and environment overrides."""

from __future__ import annotations

import ast
import enum
import sys
import types

import pytest

from tests.conftest import CHIP_PROFILES
from tests.support.source import PACKAGE_ROOT, definition, function
from vllm_sail import envs as ppu_envs

CHIPS = sorted(CHIP_PROFILES)


@pytest.fixture(autouse=True)
def clean_backend_environment(monkeypatch):
    for prefix in ("VLLM_SAIL", "VLLM_PPU"):
        for suffix in ("MOE_BACKEND", "DENSE_BACKEND"):
            monkeypatch.delenv(f"{prefix}_{suffix}", raising=False)


def platform_double(chip: str) -> types.SimpleNamespace:
    """A ``current_platform`` double carrying only this chip's capability."""
    capability = tuple(CHIP_PROFILES[chip].capability)

    def is_device_capability(value) -> bool:
        if isinstance(value, tuple):
            return capability == tuple(value)
        return capability[0] * 10 + capability[1] >= value

    return types.SimpleNamespace(
        is_ppu=lambda: True,
        is_cuda=lambda: True,
        get_device_capability=lambda device_id=0: capability,
        get_device_name=lambda device_id=0: CHIP_PROFILES[chip].name,
        is_device_capability=is_device_capability,
    )


def _stub_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs) -> None:
    """Bind ``name`` in ``sys.modules`` so function-local imports resolve."""
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


# ---------------------------------------------------------------------------
# Stub enums mirroring the upstream/PPU-extended backend members. Only ``.name``
# matters: the selectors build lists of enum members and the assertions compare
# their names, exactly as ``int8.py``'s own logging does.
# ---------------------------------------------------------------------------
class _ActivationFormat(enum.Enum):
    Standard = "Standard"
    BatchedExperts = "BatchedExperts"


class _UnquantizedMoeBackend(enum.Enum):
    PPU_DEEPGEMM = "PPU_DEEPGEMM"
    BATCHED_PPU_DEEPGEMM = "BATCHED_PPU_DEEPGEMM"
    ACEXT = "ACEXT"
    TRITON = "TRITON"
    BATCHED_TRITON = "BATCHED_TRITON"


class _Int8MoeBackend(enum.Enum):
    PPU_DEEPGEMM = "PPU_DEEPGEMM"
    BATCHED_PPU_DEEPGEMM = "BATCHED_PPU_DEEPGEMM"
    ACEXT = "ACEXT"
    TRITON = "TRITON"
    MARLIN = "MARLIN"


class _Fp8MoeBackend(enum.Enum):
    DEEPGEMM = "DEEPGEMM"
    PPU_DEEPGEMM = "PPU_DEEPGEMM"
    BATCHED_DEEPGEMM = "BATCHED_DEEPGEMM"
    BATCHED_PPU_DEEPGEMM = "BATCHED_PPU_DEEPGEMM"
    TRITON = "TRITON"


class _AttentionBackendEnum(enum.Enum):
    FLASHMLA = "FLASHMLA"
    TRITON_MLA = "TRITON_MLA"
    FLASHMLA_SPARSE = "FLASHMLA_SPARSE"
    FLASH_ATTN = "FLASH_ATTN"
    TRITON_ATTN = "TRITON_ATTN"
    FLEX_ATTENTION = "FLEX_ATTENTION"


def _moe_config(*, batched: bool = False, has_bias: bool = False, backend="auto"):
    return types.SimpleNamespace(
        activation_format=(
            _ActivationFormat.BatchedExperts
            if batched or backend == "batched_triton"
            else _ActivationFormat.Standard
        ),
        moe_backend=backend,
        has_bias=has_bias,
    )


# ---------------------------------------------------------------------------
# MoE oracle candidate lists.
# ---------------------------------------------------------------------------
def _unquantized_backends(
    monkeypatch: pytest.MonkeyPatch, chip: str, *, acext_available: bool
) -> list[str]:
    _stub_module(monkeypatch, "vllm.platforms", current_platform=platform_double(chip))
    _stub_module(
        monkeypatch,
        "vllm_sail.model_executor.layers.fused_moe.experts.acext",
        is_acext_supported=lambda: acext_available,
    )
    _stub_module(
        monkeypatch,
        "vllm_sail.utils.deep_gemm",
        is_deep_gemm_supported=lambda: True,
    )
    namespace = {
        "mk": types.SimpleNamespace(FusedMoEActivationFormat=_ActivationFormat),
        "ppu_envs": ppu_envs,
        "UnquantizedMoeBackend": _UnquantizedMoeBackend,
        "_upstream_get_priority_backends": lambda config: [],
    }
    fn = function(
        "vllm_sail/registry/moe_backends/unquantized.py",
        "_get_priority_backends",
        namespace,
    )
    return [b.name for b in fn(_moe_config())]


def _int8_backends(
    monkeypatch: pytest.MonkeyPatch,
    chip: str,
    *,
    acext_available: bool,
) -> list[str]:
    _stub_module(monkeypatch, "vllm.platforms", current_platform=platform_double(chip))
    _stub_module(
        monkeypatch,
        "vllm_sail.model_executor.layers.fused_moe.experts.acext",
        is_acext_supported=lambda: acext_available,
    )
    _stub_module(
        monkeypatch,
        "vllm_sail.utils.deep_gemm",
        is_deep_gemm_supported=lambda: True,
        # The int8 selector gained the two V900 probes; both test chips are
        # pre-1.7 generations, so the doubles keep the legacy ordering.
        is_ppu_17=lambda: False,
        dg_has_renamed_entries=lambda: False,
    )
    namespace = {
        "Int8MoeBackend": _Int8MoeBackend,
        "_upstream_get_priority_backends": lambda config: [
            _Int8MoeBackend.TRITON,
            _Int8MoeBackend.MARLIN,
        ],
        "ppu_envs": ppu_envs,
        "logger": types.SimpleNamespace(info=lambda *a, **k: None),
    }
    fn = function(
        "vllm_sail/registry/moe_backends/int8.py", "_get_priority_backends", namespace
    )
    return [b.name for b in fn(_moe_config())]


def _fp8_backends(monkeypatch: pytest.MonkeyPatch, chip: str) -> list[str]:
    _stub_module(monkeypatch, "vllm.platforms", current_platform=platform_double(chip))
    namespace = {
        "Fp8MoeBackend": _Fp8MoeBackend,
        "_upstream_get_priority_backends": lambda config, weight_key, activation_key: [
            _Fp8MoeBackend.DEEPGEMM,
            _Fp8MoeBackend.BATCHED_DEEPGEMM,
            _Fp8MoeBackend.TRITON,
        ],
        "ppu_envs": ppu_envs,
    }
    fn = function(
        "vllm_sail/registry/moe_backends/fp8.py", "_get_priority_backends", namespace
    )
    return [b.name for b in fn(None, None, None)]


def _mxfp4_activation_key(monkeypatch: pytest.MonkeyPatch, chip: str):
    """Return the activation key ``select_deepseek_v4_mxfp4_moe_backend`` picks."""
    _stub_module(monkeypatch, "vllm.platforms", current_platform=platform_double(chip))
    seen: dict = {}

    def _select(config, activation_key=None):
        seen["activation_key"] = activation_key
        return (None, None)

    namespace = {
        "oracle": types.SimpleNamespace(
            select_mxfp4_moe_backend=_select, kMxfp4Dynamic="kMxfp4Dynamic"
        ),
        "_upstream_select_deepseek_v4": lambda config: (None, None),
    }
    fn = function(
        "vllm_sail/registry/moe_backends/mxfp4.py",
        "select_deepseek_v4_mxfp4_moe_backend",
        namespace,
    )
    fn(_moe_config(backend="auto"))
    return seen["activation_key"]


# ---------------------------------------------------------------------------
# Linear-kernel selection plan and per-chip support gates.
# ---------------------------------------------------------------------------
def _linear_selection_plan_names() -> dict[str, list[str]]:
    """Statically read ``_selection_plan()``'s returned (type, [classes]) pairs."""
    path = PACKAGE_ROOT / "vllm_sail/registry/linear_kernels/__init__.py"
    fn = definition(path, "_selection_plan")
    returned = next(node for node in ast.walk(fn) if isinstance(node, ast.Return))
    plan: dict[str, list[str]] = {}
    for entry in returned.value.elts:  # type: ignore[attr-defined]
        kernel_type = entry.elts[0].value
        classes = [name.id for name in entry.elts[1].elts]
        plan[kernel_type] = classes
    return plan


def _should_use_fp8_linear(weight_shape=(128, 256)) -> bool:
    fn = function(
        "vllm_sail/utils/deep_gemm.py",
        "should_use_deepgemm_for_fp8_linear",
        {
            "ppu_envs": ppu_envs,
            "torch": types.SimpleNamespace(bfloat16="bf16"),
            "is_deep_gemm_supported": lambda: True,
        },
    )
    return bool(fn("bf16", weight_shape))


def _attention_priorities(chip: str, use_mla: bool) -> list[str]:
    namespace = {"AttentionBackendEnum": _AttentionBackendEnum}
    fn = function("vllm_sail/platform.py", "_get_backend_priorities", namespace)
    capability = tuple(CHIP_PROFILES[chip].capability)
    return [b.name for b in fn(use_mla, capability)]


# ===========================================================================
# MoE backend selection.
# ===========================================================================
@pytest.mark.parametrize("chip", CHIPS)
def test_unquantized_moe_candidate_ordering(monkeypatch, chip) -> None:
    """BF16 MoE: ACEXT is offered only on ZW-810E; DeepGEMM leads on both."""
    acext_available = CHIP_PROFILES[chip].acext
    got = _unquantized_backends(monkeypatch, chip, acext_available=acext_available)
    if chip == "810e":
        expected = [
            "PPU_DEEPGEMM",
            "ACEXT",
            "BATCHED_PPU_DEEPGEMM",
            "TRITON",
            "BATCHED_TRITON",
        ]
    else:
        expected = [
            "PPU_DEEPGEMM",
            "BATCHED_PPU_DEEPGEMM",
            "TRITON",
            "BATCHED_TRITON",
        ]
    assert got == expected, f"{chip}: unquantized MoE candidates {got} != {expected}"


@pytest.mark.parametrize("chip", CHIPS)
def test_int8_moe_candidate_ordering(monkeypatch, chip) -> None:
    """W8A8-INT8 MoE: PPU DeepGEMM/ACEXT are prepended; ACEXT only on 810E."""
    acext_available = CHIP_PROFILES[chip].acext
    got = _int8_backends(monkeypatch, chip, acext_available=acext_available)
    if chip == "810e":
        expected = [
            "PPU_DEEPGEMM",
            "ACEXT",
            "BATCHED_PPU_DEEPGEMM",
            "TRITON",
            "MARLIN",
        ]
    else:
        expected = ["PPU_DEEPGEMM", "BATCHED_PPU_DEEPGEMM", "TRITON", "MARLIN"]
    assert got == expected, f"{chip}: int8 MoE candidates {got} != {expected}"


@pytest.mark.parametrize("chip", CHIPS)
def test_fp8_moe_candidate_insertion(monkeypatch, chip) -> None:
    """FP8 MoE: PPU DeepGEMM slots in right after the upstream DeepGEMM entry.

    The fp8 oracle candidate list is deliberately capability-independent; the
    ``(8, 0)`` exclusion is enforced at the kernel ``is_supported`` layer (see
    ``test_linear_kernel_support_per_chip``).
    """
    got = _fp8_backends(monkeypatch, chip)
    expected = [
        "DEEPGEMM",
        "PPU_DEEPGEMM",
        "BATCHED_DEEPGEMM",
        "BATCHED_PPU_DEEPGEMM",
        "TRITON",
    ]
    assert got == expected, f"{chip}: fp8 MoE candidates {got} != {expected}"


@pytest.mark.parametrize("chip", CHIPS)
def test_mxfp4_deepseek_v4_activation_gate(monkeypatch, chip) -> None:
    """MXFP4 native W4A4 DeepGEMM (dynamic act key) is a ZW-890P-only path."""
    activation_key = _mxfp4_activation_key(monkeypatch, chip)
    if chip == "890p":
        assert activation_key == "kMxfp4Dynamic", activation_key
    else:
        assert activation_key is None, activation_key


@pytest.mark.parametrize("chip", CHIPS)
def test_moe_backend_env_overrides_unquantized(monkeypatch, chip) -> None:
    """``VLLM_SAIL_MOE_BACKEND`` forces the unquantized candidate list.

    ``deepgemm`` drops ACEXT even on ZW-810E (where it is otherwise present);
    ``acext`` drops the PPU DeepGEMM entries and keeps ACEXT (only meaningful on
    ZW-810E, since ACEXT is unavailable on ZW-890P).
    """
    acext_available = CHIP_PROFILES[chip].acext

    monkeypatch.setenv("VLLM_SAIL_MOE_BACKEND", "deepgemm")
    got = _unquantized_backends(monkeypatch, chip, acext_available=acext_available)
    assert got == [
        "PPU_DEEPGEMM",
        "BATCHED_PPU_DEEPGEMM",
        "TRITON",
        "BATCHED_TRITON",
    ], got

    monkeypatch.setenv("VLLM_SAIL_MOE_BACKEND", "acext")
    got = _unquantized_backends(monkeypatch, chip, acext_available=acext_available)
    # ACEXT only survives where the hardware supports it.
    assert got == (
        ["ACEXT", "TRITON", "BATCHED_TRITON"]
        if chip == "810e"
        else ["TRITON", "BATCHED_TRITON"]
    ), got


@pytest.mark.parametrize("chip", CHIPS)
@pytest.mark.parametrize("value", ["deepgemm", "acext", "triton"])
def test_moe_backend_env_overrides_fp8(monkeypatch, chip, value) -> None:
    """On fp8, only ``deepgemm`` (or unset) keeps the PPU DeepGEMM candidate."""
    monkeypatch.setenv("VLLM_SAIL_MOE_BACKEND", value)
    got = _fp8_backends(monkeypatch, chip)
    if value == "deepgemm":
        assert "PPU_DEEPGEMM" in got
        assert got.index("PPU_DEEPGEMM") == got.index("DEEPGEMM") + 1
    else:
        # An explicit non-deepgemm request short-circuits to the upstream list.
        assert got == ["DEEPGEMM", "BATCHED_DEEPGEMM", "TRITON"], got


# ===========================================================================
# Dense backend override.
# ===========================================================================
def test_dense_backend_env_overrides_fp8_linear(monkeypatch) -> None:
    """``VLLM_SAIL_DENSE_BACKEND`` steers the dense fp8 DeepGEMM decision."""
    assert _should_use_fp8_linear() is True  # default: DeepGEMM eligible

    monkeypatch.setenv("VLLM_SAIL_DENSE_BACKEND", "deepgemm")
    assert _should_use_fp8_linear() is True

    monkeypatch.setenv("VLLM_SAIL_DENSE_BACKEND", "acext")
    assert _should_use_fp8_linear() is False

    monkeypatch.setenv("VLLM_SAIL_DENSE_BACKEND", "triton")
    assert _should_use_fp8_linear() is False


def test_dense_fp8_linear_still_respects_shape_gate() -> None:
    """An N not divisible by 64 defeats DeepGEMM regardless of the env."""
    assert _should_use_fp8_linear((100, 256)) is False


# ===========================================================================
# Linear-kernel selection plan.
# ===========================================================================
def test_linear_kernel_selection_plan_structure() -> None:
    """The prepend order PPU writes into upstream's CUDA bucket is fixed."""
    assert _linear_selection_plan_names() == {
        "mxfp8": ["PPUEmulationMxfp8LinearKernel"],
        "int8": ["PPUInt8ScaledMMLinearKernel"],
        "fp8": [
            "PPUDeepGemmFP8ScaledMMLinearKernel",
            "PPUCutlassFP8ScaledMMLinearKernel",
        ],
        "fp8_block": [
            "PPUDeepGemmFp8BlockScaledMMKernel",
            "PPUCutlassFp8BlockScaledMMKernel",
        ],
    }


@pytest.mark.parametrize("chip", CHIPS)
def test_linear_kernel_support_per_chip(chip) -> None:
    """int8/Cutlass kernels run on both chips; DeepGEMM fp8 needs ZW-890P."""
    expected = {
        "PPUInt8ScaledMMLinearKernel": True,
        "PPUDeepGemmFP8ScaledMMLinearKernel": chip == "890p",
        "PPUCutlassFP8ScaledMMLinearKernel": True,
        "PPUDeepGemmFp8BlockScaledMMKernel": chip == "890p",
        "PPUCutlassFp8BlockScaledMMKernel": True,
    }
    for class_name, want in expected.items():
        got, reason = function(
            "vllm_sail/model_executor/kernels/linear/scaled_mm/ppu.py",
            f"{class_name}.is_supported",
            {
                "current_platform": platform_double(chip),
                "is_deep_gemm_supported": lambda: True,
            },
        )(None)
        assert got is want, f"{chip}: {class_name}.is_supported={got}, want {want}"
        if not want:
            assert "SM80" in reason


# ===========================================================================
# Attention backend priorities.
# ===========================================================================
@pytest.mark.parametrize("chip", CHIPS)
def test_attention_backend_priorities(chip) -> None:
    """MLA and non-MLA priority lists are exact and identical on both chips."""
    assert _attention_priorities(chip, use_mla=True) == [
        "FLASHMLA",
        "TRITON_MLA",
        "FLASHMLA_SPARSE",
    ]
    assert _attention_priorities(chip, use_mla=False) == [
        "FLASH_ATTN",
        "TRITON_ATTN",
        "FLEX_ATTENTION",
    ]


def test_vit_attention_backends_are_cuda_subset_source() -> None:
    """``get_supported_vit_attn_backends`` must never list a forbidden backend.

    Verified structurally (CPU-only): every ``AttentionBackendEnum`` member the
    method can return is in the PPU-allowed vision set.
    """
    path = PACKAGE_ROOT / "vllm_sail/platform.py"
    fn = definition(path, "PPUPlatform.get_supported_vit_attn_backends")
    referenced = {
        node.attr
        for node in ast.walk(fn)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "AttentionBackendEnum"
    }
    assert referenced == {"FLASH_ATTN", "TRITON_ATTN", "TORCH_SDPA"}
