# SPDX-License-Identifier: Apache-2.0
"""Route upstream DeepSelect capability checks and calls to the SAIL wheel."""

from __future__ import annotations

import importlib.util
import sys

import torch
from vllm.model_executor.kernels.attention.dsa import sparse_mqa_logits as _sparse
from vllm.model_executor.layers import indexer_topk as _topk
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch
from vllm_sail.utils import deep_select as _sail

_AFFECTED = ">=0.34.0,<0.35.0"
_MODULE = "vllm.model_executor.layers.indexer_topk"
_SPARSE_MODULE = "vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits"
_REASON = "PPU SM89 uses the SAIL BF16/FP32 DeepSelect wheel instead of vllm._deepselect_C."
_REMOVE_WHEN = "vLLM exposes a platform-selectable DeepSelect provider and capability hook."

_original_has = _sparse.has_deep_select
_original_stride = _topk.get_deep_select_stride_requirement
_original_supported = _topk.is_deep_select_supported
_original_topk = _topk.deep_select_topk
_original_resolve = _topk.SparseIndexerTopk.resolve_backend
_original_takes_bf16 = _topk.SparseIndexerTopk.takes_bf16_logits
# PPU MODIFICATION: begin
# Captured defensively: upstream variants without the cooperative hook (and
# CPU test doubles) must not make this whole patch module unimportable. When
# the attribute is absent there is no upstream constraint list to extend, so
# the patched method contributes only the PPU-specific entry (fail closed).
_original_cooperative_constraints = getattr(
    _topk.SparseIndexerTopk, "_cooperative_constraints", None
)
# PPU MODIFICATION: end


@patch(
    _SPARSE_MODULE,
    "has_deep_select",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def has_deep_select() -> bool:
    if current_platform.is_ppu():
        return _sail.is_deep_select_available()
    return _original_has()


@patch(
    _MODULE,
    "get_deep_select_stride_requirement",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def get_deep_select_stride_requirement() -> tuple[int, int]:
    if current_platform.is_ppu():
        if not _sail.is_deep_select_available():
            raise RuntimeError("SAIL DeepSelect wheel is unavailable or disabled")
        return _sail._wheel().get_stride_requirement()
    return _original_stride()


@patch(
    _MODULE,
    "is_deep_select_supported",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def is_deep_select_supported(input: torch.Tensor, topk: int) -> bool:
    if current_platform.is_ppu():
        return _sail.can_use_deep_select(input, topk)
    return _original_supported(input, topk)


@patch(
    _MODULE,
    "deep_select_topk",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def deep_select_topk(
    input: torch.Tensor,
    topk: int,
    end: torch.Tensor | None = None,
    output_idx: torch.Tensor | None = None,
    indices_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    if not current_platform.is_ppu():
        return _original_topk(input, topk, end, output_idx, indices_dtype)
    if output_idx is not None:
        if (
            output_idx.ndim != 2
            or output_idx.shape[0] < input.shape[0]
            or output_idx.shape[1] < topk
        ):
            raise ValueError("DeepSelect output is smaller than [rows, topk]")
        output = output_idx[: input.shape[0], :topk]
    else:
        output = None
    indices = _sail.deep_select_topk(input, topk, end, output, indices_dtype)
    return output_idx if output_idx is not None else indices


@patch(
    _MODULE,
    "SparseIndexerTopk.takes_bf16_logits",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def takes_bf16_logits(self, logits, topk_tokens, num_rows) -> bool:
    # The upstream flags (self._has_deep_select, _HAS_DEEP_SELECT_C) describe
    # the CUDA C extension and are cached at construction, so on PPU they are
    # always False: the caller then upcasts the BF16 logits to FP32 instead of
    # keeping BF16 for DeepSelect. Resolve at call time instead, while keeping
    # non-BF16 inputs False to match upstream's takes_bf16_logits contract.
    if current_platform.is_ppu() and self._backend in ("auto", "deep_select"):
        return (
            logits.dtype == torch.bfloat16
            and _sail.can_use_deep_select(logits, topk_tokens)
        )
    return _original_takes_bf16(self, logits, topk_tokens, num_rows)


@patch(
    _MODULE,
    "SparseIndexerTopk.resolve_backend",
    reason=_REASON,
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
)
def resolve_backend(self, logits, topk_tokens, num_rows):
    if current_platform.is_ppu() and self._backend in ("auto", "deep_select"):
        # Resolve at call time, including for objects cached before patch install.
        # CUDA's cached SM100/_HAS_DEEP_SELECT_C flags do not describe SAIL.
        if _sail.can_use_deep_select(logits, topk_tokens):
            return "deep_select"
        if self._backend == "deep_select":
            raise RuntimeError(
                "SAIL DeepSelect requires an enabled wheel, PPU SM89+, BF16/FP32 "
                "logits and a supported shape; FP32 scores are never rounded"
            )
    return _original_resolve(self, logits, topk_tokens, num_rows)


def _rebind_consumers():
    # These consumers import functions by value. Later imports naturally bind
    # the patched provider; preloaded consumers need the same replacements.
    for names, original, replacement in (
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                "vllm.model_executor.layers.sparse_attn_indexer",
                "vllm.model_executor.layers.sparse_mqa_indexer",
                "vllm.v1.attention.backends.mla.sparse_indexer",
            ),
            _original_has,
            has_deep_select,
        ),
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                _SPARSE_MODULE,
            ),
            _original_stride,
            get_deep_select_stride_requirement,
        ),
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                "vllm.model_executor.layers.sparse_attn_indexer",
                "vllm.models.step5.common.ops.sparse_indexer",
            ),
            _original_supported,
            is_deep_select_supported,
        ),
        (
            (
                "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                "vllm.model_executor.layers.sparse_attn_indexer",
                "vllm.v1.attention.backends.mla.sparse_indexer",
                _SPARSE_MODULE,
            ),
            _original_topk,
            deep_select_topk,
        ),
    ):
        for name in names:
            consumer = sys.modules.get(name)
            if (
                consumer is not None
                and getattr(consumer, replacement.__name__, None) is original
            ):
                patch(
                    name,
                    replacement.__name__,
                    reason=_REASON,
                    affected_versions=_AFFECTED,
                    remove_when=_REMOVE_WHEN,
                )(replacement)


@patch(
    _MODULE,
    "SparseIndexerTopk._cooperative_constraints",
    reason=(
        "cooperative_topk has no PPU implementation, but upstream treats PPU 1.7 "
        "(capability 9.0) as SM90+ and auto-selects it; the persistent kernel is "
        "the implemented PPU path."
    ),
    affected_versions=_AFFECTED,
    remove_when=_REMOVE_WHEN,
    # No allow_missing: a rename of this upstream hook must fail the patch
    # install loudly (vllm_sail/patch/README.md); the None-tolerant capture
    # above only guards the import side on variants outside the pin.
)
def _cooperative_constraints(self, logits, topk_tokens, num_rows):
    # PPU MODIFICATION: begin (None-guarded original, see capture above)
    failures = (
        _original_cooperative_constraints(self, logits, topk_tokens, num_rows)
        if _original_cooperative_constraints is not None
        else []
    )
    # PPU MODIFICATION: end
    if current_platform.is_ppu() and current_platform.is_device_capability((9, 0)):
        # PPU 1.7 reports capability (9, 0), so upstream's SM90+ probe enables a
        # kernel the SAIL wheel does not implement. Mark it unmet so the auto
        # chain falls through to persistent_topk, which PPU does implement.
        failures = list(failures) + [
            "cooperative_topk has no PPU implementation; use persistent_topk"
        ]
    return failures


_rebind_consumers()


# QSA dispatches directly, bypassing SparseIndexerTopk's capability checks.
_QWEN = "vllm.models.qwen4_exp.nvidia"
_QSA = f"{_QWEN}.ops.qsa_indexer"
_HC = f"{_QWEN}.ops.cute_dsl.hc_down_silu"
_LINEAR = f"{_QWEN}.low_latency_gemm"


def _available(name):
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _use_qwen_fallback():
    # Plugin registration may precede device discovery in worker processes.
    return current_platform.is_ppu() and current_platform.is_device_capability((9, 0))


def _rebind_qwen(consumer, name, original, replacement, reason, remove_when):
    path = f"{_QWEN}.{consumer}"
    if getattr(sys.modules.get(path), name, None) is original:
        patch(
            path,
            name,
            reason=reason,
            affected_versions=_AFFECTED,
            remove_when=remove_when,
        )(replacement)


_has_qsa = _available(_QSA)
if _has_qsa:
    _original_qsa = importlib.import_module(_QSA)._topk

    @patch(
        _QSA,
        "_topk",
        reason="Use persistent_topk for QSA on V900.",
        affected_versions=_AFFECTED,
        remove_when="QSA checks for a registered cooperative_topk implementation.",
    )
    def _qsa_topk(
        logits: torch.Tensor,
        visible_blocks: torch.Tensor,
        token_topk: int,
        compress_ratio: int,
        block_indices: torch.Tensor,
        topk_workspace: torch.Tensor,
    ) -> None:
        if not _use_qwen_fallback():
            return _original_qsa(
                logits,
                visible_blocks,
                token_topk,
                compress_ratio,
                block_indices,
                topk_workspace,
            )
        torch.ops._C.persistent_topk(
            logits,
            visible_blocks,
            block_indices,
            topk_workspace,
            token_topk // compress_ratio,
            logits.shape[1],
        )


if _has_qsa and _available(_HC):
    _hc = importlib.import_module(_HC)
    _original_warmup = _hc.request_hc_down_silu_warmup
    _original_hc = _hc.hc_down_silu
    _HC_REASON = (
        "PPU lacks the NVIDIA CuTe DSL HC kernel. Use the unfused projection and SiLU."
    )
    _HC_REMOVE = "The HC fused kernel dispatch checks for native PPU support."

    @patch(
        _HC,
        "request_hc_down_silu_warmup",
        reason=_HC_REASON,
        affected_versions=_AFFECTED,
        remove_when=_HC_REMOVE,
    )
    def _skip_hc_warmup(m_values, rank, hc, k):
        if not _use_qwen_fallback():
            return _original_warmup(m_values, rank, hc, k)
        return None

    @patch(
        _HC,
        "hc_down_silu",
        reason=_HC_REASON,
        affected_versions=_AFFECTED,
        remove_when=_HC_REMOVE,
    )
    def _hc_down_silu(x, weight, rank, hc):
        if not _use_qwen_fallback():
            return _original_hc(x, weight, rank, hc)
        from vllm.models.qwen4_exp.nvidia.hyperconnection import hc_silu

        projected = torch.nn.functional.linear(x, weight)
        return hc_silu(projected[:, :rank], hc), projected[:, rank : rank + hc]

    _rebind_qwen(
        "hyperconnection",
        "hc_down_silu",
        _original_hc,
        _hc_down_silu,
        _HC_REASON,
        _HC_REMOVE,
    )
    _rebind_qwen(
        "model",
        "request_hc_down_silu_warmup",
        _original_warmup,
        _skip_hc_warmup,
        _HC_REASON,
        _HC_REMOVE,
    )


if _has_qsa and _available(_LINEAR):
    _ENABLE = "enable_qwen4_exp_low_latency_gemm"
    _original_enable = getattr(importlib.import_module(_LINEAR), _ENABLE)
    _LINEAR_REASON = "Small-batch skinny GEMM plans require NVIDIA CuTe DSL kernels."
    _LINEAR_REMOVE = "Skinny GEMM dispatch accounts for PPU support."

    @patch(
        _LINEAR,
        _ENABLE,
        reason=_LINEAR_REASON,
        affected_versions=_AFFECTED,
        remove_when=_LINEAR_REMOVE,
    )
    def _keep_native_linear(module, dtype):
        if not _use_qwen_fallback():
            return _original_enable(module, dtype)
        return None

    for _consumer in ("model", "mtp"):
        _rebind_qwen(
            _consumer,
            _ENABLE,
            _original_enable,
            _keep_native_linear,
            _LINEAR_REASON,
            _LINEAR_REMOVE,
        )
