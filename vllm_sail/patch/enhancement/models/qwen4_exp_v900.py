# SPDX-License-Identifier: Apache-2.0
"""Keep Qwen4Exp off NVIDIA-only top-k and CuTe DSL kernels on V900."""

from __future__ import annotations

import importlib
import sys

import torch
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

logger = init_logger(__name__)
_AFFECTED = ">=0.34.0,<0.35.0"
_QWEN = "vllm.models.qwen4_exp.nvidia"
_QSA = f"{_QWEN}.ops.qsa_indexer"
_HC = f"{_QWEN}.ops.cute_dsl.hc_down_silu"
_LINEAR = f"{_QWEN}.low_latency_gemm"
_HC_REASON = (
    "PPU lacks the NVIDIA CuTe DSL HC kernel. Use the unfused projection and SiLU."
)
_HC_REMOVE = "The HC fused kernel dispatch checks for native PPU support."
_LINEAR_REASON = "Small-batch skinny GEMM plans require NVIDIA CuTe DSL kernels."
_LINEAR_REMOVE = "Skinny GEMM dispatch accounts for PPU support."


def _use_qwen_fallback():
    # Plugin registration may precede device discovery in worker processes.
    return current_platform.is_ppu() and current_platform.is_device_capability((9, 0))


# QSA dispatches directly, bypassing SparseIndexerTopk's capability checks.
try:
    _qsa = importlib.import_module(_QSA)
except ImportError as exc:
    logger.warning("Skipping Qwen4Exp top-k patch for %s (%s).", _QSA, exc)
else:
    _original_qsa = _qsa._topk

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


try:
    _hc = importlib.import_module(_HC)
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu as _hc_silu
except ImportError as exc:
    logger.warning("Skipping Qwen4Exp HC patches for %s (%s).", _HC, exc)
else:
    _original_warmup = _hc.request_hc_down_silu_warmup
    _original_hc = _hc.hc_down_silu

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
        projected = torch.nn.functional.linear(x, weight)
        return _hc_silu(projected[:, :rank], hc), projected[:, rank : rank + hc]

    # Consumers imported before installation still hold the original functions.
    for _path, _name, _original, _replacement in (
        (f"{_QWEN}.hyperconnection", "hc_down_silu", _original_hc, _hc_down_silu),
        (
            f"{_QWEN}.model",
            "request_hc_down_silu_warmup",
            _original_warmup,
            _skip_hc_warmup,
        ),
    ):
        if getattr(sys.modules.get(_path), _name, None) is _original:
            patch(
                _path,
                _name,
                reason=_HC_REASON,
                affected_versions=_AFFECTED,
                remove_when=_HC_REMOVE,
            )(_replacement)


try:
    _linear = importlib.import_module(_LINEAR)
except ImportError as exc:
    logger.warning("Skipping Qwen4Exp linear patch for %s (%s).", _LINEAR, exc)
else:
    _ENABLE = "enable_qwen4_exp_low_latency_gemm"
    _original_enable = _linear.enable_qwen4_exp_low_latency_gemm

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

    for _path in (f"{_QWEN}.model", f"{_QWEN}.mtp"):
        if getattr(sys.modules.get(_path), _ENABLE, None) is _original_enable:
            patch(
                _path,
                _ENABLE,
                reason=_LINEAR_REASON,
                affected_versions=_AFFECTED,
                remove_when=_LINEAR_REMOVE,
            )(_keep_native_linear)
