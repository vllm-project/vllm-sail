# SPDX-License-Identifier: Apache-2.0
"""Keep Qwen4Exp's NVIDIA CuTeDSL kernels off PPU."""

import sys

import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import use_gvr2_topk
from vllm.platforms import current_platform

from vllm_sail.patch.utils import PATCH_MARKER, patch
from vllm_sail.platform_utils import is_ppu

_PROVIDER = "vllm.models.qwen4_exp.nvidia.ops.hc"
_CONSUMER = "vllm.models.qwen4_exp.nvidia.hyperconnection"
_NAME = "hc_up_gate_mix_small_m_supported"
_SKINNY_GEMM = "vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm"
_SKINNY_AVAILABLE = "ShapeDynamicSkinnyGemm.is_available"
_REASON = "PPU reuses SM8x capability IDs but cannot run NVIDIA CuTeDSL kernels."
_REMOVE_WHEN = "Upstream checks CuTeDSL availability on the active platform."


@patch(_PROVIDER, _NAME, reason=_REASON, remove_when=_REMOVE_WHEN)
def hc_up_gate_mix_small_m_supported(w_up, hc_count):
    if is_ppu(current_platform):
        return False
    original = getattr(hc_up_gate_mix_small_m_supported, PATCH_MARKER)[
        f"{_PROVIDER}.{_NAME}"
    ]
    return original(w_up, hc_count)


_consumer = sys.modules.get(_CONSUMER)
if _consumer is not None and getattr(_consumer, _NAME, None) is not hc_up_gate_mix_small_m_supported:
    patch(_CONSUMER, _NAME, reason=_REASON, remove_when=_REMOVE_WHEN)(
        hc_up_gate_mix_small_m_supported
    )


@patch(_SKINNY_GEMM, _SKINNY_AVAILABLE, reason=_REASON, remove_when=_REMOVE_WHEN)
def is_available():
    if is_ppu(current_platform):
        return False
    original = getattr(is_available, PATCH_MARKER)[f"{_SKINNY_GEMM}.{_SKINNY_AVAILABLE}"]
    return original()


_QWEN = "vllm.models.qwen4_exp.nvidia"
_HC_MODULE = f"{_QWEN}.hyperconnection"
_HC_INIT = "GatedResidual.__init__"
_HC_WARMUP_MODULE = f"{_QWEN}.ops.cute_dsl.hc_down_silu"
_HC_WARMUP = "request_hc_down_silu_warmup"
_QSA_MODULE = f"{_QWEN}.ops.qsa_indexer"


def _is_v900():
    return is_ppu(current_platform) and current_platform.is_device_capability(90)


@patch(_HC_MODULE, _HC_INIT, reason=_REASON, remove_when=_REMOVE_WHEN)
def gated_residual_init(self, *args, **kwargs):
    original = getattr(gated_residual_init, PATCH_MARKER)[f"{_HC_MODULE}.{_HC_INIT}"]
    original(self, *args, **kwargs)
    if _is_v900():
        self._use_hc_down_silu = False


@patch(_HC_WARMUP_MODULE, _HC_WARMUP, reason=_REASON, remove_when=_REMOVE_WHEN)
def request_hc_down_silu_warmup(m_values, rank, hc, k):
    if _is_v900():
        return
    original = getattr(request_hc_down_silu_warmup, PATCH_MARKER)[
        f"{_HC_WARMUP_MODULE}.{_HC_WARMUP}"
    ]
    return original(m_values, rank, hc, k)


_model = sys.modules.get(f"{_QWEN}.model")
if _model is not None and getattr(_model, _HC_WARMUP, None) is not None:
    if getattr(_model, _HC_WARMUP) is not request_hc_down_silu_warmup:
        patch(f"{_QWEN}.model", _HC_WARMUP, reason=_REASON, remove_when=_REMOVE_WHEN)(
            request_hc_down_silu_warmup
        )


@patch(
    _QSA_MODULE,
    "_topk",
    reason="V900 implements persistent_topk but has no cooperative_topk kernel.",
    remove_when="QSA checks for a registered cooperative_topk implementation.",
)
def _qsa_topk(
    logits,
    visible_blocks,
    token_topk,
    compress_ratio,
    block_indices,
    topk_workspace,
    topk_backend,
    prefill,
):
    if not _is_v900():
        original = getattr(_qsa_topk, PATCH_MARKER)[f"{_QSA_MODULE}._topk"]
        return original(
            logits,
            visible_blocks,
            token_topk,
            compress_ratio,
            block_indices,
            topk_workspace,
            topk_backend,
            prefill,
        )

    block_topk = token_topk // compress_ratio
    width = logits.shape[1]
    # Keep upstream's error for an explicit unsupported FlashInfer request.
    use_gvr2_topk(topk_backend, block_topk, width)
    torch.ops._C.persistent_topk(
        logits, visible_blocks, block_indices, topk_workspace, block_topk, width
    )
