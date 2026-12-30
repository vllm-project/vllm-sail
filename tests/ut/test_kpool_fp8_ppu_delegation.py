# SPDX-License-Identifier: Apache-2.0
"""Kpool delegates to upstream on FP8-capable PPUs and other platforms."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.requires_runtime

pytest.importorskip("torch")
pytest.importorskip("vllm")

import torch  # noqa: E402


def _patch_module():
    from vllm_sail.patch.enhancement.attention import (
        sparse_attn_indexer_kpool as module,
    )

    return module


_DEFAULT_KWARGS = {
    "gate_score": None,
    "compress_ape": None,
    "index_kpool": 1,
    "positions": None,
}
_PIN_KEYS = frozenset(
    {"self", "hidden_states", "q_quant", "k", "weights", *_DEFAULT_KWARGS}
)


def _fp8_ppu():
    return SimpleNamespace(is_ppu=lambda: True, supports_fp8=lambda: True)


def test_forward_ppu_delegates_to_forward_cuda_on_fp8_ppu(monkeypatch) -> None:
    module = _patch_module()
    spy = SimpleNamespace(forward_cuda=Mock())
    monkeypatch.setattr(module, "current_platform", _fp8_ppu())
    monkeypatch.setattr(module, "_UPSTREAM_FORWARD_CUDA_KEYS", _PIN_KEYS)
    q = torch.zeros(1)
    out = module.forward_ppu(spy, q, q, q, q, gate_score=None, topk_backend="triton")
    assert out is spy.forward_cuda.return_value
    spy.forward_cuda.assert_called_once_with(q, q, q, q, **_DEFAULT_KWARGS)


@pytest.mark.parametrize(
    "ppu,accepts_topk", [(True, False), (False, False), (False, True)]
)
def test_forward_native_respects_upstream_signature(monkeypatch, ppu, accepts_topk):
    module = _patch_module()
    upstream = Mock()
    platform = _fp8_ppu() if ppu else SimpleNamespace(is_ppu=lambda: False)
    # Only newer upstream versions accept topk_backend.
    extra = {"topk_backend": "triton"} if accepts_topk else {}
    monkeypatch.setattr(module, "current_platform", platform)
    monkeypatch.setattr(module, "_upstream_forward_native", upstream)
    monkeypatch.setattr(module, "_UPSTREAM_FORWARD_NATIVE_KEYS", _PIN_KEYS.union(extra))
    q = torch.zeros(1)
    indexer = object()
    out = module.forward_native(indexer, q, q, q, q, topk_backend="triton")
    assert out is upstream.return_value
    upstream.assert_called_once_with(indexer, q, q, q, q, **_DEFAULT_KWARGS, **extra)


def test_fwht_redirect_delegates_original_on_fp8_ppu(monkeypatch) -> None:
    from vllm_sail.patch.enhancement.models import glm5_next as patch_module
    from vllm_sail.patch.utils import PATCH_MARKER

    sentinel = object()
    markers = getattr(patch_module.fwht128_quant_fp8, PATCH_MARKER)
    key = "vllm.models.glm5next.nvidia.ops.kpool_compress.fwht128_quant_fp8"
    monkeypatch.setitem(markers, key, lambda _q: sentinel)
    monkeypatch.setattr(
        type(patch_module.current_platform), "is_ppu", lambda self: True
    )
    monkeypatch.setattr(
        type(patch_module.current_platform),
        "supports_fp8",
        lambda self: True,
    )

    q = torch.zeros((2, 128), dtype=torch.bfloat16)
    assert patch_module.fwht128_quant_fp8(q) is sentinel
