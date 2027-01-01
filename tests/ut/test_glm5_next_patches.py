# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash (``glm5_next``) PPU sparse attention.

``PPUFlashMLASparseBackend`` lets the sparse FlashMLA
backend accept the rope-free (NoPE) ``head_size == 512`` combination on PPU
capability major 8, keeping upstream's kv-cache dtype and rope checks.

The ``layer_types`` allow-list this module used to cover is gone: upstream
removed the allow-list table and the pinned transformers release already
accepts ``deepseek_sparse_attention`` for ``glm5_next``.

Everything here needs an importable vLLM; on a bare CPU runner the whole module
skips.
"""

from __future__ import annotations

import types

import pytest

pytestmark = pytest.mark.requires_runtime

pytest.importorskip("torch", reason="requires torch")
pytest.importorskip("vllm", reason="requires vLLM")

import torch  # noqa: E402
from vllm.platforms.interface import DeviceCapability  # noqa: E402


@pytest.fixture
def backend_cls():
    from vllm_sail.attention.backends.flashmla_sparse import PPUFlashMLASparseBackend

    return PPUFlashMLASparseBackend


def _install_rope_dim(monkeypatch, rope_dim: int) -> None:
    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(qk_rope_head_dim=rope_dim)
        )
    )
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config", lambda: vllm_config, raising=False
    )


def _supports_combination(
    backend_cls,
    *,
    head_size: int = 512,
    kv_cache_dtype: str | None = "auto",
    capability: tuple[int, int] = (8, 0),
) -> str | None:
    return backend_cls.supports_combination(
        head_size=head_size,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        block_size=64,
        use_mla=True,
        has_sink=False,
        use_sparse=True,
        use_mm_prefix=False,
        device_capability=DeviceCapability(*capability),
    )


def test_combination_override_is_local(backend_cls):
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend

    assert issubclass(backend_cls, FlashMLASparseBackend)
    assert (
        backend_cls.supports_combination.__func__
        is not FlashMLASparseBackend.supports_combination.__func__
    )


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "bfloat16", None])
def test_nope_512_is_allowed_on_ppu(monkeypatch, backend_cls, kv_cache_dtype) -> None:
    _install_rope_dim(monkeypatch, 0)
    assert _supports_combination(backend_cls, kv_cache_dtype=kv_cache_dtype) is None


def test_rope_carrying_512_is_still_rejected_on_ppu(monkeypatch, backend_cls) -> None:
    _install_rope_dim(monkeypatch, 64)
    reason = _supports_combination(backend_cls)
    assert reason is not None and "rope-free (NoPE)" in reason


def test_quantized_512_cache_is_still_rejected_on_ppu(monkeypatch, backend_cls) -> None:
    _install_rope_dim(monkeypatch, 0)
    reason = _supports_combination(backend_cls, kv_cache_dtype="fp8_ds_mla")
    assert reason is not None and "bf16 kv-cache" in reason


def test_ppu_sm89_capability_hits_the_ppu_gate(monkeypatch, backend_cls) -> None:
    """890P reports major 8 minor 9; the workaround keys off major 8.

    Upstream rejects major 8 outright, so ``None`` proves the PPU branch
    answered. The kv-cache dtype and rope gates must still fire there.
    """
    _install_rope_dim(monkeypatch, 0)
    assert _supports_combination(backend_cls, capability=(8, 9)) is None

    reason = _supports_combination(
        backend_cls, kv_cache_dtype="fp8_ds_mla", capability=(8, 9)
    )
    assert reason is not None and "bf16 kv-cache" in reason

    _install_rope_dim(monkeypatch, 64)
    reason = _supports_combination(backend_cls, capability=(8, 9))
    assert reason is not None and "rope-free (NoPE)" in reason


def test_ppu_576_keeps_the_upstream_answer(monkeypatch, backend_cls) -> None:
    """DeepSeek-style 576 heads are outside this gate and still resolve."""
    _install_rope_dim(monkeypatch, 64)
    assert _supports_combination(backend_cls, head_size=576) is None
