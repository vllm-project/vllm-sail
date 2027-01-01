# SPDX-License-Identifier: Apache-2.0
"""Install PPU backends by path, before the first cached attention selection."""

from __future__ import annotations


def register() -> None:
    from vllm.platforms import current_platform

    from vllm_sail.platform_utils import is_ppu

    if not is_ppu(current_platform):
        return

    from vllm.v1.attention.backends.mla.prefill.registry import (
        MLAPrefillBackendEnum,
        register_mla_prefill_backend,
    )
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    # Keep the existing enum identities for explicit configuration, platform
    # priority lists and model-specific comparisons. Resolution stays lazy.
    register_backend(
        AttentionBackendEnum.FLASH_ATTN,
        "vllm_sail.attention.backends.flash_attn.PPUFlashAttentionBackend",
    )
    register_backend(
        AttentionBackendEnum.FLASH_ATTN_DIFFKV,
        "vllm_sail.attention.backends.flash_attn_diffkv.PPUFlashAttentionDiffKVBackend",
    )
    register_backend(
        AttentionBackendEnum.FLASHMLA,
        "vllm_sail.attention.backends.flashmla.PPUFlashMLABackend",
    )
    register_backend(
        AttentionBackendEnum.FLASHMLA_SPARSE,
        "vllm_sail.attention.backends.flashmla_sparse.PPUFlashMLASparseBackend",
    )
    # Platform.get_mla_prefill_backend_cls and the explicit prefill selector
    # both validate the class returned by this enum.
    register_mla_prefill_backend(
        MLAPrefillBackendEnum.FLASH_ATTN,
        "vllm_sail.attention.backends.mla_prefill.PPUFlashAttnPrefillBackend",
    )
