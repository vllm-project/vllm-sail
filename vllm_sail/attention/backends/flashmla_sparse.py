# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse FlashMLA with native-head FP8 decode and padded BF16 prefill."""

from __future__ import annotations

from functools import wraps

import torch
from vllm.platforms.interface import DeviceCapability
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backends.mla import flashmla_sparse as sparse

from vllm_sail import envs as sail_envs


class PPUFlashMLASparseMetadataBuilder(sparse.FlashMLASparseMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if self.use_pcp:
            # MRV2 can assign both a leading and a trailing segment per request.
            # Size the scratch up front so torch.subtract never resizes a view.
            rows = 2 * vllm_config.scheduler_config.max_num_seqs
            lens = self._context_lens_cpu
            if lens.numel() < rows:
                self._context_lens_cpu = lens.new_empty(
                    (rows,), pin_memory=lens.is_pinned()
                )
        # The SAIL scheduler needs one eight-word entry per compute unit.
        self.tile_scheduler_metadata_buffer = torch.empty(
            (num_compute_units(device.index), 8), dtype=torch.int32, device=device
        )


class PPUFlashMLASparseImpl(sparse.FlashMLASparseImpl):
    def _compute_fp8_mixed_batch(self, num_heads, vllm_config, sliding_window):
        # Upstream uses this decision to reserve the BF16 gather workspace.
        if sail_envs.VLLM_SAIL_SPARSE_MLA_FP8_PREFILL:
            return False
        return super()._compute_fp8_mixed_batch(num_heads, vllm_config, sliding_window)

    @wraps(sparse.FlashMLASparseImpl.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sail_quantized_prefill = False
        if sail_envs.VLLM_SAIL_SPARSE_MLA_FP8_PREFILL and not self.fp8_use_mixed_batch:
            # PCP+DCP and non-quantized layers can skip _compute_fp8_mixed_batch.
            from vllm_sail.attention.backends.sparse_mla_fp8_prefill import (
                validate_prefill,
            )

            validate_prefill(self)
            self._sail_quantized_prefill = True

    def _bf16_flash_mla_kernel(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        topk_length=None,
        actual_num_heads=None,
        out=None,
    ):
        if not self._sail_quantized_prefill:
            return super()._bf16_flash_mla_kernel(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                topk_length=topk_length,
                actual_num_heads=actual_num_heads,
                out=out,
            )
        from vllm_sail.attention.backends.sparse_mla_fp8_prefill import (
            _bf16_flash_mla_kernel,
        )

        return _bf16_flash_mla_kernel(
            self,
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            topk_length,
            actual_num_heads,
            out,
        )

    def _forward_fp8_kv_separate_prefill_decode(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        attn_metadata,
        *,
        return_all_lse=False,
    ):
        if not self._sail_quantized_prefill:
            # Older providers have no keyword, but retain the default behavior.
            options = {"return_all_lse": True} if return_all_lse else {}
            return super()._forward_fp8_kv_separate_prefill_decode(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata, **options
            )
        from vllm_sail.attention.backends.sparse_mla_fp8_prefill import (
            _forward_fp8_kv_separate_prefill_decode,
        )

        return _forward_fp8_kv_separate_prefill_decode(
            self,
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            attn_metadata,
            return_all_lse=return_all_lse,
        )

    def _should_use_bf16_small_head_kernel(self, actual_num_heads: int) -> bool:
        # SAIL sparse BF16 prefill requires 64/128 heads, even on major 9.
        return False

    def _fp8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: sparse.FlashMLASparseMetadata.FP8KernelMetadata,
        topk_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # PPU MODIFICATION: begin
        # Preserve the upstream sparse FP8 call contract, but pass q directly.
        # Its runtime head count also includes any heads gathered by DCP. PPU's
        # FlashMLASchedMeta initializes lazily from that shape; no padding or
        # output/LSE head slicing is needed. Resolve the provider on the upstream
        # module so the FlashMLA op patch and loaded-alias rebinding stay effective.
        return sparse.flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            head_dim_v=512,
            cache_seqlens=kernel_metadata.cache_lens,
            # Length-dependent schedules cannot reuse the shared metadata.
            tile_scheduler_metadata=(
                kernel_metadata.scheduler_metadata
                if topk_length is None
                else sparse.get_mla_metadata()[0]
            ),
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=self.softmax_scale,
            topk_length=topk_length,
            enable_batch_invariant=sparse.envs.VLLM_BATCH_INVARIANT,
            **(
                {"fp32_kv_scales": True}
                if getattr(self, "fp32_kv_scales", False)
                else {}
            ),
        )
        # PPU MODIFICATION: end


class PPUFlashMLASparseBackend(sparse.FlashMLASparseBackend):
    @staticmethod
    def get_builder_cls() -> type[PPUFlashMLASparseMetadataBuilder]:
        return PPUFlashMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[PPUFlashMLASparseImpl]:
        return PPUFlashMLASparseImpl

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in (8, 9, 10)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if head_size != 512 or device_capability.major != 8:
            return super().supports_combination(
                head_size,
                dtype,
                kv_cache_dtype,
                block_size,
                use_mla,
                has_sink,
                use_sparse,
                use_mm_prefix,
                device_capability,
            )
        # The direct bf16 NoPE-512 cache is only correct without a quantized
        # envelope; plain fp8 caches need the 576/656B DS-MLA layout.
        if kv_cache_dtype not in (None, "auto", "bfloat16", "float16"):
            return (
                "FLASHMLA_SPARSE supports head_size 512 only with a bf16 kv-cache "
                f"on PPU (NoPE), got kv_cache_dtype={kv_cache_dtype}"
            )
        # Direct bf16 NoPE-512 is only correct for rope-free models.
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        if vllm_config.model_config is not None:
            hf_text_config = vllm_config.model_config.hf_text_config
            if getattr(hf_text_config, "qk_rope_head_dim", 64) != 0:
                return (
                    "FLASHMLA_SPARSE supports head_size 512 only for "
                    "rope-free (NoPE) models"
                )
        return None
