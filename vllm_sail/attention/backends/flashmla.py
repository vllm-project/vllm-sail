# SPDX-License-Identifier: Apache-2.0
"""Dense FlashMLA with SAIL scheduler metadata."""

from __future__ import annotations

import torch
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.mla.flashmla import (
    FlashMLABackend,
    FlashMLAMetadataBuilder,
)

# The SAIL MLA scheduler currently expects this fixed SM count.
_PPU_NUM_SMS = 320


class PPUFlashMLAMetadataBuilder(FlashMLAMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if self.cg_buf_tile_scheduler_metadata is not None:
            self.cg_buf_tile_scheduler_metadata = torch.zeros(
                (_PPU_NUM_SMS, 8), device=self.device, dtype=torch.int32
            )

    def _build_decode(self, block_table_tensor, seq_lens_device, *args, **kwargs):
        if not self.is_fp8_kvcache:
            return super()._build_decode(
                block_table_tensor, seq_lens_device, *args, **kwargs
            )

        # SAIL builds the schedule lazily. Use the upstream non-FP8 branch
        # to avoid copying an opaque FlashMLASchedMeta into int32 buffers.
        self.is_fp8_kvcache = False
        try:
            metadata = super()._build_decode(
                block_table_tensor, seq_lens_device, *args, **kwargs
            )
        finally:
            self.is_fp8_kvcache = True

        from vllm.v1.attention.ops.flashmla import get_mla_metadata_dense_fp8

        # forward_mqa's FP8 branch reads the lazy schedule from this field.
        fp8_sched, _ = get_mla_metadata_dense_fp8(seq_lens_device, 1, 1)
        metadata.scheduler_metadata.tile_scheduler_metadata = fp8_sched
        metadata.scheduler_metadata.num_splits = None
        return metadata


class PPUFlashMLABackend(FlashMLABackend):
    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8

    @staticmethod
    def get_builder_cls() -> type[PPUFlashMLAMetadataBuilder]:
        return PPUFlashMLAMetadataBuilder
