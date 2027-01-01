# SPDX-License-Identifier: Apache-2.0
"""Advertise PPU-safe paged-KV block sizes to the GLM-5.3-Flash kpool indexer.

Zhenwu 810E cannot address ``page_kv`` values that are not a positive multiple of
64 in the SAIL DeepGEMM paged-MQA kernel. The GLM-5.3-Flash kpool indexer derives
``page_kv`` from the cache block size and ``index_kpool``
(``page_kv = block_size // index_kpool``), so the block sizes the indexer backend
declares as supported must keep ``page_kv`` on a 64-token boundary. Upstream only
exempts the SM120 family (``get_paged_mqa_page_sizes`` returns ``(64,)`` there and
``(32, 64)`` elsewhere), so an 810E launch can select a 32-token page and abort
during CUDA-graph warm-up.

PPU 1.7 (V900) with DeepGEMM 2.6 is stricter still: the paged-MQA entry
asserts ``page_kv == 64`` exactly, so the indexer advertises the single block
size ``index_kpool * 64`` there.
"""

from __future__ import annotations

from vllm.config import get_current_vllm_config
from vllm.platforms import current_platform
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.mla.indexer import Glm5NextIndexerBackend


def _resolve_index_kpool(kv_cache_spec) -> int:
    """Read ``index_kpool`` the same way upstream does, never hard-coding it.

    ``get_kv_cache_spec`` runs with ``tokens_per_state`` already set; the
    platform block-size selection runs before a spec exists, under the current
    config. Mirror both paths so the page-size contract tracks the real geometry.
    """
    if kv_cache_spec is not None:
        return int(kv_cache_spec.tokens_per_state)
    return get_current_vllm_config().model_config.hf_text_config.index_kpool


class PPUGlm5NextIndexerBackend(Glm5NextIndexerBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        if current_platform.is_device_capability((9, 0)):
            return [_resolve_index_kpool(kv_cache_spec) * 64]
        # Match 810E exactly. M890 (8, 9) still supports 32-token pages.
        if current_platform.is_device_capability((8, 0)):
            return [MultipleOf(_resolve_index_kpool(kv_cache_spec) * 64)]
        return Glm5NextIndexerBackend.get_supported_kernel_block_sizes(
            kv_cache_spec=kv_cache_spec
        )
