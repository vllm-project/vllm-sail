# SPDX-License-Identifier: Apache-2.0
"""MLA prefill with the SAIL FlashAttention implementation."""

from vllm.v1.attention.backends.mla.prefill.flash_attn import FlashAttnPrefillBackend


class PPUFlashAttnPrefillBackend(FlashAttnPrefillBackend):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # SAIL FA3 supports unequal QK/V head dimensions natively.
        if self.vllm_flash_attn_version == 3:
            self.requires_v_padding = False
