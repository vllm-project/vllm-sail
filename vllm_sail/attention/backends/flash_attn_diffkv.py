# SPDX-License-Identifier: Apache-2.0
"""Preserve PPU combination checks for FlashAttention with unequal K/V sizes."""

from vllm.v1.attention.backends.flash_attn_diffkv import FlashAttentionDiffKVBackend

from vllm_sail.attention.backends.flash_attn import PPUFlashAttentionBackend


class PPUFlashAttentionDiffKVBackend(
    FlashAttentionDiffKVBackend, PPUFlashAttentionBackend
):
    @classmethod
    def set_head_size_v(cls, head_size_v: int) -> None:
        # The upstream implementation reads this value on the original class.
        FlashAttentionDiffKVBackend.set_head_size_v(head_size_v)
