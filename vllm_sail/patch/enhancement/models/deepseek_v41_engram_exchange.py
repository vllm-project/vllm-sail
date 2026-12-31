# SPDX-License-Identifier: Apache-2.0
"""Keep both ends of sharded Engram prefetch on the same wire format."""

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import get_engram_dp_group
from vllm.models.deepseek_v41.common.engram import engram_gathered_num_tokens
from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.models.deepseek_v41.flash_dispatch import packed_slot
from vllm_sail.patch.utils import PATCH_MARKER, patch

_MODULE = "vllm.models.deepseek_v41.common.engram"
_REASON = "Send channelwise FP8 rows and their exact scales before BF16 expansion."
_REMOVE = "Upstream supports FP8 row exchange for offloaded sharded Engram tables."


# PPU MODIFICATION: begin
def _packed_group(layer, slot):
    table = layer.embed_tokens
    if not (
        envs.VLLM_SAIL_ENGRAM_ROW_A2A
        and current_platform.is_ppu()
        and current_platform.is_device_capability(89)
        and table.dp_size > 1
        and getattr(layer, "_batch", None) is None
        and layer._prefetch_stream is not None
        and layer._prefetch_done is not None
        and getattr(table, "weight_dtype", None) == torch.float8_e4m3fn
        and layer.staged_rows.dtype == torch.bfloat16
        and layer.staged_rows.is_contiguous()
        and layer.staged_rows.shape[1:] == (table.part_n_hash_cols, table.dim)
    ):
        return None
    group = get_engram_dp_group()
    return group if packed_slot(table, group, slot) else None


@eager_break_during_capture
def _prefetch(layer, ids, rows):
    from vllm_sail.models.deepseek_v41.ops.engram_exchange import pack

    current = torch.cuda.current_stream()
    from vllm.models.deepseek_v41.common.engram import _engram_lookup_thresholds

    # Share the platform policy with the original lookup, using the same
    # globally padded slot on every participating rank.
    _, inline_min = _engram_lookup_thresholds(ids.device)
    slot = ids.shape[0] // layer.embed_tokens.dp_size
    background = inline_min is None or slot < inline_min
    stream = layer._prefetch_stream if background else current
    if stream != current:
        stream.wait_stream(current)
        ids.record_stream(stream)
    with torch.cuda.stream(stream):
        pack(layer.embed_tokens, ids, rows, background)
    layer._prefetch_done.record(stream)


@patch(_MODULE, "Engram.prepare_embeddings", reason=_REASON, remove_when=_REMOVE)
def prepare_embeddings(self, hash_ids):
    slot, remainder = divmod(hash_ids.shape[0], self.embed_tokens.dp_size)
    if _packed_group(self, slot) is not None:
        if (
            remainder
            or slot != engram_gathered_num_tokens()
            or hash_ids.shape[0] > self.staged_rows.shape[0]
        ):
            raise ValueError("Engram hash staging does not match the DP slot")
        return _prefetch(self, hash_ids, self.staged_rows[: hash_ids.shape[0]])
    original = getattr(prepare_embeddings, PATCH_MARKER)[
        f"{_MODULE}.Engram.prepare_embeddings"
    ]
    return original(self, hash_ids)


@patch(_MODULE, "Engram._ready_rows", reason=_REASON, remove_when=_REMOVE)
def _ready_rows(self, num_tokens):
    if self.embed_tokens.dp_size > 1 and envs.VLLM_SAIL_ENGRAM_ROW_A2A:
        slot = engram_gathered_num_tokens()
        group = _packed_group(self, slot)
        if group is not None:
            from vllm_sail.models.deepseek_v41.ops.engram_exchange import exchange

            self._finish_prefetch(self._prefetch_done)
            return exchange(
                self.staged_rows[: slot * group.world_size], num_tokens, group
            )
    original = getattr(_ready_rows, PATCH_MARKER)[f"{_MODULE}.Engram._ready_rows"]
    return original(self, num_tokens)


# PPU MODIFICATION: end
