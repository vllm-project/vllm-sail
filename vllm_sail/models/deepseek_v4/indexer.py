# SPDX-License-Identifier: Apache-2.0
"""PPU DeepSeek V4 sparse indexer."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v4.attention import DeepseekV4Indexer as UpstreamIndexer

_GRAPH_WARMUP = ContextVar("ppu_dsv4_graph_warmup", default=False)


@contextmanager
def graph_warmup() -> Iterator[None]:
    """Enable the omitted query work for one eager capture forward."""
    token = _GRAPH_WARMUP.set(True)
    try:
        yield
    finally:
        _GRAPH_WARMUP.reset(token)


class DeepseekV4Indexer(UpstreamIndexer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor,
        compressed_kv_score: torch.Tensor | None,
        indexer_weights: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: nn.Module,
        qr_scale: torch.Tensor | None = None,
        skip_compressor: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if _GRAPH_WARMUP.get() and not torch.cuda.is_current_stream_capturing():
            metadata = get_forward_context().attn_metadata
            if isinstance(metadata, dict):
                indexer_metadata = metadata[self.k_cache.prefix]
                if (
                    indexer_metadata.max_seq_len // self.compress_ratio
                    <= self.topk_tokens
                ):
                    # Initialize the query kernels skipped by the eager short path.
                    q = self._wq_b_proj(qr, qr_scale).view(
                        -1, self.n_head, self.head_dim
                    )
                    self._q_rope_quant(positions, q, rotary_emb, indexer_weights)

        return super().forward(
            hidden_states,
            qr,
            compressed_kv_score,
            indexer_weights,
            positions,
            rotary_emb,
            qr_scale,
            skip_compressor,
        )
