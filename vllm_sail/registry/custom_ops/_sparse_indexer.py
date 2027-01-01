# SPDX-License-Identifier: Apache-2.0
"""Reuse the indexer kernels with both enabled and disabled custom ops."""

from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer

from vllm_sail.patch.enhancement.attention import sparse_attn_indexer as dense
from vllm_sail.patch.enhancement.attention import sparse_attn_indexer_kpool as kpool


@SparseAttnIndexer.register_oot
class PPUSparseAttnIndexer(SparseAttnIndexer):
    __init__ = dense.sparse_attn_indexer_init
    forward_cuda = dense.sparse_attn_indexer_forward_ppu
    forward_native = dense.sparse_attn_indexer_forward_native


# Older transformers builds cannot import the GLM model family.
if not kpool._unavailable:
    from vllm.models.glm5next.nvidia.sparse_indexer import SparseAttnIndexerKpool

    @SparseAttnIndexerKpool.register_oot
    class PPUSparseAttnIndexerKpool(SparseAttnIndexerKpool):
        forward_cuda = kpool.forward_ppu
        forward_native = kpool.forward_native
