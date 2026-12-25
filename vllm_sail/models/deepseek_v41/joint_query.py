# SPDX-License-Identifier: Apache-2.0
"""Share a single query quantization between attention and its indexer."""

from typing import NamedTuple

import torch
from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

from .flash_projection import channelwise


class ProjectedQueries(NamedTuple):
    main: torch.Tensor
    index: torch.Tensor


class FlashIndexer(DeepseekV4Indexer):
    def _wq_b_proj(self, qr, qr_scale=None):
        if isinstance(qr, ProjectedQueries):
            return qr.index
        return super()._wq_b_proj(qr, qr_scale)


def joint_weights(layer):
    """Rebuild on each load. Never retain a forward activation on the model."""
    if (
        not isinstance(layer.indexer, FlashIndexer)
        or layer.use_pcp
        or layer.n_local_heads != 64
        or layer.padded_heads != 64
        or layer.head_dim != 512
    ):
        return None
    a = channelwise(layer.wq_b, (32768, 1280))
    b = channelwise(layer.indexer.wq_b, (4096, 1280))
    if not a or not b or a[1].device != b[1].device:
        return None
    with torch.no_grad():
        weights = torch.cat([x[1].view(torch.uint8) for x in (a, b)]).view(a[1].dtype)
        return a[0], weights, torch.cat([a[2], b[2]])


def project_queries(params, qr):
    kernel, weight, scale = params
    x, xs = kernel.quant_fp8(qr, None, None)
    result = kernel.apply_scaled_mm(
        A=x,
        B=weight,
        As=xs,
        Bs=scale,
        out_dtype=qr.dtype,
        bias=None,
        output_shape=[qr.shape[0], 36864],
    )
    return ProjectedQueries(*result.split((32768, 4096), dim=1))
