# SPDX-License-Identifier: Apache-2.0
"""Stage unchanged expert indices, scores and padding alongside mHC's MXFP4 rows."""

from vllm.triton_utils import tl, triton


@triton.jit
def stage_routes(
    ids,
    weights,
    buf_ids,
    buf_weights,
    num,
    capacity,
    experts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(ids + i, mask=i < num, other=-1)
    weight = tl.load(weights + i, mask=i < num, other=0.0)
    valid = (idx >= 0) & (idx < experts)
    tl.store(buf_ids + i, tl.where(valid, idx, -1), mask=i < capacity)
    tl.store(buf_weights + i, tl.where(valid, weight, 0.0), mask=i < capacity)
