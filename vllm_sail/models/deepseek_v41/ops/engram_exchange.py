# SPDX-License-Identifier: Apache-2.0
"""Exchange exact FP8 values and FP32 scales, converting after all-to-all."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack(
    W,
    S,
    IDS,
    Y,
    start,
    end,
    nrow,
    slot_rows,
    stride_t,
    stride_h,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    word = tl.arange(0, 64)
    for i in tl.range(tl.program_id(0) * BLOCK, nrow, GRID * BLOCK):
        row = i + tl.arange(0, BLOCK)
        ok = row < nrow
        token = (row // 3).to(tl.int64)
        head = FIRST + row % 3
        index = tl.load(IDS + token * stride_t + head * stride_h, mask=ok, other=-1).to(
            tl.int64
        )
        use = ok & (index >= start) & (index < end)
        local = tl.where(use, index - start, 0).to(tl.int64)
        # Preserve all value bits, including subnormals and the sign of zero.
        scale = tl.load(S + local, mask=use, other=0)
        value = tl.load(
            W + local[:, None] * 64 + word[None, :], mask=use[:, None], other=0
        )
        peer = row // slot_rows
        offset = row % slot_rows
        base = peer * slot_rows * 65
        tl.store(Y + base + slot_rows * 64 + offset, scale, mask=ok)
        tl.store(
            Y + (base + offset * 64)[:, None] + word[None, :], value, mask=ok[:, None]
        )


@triton.jit
def _restore(V, S, Y, nrow, slot_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < nrow
    col = tl.arange(0, 256)
    # Each incoming slab belongs to one of eight disjoint head shards.
    peer = (row % 24) // 3
    offset = (row // 24) * 3 + row % 3
    base = peer * slot_rows * 65
    scale = tl.load(S + base + slot_rows * 64 + offset, mask=valid, other=0.0)
    v = tl.load(
        V + (base * 4 + offset * 256)[:, None] + col[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    value = v.to(tl.float32) * scale[:, None]
    tl.store(
        Y + row[:, None] * 256 + col[None, :],
        value.to(tl.bfloat16),
        mask=valid[:, None],
    )


def payload(out):
    """Reuse the leading bytes of the usual BF16 staging allocation."""
    # Byte offsets in the receive kernel are int32.
    assert len(out) * 3 * 260 < 2**31
    assert (
        out.is_contiguous()
        and out.dtype == torch.bfloat16
        and out.shape[1:] == (3, 256)
    )
    assert len(out) % 8 == 0 and len(out) > 0
    return out.view(torch.int32).view(-1)[: len(out) * 3 * 65]


def pack(table, ids, out, background=False):
    """Stage three local heads per destination in an eight-way DP group."""
    assert table.cpu_offload and not table.dp_shared_memory and not table.peer_rows
    assert table.dp_size == 8 and table.dim == 256 and table.n_hash_cols == 24
    assert table.part_n_hash_cols == 3 and table.head_start in range(0, 24, 3)
    assert ids.device == out.device and table._num_sms > 0
    assert ids.shape == (len(out), 24) and ids.dtype in (torch.int32, torch.int64)
    w, s = table._storage()
    assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    assert (
        s.is_contiguous()
        and w.is_contiguous()
        and w.shape == (table.part_num_embeddings, 256)
    )
    assert s.shape == (table.part_num_embeddings, 1)
    rows = len(ids) * 3
    block = 128 if rows >= 128 * table._num_sms else 16
    grid = min(
        triton.cdiv(rows, block), max(1, table._num_sms // (2 if background else 1))
    )
    _pack[(grid,)](
        w.view(torch.int32),
        s.view(torch.int32),
        ids,
        payload(out),
        table.vocab_start_idx,
        table.vocab_end_idx,
        rows,
        rows // 8,
        *ids.stride(),
        FIRST=table.head_start,
        BLOCK=block,
        GRID=grid,
        num_warps=8 if block == 128 else 4,
    )


def exchange(staged, n, group):
    """Exchange FP8 payloads and unmodified FP32 scales, then restore BF16."""
    assert group.world_size == 8 and 0 <= group.rank_in_group < 8
    src = payload(staged)
    slot = len(staged) // 8
    assert 0 <= n <= slot
    recv = torch.empty_like(src)
    torch.distributed.all_to_all_single(recv, src, group=group.device_group)
    out = staged.new_empty((n, 24, 256))
    if n == 0:
        return out
    _restore[(triton.cdiv(n * 24, 8),)](
        recv.view(torch.float8_e4m3fn),
        recv.view(torch.float32),
        out,
        n * 24,
        slot * 3,
        BLOCK=8,
        num_warps=4,
    )
    return out
