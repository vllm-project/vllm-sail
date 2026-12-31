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
    LOCAL: tl.constexpr,
    WORDS: tl.constexpr,
):
    word = tl.arange(0, WORDS)
    for i in tl.range(tl.program_id(0) * BLOCK, nrow, GRID * BLOCK):
        row = i + tl.arange(0, BLOCK)
        ok = row < nrow
        token = (row // LOCAL).to(tl.int64)
        head = FIRST + row % LOCAL
        index = tl.load(IDS + token * stride_t + head * stride_h, mask=ok, other=-1).to(
            tl.int64
        )
        use = ok & (index >= start) & (index < end)
        local = tl.where(use, index - start, 0).to(tl.int64)
        # Preserve all value bits, including subnormals and the sign of zero.
        scale = tl.load(S + local, mask=use, other=0)
        value = tl.load(
            W + local[:, None] * WORDS + word[None, :], mask=use[:, None], other=0
        )
        peer = row // slot_rows
        offset = row % slot_rows
        base = peer * slot_rows * (WORDS + 1)
        tl.store(Y + base + slot_rows * WORDS + offset, scale, mask=ok)
        tl.store(
            Y + (base + offset * WORDS)[:, None] + word[None, :],
            value,
            mask=ok[:, None],
        )


@triton.jit
def _restore(
    V,
    S,
    Y,
    nrow,
    slot_rows,
    BLOCK: tl.constexpr,
    LOCAL: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
):
    WORDS: tl.constexpr = DIM // 4
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < nrow
    col = tl.arange(0, DIM)
    # Each incoming slab belongs to one of the disjoint head shards.
    peer = (row % HEADS) // LOCAL
    offset = (row // HEADS) * LOCAL + row % LOCAL
    base = peer * slot_rows * (WORDS + 1)
    scale = tl.load(S + base + slot_rows * WORDS + offset, mask=valid, other=0.0)
    v = tl.load(
        V + (base * 4 + offset * DIM)[:, None] + col[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    value = v.to(tl.float32) * scale[:, None]
    tl.store(
        Y + row[:, None] * DIM + col[None, :],
        value.to(tl.bfloat16),
        mask=valid[:, None],
    )


def payload(out):
    """Reuse the leading bytes of the usual BF16 staging allocation."""
    # Byte offsets in the receive kernel are int32.
    n, local, dim = out.shape
    assert out.is_contiguous() and out.dtype == torch.bfloat16
    assert n > 0 and local > 0 and dim >= 4 and dim % 4 == 0
    assert n * local * (dim + 4) < 2**31
    return out.view(torch.int32).view(-1)[: n * local * (dim // 4 + 1)]


def pack(table, ids, out, background=False):
    """Stage local heads per destination in the Engram group."""
    assert table.cpu_offload and not table.dp_shared_memory and not table.peer_rows
    local, dim = table.part_n_hash_cols, table.dim
    assert table.n_hash_cols == table.dp_size * local
    assert out.shape[1:] == (local, dim) and len(out) % table.dp_size == 0
    assert dim >= 16 and dim & (dim - 1) == 0
    assert ids.device == out.device and table._num_sms > 0
    assert ids.shape == (len(out), table.n_hash_cols) and ids.dtype in (
        torch.int32,
        torch.int64,
    )
    w, s = table._storage()
    assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    assert (
        s.is_contiguous()
        and w.is_contiguous()
        and w.shape == (table.part_num_embeddings, dim)
    )
    assert s.shape == (table.part_num_embeddings, 1)
    rows = len(ids) * local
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
        rows // table.dp_size,
        *ids.stride(),
        FIRST=table.head_start,
        LOCAL=local,
        WORDS=dim // 4,
        BLOCK=block,
        GRID=grid,
        num_warps=8 if block == 128 else 4,
    )


def exchange(staged, n, group):
    """Exchange FP8 payloads and unmodified FP32 scales, then restore BF16."""
    world = group.world_size
    assert world > 1 and len(staged) % world == 0 and 0 <= group.rank_in_group < world
    local, dim = staged.shape[1:]
    heads = local * world
    src = payload(staged)
    slot = len(staged) // world
    assert 0 <= n <= slot
    recv = torch.empty_like(src)
    torch.distributed.all_to_all_single(recv, src, group=group.device_group)
    out = staged.new_empty((n, heads, dim))
    if n == 0:
        return out
    _restore[(triton.cdiv(n * heads, 8),)](
        recv.view(torch.float8_e4m3fn),
        recv.view(torch.float32),
        out,
        n * heads,
        slot * local,
        BLOCK=8,
        LOCAL=local,
        HEADS=heads,
        DIM=dim,
        num_warps=4,
    )
    return out
