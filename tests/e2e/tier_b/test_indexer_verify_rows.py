# SPDX-License-Identifier: Apache-2.0
import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("rows", [64, 128])
def test_flat_verify_replay_with_changed_owners(rows):
    import torch

    from vllm_sail.attention.ops.mla_sparse import (
        _can_prepare_flat_indexer_rows,
        _paged_decode_rows,
    )

    row = torch.arange(rows, dtype=torch.int32, device="cuda")
    seq = (row * 13).reshape(-1, 1)
    lengths = torch.ones_like(row)
    owners = row // 4
    table = row.reshape(-1, 1).expand(-1, 7).contiguous()
    assert _can_prepare_flat_indexer_rows(seq, table, lengths, owners)

    def launch():
        return _paged_decode_rows(seq, table, lengths, 1, owners)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ctx, pages, ids = launch()
    assert table.data_ptr() != pages.data_ptr()
    for step in range(3):
        lengths.copy_((row + step) % 3)
        owners.copy_((row // 4 + step) % 9)
        table.add_(1)
        seq.add_(1)
        seq[0].zero_()
        graph.replay()
        assert torch.equal(ctx[:, 0], torch.where(lengths > 0, seq[:, 0], 0))
        assert torch.equal(ids, torch.where(lengths > 0, owners, -1 - row))
        assert torch.equal(pages, table)
