# SPDX-License-Identifier: Apache-2.0
"""Exercise the two greedy DSpark reduction kernels on Zhenwu M890."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("vocab", [4095, 4096, 8193])
def test_greedy_markov_graph_preserves_ties_and_strides(vocab):
    import torch

    from vllm_sail.models.deepseek_v41.greedy_markov import _column, _next_pair

    rows, dim = 5, 37
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.zeros(rows, 3, vocab, **kwargs)[:, 1]
    bias = torch.zeros_like(x)
    weights = torch.randn(vocab, dim, **kwargs)
    out = torch.full((rows, 4), -1, dtype=torch.int64, device="cuda")

    def launch():
        _, embedded = _next_pair(x, bias, out[:, 1], weights)
        _column(x, bias, out[:, 2])
        return embedded

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = launch()

    for anchor in (3, 11):
        x.normal_()
        bias.normal_()
        # Equal BF16 sums across tiles must select the lower token ID.
        x[0].zero_()
        bias[0].zero_()
        x[0, anchor] = x[0, -1] = 16
        bias[0, -1] = 2**-8
        x[1, -1] = 64
        graph.replay()
        expected = (x.cpu() + bias.cpu()).float().argmax(dim=1)
        assert expected[0].item() == anchor
        assert expected[1].item() == vocab - 1
        assert torch.equal(out[:, 1].cpu(), expected)
        assert torch.equal(out[:, 2].cpu(), expected)
        assert torch.equal(result.cpu(), weights.cpu()[expected])
        assert (out[:, ::3] == -1).all()
