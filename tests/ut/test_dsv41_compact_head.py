# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from vllm_sail.models.deepseek_v41.compact_head import _bind, _extent


@pytest.mark.parametrize(
    "total,live,want",
    [
        (32, 2, None),
        (512, 0, None),
        (257, 3, 256),
        (512, 256, 257),
        (512, 511, None),
        (512, 512, None),
        (512, 513, None),
    ],
)
def test_eager_compaction_boundary(total, live, want):
    assert _extent(total, live) == want


@pytest.mark.requires_runtime
@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize("live", [3, 257])
def test_final_rows_and_aux_are_restored(graph, live):
    torch = pytest.importorskip("torch")
    rows = torch.arange(live - 1, -1, -1) * 2
    x = torch.arange(600 * 2 * 4, dtype=torch.bfloat16).reshape(600, 2, 4)
    m = torch.ones((600, 2))
    sizes = []
    calls = []

    def layers(a, b):
        calls.append(len(a))
        return a, b, a[:, 0]

    def launch(selected, inputs):
        return layers(*(v.index_select(0, selected) for v in inputs))

    batch = NS(
        rows=rows,
        num_padded=live + 4,
        forward_context=None,
        run_graph=launch if graph else None,
    )
    replay = NS(_run=lambda *args: layers(*args), replay_batch=batch, run_layers=layers)

    def forward(a, b):
        states, mix, aux = replay._run(a, b)
        sizes.append(len(states))
        return (states.float() * mix[..., None]).sum(1), [aux]

    norm = NS(weight=torch.ones(4), _forward_hooks={}, _forward_pre_hooks={})
    core = NS(
        forward=forward, norm=norm, use_sequence_parallel=False, _mtp_hidden_buffer=None
    )
    contexts = NS(
        in_piecewise_cudagraph=lambda: False, override_forward_context=nullcontext
    )
    _bind(core, replay, torch, contexts)
    with torch.no_grad():
        y, aux = core.forward(x, m)
        assert calls == [live if graph else live + 4]
        assert sizes == [_extent(len(x), live)]
        expected = torch.zeros((600, 4))
        expected[rows] = x[rows].float().sum(1)
        assert torch.equal(y, expected)
        assert torch.equal(aux[0][rows], x[rows, 0])
        assert not aux[0][1::2].count_nonzero()
        contexts.in_piecewise_cudagraph = lambda: True
        assert torch.equal(core.forward(x, m)[0], x.float().sum(1))
        contexts.in_piecewise_cudagraph = lambda: False
        replay.replay_batch = None
        assert torch.equal(core.forward(x, m)[0], x.float().sum(1))
        assert sizes[-2:] == [600, 600]
