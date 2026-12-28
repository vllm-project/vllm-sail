# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the opt-in 1017 profiles."""

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "profile,decode,w12",
    [
        ("prefill", 0, 0),
        ("d8", 1, 1),
        ("d13", 1, 1),
        ("d16", 1, 1),
        ("d32", 1, 1),
        ("d64", 1, 1),
        ("d128", 1, 1),
        ("d256", 1, 1),
        ("decode", 1, 1),
    ],
)
def test_profile(profile, decode, w12):
    p = ROOT / "scripts/dsv41_dp32_profile.sh"
    raw = subprocess.check_output(
        ["bash", "-c", 'source "$1" "$2"; env', "test", str(p), profile], text=True
    )
    e = dict(v.split("=", 1) for v in raw.splitlines() if "=" in v)
    for flag in (
        "HS64",
        "WV_O",
        "VERIFY_POS",
        "GROUP_QKV",
        "GREEDY_MARKOV",
        "MASK_I32",
        "Q_NORM_FP8",
        "MHC_FP8",
    ):
        assert int(e["VLLM_SAIL_DSV41_" + flag]) == decode
    for flag in ("PREFILL_PAIR", "PREFILL_BLOCK", "COMPACT_HEAD"):
        assert int(e["VLLM_SAIL_DSV41_" + flag]) == 1 - decode
    assert int(e["DG_MEGAMOE_FP4_DECODE"]) == w12
    assert 2 * 16 <= int(e["DG_MEGAMOE_FP4_DECODE_MAX_AVG_M"]) < 2 * 32


def _helpers(file, names, scope):
    tree = ast.parse((ROOT / "vllm_sail/models/deepseek_v41" / file).read_text())
    tree.body = [
        s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name in names
    ]
    exec(compile(tree, file, "exec"), scope)
    return scope


@pytest.mark.parametrize(
    "local_experts, rows, remapped, fused",
    [
        (6, 64, False, True),
        (6, 128, False, True),
        (12, 64, False, True),
        (12, 128, False, True),
        (3, 64, False, True),
        (24, 128, False, True),
        (6, 32, False, True),
        (6, 256, False, True),
        (6, 64, True, False),
        (0, 64, False, False),
        (11, 128, False, False),
        (6, 512, False, True),
        (12, 1024, False, True),
        (12, 96, False, True),
    ],
)
def test_mask_route_dispatch(local_experts, rows, remapped, fused):
    torch = Mock()
    convert = Mock()
    route = _helpers(
        "masked_route.py", ["mask_route"], dict(torch=torch, convert=convert)
    )["mask_route"]
    experts = SimpleNamespace(
        mma_type="fp4xfp4",
        hidden_size=5120,
        num_experts=384,
        num_logical_experts=384,
        num_local_experts=local_experts,
        top_k=6,
        eplb_state=SimpleNamespace(
            logical_to_physical_map=object() if remapped else None
        ),
        _workspace_tokens=1024,
    )

    def tensor(width, dtype):
        return SimpleNamespace(
            shape=(rows, width),
            numel=lambda: rows * width,
            dtype=dtype,
            device=0,
            is_cuda=True,
            is_contiguous=lambda: True,
        )

    x = tensor(5120, torch.bfloat16)
    ids = tensor(6, torch.int64)
    weights = tensor(6, torch.float32)
    padding = MagicMock(ndim=1, shape=(rows + 4,), dtype=torch.bool, device=0)
    padding.is_contiguous.return_value = True
    result = route(experts, x, weights, ids, padding)
    if fused:
        convert.assert_called_once_with(torch, ids, padding)
        torch.where.assert_not_called()
        assert result is convert.return_value
    else:
        convert.assert_not_called()
        padding.__getitem__.assert_called_once_with((slice(None, rows), None))
        torch.where.assert_called_once_with(padding.__getitem__.return_value, -1, ids)
        assert result is torch.where.return_value


def test_forward_cast_isolation(monkeypatch):
    ctx = SimpleNamespace(additional_kwargs={})
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(get_forward_context=lambda: ctx),
    )
    device = SimpleNamespace(cuda_stream=5)
    cuda = SimpleNamespace(
        is_current_stream_capturing=lambda: True, current_stream=lambda _: device
    )
    fn = _helpers(
        "verify_inputs.py",
        ["cast_rows"],
        dict(torch=SimpleNamespace(cuda=cuda), verification_batch=lambda *a: True),
    )["cast_rows"]
    x = SimpleNamespace(
        device=0,
        shape=(64,),
        numel=lambda: 64,
        data_ptr=lambda: 10,
        storage_offset=lambda: 0,
        stride=lambda: (1,),
        dtype="long",
        int=object,
    )

    def cast(i, role="attention"):
        return fn(SimpleNamespace(layer_id=i, _sail_target_layers=40), x, role)

    first = cast(0)
    for i in range(1, 40):
        assert cast(i) is first
    assert ctx.additional_kwargs == {}
    again = cast(0)
    assert again is not first
    assert cast(0, "slots") is not again
    assert cast(2) is not again
    device.cuda_stream = 7
    assert cast(1, "slots") is not again
    cuda.is_current_stream_capturing = lambda: False
    assert cast(0) is not cast(0)


def test_compact_replay_refuses_unknown_body():
    fns = _helpers("compact_head.py", ["_head", "_replay"], dict(ast=ast))
    for name in ("_head", "_replay"):
        assert not fns[name](ast.parse("def fn(): return None").body[0])


@pytest.mark.parametrize(
    "rows,pitch,expected",
    [
        (32, 50688, True),
        (32, 16896, True),
        (64, 33792, True),
        (64, 16896, False),
        (32, 16900, False),
    ],
)
def test_qkv_layout(rows, pitch, expected):
    compatible = _helpers("verify_inputs.py", ["compatible_cache"], {})[
        "compatible_cache"
    ]
    cache = SimpleNamespace(
        ndim=3,
        shape=(8, rows, 528),
        stride=lambda i=None: (pitch, 528, 1) if i is None else (pitch, 528, 1)[i],
        element_size=lambda: 1,
        data_ptr=lambda: 16,
        storage_offset=lambda: 0,
        untyped_storage=lambda: SimpleNamespace(nbytes=lambda: 8 * pitch),
    )
    assert compatible(cache, rows) is expected
    assert not compatible(cache, rows + 1)


@pytest.mark.parametrize("steps", [1, 2, 3, 5, 8])
def test_greedy_chain_uses_the_actual_draft_axis(steps):
    import numpy as np

    from tests.support.source import function

    w = np.arange(13 * 7).reshape(13, 7)
    model = SimpleNamespace(
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w))
        ),
        markov_embed=lambda prev: w[prev],
        markov_bias=lambda embedding: np.zeros((len(embedding), len(w))),
    )

    def column(x, b, y):
        y[:] = (x + b).argmax(axis=1)
        return y

    def pair(x, b, y, weight):
        return y, weight[column(x, b, y)]

    fn = function(
        "vllm_sail/models/deepseek_v41/greedy_markov.py",
        "greedy_chain",
        {
            "torch": SimpleNamespace(stack=lambda xs, dim: np.stack(xs, axis=dim)),
            "_eligible": lambda *unused: True,
            "_column": column,
            "_next_pair": pair,
        },
    )
    logits = np.random.default_rng(17).normal(size=(7, steps, 13))
    prev = np.arange(9)
    idx = np.arange(8, 1, -1)
    dest = np.full((7, steps + 2), -1)
    embed = fn(model, None, logits, prev, dest[:, :steps], idx)
    expected = logits.argmax(axis=-1)
    np.testing.assert_array_equal(dest[:, :steps], expected)
    assert (dest[:, steps:] == -1).all()
    np.testing.assert_array_equal(
        embed, w[np.column_stack((prev[idx], expected[:, :-1]))]
    )
