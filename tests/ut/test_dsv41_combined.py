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
    [("prefill", 0, 0), ("d16", 1, 1), ("d32", 1, 0), ("decode", 1, 1)],
)
def test_profile(profile, decode, w12):
    p = ROOT / "scripts/dsv41_dp32_profile.sh"
    raw = subprocess.check_output(
        ["bash", "-c", 'source "$1" "$2"; env', "test", str(p), profile], text=True
    )
    e = dict(v.split("=", 1) for v in raw.splitlines() if "=" in v)
    for flag in (
        "SGL_HS64",
        "SGL_WV_O",
        "VERIFY_POS",
        "GROUP_QKV",
        "GREEDY_MARKOV",
        "MASK_I32",
        "Q_NORM_FP8",
        "SGL_MHC_FP8",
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
        (3, 64, False, False),
        (24, 128, False, False),
        (6, 32, False, False),
        (6, 256, False, False),
        (6, 64, True, False),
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
        return fn(SimpleNamespace(layer_id=i), x, role)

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
