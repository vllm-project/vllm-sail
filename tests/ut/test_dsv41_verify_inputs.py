# SPDX-License-Identifier: Apache-2.0
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def _helpers(file, names, scope):
    tree = ast.parse((ROOT / "vllm_sail/models/deepseek_v41" / file).read_text())
    tree.body = [
        s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name in names
    ]
    exec(compile(tree, file, "exec"), scope)
    return scope


def _cast_fixture(monkeypatch):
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

    return ctx, device, cuda, cast


def test_forward_cast_isolation(monkeypatch):
    ctx, device, cuda, cast = _cast_fixture(monkeypatch)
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


def test_grouped_casts_keep_positions_and_slots_separate(monkeypatch):
    ctx, stream, _, cast = _cast_fixture(monkeypatch)
    # Verification inputs may already be cached under a native capture ID.
    key = "vllm_sail.dsv41.verify"
    verification = (0, ((0, stream.cuda_stream, 42), 64))
    ctx.additional_kwargs[key] = verification
    pos, slots = cast(0, "qkv"), cast(0, "slots")
    assert pos is not slots
    assert cast(1, "qkv") is pos
    assert cast(1, "slots") is slots
    assert ctx.additional_kwargs[key] is verification
    stream.cuda_stream += 1
    assert cast(2, "slots") is not slots
    assert cast(2, "qkv") is not pos
    stream.cuda_stream -= 1
    ctx.additional_kwargs = {}
    assert cast(2, "slots") is not slots
    assert cast(2, "qkv") is not pos
