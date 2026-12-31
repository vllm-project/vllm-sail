# SPDX-License-Identifier: Apache-2.0
import sys
import weakref
from types import SimpleNamespace as NS

import pytest

from vllm_sail.models.deepseek_v41.mhc_outputs import take


class Activation:
    pass


@pytest.mark.parametrize("change", ["none", "owner", "stream", "expired"])
def test_handoff_is_single_use(change):
    y, owner, other = Activation(), Activation(), Activation()
    y._sail_qkv = (weakref.ref(owner), 1, "quantized")
    consumer = owner if change not in ("owner", "expired") else other
    if change == "expired":
        del owner
    result = take(y, "_sail_qkv", consumer, 2 if change == "stream" else 1)
    assert result == ("quantized" if change == "none" else None)
    assert take(y, "_sail_qkv", consumer, 1) is None
    assert not hasattr(y, "_sail_qkv")


@pytest.mark.parametrize("capacity", [20480, 40960, 81920])
@pytest.mark.parametrize(
    "case",
    ["match", "rank", "scale", "capacity", "strides", "chunked", "eplb", "capture"],
)
def test_mxfp4_buffer_contract(monkeypatch, capacity, case):
    from vllm_sail.models.deepseek_v41.mhc_outputs import _stage_mxfp4

    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(uint8="u8", uint16="u16", cuda=NS(current_stream=lambda: 3)),
    )
    rows = 128

    class Buffer:
        device = 0

        def __init__(self, dtype, shape):
            self.dtype = dtype
            self.shape = shape
            self.ndim = len(shape)

        def is_contiguous(self):
            return case != "strides"

        def __getitem__(self, key):
            if self.ndim == 2:
                assert key == slice(rows)
                return "activation slice"
            assert key == (0, 0, slice(rows))
            return NS(view=lambda dtype: Buffer(dtype, (rows, 160)))

    buf = NS(
        x=Buffer("u8", (capacity, 2560)),
        x_sf=Buffer(
            "u8" if case == "scale" else "u16",
            (2, 1 if case == "rank" else 8, capacity - (case == "capacity"), 80),
        ),
    )
    expert = NS(
        capture_fn=object() if case == "capture" else None,
        eplb_state=NS(logical_to_physical_map=object() if case == "eplb" else None),
        num_local_experts=49,
        num_experts=392,
        max_num_tokens=capacity,
        _workspace_tokens=capacity // 2 if case == "chunked" else capacity,
        get_symm_buffer=lambda: buf,
    )
    y, kwargs = NS(shape=(rows, 5120), device=0), {}
    _stage_mxfp4(lambda: expert, y, kwargs)
    if case == "match":
        assert kwargs["y_fp4"] == "activation slice"
        assert kwargs["y_fp4_sf"].shape == (rows, 160)
        assert take(y, "_sail_mxfp4", expert, 3) is buf
    else:
        assert not kwargs and not hasattr(y, "_sail_mxfp4")


@pytest.mark.parametrize(
    "case", ["ready", "stream", "capture", "eplb", "chunked", "capacity", "int8"]
)
def test_dispatch_preserves_main_fallback(monkeypatch, case):
    from tests.support.source import ROOT, function

    path = (
        ROOT / "vllm_sail/model_executor/layers/fused_moe/experts/deep_gemm_mega_moe.py"
    )
    torch = NS(
        int32="i32",
        int64="i64",
        float32="fp32",
        cuda=NS(current_stream=lambda: 3),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    calls = []

    class Routes:
        device = 0

        def __init__(self, dtype, rows=128):
            self.dtype = dtype
            self.shape = (rows, 6)

        def to(self, dtype):
            calls.append(dtype)
            return self

        def contiguous(self):
            return self

        def is_contiguous(self):
            return True

        def numel(self):
            return self.shape[0] * self.shape[1]

    class Stage:
        def __getitem__(self, grid):
            def run(*args):
                assert args == (
                    ids,
                    weights,
                    buf.topk_idx,
                    buf.topk_weights,
                    768,
                    768,
                    392,
                    256,
                )
                calls.append("stage")

            return run

    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.models.deepseek_v41.ops.mxfp4_routes",
        NS(stage_routes=Stage()),
    )
    execute = function(
        path,
        "PPUDeepGemmMegaMoEExperts._run_experts",
        dict(
            torch=torch,
            MEGA_MOE_FP8_CHANNELWISE="fp8",
            MEGA_MOE_INT8_CHANNELWISE="int8",
        ),
    )
    rows = 127 if case == "capacity" else 128
    ids, weights = Routes("i64"), Routes("fp32")
    buf = NS(
        num_experts=392,
        x=NS(shape=(rows, 2560)),
        x_sf=object(),
        topk_idx=Routes("i64", rows),
        topk_weights=Routes("fp32", rows),
    )
    expert = NS(
        num_experts=392,
        top_k=6,
        mma_type="int8xint8" if case == "int8" else "fp4xfp4",
        weight_format="int8" if case == "int8" else "mxfp4",
        mma_format=NS(kernel="kernel"),
        capture_fn=object() if case == "capture" else None,
        eplb_state=NS(logical_to_physical_map=object() if case == "eplb" else None),
        _workspace_tokens=64 if case == "chunked" else 128,
        max_num_tokens=128,
        _kernel_kwargs={},
    )
    x = NS(
        shape=(128, 5120),
        device=0,
        _sail_mxfp4=(lambda: expert, 4 if case == "stream" else 3, buf),
    )
    api = NS(
        mega_moe_pre_dispatch=lambda *a, **kw: calls.append("dispatch"),
        kernel=lambda *a, **kw: calls.append("kernel"),
    )
    execute(expert, api, buf, x, ids, weights, object(), object(), object())
    if case == "ready":
        assert calls == ["stage", "kernel"]
        assert not hasattr(x, "_sail_mxfp4")
    else:
        assert calls == ["i32", "fp32", "dispatch", "kernel"]
