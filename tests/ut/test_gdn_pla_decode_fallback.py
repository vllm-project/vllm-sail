# SPDX-License-Identifier: Apache-2.0
"""Cover the PPU GDN decode PLA-kernel instantiation-miss Triton fallback.

``fused_sigmoid_gating_delta_rule_update`` routes FP32 decode to the external
PLA CUDA kernel. When that kernel reports ``No kernel instantiation`` for a tile
shape it was not compiled for, the function must fall back to its in-function
Triton path; any other ``RuntimeError`` must propagate unchanged. These tests
drive all three outcomes on CPU by extracting the copied body with
``tests.support.source.function`` and faking the PLA kernel, so no PPU, torch,
vLLM or Triton is required.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

NAME = "fused_sigmoid_gating_delta_rule_update"
PATCH = "vllm_sail/patch/enhancement/attention/gdn.py"


class Tensor:
    """Minimal tensor double exposing only what the extracted body touches."""

    def __init__(self, shape, dtype="fp32", ndim=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.ndim = len(self.shape) if ndim is None else ndim

    def contiguous(self):
        return self

    def new_empty(self, *shape):
        return Tensor(shape, self.dtype)

    def stride(self, dimension=0):
        return 1

    def squeeze(self, dimension):
        return self


def _run(modules, pla_k_last):
    """Extract the body with a faked PLA kernel and drive an FP32 decode call.

    The tensor shapes and dtypes satisfy every static gating condition (FP32
    state, int32 indices, ``K == V == 128``, non-spec decode), so control
    always reaches the ``cuda_k_last`` call. Returns ``(result, state,
    launches)`` where ``launches`` records every Triton kernel launch, so a
    test can assert whether the fallback path ran.
    """
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda **kwargs: launches.append((grid, kwargs))

    modules(
        "vllm_sail.attention.pla_decode",
        get_sail_cuda_pla_k_last=lambda: pla_k_last,
    )
    namespace = {
        "torch": NS(float32="fp32", int32="int32"),
        "triton": NS(
            next_power_of_2=lambda value: 1 << (value - 1).bit_length(),
            cdiv=lambda value, divisor: (value + divisor - 1) // divisor,
        ),
        NAME + "_kernel": Kernel(),
    }
    a_log, dt_bias = Tensor((4,)), Tensor((4,))
    a, b = Tensor((1, 4)), Tensor((1, 4))
    q, k = Tensor((1, 1, 2, 128)), Tensor((1, 1, 2, 128))
    v = Tensor((1, 1, 4, 128))
    initial_state = Tensor((1, 4, 128, 128), "fp32")
    ssm_state_indices = Tensor((1,), "int32", ndim=1)
    result = function(PATCH, NAME, namespace)(
        a_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        initial_state=initial_state,
        ssm_state_indices=ssm_state_indices,
    )
    return result, initial_state, launches


def test_instantiation_miss_falls_back_to_triton(modules):
    """A missing tile instantiation routes the call to the Triton kernel."""

    def pla_k_last(*args):
        raise RuntimeError("No kernel instantiation for BV=16 WN=4 SN=4 HV_PER_CTA=1")

    result, state, launches = _run(modules, pla_k_last)
    out, final_state = result
    assert isinstance(out, Tensor)  # Triton path allocated the output buffer
    assert final_state is state  # inplace_final_state keeps initial_state
    assert len(launches) == 1  # the fallback launched the Triton kernel


def test_other_runtime_error_propagates(modules):
    """Any RuntimeError that is not an instantiation miss is re-raised."""

    def pla_k_last(*args):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with pytest.raises(RuntimeError, match="illegal memory access"):
        _run(modules, pla_k_last)


def test_pla_success_returns_without_triton(modules):
    """A satisfied PLA call returns its result without the Triton fallback."""
    sentinel = object()

    result, state, launches = _run(modules, lambda *args: sentinel)
    out, final_state = result
    assert out is sentinel  # PLA fast-path result is returned unchanged
    assert final_state is state
    assert launches == []  # the Triton fallback did not run
