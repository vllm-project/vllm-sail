# SPDX-License-Identifier: Apache-2.0
"""Cover the PPU GDN decode PLA-kernel instantiation-miss Triton fallback.

``fused_sigmoid_gating_delta_rule_update`` routes FP32 decode to the external
PLA CUDA kernel. When that kernel reports ``No kernel instantiation`` for a tile
shape it was not compiled for, the function falls back to its in-function Triton
path -- but only when that fallback is safe. A 1D ``ssm_state_indices`` table
holds one slot per sequence while the Triton kernel looks up a slot per token,
so the fallback is taken only when each sequence spans at most one token
(``T == 1``); a 1D multi-token call re-raises the original PLA error, while a 2D
spec table carries a real per-token stride and still falls back. Any other
``RuntimeError`` propagates unchanged. These tests drive every outcome on CPU by
extracting the copied body with ``tests.support.source.function`` and faking the
PLA kernel, so no PPU, torch, vLLM or Triton is required.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

NAME = "fused_sigmoid_gating_delta_rule_update"
PATCH = "vllm_sail/patch/enhancement/attention/gdn.py"

MISS = "No kernel instantiation for BV=16 WN=4 SN=4 HV_PER_CTA=1"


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

    def stride(self, dimension=None):
        if dimension is None:
            return tuple(1 for _ in range(self.ndim))
        return 1

    def squeeze(self, dimension):
        return self


def _run(modules, pla_k_last, *, tokens=1, indices=None, num_accepted_tokens=None):
    """Extract the body with a faked PLA kernel and drive an FP32 decode call.

    The tensor shapes and dtypes satisfy every static gating condition (FP32
    state, int32 indices, ``K == V == 128``), so control always reaches the
    ``cuda_k_last`` call. ``tokens`` sets the per-sequence token count ``T``,
    ``indices`` overrides the default 1D ``ssm_state_indices`` table, and
    ``num_accepted_tokens`` selects the spec-decode (2D) path. Returns
    ``(result, state, launches)`` where ``launches`` records every Triton kernel
    launch, so a test can assert whether the fallback path ran.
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
    if indices is None:
        indices = Tensor((1,), "int32", ndim=1)
    a_log, dt_bias = Tensor((4,)), Tensor((4,))
    a, b = Tensor((1, 4)), Tensor((1, 4))
    q = Tensor((1, tokens, 2, 128))
    k = Tensor((1, tokens, 2, 128))
    v = Tensor((1, tokens, 4, 128))
    initial_state = Tensor((1, 4, 128, 128), "fp32")
    result = function(PATCH, NAME, namespace)(
        a_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        initial_state=initial_state,
        ssm_state_indices=indices,
        num_accepted_tokens=num_accepted_tokens,
    )
    return result, initial_state, launches


def test_instantiation_miss_falls_back_to_triton(modules):
    """A single-token 1D decode routes an instantiation miss to the Triton path."""

    def pla_k_last(*args):
        raise RuntimeError(MISS)

    result, state, launches = _run(modules, pla_k_last)
    out, final_state = result
    assert isinstance(out, Tensor)  # Triton path allocated the output buffer
    assert final_state is state  # inplace_final_state keeps initial_state
    assert len(launches) == 1  # the fallback launched the Triton kernel


def test_instantiation_miss_1d_multi_token_reraises(modules):
    """A 1D multi-token call cannot reuse the per-sequence table, so it re-raises."""

    def pla_k_last(*args):
        raise RuntimeError(MISS)

    with pytest.raises(RuntimeError, match="No kernel instantiation"):
        _run(modules, pla_k_last, tokens=2)


def test_instantiation_miss_2d_spec_falls_back_to_triton(modules):
    """A 2D spec table has a per-token stride, so a multi-token miss falls back."""

    def pla_k_last(*args):
        raise RuntimeError(MISS)

    result, state, launches = _run(
        modules,
        pla_k_last,
        tokens=2,
        indices=Tensor((1, 2), "int32", ndim=2),
        num_accepted_tokens=Tensor((1,), "int32", ndim=1),
    )
    out, final_state = result
    assert isinstance(out, Tensor)  # Triton path allocated the output buffer
    assert final_state is state
    assert len(launches) == 1  # spec decode still falls back safely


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
