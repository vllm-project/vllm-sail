# SPDX-License-Identifier: Apache-2.0
"""Device-free dispatch tests for GDN and KDA after a PLA instantiation miss."""

from __future__ import annotations

from itertools import pairwise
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


class Offsets(Tensor):
    def __init__(self, values):
        super().__init__((len(values),), "int32")
        self.values = values

    def __len__(self):
        return len(self.values)

    def diff(self):
        lengths = [end - start for start, end in pairwise(self.values)]
        return NS(amax=lambda: NS(item=lambda: max(lengths)))


def _miss(*args):
    raise RuntimeError(MISS)


def _run(
    modules,
    pla_k_last,
    *,
    tokens=1,
    indices=None,
    num_accepted_tokens=None,
    cu_seqlens=None,
    is_kda=False,
    capturing=False,
):
    """Extract the body with a faked PLA kernel and drive an FP32 decode call.

    The tensor shapes and dtypes satisfy every static gating condition (FP32
    state, int32 indices, ``K == V == 128``), so control always reaches the
    ``cuda_k_last`` call. With offsets, ``T`` is the flattened token count. Returns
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
        "torch": NS(
            float32="fp32",
            int32="int32",
            cuda=NS(is_current_stream_capturing=lambda: capturing),
        ),
        "triton": NS(
            next_power_of_2=lambda value: 1 << (value - 1).bit_length(),
            cdiv=lambda value, divisor: (value + divisor - 1) // divisor,
        ),
        NAME + "_kernel": Kernel(),
    }
    batch = 1
    if cu_seqlens is not None:
        batch = len(cu_seqlens) - 1
        tokens = cu_seqlens.values[-1]
    if indices is None:
        indices = Tensor((batch,), "int32")
    gate_shape = (4, 128) if is_kda else (4,)
    a_log, dt_bias = Tensor((4,)), Tensor(gate_shape)
    a, b = Tensor((tokens, *gate_shape)), Tensor((tokens, 4))
    q = Tensor((1, tokens, 2, 128))
    k = Tensor((1, tokens, 2, 128))
    v = Tensor((1, tokens, 4, 128))
    initial_state = Tensor((tokens + 1, 4, 128, 128), "fp32")
    result = function(PATCH, NAME, namespace)(
        a_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=indices,
        num_accepted_tokens=num_accepted_tokens,
        is_kda=is_kda,
    )
    return result, initial_state, launches


def test_instantiation_miss_falls_back_to_triton(modules):
    """A single-token 1D decode routes an instantiation miss to the Triton path."""

    result, state, launches = _run(modules, _miss)
    out, final_state = result
    assert isinstance(out, Tensor)  # Triton path allocated the output buffer
    assert final_state is state  # inplace_final_state keeps initial_state
    assert len(launches) == 1  # the fallback launched the Triton kernel


@pytest.mark.parametrize(
    ("offsets", "is_kda"),
    [(range(65), False), (range(17), True), ([0, 1, 1, 2], False)],
    ids=["decode64", "kda_decode16", "padded"],
)
def test_flattened_single_token_batch_falls_back(modules, offsets, is_kda):
    cu = Offsets(offsets)
    (_, final_state), state, launches = _run(
        modules, _miss, cu_seqlens=cu, is_kda=is_kda
    )
    assert final_state is state
    [(_, kwargs)] = launches
    assert kwargs["cu_seqlens"] is cu
    assert kwargs["N"] == len(offsets) - 1
    assert kwargs["T"] == offsets[-1]
    assert kwargs["IS_KDA"] is is_kda
    assert kwargs["ssm_state_indices"].ndim == 1


@pytest.mark.parametrize(
    ("offsets", "is_kda", "capturing"),
    [
        (None, False, False),
        ([0, 0, 2], False, False),  # T == N does not imply one token per sequence.
        (None, True, False),
        ([0, 2, 3], True, False),
        ([0, 1, 2], False, True),
    ],
    ids=["1d", "1d-empty-and-multi", "kda-2d", "kda-varlen", "capture"],
)
def test_unsafe_or_unverified_fallback_reraises(modules, offsets, is_kda, capturing):
    error = RuntimeError(MISS)

    def pla_k_last(*args):
        raise error

    cu = Offsets(offsets) if offsets is not None else None
    batch = len(offsets) - 1 if offsets is not None else 1
    with pytest.raises(RuntimeError) as caught:
        _run(
            modules,
            pla_k_last,
            tokens=2,
            indices=Tensor((batch, 2), "int32") if is_kda else None,
            cu_seqlens=cu,
            is_kda=is_kda,
            capturing=capturing,
        )
    assert caught.value is error


def test_instantiation_miss_2d_spec_falls_back_to_triton(modules):
    """A 2D spec table has a per-token stride, so a multi-token miss falls back."""

    result, state, launches = _run(
        modules,
        _miss,
        cu_seqlens=Offsets([0, 2]),
        indices=Tensor((1, 2), "int32", ndim=2),
        num_accepted_tokens=Tensor((1,), "int32", ndim=1),
        capturing=True,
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
