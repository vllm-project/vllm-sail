# SPDX-License-Identifier: Apache-2.0
"""MegaGate must honor upstream replay masks and reject invalid real rows."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.support.modules import load_patch


class Tensor:
    device = "fake"

    def __init__(self, values):
        self.data = np.asarray(values)
        self.shape = self.data.shape

    def __getitem__(self, key):
        return Tensor(self.data[key])

    def __invert__(self):
        return Tensor(~self.data)


@pytest.fixture
def harness(modules, patch_utils_module):
    state = NS(ppu=True, context=None, original_calls=0, native_calls=[])

    modules(
        "torch",
        bool=np.bool_,
        int64=np.int64,
        float32=np.float32,
        empty=lambda shape, dtype, device: Tensor(np.empty(shape, dtype=dtype)),
    )
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: state.ppu))
    modules(
        "vllm.forward_context",
        is_forward_context_available=lambda: state.context is not None,
        get_forward_context=lambda: state.context,
    )

    def gate_original(*args, **kwargs):
        state.original_calls += 1
        return "original"

    def native(x, weight, topk, *, mask, out, **kwargs):
        state.native_calls.append((mask, kwargs))
        # Model the native invalid-score check: padded NaNs are ignored, while
        # a NaN belonging to a real request must still surface as a failure.
        assert np.isfinite(x.data[mask.data]).all(), "invalid real row"
        indices, weights = out
        indices.data[:] = np.where(mask.data[:, None], 2, -1)
        weights.data[:] = np.where(mask.data[:, None], 1.0, 0.0)

    dg = modules(
        "vllm.utils.deep_gemm",
        bf16_mega_gate=gate_original,
        _lazy_init=lambda: None,
        _bf16_mega_gate_impl=native,
    )
    consumer = modules(
        "vllm.models.deepseek_v4.nvidia.model", bf16_mega_gate=gate_original
    )
    module = load_patch("vllm_sail/patch/bugfix/deepseek_v41_replay_padding.py")
    module.install()
    return state, dg, consumer, gate_original


def test_native_gate_masks_nan_padding_but_checks_real_rows(harness):
    state, dg, consumer, _ = harness
    state.context = NS(is_padding=Tensor([False, True, True]))
    x = Tensor([[1.0], [float("nan")], [float("inf")]])
    weights, indices = consumer.bf16_mega_gate(x, "weight", 2, ep_rank=3)
    assert indices.data.tolist() == [[2, 2], [-1, -1], [-1, -1]]
    assert weights.data.tolist() == [[1, 1], [0, 0], [0, 0]]
    assert state.native_calls[0][0].data.tolist() == [True, False, False]
    assert state.native_calls[0][1]["ep_rank"] == 3
    assert state.original_calls == 0
    assert consumer.bf16_mega_gate is dg.bf16_mega_gate

    state.context.is_padding.data[1] = False
    with pytest.raises(AssertionError, match="invalid real row"):
        dg.bf16_mega_gate(x, "weight", 2)


@pytest.mark.parametrize("ppu,context", [(False, True), (True, False), (True, None)])
def test_unaffected_gate_paths_delegate_to_original(harness, ppu, context):
    state, dg, _, _ = harness
    state.ppu = ppu
    state.context = NS(is_padding=Tensor([True])) if context else None
    if context is None:
        state.context = NS(is_padding=None)
    assert dg.bf16_mega_gate(Tensor([[1.0]]), "weight", 1) == "original"
    assert state.original_calls == 1
    assert not state.native_calls


def test_patch_preserves_original_bindings(harness, patch_utils_module):
    _, dg, consumer, original = harness
    originals = getattr(dg.bf16_mega_gate, patch_utils_module.PATCH_MARKER)
    assert originals["vllm.utils.deep_gemm.bf16_mega_gate"] is original
    assert originals["vllm.models.deepseek_v4.nvidia.model.bf16_mega_gate"] is original
    assert consumer.bf16_mega_gate is dg.bf16_mega_gate


def test_reinstallation_is_rejected_without_replacing_active_patches(harness):
    _, dg, consumer, _ = harness
    gate = dg.bf16_mega_gate
    module = load_patch("vllm_sail/patch/bugfix/deepseek_v41_replay_padding.py")
    with pytest.raises(RuntimeError, match="already patched"):
        module.install()
    assert dg.bf16_mega_gate is gate
    assert consumer.bf16_mega_gate is gate


@pytest.mark.parametrize("change", ["same", "skip", "repeat", "new_step", "new_view"])
def test_only_reuse_mask_for_consecutive_layers(change):
    module = load_patch("vllm_sail/patch/bugfix/deepseek_v41_replay_padding.py")
    padding = Tensor([False, True, True])
    state = {}
    key = ("batch", "view", 2)
    a = module._layer_mask(padding, 2, state, 2, key)
    layer = {"repeat": 2, "skip": 4}.get(change, 3)
    if change == "new_step":
        state = {}
    if change == "new_view":
        key = ("batch", "view2", 2)
    b = module._layer_mask(padding, 2, state, layer, key)
    assert (a is b) == (change == "same")
    assert b.data.tolist() == [True, False]


@pytest.mark.parametrize("schedule_abi", [True, False])
def test_gate_rejects_other_graph_and_eager(modules, schedule_abi):
    from tests.support.source import function

    module = load_patch("vllm_sail/patch/bugfix/deepseek_v41_replay_padding.py")
    stream = NS(cuda_stream=5)
    uid = 42
    if schedule_abi:
        api = NS(
            DECODE_METADATA_ABI=1,
            metadata_context=lambda x: (
                x.device,
                stream.cuda_stream,
                int(bool(uid)),
                uid,
            ),
        )
    else:
        api = NS(native_fp8_capture_id=lambda _: uid)
    capture = function(
        "vllm_sail/models/deepseek_v41/flash_mla_mega_attn.py",
        "_verification_capture",
        {
            "_fused_api": lambda: api,
            "torch": NS(cuda=NS(current_stream=lambda _: stream)),
        },
    )
    modules("vllm_sail.envs", VLLM_SAIL_DSV41_REUSE_GATE_MASK=True)
    modules(
        "vllm_sail.models.deepseek_v41.flash_mla_mega_attn",
        _verification_capture=capture,
    )
    modules("vllm_sail.models.deepseek_v41.fused_decode_metadata", tensor_key=id)
    x = Tensor([[1], [2]])
    padding = Tensor([False, True])
    ctx = NS(additional_kwargs={})
    identity = capture(x)
    assert identity is not None

    def run(layer):
        ctx.additional_kwargs["vllm_sail.dsv41.verify"] = (layer, (identity, 2))
        return module._active_mask(x, padding, ctx)

    a = run(0)
    assert run(1) is a
    stream.cuda_stream += 1
    assert run(2) is not a
    stream.cuda_stream -= 1
    uid += 1
    assert run(2) is not a
    uid = 0
    padding.data[1] = False
    assert run(2).data.tolist() == [True, True]
    if not schedule_abi:
        del api.native_fp8_capture_id
        assert run(2).data.tolist() == [True, True]
