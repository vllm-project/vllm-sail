# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic MXFP4 on real M890/TP groups, without checkpoint validation."""

from dataclasses import replace

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.fixture
def moe_module(inkling2_runtime):
    from vllm_sail.models.inkling2 import moe

    return moe


@pytest.fixture(params=["w4a4", "w4a16"])
def moe_mode(request, inkling2_runtime, monkeypatch):
    if request.param == "w4a16":
        monkeypatch.setattr(
            inkling2_runtime,
            "kernel_config",
            replace(inkling2_runtime.kernel_config, moe_backend="ppu_deep_gemm_w4a16"),
        )
    else:
        assert inkling2_runtime.kernel_config.moe_backend == "auto"
    return request.param


def _config(**overrides):
    from vllm.models.inkling2.configs import Inkling2ModelConfig

    return Inkling2ModelConfig(
        **{
            "n_routed_experts": 16,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "hidden_size": 256,
            "intermediate_size": 128,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
            **overrides,
        }
    )


def _make_moe(module, *, device=None, **config):
    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    with torch.device(device or f"cuda:{torch.cuda.current_device()}"):
        layer = module.PPUInkling2MoE(_config(**config), "model.layers.0.mlp", (2, 4))
    assert layer.experts.ep_rank == get_tensor_model_parallel_rank()
    assert layer.experts.ep_size == get_tensor_model_parallel_world_size()
    return layer


def _unpack_mxfp4(packed, scales):
    import torch

    values = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    levels = packed.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    sign = torch.where(values & 8 != 0, -1.0, 1.0)
    scale = torch.pow(2.0, scales.float() - 127).repeat_interleave(32, dim=-1)
    return levels[(values & 7).long()] * sign * scale


def _situ_reference(gate_up, gamma):
    import torch

    gate, up = gate_up.float()[..., 0::2], gate_up.float()[..., 1::2]
    sigmoid = torch.sigmoid(gate)
    gate = 4.0 * torch.tanh(gate / 4.0)
    up = 25.0 * torch.tanh(up / 25.0)
    return (((gate * sigmoid) * up) * gamma[:, None]).to(torch.bfloat16)


def _activation_reference(x, mode):
    if mode == "w4a16":
        return x
    groups = x.float().unflatten(-1, (-1, 32))
    scale = (groups.abs().amax(dim=-1, keepdim=True) / 6).log2().ceil().exp2()
    scale = scale.clamp_min(2.0**-127)
    # argmin resolves ties in favor of even E2M1 codes.
    levels = groups.new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])
    distance = ((groups.abs() / scale).unsqueeze(-1) - levels).abs()
    return (levels[distance.argmin(dim=-1)] * groups.sign() * scale).flatten(-2)


def _sparse_a2_reference(x, gamma, mode):
    a1 = _activation_reference(x, mode).repeat_interleave(8, dim=0)
    gate_up = x.new_zeros((a1.shape[0], 256))
    gate_up[:, :2] = a1[:, :2]
    return _activation_reference(_situ_reference(gate_up, gamma), mode)[:, :1]


def _load_sparse_experts(layer):
    import torch
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    experts = layer.experts
    for name, (n, k) in zip(("w13", "w2"), experts.shapes, strict=True):
        weight = torch.zeros(
            (experts.num_experts * experts.ep_size, n, k // 2),
            dtype=torch.uint8,
            device="cpu",
        )
        if name == "w13":
            weight[:, 0, 0] = 0x02
            weight[:, 1, 0] = 0x20
        else:
            weight[:, :, 0] = 0x02
        scale = torch.full(
            (*weight.shape[:-1], k // 32), 127, dtype=torch.uint8, device="cpu"
        )
        for suffix, source in (("weight", weight), ("weight_scale", scale)):
            param = getattr(experts, f"{name}_{suffix}")
            param.weight_loader(param, source)
    finalize_model_weights(layer)


def test_situ_gamma_is_inside_the_only_bf16_round(moe_module):
    import torch

    gate_up = torch.full((1, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    gamma = torch.tensor([0.3], dtype=torch.float32, device="cuda")
    rows = torch.zeros(1, dtype=torch.int32, device="cuda")
    actual = moe_module.swiglu(gate_up, gamma, rows, 4.0, 25.0)
    rounded_first = (
        moe_module.swiglu(gate_up, torch.ones_like(gamma), rows, 4.0, 25.0).float()
        * gamma[:, None]
    ).to(torch.bfloat16)
    expected = torch.full((1, 128), 0.04638671875, dtype=torch.bfloat16, device="cpu")
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.cpu(), _situ_reference(gate_up.cpu(), gamma.cpu()), rtol=0, atol=0
    )
    torch.testing.assert_close(
        rounded_first.cpu(), torch.full_like(expected, 0.046630859375), rtol=0, atol=0
    )


def test_source_layout_scale_preprocess_and_actual_tp_sharding(moe_module, moe_mode):
    import torch
    from deep_gemm import preprocess_mxfp4_scales
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer = _make_moe(moe_module, device="cpu" if moe_mode == "w4a16" else "cuda")
    experts = layer.experts
    rank, local_e = get_tensor_model_parallel_rank(), experts.num_experts
    identities = {name: id(param) for name, param in experts.named_parameters()}
    pointers = {name: param.data_ptr() for name, param in experts.named_parameters()}
    sources = {}
    for name, param in experts.named_parameters():
        shape = (local_e * experts.ep_size, *param.shape[1:])
        source = torch.arange(param.numel() * experts.ep_size, device="cpu")
        source = (source % 20 + 117).reshape(shape).to(torch.uint8)
        param.weight_loader(param, source)
        sources[name] = source[rank * local_e : (rank + 1) * local_e]
        torch.testing.assert_close(param.cpu(), sources[name], rtol=0, atol=0)
    finalize_model_weights(layer)
    finalize_model_weights(layer)
    assert identities == {name: id(param) for name, param in experts.named_parameters()}
    assert pointers == {
        name: param.data_ptr() for name, param in experts.named_parameters()
    }
    assert set(experts.state_dict()) == set(sources)
    for name in ("w13", "w2"):
        raw = sources[f"{name}_weight_scale"]
        runtime_scale = getattr(experts, f"{name}_runtime_scale")
        if moe_mode == "w4a4":
            expected = preprocess_mxfp4_scales(raw.to(runtime_scale.device))
        else:
            e, n, groups = raw.shape
            expected = (
                raw.reshape(e, n // 64, 8, 8, groups // 2, 2)
                .permute(0, 1, 4, 3, 2, 5)
                .reshape(e, n // 64, groups * 64)
            )
        torch.testing.assert_close(runtime_scale, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            getattr(experts, f"{name}_weight_scale").cpu(), raw, rtol=0, atol=0
        )
    torch.testing.assert_close(
        experts.expert_bounds.cpu(),
        torch.tensor(
            [rank * local_e, (rank + 1) * local_e], dtype=torch.int32, device="cpu"
        ),
        rtol=0,
        atol=0,
    )
    assert experts.sm100 is False and experts.sm120 is False
    assert experts.backend == moe_mode
    assert not any("amax" in name or "outer" in name for name in experts.state_dict())


@pytest.mark.parametrize(
    "name", ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
)
def test_reject_wrong_source_dtype_shape_and_incomplete_load(moe_module, name):
    import torch
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer = _make_moe(moe_module, device="cpu")
    param = getattr(layer.experts, name)
    shape = (16, *param.shape[1:])
    for dtype in (torch.float8_e4m3fn, torch.float32):
        with pytest.raises(ValueError, match="MXFP4/E8M0 uint8"):
            param.weight_loader(param, torch.empty(shape, dtype=dtype, device="cpu"))
    with pytest.raises(ValueError, match="MXFP4/E8M0 uint8"):
        param.weight_loader(
            param, torch.empty((15, *shape[1:]), dtype=torch.uint8, device="cpu")
        )
    with pytest.raises(RuntimeError, match="incomplete"):
        finalize_model_weights(layer)
    with pytest.raises(ValueError, match="does not match"):
        layer.gate.weight.weight_loader(layer.gate.weight, layer.gate.weight.float())
    with pytest.raises(ValueError, match="does not match"):
        layer.gate.bias.weight_loader(layer.gate.bias, layer.gate.bias[:-1])


@pytest.mark.parametrize("tokens,biased", [(3, False), (129, True)])
def test_router_unbiased_gamma_ties_local_bounds_and_padding(
    moe_module, tokens, biased
):
    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

    rank = get_tensor_model_parallel_rank()
    local_e = 16 // get_tensor_model_parallel_world_size()
    x = torch.zeros((tokens, 256), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1
    weight = torch.zeros((16, 256), dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(16, dtype=torch.float32, device="cuda")
    if biased:
        weight[:, 0] = torch.arange(16, device="cuda") % 4 - 2
        bias[0] = 4
    bounds = torch.tensor(
        [rank * local_e, (rank + 1) * local_e], dtype=torch.int32, device="cuda"
    )
    padding = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    padding[-1] = True
    ids, gamma, src2dst = select_experts(x, weight, bias, 8, 8.0, bounds, padding)
    probability = torch.sigmoid(x.cpu().float() @ weight.cpu().float().T)
    global_ids = torch.argsort(
        probability + bias.cpu(), dim=-1, descending=True, stable=True
    )[:, :8]
    selected = probability.gather(1, global_ids)
    expected_gamma = selected / selected.sum(dim=-1, keepdim=True) * 8.0
    valid = (global_ids >= rank * local_e) & (global_ids < (rank + 1) * local_e)
    valid &= ~padding.cpu()[:, None]
    expected_ids = torch.where(valid, global_ids - rank * local_e, -1).to(torch.int32)
    rows = torch.arange(tokens * 8, dtype=torch.int32, device="cpu").view(tokens, 8)
    torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
    # Sigmoid and normalized probabilities are FP32 transcendental arithmetic,
    # unlike the exactly representable sparse GEMMs below (upstream uses 1e-6).
    torch.testing.assert_close(
        gamma.cpu().view(tokens, 8), expected_gamma, rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        src2dst.cpu().view(tokens, 8), torch.where(valid, rows, -1), rtol=0, atol=0
    )
    if not biased:
        torch.testing.assert_close(
            global_ids, torch.arange(8, device="cpu").expand(tokens, 8), rtol=0, atol=0
        )


def test_grouped_gamma_permutation_and_real_tp_reduce(moe_module, moe_mode):
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    x = torch.full((2, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    x[1, 1] = 0.7
    ids = torch.tensor(
        [[7, 0, -1, 6, 1, 5, 2, 3], [2, -1, 4, 1, 0, 7, 5, 6]],
        dtype=torch.int32,
        device="cuda",
    )
    gamma = torch.tensor(
        [0.3, 0.7, 1.3, 0.3, 0.7, 1.3, 0.3, 0.7] * 2, dtype=torch.float32, device="cuda"
    )
    original_rows = torch.arange(16, dtype=torch.int32, device="cuda")
    src2dst = torch.where(ids.reshape(-1) >= 0, original_rows, -1)
    routing = (ids, gamma, src2dst)
    down, mapping = layer.experts(x, routing, None, None, False)
    actual_slots = down.cpu()[mapping.cpu().clamp_min(0).long()]
    actual_slots[mapping.cpu() < 0] = 0
    expected_values = _sparse_a2_reference(x.cpu(), gamma.cpu(), moe_mode).to(x.dtype)
    expected_slots = expected_values.expand(16, 256).clone()
    expected_slots[ids.cpu().reshape(-1) < 0] = 0
    torch.testing.assert_close(actual_slots, expected_slots, rtol=0, atol=0)
    assert mapping.dtype == torch.int32 and mapping.shape == (16,)
    torch.testing.assert_close(
        mapping.cpu()[src2dst.cpu() < 0],
        torch.full((2,), -1, dtype=torch.int32, device="cpu"),
        rtol=0,
        atol=0,
    )
    expected_partial = expected_slots.float().view(2, 8, 256).sum(1).to(torch.bfloat16)
    # Every real rank deliberately has identical local expert weights/routing.
    # No mocked collective: TP=1 checks identity, torchrun TP=2 checks real sum.
    reduced = layer.experts(x, routing, None, None, True)
    torch.testing.assert_close(
        reduced.cpu(),
        expected_partial * get_tensor_model_parallel_world_size(),
        rtol=0,
        atol=0,
    )


def test_grouped_gemm_reads_loaded_local_mxfp4_weights(moe_module, moe_mode):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    experts = layer.experts
    generator = torch.Generator(device="cpu").manual_seed(21)
    codes = torch.randint(
        1, 8, (16, 256), generator=generator, dtype=torch.uint8, device="cpu"
    )
    codes |= (
        torch.randint(
            0, 2, codes.shape, generator=generator, dtype=torch.uint8, device="cpu"
        )
        << 3
    )
    weight = torch.zeros((16, 256, 64), dtype=torch.uint8, device="cpu")
    weight[:, :, 0] = codes
    scale = torch.randint(
        125, 128, (16, 256, 4), generator=generator, dtype=torch.uint8, device="cpu"
    )
    experts.w2_weight.weight_loader(experts.w2_weight, weight)
    experts.w2_weight_scale.weight_loader(experts.w2_weight_scale, scale)
    assert experts.w13_runtime_scale is None and experts.w2_runtime_scale is None
    finalize_model_weights(layer)
    x = torch.full((2, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    ids_cpu = torch.tensor(
        [[7, 0, -1, 6, 1, 5, 2, 3], [2, 3, 4, 1, 0, 7, 5, 6]],
        dtype=torch.int32,
        device="cpu",
    )
    ids = ids_cpu.to("cuda")
    gamma_cpu = torch.tensor(
        [0.3, 0.7, 1.3, 0.3, 0.7, 1.3, 0.3, 0.7] * 2,
        dtype=torch.float32,
        device="cpu",
    )
    gamma = gamma_cpu.to("cuda")
    original_rows = torch.arange(16, dtype=torch.int32, device="cuda")
    src2dst = torch.where(ids.reshape(-1) >= 0, original_rows, -1)
    down, mapping = experts(x, (ids, gamma, src2dst), None, None, False)
    actual = down.cpu()[mapping.cpu().clamp_min(0).long()]
    actual[mapping.cpu() < 0] = 0
    activation = _sparse_a2_reference(x.cpu(), gamma_cpu, moe_mode)
    start = get_tensor_model_parallel_rank() * experts.num_experts
    local_w2 = _unpack_mxfp4(
        weight[start : start + experts.num_experts],
        scale[start : start + experts.num_experts],
    )
    expected = (
        activation.float() * local_w2[ids_cpu.reshape(-1).clamp_min(0).long(), :, 0]
    ).to(torch.bfloat16)
    expected[ids_cpu.reshape(-1) < 0] = 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_forward_real_context_padding_capture_and_tp(
    moe_module, inkling2_runtime, moe_mode, monkeypatch
):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.forward_context import get_forward_context, set_forward_context
    from vllm.models.inkling2.nvidia.ops.moe import combine

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    layer.gate.weight.data.zero_()
    layer.gate.bias.data.zero_()
    x = torch.full((3, 256), 0.5, dtype=torch.bfloat16, device="cuda")
    padding = torch.tensor([False, True, False], dtype=torch.bool, device="cuda")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    captures = []
    layer.routing_captures[1].capture_fn = lambda ids: captures.append(ids.cpu())
    with set_forward_context(None, inkling2_runtime, is_padding=padding):
        assert get_forward_context().is_padding is padding
        down, mapping = layer(x, reduce=False, pass_idx=1)
        partial = combine(down, mapping, 8, torch.bfloat16)
        actual = layer(x, reduce=True, pass_idx=1)
    expected_value = _sparse_a2_reference(
        x[:1].cpu(), torch.ones(8, dtype=torch.float32, device="cpu"), moe_mode
    )[0, 0]
    expected = torch.full(
        (3, 256), expected_value * 8, dtype=torch.bfloat16, device="cpu"
    )
    expected[1] = 0
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    local_expected = (
        expected
        if get_tensor_model_parallel_rank() == 0
        else torch.zeros_like(expected)
    )
    torch.testing.assert_close(partial.cpu(), local_expected, rtol=0, atol=0)
    assert layer.routing_captures[1].layer_id == 4
    assert len(captures) == 2
    for captured in captures:
        torch.testing.assert_close(
            captured,
            torch.arange(8, dtype=torch.int32, device="cpu").expand(3, 8),
            rtol=0,
            atol=0,
        )
    if get_tensor_model_parallel_rank() != 0:
        torch.testing.assert_close(
            mapping.cpu(),
            torch.full((24,), -1, dtype=torch.int32, device="cpu"),
            rtol=0,
            atol=0,
        )


def test_zero_tokens_and_bf16_only_forward_without_patches(moe_module):
    import torch

    layer = _make_moe(moe_module)
    _load_sparse_experts(layer)
    x = torch.empty((0, 256), dtype=torch.bfloat16, device="cuda")
    captures = []
    layer.routing_captures[0].capture_fn = captures.append
    down, mapping = layer(x, reduce=False)
    assert down.shape == (0, 256) and down.dtype == torch.bfloat16
    assert mapping.shape == (0,) and mapping.dtype == torch.int32
    assert layer(x, reduce=True) is x
    assert len(captures) == 2 and all(ids.shape == (0, 8) for ids in captures)
    with pytest.raises(ValueError, match="BF16"):
        layer(x.float())


@pytest.mark.parametrize(
    "config",
    [
        {"n_shared_experts": 1},
        {"n_routed_experts": 7},
        {"intermediate_size": 64},
        {"mlp_gate_softcap": 3.0},
        {"num_experts_per_tok": 4},
    ],
)
def test_unsupported_config_fails_closed(moe_module, config):
    with pytest.raises(ValueError):
        _make_moe(moe_module, device="cpu", **config)
