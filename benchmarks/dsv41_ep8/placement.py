# SPDX-License-Identifier: Apache-2.0
"""In-memory-only placement for a fresh TP1/EP8 benchmark worker. Never apply to shared or host tensors."""

import copy

import torch
import torch.distributed as dist
from layout import transport, validate
from vllm.triton_utils import tl, triton


@triton.jit
def _map(ids, perm, out, count, LOGICAL: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(ids + idx, mask=idx < count, other=-1)
    valid = (value >= 0) & (value < LOGICAL)
    target = tl.load(perm + tl.where(valid, value, LOGICAL))
    tl.store(out + idx, target, mask=idx < count)


def remap(ids, perm):
    assert ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)
    assert (
        perm.is_contiguous()
        and perm.dtype == torch.int32
        and perm.ndim == 1
        and perm.numel() > 1
        and ids.device == perm.device
    )
    out = torch.empty_like(ids, dtype=torch.int32)
    if ids.numel():
        _map[(triton.cdiv(ids.numel(), 256),)](
            ids, perm, out, ids.numel(), LOGICAL=perm.numel() - 1, BLOCK=256
        )
    return out


def storage(v):
    assert v.is_cuda and v.dtype in (torch.uint8, torch.uint16) and v.shape[0] > 0
    assert v.stride(0) * v.shape[0] == v.numel() and v.storage_offset() == 0
    assert v.untyped_storage().nbytes() == v.numel() * v.element_size()
    bank = (
        v.detach()
        .as_strided((v.shape[0], v.stride(0)), (v.stride(0), 1))
        .view(torch.uint8)
    )
    assert bank.is_contiguous()
    return bank


def all_true(test):
    value = torch.tensor(int(bool(test)), device="cuda", dtype=torch.int32)
    dist.all_reduce(value, op=dist.ReduceOp.MIN)
    return bool(value.item())


def replace_bank(v, selector, tx, rx, cap, dest=None):
    raw = storage(v)
    packed = raw.index_select(0, selector)
    # One expert occupies the entire stride, including transposed uint16 scales.
    shape = (cap, *v.shape[1:])
    stride = v.stride()
    new = (
        torch.empty_strided(shape, stride, device=v.device, dtype=v.dtype)
        if dest is None
        else dest
    )
    assert tuple(new.shape) == shape and new.stride() == stride and new.dtype == v.dtype
    assert (
        new.device == v.device
        and new.storage_offset() == 0
        and new.data_ptr() != v.data_ptr()
    )
    dst = new.as_strided((cap, stride[0]), (stride[0], 1)).view(torch.uint8)
    assert (
        dst.is_contiguous()
        and dst.numel()
        == new.numel() * v.element_size()
        == new.untyped_storage().nbytes()
    )
    dist.all_to_all_single(dst, packed, rx, tx)
    back = torch.empty_like(packed)
    dist.all_to_all_single(back, dst, tx, rx)
    assert all_true(torch.equal(back, packed)), "inverse expert transport failed"
    extra = new.untyped_storage().nbytes() - v.untyped_storage().nbytes()
    v.data = new
    assert (
        tuple(v.shape) == shape
        and v.stride() == stride
        and v.data_ptr() == dst.data_ptr()
    )
    return extra


def small(m):
    # Only the independent synthetic equivalence probe gets a small buffer.
    obj = copy.copy(m)
    obj.max_num_tokens = obj._workspace_tokens = 128
    return obj


@torch.inference_mode()
def install(runner, plans, rank, stats):
    from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size

    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
        PPUDeepGemmMegaMoEExperts as Experts,
    )

    world = dist.get_world_size()
    assert (
        world == get_ep_group().world_size == len(plans[0]["physical"])
        and get_tensor_model_parallel_world_size() == 1
    )
    assert dist.get_rank() == rank and get_ep_group().rank_in_group == rank
    assert not torch.cuda.is_current_stream_capturing()
    modules = [m for m in runner.model.modules() if isinstance(m, Experts)]
    assert len(plans) == len(modules) == len(set(map(id, modules))) > 0
    logical_count = len(plans[0]["physical"][rank])
    extra = len(plans[0]["ids"]) - logical_count
    local = logical_count // world
    cap = validate(plans[0], extra)
    hidden = modules[0].hidden_size
    top_k = modules[0].top_k
    intermediate = modules[0].intermediate_size
    assert 0 < top_k <= logical_count and hidden > 0 and intermediate > 0
    bank_count = sum(len(m.l1_weights) + len(m.l2_weights) for m in modules)
    assert all(validate(x, extra) == cap for x in plans)
    add_bytes = 0
    capacities = []
    for i, m in enumerate(modules):
        assert m.prefix == stats["prefixes"][i] and m.mma_type == "fp4xfp4"
        assert (
            m.num_experts,
            m.num_logical_experts,
            m.num_local_experts,
            m.experts_start_idx,
            m.hidden_size,
            m.top_k,
            m.intermediate_size,
        ) == (
            logical_count,
            logical_count,
            local,
            local * rank,
            hidden,
            top_k,
            intermediate,
        )
        assert (
            m.eplb_state.logical_to_physical_map is None
            and m.capture_fn is None
            and "forward" not in vars(m)
        )
        assert getattr(m, "_routing_simulation", None) is None
        assert m._workspace_tokens == m.max_num_tokens and not m._workspace_mib
        capacities.append(m.max_num_tokens)
        banks = [storage(t) for t in (*m.l1_weights, *m.l2_weights)]
        assert len(set(x.data_ptr() for x in banks)) == len(banks)
        assert all(b.shape[0] == local for b in banks)
        add_bytes += sum(b[0].numel() * (cap - local) for b in banks)
    del banks
    assert len(set(capacities)) == 1 and capacities[0] >= 128
    assert all_true(torch.cuda.mem_get_info()[0] > add_bytes + 2 * 2**30), (
        "not enough private workspace"
    )
    stats.update(checks=[], extra_bytes=0, exchanges=0, workspace_rows=capacities[0])
    order = "upfront"
    assert cap >= local
    dest = {}
    reserve = (
        sum(
            v.untyped_storage().nbytes()
            for layer in modules
            for v in (*layer.l1_weights, *layer.l2_weights)
        )
        + add_bytes
    )
    assert reserve * (cap - local) == add_bytes * cap
    assert all_true(torch.cuda.mem_get_info()[0] > reserve + 20 * 2**30), (
        "insufficient temporary capacity"
    )
    stats.update(order=order, planned=reserve)
    if order == "upfront":
        for mod in modules:
            for bank in (*mod.l1_weights, *mod.l2_weights):
                assert id(bank) not in dest
                dest[id(bank)] = torch.empty_strided(
                    (cap, *bank.shape[1:]),
                    bank.stride(),
                    device=bank.device,
                    dtype=bank.dtype,
                )
        assert (
            len(dest) == bank_count
            and sum(t.untyped_storage().nbytes() for t in dest.values()) == reserve
        )
    stats["preallocated"] = len(dest)
    stats["consumed"] = 0
    gen = torch.Generator(device="cuda").manual_seed(4923 + rank)
    acts = (
        torch.randn((128, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.25
    )
    ids = (
        torch.arange(128 * top_k, device="cuda", dtype=torch.long).view(128, top_k)
        + 31 * rank
    ) % logical_count
    weights = torch.rand(
        (128, top_k), device="cuda", dtype=torch.float32, generator=gen
    )
    weights /= weights.sum(-1, keepdim=True)
    for i, (m, spec) in enumerate(zip(modules, plans, strict=True)):
        tx, rx, source_rows, mapping = transport(spec, rank)
        selector = torch.tensor(source_rows, device="cuda", dtype=torch.long)
        perm = torch.tensor(mapping, device="cuda", dtype=torch.int32)
        logical = torch.tensor(spec["ids"] + [-1], device="cuda", dtype=torch.int32)
        for dtype in (torch.int32, torch.int64):
            sample = torch.arange(-17, logical_count + 19, device="cuda", dtype=dtype)
            mapped = remap(sample, perm)
            target = torch.where(
                (sample >= 0) & (sample < logical_count), sample, -1
            ).int()
            assert all_true(torch.equal(logical[mapped.long()], target))
        ref = small(m)(acts, weights, ids).clone()
        assert all_true(ref.isfinite().all() and ref.abs().sum() > 0)
        for v in (*m.l1_weights, *m.l2_weights):
            target_bank = dest.pop(id(v)) if order == "upfront" else None
            stats["extra_bytes"] += replace_bank(v, selector, tx, rx, cap, target_bank)
            if target_bank is not None:
                assert v.data_ptr() == target_bank.data_ptr()
                stats["consumed"] += 1
            stats["exchanges"] += 1
        m.num_experts = logical_count + extra
        m.num_local_experts = cap
        m.experts_start_idx = rank * cap
        m.experts_end_idx = (rank + 1) * cap
        assert m.num_logical_experts == logical_count
        test = small(m)
        probe = test.get_symm_buffer()
        assert (
            probe.num_experts == logical_count + extra
            and probe.num_max_tokens_per_rank == 128
        )
        result = test(acts, weights, remap(ids, perm))
        assert all_true(
            torch.equal(
                ref.contiguous().view(torch.uint8),
                result.contiguous().view(torch.uint8),
            )
        ), i
        stats["checks"].append(i)
        orig = m.forward

        def mapped_forward(
            hidden_states,
            topk_weights,
            topk_ids,
            *a,
            _orig=orig,
            _perm=perm,
            _i=i,
            **kw,
        ):
            if torch.cuda.is_current_stream_capturing():
                stats["mapped"].append([_i, len(topk_ids)])
            return _orig(hidden_states, topk_weights, remap(topk_ids, _perm), *a, **kw)

        m.forward = mapped_forward
    assert (
        stats["consumed"]
        == stats["preallocated"]
        == (bank_count if order == "upfront" else 0)
    )
    assert not dest and stats["extra_bytes"] == add_bytes
    buffer = modules[0].get_symm_buffer()
    assert (
        buffer.num_experts == logical_count + extra
        and buffer.num_max_tokens_per_rank == capacities[0]
    )
    assert all(
        m.max_num_tokens == m._workspace_tokens == capacities[0]
        and m.get_symm_buffer() is buffer
        for m in modules
    )
    stats["workspace_bytes"] = buffer.buffer.nbytes
    return modules
