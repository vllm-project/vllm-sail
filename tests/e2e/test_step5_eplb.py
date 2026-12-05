# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("backend", ["pynccl", "torch_nccl", "nixl"])
@pytest.mark.parametrize("redundant", [0, 32])
def test_ep8_mixed_storage_migration_and_graph_mapping(tmp_path, backend, redundant):
    import torch

    assert torch.cuda.device_count() >= 8, (
        "EP8 verification needs eight registered PPUs"
    )
    output = tmp_path / f"{backend}_r{redundant}"
    output.mkdir()
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=8",
        str(Path(__file__).resolve()),
        "--worker",
        "--backend",
        backend,
        "--redundant",
        str(redundant),
        "--output",
        str(output),
    ]
    with (output / "workers.log").open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            result = process.wait(timeout=600)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    assert result == 0, f"distributed test failed; see {output / 'workers.log'}"
    records = [
        json.loads((output / f"rank{rank}.json").read_text()) for rank in range(8)
    ]
    assert [r["rank"] for r in records] == list(range(8))
    assert all(
        r["completed_transfers"] == 3 and r["graph_mapping_valid"] for r in records
    )


def _worker(backend, redundant, output):
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    import vllm_sail

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    vllm_sail.register_out_of_tree()
    assert (
        Path(vllm_sail.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    ), "device worker must use the installed plugin, not a source overlay"
    from vllm.config import (
        EPLBConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        get_ep_group,
        get_eplb_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.distributed.eplb.eplb_communicator import create_eplb_communicator
    from vllm.distributed.eplb.eplb_state import (
        EplbModelState,
        EplbState,
        _commit_eplb_maps,
        compute_logical_maps,
    )
    from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        eplb_map_to_physical_and_record,
    )
    from vllm.platforms import current_platform

    from vllm_sail.patch.enhancement.eplb import _register_buffers, _release_p2p

    assert current_platform.is_ppu() and torch.cuda.get_device_capability() == (8, 9)
    parallel = ParallelConfig(
        tensor_parallel_size=4,
        data_parallel_size=2,
        distributed_executor_backend="external_launcher",
        is_moe_model=True,
        enable_expert_parallel=True,
        enable_eplb=True,
        cpu_distributed_timeout_seconds=180,
        eplb_config=EPLBConfig(
            num_redundant_experts=redundant,
            use_async=backend == "nixl",
            communicator=backend,
            window_size=32 if backend == "nixl" else 1000,
            step_interval=100000 if backend == "nixl" else 3000,
        ),
    )
    with set_current_vllm_config(VllmConfig(parallel_config=parallel)):
        init_distributed_environment(
            world_size=8,
            rank=rank,
            local_rank=local_rank,
            backend="nccl",
            timeout=timedelta(seconds=180),
        )
        initialize_model_parallel(4, 1, backend="nccl")
    migration_group = get_eplb_group().device_group
    cpu_group = get_eplb_group().cpu_group
    assert migration_group is not get_ep_group().device_group
    try:
        device = torch.device("cuda", local_rank)
        if backend == "nixl":
            return _nixl_async(parallel, device, rank, local_rank, redundant, output)
        physical = 352 + redundant
        local = physical // 8
        old_cpu = (torch.arange(physical) % 352).repeat(3, 1)
        old = old_cpu.to(device)
        weights = []
        raw_scales = []
        for layer in range(3):
            if layer == 1:
                banks = [
                    torch.empty(local, n, dtype=torch.bfloat16, device=device)
                    for n in (768, 384)
                ]
            else:
                scale = torch.empty(
                    local, 2, 16, dtype=torch.uint16, device=device
                ).transpose(1, 2)
                raw_scales.append(scale)
                banks = [
                    torch.empty(local, 256, dtype=torch.uint8, device=device),
                    scale.transpose(1, 2).view(local, -1).view(torch.uint8),
                    torch.empty(local, 128, dtype=torch.uint8, device=device),
                    torch.empty(local, 64, dtype=torch.uint8, device=device),
                ]
                assert banks[1].data_ptr() == scale.data_ptr()
            for bank_idx, bank in enumerate(banks):
                for slot in range(local):
                    logical = int(old_cpu[layer, rank * local + slot])
                    if bank.dtype == torch.uint8:
                        bank[slot].fill_(127)
                        bank[slot, :3] = torch.tensor(
                            [112 + logical % 32, 112 + logical // 32, 112 + bank_idx],
                            dtype=bank.dtype,
                            device=device,
                        )
                    else:
                        bank[slot].fill_((logical + 1) / 1024)
                        bank[slot, :3] = torch.tensor(
                            [
                                (logical % 32 + 1) / 64,
                                (logical // 32 + 1) / 64,
                                (bank_idx + 1) / 64,
                            ],
                            dtype=bank.dtype,
                            device=device,
                        )
            weights.append(banks)

        class Banks(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.expert_weights = weights
                self.num_moe_layers = 3

        snapshots = []
        for banks in weights:
            global_banks = []
            for bank in banks:
                parts = [torch.empty_like(bank) for _ in range(8)]
                dist.all_gather(parts, bank, group=migration_group)
                global_banks.append(torch.cat(parts).cpu())
            snapshots.append(global_banks)
        dist.barrier(group=migration_group)
        dist.barrier(group=cpu_group)
        scratch = [torch.empty_like(w) for w in weights[0]]
        communicator = create_eplb_communicator(
            get_eplb_group(), backend, weights, scratch
        )
        if backend == "pynccl":
            assert (
                communicator._pynccl_comm.available
                and not communicator._pynccl_comm.disabled
            )
        logical_maps, replica_counts = compute_logical_maps(old_cpu, 352)
        load = torch.zeros(3, physical, dtype=torch.int32, device=device)
        state = EplbModelState(
            physical_to_logical_map=old,
            physical_to_logical_map_buffer=old,
            logical_to_physical_map=logical_maps.to(device),
            logical_replica_count=replica_counts.to(device),
            expert_load_pass=load,
            expert_load_pass_buffer=load,
            expert_load_window=torch.ones(
                32, 3, physical, dtype=torch.int32, device=device
            ),
            last_expert_load=torch.ones(3, 352, dtype=torch.int64, device=device),
            model_name="step5-mixed-storage-unit",
            model=Banks(),
            expert_buffer=scratch,
            rebalanced=False,
            eplb_stats=None,
            device_index=local_rank,
            communicator=communicator,
        )
        owner = EplbState(parallel, device)
        owner.model_states["storage"] = state
        context = _register_buffers(owner, state, torch.empty_like)
        assert len(context.buffers) == 2
        rearrange_expert_weights_inplace(
            old, old, weights, scratch, migration_group, communicator, is_profile=True
        )
        _release_p2p(context, torch)
        assert context.profiled and len(context.p2p_preflight) == 2
        pointers = [[w.data_ptr() for w in banks] for banks in weights]
        ids = torch.arange(8, device=device).repeat(12, 1).long()
        padding = torch.tensor(
            [False] * 5 + [True] * 3 + [False] * 3 + [True], device=device
        )
        ids.masked_fill_(padding[:, None], -1)
        enabled = torch.tensor(True, device=device)

        def map_routes():
            return eplb_map_to_physical_and_record(
                topk_ids=ids,
                expert_load_view=load[0],
                logical_to_physical_map=state.logical_to_physical_map[0],
                logical_replica_count=state.logical_replica_count[0],
                record_enabled=enabled,
                num_unpadded_tokens=None,
            )

        map_routes()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mapped = map_routes()
        for phase in range(3):
            new_cpu = old_cpu.clone()
            if phase == 0:
                new_cpu[:, 0], new_cpu[:, local] = (
                    old_cpu[:, local].clone(),
                    old_cpu[:, 0].clone(),
                )
            elif phase == 1:
                new_cpu = torch.roll(old_cpu, local, dims=1)
            else:
                new_cpu = (torch.arange(physical) % 352).repeat(3, 1)
            rearrange_expert_weights_inplace(
                old,
                new_cpu.to(device),
                weights,
                state.expert_buffer,
                migration_group,
                communicator,
            )
            _commit_eplb_maps(state, new_cpu)
            _release_p2p(context, torch)
            assert not context.p2p_active
            torch.cuda.synchronize()
            for layer, banks in enumerate(weights):
                desired = new_cpu[layer, rank * local : (rank + 1) * local]
                for bank_idx, bank in enumerate(banks):
                    expected = snapshots[layer][bank_idx].index_select(0, desired)
                    assert torch.equal(
                        bank.cpu().view(torch.uint8), expected.view(torch.uint8)
                    )
                assert [w.data_ptr() for w in banks] == pointers[layer]
            assert not context.changed_layers
            load.zero_()
            graph.replay()
            torch.cuda.synchronize()
            valid = ids >= 0
            assert torch.equal(
                state.physical_to_logical_map[0][mapped[valid]], ids[valid]
            )
            assert bool((mapped[~valid] == -1).all())
            assert int(load[0].sum()) == 64
            old_cpu = new_cpu
        result = dict(
            rank=rank,
            backend=backend,
            redundant=redundant,
            completed_transfers=3,
            graph_mapping_valid=True,
            plugin=vllm_sail.__file__,
            p2p_preflight=context.p2p_preflight,
            phases_completed=context.phase_sequence,
            validation_scope="synthetic storage/actual P2P communicator, phase gates and mapping graph; not full-model accuracy",
        )
        (output / f"rank{rank}.json").write_text(json.dumps(result, indent=2))
    finally:
        cleanup_dist_env_and_memory()


def _nixl_async(parallel, device, rank, local_rank, redundant, output):
    import time

    import torch
    from vllm.distributed import get_ep_group, get_eplb_group
    from vllm.distributed.eplb.eplb_communicator import create_eplb_communicator
    from vllm.distributed.eplb.eplb_state import (
        EplbModelState,
        EplbState,
        compute_logical_maps,
    )
    from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace

    import vllm_sail
    from vllm_sail.patch.enhancement.eplb import (
        _copy_logical_map,
        _register_buffers,
        _register_nixl_buffers,
        map_step5_eplb_routes,
    )

    layers = 88
    physical = 352 + redundant
    local = physical // 8
    initial_cpu = (torch.arange(physical) % 352).repeat(layers, 1)
    initial = initial_cpu.to(device)
    weights = []
    raw_scales = []
    local_ids = initial_cpu[0, rank * local : (rank + 1) * local].to(device)
    print(
        json.dumps(
            {
                "rank": rank,
                "phase": "allocate_full_banks",
                "layers": layers,
                "local": local,
            }
        ),
        flush=True,
    )
    for layer in range(layers):
        if layer >= 85:
            banks = [
                torch.empty(local, n, dtype=torch.bfloat16, device=device)
                for n in (3072 * 4096, 4096 * 1536)
            ]
        else:
            scales = [
                torch.empty(local, n, dtype=torch.uint16, device=device)
                for n in (3072 * 64, 4096 * 24)
            ]
            raw_scales.extend(scales)
            banks = [
                torch.empty(local, 3072 * 2048, dtype=torch.uint8, device=device),
                torch.empty(local, 4096 * 768, dtype=torch.uint8, device=device),
                scales[0].view(torch.uint8),
                scales[1].view(torch.uint8),
            ]
        for index, bank in enumerate(banks):
            if bank.dtype == torch.uint8:
                bank.fill_(127)
                bank[:, 0] = (112 + local_ids % 32).to(bank.dtype)
                bank[:, 1] = (112 + local_ids // 32).to(bank.dtype)
                bank[:, 2].fill_(112 + index)
            else:
                bank.fill_(1 / 64)
                bank[:, 0] = ((local_ids % 32 + 1) / 64).to(bank.dtype)
                bank[:, 1] = ((local_ids // 32 + 1) / 64).to(bank.dtype)
                bank[:, 2].fill_((index + 1) / 64)
        weights.append(banks)
    torch.cuda.synchronize()

    class Banks(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.expert_weights = weights
            self.num_moe_layers = layers
            self.num_logical_experts = 352
            self.num_physical_experts = physical
            self.num_expert_groups = 1

    scratch = [torch.empty_like(w) for w in weights[0]]
    communicator = create_eplb_communicator(get_eplb_group(), "nixl", weights, scratch)
    logical_maps, replica_counts = compute_logical_maps(initial_cpu, 352)
    load = torch.zeros(layers, physical, dtype=torch.int32, device=device)
    state = EplbModelState(
        physical_to_logical_map=initial,
        physical_to_logical_map_buffer=initial,
        logical_to_physical_map=torch.nn.functional.pad(
            logical_maps, (0, 1024 - logical_maps.shape[-1]), value=-1
        ).to(device),
        logical_replica_count=replica_counts.to(device),
        expert_load_pass=load,
        expert_load_pass_buffer=load,
        expert_load_window=torch.ones(
            32, layers, physical, dtype=torch.int32, device=device
        ),
        last_expert_load=torch.ones(layers, 352, dtype=torch.int64, device=device),
        model_name="step5-full-bank-nixl-storage",
        model=Banks(),
        expert_buffer=scratch,
        rebalanced=False,
        eplb_stats=None,
        device_index=local_rank,
        communicator=communicator,
    )
    owner = EplbState(parallel, device)
    owner.model_states["storage"] = state
    owner.is_async = parallel.eplb_config.use_async
    owner.expert_load_window_size = 32
    owner.expert_rearrangement_step_interval = 100000
    context = _register_buffers(owner, state, torch.empty_like)
    _register_nixl_buffers(context)
    context.logical_map_staging = torch.empty(
        state.logical_to_physical_map[0].shape,
        dtype=state.logical_to_physical_map.dtype,
        device="cpu",
        pin_memory=True,
    )
    context.logical_map_copy_done = torch.cuda.Event()
    map_pointer = state.logical_to_physical_map.data_ptr()
    assert context.logical_map_staging.is_pinned()
    delay = torch.ones((8192, 8192), dtype=torch.bfloat16, device=device)
    work = torch.empty_like(delay)
    first_map = torch.zeros((352, 2), dtype=torch.int64)
    second_map = torch.ones((352, 1), dtype=torch.int64)
    first_dst = torch.empty((352, 1024), dtype=torch.int64, device=device)
    second_dst = torch.empty_like(first_dst)
    torch.cuda.synchronize()
    for _ in range(16):
        torch.mm(delay, delay, out=work)
    _copy_logical_map(context, first_map, first_dst, torch)
    assert not context.logical_map_copy_done.query(), "map-copy delay was not observed"
    _copy_logical_map(context, second_map, second_dst, torch)
    context.logical_map_copy_done.synchronize()
    assert bool((first_dst[:, :2] == 0).all())
    assert bool((first_dst[:, 2:] == -1).all())
    assert bool((second_dst[:, :1] == 1).all())
    assert bool((second_dst[:, 1:] == -1).all())
    del delay, work, first_map, second_map, first_dst, second_dst
    pointers = [[w.data_ptr() for w in banks] for banks in weights]
    registered_count = len(communicator._registered_descs)
    assert registered_count == 2
    rearrange_expert_weights_inplace(
        initial,
        initial,
        weights,
        scratch,
        get_eplb_group().device_group,
        communicator,
        is_profile=True,
    )
    assert context.profiled and not context.p2p_active
    assert context.submitted_cycles == 0 and context.changed_layers == set()
    print(
        json.dumps(
            {"rank": rank, "phase": "warmup_done", "registered_pools": registered_count}
        ),
        flush=True,
    )

    ids = torch.arange(8, device=device).repeat(12, 1).long()
    padding = torch.tensor(
        [False] * 5 + [True] * 3 + [False] * 3 + [True], device=device
    )
    ids.masked_fill_(padding[:, None], -1)
    enabled = torch.tensor(True, device=device)

    def map_routes():
        return map_step5_eplb_routes(
            topk_ids=ids,
            expert_load_view=load[0],
            logical_to_physical_map=state.logical_to_physical_map[0],
            logical_replica_count=state.logical_replica_count[0],
            record_enabled=enabled,
            num_unpadded_tokens=None,
        )

    map_routes()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mapped = map_routes()

    class PlannedPlacement:
        def rebalance_experts(self, *args):
            return self.target.clone()

    placement = PlannedPlacement()
    owner.policy = placement
    owner.start_async_loop()
    assert owner.is_async and owner.async_worker is not None
    assert owner.async_worker.is_alive()
    current_cpu = initial_cpu
    steps = []
    for phase in range(3):
        if phase == 0:
            target = current_cpu.clone()
            target[:, 0], target[:, local] = (
                current_cpu[:, local].clone(),
                current_cpu[:, 0].clone(),
            )
        elif phase == 1:
            target = current_cpu.roll(local, dims=1)
        else:
            target = initial_cpu.clone()
        placement.target = target
        previous_cache = context.cached_placement
        owner.rearrange()
        deadline = time.monotonic() + 240
        count = 0
        while state.rebalanced:
            if time.monotonic() >= deadline:
                raise TimeoutError("async EPLB did not finish its layer cycle")
            graph.replay()
            owner.step(is_dummy=True)
            count += 1
            time.sleep(0.001)
        assert context.last_commit_event is not None
        context.last_commit_event.synchronize()
        assert context.logical_map_copy_done.query()
        assert context.cached_placement is not previous_cache
        assert torch.equal(context.cached_placement, target)
        assert context.cached_logical_maps.shape[:2] == (layers, 352)
        assert state.logical_to_physical_map.data_ptr() == map_pointer
        expected_maps, expected_counts = compute_logical_maps(target, 352)
        expected_maps = torch.nn.functional.pad(
            expected_maps, (0, 1024 - expected_maps.shape[-1]), value=-1
        )
        assert torch.equal(state.logical_to_physical_map.cpu(), expected_maps)
        assert torch.equal(state.logical_replica_count.cpu(), expected_counts)
        del expected_maps, expected_counts
        assert context.submitted_cycles == phase + 1
        assert context.changed_layers == set()
        assert owner.expert_rearrangement_step == 0
        for layer, banks in enumerate(weights):
            desired = target[layer, rank * local : (rank + 1) * local]
            for index, bank in enumerate(banks):
                actual = bank.cpu()
                if bank.dtype == torch.uint8:
                    expected = torch.full(
                        bank.shape, 127, dtype=bank.dtype, device="cpu"
                    )
                    expected[:, 0] = (112 + desired % 32).to(bank.dtype)
                    expected[:, 1] = (112 + desired // 32).to(bank.dtype)
                    expected[:, 2].fill_(112 + index)
                else:
                    expected = torch.full(
                        bank.shape, 1 / 64, dtype=bank.dtype, device="cpu"
                    )
                    expected[:, 0] = ((desired % 32 + 1) / 64).to(bank.dtype)
                    expected[:, 1] = ((desired // 32 + 1) / 64).to(bank.dtype)
                    expected[:, 2].fill_((index + 1) / 64)
                assert torch.equal(
                    actual.view(torch.uint8), expected.view(torch.uint8)
                ), (rank, phase, layer, index)
                del actual, expected
            assert [w.data_ptr() for w in banks] == pointers[layer]
        load.zero_()
        graph.replay()
        torch.cuda.synchronize()
        valid = ids >= 0
        assert torch.equal(state.physical_to_logical_map[0][mapped[valid]], ids[valid])
        assert bool((mapped[~valid] == -1).all())
        assert int(load[0].sum()) == 64
        steps.append(count)
        current_cpu = target
        print(
            json.dumps(
                {"rank": rank, "phase": "cycle_pass", "cycle": phase, "steps": count}
            ),
            flush=True,
        )
    assert owner.async_worker is not None and owner.async_worker.is_alive()
    result = dict(
        rank=rank,
        backend="nixl",
        redundant=redundant,
        completed_transfers=3,
        pinned_logical_map_source=True,
        batched_cpu_maps_valid=True,
        delayed_map_staging_reuse_valid=True,
        full_logical_map_padding_valid=True,
        graph_mapping_valid=True,
        sail_i64_mapping_valid=mapped.dtype == ids.dtype == torch.int64,
        plugin=vllm_sail.__file__,
        p2p_preflight=context.p2p_preflight,
        cycle_summaries=list(context.cycle_summaries),
        registered_pools=registered_count,
        layers=layers,
        local_experts=local,
        live_bytes=sum(
            w.numel() * w.element_size() for banks in weights for w in banks
        ),
        foreground_steps=steps,
        validation_scope="full-sized synthetic expert banks with injected placements, actual core async thread/pending/ack and mapping graph; not MegaMoE compute, default-policy performance or model accuracy",
    )
    (output / f"rank{rank}.json").write_text(json.dumps(result, indent=2))
    torch.distributed.barrier(group=get_ep_group().cpu_group)
    communicator.__del__()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument(
        "--backend", choices=("pynccl", "torch_nccl", "nixl"), required=True
    )
    parser.add_argument("--redundant", type=int, choices=(0, 32), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _worker(args.backend, args.redundant, args.output)
