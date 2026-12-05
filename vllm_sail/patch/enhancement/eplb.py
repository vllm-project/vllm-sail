# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from time import monotonic, monotonic_ns, sleep


@dataclass
class _Buffers:
    owner: object
    model_state: object
    buffers: dict
    changed_layers: set[int] = field(default_factory=set)
    profiled: bool = False
    p2p_preflight: list[dict] = field(default_factory=list)
    update_stream: object | None = None
    forward_done: object | None = None
    update_done: object | None = None
    p2p_active: bool = False
    phase_sequence: int = 0
    policy_attempts: int = 0
    policy_started_ns: int | None = None
    current_cycle: dict | None = None
    submitted_cycles: int = 0
    cycle_summaries: deque = field(default_factory=lambda: deque(maxlen=128))
    last_commit_event: object | None = None
    worker_error: BaseException | None = None
    logical_map_staging: object | None = None
    logical_map_copy_done: object | None = None
    logical_map_copy_pending: bool = False
    cached_placement: object | None = None
    cached_logical_maps: object | None = None
    cached_replica_count: object | None = None
    committing_layer: int | None = None


_logical_map_context = ContextVar("sail_step5_logical_map", default=None)
_readiness_context = ContextVar("sail_step5_readiness", default=None)


def map_step5_eplb_routes(
    topk_ids,
    expert_load_view,
    logical_to_physical_map,
    logical_replica_count,
    record_enabled,
    num_unpadded_tokens=None,
):
    import torch

    if topk_ids.dtype != torch.int64:
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            eplb_map_to_physical_and_record,
        )

        return eplb_map_to_physical_and_record(
            topk_ids=topk_ids,
            expert_load_view=expert_load_view,
            logical_to_physical_map=logical_to_physical_map,
            logical_replica_count=logical_replica_count,
            record_enabled=record_enabled,
            num_unpadded_tokens=num_unpadded_tokens,
        )
    numel = topk_ids.numel()
    if numel == 0:
        return topk_ids
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        _eplb_map_and_record_i32_kernel,
    )
    from vllm.triton_utils import triton

    assert expert_load_view.is_contiguous()
    output = torch.empty((numel,), device=topk_ids.device, dtype=topk_ids.dtype)
    _eplb_map_and_record_i32_kernel[(triton.cdiv(numel, 256),)](
        topk_ids.contiguous(),
        logical_replica_count.contiguous(),
        logical_to_physical_map.contiguous(),
        output,
        expert_load_view,
        record_enabled,
        num_unpadded_tokens,
        logical_replica_count.shape[0],
        logical_to_physical_map.shape[1],
        expert_load_view.shape[0],
        numel,
        topk_ids.shape[-1],
        HAS_NUM_UNPADDED=num_unpadded_tokens is not None,
        BLOCK_SIZE=256,
    )
    return output.reshape(topk_ids.shape)


def _copy_logical_map(context, src, dst, torch):
    assert dst.shape[-1] - src.shape[-1] >= 0
    if context.logical_map_copy_pending:
        _wait_event(
            context.logical_map_copy_done,
            _timeout(context),
            "logical-map staging reuse",
        )
    staging = context.logical_map_staging
    staging.fill_(-1)
    staging[..., : src.shape[-1]].copy_(src)
    stream = torch.cuda.current_stream()
    dst.copy_(staging, non_blocking=True)
    context.logical_map_copy_done.record(stream)
    context.logical_map_copy_pending = True


def _schema(weights):
    return tuple(
        (tuple(weight.shape), weight.dtype, weight.device) for weight in weights
    )


def _register_buffers(owner, model_state, empty_like):
    first = model_state.model.expert_weights[0]
    context = _Buffers(owner, model_state, {_schema(first): model_state.expert_buffer})
    for weights in model_state.model.expert_weights:
        schema = _schema(weights)
        if schema not in context.buffers:
            context.buffers[schema] = [empty_like(weight) for weight in weights]
    for buffers in context.buffers.values():
        for buffer in buffers:
            buffer._sail_step5_eplb = context
    model_state._sail_step5_eplb = context
    return context


def _register_nixl_buffers(context):
    state = context.model_state
    communicator = state.communicator
    for buffers in context.buffers.values():
        if buffers is state.expert_buffer:
            continue
        descriptors = communicator._nixl_wrapper.get_reg_descs(buffers)
        communicator._nixl_wrapper.register_memory(descriptors)
        communicator._registered_descs.append(descriptors)
    communicator._sail_step5_eplb = context


def _fence_nixl_stream(context, stream, torch):
    if context.update_done is None:
        context.update_done = torch.cuda.Event()
    context.update_done.record(stream)
    _wait_event(context.update_done, _timeout(context), "NIXL stream completion")


def _wait_nixl_transfers(context, communicator, handles):
    deadline = monotonic() + _timeout(context)
    pending = list(handles)
    while pending:
        remaining = []
        for handle in pending:
            status = communicator._nixl_wrapper.check_xfer_state(handle)
            if status == "PROC":
                remaining.append(handle)
            elif status != "DONE":
                raise RuntimeError(f"Step5 NIXL READ failed: {status}")
        if remaining and monotonic() >= deadline:
            raise TimeoutError("Step5 NIXL READ did not complete within its deadline")
        pending = remaining
        if pending:
            sleep(0.0005)


def _check_async_worker(owner):
    contexts = [
        context
        for state in owner.model_states.values()
        if (context := getattr(state, "_sail_step5_eplb", None)) is not None
        and getattr(state.communicator, "_sail_step5_eplb", None) is context
    ]
    if not contexts:
        return
    for context in contexts:
        if context.worker_error is not None:
            raise RuntimeError(
                "Step5 NIXL background worker failed"
            ) from context.worker_error
    thread = owner.async_worker
    if thread is not None and not thread.is_alive():
        raise RuntimeError("Step5 NIXL background worker exited unexpectedly")


def _select_buffers(weights, buffers):
    context = getattr(buffers[0], "_sail_step5_eplb", None)
    if context is None:
        return buffers
    return context.buffers[_schema(weights)]


def _clear_history(context, layers):
    state = context.model_state
    for layer in layers:
        if layer not in context.changed_layers:
            continue
        state.expert_load_window[:, layer].zero_()
        state.expert_load_pass[layer].zero_()
        state.expert_load_pass_buffer[layer].zero_()
        context.changed_layers.remove(layer)


def _finish_cycle(context):
    owner = context.owner
    if not any(state.rebalanced for state in owner.model_states.values()):
        owner.expert_rearrangement_step = 0


def _begin_transfer(context, layer, changed, changed_slots, rank):
    if layer == 0:
        context.current_cycle = dict(
            rank=rank,
            policy_started_ns=context.policy_started_ns,
            transfer_started_ns=monotonic_ns(),
            global_changed_layers=[],
            global_changed_slots=0,
            remote_received_bytes=0,
            local_copy_rows=0,
            transferred_layers=0,
        )
    cycle = context.current_cycle
    if cycle is not None and changed:
        cycle["global_changed_layers"].append(layer)
        cycle["global_changed_slots"] += changed_slots


def _record_transfer(context, weights, metadata):
    cycle = context.current_cycle
    if cycle is None:
        return
    row_bytes = sum(weight[0].numel() * weight.element_size() for weight in weights)
    cycle["remote_received_bytes"] += int(metadata.recv_count) * row_bytes
    cycle["local_copy_rows"] += sum(
        not unchanged and local
        for unchanged, local in zip(
            metadata.is_unchanged, metadata.is_received_locally, strict=True
        )
    )
    cycle["transferred_layers"] += 1


def _complete_cycle(context):
    cycle = context.current_cycle
    if cycle is None:
        return None
    assert cycle["transferred_layers"] == len(context.model_state.model.expert_weights)
    context.submitted_cycles += 1
    cycle.update(
        submitted_cycle=context.submitted_cycles,
        commit_enqueued_ns=monotonic_ns(),
        changed=bool(cycle["global_changed_layers"]),
        local_copy_rows=int(cycle["local_copy_rows"]),
    )
    context.cycle_summaries.append(cycle)
    context.current_cycle = None
    return cycle


def _wait_event(event, timeout, phase):
    deadline = monotonic() + timeout
    while not event.query():
        if monotonic() >= deadline:
            raise TimeoutError(f"Step5 P2P {phase} did not complete within {timeout}s")
        sleep(0.001)


def _timeout(context):
    return context.owner.parallel_config.cpu_distributed_timeout_seconds or 180


def _phase_gate(context, phase, torch):
    from vllm.distributed import get_eplb_group

    group = get_eplb_group().cpu_group
    torch.distributed.monitored_barrier(
        group=group, timeout=timedelta(seconds=_timeout(context)), wait_all_ranks=True
    )
    value = (context.policy_attempts, context.phase_sequence, phase)
    phases = [None] * group.size()
    torch.distributed.all_gather_object(phases, value, group=group)
    if any(item != value for item in phases):
        raise RuntimeError(f"Step5 P2P phase mismatch: {phases}")
    context.phase_sequence += 1


def _enter_p2p(context, communicator, torch):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Step5 P2P migration cannot run during graph capture")
    if context.update_stream is None:
        context.update_stream = torch.cuda.Stream()
        context.forward_done = torch.cuda.Event()
        context.update_done = torch.cuda.Event()
    communicator.set_stream(context.update_stream)
    context.forward_done.record(torch.cuda.current_stream())
    _wait_event(context.forward_done, _timeout(context), "forward quiescence")
    _phase_gate(context, "enter", torch)
    context.p2p_active = True


def _release_p2p(context, torch):
    context.forward_done.record(torch.cuda.current_stream())
    _wait_event(context.forward_done, _timeout(context), "maps publication")
    _phase_gate(context, "release", torch)
    context.p2p_active = False


def _preflight_p2p(context, communicator, torch):
    from vllm.distributed import get_eplb_group
    from vllm.distributed.eplb.eplb_utils import device_stream

    group = get_eplb_group().cpu_group
    with device_stream(context.update_stream):
        for buffers in context.buffers.values():
            sources = [torch.zeros_like(buffer) for buffer in buffers]
            payload_bytes = sum(
                source.numel() * source.element_size() for source in sources
            )
            for offset in range(1, group.size()):
                communicator.add_send(
                    sources, (group.rank() + offset) % group.size(), expert_id=0
                )
                communicator.add_recv(
                    buffers, (group.rank() - offset) % group.size(), expert_id=0
                )
                communicator.execute()
                context.update_done.record(context.update_stream)
                _wait_event(context.update_done, _timeout(context), "P2P warmup")
            context.p2p_preflight.append(
                dict(
                    group_size=group.size(),
                    payload_bytes=payload_bytes,
                    sent_bytes=payload_bytes * (group.size() - 1),
                    received_bytes=payload_bytes * (group.size() - 1),
                )
            )
    context.profiled = True


def _preflight_nixl(context, communicator, torch, move_to_buffer):
    import numpy as np
    from vllm.distributed import get_eplb_group

    group = get_eplb_group().cpu_group
    _fence_nixl_stream(context, torch.cuda.current_stream(), torch)
    if context.update_stream is None:
        context.update_stream = torch.cuda.Stream()
    communicator.set_stream(context.update_stream)
    seen = set()
    state = context.model_state
    for layer, weights in enumerate(state.model.expert_weights):
        schema = _schema(weights)
        if schema in seen:
            continue
        seen.add(schema)
        buffers = context.buffers[schema]
        old_indices = state.physical_to_logical_map[layer].cpu().numpy()
        rows = weights[0].shape[0]
        row_bytes = sum(w[0].numel() * w.element_size() for w in weights)
        received_bytes = 0
        for offset in range(1, group.size()):
            result = move_to_buffer(
                num_local_experts=rows,
                old_indices=old_indices,
                new_indices=np.roll(old_indices, offset * rows),
                expert_weights=weights,
                expert_weights_buffers=buffers,
                stream=context.update_stream,
                ep_rank=group.rank(),
                communicator=communicator,
                layer_idx=layer,
            )
            _fence_nixl_stream(context, context.update_stream, torch)
            received_bytes += int(result.recv_count) * row_bytes
        context.p2p_preflight.append(
            dict(
                backend="nixl",
                group_size=group.size(),
                layer=layer,
                payload_bytes=rows * row_bytes,
                received_bytes=received_bytes,
            )
        )
    context.profiled = True


_installed = False


def install():
    global _installed
    if _installed:
        return
    from vllm.platforms import current_platform

    if not current_platform.is_ppu():
        return
    import json
    from inspect import signature

    import numpy as np
    import torch
    from vllm.distributed import get_eplb_group
    from vllm.distributed.eplb import (
        async_worker,
        eplb_communicator,
        eplb_state,
        rebalance_execute,
    )
    from vllm.v1.worker import gpu_model_runner

    from vllm_sail.models.step5.mega_moe import PPUStep5EplbMegaMoE
    from vllm_sail.patch.utils import patch

    metadata = dict(
        reason="Step5 EPLB needs mixed scratch, placement history and batched CPU/pinned map commits.",
        affected_versions=">=0.33.0,<0.34.0",
        remove_when="EplbState supports mixed scratch, interval restarts and batched/pinned map commits.",
    )

    def emit_cycle(context):
        summary = _complete_cycle(context)
        if summary is None:
            return
        if context.last_commit_event is None:
            context.last_commit_event = torch.cuda.Event()
        context.last_commit_event.record()
        eplb_state.logger.info("SAIL Step5 EPLB cycle: %s", json.dumps(summary))

    original_policy = eplb_state.EplbState.rearrange

    @patch(eplb_state.__name__, "EplbState.rearrange", **metadata)
    def _policy(self, is_profile=False, rank_mapping=None, use_last_expert_load=False):
        if not is_profile:
            for state in self.model_states.values():
                context = getattr(state, "_sail_step5_eplb", None)
                if context is not None:
                    context.policy_attempts += 1
                    context.policy_started_ns = monotonic_ns()
        result = original_policy(self, is_profile, rank_mapping, use_last_expert_load)
        for state in self.model_states.values():
            context = getattr(state, "_sail_step5_eplb", None)
            if context is not None and context.p2p_active:
                _release_p2p(context, torch)
        return result

    original_maps = eplb_state.compute_logical_maps
    original_rebalance = async_worker.run_rebalance_experts

    @patch(async_worker.__name__, "run_rebalance_experts", **metadata)
    def _rebalance_and_cache(
        model_state, eplb_state, physical_to_logical_map_cpu, stream
    ):
        placement = original_rebalance(
            model_state, eplb_state, physical_to_logical_map_cpu, stream
        )
        context = getattr(model_state, "_sail_step5_eplb", None)
        if (
            context is not None
            and context.owner.is_async
            and getattr(model_state.communicator, "_sail_step5_eplb", None) is context
        ):
            snapshot = placement.clone()
            logical, counts = original_maps(
                snapshot, model_state.logical_to_physical_map.shape[1]
            )
            context.cached_placement = snapshot
            context.cached_logical_maps = logical
            context.cached_replica_count = counts
        return placement

    @patch(eplb_state.__name__, "compute_logical_maps", **metadata)
    def _cached_maps(physical_to_logical_map, num_logical_experts):
        context = _logical_map_context.get()
        if context is None:
            return original_maps(physical_to_logical_map, num_logical_experts)
        layer = context.committing_layer
        placement = context.cached_placement
        if (
            placement is None
            or context.cached_logical_maps is None
            or context.cached_replica_count is None
            or layer is None
            or not 0 <= layer < placement.shape[0]
            or num_logical_experts
            != context.model_state.logical_to_physical_map.shape[1]
            or not torch.equal(placement[layer], physical_to_logical_map)
        ):
            raise RuntimeError(
                "Step5 cached logical maps do not match the pending layer"
            )
        return context.cached_logical_maps[layer], context.cached_replica_count[layer]

    original_add = eplb_state.EplbState.add_model

    @patch(eplb_state.__name__, "EplbState.add_model", **metadata)
    def _add_model(self, model, model_config, model_name=None):
        result = original_add(self, model, model_config, model_name)
        if any(isinstance(layer, PPUStep5EplbMegaMoE) for layer in model.moe_layers):
            state = self.model_states[model_config.compute_hash()]
            context = _register_buffers(self, state, torch.empty_like)
            if self.parallel_config.eplb_config.communicator == "nixl":
                _register_nixl_buffers(context)
                if self.is_async:
                    template = state.logical_to_physical_map[0]
                    context.logical_map_staging = torch.empty(
                        template.shape,
                        dtype=template.dtype,
                        device="cpu",
                        pin_memory=True,
                    )
                    context.logical_map_copy_done = torch.cuda.Event()
        return result

    original_transfer = rebalance_execute.move_to_buffer
    transfer_signature = signature(original_transfer)

    @patch(rebalance_execute.__name__, "move_to_buffer", **metadata)
    def _transfer(*args, **kwargs):
        bound = transfer_signature.bind(*args, **kwargs)
        inputs = bound.arguments
        buffers = inputs["expert_weights_buffers"]
        context = getattr(buffers[0], "_sail_step5_eplb", None)
        nixl = (
            context is not None
            and getattr(inputs["communicator"], "_sail_step5_eplb", None) is context
        )
        if nixl:
            _fence_nixl_stream(context, inputs["stream"], torch)
        if context is not None:
            layer = inputs.get("layer_idx", 0)
            changed = not np.array_equal(inputs["old_indices"], inputs["new_indices"])
            if changed:
                context.changed_layers.add(layer)
            _begin_transfer(
                context,
                layer,
                changed,
                int(np.count_nonzero(inputs["old_indices"] != inputs["new_indices"])),
                inputs["ep_rank"],
            )
            inputs["expert_weights_buffers"] = _select_buffers(
                inputs["expert_weights"], buffers
            )
        result = original_transfer(*bound.args, **bound.kwargs)
        if nixl:
            _fence_nixl_stream(context, inputs["stream"], torch)
        if context is not None:
            _record_transfer(context, inputs["expert_weights"], result)
        return result

    original_copy = rebalance_execute.move_from_buffer
    copy_signature = signature(original_copy)

    @patch(rebalance_execute.__name__, "move_from_buffer", **metadata)
    def _copy_back(*args, **kwargs):
        bound = copy_signature.bind(*args, **kwargs)
        inputs = bound.arguments
        buffers = inputs["expert_weights_buffers"]
        context = getattr(buffers[0], "_sail_step5_eplb", None)
        inputs["expert_weights_buffers"] = _select_buffers(
            inputs["expert_weights"], buffers
        )
        if context is not None and context.p2p_active:
            context.update_done.record(context.update_stream)
            _wait_event(context.update_done, _timeout(context), "layer transfer")
        return original_copy(*bound.args, **bound.kwargs)

    patch(eplb_state.__name__, "move_from_buffer", **metadata)(_copy_back)

    original_commit = eplb_state._commit_eplb_maps

    @patch(eplb_state.__name__, "_commit_eplb_maps", **metadata)
    def _commit(model_state, new_physical_to_logical_map):
        context = getattr(model_state, "_sail_step5_eplb", None)
        if context is not None and context.p2p_active:
            context.update_done.wait(torch.cuda.current_stream())
        result = original_commit(model_state, new_physical_to_logical_map)
        if context is not None:
            _clear_history(context, tuple(context.changed_layers))
            emit_cycle(context)
        return result

    original_pad = eplb_state._pad_out_tensor

    @patch(eplb_state.__name__, "_pad_out_tensor", **metadata)
    def _pad(src, dst):
        context = _logical_map_context.get()
        if context is None:
            return original_pad(src, dst)
        return _copy_logical_map(context, src, dst, torch)

    original_layer_commit = eplb_state._commit_eplb_maps_for_layer

    @patch(eplb_state.__name__, "_commit_eplb_maps_for_layer", **metadata)
    def _commit_layer(model_state, new_physical_to_logical_map, layer):
        context = getattr(model_state, "_sail_step5_eplb", None)
        active = (
            context is not None
            and context.owner.is_async
            and getattr(model_state.communicator, "_sail_step5_eplb", None) is context
        )
        previous_layer = context.committing_layer if active else None
        if active:
            context.committing_layer = layer
        token = _logical_map_context.set(context if active else None)
        try:
            result = original_layer_commit(
                model_state, new_physical_to_logical_map, layer
            )
        finally:
            _logical_map_context.reset(token)
            if active:
                context.committing_layer = previous_layer
        if context is not None:
            _clear_history(context, (layer,))
        return result

    original_workspace = eplb_state._move_to_workspace

    @patch(eplb_state.__name__, "_move_to_workspace", **metadata)
    def _workspace(model_state, ep_rank):
        result = original_workspace(model_state, ep_rank)
        context = getattr(model_state, "_sail_step5_eplb", None)
        if context is not None:
            _finish_cycle(context)
            if not model_state.rebalanced:
                emit_cycle(context)
        return result

    original_profile = rebalance_execute.rearrange_expert_weights_inplace
    profile_signature = signature(original_profile)

    @patch(rebalance_execute.__name__, "rearrange_expert_weights_inplace", **metadata)
    def _profile(*args, **kwargs):
        bound = profile_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = bound.arguments
        buffers = inputs["expert_buffer"]
        context = getattr(buffers[0], "_sail_step5_eplb", None)
        if context is None:
            return original_profile(*args, **kwargs)
        if inputs["is_profile"] and context.profiled:
            return None
        if inputs["rank_mapping"] is not None:
            raise ValueError("Step5 P2P migration requires fixed EP membership")
        config = context.owner.parallel_config.eplb_config
        if config.use_async and config.communicator == "nixl":
            if not inputs["is_profile"]:
                raise ValueError("Step5 NIXL migration requires the core async worker")
            _preflight_nixl(context, inputs["communicator"], torch, original_transfer)
            return None
        if config.use_async or config.communicator not in ("pynccl", "torch_nccl"):
            raise ValueError("Step5 migration requires synchronous device P2P")
        _enter_p2p(context, inputs["communicator"], torch)
        if not context.profiled:
            _preflight_p2p(context, inputs["communicator"], torch)
        if inputs["is_profile"]:
            return None
        from vllm.distributed.eplb.eplb_utils import device_stream

        with device_stream(context.update_stream):
            result = original_profile(*bound.args, **bound.kwargs)
            context.update_done.record(context.update_stream)
        return result

    patch(eplb_state.__name__, "rearrange_expert_weights_inplace", **metadata)(_profile)

    original_nixl_wait = eplb_communicator.NixlEplbCommunicator._wait_for_all_transfers

    @patch(
        eplb_communicator.__name__,
        "NixlEplbCommunicator._wait_for_all_transfers",
        **metadata,
    )
    def _nixl_wait(self, handles):
        context = getattr(self, "_sail_step5_eplb", None)
        if context is None:
            return original_nixl_wait(self, handles)
        return _wait_nixl_transfers(context, self, handles)

    original_nixl_barrier = eplb_communicator.NixlEplbCommunicator._post_read_barrier

    @patch(
        eplb_communicator.__name__,
        "NixlEplbCommunicator._post_read_barrier",
        **metadata,
    )
    def _nixl_barrier(self):
        context = getattr(self, "_sail_step5_eplb", None)
        if context is None:
            return original_nixl_barrier(self)
        token = torch.zeros(1, dtype=torch.int32, device="cpu")
        work = torch.distributed.all_reduce(token, group=self._cpu_group, async_op=True)
        if not work.wait(timeout=timedelta(seconds=_timeout(context))):
            raise TimeoutError("Step5 NIXL post-READ barrier did not complete")

    original_async_loop = async_worker.transfer_run_periodically

    @patch(async_worker.__name__, "transfer_run_periodically", **metadata)
    def _async_loop(state, stream, is_profile=False):
        try:
            return original_async_loop(state, stream, is_profile)
        except Exception as error:
            for model in state.model_states.values():
                context = getattr(model, "_sail_step5_eplb", None)
                if (
                    context is not None
                    and getattr(model.communicator, "_sail_step5_eplb", None) is context
                ):
                    context.worker_error = error
            raise

    original_step = eplb_state.EplbState.step

    @patch(eplb_state.__name__, "EplbState.step", **metadata)
    def _step(self, is_dummy=False, is_profile=False, log_stats=False):
        _check_async_worker(self)
        selected = None
        if (
            not is_profile
            and self.is_async
            and len(self.model_states) == 1
            and self.parallel_config.eplb_config.communicator == "nixl"
        ):
            model = next(iter(self.model_states.values()))
            context = getattr(model, "_sail_step5_eplb", None)
            if (
                context is not None
                and context.owner is self
                and getattr(model.communicator, "_sail_step5_eplb", None) is context
            ):
                selected = (self, model)
        token = _readiness_context.set(selected)
        try:
            return original_step(self, is_dummy, is_profile, log_stats)
        finally:
            _readiness_context.reset(token)

    original_ready = eplb_state.EplbState._all_ranks_result_ready

    @patch(eplb_state.__name__, "EplbState._all_ranks_result_ready", **metadata)
    def _ready(self, model_state):
        selected = _readiness_context.get()
        if (
            selected is not None
            and selected[0] is self
            and selected[1] is model_state
            and self.expert_rearrangement_step % 2
        ):
            return False
        return original_ready(self, model_state)

    original_drain = eplb_state.EplbState.drain_async

    @patch(eplb_state.__name__, "EplbState.drain_async", **metadata)
    def _drain(self):
        # Drain does not advance the step counter.
        token = _readiness_context.set(None)
        try:
            return original_drain(self)
        finally:
            _readiness_context.reset(token)

    original_forward = eplb_state.EplbState.prepare_forward

    @patch(eplb_state.__name__, "EplbState.prepare_forward", **metadata)
    def _prepare_forward(self, model_config, num_unpadded_tokens, ubatch_slices=None):
        _check_async_worker(self)
        return original_forward(self, model_config, num_unpadded_tokens, ubatch_slices)

    original_dummy = gpu_model_runner.GPUModelRunner._dummy_run

    @patch(gpu_model_runner.__name__, "GPUModelRunner._dummy_run", **metadata)
    def _dummy_run(self, *args, **kwargs):
        if self.eplb_state is not None:
            _check_async_worker(self.eplb_state)
        return original_dummy(self, *args, **kwargs)

    _installed = True
