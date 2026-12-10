# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.support.modules import load_patch
from tests.support.source import PACKAGE_ROOT, function


class Tensor:
    def __init__(self, data):
        self.data = np.asarray(data)
        self.shape = self.data.shape
        self.dtype = self.data.dtype
        self.device = "cpu"
        self.pinned = False
        self.copies = []

    def __getitem__(self, index):
        result = Tensor(self.data[index])
        result.pinned = self.pinned
        return result

    def fill_(self, value):
        self.data.fill(value)
        return self

    def is_pinned(self):
        return self.pinned

    def zero_(self):
        self.data.fill(0)

    def copy_(self, source, non_blocking=False):
        self.copies.append((source, non_blocking))
        self.data[...] = source.data
        return self

    def numel(self):
        return self.data.size

    def element_size(self):
        return self.data.itemsize

    def clone(self):
        return Tensor(self.data.copy())

    def cpu(self):
        return self

    def numpy(self):
        return self.data


def empty_like(tensor):
    return Tensor(np.empty_like(tensor.data))


def patch_module():
    path = "vllm_sail/patch/enhancement/eplb.py"
    assert (PACKAGE_ROOT / path).is_file(), "Step5 EPLB lifecycle adaptation is missing"
    return load_patch(path)


def model_state():
    mxfp4 = [Tensor(np.array([[1, 2], [3, 4]], dtype=np.uint8)) for _ in range(4)]
    bf16 = [
        Tensor(np.array([[11, 12, 13], [21, 22, 23]], dtype=np.float16))
        for _ in range(2)
    ]
    return NS(
        model=NS(
            expert_weights=[
                mxfp4,
                bf16,
                [
                    Tensor(np.array([[101, 102], [103, 104]], dtype=np.uint8))
                    for _ in range(4)
                ],
            ]
        ),
        expert_buffer=[empty_like(weight) for weight in mxfp4],
        expert_load_window=Tensor(np.ones((3, 3, 2), dtype=np.int32)),
        expert_load_pass=Tensor(np.ones((3, 2), dtype=np.int32)),
        expert_load_pass_buffer=Tensor(np.ones((3, 2), dtype=np.int32)),
        logical_to_physical_map=Tensor(np.full((3, 352, 1024), -1, dtype=np.int64)),
        rebalanced=False,
    )


class MappingIds(Tensor):
    def is_contiguous(self):
        return self.data.flags.c_contiguous

    def contiguous(self):
        return (
            self
            if self.data.flags.c_contiguous
            else MappingIds(np.ascontiguousarray(self.data))
        )

    def reshape(self, shape):
        return MappingIds(self.data.reshape(shape))

    def to(self, *args, **kwargs):
        raise AssertionError("i64 mapping input must not be cast")


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("has_unpadded", [False, True])
def test_step5_i64_mapping_uses_original_kernel_without_cast(
    monkeypatch, strided, has_unpadded
):
    import sys

    patch = patch_module()
    values = np.arange(32, dtype=np.int64).reshape(2, 16)
    ids = MappingIds(values[:, ::2] if strided else values.copy())
    mapping = MappingIds(np.zeros((352, 1024), dtype=np.int64))
    replicas = MappingIds(np.ones(352, dtype=np.int64))
    loads = MappingIds(np.zeros(384, dtype=np.int32))
    flag = object()
    unpadded = object() if has_unpadded else None
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args, kwargs))
                args[3].data.fill(7)

            return launch

    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(
            int64=np.dtype("int64"),
            empty=lambda shape, device, dtype: MappingIds(np.empty(shape, dtype=dtype)),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.router.base_router",
        NS(
            _eplb_map_and_record_i32_kernel=Kernel(),
            eplb_map_to_physical_and_record=lambda **kwargs: pytest.fail(
                "i64 took the casting wrapper"
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.triton_utils",
        NS(triton=NS(cdiv=lambda n, d: (n + d - 1) // d)),
    )
    output = patch.map_step5_eplb_routes(ids, loads, mapping, replicas, flag, unpadded)
    assert output.shape == ids.shape and output.dtype == ids.dtype
    assert len(calls) == 1
    grid, args, options = calls[0]
    np.testing.assert_array_equal(args[0].data, ids.data)
    assert args[0].data.flags.c_contiguous
    if not strided:
        assert args[0] is ids
    assert args[1] is replicas and args[2] is mapping
    assert args[4] is loads and args[5] is flag and args[6] is unpadded
    assert args[7:] == (352, 1024, 384, ids.numel(), ids.shape[-1])
    assert grid == (1,) and options == {
        "HAS_NUM_UNPADDED": has_unpadded,
        "BLOCK_SIZE": 256,
    }


def test_step5_i64_mapping_empty_keeps_input_identity(monkeypatch):
    import sys

    patch = patch_module()
    monkeypatch.setitem(sys.modules, "torch", NS(int64=np.dtype("int64")))
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.router.base_router",
        NS(eplb_map_to_physical_and_record=None),
    )
    ids = MappingIds(np.empty((0, 8), dtype=np.int64))
    assert patch.map_step5_eplb_routes(ids, None, None, None, None) is ids


@pytest.mark.parametrize("dtype", [np.int32, np.int16])
def test_step5_mapping_other_dtypes_delegate_original_helper(monkeypatch, dtype):
    import sys

    patch = patch_module()
    calls = []
    result = object()
    monkeypatch.setitem(sys.modules, "torch", NS(int64=np.dtype("int64")))
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.router.base_router",
        NS(
            eplb_map_to_physical_and_record=lambda **kwargs: calls.append(kwargs)
            or result
        ),
    )
    ids = MappingIds(np.zeros((2, 8), dtype=dtype))
    values = [object() for _ in range(5)]
    assert patch.map_step5_eplb_routes(ids, *values) is result
    assert calls == [
        dict(
            zip(
                (
                    "topk_ids",
                    "expert_load_view",
                    "logical_to_physical_map",
                    "logical_replica_count",
                    "record_enabled",
                    "num_unpadded_tokens",
                ),
                [ids, *values],
                strict=True,
            )
        )
    ]


def test_mixed_schema_buffers_survive_core_list_copy_without_reallocating():
    patch = patch_module()
    state = model_state()
    owner = NS(model_states={"target": state})
    context = patch._register_buffers(owner, state, empty_like)
    copied = list(state.expert_buffer)
    first = patch._select_buffers(state.model.expert_weights[0], copied)
    tail = patch._select_buffers(state.model.expert_weights[1], copied)
    last = patch._select_buffers(state.model.expert_weights[2], copied)
    assert len(context.buffers) == 2
    assert len(first) == 4 and len(tail) == 2
    assert first is last and first[0] is state.expert_buffer[0]
    assert tail[0].shape == (2, 3) and tail[0].dtype == np.float16
    assert patch._select_buffers(state.model.expert_weights[1], list(tail)) is tail
    np.testing.assert_array_equal(
        state.model.expert_weights[1][0].data, [[11, 12, 13], [21, 22, 23]]
    )


def test_commit_history_is_cleared_by_global_layer_change_not_local_weights():
    patch = patch_module()
    state = model_state()
    context = patch._register_buffers(
        NS(model_states={"target": state}), state, empty_like
    )
    context.changed_layers.update((0, 2))
    window = state.expert_load_window
    patch._clear_history(context, (0, 2))
    assert state.expert_load_window is window
    np.testing.assert_array_equal(window.data[:, 0], np.zeros((3, 2), dtype=np.int32))
    np.testing.assert_array_equal(window.data[:, 1], np.ones((3, 2), dtype=np.int32))
    np.testing.assert_array_equal(window.data[:, 2], np.zeros((3, 2), dtype=np.int32))
    np.testing.assert_array_equal(state.expert_load_pass.data[0], [0, 0])
    np.testing.assert_array_equal(state.expert_load_pass_buffer.data[2], [0, 0])
    assert context.changed_layers == set()


def test_final_commit_restarts_owner_interval_only_after_all_models_finish():
    patch = patch_module()
    state = model_state()
    state.rebalanced = True
    owner = NS(model_states={"target": state}, expert_rearrangement_step=999)
    context = patch._register_buffers(owner, state, empty_like)
    patch._finish_cycle(context)
    assert owner.expert_rearrangement_step == 999
    state.rebalanced = False
    patch._finish_cycle(context)
    assert owner.expert_rearrangement_step == 0


def test_unregistered_buffers_leave_other_models_unchanged():
    patch = patch_module()
    state = model_state()
    assert (
        patch._select_buffers(state.model.expert_weights[1], state.expert_buffer)
        is state.expert_buffer
    )


@pytest.fixture
def lifecycle(modules, upstream_source_root):
    from contextlib import nullcontext
    from dataclasses import dataclass

    events = []
    group = NS(size=lambda: 2, rank=lambda: 0)
    model = model_state()
    marker = type("Step5EplbWrapper", (), {})
    model.model.moe_layers = [marker()]
    model.model.num_moe_layers = 3
    execution = modules(
        "vllm.distributed.eplb.rebalance_execute",
        np=np,
        device_stream=lambda stream: nullcontext(),
    )
    path = upstream_source_root / "vllm/distributed/eplb/rebalance_execute.py"
    raw_metadata = function(path, "TransferMetadata", {"np": np, "__name__": __name__})
    execution.TransferMetadata = dataclass(raw_metadata)
    for name in (
        "get_ep_ranks_with_experts_batch",
        "move_to_buffer",
        "move_from_buffer",
    ):
        function(path, name, execution.__dict__)

    def profile(
        old_global_expert_indices,
        new_global_expert_indices,
        expert_weights,
        expert_buffer,
        ep_group,
        communicator,
        is_profile=False,
        rank_mapping=None,
    ):
        assert is_profile
        events.append(("profile", ep_group, len(expert_weights[0])))

    execution.rearrange_expert_weights_inplace = profile

    saved_model_state = model

    class State:
        def __init__(self):
            self.model_states = {}
            self.expert_rearrangement_step = 999
            self.parallel_config = NS(
                eplb_config=NS(communicator="torch_nccl", use_async=False),
                cpu_distributed_timeout_seconds=1,
            )
            self.async_worker = None
            self.is_async = False
            self.policy_result = Tensor(np.tile(np.arange(4), (3, 1)))

        def step(self, is_dummy=False, is_profile=False, log_stats=False):
            events.append("step")
            if hasattr(self, "step_body"):
                return self.step_body(is_dummy, is_profile, log_stats)

        def _all_ranks_result_ready(self, model):
            events.append(("native_ready", self.expert_rearrangement_step))
            return getattr(self, "readiness_result", True)

        def drain_async(self):
            model = next(iter(self.model_states.values()))
            return tuple(self._all_ranks_result_ready(model) for _ in range(3))

        def prepare_forward(
            self, model_config, num_unpadded_tokens, ubatch_slices=None
        ):
            events.append("forward")

        def add_model(self, model, model_config, model_name=None):
            saved_model_state.model = model
            self.model_states[model_config.compute_hash()] = saved_model_state
            self.is_async = self.parallel_config.eplb_config.use_async

        def rearrange(
            self, is_profile=False, rank_mapping=None, use_last_expert_load=False
        ):
            return None

    original_copy = execution.move_from_buffer

    def record_copy(
        expert_weights, expert_weights_buffers, transfer_metadata, new_indices, ep_rank
    ):
        result = original_copy(
            expert_weights,
            expert_weights_buffers,
            transfer_metadata,
            new_indices,
            ep_rank,
        )
        events.append("weights")
        return result

    execution.move_from_buffer = record_copy

    def commit(model_state, new_physical_to_logical_map):
        events.append("maps")

    def commit_layer(model_state, new_physical_to_logical_map, layer):
        events.append("maps")
        if hasattr(model_state, "layer_checks"):
            model_state.layer_checks.append(
                getattr(model_state._sail_step5_eplb, "committing_layer", None)
            )
        if hasattr(model_state, "new_logical"):
            state_module._pad_out_tensor(
                model_state.new_logical, model_state.logical_to_physical_map[layer]
            )
        if getattr(model_state, "commit_error", None) is not None:
            raise model_state.commit_error

    literal_maps = Tensor(np.full((3, 352, 1), -1, dtype=np.int64))
    literal_maps.data[:, :4, 0] = [0, 1, 2, 3]
    literal_counts = Tensor(np.zeros((3, 352), dtype=np.int64))
    literal_counts.data[:, :4] = 1

    def compute_maps(placement, num_logical):
        events.append(("original_maps", placement.shape, num_logical))
        return literal_maps, literal_counts

    state_module = modules(
        "vllm.distributed.eplb.eplb_state",
        EplbState=State,
        move_from_buffer=execution.move_from_buffer,
        rearrange_expert_weights_inplace=profile,
        _commit_eplb_maps=commit,
        _commit_eplb_maps_for_layer=commit_layer,
        compute_logical_maps=compute_maps,
        logger=NS(info=lambda *args: None),
    )

    function(
        upstream_source_root / "vllm/distributed/eplb/eplb_state.py",
        "_move_to_workspace",
        state_module.__dict__,
    )
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    modules(
        "vllm.distributed",
        get_eplb_group=lambda: NS(device_group=group, cpu_group=group),
    )

    def empty(shape, *, dtype, device, pin_memory):
        assert device == "cpu" and pin_memory
        tensor = Tensor(np.empty(shape, dtype=dtype))
        tensor.pinned = True
        return tensor

    torch = modules(
        "torch",
        equal=lambda left, right: np.array_equal(left.data, right.data),
        empty=empty,
        empty_like=empty_like,
        zeros_like=lambda t: Tensor(np.zeros_like(t.data)),
        accelerator=NS(synchronize=lambda: None),
        cuda=NS(
            Event=lambda: NS(record=lambda stream=None: None, query=lambda: True),
            Stream=lambda: object(),
            current_stream=lambda: object(),
        ),
        distributed=NS(barrier=lambda *, group: events.append(("barrier", group))),
    )

    torch.nn = NS(
        functional=NS(
            pad=lambda src, padding, value: Tensor(
                np.pad(src.data, ((0, 0), (0, padding[1])), constant_values=value)
            )
        )
    )
    state_module.torch = torch
    state_module.gpu_sync_allowed = nullcontext
    function(
        upstream_source_root / "vllm/distributed/eplb/eplb_state.py",
        "_pad_out_tensor",
        state_module.__dict__,
    )

    class NixlCommunicator:
        def __init__(self):
            self.registrations = [tuple(saved_model_state.expert_buffer)]
            self._registered_descs = list(self.registrations)
            self._nixl_wrapper = NS(
                get_reg_descs=lambda tensors: tuple(tensors),
                register_memory=lambda descriptors: self.registrations.append(
                    descriptors
                ),
                check_xfer_state=lambda handle: "DONE",
            )

        def set_stream(self, stream):
            self.stream = stream

        def set_transfer_context(self, old_indices, layer_idx):
            self.layer = layer_idx

        def add_send(self, tensors, peer, expert_id):
            pass

        def add_recv(self, tensors, peer, expert_id):
            events.append(("READ", self.layer, len(tensors)))
            for tensor in tensors:
                tensor.zero_()

        def _wait_for_all_transfers(self, handles):
            pass

        def _post_read_barrier(self):
            pass

        def execute(self):
            self._wait_for_all_transfers([])
            events.append("execute")

    communicator_module = modules(
        "vllm.distributed.eplb.eplb_communicator", NixlEplbCommunicator=NixlCommunicator
    )

    def async_loop(state, stream, is_profile=False):
        if getattr(state, "loop_error", None) is not None:
            raise state.loop_error

    def rebalance(model_state, eplb_state, physical_to_logical_map_cpu, stream):
        return eplb_state.policy_result

    async_module = modules(
        "vllm.distributed.eplb.async_worker",
        transfer_run_periodically=async_loop,
        run_rebalance_experts=rebalance,
    )

    class Runner:
        def _dummy_run(self, *args, **kwargs):
            events.append("dummy_forward")

    runner_module = modules("vllm.v1.worker.gpu_model_runner", GPUModelRunner=Runner)

    class NewRunner:
        def _dummy_run(self, *args, **kwargs):
            events.append("dummy_forward")

    new_runner_module = modules(
        "vllm.v1.worker.gpu.model_runner", GPUModelRunner=NewRunner
    )
    model.communicator = NS()
    modules("vllm_sail.models.step5.mega_moe", PPUStep5EplbMegaMoE=marker)
    patch = patch_module()
    owner = State()

    def prepare():
        install = getattr(patch, "install", None)
        assert callable(install), "Step5 EPLB runtime patch installation is missing"
        install()
        install()
        owner.add_model(model.model, NS(compute_hash=lambda: "target"))

    return NS(
        patch=patch,
        owner=owner,
        model=model,
        execution=execution,
        state=state_module,
        events=events,
        group=group,
        async_module=async_module,
        runner_module=runner_module,
        new_runner_module=new_runner_module,
        communicator_module=communicator_module,
        prepare=prepare,
    )


@pytest.mark.upstream_source
def test_registered_mixed_schema_local_transfer_reuses_core_executor(lifecycle):
    h = lifecycle
    h.prepare()
    old, new = np.array([0, 1]), np.array([1, 0])
    communicator = NS(set_transfer_context=lambda *args: None, execute=lambda: None)
    for layer in (0, 1, 2):
        weights = h.model.model.expert_weights[layer]
        before = [weight.data.copy() for weight in weights]
        metadata = h.execution.move_to_buffer(
            num_local_experts=2,
            old_indices=old,
            new_indices=new,
            expert_weights=weights,
            expert_weights_buffers=list(h.model.expert_buffer),
            stream=None,
            ep_rank=0,
            communicator=communicator,
            layer_idx=layer,
        )
        h.execution.move_from_buffer(
            weights, list(h.model.expert_buffer), metadata, new, 0
        )
        for weight, reference in zip(weights, before, strict=True):
            np.testing.assert_array_equal(weight.data, reference[::-1])
    h.state._commit_eplb_maps(h.model, None)
    np.testing.assert_array_equal(h.model.expert_load_window.data, np.zeros((3, 3, 2)))
    assert h.model._sail_step5_eplb.changed_layers == set()


@pytest.mark.upstream_source
def test_async_copyback_commits_history_then_ack_and_restarts_interval(lifecycle):
    h = lifecycle
    h.prepare()
    old, new = np.array([0, 1]), np.array([1, 0])
    weights = h.model.model.expert_weights[2]
    metadata = h.execution.move_to_buffer(
        num_local_experts=2,
        old_indices=old,
        new_indices=new,
        expert_weights=weights,
        expert_weights_buffers=h.model.expert_buffer,
        stream=None,
        ep_rank=0,
        communicator=NS(set_transfer_context=lambda *args: None, execute=lambda: None),
        layer_idx=2,
    )
    h.model.pending_result = NS(
        layer_idx=2,
        transfer_metadata=metadata,
        new_physical_to_logical_map=Tensor(new),
        consumed_event=NS(record=lambda: h.events.append("ack")),
    )
    h.model.rebalanced = True
    h.state._move_to_workspace(h.model, 0)
    np.testing.assert_array_equal(weights[0].data, [[103, 104], [101, 102]])
    assert h.events == ["weights", "maps", "ack"]
    assert h.owner.expert_rearrangement_step == 0
    np.testing.assert_array_equal(
        h.model.expert_load_window.data[:, 2], np.zeros((3, 2))
    )


@pytest.mark.upstream_source
def test_nonfinal_async_layer_does_not_restart_owner_interval(lifecycle):
    h = lifecycle
    h.prepare()
    old, new = np.array([0, 1]), np.array([1, 0])
    metadata = h.execution.move_to_buffer(
        num_local_experts=2,
        old_indices=old,
        new_indices=new,
        expert_weights=h.model.model.expert_weights[1],
        expert_weights_buffers=h.model.expert_buffer,
        stream=None,
        ep_rank=0,
        communicator=NS(set_transfer_context=lambda *args: None, execute=lambda: None),
        layer_idx=1,
    )
    h.model.pending_result = NS(
        layer_idx=1,
        transfer_metadata=metadata,
        new_physical_to_logical_map=Tensor(new),
        consumed_event=NS(record=lambda: h.events.append("ack")),
    )
    h.model.rebalanced = True
    h.state._move_to_workspace(h.model, 0)
    assert h.owner.expert_rearrangement_step == 999
    assert h.model.rebalanced is True


@pytest.mark.upstream_source
def test_profile_initializes_actual_eplb_group_and_both_schemas(p2p):
    h = p2p.h
    h.owner.rearrange(is_profile=True)
    assert [op[2] for op in p2p.operations if op[0] == "send"] == [4, 2]
    assert h.model._sail_step5_eplb.profiled
    assert not h.model._sail_step5_eplb.p2p_active
    np.testing.assert_array_equal(h.model.expert_load_window.data, np.ones((3, 3, 2)))


@pytest.mark.upstream_source
def test_device_preflight_covers_schema_bytes_without_changing_live_weights(p2p):
    h = p2p.h
    before = [
        [weight.data.copy() for weight in layer]
        for layer in h.model.model.expert_weights
    ]
    h.owner.rearrange(is_profile=True)
    context = h.model._sail_step5_eplb
    assert [r["payload_bytes"] for r in context.p2p_preflight] == [16, 24]
    assert [r["sent_bytes"] for r in context.p2p_preflight] == [16, 24]
    assert context.changed_layers == set()
    for weights, expected in zip(h.model.model.expert_weights, before, strict=True):
        for weight, saved in zip(weights, expected, strict=True):
            np.testing.assert_array_equal(weight.data, saved)


@pytest.mark.upstream_source
def test_gloo_profile_is_rejected_without_warming_host_staging(lifecycle):
    h = lifecycle
    h.prepare()
    h.owner.parallel_config.eplb_config.communicator = "torch_gloo"
    h.owner.parallel_config.eplb_config.use_async = False
    executed = []
    communicator = NS(
        add_send=lambda tensors, rank, **kwargs: None,
        add_recv=lambda tensors, rank, **kwargs: None,
        execute=lambda: executed.append(True),
    )
    old = Tensor(np.zeros((3, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="synchronous device P2P"):
        h.state.rearrange_expert_weights_inplace(
            old,
            old,
            h.model.model.expert_weights,
            h.model.expert_buffer,
            object(),
            communicator,
            is_profile=True,
        )
    assert executed == []
    context = h.model._sail_step5_eplb
    assert not context.profiled
    assert context.p2p_preflight == []
    np.testing.assert_array_equal(h.model.expert_load_window.data, np.ones((3, 3, 2)))


@pytest.mark.upstream_source
def test_policy_start_is_recorded_without_counting_profile_as_real_attempt(lifecycle):
    h = lifecycle
    h.prepare()
    context = h.model._sail_step5_eplb
    h.owner.rearrange(is_profile=True)
    h.owner.rearrange()
    assert getattr(context, "policy_attempts", None) == 1
    assert getattr(context, "policy_started_ns", 0) > 0


def test_cycle_summary_counts_received_bytes_and_keeps_noop_distinct():
    patch = patch_module()
    state = model_state()
    state.model.num_moe_layers = 3
    context = patch._register_buffers(
        NS(model_states={"target": state}), state, empty_like
    )
    begin = getattr(patch, "_begin_transfer", None)
    record = getattr(patch, "_record_transfer", None)
    complete = getattr(patch, "_complete_cycle", None)
    assert callable(begin) and callable(record) and callable(complete), (
        "migration cycle accounting is missing"
    )
    for layer in range(3):
        begin(context, layer, layer != 2, 2 if layer != 2 else 0, 0)
        metadata = NS(
            recv_count=1 if layer == 1 else 0,
            is_unchanged=np.array([False, False]),
            is_received_locally=np.array([layer != 1, layer != 1]),
        )
        record(context, state.model.expert_weights[layer], metadata)
    summary = complete(context)
    assert summary["global_changed_layers"] == [0, 1]
    assert summary["global_changed_slots"] == 4
    assert summary["remote_received_bytes"] == 12
    assert summary["submitted_cycle"] == 1
    assert summary["changed"] is True
    assert len(context.cycle_summaries) == 1
    for layer in range(3):
        begin(context, layer, False, 0, 0)
        record(
            context,
            state.model.expert_weights[layer],
            NS(
                recv_count=0,
                is_unchanged=np.array([True, True]),
                is_received_locally=np.array([True, True]),
            ),
        )
    assert complete(context)["changed"] is False
    assert context.submitted_cycles == 2


@pytest.fixture
def p2p(lifecycle, modules, monkeypatch, upstream_source_root):
    from contextlib import contextmanager, nullcontext

    h = lifecycle
    operations = []
    current = ["forward"]

    class Event:
        def record(self, stream=None):
            self.stream = stream or current[0]
            operations.append(("record", self.stream))

        def query(self):
            operations.append(("complete", self.stream))
            return True

        def wait(self, stream):
            operations.append(("wait", stream, self.stream))

    class Stream:
        def __init__(self):
            self.name = "update"

        def wait_event(self, event):
            operations.append(("wait", self.name, event.stream))

    @contextmanager
    def activate(stream):
        saved = current[0]
        if stream is not None:
            current[0] = stream
        try:
            yield
        finally:
            current[0] = saved

    class Comm:
        needs_profile_buffer_reservation = True

        def set_stream(self, stream):
            self.stream = stream

        def set_transfer_context(self, *args):
            pass

        def add_send(self, tensors, peer, expert_id):
            operations.append(("send", peer, len(tensors), current[0]))

        def add_recv(self, tensors, peer, expert_id):
            operations.append(("recv", peer, len(tensors), current[0]))

        def execute(self):
            operations.append(("post", current[0]))

    def monitored_barrier(*, group, timeout, wait_all_ranks):
        assert group is h.group and timeout.total_seconds() > 0
        operations.append(("gate", current[0]))

    def gather(output, value, *, group):
        assert group is h.group
        output[:] = [value] * len(output)

    h.execution.torch = modules(
        "torch",
        cuda=NS(
            Stream=Stream,
            Event=Event,
            current_stream=lambda: current[0],
            is_current_stream_capturing=lambda: False,
        ),
        distributed=NS(
            monitored_barrier=monitored_barrier,
            all_gather_object=gather,
            barrier=lambda **kwargs: None,
        ),
        zeros_like=lambda tensor: Tensor(np.zeros_like(tensor.data)),
    )
    modules("vllm.distributed.eplb.eplb_utils", device_stream=activate)
    h.execution.device_stream = activate
    h.execution.gpu_sync_allowed = nullcontext
    h.execution.all_gather = lambda *args, **kwargs: None
    h.execution.rearrange_expert_weights_inplace = function(
        upstream_source_root / "vllm/distributed/eplb/rebalance_execute.py",
        "rearrange_expert_weights_inplace",
        h.execution.__dict__,
    )
    h.state.rearrange_expert_weights_inplace = (
        h.execution.rearrange_expert_weights_inplace
    )
    h.owner.parallel_config = NS(
        eplb_config=NS(communicator="pynccl", use_async=False),
        cpu_distributed_timeout_seconds=180,
    )
    comm = Comm()
    h.model.communicator = comm
    previous_commit = h.state._commit_eplb_maps

    def commit(model_state, new_physical_to_logical_map):
        operations.append(("maps", current[0]))
        return previous_commit(model_state, new_physical_to_logical_map)

    h.state._commit_eplb_maps = commit
    original_copy = h.execution.move_from_buffer

    def checked_copy(
        expert_weights, expert_weights_buffers, transfer_metadata, new_indices, ep_rank
    ):
        assert current[0].name == "update"
        assert operations[-1][0] == "complete", "copyback before transfer completion"
        operations.append(("copyback", current[0]))
        return original_copy(
            expert_weights,
            expert_weights_buffers,
            transfer_metadata,
            new_indices,
            ep_rank,
        )

    h.execution.move_from_buffer = checked_copy
    h.state.move_from_buffer = checked_copy

    def policy(self, is_profile=False, rank_mapping=None, use_last_expert_load=False):
        old = Tensor(np.tile(np.array([0, 1, 2, 3]), (3, 1)))
        new = Tensor(np.tile(np.array([1, 0, 2, 3]), (3, 1)))
        h.state.rearrange_expert_weights_inplace(
            old,
            new,
            h.model.model.expert_weights,
            h.model.expert_buffer,
            h.group,
            comm,
            is_profile=is_profile,
        )
        if not is_profile:
            h.state._commit_eplb_maps(h.model, new)

    h.owner.__class__.rearrange = policy
    h.prepare()
    return NS(h=h, operations=operations, current=current, comm=comm)


@pytest.mark.upstream_source
def test_pynccl_warmup_uses_actual_communicator_and_matching_update_stream(p2p):
    h = p2p.h
    before = [[w.data.copy() for w in layer] for layer in h.model.model.expert_weights]
    h.owner.rearrange(is_profile=True)
    assert any(op[0] == "send" for op in p2p.operations), (
        "profile never warmed the real pynccl path"
    )
    assert all(
        op[-1] == p2p.comm.stream
        for op in p2p.operations
        if op[0] in ("send", "recv", "post")
    )
    assert h.model._sail_step5_eplb.profiled
    assert not h.model._sail_step5_eplb.changed_layers
    for weights, saved in zip(h.model.model.expert_weights, before, strict=True):
        for weight, original in zip(weights, saved, strict=True):
            np.testing.assert_array_equal(weight.data, original)


@pytest.mark.upstream_source
def test_p2p_cycle_drains_before_copyback_and_releases_only_after_maps_complete(p2p):
    h = p2p.h
    h.owner.rearrange()
    context = h.model._sail_step5_eplb
    assert getattr(context, "update_stream", None) is not None, (
        "P2P update stream is missing"
    )
    assert p2p.comm.stream is context.update_stream
    for weights, original in zip(
        h.model.model.expert_weights, ([1, 2], [11, 12, 13], [101, 102]), strict=True
    ):
        assert weights[0].data[1].tolist() == original
    operations = p2p.operations
    gates = [i for i, op in enumerate(operations) if op[0] == "gate"]
    maps = next(i for i, op in enumerate(operations) if op[0] == "maps")
    assert gates and gates[0] < maps < gates[-1]
    assert any(
        op[0] == "complete" and op[1] == "forward"
        for op in operations[maps + 1 : gates[-1]]
    )
    assert p2p.current[0] == "forward"
    assert context.p2p_active is False


@pytest.mark.upstream_source
def test_phase_mismatch_stops_before_sending_or_overwriting_weights(p2p, modules):
    h = p2p.h
    before = [[w.data.copy() for w in layer] for layer in h.model.model.expert_weights]

    def mismatch(output, value, *, group):
        output[:] = [value, (999, 0, "other-phase")]

    modules("torch").distributed.all_gather_object = mismatch
    with pytest.raises(RuntimeError, match="phase mismatch"):
        h.owner.rearrange()
    assert not any(op[0] in ("send", "post", "maps") for op in p2p.operations)
    for weights, saved in zip(h.model.model.expert_weights, before, strict=True):
        for weight, original in zip(weights, saved, strict=True):
            np.testing.assert_array_equal(weight.data, original)


def test_nixl_registers_only_extra_scratch_and_retains_descriptors():
    patch = patch_module()
    state = model_state()
    registered = []
    first_registration = object()
    state.communicator = NS(
        _registered_descs=[first_registration],
        _nixl_wrapper=NS(
            get_reg_descs=lambda tensors: tuple(tensors),
            register_memory=lambda descriptors: registered.append(descriptors),
        ),
    )
    context = patch._register_buffers(
        NS(model_states={"target": state}), state, empty_like
    )
    register = getattr(patch, "_register_nixl_buffers", None)
    assert callable(register), "NIXL mixed-scratch registration is missing"
    register(context)
    assert len(registered) == 1
    assert len(registered[0]) == 2
    assert registered[0][0].shape == (2, 3)
    assert state.communicator._registered_descs == [first_registration, registered[0]]
    assert state.communicator._sail_step5_eplb is context
    assert state.model.expert_weights[1][0].data.tolist() == [
        [11, 12, 13],
        [21, 22, 23],
    ]


def test_nixl_registration_failure_does_not_claim_registered_storage():
    patch = patch_module()
    state = model_state()

    def fail(descriptors):
        raise RuntimeError("VRAM registration failed")

    state.communicator = NS(
        _registered_descs=[],
        _nixl_wrapper=NS(
            get_reg_descs=lambda tensors: tuple(tensors), register_memory=fail
        ),
    )
    context = patch._register_buffers(
        NS(model_states={"target": state}), state, empty_like
    )
    register = getattr(patch, "_register_nixl_buffers", None)
    assert callable(register), "NIXL mixed-scratch registration is missing"
    with pytest.raises(RuntimeError, match="VRAM registration failed"):
        register(context)
    assert state.communicator._registered_descs == []


def test_nixl_stream_fence_waits_for_real_consumed_completion(monkeypatch):
    patch = patch_module()
    events = []
    queries = iter([False, True, False, True])
    event = NS(
        record=lambda stream: events.append(("record", stream)),
        query=lambda: next(queries),
    )
    context = NS(
        update_done=None,
        owner=NS(parallel_config=NS(cpu_distributed_timeout_seconds=1)),
    )
    torch = NS(cuda=NS(Event=lambda: event))
    monkeypatch.setattr(patch, "sleep", lambda seconds: events.append("wait"))
    fence = getattr(patch, "_fence_nixl_stream", None)
    assert callable(fence), "NIXL cannot reuse scratch after only stream-enqueued wait"
    stream = object()
    fence(context, stream, torch)
    events.append("READ")
    fence(context, stream, torch)
    assert events == [("record", stream), "wait", "READ", ("record", stream), "wait"]
    assert context.update_done is event


@pytest.mark.parametrize(
    "status,error", [("PROC", TimeoutError), ("ERR", RuntimeError)]
)
def test_nixl_read_polling_fails_closed(monkeypatch, status, error):
    patch = patch_module()
    context = NS(owner=NS(parallel_config=NS(cpu_distributed_timeout_seconds=1)))
    communicator = NS(_nixl_wrapper=NS(check_xfer_state=lambda handle: status))
    clock = iter([0.0, 2.0])
    monkeypatch.setattr(patch, "monotonic", lambda: next(clock))
    monkeypatch.setattr(patch, "sleep", lambda seconds: None)
    wait = getattr(patch, "_wait_nixl_transfers", None)
    assert callable(wait), "NIXL READ polling deadline is missing"
    with pytest.raises(error, match="NIXL"):
        wait(context, communicator, [object()])


def test_nixl_read_polling_accepts_completed_handles():
    patch = patch_module()
    context = NS(owner=NS(parallel_config=NS(cpu_distributed_timeout_seconds=1)))
    wait = getattr(patch, "_wait_nixl_transfers", None)
    assert callable(wait), "NIXL READ polling deadline is missing"
    wait(
        context,
        NS(_nixl_wrapper=NS(check_xfer_state=lambda handle: "DONE")),
        [object()],
    )


@pytest.mark.parametrize(
    "alive,error", [(False, None), (True, RuntimeError("READ failed"))]
)
def test_nixl_worker_failure_is_detected_before_forward(alive, error):
    patch = patch_module()
    state = model_state()
    owner = NS(model_states={"target": state}, async_worker=NS(is_alive=lambda: alive))
    context = patch._register_buffers(owner, state, empty_like)
    state.communicator = NS(_sail_step5_eplb=context)
    context.worker_error = error
    check = getattr(patch, "_check_async_worker", None)
    assert callable(check), "NIXL worker failure checks are missing"
    with pytest.raises(RuntimeError, match="background"):
        check(owner)


def test_nixl_live_idle_worker_is_not_treated_as_a_timeout():
    patch = patch_module()
    state = model_state()
    owner = NS(model_states={"target": state}, async_worker=NS(is_alive=lambda: True))
    context = patch._register_buffers(owner, state, empty_like)
    state.communicator = NS(_sail_step5_eplb=context)
    context.worker_error = None
    check = getattr(patch, "_check_async_worker", None)
    assert callable(check), "NIXL worker failure checks are missing"
    check(owner)


@pytest.mark.upstream_source
@pytest.mark.parametrize("ready", [True, False])
def test_nixl_post_read_barrier_uses_owner_deadline_and_background_group(
    nixl, modules, ready
):
    h = nixl
    calls = []
    torch = modules("torch")
    torch.int32 = np.int32
    torch.zeros = lambda length, dtype, device: Tensor(np.zeros(length, dtype=dtype))

    def wait(timeout):
        calls.append(timeout.total_seconds())
        return ready

    def reduce(tensor, *, group, async_op):
        assert group is h.group and async_op
        assert tensor.data.tolist() == [0]
        return NS(wait=wait)

    torch.distributed.all_reduce = reduce
    h.model.communicator._cpu_group = h.group
    if ready:
        h.model.communicator._post_read_barrier()
    else:
        with pytest.raises(TimeoutError, match="NIXL"):
            h.model.communicator._post_read_barrier()
    assert calls == [1]


@pytest.fixture
def nixl(lifecycle):
    h = lifecycle
    h.owner.parallel_config.eplb_config.communicator = "nixl"
    h.owner.parallel_config.eplb_config.use_async = True
    h.model.communicator = h.communicator_module.NixlEplbCommunicator()
    h.model.physical_to_logical_map = Tensor(np.tile(np.arange(4), (3, 1)))
    h.prepare()
    return h


@pytest.mark.upstream_source
@pytest.mark.parametrize("initial", [0, 1, 384, 510, 511])
@pytest.mark.parametrize("is_dummy", [False, True])
def test_nixl_readiness_cadence_uses_native_step_counter(
    nixl, upstream_source_root, initial, is_dummy
):
    h = nixl
    native_step = function(
        upstream_source_root / "vllm/distributed/eplb/eplb_state.py",
        "EplbState.step",
        {"get_ep_group": lambda: NS(device_group=h.group)},
    )
    h.owner.expert_rearrangement_step = initial
    h.owner.expert_rearrangement_step_interval = 512
    h.owner._should_record_current_step = lambda **kwargs: False
    h.owner._update_layer_should_record = lambda **kwargs: None
    h.owner.readiness_result = False
    h.model.rebalanced = True
    h.owner.step_body = lambda dummy, profile, stats: native_step(
        h.owner, is_dummy=dummy, is_profile=profile, log_stats=stats
    )
    h.events.clear()
    for counter in range(initial + 1, initial + 5):
        h.owner.step(is_dummy=is_dummy)
        assert h.owner.expert_rearrangement_step == counter
    assert [event[1] for event in h.events if event[0] == "native_ready"] == [
        counter for counter in range(initial + 1, initial + 5) if counter % 2 == 0
    ]
    h.owner._all_ranks_result_ready(h.model)
    assert h.events[-1] == ("native_ready", initial + 4)


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "mode",
    ["sync", "profile", "backend", "untagged", "owner", "communicator", "multiple"],
)
def test_readiness_cadence_delegates_outside_registered_nixl_scope(nixl, mode):
    h = nixl
    h.owner.expert_rearrangement_step = 1
    if mode == "sync":
        h.owner.is_async = False
    elif mode == "backend":
        h.owner.parallel_config.eplb_config.communicator = "torch_nccl"
    elif mode == "untagged":
        del h.model._sail_step5_eplb
    elif mode == "owner":
        h.model._sail_step5_eplb.owner = object()
    elif mode == "communicator":
        del h.model.communicator._sail_step5_eplb
    elif mode == "multiple":
        h.owner.model_states["other"] = NS(communicator=NS())
    h.owner.step_body = lambda dummy, profile, stats: (
        h.owner._all_ranks_result_ready(h.model),
        dummy,
        profile,
        stats,
    )
    h.events.clear()
    assert h.owner.step(
        is_dummy=True, is_profile=mode == "profile", log_stats=True
    ) == (True, True, mode == "profile", True)
    assert h.events == ["step", ("native_ready", 1)]


@pytest.mark.upstream_source
@pytest.mark.parametrize("nested", [False, True])
def test_readiness_cadence_never_throttles_odd_counter_drain(nixl, nested):
    h = nixl
    h.owner.expert_rearrangement_step = 1
    h.events.clear()
    if nested:
        h.owner.step_body = lambda *args: h.owner.drain_async()
        result = h.owner.step()
    else:
        result = h.owner.drain_async()
    assert result == (True, True, True)
    assert [event for event in h.events if event != "step"] == [("native_ready", 1)] * 3
    assert h.owner.expert_rearrangement_step == 1


@pytest.mark.upstream_source
def test_readiness_cadence_scope_restores_after_step_error(nixl):
    h = nixl
    h.owner.expert_rearrangement_step = 1

    def fail(*args):
        assert h.owner._all_ranks_result_ready(h.model) is False
        raise ValueError("step failed")

    h.owner.step_body = fail
    with pytest.raises(ValueError, match="step failed"):
        h.owner.step()
    h.events.clear()
    assert h.owner._all_ranks_result_ready(h.model) is True
    assert h.events == [("native_ready", 1)]


@pytest.mark.upstream_source
@pytest.mark.parametrize("eplb_enabled", [False, True])
@pytest.mark.parametrize("tracing_enabled", [False, True])
@pytest.mark.parametrize("has_draft", [False, True])
def test_eplb_then_layerwise_keeps_v2_hooks_and_health_check(
    lifecycle, modules, monkeypatch, eplb_enabled, tracing_enabled, has_draft
):
    h = lifecycle
    actual_patches = load_patch("vllm_sail/patch/utils.py")
    modules("vllm_sail.patch.utils").patch = actual_patches.patch
    warnings = []
    modules(
        "vllm.logger",
        init_logger=lambda name: NS(
            warning=lambda *args: warnings.append(args), warning_once=lambda *args: None
        ),
    )
    modules(
        "vllm.config.compilation",
        CompilationMode=NS(NONE=0, STOCK_TORCH_COMPILE=3),
        CUDAGraphMode=NS(NONE=0),
    )
    h.runner_module.GPUModelRunner._register_layerwise_nvtx_hooks = lambda self: None
    health = h.patch._check_async_worker

    def checked(owner):
        h.events.append("health")
        return health(owner)

    monkeypatch.setattr(h.patch, "_check_async_worker", checked)
    modules("vllm_sail.patch.enhancement.eplb", _check_async_worker=checked)
    h.prepare()
    layerwise = load_patch("vllm_sail/profiling/layerwise.py")
    registered = []
    monkeypatch.setattr(
        layerwise,
        "_make_hooks",
        lambda: NS(
            register_hooks=lambda model, prefix: registered.append((model, prefix))
        ),
    )
    layerwise.install()
    layerwise.install()
    runner = h.new_runner_module.GPUModelRunner()
    runner.eplb = NS(state=h.owner if eplb_enabled else None)
    runner.model = object()
    runner.vllm_config = NS(
        observability_config=NS(enable_layerwise_nvtx_tracing=tracing_enabled),
        speculative_config=None,
    )
    runner.compilation_config = NS(mode=0, cudagraph_mode=0)
    if has_draft:
        draft_type = type("DraftModelSpeculator", (), {})
        modules(
            "vllm.v1.worker.gpu.spec_decode.speculator",
            DraftModelSpeculator=draft_type,
        )
        runner.speculator = draft_type()
        runner.speculator.model = object()
    h.events.clear()
    assert runner._dummy_run() is None
    assert runner._dummy_run() is None
    assert h.events == (
        ["health", "dummy_forward"] * 2 if eplb_enabled else ["dummy_forward"] * 2
    )
    assert len(registered) == ((2 if has_draft else 1) if tracing_enabled else 0)
    assert not [entry for entry in warnings if h.new_runner_module.__name__ in entry]
    target = f"{h.new_runner_module.__name__}.GPUModelRunner._dummy_run"
    assert (
        len(
            [entry for entry in actual_patches.PATCH_REGISTRY if entry.target == target]
        )
        == 1
    )


@pytest.mark.upstream_source
@pytest.mark.parametrize("failure", ["health", "forward", "hooks"])
def test_v2_dummy_composition_propagates_errors_before_later_work(
    nixl, modules, failure
):
    h = nixl
    modules("vllm.logger", init_logger=lambda name: NS())
    modules(
        "vllm_sail.patch.enhancement.eplb",
        _check_async_worker=h.patch._check_async_worker,
    )
    layerwise = load_patch("vllm_sail/profiling/layerwise.py")
    events = []

    def forward(self, *args, **kwargs):
        events.append("forward")
        if failure == "forward":
            raise ValueError("forward failed")
        return object()

    def hooks(self):
        events.append("hooks")
        raise ValueError("hooks failed")

    runner_type = h.new_runner_module.GPUModelRunner
    runner_type._dummy_run = forward
    runner_type._register_layerwise_nvtx_hooks = hooks
    layerwise._install_v2_dummy_run(h.new_runner_module.__name__, forward)
    if failure == "health":
        h.owner.async_worker = NS(is_alive=lambda: False)
        error_type, message = RuntimeError, "background"
    else:
        error_type, message = ValueError, f"{failure} failed"
    runner = runner_type()
    runner.eplb = NS(state=h.owner)
    with pytest.raises(error_type, match=message):
        runner._dummy_run()
    assert events == (
        []
        if failure == "health"
        else ["forward"]
        if failure == "forward"
        else ["forward", "hooks"]
    )


@pytest.mark.upstream_source
def test_nixl_add_model_registers_extra_schema_before_worker_use(nixl):
    h = nixl
    assert len(h.model.communicator.registrations) == 2
    assert len(h.model.communicator.registrations[1]) == 2
    assert h.model.communicator._sail_step5_eplb is h.model._sail_step5_eplb


@pytest.mark.upstream_source
def test_nixl_installed_transfer_fences_before_read_and_after_local_copy(nixl, modules):
    h = nixl
    h.events.clear()
    event = NS(record=lambda stream: h.events.append("fence"), query=lambda: True)
    modules("torch").cuda.Event = lambda: event
    h.execution.move_to_buffer(
        num_local_experts=2,
        old_indices=np.array([0, 1]),
        new_indices=np.array([1, 0]),
        expert_weights=h.model.model.expert_weights[0],
        expert_weights_buffers=h.model.expert_buffer,
        stream=object(),
        ep_rank=0,
        communicator=h.model.communicator,
        layer_idx=0,
    )
    assert h.events == ["fence", "execute", "fence"]
    assert not h.model._sail_step5_eplb.p2p_active


@pytest.mark.upstream_source
def test_nixl_profile_reads_both_schemas_without_live_commit(nixl):
    h = nixl
    before = [[w.data.copy() for w in layer] for layer in h.model.model.expert_weights]
    old = h.model.physical_to_logical_map
    h.state.rearrange_expert_weights_inplace(
        old,
        old,
        h.model.model.expert_weights,
        h.model.expert_buffer,
        h.group,
        h.model.communicator,
        is_profile=True,
    )
    context = h.model._sail_step5_eplb
    assert context.profiled and not context.p2p_active
    assert context.current_cycle is None and context.submitted_cycles == 0
    assert {op[2] for op in h.events if isinstance(op, tuple) and op[0] == "READ"} == {
        4,
        2,
    }
    for layer, original in zip(h.model.model.expert_weights, before, strict=True):
        for weight, saved in zip(layer, original, strict=True):
            np.testing.assert_array_equal(weight.data, saved)
    np.testing.assert_array_equal(h.model.expert_load_window.data, np.ones((3, 3, 2)))


@pytest.mark.upstream_source
def test_nixl_installed_async_loop_publishes_error_before_logger(nixl):
    h = nixl
    h.owner.loop_error = RuntimeError("policy failed")
    with pytest.raises(RuntimeError, match="policy failed"):
        h.async_module.transfer_run_periodically(h.owner, object())
    assert h.model._sail_step5_eplb.worker_error is h.owner.loop_error
    with pytest.raises(RuntimeError, match="background"):
        h.owner.step()
    assert "step" not in h.events


@pytest.mark.upstream_source
@pytest.mark.parametrize("entry", ["forward", "dummy", "step"])
def test_nixl_dead_worker_is_rejected_before_runner_entry(nixl, entry):
    h = nixl
    h.owner.async_worker = NS(is_alive=lambda: False)
    with pytest.raises(RuntimeError, match="background"):
        if entry == "forward":
            h.owner.prepare_forward(None, 1)
        elif entry == "dummy":
            h.runner_module.GPUModelRunner._dummy_run(NS(eplb_state=h.owner))
        else:
            h.owner.step()
    assert (
        "forward" not in h.events
        and "dummy_forward" not in h.events
        and "step" not in h.events
    )


@pytest.fixture
def logical_map_copy():
    patch = patch_module()
    copy = getattr(patch, "_copy_logical_map", None)
    stream = object()
    records = []
    event = NS(record=lambda s: records.append(s), query=lambda: True)
    staging = Tensor(np.full((352, 1024), 7, dtype=np.int64))
    staging.pinned = True
    context = patch._Buffers(
        NS(parallel_config=NS(cpu_distributed_timeout_seconds=1)), None, {}
    )
    context.logical_map_staging = staging
    context.logical_map_copy_done = event
    context.logical_map_copy_pending = False
    return NS(
        patch=patch,
        copy=copy,
        context=context,
        torch=NS(cuda=NS(current_stream=lambda: stream)),
        stream=stream,
        records=records,
    )


def test_nixl_logical_map_uses_pinned_nonblocking_copy(logical_map_copy):
    h = logical_map_copy
    assert callable(h.copy), "pinned logical-map publication is missing"
    src = Tensor(np.full((352, 2), -1, dtype=np.int64))
    src.data[:2] = [[0, 352], [1, -1]]
    dst = Tensor(np.zeros((352, 1024), dtype=np.int64))
    address = dst.data.ctypes.data
    h.copy(h.context, src, dst, h.torch)
    assert dst.data.ctypes.data == address
    np.testing.assert_array_equal(dst.data[:2, :2], [[0, 352], [1, -1]])
    assert (dst.data[2:] == -1).all() and (dst.data[:, 2:] == -1).all()
    assert dst.copies == [(h.context.logical_map_staging, True)]
    assert dst.copies[0][0].is_pinned()
    assert h.records == [h.stream] and h.context.logical_map_copy_pending


def test_nixl_logical_map_staging_waits_before_reuse(logical_map_copy):
    h = logical_map_copy
    assert callable(h.copy), "pinned logical-map publication is missing"
    dst = Tensor(np.zeros((352, 1024), dtype=np.int64))
    h.copy(h.context, Tensor(np.zeros((352, 2), dtype=np.int64)), dst, h.torch)
    queries = []

    def complete():
        queries.append(True)
        assert (h.context.logical_map_staging.data[:, :2] == 0).all()
        assert (h.context.logical_map_staging.data[:, 2:] == -1).all()
        return True

    h.context.logical_map_copy_done.query = complete
    h.copy(h.context, Tensor(np.ones((352, 1), dtype=np.int64)), dst, h.torch)
    assert queries == [True]
    assert (dst.data[:, :1] == 1).all() and (dst.data[:, 1:] == -1).all()
    assert len(h.records) == 2


def test_nixl_logical_map_wait_timeout_keeps_source_unchanged(
    logical_map_copy, monkeypatch
):
    h = logical_map_copy
    assert callable(h.copy), "pinned logical-map publication is missing"
    h.context.logical_map_copy_pending = True
    h.context.logical_map_copy_done.query = lambda: False
    clock = iter([0, 2])
    monkeypatch.setattr(h.patch, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match="logical-map"):
        h.copy(
            h.context,
            Tensor(np.zeros((352, 1), dtype=np.int64)),
            Tensor(np.zeros((352, 1024), dtype=np.int64)),
            h.torch,
        )
    assert (h.context.logical_map_staging.data == 7).all()
    assert h.context.logical_map_copy_pending and not h.records


@pytest.mark.upstream_source
def test_nixl_logical_map_scope_resets_after_commit_error(nixl):
    h = nixl
    h.model.new_logical = Tensor(np.zeros((352, 1), dtype=np.int64))
    h.model.commit_error = RuntimeError("commit failed")
    context = h.model._sail_step5_eplb
    with pytest.raises(RuntimeError, match="commit failed"):
        h.state._commit_eplb_maps_for_layer(h.model, None, 0)
    assert getattr(context, "logical_map_copy_pending", False)
    dst = Tensor(np.zeros((352, 1024), dtype=np.int64))
    h.state._pad_out_tensor(h.model.new_logical, dst)
    assert not dst.copies[0][1] and not dst.copies[0][0].is_pinned()


@pytest.mark.upstream_source
@pytest.mark.parametrize("mode", ["unregistered", "sync", "other_thread"])
def test_logical_map_fallback_preserves_other_models_and_sync(nixl, mode):
    from concurrent.futures import ThreadPoolExecutor

    h = nixl
    h.model.new_logical = Tensor(np.zeros((352, 1), dtype=np.int64))
    if mode == "unregistered":
        h.model.communicator._sail_step5_eplb = None
    elif mode == "sync":
        h.owner.is_async = False
    else:
        dst = Tensor(np.zeros((352, 1024), dtype=np.int64))
        stream = h.state.torch.cuda.current_stream

        def other_thread():
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(
                    h.state._pad_out_tensor, h.model.new_logical, dst
                ).result()
            return stream()

        h.state.torch.cuda.current_stream = other_thread
        h.state._commit_eplb_maps_for_layer(h.model, None, 0)
        assert getattr(h.model._sail_step5_eplb, "logical_map_copy_pending", False)
        assert not dst.copies[0][1] and not dst.copies[0][0].is_pinned()
        return
    h.state._commit_eplb_maps_for_layer(h.model, None, 0)
    context = h.model._sail_step5_eplb
    assert not getattr(context, "logical_map_copy_pending", False)


@pytest.mark.upstream_source
@pytest.mark.parametrize("redundant", [0, 32])
def test_nixl_logical_map_real_core_commit_preserves_all_maps(
    request, upstream_source_root, redundant
):
    torch = pytest.importorskip("torch")
    h = request.getfixturevalue("lifecycle")
    h.owner.parallel_config.eplb_config.communicator = "nixl"
    h.owner.parallel_config.eplb_config.use_async = True
    h.model.communicator = h.communicator_module.NixlEplbCommunicator()
    h.model.physical_to_logical_map = Tensor(
        np.zeros((3, 352 + redundant), dtype=np.int64)
    )
    h.model.logical_replica_count = Tensor(np.zeros((3, 352), dtype=np.int64))
    path = upstream_source_root / "vllm/distributed/eplb/eplb_state.py"
    h.state.PIN_MEMORY = False
    h.state.compute_logical_maps = function(
        path, "compute_logical_maps", {"torch": torch}
    )
    function(path, "_commit_eplb_maps_for_layer", h.state.__dict__)
    h.prepare()
    physical = torch.cat((torch.arange(352), torch.arange(redundant)))
    h.owner.policy_result = physical.repeat(3, 1)
    h.async_module.run_rebalance_experts(h.model, h.owner, None, None)
    context = h.model._sail_step5_eplb
    assert getattr(context, "cached_placement", None) is not None
    address = h.model.logical_to_physical_map.data.ctypes.data
    h.state._commit_eplb_maps_for_layer(h.model, physical, 1)
    assert h.model.logical_to_physical_map.data.ctypes.data == address
    logical = h.model.logical_to_physical_map.data[1]
    np.testing.assert_array_equal(logical[:, 0], np.arange(352))
    if redundant:
        np.testing.assert_array_equal(logical[:32, 1], np.arange(352, 384))
        assert (logical[32:, 1] == -1).all()
    assert (logical[:, 2:] == -1).all()
    counts = np.ones(352, dtype=np.int64)
    counts[:redundant] = 2
    np.testing.assert_array_equal(h.model.logical_replica_count.data[1], counts)
    np.testing.assert_array_equal(
        h.model.physical_to_logical_map.data[1], physical.numpy()
    )
    assert h.model._sail_step5_eplb.logical_map_copy_pending


@pytest.mark.upstream_source
def test_async_policy_precomputes_cached_maps_and_clones_placement(nixl):
    h = nixl
    target = h.owner.policy_result
    result = h.async_module.run_rebalance_experts(h.model, h.owner, None, None)
    context = h.model._sail_step5_eplb
    assert result is target
    cached = getattr(context, "cached_placement", None)
    assert cached is not None and cached is not target
    target.data[0, 0] = 3
    np.testing.assert_array_equal(cached.data[0], [0, 1, 2, 3])
    assert context.cached_logical_maps.shape == (3, 352, 1)
    assert context.cached_replica_count.shape == (3, 352)


@pytest.mark.upstream_source
def test_cached_map_selection_returns_layer_without_recomputing(nixl):
    h = nixl
    h.async_module.run_rebalance_experts(h.model, h.owner, None, None)
    context = h.model._sail_step5_eplb
    context.committing_layer = 2
    token = h.patch._logical_map_context.set(context)
    try:
        logical, count = h.state.compute_logical_maps(h.owner.policy_result[2], 352)
    finally:
        h.patch._logical_map_context.reset(token)
    assert logical.shape == (352, 1) and count.shape == (352,)
    np.testing.assert_array_equal(logical.data[:4, 0], [0, 1, 2, 3])
    assert (logical.data[4:] == -1).all()
    assert [
        x for x in h.events if isinstance(x, tuple) and x[0] == "original_maps"
    ] == [("original_maps", (3, 4), 352)]


@pytest.mark.upstream_source
@pytest.mark.parametrize("failure", ["missing", "mutation", "layer", "logical_count"])
def test_cached_map_missing_or_mismatched_snapshot_fails_closed(nixl, failure):
    h = nixl
    context = h.model._sail_step5_eplb
    if failure != "missing":
        h.async_module.run_rebalance_experts(h.model, h.owner, None, None)
    context.committing_layer = 0 if failure != "layer" else 9
    source = h.owner.policy_result[0]
    if failure == "mutation":
        source.data[0] = 3
    token = h.patch._logical_map_context.set(context)
    try:
        with pytest.raises(RuntimeError, match="cached"):
            h.state.compute_logical_maps(
                source, 352 if failure != "logical_count" else 351
            )
    finally:
        h.patch._logical_map_context.reset(token)
    assert not context.logical_map_copy_pending


@pytest.mark.upstream_source
def test_cached_map_scope_restores_layer_after_error(nixl):
    h = nixl
    h.model.layer_checks = []
    h.model.commit_error = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        h.state._commit_eplb_maps_for_layer(h.model, None, 1)
    assert h.model.layer_checks == [1]
    assert h.model._sail_step5_eplb.committing_layer is None
    assert h.patch._logical_map_context.get() is None


@pytest.mark.upstream_source
@pytest.mark.parametrize("mode", ["unregistered", "sync"])
def test_cached_maps_leave_other_models_and_sync_unchanged(nixl, mode):
    h = nixl
    if mode == "unregistered":
        h.model.communicator._sail_step5_eplb = None
    else:
        h.owner.is_async = False
    result = h.async_module.run_rebalance_experts(h.model, h.owner, None, None)
    assert result is h.owner.policy_result
    assert getattr(h.model._sail_step5_eplb, "cached_placement", None) is None
    maps, counts = h.state.compute_logical_maps(result, 352)
    assert maps.shape == (3, 352, 1) and counts.shape == (3, 352)


@pytest.mark.upstream_source
@pytest.mark.parametrize("redundant", [0, 32])
def test_cached_maps_real_core_variable_replica_widths_and_cycles(
    request, upstream_source_root, redundant
):
    torch = pytest.importorskip("torch")
    h = request.getfixturevalue("lifecycle")
    h.owner.parallel_config.eplb_config.communicator = "nixl"
    h.owner.parallel_config.eplb_config.use_async = True
    h.model.communicator = h.communicator_module.NixlEplbCommunicator()
    h.model.physical_to_logical_map = Tensor(
        np.zeros((3, 352 + redundant), dtype=np.int64)
    )
    h.model.logical_replica_count = Tensor(np.zeros((3, 352), dtype=np.int64))
    path = upstream_source_root / "vllm/distributed/eplb/eplb_state.py"
    original = function(path, "compute_logical_maps", {"torch": torch})
    computed = []

    def tracked(physical, logical):
        computed.append(tuple(physical.shape))
        return original(physical, logical)

    h.state.PIN_MEMORY = False
    h.state.compute_logical_maps = tracked
    function(path, "_commit_eplb_maps_for_layer", h.state.__dict__)
    h.prepare()
    rows = []
    for layer in range(3):
        extra = (
            torch.arange(redundant)
            if layer == 0
            else torch.full((redundant,), layer - 1)
        )
        rows.append(torch.cat((torch.arange(352).roll(layer * 17), extra)))
    first = torch.stack(rows)
    address = h.model.logical_to_physical_map.data.ctypes.data
    for cycle in range(2):
        physical = first.roll(cycle * 44, dims=1)
        h.owner.policy_result = physical
        h.async_module.run_rebalance_experts(h.model, h.owner, None, None)
        for layer in range(3):
            h.state._commit_eplb_maps_for_layer(h.model, physical[layer], layer)
            maps, count = original(physical[layer], 352)
            want = np.full((352, 1024), -1, dtype=np.int64)
            want[:, : maps.shape[-1]] = maps.numpy()
            np.testing.assert_array_equal(
                h.model.logical_to_physical_map.data[layer], want
            )
            np.testing.assert_array_equal(
                h.model.logical_replica_count.data[layer], count.numpy()
            )
        assert h.model.logical_to_physical_map.data.ctypes.data == address
        assert computed == [(3, 352 + redundant)] * (cycle + 1)
