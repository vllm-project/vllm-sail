# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function
from vllm_sail.models.step5 import expert_layout


def config():
    return NS(
        model_config=NS(
            hf_config=NS(model_type="step5"),
            hf_text_config=NS(moe_num_experts=352),
            quantization="mxfp4",
            enable_sleep_mode=False,
        ),
        parallel_config=NS(
            enable_eplb=True,
            enable_expert_parallel=True,
            tensor_parallel_size=4,
            data_parallel_size=2,
            data_parallel_size_local=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_dbo=False,
            use_ubatching=False,
            enable_elastic_ep=False,
            all2all_backend="deepep_low_latency",
            eplb_config=NS(
                num_redundant_experts=32,
                window_size=32,
                step_interval=128,
                use_async=False,
                communicator="pynccl",
                policy="default",
            ),
        ),
        kernel_config=NS(moe_backend="deep_gemm_mega_moe"),
        aux_output_config=NS(enable_return_routed_experts=False),
        speculative_config=None,
    )


def validate(vc, *, skip_padding=True):
    validator = getattr(expert_layout, "validate_dynamic_eplb_config", None)
    assert callable(validator), "Step5 dynamic EPLB config validation is missing"
    return validator(vc, skip_padding=skip_padding)


@pytest.fixture(autouse=True)
def isolated_modes(monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "0")
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_ULTRA_EP", "0")
    monkeypatch.setenv("VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP", "0")
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "mxf4xmxf4")


@pytest.mark.parametrize("dp,redundant", [(2, 0), (2, 32), (8, 0), (8, 32)])
def test_dynamic_eplb_accepts_fixed_step5_topologies(dp, redundant):
    vc = config()
    vc.parallel_config.data_parallel_size = dp
    vc.parallel_config.eplb_config.num_redundant_experts = redundant
    assert validate(vc)


@pytest.mark.parametrize("dp,redundant", [(2, 0), (2, 32), (8, 0), (8, 32), (16, 32)])
@pytest.mark.parametrize("overlap", [False, True])
def test_dynamic_eplb_accepts_native_async_nixl(monkeypatch, dp, redundant, overlap):
    vc = config()
    vc.parallel_config.data_parallel_size = dp
    vc.parallel_config.eplb_config.num_redundant_experts = redundant
    vc.parallel_config.eplb_config.use_async = True
    vc.parallel_config.eplb_config.communicator = "nixl"
    monkeypatch.setenv("VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP", str(int(overlap)))
    assert validate(vc)


@pytest.mark.parametrize("redundant", [0, 1, 31, 33, 64])
def test_dynamic_ep64_rejects_uneven_expert_allocation(redundant):
    vc = config()
    vc.parallel_config.data_parallel_size = 16
    vc.parallel_config.eplb_config.num_redundant_experts = redundant
    vc.parallel_config.eplb_config.use_async = True
    vc.parallel_config.eplb_config.communicator = "nixl"
    with pytest.raises(ValueError, match="divide evenly"):
        validate(vc)


@pytest.mark.parametrize("backend", ["pynccl", "torch_nccl", "nixl"])
def test_dynamic_ep64_rejects_synchronous_migration(backend):
    vc = config()
    vc.parallel_config.data_parallel_size = 16
    vc.parallel_config.eplb_config.communicator = backend
    with pytest.raises(ValueError, match="EP64.*async NIXL"):
        validate(vc)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_parallel_size", 2),
        ("data_parallel_size_local", 1),
        ("pipeline_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("enable_expert_parallel", False),
        ("enable_dbo", True),
        ("use_ubatching", True),
        ("enable_elastic_ep", True),
    ],
)
def test_dynamic_ep64_retains_parallel_guards(field, value):
    vc = config()
    vc.parallel_config.data_parallel_size = 16
    vc.parallel_config.eplb_config.use_async = True
    vc.parallel_config.eplb_config.communicator = "nixl"
    setattr(vc.parallel_config, field, value)
    with pytest.raises(ValueError):
        validate(vc)


@pytest.mark.parametrize(
    "fault",
    [
        "static",
        "ultra",
        "padding",
        "policy",
        "interval",
        "sleep",
        "output",
        "host",
    ],
)
def test_dynamic_ep64_retains_runtime_guards(monkeypatch, fault):
    vc = config()
    vc.parallel_config.data_parallel_size = 16
    vc.parallel_config.eplb_config.use_async = True
    vc.parallel_config.eplb_config.communicator = "nixl"
    if fault == "static":
        monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "32")
    elif fault == "ultra":
        monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_ULTRA_EP", "1")
    elif fault == "policy":
        vc.parallel_config.eplb_config.policy = "other"
    elif fault == "interval":
        vc.parallel_config.eplb_config.step_interval = 16
    elif fault == "sleep":
        vc.model_config.enable_sleep_mode = True
    elif fault == "output":
        vc.aux_output_config.enable_return_routed_experts = True
    elif fault == "host":
        vc.parallel_config.eplb_config.communicator = "torch_gloo"
    with pytest.raises(ValueError):
        validate(vc, skip_padding=fault != "padding")


@pytest.mark.parametrize("async_mode", [False, True])
def test_dynamic_eplb_rejects_host_staging(async_mode):
    vc = config()
    vc.parallel_config.eplb_config.use_async = async_mode
    vc.parallel_config.eplb_config.communicator = "torch_gloo"
    with pytest.raises(ValueError, match="P2P"):
        validate(vc)


@pytest.mark.parametrize("backend", ["pynccl", "torch_nccl"])
def test_dynamic_eplb_rejects_async_kernel_p2p(backend):
    vc = config()
    vc.parallel_config.eplb_config.use_async = True
    vc.parallel_config.eplb_config.communicator = backend
    with pytest.raises(ValueError, match="synchronous"):
        validate(vc)


def test_dynamic_eplb_allows_explicit_torch_p2p_diagnostic():
    vc = config()
    vc.parallel_config.eplb_config.communicator = "torch_nccl"
    assert validate(vc)


@pytest.mark.parametrize(
    "field,value",
    [
        ("enable_expert_parallel", False),
        ("pipeline_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("data_parallel_size", 4),
        ("enable_dbo", True),
        ("use_ubatching", True),
        ("enable_elastic_ep", True),
    ],
)
def test_dynamic_eplb_rejects_unsupported_parallel_modes(field, value):
    vc = config()
    setattr(vc.parallel_config, field, value)
    with pytest.raises(ValueError):
        validate(vc)


@pytest.mark.parametrize(
    "field,value",
    [("num_redundant_experts", 1), ("step_interval", 16), ("communicator", "nixl")],
)
def test_dynamic_eplb_rejects_unsupported_core_config(field, value):
    vc = config()
    setattr(vc.parallel_config.eplb_config, field, value)
    with pytest.raises(ValueError):
        validate(vc)


def test_dynamic_eplb_rejects_disabled_padding_mask():
    with pytest.raises(ValueError, match="VLLM_MOE_SKIP_PADDING"):
        validate(config(), skip_padding=False)


@pytest.mark.parametrize(
    "name,value",
    [
        ("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "32"),
        ("VLLM_SAIL_MEGA_MOE_ULTRA_EP", "1"),
        ("VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP", "1"),
        ("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "fp8xmxfp4"),
    ],
)
@pytest.mark.parametrize("backend", ["pynccl", "torch_nccl"])
def test_dynamic_eplb_rejects_conflicting_expert_modes(
    monkeypatch, name, value, backend
):
    vc = config()
    vc.parallel_config.eplb_config.communicator = backend
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        validate(vc)


@pytest.mark.parametrize("overlap", [False, True])
def test_dynamic_eplb_does_not_change_other_models_or_disabled_mode(
    monkeypatch, overlap
):
    monkeypatch.setenv("VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP", str(int(overlap)))
    vc = config()
    vc.parallel_config.enable_eplb = False
    assert validate(vc, skip_padding=False) is False
    vc.parallel_config.enable_eplb = True
    vc.model_config.hf_config.model_type = "deepseek_v4"
    assert validate(vc, skip_padding=False) is False


def test_model_independent_eplb_config_is_not_treated_as_step5():
    vc = config()
    vc.model_config = None
    assert validate(vc, skip_padding=False) is False


def test_platform_rejects_eplb_before_loading_runtime_libraries(modules):
    modules("vllm.envs", VLLM_MOE_SKIP_PADDING=False)
    apply = function(
        "vllm_sail/platform.py", "PPUPlatform.apply_config_platform_defaults", {}
    )
    with pytest.raises(ValueError, match="VLLM_MOE_SKIP_PADDING"):
        apply(NS(has_device_capability=lambda capability: True), config())


class PhysicalCheckpoint:
    def __init__(self, rank, logical=2, physical=6):
        self.moe_config = NS(ep_rank=rank, num_logical_experts=logical)
        self.local_num_experts = physical // 2
        self.loaded = {}

    def weight_loader(
        self, param, value, name, shard_id, expert_id, return_success=False
    ):
        local = expert_id - self.moe_config.ep_rank * self.local_num_experts
        if not 0 <= local < self.local_num_experts:
            return False if return_success else None
        self.loaded[local, name, shard_id] = value
        return True if return_success else None


def test_step5_eplb_fills_all_initial_bf16_replicas():
    cls = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5EplbRoutedExperts",
        {"RoutedExperts": PhysicalCheckpoint},
    )
    layer = cls(rank=1)
    for logical in range(2):
        for name in ("w13_weight", "w2_weight"):
            for shard in ("w1", "w2", "w3"):
                layer.weight_loader(None, logical + 10, name, shard, logical)
    assert [layer.loaded[slot, "w13_weight", "w1"] for slot in range(3)] == [11, 10, 11]
    assert [layer.loaded[slot, "w2_weight", "w2"] for slot in range(3)] == [11, 10, 11]


@pytest.mark.upstream_source
def test_step5_eplb_wrapper_propagates_shared_state(upstream_source_root):
    class LayerState:
        pass

    class Wrapper:
        def __init__(self, expert):
            self.routed_experts = expert

    cls = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5EplbMegaMoE",
        {"Step5MegaMoE": Wrapper},
    )
    state = LayerState()
    layer = cls(NS(eplb_state=state))
    propagate = function(
        upstream_source_root / "vllm/distributed/eplb/eplb_state.py",
        "EplbState._propagate_shared_tensors",
        {"EplbLayerState": LayerState},
    )
    marker = object()
    counts = [object()]
    propagate(NS(should_record_tensor=marker), NS(moe_layers=[layer]), counts)
    assert state.should_record_tensor is marker
    assert state.num_unpadded_tokens_tensors is counts


class MegaCheckpoint:
    def __init__(self, vc, **kwargs):
        self.__dict__.update(kwargs)
        self.mma_type = "mxf4xmxf4"
        self.experts_end_idx = self.experts_start_idx + self.num_local_experts
        self.w2_weight = object()
        self.loaded = {}

    def register_buffer(self, name, value, **kwargs):
        setattr(self, name, value)

    def named_parameters(self):
        return [("w2_weight", self.w2_weight)]

    def weight_loader(self, param, value, name, shard, logical, return_success=False):
        slots = self._map_global_expert_id(logical)
        for slot in slots:
            self.loaded[slot, shard] = value
        return bool(slots) if return_success else None

    def _map_global_expert_id(self, logical):
        return [
            physical - self.experts_start_idx
            for physical in range(self.experts_start_idx, self.experts_end_idx)
            if physical % self.num_logical_experts == logical
        ]


class LogicalBank:
    shape = (352, 1)

    def __getitem__(self, index):
        return index + 1000


def test_step5_eplb_allocates_and_loads_logical_mxfp4_bank(modules):
    class Mxfp4Config:
        pass

    modules(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe",
        MEGA_MOE_MXFP4="mxfp4",
    )
    modules(
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
        CompressedTensorsConfig=type("CompressedTensorsConfig", (), {}),
    )
    modules("vllm.model_executor.layers.quantization.mxfp4", Mxfp4Config=Mxfp4Config)
    cls = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5MegaMoEExperts",
        {
            "PPUDeepGemmMegaMoEExperts": MegaCheckpoint,
            "get_ep_group": lambda: NS(device_group=NS(size=lambda: 8, rank=lambda: 7)),
            "envs": expert_layout.envs,
            "vllm_envs": NS(VLLM_MOE_SKIP_PADDING=True),
            "validate_dynamic_eplb_config": expert_layout.validate_dynamic_eplb_config,
            "SimpleNamespace": NS,
            "_MegaMoEMethod": object,
        },
    )
    vc = config()
    vc.kv_transfer_config = None
    layer = cls(
        vc,
        num_experts=352,
        top_k=8,
        hidden_size=4096,
        intermediate_size=1536,
        quant_config=Mxfp4Config(),
        activation="swiglustep",
        activation_clamp=7.0,
        prefix="model.layers.3.experts",
        max_num_tokens=16,
    )
    assert (layer.num_experts, layer.num_logical_experts, layer.num_local_experts) == (
        384,
        352,
        48,
    )
    layer.weight_loader(layer.w2_weight, LogicalBank())
    assert [layer.loaded[i, "w2"] for i in range(48)] == list(range(1336, 1352)) + list(
        range(1000, 1032)
    )


class RouteRows:
    def __init__(self, values, dtype="int32"):
        self.values = list(values)
        self.shape = (len(values), 1)
        self.dtype = dtype

    def to(self, dtype):
        return RouteRows(self.values, dtype)

    def contiguous(self):
        return self

    def masked_fill(self, mask, value):
        return RouteRows(
            [
                value if padded else row
                for row, padded in zip(self.values, mask.values, strict=True)
            ]
        )


class PaddingRows:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        rows = index[0] if isinstance(index, tuple) else index
        return PaddingRows(self.values[rows])


def test_step5_eplb_router_masks_gathered_holes_without_prefix_truncation():
    class RouterBase:
        def __init__(self, top_k, global_num_experts, eplb_state):
            self.eplb_state = eplb_state

    state = NS(
        expert_load_view=[0],
        logical_to_physical_map=[[7]],
        logical_replica_count=[1],
        should_record_tensor=True,
        num_unpadded_tokens_tensors=[5],
    )
    logical = NS(
        top_k=1,
        global_num_experts=1,
        eplb_state=state,
        routing_method_type="bias",
        kernel_routing_method_type="bias",
        _compute_routing=lambda *args, **kwargs: (
            RouteRows([1.0] * 12),
            RouteRows([0] * 12),
        ),
    )
    calls = []

    def map_routes(*, topk_ids, expert_load_view, num_unpadded_tokens, **kwargs):
        calls.append(num_unpadded_tokens)
        limit = 12 if num_unpadded_tokens is None else int(num_unpadded_tokens)
        expert_load_view[0] += sum(row >= 0 for row in topk_ids.values[:limit])
        return RouteRows([7 if row >= 0 else -1 for row in topk_ids.values])

    cls = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5EplbRouter",
        {
            "BaseRouter": RouterBase,
            "get_forward_context": lambda: NS(
                is_padding=PaddingRows([False] * 5 + [True] * 3 + [False] * 3 + [True])
            ),
            "eplb_map_to_physical_and_record": map_routes,
        },
    )
    router = cls(logical)
    weights, logical_ids = router._compute_routing(None, None, None)
    physical = router._apply_eplb_mapping(logical_ids)
    assert weights.values == [1.0] * 5 + [0.0] * 3 + [1.0] * 3 + [0.0]
    assert physical.values == [7] * 5 + [-1] * 3 + [7] * 3 + [-1]
    assert state.expert_load_view == [8]
    assert calls == [None]


def test_step5_eplb_bf16_dispatch_gathers_mask_and_restores_outer_context():
    from contextlib import contextmanager, nullcontext
    from copy import copy

    original = NS(is_padding=PaddingRows([False] * 5 + [True] * 3))
    current = [original]
    observed = []

    @contextmanager
    def override(context):
        saved = current[0]
        current[0] = context
        try:
            yield
        finally:
            current[0] = saved

    class RouterBase:
        def __init__(self, top_k, global_num_experts, eplb_state):
            self.eplb_state = eplb_state

        def set_capture_fn(self, callback):
            self.capture_fn = callback

    router_cls = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5EplbRouter",
        {"BaseRouter": RouterBase},
    )

    class Runner:
        def __init__(self, *, router, moe_config):
            self.router, self.moe_config = router, moe_config
            self.do_naive_dispatch_combine = True

        def _maybe_dispatch(self, hidden, logits):
            return hidden, logits

        def forward(self, hidden, logits):
            x, _ = self._maybe_dispatch(hidden, logits)
            observed.append((x.shape[0], current[0].is_padding.values))
            return hidden

    def dispatch(hidden, logits, sp, *, extra_tensors):
        assert sp is False
        assert extra_tensors[0].values == [False] * 5 + [True] * 3
        return (
            RouteRows([1] * 12),
            RouteRows([1] * 12),
            PaddingRows([False] * 5 + [True] * 3 + [False] * 3 + [True]),
        )

    cls = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5BF16MoERunner",
        {
            "MoERunner": Runner,
            "PPUStep5EplbRouter": router_cls,
            "RoutingSimulatorRouter": type("Simulation", (), {}),
            "copy": copy,
            "nullcontext": nullcontext,
            "get_forward_context": lambda: current[0],
            "is_forward_context_available": lambda: True,
            "override_forward_context": override,
            "get_ep_group": lambda: NS(dispatch_router_logits=dispatch),
        },
    )
    logical = NS(eplb_state=object(), top_k=1, global_num_experts=352, capture_fn=None)
    runner = cls(router=logical, moe_config=NS(is_sequence_parallel=False))
    runner.forward(RouteRows([1] * 8), RouteRows([1] * 8))
    assert observed == [(12, [False] * 5 + [True] * 3 + [False] * 3 + [True])]
    assert current[0] is original
    assert original.is_padding.values == [False] * 5 + [True] * 3


def test_step5_megamoe_maps_routes_after_padding_before_dispatch():
    observed = []
    state = NS(
        expert_load_view=[0],
        logical_to_physical_map=[[7]],
        logical_replica_count=[1],
        should_record_tensor=True,
    )

    def where(mask, value, rows):
        return rows.masked_fill(mask, value)

    def mapping(*, topk_ids, expert_load_view, num_unpadded_tokens, **kwargs):
        assert num_unpadded_tokens is None
        expert_load_view[0] += sum(row >= 0 for row in topk_ids.values)
        return RouteRows([7 if row >= 0 else -1 for row in topk_ids.values])

    api = NS(
        mega_moe_pre_dispatch=lambda x, ids, weights, **kwargs: observed.extend(
            ids.values
        ),
        kernel=lambda *args, **kwargs: None,
    )
    buffer = NS(x=None, x_sf=None, topk_idx=None, topk_weights=None)
    owner = NS(
        ready=True,
        enable_eplb=True,
        max_num_tokens=16,
        top_k=1,
        _use_replicas=lambda tokens: False,
        get_symm_buffer=lambda use: buffer,
        static_replica_table=None,
        mma_type="mxf4xmxf4",
        eplb_state=state,
        _kernel_weights=lambda api: (None, None),
        mma_format=NS(kernel="kernel", transform=None),
        activation=NS(name="swiglu_step", clamp=7.0),
        fast_math=True,
    )
    forward = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5MegaMoEExperts.forward",
        {
            "torch": NS(
                bfloat16="bf16",
                int64="int64",
                float32="fp32",
                where=where,
                empty_like=lambda x: x,
            ),
            "mega_moe_api": lambda mode: api,
            "DEEP_GEMM_MMA_TYPES": {"mxf4xmxf4": "fp4xfp4"},
            "eplb_map_to_physical_and_record": lambda **kwargs: pytest.fail(
                "MegaMoE must use the SAIL i64 mapping adapter"
            ),
            "map_step5_eplb_routes": mapping,
        },
    )
    forward(
        owner,
        RouteRows([1] * 3, "bf16"),
        RouteRows([1.0] * 3, "fp32"),
        RouteRows([0] * 3),
        PaddingRows([False, True, False]),
    )
    assert observed == [7, -1, 7]
    assert state.expert_load_view == [2]


@pytest.mark.parametrize(
    "tokens,sequence_parallel,disabled,sharded,ultra,expected",
    [
        (0, True, False, False, False, False),
        (1, True, False, False, False, True),
        (256, True, False, False, False, True),
        (257, True, False, False, False, False),
        (1, False, False, False, False, False),
        (1, True, True, False, False, False),
        (1, True, False, True, False, False),
        (1, True, False, False, True, False),
    ],
)
def test_shared_overlap_eligibility_preserves_stream_and_padding_boundaries(
    tokens, sequence_parallel, disabled, sharded, ultra, expected
):
    namespace = {
        "envs": NS(VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP=True),
        "vllm_envs": NS(
            VLLM_DISABLE_SHARED_EXPERTS_STREAM=disabled,
            VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256,
        ),
    }
    function(
        "vllm_sail/models/step5/mega_moe_dispatch.py", "overlap_allowed", namespace
    )
    allowed = function(
        "vllm_sail/models/step5/mega_moe_dispatch.py", "can_overlap", namespace
    )
    layer = NS(
        experts=NS(routed_experts=NS(ultra_ep=object() if ultra else None)),
        share_expert=NS(shard_sequence_parallel=sharded),
        use_sequence_parallel=sequence_parallel,
    )
    hidden = NS(shape=(tokens, 4096), numel=lambda: tokens * 4096)
    assert allowed(layer, hidden) is expected
