# SPDX-License-Identifier: Apache-2.0
"""Short-context eager warmup must initialize the captured indexer path."""

from functools import wraps
from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch


@pytest.fixture
def harness(modules):
    graph_mode = NS(NONE="none", PIECEWISE="piecewise", FULL="full")
    state = NS(
        ppu=True,
        mode=graph_mode.NONE,
        capturing=False,
        ready=False,
        calls=0,
        quant_calls=0,
        fail=False,
        max_seq_len=1,
        sync_devices=[],
        spec_capture_events=[],
    )

    class Query:
        def view(self, *shape):
            return self

    class Indexer:
        k_cache = NS(prefix="cache")
        compress_ratio = 4
        topk_tokens = 512
        n_head = 64
        head_dim = 128

        def _wq_b_proj(self, qr, qr_scale):
            if state.capturing and not state.ready:
                raise RuntimeError("HGGC_ERROR_STREAM_CAPTURE_UNSUPPORTED")
            state.ready = True
            state.calls += 1
            if state.fail:
                raise ValueError("warmup failed")
            return Query()

        def _q_rope_quant(self, positions, q, rotary_emb, weights):
            state.quant_calls += 1
            return q, weights

        def forward(
            self,
            hidden,
            qr,
            kv,
            weights,
            positions,
            rope,
            qr_scale=None,
            skip_compressor=False,
        ):
            if state.max_seq_len // 4 <= 512 and not state.capturing:
                return None, None, None
            return self._wq_b_proj(qr, qr_scale)

    class Attention:
        def __init__(self):
            self.indexer = self._get_indexer_cls(None)()

    class Model:
        def __init__(self, *, vllm_config, prefix):
            self.indexer = attention_cls().indexer

        def forward(self, input_ids, positions, intermediate_tensors, inputs_embeds):
            return self.indexer.forward(None, "qr", None, "weights", positions, "rope")

    class DefaultModelState:
        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            return {"positions": "dummy-pos"}

    modules(
        "torch",
        cuda=NS(
            is_current_stream_capturing=lambda: state.capturing,
            synchronize=lambda device=None: (
                state.sync_devices.append(device),
                state.spec_capture_events.append(("sync", device)),
            ),
        ),
        nn=NS(Module=object),
        Tensor=object,
    )
    modules("vllm.config", VllmConfig=object, CUDAGraphMode=graph_mode)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: state.ppu))
    modules(
        "vllm.envs",
        VLLM_MOE_ROUTING_SIMULATION_STRATEGY="",
    )
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: NS(
            cudagraph_runtime_mode=state.mode,
            attn_metadata={"cache": NS(max_seq_len=state.max_seq_len)},
        ),
    )
    modules("vllm.models.deepseek_v4.attention", DeepseekV4Indexer=Indexer)
    modules(
        "vllm.models.deepseek_v4.nvidia.flashmla", DeepseekV4FlashMLAAttention=Attention
    )
    modules("vllm.models.deepseek_v4.nvidia.model", DeepseekV4ForCausalLM=Model)
    modules("vllm.model_executor.models.utils", WeightsMapper=object)
    modules(
        "vllm.v1.worker.gpu.model_states.default", DefaultModelState=DefaultModelState
    )

    base = "vllm_sail/models/deepseek_v4"
    indexer = load_patch(f"{base}/indexer.py")
    modules(
        "vllm_sail.models.deepseek_v4.indexer",
        graph_warmup=indexer.graph_warmup,
        DeepseekV4Indexer=indexer.DeepseekV4Indexer,
    )
    model_state = load_patch(f"{base}/model_state.py")
    modules(
        "vllm_sail.models.deepseek_v4.model_state",
        DeepseekV4ModelState=model_state.DeepseekV4ModelState,
    )
    modules(
        "vllm_sail.models.deepseek_v4.ops.o_proj",
        compute_fp8_einsum_recipe=lambda: (None, False),
        deep_gemm_fp8_channel_o_proj=None,
        deep_gemm_fp8_o_proj=None,
        deep_gemm_int8_o_proj=None,
    )
    attention_cls = load_patch(f"{base}/flashmla.py").DeepseekV4FlashMLAAttention
    model_cls = load_patch(f"{base}/model.py").DeepseekV4ForCausalLM
    config = NS(model_config=NS(hf_config=NS()))
    text_model = model_cls(vllm_config=config)

    def get_vl_model():
        class UpstreamVLModel:
            language_model = text_model.forward

            def forward(self, input_ids, positions, intermediate, embeds, **kwargs):
                return self.language_model(input_ids, positions, intermediate, embeds)

        modules(
            "vllm.models.deepseek_v4.common.vl_model",
            DeepseekV4ForConditionalGeneration=UpstreamVLModel,
        )
        return load_patch(f"{base}/vl_model.py").DeepseekV4ForConditionalGeneration()

    def run():
        return text_model.forward(None, "pos")

    def capture(prepare=None, *, stream_capturing=True, vl=False):
        model = get_vl_model() if vl else text_model
        dummy_inputs = model.get_model_state_cls()().prepare_dummy_inputs(1, 1)
        assert dummy_inputs["positions"] == "dummy-pos"
        model.forward(None, **dummy_inputs)
        if prepare is not None:
            prepare()
        state.mode = graph_mode.PIECEWISE
        state.capturing = stream_capturing
        try:
            return model.forward(None, **dummy_inputs)
        finally:
            state.capturing = False
            state.mode = graph_mode.NONE

    return state, capture, run


@pytest.mark.parametrize("vl", [False, True], ids=["text", "vl"])
def test_short_context_projection_is_ready_before_capture(harness, vl):
    state, capture, run = harness
    assert run() == (None, None, None)
    assert state.calls == 0
    capture(vl=vl)
    assert state.ready
    assert state.calls == 2
    assert state.quant_calls == 1
    run()
    assert state.calls == 2  # ordinary short-context inference stays cheap


def test_warmup_scope_restores_on_error(harness):
    state, capture, run = harness
    state.fail = True
    with pytest.raises(ValueError, match="warmup failed"):
        capture()
    state.fail = False
    before = state.calls
    run()
    assert state.calls == before


def test_warmup_scope_ends_before_capture_preparation(harness):
    state, capture, run = harness

    def prepare():
        assert run() == (None, None, None)
        assert state.calls == 1

    capture(prepare=prepare)
    assert state.calls == 2


def test_piecewise_forward_outside_capture_stream_does_not_prewarm(harness):
    state, capture, _ = harness
    capture(stream_capturing=False)
    assert state.calls == 1


def test_non_ppu_keeps_original_behavior(harness):
    state, capture, _ = harness
    state.ppu = False
    with pytest.raises(RuntimeError, match="STREAM_CAPTURE_UNSUPPORTED"):
        capture()
    assert state.calls == 0


def test_long_context_warmup_does_not_duplicate_projection(harness):
    state, capture, _ = harness
    state.max_seq_len = 8192
    capture()
    assert state.calls == 2


@pytest.fixture
def draft_capture(modules, harness):
    state, _, run = harness

    class CudaGraphManager:
        def __init__(self, draft_arch, factory_uses_warmup_flag):
            self.vllm_config = NS(
                speculative_config=NS(draft_model_config=NS(architectures=[draft_arch]))
            )
            self.factory_uses_warmup_flag = factory_uses_warmup_flag

        def capture(self, create_forward_fn, *, stream_capturing):
            warmup_kwargs = {"warmup": True} if self.factory_uses_warmup_flag else {}
            record_kwargs = {"warmup": False} if self.factory_uses_warmup_flag else {}
            forward = create_forward_fn("descriptor", **warmup_kwargs)
            forward("none")
            assert run() == (None, None, None)
            state.capturing = stream_capturing
            try:
                forward("piecewise")
                create_forward_fn("descriptor", **record_kwargs)("full")
            finally:
                state.capturing = False

    class SpeculatorCudaGraphManager(CudaGraphManager):
        pass

    class DFlashCudaGraphManager(CudaGraphManager):
        pass

    class DFlashSpeculator:
        def __init__(self, *, use_dspark=True, device="cuda:0"):
            self.device = device
            self.vllm_config = NS(speculative_config=NS(use_dspark=lambda: use_dspark))

        def capture(self):
            state.spec_capture_events.append(("capture", self.device))
            return "captured"

    modules("vllm.v1.worker.gpu.cudagraph_utils", CudaGraphManager=CudaGraphManager)
    modules(
        "vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils",
        SpeculatorCudaGraphManager=SpeculatorCudaGraphManager,
    )
    modules(
        "vllm.v1.worker.gpu.spec_decode.dflash.cudagraph",
        DFlashCudaGraphManager=DFlashCudaGraphManager,
    )
    modules(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator",
        DFlashSpeculator=DFlashSpeculator,
    )
    native_capture = CudaGraphManager.capture
    load_patch("vllm_sail/patch/enhancement/models/deepseek_v4_graph_warmup.py")
    state.native_capture = staticmethod(native_capture)
    state.speculator_cls = DFlashSpeculator
    managers = {
        "target": CudaGraphManager,
        "mtp": SpeculatorCudaGraphManager,
        "dspark": DFlashCudaGraphManager,
    }

    def capture(
        manager, arch, *, stream_capturing=False, factory_uses_warmup_flag=True
    ):
        def create_forward_fn(desc, **kwargs):
            assert desc == "descriptor"
            assert ("warmup" in kwargs) == factory_uses_warmup_flag

            def forward(mode):
                state.mode = mode
                return run()

            return forward

        managers[manager](arch, factory_uses_warmup_flag).capture(
            create_forward_fn, stream_capturing=stream_capturing
        )

    return state, capture


@pytest.mark.parametrize(
    ("manager", "arch"),
    [("mtp", "DeepSeekV4MTPModel"), ("dspark", "DSparkDraftModel")],
)
@pytest.mark.parametrize("stream_capturing", [True, False], ids=["capture", "eager"])
@pytest.mark.parametrize(
    "factory_uses_warmup_flag", [True, False], ids=["current-pin", "post-70190"]
)
def test_draft_graph_warms_only_eager_capture_forward(
    draft_capture, manager, arch, stream_capturing, factory_uses_warmup_flag
):
    state, capture = draft_capture
    capture(
        manager,
        arch,
        stream_capturing=stream_capturing,
        factory_uses_warmup_flag=factory_uses_warmup_flag,
    )
    assert state.calls == (3 if stream_capturing else 1)


@pytest.mark.parametrize("uniform", [False, True], ids=["routing", "uniform"])
def test_uniform_simulation_captures_in_inference_mode(
    draft_capture, modules, harness, uniform
):
    """Uniform routing re-binds upstream's capture so each new graph gets its RNG."""
    state, capture = draft_capture

    def inference_mode():
        def decorate(fn):
            @wraps(fn)
            def wrapped(*args, **kwargs):
                state.inference = True
                try:
                    return fn(*args, **kwargs)
                finally:
                    state.inference = False

            return wrapped

        return decorate

    def uniform_capture(self, create_forward_fn, *args, **kwargs):
        # Stands in for the borrowed upstream body: the patch restores its
        # inference-mode decorator and must hand over the warmed-up factory.
        assert state.inference
        state.uniform_calls += 1
        return state.native_capture(self, create_forward_fn, stream_capturing=True)

    state.uniform_calls = 0
    state.inference = False
    modules("torch", inference_mode=inference_mode)
    modules(
        "vllm.envs",
        VLLM_MOE_ROUTING_SIMULATION_STRATEGY="fused_uniform_random" if uniform else "",
    )
    modules(
        "vllm_sail.patch._upstream.simulated_router_graphs",
        capture=inference_mode()(uniform_capture),
    )

    capture("mtp", "DeepSeekV4MTPModel", stream_capturing=True)

    assert state.calls == 3
    assert state.uniform_calls == int(uniform)
    assert not state.inference


@pytest.mark.parametrize(
    ("manager", "arch", "ppu"),
    [
        ("mtp", "OtherMTPModel", True),
        ("dspark", "DSparkV41DraftModel", True),
        ("target", "DeepSeekV4MTPModel", True),
        ("mtp", "DeepSeekV4MTPModel", False),
    ],
)
def test_other_graph_managers_keep_original_behavior(draft_capture, manager, arch, ppu):
    state, capture = draft_capture
    state.ppu = ppu
    capture(manager, arch)
    assert state.calls == 0


def test_draft_warmup_scope_restores_on_error(draft_capture, harness):
    state, capture = draft_capture
    _, _, run = harness
    state.fail = True
    with pytest.raises(ValueError, match="warmup failed"):
        capture("mtp", "DeepSeekV4MTPModel")
    state.fail = False
    assert run() == (None, None, None)
    assert state.calls == 1


@pytest.mark.parametrize(
    ("ppu", "use_dspark", "should_sync"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_dspark_speculator_capture_synchronizes_device_before_warmup(
    draft_capture, ppu, use_dspark, should_sync
):
    state, _ = draft_capture
    state.ppu = ppu
    speculator = state.speculator_cls(use_dspark=use_dspark, device="cuda:3")
    assert speculator.capture() == "captured"
    expected = (
        [("sync", "cuda:3"), ("capture", "cuda:3")]
        if should_sync
        else [("capture", "cuda:3")]
    )
    assert state.spec_capture_events == expected
