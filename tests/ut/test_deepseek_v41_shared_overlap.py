# SPDX-License-Identifier: Apache-2.0
"""Run the installed V4.1 wrappers against CPU stream and layer doubles."""

import ast
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition


@pytest.mark.upstream_source
def test_routing_matches_pinned_forward(upstream_source_root):
    upstream = definition(
        upstream_source_root / "vllm/models/deepseek_v4/nvidia/model.py",
        "DeepseekV4MoE.forward",
    )
    patch = definition(
        ROOT / "vllm_sail/patch/enhancement/models/deepseek_v41_moe.py", "_forward"
    )

    def routing(body):
        start = next(
            i
            for i, stmt in enumerate(body)
            if isinstance(stmt, ast.Assign)
            and ast.unparse(stmt.targets[0]) == "gate_threshold"
        )
        return [ast.dump(node) for node in body[start : start + 2]]

    assert routing(upstream.body) == routing(patch.body)


@pytest.fixture
def setup_overlap(modules):
    calls = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            calls.append((self.name, "wait", other.name))

    main, aux = Stream("main"), Stream("aux")

    class Tensor:
        shape = (48, 5120)

        def record_stream(self, stream):
            calls.append(("record", stream.name))

        def add_(self, other):
            calls.append(("add", other))

        def view(self, shape):
            assert shape == self.shape
            return self

    class Experts:
        mma_type = "fp4xfp4"

        def __call__(self, x, weights, ids, shared):
            calls.append(("experts", weights, ids, shared))
            result = Tensor()
            result.shape = x.shape
            return result

    class Gate:
        tid2eid = None
        e_score_correction_bias = None
        weight = NS(shape=(256, 5120))

        def __call__(self, x):
            calls.append("gate")
            return "logits", None

    class Base:
        def forward(self, x, ids, metadata):
            calls.append("serial")
            return x

    class MoE(Base):
        def __init__(self, vllm_config, prefix=""):
            self.use_native_mega_moe = True
            self.use_mega_gate = True
            self.experts = Experts()
            self.gate = Gate()
            self.tp_size = 1
            self.use_sequence_parallel = False
            self.n_activated_experts = 6
            self.scoring_func = "sqrtsoftplus"
            self.routed_scaling_factor = 1.0
            self.ep_rank = 0
            self.hash_indices_dtype = "int64"
            self.renormalize = True

        def shared_experts(self, x):
            calls.append("shared")
            return shared

    def mega_gate(*args, **kwargs):
        calls.append(("mega_gate", kwargs["image_token_mask"]))
        return "weights", "ids"

    def topk(**kwargs):
        calls.append(("topk", kwargs["gating_output"]))
        return "weights", "ids"

    class SWA:
        num_prefills = 0
        num_decodes = num_decode_tokens = 48

    shared = Tensor()
    swa = SWA()
    ctx = NS(attn_metadata={"swa": swa})
    modules("torch", cuda=NS(current_stream=lambda: main, stream=nullcontext))
    modules("vllm.utils.torch_utils", aux_stream=lambda: aux)
    modules("vllm.envs", VLLM_DISABLE_SHARED_EXPERTS_STREAM=False)
    modules(
        "vllm.platforms",
        current_platform=NS(
            is_ppu=lambda: True, is_device_capability=lambda n: n == 89
        ),
    )
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: ctx,
        is_forward_context_available=lambda: True,
    )
    modules(
        "vllm.v1.attention.backends.mla.sparse_swa",
        DeepseekSparseSWAMetadata=SWA,
    )
    modules(
        "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe",
        PPUDeepGemmMegaMoEExperts=Experts,
    )
    modules(
        "vllm.model_executor.models.utils",
        extract_layer_index=lambda prefix: int(prefix.split(".")[-2]),
    )
    modules("vllm.models.deepseek_v41.nvidia.model", DeepseekV4MoE=MoE)
    modules(
        "vllm.models.deepseek_v4.nvidia.model",
        bf16_mega_gate=mega_gate,
        fused_topk_bias=topk,
    )
    envs = modules(
        "vllm_sail.envs",
        VLLM_SAIL_MEGA_MOE_SHARED_EXPERT_OVERLAP=True,
        VLLM_SAIL_MEGA_MOE_SHARED_EXPERT_MAX_TOKENS=64,
    )
    load_patch("vllm_sail/patch/enhancement/models/deepseek_v41_moe.py")
    config = NS(
        parallel_config=NS(enable_eplb=False, enable_dbo=False),
        speculative_config=None,
        lora_config=None,
    )
    return NS(
        layer=lambda prefix="": MoE(config, prefix=prefix),
        config=config,
        envs=envs,
        swa=swa,
        ctx=ctx,
        x=Tensor(),
        shared=shared,
        calls=calls,
    )


@pytest.mark.parametrize("tokens", [17, 48, 64])
def test_join_after_routed_execution(setup_overlap, tokens):
    h = setup_overlap
    h.swa.num_decodes = h.swa.num_decode_tokens = tokens
    h.shared.shape = h.x.shape = (tokens, 5120)
    layer = h.layer()
    meta = NS(image_token_mask="mask")
    layer.forward(h.x, None, meta)
    assert h.calls == [
        ("record", "aux"),
        ("aux", "wait", "main"),
        "shared",
        ("mega_gate", "mask"),
        ("experts", "weights", "ids", None),
        ("main", "wait", "aux"),
        ("record", "main"),
        ("add", h.shared),
    ]


@pytest.mark.parametrize(
    "case",
    [
        "off",
        "small",
        "large",
        "mixed",
        "prefill",
        "multi_token",
        "missing",
        "missing_gate_metadata",
        "dbo",
        "eplb",
    ],
)
def test_native_fallback(setup_overlap, case):
    h = setup_overlap
    metadata = NS()
    if case == "off":
        h.envs.VLLM_SAIL_MEGA_MOE_SHARED_EXPERT_OVERLAP = False
    elif case in ("small", "large"):
        h.x.shape = (16 if case == "small" else 65, 5120)
    elif case == "mixed":
        h.swa.num_prefills = 1
    elif case == "prefill":
        h.swa.num_prefills = 1
        h.swa.num_decodes = h.swa.num_decode_tokens = 0
    elif case == "missing_gate_metadata":
        metadata = None
    elif case == "multi_token":
        h.swa.num_decodes = 24
    elif case == "missing":
        h.ctx.attn_metadata = None
    else:
        setattr(h.config.parallel_config, f"enable_{case}", True)
    assert h.layer().forward(h.x, None, metadata) is h.x
    assert h.calls == ["serial"]


@pytest.mark.parametrize(
    "case", ["verify", "disabled", "draft", "adaptive", "other", "width", "mixed"]
)
@pytest.mark.parametrize("mega_gate", [True, False])
@pytest.mark.parametrize("gamma", [1, 2, 3, 5, 7])
def test_dspark_target_only(setup_overlap, case, mega_gate, gamma):
    h = setup_overlap
    h.envs.VLLM_SAIL_DSPARK_SHARED_OVERLAP = case != "disabled"
    h.config.model_config = NS(hf_config=NS(num_hidden_layers=40))
    h.config.speculative_config = NS(
        use_dspark=lambda: case != "other",
        num_speculative_tokens=gamma,
        enable_adaptive_verification=case == "adaptive",
    )
    h.swa.num_decodes = 1 if case == "width" else 48 // (gamma + 1)
    h.swa.num_prefills = int(case == "mixed")
    layer = h.layer("model.layers.40.ffn" if case == "draft" else "model.layers.3.ffn")
    layer.use_mega_gate = mega_gate
    layer.forward(h.x, None, NS(image_token_mask=None) if mega_gate else None)
    if case == "verify":
        assert "shared" in h.calls
        route = ("mega_gate", None) if mega_gate else "gate"
        assert h.calls.index("shared") < h.calls.index(route)
        if not mega_gate:
            assert ("topk", "logits") in h.calls
        assert ("experts", "weights", "ids", None) in h.calls
        assert h.calls[-1] == ("add", h.shared)
    else:
        assert h.calls == ["serial"]


@pytest.mark.parametrize("mega_gate, verify", [(True, True), (False, False)])
def test_missing_metadata_stays_serial(setup_overlap, mega_gate, verify):
    h = setup_overlap
    if verify:
        h.envs.VLLM_SAIL_DSPARK_SHARED_OVERLAP = True
        h.config.model_config = NS(hf_config=NS(num_hidden_layers=40))
        h.config.speculative_config = NS(
            use_dspark=lambda: True,
            num_speculative_tokens=3,
            enable_adaptive_verification=False,
        )
        h.swa.num_decodes = 12
    layer = h.layer("model.layers.3.ffn")
    layer.use_mega_gate = mega_gate
    assert layer.forward(h.x, None, None) is h.x
    assert h.calls == ["serial"]
