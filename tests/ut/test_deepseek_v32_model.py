# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the PPU V3.2 backbone with the pinned vLLM source."""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.requires_runtime


def test_glm_shared_indexer_crosses_pipeline_boundary(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm import platforms
    from vllm.config import CompilationMode
    from vllm.distributed import parallel_state
    from vllm.model_executor.models import deepseek_v2

    from vllm_sail.models.deepseek_v32 import model

    # Rank 1 starts with a shared indexer. Its first layer must consume
    # the top-k computed on rank 0, even when the frequency default is 1.
    group = SimpleNamespace(
        rank_in_group=1, world_size=3, is_first_rank=False, is_last_rank=False
    )
    hf_config = SimpleNamespace(
        vocab_size=4,
        hidden_size=2,
        num_hidden_layers=6,
        index_topk=2,
        indexer_types=["full", "full", "shared", "full", "shared", "full"],
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            use_sequence_parallel_moe=False,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        quant_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    seen = []

    class Decoder(torch.nn.Module):
        use_sequence_parallel_moe = False

        def forward(self, positions, states, residual, llama_4_scaling):
            return states, torch.zeros_like(states)

    def decoder(*, config, prefix, topk_indices_buffer, **kwargs):
        layer_idx = int(prefix.split(".")[-1])
        seen.append((config.index_topk_pattern[layer_idx], topk_indices_buffer))
        return Decoder()

    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(device_type="cpu")
    )
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(model, "get_pp_group", lambda: group)
    monkeypatch.setattr(deepseek_v2, "get_pp_group", lambda: group)
    monkeypatch.setattr(model, "DeepseekV2DecoderLayer", decoder)
    backbone = model.GlmMoeDsaForCausalLM.model_cls(vllm_config=config, prefix="model")
    assert [kind for kind, _ in seen] == ["S", "F"]
    assert all(buffer is backbone.topk_indices_buffer for _, buffer in seen)
    assert not hasattr(hf_config, "index_topk_pattern")

    incoming = backbone.make_empty_intermediate_tensors(3, torch.float32, "cpu")
    incoming["topk_indices"].fill_(17)
    result = backbone(None, torch.arange(3), incoming)
    assert result["topk_indices"].data_ptr() == backbone.topk_indices_buffer.data_ptr()
    torch.testing.assert_close(result["topk_indices"], incoming["topk_indices"])


def test_checkpoint_loads_split_indexer_and_skips_shared_and_draft_layers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm_sail.models.deepseek_v32.model import DeepseekV32Model

    model = DeepseekV32Model.__new__(DeepseekV32Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        num_hidden_layers=2, num_nextn_predict_layers=1, n_routed_experts=1
    )
    model.fused_shared_expert_layers = frozenset()
    model.num_redundant_experts = 0
    model.use_mha = False
    model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    attn = model.layers[0].self_attn = torch.nn.Module()
    indexer = attn.indexer = torch.nn.Module()
    indexer.wk = torch.nn.Linear(2, 2, bias=False)
    indexer.wk.weight_scale = torch.nn.Parameter(torch.zeros(2))
    indexer.weights_proj = torch.nn.Linear(2, 1, bias=False)
    weights = {
        name: torch.full_like(param, i + 1)
        for i, (name, param) in enumerate(model.named_parameters())
    }
    loaded = model.load_weights(
        [
            *weights.items(),
            ("layers.1.self_attn.indexer.wk.weight", torch.empty(0)),
            ("layers.2.enorm.weight", torch.empty(0)),
        ]
    )
    assert loaded == weights.keys()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param, weights[name])


def test_main_and_draft_use_legacy_decoder_for_backend_selection():
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer

    from vllm_sail.models.deepseek_v32 import model, mtp

    assert model.DeepseekV2DecoderLayer is DeepseekV2DecoderLayer
    assert mtp.DeepseekV2DecoderLayer is DeepseekV2DecoderLayer
