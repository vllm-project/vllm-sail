# SPDX-License-Identifier: Apache-2.0
"""V3.2 draft contracts using CPU tensors and a single-rank decoder double."""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.requires_runtime


@pytest.fixture
def draft(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm.config import CompilationMode

    from vllm_sail.models.deepseek_v32 import mtp

    class Head(torch.nn.Module):
        def __init__(self, config, prefix, quant_config):
            super().__init__()
            self.head = torch.nn.Linear(2, 3, bias=False)

        def forward(self, hidden):
            return hidden * 3

    class Decoder(torch.nn.Module):
        def __init__(
            self,
            vllm_config,
            prefix,
            *,
            config,
            topk_indices_buffer,
            index_group_builder,
        ):
            super().__init__()
            self.use_sequence_parallel_moe = False
            self.mlp = torch.nn.Identity()
            self.self_attn = torch.nn.Module()
            self.self_attn.mla_attn = SimpleNamespace(
                skip_topk=False, topk_indices_buffer=topk_indices_buffer
            )
            self.self_attn.indexer = torch.nn.Module()
            self.self_attn.indexer.wk = torch.nn.Linear(2, 2, bias=False)
            self.self_attn.indexer.wk.weight_scale = torch.nn.Parameter(torch.zeros(2))

        def forward(self, positions, hidden, residual):
            assert residual is None
            return hidden, torch.ones_like(hidden)

    class Logits:
        def __init__(self, vocab_size):
            pass

        def __call__(self, head, hidden):
            return head(hidden)

        def get_top_tokens(self, head, hidden):
            return head(hidden).argmax(dim=-1)

    monkeypatch.setattr(mtp, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(mtp, "DeepseekV2DecoderLayer", Decoder)
    monkeypatch.setattr(mtp, "SharedHead", Head)
    monkeypatch.setattr(mtp, "RMSNorm", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(mtp, "LogitsProcessor", Logits)
    monkeypatch.setattr(
        mtp, "VocabParallelEmbedding", lambda n, h, **kw: torch.nn.Embedding(n, h)
    )
    hf = SimpleNamespace(
        num_hidden_layers=4,
        num_nextn_predict_layers=2,
        hidden_size=2,
        vocab_size=3,
        rms_norm_eps=1e-5,
        index_topk=2,
        n_routed_experts=1,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=hf),
            num_speculative_tokens=2,
            max_num_new_slots_for_drafting=0,
        ),
        quant_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=5, max_num_seqs=2),
        parallel_config=SimpleNamespace(enable_eplb=False),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    return mtp.DeepseekV32MTP(vllm_config=config)


@pytest.mark.parametrize(
    "model_type,architecture",
    [
        ("glm_moe_dsa", "GlmMoeDsaForCausalLM"),
        ("deepseek_v32", "DeepseekV32ForCausalLM"),
    ],
)
def test_target_selects_sail_draft(model_type, architecture):
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from transformers import PretrainedConfig
    from vllm.config import SpeculativeConfig

    from vllm_sail.models import _PPU_MODELS

    hf = PretrainedConfig(architectures=[architecture], num_nextn_predict_layers=1)
    hf.model_type = model_type
    resolved = SpeculativeConfig.hf_config_override(hf)
    assert _PPU_MODELS[resolved.architectures[0]] == (
        "vllm_sail.models.deepseek_v32.mtp:DeepseekV32MTP"
    )


def test_mtp_checkpoint_ownership_and_reload(draft):
    import torch

    weights = {
        "model.embed_tokens.weight": torch.full((3, 2), 7.0),
        "model.layers.4.self_attn.indexer.wk.weight_scale": torch.tensor([2.0, 3.0]),
        "model.layers.5.eh_proj.weight": torch.full((2, 4), 11.0),
    }
    main = "model.layers.1.self_attn.indexer.wk.weight_scale"
    assert draft.is_unused_checkpoint_weight(main)
    assert not any(draft.is_unused_checkpoint_weight(name) for name in weights)
    names = dict(draft.named_parameters())
    destinations = [
        "model.embed_tokens.weight",
        "model.layers.4.mtp_block.self_attn.indexer.wk.weight_scale",
        "model.layers.5.eh_proj.weight",
    ]
    for offset in (0, 1):
        values = [(key, tensor + offset) for key, tensor in weights.items()]
        assert draft.load_weights([(main, torch.empty(0)), *values]) == set(
            destinations
        )
        for name, (_, value) in zip(destinations, values, strict=True):
            torch.testing.assert_close(names[name], value)


def test_proposer_steps_and_topk_compaction(draft):
    import torch

    predictor = draft.model
    buffer = predictor.topk_indices_buffer
    buffer.copy_(torch.arange(10).reshape(5, 2))
    slots = torch.tensor([3, 0])
    expected = buffer[slots]
    predictor.compact_topk_indices(slots)
    torch.testing.assert_close(buffer[:2], expected)
    for skip in (True, False):
        predictor.set_skip_topk(skip)
        for layer in predictor.layers.values():
            mla = layer.mtp_block.self_attn.mla_attn
            assert mla.skip_topk is skip
            assert mla.topk_indices_buffer is buffer

    ids = torch.tensor([1, 2])
    positions = torch.tensor([0, 3])
    previous = torch.ones(2, 2)
    embeds = draft.embed_input_ids(ids)
    for step, absolute in enumerate(("4", "5", "4")):
        layer = predictor.layers[absolute]
        inputs = torch.where(positions[:, None] == 0, 0, embeds)
        expected = layer.eh_proj(torch.cat((inputs, previous), dim=-1)) + 1
        pre, recycled = draft(
            ids,
            positions,
            previous,
            inputs_embeds=embeds if step else None,
            spec_step_idx=step,
        )
        torch.testing.assert_close(pre, expected)
        torch.testing.assert_close(recycled, expected * 3)
        logits = draft.compute_logits(pre, step)
        torch.testing.assert_close(logits, layer.shared_head.head(recycled))
        torch.testing.assert_close(
            draft.get_top_tokens(pre, step), logits.argmax(dim=-1)
        )
        previous = recycled


def test_sequence_parallel_draft_gathers_and_trims_padding(draft, monkeypatch):
    import torch

    from vllm_sail.models.deepseek_v32 import mtp

    layer = draft.model.layer_for_step(0)
    layer.mtp_block.use_sequence_parallel_moe = True
    embeds = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    previous = torch.ones_like(embeds)
    projected = layer.eh_proj(torch.cat((embeds, previous), dim=-1))

    def decoder_forward(positions, hidden, residual):
        assert residual is None
        torch.testing.assert_close(hidden, projected)
        # The legacy decoder shards at the MoE boundary, after MLA.
        return hidden[:2], torch.ones_like(hidden[:2])

    def gather(rows, dim):
        assert dim == 0
        return torch.cat((rows, rows.new_tensor([[11.0, 13.0], [99.0, 99.0]])))

    monkeypatch.setattr(layer.mtp_block, "forward", decoder_forward)
    monkeypatch.setattr(mtp, "tensor_model_parallel_all_gather", gather)
    expected = torch.cat((projected[:2] + 1, projected.new_tensor([[11.0, 13.0]])))
    pre, recycled = draft(None, torch.arange(1, 4), previous, inputs_embeds=embeds)
    torch.testing.assert_close(pre, expected)
    torch.testing.assert_close(recycled, expected * 3)
