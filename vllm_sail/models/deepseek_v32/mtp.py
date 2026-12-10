# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V3.2 / GLM DSA draft adapted from vLLM at baf1dbed."""

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_mtp import DeepSeekMTP, SharedHead
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2DecoderLayer,
    DeepseekV2MixtureOfExperts,
    DeepseekV2MoE,
)
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    get_fused_shared_expert_layers,
    get_spec_layer_idx_from_weight_name,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)


class DeepseekV32MultiTokenPredictorLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_buffer: torch.Tensor,
        index_group_builder: SparseMLAIndexGroupBuilder,
    ):
        super().__init__()
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.shared_head = SharedHead(config, prefix, vllm_config.quant_config)
        self.mtp_block = DeepseekV2DecoderLayer(
            vllm_config,
            prefix,
            config=config,
            topk_indices_buffer=topk_buffer,
            index_group_builder=index_group_builder,
        )

    def forward(
        self, positions: torch.Tensor, embeds: torch.Tensor, previous: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeds = torch.where(positions.unsqueeze(-1) == 0, 0, embeds)
        eh = torch.cat((self.enorm(embeds), self.hnorm(previous)), dim=-1)
        hidden, residual = self.mtp_block(positions, self.eh_proj(eh), residual=None)
        hidden = residual + hidden
        if self.mtp_block.use_sequence_parallel_moe:
            hidden = tensor_model_parallel_all_gather(hidden, 0)[: positions.shape[0]]
        # The proposer uses the first tensor for logits and recycles the second.
        return hidden, self.shared_head(hidden)


class DeepseekV32MultiTokenPredictor(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        # Step zero writes one row per token. Later steps (possibly on a
        # different nextn layer) reuse the compacted rows at the same address.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        index_group_builder = SparseMLAIndexGroupBuilder(
            self.topk_indices_buffer, get_sparse_mla_index_group_max_rows(vllm_config)
        )
        self.layers = nn.ModuleDict(
            {
                str(idx): DeepseekV32MultiTokenPredictorLayer(
                    vllm_config,
                    f"{prefix}.layers.{idx}",
                    self.topk_indices_buffer,
                    index_group_builder,
                )
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def set_skip_topk(self, skip: bool) -> None:
        for layer in self.layers.values():
            layer.mtp_block.self_attn.mla_attn.skip_topk = skip

    def compact_topk_indices(self, slot_ids: torch.Tensor) -> None:
        self.topk_indices_buffer[: slot_ids.numel()] = self.topk_indices_buffer[
            slot_ids
        ]

    def layer_for_step(self, spec_step_idx: int) -> DeepseekV32MultiTokenPredictorLayer:
        idx = self.mtp_start_layer_idx + spec_step_idx % self.num_mtp_layers
        return self.layers[str(idx)]

    def forward(
        self, input_ids, positions, previous_hidden_states, inputs_embeds, spec_step_idx
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        return self.layer_for_step(spec_step_idx)(
            positions, inputs_embeds, previous_hidden_states
        )


@support_torch_compile
class DeepseekV32MTP(nn.Module, DeepseekV2MixtureOfExperts, SupportsPP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = DeepseekV32MultiTokenPredictor(
            vllm_config, maybe_prefix(prefix, "model")
        )
        self.num_moe_layers = self.config.num_nextn_predict_layers
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.moe_mlp_layers = [
            layer.mtp_block.mlp
            for layer in self.model.layers.values()
            if isinstance(layer.mtp_block.mlp, DeepseekV2MoE)
        ]
        self.moe_layers = [mlp.experts for mlp in self.moe_mlp_layers]
        self.extract_moe_parameters(next(iter(self.moe_mlp_layers), None))
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self, DeepseekV2MoE, enable_eplb=vllm_config.parallel_config.enable_eplb
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], self.config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(
            input_ids, positions, hidden_states, inputs_embeds, spec_step_idx
        )

    def compute_logits(self, hidden_states: torch.Tensor, spec_step_idx: int = 0):
        head = self.model.layer_for_step(spec_step_idx).shared_head
        return self.model.logits_processor(head.head, head(hidden_states))

    def get_top_tokens(self, hidden_states: torch.Tensor, spec_step_idx: int = 0):
        head = self.model.layer_for_step(spec_step_idx).shared_head
        return self.model.logits_processor.get_top_tokens(
            head.head, head(hidden_states)
        )

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return (
            get_spec_layer_idx_from_weight_name(self.config, name) is None
            and "embed_tokens" not in name
        )

    # The absolute nextn layer numbers, mtp_block and split indexer parameters
    # have the same layout as the shared DeepSeek checkpoint loader.
    load_weights = DeepSeekMTP.load_weights
    _rewrite_spec_layer_name = DeepSeekMTP._rewrite_spec_layer_name
