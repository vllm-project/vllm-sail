# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PPU DeepSeek V3.2 and GLM DSA backbone."""

from copy import copy

import torch
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2DecoderLayer,
    DeepseekV2ForCausalLM,
    DeepseekV2Model,
    DeepseekV2MoE,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    compute_skip_topk_layers,
    copy_pp_buffers,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    pp_topk_buffers,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)


@support_torch_compile
class DeepseekV32Model(torch.nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        from vllm.platforms import current_platform

        config = vllm_config.model_config.hf_config
        self.config = config
        self.device = current_platform.device_type
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.is_v32 = True
        self.use_mha = False
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        index_group_builder = SparseMLAIndexGroupBuilder(
            self.topk_indices_buffer,
            get_sparse_mla_index_group_max_rows(vllm_config),
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Match PP buffer ownership when GLM supplies explicit indexer_types.
        decoder_config = config
        if getattr(config, "indexer_types", None) is not None:
            decoder_config = copy(config)
            skip = compute_skip_topk_layers(config)
            decoder_config.index_topk_pattern = [
                "S" if i in skip else "F" for i in range(config.num_hidden_layers)
            ]
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV2DecoderLayer(
                vllm_config=vllm_config,
                config=decoder_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                index_group_builder=index_group_builder,
            ),
            prefix=f"{prefix}.layers",
        )
        parallel_config = vllm_config.parallel_config
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self, DeepseekV2MoE, enable_eplb=parallel_config.enable_eplb
        )
        self.num_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.aux_hidden_state_layers = tuple[int, ...]()

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.pp_buffers = pp_topk_buffers(
            config, self.topk_indices_buffer, range(config.num_hidden_layers)
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], self.hidden_size, self.pp_buffers
        )

    embed_input_ids = DeepseekV2Model.embed_input_ids
    load_weights = DeepseekV2Model.load_weights

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None and not get_pp_group().is_first_rank:
            copy_pp_buffers(intermediate_tensors, self.pp_buffers)
        result = DeepseekV2Model.forward(
            self, input_ids, positions, intermediate_tensors, inputs_embeds
        )
        if isinstance(result, IntermediateTensors):
            for name, buffer in self.pp_buffers.items():
                result.tensors[name] = buffer[: positions.shape[0]]
        return result


class DeepseekV32ForCausalLM(DeepseekV2ForCausalLM):
    """DeepSeek V3.2 with SAIL-managed DSA pipeline state."""

    model_cls = DeepseekV32Model


class GlmMoeDsaForCausalLM(DeepseekV32ForCausalLM):
    """GLM DSA checkpoints share the V3.2 backbone and loader."""
