# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Schedule the V4.1 shared MLP before MegaGate on eligible decode batches."""

from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.patch.utils import PATCH_MARKER, patch

_MODULE = "vllm.models.deepseek_v41.nvidia.model"
_REASON = (
    "Native MegaMoE receives shared experts after routing. Only the model "
    "can launch the shared MLP before MegaGate and join after routed execution."
)
_REMOVE = (
    "Upstream native DeepSeek V4.1 MegaMoE schedules shared experts before routing."
)


# PPU MODIFICATION: begin
def _target_verify(config, prefix):
    spec = config.speculative_config
    if (
        spec is None
        or not envs.VLLM_SAIL_DSPARK_SHARED_OVERLAP
        or not spec.use_dspark()
        or spec.num_speculative_tokens <= 0
        or spec.enable_adaptive_verification
        or not prefix
    ):
        return False
    from vllm.model_executor.models.utils import extract_layer_index

    return extract_layer_index(prefix) < config.model_config.hf_config.num_hidden_layers


def _overlap_stream(layer, config, verify):
    # PPU MODIFICATION: end
    if not envs.VLLM_SAIL_MEGA_MOE_SHARED_EXPERT_OVERLAP:
        return None

    from vllm import envs as upstream_envs
    from vllm.utils.torch_utils import aux_stream

    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
        PPUDeepGemmMegaMoEExperts,
    )

    parallel = config.parallel_config
    if (
        not current_platform.is_ppu()
        or not current_platform.is_device_capability(89)
        or upstream_envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
        or not layer.use_native_mega_moe
        or not isinstance(layer.experts, PPUDeepGemmMegaMoEExperts)
        or layer.experts.mma_type != "fp4xfp4"
        or layer.shared_experts is None
        or layer.tp_size != 1
        or layer.use_sequence_parallel
        or parallel.enable_eplb
        or parallel.enable_dbo
        # PPU MODIFICATION: begin
        or (config.speculative_config is not None and not verify)
        # PPU MODIFICATION: end
        or config.lora_config is not None
        or layer.gate.tid2eid is not None
    ):
        return None
    return aux_stream()


@patch(
    _MODULE,
    "DeepseekV4MoE.__init__",
    reason=_REASON,
    remove_when=_REMOVE,
)
def _init(self, vllm_config, *args, **kwargs):
    original = getattr(_init, PATCH_MARKER)[f"{_MODULE}.DeepseekV4MoE.__init__"]
    original(self, vllm_config, *args, **kwargs)
    # PPU MODIFICATION: begin
    prefix = args[0] if args else kwargs.get("prefix", "")
    verify = _target_verify(vllm_config, prefix)
    self._sail_decode_width = (
        vllm_config.speculative_config.num_speculative_tokens + 1 if verify else 1
    )
    from vllm_sail.models.deepseek_v41.flash_dispatch import overlap_role

    self._sail_role = overlap_role(vllm_config, prefix)
    if (
        getattr(envs, "VLLM_SAIL_DSV41_MASK_I32", False)
        and self._sail_role == "target"
        and current_platform.is_ppu()
        and current_platform.is_device_capability(89)
        and self.use_native_mega_moe
        and not self.use_mega_gate
        and self.gate.tid2eid is None
    ):
        from vllm_sail.models.deepseek_v41.masked_route import mask_route

        self.experts._sail_mask_route = mask_route
    draft = (
        self._sail_role == "draft"
        and envs.VLLM_SAIL_DSPARK_SHARED_OVERLAP
        and not self.use_mega_gate
    )
    self._sail_shared_stream = _overlap_stream(self, vllm_config, verify or draft)
    # PPU MODIFICATION: end
    if self._sail_shared_stream is not None:
        self._sail_shared_limit = envs.VLLM_SAIL_MEGA_MOE_SHARED_EXPERT_MAX_TOKENS


# PPU MODIFICATION: begin
def _schedule(layer, rows):
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    from vllm_sail.models.deepseek_v41.flash_dispatch import shared_schedule

    role = getattr(layer, "_sail_role", None)
    if not role or layer.use_mega_gate or not is_forward_context_available():
        return None
    ctx = get_forward_context()
    if not isinstance(ctx.attn_metadata, dict):
        return None
    replay = getattr(layer, "_sail_replay", None)
    batch = getattr(replay, "replay_batch", None)
    if batch is not None and batch.forward_context.attn_metadata is ctx.attn_metadata:
        role = "tail"
    for item in ctx.attn_metadata.values():
        if isinstance(item, DeepseekSparseSWAMetadata):
            return shared_schedule(
                role, rows, item, layer._sail_decode_width, layer._sail_shared_limit
            )
    return None


def _decode_only(width, rows):
    # PPU MODIFICATION: end
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, dict):
        for item in metadata.values():
            if isinstance(item, DeepseekSparseSWAMetadata):
                return (
                    item.num_prefills == 0
                    and item.num_decodes > 0
                    # PPU MODIFICATION: begin
                    and item.num_decode_tokens == rows == item.num_decodes * width
                    # PPU MODIFICATION: end
                )
    return False


@patch(
    _MODULE,
    "DeepseekV4MoE.forward",
    reason=_REASON,
    remove_when=_REMOVE,
)
def _forward(self, hidden_states, input_ids=None, mega_gate_metadata=None):
    original = getattr(_forward, PATCH_MARKER)[f"{_MODULE}.DeepseekV4MoE.forward"]
    stream = self._sail_shared_stream
    # PPU MODIFICATION: begin
    schedule = _schedule(self, hidden_states.shape[0]) if stream is not None else None
    if schedule == "up":
        from .deepseek_v4 import _finish_shared_fp8, _supports_shared_fp8

        if not envs.VLLM_SAIL_FUSE_SHARED_SILU_FP8 or not _supports_shared_fp8(
            self.shared_experts
        ):
            schedule = None
    # PPU MODIFICATION: end
    # PPU MODIFICATION: begin
    # GateLinear computes its own logits for fixed-width verification.
    # Keep the original fallback for other batches or missing MegaGate inputs.
    # PPU MODIFICATION: end
    if (
        stream is None
        or (
            schedule is None
            and not 0 < hidden_states.shape[0] <= self._sail_shared_limit
        )
        or (self._sail_role == "draft" and schedule is None)
        # PPU MODIFICATION: begin
        or (
            schedule is None
            and mega_gate_metadata is None
            and (self.use_mega_gate or self._sail_decode_width <= 1)
        )
        # PPU MODIFICATION: end
        or (getattr(self.gate, "bias_vl", None) is not None and input_ids is None)
        # PPU MODIFICATION: begin
        or (
            schedule is None
            and not _decode_only(self._sail_decode_width, hidden_states.shape[0])
        )
        # PPU MODIFICATION: end
    ):
        return original(self, hidden_states, input_ids, mega_gate_metadata)

    import torch
    from vllm.models.deepseek_v4.nvidia.model import bf16_mega_gate, fused_topk_bias

    main = torch.cuda.current_stream()
    if stream == main:
        return original(self, hidden_states, input_ids, mega_gate_metadata)

    # PPU MODIFICATION: begin
    hidden_states.record_stream(stream)
    stream.wait_stream(main)
    with torch.cuda.stream(stream):
        if schedule == "up":
            shared, _ = self.shared_experts.gate_up_proj(hidden_states)
        else:
            shared = self.shared_experts(hidden_states)

    # Keep routing identical to vllm.models.deepseek_v4.nvidia.model.DeepseekV4MoE.
    bias_vl = getattr(self.gate, "bias_vl", None)
    # PPU MODIFICATION: end
    # Small local padded batches favor GateLinear; 128-expert gates cross earlier.
    gate_threshold = 1 if self.gate.weight.shape[0] == 128 else 16
    if not self.use_mega_gate or hidden_states.shape[0] <= gate_threshold:
        router_logits, _ = self.gate(hidden_states)
        topk_weights, topk_ids = fused_topk_bias(
            hidden_states=hidden_states,
            gating_output=router_logits,
            scoring_func=self.scoring_func,
            e_score_correction_bias=self.gate.e_score_correction_bias.data
            if self.gate.e_score_correction_bias is not None
            else None,
            topk=self.n_activated_experts,
            renormalize=self.renormalize,
            indices_type=self.hash_indices_dtype,
            input_tokens=input_ids,
            hash_indices_table=self.gate.tid2eid,
            routed_scaling_factor=self.routed_scaling_factor,
            bias_vl=bias_vl.data if bias_vl is not None else None,
            image_sentinel_lo=self.image_sentinel_lo if bias_vl is not None else 0,
        )
    else:
        if mega_gate_metadata is None:
            raise RuntimeError(
                "MegaMoE routing metadata must be prepared once by the model."
            )

        unmapped_topk_idx = None
        fix_routing_mask = None
        if self.gate.tid2eid is not None:
            if mega_gate_metadata.safe_hash_input_ids is None:
                raise RuntimeError("Hash routing requires prepared input IDs.")
            if mega_gate_metadata.hash_token_mask is None:
                raise RuntimeError("Hash routing requires a prepared routing mask.")
            unmapped_topk_idx = self.gate.tid2eid[
                mega_gate_metadata.safe_hash_input_ids
            ]
            fix_routing_mask = mega_gate_metadata.hash_token_mask

        topk_weights, topk_ids = bf16_mega_gate(
            hidden_states,
            self.gate.weight,
            self.n_activated_experts,
            scoring_func=self.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            ep_rank=self.ep_rank,
            bias=self.gate.e_score_correction_bias.data
            if self.gate.e_score_correction_bias is not None
            else None,
            image_bias=bias_vl.data if bias_vl is not None else None,
            image_token_mask=mega_gate_metadata.image_token_mask,
            fix_routing_mask=fix_routing_mask,
            unmapped_topk_idx=unmapped_topk_idx,
        )
    # PPU MODIFICATION: begin
    # The shared MLP is already in flight. Suppress the backend's serial add.
    routed = self.experts(hidden_states, topk_weights, topk_ids, None)
    main.wait_stream(stream)
    shared.record_stream(main)
    if schedule == "up":
        shared = _finish_shared_fp8(self.shared_experts, shared)
    routed.add_(shared)
    return routed.view(hidden_states.shape)
    # PPU MODIFICATION: end
