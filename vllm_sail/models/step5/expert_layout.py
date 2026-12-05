# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from vllm_sail import envs


def build_ep64_layout() -> tuple[int, ...]:
    return tuple(
        expert
        for rank in range(64)
        for expert in (rank % 32, *range(32 + 5 * rank, 37 + 5 * rank))
    )


def build_replica_table(
    physical_to_logical: tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    slots = [[] for _ in range(352)]
    for physical, logical in enumerate(physical_to_logical):
        slots[logical].append(physical)
    return tuple((ids[0], ids[-1]) for ids in slots)


def validate_static_experts_config(vllm_config) -> bool:
    if not envs.VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS:
        return False
    model = vllm_config.model_config
    hf = model.hf_config
    if getattr(hf, "model_type", None) == "step5_mtp":
        spec = vllm_config.speculative_config
        if spec is None or model is not spec.draft_model_config:
            raise ValueError("Static Step5 experts require a matching target for MTP")
        model = spec.target_model_config
        hf = model.hf_config
    if getattr(hf, "model_type", None) not in ("step5", "step5_vl"):
        raise ValueError("Static experts are only supported for Step5")
    if model.quantization != "mxfp4" or model.hf_text_config.moe_num_experts != 352:
        raise ValueError("Static Step5 experts require the 352-expert MXFP4 model")
    parallel = vllm_config.parallel_config
    if (
        parallel.tensor_parallel_size != 4
        or parallel.data_parallel_size != 16
        or parallel.data_parallel_size_local != 2
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not parallel.enable_expert_parallel
        or parallel.enable_eplb
        or parallel.eplb_config.num_redundant_experts
        or parallel.enable_dbo
    ):
        raise ValueError(
            "Static Step5 experts require TP4/DP16/localDP2/PP1 without EPLB or DBO"
        )
    if (
        vllm_config.kernel_config.moe_backend != "deep_gemm_mega_moe"
        or parallel.all2all_backend != "deepep_low_latency"
        or envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE != "mxf4xmxf4"
    ):
        raise ValueError("Static Step5 experts require MXFP4 MegaMoE and DeepEP LL")
    if (
        vllm_config.model_config.enable_sleep_mode
        or model.enable_sleep_mode
        or vllm_config.aux_output_config.enable_return_routed_experts
    ):
        raise ValueError(
            "Static Step5 experts do not support sleep or routed-expert output"
        )
    return True


def validate_dynamic_eplb_config(vllm_config, *, skip_padding: bool) -> bool:
    parallel = vllm_config.parallel_config
    if not parallel.enable_eplb:
        return False
    model = vllm_config.model_config
    if model is None:
        return False
    if getattr(model.hf_config, "model_type", None) == "step5_mtp":
        spec = vllm_config.speculative_config
        if spec is None or model is not spec.draft_model_config:
            raise ValueError("Step5 EPLB requires a matching target for MTP")
        model = spec.target_model_config
    if getattr(model.hf_config, "model_type", None) not in ("step5", "step5_vl"):
        return False
    if vllm_config.kernel_config.moe_backend != "deep_gemm_mega_moe":
        return False
    if model.quantization != "mxfp4" or model.hf_text_config.moe_num_experts != 352:
        raise ValueError("Step5 MegaMoE EPLB requires 352 logical MXFP4 experts")
    if (
        not parallel.enable_expert_parallel
        or parallel.tensor_parallel_size != 4
        or parallel.data_parallel_size not in (2, 8, 16)
        or parallel.data_parallel_size_local != 2
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.enable_dbo
        or parallel.use_ubatching
        or parallel.enable_elastic_ep
    ):
        raise ValueError("Step5 MegaMoE EPLB requires fixed TP4/EP8, EP32 or EP64, PP1")
    if (
        envs.VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS
        or envs.VLLM_SAIL_MEGA_MOE_ULTRA_EP
        or envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE != "mxf4xmxf4"
    ):
        raise ValueError(
            "Step5 EPLB requires mxf4xmxf4 without static replicas or UltraEP"
        )
    config = parallel.eplb_config
    if envs.VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP and not config.use_async:
        raise ValueError("Step5 shared-expert overlap with EPLB requires async NIXL")
    if not skip_padding:
        raise ValueError("Step5 EPLB requires VLLM_MOE_SKIP_PADDING=1")
    if parallel.data_parallel_size == 16 and (
        not config.use_async or config.communicator != "nixl"
    ):
        raise ValueError("Step5 EP64 EPLB requires async NIXL")
    ep_size = parallel.tensor_parallel_size * parallel.data_parallel_size
    if (352 + config.num_redundant_experts) % ep_size:
        raise ValueError("Step5 physical experts must divide evenly across EP ranks")
    if (352 + config.num_redundant_experts) // ep_size > 128:
        raise ValueError("Step5 MegaMoE supports at most 128 local physical experts")
    if config.step_interval < config.window_size:
        raise ValueError("Step5 EPLB requires step_interval >= window_size")
    if config.use_async:
        if config.communicator != "nixl":
            raise ValueError("Step5 kernel P2P EPLB requires synchronous migration")
    elif config.communicator not in ("pynccl", "torch_nccl"):
        raise ValueError("Step5 EPLB requires synchronous device P2P or async NIXL")
    if config.policy != "default":
        raise ValueError("Step5 EPLB requires the default core policy")
    if (
        model.enable_sleep_mode
        or vllm_config.aux_output_config.enable_return_routed_experts
    ):
        raise ValueError("Step5 EPLB does not support sleep or routed-expert output")
    return True


def sync_static_metadata(moe):
    routed = moe.experts.routed_experts
    actual = getattr(routed, "moe_config", routed)
    if (
        moe.ep_size,
        actual.num_experts,
        actual.num_local_experts,
        actual.num_logical_experts,
    ) != (64, 384, 6, 352):
        raise ValueError("Static Step5 metadata differs from expert allocation")
    moe.n_routed_experts = moe.n_logical_experts = 352
    moe.n_physical_experts = 384
    moe.n_local_physical_experts = 6
    moe.n_redundant_experts = 32


def remap_topk_ids(topk_ids, replica_table, source_ep_rank: int):
    import torch

    # Single-token SP batches only occupy TP rank 0; mix in the DP rank.
    phase = source_ep_rank + source_ep_rank // 4
    if (
        topk_ids.is_cuda
        and topk_ids.ndim == 2
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_ids.is_contiguous()
        and not topk_ids.is_neg()
        and replica_table.device == topk_ids.device
        and replica_table.shape == (352, 2)
        and replica_table.dtype == torch.int64
        and replica_table.is_contiguous()
        and not replica_table.is_neg()
    ):
        from vllm.platforms import current_platform

        if current_platform.is_ppu():
            from vllm_sail.models.step5.ops.route_padding import remap_static_ids

            with torch.cuda.device(topk_ids.device):
                return remap_static_ids(topk_ids, replica_table, phase & 1)

    rows = torch.arange(topk_ids.shape[0], device=topk_ids.device)
    choices = ((rows + phase) & 1).unsqueeze(1)
    mapped = replica_table[topk_ids.clamp_min(0).long(), choices]
    return torch.where(topk_ids < 0, -1, mapped).to(topk_ids.dtype)
