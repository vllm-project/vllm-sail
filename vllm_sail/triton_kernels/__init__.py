# SPDX-License-Identifier: Apache-2.0
"""Triton implementations selected by the PPU worker hook."""


def _common_overrides() -> dict:
    from vllm_sail.triton_kernels.engram import _engram_lookup_kernel
    from vllm_sail.triton_kernels.int8_quant import _per_token_group_quant_int8
    from vllm_sail.triton_kernels.kimi_k3_attn_res import AttnResLaunch

    return {
        "vllm.models.deepseek_v41.common.engram._engram_lookup_kernel": _engram_lookup_kernel,
        "vllm.models.kimi_k3.nvidia.ops.attn_res._attn_res_kernel": AttnResLaunch(),
        "vllm.model_executor.layers.quantization.utils.int8_utils._per_token_group_quant_int8": _per_token_group_quant_int8,
    }


def get_kernel_overrides(
    capability: tuple[int, int] | None, *, include_common: bool = True
) -> dict:
    """Collect replacements without probing FLA before a device is visible."""
    overrides = _common_overrides() if include_common else {}
    if capability is None:
        return overrides

    from vllm_sail.triton_kernels.fla_autotune_cache import get_fla_overrides

    overrides.update(get_fla_overrides())
    if capability == (8, 9):
        from vllm.v1.worker.gpu.sample import topk_topp_triton as sampler

        config = sampler.BINS, sampler.ROUNDS, sampler.WARPS
        if config == (8192, 4, 16):
            from vllm_sail.triton_kernels.topk_topp_sparse_histogram import _histogram

            overrides[f"{sampler.__name__}._histogram"] = _histogram
        else:
            from vllm.logger import init_logger

            init_logger(__name__).info_once(
                "Using upstream top-k/top-p histogram: (BINS, ROUNDS, WARPS)=%s; "
                "the sparse histogram requires (8192, 4, 16).",
                config,
                scope="process",
            )
    return overrides
