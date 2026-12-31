# SPDX-License-Identifier: Apache-2.0
"""Select the per-token NVFP4 fallback only for the compressed-tensors consumer."""

from vllm_sail import envs
from vllm_sail.patch.utils import patch

_installed = False


def install():
    global _installed
    from vllm.platforms import current_platform

    if _installed or not current_platform.is_ppu():
        return

    from vllm.model_executor.layers.fused_moe.oracle.base import make_moe_kernel
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4a4_nvfp4 as consumer,
    )
    from vllm.model_executor.layers.quantization.online.requantization import (
        is_requantization_source,
    )

    from vllm_sail.model_executor.layers.fused_moe.experts.nvfp4_emulation import (
        PerTokenNvfp4Experts,
    )
    from vllm_sail.utils.deep_gemm import is_ppu_17

    select = consumer.select_nvfp4_moe_backend
    make = consumer.make_nvfp4_moe_kernel

    @patch(
        consumer.__name__,
        "select_nvfp4_moe_backend",
        reason="Static NVFP4 emulation cannot consume per-token activation scales.",
        affected_versions=">=0.34.0,<0.35.0",
        remove_when="The NVFP4 oracle has a PPU backend with per-token scaling.",
    )
    def select_backend(config, weight_key, activation_key):
        cls = PerTokenNvfp4Experts
        if (
            config.moe_backend == "auto"
            and cls._supports_quant_scheme(weight_key, activation_key)
            and is_ppu_17()
            and not envs.VLLM_SAIL_ENABLE_MOE_MARLIN
            and not is_requantization_source()
        ):
            supported, _ = cls.is_supported_config(
                cls, config, weight_key, activation_key, config.activation_format
            )
            if supported:
                return NvFp4MoeBackend.EMULATION, cls
        return select(config, weight_key, activation_key)

    @patch(
        consumer.__name__,
        "make_nvfp4_moe_kernel",
        reason="The per-token experts quantize both projections after dispatch.",
        affected_versions=">=0.34.0,<0.35.0",
        remove_when="Upstream accepts per-token NVFP4 emulation experts.",
    )
    def make_kernel(
        moe_quant_config,
        moe_config,
        experts_cls,
        backend,
        routing_tables=None,
        per_token_activation=False,
    ):
        if experts_cls is not PerTokenNvfp4Experts:
            return make(
                moe_quant_config,
                moe_config,
                experts_cls,
                backend,
                routing_tables,
                per_token_activation,
            )
        if backend != NvFp4MoeBackend.EMULATION or not per_token_activation:
            raise ValueError("Expected per-token NVFP4 emulation")
        return make_moe_kernel(
            moe_quant_config,
            moe_config,
            experts_cls,
            routing_tables,
            prepare_finalize_kwargs={"input_dtype": moe_config.in_dtype},
            experts_log="Using %s for per-token NVFP4 MoE",
        )

    _installed = True
