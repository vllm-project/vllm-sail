# SPDX-License-Identifier: Apache-2.0
"""Upstream fixes with explicit installation and dependency-free imports."""


def install() -> None:
    from vllm_sail.patch.bugfix import (
        async_llm_shutdown,
        deepseek_v41_replay_padding,
        numa_bind_default,
        qwen4_exp_ple_quant_scheme,
        step5_pp_intermediates,
    )

    async_llm_shutdown.install()
    deepseek_v41_replay_padding.install()
    numa_bind_default.install()
    qwen4_exp_ple_quant_scheme.install()
    step5_pp_intermediates.install()
