# SPDX-License-Identifier: Apache-2.0
"""Select PPU GDN decode before upstream chooses a fused execution path."""

from __future__ import annotations

from vllm import envs as upstream_envs
from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.patch.utils import patch
from vllm_sail.platform_utils import is_ppu

_META = dict(
    reason="PPU GDN decode selects PLA, native CUDA or Triton using real kernel capabilities, not stub schemas, and hashes the PLA preference for JIT/AOT caches.",
    remove_when="GDN exposes a platform decode backend resolver and native implementation capability checks.",
)

_upstream_getter = upstream_envs.environment_variables["VLLM_GDN_DECODE_KERNEL"]


def _decode_kernel():
    if is_ppu(current_platform):
        return envs.VLLM_GDN_DECODE_KERNEL
    return _upstream_getter()


class _EnvironmentVariables(dict):
    """Retain dict behavior while allowing the patch framework's metadata."""


# Replace the table rather than only __getattr__: compile_factors and the env
# cache also read these getters directly. All unrelated getters retain identity.
_getters = _EnvironmentVariables(upstream_envs.environment_variables)
_getters["VLLM_GDN_DECODE_KERNEL"] = _decode_kernel
patch("vllm.envs", "environment_variables", **_META)(_getters)

_upstream_compile_factors = upstream_envs.compile_factors


@patch("vllm.envs", "compile_factors", **_META)
def compile_factors():
    factors = _upstream_compile_factors()
    if not is_ppu(current_platform):
        return factors
    # The PLA preference under auto changes the layer execution path; JIT and AOT share this env-factor hook.
    # Append only the resolved canonical value, preserving upstream ignores, other getters, and non-PPU behavior.
    return {**factors, "VLLM_SAIL_USE_PLA": envs.VLLM_SAIL_USE_PLA}
