# SPDX-License-Identifier: Apache-2.0
"""Keep DSv4.1 NVIDIA-specific decode and column-gather paths off PPU."""

import sys
from functools import wraps
from importlib import import_module
from importlib.util import find_spec

from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch
from vllm_sail.platform_utils import is_ppu

_REASON = "PPU reuses CUDA capability numbers but cannot run DSv4.1 NVIDIA-specific decode kernels."
_REMOVE_WHEN = (
    "All supported upstream builds include vllm-project/vllm#77746 or otherwise "
    "distinguish PPU from NVIDIA devices in their legacy decode predicates."
)
_NVIDIA = "vllm.models.deepseek_v41.nvidia"


def _guard_legacy_predicate(architecture: str) -> None:
    provider = f"{_NVIDIA}.specialized_decode.{architecture}"
    # #77746 removed the providers. Wheel overlays can leave namespace-only
    # directories behind. A real provider still has an executable module.
    spec = find_spec(provider)
    if spec is None or (
        spec.origin is None and spec.submodule_search_locations is not None
    ):
        return
    name = f"is_{architecture}"
    original = getattr(import_module(provider), name)

    @patch(provider, name, reason=_REASON, remove_when=_REMOVE_WHEN)
    @wraps(original)
    def guarded() -> bool:
        return not is_ppu(current_platform) and original()

    for consumer in (f"{_NVIDIA}.model", f"{_NVIDIA}.dspark"):
        if getattr(sys.modules.get(consumer), name, None) is original:
            patch(consumer, name, reason=_REASON, remove_when=_REMOVE_WHEN)(guarded)


_guard_legacy_predicate("ampere")
_guard_legacy_predicate("hopper")
