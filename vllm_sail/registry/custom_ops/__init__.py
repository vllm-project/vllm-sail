# SPDX-License-Identifier: Apache-2.0
"""PPU replacements for vLLM CustomOp and PluggableLayer classes."""


def register() -> None:
    """Load OOT decorators only during the PPU general-plugin lifecycle."""
    from vllm.platforms import current_platform

    from vllm_sail.platform_utils import is_ppu

    if not is_ppu(current_platform):
        return

    # GDN and the indexers reuse bodies bound by the enhancement patches.
    # A direct caller must follow the same category order as the general hook.
    from vllm_sail.patch import install

    install()

    # PPU advertises CUDA. vLLM handles enablement, compilation and accounting
    # before selecting the subclass's forward_cuda or forward_native method.
    # The registry owns the once-per-process guard and partial failure handling.
    from . import _fp8_quant, _fused_act, _gdn, _mhc, _sparse_indexer  # noqa: F401
