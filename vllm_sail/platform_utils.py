# SPDX-License-Identifier: Apache-2.0
"""Platform checks usable before vLLM or the SAIL SDK is loaded."""


def is_ppu(platform=None) -> bool:
    """Check PPU identity without adding attributes to vLLM's Platform."""
    if platform is None:
        from vllm.platforms import current_platform

        platform = current_platform

    # Platform.__getattr__ can proxy unknown names to torch or return None.
    # Avoid that lookup on platforms with a different device name.
    if getattr(platform, "device_name", "ppu") != "ppu":
        return False
    predicate = getattr(platform, "is_ppu", None)
    return callable(predicate) and predicate()
