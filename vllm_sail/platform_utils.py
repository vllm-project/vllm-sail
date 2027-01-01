# SPDX-License-Identifier: Apache-2.0
"""Platform checks usable before vLLM or the SAIL SDK is loaded."""


def is_ppu(platform=None) -> bool:
    """Check PPU identity without adding attributes to vLLM's Platform."""
    if platform is None:
        from vllm.platforms import current_platform

        platform = current_platform

    # UnspecifiedPlatform only sets device_type. Its __getattr__ warns and
    # proxies unknown attributes to torch, even for a device_name lookup.
    if getattr(type(platform), "device_type", None) == "":
        return False
    if getattr(platform, "device_name", "ppu") != "ppu":
        return False
    predicate = getattr(platform, "is_ppu", None)
    return callable(predicate) and predicate()
