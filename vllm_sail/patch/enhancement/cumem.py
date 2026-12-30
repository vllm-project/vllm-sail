# SPDX-License-Identifier: Apache-2.0
"""Support older allocator dispatch and recover from partial PPU sleep."""

from vllm_sail.patch.utils import patch
from vllm_sail.platform_utils import is_ppu


def install():
    from vllm.platforms import Platform, current_platform

    if not is_ppu(current_platform):
        return

    from vllm.v1.executor.abstract import SLEEP_TAGS, Executor

    # PPUPlatform defines the hook even when vLLM still calls cuMem directly.
    if not hasattr(Platform, "get_mem_allocator_instance"):

        @patch(
            "vllm.device_allocator.cumem",
            "CuMemAllocator.get_instance",
            reason="Older vLLM dispatches all CUDA-like platforms to cuMem.",
            remove_when="The pinned vLLM includes vllm-project/vllm#78082.",
        )
        def get_instance():
            return current_platform.get_mem_allocator_instance()

    original_sleep = Executor.sleep

    @patch(
        "vllm.v1.executor.abstract",
        "Executor.sleep",
        reason="A partially suspended PPU must wake its pools before serving again.",
        remove_when="Executor.sleep records sleeping tags when the worker RPC fails.",
    )
    def sleep(self, level=1):
        try:
            return original_sleep(self, level)
        except Exception:
            # A worker can fail after dropping some backing pages. Keep the
            # scheduler paused until a real worker wake RPC succeeds.
            self.sleeping_tags |= SLEEP_TAGS
            raise
