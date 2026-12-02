# SPDX-License-Identifier: Apache-2.0
"""Scope the DeepSeek V4 draft indexer warmup to eager capture forwards.

Applies to MRV2 revisions that skip the V4 query path for eager short contexts.
"""

from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform

from vllm_sail.models.deepseek_v4.indexer import graph_warmup
from vllm_sail.patch.utils import PATCH_MARKER, patch

_MANAGER_MODULE = "vllm.v1.worker.gpu.cudagraph_utils"
_CAPTURE = "CudaGraphManager.capture"


@patch(
    _MANAGER_MODULE,
    _CAPTURE,
    reason=(
        "The V4 MTP and DSpark draft capture managers do not pass target model "
        "dummy inputs. Warmup must initialize the short-context query kernels "
        "on the draft's own inputs before recording the graph."
    ),
    remove_when=(
        "Draft CUDA graph managers expose an eager warmup hook, or upstream "
        "warmup exercises the V4 draft indexer query path."
    ),
)
def capture(self, create_forward_fn, *args, **kwargs):
    original = getattr(capture, PATCH_MARKER)[f"{_MANAGER_MODULE}.{_CAPTURE}"]
    if not current_platform.is_ppu():
        return original(self, create_forward_fn, *args, **kwargs)

    speculative_config = self.vllm_config.speculative_config
    draft = (
        speculative_config.draft_model_config
        if speculative_config is not None
        else None
    )
    if draft is None or not {"DeepSeekV4MTPModel", "DSparkDraftModel"}.intersection(
        draft.architectures
    ):
        return original(self, create_forward_fn, *args, **kwargs)

    from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
        SpeculatorCudaGraphManager,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

    if not isinstance(self, SpeculatorCudaGraphManager | DFlashCudaGraphManager):
        return original(self, create_forward_fn, *args, **kwargs)

    def create_warmup_forward_fn(*factory_args, **factory_kwargs):
        # vLLM #70190 removed the factory's warmup keyword. Both forms pass
        # NONE to the eager capture forward and the recording mode afterward.
        forward = create_forward_fn(*factory_args, **factory_kwargs)

        def warmup_forward(cg_mode):
            if cg_mode != CUDAGraphMode.NONE:
                return forward(cg_mode)
            with graph_warmup():
                return forward(cg_mode)

        return warmup_forward

    return original(self, create_warmup_forward_fn, *args, **kwargs)
