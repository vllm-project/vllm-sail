# SPDX-License-Identifier: Apache-2.0
"""Scope the DeepSeek V4 draft indexer warmup to eager capture forwards.

Applies to MRV2 revisions that skip the V4 query path for eager short contexts.
"""

import torch
from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform

from vllm_sail.models.deepseek_v4.indexer import graph_warmup
from vllm_sail.patch.utils import PATCH_MARKER, patch
from vllm_sail.registry.simulated_router import uniform_simulation_enabled

_MANAGER_MODULE = "vllm.v1.worker.gpu.cudagraph_utils"
_CAPTURE = "CudaGraphManager.capture"
_SPECULATOR_MODULE = "vllm.v1.worker.gpu.spec_decode.dflash.speculator"
_SPECULATOR_CAPTURE = "DFlashSpeculator.capture"


@patch(
    _MANAGER_MODULE,
    _CAPTURE,
    reason=(
        "The V4 MTP and DSpark draft capture managers do not pass target model "
        "dummy inputs. Warmup must initialize the short-context query kernels "
        "on the draft's own inputs before recording the graph, and the uniform "
        "routing simulation must register its RNG on every captured graph."
    ),
    remove_when=(
        "Draft CUDA graph managers expose an eager warmup hook, or upstream "
        "warmup exercises the V4 draft indexer query path and exposes a "
        "pre-capture RNG registration callback."
    ),
)
def capture(self, create_forward_fn, *args, **kwargs):
    original = getattr(capture, PATCH_MARKER)[f"{_MANAGER_MODULE}.{_CAPTURE}"]
    if not current_platform.is_ppu():
        return original(self, create_forward_fn, *args, **kwargs)

    run_capture = original
    if uniform_simulation_enabled():
        # The upstream body is re-bound so each new graph also registers the
        # simulation RNG; upstream's own inference-mode decorator is restored.
        from vllm.v1.worker.gpu import cudagraph_utils

        from vllm_sail.patch._upstream import simulated_router_graphs
        from vllm_sail.patch.bodies import bind_body

        body = bind_body(simulated_router_graphs.capture.__wrapped__, cudagraph_utils)
        run_capture = torch.inference_mode()(body)

    speculative_config = self.vllm_config.speculative_config
    draft = (
        speculative_config.draft_model_config
        if speculative_config is not None
        else None
    )
    if draft is None or not {"DeepSeekV4MTPModel", "DSparkDraftModel"}.intersection(
        draft.architectures
    ):
        return run_capture(self, create_forward_fn, *args, **kwargs)

    from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
        SpeculatorCudaGraphManager,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

    if not isinstance(self, SpeculatorCudaGraphManager | DFlashCudaGraphManager):
        return run_capture(self, create_forward_fn, *args, **kwargs)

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

    return run_capture(self, create_warmup_forward_fn, *args, **kwargs)


@patch(
    _SPECULATOR_MODULE,
    _SPECULATOR_CAPTURE,
    reason=(
        "PPU DSpark warmup must wait for target and decoder-replay capture "
        "work before launching draft MegaMoE on a new capture stream. "
        "Otherwise outstanding EP work can stall the first draft warmup."
    ),
    remove_when=(
        "The GPU runner joins all target and decoder-replay capture streams "
        "before beginning DSpark capture."
    ),
)
def capture_speculator(self):
    if (
        current_platform.is_ppu()
        and self.vllm_config.speculative_config.use_dspark()
    ):
        import torch

        # This is a startup boundary, not a per-token synchronization. Waiting
        # inside torch.cuda.graph is too late: its eager warmup already ran.
        torch.cuda.synchronize(self.device)
    original = getattr(capture_speculator, PATCH_MARKER)[
        f"{_SPECULATOR_MODULE}.{_SPECULATOR_CAPTURE}"
    ]
    return original(self)
