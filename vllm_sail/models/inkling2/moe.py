# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 MXFP4 routed experts using SAIL's DeepGEMM W4A4 and W4A16."""

from collections.abc import Sequence
from functools import partial

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling2.nvidia.moe import (
    ExpertsLoRA,
    Inkling2Gate,
    Inkling2MoE,
    Inkling2RoutingCapture,
)
from vllm.models.inkling2.nvidia.ops.moe_sm90 import swiglu
from vllm.models.inkling2.nvidia.ops.seq_parallel import SeqParallel
from vllm.platforms import current_platform

from vllm_sail.model_executor.layers.fused_moe.deep_gemm_utils import (
    deepgemm_moe_permute,
    deepgemm_unpermute_and_reduce,
    preprocess_mxfp4_w4a16_scales,
)
from vllm_sail.model_executor.layers.quantization.utils.mxfp4_utils import (
    downcast_to_mxfp4,
)
from vllm_sail.models.inkling2.contracts import resolve_moe_backend
from vllm_sail.utils.deep_gemm import (
    is_deep_gemm_supported,
    m_grouped_fp4_gemm_nt_nopad,
    m_grouped_w4a16_gemm_nt_nopad,
)


def _load_full(param: nn.Parameter, loaded: torch.Tensor) -> None:
    if loaded.dtype != param.dtype or loaded.shape != param.shape:
        raise ValueError(
            f"Inkling2 weight {loaded.shape}/{loaded.dtype} does not match "
            f"{param.shape}/{param.dtype}"
        )
    default_weight_loader(param, loaded)


class PPUInkling2Experts(nn.Module):
    supports_lora = False
    sm100 = False
    sm120 = False

    def __init__(self, config) -> None:
        super().__init__()
        self._check_runtime_supported()
        self.backend = resolve_moe_backend(
            get_current_vllm_config().kernel_config.moe_backend
        )
        self.ep_rank = get_tensor_model_parallel_rank()
        self.ep_size = get_tensor_model_parallel_world_size()
        total = config.n_routed_experts
        if total <= 0 or total % self.ep_size:
            raise ValueError("Inkling2 routed experts must divide evenly over TP=EP")
        self.num_experts = total // self.ep_size
        self.topk = config.num_experts_per_tok
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        if self.topk != 8 or total < self.topk:
            raise ValueError("Inkling2 MXFP4 requires eight routed experts per token")
        if (self.gate_cap, self.up_cap) != (4.0, 25.0):
            raise ValueError("Inkling2 SiTU requires gate/up softcaps of 4 and 25")
        if (
            self.hidden_size <= 0
            or self.hidden_size % 64
            or self.intermediate_size <= 0
            or self.intermediate_size % 128
        ):
            raise ValueError("Inkling2 W4A16 requires H % 64 == 0 and I % 128 == 0")
        self._loaded_parameters: set[str] = set()
        self.shapes = (
            (2 * self.intermediate_size, self.hidden_size),
            (self.hidden_size, self.intermediate_size),
        )
        for name, (n, k) in zip(("w13", "w2"), self.shapes, strict=True):
            for suffix, width in (("weight", k // 2), ("weight_scale", k // 32)):
                param_name = f"{name}_{suffix}"
                param = nn.Parameter(
                    torch.empty((self.num_experts, n, width), dtype=torch.uint8),
                    requires_grad=False,
                )
                set_weight_attrs(
                    param,
                    {
                        "weight_loader": partial(
                            self._load_expert_shard, name=param_name
                        )
                    },
                )
                self.register_parameter(param_name, param)
            self.register_buffer(f"{name}_runtime_scale", None, persistent=False)
        start = self.ep_rank * self.num_experts
        self.register_buffer(
            "expert_bounds",
            torch.tensor([start, start + self.num_experts], dtype=torch.int32),
            persistent=False,
        )

    @staticmethod
    def _check_runtime_supported() -> None:
        if not (
            current_platform.is_ppu()
            and current_platform.is_device_capability((8, 9))
            and is_deep_gemm_supported()
        ):
            raise RuntimeError("Inkling2 MXFP4 requires Zhenwu M890 and DeepGEMM")

    def _load_expert_shard(
        self, param: nn.Parameter, loaded: torch.Tensor, *, name: str
    ) -> None:
        expected = (self.num_experts * self.ep_size, *param.shape[1:])
        if loaded.dtype != torch.uint8 or loaded.shape != expected:
            raise ValueError(
                f"Inkling2 {name} requires packed MXFP4/E8M0 uint8 {expected}, "
                f"got {loaded.shape}/{loaded.dtype}"
            )
        start = self.ep_rank * self.num_experts
        _load_full(param, loaded.narrow(0, start, self.num_experts))
        self._loaded_parameters.add(name)
        self.w13_runtime_scale = None
        self.w2_runtime_scale = None

    def process_weights_after_loading(self) -> None:
        required = {
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        }
        if self._loaded_parameters != required:
            raise RuntimeError(
                "Inkling2 MXFP4 weights are incomplete: "
                f"{sorted(required - self._loaded_parameters)}"
            )
        if self.backend == "w4a4":
            from deep_gemm import preprocess_mxfp4_scales

            preprocess = preprocess_mxfp4_scales
        else:
            preprocess = preprocess_mxfp4_w4a16_scales
        self.w13_runtime_scale = preprocess(self.w13_weight_scale)
        self.w2_runtime_scale = preprocess(self.w2_weight_scale)

    def _grouped_gemm(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor | None,
        weight: tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        expert_ids: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        if self.backend == "w4a4":
            m_grouped_fp4_gemm_nt_nopad(
                (activation, activation_scale), weight, None, out, expert_ids, counts
            )
        else:
            m_grouped_w4a16_gemm_nt_nopad(activation, weight, out, expert_ids, counts)

    def forward(
        self,
        x: torch.Tensor,
        routing,
        quantized,
        plan,
        reduce: bool = True,
        push: SeqParallel | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        if quantized is not None or plan is not None:
            raise ValueError("Inkling2 MXFP4 expects activations before quantization")
        if push is not None:
            raise NotImplementedError(
                "Inkling2 PPU does not use MNNVL push collectives"
            )
        ids, gammas, src2dst = routing
        if x.shape[0] == 0:
            return x if reduce else (x, src2dst)
        if self.w13_runtime_scale is None or self.w2_runtime_scale is None:
            raise RuntimeError("Inkling2 requires process_weights_after_loading")
        valid = (ids >= 0) & (ids < self.num_experts) & (src2dst.view_as(ids) >= 0)
        safe_ids = torch.where(valid, ids, 0)
        w4a4 = self.backend == "w4a4"
        a1, a1_scale = downcast_to_mxfp4(x, axis=1) if w4a4 else (x, None)
        a1, a1_scale, expert_ids, inv_perm, counts = deepgemm_moe_permute(
            aq=a1,
            aq_scale=a1_scale,
            topk_ids=safe_ids,
            local_num_experts=self.num_experts,
            expert_map=None,
            expert_tokens_meta=None,
            is_block_wise_quant=w4a4,
            is_channel_wise_quant=False,
        )
        rows = a1.shape[0]
        sorted_gamma = torch.empty(rows, dtype=torch.float32, device=x.device)
        sorted_gamma.scatter_(
            0,
            inv_perm.reshape(-1).to(torch.int64),
            torch.where(valid.reshape(-1), gammas, 0.0),
        )
        sorted_rows = torch.arange(rows, dtype=torch.int32, device=x.device)
        gate_up = x.new_empty((rows, 2 * self.intermediate_size))
        self._grouped_gemm(
            a1,
            a1_scale,
            (self.w13_weight, self.w13_runtime_scale),
            gate_up,
            expert_ids,
            counts,
        )
        del a1, a1_scale
        activated = swiglu(
            gate_up, sorted_gamma, sorted_rows, self.gate_cap, self.up_cap
        )
        del gate_up
        a2, a2_scale = (
            downcast_to_mxfp4(activated, axis=1) if w4a4 else (activated, None)
        )
        del activated
        down = x.new_empty((rows, self.hidden_size))
        self._grouped_gemm(
            a2,
            a2_scale,
            (self.w2_weight, self.w2_runtime_scale),
            down,
            expert_ids,
            counts,
        )
        local_src2dst = torch.where(valid.reshape(-1), inv_perm.reshape(-1), -1)
        if not reduce:
            return down, local_src2dst
        out = x.new_empty(x.shape)
        deepgemm_unpermute_and_reduce(
            a=down,
            topk_ids=torch.where(valid, ids, -1),
            topk_weights=torch.ones_like(ids, dtype=torch.float32),
            inv_perm=inv_perm,
            expert_map=None,
            output=out,
        )
        return out if self.ep_size == 1 else tensor_model_parallel_all_reduce(out)


class PPUInkling2MoE(Inkling2MoE):
    def __init__(self, config, prefix: str, visit_ids: Sequence[int] = (0,)) -> None:
        nn.Module.__init__(self)
        if config.n_shared_experts != 0:
            raise ValueError("Inkling2 MXFP4 does not support shared experts")
        self.prefix = prefix
        self.experts = PPUInkling2Experts(config)
        self.gate = Inkling2Gate(config)
        for param in (self.gate.weight, self.gate.bias):
            set_weight_attrs(param, {"weight_loader": _load_full})
        self.routing_captures = nn.ModuleList(
            Inkling2RoutingCapture(visit) for visit in visit_ids
        )
        self.register_buffer(
            "all_experts",
            torch.tensor([0, config.n_routed_experts], dtype=torch.int32),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        reduce: bool = True,
        push: SeqParallel | None = None,
        lora: ExpertsLoRA | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        if (
            x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.experts.hidden_size
        ):
            raise ValueError("Inkling2 MoE requires BF16 [tokens, hidden_size]")
        if lora is not None:
            raise NotImplementedError("Inkling2 MXFP4 experts do not support LoRA")
        if x.shape[0] == 0:
            ids = torch.empty((0, self.gate.topk), dtype=torch.int32, device=x.device)
            capture_fn = self.routing_captures[pass_idx].capture_fn
            if capture_fn is not None:
                capture_fn(ids)
            empty = torch.empty(0, dtype=torch.int32, device=x.device)
            routing = (ids, empty.to(torch.float32), empty)
            return self.experts(x, routing, None, None, reduce, push)
        return super().forward(x, reduce, push, lora, pass_idx)
