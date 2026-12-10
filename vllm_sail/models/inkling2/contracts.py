# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Mapping, Sequence
from typing import Literal

QKVR_PROJECTIONS = (
    "wq_du",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
    "wk_dv",
    "wv_dv",
)
_PROJECTION = re.compile(
    r"(?:(?:model\.)?layers\.[0-9]+\.)?attn\."
    r"(qkvr|wo_ud|wq_du|wr_du|gate_attn|attn_sink_proj|wk_dv|wv_dv)"
)
_EXPERT = re.compile(r"(?:model\.)?layers\.[0-9]+\.mlp\.experts")


def resolve_moe_backend(backend: str) -> Literal["w4a4", "w4a16"]:
    if backend in ("auto", "ppu_deep_gemm"):
        return "w4a4"
    if backend == "ppu_deep_gemm_w4a16":
        return "w4a16"
    raise NotImplementedError(
        f"Inkling2 MXFP4 does not support --moe-backend {backend!r}; "
        "use auto, ppu_deep_gemm, or ppu_deep_gemm_w4a16"
    )


def normalize_channelwise_layers(layers: object) -> tuple[str, ...]:
    if not isinstance(layers, list) or not layers:
        raise ValueError("fp8_channelwise_layers must be a non-empty list")
    fused: set[str] = set()
    source_groups: dict[str, set[str]] = {}
    for layer in layers:
        if not isinstance(layer, str):
            raise ValueError("FP8 channel-wise layer names must be strings")
        name = layer
        if name.startswith("model.llm."):
            name = "model." + name.removeprefix("model.llm.")
        if _EXPERT.fullmatch(name) is not None:
            fused.add(name)
            continue
        if _PROJECTION.fullmatch(name) is None:
            raise ValueError(
                "Only Inkling2 decoder attention projections or experts may use FP8"
            )
        parent, projection = name.rsplit(".", 1)
        if projection in ("qkvr", "wo_ud"):
            fused.add(name)
        else:
            source_groups.setdefault(parent, set()).add(projection)
    required = set(QKVR_PROJECTIONS)
    for parent, projections in source_groups.items():
        if projections != required:
            raise ValueError(
                "All six Q/K/V/relative/gate/sink projections must share FP8"
            )
        fused.add(f"{parent}.qkvr")
    return tuple(sorted(fused))


def parse_mixed_quant_config(config: Mapping[str, object]) -> tuple[str, ...]:
    if config.get("quant_method") != "mxfp4":
        raise ValueError("Inkling2 PPU mixed checkpoints require quant_method=mxfp4")
    if config.get("activation_scheme", "dynamic") != "dynamic":
        raise ValueError("Inkling2 FP8 dense layers require dynamic activations")
    if config.get("group_size", 32) != 32:
        raise ValueError("Inkling2 MXFP4 experts require 32-element groups")
    if config.get("fmt", "e4m3") != "e4m3":
        raise ValueError("Inkling2 FP8 dense weights require E4M3")
    return normalize_channelwise_layers(config.get("fp8_channelwise_layers"))


def projection_is_quantized(prefix: str, layers: Sequence[str]) -> bool:
    return any(prefix == name or prefix.endswith(f".{name}") for name in layers)
