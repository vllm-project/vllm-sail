# SPDX-License-Identifier: Apache-2.0
"""Opt-in real-router 1017 EP8 Prefill harness. All changes are local to the worker."""

import importlib
import json
import os
import runpy
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def main():
    if not __debug__:
        raise RuntimeError("EP8 placement requires validation enabled")
    launcher = Path(sys.argv.pop(1)).resolve(strict=True)
    if sys.argv[1:3] != ["bench", "forward"] or not launcher.is_file():
        raise ValueError(
            "Expected the original Prefill launcher followed by bench forward"
        )
    for option, value in (
        ("--routing", "real"),
        ("--data-parallel-size", "8"),
        ("--tensor-parallel-size", "1"),
        ("--load-format", "auto"),
    ):
        if sys.argv.count(option) != 1 or sys.argv[sys.argv.index(option) + 1] != value:
            raise ValueError(f"This profile requires {option} {value}")
    if (
        os.environ.get("WORLD_SIZE") != "8"
        or "--speculative-config" in sys.argv
        or "--max-num-batched-tokens" in sys.argv
    ):
        raise ValueError(
            "Expected one eight-card Prefill worker group with automatic token budget"
        )
    for prefix in ("VLLM_SAIL_", "VLLM_PPU_"):
        for name in ("SIMULATE_UNIFORM_EXPERTS", "SIMULATE_ROUND_ROBIN_EXPERTS"):
            if os.environ.get(prefix + name, "0") not in ("", "0"):
                raise ValueError(
                    "Disable routing simulation before using the frozen EP8 layout"
                )
    if os.environ.get("VLLM_MOE_ROUTING_SIMULATION_STRATEGY"):
        raise ValueError("Expected unmodified logical expert IDs")
    sys.argv[0] = str(launcher)
    rank = int(os.environ["RANK"])
    dest = Path(sys.argv[sys.argv.index("--output-json") + 1]).resolve().parent
    dest.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.utils.deterministic
    from index_q import eligible, vector
    from layout import load_layout
    from placement import install
    from stable_topk import canonical
    from vllm.models.deepseek_v41 import attention
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_sail.attention.ops import mla_sparse
    from vllm_sail.utils import deep_select

    bench = importlib.import_module("vllm.benchmarks.forward.main")
    original_load = GPUModelRunner.load_model
    original_case = bench.run_case
    original_index = attention.fused_indexer_q_rope_quant
    native = deep_select.deep_select_topk
    assert native is mla_sparse.deep_select_topk
    prefixes, plans = load_layout()
    stats = dict(rank=rank, prefixes=prefixes, mapped=[])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = False

    def load(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        assert self.speculative_config is None and not stats.get("checks")
        install(self, plans, rank, stats, 8)
        return result

    def choose(logits, topk, end=None, output_idx=None, indices_dtype=None):
        if (
            topk != 512
            or logits.dtype != torch.bfloat16
            or logits.shape[1] < topk
            or end is None
        ):
            return native(logits, topk, end, output_idx, indices_dtype)
        if torch.cuda.is_current_stream_capturing():
            stats["k512"] = stats.get("k512", 0) + 1
        block, warps = (4096, 8) if logits.shape[0] <= 128 else (1024, 4)
        return canonical(
            logits, topk, end, output_idx, indices_dtype, block=block, warps=warps
        )

    def index(*pos, **kw):
        if (
            len(pos) == 6
            and kw.keys() == {"use_fp4", "weights_out_dtype"}
            and kw["use_fp4"]
        ):
            p, q, c, w, sm, hs = pos
            dtype = kw["weights_out_dtype"]
            if eligible(p, q, c, w, dtype):
                if torch.cuda.is_current_stream_capturing():
                    stats["h2w1"] = stats.get("h2w1", 0) + 1
                return vector(p, q, c, w, sm, hs, dtype, 2, 1)
        return original_index(*pos, **kw)

    def trial(runner, case, args, sampling_params):
        assert stats["checks"] == list(range(40)) and stats["consumed"] == 160
        stats.update(mapped=[], h2w1=0, k512=0)
        result = original_case(runner, case, args, sampling_params)
        stats.update(
            case=case.name,
            available=runner.kv_cache_config.num_blocks,
            used=result["kv_blocks"],
        )
        (dest / f"{case.name}.placement.{rank}.json").write_text(json.dumps(stats))
        assert set(i for i, _ in stats["mapped"]) == set(range(40)), (
            "Expert mapping was bypassed"
        )
        if rank == 0:
            print(
                "EP8_PATH",
                case.name,
                len(stats["mapped"]),
                stats["h2w1"],
                stats["k512"],
                flush=True,
            )
        return result

    with ExitStack() as stack:
        for module, name, fn in (
            (GPUModelRunner, "load_model", load),
            (bench, "run_case", trial),
            (attention, "fused_indexer_q_rope_quant", index),
            (mla_sparse, "deep_select_topk", choose),
            (deep_select, "deep_select_topk", choose),
        ):
            stack.enter_context(patch.object(module, name, fn))
        runpy.run_path(str(launcher), run_name="__main__")


if __name__ == "__main__":
    main()
