#!/usr/bin/env python3
"""Record an optloop PERFORMANCE baseline for a declared workload.

Point at a RUNNING server (serve lifecycle is owned by the launch scripts).
Each shape runs warmup reps (discarded; first-request JIT is a PPU trap) then
R timed reps, round-robin interleaved across shapes so thermal/shared-card
drift hits all shapes symmetrically. The shape metric is the makespan of its
concurrent request group. Output JSONL: line 0 metadata, one row per shape
with raw reps kept for audit.

The baseline file is immutable once recorded (refuses to overwrite);
candidates always price against the same file. Numerical gate first: a
candidate that FAILed judge.py must never be priced.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import _common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8199")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--workload", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=None, help="override workload reps")
    ap.add_argument(
        "--config-tag", default="", help="free-form serve config fingerprint"
    )
    ap.add_argument(
        "--model-path", default="", help="checkpoint path for the fingerprint"
    )
    args = ap.parse_args()

    if os.path.exists(args.out):
        print(f"INCONCLUSIVE  refusing to overwrite immutable baseline {args.out}")
        return 2
    try:
        wl = C.load_workload(args.workload)
    except (ValueError, KeyError) as e:
        print(f"INCONCLUSIVE  bad workload: {e}")
        return 2
    wsha = hashlib.sha256(open(args.workload, "rb").read()).hexdigest()

    C.wait_ready(args.url)
    print(f"server ready: {args.url} ({C.server_version(args.url)})", flush=True)
    reps = args.reps if args.reps is not None else wl["reps"]
    t0 = time.time()
    try:
        rows = C.measure_workload(
            args.url, args.model, wl, reps=reps, log=lambda m: print(m, flush=True)
        )
    except RuntimeError as e:
        print(f"INCONCLUSIVE  measurement failed: {e}")
        return 2
    cost, cost_se = C.weighted_cost(rows)

    meta = {
        "schema": C.SCHEMA,
        "kind": "optloop-perf-baseline",
        "model": args.model,
        "model_path": args.model_path,
        "vllm_version": C.server_version(args.url),
        "config_tag": args.config_tag,
        "fixture": wl.get("fixture", ""),
        "workload_sha256": wsha,
        "seed": wl.get("seed", 0),
        "warmup": wl.get("warmup", 2),
        "reps": reps,
        "cost_mean": cost,
        "cost_se": cost_se,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(args.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(
        f"PASS  perf baseline written -> {args.out} "
        f"cost={cost:.3f}s ±{cost_se:.3f} ({time.time() - t0:.0f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
