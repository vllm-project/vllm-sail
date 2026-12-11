#!/usr/bin/env python3
"""Price a candidate server against a recorded optloop PERFORMANCE baseline.

Measures the same declared workload on the candidate, then compares weighted
cost = sum(weight x shape makespan). The decision band combines the measured
noise (z x combined standard error) with a relative floor (default 2%) that
guards against se underestimating correlated drift. Gains inside the band are
NOT claimed. A per-shape guard fails any single shape regressing beyond
max(z x se_delta, 10% of its baseline mean), so a flat weighted sum cannot
carry a tail regression (same discipline as judge.py's by_depth segments).

Verdict line + exit code: 0=PASS (includes within-noise), 1=REGRESSION,
2=INCONCLUSIVE. Only price candidates that PASSed judge.py first.
"""

import argparse
import hashlib
import json
import math
import sys

import _common as C


def price_rows(base_rows, cand_rows, z=3.0, floor=0.02, max_cv=0.15):
    """Pure decision logic (CPU-testable). Rows: measure_workload stats dicts."""
    base = {r["name"]: r for r in base_rows}
    cand = {r["name"]: r for r in cand_rows}
    if set(base) != set(cand):
        return {
            "verdict": "INCONCLUSIVE",
            "reason": f"shape mismatch: {sorted(set(base) ^ set(cand))}",
        }
    for name, r in list(base.items()) + list(cand.items()):
        if r.get("failures", 0):
            return {
                "verdict": "INCONCLUSIVE",
                "reason": f"{name}: {r['failures']} failed requests",
            }
    for name in base:
        for side, r in (("baseline", base[name]), ("candidate", cand[name])):
            if r["cv"] > max_cv:
                return {
                    "verdict": "INCONCLUSIVE",
                    "reason": f"{name}: {side} cv {r['cv']:.3f} > {max_cv} "
                    "(increase reps or wait for a free card)",
                    "cv_fail": {
                        "shape": name,
                        "side": side,
                        "cv": r["cv"],
                        "mean": r["mean"],
                        "reps_s": r.get("reps_s", []),
                    },
                }

    per_shape, guards = {}, []
    delta_w, var_w = 0.0, 0.0
    for name, b in base.items():
        c = cand[name]
        delta = c["mean"] - b["mean"]
        se_delta = math.sqrt(b["se"] ** 2 + c["se"] ** 2)
        w = b["weight"]
        delta_w += w * delta
        var_w += w * w * se_delta * se_delta
        guard = max(z * se_delta, 0.10 * b["mean"])
        shape_verdict = "REGRESSION" if delta > guard else "OK"
        if shape_verdict == "REGRESSION":
            guards.append(name)
        per_shape[name] = {
            "weight": w,
            "mean_b": b["mean"],
            "mean_c": c["mean"],
            "se_b": b["se"],
            "se_c": c["se"],
            "cv_b": b["cv"],
            "cv_c": c["cv"],
            "delta": delta,
            "delta_se": se_delta,
            "guard": guard,
            "verdict": shape_verdict,
        }
    cost_b, _ = C.weighted_cost(base_rows)
    cost_c, _ = C.weighted_cost(cand_rows)
    delta_se = math.sqrt(var_w)
    band = max(z * delta_se, floor * cost_b)
    if guards:
        verdict, reason = "REGRESSION", f"per-shape guard: {guards}"
    elif delta_w > band:
        verdict, reason = "REGRESSION", "weighted cost above band"
    else:
        verdict, reason = "PASS", ""
    gain = -delta_w / cost_b if delta_w < -band and cost_b > 0 else 0.0
    return {
        "verdict": verdict,
        "reason": reason,
        "cost_baseline": cost_b,
        "cost_candidate": cost_c,
        "delta": delta_w,
        "delta_se": delta_se,
        "band": band,
        "floor": floor,
        "z": z,
        "gain_claimed": gain,
        "per_shape": per_shape,
        "failures": 0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8199")
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", required=True, help="perf baseline JSONL")
    ap.add_argument("--workload", required=True)
    ap.add_argument(
        "--floor",
        type=float,
        default=0.02,
        help="relative band floor (default 0.02), logged in report",
    )
    ap.add_argument("--z", type=float, default=3.0)
    ap.add_argument(
        "--reps",
        type=int,
        default=None,
        help="override timed reps (default: baseline meta reps); more reps "
        "dilute occasional slow reps that inflate cv at small rep counts",
    )
    ap.add_argument("--report", default=None, help="write full JSON report here")
    args = ap.parse_args()
    if args.reps is not None and args.reps < 2:
        ap.error("--reps must be >= 2")

    with open(args.baseline) as f:
        meta = json.loads(f.readline())
        base_rows = [json.loads(line) for line in f]
    if meta.get("kind") != "optloop-perf-baseline":
        print("INCONCLUSIVE  not an optloop perf baseline file")
        return 2
    if args.model != meta["model"]:
        print(
            f"INCONCLUSIVE  model mismatch: candidate {args.model} "
            f"vs baseline {meta['model']}"
        )
        return 2
    try:
        wl = C.load_workload(args.workload)
    except (ValueError, KeyError) as e:
        print(f"INCONCLUSIVE  bad workload: {e}")
        return 2
    wsha = hashlib.sha256(open(args.workload, "rb").read()).hexdigest()
    if wsha != meta["workload_sha256"]:
        print("INCONCLUSIVE  workload sha256 mismatch (stale baseline)")
        return 2

    C.wait_ready(args.url)
    try:
        cand_rows = C.measure_workload(
            args.url,
            args.model,
            wl,
            reps=args.reps if args.reps is not None else meta["reps"],
            log=lambda m: print(m, flush=True),
        )
    except RuntimeError as e:
        print(f"INCONCLUSIVE  measurement failed: {e}")
        return 2
    base_by_name = {r["name"]: r for r in base_rows}
    for r in cand_rows:
        b = base_by_name.get(r["name"])
        if b is None or (
            r["prompt_sha256"] != b["prompt_sha256"]
            or r["prompt_tokens"] != b["prompt_tokens"]
            or r["completion_tokens"] != b["completion_tokens"]
        ):
            print(f"INCONCLUSIVE  shape {r['name']}: prompt/token fingerprint drift")
            return 2

    result = price_rows(base_rows, cand_rows, z=args.z, floor=args.floor)
    result["baseline"] = args.baseline
    result["candidate_model"] = args.model
    result["workload_sha256"] = wsha
    result["reps_candidate"] = args.reps if args.reps is not None else meta["reps"]
    result["config_tag_baseline"] = meta.get("config_tag", "")
    result["vllm_version_candidate"] = C.server_version(args.url)
    if args.report:
        with open(args.report, "w") as f:
            json.dump(result, f, indent=2)

    v = result["verdict"]
    if v == "INCONCLUSIVE":
        print(f"INCONCLUSIVE  {result.get('reason', '')}")
        return 2
    pct = 100 * result["delta"] / result["cost_baseline"]
    band_pct = 100 * result["band"] / result["cost_baseline"]
    print(
        f"{v}  cost {result['cost_baseline']:.3f}s -> {result['cost_candidate']:.3f}s "
        f"delta={pct:+.2f}% band=±{band_pct:.2f}% "
        f"gain_claimed={100 * result['gain_claimed']:.2f}%"
    )
    if result["reason"]:
        print(f"  reason: {result['reason']}")
    for name, s in result["per_shape"].items():
        d_pct = 100 * s["delta"] / s["mean_b"] if s["mean_b"] > 0 else 0.0
        print(
            f"  {name}: {s['mean_b']:.3f}s -> {s['mean_c']:.3f}s ({d_pct:+.1f}%) "
            f"cv_b={s['cv_b']:.3f} cv_c={s['cv_c']:.3f} {s['verdict']}"
        )
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
