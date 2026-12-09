#!/usr/bin/env python3
"""Judge a candidate server against a recorded optloop baseline.

Teacher-forcing: re-score each baseline prompt+output on the candidate with
prompt_logprobs=20, per-position KL(baseline||candidate) over the baseline
top-20 support. Threshold = baseline noise floor + 3 standard errors, or an
explicit --kl override (recorded in the report).

Verdict line + exit code: 0=PASS, 1=FAIL, 2=INCONCLUSIVE.
"""

import argparse
import hashlib
import json
import sys

import _common as C


def judge_rows(base_rows, cand_rows, noise_mean, noise_se, kl_override=None):
    """Pure decision logic (CPU-testable). cand_rows: list of (idx, {id: lp})
    lists aligned with base_rows' stored top arrays; None marks a gap."""
    thresh = kl_override if kl_override is not None else noise_mean + 3 * noise_se
    kls, gaps, flips = [], 0, []
    seg_depth, seg_pos = {}, {}
    for row, cand in zip(base_rows, cand_rows, strict=False):
        n_out = row["n_output"]
        depth = (
            "<1k"
            if row["n_prompt"] < 1024
            else "1k-4k"
            if row["n_prompt"] < 4096
            else ">=4k"
        )
        for i, ids in enumerate(row["top_ids"]):
            p = dict(zip(ids, row["top_logprobs"][i], strict=False))
            q = cand.get(i) if cand else None
            if not q:
                gaps += 1
                continue
            kl = C.kl_at(p, q)
            kls.append(kl)
            seg_depth.setdefault(depth, []).append(kl)
            quartile = min(3, 4 * i // max(1, n_out))
            seg_pos.setdefault(f"out-q{quartile + 1}", []).append(kl)
            b_top = C.top1_id(p)
            c_top = C.top1_id(q)
            if b_top != c_top:
                floor = min(p.values()) - 5.0
                regret = p[b_top] - p.get(c_top, floor)
                flips.append(
                    {
                        "idx": row["idx"],
                        "pos": i,
                        "regret": regret,
                        "baseline_top": b_top,
                        "candidate_top": c_top,
                    }
                )
    if not kls:
        return {"verdict": "INCONCLUSIVE", "reason": "no scorable positions"}
    if gaps:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": f"{gaps} coverage gaps",
            "positions": len(kls),
        }
    mean, _ = C.mean_std(kls)
    verdict = "PASS" if mean <= thresh else "FAIL"
    flips.sort(key=lambda f: f["regret"], reverse=True)

    def seg_stats(segs):
        out = {}
        for name, xs in sorted(segs.items()):
            m, _ = C.mean_std(xs)
            out[name] = {
                "n": len(xs),
                "mean": m,
                "median": C.percentile(xs, 50),
                "p99": C.percentile(xs, 99),
                "max": max(xs),
            }
        return out

    return {
        "verdict": verdict,
        "mean_kl": mean,
        "threshold": thresh,
        "ratio": mean / thresh if thresh > 0 else float("inf"),
        "positions": len(kls),
        "argmax_flips": len(flips),
        "top_flips": flips[:10],
        "by_depth": seg_stats(seg_depth),
        "by_output_quartile": seg_stats(seg_pos),
        "median": C.percentile(kls, 50),
        "p99": C.percentile(kls, 99),
        "max": max(kls),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8199")
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument(
        "--kl",
        type=float,
        default=None,
        help="explicit threshold override (nats), logged in report",
    )
    ap.add_argument(
        "--questions",
        default=None,
        help="re-check question set sha256 against this file",
    )
    ap.add_argument("--report", default=None, help="write full JSON report here")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(args.baseline) as f:
        meta = json.loads(f.readline())
        base_rows = [json.loads(line) for line in f]
    if args.limit:
        base_rows = base_rows[: args.limit]
    if meta.get("kind") != "optloop-baseline":
        print("INCONCLUSIVE  not an optloop baseline file")
        return 2
    if args.model != meta["model"]:
        print(
            f"INCONCLUSIVE  model mismatch: candidate {args.model} "
            f"vs baseline {meta['model']}"
        )
        return 2
    if args.questions:
        qsha = hashlib.sha256(open(args.questions, "rb").read()).hexdigest()
        if qsha != meta["questions_sha256"]:
            print("INCONCLUSIVE  question set sha256 mismatch (stale baseline)")
            return 2

    C.wait_ready(args.url)
    cand_rows = []
    for row in base_rows:
        full = row["prompt"] + row["output"]
        try:
            pl, usage = C.score(args.url, args.model, full, meta.get("seed", 0))
        except Exception as e:
            print(f"INCONCLUSIVE  q{row['idx']}: scoring failed: {e}")
            return 2
        if len(pl) != row["pl_len"]:
            print(
                f"INCONCLUSIVE  q{row['idx']}: position count "
                f"{len(pl)} != baseline {row['pl_len']}"
            )
            return 2
        cand_rows.append(dict(C.position_rows(pl, row["n_prompt"], row["n_output"])))

    result = judge_rows(
        base_rows,
        cand_rows,
        meta.get("noise_mean", 0.0),
        meta.get("noise_se", 0.0),
        args.kl,
    )
    result["baseline"] = args.baseline
    result["candidate_model"] = args.model
    result["kl_override"] = args.kl
    if args.report:
        with open(args.report, "w") as f:
            json.dump(result, f, indent=2)

    v = result["verdict"]
    if v == "INCONCLUSIVE":
        print(f"INCONCLUSIVE  {result.get('reason', '')}")
        return 2
    line = (
        f"{v}  mean KL {result['mean_kl']:.3e} "
        f"{'<=' if v == 'PASS' else '>'} "
        f"noise {meta.get('noise_mean', 0.0):.3e} + 3x{meta.get('noise_se', 0.0):.3e} "
        f"({result['ratio']:.2f}xthresh) over {result['positions']} positions"
        if args.kl is None
        else f"{v}  mean KL {result['mean_kl']:.3e} "
        f"{'<=' if v == 'PASS' else '>'} --kl {args.kl:.3e} "
        f"({result['ratio']:.2f}xthresh) over {result['positions']} positions"
    )
    print(line)
    print(
        f"  median={result['median']:.3e} p99={result['p99']:.3e} "
        f"max={result['max']:.3e} argmax_flips={result['argmax_flips']}"
    )
    for name, s in result["by_depth"].items():
        print(
            f"  depth {name}: n={s['n']} mean={s['mean']:.3e} "
            f"p99={s['p99']:.3e} max={s['max']:.3e}"
        )
    for name, s in result["by_output_quartile"].items():
        print(f"  {name}: n={s['n']} mean={s['mean']:.3e} max={s['max']:.3e}")
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
