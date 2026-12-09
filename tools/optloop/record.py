#!/usr/bin/env python3
"""Record an optloop baseline: greedy outputs + teacher-forcing top-20 + noise.

Point at a RUNNING server (serve lifecycle is owned by the launch scripts).
For each question: generate greedily (temp=0, fixed seed), score prompt+output
with prompt_logprobs=20, then re-score all sequences concurrently so positions
land in different batch compositions; per-position KL(solo||concurrent) is the
noise floor. Output is JSONL: line 0 metadata, then one row per question.

The baseline file is immutable once recorded; candidates always judge against
the same file, never against a previous candidate.
"""

import argparse
import hashlib
import json
import math
import sys
import time

import _common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8199")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-concurrency", type=int, default=8)
    ap.add_argument(
        "--config-tag", default="", help="free-form serve config fingerprint"
    )
    ap.add_argument(
        "--model-path", default="", help="checkpoint path for the fingerprint"
    )
    ap.add_argument("--limit", type=int, default=0, help="debug: first N questions")
    args = ap.parse_args()

    qsha = hashlib.sha256(open(args.questions, "rb").read()).hexdigest()
    entries = [json.loads(line) for line in open(args.questions)]
    if args.limit:
        entries = entries[: args.limit]

    C.wait_ready(args.url)
    print(f"server ready: {args.url} ({C.server_version(args.url)})", flush=True)

    rows = []
    t0 = time.time()
    for idx, entry in enumerate(entries):
        prompt = entry["messages"][0]["content"] + " Let's think step by step.\n"
        out_text, n_prompt, n_out = C.generate(
            args.url, args.model, prompt, args.max_tokens, args.seed
        )
        full = prompt + out_text
        pl, usage = C.score(args.url, args.model, full, args.seed)
        # Anchor positions to the generation counts; this fork's scoring
        # usage reports whole-sequence tokens, and retokenization drifts the
        # boundary by <=2 tokens. Same text => same drift for all candidates.
        rows.append(
            {
                "idx": idx,
                "source": entry.get("source", ""),
                "prompt": prompt,
                "output": out_text,
                "n_prompt": n_prompt,
                "n_output": n_out,
                "pl_len": len(pl),
                "top_ids": [],
                "top_logprobs": [],
                "noise": [],
            }
        )
        for _, lps in C.position_rows(pl, n_prompt, n_out):
            ids = sorted(lps, key=lambda i: C.lp_val(lps[i]), reverse=True)
            rows[-1]["top_ids"].append(ids)
            rows[-1]["top_logprobs"].append([C.lp_val(lps[i]) for i in ids])
        if (idx + 1) % 16 == 0 or idx + 1 == len(entries):
            print(
                f"recorded {idx + 1}/{len(entries)} ({time.time() - t0:.0f}s)",
                flush=True,
            )

    print("noise pass: concurrent re-scoring ...", flush=True)
    fulls = [r["prompt"] + r["output"] for r in rows]
    conc = C.score_many(args.url, args.model, fulls, args.noise_concurrency)
    n_pos, n_nonzero = 0, 0
    for row, (pl2, _usage2) in zip(rows, conc, strict=False):
        for i, lps2 in C.position_rows(pl2, row["n_prompt"], row["n_output"]):
            if i >= len(row["top_ids"]):
                continue
            p = dict(zip(row["top_ids"][i], row["top_logprobs"][i], strict=False))
            kl = C.kl_at(p, lps2)
            row["noise"].append(kl)
            n_pos += 1
            n_nonzero += kl > 0
    noise_all = [x for r in rows for x in r["noise"]]
    nm, nsd = C.mean_std(noise_all)
    se = nsd / math.sqrt(len(noise_all)) if noise_all else 0.0
    print(
        f"noise: positions={n_pos} nonzero={n_nonzero} "
        f"mean={nm:.3e} sd={nsd:.3e} se={se:.3e}",
        flush=True,
    )

    meta = {
        "schema": C.SCHEMA,
        "kind": "optloop-baseline",
        "model": args.model,
        "model_path": args.model_path,
        "vllm_version": C.server_version(args.url),
        "config_tag": args.config_tag,
        "seed": args.seed,
        "temperature": 0,
        "topk": C.TOPK,
        "max_tokens": args.max_tokens,
        "noise_concurrency": args.noise_concurrency,
        "questions_sha256": qsha,
        "n_questions": len(rows),
        "noise_mean": nm,
        "noise_se": se,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(args.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"PASS  baseline written -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
