#!/usr/bin/env python3
"""Build the optloop question set: 96 gsm8k train samples + 2 long-context entries.

Deterministic (fixed seed); the output JSONL is committed and its sha256 is
recorded in every baseline fingerprint.
"""

import argparse
import hashlib
import json
import random

LONG_TARGETS = (8192, 16384)  # approx prompt tokens, ~4 chars/token


def build(train_path, n_short=96, seed=0):
    rows = []
    with open(train_path) as f:
        for line in f:
            rows.append(json.loads(line))
    rng = random.Random(seed)
    sample = rng.sample(rows, n_short)
    questions = [
        {
            "source": "gsm8k-train",
            "messages": [{"role": "user", "content": r["question"]}],
        }
        for r in sample
    ]
    # Long-context entries: pack many problems into one prompt, ask for the last.
    pool = [r for r in rows if r not in sample]
    for target in LONG_TARGETS:
        parts, approx = [], 0
        i = 0
        while approx < target:
            q = pool[i % len(pool)]["question"]
            parts.append(q)
            approx += len(q) // 4 + 16
            i += 1
        body = "\n\n".join(f"Problem {k + 1}: {q}" for k, q in enumerate(parts))
        content = (
            "Below is a list of math problems. Solve only the LAST problem, "
            "step by step.\n\n" + body
        )
        questions.append(
            {
                "source": f"gsm8k-long-{target // 1024}k",
                "messages": [{"role": "user", "content": content}],
            }
        )
    return questions


def prompt_text(entry):
    return entry["messages"][0]["content"] + " Let's think step by step.\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train", default="/ppuswhome/wanli.swl/data_gsm8k/raw/train.jsonl"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    questions = build(args.train, args.n, args.seed)
    with open(args.out, "w") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"wrote {len(questions)} questions -> {args.out}\nsha256={sha}")


if __name__ == "__main__":
    main()
