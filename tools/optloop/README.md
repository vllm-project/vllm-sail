# optloop — teacher-forcing inner-loop judge

Numerical gate for the agent optimization inner loop: a candidate vLLM SAIL
configuration is judged against a recorded baseline by re-scoring the
baseline's own greedy outputs (teacher forcing via `prompt_logprobs=20`) and
comparing per-position KL to a measured noise floor. Pure OpenAI-client
tooling; no torch, no engine changes.

This is an **inner-loop** gate. It does not replace merge gates
(`tests/ut`, gsm8k golden, human review).

## Files

- `build_questions.py` — regenerate the question set (deterministic).
- `questions/gsm8k_96_long2.jsonl` — 96 gsm8k-train samples + ~8k/~16k
  long-context entries. Committed; its sha256 is part of every baseline
  fingerprint.
- `record.py` — record a baseline against a running server.
- `judge.py` — judge a candidate server against a baseline file.
- `price_record.py` — record a PERFORMANCE baseline for a declared workload.
- `price_judge.py` — price a candidate against a perf baseline.
- `workloads/pricing_v0_*.json` — declared pricing shapes with weights.
  Committed; sha256 is part of every perf baseline fingerprint.
- `_common.py` — shared client + KL math + timing helpers (stdlib only).

## Usage

Serve lifecycle is owned by the launch scripts (see the ppu-vllm-test skill);
these tools only talk to a running server.

```bash
# 1. Record a baseline (once per model x chip x config fingerprint)
python tools/optloop/record.py \
  --url http://localhost:8199 --model qwen25-15b \
  --questions tools/optloop/questions/gsm8k_96_long2.jsonl \
  --model-path /path/to/checkpoint --config-tag "tp1-eager-util0.30-..." \
  --out $REPORTS_ROOT/baseline-qwen25-15b-m890p-<confighash>.jsonl

# 2. Judge a candidate (every inner-loop iteration)
python tools/optloop/judge.py \
  --url http://localhost:8199 --model qwen25-15b \
  --baseline $REPORTS_ROOT/baseline-...jsonl \
  --report $REPORTS_ROOT/judge-<candidate>.json
```

Verdict line + exit code: `0=PASS`, `1=FAIL`, `2=INCONCLUSIVE`
(stale fingerprint, coverage gap, server/scoring failure).

Threshold = baseline `noise_mean + 3 x noise_se`. The noise floor is measured
at record time by re-scoring every sequence under concurrent submission
(different batch compositions). `--kl <nats>` overrides it explicitly for
"trade accuracy for speed" decisions; the override is logged in the report.

## Performance pricing (M3-v0)

After a candidate PASSes the numerical gate, price it against a perf baseline
recorded on the same workload:

```bash
# 1. Record a perf baseline (once per model x chip x config fingerprint)
python tools/optloop/price_record.py \
  --url http://localhost:8199 --model qwen25-15b \
  --workload tools/optloop/workloads/pricing_v0_15b.json \
  --model-path /path/to/checkpoint --config-tag "tp1-eager-..." \
  --out $REPORTS_ROOT/perf-baseline-qwen25-15b-m890p-<confighash>.jsonl

# 2. Price a candidate (only if judge.py exited 0)
python tools/optloop/price_judge.py \
  --url http://localhost:8199 --model qwen25-15b \
  --baseline $REPORTS_ROOT/perf-baseline-...jsonl \
  --workload tools/optloop/workloads/pricing_v0_15b.json \
  --report $REPORTS_ROOT/price-<candidate>.json
```

Each shape runs warmup reps (discarded; first-request JIT) then R timed reps,
round-robin interleaved across shapes. The shape metric is the makespan of its
concurrent request group (`ignore_eos` keeps output lengths fixed). Weighted
`cost = sum(weight x makespan)`.

Verdict line + exit code: `0=PASS` (includes within-noise), `1=REGRESSION`,
`2=INCONCLUSIVE` (fingerprint drift, failed requests, cv > 0.15 on either
side — increase reps or wait for a free card).

Decision band = `max(z x delta_se, floor x cost_baseline)` with `z=3` and
`--floor` default 0.02 (relative floor guards against se underestimating
correlated drift; overrides are logged like `--kl`). **PASS does not mean
faster**: gains inside the band are never claimed (`gain_claimed=0`). A
per-shape guard fails any single shape regressing beyond
`max(z x se_delta, 10% of its baseline mean)`, so a flat weighted sum cannot
carry a tail regression.

Deferred beyond v0: trace-derived shape weights, asys kernel attribution,
cache-cold (L2-flush / pre-image) protocols.

## Discipline

- Baseline files are immutable once recorded. Candidates always compare to
  the same baseline, never to the previous candidate (no stacked drift).
- A vllm pin upgrade or wheel rebuild invalidates the baseline — re-record.
  `judge.py` checks model name and question-set sha256; keep serve config in
  `--config-tag` so stale-stack comparisons are visible.
- Read the segmented report (`by_depth`, `by_output_quartile`): the mean is
  tail-carried; a candidate that passes at 512 tokens but fails at 16k must
  not slip through.
- Candidates that FAIL numerically must not proceed to performance pricing.
- Known coverage gap: scoring runs prefill/chunked-prefill only, not the
  decode program. Long outputs (>=512 tokens) deepen the scored prefix;
  decode-path sampling checks are planned for P1.

## Tests

```bash
.venv-test/bin/python -m pytest tests/ut/test_optloop_judge.py tests/ut/test_optloop_price.py -q
```

CPU-only synthetic logprob/timing fixtures; part of the torch-free merge gate.
