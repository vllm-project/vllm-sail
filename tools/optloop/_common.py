"""Shared client + KL math for optloop record/judge (stdlib only, no torch)."""

import hashlib
import json
import math
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TOPK = 20
SCHEMA = 1


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(base, path, payload, timeout=1200):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with _opener().open(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(base, timeout=3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with _opener().open(base + "/v1/models", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError(f"server not ready: {base}")


def server_version(base):
    try:
        with _opener().open(base + "/version", timeout=10) as r:
            return json.loads(r.read()).get("version", "unknown")
    except Exception:
        return "unknown"


def generate(base, model, prompt, max_tokens, seed=0):
    resp = post(
        base,
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": seed,
        },
    )
    ch = resp["choices"][0]
    return (
        ch["text"],
        resp["usage"]["prompt_tokens"],
        resp["usage"]["completion_tokens"],
    )


def score(base, model, text, seed=0):
    """Teacher-forcing pass: returns (prompt_logprobs list, usage)."""
    resp = post(
        base,
        "/v1/completions",
        {
            "model": model,
            "prompt": text,
            "max_tokens": 1,
            "temperature": 0,
            "seed": seed,
            "prompt_logprobs": TOPK,
        },
    )
    pl = resp["choices"][0].get("prompt_logprobs")
    if pl is None:
        raise RuntimeError("response has no prompt_logprobs field")
    return pl, resp["usage"]


def score_many(base, model, texts, concurrency):
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(lambda t: score(base, model, t), texts))


def output_offset(n_prompt_gen, n_out, pl_len):
    """Index in prompt_logprobs of the first generated output position.

    Anchored to the GENERATION prompt token count: this fork's scoring usage
    reports the whole-sequence count, not the prompt segment. Retokenizing
    prompt+output shifts the boundary by a small drift (merged/split tokens);
    both conventions (first row dropped or None-padded) are tolerated.
    """
    for drift in (0, -1, 1, -2, 2):
        n_prompt_retok = n_prompt_gen + drift
        if pl_len == n_prompt_retok + n_out - 1:
            return n_prompt_retok - 1
        if pl_len == n_prompt_retok + n_out:
            return n_prompt_retok
    raise ValueError(
        f"position count {pl_len} incompatible with gen {n_prompt_gen}+{n_out}"
    )


def lp_val(entry):
    return entry["logprob"] if isinstance(entry, dict) else entry


def kl_at(p_lps, q_lps):
    """KL(p||q) over p's top-K support, remainder mass in an 'other' bucket."""
    p = {i: math.exp(lp_val(v)) for i, v in p_lps.items()}
    q = {i: math.exp(lp_val(q_lps[i])) if i in q_lps else 0.0 for i in p}
    p_other = max(1e-12, 1.0 - sum(p.values()))
    q_other = max(1e-12, 1.0 - sum(q.values()))
    kl = p_other * math.log(p_other / q_other)
    for i, pi in p.items():
        if pi > 0:
            kl += pi * math.log(pi / max(q[i], 1e-12))
    return max(kl, 0.0)


def top1_id(lps):
    return max(lps, key=lambda i: lp_val(lps[i]))


def position_rows(pl, n_prompt_gen, n_out):
    """Yield (output_index, logprob_dict) for each scorable output position."""
    off = output_offset(n_prompt_gen, n_out, len(pl))
    rows = []
    for i in range(n_out):
        entry = pl[off + i] if off + i < len(pl) else None
        if entry:
            rows.append((i, entry))
    return rows


def mean_std(xs):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / n
    return m, math.sqrt(var)


def percentile(xs, pct):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round(pct / 100 * (len(s) - 1)))))
    return s[k]


# --- performance pricing (M3-v0) -------------------------------------------

_WORDS = (
    "the quick brown fox jumps over a lazy dog while data flows through "
    "layers of attention and experts route tokens across parallel devices "
    "memory bandwidth limits throughput when batches grow deep context "
    "windows stress cache pages and kernels compile just in time"
).split()


def build_prompt(seed, target_tokens):
    """Deterministic filler prompt; actual token count comes from usage."""
    rng = random.Random(seed)
    n_words = max(1, int(target_tokens / 1.2))
    return " ".join(rng.choice(_WORDS) for _ in range(n_words))


def timed_generate(base, model, prompt, max_tokens, seed=0, ignore_eos=True):
    t0 = time.perf_counter()
    resp = post(
        base,
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": seed,
            "ignore_eos": ignore_eos,
        },
    )
    return time.perf_counter() - t0, resp["usage"]


def run_shape_rep(base, model, prompt, max_tokens, concurrency, seed=0):
    """One timed repetition of a shape: `concurrency` parallel requests."""

    def one(_i):
        try:
            e2el, usage = timed_generate(base, model, prompt, max_tokens, seed)
            return {"e2el_s": e2el, "usage": usage}
        except Exception as e:
            return {"error": str(e)}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(one, range(concurrency)))
    return {
        "makespan_s": time.perf_counter() - t0,
        "e2el_s": [r["e2el_s"] for r in results if "error" not in r],
        "usages": [r["usage"] for r in results if "error" not in r],
        "errors": [r["error"] for r in results if "error" in r],
    }


def validate_workload(wl):
    if wl.get("schema") != SCHEMA:
        raise ValueError(f"unsupported workload schema: {wl.get('schema')}")
    shapes = wl.get("shapes") or []
    if not shapes:
        raise ValueError("workload has no shapes")
    names = [s["name"] for s in shapes]
    if len(set(names)) != len(names):
        raise ValueError("duplicate shape names")
    wsum = sum(s["weight"] for s in shapes)
    if abs(wsum - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1, got {wsum}")
    for s in shapes:
        if s["weight"] <= 0:
            raise ValueError(f"shape {s['name']}: weight must be positive")
        if not 1 <= s["concurrency"] <= wl["max_num_seqs"]:
            raise ValueError(
                f"shape {s['name']}: concurrency {s['concurrency']} "
                f"outside 1..{wl['max_num_seqs']}"
            )
        if s["prompt_tokens"] + s["max_tokens"] > wl["max_model_len"]:
            raise ValueError(f"shape {s['name']}: exceeds max_model_len")
        if s["prompt_tokens"] < 1 or s["max_tokens"] < 1:
            raise ValueError(f"shape {s['name']}: token counts must be >= 1")
    if wl.get("warmup", 0) < 0 or wl.get("reps", 0) < 2:
        raise ValueError("need warmup >= 0 and reps >= 2")


def load_workload(path):
    with open(path) as f:
        wl = json.load(f)
    validate_workload(wl)
    return wl


def weighted_cost(rows):
    cost = sum(r["weight"] * r["mean"] for r in rows)
    cost_se = math.sqrt(sum(r["weight"] ** 2 * r["se"] ** 2 for r in rows))
    return cost, cost_se


def measure_workload(base, model, wl, reps=None, log=None):
    """Warmup + timed reps per shape, round-robin interleaved across shapes.

    Raises RuntimeError on any failed request or token-count drift: dropping
    reps silently would bias the timing. Returns one stats row per shape.
    """
    reps = reps if reps is not None else wl["reps"]
    warmup = wl.get("warmup", 2)
    seed = wl.get("seed", 0)
    shapes = wl["shapes"]
    prompts = [build_prompt(seed, s["prompt_tokens"]) for s in shapes]
    shas = [hashlib.sha256(p.encode()).hexdigest() for p in prompts]

    def check(rep, s, phase):
        if rep["errors"]:
            raise RuntimeError(f"{phase} {s['name']}: {rep['errors'][0]}")
        for u in rep["usages"]:
            if u["completion_tokens"] != s["max_tokens"]:
                raise RuntimeError(
                    f"{phase} {s['name']}: completion_tokens "
                    f"{u['completion_tokens']} != {s['max_tokens']}"
                )

    for s, p in zip(shapes, prompts, strict=False):
        for _ in range(warmup):
            check(
                run_shape_rep(base, model, p, s["max_tokens"], s["concurrency"], seed),
                s,
                "warmup",
            )

    reps_s = [[] for _ in shapes]
    prompt_tokens = [None] * len(shapes)
    for r in range(reps):
        for i, s in enumerate(shapes):
            rep = run_shape_rep(
                base, model, prompts[i], s["max_tokens"], s["concurrency"], seed
            )
            check(rep, s, f"rep {r + 1}")
            pt = rep["usages"][0]["prompt_tokens"]
            if prompt_tokens[i] is None:
                prompt_tokens[i] = pt
            elif pt != prompt_tokens[i]:
                raise RuntimeError(f"shape {s['name']}: prompt_tokens drift {pt}")
            reps_s[i].append(rep["makespan_s"])
        if log:
            log(f"rep {r + 1}/{reps} done")

    rows = []
    for i, s in enumerate(shapes):
        m, sd = mean_std(reps_s[i])
        se = sd / math.sqrt(len(reps_s[i]))
        rows.append(
            {
                "name": s["name"],
                "weight": s["weight"],
                "concurrency": s["concurrency"],
                "prompt_sha256": shas[i],
                "prompt_tokens": prompt_tokens[i],
                "completion_tokens": s["max_tokens"],
                "reps_s": reps_s[i],
                "mean": m,
                "sd": sd,
                "se": se,
                "cv": sd / m if m > 0 else 0.0,
                "median": percentile(reps_s[i], 50),
                "p95": percentile(reps_s[i], 95),
                "failures": 0,
            }
        )
    return rows
