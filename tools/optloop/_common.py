"""Shared client + KL math for optloop record/judge (stdlib only, no torch)."""

import json
import math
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
