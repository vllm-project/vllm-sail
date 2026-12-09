"""CPU tests for optloop judge KL math and verdict logic (no torch/device)."""

import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "optloop"
sys.path.insert(0, str(TOOLS))

import _common as C  # noqa: E402
import judge as J  # noqa: E402


def _dist(top_lp=-0.1, n=20):
    """Synthetic top-20 distribution: dominant top-1, geometric tail."""
    lps = {}
    remaining = 1.0 - math.exp(top_lp)
    for i in range(n):
        p = math.exp(top_lp) if i == 0 else remaining * 0.5**i
        lps[str(1000 + i)] = math.log(p)
    return lps


def _row(idx=0, n_prompt=64, n_output=8, dist=None):
    dist = dist or _dist()
    ids = list(dist)
    return {
        "idx": idx,
        "n_prompt": n_prompt,
        "n_output": n_output,
        "top_ids": [ids] * n_output,
        "top_logprobs": [[dist[i] for i in ids]] * n_output,
    }


def test_kl_identical_zero():
    d = _dist()
    assert C.kl_at(d, d) == pytest.approx(0.0, abs=1e-12)


def test_kl_positive_on_shift():
    p = _dist()
    q = dict(p)
    q["1000"], q["1001"] = q["1001"], q["1000"]
    assert C.kl_at(p, q) > 0


def test_kl_missing_candidate_id():
    p = _dist()
    q = {k: v for k, v in p.items() if k != "1001"}
    assert C.kl_at(p, q) > 0


def test_output_offset_dropped_first():
    assert C.output_offset(46, 78, 123) == 45


def test_output_offset_padded_first():
    assert C.output_offset(46, 78, 124) == 46


def test_output_offset_boundary_drift():
    # retokenization merged one boundary token: total 123 -> 122
    assert C.output_offset(46, 78, 122) == 44


def test_output_offset_mismatch_raises():
    with pytest.raises(ValueError):
        C.output_offset(46, 78, 100)


def test_verdict_pass_identical():
    rows = [_row(0), _row(1, n_prompt=2000)]
    cand = [
        {
            i: dict(zip(r["top_ids"][i], r["top_logprobs"][i], strict=False))
            for i in range(r["n_output"])
        }
        for r in rows
    ]
    res = J.judge_rows(rows, cand, noise_mean=1e-3, noise_se=1e-5)
    assert res["verdict"] == "PASS"
    assert res["mean_kl"] == pytest.approx(0.0, abs=1e-12)
    assert res["argmax_flips"] == 0
    assert "<1k" in res["by_depth"] and "1k-4k" in res["by_depth"]


def test_verdict_fail_on_perturbation():
    rows = [_row(0)]
    cand = []
    for r in rows:
        per_pos = {}
        for i in range(r["n_output"]):
            d = dict(zip(r["top_ids"][i], r["top_logprobs"][i], strict=False))
            d["1000"] -= 5.0  # push top-1 below top-2 -> argmax flip
            per_pos[i] = d
        cand.append(per_pos)
    res = J.judge_rows(rows, cand, noise_mean=1e-3, noise_se=1e-5)
    assert res["verdict"] == "FAIL"
    assert res["argmax_flips"] > 0
    assert res["top_flips"][0]["regret"] > 0


def test_verdict_inconclusive_on_gap():
    rows = [_row(0)]
    cand = [
        {0: dict(zip(rows[0]["top_ids"][0], rows[0]["top_logprobs"][0], strict=False))}
    ]
    res = J.judge_rows(rows, cand, noise_mean=1e-3, noise_se=1e-5)
    assert res["verdict"] == "INCONCLUSIVE"
    assert "gaps" in res["reason"]


def test_kl_override():
    rows = [_row(0)]
    cand = []
    for r in rows:
        per_pos = {}
        for i in range(r["n_output"]):
            d = dict(zip(r["top_ids"][i], r["top_logprobs"][i], strict=False))
            d["1000"] -= 0.05
            per_pos[i] = d
        cand.append(per_pos)
    strict = J.judge_rows(rows, cand, noise_mean=0.0, noise_se=0.0)
    loose = J.judge_rows(rows, cand, noise_mean=0.0, noise_se=0.0, kl_override=10.0)
    assert strict["verdict"] == "FAIL"
    assert loose["verdict"] == "PASS"
    assert loose["threshold"] == 10.0


def test_noise_floor_threshold():
    rows = [_row(0)]
    cand = []
    for r in rows:
        per_pos = {}
        for i in range(r["n_output"]):
            d = dict(zip(r["top_ids"][i], r["top_logprobs"][i], strict=False))
            d["1000"] -= 0.001
            per_pos[i] = d
        cand.append(per_pos)
    res = J.judge_rows(rows, cand, noise_mean=1.0, noise_se=0.1)
    assert res["threshold"] == pytest.approx(1.3)
    assert res["verdict"] == "PASS"
