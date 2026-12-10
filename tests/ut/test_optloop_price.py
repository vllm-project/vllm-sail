"""CPU tests for optloop performance pricing logic (no torch/device/server)."""

import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "optloop"
sys.path.insert(0, str(TOOLS))

import _common as C  # noqa: E402
import price_judge as PJ  # noqa: E402


def _row(name="s", weight=1.0, mean=1.0, se=0.001, cv=0.01, failures=0):
    return {
        "name": name,
        "weight": weight,
        "mean": mean,
        "se": se,
        "cv": cv,
        "failures": failures,
    }


def _scale(rows, factor):
    return [dict(r, mean=r["mean"] * factor) for r in rows]


def test_self_compare_pass_no_gain():
    rows = [_row("a", 0.5, 2.0), _row("b", 0.5, 4.0)]
    res = PJ.price_rows(rows, rows)
    assert res["verdict"] == "PASS"
    assert res["gain_claimed"] == 0.0
    assert res["delta"] == pytest.approx(0.0)


def test_uniform_speedup_claims_gain():
    base = [_row("a", 0.5, 2.0), _row("b", 0.5, 4.0)]
    res = PJ.price_rows(base, _scale(base, 0.8))
    assert res["verdict"] == "PASS"
    assert res["gain_claimed"] == pytest.approx(0.2, abs=1e-9)


def test_uniform_slowdown_regression():
    base = [_row("a", 0.5, 2.0), _row("b", 0.5, 4.0)]
    res = PJ.price_rows(base, _scale(base, 1.2))
    assert res["verdict"] == "REGRESSION"
    assert res["gain_claimed"] == 0.0


def test_small_gain_inside_floor_not_claimed():
    base = [_row(mean=10.0)]
    res = PJ.price_rows(base, _scale(base, 0.99))
    assert res["verdict"] == "PASS"
    assert res["gain_claimed"] == 0.0


def test_small_loss_inside_band_pass():
    base = [_row(mean=10.0)]
    res = PJ.price_rows(base, _scale(base, 1.01))
    assert res["verdict"] == "PASS"


def test_flat_weighted_sum_tail_regression():
    base = [_row("a", 0.5, 1.0), _row("b", 0.5, 1.0)]
    cand = [_row("a", 0.5, 1.3), _row("b", 0.5, 0.7)]
    res = PJ.price_rows(base, cand)
    assert res["delta"] == pytest.approx(0.0, abs=1e-9)
    assert res["verdict"] == "REGRESSION"
    assert "a" in res["reason"]
    assert res["per_shape"]["a"]["verdict"] == "REGRESSION"
    assert res["per_shape"]["b"]["verdict"] == "OK"


def test_high_cv_inconclusive():
    base = [_row()]
    cand = [_row(cv=0.2)]
    res = PJ.price_rows(base, cand)
    assert res["verdict"] == "INCONCLUSIVE"
    assert "cv" in res["reason"]


def test_failed_requests_inconclusive():
    base = [_row()]
    res = PJ.price_rows(base, [_row(failures=1)])
    assert res["verdict"] == "INCONCLUSIVE"


def test_shape_mismatch_inconclusive():
    res = PJ.price_rows([_row("a")], [_row("b")])
    assert res["verdict"] == "INCONCLUSIVE"
    assert "mismatch" in res["reason"]


def test_floor_override_logged_and_widens_band():
    base = [_row(mean=10.0)]
    cand = _scale(base, 0.95)
    default = PJ.price_rows(base, cand)
    wide = PJ.price_rows(base, cand, floor=0.10)
    assert default["gain_claimed"] == pytest.approx(0.05, abs=1e-9)
    assert wide["floor"] == 0.10
    assert wide["gain_claimed"] == 0.0


def test_se_composition_and_band():
    base = [_row("a", 0.5, 2.0, se=0.01), _row("b", 0.5, 4.0, se=0.02)]
    cand = [_row("a", 0.5, 2.1, se=0.01), _row("b", 0.5, 4.0, se=0.03)]
    res = PJ.price_rows(base, cand, z=3.0, floor=0.02)
    expect_se = math.sqrt(0.25 * (0.01**2 + 0.01**2) + 0.25 * (0.02**2 + 0.03**2))
    assert res["delta_se"] == pytest.approx(expect_se)
    cost_b = 0.5 * 2.0 + 0.5 * 4.0
    assert res["band"] == pytest.approx(max(3.0 * expect_se, 0.02 * cost_b))
    assert res["delta"] == pytest.approx(0.5 * 0.1)


def test_build_prompt_deterministic():
    a = C.build_prompt(0, 512)
    assert a == C.build_prompt(0, 512)
    assert a != C.build_prompt(1, 512)
    assert len(a.split()) == int(512 / 1.2)


def test_validate_workload_rejects_bad_specs():
    good = {
        "schema": 1,
        "max_num_seqs": 8,
        "max_model_len": 24576,
        "warmup": 2,
        "reps": 8,
        "shapes": [
            {
                "name": "s",
                "prompt_tokens": 100,
                "max_tokens": 10,
                "concurrency": 1,
                "weight": 1.0,
            }
        ],
    }
    C.validate_workload(good)
    with pytest.raises(ValueError):
        C.validate_workload(dict(good, shapes=[dict(good["shapes"][0], weight=0.5)]))
    with pytest.raises(ValueError):
        C.validate_workload(
            dict(good, shapes=[dict(good["shapes"][0], concurrency=16)])
        )
    with pytest.raises(ValueError):
        C.validate_workload(
            dict(good, shapes=[dict(good["shapes"][0], prompt_tokens=30000)])
        )
    with pytest.raises(ValueError):
        C.validate_workload(dict(good, reps=1))
    with pytest.raises(ValueError):
        C.validate_workload(dict(good, shapes=good["shapes"] * 2))
