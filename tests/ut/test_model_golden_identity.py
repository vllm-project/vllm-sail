# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for GSM8K golden identity, accuracy gates and promotion."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.models import _accuracy_gate as gate
from tests.e2e.models import _offline_runner as runner

CHECKPOINT_A = "/nas_aisw/datasets/checkpoints/LLM/DeepSeek/v4/DeepSeek-V4"
CHECKPOINT_B = (
    "/nas_aisw/datasets/checkpoints/LLM/DeepSeek/v4/DeepSeek-V4-W8A8-INT8-Flash"
)
CHIP = "890p"
EVAL_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "eval" / "ppu_gsm8k_eval.py"
)


def _load_evaluator():
    spec = importlib.util.spec_from_file_location("ppu_gsm8k_eval", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # GSM8K_DATASET_PATH is required at module level; supply a
    # placeholder so import succeeds in CPU-only UT.
    _sentinel = "GSM8K_DATASET_PATH" not in os.environ
    if _sentinel:
        os.environ["GSM8K_DATASET_PATH"] = "/unused/gsm8k"
    try:
        spec.loader.exec_module(module)
    finally:
        if _sentinel:
            del os.environ["GSM8K_DATASET_PATH"]
    return module


#: The sampling contract every golden in these tests was recorded under.
_GENERATION: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "max_tokens": 10240,
}


def _make_golden(
    chip: str = CHIP,
    checkpoint: str = CHECKPOINT_A,
    score: float = 0.92,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a schema-v2 golden record with sensible defaults."""
    kwargs: dict[str, Any] = {
        "model_key": "demo_model",
        "chip": chip,
        "checkpoint": checkpoint,
        "dataset_cfg": {
            "dataset_id": "/data/gsm8k",
            "few_shot_num": 4,
            "few_shot_random": False,
            "subset_list": ["main"],
            "num_expected": 1319,
        },
        "serving_cfg": {
            "tensor_parallel_size": 8,
            "gpu_memory_utilization": 0.9,
            "seed": 0,
        },
        "generation_cfg": dict(_GENERATION),
        "score": score,
        # Correct answers, i.e. round(score * num).
        "score_num": round(score * 1319),
    }
    kwargs.update(overrides)
    return gate.build_accuracy_golden(**kwargs)


# ---------------------------------------------------------------------------
# Checkpoint identity helpers (from _offline_runner).
# ---------------------------------------------------------------------------


def test_checkpoint_tail_keeps_last_two_segments() -> None:
    assert runner._checkpoint_tail(CHECKPOINT_B) == "v4/DeepSeek-V4-W8A8-INT8-Flash"
    assert runner._checkpoint_tail("relative/ckpt") == "relative/ckpt"
    assert runner._checkpoint_tail("ckpt") == "ckpt"
    assert runner._checkpoint_tail(None) is None


def test_current_model_keys_bind_to_distinct_checkpoint_identities() -> None:
    checkpoints = {
        "minimax-m3-fp8": (
            "/ppusw/datasets/checkpoints/LLM/T-HEAD/m3/"
            "MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken"
        ),
        "qwen3.8-flash-next": (
            "/ppusw/datasets/checkpoints/LLM/Qwen/v3.8/Qwen3.8-Flash-Next"
        ),
    }
    identities = set()
    for model_key, checkpoint in checkpoints.items():
        golden = _make_golden(checkpoint=checkpoint, model_key=model_key)
        checkpoint_tail = runner._checkpoint_tail(checkpoint)
        identities.add(checkpoint_tail)
        assert golden["model"] == model_key
        assert golden["checkpoint_tail"] == checkpoint_tail
        assert gate.check_golden_identity(
            golden, chip=CHIP, checkpoint_tail=checkpoint_tail
        ) == (True, None)
    assert len(identities) == len(checkpoints)


class _FakeHFConfig:
    quantization_config = {"quant_method": "w8a8_int8"}


class _FakeModelConfig:
    hf_config = _FakeHFConfig()
    quantization = "w8a8_int8"


class _FakeEngine:
    model_config = _FakeModelConfig()


class _FakeLLM:
    llm_engine = _FakeEngine()


class _ExplodingEngine:
    @property
    def model_config(self) -> Any:
        raise RuntimeError("engine introspection blew up")


class _ExplodingLLM:
    llm_engine = _ExplodingEngine()


def test_quantization_probe_is_best_effort() -> None:
    info = runner._quantization_info(_FakeLLM())
    assert info is not None
    assert info["quant_method"] == "w8a8_int8"
    assert info["hf_quantization_config"] == {"quant_method": "w8a8_int8"}
    assert runner._quantization_info(None) is None
    assert runner._quantization_info(_ExplodingLLM()) is None
    assert runner._quantization_info(object()) is None


# ---------------------------------------------------------------------------
# check_golden_identity — chip / checkpoint_tail / benchmark.
# ---------------------------------------------------------------------------


def test_identity_chip_mismatch_fails() -> None:
    golden = _make_golden(chip="890p")
    tail = runner._checkpoint_tail(CHECKPOINT_A)
    ok, err = gate.check_golden_identity(golden, chip="810e", checkpoint_tail=tail)
    assert ok is False
    assert "chip mismatch" in err
    assert "810e" in err


def test_identity_checkpoint_mismatch_fails() -> None:
    golden = _make_golden(checkpoint=CHECKPOINT_A)
    tail_b = runner._checkpoint_tail(CHECKPOINT_B)
    ok, err = gate.check_golden_identity(golden, chip=CHIP, checkpoint_tail=tail_b)
    assert ok is False
    assert "checkpoint mismatch" in err


def test_identity_benchmark_mismatch_fails() -> None:
    golden = _make_golden()
    golden["benchmark"] = "humaneval"
    tail = runner._checkpoint_tail(CHECKPOINT_A)
    ok, err = gate.check_golden_identity(
        golden, chip=CHIP, checkpoint_tail=tail, benchmark="gsm8k"
    )
    assert ok is False
    assert "benchmark mismatch" in err


def test_identity_missing_checkpoint_tail_is_ok() -> None:
    """A golden without checkpoint_tail should pass identity."""
    golden = _make_golden()
    golden.pop("checkpoint_tail", None)
    ok, err = gate.check_golden_identity(
        golden, chip=CHIP, checkpoint_tail="something/else"
    )
    assert ok is True


def test_identity_missing_benchmark_is_ok() -> None:
    """A golden without benchmark field should pass identity."""
    golden = _make_golden()
    golden.pop("benchmark", None)
    ok, err = gate.check_golden_identity(
        golden,
        chip=CHIP,
        checkpoint_tail=runner._checkpoint_tail(CHECKPOINT_A),
    )
    assert ok is True


def test_score_threshold_without_a_golden() -> None:
    assert gate.check_score_threshold(0.95) == (True, None)
    assert gate.check_score_threshold(0.90) == (True, None)
    assert gate.check_score_threshold(0.80, threshold=0.70) == (True, None)
    ok, error = gate.check_score_threshold(0.89)
    assert not ok and "below threshold" in error
    ok, error = gate.check_score_threshold(0.60, threshold=0.70)
    assert not ok and "0.7" in error


@pytest.mark.parametrize(
    "score", [float("nan"), float("inf"), -float("inf"), -0.1, 1.1]
)
def test_invalid_accuracy_score(score: float) -> None:
    ok, error = gate.check_score_threshold(score)
    assert not ok and error == f"invalid accuracy score: {score!r}"


def test_completeness_precedes_accuracy_when_sample_count_is_known() -> None:
    golden = _make_golden()
    for score in (0.92, 0.5):
        ok, error = gate.check_accuracy_golden(score, 100, golden)
        assert not ok and "completeness" in error and "1319" in error
    del golden["dataset"]["num_expected"]
    assert gate.check_accuracy_golden(0.92, 100, golden) == (True, None)


@pytest.mark.parametrize(
    "baseline, score",
    [(0.92, 0.90), (0.92, 0.91), (0.92, 0.92 + 0.02), (0.95, 0.935)],
)
def test_accuracy_band_includes_both_bounds(baseline: float, score: float) -> None:
    golden = _make_golden(score=baseline)
    assert gate.check_accuracy_golden(score, 1319, golden) == (True, None)


@pytest.mark.parametrize(
    "baseline, score, tolerance, bound",
    [
        (0.92, 0.85, None, "0.9000"),
        (0.80, 0.90, None, "0.8200"),
        (0.95, 0.935, {"mode": "band", "abs": 0.01}, "0.9400"),
    ],
)
def test_accuracy_outside_band(
    baseline: float, score: float, tolerance: dict[str, Any] | None, bound: str
) -> None:
    golden = _make_golden(score=baseline, tolerance=tolerance)
    ok, error = gate.check_accuracy_golden(score, 1319, golden)
    assert not ok and "band gate failed" in error and bound in error


def test_legacy_lower_bound_is_one_sided() -> None:
    tolerance = {"mode": "lower_bound", "rel": 0.99, "abs": 0.02, "hard_floor": 0.90}
    golden = _make_golden(score=0.95, tolerance=tolerance)
    assert golden["tolerance"] == tolerance
    assert gate.check_accuracy_golden(0.94, 1319, golden) == (True, None)
    assert gate.check_accuracy_golden(1.0, 1319, golden) == (True, None)
    ok, error = gate.check_accuracy_golden(0.92, 1319, golden)
    assert not ok and "regression" in error
    ok, error = gate.check_accuracy_golden(0.89, 1319, golden)
    assert not ok and "hard floor" in error


def test_generation_config_requires_a_record_but_allows_equivalent_numbers() -> None:
    golden = _make_golden(generation_cfg={**_GENERATION, "temperature": 1})
    run = {**_GENERATION, "max_tokens": 10240.0}
    assert gate.check_generation_config(golden, run) == (True, None)
    del golden["generation"]
    ok, error = gate.check_generation_config(golden, run)
    assert not ok and "--update-golden" in error


def test_golden_round_trip(tmp_path: Path) -> None:
    record = _make_golden(score=0.93)
    path = tmp_path / "golden" / "demo_model_890p.json"
    gate.write_golden(record, path)
    assert path.exists()

    loaded = gate.read_golden(path)
    assert loaded["schema_version"] == 2
    assert loaded["chip"] == CHIP
    assert loaded["score"] == 0.93
    assert loaded["checkpoint"] == CHECKPOINT_A
    assert loaded["checkpoint_tail"] is not None
    assert loaded["model"] == "demo_model"
    assert loaded["benchmark"] == "gsm8k"
    assert loaded["score_num"] == round(0.93 * 1319)
    assert loaded["generation"] == _GENERATION
    assert loaded["tolerance"] == {"mode": "band", "abs": 0.02}
    assert loaded["measured_at"]
    assert gate.check_accuracy_golden(0.93, 1319, loaded) == (True, None)


# ---------------------------------------------------------------------------
# Pending-review naming and separation.
# ---------------------------------------------------------------------------


def test_pending_golden_filename_contains_suffix() -> None:
    name = gate.pending_golden_filename("demo_model", "890p")
    assert name == ("accuracy_demo_model_890p.pending-review.json")


def test_golden_filename_is_formal() -> None:
    name = gate.golden_filename("demo_model", "890p")
    assert name == "accuracy_demo_model_890p.json"
    assert not name.endswith(runner.PENDING_REVIEW_SUFFIX)


def _compare_golden(
    root: Path, record: dict[str, Any], *, num: int = 1319, update: bool = False
) -> dict[str, Any]:
    return _load_evaluator()._golden_compare(
        record=record,
        score=record["score"],
        num=num,
        chip=CHIP,
        ckpt_tail=record["checkpoint_tail"],
        gf=root / gate.golden_filename("demo_model", CHIP),
        pending_gf=root / gate.pending_golden_filename("demo_model", CHIP),
        golden_root=root,
        update_golden=update,
        model_key="demo_model",
    )


def test_golden_creation_and_promotion(tmp_path: Path) -> None:
    record = _make_golden()
    formal = tmp_path / gate.golden_filename("demo_model", CHIP)
    pending = tmp_path / gate.pending_golden_filename("demo_model", CHIP)

    with pytest.warns(UserWarning, match="wrote pending"):
        assert _compare_golden(tmp_path, record)["status"] == "created"
    assert gate.read_golden(pending) == record
    assert not formal.exists()

    assert _compare_golden(tmp_path, record, update=True)["status"] == "updated"
    assert gate.read_golden(formal) == record
    assert not pending.exists()


def test_incomplete_run_writes_no_golden(tmp_path: Path) -> None:
    result = _compare_golden(tmp_path, _make_golden(), num=20)
    assert result["status"] == "fail_completeness"
    assert not (tmp_path / gate.golden_filename("demo_model", CHIP)).exists()
    assert not (tmp_path / gate.pending_golden_filename("demo_model", CHIP)).exists()


def test_update_golden_below_threshold_preserves_baselines(tmp_path: Path) -> None:
    formal = tmp_path / gate.golden_filename("demo_model", CHIP)
    pending = tmp_path / gate.pending_golden_filename("demo_model", CHIP)
    original = _make_golden(score=0.95)
    gate.write_golden(original, formal)
    gate.write_golden(original, pending)

    result = _compare_golden(tmp_path, _make_golden(score=0.5), update=True)
    assert result["status"] == "fail_threshold"
    assert gate.read_golden(formal) == original
    assert gate.read_golden(pending) == original


@pytest.mark.parametrize("score, status", [(0.61, "pass"), (0.55, "fail_accuracy")])
def test_committed_golden_uses_its_band_below_the_fallback_threshold(
    tmp_path: Path, score: float, status: str
) -> None:
    formal = tmp_path / gate.golden_filename("demo_model", CHIP)
    gate.write_golden(_make_golden(score=0.60), formal)
    result = _compare_golden(tmp_path, _make_golden(score=score))
    assert result["status"] == status
    if status == "pass":
        assert result["error"] is None
    else:
        assert "band gate failed" in result["error"]


@pytest.mark.parametrize(
    "generation, details",
    [
        ({**_GENERATION, "temperature": 0.0}, ("temperature", "run=0.0")),
        ({**_GENERATION, "top_k": 20}, ("top_k", "<absent>")),
        ({"temperature": 1.0}, ("top_p", "max_tokens")),
    ],
)
def test_changed_sampling_contract_invalidates_matching_scores(
    tmp_path: Path, generation: dict[str, Any], details: tuple[str, ...]
) -> None:
    formal = tmp_path / gate.golden_filename("demo_model", CHIP)
    gate.write_golden(_make_golden(), formal)
    result = _compare_golden(tmp_path, _make_golden(generation_cfg=generation))
    assert result["status"] == "fail_config"
    for detail in details:
        assert detail in result["error"]
