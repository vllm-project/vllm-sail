# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of Nightly job expansion and dispatch-only baseline capture."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SLUG = "deepseek-v4.1-flash"
POLICY = Path(f"tests/ppu/policy/models/{SLUG}.yaml")


@pytest.fixture
def selector(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/ci"))
    import ppu_e2e_select
    import ppu_recipe

    policy = ppu_recipe._load_yaml(ROOT / POLICY)
    policy["tiers"].pop("model_sanity")
    recipe = ppu_recipe._load_yaml(ROOT / policy["recipe"])
    recipe["presets"] = {}
    for name, prefix in (("TP_mixed", "512,"), ("TP_decode_only", "")):
        recipe["presets"][name] = {
            "hardware": "zhenwu_m890",
            "select": {
                "features": {
                    "spec_decoding": False,
                    "tool_calling": False,
                    "reasoning": False,
                }
            },
            "args": [
                "--max-model-len=132224",
                "--max-num-batched-tokens=1024",
                "--max-num-seqs=9",
            ],
            "command": [
                "vllm",
                "bench",
                "forward",
                "--kv-len-jitter=0",
                "--routing=zipf",
                "--exclude-sampler",
                "--case",
                f"small={prefix}1@32769",
                f"--case=medium={prefix}8*1@32769",
                f"--case=low={prefix}1@131073",
                "--case",
                f"high={prefix}8*1@131073",
                "--output-json=forward.json",
            ],
        }
    policy["tiers"]["light_perf"] = {"presets": list(recipe["presets"])}
    for name, doc in [(POLICY, policy), (policy["recipe"], recipe)]:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(doc))
    return ppu_e2e_select


def test_scheduled_and_capture_selection(selector, tmp_path, capsys):
    import ppu_recipe

    scheduled = selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)
    assert [e["key"] for e in scheduled["include"]] == [
        f"{SLUG}-tp-mixed",
        f"{SLUG}-tp-decode-only",
    ]
    assert all("capture_cases" not in e for e in scheduled["include"])
    assert len(selector.build_recipe_matrix("", repo_root=tmp_path)["include"]) == 1
    selector.main(
        [
            "--recipes",
            SLUG,
            "light_perf",
            "--repo-root",
            str(tmp_path),
            "--capture-baseline",
        ]
    )
    jobs = json.loads(capsys.readouterr().out.split("=", 1)[1])["include"]
    assert [job["capture_cases"] for job in jobs] == ["small,medium"] * 2 + [
        "low",
        "low",
        "high",
        "high",
    ]
    assert len({job["key"] for job in jobs}) == len(jobs)
    resolved = {
        e["preset"]: r
        for e, r in selector._recipe_entries(SLUG, "light_perf", repo_root=tmp_path)
    }
    for job in jobs:
        original = resolved[job["preset"]]
        names = job["capture_cases"].split(",")
        subset = selector.select_capture_cases(original, names)
        assert list(ppu_recipe.light_perf_cases(subset)) == names
        assert (
            subset["config_digest"] == job["config_digest"] != original["config_digest"]
        )
        assert "--output-json=forward.json" in subset["argv"]
        assert len(ppu_recipe.light_perf_cases(original)) == 4


def test_capture_rejects_invalid_filters(selector, tmp_path):
    _, resolved = next(selector._recipe_entries(SLUG, "light_perf", repo_root=tmp_path))
    for names in [[], ["extra"], ["small", "small"], ["medium", "small"]]:
        with pytest.raises(ValueError, match="ordered subset"):
            selector.select_capture_cases(resolved, names)
    for slug, tier in [
        (SLUG, "fast_sanity"),
        ("all", "light_perf"),
        ("", "light_perf"),
    ]:
        with pytest.raises(ValueError, match="one light_perf policy"):
            selector.build_recipe_matrix(
                slug, tier, capture_baseline=True, repo_root=tmp_path
            )


def test_capture_dispatch_inputs():
    wf = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    assert (
        wf[True]["workflow_dispatch"]["inputs"]["capture_baseline"]["default"] is False
    )
    step = next(
        s for s in wf["jobs"]["select"]["steps"] if s.get("id") == "validate_inputs"
    )
    env = dict.fromkeys(step["env"], "")
    env.update(
        PATH=os.environ["PATH"],
        GITHUB_EVENT_NAME="workflow_dispatch",
        MODELS=f"light_perf:{SLUG}",
        SKIP_WHEEL_BUILD="false",
        CAPTURE_BASELINE="true",
    )
    for override in [
        {},
        {"MODELS": "recipe:all"},
        {"MODELS": "light_perf:all"},
        {"MODELS": "light_perf:a,b"},
        {"TARGET_REF": "main"},
        {"GITHUB_EVENT_NAME": "schedule"},
        {"SKIP_WHEEL_BUILD": "true", "IMAGE_TAG": "test"},
    ]:
        proc = subprocess.run(["bash", "-eu", "-c", step["run"]], env=env | override)
        assert (proc.returncode == 0) == (not override)


def test_capture_requires_same_run_wheels(selector, tmp_path):
    wf = yaml.safe_load(
        (ROOT / ".github/workflows/_ppu-recipe-model-sanity.yaml").read_text()
    )
    steps = wf["jobs"]["prepare"]["steps"]
    step = next(s for s in steps if s.get("id") == "select")
    output = tmp_path / "output"
    env = dict.fromkeys(step["env"], "")
    env.update(
        PATH=os.environ["PATH"],
        GITHUB_OUTPUT=str(output),
        GITHUB_EVENT_NAME="workflow_dispatch",
        SOURCE_SHA="a" * 40,
        WHEEL_SHA="a" * 40,
        GITHUB_SHA="a" * 40,
        GITHUB_RUN_ID="11",
        BUILD_RUN_ID="11",
        TIER="light_perf",
        MODELS=SLUG,
        PR_MODE="false",
        CAPTURE_BASELINE="true",
    )
    script = tmp_path / "scripts/ci"
    script.mkdir(parents=True)
    for name in ("ppu_e2e_select.py", "ppu_recipe.py"):
        (script / name).write_bytes((ROOT / "scripts/ci" / name).read_bytes())
    for override in [
        {"GITHUB_EVENT_NAME": "schedule"},
        {"SOURCE_SHA": "b" * 40},
        {"WHEEL_SHA": "b" * 40},
        {"BUILD_RUN_ID": "12"},
        {"TIER": "model_sanity"},
        {},
    ]:
        proc = subprocess.run(
            ["bash", "-eu", "-c", step["run"]], env=env | override, cwd=tmp_path
        )
        assert (proc.returncode == 0) == (not override)
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    jobs = json.loads(values["recipe_matrix"])["include"]
    assert len(jobs) == 6
    assert all(job["capture_cases"] for job in jobs)
