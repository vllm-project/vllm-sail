# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of Nightly job expansion and dispatch-only baseline capture."""

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SLUG = "deepseek-v4.1-flash"
POLICY = Path(f"tests/ppu/policy/models/{SLUG}.yaml")
SCENARIOS = ("prefill_only", "decode_only", "mixed", "cached", "chunked", "verify")


def _check_workloads(slug, mode, drafts, cases):
    """Baselines record case names but not the shapes behind them."""
    dep = mode == "DEP"
    dp = 8 if dep else 1
    glm = slug == "glm-5.3-flash"
    minimax = slug == "minimax-m3.1-flash"
    if dep:
        budgets = (1024, 2048) if minimax else (1024,)
        assert cases["prefill_only"] == {
            f"prefill_bs{dp * n}_q{budget // n}": (f"{n}*" if n > 1 else "")
            + str(budget // n)
            for budget in budgets
            for n in (1, 2, 4)
        }
    elif slug != SLUG:  # The V4.1 CLI test covers its original TP prefill sweep.
        lengths = [2048, 4096, 16384, 32768, 65536]
        if not glm:
            lengths.append(102400)
        assert cases["prefill_only"] == {f"prefill_bs1_q{q}": str(q) for q in lengths}

    suffix = 512 if dep else 1024
    prompt = 512 if dep else 2048
    cached = cases["cached"]
    for ctx in (32, 128):
        history = ctx * 1024
        prefix = f"bs{dp}_ctx{ctx}k"
        assert cached[f"cached_{prefix}_q256"] == f"256@{history + 256}"
        if minimax:
            assert cached[f"cached_{prefix}_q32"] == f"32@{history + 32}"
        if slug == SLUG:
            assert cached[f"cached_{prefix}"] == f"{suffix}@{history + suffix}"
        else:
            prefix += f"_q{suffix}"
        assert cases["chunked"][f"chunked_{prefix}"] == f"{suffix}@{history + suffix}c"

        batches = (1, 4, 16) if dep else (1, 8, 32)
        for n in batches:
            label = f"bs{dp * n}_ctx{ctx}k"
            batch = f"{n}*" if n > 1 else ""
            decode = f"{batch}1@{history + 1}"
            verify = f"{batch}{drafts + 1}@{history + drafts + 1}:{drafts}"
            # The largest batch exceeds KV capacity for selected 128K workloads.
            large = ctx == 128 and n == batches[-1]
            skip = large and (minimax or (glm and not dep))
            if skip:
                assert f"decode_{label}" not in cases["decode_only"]
                assert f"mixed_{label}" not in cases["mixed"]
            else:
                assert cases["decode_only"][f"decode_{label}"] == decode
                assert cases["mixed"][f"mixed_{label}"] == f"{prompt},{decode}"
            if skip or (large and slug == "qwen4-35b-a3b"):
                assert f"verify_{label}" not in cases["verify"]
            else:
                assert cases["verify"][f"verify_{label}"] == verify

    if glm:
        assert cases["decode_only"][f"decode_bs{dp}_ctx32k_plus3"] == "1@32772"
        assert cases["verify"][f"verify_bs{dp}_ctx32k_plus2"] == "3@32773:2"
    if minimax:
        assert cached[f"cached_bs{dp}_ctx32k_q33"] == "33@32801"
        assert cases["verify"][f"verify_bs{dp}_ctx32k_plus124"] == "8@32900:7"


def _check_model_options(slug, mode, resolved, opts):
    if slug == "qwen4-35b-a3b":
        assert resolved["hf_model_id"] == "Qwen/Qwen4-35B-A3B-FP8"
        assert "--language-model-only" in opts and "--enable-chunked-prefill" in opts
        assert not opts.keys() & {"--kv-cache-dtype", "--block-size"}
    elif slug == "glm-5.3-flash":
        assert (opts["--block-size"], opts["--kv-cache-dtype"]) == ("256", "bfloat16")
    elif slug == "minimax-m3.1-flash":
        assert (opts["--block-size"], opts["--kv-cache-dtype"]) == ("128", "fp8")
    if mode == "TEP":
        assert opts["--moe-backend"] == "deep_gemm_mega_moe"
        assert "--no-enable-eplb" in opts
    elif mode == "DEP":
        assert "--moe-backend" not in opts


@pytest.mark.parametrize(
    "slug,precision,method,drafts,topologies",
    [
        (SLUG, "mxfp4", "dspark", 5, {"TP": 8, "DEP": 8}),
        ("glm-5.3-flash", "mxfp4", "mtp", 2, {"TP": 2, "DEP": 8}),
        ("minimax-m3.1-flash", "fp8", "dspark", 7, {"TEP": 8, "DEP": 8}),
        ("qwen4-35b-a3b", "fp8", "mtp", 3, {"TP": 1}),
    ],
)
def test_checked_in_light_perf_jobs(
    monkeypatch, slug, precision, method, drafts, topologies
):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/ci"))
    import ppu_e2e_select as select
    import ppu_recipe as recipe
    import ppu_recipe_light_perf as runner

    baselines = ROOT / "tests/e2e/perf/baselines/890p"
    entries = {
        entry["preset"]: (entry, resolved)
        for entry, resolved in select._recipe_entries(slug, "light_perf")
    }
    matrix = select.build_recipe_matrix(slug, "light_perf")
    assert matrix == select.build_recipe_matrix(
        slug, "light_perf", capture_baseline=True
    )
    for job, mode in zip(matrix["include"], topologies, strict=True):
        devices = topologies[mode]
        assert job["key"] == f"{slug}-{mode.lower()}"
        assert job["ppu_count"] == devices
        names = [f"{mode}_{scenario}" for scenario in SCENARIOS]
        assert job["presets"].split(",") == names
        plans = {}
        cases = {}
        for name, scenario in zip(names, SCENARIOS, strict=True):
            entry, resolved = entries[name]
            assert resolved["variant"] == "default"
            assert resolved["hardware"] == "zhenwu_m890"
            assert resolved["precision"] == precision
            assert resolved["ppu_count"] == devices
            argv = resolved["argv"]
            opts = {k: v for k, v, _ in recipe._parse_flag_entries(argv[3:])}
            assert opts["--load-format"] == "dummy" and opts["--routing"] == "zipf"
            assert opts["--seed"] == "0"
            assert (opts["--iters"], opts["--samples"]) == ("20", "5")
            assert not opts.keys() & {
                "--tool-call-parser",
                "--reasoning-parser",
                "--hf-overrides",
            }
            _check_model_options(slug, mode, resolved, opts)
            if scenario == "verify":
                spec = json.loads(opts["--speculative-config"])
                assert spec["method"] == method
                assert spec["num_speculative_tokens"] == drafts

            cases[scenario] = {
                key: case.split("=", 1)[1]
                for key, case in recipe.light_perf_cases(resolved).items()
            }
            path = baselines / f"{entry['key']}-light-perf.json"
            baseline = json.loads(path.read_text())
            assert baseline["schema_version"] == 1
            metrics = baseline["metrics"]
            assert metrics.keys() == cases[scenario].keys(), name
            assert all(runner.positive(m["median_us"]) for m in metrics.values())
            plans[name] = SimpleNamespace(
                resolved=resolved, argv=argv, server_env=resolved["server_env"]
            )

        _check_workloads(slug, mode, drafts, cases)
        preset_cases = json.loads(job["preset_cases"])
        assert preset_cases == {
            f"{mode}_{key}": list(group) for key, group in cases.items()
        }
        launches = runner._group_commands(plans)
        assert [group["presets"] for group in launches] == (
            [names[:-1], names[-1:]]
            if mode == "DEP"
            else [names[:1], names[1:-1], names[-1:]]
        )
        for launch in launches:
            assert f"--nproc-per-node={devices}" in launch["argv"]
            assert launch["argv"].count("--case") == sum(
                len(preset_cases[name]) for name in launch["presets"]
            )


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


@pytest.mark.parametrize("group_by_topology", [None, False])
def test_scheduled_and_capture_selection(selector, tmp_path, capsys, group_by_topology):
    import ppu_recipe

    if group_by_topology is not None:
        policy = ppu_recipe._load_yaml(tmp_path / POLICY)
        policy["tiers"]["light_perf"]["group_by_topology"] = group_by_topology
        (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    scheduled = selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)
    assert [e["key"] for e in scheduled["include"]] == [
        f"{SLUG}-tp-mixed",
        f"{SLUG}-tp-decode-only",
    ]
    assert all("capture_cases" not in e for e in scheduled["include"])
    assert all(
        "presets" not in e and "preset_cases" not in e for e in scheduled["include"]
    )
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


def test_grouped_jobs_keep_policy_and_case_order(selector, tmp_path):
    import ppu_recipe

    policy = ppu_recipe._load_yaml(tmp_path / POLICY)
    recipe_path = tmp_path / policy["recipe"]
    recipe = ppu_recipe._load_yaml(recipe_path)
    for scenario in ("mixed", "decode_only"):
        tep = deepcopy(recipe["presets"][f"TP_{scenario}"])
        tep["args"].append("--enable-expert-parallel")
        recipe["presets"][f"TEP_{scenario}"] = tep
        preset = deepcopy(recipe["presets"][f"TP_{scenario}"])
        preset["remove_args"] = ["--tensor-parallel-size"]
        preset["args"] += [
            "--data-parallel-size=8",
            "--enable-expert-parallel",
            "--all2all-backend=deepep_low_latency",
        ]
        recipe["presets"][f"DEP_{scenario}"] = preset
    names = [
        "TP_mixed",
        "DEP_decode_only",
        "TEP_mixed",
        "TP_decode_only",
        "DEP_mixed",
        "TEP_decode_only",
    ]
    policy["tiers"]["light_perf"] = {"presets": names, "group_by_topology": True}
    (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    recipe_path.write_text(yaml.safe_dump(recipe))
    entries = {
        entry["preset"]: entry
        for entry, _ in selector._recipe_entries(SLUG, "light_perf", repo_root=tmp_path)
    }
    assert list(entries) == names
    scheduled = selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)
    assert scheduled == selector.build_recipe_matrix(
        SLUG, "light_perf", capture_baseline=True, repo_root=tmp_path
    )
    jobs = scheduled["include"]
    assert [job["key"] for job in jobs] == [f"{SLUG}-tp", f"{SLUG}-dep", f"{SLUG}-tep"]
    for index, job in enumerate(jobs):
        presets = names[index::3]
        assert "preset" not in job and "capture_cases" not in job
        assert job["presets"] == ",".join(presets)
        assert job["preset_cases"] == json.dumps(
            {name: ["small", "medium", "low", "high"] for name in presets},
            separators=(",", ":"),
        )
        digests = [entries[name]["config_digest"] for name in presets]
        expected = hashlib.sha256(json.dumps(digests).encode()).hexdigest()
        assert job["config_digest"] == expected


def test_grouping_keeps_policies_and_hardware_separate(selector, tmp_path):
    import ppu_recipe

    policy = ppu_recipe._load_yaml(tmp_path / POLICY)
    policy["tiers"]["light_perf"]["group_by_topology"] = True
    (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    recipe = ppu_recipe._load_yaml(tmp_path / policy["recipe"])
    for preset in recipe["presets"].values():
        del preset["hardware"]
    policy["model_id"] = recipe["model"]["model_id"] = "example/model"
    policy["recipe"] = "recipes/models/example/model.yaml"
    path = tmp_path / policy["recipe"]
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(recipe))
    policy["tiers"]["light_perf"]["presets"] = ["TP_mixed"]
    (tmp_path / POLICY.with_name("other.yaml")).write_text(yaml.safe_dump(policy))
    policy.update(variant="w8a8_int8", hardware="zhenwu_810e")
    (tmp_path / POLICY.with_name("other-810e.yaml")).write_text(yaml.safe_dump(policy))

    jobs = selector.build_recipe_matrix(
        "", "light_perf", hardware=None, repo_root=tmp_path
    )["include"]
    assert {
        job["key"]: (job["hardware"], job["variant"], job["presets"]) for job in jobs
    } == {
        f"{SLUG}-tp": ("zhenwu_m890", "default", "TP_mixed,TP_decode_only"),
        "other-tp": ("zhenwu_m890", "default", "TP_mixed"),
        "other-810e-tp": ("zhenwu_810e", "w8a8_int8", "TP_mixed"),
    }
    m890 = selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)["include"]
    assert {job["key"] for job in m890} == {f"{SLUG}-tp", "other-tp"}


def test_grouping_rejects_mixed_device_counts(selector, tmp_path):
    import ppu_recipe

    policy = ppu_recipe._load_yaml(tmp_path / POLICY)
    policy["tiers"]["light_perf"]["group_by_topology"] = True
    (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    path = tmp_path / policy["recipe"]
    recipe = ppu_recipe._load_yaml(path)
    recipe["presets"]["TP_mixed"]["tp"] = 4
    path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ppu_recipe.ValidationError, match="same device count"):
        selector.build_recipe_matrix("", "light_perf", repo_root=tmp_path)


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


@pytest.mark.parametrize("tp", [1, 8])
@pytest.mark.parametrize(
    "capture, grouped, count",
    [(False, False, 2), (True, False, 6), (True, True, 1), (False, True, 1)],
)
def test_nightly_passes_exact_matrix_without_second_selector_install(
    selector, tmp_path, capture, grouped, count, tp
):
    workflows = ROOT / ".github/workflows"
    nightly = yaml.safe_load((workflows / "ppu-accuracy-nightly.yaml").read_text())[
        "jobs"
    ]
    prepare = yaml.safe_load((workflows / "_ppu-recipe-model-sanity.yaml").read_text())[
        "jobs"
    ]["prepare"]
    parent = next(s for s in nightly["select"]["steps"] if s.get("id") == "select")
    worker = next(s for s in prepare["steps"] if s.get("id") == "select")
    install = next(
        s
        for s in prepare["steps"]
        if s.get("name") == "Install Recipe selector dependency"
    )
    assert (
        install["if"]
        == "inputs.selected_matrix == '' && inputs.nightly_matrix == '' && inputs.light_perf_matrix == ''"
    )
    assert parent["env"]["CAPTURE_BASELINE"] == "${{ inputs.capture_baseline }}"
    assert (
        nightly["select"]["outputs"]["light_perf_matrix"]
        == "${{ steps.select.outputs.light_perf_matrix }}"
    )
    assert (
        nightly["recipe-light-perf"]["with"]["light_perf_matrix"]
        == "${{ needs.select.outputs.light_perf_matrix }}"
    )
    assert worker["env"]["LIGHT_PERF_MATRIX"] == "${{ inputs.light_perf_matrix }}"
    policy = yaml.safe_load((tmp_path / POLICY).read_text())
    if tp == 1:
        recipe_path = tmp_path / policy["recipe"]
        recipe = yaml.safe_load(recipe_path.read_text())
        recipe["ppu"]["topology"]["devices_per_node"] = 1
        flags = recipe["model"]["base_args"]
        flags[flags.index("--tensor-parallel-size") + 1] = "1"
        recipe_path.write_text(yaml.safe_dump(recipe))
        del policy["tiers"]["fast_sanity"]
    if grouped:
        policy["tiers"]["light_perf"]["group_by_topology"] = True
    (tmp_path / POLICY).write_text(yaml.safe_dump(policy))
    if tp == 1:
        # The trusted PR selector validates every policy before filtering by tier.
        assert not selector.build_recipe_matrix("", repo_root=tmp_path)["include"]
    ci = tmp_path / "scripts/ci"
    ci.mkdir(parents=True)
    for name in ("ppu_e2e_select.py", "ppu_recipe.py"):
        (ci / name).write_bytes((ROOT / "scripts/ci" / name).read_bytes())
    script = parent["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    out = tmp_path / "parent-output"
    env = {
        **os.environ,
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_OUTPUT": str(out),
        "GITHUB_RUN_ID": "11",
        "GITHUB_SHA": "a" * 40,
        "TARGET_SHA": "a" * 40,
        "RECIPE_PUBLIC_ENABLED": "true",
        "MODELS": f"light_perf:{SLUG}",
        "SKIP_WHEEL_BUILD": "false",
        "CAPTURE_BASELINE": str(capture).lower(),
    }
    subprocess.run(
        [sys.executable, "-B", "-c", script], env=env, cwd=tmp_path, check=True
    )
    values = dict(line.split("=", 1) for line in out.read_text().splitlines())
    matrix = json.loads(values["light_perf_matrix"])
    assert len(matrix["include"]) == count
    assert all(job["ppu_count"] == tp for job in matrix["include"])
    assert values["light_perf_keys"].split(",") == [e["key"] for e in matrix["include"]]
    assert matrix == selector.build_recipe_matrix(
        SLUG, "light_perf", repo_root=tmp_path, capture_baseline=capture
    )

    # No local recipe code or YAML parser is needed by the receiving step.
    work = tmp_path / "empty"
    work.mkdir()
    env.update(
        GITHUB_OUTPUT=str(work / "output"),
        TIER="light_perf",
        MODELS=values["light_perf_models"],
        SOURCE_SHA=values["target_sha"],
        WHEEL_SHA=values["target_sha"],
        BUILD_RUN_ID="11",
        PR_MODE="false",
        SELECTED_MATRIX="",
        LIGHT_PERF_MATRIX=values["light_perf_matrix"],
    )
    job = matrix["include"][0]
    for override in [
        {"MODELS": "unrelated"},
        {"WHEEL_SHA": "b" * 40},
        {"SELECTED_MATRIX": values["light_perf_matrix"]},
        {"NIGHTLY_MATRIX": values["light_perf_matrix"]},
        {"LIGHT_PERF_MATRIX": json.dumps({"include": [job, job]})},
        {
            "LIGHT_PERF_MATRIX": json.dumps(
                {"include": [{**job, "hardware": "zhenwu_810e"}]}
            )
        },
        {"LIGHT_PERF_MATRIX": json.dumps({"include": [{**job, "ppu_count": 9}]})},
        {},
    ]:
        result = subprocess.run(
            ["bash", "-eu", "-c", worker["run"]], env=env | override, cwd=work
        )
        assert (result.returncode == 0) == (not override)
    received = dict(
        line.split("=", 1) for line in (work / "output").read_text().splitlines()
    )
    assert json.loads(received["recipe_matrix"]) == matrix


@pytest.mark.parametrize("hardware", [{}, {"hardware": None}, {"hardware": ""}])
def test_legacy_light_perf_matrix_defaults_only_missing_hardware(tmp_path, hardware):
    workflow = ROOT / ".github/workflows/_ppu-recipe-model-sanity.yaml"
    steps = yaml.safe_load(workflow.read_text())["jobs"]["prepare"]["steps"]
    worker = next(s for s in steps if s.get("id") == "select")
    # Older target refs select a single eight-card job per M890 policy.
    job = {"key": SLUG, "policy_path": str(POLICY), "ppu_count": 8, **hardware}
    matrix = {"include": [job]}
    output = tmp_path / "output"
    env = dict.fromkeys(worker["env"], "")
    env.update(
        PATH=os.environ["PATH"],
        GITHUB_OUTPUT=str(output),
        GITHUB_RUN_ID="11",
        BUILD_RUN_ID="11",
        SOURCE_SHA="a" * 40,
        WHEEL_SHA="a" * 40,
        TIER="light_perf",
        MODELS=SLUG,
        HARDWARE="zhenwu_m890",
        LIGHT_PERF_MATRIX=json.dumps(matrix),
    )
    result = subprocess.run(
        ["bash", "-eu", "-c", worker["run"]], env=env, cwd=tmp_path, capture_output=True
    )
    if "hardware" in job:
        assert result.returncode != 0
        assert b"Invalid Light Perf matrix entry" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        assert json.loads(values["recipe_matrix"]) == matrix
