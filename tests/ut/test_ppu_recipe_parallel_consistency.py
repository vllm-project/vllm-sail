# SPDX-License-Identifier: Apache-2.0
"""Compare CI policies after resolution. Run with -s to see deltas."""

import json
import os
from collections import Counter
from itertools import combinations
from pathlib import Path
from pprint import pformat

import pytest
import yaml

from scripts.ci import ppu_recipe as recipe
from scripts.ci.ppu_e2e_select import build_recipe_matrix
from tests.e2e.models import _accuracy_gate as gate

TP = "--tensor-parallel-size"
DP = "--data-parallel-size"
PP = "--pipeline-parallel-size"
EP = "--enable-expert-parallel"
PCP = "--prefill-context-parallel-size"
DCP = "--decode-context-parallel-size"
LOCAL_DP = "--data-parallel-size-local"

# Fast still exercises both DeepSeek-V4-Flash layouts on demand.
FAST_PAIRS = {
    ("deepseek-v4-flash", "deepseek-v4-flash-dp-ep"),
    ("qwen3.8-flash-next", "qwen3.8-flash-next-dp8-ep"),
}

# RFC #822. A recipe variant distinguishes weight formats that normalize to
# the same precision. Pin the model, variant and precision independently.
DS_PRO = ("deepseek-ai/DeepSeek-V4-Pro", "default", "mxfp4")
DS_FLASH = ("deepseek-ai/DeepSeek-V4.1-Flash", "default", "mxfp4")
GLM = ("zai-org/GLM-5.3", "default", "mxfp4")
GLM_FLASH = ("zai-org/GLM-5.3-Flash", "default", "mxfp4")
HY4 = ("Tencent-Hunyuan/Hy4-flash-FP8", "default", "fp8")
KIMI = ("moonshotai/Kimi-K3.1-Pro", "default", "mxfp4")
MINIMAX = ("MiniMaxAI/MiniMax-M3", "mxfp4_fp8", "mxfp4")
MINIMAX_FLASH = ("MiniMaxAI/MiniMax-M3.1-Flash", "default", "fp8")
QWEN_LARGE = ("Qwen/Qwen3.8-2.4T-A95B", "default", "mxfp4")
Q_NEXT = ("Qwen/Qwen3.8-Flash-Next", "default", "mxfp4")
STEP = ("stepfun-ai/Step-5-Preview", "default", "fp8")
STEP_MX = (STEP[0], "mxfp4", "mxfp4")
DS_INT8 = (DS_FLASH[0], "w8a8_int8", "w8a8_int8")
KIMI_W4 = (KIMI[0], "w4a16", "w4a16")
MM_INT8 = (MINIMAX_FLASH[0], "w8a8_int8", "w8a8_int8")
QWEN4 = ("Qwen/Qwen4-35B-A3B", "bf16_810e", "bf16")

# Policy -> model, preset, (TP, PP, DP, EP enabled), speculation.
M890 = {
    "deepseek-v4-pro": (DS_PRO, None, (8, 1, 1, False), None),
    "deepseek-v4-pro-decode": (DS_PRO, "decode", (8, 1, 1, False), "mtp2"),
    "deepseek-v4-pro-decode-ep": (DS_PRO, "decode_ep", (1, 1, 32, True), "dspark5"),
    "deepseek-v4.1-flash": (DS_FLASH, None, (8, 1, 1, False), None),
    "deepseek-v4.1-flash-decode": (DS_FLASH, "decode", (1, 1, 8, True), "dspark5"),
    "glm-5.3-decode": (GLM, "decode", (8, 1, 1, False), "mtp2"),
    "glm-5.3-decode-ep": (GLM, "decode_ep", (1, 1, 32, True), "mtp2"),
    "glm-5.3-flash": (GLM_FLASH, None, (2, 1, 1, False), None),
    "glm-5.3-flash-decode": (GLM_FLASH, "decode", (2, 1, 1, False), "mtp2"),
    "glm-5.3-flash-dp-ep": (GLM_FLASH, "dp_ep_low_latency", (1, 1, 8, True), "mtp2"),
    "hy4-flash-fp8": (HY4, None, (8, 1, 1, False), "dfly5"),
    "kimi-k3.1-pro-prefill": (KIMI, "prefill", (8, 2, 1, True), None),
    "kimi-k3.1-pro-decode-ep": (
        KIMI,
        "decode_ep",
        (8, 1, 4, True),
        "dspark5+replayssm",
    ),
    "minimax-m3-mxfp4": (MINIMAX, None, (8, 1, 1, False), None),
    "minimax-m3-mxfp4-dp-ep": (MINIMAX, "dp_ep_low_latency", (1, 1, 8, True), None),
    "minimax-m3.1-flash": (MINIMAX_FLASH, None, (8, 1, 1, True), None),
    "minimax-m3.1-flash-decode": (MINIMAX_FLASH, "decode", (1, 1, 8, True), "dspark7"),
    "qwen3.8-2.4t-a95b-decode-ep": (QWEN_LARGE, "decode_ep", (2, 1, 16, True), "mtp3"),
    "qwen3.8-flash-next": (Q_NEXT, None, (4, 1, 1, False), "mtp3"),
    "qwen3.8-flash-next-dp8-ep": (Q_NEXT, "dp_ep_low_latency", (1, 1, 8, True), "mtp3"),
    "step-5-preview": (STEP, None, (8, 1, 1, False), None),
    "step-5-preview-mxfp4-prefill": (STEP_MX, "prefill", (4, 2, 1, True), None),
    "step-5-preview-mxfp4-decode": (STEP_MX, "decode", (4, 1, 2, True), "mtp3"),
}
E810 = {
    "deepseek-v4.1-flash-810e": (DS_INT8, "decode_nographs", (8, 1, 1, False), None),
    "deepseek-v4.1-flash-decode-810e": (DS_INT8, "decode", (1, 1, 8, True), "dspark5"),
    "kimi-k3.1-pro-prefill-810e": (KIMI_W4, "prefill", (8, 4, 1, False), None),
    "kimi-k3.1-pro-decode-ep-810e": (KIMI_W4, "decode_ep", (32, 1, 1, True), None),
    "minimax-m3.1-flash-810e": (MM_INT8, "prefill", (8, 1, 1, False), None),
    "minimax-m3.1-flash-decode-810e": (MM_INT8, "decode", (1, 1, 8, True), "dspark7"),
    "qwen4-35b-a3b-810e": (QWEN4, None, (2, 1, 1, False), None),
}
NIGHTLY = M890 | E810
CHIP_BY_HARDWARE = {"zhenwu_m890": "890p", "zhenwu_810e": "810e"}


def _serving(resolved, scheduled):
    # Include the endpoint flags from argv. Reuse the resolver's normalization
    # of --x=y, numeric units, auto/-1, and JSON (including nested objects).
    argv = resolved["argv"]
    assert argv[:3] == ["vllm", "serve", resolved["resolved_model"]]
    items, env = recipe._canonical_serving_signature({**resolved, "flags": argv[3:]})
    flags = {key: True if value is None else value for key, value in items}
    for key in recipe.JSON_FLAGS & flags.keys():
        flags[key] = json.loads(flags[key])
    for positive, *negative in recipe.INVERSE_BOOLEAN_GROUPS:
        for alias in negative:
            if alias in flags:
                del flags[alias]
                flags[positive] = False
        flags.setdefault(positive, False)
    for axis in (TP, DP, PP, PCP, DCP):
        flags[axis] = int(flags.get(axis, 1))
    flags["--api-server-count"] = resolved["api_server_count"]

    topology = resolved["topology"]
    nodes = topology["nodes"]
    assert int(flags.get("--nnodes", 1)) == nodes
    # A DP replica can span multiple nodes when TP or PP crosses a node boundary.
    local_dp = max(flags[DP] // nodes, 1)
    flags[LOCAL_DP] = int(flags.get(LOCAL_DP, local_dp))
    assert flags[DP] == resolved["dp_size"]
    assert flags[LOCAL_DP] == resolved["dp_size_local"] == local_dp
    # DCP reuses ranks, including the full TP x PCP block with PCP enabled.
    assert flags[DCP] > 0
    if flags[PCP] == 1:
        assert flags[TP] % flags[DCP] == 0, "DCP must divide TP"
    else:
        assert flags[DCP] in {1, flags[PCP], flags[TP] * flags[PCP]}
    world = flags[TP] * flags[DP] * flags[PP] * flags[PCP]
    assert scheduled == resolved["ppu_count"] == world, "ppu_count vs parallel sizes"
    capacity = topology["devices_per_node"]
    if nodes == 1:
        assert topology["kind"] == "single_node"
        assert world <= capacity, "parallel sizes exceed devices_per_node"
    else:
        assert resolved["tier"] in {"fast_sanity", "model_sanity"}
        assert topology["kind"] in {"multi_node", "multi_node_ep"}
        assert world == nodes * capacity, "multi-node jobs must use the full allocation"
    # A different public endpoint name or unused node capacity does not
    # exercise a different engine. Keep the actual server and runtime env.
    del flags["--served-model-name"]
    return {
        **flags,
        **dict(env),
        "runtime_env": resolved["runtime_env"],
        "layer_override": resolved["layer_override"],
        "ppu_count": scheduled,
    }


def _gsm8k(policy, root):
    """Match the inputs passed to EvalScope in run_model_sanity."""
    stages = policy["tiers"]["model_sanity"]["stages"]
    stage = next(s for s in stages if s["kind"] == "evalscope")
    dataset, version = stage["dataset"].split("@", 1)
    path = root / "tests/ppu/policy/datasets" / f"{dataset}.yaml"
    spec = yaml.safe_load(path.read_text())
    assert spec["id"] == dataset == gate.BENCHMARK_GSM8K
    assert str(spec["version"]) == version
    assert spec["scoring"] == "evalscope-default"
    assert type(stage["seed"]) is int
    assert type(stage["eval_batch_size"]) is int and stage["eval_batch_size"] > 0
    return {
        "dataset": stage["dataset"],
        "dataset_asset": spec["dataset_asset"],
        "subset_list": spec["subset_list"],
        "few_shot_num": spec["few_shot_num"],
        "few_shot_random": spec["few_shot_random"],
        "filters": spec["filters"],
        "num_expected": spec["num_expected"],
        "limit": spec["num_expected"] if stage.get("limit") is None else stage["limit"],
        "seed": stage["seed"],
        "eval_batch_size": stage["eval_batch_size"],
        "generation": stage["generation"],
        "accuracy_gate": {
            key: policy["accuracy_gate"][key] for key in ("method", "golden_band_abs")
        },
    }


def _measurement(resolved):
    return {
        "chip": CHIP_BY_HARDWARE[resolved["hardware"]],
        "golden_model_key": resolved["golden_model_key"],
        "hf_model_id": resolved["hf_model_id"],
    }


def _check_golden(resolved, evaluation, reference):
    """Check the measurement's identity and the actual run's GSM8K workload."""
    # Older goldens contain local dataset paths or omit filters entirely.
    # Check the public workload here even when every policy changes together.
    assert evaluation["dataset"] == "gsm8k@2026-11", "dataset"
    assert evaluation["dataset_asset"] == "evalscope-gsm8k-offline", "dataset_asset"
    assert evaluation["filters"] == {"remove_until": "</think>"}, "filters"
    assert evaluation["limit"] == evaluation["num_expected"] == gate.GSM8K_FULL_SIZE
    assert evaluation["seed"] == 42
    chip = reference["chip"]
    key = reference["golden_model_key"]
    path = (
        recipe.REPO_ROOT / "tests/e2e/models/_golden" / gate.golden_filename(key, chip)
    )
    assert path.is_file(), f"Missing GSM8K golden: {path.name}"
    golden = gate.read_golden(path)
    assert golden["model"] == key
    assert gate.check_model_sanity_reference(golden, reference) == (True, None)
    if chip == "810e":
        recipe.redact_and_verify_public_payload(golden, allow_loopback=False)
        # A shared golden describes the measured layout only.
        serving = golden["serving"]
        if (
            reference == _measurement(resolved)
            and serving["preset"] == resolved["preset"]
        ):
            assert serving["ppu_count"] == resolved["ppu_count"]
            assert serving["config_digest"] == resolved["config_digest"]
    dataset_id = golden["dataset"].get("dataset_id", "")
    if "@" in dataset_id:
        assert dataset_id == evaluation["dataset"]
    assert gate.check_golden_identity(
        golden, chip=chip, checkpoint_tail=reference["hf_model_id"]
    ) == (True, None)
    ok, reason = gate.check_generation_config(golden, evaluation["generation"])
    assert ok, reason
    for field in ("subset_list", "few_shot_num", "few_shot_random", "num_expected"):
        assert evaluation[field] == golden["dataset"][field], field
    accuracy = evaluation["accuracy_gate"]
    assert accuracy["method"] == "golden_band"
    tolerance = {**gate.DEFAULT_TOLERANCE, **golden.get("tolerance", {})}
    assert accuracy["golden_band_abs"] == tolerance["abs"]
    assert tolerance["mode"] == "band"


def _case(policy_path: Path, tier: str, scheduled: int, root=recipe.REPO_ROOT):
    policy = yaml.safe_load(policy_path.read_text())
    resolved = recipe.resolve_recipe(
        root / policy["recipe"],
        policy_path=policy_path,
        base_dir=root,
        tier=tier,
        base_env={},
    )
    evaluation = None
    if tier == "model_sanity":
        assert not resolved["dummy_weights"]
        # Sharing a score must never redirect the actual serving checkpoint.
        doc = recipe._load_yaml(root / policy["recipe"])
        variant = doc["variants"][resolved["variant"]]
        identity = recipe._effective_variant_identity(doc["ppu"], doc["model"], variant)
        assert (
            resolved["resolved_model"]
            == resolved["hf_model_id"]
            == identity["hf_model_id"]
        )
        assert resolved["golden_model_key"] == identity["golden_model_key"]
        evaluation = _gsm8k(policy, root)
    return resolved, _serving(resolved, scheduled), evaluation


def _same_group(a, b):
    if a["hardware"] != b["hardware"]:
        return False
    # Group actual launches by checkpoint, independent of whether multiple
    # checkpoints use the same model-level accuracy reference.
    return (
        a["hf_model_id"] == b["hf_model_id"]
        or a["golden_model_key"] == b["golden_model_key"]
    )


def _compare(pair, left, right):
    a, before, evaluation = left
    b, after, other_evaluation = right
    for key in ("hf_model_id", "resolved_model", "golden_model_key"):
        assert a[key] == b[key], f"{pair} mismatched {key}"
    assert before.get("--revision") == after.get("--revision"), f"{pair} revision"
    assert evaluation == other_evaluation, f"{pair} GSM8K drift"
    # Any distinct launch is valid. Report serving differences for review.
    delta = {
        key: (before.get(key), after.get(key))
        for key in before.keys() | after.keys()
        if before.get(key) != after.get(key)
    }
    report = f"{a['tier']} {pair[0]} -> {pair[1]}\n{pformat(delta)}"
    assert delta, f"duplicate launch: {report}"
    print(report)


def _check_selection(rows, tier, root=recipe.DEFAULT_POLICY_ROOT):
    expected = {
        path.stem
        for path in (root / "models").glob("*.yaml")
        if tier in recipe._load_yaml(path).get("tiers", {})
    }
    assert Counter(row["key"] for row in rows) == Counter(expected), tier
    for row in rows:
        assert row["policy_path"] == f"tests/ppu/policy/models/{row['key']}.yaml"


@pytest.mark.parametrize("tier", ["fast_sanity", "model_sanity"])
def test_selected_parallel_policies(tier, monkeypatch):
    # Match a clean selector invocation even on hosts configured for serving.
    for key in list(os.environ):
        if key.startswith(("VLLM_", "PPU_", "CUDA_VISIBLE_DEVICES")):
            monkeypatch.delenv(key)
    rows = build_recipe_matrix("all", tier, hardware=None)["include"]
    _check_selection(rows, tier)
    cases = {}
    for row in rows:
        case = _case(recipe.REPO_ROOT / row["policy_path"], tier, row["ppu_count"])
        resolved = case[0]
        if resolved["topology"]["nodes"] > 1:
            for key in ("nodes", "devices_per_node"):
                assert row[key] == resolved["topology"][key]
        for key in (
            "hardware",
            "variant",
            "preset",
            "golden_model_key",
            "config_digest",
        ):
            assert row.get(key) == resolved[key], (row["key"], key)
        assert row["model_id"] == resolved["hf_model_id"]
        cases[row["key"]] = case

    seen = set()
    for pair in combinations(sorted(cases), 2):
        left, right = (cases[key] for key in pair)
        if not _same_group(left[0], right[0]):
            continue
        seen.add(pair)
        _compare(pair, left, right)
    if tier == "fast_sanity":
        assert FAST_PAIRS <= seen, f"{tier} pair missing or split"
    else:
        _check_nightly_matrix(cases, seen)


def _check_model_references(cases):
    # The designated source must itself be an enrolled layout of this model.
    # MiniMax-M3 uses MXFP4 and Qwen4 has only the 810E BF16 layout.
    sources = {}
    for resolved, _, _ in cases.values():
        model = resolved["model_id"]
        variant = {MINIMAX[0]: MINIMAX[1], QWEN4[0]: QWEN4[1]}.get(model, "default")
        chip = "810e" if model == QWEN4[0] else "890p"
        if (
            resolved["variant"] == variant
            and CHIP_BY_HARDWARE[resolved["hardware"]] == chip
        ):
            sources[model] = _measurement(resolved)
    files = {
        gate.golden_filename(r["golden_model_key"], r["chip"]) for r in sources.values()
    }
    assert len(files) == len(sources) == 12
    contracts = {}
    for slug, (resolved, _, evaluation) in cases.items():
        model = resolved["model_id"]
        assert resolved["golden_reference"] == sources[model], slug
        # Batch size is a board-specific capacity setting. _compare checks
        # it separately across parallel launches of each checkpoint.
        contract = {k: v for k, v in evaluation.items() if k != "eval_batch_size"}
        assert contracts.setdefault(model, contract) == contract, f"{slug} GSM8K drift"


def _check_nightly_matrix(cases, seen):
    assert set(cases) == set(NIGHTLY)
    # Parallel launches of a given variant on one board must still share
    # their checkpoint and evaluation, including the two MTP on/off pairs.
    assert seen == {
        (a, b)
        for board in (M890, E810)
        for a, b in combinations(sorted(board), 2)
        if board[a][0] == board[b][0]
    }
    layouts = Counter()
    for key, (resolved, flags, _) in cases.items():
        model = (resolved["model_id"], resolved["variant"], resolved["precision"])
        axes = (flags[TP], flags[PP], flags[DP], flags[EP])
        # Step-5 expresses MTP as separate --spec-method and --spec-tokens.
        spec = flags.get("--speculative-config", {})
        method = spec.get("method", flags.get("--spec-method"))
        tokens = spec.get("num_speculative_tokens", flags.get("--spec-tokens"))
        speculation = f"{method}{tokens}" if method or tokens else None
        if flags.get("--use-replayssm"):
            speculation = f"{speculation}+replayssm"
        hardware = resolved["hardware"]
        assert hardware == ("zhenwu_m890" if key in M890 else "zhenwu_810e"), key
        assert (model, resolved["preset"], axes, speculation) == NIGHTLY[key], key
        cards = flags[TP] * flags[PP] * flags[DP]
        capacity = 8 if hardware == "zhenwu_m890" else 16
        assert resolved["ppu_count"] == cards, key
        assert resolved["topology"]["devices_per_node"] == min(cards, capacity), key
        layouts[hardware, model, axes] += 1
    assert Counter(board for board, _, _ in layouts) == {
        "zhenwu_m890": 21,
        "zhenwu_810e": 7,
    }
    assert {layout for layout, count in layouts.items() if count > 1} == {
        ("zhenwu_m890", DS_PRO, (8, 1, 1, False)),
        ("zhenwu_m890", GLM_FLASH, (2, 1, 1, False)),
    }
    assert (len(M890), len(E810)) == (23, 7)
    _check_model_references(cases)


@pytest.mark.parametrize("slug", NIGHTLY)
def test_nightly_golden(slug):
    _, _, (tp, pp, dp, _), _ = NIGHTLY[slug]
    path = recipe.DEFAULT_POLICY_ROOT / f"models/{slug}.yaml"
    resolved, _, evaluation = _case(path, "model_sanity", tp * pp * dp)
    _check_golden(resolved, evaluation, resolved["golden_reference"])


def test_historical_minimax_int8_measurement_keeps_its_serving_identity():
    path = recipe.DEFAULT_POLICY_ROOT / "models/minimax-m3.1-flash-810e.yaml"
    resolved, _, evaluation = _case(path, "model_sanity", 8)
    assert resolved["golden_reference"] != _measurement(resolved)
    _check_golden(resolved, evaluation, _measurement(resolved))


def test_retired_nightly_cases_stay_available_on_demand():
    retired = {
        "deepseek-v4-flash",
        "deepseek-v4-flash-dp-ep",
        "glm-5.3",
        "kimi-k2.6",
        "minimax-m3",
        "minimax-m3-dp-ep",
        "deepseek-v4-flash-810e",
        "kimi-k2.6-810e",
        "minimax-m3-810e",
        "qwen3.5-397b-a17b-810e",
        "qwen3.8-27b-810e",
        "qwen3.8-flash-next-810e",
        "step-5-preview-810e",
    }
    full = build_recipe_matrix(
        ",".join(sorted(retired)), hardware=None, pr_default=True
    )
    defaults = build_recipe_matrix("", hardware=None, pr_default=True)
    assert [r["key"] for r in full["include"]] == sorted(retired)
    assert retired.isdisjoint(r["key"] for r in defaults["include"])


def _example(tmp_path, *, args=(), scheduled=4, checkpoint="Example/Model"):
    """Resolve two independent launches, sharing a real GSM8K policy by default."""
    policy_root = recipe.DEFAULT_POLICY_ROOT
    base = policy_root / "models/deepseek-v4-pro.yaml"
    policy = yaml.safe_load(base.read_text())
    datasets = tmp_path / "tests/ppu/policy/datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    dataset = (policy_root / "datasets/gsm8k.yaml").read_text()
    (datasets / "gsm8k.yaml").write_text(dataset)
    doc = {
        "schema_version": recipe.SERVING_SCHEMA,
        "ppu": {
            "framework": "vllm",
            "visibility": "public",
            "assets": {"model": "example", "tokenizer": "example"},
            "hf_model_id": checkpoint,
            "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 8},
        },
        "model": {"model_id": policy["model_id"], "base_args": [TP, "4"]},
        "variants": {"default": {"precision": "bf16"}},
        "presets": {"decode": {"args": list(args)}},
    }
    policy["recipe"] = "recipe.yaml"
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(doc))
    cases = []
    for preset in (None, "decode"):
        if preset:
            for stage in policy["tiers"]["model_sanity"]["stages"]:
                stage["preset"] = preset
        path = tmp_path / f"{preset or 'base'}.yaml"
        path.write_text(yaml.safe_dump(policy))
        cases.append(_case(path, "model_sanity", scheduled if preset else 4, tmp_path))
    return cases


@pytest.mark.parametrize(
    "args,scheduled",
    [
        ([TP, "8"], 8),
        ([TP, "1", DP, "2", EP, PP, "2"], 4),
        ([TP, "2", PCP, "2", DCP, "4"], 4),
        (["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}'], 4),
        (["--kv-cache-dtype", "fp8"], 4),
        (["--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}'], 4),
    ],
    ids=["device-count", "dp-ep-pp", "pcp", "mtp", "kv-cache", "graph"],
)
def test_deployment_can_vary(tmp_path, args, scheduled):
    cases = _example(tmp_path, args=args, scheduled=scheduled)
    _compare(("base", "decode"), *cases)


def test_duplicate_despite_preset_and_equivalent_spelling(tmp_path):
    cases = _example(
        tmp_path,
        args=[
            "--disable-expert-parallel",
            "--no-enforce-eager",
            DP,
            "1",
            f"{TP}=4",
            LOCAL_DP,
            "1",
            DCP,
            "1",
            PCP,
            "1",
            "--api-server-count=1",
        ],
    )
    with pytest.raises(AssertionError, match="duplicate launch"):
        _compare(("base", "decode"), *cases)


def test_parallelism_must_fit_schedule_and_topology(tmp_path):
    with pytest.raises(AssertionError, match="ppu_count"):
        _example(tmp_path, scheduled=2)
    with pytest.raises(recipe.ValidationError, match="topology capacity"):
        _example(tmp_path, args=[TP, "4", PP, "4"], scheduled=16)
    with pytest.raises(AssertionError, match="DCP must divide TP"):
        _example(tmp_path, args=[DCP, "3"])


@pytest.mark.parametrize("copies", [0, 2])
def test_selector_cannot_drop_or_repeat_a_policy(tmp_path, copies):
    models = tmp_path / "models"
    models.mkdir()
    (models / "new.yaml").write_text("tiers: {model_sanity: {}}")
    row = {"key": "new", "policy_path": "tests/ppu/policy/models/new.yaml"}
    with pytest.raises(AssertionError, match="model_sanity"):
        _check_selection([row] * copies, "model_sanity", tmp_path)


def test_real_preset_alias_is_a_duplicate_launch():
    path = recipe.DEFAULT_RECIPES_ROOT / "deepseek-ai/DeepSeek-V4-Flash.yaml"
    cases = []
    for preset in ("decode", "dp_ep_low_latency"):
        resolved = recipe.resolve_recipe(path, preset=preset, base_env={})
        cases.append((resolved, _serving(resolved, resolved["ppu_count"]), None))
    with pytest.raises(AssertionError, match="duplicate launch"):
        _compare(("decode", "dp_ep_low_latency"), *cases)


def test_checkpoint_drift_does_not_split_group(tmp_path):
    left, _ = _example(tmp_path)
    _, right = _example(
        tmp_path, args=[TP, "8"], scheduled=8, checkpoint="Example/Other"
    )
    assert _same_group(left[0], right[0])
    with pytest.raises(AssertionError, match="hf_model_id"):
        _compare(("base", "decode"), left, right)


def test_probe_bench_and_server_seed_are_independent(tmp_path):
    left, _ = _example(tmp_path, args=["--seed", "7"])
    path = tmp_path / "decode.yaml"
    policy = yaml.safe_load(path.read_text())
    for stage in policy["tiers"]["model_sanity"]["stages"]:
        if stage["kind"] == "sanity":
            stage["probe"]["seed"] = 7
        elif stage["kind"] == "bench":
            stage["input"]["output_length"] += 1
    path.write_text(yaml.safe_dump(policy))
    _compare(("base", "decode"), left, _case(path, "model_sanity", 4, tmp_path))


@pytest.mark.parametrize(
    "field,value",
    [
        ("few_shot_num", 5),
        ("dataset", "gsm8k@next"),
        ("filters", {}),
        ("dataset_asset", "other"),
    ],
)
def test_shared_dataset_drift(field, value):
    path = recipe.DEFAULT_POLICY_ROOT / "models/deepseek-v4-pro.yaml"
    policy = yaml.safe_load(path.read_text())
    resolved = recipe.resolve_recipe(
        recipe.REPO_ROOT / policy["recipe"],
        policy_path=path,
        tier="model_sanity",
        base_env={},
    )
    evaluation = _gsm8k(policy, recipe.REPO_ROOT)
    evaluation[field] = value
    with pytest.raises(AssertionError, match=field):
        _check_golden(resolved, evaluation, resolved["golden_reference"])


def test_revision_is_part_of_main_weights(tmp_path):
    cases = _example(tmp_path, args=["--revision", "other"])
    with pytest.raises(AssertionError, match="revision"):
        _compare(("base", "decode"), *cases)


def test_full_limit_and_reporting_metadata_are_equivalent(tmp_path):
    left, _ = _example(tmp_path, args=[TP, "8"], scheduled=8)
    path = tmp_path / "decode.yaml"
    policy = yaml.safe_load(path.read_text())
    stages = policy["tiers"]["model_sanity"]["stages"]
    next(s for s in stages if s["kind"] == "evalscope")["limit"] = gate.GSM8K_FULL_SIZE
    policy["accuracy_gate"].pop("save_per_question")
    path.write_text(yaml.safe_dump(policy))
    _compare(("base", "decode"), left, _case(path, "model_sanity", 8, tmp_path))


@pytest.mark.parametrize(
    "section,change",
    [
        ("dataset", {"version": "next"}),
        ("dataset", {"few_shot_num": 2}),
        ("dataset", {"few_shot_random": True}),
        ("dataset", {"filters": {}}),
        ("evalscope", {"seed": 43}),
        ("evalscope", {"eval_batch_size": 64}),
        ("evalscope", {"limit": 100}),
        ("generation", {"top_p": 0.9}),
        ("accuracy_gate", {"golden_band_abs": 0.05}),
    ],
)
def test_gsm8k_drift(tmp_path, section, change):
    left, _ = _example(tmp_path, args=[TP, "8"], scheduled=8)
    path = tmp_path / "decode.yaml"
    policy = yaml.safe_load(path.read_text())
    stages = policy["tiers"]["model_sanity"]["stages"]
    stage = next(s for s in stages if s["kind"] == "evalscope")
    if section == "dataset":
        spec_path = tmp_path / "tests/ppu/policy/datasets/gsm8k.yaml"
        spec = yaml.safe_load(spec_path.read_text())
        spec.update(change)
        spec_path.write_text(yaml.safe_dump(spec))
        stage["dataset"] = f"gsm8k@{spec['version']}"
    elif section == "accuracy_gate":
        policy["accuracy_gate"].update(change)
    elif section == "generation":
        stage["generation"].update(change)
    else:
        stage.update(change)
    path.write_text(yaml.safe_dump(policy))
    right = _case(path, "model_sanity", 8, tmp_path)
    with pytest.raises(AssertionError, match="GSM8K drift"):
        _compare(("base", "decode"), left, right)


def test_shared_checkpoint_alias_and_independent_targets():
    path = recipe.DEFAULT_RECIPES_ROOT / "Qwen/Qwen3.8-27B.yaml"
    base = recipe.resolve_recipe(path, base_env={})
    alias = recipe.resolve_recipe(path, variant="tp1", base_env={})
    other_board = recipe.resolve_recipe(path, hardware="zhenwu_810e", base_env={})
    assert _same_group(base, alias)
    assert _same_group(
        base, dict(alias, model_id="alias", precision="BF16", golden_model_key="other")
    )
    assert not _same_group(base, other_board)
    other_weights = dict(alias, hf_model_id="Example/Other", golden_model_key="other")
    assert not _same_group(base, other_weights)
    assert not _same_group(base, dict(other_weights, variant="default"))
