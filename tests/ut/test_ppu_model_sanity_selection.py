# SPDX-License-Identifier: Apache-2.0
"""Select multi-node Nightly cases from a candidate with temporary policies."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from scripts.ci import ppu_recipe as recipe
from scripts.ci.ppu_e2e_select import build_recipe_matrix
from scripts.ci.ppu_pr_nightly import recipe_lanes, resolve_cases

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path("tests/ppu/policy")
HW_M890 = "zhenwu_m890"
HW_810E = "zhenwu_810e"
TEMPLATE = ROOT / POLICY / "models/minimax-m3.1-flash-810e.yaml"


def _write_policy(root, slug, policy):
    path = root / POLICY / "models" / f"{slug}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(policy, sort_keys=False))
    target = root / policy["recipe"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / policy["recipe"], target)


@pytest.fixture
def candidate(tmp_path):
    shutil.copytree(ROOT / POLICY / "datasets", tmp_path / POLICY / "datasets")
    for suffix in ("", "-810e"):
        for preset in ("prefill", "decode-ep"):
            slug = f"kimi-k3.1-pro-{preset}{suffix}"
            path = ROOT / POLICY / "models" / f"{slug}.yaml"
            _write_policy(tmp_path, slug, yaml.safe_load(path.read_text()))
    return tmp_path


def test_nightly_dispatch(candidate):
    matrix = build_recipe_matrix("", "model_sanity", hardware=None, repo_root=candidate)
    rows = matrix["include"]
    assert len(rows) == 4
    assert {
        (r["hardware"], r["preset"]): (
            r["nodes"],
            r["devices_per_node"],
            r["ppu_count"],
        )
        for r in rows
    } == {
        (HW_M890, "prefill"): (2, 8, 16),
        (HW_M890, "decode_ep"): (4, 8, 32),
        (HW_810E, "prefill"): (2, 16, 32),
        (HW_810E, "decode_ep"): (2, 16, 32),
    }
    assert {r["key"]: r["draft_model_id"] for r in rows if "draft_model_id" in r} == {
        "kimi-k3.1-pro-decode-ep": "Inferact/Kimi-K3.1-Pro-DSpark"
    }
    for row in rows:
        policy = candidate / row["policy_path"]
        resolved = recipe.resolve_recipe(
            candidate / row["recipe_path"],
            policy_path=policy,
            base_dir=candidate,
            tier="model_sanity",
        )
        assert row["config_digest"] == resolved["config_digest"]
        tier = yaml.safe_load(policy.read_text())["tiers"]["model_sanity"]
        expected = tier.get("scheduling", recipe.MODEL_SANITY_DEFAULTS)
        assert expected.items() <= row.items()


def test_enrolling_model_sanity_preserves_fast_sanity(candidate):
    cases = "kimi-k3.1-pro-prefill,kimi-k3.1-pro-decode-ep"
    for slug in cases.split(","):
        path = candidate / POLICY / "models" / f"{slug}.yaml"
        policy = yaml.safe_load(path.read_text())
        del policy["tiers"]["model_sanity"]
        _write_policy(candidate, slug, policy)
    previous = build_recipe_matrix(cases, "fast_sanity", repo_root=candidate)
    assert build_recipe_matrix(cases, "fast_sanity") == previous


def test_new_multinode_policy_uses_default_schedule(candidate):
    path = candidate / POLICY / "models/kimi-k3.1-pro-prefill.yaml"
    policy = yaml.safe_load(path.read_text())
    del policy["tiers"]["model_sanity"]["scheduling"]
    _write_policy(candidate, "new-prefill", policy)
    (row,) = build_recipe_matrix("new-prefill", "model_sanity", repo_root=candidate)[
        "include"
    ]
    assert recipe.MODEL_SANITY_DEFAULTS.items() <= row.items()


def test_pr_nightly_all_and_named_lanes(candidate):
    cases, matrix = resolve_cases(candidate, "all", True)
    assert cases == ["kimi-k3.1-pro-decode-ep", "kimi-k3.1-pro-prefill"]
    assert matrix == build_recipe_matrix("", "model_sanity", repo_root=candidate)

    spec = "kimi-k3.1-pro-prefill-810e,kimi-k3.1-pro-decode-ep"
    cases, selected = resolve_cases(candidate, spec, True)
    assert cases == spec.split(",")
    lanes = recipe_lanes(selected)["include"]
    assert [lane["hardware"] for lane in lanes] == [HW_M890, HW_810E]
    for lane in lanes:
        expected = build_recipe_matrix(
            lane["models"],
            "model_sanity",
            hardware=lane["hardware"],
            repo_root=candidate,
        )
        assert json.loads(lane["selected_matrix"]) == expected


def test_explicit_model_sanity_checks_per_node_capacity(candidate):
    with pytest.raises(ValueError, match="devices per node"):
        build_recipe_matrix(
            "kimi-k3.1-pro-decode-ep-810e",
            "model_sanity",
            hardware=HW_810E,
            max_devices=8,
            repo_root=candidate,
        )


def test_single_node_draft_is_independent_of_topology(candidate):
    policy = yaml.safe_load(TEMPLATE.read_text())
    policy["model_id"] = "MiniMaxAI/MiniMax-M3"
    policy["recipe"] = "recipes/models/MiniMaxAI/MiniMax-M3.yaml"
    for stage in policy["tiers"]["model_sanity"]["stages"]:
        stage["preset"] = "decode"
    _write_policy(candidate, "single", policy)
    matrix = build_recipe_matrix(
        "single", "model_sanity", hardware=HW_810E, repo_root=candidate
    )
    (row,) = matrix["include"]
    assert row["draft_model_id"] == "Inferact/MiniMax-M3-EAGLE3"
    assert "nodes" not in row and "devices_per_node" not in row


@pytest.mark.parametrize(
    "change", ["MODEL_ID", "DRAFT_MODEL_ID", "PPU_CI_RECIPE_CONFIG_DIGEST", None]
)
def test_resolved_worker_matches_the_scheduled_target(candidate, monkeypatch, change):
    from scripts.ci import ppu_recipe_runner as runner

    (row,) = build_recipe_matrix(
        "kimi-k3.1-pro-decode-ep", "model_sanity", repo_root=candidate
    )["include"]
    for key, value in {
        "PPU_CI_RECIPE_NODES": str(row["nodes"]),
        "PPU_CI_RECIPE_CONFIG_DIGEST": row["config_digest"],
        "MODEL_ID": row["model_id"],
        "DRAFT_MODEL_ID": row["draft_model_id"],
    }.items():
        monkeypatch.setenv(key, "" if change == key else value)

    def connect(*_args):
        raise ValueError("reached rendezvous")

    monkeypatch.setattr(runner.ModelSanityCluster, "connect", connect)
    expected = "scheduled configuration" if change else "reached rendezvous"
    with pytest.raises(runner.ValidationError, match=expected):
        runner.run_model_sanity(
            recipe_path=ROOT / row["recipe_path"],
            policy_path=candidate / row["policy_path"],
            results_dir=candidate / "results",
            parser_mode="skip",
        )
