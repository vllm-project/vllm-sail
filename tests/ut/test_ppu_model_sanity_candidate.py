# SPDX-License-Identifier: Apache-2.0
"""Check the public Golden export against the selected Nightly allocation."""

import json
import os
import subprocess
import sys

import pytest

from scripts.ci import ppu_recipe as recipe
from scripts.ci import ppu_recipe_candidate as candidate
from tests.e2e.models._accuracy_gate import build_accuracy_golden


def _kimi(variant="default", preset="decode_ep"):
    resolved = recipe.resolve_recipe(
        recipe.DEFAULT_RECIPES_ROOT / "moonshotai/Kimi-K3.1-Pro.yaml",
        tier="model_sanity",
        variant=variant,
        preset=preset,
        cache="enabled",
        base_env={},
    )
    serving = {
        k: resolved[k] for k in ("ppu_count", "config_digest", "variant", "preset")
    }
    entry = {
        **serving,
        "nodes": resolved["topology"]["nodes"],
        "devices_per_node": resolved["topology"]["devices_per_node"],
        "hardware": resolved["hardware"],
        "golden_model_key": resolved["golden_model_key"],
        "model_id": resolved["hf_model_id"],
    }
    doc = build_accuracy_golden(
        model_key=entry["golden_model_key"],
        checkpoint=entry["model_id"],
        chip="890p" if variant == "default" else "810e",
        evalscope_version="1.14.1",
        dataset_cfg={
            "subset_list": ["main"],
            "few_shot_num": 4,
            "few_shot_random": False,
            "num_expected": 1319,
        },
        generation_cfg={"temperature": 1.0, "top_p": 1.0, "max_tokens": 10240},
        serving_cfg=serving,
        score=1270 / 1319,
        score_num=1270,
    )
    return doc, entry


def test_baseline_without_explicit_preset():
    doc, entry = _kimi(preset=None)
    assert entry.pop("preset") is None
    candidate.validate(
        doc, doc["model"], doc["checkpoint"], entry["hardware"], matrix_entry=entry
    )


@pytest.mark.parametrize(
    ("variant", "preset", "count", "valid"),
    [
        ("default", "prefill", 16, True),
        ("default", "decode_ep", 32, True),
        ("w4a16", "prefill", 32, True),
        ("w4a16", "decode_ep", 32, False),
    ],
)
def test_export_candidate(tmp_path, variant, preset, count, valid):
    doc, entry = _kimi(variant, preset)
    assert entry["ppu_count"] == count
    if not valid:
        # A different preset can use the same model, chip and allocation.
        doc["serving"]["preset"] = "prefill"
    src = tmp_path / "results/gsm8k.pending-review.json"
    src.parent.mkdir()
    src.write_text(json.dumps(doc))
    public = tmp_path / "public"
    public.mkdir()
    output = tmp_path / "github_output"
    proc = subprocess.run(
        [sys.executable, "-I", candidate.__file__],
        env={
            **os.environ,
            "PRIVATE_DIR": str(tmp_path),
            "PUBLIC_DIR": str(public),
            "GITHUB_OUTPUT": str(output),
            "GOLDEN_KEY": entry["golden_model_key"],
            "CHECKPOINT": entry["model_id"],
            "HARDWARE": entry["hardware"],
            "MODEL_SANITY_MATRIX_ENTRY": json.dumps(entry),
        },
        capture_output=True,
        text=True,
    )
    if valid:
        assert proc.returncode == 0, proc.stderr
        assert output.read_text() == "ready=true\n"
        assert json.loads((public / src.name).read_text()) == doc
    else:
        assert proc.returncode != 0
        assert not output.exists() and not list(public.iterdir())


@pytest.mark.parametrize(
    "change",
    [
        {"hardware": "zhenwu_810e"},
        {"model_id": "org/another-model"},
        {"golden_model_key": "another-model"},
        {"variant": "w4a16"},
        {"preset": None},
        {"config_digest": "0" * 64},
        {"ppu_count": 8},
        {"ppu_count": 32.0},
        {"nodes": 2},
        {"nodes": 2, "devices_per_node": 16},
        {"nodes": 4.0},
        {"devices_per_node": 8.0},
        {"devices_per_node": None},
    ],
)
def test_reject_mismatched_matrix_entry(change):
    doc, entry = _kimi()
    with pytest.raises(ValueError):
        candidate.validate(
            doc,
            doc["model"],
            doc["checkpoint"],
            "zhenwu_m890",
            matrix_entry=entry | change,
        )


@pytest.mark.parametrize(
    ("variant", "preset", "single_limit"),
    [("default", "prefill", 8), ("default", "decode_ep", 8), ("w4a16", "prefill", 16)],
)
def test_old_selector_can_only_authorize_single_node(variant, preset, single_limit):
    doc, entry = _kimi(variant, preset)
    identity = doc["model"], doc["checkpoint"], entry["hardware"]
    with pytest.raises(ValueError):
        candidate.validate(doc, *identity)
    with pytest.raises(ValueError):
        candidate.validate(
            doc, *identity, matrix_entry={"ppu_count": entry["ppu_count"]}
        )
    doc["serving"].update(
        ppu_count=single_limit,
        variant=None,
        preset=None,
        config_digest="sha256:" + "1" * 64,
    )
    candidate.validate(doc, *identity)
    candidate.validate(doc, *identity, matrix_entry={"ppu_count": single_limit})
    with pytest.raises(ValueError):
        candidate.validate(
            doc,
            *identity,
            matrix_entry={"ppu_count": single_limit, "devices_per_node": single_limit},
        )
