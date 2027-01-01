# SPDX-License-Identifier: Apache-2.0
"""Guard the DeepSeek-V4.1-Flash 810E TP8 eager Model Sanity exception."""

from unittest.mock import Mock

import pytest

from scripts.ci import ppu_recipe as recipe
from scripts.ci import ppu_recipe_runner as runner

RECIPE = recipe.DEFAULT_RECIPES_ROOT / "deepseek-ai/DeepSeek-V4.1-Flash.yaml"
POLICY = recipe.DEFAULT_POLICY_ROOT / "models/deepseek-v4.1-flash-810e.yaml"


def test_eager_shared_server_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path))
    launch = Mock(side_effect=RuntimeError("stop before launch"))
    monkeypatch.setattr(runner, "_launch_resolved_server", launch)
    with pytest.raises(RuntimeError, match="stop before launch"):
        runner.run_model_sanity(
            recipe_path=RECIPE,
            policy_path=POLICY,
            results_dir=tmp_path,
            parser_mode="skip",
            max_devices=8,
        )
    resolved = launch.call_args.args[0]
    assert resolved["preset"] == "decode_nographs"
    assert not resolved["dummy_weights"] and resolved["layer_override"] is None
    flags = resolved["flags"]
    assert "--enforce-eager" in flags and "--enable-prefix-caching" in flags
    assert flags[flags.index("--kv-cache-dtype") + 1] == "auto"
    assert flags[flags.index("--tensor-parallel-size") + 1] == "8"

    fast = recipe.resolve_recipe(
        RECIPE, policy_path=POLICY, tier="fast_sanity", base_env={}
    )
    assert fast["preset"] == "decode_nographs"
    assert fast["dummy_weights"] and fast["layer_override"] == "auto"


@pytest.mark.parametrize("kind", ["sanity", "evalscope"])
@pytest.mark.parametrize(
    ("overrides", "extra_flags"),
    [
        ({}, []),
        ({"model_id": "other/model"}, []),
        ({"hardware": "zhenwu_m890"}, []),
        ({"variant": "default"}, []),
        ({"preset": "prefill"}, []),
        ({}, ["--disable-cuda-graph"]),
        ({}, ["--tensor-parallel-size=4"]),
        ({}, ["--kv-cache-dtype=fp8"]),
        ({}, ["--enable-expert-parallel"]),
        ({}, ["--speculative-config", '{"method":"mtp"}']),
    ],
)
def test_eager_exception_is_scoped(kind, overrides, extra_flags):
    resolved = recipe.resolve_recipe(
        RECIPE,
        tier="model_sanity",
        variant="w8a8_int8",
        preset="decode_nographs",
        cache="enabled",
        base_env={},
    )
    resolved.update(overrides)
    resolved["flags"].extend(extra_flags)
    if not overrides and not extra_flags:
        recipe._validate_stage_cache_rules(
            {"kind": kind, "cache": "enabled"}, resolved=resolved, context=kind
        )
        return
    with pytest.raises(recipe.ValidationError, match="cannot run with"):
        recipe._validate_stage_cache_rules(
            {"kind": kind, "cache": "enabled"}, resolved=resolved, context=kind
        )


@pytest.mark.parametrize(
    ("kind", "change", "message"),
    [
        ("sanity", {"cache": "disabled"}, "requires cache='enabled'"),
        ("evalscope", {"cache": "disabled"}, "requires cache='enabled'"),
        ("bench", {"cache_mode": None}, "requires cache_mode"),
        ("bench", {"preset": "prefill"}, "must agree on preset"),
    ],
)
def test_eager_shared_server_guardrails(kind, change, message):
    policy = recipe._load_yaml(POLICY)
    stages = policy["tiers"]["model_sanity"]["stages"]
    next(stage for stage in stages if stage["kind"] == kind).update(change)
    with pytest.raises(recipe.ValidationError, match=message):
        recipe.validate_policy_structure(policy, context=kind)
