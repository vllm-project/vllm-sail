# SPDX-License-Identifier: Apache-2.0
"""Guard the DeepSeek-V4.1-Flash 810E TP8 eager Model Sanity exception."""

import pytest

from scripts.ci import ppu_recipe as recipe

RECIPE = recipe.DEFAULT_RECIPES_ROOT / "deepseek-ai/DeepSeek-V4.1-Flash.yaml"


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
