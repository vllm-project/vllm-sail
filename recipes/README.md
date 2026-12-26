# vLLM SAIL Model Recipes

This directory holds the canonical serving recipes for **vLLM SAIL** on T-Head
Zhenwu hardware (`zhenwu_m890` / Zhenwu M890 and `zhenwu_810e` / Zhenwu 810E),
one YAML per model at `models/<hf_org>/<hf_repo>.yaml`.

## Layout

```text
recipes/
├── manifest.yaml                 # Schema declarations (aligned with vllm-project/recipes)
├── README.md
└── models/
    └── <hf_org>/<hf_repo>.yaml   # Canonical ppu-serving/v1 serving recipes
```

CI execution policies remain under [`tests/ppu/policy/`](../tests/ppu/policy)
and the [CI matrix guide](../tests/ppu/README.md) links to the Wiki and local render commands.
For authoring rules, hardware-precision bindings, and CI gate admission rules,
see [`tests/ppu/AUTHORING.md`](../tests/ppu/AUTHORING.md).

## Choosing a serving configuration

Start with the model's base arguments and environment. Select a variant for
the checkpoint and precision, and a hardware family for board-specific
overrides. Omitting the preset keeps this baseline, including default features.
Select a named preset to change the layout or features for a workload.
For example, the M890 [Qwen3.8-Flash-Next](models/Qwen/Qwen3.8-Flash-Next.yaml)
default runs TP4 with MTP. Its `prefill` preset disables MTP, while
`dp_ep_low_latency` selects DP8 with expert parallelism.

A CI policy selects a configuration by tier and supplies the workload.
Its filename stem is the CI slug. Multiple slugs can exercise the same
weights and use the same [accuracy golden](../tests/e2e/models/_golden/README.md)
on one board family. Adding a serving preset alone schedules no CI jobs.

## Validation & Bundle Export

From the repository root:

```bash
# Validate all recipes, policies, datasets, and 100% variant x preset expansions
python3 scripts/ci/ppu_recipe.py validate --all

# Validate against the real vllm serve argparse parser (inside a vLLM + vllm-sail env)
python3 scripts/ci/ppu_recipe.py validate --all --require-vllm-parser

# Render / check the local CI matrix
python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/recipe-matrix.generated.md
python3 scripts/ci/ppu_recipe.py render-matrix --check

# Export resolved bundle IR for downstream best-practice doc generators
python3 scripts/ci/ppu_recipe.py export --format bundle-v1 --output recipes-bundle.json
```

Use the variant's `sources` for public downloads. The `hf_model_id` field
records the runtime checkpoint identifier. The default bundle omits variants
marked `ci_only`, such as the Qwen3.8-27B TP1 probe.
