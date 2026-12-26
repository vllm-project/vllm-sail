# PPU Serving Recipe & Preset Authoring Guide

This guide defines the authoring contract for `recipes/models/` (`ppu-serving/v1`)
and `tests/ppu/policy/` (`ppu-test-policy/v1`) in **vLLM SAIL**. For the live generated
CI matrix and full serving preset catalog, see [README.md](README.md).

## 1. Directory Layout & Single Source of Truth

| Path | Ownership | Contents |
| --- | --- | --- |
| `recipes/models/<org>/<model>.yaml` | Framework serving config | `vllm serve` serving arguments, allowlisted serving env vars, precision variants, hardware overrides, named presets, and optional doc metadata (`meta`, `sources`, `pd_router`) |
| `recipes/manifest.yaml` | Schema manifest | Declares `schema_version`, `serving_schema`, and `bundle_schema` (aligned with `vllm-project/recipes`) |
| `tests/ppu/policy/models/<slug>.yaml` | CI execution policy | Which variant/preset/hardware runs in PR `fast_sanity` or Nightly `model_sanity`, dummy/layer rules, GSM8K & micro-E2E stages |
| `tests/ppu/policy/datasets/<id>.yaml` | Evaluation dataset contract | Dataset version, few-shot count, filters, and expected sample count |
| `tests/e2e/models/_golden/accuracy_<key>_<chip>.json` | Reviewed accuracy reference | Checkpoint, board, dataset, generation settings, score and tolerance |
| `tests/ppu/README.md` | Hand-authored entry | Wiki matrix and local rendering instructions |

Every serving parameter belongs in exactly one place: the model's recipe YAML.
Every CI execution and dataset switch belongs in `tests/ppu/policy/`.
Accuracy CI selects Recipe policies with `recipe:<slug1,slug2>` or `recipe:all`;
a blank selection means `recipe:all`. Policies do not declare legacy case replacements.
Recipe accuracy gates continue to use the shared goldens in `tests/e2e/models/_golden/`.
Repository-wide validation rejects any `schema_version: ppu-serving/v1` file
created outside `recipes/models/**/*.yaml`.

## 2. Recipe Boundaries (What Must Never Appear in Recipes)

A serving preset describes how to launch `vllm serve` for a public model.
Light Perf presets carry a separate `vllm bench forward` command and its cases.
`scripts/ci/ppu_recipe.py validate --all` fails closed on the following violations:

- **No policy-owned runtime or auth flags**: Never hardcode `--api-key`,
  `--enable-prefix-caching`, `--no-enable-prefix-caching`, `--disable-radix-cache`,
  `--load-format`, `--model-path`, `--tokenizer-path`, `--served-model-name`, `--host`,
  or `--port`. The executor injects prefix caching according to workload policy (enabled
  for sanity/evaluation, disabled for clean benchmarks) and resolves model/endpoint
  flags at runtime.
- **No invalid historical values**: Clean legacy parameters before onboarding. For
  example, `--gpu-memory-utilization` must be strictly in `(0.0, 1.0]` (never `0`),
  and `--reasoning-parser` / `--tool-call-parser` must match upstream vLLM parsers
  for the model family.
- **No client workload settings in serving presets**: Do not put input/output sequence lengths (ISL/OSL),
  concurrency lists, prompt counts, or sampling/dataset parameters in serve arguments.
- **No runtime-mode, auth, or host-specific environment variables**: Variables such as
  `HF_HOME`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `CUDA_VISIBLE_DEVICES`,
  `VLLM_API_KEY`, `VLLM_SERVER_DEV_MODE`, or `VLLM_USE_MODELSCOPE` are forbidden in
  recipes. Lower-level runtime/SDK variables (such as `DG_*`, `DEEPEP_*` and `HGGC_*`) are allowed
  only when explicitly declared in `ppu.external_env`.
- **No private infrastructure or unreleased models**: Public recipes must never
  contain local/shared filesystem paths, internal domains or mirrors, IPv4 literals,
  physical hostnames, physical RDMA/IB interface names, credentials, or unreleased /
  non-public model identifiers. Use logical `ppu.assets`, public Hugging Face repo IDs,
  and topology placeholders instead.

## 3. Hardware x Precision Binding Contract

Each target T-Head Zhenwu hardware family supports native `bf16` alongside its
hardware-specific quantized precisions:

| Hardware ID | Device Name | Allowed Variant Precisions |
| --- | --- | --- |
| `zhenwu_m890` | Zhenwu M890 (`ZW-M890P`) | `bf16`, `mxfp4`, `mxfp4_fp8`, `fp4`, `fp8`, `fp8_channel`, `fp8_block`, `w8a8_fp8`, `w4a4_mxfp4` |
| `zhenwu_810e` | Zhenwu 810E (`PPU-ZW810E`) | `bf16`, `int8`, `w8a8_int8`, `w4a8_int8`, `w4a16` (with optional format suffix such as `w4a16_int4`), `mxfp4` or `mxfp4_fp8` with explicit variant hardware |

- `bf16` is supported across all Zhenwu hardware families and is permitted for
  smaller or moderate-sized models that fit cleanly in `bf16` (with or without
  named presets). Omitting `hardware:` on a `bf16` variant keeps it portable across
  both `zhenwu_m890` and `zhenwu_810e` (both compatible hardware targets are
  expanded in `validate --all` and listed in the catalog even without
  `hardware_overrides`); set `hardware:` on the variant or preset when binding to a
  specific chip family.
- For large models (e.g., 100B+ / MoE flagships), prefer the target hardware's
  native quantized precisions (`mxfp4`/`fp8` on `zhenwu_m890`, `int8` on
  `zhenwu_810e`) for serving and performance presets.
- A single model recipe YAML can host `bf16` and multiple quantized variants
  across both hardware families. Non-default variants in a multi-variant recipe
  must explicitly declare distinct `assets`, `hf_model_id`, `golden_model_key`,
  and `served_name` (unless a field is explicitly listed in
  `allow_shared_fields`) so a second precision never silently inherits the
  default checkpoint. Use variant-level `hardware`, `assets`, `hf_model_id`,
  `golden_model_key`, `served_name`, and optional `topology` overrides so each
  checkpoint resolves cleanly without duplicating the recipe file.
- Every preset must match at least one compatible variant by hardware and optional
  `variants:` allowlist. `mxfp4` and `mxfp4_fp8` infer Zhenwu M890. Declare
  `hardware: zhenwu_810e` on the variant for checkpoints served using software
  dequantization there. Plain `fp8` variants target Zhenwu M890.

## 4. Standard Preset Slot Vocabulary & Topology Placeholders

Keep common launch settings in `model.base_args` and `model.base_env`. Use
`variants` for checkpoint identity and precision, and `hardware_overrides`
for board-specific defaults. A preset describes a deployment scenario.
Omitting the preset resolves the selected variant's baseline on that board,
including its default features. There is no implicit `prefill` selection.
For example, Qwen3.8-27B on Zhenwu 810E uses `--max-num-seqs 512` at baseline
and `32` under the policy's explicit `prefill` preset.

Use the exact, case-sensitive slot names below. `default` is a variant
name. Neither `base` nor `default` is a preset. The policy filename, stage
ID and documentation label never select a preset.

| Consumer | Selection | Effective launch |
| --- | --- | --- |
| Standalone recipe | Omit `--preset` or name one declared slot | Baseline or selected slot for the variant and hardware |
| `tiers.fast_sanity` | Optional `preset` | One server. Omitted or null means baseline. |
| `tiers.model_sanity.stages[]` | Optional `preset` on each of `sanity`, `evalscope`, `bench` | All three select the same name or all use baseline. Even compatible aliases are different names. |
| `tiers.light_perf` | Exactly one of `presets`, `preset`, legacy `groups` | Ordered, unique forward benchmarks or legacy grouped cases. A named selection must include a benchmark command. |

When resolving a sanity policy, an explicit CLI `--preset` overrides its
selection for that launch. Light Perf restricts it to the policy list.
Neither sanity tier accepts a forward command. PD roles belong to the
static catalog and cannot be launched by the single-node sanity runner.

Choose slots by workload. Read the resolved flags for the actual TP, DP, EP,
cache and speculative decoding settings. For example, GLM-5.3 uses TP8 with
MTP for `decode`, while DeepSeek-V4.1-Flash on M890 uses DP8+EP with
`dspark`.

| Slot | Topology `kind` | Purpose | Required Placeholders / Rules |
| --- | --- | --- | --- |
| `prefill` | `single_node` or `multi_node` | Prefill-optimized layout (e.g., smaller TP width or multi-node TP × PP) | Single-node layouts must use local DP equal to global DP. Multi-node layouts use the launch rules below. |
| `decode` | `single_node` (`nodes: 1`) | Decode-optimized single-node layout (e.g., TP8 with MTP / speculative decoding enabled) | None (effective local DP must equal global `--data-parallel-size`) |
| `decode_ep` | `single_node` (`nodes: 1`) | Single-node TP+EP or DP+EP decode (e.g., GLM-5.3-Flash MegaMoE) | Enable `--enable-expert-parallel` and keep all ranks local. |
| `decode_ep` | `multi_node_ep` (`nodes >= 2`) | Multi-node DP+EP decode layout (e.g., 4-node DP32+EP+MTP) | Must enable `--enable-expert-parallel`, wire `{master_addr}` in `--master-addr`, and wire `{node_rank}` in `--node-rank` (`--nnodes` must match `topology.nodes`; `{node_rank}` may additionally template `--data-parallel-rank` / `--data-parallel-start-rank`; for default internal-LB layouts where node 0 hosts the API server, launchers append `--headless` on non-zero node ranks, whereas `--data-parallel-hybrid-lb` runs an API server per node without `--headless` and `--data-parallel-external-lb` runs an API server per DP replica leader without `--headless`) |
| `pd_prefill` + `pd_decode` | `pd_disagg` (paired roles `prefill` + `decode`) | Disaggregated prefill/decode pair using `--kv-transfer-config` | Must be declared as a pair covering identical `(variant, hardware)` targets with compatible `kv_connector` / transfer protocol and matching `kv_role` (`kv_producer` / `kv_consumer`); for `MooncakeConnector`, wire `{kv_ip}` via `VLLM_HOST_IP`, `{ib_devices}` via `kv_connector_extra_config.device_name`, and `{kv_port}` on `pd_prefill` via `VLLM_MOONCAKE_BOOTSTRAP_PORT` (embedded bootstrap) or `kv_connector_extra_config.bootstrap_server_address` (external bootstrap); `pd_decode` receives `remote_bootstrap_addr` per request from the PD proxy |

Formal PPU PR preflight uses the base branch's trusted selector to read PR
recipes. A new preset slot must land in the trusted selector before a recipe
can use it.

Keep existing specialized slots when policies depend on them.

- `dp_ep_low_latency` selects single-node low-latency DP+EP. On DeepSeek-V4-Flash
  M890 it shares the `decode` launch through YAML anchors. Keep the alias
  `ci_only` so the public bundle lists the deployment once and the
  `deepseek-v4-flash-dp-ep` policy keeps its name. On Qwen3.8-Flash-Next the
  slot is a separate deployment. Never rewrite names across models.
- `tp8` selects a dedicated TP8 layout, such as MiniMax-M3 INT8 serving.
- `decode_nographs` covers eager decode. The DeepSeek 810E eager presets
  can run Fast Sanity but cannot serve the graph-enabled Model Sanity stages.
- `prefill_long` and `eval_longctx` target long prefill and long-context
  evaluation. Each must change serving settings relative to both the
  variant baseline and `prefill`.

### Light Perf

See [Adding a Light Perf model](LIGHT_PERF.md) for the DeepSeek-V4.1-Flash
example, capacity checks and baseline promotion.

Use flat preset names with a `TP_` or `DEP_` prefix and a scenario from
`prefill_only`, `decode_only`, `mixed`, `cached`, `chunked` or `verify`.
Declare the ordered list in `tiers.light_perf.presets` on the model policy.
By default, Nightly expands the list into one job per preset. To resolve a single command,
pass both `--tier light_perf` and `--preset TP_decode_only` (or another listed name).
Existing policies using a single `preset` or legacy `groups` remain valid.

For initial capacity checks, leave `group_by_topology` unset. A manual
`capture_baseline=true` run isolates each case with at least 128K history.
After capacity checks, set `tiers.light_perf.group_by_topology: true`
alongside `presets` to use one job per parallel mode for both capture and
regression. Each job downloads and installs the verified wheels once. Within
that job, presets with matching resolved arguments (apart from `--case`)
and environment share one engine. Other engines start sequentially. An OOM
can invalidate all cases in the same invocation and fails the job. Recheck
the medians with the final grouping before enabling regression.

Use `select.features` and `args` for engine options. Put `vllm bench forward`,
timing options, repeated `--case NAME=SHAPE` arguments and
`--output-json forward.json` in `command`. Set KV length jitter to zero and
exclude the sampler. Verify also excludes the drafter. The runner checks the
request shapes, target-only timing, device count, per-rank samples and CV.
When variants need different shapes, put the full benchmark `command` and its
engine limits in the preset's matching `variant_overrides` entry. The selected
command replaces the base command, including its case list.

Use `tests/e2e/perf/baselines/<chip>/<policy-stem>-tp-decode-only-light-perf.json`
for `TP_decode_only`. Apply the same lowercase and hyphen conversion for each
preset. Each file stores one `median_us` per case. The legacy `prefill_light_perf`
preset keeps `prefill.json` and the original `<policy-stem>-light-perf.json` baseline.

Use `multi_node` for non-PD layouts with two or more nodes, including TP × PP and
DP without expert parallelism. Both `multi_node` and `multi_node_ep` require world
size to equal `nodes × devices_per_node`, `--nnodes` to match `nodes`,
`--master-addr {master_addr}`, and `--node-rank {node_rank}`. Use paired
`pd_disagg` roles for KV transfer.

### Preset and environment overrides

The resolver applies model settings, variant settings, recipe-level hardware
settings, selected features, the preset, the preset's matching
`hardware_overrides` entry, and the preset's matching `variant_overrides` entry,
in that order. Policy runtime switches are applied last.

- A preset applies to each compatible variant and board unless narrowed by
  `hardware` or a non-empty, unique `variants` list. An override changes an
  existing target. It cannot add one. For example, an 810E-only preset on
  Qwen3.8-27B cannot override the M890-only `tp1` variant, even when
  `variants` is omitted. Within an override,
  use `topology`, `tp`, `select`, `args`, `env`, `remove_args`, or
  `json_args`. Each layer removes bare flag names, applies `tp`, deep-merges
  `json_args` (for example `--kernel-config`), then applies `args`. Later flags
  replace earlier values, including entire JSON values and inverse booleans.
  Declare TP at most once per layer, using `tp` or `--tensor-parallel-size`.
  Environment keys merge individually. A new topology replaces the entire
  previous one.
- List each `ppu.default_features` name once. The same preset precedence
  applies to `select.features` before applying
  the selected feature arguments. `false` disables a feature. `true` enables it
  with its default mode (or first mode if no default is declared). A non-empty
  string selects a named mode, such as `spec_decoding: dspark`.
- List `DEEPEP_*` and other external environment variables in `ppu.external_env`
  before setting them in a recipe.

### Placeholder Validation Contract

Supported topology placeholders are `{master_addr}`, `{master_port}`, `{node_rank}`,
`{kv_ip}`, `{kv_port}`, and `{ib_devices}`. During `validate --all` (both CPU checks
and PPU pin-UT real `vllm serve` argparse verification), `ppu_recipe.py` expands
100% of compatible `variant x preset` combinations, substitutes safe typed dummy
values (`127.0.0.1`, `29500`, `0`, `8998`, `rdma0`), and validates CLI syntax,
JSON objects, environment allowlists, effective world size (`DP x TP x PP x PCP`),
and redaction rules.

For an external speculative draft checkpoint, set
`--speculative-config`'s JSON `model` value to `"{draft_model}"`. Declare
`ppu.assets.draft_model` as a logical key and `ppu.draft_hf_model_id` as a
public Hugging Face repo ID. A variant may override those values. Resolution
uses the provided assets map for offline storage and the public repo ID by
default. This asset placeholder also works in single-node recipes.

## 5. Three-Tier CI Gate Admission Rules

Adding a variant or preset to a recipe does **not** automatically allocate hardware
CI runners. Promotion follows three tiers:

1. **Tier 1 — Static Expansion & Catalog (Mandatory, 100% coverage)**
   Every compatible `variant x preset` must pass `ppu_recipe.py validate --all`,
   pass real `vllm serve` argparse checks in PPU pin-UT, and appear automatically in
   the [generated matrix](README.md) under `## Registered Serving Presets (Benchmark & Disagg Catalog)`.
2. **Tier 2 — PR `fast_sanity` (Selective single-node execution)**
   Create or update a `tests/ppu/policy/models/<slug>.yaml` `fast_sanity` entry only
   when **both** conditions hold:
   - Hardware is `zhenwu_m890` or `zhenwu_810e`, `topology.kind == "single_node"` (`nodes == 1`),
     `frontend_mode == "http"` (at least one TCP OpenAI HTTP API server), and the
     target checkpoint is available in the runner offline HF cache or through
     a matching 810E CI checkpoint mapping; and
   - The preset covers a distinct operator, parallelism, or feature execution path
     (for example, TP4 without MTP `prefill` vs TP8 with MTP `decode`, or single-node
     DP+EP).
   For long-prefill coverage, set `tiers.fast_sanity.probe.long_prefill_tokens`
   to an integer from 1 to 65536 below the model context limit. Fast sanity
   sends one extra token-ID completion on the same server after the short chat
   request. GLM-5.3 and GLM-5.3-Flash use 8192 input tokens and one generated
   token. This checks request length and generation. Verify actual ShardQ
   exchanges and accuracy separately with full weights.

   The single-node CI selector (`scripts/ci/ppu_e2e_select.py`) automatically skips
   `nodes > 1`, `pd_disagg`, and policies exceeding the single-node limits of 8
   devices on Zhenwu M890 or 16 on Zhenwu 810E. Keep variants catalog-only until
   the matching checkpoint is available to CI. Keep `multi_node`,
   `multi_node_ep`, and `pd_disagg` presets static-only until CI supports
   those topologies.
3. **Tier 3 — Nightly `model_sanity` (Full GSM8K and micro-E2E)**
   Start with one policy per ready checkpoint and board. Reserve additional
   policies for independent execution paths, such as TP4 and DP8+EP in
   `qwen3.8-flash-next` and `qwen3.8-flash-next-dp8-ep`. Explain the coverage
   gap and extra device count and runtime in the PR. Each policy starts a
   server and repeats the full evaluation and benchmark. Keep tuning-only
   presets out of Nightly.

### Model Sanity policy and golden

Within one policy, use one stage of each kind with `cache: enabled` for prefix
caching. All three stages share a server, so select the same preset or omit
it on all three. The policy filename stem is the CI slug. The runner looks
up stages by `kind`.

- `sanity` sends `probe.prompt`. Specify `expected_substring` to check the
  answer, and optional `seed`, `temperature` and `max_tokens` for generation.
- `evalscope` requires a versioned dataset such as `gsm8k@2026-11`, an integer
  `seed`, a positive integer `eval_batch_size` and a non-empty `generation`
  mapping. Supported sampling keys are `temperature`, `top_p`, `top_k`,
  `min_p`, `max_tokens`, `seed`, `presence_penalty`, `frequency_penalty`
  and `repetition_penalty`.
  Omit `limit` or use `null` for the full dataset. A positive limit is for
  diagnostics.
- `bench` runs `vllm_bench` with `client_random` input. Set positive integer
  input and output lengths, a cache mode and distinct positive integer
  `concurrencies`. Both `warmup_count_by_concurrency` and
  `request_count_by_concurrency` need one positive count per point. The
  optional `input.range_ratio` defaults to zero and must be in `[0, 1)`.

Policies sharing a `golden_model_key` on one board family must use the same
main model checkpoint (both `hf_model_id` and the effective `assets.model`
key for offline weights), effective `--revision`, GSM8K dataset version,
sample selection, evaluation seed, batch size, generation settings and
accuracy gate. The evaluation seed is the one on the `evalscope` stage.
The probe and server have independent seeds. Device count,
parallelism, MTP or other speculative decoding, KV cache settings and graph
capture settings can vary across valid deployments. The golden's `serving`
block records the original run. Use separate goldens for different board
families.

The formal golden must match the model key and dataset sampling settings.
The validator also compares versioned dataset IDs and recorded filters
when available. With a formal golden, `accuracy_gate.method` is
`golden_band` and `golden_band_abs` must match the golden's absolute band
in `tolerance.abs`. Without one, a qualifying full run can emit a
pending-review candidate. Accuracy stays failing until review and promotion.

## 6. Reference Exemplar & Local Verification

Use [`recipes/models/zai-org/GLM-5.3.yaml`](../../recipes/models/zai-org/GLM-5.3.yaml) together
with [`tests/ppu/policy/models/glm-5.3.yaml`](policy/models/glm-5.3.yaml) and
[`tests/ppu/policy/models/glm-5.3-decode.yaml`](policy/models/glm-5.3-decode.yaml) as
the #0 full-scenario reference exemplar.

Run these commands from the repository root before opening or updating a PR:

```bash
# 1. Validate all recipes, policies, datasets, and 100% variant x preset expansions
python3 scripts/ci/ppu_recipe.py validate --all

# 2. Validate against the real vllm serve parser (inside a vLLM + vllm-sail runtime)
python3 scripts/ci/ppu_recipe.py validate --all --require-vllm-parser

# 3. Render and verify the local matrix preview
python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/recipe-matrix.generated.md
python3 scripts/ci/ppu_recipe.py render-matrix --check

# 4. Preview base -> head Resolved Command Diff (posted automatically on PRs)
python3 scripts/ci/ppu_recipe.py diff --base-ref origin/main

# 5. Run CPU unit tests covering recipes, selector, and workflows
python3 -m pytest tests/ut/test_ppu_recipe.py tests/ut/test_ppu_recipe_light_perf.py tests/ut/test_e2e_ppu_pipeline.py -q
```

Before requesting review, complete the 3-item **Model Recipe Sign-off** checklist
in [`.github/pull_request_template.md`](../../.github/pull_request_template.md) and
review the generated matrix and `Resolved Command Diff` in Recipe CI Validate.
Download the `public-docs` artifact for the full outputs.
