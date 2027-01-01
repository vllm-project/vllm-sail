# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the trusted Model Sanity mount and worker entrypoints."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.ci import ppu_recipe
from tests.ut.test_ppu_k8s_pod_entrypoint import (
    ART_NONCE,
    ENTRYPOINT,
    SAIL_SHA,
    _clean_host_device_env,
    _extract_stdout_bundle,
    _setup_staged_workspace,
    _write_exec,
)

MODEL = "moonshotai/Kimi-K3.1-Pro"
DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
GSM = "datasets/vision/EvalScope/data/gsm8k/v2/gsm8k"


def _mount_env(tmp_path, hardware="zhenwu_m890", nodes=4, devices=8):
    return {
        **os.environ,
        "TIER": "model_sanity",
        "PPU_CI_RECIPE_HARDWARE": hardware,
        "PPU_CI_RECIPE_NODES": str(nodes),
        "PPU_CI_DEVICE_COUNT": str(devices),
        "PR_CANDIDATE": "false",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
    }


@pytest.mark.parametrize("variant", ["default", "w4a16"])
@pytest.mark.parametrize("preset", ["prefill", "decode_ep"])
def test_kimi_pr_mounts(tmp_path, variant, preset):
    resolved = ppu_recipe.resolve_recipe(
        ppu_recipe.DEFAULT_RECIPES_ROOT / f"{MODEL}.yaml",
        tier="model_sanity",
        preset=preset,
        variant=variant,
        cache="enabled",
        base_env={},
    )
    topo = resolved["topology"]
    draft = resolved.get("draft_hf_model_id", "")
    expected_draft = variant == "default" and preset == "decode_ep"
    assert draft == (DRAFT if expected_draft else "")
    assert resolved["hf_model_id"] == MODEL
    env = {
        **_mount_env(
            tmp_path, resolved["hardware"], topo["nodes"], topo["devices_per_node"]
        ),
        "MODEL_ID": MODEL,
        "DRAFT_MODEL_ID": draft,
        "ART_NONCE": ART_NONCE,
        "PR_CANDIDATE": "true",
        "MOUNT_LOG_DIR": str(tmp_path),
        "MOUNT_JOB_NAME": "probe",
    }
    dataset = tmp_path.resolve() / "datasets"
    script = tmp_path / "entrypoint.sh"
    script.write_text(
        ENTRYPOINT.read_text().replace("/nas_aisw/datasets", str(dataset))
    )
    (dataset / GSM).mkdir(parents=True)
    checkpoints = []
    for model in (MODEL, draft) if draft else (MODEL,):
        cache = dataset / "hf_cache/hub" / ("models--" + model.replace("/", "--"))
        (cache / "refs").mkdir(parents=True)
        (cache / "refs/main").write_text("main")
        (cache / "snapshots").mkdir()
        target = dataset / "checkpoints" / model
        target.mkdir(parents=True)
        (cache / "snapshots/main").symlink_to(target)
        checkpoints.append(target)
    probe = ["bash", script, "recipe-mount-probe"]
    receipt = subprocess.check_output(probe, env=env, text=True)
    assert ("PPU_RECIPE_DRAFT_MOUNT" in receipt) == expected_draft
    logs = tmp_path / "probe/monitor.log"
    logs.parent.mkdir()
    mounts = ["bash", script, "recipe-mounts"]
    if draft:
        duplicate = {**env, "DRAFT_MODEL_ID": MODEL}
        assert subprocess.run(probe, env=duplicate, capture_output=True).returncode == 2
        checkpoints[-1].rmdir()
        assert subprocess.run(probe, env=env, capture_output=True).returncode == 2
        logs.write_text(f"[worker-0] PPU_RECIPE_MOUNT {ART_NONCE} -\n")
        assert subprocess.run(mounts, env=env, capture_output=True).returncode == 2
        assert not (tmp_path / "outputs").exists()
    logs.write_text("".join(f"[worker-0] {line}\n" for line in receipt.splitlines()))
    # The host receives only scoped paths via the trusted probe's log.
    dataset.rename(tmp_path / "unmounted")
    subprocess.run(mounts, env=env, check=True)
    output = dict(
        line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines()
    )
    volumes = output["volumes"].split(",")
    for path in [dataset / "hf_cache", dataset / GSM, *checkpoints]:
        assert volumes.count(f"{path}:{path}:ro") == 1
    assert not any("/hub/models--" in v for v in volumes)
    assert ("m890_multinode" in output) == (variant == "default")


def test_single_node_draft_in_hub_needs_receipt_but_no_nested_mount(tmp_path):
    env = {
        **_mount_env(tmp_path, nodes=1),
        "MODEL_ID": "org/model",
        "DRAFT_MODEL_ID": "org/draft",
        "ART_NONCE": ART_NONCE,
        "PR_CANDIDATE": "true",
        "MOUNT_LOG_DIR": str(tmp_path),
        "MOUNT_JOB_NAME": "probe",
    }
    log = tmp_path / "probe/monitor.log"
    log.parent.mkdir()
    log.write_text(
        f"[worker-0] PPU_RECIPE_MOUNT {ART_NONCE} -\n"
        f"[worker-0] PPU_RECIPE_DRAFT_MOUNT {ART_NONCE} -\n"
    )
    subprocess.run(["bash", ENTRYPOINT, "recipe-mounts"], env=env, check=True)
    volumes = (tmp_path / "outputs").read_text()
    assert "m890_multinode" not in volumes
    assert "/hub/models--" not in volumes and "hf_cache:ro" in volumes


@pytest.mark.parametrize(
    "tier,hardware,nodes,devices,enabled",
    [
        ("model_sanity", "zhenwu_m890", 4, 8, True),
        ("model_sanity", "zhenwu_m890", 2, 8, True),
        ("model_sanity", "zhenwu_810e", 2, 16, False),
        ("model_sanity", "zhenwu_m890", 1, 8, False),
        ("light_perf", "zhenwu_m890", 1, 8, False),
        ("model_sanity", "zhenwu_m890", 3, 8, None),
        ("model_sanity", "zhenwu_m890", 2, 4, None),
        ("model_sanity", "zhenwu_810e", 4, 16, None),
        ("model_sanity", "zhenwu_810e", 2, 8, None),
        ("light_perf", "zhenwu_m890", 2, 8, None),
    ],
)
def test_nightly_device_mounts(tmp_path, tier, hardware, nodes, devices, enabled):
    env = dict(_mount_env(tmp_path, hardware, nodes, devices), TIER=tier)
    result = subprocess.run(
        ["bash", ENTRYPOINT, "recipe-mounts"], env=env, capture_output=True
    )
    output = tmp_path / "outputs"
    if enabled is None:
        assert result.returncode == 2 and not output.exists()
        return
    assert result.returncode == 0
    text = output.read_text()
    assert ("m890_multinode=true" in text) == enabled
    for device in ("/dev/alixpu-caps-imex-channels", "/dev/infiniband"):
        assert text.count(f"{device}:{device}:ro") == int(enabled)


@pytest.mark.parametrize(
    "hardware,nodes,devices", [("zhenwu_m890", 4, 8), ("zhenwu_810e", 2, 16)]
)
@pytest.mark.parametrize("primary", [True, False])
def test_model_sanity_worker(tmp_path, hardware, nodes, devices, primary):
    staged, root, bin_dir = _setup_staged_workspace(tmp_path, "recipe-sanity")
    src = staged / ".ppu-test-source-100-1"
    # Simulate an isolated pod with the allocated devices, including its chip check.
    _write_exec(
        bin_dir / "python",
        f"""#!/usr/bin/env bash
case "$3" in
    -c) echo {devices} ;;
    -) [[ "$4" == {hardware} ]] || exit 1; cat >/dev/null ;;
    */ppu_k8s_dgcache_path.py)
        [[ "$4" == writable && "$5" == "$PPU_CI_DG_CACHE_DIR" ]] || exit 1
        echo "$5" ;;
    *) exit 1 ;;
esac
""",
    )
    _write_exec(
        src / "scripts/ci/ppu_e2e_recipe_sanity.sh",
        """set -eu
test "$HF_HUB_CACHE" = "$HF_HOME/hub"
test "$HUGGINGFACE_HUB_CACHE" = "$HF_HOME/hub"
test -d "$GSM8K_DATASET_PATH"
echo "$NODE_RANK $CUDA_VISIBLE_DEVICES ${PCCL_MNNVL_ENABLE:-unset}" > "$RESULTS_DIR/rank.txt"
""",
    )
    (tmp_path / "hf_cache/hub").mkdir(parents=True)
    (tmp_path / GSM).mkdir(parents=True)
    env = {
        **_clean_host_device_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SOURCE_DIR": str(staged),
        "SAIL_K8S_CONTAINER_ROOT": str(root),
        "SAIL_K8S_SOURCE_REL": src.name,
        "SAIL_K8S_WHEELS_REL": ".ppu-test-wheels-100-1",
        "SAIL_K8S_ART_NONCE": ART_NONCE,
        "PPU_CI_SOURCE_SHA": SAIL_SHA,
        "PPU_CI_DEVICE_COUNT": str(devices),
        "PPU_CI_RECIPE_NODES": str(nodes),
        "PPU_CI_RECIPE_HARDWARE": hardware,
        "PPU_CI_REQUIRE_PR_ARTIFACT": "false",
        "PPU_CI_DATASET_ROOT": str(tmp_path),
        "PPU_CI_DG_CACHE_DIR": str(tmp_path),
        "PCCL_MNNVL_ENABLE": "1",
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(devices))),
        "TIER": "model_sanity",
        "MODEL_ID": MODEL,
        "RECIPE_PATH": "recipe",
        "POLICY_PATH": "policy",
        "NNODES": str(nodes),
        "NPROC_PER_NODE": str(devices),
        "NODE_RANK": "0" if primary else str(nodes - 1),
        "MASTER_ADDR": "worker-0.test",
        "MASTER_PORT": "29500",
    }
    command = ["bash", ENTRYPOINT, "recipe-sanity"]
    for key, value in (
        ("NNODES", "1"),
        ("NPROC_PER_NODE", "32"),
        ("NODE_RANK", str(nodes)),
        ("MASTER_ADDR", ""),
        ("TIER", "light_perf"),
    ):
        result = subprocess.run(command, env={**env, key: value}, capture_output=True)
        assert result.returncode == 2 and b"Invalid multi-node" in result.stderr
    stdout = subprocess.check_output(command, env=env, text=True)
    mnnvl = "1" if hardware == "zhenwu_m890" else "unset"
    meta = f"{env['NODE_RANK']} {env['CUDA_VISIBLE_DEVICES']} {mnnvl}\n"
    assert (root / "artifacts/rank.txt").read_text() == meta
    if primary:
        assert _extract_stdout_bundle(stdout)["rank.txt"] == meta.encode()
    else:
        assert "SAIL_K8S_ARTIFACT_BUNDLE" not in stdout


def test_model_sanity_checks_both_local_snapshots(tmp_path, monkeypatch):
    script = ENTRYPOINT.with_name("ppu_e2e_recipe_sanity.sh").read_text()
    phase = script.split("record_phase model_cache_check", 1)[1]
    code = phase.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    target, draft = tmp_path / "target", tmp_path / "draft"
    for path in target, draft:
        path.mkdir()
        (path / "config.json").write_text("{}")
    paths = {MODEL: target, DRAFT: draft}

    def snapshot_download(*, repo_id, local_files_only):
        assert local_files_only
        return str(paths[repo_id])

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.errors",
        SimpleNamespace(LocalEntryNotFoundError=LookupError),
    )
    monkeypatch.setattr(sys, "argv", ["-", MODEL, "", str(tmp_path / "map")])
    monkeypatch.setenv("DRAFT_MODEL_ID", DRAFT)
    monkeypatch.setenv("TIER", "fast_sanity")
    monkeypatch.setenv("PPU_CI_RECIPE_NODES", "4")
    exec(code, {})  # Fast uses dummy weights.
    monkeypatch.setenv("TIER", "model_sanity")
    with pytest.raises(SystemExit, match="draft weights"):
        exec(code, {})
    (draft / "model.safetensors").write_bytes(b"weights")
    (target / "config.json").unlink()
    with pytest.raises(SystemExit, match="target configuration"):
        exec(code, {})
    (target / "config.json").write_text("{}")
    index = target / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}})
    )
    (target / "one.safetensors").write_bytes(b"weights")
    with pytest.raises(SystemExit, match="target weights"):
        exec(code, {})
    (target / "two.safetensors").write_bytes(b"weights")
    exec(code, {})
    paths[DRAFT] = target
    with pytest.raises(SystemExit, match="must be distinct"):
        exec(code, {})
    monkeypatch.delenv("DRAFT_MODEL_ID")
    index.write_text("{}")
    with pytest.raises(SystemExit, match="target weight index"):
        exec(code, {})
    index.write_text(json.dumps({"weight_map": {"a": "../draft/model.safetensors"}}))
    with pytest.raises(SystemExit, match="target weight index"):
        exec(code, {})
