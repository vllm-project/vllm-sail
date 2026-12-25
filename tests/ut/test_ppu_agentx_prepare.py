# SPDX-License-Identifier: Apache-2.0
"""Verify the AgentX prepare step at the Actions API and output boundaries."""

import base64
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from scripts.ci import ppu_agentx_prepare

REPO = "vllm-project/vllm-sail"
ROOT = f"/repos/{REPO}"
NOW = datetime(2026, 12, 9, 15, 30, tzinfo=timezone.utc)
SAIL_SHA = "a" * 40
VLLM_SHA = "7f302bd2a97bb2d2ad904207a5729c855963070f"
RUNS = "/actions/workflows/nightly-wheels.yaml/runs"
WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github/workflows/ppu-agentx-weekly.yaml"
)


def nightly_run(run_id=42, **overrides):
    return {
        "id": run_id,
        "run_attempt": 2,
        "event": "schedule",
        "status": "completed",
        "conclusion": "success",
        "head_branch": "main",
        "head_sha": SAIL_SHA,
        "path": ".github/workflows/nightly-wheels.yaml",
        "repository": {"full_name": REPO},
        "head_repository": {"full_name": REPO},
        "created_at": "2026-12-09T13:00:00Z",
        **overrides,
    }


def wheel_routes(run_id=42):
    return {
        f"/actions/runs/{run_id}/attempts/2/jobs": {
            "jobs": [
                {
                    "name": "build / PPU wheel build",
                    "conclusion": "success",
                    "steps": [
                        {
                            "name": "Download native wheel donor 1",
                            "conclusion": "skipped",
                        },
                        {
                            "name": "Verify checked-out revision",
                            "conclusion": "success",
                        },
                        {"name": "Build or repackage wheels", "conclusion": "success"},
                        {
                            "name": "Upload wheels",
                            "conclusion": "success",
                            "started_at": "2026-12-09T13:09:30Z",
                            "completed_at": "2026-12-09T13:10:00Z",
                        },
                    ],
                }
            ],
        },
        f"/actions/runs/{run_id}/artifacts": {
            "artifacts": [
                {
                    "id": 72,
                    "name": f"ppu-wheels-{run_id}",
                    "expired": False,
                    "created_at": "2026-12-09T13:09:45Z",
                }
            ]
        },
        "/contents/.github/vllm-main-verified.commit": {
            "type": "file",
            "encoding": "base64",
            "content": base64.encodebytes(f"{VLLM_SHA}\n".encode()).decode(),
        },
    }


def prepare(tmp_path, routes, *, run_id=""):
    def request(method, path, data, params):
        assert method == "GET"
        assert path.startswith(ROOT)
        return routes[path.removeprefix(ROOT)]

    github = Mock(request=Mock(side_effect=request))
    output = tmp_path / "output"
    env = {
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_RUN_ID": "99",
        "DEFAULT_BRANCH": "main",
        "GITHUB_OUTPUT": str(output),
        "WHEELS_RUN_ID": run_id,
    }
    ppu_agentx_prepare.main(env=env, github=github, now=NOW)
    return dict(line.split("=", 1) for line in output.read_text().splitlines()), github


def test_prepare_pins_artifact_and_reads_upstream_pin_at_wheel_source(tmp_path):
    outputs, github = prepare(
        tmp_path, {RUNS: {"workflow_runs": [nightly_run()]}, **wheel_routes()}
    )

    assert outputs == {
        "wheels_run_id": "42",
        "wheels_artifact_id": "72",
        "sail_sha": SAIL_SHA,
        "vllm_sha": VLLM_SHA,
    }
    github.request.assert_any_call(
        "GET",
        f"{ROOT}/contents/.github/vllm-main-verified.commit",
        None,
        {"ref": SAIL_SHA},
    )


def test_prepare_skips_failed_stale_and_manually_dispatched_builds(tmp_path):
    runs = [
        nightly_run(46, conclusion="failure"),
        nightly_run(45, created_at="2026-12-08T15:29:59Z"),
        nightly_run(44, event="workflow_dispatch"),
        nightly_run(43, head_repository={"full_name": "some-fork/vllm-sail"}),
        nightly_run(47, created_at=None),
        nightly_run(48, created_at="invalid"),
        nightly_run(49, created_at="2026-12-09T13:00:00"),
        nightly_run(50, created_at="2026-12-08T15:30:00Z"),
        nightly_run(51, created_at="2026-12-09T15:30:01Z"),
        nightly_run(),
    ]
    outputs, _ = prepare(tmp_path, {RUNS: {"workflow_runs": runs}, **wheel_routes()})
    assert outputs["wheels_run_id"] == "42"


def test_prepare_can_use_a_nightly_run_that_finishes_while_preflight_is_queued(
    tmp_path,
):
    outputs, _ = prepare(
        tmp_path,
        {RUNS: {"workflow_runs": [nightly_run(100)]}, **wheel_routes(100)},
    )
    assert outputs["wheels_run_id"] == "100"


@pytest.mark.parametrize("invalid", ["upload_failed", "expired", "previous_attempt"])
def test_prepare_requires_a_live_artifact_from_the_successful_upload(tmp_path, invalid):
    routes = wheel_routes()
    upload = routes["/actions/runs/42/attempts/2/jobs"]["jobs"][0]["steps"][-1]
    artifact = routes["/actions/runs/42/artifacts"]["artifacts"][0]
    if invalid == "upload_failed":
        upload["conclusion"] = "failure"
    elif invalid == "expired":
        artifact["expired"] = True
    else:
        artifact["created_at"] = "2026-12-09T13:09:29Z"
    routes[RUNS] = {"workflow_runs": [nightly_run()]}

    with pytest.raises(ValueError, match="No verified.*past 24 hours"):
        prepare(tmp_path, routes)
    assert not (tmp_path / "output").exists()


def test_prepare_explicit_run_can_replay_an_older_scheduled_build(tmp_path):
    run = nightly_run(created_at="2026-12-01T13:00:00Z")
    routes = {"/actions/runs/42": run, **wheel_routes()}

    with pytest.raises(ValueError, match="No verified.*past 24 hours"):
        prepare(tmp_path, {RUNS: {"workflow_runs": [run]}})
    outputs, _ = prepare(tmp_path, routes, run_id="42")
    assert outputs["wheels_artifact_id"] == "72"


def test_prepare_explicit_run_rejects_a_manual_wheel_build(tmp_path):
    run = nightly_run(event="workflow_dispatch")
    with pytest.raises(ValueError, match="No verified.*run 42"):
        prepare(tmp_path, {"/actions/runs/42": run}, run_id="42")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("run_id", ["0", "001", "１２３", "42/attempts/2", "1" * 21])
def test_prepare_rejects_invalid_manual_run_id_before_api_calls(tmp_path, run_id):
    with pytest.raises(ValueError, match="must be a positive GitHub Actions run ID"):
        prepare(tmp_path, {}, run_id=run_id)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("content", [None, "!!!!", "/w==", "YWJj", "YQ==extra"])
def test_prepare_rejects_invalid_upstream_pin(tmp_path, content):
    routes = {RUNS: {"workflow_runs": [nightly_run()]}, **wheel_routes()}
    routes["/contents/.github/vllm-main-verified.commit"]["content"] = content

    with pytest.raises(ValueError, match="invalid upstream vLLM pin"):
        prepare(tmp_path, routes)
    assert not (tmp_path / "output").exists()


def test_weekly_workflow_verifies_the_pinned_artifact_on_main():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert workflow[True]["schedule"] == [{"cron": "37 15 * * 1"}]
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    assert workflow["cache-mode"] == "none"
    job = workflow["jobs"]["prepare"]
    assert job["if"] == (
        "github.repository == 'vllm-project/vllm-sail' && github.ref == 'refs/heads/main'"
    )
    download = next(
        step["with"]
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    )
    assert download["run-id"] == "${{ steps.wheels.outputs.wheels_run_id }}"
    assert download["artifact-ids"] == "${{ steps.wheels.outputs.wheels_artifact_id }}"
    verify = job["steps"][-1]
    assert verify["env"]["SAIL_SHA"] == "${{ steps.wheels.outputs.sail_sha }}"
    assert verify["env"]["VLLM_SHA"] == "${{ steps.wheels.outputs.vllm_sha }}"
    assert (
        '--sail-commit "$SAIL_SHA" --vllm-commit "$VLLM_SHA" --require-recipes'
        in (verify["run"])
    )
