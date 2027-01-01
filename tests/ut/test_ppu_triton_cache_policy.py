# SPDX-License-Identifier: Apache-2.0
import os

import pytest

from scripts.ci import ppu_ci_images as images
from scripts.ci.ppu_triton_cache_policy import cache_mode
from tests.ut.test_ppu_ci_workflows import (
    NIGHTLY_BOT,
    NIGHTLY_BOT_ID,
    ROOT,
    expression,
    find_step,
    run_shell,
    workflow,
)

SHA = "a" * 40
REF = "vllm-project/vllm-sail/.github/workflows/"


@pytest.fixture
def writer():
    return {
        "GITHUB_REPOSITORY": "vllm-project/vllm-sail",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_WORKFLOW_REF": REF + "ppu-accuracy-nightly.yaml@refs/heads/main",
        "GITHUB_SHA": SHA,
        "GITHUB_WORKFLOW_SHA": SHA,
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_ACTOR": NIGHTLY_BOT,
        "GITHUB_TRIGGERING_ACTOR": NIGHTLY_BOT,
        "GITHUB_ACTOR_ID": NIGHTLY_BOT_ID,
        "GITHUB_RUN_ID": "10",
        "REQUEST_WRITE": "true",
        "PR_CANDIDATE": "false",
        "PR_MODE": "false",
        "SKIP_WHEEL_BUILD": "false",
        "SOURCE_SHA": SHA,
        "WHEEL_SHA": SHA,
        "BUILD_RUN_ID": "10",
        "VLLM_REF_OVERRIDE": "",
        "RUNTIME_IMAGE": images.locked_recipe_image(
            images.load_ci_images()["runtime_image"]
        ),
        "HARDWARE": "zhenwu_m890",
        "PPU_TRITON_NIGHTLY_WRITERS": "zhenwu_m890",
    }


def test_nightly_triggers_and_opt_in(writer):
    assert cache_mode(writer) == "shared"
    writer.update(
        GITHUB_ACTOR="maintainer",
        GITHUB_TRIGGERING_ACTOR="maintainer",
        GITHUB_ACTOR_ID="123",
    )
    assert cache_mode(writer) == "off"
    assert cache_mode(dict(writer, GITHUB_EVENT_NAME="schedule")) == "shared"
    writer.update(DISPATCH_USER="maintainer", HARDWARE="zhenwu_810e")
    assert cache_mode(writer) == "off"
    writer.update(PPU_TRITON_NIGHTLY_WRITERS="zhenwu_m890,zhenwu_810e")
    assert cache_mode(writer) == "shared"


def test_writer_requires_complete_provenance(writer):
    for key in writer:
        assert cache_mode({k: v for k, v in writer.items() if k != key}) == "off", key
    for key, value in {
        "PPU_TRITON_NIGHTLY_WRITERS": "*,zhenwu_m890",
        "REQUEST_WRITE": "false",
        "PR_MODE": "true",
        "PR_CANDIDATE": "true",
        "GITHUB_REPOSITORY": "other/vllm-sail",
        "GITHUB_REF": "refs/heads/Main",
        "GITHUB_WORKFLOW_REF": REF + "upstream-canary.yaml@refs/heads/main",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_ACTOR_ID": "1",
        "GITHUB_TRIGGERING_ACTOR": "someone-else",
        "GITHUB_WORKFLOW_SHA": "b" * 40,
        "SOURCE_SHA": "b" * 40,
        "WHEEL_SHA": "b" * 40,
        "BUILD_RUN_ID": "11",
        "SKIP_WHEEL_BUILD": "true",
        "VLLM_REF_OVERRIDE": SHA,
        "RUNTIME_IMAGE": "registry.example/other@sha256:" + "d" * 64,
    }.items():
        assert cache_mode({**writer, key: value}) == "off", key
    writer.update(GITHUB_ACTOR="other[bot]", GITHUB_TRIGGERING_ACTOR="other[bot]")
    assert cache_mode(writer) == "off"


def test_offline_image_approval(writer, monkeypatch):
    repo = "registry.example/ci/runtime"
    pin = repo + "@sha256:" + "c" * 64
    config = {"runtime_image": pin}
    monkeypatch.setattr(images, "load_ci_images", lambda: config)
    monkeypatch.setattr(
        images,
        "resolve_manifest_digest",
        lambda *_: pytest.fail("unexpected registry request"),
    )
    assert cache_mode(dict(writer, RUNTIME_IMAGE=pin)) == "shared"
    assert cache_mode(dict(writer, RUNTIME_IMAGE=repo + "@sha256:" + "d" * 64)) == "off"
    config["runtime_image"] = repo + ":latest"
    assert cache_mode(dict(writer, RUNTIME_IMAGE=pin)) == "off"


def test_recipe_cache_mode_precedes_candidate_checkout(writer, tmp_path):
    nightly = workflow("ppu-accuracy-nightly.yaml")["jobs"]
    for job in ("recipe-model-sanity", "recipe-model-sanity-810e", "recipe-light-perf"):
        request = nightly[job]["with"]["request_triton_write"]
        ctx = {
            "needs.build.result": "success",
            "needs.select.outputs.target_sha": SHA,
            "github.sha": SHA,
        }
        assert expression(request, ctx)
        assert not expression(request, {**ctx, "needs.build.result": "skipped"})
        assert not expression(request, {**ctx, "github.sha": "b" * 40})

    leaf = workflow("_ppu-recipe-model-sanity.yaml")
    assert (
        leaf[True]["workflow_call"]["inputs"]["request_triton_write"]["default"]
        is False
    )
    steps = leaf["jobs"]["sanity"]["steps"]
    policy = find_step(steps, id="triton-cache")
    mounts = find_step(steps, id="mounts")
    worker = find_step(steps, id="recipe")
    assert (
        steps.index(find_step(steps, id="runtime-image"))
        < steps.index(policy)
        < steps.index(mounts)
    )
    assert steps.index(mounts) < steps.index(
        find_step(steps, name="Check out vLLM SAIL")
    )
    assert policy["env"]["RUNTIME_IMAGE"] == worker["with"]["image"]
    assert policy["env"]["PR_CANDIDATE"] == mounts["env"]["PR_CANDIDATE"]
    for step in (mounts, worker):
        assert (
            step["env"]["PPU_CI_TRITON_CACHE_MODE"]
            == "${{ steps.triton-cache.outputs.mode }}"
        )

    output = tmp_path / "github-output"
    run_shell(
        policy["run"],
        env={**os.environ, **writer, "TRUSTED_DIR": str(ROOT)},
        output=output,
        check=True,
    )
    assert output.read_text() == "mode=shared\n"


def test_pr_nightly_is_read_only_despite_non_pr_wheels(writer):
    writer.update(
        GITHUB_WORKFLOW_REF=REF + "ppu-pr-nightly.yaml@refs/heads/main",
        PR_CANDIDATE="true",
        REQUEST_WRITE="false",
    )
    assert cache_mode(writer) == "off"
    writer["PPU_TRITON_PR_NIGHTLY_READERS"] = "zhenwu_m890"
    assert cache_mode(writer) == "seed"
    assert cache_mode(dict(writer, REQUEST_WRITE="true")) == "off"


@pytest.mark.parametrize("event", ["workflow_dispatch", "pull_request"])
def test_fast_sanity_and_preview_readers_are_opt_in_per_topology(event):
    steps = workflow("_ppu-recipe-fast-sanity.yaml")["jobs"]["sanity"]["steps"]
    policy = find_step(steps, id="triton-cache")
    worker = find_step(steps, id="recipe")
    mounts = find_step(steps, id="mounts")
    ctx = {
        "github.event_name": event,
        "inputs.pr_mode": True,
        "vars.PPU_TRITON_FAST_READERS": "",
        "vars.PPU_TRITON_MULTINODE_READERS": "",
    }
    assert not expression(policy["if"], ctx)
    for readers in (
        "vars.PPU_TRITON_FAST_READERS",
        "vars.PPU_TRITON_MULTINODE_READERS",
    ):
        assert expression(policy["if"], {**ctx, readers: "zhenwu_m890"})
        assert not expression(
            policy["if"], {**ctx, readers: "zhenwu_m890", "inputs.pr_mode": False}
        )
    assert steps.index(find_step(steps, id="verify-trusted")) < steps.index(policy)
    assert steps.index(policy) < steps.index(mounts)
    assert policy["env"]["TRUSTED_DIR"] == mounts["env"]["TRUSTED_DIR"]
    assert policy["env"]["NODES"] == worker["env"]["PPU_CI_RECIPE_NODES"]
    assert policy["env"]["HARDWARE"] == worker["env"]["PPU_CI_RECIPE_HARDWARE"]
    for step in (worker, mounts):
        assert (
            step["env"]["PPU_CI_TRITON_CACHE_MODE"]
            == "${{ steps.triton-cache.outputs.mode || 'off' }}"
        )
    env = {
        "FAST_SANITY": "true",
        "GITHUB_EVENT_NAME": event,
        "PR_MODE": "true",
        "HARDWARE": "zhenwu_m890",
        "NODES": "1",
        "VLLM_REF_OVERRIDE": "",
        "PPU_TRITON_NIGHTLY_WRITERS": "zhenwu_m890",
    }
    assert cache_mode(env) == "off"
    env["PPU_TRITON_FAST_READERS"] = "zhenwu_m890"
    assert cache_mode(env) == "seed"
    assert cache_mode(dict(env, PR_MODE="false")) == "off"
    assert cache_mode(dict(env, VLLM_REF_OVERRIDE=SHA)) == "off"
    assert cache_mode(dict(env, HARDWARE="zhenwu_810e")) == "off"
    assert cache_mode(dict(env, NODES="4")) == "off"
    env["PPU_TRITON_MULTINODE_READERS"] = "zhenwu_m890"
    assert cache_mode(dict(env, NODES="4")) == "seed"
    assert cache_mode(dict(env, NODES="0")) == "off"
