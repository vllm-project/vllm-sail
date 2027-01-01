# SPDX-License-Identifier: Apache-2.0
"""Authorize Recipe Triton mounts on the runner, before staging candidate code."""

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

if __package__:
    from . import ppu_ci_images as images
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ppu_ci_images as images

REPO = "vllm-project/vllm-sail"
MAIN = "refs/heads/main"
WORKFLOWS = f"{REPO}/.github/workflows"
BOARDS = {"zhenwu_m890", "zhenwu_810e"}


def _enabled(hardware: str, boards: str) -> bool:
    enabled = set(boards.split(","))
    return enabled <= BOARDS and hardware in enabled


def _trusted_trigger(env: Mapping[str, str]) -> bool:
    actor = env.get("GITHUB_ACTOR")
    if not actor or actor != env.get("GITHUB_TRIGGERING_ACTOR"):
        return False
    if env.get("GITHUB_EVENT_NAME") == "schedule":
        return True
    if env.get("GITHUB_EVENT_NAME") != "workflow_dispatch":
        return False
    if actor.endswith("[bot]"):
        return (
            actor == "t-head-pr-security-bot[bot]"
            and env.get("GITHUB_ACTOR_ID") == "339566145"
        )
    # GitHub authorizes manual dispatch. Require a human sender matching
    # the actor, including for manual Light Perf baseline collection.
    return actor == env.get("DISPATCH_USER")


def cache_mode(env: Mapping[str, str]) -> str:
    hardware = env.get("HARDWARE", "")
    workflow = env.get("GITHUB_WORKFLOW_REF")
    if env.get("FAST_SANITY") == "true":
        # Includes Preview. Multi-node seeding has a separate startup budget.
        if env.get("PR_MODE") != "true" or env.get("VLLM_REF_OVERRIDE") != "":
            return "off"
        nodes = env.get("NODES")
        if nodes == "1":
            readers = env.get("PPU_TRITON_FAST_READERS", "")
        elif hardware == "zhenwu_m890" and nodes in {"2", "3", "4"}:
            readers = env.get("PPU_TRITON_MULTINODE_READERS", "")
        else:
            return "off"
        return "seed" if _enabled(hardware, readers) else "off"

    # PR Nightly uses non-PR wheel verification but still runs candidate code.
    if env.get("PR_CANDIDATE") == "true":
        if (
            env.get("REQUEST_WRITE") == "false"
            and workflow == f"{WORKFLOWS}/ppu-pr-nightly.yaml@{MAIN}"
            and _enabled(hardware, env.get("PPU_TRITON_PR_NIGHTLY_READERS", ""))
        ):
            return "seed"
        return "off"

    sha = env.get("GITHUB_SHA", "")
    run = env.get("GITHUB_RUN_ID", "")
    if not (
        _enabled(hardware, env.get("PPU_TRITON_NIGHTLY_WRITERS", ""))
        and env.get("REQUEST_WRITE") == "true"
        and env.get("PR_CANDIDATE") == env.get("PR_MODE") == "false"
        and env.get("GITHUB_REPOSITORY") == REPO
        and env.get("GITHUB_REF") == MAIN
        and workflow == f"{WORKFLOWS}/ppu-accuracy-nightly.yaml@{MAIN}"
        and _trusted_trigger(env)
        and re.fullmatch("[0-9a-f]{40}", sha)
        and env.get("GITHUB_WORKFLOW_SHA") == sha
        and env.get("SOURCE_SHA") == sha
        and env.get("WHEEL_SHA") == sha
        and run.isdecimal()
        and env.get("BUILD_RUN_ID") == run
        and env.get("SKIP_WHEEL_BUILD") == "false"
        and env.get("VLLM_REF_OVERRIDE") == ""
    ):
        return "off"
    # Accept an explicit bot-supplied digest only if it pins the same image.
    # Never turn a cache policy check into another registry request.
    try:
        approved = images.locked_recipe_image(images.load_ci_images()["runtime_image"])
    except (OSError, ValueError):
        return "off"
    return "shared" if approved and approved == env.get("RUNTIME_IMAGE") else "off"


if __name__ == "__main__":
    print("mode=" + cache_mode(os.environ))
