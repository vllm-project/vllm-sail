# SPDX-License-Identifier: Apache-2.0
"""Pin the scheduled main-branch wheel bundle for the weekly AgentX preflight."""

import base64
import os
import re
from datetime import datetime, timedelta, timezone

from scripts.ci.ppu_ci_command import Controller, GitHub
from scripts.ci.ppu_wheel_donors import (
    NIGHTLY_WHEELS,
    built_artifact,
    eligible_run,
    load_event,
    valid_sha,
)

UPSTREAM_PIN = ".github/vllm-main-verified.commit"


def select_wheels(controller, run_id, now):
    if run_id is not None:
        run = controller.api("GET", f"/actions/runs/{run_id}")
        runs = [run] if run.get("id") == run_id else []
    else:
        runs = controller.pages(
            f"/actions/workflows/{NIGHTLY_WHEELS}/runs",
            "workflow_runs",
            limit=1,
            page_size=10,
            branch="main",
            event="schedule",
            status="success",
        )
    for run in runs:
        # A manual Nightly workflow on main can build a different source branch.
        # Only scheduled Nightly runs guarantee that head_sha is the build SHA.
        if (
            run.get("event") != "schedule"
            or run.get("head_branch") != "main"
            or run.get("path") != f".github/workflows/{NIGHTLY_WHEELS}"
            or run.get("conclusion") != "success"
            or not eligible_run(controller, run, require_earlier_run=False)
        ):
            continue
        if run_id is None:
            raw_created = run.get("created_at")
            if not isinstance(raw_created, str):
                continue
            try:
                created = datetime.fromisoformat(raw_created.replace("Z", "+00:00"))
            except ValueError:
                continue
            if created.tzinfo is None or not (
                timedelta(0) <= now - created < timedelta(hours=24)
            ):
                continue
        if donor := built_artifact(controller, run, run["head_sha"], historical=False):
            return donor
    if run_id is not None:
        raise ValueError(f"No verified scheduled main wheel artifact for run {run_id}")
    raise ValueError("No verified scheduled main wheel artifact from the past 24 hours")


def main(env=None, github=None, now=None):
    env = os.environ if env is None else env
    run_id = env.get("WHEELS_RUN_ID", "").strip()
    if run_id and not re.fullmatch(r"[1-9][0-9]{0,19}", run_id):
        raise ValueError("wheels_run_id must be a positive GitHub Actions run ID")
    github = github or GitHub(
        env["GITHUB_TOKEN"], env.get("GITHUB_API_URL", "https://api.github.com")
    )
    controller = Controller(github, load_event(env), env)
    donor = select_wheels(
        controller, int(run_id) if run_id else None, now or datetime.now(timezone.utc)
    )
    pin = controller.api(
        "GET", f"/contents/{UPSTREAM_PIN}", params={"ref": donor.source}
    )
    if pin.get("type") != "file" or pin.get("encoding") != "base64":
        raise ValueError("Nightly wheel source is missing the upstream vLLM pin")
    content = pin.get("content")
    if not isinstance(content, str):
        raise ValueError("Nightly wheel source has an invalid upstream vLLM pin")
    try:
        vllm_sha = (
            base64.b64decode(content.replace("\n", ""), validate=True)
            .decode("ascii")
            .strip()
        )
    except ValueError as exc:
        raise ValueError(
            "Nightly wheel source has an invalid upstream vLLM pin"
        ) from exc
    if not valid_sha(vllm_sha):
        raise ValueError("Nightly wheel source has an invalid upstream vLLM pin")
    with open(env["GITHUB_OUTPUT"], "a") as output:
        output.write(
            f"wheels_run_id={donor.run_id}\nwheels_artifact_id={donor.artifact_id}\n"
            f"sail_sha={donor.source}\nvllm_sha={vllm_sha}\n"
        )


if __name__ == "__main__":
    main()
