# SPDX-License-Identifier: Apache-2.0
"""Read-only model cache diagnosis for the temporary mount preview."""

import os
import re
import stat
from pathlib import Path


def check_snapshot(dataset, model_id):
    dataset = dataset.resolve()
    cache = dataset / "hf_cache" / "hub"
    repo = cache / ("models--" + model_id.replace("/", "--"))
    ref = repo / "refs" / "main"
    try:
        if not ref.resolve().is_relative_to(cache):
            return "revision_ref_outside_cache", None
        if not stat.S_ISREG(ref.stat().st_mode):
            return "revision_ref_unreadable_or_missing", None
        with ref.open("rb") as stream:
            revision = stream.readline(42).removesuffix(b"\n")
    except (OSError, RuntimeError):
        return "revision_ref_unreadable_or_missing", None
    if not re.fullmatch(rb"[0-9a-f]{40}|local-ci-[0-9]{8}", revision):
        return "revision_format_invalid", None
    try:
        snapshot = (repo / "snapshots" / revision.decode("ascii")).resolve()
        if not snapshot.is_relative_to(dataset):
            return "snapshot_target_outside_dataset", None
        if snapshot.is_dir():
            if revision.startswith(b"local-ci-"):
                return "local_ci_snapshot_reachable", snapshot
            return "snapshot_reachable", snapshot
    except (OSError, RuntimeError):
        pass
    return "snapshot_target_missing_or_unreachable", None


def check_hub(dataset, model_id, manual_result, snapshot):
    if manual_result not in (
        "local_ci_snapshot_reachable",
        "snapshot_reachable",
        "snapshot_target_missing_or_unreachable",
        "revision_ref_unreadable_or_missing",
    ):
        return "hf_comparison_skipped_for_unsafe_layout"

    # Match the serving worker's cache environment. Compare only within the
    # same cache used by the probe and never query a different hub directory.
    os.environ["HF_HOME"] = os.environ.get("PPU_CI_HF_HOME") or str(
        Path(os.environ.get("PPU_CI_DATASET_ROOT") or dataset) / "hf_cache"
    )
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    try:
        from huggingface_hub import constants, snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:
        return "hf_resolver_unavailable"
    if Path(os.path.abspath(constants.HF_HUB_CACHE)) != dataset / "hf_cache" / "hub":
        return "hf_worker_cache_differs"
    try:
        resolved = snapshot_download(repo_id=model_id, local_files_only=True)
        if snapshot is not None and Path(resolved).resolve() == snapshot:
            return "hf_resolver_matches_probe"
        return "hf_resolver_found_different_result"
    except LocalEntryNotFoundError:
        return "hf_local_entry_not_found"
    except Exception:
        return "hf_resolver_error"


def main():
    dataset = Path("/nas_aisw/datasets")
    model_id = os.environ.get("MODEL_ID", "")
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+", model_id)
        or ".." in model_id
    ):
        print("PPU_PREVIEW_SNAPSHOT_CHECK=model_id_invalid")
        return
    result, snapshot = check_snapshot(dataset, model_id)
    print(f"PPU_PREVIEW_SNAPSHOT_CHECK={result}")
    print(f"PPU_PREVIEW_HF_CHECK={check_hub(dataset, model_id, result, snapshot)}")


if __name__ == "__main__":
    main()
