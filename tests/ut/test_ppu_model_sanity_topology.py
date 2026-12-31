# SPDX-License-Identifier: Apache-2.0
"""Exercise Model Sanity topology and supervision without enrolling new policies."""

import signal
import threading
import time
from types import SimpleNamespace

import pytest

from scripts.ci import ppu_recipe as recipe
from scripts.ci import ppu_recipe_runner as runner

KIMI = "moonshotai/Kimi-K3.1-Pro"
DEEPSEEK = "deepseek-ai/DeepSeek-V4-Pro"


def _resolve(model, variant="default", preset="decode_ep", **kwargs):
    return recipe.resolve_recipe(
        recipe.DEFAULT_RECIPES_ROOT / f"{model}.yaml",
        tier="model_sanity",
        preset=preset,
        variant=variant,
        cache="enabled",
        base_env={},
        **kwargs,
    )


@pytest.mark.parametrize(
    ("model", "variant", "preset", "devices", "dp_starts"),
    [
        (KIMI, "default", "prefill", 8, (0, 0)),
        (KIMI, "default", "decode_ep", 8, (0, 1, 2, 3)),
        (KIMI, "w4a16", "prefill", 16, (0, 0)),
        (KIMI, "w4a16", "decode_ep", 16, (0, 0)),
        (DEEPSEEK, "default", "decode_ep", 8, (0, 8, 16, 24)),
        ("zai-org/GLM-5.3", "default", "decode_ep", 8, (0, 8, 16, 24)),
        ("Qwen/Qwen3.8-2.4T-A95B", "default", "decode_ep", 8, (0, 4, 8, 12)),
    ],
)
def test_distributed_model_sanity(model, variant, preset, devices, dp_starts):
    resolved = _resolve(model, variant, preset)
    nodes = len(dp_starts)
    assert resolved["ppu_count"] == nodes * devices
    reason = recipe.check_model_sanity_compatibility(
        resolved, max_devices=devices, base_env={}
    )
    assert reason is None
    assert recipe.check_single_node_sanity_compatibility(resolved)
    if variant == "w4a16":
        assert recipe.check_fast_sanity_compatibility(resolved)
        flags = resolved["flags"]
        assert flags[flags.index("--tensor-parallel-size") + 1] == (
            "8" if preset == "prefill" else "32"
        )
        assert ("--enable-expert-parallel" in flags) == (preset == "decode_ep")

    for rank, first_dp_rank in enumerate(dp_starts):
        argv, env = recipe.render_sanity_node(
            resolved, node_rank=rank, master_addr="primary", master_port=29345
        )
        assert argv[argv.index("--node-rank") + 1] == str(rank)
        assert argv[argv.index("--master-addr") + 1] == "primary"
        assert argv[argv.index("--master-port") + 1] == "29345"
        assert "--load-format" not in argv
        assert "--data-parallel-start-rank" not in argv
        assert ("--headless" in argv) == bool(rank)
        if rank:
            assert "--api-server-count" not in argv
        elif model == DEEPSEEK:
            assert argv[argv.index("--api-server-count") + 1] == "8"
        # TP/PP workers can share a DP replica. DP workers own disjoint slices.
        _, dp_ranks = recipe._eval_single_node_parallel_dp_and_frontend(
            recipe._parse_flag_entries(argv[3:]),
            env,
            topo_nodes=nodes,
            node_idx=rank,
            context=model,
            base_env={},
            topo_devices_per_node=devices,
        )
        assert dp_ranks[0] == first_dp_rank
    assert "{node_rank}" in resolved["flags"]


def test_model_sanity_allocation_guards():
    resolved = _resolve(KIMI)
    check = recipe.check_model_sanity_compatibility
    assert "hardware" in check(resolved, hardware="zhenwu_810e")
    assert "devices per node" in check(resolved, max_devices=4)
    assert "declared topology" in check(dict(resolved, ppu_count=8))
    assert "launch template" in check(dict(resolved, flags=[]))
    assert "real weights" in check(dict(resolved, dummy_weights=True))
    assert "full layers" in check(dict(resolved, layer_override=4))
    assert "internal load balancing" in check(
        dict(resolved, flags=[*resolved["flags"], "--data-parallel-hybrid-lb"])
    )
    for nodes, devices in ((3, 8), (2, 16), (4, 4), (2, None)):
        topo = dict(resolved["topology"], nodes=nodes, devices_per_node=devices)
        assert "layout" in check(dict(resolved, topology=topo), max_devices=32)


@pytest.mark.parametrize(
    ("master_port", "http_port"), [(13345, 9985), (13344, 9985), (29345, 13345)]
)
def test_dp_rpc_port_conflict(master_port, http_port):
    resolved = _resolve(DEEPSEEK, port=http_port)
    with pytest.raises(recipe.ValidationError, match="DP RPC port"):
        recipe.render_sanity_node(
            resolved, node_rank=0, master_addr="primary", master_port=master_port
        )


def test_single_node_missing_dataset_fails_before_launch(tmp_path, monkeypatch):
    monkeypatch.delenv("GSM8K_DATASET_PATH", raising=False)
    monkeypatch.setattr(
        runner,
        "_launch_resolved_server",
        lambda *_a, **_kw: pytest.fail("launched vLLM"),
    )
    with pytest.raises(OSError, match="GSM8K_DATASET_PATH"):
        runner.run_model_sanity(
            recipe_path=recipe.DEFAULT_RECIPES_ROOT / "zai-org/GLM-5.3.yaml",
            policy_path=recipe.DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml",
            results_dir=tmp_path,
            parser_mode="skip",
        )


@pytest.mark.parametrize(
    ("code", "timeout", "failure"),
    [
        (7, 10, "Primary server exited"),
        (None, 10, "worker 1 failed"),
        (None, 0, "evaluation timed out"),
    ],
)
def test_monitor_interrupts_blocked_evaluation(code, timeout, failure):
    previous = signal.getsignal(signal.SIGUSR1)
    proc = SimpleNamespace(poll=lambda: code, returncode=code)
    store = SimpleNamespace(check=lambda keys: keys == ["ms/failed/1"])
    cluster = runner.ModelSanityCluster(0, 2, "primary", 29500, store)
    with pytest.raises((TimeoutError, RuntimeError), match=failure):
        with cluster.monitor("ms", proc, timeout):
            try:
                time.sleep(5)
            except Exception:
                pytest.fail("request retry swallowed cluster failure")
            pytest.fail("blocked request completed")
    assert signal.getsignal(signal.SIGUSR1) is previous


def test_cancel_does_not_wait_for_stalled_health_check():
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def check(keys):
        entered.set()
        release.wait(10)
        finished.set()
        return True

    previous = signal.getsignal(signal.SIGUSR1)
    proc = SimpleNamespace(poll=lambda: None)
    cluster = runner.ModelSanityCluster(
        0, 2, "primary", 29500, SimpleNamespace(check=check)
    )
    try:
        with pytest.raises(SystemExit):
            with cluster.monitor("ms", proc, 60):
                assert entered.wait(3)
                raise SystemExit(143)
        assert not finished.is_set()
        assert signal.getsignal(signal.SIGUSR1) is previous
    finally:
        release.set()
        assert finished.wait(3)


def test_multinode_setup_counts_against_recipe_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("PPU_CI_RECIPE_NODES", "4")
    monkeypatch.setenv("SAIL_K8S_RECIPE_TIMEOUT_MINUTES", "5")
    monkeypatch.setenv("PPU_CI_RECIPE_SETUP_SECONDS", "200")
    with pytest.raises(TimeoutError, match="setup exhausted"):
        runner.run_model_sanity(
            recipe_path=recipe.DEFAULT_RECIPES_ROOT / "zai-org/GLM-5.3.yaml",
            policy_path=recipe.DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml",
            preset="decode_ep",
            results_dir=tmp_path,
            parser_mode="skip",
        )
