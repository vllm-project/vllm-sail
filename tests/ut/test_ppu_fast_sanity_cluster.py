# SPDX-License-Identifier: Apache-2.0
"""Exercise distributed startup, retry and failure without torch or devices."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import yaml

from scripts.ci import ppu_recipe_runner as runner


class Store:
    """The blocking subset of TCPStore used by the runner."""

    def __init__(self):
        self.values = {}
        self.cv = threading.Condition()

    def set(self, key, value):
        with self.cv:
            self.values[key] = value
            self.cv.notify_all()

    def check(self, keys):
        with self.cv:
            return all(k in self.values for k in keys)

    def wait(self, keys):
        with self.cv:
            assert self.cv.wait_for(lambda: self.check(keys), timeout=10), keys

    def get(self, key):
        self.wait([key])
        return self.values[key]


@pytest.mark.parametrize(
    "bad",
    [
        {"NNODES": "3"},
        {"NODE_RANK": "2"},
        {"NPROC_PER_NODE": "16"},
        {"MASTER_ADDR": ""},
        {"MASTER_PORT": "65535"},
        {"MASTER_PORT": "9984"},
        {"MASTER_PORT": "29549"},
    ],
)
def test_reject_inconsistent_allocation(monkeypatch, bad):
    env = dict(
        NNODES="2",
        NODE_RANK="1",
        NPROC_PER_NODE="8",
        MASTER_ADDR="worker-0",
        MASTER_PORT="29500",
    )
    for key, val in (env | bad).items():
        monkeypatch.setenv(key, val)
    with pytest.raises(ValueError, match="allocation"):
        runner.FastSanityCluster.connect({"nodes": 2, "devices_per_node": 8}, 9985)


@pytest.mark.parametrize(
    ("preset", "nodes", "scenario"),
    [
        ("prefill", 2, "retry"),
        ("decode_ep", 4, "pass"),
        ("prefill", 2, "crash"),
        ("prefill", 2, "late_crash"),
    ],
)
def test_distributed_fast_sanity(tmp_path, monkeypatch, preset, nodes, scenario):
    recipe = "recipes/models/moonshotai/Kimi-K3.1-Pro.yaml"
    policy = tmp_path / "kimi.yaml"
    policy.write_text(
        yaml.safe_dump(
            {
                "schema_version": "ppu-test-policy/v1",
                "model_id": "moonshotai/Kimi-K3.1-Pro",
                "hardware": "zhenwu_m890",
                "recipe": recipe,
                "tiers": {
                    "fast_sanity": {
                        "dummy_weights": True,
                        "cache": "enabled",
                        "preset": preset,
                        "probe": {"prompt": "hello", "max_tokens": 4},
                    }
                },
            }
        )
    )
    store = Store()
    local = threading.local()
    launches, stops, probes, inferred = [], [], [], []
    monkeypatch.setattr(
        runner, "validate_paths", lambda *a, **kw: {"parser_checked": False}
    )
    monkeypatch.setattr(runner, "resolve_local_checkpoint_dir", lambda *a, **kw: None)
    monkeypatch.setenv("WORLD_SIZE", str(nodes))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("PPU_CI_RECIPE_NODES", str(nodes))

    def connect(topo, port):
        assert topo["nodes"] == nodes
        return runner.FastSanityCluster(local.rank, nodes, "127.0.0.1", 29500, store)

    def infer(*args, **kw):
        inferred.append(local.rank)
        return {"layer_override": 4}

    def launch(argv, *, stdout, env, **kwargs):
        rank = local.rank
        name = argv[argv.index("--served-model-name") + 1]
        assert argv[argv.index("--node-rank") + 1] == str(rank)
        assert argv[argv.index("--master-port") + 1] == "29500"
        assert ("--headless" in argv) == bool(rank)
        assert not {"WORLD_SIZE", "RANK"}.intersection(env)
        if "fast_full" in name:
            assert len(stops) >= nodes
        stdout.write(f"node {rank} log\n")
        launches.append((rank, name))
        code = (
            7
            if rank
            and (
                scenario == "crash"
                or (scenario == "late_crash" and "fast_full" in name)
            )
            else None
        )
        return SimpleNamespace(poll=lambda: code, returncode=code)

    def probe(*, port, served_name, probe):
        probes.append((local.rank, port))
        if scenario == "retry" and port == 9985:
            raise RuntimeError("retry full layers")
        return {"status": "pass", "elapsed_s": 0.01}

    monkeypatch.setattr(runner.FastSanityCluster, "connect", connect)
    monkeypatch.setattr(runner, "infer_fast_sanity_layer_override", infer)
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    monkeypatch.setattr(
        runner, "_stop_server", lambda *a, **kw: stops.append(local.rank)
    )
    monkeypatch.setattr(runner, "_wait_server_ready", lambda *a, **kw: 0.01)
    monkeypatch.setattr(runner, "_send_chat_probe", probe)

    def run(rank):
        local.rank = rank
        return runner.run_fast_sanity(
            recipe_path=runner.REPO_ROOT / recipe,
            policy_path=policy,
            results_dir=tmp_path / str(rank),
            layer_mode="both" if scenario == "late_crash" else "auto",
            ready_timeout=10,
            max_devices=8,
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        results = list(pool.map(run, range(nodes)))
    assert inferred == [0]
    assert probes == (
        [(0, 9985), (0, 9986)] if scenario in {"retry", "late_crash"} else [(0, 9985)]
    )
    assert len(launches) == len(stops) == nodes * len(probes)
    assert len({name for _, name in launches}) == len(probes)
    assert list(tmp_path.glob("*/summary.json")) == [tmp_path / "0/summary.json"]
    summary = json.loads((tmp_path / "0/summary.json").read_text())
    assert all(res["attempts"] == summary["attempts"] for res in results)
    assert summary["status"] == ("fail" if scenario.endswith("crash") else "pass")
    if scenario.endswith("crash"):
        assert "worker 1" in summary["attempts"][-1]["error"]
    log = (tmp_path / "0/vllm_serve_fast_2l.log").read_text()
    for rank in range(nodes):
        assert f"node {rank} log" in log


def test_missing_heartbeat_fails_readiness(monkeypatch):
    cluster = runner.FastSanityCluster(0, 2, "primary", 29500, Store())
    monkeypatch.setattr("ppu_fast_sanity_cluster.SYNC_TIMEOUT", 0)
    cluster.check_workers("first")
    with pytest.raises(RuntimeError, match="Lost Fast Sanity worker 1"):
        cluster.check_workers("first")
