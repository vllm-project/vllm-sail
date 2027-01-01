# SPDX-License-Identifier: Apache-2.0
"""Exercise distributed startup, retry and failure without torch or devices."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import yaml

from scripts.ci import ppu_recipe_runner as runner
from tests.e2e.models import _accuracy_gate as gate


class Store:
    """The blocking subset of TCPStore used by the runner."""

    def __init__(self):
        self.values = {}
        self.cv = threading.Condition()
        self.shutdown_timeouts = []

    def set(self, key, value):
        with self.cv:
            self.values[key] = value
            self.cv.notify_all()

    def check(self, keys):
        with self.cv:
            return all(k in self.values for k in keys)

    def wait(self, keys, timeout=None):
        with self.cv:
            if timeout is not None and keys[0].endswith("/shutdown"):
                self.shutdown_timeouts.append(timeout.total_seconds())
            assert self.cv.wait_for(lambda: self.check(keys), timeout=10), keys

    def get(self, key):
        self.wait([key])
        return self.values[key]


class BoundedStore(Store):
    def wait(self, keys, timeout=None):
        if not self.check(keys):
            raise RuntimeError(f"Socket Timeout at 192.0.2.1 waiting for {keys}")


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


def _kimi_policy(tmp_path, preset):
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
    return runner.REPO_ROOT / recipe, policy


@pytest.mark.parametrize(
    ("preset", "nodes", "scenario", "mode"),
    [
        ("prefill", 2, "retry", "auto"),
        ("decode_ep", 4, "pass", "auto"),
        ("prefill", 2, "crash", "auto"),
        ("prefill", 2, "late_crash", "both"),
        ("prefill", 2, "recover", "auto"),
        ("prefill", 2, "recover", "both"),
        ("prefill", 2, "stream_pass_worker_exit", "auto"),
    ],
)
def test_distributed_fast_sanity(tmp_path, monkeypatch, preset, nodes, scenario, mode):
    recipe, policy = _kimi_policy(tmp_path, preset)
    if scenario == "stream_pass_worker_exit":
        doc = yaml.safe_load(policy.read_text())
        doc["tiers"]["fast_sanity"]["probe"]["stream"] = {"max_tokens": 16}
        policy.write_text(yaml.safe_dump(doc))
        monkeypatch.setattr(
            runner,
            "_send_stream_chat_probe",
            lambda **kw: {"status": "pass", "elapsed_s": 0.01},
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
            assert set(stops) == set(range(nodes))
        stdout.write(f"node {rank} log\n")
        launches.append((rank, name))
        code = (
            7
            if rank
            and (
                scenario == "crash"
                or (
                    scenario in {"recover", "stream_pass_worker_exit"}
                    and "fast_2l" in name
                )
                or (scenario == "late_crash" and "fast_full" in name)
            )
            else None
        )
        return SimpleNamespace(poll=lambda: code, returncode=code)

    def probe(*, port, served_name, probe):
        probes.append((local.rank, port))
        if scenario in {"retry", "recover"} and port == 9985:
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
            recipe_path=recipe,
            policy_path=policy,
            results_dir=tmp_path / str(rank),
            layer_mode=mode,
            ready_timeout=10,
            max_devices=8,
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        results = list(pool.map(run, range(nodes)))
    assert inferred == [0]
    assert probes == ([(0, 9985)] if scenario == "pass" else [(0, 9985), (0, 9986)])
    assert len(launches) == len(stops) == nodes * len(probes)
    assert len({name for _, name in launches}) == len(probes)
    assert list(tmp_path.glob("*/summary.json")) == [tmp_path / "0/summary.json"]
    summary = json.loads((tmp_path / "0/summary.json").read_text())
    assert all(res["attempts"] == summary["attempts"] for res in results)
    assert summary["status"] == ("fail" if scenario.endswith("crash") else "pass")
    if scenario.endswith("crash"):
        assert "worker 1" in summary["attempts"][-1]["error"]
    if scenario == "recover":
        short, full = summary["attempts"]
        assert short["worker_failed"]
        assert short["error"] == "retry full layers"
        assert full["status"] == "pass"
        # The primary may still need all three probe deadlines after a peer exit.
        assert len(store.shutdown_timeouts) == 2
        assert min(store.shutdown_timeouts) >= 420
    log = (tmp_path / "0/vllm_serve_fast_2l.log").read_text()
    for rank in range(nodes):
        assert f"node {rank} log" in log


@pytest.mark.parametrize("missing", ["ack", "log", "received"])
def test_lost_worker_keeps_primary_summary_and_healthy_logs(
    tmp_path, monkeypatch, missing
):
    # Worker 1 disappears at the indicated barrier. Workers 2 and 3 finish.
    store = BoundedStore()
    for rank in range(1, 4):
        for key in ("ack", "log", "received"):
            if rank == 1 and key == missing:
                break
            store.set(f"fast_2l/{key}/{rank}", f"node {rank} log".encode())
    cluster = runner.FastSanityCluster(0, 4, "127.0.0.1", 29500, store)
    recipe, policy = _kimi_policy(tmp_path, "decode_ep")
    monkeypatch.setattr(runner.FastSanityCluster, "connect", lambda *a: cluster)
    monkeypatch.setattr(
        runner, "validate_paths", lambda *a, **kw: {"parser_checked": False}
    )
    monkeypatch.setattr(runner, "resolve_local_checkpoint_dir", lambda *a, **kw: None)
    monkeypatch.setenv("PPU_CI_RECIPE_NODES", "4")

    def fail(*args, **kwargs):
        raise RuntimeError("primary startup failed")

    monkeypatch.setattr(runner, "_launch_resolved_server", fail)
    runner.run_fast_sanity(
        recipe_path=recipe,
        policy_path=policy,
        results_dir=tmp_path,
        layer_mode="both",
        max_devices=8,
    )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "fail"
    (attempt,) = summary["attempts"]
    assert attempt["sync_failed"]
    assert attempt["error"] == "primary startup failed"
    assert "192.0.2.1" not in json.dumps(summary)
    assert "fast_2l/shutdown" in store.values
    assert not json.loads(store.values.get("fast_2l/retry", "false"))
    assert "fast_full/target" not in store.values
    log = (tmp_path / "vllm_serve_fast_2l.log").read_text()
    assert "node 2 log" in log and "node 3 log" in log


def test_missing_heartbeat_fails_readiness(monkeypatch):
    cluster = runner.FastSanityCluster(0, 2, "primary", 29500, Store())
    monkeypatch.setattr("ppu_fast_sanity_cluster.SYNC_TIMEOUT", 0)
    cluster.check_workers("first")
    with pytest.raises(RuntimeError, match="Lost Fast Sanity worker 1"):
        cluster.check_workers("first")


def test_healthy_worker_cannot_retry_after_another_worker_loses_result(tmp_path):
    store = BoundedStore()
    store.set(
        "fast_2l/result", json.dumps({"status": "fail", "error": "primary failed"})
    )
    peer = runner.FastSanityCluster(2, 4, "primary", 29500, store)
    attempt = peer.collect("fast_2l", tmp_path / "log", {"status": "pass"})
    assert store.check(["fast_2l/received/2"])
    # The primary could not confirm another peer's result receipt.
    store.set("fast_2l/retry", "false")
    assert not peer.confirm_retry(attempt)
    assert attempt["sync_failed"]
    assert attempt["error"] == "primary failed"


def test_worker_losing_primary_fails_without_waiting_for_retry(tmp_path):
    store = BoundedStore()
    peer = runner.FastSanityCluster(1, 2, "primary", 29500, store)
    peer.stop("fast_2l", failed=False)
    attempt = peer.collect("fast_2l", tmp_path / "log", {"status": "pass"})
    assert store.check(["fast_2l/unconfirmed/1"])
    assert attempt["status"] == "fail"
    assert attempt["sync_failed"]
    assert not peer.confirm_retry(attempt)


def _kimi_model_policy(tmp_path, monkeypatch, preset, devices, with_golden):
    suffix = "" if devices == 8 else "-810e"
    slug = f"kimi-k3.1-pro-{preset.replace('_', '-')}{suffix}"
    policy = runner.REPO_ROOT / f"tests/ppu/policy/models/{slug}.yaml"
    doc = yaml.safe_load(policy.read_text())
    hardware = "zhenwu_m890" if devices == 8 else "zhenwu_810e"
    stages = doc["tiers"]["model_sanity"]["stages"]
    assert all(stage["preset"] == preset for stage in stages)
    monkeypatch.setenv("PPU_CI_RECIPE_HARDWARE", hardware)
    monkeypatch.setenv("PPU_CI_DEVICE_COUNT", str(devices))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # Exercise both pass and pending-review independently of committed goldens.
    golden = tmp_path / "accuracy.json"
    monkeypatch.setattr(gate, "golden_filename", lambda *args: str(golden))
    if with_golden:
        evaluation = next(s for s in stages if s["kind"] == "evalscope")
        record = gate.build_accuracy_golden(
            model_key="kimi_k3_1_mxfp4",
            chip="890p",
            checkpoint=doc["model_id"],
            dataset_cfg=runner._resolve_dataset_spec(evaluation["dataset"]),
            generation_cfg=evaluation["generation"],
            serving_cfg={},
            score=1.0,
            score_num=1319,
        )
        gate.write_golden(record, golden)
    return runner.REPO_ROOT / doc["recipe"], policy


@pytest.mark.parametrize(
    ("preset", "nodes", "devices", "scenario"),
    [
        ("prefill", 2, 8, "pass"),
        ("decode_ep", 4, 8, "pending"),
        ("prefill", 2, 16, "pending"),
        ("decode_ep", 2, 16, "pass"),
        ("prefill", 2, 8, "worker_exit"),
        ("prefill", 2, 8, "bench_failure"),
        ("prefill", 2, 8, "primary_cleanup"),
        ("prefill", 2, 16, "worker_cleanup"),
        ("prefill", 2, 8, "lost_worker"),
        ("prefill", 2, 8, "digest_mismatch"),
    ],
)
def test_distributed_model_sanity(
    tmp_path, monkeypatch, preset, nodes, devices, scenario
):
    recipe, policy = _kimi_model_policy(
        tmp_path, monkeypatch, preset, devices, scenario == "pass"
    )
    lost = scenario == "lost_worker"
    if lost:
        monkeypatch.setattr("ppu_fast_sanity_cluster.SYNC_TIMEOUT", 0.2)
    store = BoundedStore() if lost else Store()
    local = threading.local()
    launches, stops, calls = [], [], []
    pending = tmp_path / "0/gsm8k.pending-review.json"
    monkeypatch.setenv("PPU_CI_RECIPE_NODES", str(nodes))
    monkeypatch.setenv("GSM8K_DATASET_PATH", str(tmp_path / "gsm8k"))
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda _: "1.14.1")
    if scenario == "digest_mismatch":
        resolve = runner.resolve_recipe

        def resolve_different_worker(*args, **kw):
            config = resolve(*args, **kw)
            if local.rank:
                config["config_digest"] = "0" * 64
            return config

        monkeypatch.setattr(runner, "resolve_recipe", resolve_different_worker)

    def connect(topology, port):
        assert topology["nodes"] == nodes
        assert topology["devices_per_node"] == devices
        return runner.ModelSanityCluster(local.rank, nodes, "127.0.0.1", 29500, store)

    def launch(argv, *, stdout, **kwargs):
        rank = local.rank
        assert argv[argv.index("--node-rank") + 1] == str(rank)
        assert ("--headless" in argv) == bool(rank)
        assert "--load-format" not in argv and "--hf-overrides" not in argv
        launches.append((rank, argv[argv.index("--served-model-name") + 1]))
        stdout.write(f"node {rank} log\n")

        proc = SimpleNamespace(returncode=None)

        def poll():
            # Fail the last health check after the candidate has been computed.
            if (
                rank
                and scenario == "worker_exit"
                and store.check(["model_sanity/stop"])
            ):
                proc.returncode = 7
            return proc.returncode

        proc.poll = poll
        return proc

    def stop(proc, **kw):
        if proc is not None:
            stops.append((local.rank, pending.exists()))
        return scenario != ("worker_cleanup" if local.rank else "primary_cleanup")

    def ready(*args, **kw):
        if scenario == "digest_mismatch":
            store.wait(["model_sanity/failed/1"])
            raise RuntimeError("server missing a worker at startup")
        return 0.01

    def probe(*, served_name, **kw):
        calls.append((local.rank, served_name, "probe"))
        return {"status": "pass"}

    def evaluate(name, port, path, *, work_dir, limit, **kw):
        calls.append((local.rank, name, "eval"))
        assert limit is None
        reviews = work_dir / "reviews" / name
        reviews.mkdir(parents=True)
        score = {"status": "success", "value": 1}
        (reviews / "gsm8k_main.jsonl").write_text(
            "".join(
                json.dumps({"sample_score": {"sample_id": i, "score": score}}) + "\n"
                for i in range(1319)
            )
        )
        return 1.0, 1319

    def bench(*, served_name, result_filename, num_prompts, **kw):
        calls.append((local.rank, served_name, result_filename))
        failed = int(
            scenario == "bench_failure" and result_filename == "bench_c16.json"
        )
        return {"completed": num_prompts - failed, "failed": failed}

    fake_eval = SimpleNamespace(
        _ensure_launched_server_alive=lambda *a, **kw: None,
        run_evalscope=evaluate,
        extract_score=lambda result: result,
    )
    monkeypatch.setitem(sys.modules, "scripts.eval.ppu_gsm8k_eval", fake_eval)
    monkeypatch.setattr(runner.ModelSanityCluster, "connect", connect)
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    monkeypatch.setattr(runner, "_stop_server", stop)
    monkeypatch.setattr(runner, "_wait_server_ready", ready)
    monkeypatch.setattr(runner, "_send_chat_probe", probe)
    monkeypatch.setattr(runner, "_drain_and_reset_cache", lambda port: {})
    monkeypatch.setattr(runner, "_run_vllm_bench", bench)

    def run(rank):
        local.rank = rank
        return runner.run_model_sanity(
            recipe_path=recipe,
            policy_path=policy,
            results_dir=tmp_path / str(rank),
            parser_mode="skip",
            max_devices=devices,
            post_ready_sleep=0,
        )

    ranks = range(1 if lost else nodes)
    with ThreadPoolExecutor(max_workers=nodes) as pool:
        results = list(pool.map(run, ranks))
    summary = json.loads((tmp_path / "0/summary.json").read_text())
    assert summary["status"] == ("pass" if scenario == "pass" else "fail")
    assert all(result["status"] == summary["status"] for result in results)
    assert list(tmp_path.glob("*/summary.json")) == [tmp_path / "0/summary.json"]
    assert list(tmp_path.glob("*/gsm8k.pending-review.json")) == (
        [pending] if scenario == "pending" else []
    )
    log = (tmp_path / "0/vllm_serve_model_sanity.log").read_text()
    if scenario == "digest_mismatch":
        assert [rank for rank, _ in launches] == [0]
        assert stops == [(0, False)] and not calls
        assert summary["worker_failed"] and not summary.get("sync_failed")
        assert "workers resolved different configurations" in log
        return
    assert sorted(stops) == [(rank, False) for rank in ranks]
    name = launches[0][1]
    assert sorted(launches) == [(rank, name) for rank in ranks]
    stages = [
        "probe",
        "eval",
        "warmup_c1.json",
        "bench_c1.json",
        "warmup_c16.json",
        "bench_c16.json",
    ]
    assert calls == [(0, name, stage) for stage in stages]
    for filename in ("gsm8k_per_question.jsonl", "bench"):
        assert list(tmp_path.glob(f"*/{filename}")) == [tmp_path / "0" / filename]
    assert all(f"node {rank} log" in log for rank in ranks)
    if scenario == "pending":
        candidate = json.loads(pending.read_text())
        assert candidate["chip"] == ("890p" if devices == 8 else "810e")
        assert candidate["model"] == (
            "kimi_k3_1_mxfp4" if devices == 8 else "kimi_k3_1_w4a16"
        )
        assert candidate["serving"]["ppu_count"] == nodes * devices
        assert candidate["serving"]["config_digest"] == summary["config_digest"]
        assert summary["accuracy"]["golden_score"] is None
        assert summary["micro_e2e_passed"]
    elif scenario == "pass":
        assert summary["golden_reference"]["chip"] == "890p"
        assert summary["golden_reference"]["golden_model_key"] == "kimi_k3_1_mxfp4"
        assert summary["accuracy"]["within_band"]
    elif scenario == "worker_exit":
        assert summary["worker_failed"] and "worker 1" in summary["error"]
    elif scenario == "bench_failure":
        assert not summary["micro_e2e_passed"]
    elif lost or scenario.endswith("_cleanup"):
        assert summary["sync_failed"]
        assert "192.0.2.1" not in json.dumps(summary)
