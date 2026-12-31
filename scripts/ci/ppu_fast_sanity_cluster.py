# SPDX-License-Identifier: Apache-2.0
"""Coordinate one Fast or Model Sanity server across cluster-run workers."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

# Bound rendezvous and teardown separately from vLLM's (longer) ready timeout.
SYNC_TIMEOUT = 120
# The primary can still be inside chat, long prefill or streaming probes
# when a headless server exits. Keep rendezvous and heartbeat timeouts short.
PROBE_BUDGET = 180 + 180 + 60
STORE_ERRORS = (RuntimeError, OSError)


@dataclass
class SanityCluster:
    """One coordinator per node. Keep this module path for existing CI provenance."""

    name = "Sanity"

    rank: int
    nodes: int
    master_addr: str
    master_port: int
    store: Any
    sync_error: str | None = None
    _heartbeats: dict[str, tuple[bytes, float]] = field(default_factory=dict)

    def _sync_failure(self, attempt, stage):
        """Preserve the primary error and keep raw store diagnostics out of summaries."""
        attempt.update(status="fail", sync_failed=True)
        attempt.setdefault("sync_error", f"{self.name} {stage} failed")
        attempt.setdefault("error", attempt["sync_error"])

    @classmethod
    def connect(cls, topology, port):
        nodes = topology["nodes"]
        try:
            rank = int(os.environ["NODE_RANK"])
            master = os.environ["MASTER_ADDR"]
            master_port = int(os.environ["MASTER_PORT"])
            assigned = int(os.environ["NNODES"]), int(os.environ["NPROC_PER_NODE"])
        except (KeyError, ValueError) as exc:
            raise ValueError("Missing or invalid multi-node assignment") from exc
        if (
            assigned != (nodes, topology["devices_per_node"])
            or not 0 <= rank < nodes
            or not master
            or not 1 <= master_port < 65535
            or {master_port, master_port + 1} & {port, port + 1, 29550}
        ):
            raise ValueError(f"Invalid {cls.name} allocation or rendezvous ports")

        # Keep the CPU-only selector and single-node runner independent of torch.
        from torch.distributed import TCPStore

        # vLLM owns MASTER_PORT. Use a separate store as in ppu_reuse_runner.
        store = TCPStore(
            master, master_port + 1, nodes, rank == 0, timedelta(seconds=SYNC_TIMEOUT)
        )
        return cls(rank, nodes, socket.gethostbyname(master), master_port, store)

    def broadcast(self, key, value):
        """Only node zero chooses the layer plan, probe target and retry outcome."""
        if self.rank == 0:
            self.store.set(key, json.dumps(value))
            return value
        return json.loads(self.store.get(key))

    def check_workers(self, label):
        for peer in range(1, self.nodes):
            if self.store.check([f"{label}/failed/{peer}"]):
                raise RuntimeError(f"{self.name} worker {peer} failed")
            # A killed pod cannot post a failure. Detect a lost runner before
            # waiting for the much longer model readiness timeout.
            key = f"{label}/heartbeat/{peer}"
            beat = self.store.get(key) if self.store.check([key]) else b""
            now = time.monotonic()
            last, changed = self._heartbeats.setdefault(key, (beat, now))
            if beat != last:
                self._heartbeats[key] = beat, now
            elif now - changed > SYNC_TIMEOUT:
                raise RuntimeError(f"Lost {self.name} worker {peer}")

    def serve_until_stop(self, label, proc, timeout):
        """Headless workers must stay alive through the last HTTP probe."""
        deadline = time.monotonic() + timeout
        next_beat = 0.0
        while not self.store.check([f"{label}/stop"]):
            now = time.monotonic()
            if now >= next_beat:
                self.store.set(f"{label}/heartbeat/{self.rank}", str(now))
                next_beat = now + 5
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Headless server exited with code {proc.returncode}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {self.name} probes")
            time.sleep(0.25)
        if proc.poll() is not None:
            raise RuntimeError(f"Headless server exited with code {proc.returncode}")

    def _wait_shutdown(self, keys):
        # A native Store.wait can outlast the pod's SIGTERM grace period.
        # Keep Python responsive until the detached server group is stopped.
        deadline = time.monotonic() + (2 if self.rank else 1) * SYNC_TIMEOUT
        while not self.store.check(keys):
            if time.monotonic() >= deadline:
                raise TimeoutError("Model Sanity shutdown timed out")
            time.sleep(0.1)

    def stop(self, label, failed):
        # Take the health snapshot before rank zero stops its server. A failed
        # server can still have a healthy runner that participates in teardown.
        try:
            if self.rank:
                if failed:
                    self.store.set(f"{label}/failed/{self.rank}", "1")
                self.store.set(f"{label}/ack/{self.rank}", "1")
                self._wait_shutdown([f"{label}/shutdown"])
            else:
                try:
                    self.store.set(f"{label}/stop", "1")
                    self._wait_shutdown(
                        [f"{label}/ack/{i}" for i in range(1, self.nodes)]
                    )
                finally:
                    # Release healthy peers even when another pod disappeared.
                    self.store.set(f"{label}/shutdown", "1")
        except STORE_ERRORS:
            self.sync_error = "shutdown synchronization"

    def _send_log(self, label, log_path, attempt):
        tail = b""
        if log_path.is_file():
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 128 * 1024))
                tail = stream.read(128 * 1024)
        if attempt["status"] != "pass":
            tail += b"\n" + attempt["error"].encode()
        if self.sync_error:
            self.store.set(f"{label}/unconfirmed/{self.rank}", "1")
        self.store.set(f"{label}/log/{self.rank}", tail)

    def _collect_logs(self, label, log_path, attempt):
        peers = range(1, self.nodes)
        # Spend one timeout on all logs. Missing peers must not hide later logs.
        try:
            keys = [
                f"{label}/log/{i}"
                for i in peers
                if not self.sync_error or self.store.check([f"{label}/ack/{i}"])
            ]
            if keys:
                self.store.wait(keys)
        except STORE_ERRORS:
            self._sync_failure(attempt, "log collection")
        responders = []
        with log_path.open("ab") as log:
            for peer in peers:
                key = f"{label}/log/{peer}"
                try:
                    if not self.store.check([key]):
                        self._sync_failure(attempt, f"worker {peer} cleanup")
                        continue
                    tail = self.store.get(key)
                    responders.append(peer)
                    log.write(f"\n--- {self.name} worker {peer} ---\n".encode())
                    log.write(tail)
                    if self.store.check([f"{label}/unconfirmed/{peer}"]):
                        self._sync_failure(attempt, f"worker {peer} cleanup")
                    if self.store.check([f"{label}/failed/{peer}"]):
                        attempt.update(status="fail", worker_failed=True)
                        attempt.setdefault("error", f"{self.name} worker {peer} failed")
                except STORE_ERRORS:
                    self._sync_failure(attempt, f"worker {peer} log collection")
        return responders

    def collect(self, label, log_path, attempt):
        """Exchange the attempt only after each runner has cleaned up locally."""
        if self.sync_error:
            self._sync_failure(attempt, self.sync_error)
        try:
            if self.rank:
                self._send_log(label, log_path, attempt)
                # Allow rank zero to finish cleanup and wait for other logs.
                self.store.wait(
                    [f"{label}/result"], timedelta(seconds=2 * SYNC_TIMEOUT)
                )
            else:
                responders = self._collect_logs(label, log_path, attempt)
            attempt = self.broadcast(f"{label}/result", attempt)
            if self.rank:
                self.store.set(f"{label}/received/{self.rank}", "1")
            elif responders:
                self.store.wait([f"{label}/received/{i}" for i in responders])
        except STORE_ERRORS:
            self._sync_failure(attempt, "result synchronization")
        return attempt


class FastSanityCluster(SanityCluster):
    name = "Fast Sanity"

    def _wait_shutdown(self, keys):
        # Fast Sanity may be completing its remaining HTTP probes.
        if self.rank:
            self.store.wait(keys, timedelta(seconds=PROBE_BUDGET + 2 * SYNC_TIMEOUT))
        else:
            self.store.wait(keys)

    def confirm_retry(self, attempt):
        """Only rank zero can release a retry after all result receipts arrive."""
        if self.rank and attempt.get("sync_failed"):
            return False
        try:
            if self.rank:
                self.store.wait(["fast_2l/retry"], timedelta(seconds=2 * SYNC_TIMEOUT))
            if self.broadcast("fast_2l/retry", not attempt.get("sync_failed")):
                return True
        except STORE_ERRORS:
            pass
        self._sync_failure(attempt, "retry synchronization")
        return False


class _EvaluationInterrupted(BaseException):
    """Escape even if an evaluation library catches Exception to retry a request."""


class ModelSanityCluster(SanityCluster):
    """Monitor a single full-weight attempt, including blocking EvalScope calls."""

    name = "Model Sanity"

    @contextlib.contextmanager
    def monitor(self, label, proc, timeout):
        # Wake the CLI even during a blocking request or subprocess.run,
        # leaving SIGTERM for cancellation. Only rank zero runs this monitor.
        deadline = time.monotonic() + timeout
        done = threading.Event()
        primary = threading.current_thread()
        interruptible = primary is threading.main_thread()
        sending = threading.Lock()
        errors = []

        def check():
            if time.monotonic() >= deadline:
                raise TimeoutError("Model Sanity evaluation timed out")
            if proc.poll() is not None:
                raise RuntimeError(f"Primary server exited with code {proc.returncode}")
            self.check_workers(label)

        def interrupt(signum, frame):
            if not done.is_set():
                raise _EvaluationInterrupted

        def watch():
            try:
                while not done.wait(0.5):
                    check()
            except Exception as exc:
                with sending:
                    if not done.is_set():
                        errors.append(exc)
                        if interruptible:
                            signal.pthread_kill(primary.ident, signal.SIGUSR1)

        watcher = threading.Thread(target=watch, daemon=True)
        if interruptible:
            previous = signal.signal(signal.SIGUSR1, interrupt)
        try:
            watcher.start()
            try:
                yield
            finally:
                done.set()
        except _EvaluationInterrupted:
            if not errors:
                raise
        finally:
            # A slow store must not block SIGTERM cleanup or send a late
            # signal to the restored handler.
            with sending:
                done.set()
                if interruptible:
                    signal.signal(signal.SIGUSR1, previous)
            if watcher.ident is not None:
                watcher.join(timeout=1)
        if errors:
            raise errors[0]
        if watcher.is_alive():
            raise TimeoutError("Model Sanity worker health check stalled")
        check()  # A short attempt can complete between polls.
