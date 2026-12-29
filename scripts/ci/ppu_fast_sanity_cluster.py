# SPDX-License-Identifier: Apache-2.0
"""Coordinate one Fast Sanity server across cluster-run workers."""

from __future__ import annotations

import json
import os
import socket
import stat
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

# Bound rendezvous and teardown separately from vLLM's (longer) ready timeout.
SYNC_TIMEOUT = 120


def _device_access(path: str) -> str:
    try:
        if not stat.S_ISCHR(os.stat(path, follow_symlinks=False).st_mode):
            return "not-char-device"
        os.close(os.open(path, os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW))
    except OSError as exc:
        return f"errno={exc.errno} ({exc.strerror})"
    return "open-ok"


@dataclass
class FastSanityCluster:
    rank: int
    nodes: int
    master_addr: str
    master_port: int
    store: Any
    _heartbeats: dict[str, tuple[bytes, float]] = field(default_factory=dict)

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
            raise ValueError("Invalid Fast Sanity allocation or rendezvous ports")

        # Keep the CPU-only selector and single-node runner independent of torch.
        from torch.distributed import TCPStore

        # vLLM owns MASTER_PORT. Use a separate store as in ppu_reuse_runner.
        store = TCPStore(
            master, master_port + 1, nodes, rank == 0, timedelta(seconds=SYNC_TIMEOUT)
        )
        if os.environ.get("PPU_CI_KIMI_IMEX_PROBE") == "true":
            report = {
                "PCCL_MNNVL_ENABLE": os.environ.get("PCCL_MNNVL_ENABLE"),
                "channel0": _device_access("/dev/alixpu-caps-imex-channels/channel0"),
                "uverbs0": _device_access("/dev/infiniband/uverbs0"),
            }
            store.set(f"imex/{rank}", json.dumps(report))
            if rank == 0:
                for peer in range(nodes):
                    result = store.get(f"imex/{peer}").decode()
                    print(f"IMEX probe rank={peer} {result}", flush=True)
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
                raise RuntimeError(f"Fast Sanity worker {peer} failed")
            # A killed pod cannot post a failure. Detect a lost runner before
            # waiting for the much longer model readiness timeout.
            key = f"{label}/heartbeat/{peer}"
            beat = self.store.get(key) if self.store.check([key]) else b""
            now = time.monotonic()
            last, changed = self._heartbeats.setdefault(key, (beat, now))
            if beat != last:
                self._heartbeats[key] = beat, now
            elif now - changed > SYNC_TIMEOUT:
                raise RuntimeError(f"Lost Fast Sanity worker {peer}")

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
                raise TimeoutError("Timed out waiting for Fast Sanity probes")
            time.sleep(0.25)
        if proc.poll() is not None:
            raise RuntimeError(f"Headless server exited with code {proc.returncode}")

    def stop(self, label, failed):
        # Check every worker's health before stopping rank zero. Otherwise an
        # orderly shutdown of the distributed engine can look like a peer crash.
        if self.rank:
            if failed:
                self.store.set(f"{label}/failed/{self.rank}", "1")
            self.store.set(f"{label}/ack/{self.rank}", "1")
            self.store.get(f"{label}/shutdown")
        else:
            self.store.set(f"{label}/stop", "1")
            try:
                self.store.wait([f"{label}/ack/{i}" for i in range(1, self.nodes)])
            finally:
                self.store.set(f"{label}/shutdown", "1")

    def collect(self, label, log_path, attempt):
        """Join after cleanup and include bounded peer diagnostics in the allowed log."""
        if self.rank:
            tail = b""
            if log_path.is_file():
                with log_path.open("rb") as stream:
                    stream.seek(max(0, log_path.stat().st_size - 128 * 1024))
                    tail = stream.read(128 * 1024)
            if attempt["status"] != "pass":
                tail += b"\n" + attempt["error"].encode()
            self.store.set(f"{label}/log/{self.rank}", tail)
        else:
            with log_path.open("ab") as log:
                for peer in range(1, self.nodes):
                    log.write(f"\n--- Fast Sanity worker {peer} ---\n".encode())
                    log.write(self.store.get(f"{label}/log/{peer}"))
                    if self.store.check([f"{label}/failed/{peer}"]):
                        attempt.update(
                            status="fail",
                            error=f"Fast Sanity worker {peer} failed",
                            worker_failed=True,
                        )
        verdict = self.broadcast(f"{label}/result", attempt)
        # Keep the store alive until every peer has received the same result.
        if self.rank:
            self.store.set(f"{label}/received/{self.rank}", "1")
        else:
            self.store.wait([f"{label}/received/{i}" for i in range(1, self.nodes)])
        return verdict
