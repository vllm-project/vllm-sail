# SPDX-License-Identifier: Apache-2.0
"""Validate the frozen 1017 EP8 placement before changing worker-local weights."""

import hashlib
import json
from collections import Counter
from pathlib import Path


def validate(spec, extra):
    def require(ok):
        if not ok:
            raise ValueError("invalid physical expert plan")

    require(type(extra) is int and extra in (0, 8, 16, 32))
    require(set(spec) == {"ids", "physical"})
    ids, route = spec["ids"], spec["physical"]
    require(len(ids) == 384 + extra and len(route) == 8)
    require(all(type(i) is int and 0 <= i < 384 for i in ids))
    counts = Counter(ids)
    require(set(counts) == set(range(384)) and max(counts.values()) <= 2)
    cap = len(ids) // 8
    for rank, m in enumerate(route):
        bank = ids[rank * cap : (rank + 1) * cap]
        require(bank == sorted(set(bank)) and len(m) == 384)
        require(
            all(
                type(j) is int and 0 <= j < len(ids) and ids[j] == i
                for i, j in enumerate(m)
            )
        )
        require(m == route[rank % 2])
    require(set(route[0] + route[1]) == set(range(len(ids))))
    return cap


def transport(spec, rank):
    if type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("invalid rank")
    ids = spec["ids"]
    cap = validate(spec, len(ids) - 384)
    tx = [0] * 8
    rx = [0] * 8
    order = []
    for physical, logical in enumerate(ids):
        dest = physical // cap
        src = logical // 48
        if src == rank:
            tx[dest] += 1
            order.append(logical % 48)
        if dest == rank:
            rx[src] += 1
    assert sum(rx) == cap and sum(tx) == len(order) and set(order) == set(range(48))
    return tx, rx, order, spec["physical"][rank] + [-1]


def load_layout():
    raw = Path(__file__).with_name("placement.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "8147174c9d03cbdbd6af339ed17b1ea2735de5c1c5bd8937e1a5255f33da9d3b"
    ):
        raise ValueError("EP8 placement checksum mismatch")
    cfg = json.loads(raw)
    if (
        len(cfg["layers"]) != 40
        or len(cfg["prefixes"]) != 40
        or cfg["train_seed"] != 1741
    ):
        raise ValueError("Expected 40 calibrated layers")
    plans = []
    for layer in cfg["layers"]:
        ids = layer["ids"]
        slots = [[] for _ in range(384)]
        for i, e in enumerate(ids):
            slots[e].append(i)
        even = set(layer["even_replicas"])
        pair = [
            [
                next(pos for pos in v if len(v) == 1 or (pos in even) == (r == 0))
                for v in slots
            ]
            for r in (0, 1)
        ]
        spec = dict(ids=ids, physical=pair * 4)
        validate(spec, 8)
        plans.append(spec)
    return cfg["prefixes"], plans
