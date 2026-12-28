# SPDX-License-Identifier: Apache-2.0
"""Validate calibrated expert placement before changing worker-local weights."""

import json
from collections import Counter
from pathlib import Path


def require(ok):
    if not ok:
        raise ValueError("invalid physical expert plan")


def validate(spec, extra):
    require(type(extra) is int and extra >= 0)
    require(set(spec) == {"ids", "physical"})
    ids, route = spec["ids"], spec["physical"]
    world = len(route)
    logical = len(ids) - extra
    require(world > 0 and logical > 0 and logical % world == len(ids) % world == 0)
    require(all(type(i) is int and 0 <= i < logical for i in ids))
    counts = Counter(ids)
    require(len(counts) == logical and max(counts.values()) <= 2)
    cap = len(ids) // world
    for rank, mapping in enumerate(route):
        bank = ids[rank * cap : (rank + 1) * cap]
        require(len(bank) == len(set(bank)) and len(mapping) == logical)
        require(
            all(
                type(j) is int and 0 <= j < len(ids) and ids[j] == i
                for i, j in enumerate(mapping)
            )
        )
        require(mapping == route[rank % 2])
    require(set().union(*map(set, route)) == set(range(len(ids))))
    return cap


def transport(spec, rank):
    world = len(spec["physical"])
    if type(rank) is not int or not 0 <= rank < world:
        raise ValueError("invalid rank")
    ids = spec["ids"]
    logical = len(spec["physical"][rank])
    cap = validate(spec, len(ids) - logical)
    local = logical // world
    tx, rx = [0] * world, [0] * world
    order = []
    for physical, logical_id in enumerate(ids):
        dest, src = physical // cap, logical_id // local
        if src == rank:
            tx[dest] += 1
            order.append(logical_id % local)
        if dest == rank:
            rx[src] += 1
    require(
        sum(rx) == cap and sum(tx) == len(order) and set(order) == set(range(local))
    )
    return tx, rx, order, spec["physical"][rank] + [-1]


def load_layout(path=None, world=None):
    cfg = json.loads(
        (
            Path(path) if path else Path(__file__).with_name("placement.json")
        ).read_bytes()
    )
    expected_world = cfg["world_size"]
    logical = cfg["logical_experts"]
    require(type(expected_world) is int and expected_world > 0)
    require(world is None or world == expected_world)
    require(type(logical) is int and logical > 0 and logical % expected_world == 0)
    require(0 < len(cfg["layers"]) == len(cfg["prefixes"]) == len(set(cfg["prefixes"])))
    plans = []
    for layer in cfg["layers"]:
        ids = layer["ids"]
        slots = [[] for _ in range(logical)]
        for physical, expert in enumerate(ids):
            require(type(expert) is int and 0 <= expert < logical)
            slots[expert].append(physical)
        even = set(layer["even_replicas"])
        require(all(type(i) is int and 0 <= i < len(ids) for i in even))
        require(
            all(
                len(v) in (1, 2) and len(even.intersection(v)) == len(v) - 1
                for v in slots
            )
        )
        pair = [
            [
                next(pos for pos in v if len(v) == 1 or (pos in even) == (r == 0))
                for v in slots
            ]
            for r in (0, 1)
        ]
        spec = dict(ids=ids, physical=[pair[r % 2] for r in range(expected_world)])
        validate(spec, len(ids) - logical)
        plans.append(spec)
    return cfg["prefixes"], plans
