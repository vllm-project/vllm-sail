# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the benchmark-only 1017 expert plan."""

import copy
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "ep8_layout", ROOT / "benchmarks/dsv41_ep8/layout.py"
)
assert SPEC is not None and SPEC.loader is not None
layout = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(layout)


def test_all_gathers_and_routes_preserve_logical_expert():
    prefixes, plans = layout.load_layout()
    assert len(set(prefixes)) == len(plans) == 40
    for plan in plans:
        transports = [layout.transport(plan, r) for r in range(8)]
        for dest, (_, rx, _, route) in enumerate(transports):
            received = []
            for src, (tx, _, order, _) in enumerate(transports):
                assert tx[dest] == rx[src]
                start = sum(tx[:dest])
                received.extend(48 * src + v for v in order[start : start + tx[dest]])
            assert received == plan["ids"][dest * 49 : (dest + 1) * 49]
            assert route[-1] == -1
            assert [plan["ids"][i] for i in route[:-1]] == list(range(384))


def test_refuse_corrupt_or_mismatched_layout():
    _, plans = layout.load_layout()
    plan = copy.deepcopy(plans[0])
    plan["physical"][0][0] = -1
    with pytest.raises(ValueError):
        layout.validate(plan, 8)
    with pytest.raises(ValueError):
        layout.validate(plans[1], 0)
    with pytest.raises(ValueError):
        layout.transport(plans[2], 8)


def test_profile_and_disabled_simulation():
    profile = ROOT / "scripts/dsv41_dp32_profile.sh"
    output = subprocess.check_output(
        [
            "bash",
            "-c",
            'source "$1" prefill_ep8 && echo "$VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS $VLLM_SAIL_DSV41_PREFILL_PAIR $DG_MEGAMOE_FP4_DECODE"',
            "ep8",
            str(profile),
        ],
        text=True,
    )
    assert output.strip() == "0 1 0"
