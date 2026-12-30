# SPDX-License-Identifier: Apache-2.0
"""Check identity routing, invalid IDs and padding without a device."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.dsv41_kernel import Pointer, Strip, read, write


def _helpers():
    src = (
        Path(__file__).parents[2] / "vllm_sail/models/deepseek_v41/ops/mxfp4_routes.py"
    )
    mod = ast.parse(src.read_text())
    mod.body = [
        f
        for f in mod.body
        if isinstance(f, ast.FunctionDef) and f.name == "stage_routes"
    ]
    tl = SimpleNamespace(
        arange=np.arange,
        where=np.where,
        program_id=lambda _: tl.pid,
        load=lambda p, mask=True, other=0: read(p, mask, other),
        store=write,
    )
    ns = dict(tl=tl, torch=SimpleNamespace(long=np.int64))
    exec(compile(Strip().visit(mod), src.name, "exec"), ns)
    return ns["stage_routes"], tl


@pytest.mark.parametrize("n", [0, 1, 127, 128, 512, 4224, 16896])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("physical", [384, 392])
def test_route_staging(n, dtype, physical):
    kernel, tl = _helpers()
    rng = np.random.default_rng(1079)
    ids = rng.integers(-5, 394, n * 6, dtype=dtype)
    if n:
        ids[:6] = [0, 383, -1, 384, np.iinfo(dtype).min, np.iinfo(dtype).max]
    weights = rng.random(n * 6, dtype=np.float32)
    capacity = len(ids) + 321
    actual = np.full(capacity + 8, -17, dtype=np.int64)
    scores = np.full(capacity + 8, -17, dtype=np.float32)
    for block in range((capacity + 255) // 256):
        tl.pid = block
        kernel(
            Pointer(ids),
            Pointer(weights),
            Pointer(actual),
            Pointer(scores),
            len(ids),
            capacity,
            physical,
            256,
        )
    valid = np.flatnonzero((ids >= 0) & (ids < physical))
    expected = np.full_like(actual, -17)
    expected[:capacity] = -1
    expected[valid] = ids[valid]
    target = np.full_like(scores, -17)
    target[:capacity] = 0
    target[valid] = weights[valid]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(scores, target)
