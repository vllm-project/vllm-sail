# SPDX-License-Identifier: Apache-2.0
"""Exercise the dispatch arithmetic on CPU without torch, a driver or Triton."""

import ast
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def geometry():
    src = (
        Path(__file__).resolve().parents[2] / "vllm_sail/models/deepseek_v41/hs64_kv.py"
    )
    defs = [
        node
        for node in ast.parse(src.read_bytes()).body
        if isinstance(node, ast.FunctionDef) and node.name in ("geometry", "layout")
    ]
    scope = {}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(src), "exec"), scope)
    return scope["geometry"], scope["layout"]


@pytest.mark.parametrize("height,width", [(32, 528), (32, 288), (64, 288)])
@pytest.mark.parametrize("pages", [1, 193, 1355741, 2206047])
def test_read_span(geometry, height, width, pages):
    pick, layout = geometry
    span = (pages - 1) * 50688 + height * width
    kind = pick(pages, height, width, 50688, span)
    assert kind == ("gather" if width == 528 and span > 2**36 else "view")
    assert pick(pages, height, width, 50688, span - 1) is None
    if kind == "view":
        count, rows, jump = layout(pages, height, width, 50688)
        assert count * rows * width == span
        assert jump * width == 50688


def test_offset_boundary_and_fallback(geometry):
    pick, _ = geometry
    pages = (2**36 - 32 * 528) // 50688 + 1
    assert pick(pages, 32, 528, 50688, 2**37) == "view"
    assert pick(pages + 1, 32, 528, 50688, 2**37) == "gather"
    assert pick(3000000, 64, 288, 50688, 2**39) is None
    assert pick(1, 32, 528, 16896, 2**36) is None
    assert pick(1, 32, 512, 50688, 2**36) is None
    assert pick(0, 32, 528, 50688, 2**36) is None
