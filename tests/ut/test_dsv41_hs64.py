# SPDX-License-Identifier: Apache-2.0
"""Exercise HS64 dispatch and address calculations on CPU without torch or Triton."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.dsv41_kernel import Pointer, Strip, read, write


@pytest.fixture(scope="module")
def hs64():
    src = (
        Path(__file__).resolve().parents[2] / "vllm_sail/models/deepseek_v41/hs64_kv.py"
    )
    mod = ast.parse(src.read_bytes())
    names = {
        "geometry",
        "layout",
        "strategy",
        "_packed_view_and_jump",
        "packed_view",
        "_page_offset",
        "linear_slots26",
        "_stage",
    }
    mod.body = [
        node
        for node in mod.body
        if isinstance(node, ast.Assign)
        or (isinstance(node, ast.FunctionDef) and node.name in names)
    ]
    tl = SimpleNamespace(
        arange=np.arange,
        where=np.where,
        program_id=lambda _: tl.pid,
        load=lambda p, mask=True, other=0: read(p, mask, other),
        store=lambda p, v, mask=True: write(p, v, mask),
        int64=np.int64,
    )
    scope = {"tl": tl}
    exec(compile(Strip().visit(mod), str(src), "exec"), scope)
    return SimpleNamespace(**scope)


@pytest.mark.parametrize("height,width", [(32, 528), (32, 288), (64, 288)])
@pytest.mark.parametrize("pages", [1, 193, 1355741, 2206047])
def test_read_span(hs64, height, width, pages):
    pick, layout = hs64.geometry, hs64.layout
    span = (pages - 1) * 50688 + height * width
    kind = pick(pages, height, width, 50688, span)
    assert kind == ("gather" if width == 528 and span > 2**36 else "view")
    assert pick(pages, height, width, 50688, span - 1) is None
    if kind == "view":
        count, rows, jump = layout(pages, height, width, 50688)
        assert count * rows * width == span
        assert jump * width == 50688


def test_offset_boundary_and_fallback(hs64):
    pick = hs64.geometry
    pages = (2**36 - 32 * 528) // 50688 + 1
    assert pick(pages, 32, 528, 50688, 2**37) == "view"
    assert pick(pages + 1, 32, 528, 50688, 2**37) == "gather"
    assert pick(3000000, 64, 288, 50688, 2**39) is None
    assert pick(1, 32, 528, 16896, 2**36) == "view"
    assert pick(1, 32, 512, 50688, 2**36) is None
    assert pick(0, 32, 528, 50688, 2**36) is None


@pytest.mark.parametrize("height,pitch", [(32, 50688), (64, 152064), (64, 64 * 528)])
def test_large_swa_gather_offset(hs64, height, pitch):
    # The last page starts beyond 64 GiB. No allocation is needed for this check.
    page = (1 << 36) // pitch + 1
    span = page * pitch + height * 528
    assert hs64.geometry(page + 1, height, 528, pitch, span) == "gather"
    last = np.int64((page + 1) * height - 1)
    assert hs64._page_offset(last, height, pitch // 4, 528 // 4) * 4 == span - 528


@pytest.mark.parametrize(
    "height,width,stride",
    [
        (32, 528, 31 * 528),  # Overlapping pages.
        (32, 528, 32 * 528 + 1),  # Partial record.
        (32, 288, 33 * 288),  # Partial FlashMLA page.
        (8, 288, 16 * 288),
        (0, 528, 50688),
    ],
)
def test_reject_invalid_layout(hs64, height, width, stride):
    assert hs64.geometry(3, height, width, stride, 2**36) is None


def test_mixed_layer_views_stop_at_storage_end(hs64):
    def cache(height, width, pitch, offset):
        end = offset + 2 * pitch + height * width

        def ptr():
            return 0x100000 + offset

        def as_strided(shape, strides):
            count, rows, _, w = shape
            assert strides == (rows * w, w, w, 1)
            assert offset + count * rows * w == end
            return SimpleNamespace(data_ptr=ptr, is_contiguous=lambda: True)

        return SimpleNamespace(
            shape=(3, height, 1, width),
            ndim=4,
            element_size=lambda: 1,
            stride=(pitch, width, width, 1).__getitem__,
            data_ptr=ptr,
            storage_offset=lambda: offset,
            untyped_storage=lambda: SimpleNamespace(nbytes=lambda: end),
            as_strided=as_strided,
        )

    swa = cache(32, 528, 50688, 16896)
    ca = cache(128, 288, 128 * 288, 512)
    assert hs64.strategy(swa, ca) == "view"
    for t in (swa, ca):
        assert hs64.packed_view(t).data_ptr() == t.data_ptr()
    ca.untyped_storage = lambda: SimpleNamespace(nbytes=lambda: 512 + 3 * 128 * 288 - 1)
    assert hs64.strategy(swa, ca) is None


@pytest.mark.parametrize(
    "s_rows,s_pitch,c_rows,c_pitch",
    [
        (32, 50688, 32, 50688),
        (32, 50688, 64, 50688),
        (32, 152064, 128, 152064),
        (32, 16896, 64, 18432),
        (64, 64 * 528, 32, 50688),
        (96, 128 * 528, 48, 80 * 288),
    ],
)
@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 8])
def test_view_and_gather_addresses(width, hs64, s_rows, s_pitch, c_rows, c_pitch):
    # One four-query verification group, with both interleaved and compact pages.
    pages, n = 3, 4
    rng = np.random.default_rng(42)

    def inputs(height, width, pitch, columns):
        span = (pages - 1) * pitch + height * width
        assert hs64.geometry(pages, height, width, pitch, span) == "view"
        assert hs64.geometry(pages, height, width, pitch, span - 1) is None
        count, unit, jump = hs64.layout(pages, height, width, pitch)
        assert count * unit * width == span
        limit = pages * height
        ids = rng.integers(0, limit, (n, columns + 7), dtype=np.int32)
        ids[:, :6] = [-1, 0, height - 1, height, limit - 1, limit]
        live = ids[:, :columns]
        page, row = np.divmod(live, height)
        expected = (page * pitch + row * width) // width
        expected[(live < 0) | (live >= limit)] = -1
        return ids, expected, jump

    si, expected_s, sj = inputs(s_rows, 528, s_pitch, 128)
    ci, expected_c, cj = inputs(c_rows, 288, c_pitch, 512)
    so, co = np.empty_like(expected_s), np.empty_like(expected_c)
    args = (
        si.shape[1],
        ci.shape[1],
        pages * s_rows,
        pages * c_rows,
        so.size,
        so.shape[1],
        co.shape[1],
    )
    for pid in range((so.size + co.size) // 256):
        hs64.tl.pid = pid
        hs64.linear_slots26(
            Pointer(si),
            Pointer(ci),
            Pointer(so),
            Pointer(co),
            *args,
            s_rows,
            sj,
            c_rows,
            cj,
            256,
        )
    np.testing.assert_array_equal(so, expected_s)
    np.testing.assert_array_equal(co, expected_c)

    # Check the actual SWA payload and scale words, including reused DSpark rows.
    source = np.arange(pages * s_pitch // 4, dtype=np.int32).reshape(-1, 528 // 4)
    target = np.full((so.size, source.shape[1]), -1, dtype=np.int32)
    lengths = np.array([128, 127, 70, 0], dtype=np.int32)
    expected_s[np.arange(128) >= lengths[:, None]] = -1
    so.fill(-2)
    co.fill(-2)
    for pid in range(so.size // 8 + co.size // 256):
        hs64.tl.pid = pid
        hs64._stage(
            Pointer(source),
            Pointer(si),
            Pointer(lengths),
            Pointer(ci),
            Pointer(target),
            Pointer(so),
            Pointer(co),
            *args,
            s_rows,
            s_pitch // 4,
            source.shape[1],
            c_rows,
            cj,
            8,
            width,
        )
    valid = expected_s >= 0
    np.testing.assert_array_equal(so[~valid], -1)
    assert ((so[valid] >= 0) & (so[valid] < so.size)).all()
    np.testing.assert_array_equal(target[so[valid]], source[expected_s[valid]])
    np.testing.assert_array_equal(co, expected_c)
