# SPDX-License-Identifier: Apache-2.0
"""Evaluate actual kernel bodies with NumPy pointer indexing. No runtime installation."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.dsv41_kernel import Pointer, Strip, read, write


def kernels():
    src = (
        Path(__file__).parents[2]
        / "vllm_sail/models/deepseek_v41/ops/engram_exchange.py"
    )
    mod = ast.parse(src.read_text())
    mod.body = [
        f
        for f in mod.body
        if isinstance(f, ast.FunctionDef) and f.name in ("_pack", "_restore")
    ]
    tl = SimpleNamespace(
        arange=np.arange,
        where=np.where,
        range=range,
        program_id=lambda _: tl.pid,
        load=read,
        store=write,
        int64=np.int64,
        float32=np.float32,
        bfloat16=np.float32,
    )
    output = {"tl": tl}
    exec(compile(Strip().visit(mod), src.name, "exec"), output)
    return output["_pack"], output["_restore"], tl


# Decoding is numerical only up to the final BF16 store. Device checks use byte equality.
def decode(a):
    sign = np.where(a & 128, -1.0, 1.0)
    m = (a & 7) / 8.0
    e = (a >> 3) & 15
    return (sign * np.where(e, (1 + m) * np.exp2(e.astype(int) - 7), m / 64)).astype(
        "f"
    )


@pytest.mark.parametrize("slot,n,block", [(7, 5, 16), (129, 129, 128), (257, 249, 128)])
@pytest.mark.parametrize("world,heads,dim", [(8, 3, 256), (4, 5, 128), (2, 7, 32)])
def test_packed_rows_all_ranks(slot, n, block, world, heads, dim):
    pack, restore, tl = kernels()
    rng = np.random.default_rng(584)
    total = world * heads
    words = dim // 4
    stride = total * 2 + 5
    send = []
    truth = []
    for src in range(world):
        start = src * 48000000
        end = start + 101
        ids = rng.integers(start - 1, end + 1, (world * slot, stride), dtype=np.int64)
        ids[:5, 2 * (heads * src)] = [-1, start, end - 1, end, start - 1]
        ids = ids[:, 0 : total * 2 : 2]
        w = rng.integers(0, 127, (101, dim), dtype="u1")
        w[:, ::2] |= 128
        w[:, :8] = [0, 128, 1, 129, 7, 135, 126, 254]
        scales = rng.uniform(0, 1, 101).astype("f")
        packed = np.full((world, slot * heads * (words + 1)), -777, dtype="i4")
        # Exercise scalar and non-trivial ID strides and incomplete last blocks.
        for pid in range(3):
            tl.pid = pid
            pack(
                Pointer(w.view("i4")),
                Pointer(scales.view("i4")),
                Pointer(ids.base),
                Pointer(packed),
                start,
                end,
                len(ids) * heads,
                slot * heads,
                stride,
                2,
                heads * src,
                block,
                3,
                heads,
                words,
            )
        sel = ids[:, src * heads : src * heads + heads].reshape(world, -1)
        valid = (sel >= start) & (sel < end)
        local = np.where(valid, sel - start, 0)
        raw = np.where(valid[:, :, None], w[local], 0)
        gain = np.where(valid, scales[local], np.float32(0))
        assert (
            packed[:, : slot * heads * words].copy().view("u1").reshape(world, -1, dim)
            == raw
        ).all()
        assert (packed[:, slot * heads * words :].view("f") == gain).all()
        send.append(packed)
        truth.append((decode(raw) * gain[..., None]).reshape(world, slot, heads, dim))
    for dst in range(world):
        slab = np.stack([x[dst] for x in send])
        out = np.empty((n, total, dim), dtype="f")
        float_view = Pointer(decode(slab.view("u1")))
        for pid in range((n * total + 7) // 8):
            tl.pid = pid
            restore(
                float_view,
                Pointer(slab.view("f")),
                Pointer(out),
                n * total,
                slot * heads,
                8,
                heads,
                total,
                dim,
            )
        expected = np.concatenate([x[dst, :n] for x in truth], axis=1)
        assert np.array_equal(out.view("u4"), expected.view("u4"))
