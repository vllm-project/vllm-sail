# SPDX-License-Identifier: Apache-2.0
"""Graph-safe read views and dynamic SWA gathers for HS64 target verification."""

import hashlib
from functools import lru_cache
from pathlib import Path

import torch
from vllm.triton_utils import tl, triton


def geometry(pages, height, width, stride, extent):
    """Use size/stride metadata only. extent is bytes from data_ptr to backing end."""
    if (height, width) not in ((32, 528), (32, 288), (64, 288)):
        return None
    if stride != 50688 or pages <= 0 or pages * height >= 2**31:
        return None
    span = (pages - 1) * stride + height * width
    if span > extent:
        return None
    unit = 16 if width == 528 else 32
    if span > unit * 2**32 or span // width >= 2**31:
        return "gather" if width == 528 else None
    return "view"


def strategy(swa, ca):
    """Choose only by allocator metadata, never by the ids in a captured graph."""

    def inspect(cache):
        if cache is None or cache.ndim != 4 or cache.element_size() != 1:
            return None
        pages, h, heads, width = cache.shape
        if heads != 1 or cache.stride(1) != width or cache.stride(-1) != 1:
            return None
        if cache.data_ptr() % 16 or cache.storage_offset() < 0:
            return None
        return geometry(
            pages,
            h,
            width,
            cache.stride(0),
            cache.untyped_storage().nbytes() - cache.storage_offset(),
        )

    if inspect(ca) != "view" or ca.shape[-1] != 288:
        return None
    plan = inspect(swa)
    return plan if plan and swa.shape[-1] == 528 else None


def layout(pages, page, width, pitch):
    # The 1017 cache stores each row as one 528- or 288-byte record.
    # Only the page-to-page pitch differs, and it is an integral number of records.
    assert (page, width) in ((32, 528), (32, 288), (64, 288))
    assert type(pages) is int and pages > 0 and pitch == 50688 and pitch % width == 0
    jump = pitch // width
    unit = 32 if width == 528 else 16
    assert jump >= page and jump % unit == page % unit == 0
    size = (pages - 1) * jump + page
    assert size * width == (pages - 1) * pitch + page * width and size % unit == 0
    assert size < 2**31 and size * width <= (1 << 32) * (16 if width == 528 else 32)
    return size // unit, unit, jump


@triton.jit
def linear_slots26(
    SWA,
    CA,
    SOUT,
    COUT,
    STRIDE_S,
    STRIDE_C,
    SWMAX,
    CAMAX,
    NS: tl.constexpr,
    LOG_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    # Both sections occupy an integral number of programs. A program handles only one type.
    if start < NS:
        off = start + tl.arange(0, BLOCK)
        x = tl.load(SWA + ((off >> 7) * STRIDE_S + (off & 127)))
        y = (x >> 5) * 96 + (x & 31)
        tl.store(SOUT + off, tl.where((x >= 0) & (x < SWMAX), y, -1))
    else:
        off = (start - NS) + tl.arange(0, BLOCK)
        x = tl.load(CA + ((off >> 9) * STRIDE_C + (off & 511)))
        y = (x >> LOG_C) * 176 + (x & ((1 << LOG_C) - 1))
        tl.store(COUT + off, tl.where((x >= 0) & (x < CAMAX), y, -1))


def packed_view(t):
    p, h, k, w = t.shape
    count, unit, jump = layout(p, h, w, t.stride(0))
    assert k == 1 and t.stride(3) == 1 and t.stride(1) == w and t.element_size() == 1
    assert t.storage_offset() + count * unit * w <= t.untyped_storage().nbytes()
    out = t.as_strided((count, unit, 1, w), (unit * w, w, w, 1))
    assert out.is_contiguous() and out.data_ptr() == t.data_ptr()
    return out


def convert_slots(t):
    """Convert indices generated for this invocation. Preserve all sentinels and source memory."""
    import torch

    z = t.copy()
    swa = t["k_cache"]
    a = t["indices_in_kvcache"]
    ca = t["extra_k_cache"]
    b = t["extra_indices_in_kvcache"]
    n = a.shape[0]
    assert (
        n in (64, 128)
        and a.shape == (n, 128)
        and a.dtype == torch.int32
        and a.stride(1) == 1
    )
    assert a.device == swa.device and swa.shape[1:] == (32, 1, 528)
    z["k_cache"] = packed_view(swa)
    ao = torch.empty((n, 128), device=a.device, dtype=torch.int32)
    z["indices_in_kvcache"] = ao
    total = a.numel()
    if ca is not None:
        assert (
            b.shape == (n, 512)
            and b.device == a.device == ca.device
            and b.dtype == a.dtype
            and b.stride(1) == 1
        )
        assert ca.shape[1] in (32, 64) and ca.shape[2:] == (1, 288)
        z["extra_k_cache"] = packed_view(ca)
        bo = torch.empty((n, 512), device=b.device, dtype=torch.int32)
        z["extra_indices_in_kvcache"] = bo
        log = ca.shape[1].bit_length() - 1
        end = ca.shape[0] * ca.shape[1]
        total += b.numel()
    else:
        assert b is None and t["extra_topk_length"] is None
        b = a
        bo = ao
        log = 5
        end = 0
    assert a.numel() % 256 == total % 256 == 0
    linear_slots26[(total // 256,)](
        a,
        b,
        ao,
        bo,
        a.stride(0),
        b.stride(0),
        swa.shape[0] * 32,
        end,
        a.numel(),
        log,
        256,
        num_warps=4,
    )
    return z


@triton.jit
def _stage(
    SWA,
    SI,
    LENGTH,
    CI,
    OUT,
    SO,
    CO,
    SS,
    CS,
    SMAX,
    CMAX,
    N: tl.constexpr,
    LOG_C: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < N * 128 // ROWS:
        i = pid * ROWS + tl.arange(0, ROWS)
        r = i >> 7
        c = i & 127
        delta = r & 3
        first = r - delta
        slot = tl.load(SI + r * SS + c)
        length = tl.load(LENGTH + r)
        base_len = tl.load(LENGTH + first)
        valid = (c < length) & (slot >= 0) & (slot < SMAX)
        # DSpark verification often shares a sliding prefix. No page or request
        # order is assumed. Reuse a row only on exact physical-id equality.
        shifted = (c + delta) & 127
        s = tl.load(SI + first * SS + shifted)
        t = tl.load(SI + first * SS + c)
        hit1 = (shifted < base_len) & (s == slot)
        hit2 = (c < base_len) & (t == slot)
        hit = (delta != 0) & (hit1 | hit2)
        dest = tl.where(hit, first * 128 + tl.where(hit1, shifted, c), i)
        tl.store(SO + i, tl.where(valid, dest, -1))
        copy = valid & (~hit)
        # Byte pitches may exceed 64 GiB for a complete allocator. Read at
        # the original int64 address and preserve all 528 bytes, including scales.
        x = tl.where(copy, slot, 0).to(tl.int64)
        src = (x >> 5) * 12672 + (x & 31) * 132
        dst = i * 132
        # Initialize zero as well for masked/sentinel speculative loads.
        write = copy | (i == 0)
        k = tl.arange(0, 128)
        values = tl.load(SWA + src[:, None] + k[None, :], copy[:, None], other=0)
        tl.store(OUT + dst[:, None] + k[None, :], values, write[:, None])
        tail = tl.arange(0, 4)
        scales = tl.load(
            SWA + src[:, None] + 128 + tail[None, :], copy[:, None], other=0
        )
        tl.store(OUT + dst[:, None] + 128 + tail[None, :], scales, write[:, None])
    else:
        off = (pid - N * 128 // ROWS) * 256 + tl.arange(0, 256)
        b = tl.load(CI + (off >> 9) * CS + (off & 511))
        valid_b = (b >= 0) & (b < CMAX)
        b = tl.where(valid_b, b, 0)
        mapped = (b >> LOG_C) * 176 + (b & ((1 << LOG_C) - 1))
        tl.store(CO + off, tl.where(valid_b, mapped, -1))


def adapt(kwargs, *, exercise_gather=False):
    """Pass through unknown layouts unchanged. All control flow uses static metadata."""
    swa = kwargs.get("k_cache")
    ca = kwargs.get("extra_k_cache")
    kind = strategy(swa, ca)
    if kind is None:
        return kwargs
    a = kwargs.get("indices_in_kvcache")
    b = kwargs.get("extra_indices_in_kvcache")
    ln = kwargs.get("topk_length")
    if a is None or b is None or ln is None or a.ndim != 2:
        return kwargs
    n = a.shape[0]
    if not (
        n in (64, 128)
        and a.shape == (n, 128)
        and b.shape == (n, 512)
        and a.stride(1) == b.stride(1) == 1
        and 128 <= a.stride(0) < 2**23
        and 512 <= b.stride(0) < 2**23
        and a.dtype == b.dtype == ln.dtype == torch.int32
        and ln.is_contiguous()
        and ln.numel() == n
        and swa.dtype == torch.float8_e4m3fn
        and ca.dtype == torch.uint8
        and a.device == swa.device == ca.device == b.device == ln.device
        and a.is_cuda
    ):
        return kwargs
    if kind == "view" and not exercise_gather:
        return convert_slots(kwargs)
    out = kwargs.copy()
    out["extra_k_cache"] = packed_view(ca)
    ao = torch.empty((n, 128), device=a.device, dtype=torch.int32)
    bo = torch.empty((n, 512), device=a.device, dtype=torch.int32)
    rows = torch.empty((n * 4, 32, 1, 132), device=a.device, dtype=torch.int32)
    _stage[(n * 128 // 8 + n * 512 // 256,)](
        swa.view(torch.int32),
        a,
        ln,
        b,
        rows,
        ao,
        bo,
        a.stride(0),
        b.stride(0),
        swa.shape[0] * 32,
        ca.shape[0] * ca.shape[1],
        n,
        ca.shape[1].bit_length() - 1,
        8,
        num_warps=4,
    )
    out.update(
        k_cache=rows.view(swa.dtype), indices_in_kvcache=ao, extra_indices_in_kvcache=bo
    )
    return out


class TargetHS64:
    def __init__(self, device):
        import torch

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare HS64 dummy tensors before graph capture")
        self.device = device
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.ids = torch.full((128, 512), -1, dtype=torch.int32, device=device)
        self.lengths = torch.zeros((128,), dtype=torch.int32, device=device)
        self.pad = torch.zeros((2, 50688), device=device, dtype=torch.uint8)[
            :, :18432
        ].view(2, 64, 1, 288)

    def inputs(self, i, kw):
        """None selects the original call. This helper never edits upstream metadata."""
        import torch

        q = kw.get("q")
        if (
            q is None
            or q.ndim != 3
            or q.shape[1:] != (64, 512)
            or q.device != self.device
            or q.dtype != torch.bfloat16
        ):
            return None
        n = q.shape[0]
        if (
            not 0 <= i < 40
            or n not in (64, 128)
            or self.sms > n
            or torch.is_grad_enabled()
        ):
            return None
        if (
            kw.get("use_fp8_compute")
            or kw.get("enable_q_norm")
            or kw.get("num_per_channels") != 4096
        ):
            return None
        if i >= 2:
            return (
                kw
                if kw.get("extra_k_cache") is not None
                and kw.get("extra_topk_length") is not None
                else None
            )
        if any(
            kw.get(k) is not None
            for k in ("extra_k_cache", "extra_indices_in_kvcache", "extra_topk_length")
        ):
            return None
        # Stage only SWA. Empty CA keeps the common adapter's geometry guard intact.
        return dict(
            kw,
            extra_k_cache=self.pad,
            extra_indices_in_kvcache=self.ids[:n],
            extra_topk_length=self.lengths[:n],
        )

    def convert(self, i, kw):
        staged = self.inputs(i, kw)
        if staged is None:
            return kw
        out = adapt(staged)
        if out is staged:
            return kw
        if i < 2:
            out.update(
                extra_k_cache=None,
                extra_indices_in_kvcache=None,
                extra_topk_length=None,
            )
        return out


@lru_cache(maxsize=1)
def _known_wheel():
    import flash_mla_cuda

    path = Path(flash_mla_cuda.__file__)
    with path.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "6e4b2c6ae35b7767e72c3da62072365a740f605bd4644bf25432562b90665880"
        )


@lru_cache(maxsize=8)
def _workspace(device):
    return TargetHS64(device)


def compact_target(layer, kwargs):
    # Avoid I/O and graph-external tensor allocation on a cold capture.
    q = kwargs["q"]
    if not 0 <= layer.layer_id < 40 or not layer._nvfp4_kv or layer._direct_int_kv:
        return kwargs
    if torch.cuda.is_current_stream_capturing():
        state = getattr(layer, "_sail_hs64_workspace", None)
        if state is None or state.device != q.device:
            return kwargs
    else:
        if not _known_wheel():
            return kwargs
        state = _workspace(q.device)
        layer._sail_hs64_workspace = state
    return state.convert(layer.layer_id, kwargs)
