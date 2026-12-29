# SPDX-License-Identifier: Apache-2.0
"""Graph-safe read views and dynamic SWA gathers for HS64 target verification."""

import hashlib
from functools import lru_cache
from pathlib import Path

import torch
from vllm.triton_utils import tl, triton

# FlashMLA's packed view and address units are independent of allocator pages.
# Record bytes -> (rows per kernel page, bytes per 32-bit address unit).
_HS64_FORMATS = {528: (32, 16), 288: (16, 32)}


def layout(pages, page, width, pitch):
    """Return (kernel pages, rows per kernel page, physical rows per allocator stride)."""
    if width not in _HS64_FORMATS or pages <= 0 or page <= 0:
        return None
    unit, _ = _HS64_FORMATS[width]
    jump, remainder = divmod(pitch, width)
    if remainder or jump < page or jump % unit or page % unit:
        return None
    # The view ends at the last real row, even for a layer at a nonzero offset.
    size = (pages - 1) * jump + page
    return size // unit, unit, jump


def geometry(pages, height, width, stride, extent):
    """Use size/stride metadata only. extent is bytes from data_ptr to backing end."""
    plan = layout(pages, height, width, stride)
    if plan is None or pages * height >= 2**31:
        return None
    count, rows, _ = plan
    span = count * rows * width
    if span > extent:
        return None
    _, address_unit = _HS64_FORMATS[width]
    if span > address_unit * 2**32 or count * rows >= 2**31:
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


@triton.jit
def _page_offset(slot, PAGE_ROWS: tl.constexpr, PITCH: tl.constexpr, ROW: tl.constexpr):
    # PITCH and ROW are in records for a view, int32 words for a gather.
    if PITCH == PAGE_ROWS * ROW:
        return slot * ROW
    return (slot // PAGE_ROWS) * PITCH + (slot % PAGE_ROWS) * ROW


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
    S_COLS: tl.constexpr,
    C_COLS: tl.constexpr,
    S_ROWS: tl.constexpr,
    S_JUMP: tl.constexpr,
    C_ROWS: tl.constexpr,
    C_JUMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    # Both sections occupy an integral number of programs. A program handles only one type.
    if start < NS:
        off = start + tl.arange(0, BLOCK)
        x = tl.load(SWA + (off // S_COLS) * STRIDE_S + off % S_COLS)
        valid = (x >= 0) & (x < SWMAX)
        y = _page_offset(tl.where(valid, x, 0), S_ROWS, S_JUMP, 1)
        tl.store(SOUT + off, tl.where(valid, y, -1))
    else:
        off = (start - NS) + tl.arange(0, BLOCK)
        x = tl.load(CA + (off // C_COLS) * STRIDE_C + off % C_COLS)
        valid = (x >= 0) & (x < CAMAX)
        y = _page_offset(tl.where(valid, x, 0), C_ROWS, C_JUMP, 1)
        tl.store(COUT + off, tl.where(valid, y, -1))


def _packed_view_and_jump(t):
    p, h, k, w = t.shape
    plan = layout(p, h, w, t.stride(0))
    assert plan is not None
    count, unit, jump = plan
    assert k == 1 and t.stride(3) == 1 and t.stride(1) == w and t.element_size() == 1
    assert count * unit < 2**31 and count * unit * w <= _HS64_FORMATS[w][1] * 2**32
    assert t.storage_offset() + count * unit * w <= t.untyped_storage().nbytes()
    out = t.as_strided((count, unit, 1, w), (unit * w, w, w, 1))
    assert out.is_contiguous() and out.data_ptr() == t.data_ptr()
    return out, jump


def packed_view(t):
    """Return the packed tensor for callers that only need the zero-copy view."""
    return _packed_view_and_jump(t)[0]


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
    assert a.device == swa.device and swa.shape[2:] == (1, 528)
    z["k_cache"], s_jump = _packed_view_and_jump(swa)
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
        assert ca.shape[2:] == (1, 288)
        z["extra_k_cache"], c_jump = _packed_view_and_jump(ca)
        bo = torch.empty((n, 512), device=b.device, dtype=torch.int32)
        z["extra_indices_in_kvcache"] = bo
        c_rows = ca.shape[1]
        end = ca.shape[0] * ca.shape[1]
        total += b.numel()
    else:
        assert b is None and t["extra_topk_length"] is None
        b = a
        bo = ao
        c_rows, c_jump = swa.shape[1], s_jump
        end = 0
    assert a.numel() % 256 == total % 256 == 0
    linear_slots26[(total // 256,)](
        a,
        b,
        ao,
        bo,
        a.stride(0),
        b.stride(0),
        swa.shape[0] * swa.shape[1],
        end,
        a.numel(),
        a.shape[1],
        b.shape[1],
        swa.shape[1],
        s_jump,
        c_rows,
        c_jump,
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
    NS: tl.constexpr,
    S_COLS: tl.constexpr,
    C_COLS: tl.constexpr,
    S_ROWS: tl.constexpr,
    S_PITCH_WORDS: tl.constexpr,
    S_ROW_WORDS: tl.constexpr,
    C_ROWS: tl.constexpr,
    C_JUMP: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < NS // ROWS:
        i = pid * ROWS + tl.arange(0, ROWS)
        r = i // S_COLS
        c = i % S_COLS
        delta = r & 3
        first = r - delta
        slot = tl.load(SI + r * SS + c)
        length = tl.load(LENGTH + r)
        base_len = tl.load(LENGTH + first)
        valid = (c < length) & (slot >= 0) & (slot < SMAX)
        # DSpark verification often shares a sliding prefix. No page or request
        # order is assumed. Reuse a row only on exact physical-id equality.
        shifted = (c + delta) % S_COLS
        s = tl.load(SI + first * SS + shifted)
        t = tl.load(SI + first * SS + c)
        hit1 = (shifted < base_len) & (s == slot)
        hit2 = (c < base_len) & (t == slot)
        hit = (delta != 0) & (hit1 | hit2)
        dest = tl.where(hit, first * S_COLS + tl.where(hit1, shifted, c), i)
        tl.store(SO + i, tl.where(valid, dest, -1))
        copy = valid & (~hit)
        # Byte pitches may exceed 64 GiB for a complete allocator. Read at
        # the original int64 address and preserve all 528 bytes, including scales.
        x = tl.where(copy, slot, 0).to(tl.int64)
        src = _page_offset(x, S_ROWS, S_PITCH_WORDS, S_ROW_WORDS)
        dst = i * S_ROW_WORDS
        # Initialize zero as well for masked/sentinel speculative loads.
        write = copy | (i == 0)
        # MXFP8 records store 512 data bytes followed by the scale bytes.
        DATA_WORDS: tl.constexpr = 512 // 4
        k = tl.arange(0, DATA_WORDS)
        values = tl.load(SWA + src[:, None] + k[None, :], copy[:, None], other=0)
        tl.store(OUT + dst[:, None] + k[None, :], values, write[:, None])
        tail = tl.arange(0, S_ROW_WORDS - DATA_WORDS)
        scales = tl.load(
            SWA + src[:, None] + DATA_WORDS + tail[None, :], copy[:, None], other=0
        )
        tl.store(
            OUT + dst[:, None] + DATA_WORDS + tail[None, :], scales, write[:, None]
        )
    else:
        off = (pid - NS // ROWS) * 256 + tl.arange(0, 256)
        b = tl.load(CI + (off // C_COLS) * CS + off % C_COLS)
        valid_b = (b >= 0) & (b < CMAX)
        b = tl.where(valid_b, b, 0)
        mapped = _page_offset(b, C_ROWS, C_JUMP, 1)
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
    out["extra_k_cache"], c_jump = _packed_view_and_jump(ca)
    ao = torch.empty((n, 128), device=a.device, dtype=torch.int32)
    bo = torch.empty((n, 512), device=a.device, dtype=torch.int32)
    # Use the strides of the actual int32 source, including any inter-page gap.
    words = swa.squeeze(2).view(torch.int32)
    unit, _ = _HS64_FORMATS[swa.shape[-1]]
    rows = torch.empty(
        (a.numel() // unit, unit, 1, words.shape[-1]),
        device=a.device,
        dtype=torch.int32,
    )
    _stage[(a.numel() // 8 + b.numel() // 256,)](
        words,
        a,
        ln,
        b,
        rows,
        ao,
        bo,
        a.stride(0),
        b.stride(0),
        swa.shape[0] * swa.shape[1],
        ca.shape[0] * ca.shape[1],
        a.numel(),
        a.shape[1],
        b.shape[1],
        swa.shape[1],
        words.stride(0),
        words.stride(1),
        ca.shape[1],
        c_jump,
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
        # A single compact, never-indexed CA page for pure SWA layers.
        self.pad = torch.zeros(
            (1, _HS64_FORMATS[288][0], 1, 288), device=device, dtype=torch.uint8
        )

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
