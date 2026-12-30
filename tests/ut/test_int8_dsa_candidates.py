# SPDX-License-Identifier: Apache-2.0
"""INT8 page skipping must preserve logical token positions and candidate masks."""

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function
from vllm_sail import envs

OPS = "vllm_sail/attention/ops/"


@pytest.mark.parametrize("pages", [32, 63, 65, 8193])
def test_unsupported_page_geometry_uses_original_scorer(monkeypatch, pages):
    monkeypatch.setenv("VLLM_SAIL_DSA_PAGE_PRUNE", "1")
    score = function(OPS + "page_prune.py", "score_pages", {"sail_envs": envs})
    q = NS(is_cuda=True, shape=(2, 1, 32, 128), ndim=4)
    tables = NS(shape=(2, pages), ndim=2)
    assert (
        score(q, None, q, None, tables, object(), 8, pages * 64, 512, "auto", 7) is None
    )


def test_disabled_fast_paths_do_not_inspect_inputs(monkeypatch):
    for name in ("DSA_PAGE_PRUNE", "DSA_VALID_MASK"):
        monkeypatch.setenv(f"VLLM_SAIL_{name}", "0")
    ns = {"sail_envs": envs}
    score = function(OPS + "page_prune.py", "score_pages", ns)
    mask = function(OPS + "valid_mask.py", "try_valid_mask", ns)
    assert score(None, None, None, None, None, None, 8, 4096, 512, "auto", 7) is None
    assert not mask(None, None, None, 8, 1, 512)


@pytest.mark.parametrize(
    "shape,dtype,device,strides",
    [
        ((2,), "fp32", "cuda:0", (1,)),
        ((2, 4095), "fp32", "cuda:0", (4096, 1)),
        ((2, 4096), "bf16", "cuda:0", (4096, 1)),
        ((2, 4096), "fp32", "cuda:1", (4096, 1)),
        ((2, 4096), "fp32", "cuda:0", (8192, 2)),
        ((2, 4096), "fp32", "cuda:0", (4095, 1)),
    ],
)
def test_invalid_native_scores_fail_before_inplace_launch(
    shape, dtype, device, strides
):
    restore = function(
        OPS + "page_prune.py",
        "_restore_scores",
        {"torch": NS(float32="fp32"), "_reverse": {}},
    )
    scores = NS(
        shape=shape,
        dtype=dtype,
        device=device,
        stride=lambda dim=None: strides if dim is None else strides[dim],
    )
    with pytest.raises(RuntimeError, match="non-overlapping FP32"):
        restore(scores, NS(device="cuda:0"), NS(shape=(2, 64)), None)


@pytest.mark.parametrize("row_stride", [4096, 4224])
def test_restore_preserves_native_row_stride(row_stride):
    calls = []

    def launch(*args, **kwargs):
        calls.append((args, kwargs))

    restore = function(
        OPS + "page_prune.py",
        "_restore_scores",
        {"torch": NS(float32="fp32"), "_reverse": {(2,): launch}},
    )
    scores = NS(
        shape=(2, 4096),
        dtype="fp32",
        device="cuda:0",
        stride=lambda dim: (row_stride, 1)[dim],
    )
    ctx, bits, back = NS(device="cuda:0"), NS(shape=(2, 64)), object()
    restore(scores, ctx, bits, back)
    args, kwargs = calls.pop()
    assert args == (scores, ctx, bits, back, row_stride, 64, 2048)
    assert kwargs == {"num_warps": 8}
    assert not calls


@pytest.mark.requires_runtime
@pytest.mark.ppu
def test_compaction_restores_dense_candidate_positions(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a device")
    from vllm_sail.attention.ops.page_prune import _mark, _pack, _restore_scores
    from vllm_sail.attention.ops.valid_mask import try_valid_mask

    monkeypatch.setenv("VLLM_SAIL_DSA_VALID_MASK", "1")
    pages, rows = 128, 4
    width = pages * 64
    opts = dict(device="cuda", dtype=torch.int32)
    ends = torch.tensor([0, 63, 4161, width], **opts)
    # Duplicates, holes, a partial final page and a clamped overflow candidate.
    ids = torch.tensor([[-1, 1, 1, 7, 257, 512, 520, width // 8]] * rows, **opts)
    table = torch.arange(pages, **opts).repeat(rows, 1)
    bits, packed, back = [torch.zeros_like(table) for _ in range(3)]
    compact = torch.empty_like(ends)
    _mark[(rows,)](ids, bits, ids.stride(0), pages, ids.shape[1])
    _pack[(rows,)](table, ends, bits, packed, compact, back, pages, num_warps=8)
    assert compact.tolist() == [0, 63, 193, 320]

    # Simulate scores that identify each original token even after compaction.
    packed_cols = packed[:, :, None] * 64 + torch.arange(64, **opts)
    scores = packed_cols.reshape(rows, width).float()
    _restore_scores(scores, ends, bits, back)
    cols = torch.arange(width, **opts)
    visible = cols < ends[:, None]
    keep = ((cols // 8) == ids[:, :, None]).any(dim=1) | (cols == width - 1)
    expected = torch.where(keep, cols.float(), -torch.inf)
    assert torch.equal(scores[visible], expected[visible])

    dense = cols.float().repeat(rows, 1)
    assert try_valid_mask(dense, ends, ids, 8, 1, 512)
    assert torch.equal(dense[visible], expected[visible])
    assert torch.equal(dense[~visible], cols.float().expand_as(dense)[~visible])
