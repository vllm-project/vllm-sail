# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark full-vocabulary greedy draft selection with runtime vocabulary and draft width."""

import torch
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.triton_utils import tl, triton


def _eligible(model, spec, logits, prev, output, indices):
    if (
        spec.model is not model
        or spec.num_speculative_steps <= 0
        or not 0 < spec.vocab_size < 2**31
        or spec.draft_logits is not None
        or spec.acceptance_estimator is not None
        or spec.draft_watermarker is not None
        or spec.use_confidence_head
        or spec.enable_adaptive_verification
        or spec._d2t_scatter_index is not None
        or spec._sharded_sequential_comm is not None
        or spec._fuse_markov_bias
        or getattr(spec, "_draft_topk", None) is not None
        or getattr(model, "has_recurrent_markov_head", False)
        or hasattr(model, "apply_output_logit_transform")
        or torch.is_grad_enabled()
        or get_tensor_model_parallel_world_size() != 1
    ):
        return False
    if (
        logits.ndim != 3
        or logits.shape[0] <= 0
        or logits.shape[1:] != (spec.num_speculative_steps, spec.vocab_size)
        or not logits.is_cuda
        or logits.dtype != torch.bfloat16
        or logits.stride(-1) != 1
        or logits.stride(0) < spec.vocab_size
        or logits.shape[0] * triton.cdiv(spec.vocab_size, 4096) >= 2**31
        or triton.cdiv(spec.vocab_size, 4096) > 65535
        or output.shape != logits.shape[:2]
        or output.dtype != torch.int64
        or output.stride(1) != 1
        or output.stride(0) < output.shape[1]
        or output.device != logits.device
        or prev.ndim != 1
        or prev.device != logits.device
        or prev.dtype not in (torch.int32, torch.int64)
        or torch.cuda.get_device_capability(logits.device) != (8, 9)
    ):
        return False
    if indices is None:
        if prev.shape[0] != output.shape[0]:
            return False
    elif (
        indices.device != prev.device
        or indices.dtype not in (torch.int32, torch.int64)
        or indices.shape != (output.shape[0],)
    ):
        return False
    w1 = model.model.markov_head.markov_w1
    if (
        type(w1) is not torch.nn.Embedding
        or w1.max_norm is not None
        or w1.padding_idx is not None
        or w1._forward_hooks
        or w1._forward_pre_hooks
    ):
        return False
    w2 = model.markov_bias_weight()
    return all(
        w is not None
        and w.device == logits.device
        and w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.shape == (spec.vocab_size, w1.embedding_dim)
        and 0 < w1.embedding_dim <= 4096
        and w.is_contiguous()
        for w in (w1.weight, w2)
    )


def greedy_chain(model, spec, base_logits, prev, out_tokens, prev_indices):
    """Return actual per-step embeddings. Decline before writing any output."""
    if not _eligible(model, spec, base_logits, prev, out_tokens, prev_indices):
        return None
    if prev_indices is not None:
        prev = prev[prev_indices]
    weight = model.model.markov_head.markov_w1.weight
    embeds = [model.markov_embed(prev)]
    steps = base_logits.shape[1]
    for i in range(steps):
        logits = base_logits[:, i]
        # Keep the original projection order and the full-vocab mapping.
        bias = model.markov_bias(embeds[i])
        dest = out_tokens[:, i]
        if i + 1 < steps:
            _, emb = _next_pair(logits, bias, dest, weight)
            embeds.append(emb)
        else:
            _column(logits, bias, dest)
    return torch.stack(embeds, dim=1)


@triton.jit
def _add_partial(
    X,
    B,
    PV,
    PI,
    N: tl.constexpr,
    SX: tl.constexpr,
    SB: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * SX + col, col < N, float("-inf"))
    b = tl.load(B + row.to(tl.int64) * SB + col, col < N, 0.0)
    # The BF16 rounding is significant. Ties must still select the first ID.
    a = (x.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    a = tl.where(a != a, float("-inf"), a)
    index = tl.argmax(a, axis=0)
    tl.store(PV + row * SPLITS + part, tl.max(a, axis=0))
    tl.store(PI + row * SPLITS + part, part * BLOCK + index)


@triton.jit
def _finish_column(
    PV, PI, Y, SPLITS: tl.constexpr, BLOCK: tl.constexpr, STRIDE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(PV + row * SPLITS + col, col < SPLITS, float("-inf"))
    part = tl.argmax(value, axis=0)
    tl.store(
        Y + row.to(tl.int64) * STRIDE, tl.load(PI + row * SPLITS + part).to(tl.int64)
    )


def _column(x, b, y):
    assert x.ndim == 2 and x.shape == b.shape and x.dtype == b.dtype == torch.bfloat16
    assert (
        x.is_cuda
        and x.device == b.device == y.device
        and x.stride(1) == b.stride(1) == 1
    )
    n, v = x.shape
    assert (
        n > 0
        and v > 0
        and y.shape == (n,)
        and y.stride(0) > 0
        and y.dtype == torch.int64
    )
    width = 4096
    splits = triton.cdiv(v, width)
    val = x.new_empty((n, splits), dtype=torch.float32)
    idx = x.new_empty((n, splits), dtype=torch.int32)
    _add_partial[(n, splits)](
        x, b, val, idx, v, x.stride(0), b.stride(0), splits, width, num_warps=4
    )
    _finish_column[(n,)](
        val, idx, y, splits, triton.next_power_of_2(splits), y.stride(0), num_warps=1
    )
    return y


@triton.jit
def _finish_next(
    PV,
    PI,
    W1,
    Y,
    E,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    VOCAB: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(PV + row * SPLITS + col, col < SPLITS, float("-inf"))
    part = tl.argmax(values, axis=0)
    idx = tl.load(PI + row * SPLITS + part)
    tl.store(Y + row.to(tl.int64) * STRIDE, idx.to(tl.int64))
    off = tl.arange(0, TILE)
    ok = (idx >= 0) & (idx < VOCAB)
    src = tl.where(ok, idx, 0).to(tl.int64) * DIM
    v = tl.load(W1 + src + off, ok & (off < DIM), 0.0)
    tl.store(E + row.to(tl.int64) * DIM + off, v, off < DIM)


def _next_pair(x, b, y, w):
    assert (
        x.ndim == 2
        and x.shape == b.shape
        and x.dtype == b.dtype == w.dtype == torch.bfloat16
    )
    assert (
        x.is_cuda
        and x.device == b.device == y.device == w.device
        and x.stride(1) == b.stride(1) == 1
    )
    n, v = x.shape
    assert (
        n > 0
        and v > 0
        and y.shape == (n,)
        and y.stride(0) > 0
        and y.dtype == torch.int64
    )
    assert w.is_contiguous() and w.ndim == 2 and w.shape[0] == v
    dim = w.shape[1]
    width = 4096
    splits = triton.cdiv(v, width)
    val = x.new_empty((n, splits), dtype=torch.float32)
    idx = x.new_empty((n, splits), dtype=torch.int32)
    e = w.new_empty((n, dim))
    _add_partial[(n, splits)](
        x, b, val, idx, v, x.stride(0), b.stride(0), splits, width, num_warps=4
    )
    _finish_next[(n,)](
        val,
        idx,
        w,
        y,
        e,
        splits,
        triton.next_power_of_2(splits),
        v,
        dim,
        triton.next_power_of_2(dim),
        y.stride(0),
        num_warps=4,
    )
    return y, e
