# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep eager SWA replay rows compact through the last collapse and norm."""

from contextvars import ContextVar
from functools import wraps


def _extent(total, live):
    # One zero row preserves the norm's signed zeros for discarded tokens.
    # Keep the same reduction regime as the full-size operation.
    size = max(256, live + 1)
    return size if 0 < live and size < total else None


def _expand(out, rows, total):
    return out.new_zeros((total, *out.shape[1:])).index_copy_(
        0, rows, out[: rows.numel()]
    )


def _pad(torch, data, live, size):
    return torch.cat((data[:live], data.new_zeros((size - live, *data.shape[1:]))))


def _restore(result, rows, total, size):
    y = result[0] if isinstance(result, tuple) else result
    if y.ndim != 2 or y.shape[0] != size:
        raise RuntimeError(
            "Unexpected final normalization output during bounded replay"
        )
    live = rows.numel()
    output = y[live : live + 1].expand(total, -1).clone()
    output.index_copy_(0, rows, y[:live])
    return (output, *result[1:]) if isinstance(result, tuple) else output


def _run_layers(torch, replay, batch, inputs):
    rows = batch.rows
    if batch.run_graph is not None:
        return batch.run_graph(rows, inputs)
    gathered = [None if x is None else x.index_select(0, rows) for x in inputs]
    if batch.num_padded is not None and batch.num_padded > rows.numel():
        gathered = [
            None if x is None else _pad(torch, x, rows.numel(), batch.num_padded)
            for x in gathered
        ]
    return replay.run_layers(*gathered)


def _bind(core, replay, torch, contexts):
    # Only the core invocation that requested compaction may restore its output.
    pending = ContextVar("dsv41_replay_head", default=None)
    original_forward, original_run = core.forward, replay._run

    @wraps(original_run)
    def run(hidden_states, *states):
        if torch.compiler.is_compiling() or contexts.in_piecewise_cudagraph():
            return original_run(hidden_states, *states)
        state, batch = pending.get(), replay.replay_batch
        if (
            state is None
            or state
            or batch is None
            or not isinstance(hidden_states, torch.Tensor)
        ):
            return original_run(hidden_states, *states)
        rows = batch.rows
        total, live = hidden_states.shape[0], rows.numel()
        size = _extent(total, live)
        if (
            size is None
            or rows.ndim != 1
            or rows.dtype not in (torch.int32, torch.int64)
            or rows.device != hidden_states.device
            or not rows.is_contiguous()
            or (batch.num_padded is not None and batch.num_padded < live)
        ):
            return original_run(hidden_states, *states)

        with contexts.override_forward_context(batch.forward_context):
            outs = _run_layers(torch, replay, batch, (hidden_states, *states))
        # The replay has already written KV. Never run it twice on fallback.
        if (
            len(outs) < 2
            or outs[0].ndim != 3
            or outs[1].ndim != 2
            or outs[0].shape[1:2] != outs[1].shape[1:]
            or outs[0].shape[2:] != core.norm.weight.shape
            or outs[0].dtype != torch.bfloat16
            or outs[1].dtype != torch.float32
            or any(x.device != rows.device or x.shape[0] < live for x in outs[:2])
        ):
            return tuple(_expand(x, rows, total) for x in outs)
        state.append((rows, total, size))
        return (
            _pad(torch, outs[0], live, size),
            _pad(torch, outs[1], live, size),
            *(_expand(x, rows, total) for x in outs[2:]),
        )

    @wraps(original_forward)
    def forward(*args, **kwargs):
        if (
            torch.compiler.is_compiling()
            or replay.replay_batch is None
            or contexts.in_piecewise_cudagraph()
            or torch.is_grad_enabled()
            or core._mtp_hidden_buffer is not None
            or core.use_sequence_parallel
            or core.norm._forward_hooks
            or core.norm._forward_pre_hooks
        ):
            return original_forward(*args, **kwargs)
        state = []
        token = pending.set(state)
        try:
            result = original_forward(*args, **kwargs)
            return _restore(result, *state[0]) if state else result
        finally:
            pending.reset(token)

    replay._run = run
    core.forward = forward


def install(core):
    """Opt in per instance. Upstream still owns layer execution and final norm."""
    import torch
    from vllm import envs, forward_context
    from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model

    replay = getattr(core, "decoder_replay_layers", None)
    if (
        type(core) is not DeepseekV4Model
        or type(replay) is not DecoderReplayLayers
        or replay.window <= 0
        or not 0 <= core.decoder_replay_start < core.end_layer
        or core.use_sequence_parallel
        or core._mtp_hidden_buffer is not None
        or envs.VLLM_BATCH_INVARIANT
        or "forward" in vars(core)
        or "_run" in vars(replay)
        or not core.norm.has_weight
        or core.norm.weight.ndim != 1
        or core.norm.weight.dtype != torch.bfloat16
        or torch.cuda.get_device_capability() != (8, 9)
    ):
        return False
    _bind(core, replay, torch, forward_context)
    return True
