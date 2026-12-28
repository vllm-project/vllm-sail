# SPDX-License-Identifier: Apache-2.0
"""Run the last mHC collapse and RMSNorm on bounded replay rows only.

Bind both methods on this model instance or leave the upstream implementation
intact. No data is retained on the module or in a cross-request cache.
"""

import __future__

import ast
import inspect
import textwrap
from types import MethodType

import torch


def _build(fn, name, transform, helpers):
    if fn.__closure__ or fn.__name__ != name:
        return None
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    f = tree.body[0]
    if f.decorator_list or not transform(f):
        return None
    ns = dict(fn.__globals__, **helpers)
    code = compile(
        ast.fix_missing_locations(tree),
        inspect.getfile(fn),
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    exec(code, ns)
    return ns[name]


def _replay(f):
    expected = ast.parse(
        "return tuple(out.new_zeros((num_tokens,*out.shape[1:])).index_copy_(0,rows,out[:rows.numel()]) for out in row_outputs)"
    ).body[0]
    if (
        len(f.body) < 2
        or ast.dump(f.body[-1]) != ast.dump(expected)
        or ast.unparse(f.body[-2]) != "num_tokens = hidden_states.shape[0]"
    ):
        return False
    f.body[-1] = ast.parse("return _sail_rows(rows, row_outputs, num_tokens)").body[0]
    return True


def _head(f):
    lines = [ast.unparse(stmt) for stmt in f.body]
    key = "hidden_states = hc_collapse_triton(hidden_states, pre_mix)"
    if lines.count(key) != 1:
        return False
    i = lines.index(key)
    if (
        i == 0
        or lines[i - 1] != "assert pre_mix is not None"
        or lines[i + 1 : i + 2] != ["hidden_states = self.norm(hidden_states)"]
    ):
        return False
    f.body[i : i + 2] = ast.parse(
        "hidden_states = _sail_head(self, hidden_states, pre_mix)"
    ).body
    return True


def install(core):
    from vllm import envs
    from vllm.models.deepseek_v41 import decoder_replay_layers as replay_module
    from vllm.models.deepseek_v41.nvidia import model

    replay = getattr(core, "decoder_replay_layers", None)
    if (
        type(core) is not model.DeepseekV4Model
        or type(replay) is not replay_module.DecoderReplayLayers
        or replay.window <= 0
        or not 0 <= core.decoder_replay_start < core.end_layer
        or core.use_sequence_parallel
        or core._mtp_hidden_buffer is not None
        or envs.VLLM_BATCH_INVARIANT
        or "forward" in vars(core)
        or "_run" in vars(replay)
        or core.norm._forward_hooks
        or core.norm._forward_pre_hooks
        or not core.norm.has_weight
        or core.norm.weight.ndim != 1
        or core.norm.weight.dtype != torch.bfloat16
        or torch.cuda.get_device_capability() != (8, 9)
    ):
        return False

    def rows_out(rows, outs, total):
        def expand(x):
            return x.new_zeros((total, *x.shape[1:])).index_copy_(
                0, rows, x[: rows.numel()]
            )

        r = rows.numel()
        if (
            len(outs) < 2
            or torch.is_grad_enabled()
            or replay_module.in_piecewise_cudagraph()
            or torch.compiler.is_compiling()
            or not 0 < r < total
            or rows.ndim != 1
            or not rows.is_contiguous()
            or rows.dtype not in (torch.int32, torch.int64)
            or outs[0].ndim != 3
            or outs[0].shape[2:] != core.norm.weight.shape
            or outs[1].shape[1:] != outs[0].shape[1:2]
            or min(outs[0].shape[0], outs[1].shape[0]) < r
            or outs[0].dtype != torch.bfloat16
            or outs[1].dtype != torch.float32
            or not all(x.is_contiguous() and x.device == rows.device for x in outs[:2])
        ):
            return tuple(expand(x) for x in outs)
        x, m = outs[0][:r], outs[1][:r]
        x._sail_head_rows = (rows, total, m)
        return (x, m, *(expand(y) for y in outs[2:]))

    def head(owner, x, m):
        def project(a, b):
            return owner.norm(model.hc_collapse_triton(a, b))

        meta = getattr(x, "_sail_head_rows", None)
        if meta is None:
            return project(x, m)
        del x._sail_head_rows
        rows, n, mix = meta
        if mix is not m:
            raise RuntimeError("Bounded replay mHC inputs do not match")
        r = rows.numel()
        # Preserve the full-size norm's reduction width and signed zeros.
        extent = min(n, max(256, r + 1))

        def pad(v):
            return torch.cat((v, v.new_zeros((extent - r, *v.shape[1:]))))

        y = project(pad(x), pad(m))
        return y[r : r + 1].expand(n, -1).clone().index_copy_(0, rows, y[:r])

    try:
        run = _build(type(replay)._run, "_run", _replay, {"_sail_rows": rows_out})
        forward = _build(type(core).forward, "forward", _head, {"_sail_head": head})
    except (OSError, TypeError, SyntaxError, ValueError):
        return False
    if run is None or forward is None:
        return False
    core.forward = MethodType(forward, core)
    replay._run = MethodType(run, replay)
    return True
