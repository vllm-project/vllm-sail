# SPDX-License-Identifier: Apache-2.0
"""Sparse-MQA FP8 prefill patch: routing, kernel call shape and registration.

The patch module imports its vLLM target at import time, so the CPU tests load
it against a fake ``vllm.v1.attention.backends.mla.flashmla_sparse`` module and
a fake ``flash_mla`` wheel that records the quantized kernel call.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.support.source import definition
from vllm_sail import envs

# The patch module imports torch at module scope, so every test needs it.
torch = pytest.importorskip("torch")

MODULE = (
    Path(__file__).parents[2] / "vllm_sail/patch/performance/sparse_mla_fp8_prefill.py"
)
UPSTREAM = "vllm/v1/attention/backends/mla/flashmla_sparse.py"
UPSTREAM_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"
MIXED_TARGET = f"{UPSTREAM_MODULE}.use_fp8_mixed_batch"
KERNEL_METHOD = "FlashMLASparseImpl._bf16_flash_mla_kernel"
KERNEL_TARGET = f"{UPSTREAM_MODULE}.{KERNEL_METHOD}"
ENV = "VLLM_SAIL_SPARSE_MLA_FP8_PREFILL"

# Kimi K3.1-Pro shapes, shrunk: 7 tokens, ShardQ's 96 gathered heads, topk 2048.
TOKENS, HEADS, KV_ROWS, TOPK = 7, 96, 300, 2048


@pytest.fixture
def fp8_prefill(monkeypatch, modules, patch_utils_module):
    # The shared ``modules`` fixture is the ``add(name, **attrs)`` function itself.
    add = modules
    monkeypatch.setenv(ENV, "1")

    messages = []
    add("vllm.logger", init_logger=lambda name: NS(info_once=messages.append))
    platform = NS(is_ppu=lambda: True, get_device_capability=lambda: (8, 9))
    add("vllm.platforms", current_platform=platform)
    config = NS(dcp=1)
    add(
        "vllm.config",
        get_current_vllm_config=lambda: NS(
            parallel_config=NS(decode_context_parallel_size=config.dcp)
        ),
    )

    kernel_calls = []

    def quantized_fwd(**kwargs):
        kernel_calls.append(kwargs)
        return kwargs["q"].new_zeros(TOKENS, kwargs["q"].shape[1], 512), None, None

    add("flash_mla", flash_mla_sparse_quantized_fwd=quantized_fwd)

    mixed_calls, upstream_kernel_calls = [], []

    def use_fp8_mixed_batch(num_heads, use_hisparse, pcp_dcp_kv_gather):
        mixed_calls.append((num_heads, use_hisparse, pcp_dcp_kv_gather))
        return num_heads < 32

    def _bf16_flash_mla_kernel(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        topk_length=None,
        actual_num_heads=None,
        out=None,
    ):
        upstream_kernel_calls.append((self, q, topk_length, actual_num_heads, out))
        return "upstream", out

    add(
        UPSTREAM_MODULE,
        use_fp8_mixed_batch=use_fp8_mixed_batch,
        FlashMLASparseImpl=type(
            "FlashMLASparseImpl",
            (),
            {"_bf16_flash_mla_kernel": _bf16_flash_mla_kernel},
        ),
        flat_kv_row_view=lambda kv, block_size: (
            kv.reshape(-1, kv.shape[-1]),
            None,
        ),
    )
    # The shared fixture only exposes ``patch``/``PATCH_MARKER``; the registry
    # assertions below need the same isolated module's PATCH_REGISTRY.
    add("vllm_sail.patch.utils", PATCH_REGISTRY=patch_utils_module.PATCH_REGISTRY)
    upstream = add(UPSTREAM_MODULE)
    add("vllm_sail", envs=envs)

    spec = importlib.util.spec_from_file_location("_test_sparse_mla_fp8_prefill", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return NS(
        module=module,
        upstream=upstream,
        platform=platform,
        config=config,
        torch=torch,
        messages=messages,
        mixed_calls=mixed_calls,
        upstream_kernel_calls=upstream_kernel_calls,
        kernel_calls=kernel_calls,
        use_fp8_mixed_batch=use_fp8_mixed_batch,
        kernel=_bf16_flash_mla_kernel,
        utils=add("vllm_sail.patch.utils"),
    )


def _impl(**overrides):
    impl = NS(
        kv_cache_dtype="fp8_ds_mla",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        q_head_size=576,
        dcp_world_size=1,
        pcp_dcp_kv_gather=False,
        need_to_return_lse_for_decode=False,
        softmax_scale=0.125,
    )
    for name, value in overrides.items():
        setattr(impl, name, value)
    return impl


def _inputs(torch, *, heads=HEADS, q_dim=576, dtype=torch.bfloat16, topk=TOPK):
    q = torch.randn(TOKENS, heads, q_dim).to(dtype)
    kv = torch.randn(KV_ROWS, q_dim).to(dtype)
    indices = torch.full((TOKENS, topk), 1, dtype=torch.int32)
    lengths = torch.full((TOKENS,), 10, dtype=torch.int32)
    return q, kv, indices, lengths


def test_install_replaces_targets_and_records_the_originals(fp8_prefill):
    module = fp8_prefill.module
    upstream = fp8_prefill.upstream
    utils = fp8_prefill.utils
    assert upstream.use_fp8_mixed_batch is module.use_fp8_mixed_batch
    installed = upstream.FlashMLASparseImpl._bf16_flash_mla_kernel
    assert installed is module._bf16_flash_mla_kernel
    assert module._upstream_use_fp8_mixed_batch is fp8_prefill.use_fp8_mixed_batch
    assert module._upstream_bf16_flash_mla_kernel is fp8_prefill.kernel

    marker = getattr(upstream.use_fp8_mixed_batch, "__vllm_sail_patch__")
    assert marker[MIXED_TARGET] is fp8_prefill.use_fp8_mixed_batch
    marker = getattr(installed, "__vllm_sail_patch__")
    assert marker[KERNEL_TARGET] is fp8_prefill.kernel

    records = {r.target: r for r in utils.PATCH_REGISTRY}
    assert records[MIXED_TARGET].kind == "module"
    assert records[KERNEL_TARGET].kind == "class"
    assert not records[MIXED_TARGET].was_missing
    assert not records[KERNEL_TARGET].was_missing
    assert "separate prefill/decode path" in records[MIXED_TARGET].reason
    assert "quantized" in records[KERNEL_TARGET].reason


@pytest.mark.parametrize("target", ["use_fp8_mixed_batch", KERNEL_METHOD])
def test_reapplication_is_rejected(fp8_prefill, target):
    with pytest.raises(RuntimeError, match="already patched"):
        fp8_prefill.utils.patch(
            UPSTREAM_MODULE, target, reason="test", remove_when="test"
        )(lambda *args, **kwargs: None)


def test_mixed_batch_route_is_forced_off_when_enabled(fp8_prefill):
    assert fp8_prefill.upstream.use_fp8_mixed_batch(12, False, False) is False
    assert not fp8_prefill.mixed_calls
    assert any("separate prefill/decode path" in m for m in fp8_prefill.messages)


@pytest.mark.parametrize(
    "disable",
    [
        "env",
        "platform",
        "capability",
        "dcp",
    ],
)
def test_mixed_batch_route_keeps_upstream_choice(fp8_prefill, disable):
    if disable == "env":
        fp8_prefill.module.sail_envs = NS(**{ENV: False})
    elif disable == "platform":
        fp8_prefill.platform.is_ppu = lambda: False
    elif disable == "capability":
        fp8_prefill.platform.get_device_capability = lambda: (8, 0)
    else:
        fp8_prefill.config.dcp = 2
    assert fp8_prefill.upstream.use_fp8_mixed_batch(12, False, False) is True
    assert fp8_prefill.mixed_calls == [(12, False, False)]


def test_paged_cache_rows_are_flattened_for_the_quantized_kernel(fp8_prefill):
    torch = fp8_prefill.torch
    q, _, indices, lengths = _inputs(torch)
    kv = torch.randn(3, KV_ROWS // 3, 576).to(torch.bfloat16)
    out = torch.zeros(TOKENS, 128, 512, dtype=torch.bfloat16)

    result, lse = fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
        _impl(), q, kv, indices, lengths, HEADS, out
    )

    assert not fp8_prefill.upstream_kernel_calls
    (call,) = fp8_prefill.kernel_calls
    # ShardQ's 96 gathered heads go in unpadded (upstream pads them to 128).
    assert call["q"].shape == (TOKENS, HEADS, 576)
    assert call["q"].data_ptr() == q.data_ptr()
    assert call["kv"].shape == (KV_ROWS, 1, 576)
    assert call["indices"].shape == (TOKENS, 1, TOPK)
    assert call["indices"].dtype == torch.int32
    assert call["topk_length"] is lengths
    assert call["sm_scale"] == 0.125
    assert call["quantization"] is None and call["attn_sink"] is None
    assert call["d_v"] == 512 and call["compute_aux"] is False
    assert "out" not in call
    assert result.shape == (TOKENS, HEADS, 512) and lse is None
    assert any("flash_mla_sparse_quantized_fwd" in m for m in fp8_prefill.messages)


def test_quantized_kernel_derives_topk_length_when_upstream_has_none(fp8_prefill):
    torch = fp8_prefill.torch
    q, kv, indices, _ = _inputs(torch)
    fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
        _impl(), q, kv, indices
    )
    (call,) = fp8_prefill.kernel_calls
    assert call["q"].shape == (TOKENS, HEADS, 576)
    assert call["kv"].shape == (KV_ROWS, 1, 576)
    assert call["topk_length"] is None


@pytest.mark.parametrize(
    "case",
    [
        "env",
        "platform",
        "bf16_cache",
        "nope",
        "dcp",
        "dcp_lse",
        "pcp_dcp",
        "q_head",
        "q_dim",
        "dtype",
        "topk_too_large",
        "topk_not_multiple",
    ],
)
def test_kernel_delegates_to_upstream_on_every_other_path(fp8_prefill, case):
    torch = fp8_prefill.torch
    impl = _impl()
    kwargs = {}
    if case == "env":
        fp8_prefill.module.sail_envs = NS(**{ENV: False})
    elif case == "platform":
        fp8_prefill.platform.is_ppu = lambda: False
    elif case == "bf16_cache":
        impl.kv_cache_dtype = "auto"
    elif case == "nope":
        impl.qk_rope_head_dim = 0
    elif case == "dcp":
        impl.dcp_world_size = 2
    elif case == "dcp_lse":
        impl.need_to_return_lse_for_decode = True
    elif case == "pcp_dcp":
        impl.pcp_dcp_kv_gather = True
    elif case == "q_head":
        impl.q_head_size = 512
    elif case == "q_dim":
        kwargs["q_dim"] = 512
    elif case == "dtype":
        kwargs["dtype"] = torch.float16
    elif case == "topk_too_large":
        kwargs["topk"] = 2240
    else:
        kwargs["topk"] = 100
    q, kv, indices, lengths = _inputs(torch, **kwargs)
    out = torch.zeros(TOKENS, 128, 512, dtype=torch.bfloat16)

    result = fp8_prefill.upstream.FlashMLASparseImpl._bf16_flash_mla_kernel(
        impl, q, kv, indices, lengths, HEADS, out
    )

    assert result == ("upstream", out)
    ((seen_impl, seen_q, seen_length, seen_heads, seen_out),) = (
        fp8_prefill.upstream_kernel_calls
    )
    assert (
        seen_impl is impl
        and seen_q is q
        and seen_length is lengths
        and seen_heads == HEADS
        and seen_out is out
    )
    assert not fp8_prefill.kernel_calls


def test_platform_is_only_touched_inside_the_bodies():
    """Patch modules must not resolve the platform at import time."""
    tree = ast.parse(MODULE.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        for call in ast.walk(node):
            if isinstance(call, ast.Attribute) and call.attr == "is_ppu":
                raise AssertionError(f"module-scope platform access at line {call.lineno}")


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "name, replacement",
    [
        ("use_fp8_mixed_batch", "use_fp8_mixed_batch"),
        ("FlashMLASparseImpl._bf16_flash_mla_kernel", "_bf16_flash_mla_kernel"),
    ],
)
def test_replacements_accept_every_upstream_argument(
    upstream_source_root, name, replacement
):
    def arguments(node):
        return [a.arg for a in node.args.args + node.args.kwonlyargs]

    original = definition(upstream_source_root / UPSTREAM, name)
    patched = definition(MODULE, replacement)
    assert arguments(original) == arguments(patched)
    assert [d.value for d in original.defaults] == [d.value for d in patched.defaults]
