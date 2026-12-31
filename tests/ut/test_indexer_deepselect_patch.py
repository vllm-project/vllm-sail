# SPDX-License-Identifier: Apache-2.0
"""Check DeepSelect and Qwen4Exp dispatch for early and late consumers."""

import logging
import sys
from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch
from tests.support.source import function

PATCH = "vllm_sail/patch/enhancement/attention/indexer_topk.py"
QWEN_PATCH = "vllm_sail/patch/enhancement/models/qwen4_exp_v900.py"
QWEN = "vllm.models.qwen4_exp.nvidia"
QSA = f"{QWEN}.ops.qsa_indexer"
HC = f"{QWEN}.ops.cute_dsl.hc_down_silu"
LINEAR = f"{QWEN}.low_latency_gemm"
HELPER = "vllm_sail/utils/deep_select.py"
PROVIDER = "vllm.model_executor.layers.indexer_topk"
SPARSE = "vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits"
CANDIDATES = "vllm.model_executor.kernels.attention.dsa.candidate_blocks"


@pytest.mark.parametrize(
    "capability,enabled,wheel,expected",
    [
        (89, True, True, True),
        (80, True, True, False),
        (89, False, True, False),
        (89, True, False, False),
    ],
)
def test_sail_availability_uses_capability_flag_and_wheel(
    capability, enabled, wheel, expected
):
    namespace = {
        "current_platform": NS(
            is_ppu=lambda: True,
            has_device_capability=lambda cap: capability >= cap,
        ),
        "envs": NS(VLLM_SAIL_USE_DEEPSELECT=enabled),
        "_wheel": lambda: object() if wheel else None,
    }
    assert function(HELPER, "is_deep_select_available", namespace)() is expected


@pytest.fixture
def installed(modules):
    calls = []
    platform = NS(is_ppu=lambda: True)
    sail = NS(
        is_deep_select_available=lambda: True,
        can_use_deep_select=function(
            HELPER,
            "can_use_deep_select",
            {
                "torch": NS(bfloat16="bf16", float32="fp32"),
                "is_deep_select_available": lambda: True,
                "_wheel_supports_fp32": lambda: True,
            },
        ),
        _wheel=lambda: NS(get_stride_requirement=lambda: (512, 32)),
        deep_select_topk=lambda *args: calls.append(args) or "sail-indices",
    )

    def original(*args, **kwargs):
        return "cuda-result"

    class Topk:
        # The patch module snapshots both methods at import; the stub must
        # provide every upstream attribute it reads.
        takes_bf16_logits = original
        resolve_backend = original
        # The strict (no allow_missing) cooperative-topk replacement patch
        # binds this pinned-upstream hook at install; the stub models the
        # pinned mainline where it exists.
        _cooperative_constraints = original

    modules("torch", int32="int32", bfloat16="bf16")
    modules("vllm.platforms", current_platform=platform)
    provider = modules(
        PROVIDER,
        get_deep_select_stride_requirement=original,
        is_deep_select_supported=original,
        deep_select_topk=original,
        SparseIndexerTopk=Topk,
    )
    sparse = modules(
        SPARSE,
        has_deep_select=original,
        get_deep_select_stride_requirement=original,
        deep_select_topk=original,
    )
    candidates = modules(
        CANDIDATES,
        has_deep_select=original,
        get_deep_select_stride_requirement=original,
        is_deep_select_supported=original,
        deep_select_topk=original,
    )
    layer = modules(
        "vllm.model_executor.layers.sparse_mqa_indexer", has_deep_select=original
    )
    sparse_attn_layer = modules(
        "vllm.model_executor.layers.sparse_attn_indexer",
        has_deep_select=original,
        is_deep_select_supported=original,
        deep_select_topk=original,
    )
    backend = modules(
        "vllm.v1.attention.backends.mla.sparse_indexer", has_deep_select=original
    )
    step5 = modules(
        "vllm.models.step5.common.ops.sparse_indexer", is_deep_select_supported=original
    )
    modules("vllm_sail.utils.deep_select", **vars(sail))

    patch = load_patch(PATCH)
    return NS(
        patch=patch,
        provider=provider,
        sparse=sparse,
        candidates=candidates,
        layer=layer,
        sparse_attn_layer=sparse_attn_layer,
        backend=backend,
        step5=step5,
        platform=platform,
        sail=patch._sail,
        original=original,
        calls=calls,
    )


@pytest.fixture
def qwen(modules, request, monkeypatch):
    import numpy as np

    calls = []
    platform = NS(is_ppu=lambda: True, is_device_capability=lambda cap: cap == (9, 0))
    modules("vllm.platforms", current_platform=platform)
    modules("vllm.logger", init_logger=logging.getLogger)
    modules(
        "torch",
        ops=NS(_C=NS(persistent_topk=lambda *args: calls.append(args))),
        nn=NS(functional=NS(linear=lambda x, w: x @ w.T)),
    )

    def original(*args, **kwargs):
        return "cuda-result"

    def hc_silu(x, hc):
        # Upstream divides the projection by the stream count before SiLU.
        x = x / hc
        return x / (1 + np.exp(-x))

    modules(f"{QWEN}.ops.hc", hc_silu=hc_silu)
    qsa = modules(QSA, _topk=original)
    hc = modules(HC, hc_down_silu=original, request_hc_down_silu_warmup=original)
    linear = modules(LINEAR, enable_qwen4_exp_low_latency_gemm=original)

    def consumers():
        enable = linear.enable_qwen4_exp_low_latency_gemm
        return (
            modules(f"{QWEN}.hyperconnection", hc_down_silu=hc.hc_down_silu),
            modules(
                f"{QWEN}.model",
                request_hc_down_silu_warmup=hc.request_hc_down_silu_warmup,
                enable_qwen4_exp_low_latency_gemm=enable,
            ),
            modules(f"{QWEN}.mtp", enable_qwen4_exp_low_latency_gemm=enable),
        )

    mode = getattr(request, "param", "early")
    if mode in (QSA, HC, LINEAR):
        monkeypatch.setitem(sys.modules, mode, None)
    early = consumers() if mode == "early" else None
    patch = load_patch(QWEN_PATCH)
    return NS(
        consumers=early or consumers(),
        qsa=qsa,
        hc=hc,
        linear=linear,
        patch=patch,
        original=original,
        platform=platform,
        calls=calls,
        mode=mode,
    )


@pytest.mark.parametrize("qwen", [QSA, HC, LINEAR], indirect=True)
def test_missing_qwen_module_warns_and_only_skips_its_own_patches(qwen, caplog):
    assert any(
        record.levelno == logging.WARNING and qwen.mode in record.getMessage()
        for record in caplog.get_records("setup")
    )
    for module, name in (
        (qwen.qsa, "_topk"),
        (qwen.hc, "hc_down_silu"),
        (qwen.hc, "request_hc_down_silu_warmup"),
        (qwen.linear, "enable_qwen4_exp_low_latency_gemm"),
    ):
        skipped = module.__name__ == qwen.mode
        assert (getattr(module, name) is qwen.original) == skipped


def test_qwen_patches_record_originals_and_reject_reapplication(
    qwen, patch_utils_module
):
    hyper, model, mtp = qwen.consumers
    p = qwen.patch
    for module, name, replacement in (
        (qwen.qsa, "_topk", p._qsa_topk),
        (qwen.hc, "hc_down_silu", p._hc_down_silu),
        (qwen.hc, "request_hc_down_silu_warmup", p._skip_hc_warmup),
        (hyper, "hc_down_silu", p._hc_down_silu),
        (model, "request_hc_down_silu_warmup", p._skip_hc_warmup),
        (qwen.linear, p._ENABLE, p._keep_native_linear),
        (model, p._ENABLE, p._keep_native_linear),
        (mtp, p._ENABLE, p._keep_native_linear),
    ):
        assert getattr(module, name) is replacement
        target = f"{module.__name__}.{name}"
        assert patch_utils_module.original_of(replacement, target) is qwen.original
        with pytest.raises(RuntimeError, match="already"):
            patch_utils_module.patch(
                module.__name__,
                name,
                reason="Verify double patch protection.",
                affected_versions=p._AFFECTED,
                remove_when="The target is retired.",
            )(lambda *args: None)


@pytest.mark.parametrize("ppu,capability", [(True, (8, 9)), (False, (9, 0))])
def test_qwen_delegates_off_v900(qwen, ppu, capability):
    qwen.platform.is_ppu = lambda: ppu
    qwen.platform.is_device_capability = lambda cap: cap == capability
    assert qwen.qsa._topk(None, None, 1, 1, None, None) == "cuda-result"
    assert qwen.linear.enable_qwen4_exp_low_latency_gemm(None, None) == "cuda-result"
    assert qwen.hc.hc_down_silu(None, None, 0, 0) == "cuda-result"
    assert qwen.hc.request_hc_down_silu_warmup([], 0, 0, 0) == "cuda-result"
    assert not qwen.calls


def test_qsa_topk_routes_v900_to_persistent(qwen):
    logits = NS(shape=(16, 4096))
    lengths, output, workspace = object(), object(), object()
    qwen.qsa._topk(logits, lengths, 2048, 4, output, workspace)
    assert qwen.calls == [(logits, lengths, output, workspace, 512, 4096)]


@pytest.mark.parametrize("rows", [1, 2])
def test_qwen_hc_skips_cuda_jit_and_preserves_injection(qwen, rows):
    import numpy as np

    assert qwen.linear.enable_qwen4_exp_low_latency_gemm(object(), "bf16") is None
    assert qwen.hc.request_hc_down_silu_warmup([rows], 3, 2, 2) is None
    x = np.array([[1.0, -1.0], [2.0, 1.0]])[:rows]
    # Three low-rank rows, two injection rows and a nonzero padding row.
    weight = np.array([[2, 1], [1, 3], [0, 4], [6, 2], [1, 4], [9, 9]])
    low, injection = qwen.hc.hc_down_silu(x, weight, rank=3, hc=2)
    scaled = np.array([[0.5, -1.0, -2.0], [2.5, 2.5, 2.0]])[:rows]
    np.testing.assert_allclose(low, scaled / (1 + np.exp(-scaled)))
    np.testing.assert_array_equal(injection, [[4, -3], [14, 6]][:rows])


def test_preloaded_consumers_get_all_matching_replacements(
    installed, patch_utils_module
):
    p = installed.patch
    assert installed.sparse.has_deep_select is p.has_deep_select
    assert installed.candidates.has_deep_select is p.has_deep_select
    assert installed.layer.has_deep_select is p.has_deep_select
    assert installed.backend.has_deep_select is p.has_deep_select
    assert installed.step5.is_deep_select_supported is p.is_deep_select_supported
    for name in (
        "has_deep_select",
        "is_deep_select_supported",
        "deep_select_topk",
    ):
        assert getattr(installed.sparse_attn_layer, name) is getattr(p, name)
    for owner in (installed.provider, installed.candidates):
        for name in (
            "get_deep_select_stride_requirement",
            "is_deep_select_supported",
            "deep_select_topk",
        ):
            assert getattr(owner, name) is getattr(p, name)
    assert installed.sparse.deep_select_topk is p.deep_select_topk
    assert (
        installed.sparse.get_deep_select_stride_requirement
        is p.get_deep_select_stride_requirement
    )
    assert p.has_deep_select()
    assert p.get_deep_select_stride_requirement() == (512, 32)
    assert p.is_deep_select_supported(NS(dtype="bf16", ndim=2, shape=(2, 128)), 64)
    assert p.is_deep_select_supported(NS(dtype="fp32", ndim=2, shape=(2, 128)), 64)
    assert not p.is_deep_select_supported(NS(dtype="fp16"), 64)
    assert installed.provider.SparseIndexerTopk.resolve_backend is p.resolve_backend
    for module, name, replacement in (
        (SPARSE, "has_deep_select", p.has_deep_select),
        (
            PROVIDER,
            "get_deep_select_stride_requirement",
            p.get_deep_select_stride_requirement,
        ),
        (PROVIDER, "is_deep_select_supported", p.is_deep_select_supported),
        (PROVIDER, "deep_select_topk", p.deep_select_topk),
        (PROVIDER, "SparseIndexerTopk.resolve_backend", p.resolve_backend),
    ):
        assert (
            patch_utils_module.original_of(replacement, module + "." + name)
            is installed.original
        )
        with pytest.raises(RuntimeError, match="already"):
            patch_utils_module.patch(
                module,
                name,
                reason=p._REASON,
                affected_versions=p._AFFECTED,
                remove_when=p._REMOVE_WHEN,
            )(lambda *args: None)
    with pytest.raises(RuntimeError, match="already"):
        load_patch(PATCH)


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_upstream_entry_returns_sail_indices_and_preserves_optional_arguments(
    installed, dtype
):
    logits = NS(dtype=dtype)
    assert (
        installed.patch.deep_select_topk(logits, 64, indices_dtype="int64")
        == "sail-indices"
    )
    assert installed.calls == [(logits, 64, None, None, "int64")]


@pytest.mark.parametrize("backend", ["auto", "deep_select"])
def test_cached_topk_objects_do_not_retain_cuda_only_support_flags(installed, backend):
    cached = NS(_backend=backend, _has_deep_select=False)
    topk = installed.provider.SparseIndexerTopk
    bf16 = NS(dtype="bf16", ndim=2, shape=(2, 128))
    fp32 = NS(dtype="fp32", ndim=2, shape=(2, 128))
    fp16 = NS(dtype="fp16", ndim=2, shape=(2, 128))
    assert topk.takes_bf16_logits(cached, bf16, 64, 2) is True
    assert topk.takes_bf16_logits(cached, fp32, 64, 2) is False
    assert topk.resolve_backend(cached, bf16, 64, 2) == "deep_select"
    assert topk.resolve_backend(cached, fp32, 64, 2) == "deep_select"
    if backend == "auto":
        assert topk.resolve_backend(cached, fp16, 64, 2) == "cuda-result"
    else:
        with pytest.raises(RuntimeError, match="never rounded"):
            topk.resolve_backend(cached, fp16, 64, 2)


@pytest.mark.parametrize(
    "dtype,backend,fp32_wheel,expected",
    [
        ("bf16", "auto", True, "deep_select"),
        ("bf16", "deep_select", True, "deep_select"),
        ("fp32", "auto", True, "deep_select"),
        ("fp32", "deep_select", True, "deep_select"),
        ("fp32", "auto", False, "auto"),
        ("fp32", "deep_select", False, "per_row"),
    ],
)
def test_step5_selects_deepselect_or_falls_back_without_rounding(
    dtype, backend, fp32_wheel, expected
):
    """Step5 routes BF16/FP32 to DeepSelect when supported and keeps FP32 fallback."""
    scores = NS(dtype=dtype, ndim=2, shape=(2, 64))
    scores.float = lambda: scores
    calls = []
    sail = NS(
        can_use_deep_select=lambda x, k: x.dtype == "bf16" or fp32_wheel,
        warn_deep_select_fallback=lambda: None,
    )
    select = function(
        "vllm_sail/patch/enhancement/models/step5_dsa_backend.py",
        "_select_regions",
        {
            "current_platform": NS(is_ppu=lambda: True),
            "deep_select": sail,
            "_sparse": NS(
                select_regions=lambda *args, **kwargs: calls.append((args, kwargs))
            ),
        },
    )
    select(NS(_topk_backend=backend), scores, "current", 8, topk_lengths="ends")
    assert calls == [
        (
            (scores, "current", 8, expected),
            {"topk_lengths": "ends", "paged_prefill": None, "sort": True},
        )
    ]


def test_non_ppu_probes_and_entry_preserve_upstream(installed):
    installed.platform.is_ppu = lambda: False
    p = installed.patch
    assert p.has_deep_select() == "cuda-result"
    assert p.get_deep_select_stride_requirement() == "cuda-result"
    assert p.is_deep_select_supported(None, 64) == "cuda-result"
    assert p.deep_select_topk(None, 64) == "cuda-result"
    assert p.resolve_backend(NS(_backend="deep_select"), None, 64, 2) == "cuda-result"


def test_upstream_entry_preserves_larger_strided_output():
    torch = pytest.importorskip("torch")
    out = torch.full((3, 8), -9, dtype=torch.int64)[:, ::2]

    def select(logits, k, end, output, dtype):
        assert output.shape == (2, 3) and dtype == torch.int64
        output.copy_(torch.tensor([[2, 1, 0], [0, -1, -1]]))
        return output

    topk = function(
        PATCH,
        "deep_select_topk",
        {
            "torch": torch,
            "current_platform": NS(is_ppu=lambda: True),
            "_sail": NS(deep_select_topk=select),
        },
    )
    assert (
        topk(torch.zeros((2, 8)), 3, output_idx=out, indices_dtype=torch.int64) is out
    )
    assert out[:2, :3].tolist() == [[2, 1, 0], [0, -1, -1]]
    assert out[:, 3].tolist() == [-9, -9, -9]
    assert out[2].tolist() == [-9, -9, -9, -9]


@pytest.mark.parametrize("qwen", ["early", "late"], indirect=True)
def test_qwen_consumers_follow_runtime_device(qwen):
    hyper, model, mtp = qwen.consumers
    assert hyper.hc_down_silu is qwen.hc.hc_down_silu
    assert model.request_hc_down_silu_warmup is qwen.hc.request_hc_down_silu_warmup
    for consumer in (model, mtp):
        assert consumer.enable_qwen4_exp_low_latency_gemm(None, None) is None
    assert model.request_hc_down_silu_warmup([], 1, 1, 1) is None
    qwen.qsa._topk(NS(shape=(1, 64)), None, 8, 2, None, None)
    assert qwen.calls[-1][-2:] == (4, 64)
    qwen.platform.is_ppu = lambda: False
    assert mtp.enable_qwen4_exp_low_latency_gemm(None, None) == "cuda-result"
    assert hyper.hc_down_silu(None, None, 1, 1) == "cuda-result"
