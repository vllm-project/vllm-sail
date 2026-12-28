# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

_MODULE = "vllm_sail/patch/enhancement/models/qwen4_exp_cutedsl.py"


@pytest.mark.parametrize("v900", [False, True])
def test_hc_uses_unfused_projection_only_on_v900(v900):
    cls_target = "hc.GatedResidual.__init__"
    warmup_target = "warmup.request_hc_down_silu_warmup"
    calls = []
    context = {
        "PATCH_MARKER": "original",
        "_HC_MODULE": "hc",
        "_HC_INIT": "GatedResidual.__init__",
        "_HC_WARMUP_MODULE": "warmup",
        "_HC_WARMUP": "request_hc_down_silu_warmup",
        "_is_v900": lambda: v900,
    }
    init = function(_MODULE, "gated_residual_init", context)
    init.original = {cls_target: lambda obj: setattr(obj, "_use_hc_down_silu", True)}
    warmup = function(_MODULE, "request_hc_down_silu_warmup", context)
    warmup.original = {warmup_target: lambda *args: calls.append(args)}
    model = NS()
    init(model)
    warmup((1, 2), 32, 4, 4096)
    assert model._use_hc_down_silu is not v900
    assert calls == ([] if v900 else [((1, 2), 32, 4, 4096)])


@pytest.mark.parametrize("v900", [False, True])
def test_qsa_topk_keeps_backend_validation(v900):
    calls = []

    def check_backend(backend, k, width):
        if backend == "flashinfer_gvr2":
            raise RuntimeError("unsupported backend")
        calls.append(("validate", backend, k, width))

    topk = function(
        _MODULE,
        "_qsa_topk",
        {
            "PATCH_MARKER": "original",
            "_QSA_MODULE": "qsa",
            "_is_v900": lambda: v900,
            "use_gvr2_topk": check_backend,
            "torch": NS(
                ops=NS(_C=NS(persistent_topk=lambda *args: calls.append(args)))
            ),
        },
    )
    topk.original = {"qsa._topk": lambda *args: calls.append(args)}
    logits = NS(shape=(2, 512))
    visible, indices, scratch = object(), object(), object()
    args = (logits, visible, 32, 2, indices, scratch)
    topk(*args, "auto", True)
    if v900:
        assert calls == [
            ("validate", "auto", 16, 512),
            (logits, visible, indices, scratch, 16, 512),
        ]
        with pytest.raises(RuntimeError, match="unsupported backend"):
            topk(*args, "flashinfer_gvr2", False)
    else:
        assert calls == [(*args, "auto", True)]
