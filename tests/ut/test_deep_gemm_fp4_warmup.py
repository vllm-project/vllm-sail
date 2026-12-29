# SPDX-License-Identifier: Apache-2.0
"""Exercise MXFP4 NoPad warmup without importing torch or DeepGEMM."""

from types import SimpleNamespace as NS

from tests.support.source import function

WARMUP = "vllm_sail/model_executor/warmup/deep_gemm_warmup.py"


def _module(b13=None, b2=None):
    config = NS(_w1=NS(bias=b13), _w2=NS(bias=b2))
    experts = NS(quant_config=config)
    return NS(_quant_method=NS(moe_kernel=NS(impl=NS(fused_experts=experts))))


def test_fp4_warmup_matches_per_projection_bias_and_counts_unique_kernels():
    # Qwen3.8 Flash Next TP8, packed K. M is smaller than the expert
    # count, so slicing a real per-expert bias by M would truncate it.
    w13 = NS(size=lambda: (512, 192, 1280), device=None)
    w2 = NS(size=lambda: (512, 2560, 48), device=None)
    b13 = NS(numel=lambda: 512 * 192)
    b2 = NS(numel=lambda: 512 * 2560)
    layers = [_module(), _module(b2=b2), _module(b13=b13), _module()]
    model = NS(modules=lambda: layers)
    calls = []

    def record(a, weight, bias, out, ids):
        calls.append((weight[0].size(), bias, len(ids)))

    ns = dict(
        torch=NS(empty=lambda shape, **kw: range(shape[0]), uint8=0, bfloat16=1),
        GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE=set(),
        _fused_moe_grouped_gemm_may_use_deep_gemm_fp4=lambda m: True,
        _extract_data_from_fused_moe_module=lambda m: (w13, None, w2, None, 10),
        _get_grouped_gemm_params=lambda *args: (2, 1, range(2), 1),
        _shard_m_values_chunked=lambda values: values,
        m_grouped_fp4_gemm_nt_nopad=record,
    )
    for name in (
        "_fp4_warmup_key",
        "_fp4_warmup_biases",
        "_deepgemm_grouped_fp4_gemm_nt_contiguous_warmup",
    ):
        function(WARMUP, name, ns)
    count = function(WARMUP, "_count_warmup_iterations_fp4", ns)
    warm = function(WARMUP, "deepgemm_grouped_fp4_gemm_nt_contiguous_warmup", ns)

    assert count(model, 2) == 8
    warm(model, 2)
    assert count(model, 2) == 0
    warm(model, 2)
    assert calls == [
        (w.size(), bias, m)
        for w, bias in ((w13, None), (w2, None), (w2, b2), (w13, b13))
        for m in (1, 2)
    ]
