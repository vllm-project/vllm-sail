# SPDX-License-Identifier: Apache-2.0
"""Exercise the native SiTU workspace and chunk loop without device libraries."""

import ast
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.source import PACKAGE_ROOT, definition, function

MOE = PACKAGE_ROOT / "vllm_sail/model_executor/layers/fused_moe"


@pytest.fixture
def experts():
    # Keep the real chunk limit and method bindings, replacing the vLLM base.
    path = MOE / "experts/deep_gemm_moe.py"
    cls = definition(path, "PPUDeepGemmExpertsMXFP4MXFP8")
    namespace = {
        "PPUDeepGemmExpertsMXFP4": object,
        "torch": np,
        "get_mk_alignment_for_contiguous_layout": lambda *, is_mxfp4: (128, 128),
        "round_up": lambda x, n: -(-x // n) * n,
        "_resize_cache": lambda x, shape: x.reshape(-1)[: prod(shape)].reshape(shape),
    }
    function(MOE / "deep_gemm_utils.py", "compute_aligned_M", namespace)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    expert = namespace[cls.name]()
    expert.adjust_N_for_activation = lambda n, activation: n // 2
    return expert, namespace


@pytest.mark.parametrize("n,k,width", [(64, 128, 128), (256, 64, 128)])
@pytest.mark.parametrize("long_prefill", [False, True])
def test_workspace_reserves_full_output_and_one_chunk(
    experts, n, k, width, long_prefill
):
    expert, _ = experts
    m = expert._CHUNK_SIZE + 513 if long_prefill else 17
    # Two routes per token and up to 255 padding rows per local expert.
    rows = 2 * expert._CHUNK_SIZE + 512 if long_prefill else 768
    assert expert.workspace_shapes(m, n, k, 2, 8, 2, object(), "situ") == (
        (m + rows, width),
        (rows, n),
        (m, k),
    )


class _Tokens:
    """Sliced inputs expose torch's size(dim) on top of CPU arrays."""

    def __init__(self, values):
        self.values = values
        self.shape = values.shape

    def size(self, dim):
        return self.shape[dim]

    def __getitem__(self, key):
        return _Tokens(self.values[key])


@pytest.mark.parametrize("weight_on_input", [False, True])
def test_chunked_apply_preserves_aliased_output(experts, weight_on_input):
    expert, namespace = experts
    chunk = expert._CHUNK_SIZE
    m, n, k = 2 * chunk + 7, 64, 128
    shape13, shape2, _ = expert.workspace_shapes(m, n, k, 1, 2, 2, None, "situ")
    workspace13, workspace2 = np.empty(shape13), np.empty(shape2)
    output = workspace13[:m]
    assert workspace2.shape[1] == n < k
    w1 = SimpleNamespace(shape=(2, n, k // 2))
    w2 = SimpleNamespace(shape=(2, k, n // 4))
    chunks = []

    def permute(*, aq, aq_out, row_alignment, expert_tokens_meta, **kwargs):
        assert row_alignment == 256 and expert_tokens_meta is None
        chunks.append(aq.size(0))
        aq_out.fill(-1)
        aq_out[: aq.size(0)] = aq.values
        return aq_out, None, None, None, None

    def gemm(x, weight, scale, out, ids):
        if weight is w1:
            assert np.shares_memory(out, workspace2)
        else:
            assert weight is w2 and out.shape[1] == k
            assert np.shares_memory(out, workspace13[m:])
            assert not np.shares_memory(out, output)
        # Quantization reads the activation before down reuses its storage.
        out[:] = x[:, :1].copy()

    def activate(activation, out, gate_up):
        out[:] = gate_up[:, : n // 2]

    def reduce(*, a, output, topk_weights, **kwargs):
        output[:] = a[: len(output)] * topk_weights

    namespace.update(deepgemm_moe_permute=permute, deepgemm_unpermute_and_reduce=reduce)
    expert.quant_config = SimpleNamespace(quant_dtype="mxfp8")
    expert.w1_scale = expert.w2_scale = None
    expert._gemm = gemm
    expert.activation = activate
    inputs = np.arange(1, m + 1)[:, None].repeat(k, axis=1)
    weights = np.linspace(0.25, 0.75, m)[:, None]
    expert.apply(
        output=output,
        hidden_states=_Tokens(inputs * weights if weight_on_input else inputs),
        w1=w1,
        w2=w2,
        topk_weights=weights,
        topk_ids=_Tokens(np.zeros((m, 1), dtype=np.int32)),
        activation="situ",
        global_num_experts=2,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=workspace13,
        workspace2=workspace2,
        expert_tokens_meta=object(),
        apply_router_weight_on_input=weight_on_input,
    )
    assert chunks == [chunk, chunk, 7]
    np.testing.assert_array_equal(output, inputs * weights)


@pytest.mark.parametrize("shape", [(2, 33), (1, 32, 32)])
def test_gemm_rejects_invalid_quantization_shape(experts, modules, shape):
    expert, _ = experts
    modules(
        "vllm.model_executor.layers.quantization.utils.mxfp8_utils",
        _mxfp8_e4m3_quantize_triton=lambda x: pytest.fail(
            "invalid input reached Triton"
        ),
    )
    with pytest.raises(AssertionError):
        expert._gemm(np.empty(shape), None, None, None, None)
