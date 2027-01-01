# SPDX-License-Identifier: Apache-2.0
"""Exercise the SiTU expert's chunking and shared storage on CPU."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.support.source import function

ROOT = "vllm_sail/model_executor/layers/fused_moe"
SOURCE = f"{ROOT}/experts/deep_gemm_moe.py"
EXPERT = "PPUDeepGemmExpertsMXFP4MXFP8"


@pytest.mark.parametrize("shape", [(32,), (2, 31), (1, 2, 32)])
def test_mx_gemm_rejects_incomplete_groups(shape):
    gemm = function(SOURCE, f"{EXPERT}._gemm", {})
    with pytest.raises(ValueError, match="matrix with K divisible by 32"):
        gemm(np.empty(shape), None, None, None, None)


@pytest.mark.parametrize("weighted_input", [False, True])
@pytest.mark.parametrize("k,n", [(128, 64), (32, 128)])
def test_mx_chunks_preserve_aliased_output(k, n, weighted_input):
    tokens, chunk, experts, topk = 5, 2, 2, 1
    chunks = []

    class Tensor:
        def __init__(self, data):
            self.data = data
            self.shape = data.shape

        def size(self, dim):
            return self.shape[dim]

        def __getitem__(self, rows):
            return Tensor(self.data[rows])

    def permute(*, aq, aq_out, topk_ids, expert_tokens_meta, **kwargs):
        assert expert_tokens_meta is None
        assert not np.shares_memory(aq_out, output)
        chunks.append(aq.size(0))
        aq_out.fill(-1)
        aq_out[: aq.size(0)] = aq.data
        return aq_out, None, topk_ids, None, None

    def gather(*, a, topk_ids, topk_weights, output, **kwargs):
        output[:] = a[: topk_ids.size(0)] * topk_weights

    def gemm(x, weight, scale, out, ids):
        # Each row is constant. Copy before writing the aliased down projection.
        out[:] = x[:, :1].copy()

    def resize(buffer, shape):
        return buffer.ravel()[: np.prod(shape)].reshape(shape)

    namespace = dict(
        torch=NS(ones_like=np.ones_like),
        round_up=lambda x, a: (x + a - 1) // a * a,
        _resize_cache=resize,
        deepgemm_moe_permute=permute,
        deepgemm_unpermute_and_reduce=gather,
    )
    function(f"{ROOT}/deep_gemm_utils.py", "compute_aligned_M", namespace)

    class Experts:
        _CHUNK_SIZE = chunk
        quant_config = NS(quant_dtype="mxfp8")
        w1_scale = w2_scale = None
        _gemm = staticmethod(gemm)
        _apply_chunk = function(SOURCE, f"{EXPERT}._apply_chunk", namespace)

        def _row_alignment(self):
            return 256

        def adjust_N_for_activation(self, width, activation):
            return width // 2

        def activation(self, activation, out, gate_up):
            out[:] = gate_up[:, : n // 2]

    expert = Experts()
    shapes = function(SOURCE, f"{EXPERT}.workspace_shapes", namespace)
    apply = function(SOURCE, f"{EXPERT}.apply", namespace)
    meta = object()  # Full-batch counts must never size individual chunks.
    shape13, shape2, shape_out = shapes(
        expert, tokens, n, k, topk, experts, experts, meta, "situ"
    )
    # Two routed tokens plus up to 255 padding rows per expert.
    assert shape13 == (tokens + 512, max(k, n // 2))
    assert shape2 == (512, n)
    assert shape_out == (tokens, k)
    workspace13 = np.empty(shape13)
    output = resize(workspace13, shape_out)
    assert np.shares_memory(workspace13[:tokens], output)
    values = np.arange(1, tokens + 1)[:, None] * np.ones((tokens, k))
    weights = np.arange(2, tokens + 2)[:, None]
    hidden = values * weights if weighted_input else values
    apply(
        expert,
        output=output,
        hidden_states=Tensor(hidden),
        w1=NS(shape=(experts, n, k // 2)),
        w2=NS(shape=(experts, k, n // 4)),
        topk_weights=weights,
        topk_ids=Tensor(np.zeros((tokens, topk))),
        activation="situ",
        global_num_experts=experts,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=workspace13,
        workspace2=np.empty(shape2),
        expert_tokens_meta=meta,
        apply_router_weight_on_input=weighted_input,
    )
    assert chunks == [2, 2, 1]
    np.testing.assert_array_equal(output, values * weights)
