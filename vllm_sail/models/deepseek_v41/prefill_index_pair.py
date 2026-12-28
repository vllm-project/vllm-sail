# SPDX-License-Identifier: Apache-2.0
"""Paired MXFP4 reductions for Flash Index Q. Adapted from vLLM fused_indexer_q.py."""

import torch
from vllm.models.deepseek_v4.common.ops.fused_indexer_q import (
    MXFP4_BLOCK_SIZE,
    _fp32x2_to_fp4x2,
)
from vllm.triton_utils import tl, triton

from .joint_query import FlashIndexer


@triton.jit
def _pair242(x_lo, x_hi):
    # Each half holds 32 pairs, exactly two independent scale groups.
    lo = tl.reshape(x_lo, (2, 16))
    hi = tl.reshape(x_hi, (2, 16))
    amax = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), axis=1)
    amax = tl.maximum(amax, 6.0 * (2**-126))
    # ue8m0 block scale: 2^ceil(log2(amax/6.0)).
    log2_ratio = tl.math.ceil(tl.math.log2(amax * (1.0 / 6.0)))
    log2_ratio = tl.minimum(tl.maximum(log2_ratio, -127.0), 127.0)
    scale = tl.math.exp2(log2_ratio)
    ue8m0 = (log2_ratio + 127.0).to(tl.uint8)

    inv_scale = 1.0 / scale
    packed = _fp32x2_to_fp4x2(lo * inv_scale[:, None], hi * inv_scale[:, None])
    return tl.reshape(packed, (32,)), ue8m0


@triton.jit
def _pair242_kernel(
    pos_ptr,
    # Index Q RoPE input (fp/bf16)
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    INDEX_Q_HALF_ROT_DIM: tl.constexpr,
    # MXFP4 Q outputs
    index_q_mxfp4_ptr,  # uint8, (T, H, HEAD_DIM // 2)
    index_q_mxfp4_stride0,
    index_q_mxfp4_stride1,
    index_q_scale_ptr,  # uint8 ue8m0, (T, H, HEAD_DIM // BLOCK)
    index_q_scale_stride0,
    index_q_scale_stride1,
    INDEX_Q_HEAD_DIM: tl.constexpr,
    MXFP4_BLOCK: tl.constexpr,
    # Weights (NO per-token q_scale fold for MXFP4; per-block scales stay
    # with the Q values in the output scale tensor).
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    index_weights_out_stride,
):
    INDEX_Q_ROT_DIM: tl.constexpr = 2 * INDEX_Q_HALF_ROT_DIM
    INDEX_Q_NOPE_DIM: tl.constexpr = INDEX_Q_HEAD_DIM - INDEX_Q_ROT_DIM
    tl.static_assert(INDEX_Q_NOPE_DIM >= 0)
    tl.static_assert(INDEX_Q_NOPE_DIM % MXFP4_BLOCK == 0)
    tl.static_assert(INDEX_Q_ROT_DIM % MXFP4_BLOCK == 0)
    tl.static_assert(MXFP4_BLOCK % 2 == 0)

    tok_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    pos = tl.load(pos_ptr + tok_idx)

    q_base = index_q_ptr + tok_idx * index_q_stride0 + head_idx * index_q_stride1
    out_base = (
        index_q_mxfp4_ptr
        + tok_idx * index_q_mxfp4_stride0
        + head_idx * index_q_mxfp4_stride1
    )
    scale_base = (
        index_q_scale_ptr
        + tok_idx * index_q_scale_stride0
        + head_idx * index_q_scale_stride1
    )

    tl.static_assert(INDEX_Q_HEAD_DIM == 128)
    tl.static_assert(INDEX_Q_HALF_ROT_DIM == 32)
    tl.static_assert(MXFP4_BLOCK == 32)
    pair = tl.arange(0, 32)
    exps = tl.arange(0, 2)
    freq = index_q_cos_sin_ptr + pos * index_q_cos_sin_stride
    cos_v = tl.load(freq + pair).to(tl.float32)
    sin_v = tl.load(freq + 32 + pair).to(tl.float32)
    lo = tl.load(q_base + 2 * pair).to(tl.float32)
    hi = tl.load(q_base + 2 * pair + 1).to(tl.float32)
    x_even = tl.load(q_base + 64 + 2 * pair).to(tl.float32)
    x_odd = tl.load(q_base + 64 + 2 * pair + 1).to(tl.float32)
    r_even = x_even * cos_v - x_odd * sin_v
    r_odd = x_odd * cos_v + x_even * sin_v
    r_even = r_even.to(tl.bfloat16).to(tl.float32)
    r_odd = r_odd.to(tl.bfloat16).to(tl.float32)
    payload0, sf0 = _pair242(lo, hi)
    payload1, sf1 = _pair242(r_even, r_odd)
    tl.store(out_base + pair, payload0)
    tl.store(out_base + 32 + pair, payload1)
    tl.store(scale_base + exps, sf0)
    tl.store(scale_base + 2 + exps, sf1)

    # MXFP4 weight-fold contract:
    #   index_weights_out = index_weights * softmax_scale * head_scale
    # NOTE: q_scale is NOT folded here (contrast with the FP8 kernel above).
    # MXFP4 Q emits a separate ue8m0 scale tensor of shape
    # (T, H, HEAD_DIM // MXFP4_BLOCK) alongside the packed values, so each
    # per-block scale is applied by the downstream MXFP4 logits kernel when
    # dequantizing Q — there is no per-token scalar to fold into `weights`.
    index_weights = tl.load(
        index_weights_ptr + tok_idx * index_weights_stride + head_idx
    ).to(tl.float32)
    index_weights *= index_weights_softmax_scale
    index_weights *= index_weights_head_scale
    tl.store(
        index_weights_out_ptr + tok_idx * index_weights_out_stride + head_idx,
        index_weights,
    )


def run(
    torch,
    positions,
    index_q,
    index_q_cos_sin_cache,
    index_weights,
    index_weights_softmax_scale,
    index_weights_head_scale,
    weights_out_dtype,
):
    num_tokens, num_index_q_heads, dim = index_q.shape
    assert (
        dim == 128 and num_index_q_heads == 32 and index_q_cos_sin_cache.shape[-1] == 64
    )
    index_weights_out = torch.empty_like(index_weights, dtype=weights_out_dtype)
    index_q_packed = torch.empty(
        (num_tokens, 32, 64), dtype=torch.uint8, device=index_q.device
    )
    index_q_scale = torch.empty(
        (num_tokens, 32, 4), dtype=torch.uint8, device=index_q.device
    )
    grid, kw = (
        (num_tokens, num_index_q_heads),
        dict(
            pos_ptr=positions,
            index_q_stride0=index_q.stride(0),
            index_q_stride1=index_q.stride(1),
            index_q_cos_sin_ptr=index_q_cos_sin_cache,
            index_q_cos_sin_stride=index_q_cos_sin_cache.stride(0),
            INDEX_Q_HALF_ROT_DIM=index_q_cos_sin_cache.shape[-1] // 2,
            index_q_mxfp4_ptr=index_q_packed,
            index_q_mxfp4_stride0=index_q_packed.stride(0),
            index_q_mxfp4_stride1=index_q_packed.stride(1),
            index_q_scale_stride0=index_q_scale.stride(0),
            index_q_scale_stride1=index_q_scale.stride(1),
            INDEX_Q_HEAD_DIM=index_q.shape[2],
            MXFP4_BLOCK=MXFP4_BLOCK_SIZE,
            index_weights_stride=index_weights.stride(0),
            index_weights_out_stride=index_weights_out.stride(0),
            enable_fp_fusion=True,
            num_warps=1,
        ),
    )
    _pair242_kernel[grid](
        index_q_ptr=index_q,
        index_q_scale_ptr=index_q_scale,
        index_weights_ptr=index_weights,
        index_weights_softmax_scale=index_weights_softmax_scale,
        index_weights_head_scale=index_weights_head_scale,
        index_weights_out_ptr=index_weights_out,
        **kw,
    )
    return (
        index_q_packed,
        index_q_scale.view(torch.int32).squeeze(-1),
    ), index_weights_out


class PrefillPairIndexer(FlashIndexer):
    """Specialize only full Flash prefill windows and their 128-row replay tails."""

    _sail_pair_spec = None

    def _bind_prefill_pair(self, layer):
        self._sail_pair_spec = None
        if (
            layer._sail_flash_role == "prefill"
            and layer.layer_id in (2, 8, 14, 20, 24, 28, 32, 36)
            and self.owns_k == (layer.layer_id <= 20)
            and self.use_fp4_kv
            and self.n_head == 32
            and self.head_dim == 128
            and not layer.use_pcp
        ):
            self._sail_pair_spec = (
                layer.swa_cache_layer.prefix,
                4224 if layer.layer_id < 20 else 128,
            )

    def _pair_rows(self, rows):
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if self._sail_pair_spec is None or not is_forward_context_available():
            return False
        key, width = self._sail_pair_spec
        metadata = get_forward_context().attn_metadata
        swa = metadata.get(key) if isinstance(metadata, dict) else None
        return (
            swa is not None
            and not swa.pcp_partitioned
            and not swa.num_decodes
            and not swa.num_decode_tokens
            and swa.num_prefills in (1, 2, 4, 8, 16)
            and swa.num_prefill_tokens == rows == width * swa.num_prefills
        )

    def forward_q(self, qr, qr_scale, indexer_weights, positions, rotary_emb):
        if (
            self._sail_pair_spec is None
            or torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or positions.ndim != 1
            or not self._pair_rows(positions.shape[0])
        ):
            return super().forward_q(
                qr, qr_scale, indexer_weights, positions, rotary_emb
            )

        q = self._wq_b_proj(qr, qr_scale).view(-1, self.n_head, self.head_dim)
        cs = rotary_emb.cos_sin_cache
        args = (
            positions,
            q,
            cs,
            indexer_weights,
            self.softmax_scale,
            self.n_head**-0.5,
        )
        if _supported(positions, q, cs, indexer_weights, self.indexer_weights_dtype):
            from vllm_sail import envs

            width = self._sail_pair_spec[1]
            if envs.VLLM_SAIL_DSV41_PREFILL_BLOCK and q.shape[0] >= 2 * width:
                from . import prefill_index_block as block

                lane = "full" if width == 4224 else "replay"
                if block.eligible(
                    torch,
                    positions,
                    q,
                    cs,
                    indexer_weights,
                    self.indexer_weights_dtype,
                    lane,
                ):
                    (packed, scales), weights = block.run(
                        torch, *args, self.indexer_weights_dtype, lane
                    )
                    return packed, scales, weights
            (packed, scales), weights = run(torch, *args, self.indexer_weights_dtype)
        else:
            # Reuse the completed projection even if the physical layout requires fallback.
            from vllm.models.deepseek_v41.attention import fused_indexer_q_rope_quant

            (packed, scales), weights = fused_indexer_q_rope_quant(
                *args, use_fp4=True, weights_out_dtype=self.indexer_weights_dtype
            )
        return packed, scales, weights


def _supported(pos, q, cs, weights, dtype):
    n = q.shape[0]
    return (
        q.shape == (n, 32, 128)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and q.is_cuda
        and pos.device == q.device == weights.device == cs.device
        and pos.dtype in (torch.int32, torch.int64)
        and pos.shape == (n,)
        and pos.is_contiguous()
        and cs.ndim == 2
        and cs.shape[1] == 64
        and cs.dtype == torch.float32
        and cs.stride(-1) == 1
        and 64 <= cs.stride(0)
        and cs.stride(0) * cs.shape[0] < 2**31
        and weights.dtype == dtype == torch.bfloat16
        and weights.shape == (n, 32)
        and weights.is_contiguous()
        and n * 4096 < 2**31
    )
