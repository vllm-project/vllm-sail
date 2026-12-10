# SPDX-License-Identifier: Apache-2.0
"""PPU patch: run the sparse-MQA prefill through FlashMLA's quantized kernel.

Model-independent: the gate is the kernel contract (an ``fp8_ds_mla`` cache with
the 512 | 64 MLA head layout), not a model name. Kimi K3.1-Pro is the motivating
case and is used for the examples below; any sparse-MQA (DSA) model that resolves
to ``FLASHMLA_SPARSE`` with the same head layout takes the same route.

On PPU the sparse-MQA attention backend is ``FLASHMLA_SPARSE``
(``FlashMLASparseImpl``) with an ``fp8_ds_mla`` cache; ``FLASH_ATTN_MLA_SPARSE``
is never selected because it requires capability major 9 and a bf16 cache. With
fewer than ``MIN_HEADS_FOR_BF16_PREFILL`` query heads per rank (Kimi K3.1-Pro
TP8: 12) upstream sets ``fp8_use_mixed_batch`` and runs every prefill token
through the FP8 sparse **decode** kernel (``flash_mla_with_kvcache``), whose
``flash::flash_sparse_decode_fwd`` is the largest single attention cost of an
in-100k prefill iteration.

The FlashMLA wheel shipped in the PPU image exports
``flash_mla_sparse_quantized_fwd``: a sparse prefill kernel with native Q8/KV8
E4M3 tensor operations and FP32 accumulation. It takes a **bf16** q and **bf16**
flat KV rows and quantizes both inside the kernel (saturating
round-to-nearest). sglang-for-sail runs its sparse prefill through that kernel
on the same hardware (commit 94db9e9), and its trace shows ~3.9% attention for
the equivalent workload.

The ``fp8_ds_mla`` cache cannot be handed to that kernel (its rows carry per-token
scales in a 656-byte layout), so the only bf16 KV source is the FP8->BF16
upconverted prefill workspace of the separate prefill/decode path. The patch
therefore has two parts:

1. ``use_fp8_mixed_batch`` returns False, so prefill rows take
   ``_forward_fp8_kv_separate_prefill_decode``: each chunk's KV is upconverted
   into the bf16 workspace, and decode rows keep the FP8 decode kernel.
2. ``FlashMLASparseImpl._bf16_flash_mla_kernel`` calls the quantized kernel on
   that workspace chunk instead of the bf16 ``flash_mla_sparse_fwd``.

Known hazard, kept on purpose: the quantized kernel allocates its own output,
so upstream's ``attn_out[chunk.tokens_slice].copy_(chunk_out)`` in the separate
prefill/decode path is a real ``n x h_q x 512`` bf16 move per chunk, where
upstream's bf16 route only self-copies ``out=padded_out[chunk.tokens_slice]``.
Dropping that copy needs a call-site change, not just an ``out`` hand-over:
``Tensor.copy_`` early-returns only on ``self.is_same(src)``, so two views of
the same memory still launch a kernel. Any future attempt must respect two
constraints found while reviewing it. Upstream branches on
``fp8_metadata.is_shardq_local`` -- the ShardQ sub-batch returns
``padded_out[:, :h_q]``, a strided view over the workspace padded to a multiple
of ``prefill_padding`` (64), while the plain path returns
``compact_out[:num_mqa_tokens]`` -- so a contiguous carve of ``padded_out`` is
valid on the ShardQ branch only, and applying it unconditionally would change
which workspace buffer the plain path hands back. And the call-site gate must
stay equivalent to the kernel gate: otherwise upstream's bf16 kernel would
receive an unpadded ``out`` while it pads q to
``round_up(h_q, prefill_padding)``.

The trade is one memory-bound FP8->BF16 gather per chunk plus the in-kernel
requantization, against the decode kernel's work on long prefill steps; keep
the switch opt-in until the PPU trace comparison confirms the win.

Contract mapping (Kimi K3.1-Pro, TP8):
- q        [s_q, H, 576] bf16: H = 12 on the plain path and 96 on the ShardQ
           sub-batch (query heads gathered across TP). Passed unpadded; partial
           head tiles are masked internally. Upstream pads H to a multiple of
           ``prefill_padding`` (64) for ``flash_mla_sparse_fwd``.
- kv       [s_kv, 1, 576] bf16: the upconverted chunk workspace, contiguous
           rows.
- indices  [s_q, 1, topk=2048] int32 workspace row offsets; topk is a multiple
           of 64 and <= 2176 as required. Invalid entries (-1 or >= s_kv) are
           masked exactly.
- topk_length [s_q] int32 valid counts bounding each token's prefix.
- output   [s_q, H, 512] bf16, allocated by the kernel. No caller consumes the
           LSE on this route, so ``compute_aux=False``. ``out`` is not handed
           over: upstream passes ``padded_out[chunk.tokens_slice]``, which is
           head-padded, while the C++ ``check_optional``/``check_alignment``
           contract wants an exact [s_q, H, 512] contiguous bf16 buffer with a
           16-byte-aligned base address.

Gate (fail-closed, opt-in):
- ``VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1``
- PPU platform with device capability >= (8, 9)
- ``flash_mla.flash_mla_sparse_quantized_fwd`` importable
- (kv_lora_rank, qk_rope_head_dim) == (512, 64) and topk % 64 == 0, <= 2176
- ``kv_cache_dtype == "fp8_ds_mla"``. Only its separate prefill/decode route
  upconverts KV into the bf16 workspace this was validated on; a bf16 KV cache
  reaches ``_bf16_flash_mla_kernel`` from ``_forward_bf16_kv`` for prefill *and
  decode* rows read straight from the cache.
- no DCP (the cross-rank merge needs the LSE); every other shape and platform
  delegates to the upstream body unchanged.
"""

from __future__ import annotations

import torch

import vllm.v1.attention.backends.mla.flashmla_sparse as _flashmla_sparse
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_sail import envs as sail_envs
from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"

logger = init_logger(__name__)

# Captured before patching so every non-rewritten path can delegate.
_upstream_use_fp8_mixed_batch = _flashmla_sparse.use_fp8_mixed_batch
_upstream_bf16_flash_mla_kernel = (
    _flashmla_sparse.FlashMLASparseImpl._bf16_flash_mla_kernel
)

try:
    from flash_mla import flash_mla_sparse_quantized_fwd  # noqa: F401

    _FLASHMLA_QUANTIZED_AVAILABLE = True
except ImportError:
    _FLASHMLA_QUANTIZED_AVAILABLE = False

# MLA head geometry absorbed into the 576-wide MQA query
# (kv_lora_rank 512 | qk_rope_head_dim 64); flash_mla only supports d_v 512.
_V_HEAD_DIM = 512
_Q_HEAD_DIM = 576
# Kernel contract: topk is a positive multiple of 64 and at most 2176.
_MAX_TOPK = 2176
_TOPK_MULTIPLE = 64


def _fp8_prefill_enabled() -> bool:
    """Gate: env on, flash_mla present, PPU sm89+."""
    if not sail_envs.VLLM_SAIL_SPARSE_MLA_FP8_PREFILL:
        return False
    if not _FLASHMLA_QUANTIZED_AVAILABLE:
        return False
    if not current_platform.is_ppu():
        return False
    try:
        capability = current_platform.get_device_capability()
    except Exception:
        return False
    return capability is not None and capability >= (8, 9)


def _force_separate_prefill() -> bool:
    """Whether prefill rows must leave the FP8 mixed-batch route.

    DCP without PCP only supports the mixed-batch fp8 path upstream (the
    separate path returns no LSE for prefill rows), so keep upstream's choice
    there and whenever the vLLM config is not resolvable.
    """
    if not _fp8_prefill_enabled():
        return False
    try:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        if (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
        ):
            return False
    except Exception:
        return False
    logger.info_once(
        "VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1: sparse-MQA prefill takes the "
        "separate prefill/decode path on PPU (fp8_use_mixed_batch=False)."
    )
    return True


def _quantized_prefill_applies(
    impl, q: torch.Tensor, kv: torch.Tensor, topk: int
) -> bool:
    """Gate for one ``_bf16_flash_mla_kernel`` call."""
    if not _fp8_prefill_enabled():
        return False
    if getattr(impl, "pcp_dcp_kv_gather", False):
        # The cross-rank gather path builds its own chunk workspace and LSE.
        return False
    if impl.kv_cache_dtype != "fp8_ds_mla":
        # Only the fp8_ds_mla separate route upconverts KV into the bf16
        # workspace. With a bf16 cache _forward_bf16_kv sends prefill and decode
        # rows read straight from the cache; keep those on the bf16 kernel.
        return False
    if impl.kv_lora_rank != _V_HEAD_DIM or impl.qk_rope_head_dim == 0:
        # NoPE MLA zero-pads the RoPE slot of the 576-wide query; the quantized
        # kernel contract used here is the real 512 | 64 absorbed query.
        return False
    if getattr(impl, "q_head_size", _Q_HEAD_DIM) != _Q_HEAD_DIM:
        # The upconverted workspace rows must be 576 wide as well.
        return False
    if getattr(impl, "dcp_world_size", 1) > 1 or impl.need_to_return_lse_for_decode:
        # The DCP merge consumes an LSE this call does not compute.
        return False
    if q.dtype != torch.bfloat16 or q.shape[-1] != _Q_HEAD_DIM:
        return False
    if kv.dtype != torch.bfloat16 or kv.shape[-1] != _Q_HEAD_DIM:
        return False
    return 0 < topk <= _MAX_TOPK and topk % _TOPK_MULTIPLE == 0


@patch(
    _MODULE,
    "use_fp8_mixed_batch",
    reason=(
        "With fewer than MIN_HEADS_FOR_BF16_PREFILL query heads per rank "
        "(Kimi K3.1-Pro TP8: 12) upstream runs every sparse-MQA prefill token "
        "through the FP8 sparse decode kernel (flash_mla_with_kvcache). The "
        "flash_mla wheel shipped in the PPU image exports "
        "flash_mla_sparse_quantized_fwd (native Q8/KV8 E4M3, in-kernel "
        "quantization of a bf16 gather), which needs the upconverted bf16 KV "
        "rows that only the separate prefill/decode path produces."
    ),
    remove_when=(
        "upstream's sparse-MQA prefill route on PPU runs a quantized sparse "
        "prefill kernel without the FP8 mixed-batch decode call."
    ),
)
def use_fp8_mixed_batch(
    num_heads: int, use_hisparse: bool, pcp_dcp_kv_gather: bool
) -> bool:
    if _force_separate_prefill():
        return False
    return _upstream_use_fp8_mixed_batch(num_heads, use_hisparse, pcp_dcp_kv_gather)


@patch(
    _MODULE,
    "FlashMLASparseImpl._bf16_flash_mla_kernel",
    reason=(
        "The upstream bf16 sparse prefill kernel pads the query heads to a "
        "multiple of 64 and runs BF16 tensor operations. flash_mla's "
        "flash_mla_sparse_quantized_fwd computes the same sparse attention with "
        "native Q8/KV8 E4M3 tensor operations on the unpadded bf16 query, "
        "masking partial head tiles internally; sglang-for-sail already runs "
        "it on the same hardware."
    ),
    remove_when=(
        "upstream selects flash_mla_sparse_quantized_fwd (or another quantized "
        "sparse prefill kernel) for the FlashMLASparseImpl prefill on PPU."
    ),
)
def _bf16_flash_mla_kernel(
    self,
    q: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor | None = None,
    actual_num_heads: int | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if actual_num_heads is None:
        actual_num_heads = q.shape[1]

    if not _quantized_prefill_applies(
        self, q, kv_c_and_k_pe_cache, topk_indices.shape[-1]
    ):
        return _upstream_bf16_flash_mla_kernel(
            self,
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            topk_length=topk_length,
            actual_num_heads=actual_num_heads,
            out=out,
        )

    if kv_c_and_k_pe_cache.dim() == 3:
        kv_c_and_k_pe_cache, _ = _flashmla_sparse.flat_kv_row_view(
            kv_c_and_k_pe_cache, kv_c_and_k_pe_cache.shape[1]
        )
    kv_rows = kv_c_and_k_pe_cache.view(-1, 1, kv_c_and_k_pe_cache.shape[-1])
    num_tokens = q.shape[0]

    logger.info_once(
        "Running the sparse-MQA prefill kernel through "
        "flash_mla.flash_mla_sparse_quantized_fwd on PPU "
        "(VLLM_SAIL_SPARSE_MLA_FP8_PREFILL=1)."
    )
    output, _, lse = flash_mla_sparse_quantized_fwd(
        q=q[:, :actual_num_heads],
        kv=kv_rows,
        indices=topk_indices.view(num_tokens, 1, -1).to(torch.int32),
        sm_scale=self.softmax_scale,
        quantization=None,
        d_v=_V_HEAD_DIM,
        attn_sink=None,
        topk_length=None if topk_length is None else topk_length.to(torch.int32),
        compute_aux=False,
    )
    return output, lse
