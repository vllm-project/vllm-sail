# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp PCP worker infrastructure: manager selection and dual builders.

Ports the worker-side hunks of upstream PR #70326: the Qwen4Exp PCP manager
subclass is selected through ``GPUModelRunner.pcp_manager_cls``, dummy runs
profile the rank-local token share, replicated GDN/PLE backends are exempt
from the per-backend PCP check, and attention metadata can be built from a
second (global-batch) builder via ``metadata_builder_idx``.
"""

from __future__ import annotations

from importlib import import_module

from vllm_sail.models.qwen4_exp.pcp_manager import (
    Qwen4ExpPCPManager,
    Qwen4MaxPCPManager,
    use_qwen4_max_pcp,
)
from vllm_sail.models.qwen4_exp.pcp_policy import QWEN4_EXP_PCP_ARCHITECTURES
from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_REASON = (
    "Qwen4Exp PCP partitions prefill rows across ranks while GDN/PLE run "
    "on the global batch; the worker needs the Qwen4Exp manager, a "
    "rank-local dummy-run budget and a second metadata builder."
)
_REMOVE_WHEN = (
    "upstream PR #70326 (Qwen4Exp prefill context parallelism) lands in "
    "the verified vLLM pin."
)

_model_runner = import_module("vllm.v1.worker.gpu.model_runner")
_upstream_pcp_manager_cls = _model_runner.GPUModelRunner.pcp_manager_cls
_upstream_dummy_run = _model_runner.GPUModelRunner._dummy_run


@patch(
    "vllm.v1.worker.gpu.model_runner",
    "GPUModelRunner.pcp_manager_cls",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
@property
def pcp_manager_cls(self):
    if self.vllm_config.model_config.architecture in QWEN4_EXP_PCP_ARCHITECTURES:
        if use_qwen4_max_pcp(self.vllm_config):
            return Qwen4MaxPCPManager
        return Qwen4ExpPCPManager
    return _upstream_pcp_manager_cls.fget(self)


@patch(
    "vllm.v1.worker.gpu.model_runner",
    "GPUModelRunner._dummy_run",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
def _dummy_run(self, num_tokens, *args, uniform_decode=False, **kwargs):
    if isinstance(self.pcp_manager, Qwen4ExpPCPManager) and not uniform_decode:
        num_tokens = self.pcp_manager.get_num_tokens_for_dummy_run(
            num_tokens, self.max_num_reqs
        )
    return _upstream_dummy_run(
        self, num_tokens, *args, uniform_decode=uniform_decode, **kwargs
    )


_worker_utils = import_module("vllm.v1.worker.utils")
_upstream_create_metadata_builders = (
    _worker_utils.AttentionGroup.create_metadata_builders
)


@patch(
    "vllm.v1.worker.utils",
    "AttentionGroup.create_metadata_builders",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)
def create_metadata_builders(
    self,
    vllm_config,
    device,
    kernel_block_size=None,
    num_metadata_builders=1,
    kv_cache_group=None,
):
    # Builder 0 serves the rank-local batch, builder 1 the global batch that
    # QSA cache writes and GDN/PLE metadata are built from.
    if (
        vllm_config.parallel_config.prefill_context_parallel_size > 1
        and vllm_config.model_config.architecture in QWEN4_EXP_PCP_ARCHITECTURES
    ):
        num_metadata_builders = max(num_metadata_builders, 2)
    return _upstream_create_metadata_builders(
        self,
        vllm_config,
        device,
        kernel_block_size=kernel_block_size,
        num_metadata_builders=num_metadata_builders,
        kv_cache_group=kv_cache_group,
    )


_cp_utils = import_module("vllm.v1.worker.gpu.cp_utils")
_upstream_check_attention_cp_compatibility = _cp_utils.check_attention_cp_compatibility


def check_attention_cp_compatibility(
    vllm_config: VllmConfig,
    target_layer_names: set[str] | None = None,
) -> None:
    pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
    dcp_size = vllm_config.parallel_config.decode_context_parallel_size
    interleave_size = vllm_config.parallel_config.cp_kv_cache_interleave_size
    if pcp_size * dcp_size > 1:
        compilation_config = getattr(vllm_config, "compilation_config", None)
        cudagraph_mode = getattr(
            compilation_config, "cudagraph_mode", CUDAGraphMode.NONE
        )
        layer_type = cast(type[Any], AttentionLayerBase)
        layers = get_layers_from_vllm_config(vllm_config, layer_type)
        for layer_name, layer in layers.items():
            check_pcp = target_layer_names is None or layer_name in target_layer_names
            get_attn_backend = getattr(layer, "get_attn_backend", None)
            if pcp_size > 1 and check_pcp and get_attn_backend is not None:
                backend = get_attn_backend()
                # PPU MODIFICATION: begin
                qwen4_exp_replicated_backend = (
                    dcp_size == 1
                    and vllm_config.model_config.architecture
                    in (
                        "Qwen4ExpForCausalLM",
                        "Qwen4ExpForConditionalGeneration",
                    )
                    and backend.get_name() in {"GDN_ATTN", "PLE_SHORT_CONV_ATTN"}
                )
                assert backend.supports_pcp() or qwen4_exp_replicated_backend, (
                    "PCP requires attention backend support, "
                    f"but {backend.get_name()} does not support PCP."
                )
                # PPU MODIFICATION: end
                if (
                    dcp_size == 1
                    and cudagraph_mode not in (None, CUDAGraphMode.NONE)
                    and backend.is_mla()
                    and backend.is_sparse()
                    and not getattr(layer, "supports_sparse_pcp_cudagraph", False)
                ):
                    raise NotImplementedError(
                        "Sparse MLA PCP does not yet support CUDA graphs for "
                        f"{type(layer).__name__} ({layer_name}). "
                        "Set -cc.cudagraph_mode=NONE."
                    )
            layer_impl = getattr(layer, "impl", None)
            if layer_impl is None:
                continue
            if not check_pcp and layer_impl.dcp_world_size == 1:
                continue
            if vllm_config.speculative_config is not None and interleave_size > 1:
                assert layer_impl.supports_mtp_with_cp_non_trivial_interleave_size, (
                    "MTP with cp_kv_cache_interleave_size > 1 is not "
                    f"supported in {layer_impl.__class__.__name__}."
                )
            if dcp_size > 1:
                assert layer_impl.need_to_return_lse_for_decode, (
                    "Decode Context Parallelism (DCP) requires attention "
                    "implementations to return the softmax LSE during decode, "
                    f"but {layer_impl.__class__.__name__} does not. "
                    "Try a different backend by setting "
                    "--attention-backend or disable DCP."
                )


check_attention_cp_compatibility = patch(
    "vllm.v1.worker.gpu.cp_utils",
    "check_attention_cp_compatibility",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(check_attention_cp_compatibility, _cp_utils))

# Rebind model_runner's module-level import so its compatibility check sees
# the GDN/PLE exemption.
if (
    getattr(_model_runner, "check_attention_cp_compatibility", None)
    is _upstream_check_attention_cp_compatibility
):
    patch(
        "vllm.v1.worker.gpu.model_runner",
        "check_attention_cp_compatibility",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(check_attention_cp_compatibility)

_mamba_hybrid = import_module("vllm.v1.worker.gpu.model_states.mamba_hybrid")


def prepare_attn(
    self,
    input_batch: InputBatch,
    cudagraph_mode: CUDAGraphMode,
    block_tables: tuple[torch.Tensor, ...],
    slot_mappings: torch.Tensor,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    for_capture: bool = False,
    ubatch_idx: int = 0,
    model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    # PPU MODIFICATION: begin
    metadata_builder_idx: int | None = None,
    # PPU MODIFICATION: end
) -> dict[str, Any]:
    assert ubatch_idx == 0, "DBO is not supported"
    assert model_specific_attn_metadata is None
    # PPU MODIFICATION: begin
    # The upstream builder uses ubatch_idx to select both the metadata builder
    # and its kernel block table. PCP needs a separate slot for the global batch.
    builder_idx = ubatch_idx if metadata_builder_idx is None else metadata_builder_idx
    # PPU MODIFICATION: end
    if cudagraph_mode == CUDAGraphMode.FULL:
        num_reqs = input_batch.num_reqs_after_padding
        num_tokens = input_batch.num_tokens_after_padding
    else:
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
    query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
    # Prefer the promised bound: a capture dummy's measured max is its even
    # split, not the length the graph must replay.
    max_query_len = input_batch.max_query_len
    if max_query_len is None:
        max_query_len = input_batch.num_scheduled_tokens.max().item()
    seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
    if for_capture:
        # Capture with worst-case max_seq_len so the graph is valid at any replay.
        max_seq_len = self.max_model_len
    else:
        max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

    is_prefilling_np = input_batch.is_prefilling_np
    if input_batch.prefill_runs_as_decode_np is not None:
        # A prompt tail the scheduler padded with placeholder drafts must run
        # as a spec-decode row: the prefill kernels can't roll them back.
        is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
    is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
    is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)
    # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
    # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
    # compute them during actual (non-capture) forward execution.
    num_accepted_tokens = None
    num_decode_draft_tokens_cpu = None
    if not for_capture and self.num_speculative_tokens > 0:
        accepted_batch = self._mamba_num_accepted_tokens_batch
        if accepted_batch is None:
            num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
        else:
            num_accepted_tokens = accepted_batch[:num_reqs]
            num_accepted_tokens[input_batch.num_reqs :].fill_(1)
        num_accepted_tokens[: input_batch.num_reqs] = self.num_accepted_tokens_gpu[
            input_batch.idx_mapping
        ]

        # GDN uses >= 0 to select spec-decode rows, so non-decode rows
        # need the -1 sentinel. Decode rows without drafts stay spec rows:
        # only that path applies the previous step's accepted offset.
        num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
        num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
        if num_draft_tokens_per_req is None:
            num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
        # Test request state, not num_scheduled_tokens == draft_count+1:
        # adaptive rewrites num_scheduled_tokens to an even split, so that
        # equality rarely holds and would demote every verify row to decode.
        is_decode = (
            ~is_prefilling_np
            & (input_batch.num_scheduled_tokens > 0)
            & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
        )
        num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
            is_decode, num_draft_tokens_per_req, -1
        )
        num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)

    if self.prefix_caching:
        ctx = self._mamba_ctx
        assert ctx is not None
        aligned_index_builders = []
        for group_idx, group_id in enumerate(ctx.mamba_group_ids):
            for group in attn_groups[group_id]:
                # PPU MODIFICATION: begin
                builder = group.get_metadata_builder(builder_idx)
                # PPU MODIFICATION: end
                if hasattr(builder, "mamba_aligned_state_indices"):
                    aligned_index_builders.append((group_idx, builder))
        if aligned_index_builders:
            all_group_indices = ctx.compute_aligned_state_indices(
                input_batch.seq_lens, num_reqs
            )
            assert ctx.aligned_state_indices is not None
            for group_idx, builder in aligned_index_builders:
                aligned = all_group_indices[group_idx]
                builder.mamba_aligned_state_indices = aligned
                if isinstance(builder, Mamba2AttentionMetadataBuilder):
                    graph_size = builder.decode_cudagraph_max_bs
                    accepted = self._mamba_num_accepted_tokens_batch
                    builder.bind_mrv2_graph_inputs(
                        ctx.aligned_state_indices[group_idx, :graph_size],
                        None if accepted is None else accepted[:graph_size],
                    )

    mamba_attn_metadata = MambaHybridAttnMetadata(
        is_prefilling=is_prefilling,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        mamba_prefill_checkpoints=input_batch.mamba_prefill_checkpoints,
    )
    attn_metadata = build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        query_start_loc_gpu=input_batch.query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        max_query_len=max_query_len,
        seq_lens=input_batch.seq_lens,
        max_seq_len=max_seq_len,
        block_tables=block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_cache_config,
        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
        dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
        positions=input_batch.positions,
        model_specific_attn_metadata=mamba_attn_metadata,
        for_cudagraph_capture=for_capture,
        rswa_prefix_lens=input_batch.prompt_lens,
        pcp_partitioned=input_batch.pcp is not None,
        # PPU MODIFICATION: begin
        ubatch_idx=builder_idx,
        # PPU MODIFICATION: end
    )
    if self._use_replayssm_trackers:
        self._replayssm_query_start_loc = None
        ctx = self._mamba_ctx
        replayssm = None if ctx is None else ctx.replayssm
        # Autotune dummy runs and draft capture can omit Mamba metadata.
        replayssm_prefilling = (
            None
            if replayssm is None
            else replayssm.prefilling_rows(attn_metadata, num_reqs)
        )
        if replayssm_prefilling is not None:
            self._replayssm_query_start_loc = input_batch.query_start_loc
            async_tensor_h2d(
                replayssm_prefilling, out=self._is_prefilling_gpu[:num_reqs]
            )
    if self.recoverssm is not None:
        self.recoverssm.record_step(attn_metadata, attn_groups, for_capture=for_capture)
    return attn_metadata


prepare_attn = patch(
    "vllm.v1.worker.gpu.model_states.mamba_hybrid",
    "MambaHybridModelState.prepare_attn",
    reason=_REASON,
    remove_when=_REMOVE_WHEN,
)(bind_body(prepare_attn, _mamba_hybrid))
