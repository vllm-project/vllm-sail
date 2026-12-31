# SPDX-License-Identifier: Apache-2.0
"""Separate model compatibility, live batch metadata and kernel layout."""


def text_config(config):
    model = getattr(config, "model_config", None)
    return getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)


def flash_target(config):
    """Check the local attention partition. Batch type comes from the forward."""
    hf = text_config(config)
    if getattr(hf, "model_type", None) not in ("deepseek_v41", "deepseek_v41_text"):
        return False
    parallel = config.parallel_config
    mm = getattr(config.model_config, "multimodal_config", None)
    return (
        hf.num_hidden_layers > 0
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size
        == 1
        and not parallel.enable_dbo
        and config.lora_config is None
        and (mm is None or mm.language_model_only)
    )


def decode_width(config):
    """A missing width means variable-length verification or an unknown method."""
    spec = config.speculative_config
    if spec is None:
        return 1
    if not spec.use_dspark() or spec.enable_adaptive_verification:
        return None
    gamma = spec.num_speculative_tokens
    return gamma + 1 if isinstance(gamma, int) and gamma > 0 else None


def verify_rows(swa, rows, width):
    """The fixed-width runner supplies at most width rows per live request."""
    return (
        swa is not None
        and width is not None
        and width > 0
        and rows > 0
        and swa.num_prefills == 0
        and swa.num_prefill_tokens == 0
        and swa.num_decodes * width == rows
        and swa.num_decode_tokens == rows
        and not swa.pcp_partitioned
        and swa.prefill_left_visible is None
        and swa.prefill_right_visible is None
    )


def verification_batch(layer, rows):
    if not getattr(layer, "_sail_flash_target", False) or rows <= 0:
        return False
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if (
        not is_forward_context_available()
        or BreakableCUDAGraphCapture.current() is not None
    ):
        return False
    ctx = get_forward_context()
    if ctx.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        return False
    metadata = ctx.attn_metadata
    return isinstance(metadata, dict) and verify_rows(
        metadata.get(layer.swa_cache_layer.prefix), rows, layer._sail_decode_width
    )


def packed_slot(table, group, slot):
    """All ranks must choose the wire format from the same padded slot."""
    return (
        group is not None
        and 0 < slot
        and group.world_size == table.dp_size > 1
        and table.cpu_offload
        and not table.dp_shared_memory
        and not table.peer_rows
        and table.tp_size == 1
        and 16 <= table.dim <= 256
        and table.dim & (table.dim - 1) == 0
        and table.part_n_hash_cols > 0
        and table.n_hash_cols == table.part_n_hash_cols * group.world_size
        and table.head_start == table.part_n_hash_cols * group.rank_in_group
        and slot * table.n_hash_cols * (table.dim + 4) < 2**31
        and table._num_sms > 0
    )
