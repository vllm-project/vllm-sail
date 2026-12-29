# SPDX-License-Identifier: Apache-2.0
"""Static model and live batch contracts for the M890 Flash MLA paths."""

VERIFY_ROWS = (32, 64, 128, 256, 512, 1024)
PREFILL_ROWS = (4224, 8448, 16896, 33792, 67584)


def flash_role(config):
    """Only text-only Flash 1017 on an unsharded, single-pipeline target."""
    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
    if getattr(hf, "model_type", None) not in ("deepseek_v41", "deepseek_v41_text"):
        return None
    parallel = config.parallel_config
    mm = getattr(model, "multimodal_config", None)
    if not (
        hf.hidden_size == 5120
        and hf.num_hidden_layers == 40
        and hf.n_routed_experts == 384
        and hf.num_experts_per_tok == 6
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size
        == 1
        and parallel.enable_expert_parallel
        and not parallel.enable_dbo
        and not parallel.enable_eplb
        and config.lora_config is None
        and (mm is None or mm.language_model_only)
    ):
        return None
    spec = config.speculative_config
    if spec is None and parallel.data_parallel_size == 8:
        return "prefill"
    if (
        parallel.data_parallel_size in (32, 64)
        and spec is not None
        and spec.use_dspark()
        and spec.num_speculative_tokens == 3
        and not spec.enable_adaptive_verification
    ):
        return "verify"
    return None


def verify_rows(swa, rows):
    """Reject mixed batches, graph padding and variable-width draft verification."""
    return (
        swa is not None
        and rows in VERIFY_ROWS
        and swa.num_prefills == 0
        and swa.num_prefill_tokens == 0
        and swa.num_decodes * 4 == rows
        and swa.num_decode_tokens == rows
        and not swa.pcp_partitioned
        and swa.prefill_left_visible is None
        and swa.prefill_right_visible is None
    )


def verification_batch(layer, rows):
    if getattr(layer, "_sail_flash_role", None) != "verify" or rows not in VERIFY_ROWS:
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
        metadata.get(layer.swa_cache_layer.prefix), rows
    )


def overlap_role(config, prefix):
    role = flash_role(config)
    if role is None or not prefix:
        return None
    from vllm.model_executor.models.utils import extract_layer_index

    layer = extract_layer_index(prefix)
    if role == "prefill" and 20 <= layer < 40:
        return "tail"
    if role == "verify" and 40 <= layer < 43:
        return "draft"
    if role == "verify" and layer < 40:
        return "target"
    return None


def shared_schedule(role, rows, swa):
    """A bounded replay tail has 128 live rows for each active request."""
    if not role or swa is None or getattr(swa, "pcp_partitioned", False):
        return None
    if role == "tail":
        if (
            rows in (128, 256, 512)
            and swa.num_prefills * 128 == rows
            and swa.num_prefill_tokens == rows
            and not swa.num_decode_tokens
            and not swa.num_decodes
        ):
            return "full"
    if (
        role == "draft"
        and rows in (96, 192)
        and not swa.num_prefills
        and not swa.num_prefill_tokens
    ):
        if swa.num_decodes * 3 == rows and swa.num_decode_tokens == rows:
            return "full"
    if role == "target" and rows == 1024 and verify_rows(swa, rows):
        return "up"
    return None


def packed_slot(table, group, slot):
    """Select the collective by the shared padded slot, never the local live rows."""
    return (
        slot in (128, 256, 512, 1024, *PREFILL_ROWS)
        and group is not None
        and group.world_size == 8
        and table.cpu_offload
        and not table.dp_shared_memory
        and not table.peer_rows
        and table.dp_size == 8
        and table.tp_size == 1
        and table.dim == 256
        and table.n_hash_cols == 24
        and table.part_n_hash_cols == 3
        and table.head_start == 3 * group.rank_in_group
        and table._num_sms > 0
    )
