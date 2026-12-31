# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp PCP patch install order, source contracts and runtime chain.

Three tiers, following the suite's established split:

* **Bare CPU.** The ``models/`` and ``attention/`` package import order must
  keep the PCP patches ahead of the FA3/fp4 module-level captures: the fp4
  patch captures ``qsa_prepare`` at import, and the FA3/fp4 patches capture the
  indexer/owner bodies, so the PCP-aware replacements must already be installed
  when those captures run. ``gdn_pcp`` must likewise sit between ``gdn`` and
  ``gdn_decode`` (which captures the constructor at module level).
* **Upstream source** (``VLLM_SOURCE_ROOT``). The borrowed PCP bodies must keep
  accepting the pin's keywords, so a pin upgrade that changes a signature
  exposes drift rather than silently dropping an argument.
* **Runtime** (torch + vLLM). The fp4 ``qsa_prepare`` ``allow_wrapping`` chain
  resolves through the PCP-aware wrapper to the pin original, and re-applying a
  PCP patch still trips the double-patch guard.
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tests.support.source import assert_accepts_upstream_keywords, function
from tests.ut.test_model_patches import installed_model_patches  # noqa: F401
from vllm_sail.models.qwen4_exp.pcp_policy import num_tokens_for_dummy_run

_ENHANCEMENT = pathlib.Path(__file__).parents[2] / "vllm_sail" / "patch" / "enhancement"


def _imported_names(init_path: pathlib.Path, module: str) -> list[str]:
    tree = ast.parse(init_path.read_text())
    return [
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == module
        for alias in node.names
    ]


# ---------------------------------------------------------------------------
# Install order (bare CPU)
# ---------------------------------------------------------------------------
def test_models_order_keeps_pcp_ahead_of_the_fa3_fp4_captures() -> None:
    order = _imported_names(
        _ENHANCEMENT / "models" / "__init__.py",
        "vllm_sail.patch.enhancement.models",
    )
    index = {name: order.index(name) for name in order}
    # The PCP flow installs worker -> model/state -> owner/indexer -> fused
    # prepare, each before the next consumes its bodies.
    assert (
        index["qwen4_exp_pcp_worker"]
        < index["qwen4_exp_pcp"]
        < index["qwen4_exp_pcp_qsa"]
        < index["qwen4_exp_pcp_qsa_prepare"]
    )
    # The fp4 patch captures qsa_prepare at module scope, so the PCP-aware
    # wrapper must already be installed on both module paths.
    assert index["qwen4_exp_pcp_qsa_prepare"] < index["qwen4_exp_qsa_fp4"]
    # The FA3 and fp4 patches capture the indexer/owner bodies; the PCP-aware
    # replacements must precede them.
    assert index["qwen4_exp_pcp_qsa"] < index["qwen4_exp_qsa"]
    assert index["qwen4_exp_pcp_qsa"] < index["qwen4_exp_qsa_fp4"]


def test_attention_order_keeps_gdn_pcp_between_gdn_and_gdn_decode() -> None:
    order = _imported_names(
        _ENHANCEMENT / "attention" / "__init__.py",
        "vllm_sail.patch.enhancement.attention",
    )
    index = {name: order.index(name) for name in order}
    assert index["gdn"] < index["gdn_pcp"] < index["gdn_decode"]


def test_max_ple_shards_before_allocation_and_keeps_global_ids():
    group = SimpleNamespace(world_size=8)
    original = Mock(return_value=None)
    allocate = Mock()
    init = function(
        _ENHANCEMENT / "models/qwen4_exp_pcp.py",
        "ple_embedding_init",
        {
            "get_current_vllm_config_or_none": lambda: None,
            "use_qwen4_max_pcp": lambda config: enabled,
            "_upstream_ple_init": original,
            "get_pcp_group": lambda: group,
            "get_tp_group": lambda: SimpleNamespace(world_size=1),
            "_ngram": SimpleNamespace(
                PLEVocabParallelEmbedding=SimpleNamespace(__init__=allocate)
            ),
        },
    )
    layer, method = SimpleNamespace(), object()
    options = dict(embedding_method=method, max_total_tokens=8192, num_ngram_heads=128)
    enabled = False
    init(layer, 64, 8, **options)
    original.assert_called_once_with(
        layer, 64, 8, **options, data_parallel_rank=0, reduce_results=True
    )
    allocate.assert_not_called()

    enabled = True
    group.world_size = 4
    with pytest.raises(RuntimeError, match="PCP8"):
        init(layer, 64, 8, **options)
    group.world_size = 8
    with pytest.raises(RuntimeError, match="reduced"):
        init(layer, 64, 8, **options, reduce_results=False)
    allocate.assert_not_called()
    init(layer, 64, 8, **options)
    allocate.assert_called_once_with(
        layer, 64, 8, quant_method=method, parallel_group=group, reduce_results=True
    )
    assert layer.embedding_method is method
    assert layer.etp_data_parallel_size == 1


def test_max_keeps_short_pipeline_peers_active():
    class Base:
        pcp_world_size = 8
        shard_decode_requests = True

        def replicated_requests(self, lengths, is_prefilling):
            return ~is_prefilling

    manager_cls = function(
        "vllm_sail/models/qwen4_exp/pcp_manager.py",
        "Qwen4MaxPCPManager",
        {
            "Qwen4ExpPCPManager": Base,
            "num_tokens_for_dummy_run": num_tokens_for_dummy_run,
        },
    )
    manager = manager_cls()
    assert not manager.shard_decode_requests
    assert Base.shard_decode_requests
    lengths = np.array([1, 2, 7, 8, 4096])
    prefill = np.array([False, True, True, True, True])
    assert manager.replicated_requests(lengths, prefill).tolist() == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert manager.get_num_tokens_for_dummy_run(8192, 16) >= 15 * 7 + 2 * 506


@pytest.mark.parametrize(
    "partitioned,builder_idx",
    [(False, None), (True, None), (False, 1)],
    ids=["non-pcp", "local-pcp", "global-pcp"],
)
def test_mamba_metadata_and_replayssm_rows(partitioned, builder_idx) -> None:
    """The global batch uses builder 1 but has no local PCP partition."""
    build = Mock(return_value={"gdn": object()})
    rows = Mock(return_value=[True])
    upload = Mock()
    prepare = function(
        _ENHANCEMENT / "models/qwen4_exp_pcp_worker.py",
        "prepare_attn",
        {
            "CUDAGraphMode": SimpleNamespace(FULL=object()),
            "torch": SimpleNamespace(
                bool=bool,
                from_numpy=lambda x: x,
                zeros=lambda n, **kwargs: [False] * n,
            ),
            "MambaHybridAttnMetadata": SimpleNamespace,
            "build_attn_metadata": build,
            "async_tensor_h2d": upload,
        },
    )
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=2,
        query_start_loc=[0, 2],
        query_start_loc_np=[0, 2],
        max_query_len=2,
        seq_lens_cpu_upper_bound=[2],
        is_prefilling_np=[True],
        prefill_runs_as_decode_np=None,
        mamba_prefill_checkpoints=None,
        seq_lens=[2],
        dcp_local_seq_lens=None,
        positions=[0, 1],
        prompt_lens=[2],
        pcp=object() if partitioned else None,
    )
    state = SimpleNamespace(
        max_model_len=32,
        prefix_caching=False,
        _use_replayssm_trackers=True,
        _mamba_ctx=SimpleNamespace(replayssm=SimpleNamespace(prefilling_rows=rows)),
        _is_prefilling_gpu=[False],
        recoverssm=None,
    )
    result = prepare(
        state,
        batch,
        None,
        (),
        None,
        [],
        None,
        for_capture=True,
        metadata_builder_idx=builder_idx,
    )
    assert build.call_args.kwargs["pcp_partitioned"] is partitioned
    assert build.call_args.kwargs["ubatch_idx"] == (builder_idx or 0)
    rows.assert_called_once_with(result, batch.num_reqs)
    assert state._replayssm_query_start_loc is batch.query_start_loc
    upload.assert_called_once_with(rows.return_value, out=state._is_prefilling_gpu)


# ---------------------------------------------------------------------------
# Source contracts (VLLM_SOURCE_ROOT)
# ---------------------------------------------------------------------------
@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "local,local_name,upstream,upstream_name",
    [
        (
            "models/qwen4_exp_pcp",
            "ple_embedding_init",
            "models/qwen4_exp/common/ngram_embedding",
            "Qwen4ExpPLEEmbedding.__init__",
        ),
        (
            "models/qwen4_exp_pcp_worker",
            "check_attention_cp_compatibility",
            "v1/worker/gpu/cp_utils",
            "check_attention_cp_compatibility",
        ),
        (
            "models/qwen4_exp_pcp_worker",
            "prepare_attn",
            "v1/worker/gpu/model_states/mamba_hybrid",
            "MambaHybridModelState.prepare_attn",
        ),
        (
            "attention/gdn_pcp",
            "qwen_gdn_init",
            "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn",
            "QwenGatedDeltaNetAttention.__init__",
        ),
        (
            "models/qwen4_exp_pcp",
            "decoder_layer_forward",
            "models/qwen4_exp/nvidia/model",
            "Qwen4ExpDecoderLayer.forward",
        ),
        (
            "models/qwen4_exp_pcp",
            "model_forward",
            "models/qwen4_exp/nvidia/model",
            "Qwen4ExpModel.forward",
        ),
        (
            "models/qwen4_exp_pcp",
            "conditional_generation_forward",
            "models/qwen4_exp/nvidia/model",
            "Qwen4ExpForConditionalGeneration.forward",
        ),
        (
            "models/qwen4_exp_pcp_qsa_prepare",
            "qsa_prepare",
            "models/qwen4_exp/nvidia/ops/qsa_prepare",
            "qsa_prepare",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "run_qsa",
            "models/qwen4_exp/nvidia/qsa",
            "Qwen4ExpQSAAttention._run_qsa",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "owner_init",
            "models/qwen4_exp/nvidia/qsa",
            "Qwen4ExpQSAAttention.__init__",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "owner_forward",
            "models/qwen4_exp/nvidia/qsa",
            "Qwen4ExpQSAAttention.forward",
        ),
        (
            "models/qwen4_exp_pcp_qsa",
            "indexer_forward",
            "models/qwen4_exp/nvidia/qsa_indexer",
            "QSAIndexer.forward",
        ),
    ],
)
def test_pcp_bodies_accept_upstream_keywords(
    upstream_source_root, local, local_name, upstream, upstream_name
) -> None:
    assert_accepts_upstream_keywords(
        local, local_name, upstream_source_root, upstream, upstream_name
    )


# ---------------------------------------------------------------------------
# Runtime chain (torch + vLLM)
# ---------------------------------------------------------------------------
@pytest.mark.requires_runtime
def test_fp4_qsa_prepare_chains_through_the_pcp_wrapper(
    installed_model_patches,  # noqa: F811
) -> None:
    """fp4 wraps the PCP-aware wrapper, which wraps the pin original.

    The fp4 patch installs with ``allow_wrapping`` over the PCP wrapper installed
    by ``qwen4_exp_pcp_qsa_prepare``; ``original_of`` must walk that chain back to
    the unpatched pin function, and the fp4 replacement's ``__wrapped__`` must be
    the PCP wrapper (the fixture's module-path contract depends on it).
    """
    import importlib

    from vllm_sail.patch.utils import PATCH_MARKER, original_of

    target = "vllm.models.qwen4_exp.nvidia.ops.qsa_prepare.qsa_prepare"
    ops = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    installed = ops.qsa_prepare
    pcp_wrapper = original_of(installed, target)
    pin_original = original_of(pcp_wrapper, target)
    assert installed.__wrapped__ is pcp_wrapper
    assert getattr(pin_original, PATCH_MARKER, {}).get(target) is None


@pytest.mark.requires_runtime
def test_pcp_qsa_prepare_reapplication_raises(installed_model_patches) -> None:  # noqa: F811
    from vllm_sail.patch.utils import patch

    with pytest.raises(RuntimeError, match="already patched"):

        @patch(
            "vllm.models.qwen4_exp.nvidia.ops.qsa_prepare",
            "qsa_prepare",
            reason="test",
            remove_when="never; test-only",
        )
        def qsa_prepare(*args, **kwargs):
            raise AssertionError("must not install")


@pytest.mark.requires_runtime
def test_model_runner_check_attention_cp_compatibility_is_rebound(
    installed_model_patches,  # noqa: F811
) -> None:
    """model_runner from-imports the cp_utils check at module scope and is its
    sole caller; the PCP worker patch must rebind that captured name, or the
    GDN/PLE exemption never reaches the call site."""
    import importlib

    from vllm_sail.patch.utils import PATCH_MARKER

    mr = importlib.import_module("vllm.v1.worker.gpu.model_runner")
    cp_utils = importlib.import_module("vllm.v1.worker.gpu.cp_utils")
    target = "vllm.v1.worker.gpu.model_runner.check_attention_cp_compatibility"
    fn = mr.check_attention_cp_compatibility
    assert getattr(fn, PATCH_MARKER, {}).get(target) is not None
    assert fn is cp_utils.check_attention_cp_compatibility


@pytest.mark.requires_runtime
def test_pcp_active_falls_back_to_the_pcp_group_without_ambient_config(
    installed_model_patches,  # noqa: F811
) -> None:
    """warmup_kernels and the eager forward run outside set_current_vllm_config,
    so _pcp_active must fall back to the persistent PCP group rather than the
    absent ambient config; otherwise the fp4 wrappers misroute PCP calls to the
    MXFP4 bodies, which reject key_positions."""
    import importlib
    import types
    from unittest import mock

    from vllm.distributed import parallel_state

    ops = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    fp4_globals = ops.qsa_prepare.__globals__
    pcp_active = fp4_globals["_pcp_active"]
    no_ambient = {"get_current_vllm_config_or_none": lambda: None}

    group = types.SimpleNamespace(world_size=8)
    with (
        mock.patch.object(parallel_state, "_PCP", group),
        mock.patch.dict(fp4_globals, no_ambient),
    ):
        assert pcp_active() is True
        group.world_size = 1
        assert pcp_active() is False
    with (
        mock.patch.object(parallel_state, "_PCP", None),
        mock.patch.dict(fp4_globals, no_ambient),
    ):
        assert pcp_active() is False
    # An ambient config, when present, takes precedence over the group.
    cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(prefill_context_parallel_size=8)
    )
    with (
        mock.patch.object(parallel_state, "_PCP", None),
        mock.patch.dict(fp4_globals, {"get_current_vllm_config_or_none": lambda: cfg}),
    ):
        assert pcp_active() is True


@pytest.mark.requires_runtime
def test_fp4_qsa_prepare_strips_none_key_positions_when_pcp_off(
    installed_model_patches,  # noqa: F811
) -> None:
    """The PCP-aware indexer passes key_positions=None when PCP is off, but the
    MXFP4 prepare body predates that parameter. The fp4 wrapper must drop the
    None sentinel before delegating (or the non-PCP TP path raises TypeError),
    while a real PCP tensor is preserved so a misroute still fails closed."""
    import importlib
    from unittest import mock

    ops = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")
    wrapper = ops.qsa_prepare
    fp4_globals = wrapper.__globals__
    seen: dict = {}

    def fake_fp4(*args, **kwargs):
        seen.update(kwargs)
        return "fp4"

    routed = {
        "is_ppu_15": lambda: True,
        "_pcp_active": lambda: False,
        "_fp4_qsa_prepare": fake_fp4,
    }
    with mock.patch.dict(fp4_globals, routed):
        seen.clear()
        assert wrapper(key_positions=None) == "fp4"
        assert "key_positions" not in seen
        seen.clear()
        sentinel = object()
        assert wrapper(key_positions=sentinel) == "fp4"
        assert seen["key_positions"] is sentinel
