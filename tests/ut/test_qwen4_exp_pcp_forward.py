# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the default path through the Qwen4Exp PCP patches."""

import ast
from functools import partial
from itertools import islice
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.source import ROOT, definition, function

_MODELS = ROOT / "vllm_sail" / "patch" / "enhancement" / "models"
_MODEL = _MODELS / "qwen4_exp_pcp.py"
_PREPARE = _MODELS / "qwen4_exp_pcp_qsa_prepare.py"


def test_multimodal_forward_leaves_deepstack_cleanup_to_embedding():
    forward = function(
        _MODEL,
        "conditional_generation_forward",
        {"get_pp_group": lambda: SimpleNamespace(is_first_rank=True)},
    )
    model = Mock()
    owner = SimpleNamespace(
        language_model=SimpleNamespace(model=model),
        _get_deepstack_input_embeds=Mock(return_value="deepstack"),
    )
    embeds = SimpleNamespace(size=lambda dim: 3)
    assert forward(owner, None, None, inputs_embeds=embeds) is model.return_value
    owner._get_deepstack_input_embeds.assert_called_once_with(3)
    assert model.call_args.kwargs["deepstack_input_embeds"] == "deepstack"


@pytest.mark.parametrize(
    "source,layers,expected",
    [
        ("hc_mean", (), "sample"),
        ("hc_mean", (0, 1), ("sample", ["mean(input)", "mean(combined)"])),
        ("hc_mix", (0, 1), ("sample", ["attention input", "sample"])),
    ],
)
def test_eagle_aux_states_and_final_mixer(source, layers, expected):
    # Run both patched bodies. Only the tensor operations are stand-ins.
    namespace = {
        "get_pp_group": lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        "islice": islice,
        "torch": SimpleNamespace(cat=lambda streams, dim: streams[0]),
    }
    decoder = function(_MODEL, "decoder_layer_forward", namespace)
    forward = function(_MODEL, "model_forward", namespace)
    mlp_hc = SimpleNamespace(
        combine_and_mix=lambda *args: ("state", "mlp input", "injection"),
        combine=lambda *args: "combined",
    )
    layer = SimpleNamespace(
        ple=None,
        attn_hyper_connection=SimpleNamespace(
            mix=lambda x: (x, "attention input", "injection")
        ),
        use_sequence_parallel=False,
        use_hc_sequence_parallel=False,
        layer_type="indexed_attention",
        self_attn=lambda **kwargs: "attention",
        mlp_hyper_connection=mlp_hc,
        mlp=lambda x: "block",
    )
    run_layer = partial(decoder, layer)
    run_layer.mlp_hyper_connection = mlp_hc
    mixer = SimpleNamespace(
        combine_and_mix=Mock(return_value=("multi", "sample", None)),
        mix=Mock(return_value=("multi", "sample", None)),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(hc_count=1, num_hidden_layers=1),
        layers=[run_layer],
        start_layer=0,
        end_layer=1,
        use_hc_sequence_parallel=False,
        _aux_hidden_state_source=source,
        aux_hidden_state_layers=layers,
        _start_layer_ple_prefetch=lambda *args: None,
        _reduce_hc_aux_hidden=lambda x: f"mean({x})",
        hyper_connection_mixer=mixer,
        _mtp_hidden_buffer=None,
    )
    positions = SimpleNamespace(shape=(3,))
    assert forward(model, None, positions, inputs_embeds="input") == expected
    if source == "hc_mean" and 1 in layers:
        mixer.mix.assert_called_once_with("combined")
        mixer.combine_and_mix.assert_not_called()
    else:
        mixer.combine_and_mix.assert_called_once_with("state", "block", "injection")
        mixer.mix.assert_not_called()


def test_qsa_prepare_fp8_specialization_and_reserved_block():
    kernel = definition(_PREPARE, "_qsa_prepare_kernel")
    stores = [
        call
        for call in ast.walk(kernel)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "_store_qat_row"
    ]
    assert len(stores) == 2
    assert all(
        len(c.args) == 4 and ast.unparse(c.args[3]) == "NATIVE_E4M3" for c in stores
    )
    wrapper = definition(_PREPARE, "qsa_prepare")
    assert any(
        isinstance(kw, ast.keyword)
        and kw.arg == "NATIVE_E4M3"
        and ast.unparse(kw.value) == "current_platform.supports_fp8()"
        for kw in ast.walk(wrapper)
    )
    (guard,) = [
        node.value
        for node in ast.walk(kernel)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "state_block_valid"
    ]
    assert ast.unparse(guard) == "(state_block > 0) & (state_block < num_state_blocks)"
