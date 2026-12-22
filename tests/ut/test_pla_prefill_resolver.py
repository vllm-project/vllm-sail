# SPDX-License-Identifier: Apache-2.0
"""Resolve optional GDN prefill implementations without loading device libraries."""

import builtins
from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch


def test_pla_prefill_falls_back_only_for_unsupported_generation(modules, monkeypatch):
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    modules(
        "vllm.logger",
        init_logger=lambda _: NS(warning_once=lambda *_: None),
    )
    modules("vllm_sail.envs", VLLM_SAIL_USE_PLA=True)
    resolver = load_patch("vllm_sail/attention/pla_prefill.py")
    original = builtins.__import__
    message = "driver error"
    attempts = []

    def load(name, *args, **kwargs):
        if name == "pla.prefill.flashqla":
            attempts.append(name)
            raise RuntimeError(message)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", load)
    with pytest.raises(RuntimeError, match="driver error"):
        resolver.get_sail_cuda_pla_prefill_fwd()
    message = "pla.prefill.flashqla's _C facade does not support test"
    assert resolver.get_sail_cuda_pla_prefill_fwd() is None
    assert resolver.get_sail_cuda_pla_prefill_head_configs() == frozenset()
    assert len(attempts) == 2


@pytest.mark.parametrize("has_inference_mode", [False, True])
def test_pla_dense_continuation_requests_final_state(modules, has_inference_mode):
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    modules("vllm.logger", init_logger=lambda _: NS(info_once=lambda *_: None))
    modules("vllm_sail.envs", VLLM_SAIL_USE_PLA=True)
    state = object()

    if has_inference_mode:

        def kernel(*, output_final_state, is_inference=True):
            return state if output_final_state and not is_inference else None
    else:

        def kernel(*, output_final_state):
            return state if output_final_state else None

    modules("pla.prefill.flashqla", chunk_gated_delta_rule_fwd=kernel)
    modules("pla.prefill.flashqla.ops", SUPPORTED_HEAD_CONFIGS=frozenset({(8, 4)}))
    resolver = load_patch("vllm_sail/attention/pla_prefill.py")
    resolved = resolver.get_sail_cuda_pla_prefill_fwd()
    assert resolved(output_final_state=True) is state
    assert resolved(output_final_state=False) is None
    assert resolver.get_sail_cuda_pla_prefill_fwd() is resolved
    if not has_inference_mode:
        assert resolved is kernel
