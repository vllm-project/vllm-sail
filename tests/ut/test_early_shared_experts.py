# SPDX-License-Identifier: Apache-2.0
"""Exercise the opt-in shared-expert schedule without torch or vLLM."""

import importlib.util
from enum import IntEnum
from types import SimpleNamespace

import pytest

from tests.support.source import PACKAGE_ROOT
from vllm_sail import envs

MODULE = PACKAGE_ROOT / "vllm_sail/patch/performance/early_shared_experts.py"
UPSTREAM = "vllm.model_executor.layers.fused_moe.runner.shared_experts"
TARGET = f"{UPSTREAM}.SharedExperts._determine_shared_experts_order"
FLAG = "VLLM_SAIL_EARLY_SHARED_EXPERTS"
ALIAS = "VLLM_PPU_EARLY_SHARED_EXPERTS"


class Order(IntEnum):
    NONE = 0
    NO_OVERLAP = 1
    MK_INTERNAL_OVERLAPPED = 2
    MULTI_STREAM_OVERLAPPED = 3


@pytest.fixture
def schedule(monkeypatch, modules):
    class SharedExperts:
        order = Order.MK_INTERNAL_OVERLAPPED

        def _determine_shared_experts_order(self, hidden_states):
            return self.order

    class Qwen2MoeMLP:
        pass

    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv(ALIAS, raising=False)
    monkeypatch.setenv("VLLM_DEEPEPLL_RECV_HOOK", "0")
    modules("vllm_sail", envs=envs)
    spec = importlib.util.spec_from_file_location("_test_early_shared_experts", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    bf16 = object()
    platform = SimpleNamespace(is_ppu=lambda: True)
    modules("torch", bfloat16=bf16)
    modules("vllm.platforms", current_platform=platform)
    logger = SimpleNamespace(info_once=lambda *_: None)
    modules("vllm.logger", init_logger=lambda _: logger)
    limits = modules("vllm.envs", VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=4)
    modules(UPSTREAM, SharedExperts=SharedExperts, SharedExpertsOrder=Order)

    shared = SharedExperts()
    shared.enable_dbo = False
    shared._moe_config = SimpleNamespace(
        moe_backend="ppu_deep_gemm",
        use_deepep_ll_kernels=True,
        is_lora_enabled=False,
        is_sequence_parallel=False,
        tp_size=1,
        dp_size=8,
        ep_size=8,
        pcp_size=1,
        num_experts=512,
        experts_per_token=10,
        hidden_dim=2560,
        in_dtype=bf16,
    )
    device = SimpleNamespace(type="cuda")
    shared._stream = SimpleNamespace(device=device)
    hidden = SimpleNamespace(shape=(4, 2560), dtype=bf16, device=device)
    up = SimpleNamespace(shape=(1280, 2560), dtype=bf16, device=device)
    down = SimpleNamespace(shape=(2560, 640), dtype=bf16, device=device)
    shared._layer = Qwen2MoeMLP()
    shared._layer.gate_up_proj = SimpleNamespace(weight=up)
    shared._layer.down_proj = SimpleNamespace(weight=down, reduce_results=False)
    return SimpleNamespace(
        module=module,
        shared=shared,
        config=shared._moe_config,
        hidden=hidden,
        device=device,
        up=up,
        down=down,
        gate=shared._layer.gate_up_proj,
        proj=shared._layer.down_proj,
        platform=platform,
        limits=limits,
    )


def test_disabled_by_default_and_canonical_flag_wins(schedule, monkeypatch):
    cls = type(schedule.shared)
    original = cls._determine_shared_experts_order
    schedule.module.install()
    assert cls._determine_shared_experts_order is original
    monkeypatch.setenv(ALIAS, "1")
    monkeypatch.setenv(FLAG, "0")
    schedule.module.install()
    assert cls._determine_shared_experts_order is original


@pytest.mark.parametrize("flag", [FLAG, ALIAS])
def test_install_once_and_launch_before_routing(
    schedule, monkeypatch, patch_utils_module, flag
):
    monkeypatch.setenv(flag, "1")
    cls = type(schedule.shared)
    original = cls._determine_shared_experts_order
    schedule.module.install()
    installed = cls._determine_shared_experts_order
    assert installed is not original
    assert patch_utils_module.original_of(installed, TARGET) is original
    schedule.module.install()
    assert cls._determine_shared_experts_order is installed
    assert [record.target for record in patch_utils_module.PATCH_REGISTRY] == [TARGET]
    assert installed(schedule.shared, schedule.hidden) is Order.MULTI_STREAM_OVERLAPPED

    schedule.module._installed = False
    with pytest.raises(RuntimeError, match="already patched"):
        schedule.module.install()


@pytest.mark.parametrize(
    "field,value",
    [
        ("shared.order", Order.NONE),
        ("shared.order", Order.NO_OVERLAP),
        ("shared.order", Order.MULTI_STREAM_OVERLAPPED),
        ("platform.is_ppu", lambda: False),
        ("limits.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 3),
        ("shared._stream", None),
        ("shared.enable_dbo", True),
        ("config.moe_backend", "triton"),
        ("config.use_deepep_ll_kernels", False),
        ("config.is_lora_enabled", True),
        ("config.is_sequence_parallel", True),
        ("config.tp_size", 2),
        ("config.dp_size", 4),
        ("config.ep_size", 4),
        ("config.pcp_size", 2),
        ("config.num_experts", 256),
        ("config.experts_per_token", 8),
        ("config.hidden_dim", 2048),
        ("config.in_dtype", "fp16"),
        ("hidden.shape", (3, 2560)),
        ("hidden.shape", (5, 2560)),
        ("hidden.shape", (4, 2048)),
        ("hidden.dtype", "fp16"),
        ("device.type", "cpu"),
        ("hidden.device", SimpleNamespace(type="cuda", index=1)),
        ("proj.reduce_results", True),
        ("proj.weight", None),
        ("gate.weight", None),
        ("up.shape", (1024, 2560)),
        ("up.dtype", "fp16"),
        ("down.shape", (2560, 512)),
        ("down.dtype", "fp16"),
    ],
)
def test_defer_to_upstream(schedule, monkeypatch, field, value):
    monkeypatch.setenv(FLAG, "1")
    owner, name = field.split(".")
    monkeypatch.setattr(getattr(schedule, owner), name, value)
    schedule.module.install()
    order = schedule.shared._determine_shared_experts_order(schedule.hidden)
    assert order is schedule.shared.order


def test_unknown_mlp_with_matching_weights_is_untouched(schedule, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    schedule.shared._layer = SimpleNamespace(**vars(schedule.shared._layer))
    schedule.module.install()
    order = schedule.shared._determine_shared_experts_order(schedule.hidden)
    assert order is Order.MK_INTERNAL_OVERLAPPED


def test_recv_hook_keeps_modular_kernel_order(schedule, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("VLLM_DEEPEPLL_RECV_HOOK", "1")
    schedule.module.install()
    order = schedule.shared._determine_shared_experts_order(schedule.hidden)
    assert order is Order.MK_INTERNAL_OVERLAPPED
