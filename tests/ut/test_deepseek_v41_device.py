# SPDX-License-Identifier: Apache-2.0
"""PPU device capability aliases must not activate NVIDIA DSv4.1 code."""

import os
import subprocess
import sys
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.metadata import PackageNotFoundError, distribution

import pytest

from tests.support.modules import load_patch


@pytest.mark.requires_runtime
def test_qwen3_engine_args_loads_installed_sail_plugin(tmp_path):
    pytest.importorskip("vllm")
    try:
        distribution("vllm-sail")
    except PackageNotFoundError:
        pytest.skip("requires an installed vllm-sail distribution")

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from vllm.engine.arg_utils import EngineArgs\n"
            "from vllm_sail import patch, register_out_of_tree\n"
            "args = EngineArgs(model='Qwen/Qwen3-0.6B')\n"
            "assert patch.installed()\n"
            "register_out_of_tree()\n",
        ],
        cwd=tmp_path,
        env={**os.environ, "VLLM_PLUGINS": "ppu"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("legacy", [(), ("ampere",), ("hopper",)])
def test_install_detects_each_legacy_decode_provider(modules, legacy):
    from types import SimpleNamespace as NS

    prefix = "vllm.models.deepseek_v41.nvidia.specialized_decode"
    modules(prefix)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    providers = [
        modules(
            f"{prefix}.{name}",
            __spec__=ModuleSpec(f"{prefix}.{name}", loader=None),
            **{f"is_{name}": lambda: True},
        )
        for name in legacy
    ]

    load_patch("vllm_sail/patch/enhancement/models/deepseek_v41_device.py")

    for name, provider in zip(legacy, providers, strict=True):
        assert getattr(provider, f"is_{name}")() is False


@pytest.mark.parametrize("preloaded", [False, True])
def test_removed_providers_left_as_namespace_packages(modules, tmp_path, preloaded):
    from types import SimpleNamespace as NS

    prefix = "vllm.models.deepseek_v41.nvidia.specialized_decode"
    modules(prefix, __path__=[str(tmp_path)])
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    for architecture in ("ampere", "hopper"):
        (tmp_path / architecture).mkdir()
        if preloaded:
            import_module(f"{prefix}.{architecture}")

    load_patch("vllm_sail/patch/enhancement/models/deepseek_v41_device.py")


@pytest.mark.parametrize("ppu", [False, True])
@pytest.mark.parametrize("sm", [80, 89, 90])
def test_specialized_decode_keeps_native_and_preloaded_consumers_consistent(
    modules, ppu, sm
):
    from types import SimpleNamespace as NS

    prefix = "vllm.models.deepseek_v41.nvidia."
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: ppu))
    ampere_path = prefix + "specialized_decode.ampere"
    hopper_path = prefix + "specialized_decode.hopper"
    ampere = modules(
        ampere_path,
        __spec__=ModuleSpec(ampere_path, loader=None),
        is_ampere=lambda: sm == 80,
    )
    hopper = modules(
        hopper_path,
        __spec__=ModuleSpec(hopper_path, loader=None),
        is_hopper=lambda: sm == 90,
    )
    model = modules(
        prefix + "model", is_ampere=ampere.is_ampere, is_hopper=hopper.is_hopper
    )
    load_patch("vllm_sail/patch/enhancement/models/deepseek_v41_device.py")
    assert model.is_ampere is ampere.is_ampere and model.is_hopper is hopper.is_hopper
    assert model.is_ampere() is (not ppu and sm == 80)
    assert model.is_hopper() is (not ppu and sm == 90)
