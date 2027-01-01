# SPDX-License-Identifier: Apache-2.0
"""PPU device capability aliases must not activate NVIDIA DSv4.1 code."""

import os
import subprocess
import sys
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import pytest

from tests.support.modules import load_patch


@pytest.mark.requires_runtime
def test_qwen3_engine_args_loads_installed_sail_plugin(tmp_path):
    pytest.importorskip("vllm")
    try:
        distribution("vllm-sail")
    except PackageNotFoundError:
        pytest.skip("requires an installed vllm-sail distribution")

    model_config = (
        Path(__file__).resolve().parents[1]
        / "upstream_reuse/config_fixtures/Qwen/Qwen3-0.6B"
    )
    assert (model_config / "config.json").is_file()
    phases = (
        "plugin registration",
        "serve imports",
        "serve argument parsing",
        "serve validation",
        "parser plugin initialization",
        "engine configuration",
        "complete",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys


def phase(name):
    print(f"Qwen3 preflight: {name}", flush=True)


phase("plugin registration")
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.platforms import current_platform
from vllm_sail import patch, register_out_of_tree
from vllm_sail.platform_utils import is_ppu

model_path = sys.argv[1]
EngineArgs(model=model_path)
assert patch.installed()
register_out_of_tree()
assert is_ppu(current_platform)

phase("serve imports")
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.entrypoints.common.cli_args import init_parser_plugin
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser

phase("serve argument parsing")
command = ServeSubcommand()
root = FlexibleArgumentParser(prog="vllm")
parser = command.subparser_init(root.add_subparsers())
args = parser.parse_args([model_path])

phase("serve validation")
command.validate(args)
phase("parser plugin initialization")
init_parser_plugin(args)

phase("engine configuration")
args.model = args.model_tag
engine_args = AsyncEngineArgs.from_cli_args(args)
config = engine_args.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
assert config.model_config.model == model_path
assert config.device_config.device_type == current_platform.device_type
phase("complete")
""",
            str(model_config),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "VLLM_PLUGINS": "ppu",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=180,
    )
    # The subprocess may emit installed environment details. Report only the
    # fixed checkpoints here, never stdout/stderr from the serving stack.
    markers = {f"Qwen3 preflight: {phase}": phase for phase in phases}
    reached = [markers[line] for line in result.stdout.splitlines() if line in markers]
    assert result.returncode == 0, (
        f"Qwen3 preflight failed at {reached[-1] if reached else 'subprocess startup'} "
        f"(exit {result.returncode})"
    )
    assert reached == list(phases)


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
