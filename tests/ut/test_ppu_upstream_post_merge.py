# SPDX-License-Identifier: Apache-2.0
"""Exercise the Canary CPU import shim with the real SAIL platform and bootstrap."""

import os
import subprocess
import sys

import pytest

from scripts.ci import ppu_upstream_post_merge as post_merge


@pytest.fixture
def cpu_import(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(post_merge._CPU_FAST_CHECK_NVML_SHIM)
    upstream = tmp_path / "vllm"
    upstream.mkdir()
    (upstream / "__init__.py").touch()
    (upstream / "logger.py").write_text("from logging import getLogger as init_logger")

    def run(code):
        return subprocess.run(
            [sys.executable, "-c", "import vllm_sail\nvllm_sail.register()\n" + code],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    (str(tmp_path), str(post_merge.REPO_ROOT))
                ),
                "CUDA_VISIBLE_DEVICES": "0",
            },
            capture_output=True,
            text=True,
        )

    return run


@pytest.mark.parametrize("extension", ["_C_stable_libtorch", "_C"])
def test_cpu_import_empty_wheel_without_hgml(cpu_import, tmp_path, extension):
    # The pin and candidate import different side-effect modules in cuda.py.
    platforms = tmp_path / "vllm/platforms"
    platforms.mkdir()
    (platforms / "cuda.py").write_text(
        f"import vllm.{extension}\n"
        "class CudaPlatformBase:\n"
        "    device_id_to_physical_device_id = staticmethod(int)\n"
    )
    result = cpu_import("""
import sys
from collections import namedtuple
from types import SimpleNamespace as NS
from vllm_sail.native import hgml

def no_device(self):
    raise hgml.HgmlError("hgmlInit_v2 failed with HGML status 9")

hgml.Hgml.__init__ = no_device
sys.modules["torch"] = NS(cuda=NS(is_initialized=lambda: False),
                          backends=NS(cuda=NS(enable_cudnn_sdp=lambda _: None)))
sys.modules["vllm.platforms.interface"] = NS(
    PlatformEnum=NS(CUDA=0), get_assigned_physical_gpu_ids=lambda: None,
    DeviceCapability=namedtuple("DeviceCapability", "major minor"))
sys.modules["vllm.v1.attention.backends.registry"] = NS(AttentionBackendEnum=object)
from vllm_sail.platform import PPUPlatform

# flash_linear_attention/ops/utils.py evaluates both queries at import time.
assert PPUPlatform.get_device_name(0) == "PPU-CPU-Probe"
assert PPUPlatform.get_device_capability(0).major == 8
""")
    assert result.returncode == 0, result.stderr


def test_cpu_import_preserves_real_extension_and_hgml(cpu_import, tmp_path):
    (tmp_path / "vllm/_C.py").write_text("real = True")
    result = cpu_import("""
from types import SimpleNamespace
import vllm._C
from vllm_sail.native import hgml

assert vllm._C.real
hgml._instance = SimpleNamespace(count=lambda: 2, name=lambda i: "real")
assert hgml.get_hgml() is hgml._instance
""")
    assert result.returncode == 0, result.stderr


def test_cpu_import_propagates_broken_extension(cpu_import, tmp_path):
    (tmp_path / "vllm/_C.py").write_text("raise ImportError('broken extension')")
    result = cpu_import("import vllm._C")
    assert result.returncode != 0
    assert "ImportError: broken extension" in result.stderr


def test_cpu_import_requires_empty_target_bootstrap(cpu_import, tmp_path):
    (tmp_path / "vllm/_C_stable_libtorch.py").touch()
    result = cpu_import("import vllm._C")
    assert result.returncode != 0
    assert "No module named 'vllm._C'" in result.stderr


def test_cpu_import_hgml_with_no_devices(cpu_import):
    result = cpu_import("""
from types import SimpleNamespace
from vllm_sail.native import hgml

hgml._instance = SimpleNamespace(count=lambda: 0)
assert hgml.get_hgml().count() == 1
assert hgml.get_hgml().capability(0) == (8, 9)
""")
    assert result.returncode == 0, result.stderr
