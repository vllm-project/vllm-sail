# SPDX-License-Identifier: Apache-2.0
"""PPU identity must be available before the general-plugin patch lifecycle."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

import pytest

from tests.support.source import ROOT, definition, function
from vllm_sail.native import hgml


@pytest.mark.upstream_source
@pytest.mark.parametrize("enabled", [False, True])
def test_real_hisparse_admission_rejects_ppu_before_other_config_probes(
    upstream_source_root, enabled
):
    """Execute only the real HiSparse gating section from config without mocking full config initialization."""
    import ast

    node = definition(
        upstream_source_root / "vllm/config/vllm.py", "VllmConfig.__post_init__"
    )
    admission = [
        child
        for child in node.body
        if isinstance(child, ast.If)
        and ast.unparse(child.test)
        == "self.attention_config.hisparse_config is not None"
    ]
    assert len(admission) == 1
    node.name = "admit_hisparse"
    node.body = admission
    node.decorator_list = []
    probes = []
    hook = function(
        ROOT / "vllm_sail/platform.py", "PPUPlatform.get_hisparse_backend_cls", {}
    )

    def backend():
        probes.append("platform")
        return hook(None)

    namespace = {
        "current_platform": types.SimpleNamespace(get_hisparse_backend_cls=backend)
    }
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), "hisparse-admission", "exec"),
        namespace,
    )
    config = types.SimpleNamespace(
        attention_config=types.SimpleNamespace(
            hisparse_config=object() if enabled else None
        )
    )
    # Other config fields are intentionally omitted: PPU rejection must occur before parallel/cache/native checks.
    if enabled:
        with pytest.raises(
            ValueError, match="The current platform does not support HiSparse"
        ):
            namespace["admit_hisparse"](config)
        assert probes == ["platform"]
    else:
        assert namespace["admit_hisparse"](config) is None
        assert probes == []


@pytest.fixture
def platform_classes(monkeypatch):
    cuda_enum = object()

    class CudaPlatformBase:
        @classmethod
        def get_hisparse_backend_cls(cls):
            return "vllm.v1.hisparse.backend.CUDAHiSparseBackend"

        @classmethod
        def check_and_update_config(cls, config):
            config.platform_configured = True

        def __getattr__(self, name):
            # vLLM's fallback returns None for unknown platform capabilities.
            return None

        def is_cuda(self):
            return self._enum is cuda_enum

    modules = {
        "torch": types.SimpleNamespace(
            backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(enable_cudnn_sdp=lambda value: None)
            )
        ),
        "vllm.logger": types.SimpleNamespace(init_logger=logging.getLogger),
        "vllm.platforms.cuda": types.SimpleNamespace(CudaPlatformBase=CudaPlatformBase),
        "vllm.platforms.interface": types.SimpleNamespace(
            DeviceCapability=lambda major, minor: (major, minor),
            PlatformEnum=types.SimpleNamespace(CUDA=cuda_enum),
        ),
        "vllm.v1.attention.backends.registry": types.SimpleNamespace(
            AttentionBackendEnum=object
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).parents[2] / "vllm_sail/platform.py"
    spec = importlib.util.spec_from_file_location("_ppu_identity_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.PPUPlatform, CudaPlatformBase


@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_platform_preserves_flashinfer_sampler_setting(
    platform_classes, monkeypatch, setting
):
    PPUPlatform, _ = platform_classes
    key = "VLLM_USE_FLASHINFER_SAMPLER"
    if setting is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, setting)
    PPUPlatform()
    assert os.getenv(key) == setting


def test_ppu_identity_exists_before_general_patches(platform_classes):
    PPUPlatform, CudaPlatformBase = platform_classes
    platform = PPUPlatform()
    assert platform.is_ppu() is True
    assert PPUPlatform.is_ppu() is True
    assert platform.is_cuda() is True
    assert CudaPlatformBase.get_hisparse_backend_cls() is not None
    assert platform.get_hisparse_backend_cls() is None
    assert PPUPlatform.get_hisparse_backend_cls() is None
    # The upstream predicate may be installed later in the plugin lifecycle.
    CudaPlatformBase.is_ppu = lambda self: False
    assert platform.is_ppu() is True


def test_management_queries_are_lazy(platform_classes, monkeypatch):
    def unexpected_load(*args):
        pytest.fail("Platform identity and warnings must not load HGML")

    monkeypatch.setattr(hgml.C, "CDLL", unexpected_load)
    monkeypatch.setattr(hgml, "_instance", None)
    platform, _ = platform_classes
    assert platform().is_ppu()
    platform.log_warnings()
    assert platform.is_confidential_compute() is False
    assert platform.is_fully_connected([0, 1]) is False


@pytest.mark.upstream_source
def test_hgml_queries_use_the_upstream_device_namespaces(
    platform_classes, upstream_source_root, monkeypatch
):
    platform, cuda_base = platform_classes
    interface = upstream_source_root / "vllm/platforms/interface.py"
    assigned = [1, 2]
    for method in (
        "device_id_to_physical_device_id",
        "visible_device_id_to_physical_device_id",
        "logical_device_id_to_visible_device_id",
    ):
        implementation = function(
            interface,
            f"Platform.{method}",
            {"os": os, "_assigned_physical_gpu_ids": assigned},
        )
        monkeypatch.setattr(
            cuda_base, method, classmethod(implementation), raising=False
        )

    class Devices:
        def count(self):
            return 3

        def uuid(self, index):
            return f"GPU-{index}"

        index_by_uuid = hgml.Hgml.index_by_uuid

        def capability(self, index):
            return 8, index

        def name(self, index):
            return f"PPU {index}"

    monkeypatch.setattr(hgml, "_instance", Devices())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-2,1")
    # DeviceCapability is replaced by a tuple-like stand-in in the fixture.
    assert platform.device_count() == 2
    assert platform.logical_device_id_to_visible_device_id(0) == 1
    assert platform.get_device_capability(0) == (8, 2)
    assert platform.get_device_name(0) == "PPU 1"
    assert platform.get_device_uuid(0) == "GPU-1"


@pytest.mark.parametrize(
    ("use_cumem", "requested", "expected"),
    [
        (False, True, True),
        (False, None, None),
        (True, None, False),
        (True, False, False),
    ],
)
def test_cumem_owns_the_kv_cache(platform_classes, use_cumem, requested, expected):
    platform, _ = platform_classes
    config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enable_cumem_allocator=use_cumem),
        cache_config=types.SimpleNamespace(enable_extensible_kv_cache=requested),
    )
    platform.check_and_update_config(config)
    assert config.cache_config.enable_extensible_kv_cache is expected
    assert config.platform_configured


def test_cumem_rejects_explicit_extensible_kv_cache(platform_classes):
    platform, _ = platform_classes
    config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(enable_cumem_allocator=True),
        cache_config=types.SimpleNamespace(enable_extensible_kv_cache=True),
    )
    with pytest.raises(ValueError, match="Extensible KV cache bypasses"):
        platform.check_and_update_config(config)
