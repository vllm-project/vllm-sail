# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of PPU attention registration, factories and metadata."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch
from tests.support.source import function

_BACKENDS = "vllm.v1.attention.backends"
_REGISTRY = "vllm_sail/registry/attention_backends.py"


def test_registration_is_lazy_and_ppu_only(modules):
    platform = NS(is_ppu=lambda: False)
    modules("vllm.platforms", current_platform=platform)
    attn = Mock()
    prefill = Mock()
    modules(
        f"{_BACKENDS}.registry",
        AttentionBackendEnum=NS(
            FLASH_ATTN="fa",
            FLASH_ATTN_DIFFKV="diffkv",
            FLASHMLA="dense",
            FLASHMLA_SPARSE="sparse",
        ),
        register_backend=attn,
    )
    modules(
        f"{_BACKENDS}.mla.prefill.registry",
        MLAPrefillBackendEnum=NS(FLASH_ATTN="prefill"),
        register_mla_prefill_backend=prefill,
    )
    registry = load_patch(_REGISTRY)
    registry.register()
    attn.assert_not_called()
    prefill.assert_not_called()
    platform.is_ppu = lambda: True
    registry.register()
    assert [call.args[0] for call in attn.call_args_list] == [
        "fa",
        "diffkv",
        "dense",
        "sparse",
    ]
    prefill.assert_called_once_with(
        "prefill", "vllm_sail.attention.backends.mla_prefill.PPUFlashAttnPrefillBackend"
    )


@pytest.mark.upstream_source
def test_registered_classes_resolve_through_upstream_enums(
    modules, monkeypatch, upstream_source_root
):
    """Load the pinned enum implementations and the inherited platform hook."""
    source = upstream_source_root / "vllm"
    device = NS(major=8, minor=9)
    resolved = []

    def resolve(path):
        resolved.append(path)
        module, _, name = path.rpartition(".")
        return getattr(load_patch(module.replace(".", "/") + ".py"), name)

    modules("vllm.logger", init_logger=logging.getLogger)
    modules("vllm.utils.import_utils", resolve_obj_by_qualname=resolve)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    modules("vllm.platforms.interface", DeviceCapability=tuple)
    modules("vllm.utils.platform_utils", num_compute_units=lambda index: 5)
    modules("torch", empty=lambda shape, **kwargs: shape, int32=object())
    for prefix in ("", ".mla.prefill"):
        name = f"{_BACKENDS}{prefix}.registry"
        path = upstream_source_root / (name.replace(".", "/") + ".py")
        monkeypatch.setitem(sys.modules, name, load_patch(path))

    from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    registry = load_patch(_REGISTRY)
    registry.register()
    registry.register()
    assert not resolved

    class Backend:
        pass

    class Builder:
        def __init__(self, *args):
            self.use_pcp = False

    modules(
        f"{_BACKENDS}.mla.flashmla",
        FlashMLABackend=Backend,
        FlashMLAMetadataBuilder=Builder,
    )
    modules(
        f"{_BACKENDS}.mla.flashmla_sparse",
        FlashMLASparseBackend=Backend,
        FlashMLASparseMetadataBuilder=Builder,
        FlashMLASparseImpl=object,
    )
    dense = AttentionBackendEnum.FLASHMLA.get_class()
    sparse = AttentionBackendEnum.FLASHMLA_SPARSE.get_class()
    assert dense.supports_compute_capability(device)
    assert not dense.supports_compute_capability(NS(major=9))
    assert sparse.supports_compute_capability(device)
    builder = sparse.get_builder_cls()(None, [], None, NS(index=0))
    assert builder.tile_scheduler_metadata_buffer == (5, 8)
    assert not sparse.get_impl_cls()()._should_use_bf16_small_head_kernel(8)

    class Prefill:
        @classmethod
        def validate_configuration(cls, capability, config):
            assert capability is device
            assert config is selector
            return []

    modules(f"{_BACKENDS}.mla.prefill.base", MLADimensions=object)
    modules(f"{_BACKENDS}.mla.prefill.flash_attn", FlashAttnPrefillBackend=Prefill)
    hook = function(
        source / "platforms/interface.py", "Platform.get_mla_prefill_backend_cls", {}
    )
    selector = object()
    auto = hook(NS(get_device_capability=lambda: device), selector)
    explicit = MLAPrefillBackendEnum.FLASH_ATTN.get_class()
    assert auto.__name__ == explicit.__name__ == "PPUFlashAttnPrefillBackend"
    assert issubclass(auto, Prefill)

    class DiffKV(Backend):
        @classmethod
        def set_head_size_v(cls, value):
            cls.head_size_v = value

    modules(
        f"{_BACKENDS}.flash_attn",
        FlashAttentionBackend=Backend,
        DeviceCapability=lambda *args: args,
        get_flash_attn_version=lambda **kwargs: 3,
        is_quantized_kv_cache=lambda dtype: False,
        flash_attn_supports_kv_cache_dtype=None,
        FA4_SM90_FP8_HEAD_SIZES=(),
    )
    modules(f"{_BACKENDS}.flash_attn_diffkv", FlashAttentionDiffKVBackend=DiffKV)
    fa = AttentionBackendEnum.FLASH_ATTN.get_class()
    modules("vllm_sail.attention.backends.flash_attn", PPUFlashAttentionBackend=fa)
    diff = AttentionBackendEnum.FLASH_ATTN_DIFFKV.get_class()
    assert issubclass(diff, DiffKV)
    assert diff.supports_combination.__func__ is fa.supports_combination.__func__
    diff.set_head_size_v(64)
    assert DiffKV.head_size_v == diff.head_size_v == 64


@pytest.mark.parametrize(
    "version,original,expected", [(2, True, True), (3, True, False), (4, False, False)]
)
def test_only_fa3_relaxes_padding(modules, version, original, expected):
    class Prefill:
        def __init__(self, version):
            self.vllm_flash_attn_version = version
            self.requires_v_padding = original

    modules(f"{_BACKENDS}.mla.prefill.flash_attn", FlashAttnPrefillBackend=Prefill)
    backend = load_patch(
        "vllm_sail/attention/backends/mla_prefill.py"
    ).PPUFlashAttnPrefillBackend
    assert backend(version).requires_v_padding is expected
    assert Prefill(version).requires_v_padding is original


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_dense_scheduler_state(modules, fp8, capture):
    class Builder:
        def __init__(self, spec, layer_names, config, device):
            self.device = device
            self.cg_buf_tile_scheduler_metadata = object() if capture else None
            self.is_fp8_kvcache = fp8

        def _build_decode(self, table, seq_lens_device, *, fail=False):
            assert not self.is_fp8_kvcache
            if fail:
                raise ValueError("bad lengths")
            return NS(scheduler_metadata=NS())

    modules("torch", zeros=lambda shape, **kwargs: shape, int32=object())
    modules("vllm.platforms.interface", DeviceCapability=tuple)
    modules(
        f"{_BACKENDS}.mla.flashmla",
        FlashMLABackend=object,
        FlashMLAMetadataBuilder=Builder,
    )
    schedule = object()
    provider = Mock(return_value=(schedule, None))
    modules("vllm.v1.attention.ops.flashmla", get_mla_metadata_dense_fp8=provider)
    backend = load_patch("vllm_sail/attention/backends/flashmla.py").PPUFlashMLABackend
    builder = backend.get_builder_cls()(None, [], None, object())
    assert builder.cg_buf_tile_scheduler_metadata == ((320, 8) if capture else None)
    with pytest.raises(ValueError, match="bad lengths"):
        builder._build_decode(None, None, fail=True)
    assert builder.is_fp8_kvcache is fp8
    lengths = object()
    result = builder._build_decode(None, lengths)
    assert builder.is_fp8_kvcache is fp8
    if fp8:
        provider.assert_called_once_with(lengths, 1, 1)
        assert result.scheduler_metadata.tile_scheduler_metadata is schedule
        assert result.scheduler_metadata.num_splits is None
    else:
        provider.assert_not_called()
