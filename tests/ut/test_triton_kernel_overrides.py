# SPDX-License-Identifier: Apache-2.0
"""Exercise worker registration and launches without torch or Triton."""

import inspect
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch
from tests.support.source import definition, function

SAMPLER = "vllm.v1.worker.gpu.sample.topk_topp_triton"
KIMI = "vllm.models.kimi_k3.nvidia.ops.attn_res"
ENGRAM = "vllm.models.deepseek_v41.common.engram"
INT8 = "vllm.model_executor.layers.quantization.utils.int8_utils"


class Kernel:
    """Expose the JIT protocol checked by the core dispatcher."""

    def __init__(self, fn):
        self.fn = fn
        self.arg_names = list(inspect.signature(fn).parameters)
        self.run = Mock()
        self.warmup = Mock()

    def __getitem__(self, grid):
        return lambda *args, **kw: self.run(*args, grid=grid, **kw)

    def __call__(self):
        raise AssertionError("A device helper must be inlined")


@pytest.fixture
def worker(modules):
    modules("torch", backends=NS(cuda=NS(enable_cudnn_sdp=lambda _: None)))
    modules("vllm.logger", init_logger=lambda _: Mock())
    modules("vllm.platforms.cuda", CudaPlatformBase=object)
    modules("vllm.platforms.interface", DeviceCapability=tuple, PlatformEnum=NS(CUDA=1))
    modules("vllm.v1.attention.backends.registry", AttentionBackendEnum=object)
    platform = load_patch("vllm_sail/platform.py").PPUPlatform
    platform.get_device_capability = Mock(return_value=(8, 9))
    modules("vllm.platforms", current_platform=platform)
    triton = NS(jit=lambda fn=None, **kw: Kernel(fn) if fn else Kernel)
    modules(
        "vllm.triton_utils", HAS_TRITON=True, triton=triton, tl=NS(constexpr=1, uint8=2)
    )
    dispatcher = modules("vllm.triton_utils.dispatcher", register_kernels=Mock())
    sampler = modules(
        SAMPLER, BINS=8192, ROUNDS=4, WARPS=16, _histogram=Kernel(lambda: None)
    )
    modules(KIMI, _attn_res_kernel=Kernel(lambda: None))
    modules(ENGRAM, _engram_lookup_kernel=Kernel(lambda: None))
    modules(INT8, _per_token_group_quant_int8=Kernel(lambda: None))

    # Load real implementations in isolation so imports cannot leak fake JITs
    # to unrelated tests or accidentally register the whole plugin.
    for leaf in (
        "engram",
        "int8_quant",
        "kimi_k3_attn_res",
        "topk_topp_sparse_histogram",
    ):
        mod = load_patch(f"vllm_sail/triton_kernels/{leaf}.py")
        modules(f"vllm_sail.triton_kernels.{leaf}", **vars(mod))
    modules("vllm_sail.triton_kernels.fla_autotune_cache", get_fla_overrides=lambda: {})
    package = load_patch("vllm_sail/triton_kernels/__init__.py")
    modules(
        "vllm_sail.triton_kernels", get_kernel_overrides=package.get_kernel_overrides
    )
    dispatcher.register_kernels.assert_not_called()
    platform.get_device_capability.assert_not_called()
    return platform, dispatcher, sampler


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "capability,peer_rows,packed,fp4,software,byte_view",
    [
        ((8, 0), 32, False, False, True, False),
        ((8, 0), 32, True, False, True, False),
        ((8, 0), 0, True, False, True, True),
        ((8, 0), 0, False, False, True, True),
        ((8, 0), 32, False, True, False, False),
        ((8, 0), 0, False, True, False, False),
        ((8, 9), 32, False, False, False, False),
    ],
)
def test_engram_override_handles_target_launch_without_software_flag(
    worker,
    modules,
    upstream_source_root,
    capability,
    peer_rows,
    packed,
    fp4,
    software,
    byte_view,
):
    platform, dispatcher, _ = worker
    platform.get_device_capability.return_value = capability
    modules("torch", uint8="uint8", float8_e4m3fn="e4m3")
    platform.register_triton_kernel_overrides()
    launcher = dispatcher.register_kernels.call_args.args[0][
        f"{ENGRAM}._engram_lookup_kernel"
    ]
    kernel = modules("vllm_sail.triton_kernels.engram")._engram_lookup_kernel
    device = NS(index=1)
    bytes_tensor = NS(device=device, dtype="uint8")
    dtype = "int64" if peer_rows else "uint8" if fp4 else "e4m3"
    weight = NS(device=device, dtype=dtype, view=Mock(return_value=bytes_tensor))
    indices = NS(shape=(2, 1), device=device, stride=lambda: (1, 1))
    out = NS(
        dtype="uint8" if packed else "bf16",
        stride=lambda dim: 272,
        data_ptr=lambda: 4096,
    )
    table = NS(
        _storage=lambda: (weight, object()),
        _uses_small_host_pages=False,
        _num_sms=16,
        peer_rows=peer_rows,
        peer_ptrs=weight,
        packed_fp4=fp4,
        part_n_hash_cols=1,
        n_hash_cols=1,
        head_start=0,
        vocab_start_idx=0,
        vocab_end_idx=64,
        dim=256,
        block_size=32,
    )
    lookup = function(
        upstream_source_root / "vllm/models/deepseek_v41/common/engram.py",
        "ParallelEngramEmbedding.lookup",
        dict(
            torch=NS(uint8="uint8"),
            tl=NS(uint8="uint8", uint64="uint64"),
            triton=NS(cdiv=lambda n, d: (n + d - 1) // d),
            current_platform=NS(
                has_device_capability=lambda cap: 10 * capability[0] + capability[1]
                >= cap
            ),
            _engram_lookup_thresholds=lambda _: (None, None),
            _engram_lookup_kernel=launcher,
        ),
    )
    lookup(table, indices, out)
    assert kernel.run.call_args.kwargs.get("SOFTWARE_FP8", False) is software
    assert kernel.run.call_args.args[0] is (bytes_tensor if byte_view else weight)
    if byte_view:
        weight.view.assert_called_once_with("uint8")
    else:
        weight.view.assert_not_called()


@pytest.mark.parametrize(
    "cap,bins,enable",
    [
        ((8, 9), 8192, True),
        ((8, 9), 128, False),
        ((8, 0), 8192, False),
        (None, 8192, False),
    ],
)
def test_worker_registers_once_and_guards_sparse_histogram(worker, cap, bins, enable):
    platform, dispatcher, sampler = worker
    platform.get_device_capability.return_value = cap
    sampler.BINS = bins
    platform.register_triton_kernel_overrides()
    platform.register_triton_kernel_overrides()
    dispatcher.register_kernels.assert_called_once()
    overrides = dispatcher.register_kernels.call_args.args[0]
    expected = {
        f"{KIMI}._attn_res_kernel",
        f"{ENGRAM}._engram_lookup_kernel",
        f"{INT8}._per_token_group_quant_int8",
    }
    if enable:
        expected.add(f"{SAMPLER}._histogram")
        assert overrides[f"{SAMPLER}._histogram"].fn.__globals__ is vars(sampler)
    assert set(overrides) == expected


def test_placeholder_skips_registration(worker, modules):
    platform, dispatcher, _ = worker
    modules("vllm.triton_utils", HAS_TRITON=False)
    platform.register_triton_kernel_overrides()
    platform.get_device_capability.assert_not_called()
    dispatcher.register_kernels.assert_not_called()
    modules("vllm.triton_utils", HAS_TRITON=True)
    platform.register_triton_kernel_overrides()
    dispatcher.register_kernels.assert_called_once()


def test_device_overrides_retry_without_reregistering_common_kernels(worker, modules):
    platform, dispatcher, _ = worker
    fla = Mock(return_value={})
    modules("vllm_sail.triton_kernels.fla_autotune_cache", get_fla_overrides=fla)
    platform.get_device_capability.side_effect = [None, (8, 9)]
    platform.register_triton_kernel_overrides()
    fla.assert_not_called()
    platform.register_triton_kernel_overrides()
    platform.register_triton_kernel_overrides()
    fla.assert_called_once_with()
    first, second = dispatcher.register_kernels.call_args_list
    assert f"{ENGRAM}._engram_lookup_kernel" in first.args[0]
    assert set(second.args[0]) == {f"{SAMPLER}._histogram"}


def test_standalone_int8_rounding_before_worker_registration(worker, modules):
    _, dispatcher, _ = worker
    modules(
        "torch",
        int8="int8",
        float32="float32",
        iinfo=lambda _: NS(min=-128, max=127),
        empty_like=Mock(),
        empty=Mock(),
    )
    modules("vllm.triton_utils").triton.next_power_of_2 = lambda n: n
    modules(INT8, per_token_group_quant_int8=lambda: None)
    wrapper = load_patch("vllm_sail/patch/enhancement/int8_quant.py")
    x = NS(shape=(4, 128), is_contiguous=lambda: True, device=0, numel=lambda: 512)
    wrapper.per_token_group_quant_int8(x, 128, use_triton=True, use_rounding=True)
    kernel = modules("vllm_sail.triton_kernels.int8_quant")._per_token_group_quant_int8
    assert kernel.run.call_args.kwargs["use_rounding"] is True
    assert kernel.run.call_args.kwargs["num_warps"] == 2
    dispatcher.register_kernels.assert_not_called()


@pytest.mark.upstream_source
def test_pinned_dispatcher_rebinds_aliases_and_tunes_kimi(
    worker, modules, upstream_source_root
):
    platform, dispatcher, sampler = worker
    path = upstream_source_root / "vllm/triton_utils/dispatcher.py"
    core = ModuleType("vllm.triton_utils.dispatcher")
    exec(compile(path.read_text(), str(path), "exec"), vars(core))
    dispatcher.register_kernels = core.register_kernels
    owner = NS(kernel=sampler._histogram, _kernel_arg_names=("stale",))
    consumer = modules(
        "test_histogram_consumer", cached=sampler._histogram, owner=owner
    )
    platform.register_triton_kernel_overrides()
    histogram = modules(
        "vllm_sail.triton_kernels.topk_topp_sparse_histogram"
    )._histogram
    assert sampler._histogram is consumer.cached is owner.kernel is histogram
    assert not hasattr(owner, "_kernel_arg_names")

    launcher = modules(KIMI)._attn_res_kernel
    jit = modules("vllm_sail.triton_kernels.kimi_k3_attn_res")._attn_res_kernel
    wrapper = function(
        upstream_source_root / "vllm/models/kimi_k3/nvidia/ops/attn_res.py",
        "attn_res",
        dict(
            _attn_res_kernel=launcher,
            current_platform=NS(is_arch_support_pdl=lambda: False),
            triton=NS(next_power_of_2=lambda n: n),
        ),
    )
    for tokens, blocks, expected in [
        (16, 0, (1, 16, 3)),
        (32, 4, (4, 16, 2)),
        (8192, 8, (1, 8, 2)),
    ]:
        t = NS(
            shape=(tokens, 128),
            stride=lambda dim: 1,
            new_empty=lambda shape: NS(stride=lambda dim: 1),
        )
        wrapper(t, None, t, t, t, None, blocks, -1, 1e-6, 1e-6)
        launcher.warmup(grid=(tokens,), num_blocks=blocks, BLOCK_L=1)
        for call in (jit.run.call_args, jit.warmup.call_args):
            kw = call.kwargs
            assert kw["grid"] == (tokens,)
            assert (kw["BLOCK_L"], kw["num_warps"], kw["num_stages"]) == expected


@pytest.mark.upstream_source
def test_registered_jit_arguments_match_core(worker, modules, upstream_source_root):
    platform, dispatcher, _ = worker
    platform.register_triton_kernel_overrides()
    for target, impl in dispatcher.register_kernels.call_args.args[0].items():
        module, name = target.rsplit(".", 1)
        node = definition(
            upstream_source_root / (module.replace(".", "/") + ".py"), name
        )
        if name == "_attn_res_kernel":
            impl = modules("vllm_sail.triton_kernels.kimi_k3_attn_res")._attn_res_kernel
        if name == "_engram_lookup_kernel":
            impl = modules("vllm_sail.triton_kernels.engram")._engram_lookup_kernel
        expected = [arg.arg for arg in node.args.args]
        if name == "_per_token_group_quant_int8":
            expected.append("use_rounding")
            assert (
                inspect.signature(impl.fn).parameters["use_rounding"].default is False
            )
        if name == "_engram_lookup_kernel" and "SOFTWARE_FP8" not in expected:
            expected.append("SOFTWARE_FP8")
            assert (
                inspect.signature(impl.fn).parameters["SOFTWARE_FP8"].default is False
            )
        assert impl.arg_names == expected
