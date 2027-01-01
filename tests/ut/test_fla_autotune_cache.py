# SPDX-License-Identifier: Apache-2.0
"""FLA decorator-chain regression tests without Triton, torch or vLLM."""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest

from tests.support.modules import load_patch
from tests.support.source import definition


@pytest.mark.upstream_source
def test_fla_overrides_only_target_autotuners(upstream_source_root, modules):
    modules("vllm.logger", init_logger=logging.getLogger)
    cache = load_patch("vllm_sail/triton_kernels/fla_autotune_cache.py")
    for module, kernels in cache._TARGETS.items():
        path = upstream_source_root / (module.replace(".", "/") + ".py")
        for name in kernels:
            decorators = definition(path, name).decorator_list
            assert any(
                getattr(getattr(d, "func", None), "attr", None) == "autotune"
                for d in decorators
            ), f"{module}.{name}"


class Autotuner:
    arg_names = ("N",)

    def __init__(self, fn, configs, key, cache_results=False):
        self.fn = fn
        self.configs = configs
        self.keys = key
        self.cache_results = cache_results

    def run(self, **kwargs):
        return self.fn(**kwargs)

    __call__ = run


class Heuristics:
    arg_names = ("N",)

    def __init__(self, fn, values):
        self.fn = fn
        self.values = values

    def run(self, **kwargs):
        for name, value in self.values.items():
            kwargs[name] = value(kwargs)
        return self.fn.run(**kwargs)

    __call__ = run


@pytest.fixture
def cache_patch(monkeypatch):
    logger = types.ModuleType("vllm.logger")
    logger.init_logger = logging.getLogger
    triton_utils = types.ModuleType("vllm.triton_utils")

    def autotune(configs, key, cache_results=False):
        return lambda fn: Autotuner(fn, configs, key, cache_results)

    triton_utils.triton = types.SimpleNamespace(autotune=autotune)
    for name, module in {
        "vllm.logger": logger,
        "vllm.triton_utils": triton_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).parents[2] / "vllm_sail/triton_kernels/fla_autotune_cache.py"
    spec = importlib.util.spec_from_file_location("_test_fla_cache", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = types.ModuleType("_test_fla_ops")
    monkeypatch.setitem(sys.modules, target.__name__, target)
    module._TARGETS = {target.__name__: ("kernel",)}
    return module, target, triton_utils.triton


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_override_preserves_heuristics_and_enables_inner_cache(
    cache_patch, depth, caplog
):
    module, target, _ = cache_patch
    tuner = Autotuner(lambda **kw: kw, [object()], ["N"])
    original = tuner
    for _ in range(depth):
        original = Heuristics(original, {"EVEN": lambda args: args["N"] % 2 == 0})
    target.kernel = original

    kernel = module.get_fla_overrides()["_test_fla_ops.kernel"]
    rebuilt = kernel
    for _ in range(depth):
        assert isinstance(rebuilt, Heuristics)
        rebuilt = rebuilt.fn
    assert rebuilt.cache_results is True
    assert rebuilt.configs is tuner.configs
    assert rebuilt.keys is tuner.keys
    assert kernel.run(N=4) == ({"N": 4, "EVEN": True} if depth else {"N": 4})
    assert "skipping the cache_results patch" not in caplog.text
    assert target.kernel is original
    assert tuner.cache_results is False


@pytest.mark.upstream_source
@pytest.mark.parametrize("arg_names", [None, ["N"]])
def test_non_callable_fla_chain_preserves_aliases_and_heuristics(
    cache_patch, upstream_source_root, arg_names
):
    module, target, _ = cache_patch
    path = upstream_source_root / "vllm/triton_utils/dispatcher.py"
    core = types.ModuleType("vllm.triton_utils.dispatcher")
    exec(compile(path.read_text(), str(path), "exec"), vars(core))
    tuner = Autotuner(lambda **kw: kw, [object()], ["N"])
    target.kernel = alias = types.SimpleNamespace(
        fn=tuner, values={"EVEN": lambda _: False}
    )
    if arg_names:
        alias.arg_names = arg_names
    core.register_kernels(module.get_fla_overrides())
    core.override_kernel_heuristics({"_test_fla_ops.kernel": {"EVEN": True}})
    assert target.kernel is alias and alias.fn is tuner
    assert alias.values["EVEN"]({}) and tuner.cache_results


def test_rebuild_preserves_pruning_benchmark_and_user_hooks(cache_patch):
    module, target, triton = cache_patch
    tuner = Autotuner(lambda **kw: kw, [object()], ["N"])
    tuner.perf_model = object()
    tuner.configs_top_k = 0.5
    tuner.early_config_prune = object()
    tuner._do_bench = object()
    tuner.pre_hook = object()
    tuner.post_hook = object()
    tuner.user_defined_pre_hook = True
    tuner.user_defined_post_hook = True
    tuner.reset_to_zero = ["out"]
    tuner.restore_value = ["input"]
    tuner.use_cuda_graph = False
    captured = {}

    # Some Triton builds make configs optional, so it must be forwarded even
    # when it is not a required positional parameter in the live signature.
    def autotune(configs=None, key=None, **kwargs):
        captured.update(kwargs)
        return lambda fn: Autotuner(fn, configs, key, kwargs["cache_results"])

    triton.autotune = autotune
    target.kernel = Heuristics(tuner, {})
    rebuilt = module.get_fla_overrides()["_test_fla_ops.kernel"]
    assert rebuilt.fn.configs is tuner.configs
    assert captured["prune_configs_by"] == {
        "perf_model": tuner.perf_model,
        "top_k": 0.5,
        "early_config_prune": tuner.early_config_prune,
    }
    assert captured["do_bench"] is tuner._do_bench
    assert captured["pre_hook"] is tuner.pre_hook
    assert captured["post_hook"] is tuner.post_hook
    assert captured["reset_to_zero"] == ["out"]
    assert captured["restore_value"] == ["input"]
    assert captured["use_cuda_graph"] is False


def test_generated_hooks_are_recreated_without_initializing_driver(cache_patch):
    module, target, triton = cache_patch

    class LazyDriverAutotuner(Autotuner):
        @property
        def do_bench(self):
            raise AssertionError("driver initialized during patch installation")

    tuner = LazyDriverAutotuner(lambda **kw: kw, [object()], ["N"])
    tuner._do_bench = None
    tuner.pre_hook = object()
    tuner.post_hook = object()
    tuner.user_defined_pre_hook = False
    tuner.user_defined_post_hook = False
    tuner.reset_to_zero = ["out"]
    captured = {}

    def autotune(configs, key, **kwargs):
        captured.update(kwargs)
        return lambda fn: Autotuner(fn, configs, key, kwargs["cache_results"])

    triton.autotune = autotune
    target.kernel = tuner
    assert module.get_fla_overrides()
    assert "do_bench" not in captured
    assert "pre_hook" not in captured
    assert "post_hook" not in captured
    assert captured["reset_to_zero"] == ["out"]


def test_ppu_positional_only_signature(cache_patch):
    module, target, triton = cache_patch

    def autotune(configs, key, /, cache_results=False):
        return lambda fn: Autotuner(fn, configs, key, cache_results)

    triton.autotune = autotune
    target.kernel = Autotuner(lambda **kw: kw, [object()], ["N"])
    assert module.get_fla_overrides()["_test_fla_ops.kernel"].cache_results is True


def test_triton_without_disk_cache_keeps_original_kernel(cache_patch, caplog):
    module, target, triton = cache_patch

    def autotune(configs, key):
        raise AssertionError("a rebuild without cache support has no effect")

    triton.autotune = autotune
    target.kernel = original = Heuristics(
        Autotuner(lambda **kw: kw, [object()], ["N"]), {}
    )
    assert module.get_fla_overrides() == {}
    assert target.kernel is original
    assert "no cache_results parameter" in caplog.text


@pytest.mark.parametrize("cycle", [False, True])
def test_missing_autotuner_is_diagnosed_without_replacing_kernel(
    cache_patch, caplog, cycle
):
    module, target, _ = cache_patch
    original = Heuristics(lambda: None, {})
    if cycle:
        original.fn = original
    target.kernel = original
    assert module.get_fla_overrides() == {}
    assert target.kernel is original
    assert "no triton Autotuner" in caplog.text


@pytest.mark.parametrize("v900", [True, False])
@pytest.mark.parametrize("cache_supported", [True, False])
@pytest.mark.parametrize("callable_chain", [True, False])
def test_kkt_excludes_only_the_failing_launch(
    cache_patch, monkeypatch, v900, cache_supported, callable_chain
):
    module, target, triton = cache_patch
    backend = types.ModuleType("vllm_sail.utils.deep_gemm")
    backend.is_ppu_17 = lambda: v900
    monkeypatch.setitem(sys.modules, backend.__name__, backend)

    if not cache_supported:

        def autotune(configs, key):
            return lambda fn: Autotuner(fn, configs, key)

        triton.autotune = autotune

    name = "chunk_scaled_dot_kkt_fwd_kernel"
    module._TARGETS = {target.__name__: (name,)}
    configs = [
        types.SimpleNamespace(kwargs={"BK": bk}, num_warps=w, num_stages=s)
        for bk, w, s in [(32, 8, 2), (32, 8, 3), (32, 4, 2), (64, 8, 2)]
    ]
    original = Autotuner(lambda **kw: kw, configs, ["H", "K"])
    chain = Heuristics(original, {})
    if not callable_chain:
        monkeypatch.delattr(Heuristics, "__call__")
    setattr(target, name, chain)
    overrides = module.get_fla_overrides()
    assert getattr(target, name) is chain and chain.fn is original
    if callable_chain and (cache_supported or v900):
        tuner = overrides[f"{target.__name__}.{name}"].fn
        assert tuner is not original
        assert original.configs is configs and not original.cache_results
    else:
        assert overrides == {}
        tuner = original
    assert len(configs) == 4
    expected = configs[1:] if v900 else configs
    assert all(a is b for a, b in zip(tuner.configs, expected, strict=True))
    assert tuner.cache_results is cache_supported
    assert tuner.keys is original.keys
