# SPDX-License-Identifier: Apache-2.0
"""Enable ``cache_results=True`` on FLA's autotuned Triton kernels.

The fork adds ``cache_results=True`` to the ``@triton.autotune`` decorator of
FLA kernels across eight ``vllm.third_party.flash_linear_attention.ops``
modules. This enables Triton's disk cache of tuning results, in addition to
its normal process-local cache.

The plugin rebuilds each Autotuner through the live ``triton.autotune`` API
with disk caching when available. On V900 the KKT tuner also excludes one
launch that the PPU compiler cannot lower. On builds with non-callable
decorator chains the dispatcher would hide the inner tuner. Update that
tuner in place to preserve all references and Heuristics wrappers.

NOTE: this rebuild preserves the autotuner attributes it can read off the
object (``key``, ``prune_configs_by``, ``reset_to_zero``, ``restore_value``,
``pre_hook``, ``post_hook``, ``use_cuda_graph``). Triton's Autotuner internals
are version-dependent and cannot be exercised in a triton-less test
environment, so on a real PPU host the first launch of each kernel is the
effective check. None of the FLA autotune sites use ``warmup``/``rep``.
"""

from __future__ import annotations

from copy import copy
from importlib import import_module

from vllm.logger import init_logger

logger = init_logger(__name__)


#: Upstream FLA ops modules and the autotuned kernels the fork decorates with
#: cache_results=True. Kept explicit so an upstream rename fails loudly.
_TARGETS: dict[str, tuple[str, ...]] = {
    "vllm.third_party.flash_linear_attention.ops.chunk_delta_h": (
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    ),
    "vllm.third_party.flash_linear_attention.ops.chunk_o": ("chunk_fwd_kernel_o",),
    "vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt": (
        "chunk_scaled_dot_kkt_fwd_kernel",
    ),
    "vllm.third_party.flash_linear_attention.ops.cumsum": (
        "chunk_local_cumsum_scalar_kernel",
        "chunk_local_cumsum_vector_kernel",
    ),
    "vllm.third_party.flash_linear_attention.ops.kda": (
        "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter",
        "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra",
        "recompute_w_u_fwd_kernel",
        "chunk_gla_fwd_kernel_o",
        "kda_gate_fwd_kernel",
    ),
    "vllm.third_party.flash_linear_attention.ops.l2norm": (
        "l2norm_fwd_kernel1",
        "l2norm_fwd_kernel",
    ),
    "vllm.third_party.flash_linear_attention.ops.solve_tril": (
        "solve_tril_16x16_kernel",
        "merge_16x16_to_32x32_inverse_kernel",
        "merge_16x16_to_64x64_inverse_kernel",
    ),
    "vllm.third_party.flash_linear_attention.ops.wy_fast": (
        "recompute_w_u_fwd_kernel",
    ),
}

#: Autotuner attributes forwarded to the rebuilt autotuner. The FLA sites only
#: ever set `key` (plus `use_cuda_graph` on one), but forwarding the rest
#: keeps this correct if upstream starts using them. Triton's Autotuner
#: stores the key list under ``keys`` (plural), hence the alias.
_PRESERVED_ATTRS = (
    "configs",
    "key",
    "prune_configs_by",
    "reset_to_zero",
    "restore_value",
    "pre_hook",
    "post_hook",
    "use_cuda_graph",
    "do_bench",
)
_ATTR_ALIASES = {"key": "keys", "do_bench": "_do_bench"}


def _is_autotuner(obj) -> bool:
    # PPU triton builds rename the Autotuner class; the attribute pair is
    # the stable duck-type across triton variants.
    return hasattr(obj, "fn") and hasattr(obj, "configs")


def _autotuner_chain(kernel):
    """Find the tuner inside Triton's outer Heuristics decorators."""
    wrappers = []
    seen = set()
    while not _is_autotuner(kernel):
        if id(kernel) in seen or not (
            hasattr(kernel, "fn") and hasattr(kernel, "values")
        ):
            return None
        seen.add(id(kernel))
        wrappers.append(kernel)
        kernel = kernel.fn
    return wrappers, kernel


def _supported_configs(kernel_name, configs):
    if kernel_name != "chunk_scaled_dot_kkt_fwd_kernel":
        return configs

    from vllm_sail.utils.deep_gemm import is_ppu_17

    if not is_ppu_17():
        return configs
    # The BF16 self-dot in KKT fails in llvm-irformatter for this launch.
    # Keep the original config objects, order and all other tuning choices.
    allowed = [
        c
        for c in configs
        if (c.kwargs.get("BK"), c.num_warps, c.num_stages) != (32, 8, 2)
    ]
    return allowed if len(allowed) != len(configs) else configs


def _with_cache_results(tuner, configs):
    """Rebuild the tuner with supported configurations and optional caching.

    PPU triton builds expose a different ``autotune`` signature than
    upstream Triton (required positionals, no ``cache_results``), so the
    call is adapted from the live signature instead of assuming one.
    """
    import inspect

    from vllm.triton_utils import triton

    preserved = {}
    for attr in _PRESERVED_ATTRS:
        # Reading do_bench can initialize Triton's driver. Its stored callback
        # preserves a custom benchmark without invoking that cached property.
        value = getattr(tuner, _ATTR_ALIASES.get(attr, attr), None)
        if value is None and attr in _ATTR_ALIASES:
            if attr != "do_bench":
                value = getattr(tuner, attr, None)
        # Generated reset/restore hooks close over the old tuner. Let the new
        # constructor recreate those; only explicit user hooks are portable.
        if attr in ("pre_hook", "post_hook") and not getattr(
            tuner, f"user_defined_{attr}", True
        ):
            continue
        if value is not None:
            preserved[attr] = value
    if "prune_configs_by" not in preserved:
        pruning = {
            key: getattr(tuner, attr, None)
            for key, attr in (
                ("perf_model", "perf_model"),
                ("top_k", "configs_top_k"),
                ("early_config_prune", "early_config_prune"),
            )
        }
        preserved["prune_configs_by"] = {
            key: value for key, value in pruning.items() if value is not None
        }
    params = inspect.signature(triton.autotune).parameters
    has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def accepted(name: str) -> bool:
        return has_varkw or name in params

    kwargs = {name: value for name, value in preserved.items() if accepted(name)}
    if configs is not tuner.configs:
        kwargs["configs"] = configs
    if accepted("cache_results"):
        kwargs["cache_results"] = True
    elif configs is tuner.configs:
        logger.warning(
            "vllm-sail: this triton autotune() has no cache_results parameter; "
            "skipping the FLA autotune cache patch."
        )
        return None

    args = []
    for name, param in params.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name not in kwargs and param.default is param.empty:
            if hasattr(tuner, name):
                kwargs[name] = getattr(tuner, name)
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            if name in kwargs:
                args.append(kwargs.pop(name))
            elif param.default is not param.empty:
                args.append(param.default)
            else:
                raise TypeError(f"cannot recover required autotune argument {name!r}")
    return triton.autotune(*args, **kwargs)(tuner.fn)


def get_fla_overrides() -> dict:
    """Enable disk caching while preserving Triton's decorator chains."""
    overrides = {}
    for module_path, kernel_names in _TARGETS.items():
        module = import_module(module_path)
        for kernel_name in kernel_names:
            kernel = getattr(module, kernel_name)
            chain = _autotuner_chain(kernel)
            if chain is None:
                logger.warning(
                    "vllm-sail: %s.%s has no triton Autotuner in its "
                    "decorator chain (%r); "
                    "skipping the cache_results patch for it.",
                    module_path,
                    kernel_name,
                    type(kernel),
                )
                continue
            wrappers, tuner = chain
            configs = _supported_configs(kernel_name, tuner.configs)
            # Core wraps non-callable KernelInterface objects in KernelOverride,
            # hiding .fn and .values from heuristic updates and JIT warmup.
            # Keep all aliases and filter even if disk caching is unavailable.
            in_place = not callable(kernel) or not hasattr(kernel, "arg_names")
            if in_place and configs is not tuner.configs:
                tuner.configs = configs
            try:
                rebuilt = _with_cache_results(tuner, configs)
            except TypeError as exc:
                logger.warning(
                    "vllm-sail: cannot rebuild %s.%s with this triton's "
                    "autotune signature (%s); skipping the cache_results "
                    "patch for it.",
                    module_path,
                    kernel_name,
                    exc,
                )
                continue
            if rebuilt is None:
                continue
            if in_place:
                if hasattr(tuner, "cache_results") and getattr(
                    rebuilt, "cache_results", False
                ):
                    tuner.cache_results = True
                else:
                    logger.warning(
                        "Cannot enable disk cache for %s.%s without replacing its Triton wrappers",
                        module_path,
                        kernel_name,
                    )
                continue
            # Preserve the original decorator chain for upstream callers.
            for wrapper in reversed(wrappers):
                replacement = copy(wrapper)
                replacement.fn = rebuilt
                rebuilt = replacement
            overrides[f"{module_path}.{kernel_name}"] = rebuilt
    return overrides
