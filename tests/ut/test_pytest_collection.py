# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for collecting CPU and device tests together."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from tests.support.runtime_coverage import (
    PIN_MARKS,
    has_runtime_importorskip,
    orphaned_tests,
    unrouted_tests,
    unrouted_ut_tests,
)
from tests.support.source import source_root

ROOT = Path(__file__).parents[2]
TESTS = ROOT / "tests"
# The default-branch controller also classifies release PRs that still carry these tests.
_LEGACY_UT_FILES = {
    "tests/ut/test_model_checkpoint_resolution.py",
    "tests/ut/test_model_generation_sanity.py",
    "tests/ut/test_nightly_wheels_workflow.py",
    "tests/ut/test_ppu_ops_pipeline.py",
    "tests/ut/test_ppu_ops_runner.py",
    "tests/ut/test_ppu_ops_select.py",
}


def validate_skip_ppu_ut_partition(
    *,
    root: Path,
    skip_files: set[str],
    skip_prefixes: tuple[str, ...],
    cpu_by_file: dict[str, int],
    pin_by_file: dict[str, int],
) -> None:
    """Enforce that PPU-skip UT entries only cover pure-CPU tests."""
    for rel, pin_count in sorted(pin_by_file.items()):
        if pin_count > 0 and (rel in skip_files or rel.startswith(skip_prefixes)):
            raise AssertionError(
                f"{rel} has {pin_count} pin-UT items and must not skip PPU"
            )
    ut_root = root / "tests" / "ut"
    prefix_py_files = (
        {
            p.relative_to(root).as_posix()
            for p in ut_root.rglob("*.py")
            if p.is_file() and p.relative_to(root).as_posix().startswith(skip_prefixes)
        }
        if ut_root.is_dir()
        else set()
    )
    checked_ut_files = sorted(
        {p for p in skip_files if p.startswith("tests/ut/")} | prefix_py_files
    )
    for rel in checked_ut_files:
        target = root / rel
        if not target.is_file():
            if rel in _LEGACY_UT_FILES:
                continue
            raise AssertionError(f"SKIP_PPU_FILES entry does not exist: {rel}")
        if cpu_by_file.get(rel, 0) <= 0:
            raise AssertionError(f"SKIP_PPU entry has no CPU UT items: {rel}")
        if pin_by_file.get(rel, 0) != 0:
            raise AssertionError(f"SKIP_PPU entry has pin-UT items: {rel}")
        tree = ast.parse(target.read_text(encoding="utf-8"))
        if has_runtime_importorskip(ast.walk(tree)):
            raise AssertionError(f"SKIP_PPU entry uses runtime importorskip: {rel}")


def test_same_basename_modules_collect_together(tmp_path: Path) -> None:
    files = []
    for tier in ("ut", "e2e"):
        path = tmp_path / tier / "test_shared_name.py"
        path.parent.mkdir()
        path.write_text(
            "from pathlib import Path\n\n"
            f"def test_origin():\n    assert Path(__file__).parent.name == {tier!r}\n",
            encoding="utf-8",
        )
        files.append(str(path))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(ROOT / "pyproject.toml"),
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "-q",
            *files,
        ],
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


def test_ut_partition_is_disjoint_complete_and_source_marked() -> None:
    code = """
import re
import shlex
from pathlib import Path
import pytest
import yaml
from _pytest.mark.expression import Expression
from tests.support.runtime_coverage import PIN_MARKS

workflow = yaml.safe_load(Path(".github/workflows/ut.yaml").read_text())
command = next(
    shlex.split(step["run"])
    for step in workflow["jobs"]["cpu-unit-tests"]["steps"]
    if "pytest" in step.get("run", "")
)
cpu = Expression.compile(command[command.index("-m", 3) + 1])
pin_script = Path("scripts/ci/ppu_pin_ut.sh").read_text()
pin_selector = re.search(r'^\\s+-m "([^"]+)"', pin_script, re.M).group(1)
assert set(pin_selector.split(" or ")) == PIN_MARKS, pin_selector
pin = Expression.compile(pin_selector)

class UTPartition:
    def pytest_collection_modifyitems(self, items):
        missing = [
            item.nodeid for item in items
            if "upstream_source_root" in item.fixturenames
            and not item.get_closest_marker("upstream_source")
        ]
        if missing:
            raise pytest.UsageError("Missing upstream_source markers: " + ", ".join(missing))
        cpu_ids = set()
        pin_ids = set()
        cpu_by_file = {}
        pin_by_file = {}
        for item in items:
            rel = Path(item.fspath).resolve().relative_to(Path.cwd().resolve()).as_posix()
            if cpu.evaluate(lambda mark: mark in item.keywords):
                cpu_ids.add(item.nodeid)
                cpu_by_file[rel] = cpu_by_file.get(rel, 0) + 1
            if pin.evaluate(lambda mark: mark in item.keywords):
                pin_ids.add(item.nodeid)
                pin_by_file[rel] = pin_by_file.get(rel, 0) + 1
        all_ids = {item.nodeid for item in items}
        assert not cpu_ids & pin_ids, sorted(cpu_ids & pin_ids)
        assert cpu_ids | pin_ids == all_ids, sorted(all_ids - cpu_ids - pin_ids)
        from scripts.ci import ppu_ci_command
        from tests.ut.test_pytest_collection import validate_skip_ppu_ut_partition
        validate_skip_ppu_ut_partition(
            root=Path.cwd().resolve(),
            skip_files=ppu_ci_command.SKIP_PPU_FILES,
            skip_prefixes=ppu_ci_command.SKIP_PPU_PREFIXES,
            cpu_by_file=cpu_by_file,
            pin_by_file=pin_by_file,
        )
        print(f"UT partition: CPU={len(cpu_ids)}, pin={len(pin_ids)}, overlap=0")

raise SystemExit(pytest.main(
    ["tests/ut", "--collect-only", "-qq", "-p", "no:cacheprovider", "-s"],
    plugins=[UTPartition()],
))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UT partition:" in result.stdout


# Existing gaps at #551 (92a9251c). Remove entries as they are routed to Pin UT.
# Keep exact names even for modules skipped during collection, so a new test in
# one of those modules cannot silently inherit its siblings' exemption.
_KNOWN_GAPS = {
    "test_gdn_prefill_backends.py::test_the_installed_patch_binds_forward_pla_to_the_real_upstream_module",
    "test_kimi_k3_dsa_front_end.py::test_attention_op_receives_the_strided_column_slice",
    "test_kimi_k3_dsa_front_end.py::test_body_never_copies_the_query",
    "test_kimi_k3_dsa_front_end.py::test_both_gemms_run_on_the_packed_weights",
    "test_kimi_k3_dsa_front_end.py::test_cache_dtype_selects_the_prologue",
    "test_kimi_k3_dsa_front_end.py::test_delegates_to_upstream_off_ppu",
    "test_kimi_k3_dsa_front_end.py::test_install_replaces_target_and_records_the_original",
    "test_kimi_k3_dsa_front_end.py::test_platform_is_only_touched_inside_the_bodies",
    "test_kimi_k3_dsa_front_end.py::test_reapplication_is_rejected",
    "test_nvtx_profiling.py::test_real_torch_attention_dump_restores_values_layout_and_native_parameters",
    "test_nvtx_profiling.py::test_real_torch_input_snapshot_roundtrip",
    "test_step5_sm80_routes.py::test_sm80_missing_launchers_report_no_compiled_op",
    "test_step5_sparse_cases.py::test_real_torch_special_topk_inputs_replay_without_synthetic_content",
    "test_step5_sparse_cases.py::test_real_torch_topk_dump_load_and_replay_uses_values_and_layout",
    "test_step5_static_experts.py::test_megamoe_full_logical_bank_loads_rank63_weights_and_scales",
}


def test_no_orphaned_runtime_tests():
    orphans = orphaned_tests(TESTS)
    assert not orphans, (
        "CI does not collect these tests. Move runtime unit tests to tests/ut/ "
        "with @pytest.mark.requires_runtime or device E2E tests to tests/e2e/:\n"
        + "\n".join(orphans)
    )


def test_runtime_importorskip_is_routed_to_pin_ut():
    gaps = unrouted_ut_tests(TESTS / "ut")
    assert not gaps - _KNOWN_GAPS, (
        "torch/vllm/triton importorskip skips bare CPU UT and Pin UT deselects these "
        "tests. Add @pytest.mark.requires_runtime or a suitable Pin UT marker:\n"
        + "\n".join(sorted(gaps - _KNOWN_GAPS))
    )
    assert not _KNOWN_GAPS - gaps, (
        "Remove resolved entries from _KNOWN_GAPS:\n"
        + "\n".join(sorted(_KNOWN_GAPS - gaps))
    )


def test_source_checkout_validation(tmp_path):
    with pytest.raises(pytest.skip.Exception, match="VLLM_SOURCE_ROOT"):
        source_root(None)
    with pytest.raises(pytest.UsageError, match="requires VLLM_SOURCE_ROOT"):
        source_root(None, required=True)
    for required in (True, False):
        with pytest.raises(pytest.UsageError, match="must contain vllm/__init__.py"):
            source_root(str(tmp_path), required=required)

    package = tmp_path / "vllm"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('must not import')\n")
    assert source_root(str(tmp_path), required=True) == tmp_path.resolve()


def test_skip_ppu_requires_cpu_only_coverage(tmp_path):
    file = "tests/ut/test_example.py"
    fixture = "tests/ut/fixtures/example.py"

    def validate(path, *, cpu=True, pin=False):
        validate_skip_ppu_ut_partition(
            root=tmp_path,
            skip_files={path} if path == file else set(),
            skip_prefixes=("tests/ut/fixtures/",),
            cpu_by_file={path: 1} if cpu else {},
            pin_by_file={path: 1} if pin else {},
        )

    with pytest.raises(AssertionError, match="does not exist"):
        validate(file)
    (tmp_path / file).parent.mkdir(parents=True)
    (tmp_path / file).write_text("def test_ok(): pass\n")
    validate(file)
    with pytest.raises(AssertionError, match="must not skip PPU"):
        validate(file, pin=True)
    with pytest.raises(AssertionError, match="no CPU UT items"):
        validate(file, cpu=False)
    for arg in ('"torch"', 'modname="torch"'):
        (tmp_path / file).write_text(f"def test_rt(): pytest.importorskip({arg})\n")
        with pytest.raises(AssertionError, match="runtime importorskip"):
            validate(file)

    (tmp_path / fixture).parent.mkdir()
    (tmp_path / fixture).write_text('torch = pytest.importorskip("torch")\n')
    with pytest.raises(AssertionError, match="must not skip PPU"):
        validate(fixture, pin=True)
    with pytest.raises(AssertionError, match="no CPU UT items"):
        validate(fixture, cpu=False)
    with pytest.raises(AssertionError, match="runtime importorskip"):
        validate(fixture)


def test_runtime_discovery_checks_nested_tests_and_ignores_helpers(tmp_path):
    tests = tmp_path / "tests"
    for name in ("ut/nested/kernel_test.py", "ut/helper.py", "extra/test_new.py"):
        path = tests / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('def test_kernel(): pytest.importorskip("triton.language")\n')
    assert orphaned_tests(tests) == ["tests/extra/test_new.py"]
    assert unrouted_ut_tests(tests / "ut") == {"nested/kernel_test.py::test_kernel"}


# A bare marker name as a parameter ID also matches pytest's -m expression.
@pytest.mark.parametrize("marker", sorted(PIN_MARKS), ids="marker-{}".format)
def test_pin_marker_covers_inherited_and_parametrized_runtime_tests(marker):
    mark = f"pytest.mark.{marker}"
    source = f"""
        def _load():
            return pytest.importorskip(modname="vllm.platforms")

        @pytest.fixture(name="runtime")
        def _runtime():
            return _load()

        @{mark}
        class TestRouted:
            def test_inherited(self, runtime): pass

        @pytest.mark.usefixtures("runtime")
        class TestMixed:
            @{mark}()
            def test_marked(self): pass
            def test_unmarked(self): pass

        @pytest.mark.parametrize("x", [pytest.param(1, marks=[{mark}])])
        def test_all(x, runtime): pass

        @pytest.mark.parametrize("x", [pytest.param(1, marks={mark}), 2])
        def test_partial(x, runtime): pass

        def test_cpu():
            pytest.importorskip("vllm_sail")
            pytest.importorskip("torchvision")
    """
    assert unrouted_tests(dedent(source)) == {
        "TestMixed::test_unmarked",
        "test_partial",
    }
    assert not unrouted_tests(
        f"pytestmark = [pytest.mark.other, {mark}]\n"
        "torch = pytest.importorskip('torch')\ndef test_math(): pass"
    )


def test_module_and_class_helpers_have_independent_names():
    source = """
        def _runtime():
            return pytest.importorskip("vllm")
        def _cpu(): pass
        def test_same_name():
            _runtime()
        class TestHelpers:
            def _runtime(self): pass
            @classmethod
            def _cpu(cls):
                return pytest.importorskip("torch")
            def test_same_name(self):
                self._runtime()
                _cpu()
            def test_global(self):
                _runtime()
            def test_self(self):
                self._cpu()
            @classmethod
            def test_cls(cls):
                cls._cpu()
    """
    assert unrouted_tests(dedent(source)) == {
        "test_same_name",
        "TestHelpers::test_global",
        "TestHelpers::test_self",
        "TestHelpers::test_cls",
    }


def test_runtime_autouse_fixture_covers_unmarked_tests():
    source = """
        @pytest.fixture(autouse=True)
        def installed():
            pytest.importorskip("vllm")
        @pytest.mark.requires_runtime
        def test_marked(): pass
        def test_missing(): pass
    """
    assert unrouted_tests(dedent(source)) == {"test_missing"}
