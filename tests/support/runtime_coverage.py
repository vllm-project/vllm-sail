# SPDX-License-Identifier: Apache-2.0
"""Static UT routing checks, including modules skipped before collection."""

import ast
from pathlib import Path

# .github/workflows/ut.yaml excludes exactly the union in scripts/ci/ppu_pin_ut.sh.
PIN_MARKS = {"requires_runtime", "upstream_source", "ppu", "cap80", "cap89"}
_FUNCTION = ast.FunctionDef | ast.AsyncFunctionDef


def _argument(call, position, name):
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def has_runtime_importorskip(nodes, targets=("torch", "vllm")) -> bool:
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            (isinstance(func, ast.Name) and func.id == "importorskip")
            or (isinstance(func, ast.Attribute) and func.attr == "importorskip")
        ):
            continue
        arg = _argument(node, 0, "modname")
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if arg.value.partition(".")[0] in targets:
                return True
    return False


def _pin_mark(expr):
    if isinstance(expr, ast.List | ast.Tuple):
        return any(map(_pin_mark, expr.elts))
    if isinstance(expr, ast.Call):
        expr = expr.func
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr in PIN_MARKS
        and ast.unparse(expr.value) == "pytest.mark"
    )


def _routed(decorator):
    if _pin_mark(decorator):
        return True
    if not isinstance(decorator, ast.Call) or (
        ast.unparse(decorator.func) != "pytest.mark.parametrize"
    ):
        return False
    # One fully marked axis covers the entire Cartesian product. A single
    # marked case must not hide its unmarked siblings.
    values = _argument(decorator, 1, "argvalues")
    return (
        isinstance(values, ast.List | ast.Tuple)
        and bool(values.elts)
        and all(
            isinstance(case, ast.Call)
            and ast.unparse(case.func) == "pytest.param"
            and any(kw.arg == "marks" and _pin_mark(kw.value) for kw in case.keywords)
            for case in values.elts
        )
    )


def _scope_marked(scope):
    for stmt in reversed(scope.body):
        if isinstance(stmt, ast.Assign | ast.AnnAssign):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
                return _pin_mark(stmt.value)
    return False


def _calls(node):
    # Building a stub class does not execute its methods.
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _FUNCTION | ast.ClassDef | ast.Lambda):
            continue
        if isinstance(child, ast.Call):
            yield child
        yield from _calls(child)


def _runtime_functions(functions):
    """Propagate through direct local helper calls and fixture dependencies."""
    runtime = set()
    autouse = set()
    dependencies = {}
    for func in functions:
        calls = list(_calls(func))
        if has_runtime_importorskip(calls):
            runtime.add(func.name)
        dependencies[func.name] = {
            node.func.id for node in calls if isinstance(node.func, ast.Name)
        }
        fixture = False
        for decorator in func.decorator_list:
            call = isinstance(decorator, ast.Call)
            name = ast.unparse(decorator.func if call else decorator)
            if name == "pytest.fixture":
                fixture = True
                if call and any(
                    kw.arg == "autouse" and ast.unparse(kw.value) == "True"
                    for kw in decorator.keywords
                ):
                    autouse.add(func.name)
            elif call and name == "pytest.mark.usefixtures":
                dependencies[func.name].update(
                    arg.value for arg in decorator.args if isinstance(arg, ast.Constant)
                )
        # Ordinary helper arguments are supplied by callers, not pytest.
        if func.name.startswith("test") or fixture:
            dependencies[func.name].update(
                arg.arg for arg in func.args.args + func.args.kwonlyargs
            )
    while (
        added := {name for name, refs in dependencies.items() if refs & runtime}
        - runtime
    ):
        runtime.update(added)
    return set(dependencies) if runtime & autouse else runtime


def unrouted_tests(source: str) -> set[str]:
    if "importorskip" not in source:
        return set()
    tree = ast.parse(source)
    if _scope_marked(tree):
        return set()
    functions = [n for n in tree.body if isinstance(n, _FUNCTION)]
    module_skip = has_runtime_importorskip(_calls(tree))

    def check(tests, required, skip):
        return {
            f.name
            for f in tests
            if f.name.startswith("test")
            and (skip or f.name in required)
            and not any(map(_routed, f.decorator_list))
        }

    missing = check(functions, _runtime_functions(functions), module_skip)
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or not cls.name.startswith("Test"):
            continue
        if _scope_marked(cls) or any(map(_routed, cls.decorator_list)):
            continue
        methods = [n for n in cls.body if isinstance(n, _FUNCTION)]
        required = _runtime_functions(functions + methods)
        skip = module_skip or has_runtime_importorskip(_calls(cls))
        missing.update(f"{cls.name}::{name}" for name in check(methods, required, skip))
    return missing


def orphaned_tests(tests: Path) -> list[str]:
    return sorted(
        str(path.relative_to(tests.parent))
        for folder in ("tensor", "integration")
        for path in (tests / folder).rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    )
