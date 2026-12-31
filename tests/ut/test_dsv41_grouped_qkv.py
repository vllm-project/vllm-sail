# SPDX-License-Identifier: Apache-2.0
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _helpers(file, names, scope):
    tree = ast.parse((ROOT / "vllm_sail/models/deepseek_v41" / file).read_text())
    tree.body = [
        s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name in names
    ]
    exec(compile(tree, file, "exec"), scope)
    return scope


@pytest.mark.parametrize(
    "rows,pitch,expected",
    [
        (32, 50688, True),
        (32, 16896, True),
        (64, 33792, True),
        (64, 16896, False),
        (32, 16900, False),
    ],
)
def test_qkv_layout(rows, pitch, expected):
    compatible = _helpers("verify_inputs.py", ["compatible_cache"], {})[
        "compatible_cache"
    ]
    cache = SimpleNamespace(
        ndim=3,
        shape=(8, rows, 528),
        stride=lambda i=None: (pitch, 528, 1) if i is None else (pitch, 528, 1)[i],
        element_size=lambda: 1,
        data_ptr=lambda: 16,
        storage_offset=lambda: 0,
        untyped_storage=lambda: SimpleNamespace(nbytes=lambda: 8 * pitch),
    )
    assert compatible(cache, rows) is expected
    assert not compatible(cache, rows + 1)
