# SPDX-License-Identifier: Apache-2.0
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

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
    "local_experts, rows, remapped, fused",
    [
        (6, 64, False, True),
        (6, 128, False, True),
        (12, 64, False, True),
        (12, 128, False, True),
        (3, 64, False, True),
        (24, 128, False, True),
        (6, 32, False, True),
        (6, 256, False, True),
        (6, 64, True, False),
        (0, 64, False, False),
        (11, 128, False, False),
        (6, 512, False, True),
        (12, 1024, False, True),
        (12, 96, False, True),
    ],
)
def test_mask_route_dispatch(local_experts, rows, remapped, fused):
    torch = Mock()
    convert = Mock()
    route = _helpers(
        "masked_route.py", ["mask_route"], dict(torch=torch, convert=convert)
    )["mask_route"]
    experts = SimpleNamespace(
        mma_type="fp4xfp4",
        hidden_size=5120,
        num_experts=384,
        num_logical_experts=384,
        num_local_experts=local_experts,
        top_k=6,
        eplb_state=SimpleNamespace(
            logical_to_physical_map=object() if remapped else None
        ),
        _workspace_tokens=1024,
    )

    def tensor(width, dtype):
        return SimpleNamespace(
            shape=(rows, width),
            numel=lambda: rows * width,
            dtype=dtype,
            device=0,
            is_cuda=True,
            is_contiguous=lambda: True,
        )

    x = tensor(5120, torch.bfloat16)
    ids = tensor(6, torch.int64)
    weights = tensor(6, torch.float32)
    padding = MagicMock(ndim=1, shape=(rows + 4,), dtype=torch.bool, device=0)
    padding.is_contiguous.return_value = True
    result = route(experts, x, weights, ids, padding)
    if fused:
        convert.assert_called_once_with(torch, ids, padding)
        torch.where.assert_not_called()
        assert result is convert.return_value
    else:
        convert.assert_not_called()
        padding.__getitem__.assert_called_once_with((slice(None, rows), None))
        torch.where.assert_called_once_with(padding.__getitem__.return_value, -1, ids)
        assert result is torch.where.return_value


@pytest.mark.parametrize(
    "native,mega_gate,hashed,eplb,expected",
    [
        (True, False, False, False, True),
        (False, False, False, False, False),
        (True, True, False, False, False),
        (True, False, True, False, False),
        (True, False, False, True, False),
    ],
)
def test_bind_without_shared_overlap(
    native, mega_gate, hashed, eplb, expected, monkeypatch
):
    from vllm_sail.models.deepseek_v41 import flash_dispatch

    monkeypatch.setattr(flash_dispatch, "flash_target", lambda config: True)
    experts = SimpleNamespace(mma_type="fp4xfp4")
    ffn = SimpleNamespace(
        use_native_mega_moe=native,
        use_mega_gate=mega_gate,
        gate=SimpleNamespace(tid2eid=1 if hashed else None),
        experts=experts,
    )
    model = SimpleNamespace(layers=[SimpleNamespace(ffn=ffn)])
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=True, enable_eplb=eplb)
    )
    bind = _helpers(
        "masked_route.py",
        ["bind_mask_route"],
        dict(__package__="vllm_sail.models.deepseek_v41", mask_route=object()),
    )["bind_mask_route"]
    bind(model, cfg)
    assert hasattr(experts, "_sail_mask_route") is expected
