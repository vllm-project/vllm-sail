# SPDX-License-Identifier: Apache-2.0
"""QSA attention ShardQ exchange policy stays usable without torch or a device.

Covers the pure half of the attention token sharding
(:mod:`vllm_sail.models.qwen4_exp.qsa_attn_shardq`): the all-to-all split sizes
must partition the packed rows exactly (a lost row would leave stale output; a
double-counted row would corrupt the scatter), the send permutation must visit
every row once, and the gate must fail closed on every uncertainty.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.source import function
from vllm_sail.models.qwen4_exp.qsa_attn_shardq import (
    attn_shardq_reason,
    exchange_counts,
    peer_windows,
)
from vllm_sail.models.qwen4_exp.qsa_indexer_shardq import shardq_windows

_PATCH = "vllm_sail/patch/enhancement/models/qwen4_exp_qsa_shardq.py"


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [4096, 8192, 10000, 16385, 128 * 1024])
def test_exchange_counts_partition_rows(rows: int, world: int) -> None:
    counts = exchange_counts(rows, world)
    assert len(counts) == world
    assert sum(counts) == rows
    assert max(counts) - min(counts) <= 1
    for rank in range(world):
        (a_start, a_end), (b_start, b_end) = shardq_windows(rows, world, rank)
        assert counts[rank] == (a_end - a_start) + (b_end - b_start)


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("rows", [4096, 16385])
def test_peer_windows_tile_rows_in_peer_order(rows: int, world: int) -> None:
    windows = peer_windows(rows, world)
    assert len(windows) == 2 * world
    seen = [-1] * rows
    offset = 0
    for peer in range(world):
        for start, end in windows[2 * peer : 2 * peer + 2]:
            assert (start, end) in shardq_windows(rows, world, peer)
            for row in range(start, end):
                assert seen[row] == -1
                seen[row] = peer
            offset += end - start
    assert offset == rows
    assert all(owner >= 0 for owner in seen)


def _reason(**overrides) -> str | None:
    kwargs = dict(
        enabled=True,
        rows=8192,
        world=4,
        replicas=2,
        min_tokens=4096,
        pcp_world=1,
        dcp_world=1,
        dp_world=1,
        pp_world=1,
        capturing=False,
    )
    kwargs.update(overrides)
    return attn_shardq_reason(**kwargs)


def test_eligible_step_shards() -> None:
    assert _reason() is None
    assert _reason(rows=4096) is None
    assert _reason(world=8, replicas=4) is None


def test_gate_fails_closed() -> None:
    assert _reason(enabled=False) is not None
    assert _reason(replicas=1) is not None
    assert _reason(world=4, replicas=3) is not None
    assert _reason(pcp_world=2) is not None
    assert _reason(dcp_world=4) is not None
    assert _reason(dp_world=2) is not None
    assert _reason(pp_world=2) is not None
    assert _reason(capturing=True) is not None
    assert _reason(rows=4095) is not None
    assert _reason(rows=3, replicas=2) is not None
    assert _reason(min_tokens=16384) is not None


def test_pipeline_opt_in_preserves_other_gates() -> None:
    assert _reason(pp_world=4) is not None
    assert _reason(pp_world=0, pp_local=True) is not None
    assert _reason(pp_world=4, pp_local=True, world=8, rows=4096) is None
    for override in (
        dict(enabled=False),
        dict(rows=4095),
        dict(replicas=1),
        dict(world=7),
        dict(pcp_world=2),
        dict(dcp_world=2),
        dict(dp_world=2),
        dict(capturing=True),
    ):
        assert _reason(pp_world=4, pp_local=True, **override) is not None


def _pipeline_rank(ranks, rank):
    """Run the installed helper's body with only one TP participant present."""
    tp = SimpleNamespace(
        world_size=len(ranks),
        rank_in_group=rank,
        ranks=ranks,
        device_group=tuple(ranks),
    )
    dist = Mock()
    dist.get_rank.side_effect = lambda group=None: (
        ranks[rank] if group is None else group.index(ranks[rank])
    )
    dist.get_backend.return_value = "gloo"
    dist.get_process_group_ranks.side_effect = list
    dist.new_group.side_effect = lambda *, ranks, **kwargs: tuple(ranks)
    create = function(_PATCH, "_pp_kv_head_group", dict(dist=dist, _PP_KV_GROUPS={}))
    return create, tp, dist


def test_pp4_tp8_creates_only_local_kv_group_and_reuses_it() -> None:
    for stage in (3, 0, 2, 1):
        ranks = list(range(8 * stage, 8 * stage + 8))
        for rank in range(8):
            create, tp, dist = _pipeline_rank(ranks, rank)
            group = create(tp, 2)
            start = 2 * (rank // 2)
            expected = ranks[start : start + 2]
            assert list(group) == expected
            assert create(tp, 2) is group
            dist.new_group.assert_called_once_with(
                ranks=expected, backend="gloo", use_local_synchronization=True
            )


def test_pipeline_groups_follow_tp_membership_and_replication() -> None:
    create, tp, dist = _pipeline_rank([1, 3, 5, 7], 2)
    assert create(tp, 2) == (5, 7)
    assert create(tp, 4) == (1, 3, 5, 7)
    assert dist.new_group.call_count == 2


@pytest.mark.parametrize(
    "change",
    [
        dict(rank_in_group=4),
        dict(rank_in_group=1),
        dict(ranks=[4, 5, 6]),
        dict(ranks=[4, 5, 5, 7]),
        dict(ranks=[4, 6, 5, 7]),
        dict(device_group=(4, 5, 7, 6)),
    ],
)
def test_invalid_tp_layout_fails_before_group_creation(change) -> None:
    create, tp, dist = _pipeline_rank([4, 5, 6, 7], 0)
    vars(tp).update(change)
    with pytest.raises(RuntimeError, match="TP ranks"):
        create(tp, 2)
    dist.new_group.assert_not_called()


def test_mismatched_kv_group_is_never_cached() -> None:
    create, tp, dist = _pipeline_rank([4, 5, 6, 7], 1)
    dist.new_group.side_effect = [(5, 4), (4, 5)]
    with pytest.raises(RuntimeError, match="KV-head group"):
        create(tp, 2)
    assert create(tp, 2) == (4, 5)
