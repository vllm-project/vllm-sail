# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from vllm_sail.models.deepseek_v41.prefill_reuse import reuse


@pytest.mark.parametrize(
    "change", ["none", "new", "source", "kv", "skip", "stream", "position"]
)
def test_consecutive_consumers_only(change):
    state = {}
    a = NS(layer_id=1, is_kv_source=True, is_index_source=True)
    x = reuse(state, "pages", a, ("stream", 7), object(), object)
    b = NS(
        layer_id=3 if change == "skip" else 2,
        is_kv_source=change == "kv",
        is_index_source=change == "source",
    )
    key = (
        "other" if change == "stream" else "stream",
        8 if change == "position" else 7,
    )
    y = reuse({} if change == "new" else state, "pages", b, key, object(), object)
    assert (x is y) == (change == "none")
