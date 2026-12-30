# SPDX-License-Identifier: Apache-2.0
import weakref

import pytest

from vllm_sail.models.deepseek_v41.mhc_outputs import take


class Activation:
    pass


@pytest.mark.parametrize("change", ["none", "owner", "stream", "expired"])
def test_handoff_is_single_use(change):
    y, owner, other = Activation(), Activation(), Activation()
    y._sail_qkv = (weakref.ref(owner), 1, "quantized")
    consumer = owner if change not in ("owner", "expired") else other
    if change == "expired":
        del owner
    result = take(y, "_sail_qkv", consumer, 2 if change == "stream" else 1)
    assert result == ("quantized" if change == "none" else None)
    assert take(y, "_sail_qkv", consumer, 1) is None
    assert not hasattr(y, "_sail_qkv")
