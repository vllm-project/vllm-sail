# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the optional full-vocabulary DSpark sampler."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.source import function


def test_disabled_sampler_leaves_the_output_untouched(monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_DSV41_GREEDY_MARKOV", "0")
    sample = function(
        "vllm_sail/models/deepseek_v41/dspark.py",
        "DSparkDeepseekV41ForCausalLM.sample_markov_chain",
        {},
    )
    out = np.full((2, 3), -1)
    assert sample(object(), None, None, None, None, None, out) is None
    assert (out == -1).all()


@pytest.mark.parametrize(
    "flag",
    [
        "draft_logits",
        "acceptance_estimator",
        "draft_watermarker",
        "use_confidence_head",
        "enable_adaptive_verification",
        "_d2t_scatter_index",
        "_sharded_sequential_comm",
        "_fuse_markov_bias",
        "_draft_topk",
    ],
)
def test_unsupported_sampling_falls_back_before_writing(flag):
    model = object()
    spec = SimpleNamespace(
        model=model,
        num_speculative_steps=3,
        vocab_size=13,
        draft_logits=None,
        acceptance_estimator=None,
        draft_watermarker=None,
        use_confidence_head=False,
        enable_adaptive_verification=False,
        _d2t_scatter_index=None,
        _sharded_sequential_comm=None,
        _fuse_markov_bias=False,
        _draft_topk=None,
    )
    setattr(spec, flag, True)
    source = "vllm_sail/models/deepseek_v41/greedy_markov.py"
    eligible = function(source, "_eligible", {})
    sample = function(source, "greedy_chain", {"_eligible": eligible})
    out = np.full((2, 3), -1)
    assert sample(model, spec, None, None, out, None) is None
    assert (out == -1).all()


@pytest.mark.parametrize("steps", [1, 2, 3, 5, 8])
def test_greedy_chain_uses_the_actual_draft_axis(steps):
    w = np.arange(13 * 7).reshape(13, 7)
    model = SimpleNamespace(
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w))
        ),
        markov_embed=lambda prev: w[prev],
        markov_bias=lambda embedding: np.eye(len(w))[embedding[:, 0] // 7] * 0.75,
    )

    def column(x, b, y):
        y[:] = (x + b).argmax(axis=1)
        return y

    def pair(x, b, y, weight):
        return y, weight[column(x, b, y)]

    fn = function(
        "vllm_sail/models/deepseek_v41/greedy_markov.py",
        "greedy_chain",
        {
            "torch": SimpleNamespace(stack=lambda xs, dim: np.stack(xs, axis=dim)),
            "_eligible": lambda *unused: True,
            "_column": column,
            "_next_pair": pair,
        },
    )
    logits = np.random.default_rng(17).normal(size=(7, steps, 13))
    prev = np.arange(9)
    idx = np.arange(8, 1, -1)
    dest = np.full((7, steps + 2), -1)
    embed = fn(model, None, logits, prev, dest[:, :steps], idx)
    # The bias at each step must use the previous winner, including gathered anchors.
    expected = np.empty_like(dest[:, :steps])
    current = prev[idx]
    for i in range(steps):
        current = (logits[:, i] + model.markov_bias(w[current])).argmax(axis=1)
        expected[:, i] = current
    np.testing.assert_array_equal(dest[:, :steps], expected)
    assert (dest[:, steps:] == -1).all()
    np.testing.assert_array_equal(
        embed, w[np.column_stack((prev[idx], expected[:, :-1]))]
    )
