"""Exact regressions for the small, synthetic OED2 decision problem."""

from fractions import Fraction as F
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.adaptive_oed.local_reference import (
        Experiment,
        decision_examples,
        evaluate,
        feedback_frontier,
        open_loop_comparison,
    )


ANCHOR = F(1, 20)
BIAS = F(1, 200)


def test_equal_passive_slopes_separate_under_excitation():
    e = Experiment(anchor=ANCHOR)
    a, b, _ = e.worlds
    assert a.q2 != b.q2
    assert e.drop(a, 2, 0) == e.drop(b, 2, 0)
    assert e.drop(a, 2, F(1, 25)) != e.drop(b, 2, F(1, 25))
    with pytest.raises(ValueError, match="infeasible"):
        e.choose(e.start, (F(3, 10),))


def test_action_changes_with_conversion_and_empty_tick_adds_no_evidence():
    e = Experiment(anchor=ANCHOR)
    assert e.choose(e.start, "adaptive") == 0
    probability, first = e.predict(e.start, F(0))[None]
    assert probability == 1 and first.weights == e.start.weights
    next_states = e.predict(first, e.choose(first, "adaptive"))
    assert sum(p for p, _ in next_states.values()) == 1
    assert e.choose(next_states[498][1], "adaptive") == F(1, 10)
    assert e.choose(next_states[499][1], "adaptive") == F(1, 5)
    with pytest.raises(ValueError, match="ended"):
        e.choose(next_states[497][1], "adaptive")


def test_batch_likelihood_equals_sequential_posterior_on_every_trace():
    e = Experiment(anchor=ANCHOR, model_offset=True)
    for leaf in evaluate(e, "adaptive")["leaves"]:
        state = e.start
        weights = list(state.weights)
        energy = F(0)
        for tick, power, code in leaf["trace"]:
            assert power in e.menu(state)
            _, state = e.predict(state, power)[code]
            energy += e.dt * power
            if code is not None:
                for i, world in enumerate(e.worlds):
                    temp = e.initial + world.offset - e.drop(world, tick, energy)
                    weights[i] *= max(0, 1 - abs(temp / e.quantum - code))
        assert tuple(w / sum(weights) for w in weights) == state.weights
        assert leaf["probability"] == weights[leaf["hypothesis"]]


def test_unanchored_q2_fails_even_when_net_is_resolved():
    e = Experiment()
    for policy in e.policies:
        row = evaluate(e, policy)
        assert row["censored"] == 1
        for leaf in row["leaves"]:
            low, high = leaf["interval_W"]
            assert high - low >= F(3, 25)
    assert evaluate(Experiment(target="N"), "adaptive")["covered_success"] == F(77, 96)


def test_feedback_frontier_and_minimum_loss_against_all_preplanned_programs():
    e = Experiment(anchor=ANCHOR)
    best = open_loop_comparison(e)
    assert best["programs"] == 365
    assert best["risk_ticks"] == F(17, 2)
    assert best["covered_success"] == F(35, 48)
    assert best["expected_decision_s"] == F(21, 20)
    row = evaluate(e, "adaptive")
    assert row["risk_ticks"] == F(127, 16)
    assert row["covered_success"] == F(77, 96)
    assert row["expected_decision_s"] == F(89, 80)
    points = feedback_frontier(e)
    assert len(points) == 5
    assert points == [*best["frontier_s_success"], (F(89, 80), F(77, 96))]
    assert min(t / e.dt + e.penalty * (1 - s) for t, s in points) == row["risk_ticks"]
    assert len(list(decision_examples(e))) == len(e.actions) > 0


def test_unmodelled_offset_can_make_a_narrow_band_wrong():
    wrong = evaluate(Experiment(anchor=ANCHOR), "adaptive", sensor_offset=BIAS)
    assert wrong["false_success"] == F(17, 128)
    assert wrong["incompatible"] == F(5, 48)
    assert wrong["covered_success"] == F(9, 16)
    assert wrong["mse_W2"] is None
    expanded = Experiment(anchor=ANCHOR, model_offset=True)
    matched = evaluate(expanded, "adaptive", condition_offset=BIAS)
    assert matched["false_success"] == matched["incompatible"] == 0
    assert matched["covered_success"] == F(21, 32)
