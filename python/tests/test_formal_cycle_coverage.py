"""Verify exact acceptance boundaries and the fixed-cycle planning CLI."""

import json
import subprocess
import sys
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout import cycle_coverage

    return cycle_coverage


def test_binomial_weights_equal_small_product_law(coverage):
    p = Fraction(2, 5)
    weights, denom = coverage.weights(5, p)
    probabilities = [Fraction(0)] * 6
    for outcomes in product((False, True), repeat=5):
        probabilities[sum(outcomes)] += prod(p if hit else 1 - p for hit in outcomes)
    assert list(map(Fraction, weights, [denom] * 6)) == probabilities


@pytest.mark.parametrize(
    ("n", "passed", "failed", "status"),
    [
        (59, 59, 0, "above_target"),
        (59, 58, 0, "inconclusive"),
        (93, 92, 0, "above_target"),
        (4, 0, 2, "below_target"),
        (4, 4, 0, "inconclusive"),
    ],
)
def test_reference_ambiguity_uses_opposite_count_bounds(
    coverage, n, passed, failed, status
):
    verdict = coverage.assess(
        n,
        passed,
        failed,
        Fraction(19, 20),
        Fraction(1, 20),
        Fraction(1, 20),
        Fraction(1, 100),
    )
    assert verdict["status"] == status
    assert verdict["unresolved"] == n - passed - failed
    assert verdict["above_error_bound"] == Fraction(3, 50)
    assert verdict["both_directions_error_bound"] == Fraction(11, 100)


def test_tail_equal_to_limit_is_accepted_in_each_direction(coverage):
    alpha = Fraction(1, 20)
    assert coverage.assess(1, 1, 0, alpha, alpha, alpha, 0)["status"] == "above_target"
    assert (
        coverage.assess(1, 0, 1, 1 - alpha, alpha, alpha, 0)["status"] == "below_target"
    )
    with pytest.raises(ValueError, match="fit the planned"):
        coverage.assess(2, 2, 1, alpha, alpha, alpha, 0)


def test_exact_plan_search_and_cli(coverage):
    target, alpha, alternative, power = map(Fraction, ("0.95", "0.05", "0.99", "0.8"))
    assert coverage.plan(target, alpha, alternative, power, 123)["status"] == (
        "no_sufficient_plan_in_range"
    )
    script = ROOT / "formal/holdout/cycle_coverage.py"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(script),
            "plan",
            "--target",
            "0.95",
            "--risk-above",
            "0.05",
            "--alternative",
            "0.99",
            "--power",
            "0.8",
            "--max-cycles",
            "124",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["cycles"] == 124
    assert report["minimum_definite_pass"] == 122
    assert Fraction(report["power_at_alternative"]) == sum(
        Fraction(coef) * alternative**k * (1 - alternative) ** (124 - k)
        for k, coef in [(122, 7626), (123, 124), (124, 1)]
    )
