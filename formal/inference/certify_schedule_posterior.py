"""Enclose finite posterior probabilities under the two exact scalar OU laws."""

import argparse
import hashlib
import json
import sys
from fractions import Fraction as F
from math import ceil, floor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from formal.bench_a.check import Interval, decay

SCALE = 2**128


def point(value):
    return Interval.point(F(value))


def outward(box):
    return Interval(F(floor(box.lo * SCALE), SCALE), F(ceil(box.hi * SCALE), SCALE))


def quotient(numerator, denominator):
    if denominator.lo <= 0:
        raise ValueError("could not bound the denominator away from zero")
    return outward(numerator * Interval(1 / denominator.hi, 1 / denominator.lo))


def square(box):
    lo, hi = sorted((box.lo**2, box.hi**2))
    return outward(Interval(0 if box.lo <= 0 <= box.hi else lo, hi))


def exp_negative(value):
    """Enclose exp(-value) for an exact, nonnegative rational value."""
    if value < 0:
        raise ValueError("negative decay exponent")
    if value >= 128:
        # e > 2. At this resolution the upper bound fits in one grid unit.
        return Interval(F(0), F(1, SCALE))
    halves = 0
    while value > 1:
        value /= 2
        halves += 1
    result = outward(decay(value))
    for _ in range(halves):
        result = square(result)
    return result


def interval_decay(x):
    return Interval(exp_negative(x.hi).lo, exp_negative(x.lo).hi)


def half_quadratic(times, observations, predictions, eta, white, corr, tau):
    """Scalar innovation quadratic, with K/eta^2 and residuals divided by eta."""
    n = len(times)
    if len(observations) != n or len(predictions) != n:
        raise ValueError("unaligned retained observations")
    if eta <= 0 or white <= 0 or corr < 0 or tau <= 0:
        raise ValueError("expected positive eta, white noise and tau")
    w, v = point(white**2), point(corr**2)
    mean, post, energy = point(0), v, point(0)
    for i, t in enumerate(times):
        dt = (t - times[i - 1]) / tau if i else F(0)
        phi = exp_negative(dt)
        phi_sq = square(phi)
        forecast = outward(phi * mean)
        prior = outward(phi_sq * post + (point(1) - phi_sq) * v)
        # The exact prior is nonnegative, even if outward rounding crosses zero.
        prior = Interval(max(prior.lo, F(0)), prior.hi)
        innovation = point((observations[i] - predictions[i]) / eta) - forecast
        variance = w + prior
        energy += quotient(square(innovation), variance)
        mean = outward(forecast + quotient(prior * innovation, variance))
        post = quotient(w * prior, variance)
    return outward(energy * point(F(1, 2)))


def mass(weights, selected):
    """Normalize one event with separate positive sums on its two sides."""
    inside = sum((x for x, use in zip(weights, selected, strict=True) if use), point(0))
    outside = sum(
        (x for x, use in zip(weights, selected, strict=True) if not use), point(0)
    )
    if inside.lo + outside.lo <= 0:
        raise ValueError("could not bound total unnormalized posterior mass")
    return Interval(
        inside.lo / (inside.lo + outside.hi),
        inside.hi / (inside.hi + outside.lo),
    )


def weight_intervals(energies, prefactors):
    anchor = min(x.lo for x in energies)
    return [
        point(p) * interval_decay(x - point(anchor))
        for x, p in zip(energies, prefactors, strict=True)
    ]


def target_report(values, before, after, threshold):
    support = sorted(set(values))
    rows = []
    for x in support:
        use = [v <= x for v in values]
        rows.append((x, mass(before, use), mass(after, use)))
    cdf_change = max((b - a).error_bound(0) for _, a, b in rows)

    def quantile(column, level):
        return (
            next(row[0] for row in rows if row[column].hi >= level),
            next(row[0] for row in rows if row[column].lo >= level),
        )

    above = [v > threshold for v in values]
    raw_above, event_above = mass(before, above), mass(after, above)
    return {
        "cdf": [
            {"threshold_W": x, "raw": [a.lo, a.hi], "event": [b.lo, b.hi]}
            for x, a, b in rows
        ],
        "max_abs_cdf_change": cdf_change,
        "threshold_W": threshold,
        "above_threshold": {
            "raw": [raw_above.lo, raw_above.hi],
            "event": [event_above.lo, event_above.hi],
        },
        "q05_W": {
            key: quantile(i, F(1, 20)) for i, key in enumerate(("raw", "event"), 1)
        },
        "q95_W": {
            key: quantile(i, F(19, 20)) for i, key in enumerate(("raw", "event"), 1)
        },
    }


def certify(case):
    experiments = case["experiments"]
    if len(experiments) != 2:
        raise ValueError("the archived design has two independent experiments")
    h0 = experiments[0]["hypotheses"]
    n = len(h0)
    if n != 9:
        raise ValueError("the archived prior has nine equally weighted hypotheses")
    prefactors = [F(1, n)] * n
    energies = {s: [point(0) for _ in h0] for s in ("raw", "event")}
    targets = {}
    support = [(h["G_W_K"], h["eta"]) for h in h0]
    if len(set(support)) != n:
        raise ValueError("duplicate prior point")
    for i, (experiment, summary) in enumerate(
        zip(experiments, case["target_posteriors"], strict=True)
    ):
        hypotheses = experiment["hypotheses"]
        if [(h["G_W_K"], h["eta"]) for h in hypotheses] != support:
            raise ValueError("unstable hypothesis ordering or shared noise scale")
        obs = list(map(F, experiment["retained_observations_K"]))
        active = [
            (row, col)
            for row, columns in enumerate(experiment["mask"])
            for col, use in enumerate(columns)
            if use
        ]
        if active != [(1, 0), (2, 0), (3, 0)] or len(obs) != 3:
            raise ValueError("unexpected retained observation slots")
        raw_slots = experiment["raw_times_by_slot_s"]
        if [raw_slots[row][col] for row, col in active] != experiment["raw_times_s"]:
            raise ValueError("incorrect raw timestamps for the retained slots")
        tau = F(experiment["tau_s"])
        white, corr = map(
            F, (experiment["base_white_sd_K"], experiment["base_corr_sd_K"])
        )
        for h, row in enumerate(hypotheses):
            eta = F(row["eta"])
            prediction = list(map(F, row["prediction_K"]))
            if eta <= 0:
                raise ValueError("nonpositive eta")
            prefactors[h] /= eta ** len(obs)
            for s, total in energies.items():
                t = list(map(F, experiment[f"{s}_times_s"]))
                total[h] += half_quadratic(t, obs, prediction, eta, white, corr, tau)
        for target in h0[0]["targets_W"]:
            targets[f"{i + 1}:{target}"] = (
                [F(h["targets_W"][target]) for h in hypotheses],
                F(summary[target]["threshold_W"]),
            )

    # Determinant *differences* are constant across the finite hypothesis set.
    # Work with the oscillation of relative log weight after removing them.
    contrast = [a - b for a, b in zip(energies["raw"], energies["event"], strict=True)]
    oscillation = max(x.hi for x in contrast) - min(x.lo for x in contrast)
    lower_exp = exp_negative(oscillation / 2).lo
    tv_upper = (1 - lower_exp) / (1 + lower_exp)
    raw = weight_intervals(energies["raw"], prefactors)
    event = weight_intervals(energies["event"], prefactors)
    variation = point(0)
    for j in range(n):
        atom = [i == j for i in range(n)]
        raw_prob, event_prob = mass(raw, atom), mass(event, atom)
        for key, exact in (("public", raw_prob), ("event", event_prob)):
            displayed = F(case["weights"][key][j])
            if exact.error_bound(displayed) > F(1, 10**10):
                raise ValueError(
                    "public comparison weights disagree with the exact OU calculation"
                )
        difference = raw_prob - event_prob
        variation += Interval(
            F(0)
            if difference.lo <= 0 <= difference.hi
            else min(abs(difference.lo), abs(difference.hi)),
            difference.error_bound(F(0)),
        )
    return {
        "oscillation_centered_log_weight": oscillation,
        "uniform_event_probability_error_upper": tv_upper,
        "total_variation": [variation.lo / 2, variation.hi / 2],
        "targets": {
            key: target_report(values, raw, event, threshold)
            for key, (values, threshold) in targets.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_archive", type=Path)
    args = parser.parse_args()
    content = args.fixture_archive.read_bytes()
    fixture = json.loads(content)
    metadata = fixture["metadata"]
    if (
        metadata["test_only"] is not True
        or metadata["experiments_conditionally_independent"] is not True
        or metadata["prior"]
        != "independent discrete uniform G and eta, shared across both experiments"
        or metadata["script_sha256"]
        != hashlib.sha256(
            (HERE / "reproduce_posterior_fixture.py").read_bytes()
        ).hexdigest()
    ):
        raise ValueError("unexpected fixture provenance")
    for name, digest in metadata["source_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"source differs from the archived run: {name}")
    report = {name: certify(fixture[name]) for name in ("stress", "control")}
    report["fixture_sha256"] = hashlib.sha256(content).hexdigest()
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
