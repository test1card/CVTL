"""Certify a piecewise affine OU schedule comparison, integrating out precision."""

import argparse
import hashlib
import json
import sys
from bisect import bisect_right
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from formal.inference.certify_schedule_posterior import (
    Interval,
    exp_negative,
    half_quadratic,
    outward,
    point,
    quotient,
)

FIXTURE_SHA256 = "82247deb68765305d2ace5e5cfe9e018f08d41f9fb713c7d47d27cc6dc51da39"
FORWARD_DATA_SHA256 = "219ce1d5c211b3027088c514448bf8f8b357ab06bd64cc855381d61898ecbc98"
KNOTS = tuple(map(F, ("0.45", "0.7", "1.05")))
LAWS = ("raw", "event")
GUARD_TAIL_LIMIT = F(21, 10**21)


def guard_tail_bound(max_rate):
    """Uniform bound on posterior precision mass excluded by |log η| < 5."""
    epsilon = F(1, 20000)
    if not exp_negative(F(10)).hi < epsilon or max_rate < 2:
        raise ValueError("could not validate the scale guard or the rate range")
    # λcut,lo = exp(-10) < ε and λcut,hi = exp(10) > 20000 > 100.
    # Gamma(5,r), r >= 2: lower tail <= (r ε)^5 / 120 and upper <= 32 exp(-100).
    return (max_rate * epsilon) ** 5 / 120 + 32 * exp_negative(F(100)).hi


def affine(a, b, t):
    return a + (b - a) * t


def archive_grid(case, forward):
    if forward is None:
        experiments = [
            [h for h in exp["hypotheses"] if h["eta"] == 1]
            for exp in case["experiments"]
        ]
        for rows in experiments:
            if tuple(F(str(h["G_W_K"])) for h in rows) != KNOTS:
                raise ValueError("unexpected frozen conductance knots")
        predictions = [
            tuple(row["prediction_K"] for row in rows) for rows in experiments
        ]
        values = [tuple(row["targets_W"] for row in rows) for rows in experiments]
        return KNOTS, predictions, values

    conductance = forward["common_G_W_K"]
    indices = sorted(range(len(conductance)), key=conductance.__getitem__)
    knots = tuple(F(conductance[j]) for j in indices)
    if (knots[0], knots[-1]) != tuple(F(float(x)) for x in KNOTS[::2]):
        raise ValueError("unexpected forward support")
    # Use the same exact decimal endpoints as the original continuous prior.
    knots = (KNOTS[0], *knots[1:-1], KNOTS[-1])
    if any(a >= b for a, b in pairwise(knots)):
        raise ValueError("expected strictly increasing conductance grid")
    predictions = [
        [matrix[j] for j in indices] for matrix in forward["retained_prediction_K"]
    ]
    values = [
        [dict(zip(forward["target_order"], matrix[j], strict=True)) for j in indices]
        for matrix in forward["target_W"]
    ]
    return knots, predictions, values


def rate_coefficients(case, knots, predictions):
    rates = {law: [] for law in LAWS}
    for law in LAWS:
        for j in range(len(knots) - 1):
            values = [point(2) for _ in range(3)]
            for exp, pred in zip(case["experiments"], predictions, strict=True):
                for k, t in enumerate((F(0), F(1, 2), F(1))):
                    preds = [
                        affine(F(a), F(b), t)
                        for a, b in zip(pred[j], pred[j + 1], strict=True)
                    ]
                    values[k] += half_quadratic(
                        list(map(F, exp[f"{law}_times_s"])),
                        list(map(F, exp["retained_observations_K"])),
                        preds,
                        F(1),
                        F(exp["base_white_sd_K"]),
                        F(exp["base_corr_sd_K"]),
                        F(exp["tau_s"]),
                    )
            a, mid, end = values
            c = point(2) * (end + a - point(2) * mid)
            rates[law].append((a, end - a - c, c))
    return rates


def evaluate(coeff, t):
    a, b, c = coeff
    return a + t * (b + t * c)


def density_enclosures(coeff, cell, midpoint_rule):
    """Enclose the pointwise density and its average on a conductance subcell."""
    rate = evaluate(coeff, cell)
    rate = Interval(max(F(2), rate.lo), rate.hi)
    density = Interval(1 / rate.hi**5, 1 / rate.lo**5)
    if not midpoint_rule:
        enclosed = outward(density)
        return rate, enclosed, enclosed

    midpoint_rate = evaluate(coeff, point((cell.lo + cell.hi) / 2))
    midpoint_rate = Interval(max(F(2), midpoint_rate.lo), midpoint_rate.hi)
    _, linear, quadratic = coeff
    slope = (linear + point(2) * cell * quadratic).error_bound(0)
    # The second derivative of w=R^-5 is 30(R')²/R^7 - 5R''/R^6.
    curvature = 30 * slope**2 / rate.lo**7 + 10 * quadratic.error_bound(0) / rate.lo**6
    error = curvature * (cell.hi - cell.lo) ** 2 / 24
    average = Interval(
        max(density.lo, 1 / midpoint_rate.hi**5 - error),
        min(density.hi, 1 / midpoint_rate.lo**5 + error),
    )
    return rate, outward(density), outward(average)


def normalize(m, total):
    return quotient(m, total)


def interpolate(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    j = bisect_right(xs, x) - 1
    return affine(ys[j], ys[j + 1], (x - xs[j]) / (xs[j + 1] - xs[j]))


def pair(box):
    return [box.lo, box.hi]


def certify(case, cells, forward=None, *, screen_envelopes=()):
    if cells < 1:
        raise ValueError("positive cell count required")
    if screen_envelopes and forward is None:
        raise ValueError("screen transfer requires the certified continuous archive")
    knots, predictions, values = archive_grid(case, forward)
    rates = rate_coefficients(case, knots, predictions)
    edges = [knots[0]]
    densities = {law: [] for law in LAWS}
    sums = {law: [point(0)] for law in LAWS}
    rate_range = {law: [] for law in LAWS}
    relative = F(0)
    for j in range(len(knots) - 1):
        coeff_diff = tuple(
            a - b for a, b in zip(rates["raw"][j], rates["event"][j], strict=True)
        )
        width = (knots[j + 1] - knots[j]) / cells
        for k in range(cells):
            edges.append(edges[-1] + width)
            t = Interval(F(k, cells), F(k + 1, cells))
            # Both exact rates exceed or equal the prior rate 2 by positive definiteness.
            relative = max(relative, evaluate(coeff_diff, t).error_bound(0) / 2)
            for law in LAWS:
                rate, density, average = density_enclosures(
                    rates[law][j], t, forward is not None
                )
                rate_range[law].append(rate)
                densities[law].append(density)
                sums[law].append(sums[law][-1] + average * point(width))
    totals = {law: sums[law][-1] for law in LAWS}
    # OUContinuousBounds.marginalEvent applies the symmetric pre-normalization
    # ratio [1/ratio, ratio] directly, including the effect of normalization.
    ratio = (1 + relative) ** 5
    ratio_tv = (ratio - 1) / (ratio + 1)
    tv = point(0)
    for i, width in enumerate(b - a for a, b in pairwise(edges)):
        d = normalize(densities["raw"][i], totals["raw"]) - normalize(
            densities["event"][i], totals["event"]
        )
        tv += point(width / 2) * Interval(max(F(0), d.lo, -d.hi), d.error_bound(0))
    tv = Interval(tv.lo, min(tv.hi, ratio_tv))
    if tv.lo > tv.hi:
        raise ArithmeticError("inconsistent TV enclosures")
    conditional_rates = {
        law: [min(x.lo for x in boxes), max(x.hi for x in boxes)]
        for law, boxes in rate_range.items()
    }
    guard = {
        law: guard_tail_bound(bounds[1]) for law, bounds in conditional_rates.items()
    }
    if max(guard.values()) > GUARD_TAIL_LIMIT:
        raise ValueError("discarded precision mass exceeds the uniform guard budget")
    density_floor = {
        law: 1 / bounds[1] ** 5 / totals[law].hi
        for law, bounds in conditional_rates.items()
    }

    def cdf(law, x):
        if x <= edges[0]:
            return point(0)
        if x >= edges[-1]:
            return point(1)
        i = bisect_right(edges, x) - 1
        return normalize(
            sums[law][i] + densities[law][i] * point(x - edges[i]), totals[law]
        )

    def quantile(law, p):
        # At grid edges prefix and total enclose the exact unnormalized integrals.
        prefix = sums[law]
        a = next(i for i, s in enumerate(prefix) if s.hi >= p * totals[law].lo)
        b = next(
            (i for i, s in enumerate(prefix) if s.lo >= p * totals[law].hi),
            len(edges) - 1,
        )
        lo, hi = edges[max(0, a - 1)], edges[b]
        if forward is None:
            return lo, hi

        above = hi
        for _ in range(16):
            mid = (lo + above) / 2
            if cdf(law, mid).hi < p:
                lo = mid
            else:
                above = mid
        below = lo
        for _ in range(16):
            mid = (below + hi) / 2
            if cdf(law, mid).lo >= p:
                hi = mid
            else:
                below = mid
        return lo, hi

    quantiles = {law: [quantile(law, p) for p in (F(1, 20), F(19, 20))] for law in LAWS}
    transfer = None
    if forward is not None:
        # A prospective uniform error budget for a nonlinear forward model on this support.
        temperature_error = F(2, 10**6)
        target_error = F(1, 10**6)
        white = min(
            F(experiment["base_white_sd_K"]) for experiment in case["experiments"]
        )
        rate = max(bounds[1] for bounds in conditional_rates.values())
        if rate > 6:
            raise ValueError("whitened residual norm bound requires Gamma rate <= 6")
        # ||W δT|| <= (5/2) δT/white since there are six observations.
        # ||W r|| <= sqrt(2*(6-2)) <= 3 at each conductance on this support.
        whitened_error = F(5, 2) * temperature_error / white
        half_quadratic_error = whitened_error * (3 + whitened_error / 2)
        ratio = (1 + half_quadratic_error / 2) ** 5
        delta = (ratio - 1) / (ratio + 1)
        transfer = {
            "assumed_uniform_temperature_error_K": temperature_error,
            "assumed_uniform_target_error_W": target_error,
            "marginal_event_probability_error_upper": delta,
        }
        transfer_quantiles = {
            law: (
                quantile(law, F(19, 20) - delta)[0],
                quantile(law, F(19, 20) + delta)[1],
            )
            for law in LAWS
        }

    outputs = {}
    screen_reports = [envelope.report() for envelope in screen_envelopes]
    for i, rows in enumerate(values):
        for target in rows[0]:
            ys = tuple(F(row[target]) for row in rows)
            if any(a >= b for a, b in pairwise(ys)):
                raise ValueError("expected strictly increasing target map")
            threshold = F(case["target_posteriors"][i][target]["threshold_W"])
            slope = max(
                (b - a) / (right - left)
                for (a, b), (left, right) in zip(
                    pairwise(ys), pairwise(knots), strict=True
                )
            )
            g = interpolate(ys, knots, threshold)
            above = {law: point(1) - cdf(law, g) for law in LAWS}
            diff = above["event"] - above["raw"]
            row = {
                "threshold_W": threshold,
                "uniform_quantile_shift_upper_W": slope * tv.hi / density_floor["raw"],
                "quantile_shift_from_eta_guard_upper_W": {
                    law: slope * guard[law] / density_floor[law] for law in LAWS
                },
                "above_threshold": {law: pair(x) for law, x in above.items()},
                "above_threshold_event_minus_raw": [
                    max(-tv.hi, diff.lo),
                    min(tv.hi, diff.hi),
                ],
                **{
                    name: {
                        law: [interpolate(knots, ys, x) for x in quantiles[law][k]]
                        for law in LAWS
                    }
                    for k, name in enumerate(("q05_W", "q95_W"))
                },
            }
            if transfer is not None:
                raw, event = row["q95_W"]["raw"], row["q95_W"]["event"]
                row["q95_raw_minus_event_W"] = [raw[0] - event[1], raw[1] - event[0]]
                row["conditional_q95_W"] = {
                    law: [
                        interpolate(knots, ys, a) - target_error,
                        interpolate(knots, ys, b) + target_error,
                    ]
                    for law, (a, b) in transfer_quantiles.items()
                }
                raw, event = (
                    row["conditional_q95_W"]["raw"],
                    row["conditional_q95_W"]["event"],
                )
                row["conditional_q95_raw_minus_event_W"] = [
                    raw[0] - event[1],
                    raw[1] - event[0],
                ]
            key = f"{i + 1}:{target}"
            outputs[key] = row
            for envelope, report in zip(screen_envelopes, screen_reports, strict=True):
                by_schedule = {
                    law: envelope.quantile(
                        lambda watts, law=law, ys=ys: cdf(
                            law, interpolate(ys, knots, watts)
                        ),
                        (ys[0], ys[-1]),
                        i,
                        target,
                        F(19, 20),
                    )
                    for law in LAWS
                }
                raw, event = by_schedule["raw"], by_schedule["event"]
                report["targets"][key] = {
                    "q95_W": by_schedule,
                    "q95_raw_minus_event_W": [raw[0] - event[1], raw[1] - event[0]],
                }
    return {
        "conditional_gamma_rate_range": conditional_rates,
        "normalized_conductance_density_floor": density_floor,
        "guard_tail_upper_by_schedule": guard,
        "guard_tail_uniform_upper": GUARD_TAIL_LIMIT,
        "integral_unnormalized_dG": {law: pair(x) for law, x in totals.items()},
        "marginal_G_total_variation": pair(tv),
        "uniform_target_cdf_difference_upper": tv.hi,
        "targets": outputs,
        **({"conditional_transfer": transfer} if transfer is not None else {}),
        **({"screen_offset_transfer": screen_reports} if screen_reports else {}),
    }


def read_fixture(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != FIXTURE_SHA256:
        raise ValueError("expected the frozen FORM-07 fixture archive")
    return json.loads(content)


def read_forward_archive(path):
    data = path.read_bytes()
    archive = json.loads(data)
    forward = {
        key: archive[key]
        for key in ("common_G_W_K", "retained_prediction_K", "target_W", "target_order")
    }
    payload = json.dumps(
        forward, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if hashlib.sha256(payload.encode()).hexdigest() != FORWARD_DATA_SHA256:
        raise ValueError("expected the frozen thermal forward arrays")
    return forward, hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_archive", type=Path)
    parser.add_argument("--cells-per-segment", type=int)
    parser.add_argument("--forward-archive", type=Path)
    args = parser.parse_args()
    fixture = read_fixture(args.fixture_archive)
    forward = None
    if args.forward_archive is not None:
        forward, forward_digest = read_forward_archive(args.forward_archive)
    cells = (
        args.cells_per_segment
        if args.cells_per_segment is not None
        else (32 if forward is not None else 2048)
    )
    result = {
        name: certify(fixture[name], cells, forward) for name in ("stress", "control")
    }
    result.update(fixture_sha256=FIXTURE_SHA256, cells_per_segment=cells)
    if forward is not None:
        result.update(
            forward_data_sha256=FORWARD_DATA_SHA256,
            forward_archive_sha256=forward_digest,
            conductance_knots=len(forward["common_G_W_K"]),
        )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
