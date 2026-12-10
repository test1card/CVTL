"""Certify a piecewise affine three-knot schedule comparison, integrating out precision."""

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


def rate_coefficients(case):
    rates = {law: [] for law in LAWS}
    targets = {}
    for j in range(2):
        for law in LAWS:
            values = [point(2) for _ in range(3)]
            for i, exp in enumerate(case["experiments"]):
                rows = [h for h in exp["hypotheses"] if h["eta"] == 1]
                if tuple(F(str(h["G_W_K"])) for h in rows) != KNOTS:
                    raise ValueError("unexpected frozen conductance knots")
                for target in rows[0]["targets_W"]:
                    ys = tuple(F(h["targets_W"][target]) for h in rows)
                    if not ys[0] < ys[1] < ys[2]:
                        raise ValueError("expected strictly increasing target map")
                    targets[f"{i + 1}:{target}"] = (
                        ys,
                        F(case["target_posteriors"][i][target]["threshold_W"]),
                    )
                for k, t in enumerate((F(0), F(1, 2), F(1))):
                    preds = [
                        affine(F(a), F(b), t)
                        for a, b in zip(
                            rows[j]["prediction_K"],
                            rows[j + 1]["prediction_K"],
                            strict=True,
                        )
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
    return rates, targets


def evaluate(coeff, t):
    a, b, c = coeff
    return a + t * (b + t * c)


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


def certify(case, cells):
    if cells < 1:
        raise ValueError("positive cell count required")
    rates, targets = rate_coefficients(case)
    edges = [KNOTS[0]]
    densities = {law: [] for law in LAWS}
    sums = {law: [point(0)] for law in LAWS}
    rate_range = {law: [] for law in LAWS}
    relative = F(0)
    for j in range(2):
        coeff_diff = tuple(
            a - b for a, b in zip(rates["raw"][j], rates["event"][j], strict=True)
        )
        width = (KNOTS[j + 1] - KNOTS[j]) / cells
        for k in range(cells):
            edges.append(edges[-1] + width)
            t = Interval(F(k, cells), F(k + 1, cells))
            # Both exact rates exceed or equal the prior rate 2 by positive definiteness.
            relative = max(relative, evaluate(coeff_diff, t).error_bound(0) / 2)
            for law in LAWS:
                rate = evaluate(rates[law][j], t)
                rate_range[law].append(Interval(max(F(2), rate.lo), rate.hi))
                density = outward(Interval(1 / rate.hi**5, 1 / max(F(2), rate.lo) ** 5))
                densities[law].append(density)
                sums[law].append(sums[law][-1] + density * point(width))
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
        i = min(len(edges) - 2, bisect_right(edges, x) - 1)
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
        return edges[max(0, a - 1)], edges[b]

    quantiles = {law: [quantile(law, p) for p in (F(1, 20), F(19, 20))] for law in LAWS}
    outputs = {}
    for key, (ys, threshold) in targets.items():
        slope = max(
            (b - a) / (right - left)
            for (a, b), (left, right) in zip(pairwise(ys), pairwise(KNOTS), strict=True)
        )
        g = interpolate(ys, KNOTS, threshold)
        above = {law: point(1) - cdf(law, g) for law in LAWS}
        diff = above["event"] - above["raw"]
        outputs[key] = {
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
                    law: [interpolate(KNOTS, ys, x) for x in quantiles[law][i]]
                    for law in LAWS
                }
                for i, name in enumerate(("q05_W", "q95_W"))
            },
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
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_archive", type=Path)
    parser.add_argument("--cells-per-segment", type=int, default=2048)
    args = parser.parse_args()
    content = args.fixture_archive.read_bytes()
    if hashlib.sha256(content).hexdigest() != FIXTURE_SHA256:
        raise ValueError("expected the frozen FORM-07 fixture archive")
    fixture = json.loads(content)
    result = {
        name: certify(fixture[name], args.cells_per_segment)
        for name in ("stress", "control")
    }
    result.update(
        fixture_sha256=FIXTURE_SHA256, cells_per_segment=args.cells_per_segment
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
