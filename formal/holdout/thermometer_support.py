"""Certify a continuous window from calibrated thermometer bands and a rate bound."""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

from formal.holdout.assess_family import (
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
)

Band = tuple[Fraction, Fraction]
Anchor = tuple[Fraction, Fraction, Fraction]


class InconsistentBands(ValueError):
    """The declared bands are incompatible with any path of the declared rate."""


class RateEnvelope:
    def __init__(self, samples: Iterable[Anchor], rate: Fraction):
        rate = Fraction(rate)
        if rate < 0:
            raise ValueError("rate bound must be nonnegative")
        self.rate = rate
        by_time: dict[Fraction, Band] = {}
        for sample in samples:
            t, lo, hi = map(Fraction, sample)
            if t in by_time:
                previous_lo, previous_hi = by_time[t]
                lo, hi = max(lo, previous_lo), min(hi, previous_hi)
            if lo > hi:
                raise InconsistentBands(f"disjoint bands at time {t}")
            by_time[t] = (lo, hi)
        if not by_time:
            raise ValueError("at least one sample is required")
        self.times = sorted(by_time)
        self.bands = by_time
        self.prefix = self.branch_constants(self.times, by_time, rate)
        self.suffix = self.branch_constants(reversed(self.times), by_time, -rate)[::-1]
        for i, t in enumerate(self.times):
            lower = max(self.prefix[i][0] - rate * t, self.suffix[i][0] + rate * t)
            if lower > by_time[t][1]:
                raise InconsistentBands(
                    f"rate bound incompatible with the band at time {t}"
                )

    @staticmethod
    def branch_constants(times, by_time, sign_rate):
        """Extremize intercepts for all anchors already passed in a scan."""
        bounds = []
        for t in times:
            lo, hi = by_time[t]
            lo, hi = lo + sign_rate * t, hi - sign_rate * t
            if bounds:
                previous_lo, previous_hi = bounds[-1]
                lo, hi = max(lo, previous_lo), min(hi, previous_hi)
            bounds.append((lo, hi))
        return bounds

    def _window_segments(self, left, right):
        """Yield the lower and upper envelope vertices between consecutive cuts."""
        left, right = Fraction(left), Fraction(right)
        if left > right:
            raise ValueError("reversed window endpoints")
        r = self.rate
        first = bisect_right(self.times, left)
        stop = bisect_left(self.times, right, lo=first)
        cuts = [left, *self.times[first:stop], right]
        for i, (a, b) in enumerate(pairwise(cuts), start=first):
            lower, upper = [], []
            if i:
                a_lo, a_hi = self.prefix[i - 1]
                lower.append((a_lo, -r))
                upper.append((a_hi, r))
            if i < len(self.times):
                b_lo, b_hi = self.suffix[i]
                lower.append((b_lo, r))
                upper.append((b_hi, -r))
            yield self._vertices(a, b, lower, max), self._vertices(a, b, upper, min)

    def window_extrema(self, left: Fraction, right: Fraction) -> Band:
        """Return sharp lower and upper values over all compatible paths."""
        minima, maxima = [], []
        for lower, upper in self._window_segments(left, right):
            minima.append(min(y for _, y in lower))
            maxima.append(max(y for _, y in upper))
        return min(minima), max(maxima)

    def window_mean(self, left: Fraction, right: Fraction) -> Band:
        """Integrate both attainable envelopes exactly over a positive duration."""
        duration = Fraction(right) - Fraction(left)
        if duration <= 0:
            raise ValueError("temperature mean requires a positive window duration")

        def trapezoids(vertices):
            return sum(
                (b - a) * (ya + yb) / 2 for (a, ya), (b, yb) in pairwise(vertices)
            )

        low_area, high_area = Fraction(0), Fraction(0)
        for lower, upper in self._window_segments(left, right):
            low_area += trapezoids(lower)
            high_area += trapezoids(upper)
        return low_area / duration, high_area / duration

    def inward_extrema(self, left: Fraction, right: Fraction) -> Band:
        """Return min(upper), max(lower); reversed bounds mean no guaranteed visits."""
        left, right = Fraction(left), Fraction(right)
        if left > right:
            raise ValueError("reversed window endpoints")
        first = bisect_left(self.times, left)
        stop = bisect_right(self.times, right, lo=first)
        bounds = [self.bands[t] for t in self.times[first:stop]]
        # All exterior anchor distances are affine in the anchor time. The
        # existing prefix and suffix extrema combine them in constant time.
        if first:
            lo, hi = self.prefix[first - 1]
            bounds.append((lo - self.rate * left, hi + self.rate * left))
        if stop < len(self.times):
            lo, hi = self.suffix[stop]
            bounds.append((lo + self.rate * right, hi - self.rate * right))
        return min(hi for _, hi in bounds), max(lo for lo, _ in bounds)

    @staticmethod
    def _vertices(left, right, lines, envelope):
        times = [left]
        if len(lines) == 2:
            (a, slope_a), (b, slope_b) = lines
            if slope_a != slope_b:
                crossing = (b - a) / (slope_a - slope_b)
                if left < crossing < right:
                    times.append(crossing)
        times.append(right)
        return [(t, envelope(a + m * t for a, m in lines)) for t in times]


TemperatureEnvelope = RateEnvelope


def aperture_band(sample, rate: Fraction, domain: Band, *, value_field, error_field):
    """Transport a calibrated aperture mean to a band at the nominal time."""
    time = rational(sample["time_s"])
    measured = rational(sample[value_field])
    error = rational(sample[error_field])
    moment = rational(sample["aperture_first_abs_moment_upper_s"])
    clock = rational(sample["timestamp_error_s"])
    if min(error, moment, clock) < 0:
        raise ValueError(f"{time}: negative measurement bound")
    a, b = interval(sample["aperture_support_offsets_s"])
    nearest = 0 if a <= 0 <= b else min(abs(a), abs(b))
    if moment < nearest:
        raise ValueError(f"{time}: moment bound contradicts aperture support")
    actual_support = (time + a - clock, time + b + clock)
    if (
        domain[0] > min(time, actual_support[0])
        or max(time, actual_support[1]) > domain[1]
    ):
        raise ValueError(
            f"{time}: nominal time or possible aperture outside rate domain"
        )
    time_error = rate * (min(moment, max(abs(a), abs(b))) + clock)
    total = error + time_error
    return {
        "time_s": time,
        "point_band": (measured - total, measured + total),
        "aperture_actual_support_s": actual_support,
        "time_error": time_error,
    }


def calibrated_band(sample, rate: Fraction, domain: Band):
    reading = aperture_band(
        sample, rate, domain, value_field="temperature_K", error_field="reading_error_K"
    )
    return {
        "time_s": reading["time_s"],
        "point_band_K": reading["point_band"],
        "aperture_actual_support_s": reading["aperture_actual_support_s"],
        "time_error_K": reading["time_error"],
    }


def audit(path, expected=None):
    data, digest = read(path, expected)
    domain = interval(data["rate_domain_s"])
    rate = rational(data["rate_bound_K_per_s"])
    if rate < 0:
        raise ValueError("temperature rate must be nonnegative")
    windows = []
    mean_windows = set()
    for window, row in keyed(
        data["windows"], lambda row: interval(row["window_s"])
    ).items():
        band = interval(row["temperature_band_K"])
        maximum_span = rational(row["maximum_span_K"])
        if domain[0] > window[0] or window[1] > domain[1]:
            raise ValueError("requested window outside rate domain")
        if maximum_span < 0:
            raise ValueError("negative maximum span")
        include_mean = row.get("include_mean", False)
        if type(include_mean) is not bool:
            raise ValueError("include_mean must be a boolean")
        if include_mean:
            if window[0] == window[1]:
                raise ValueError("temperature mean requires a positive window duration")
            mean_windows.add(window)
        windows.append(
            {
                "window_s": window,
                "temperature_band_K": band,
                "maximum_span_K": maximum_span,
            }
        )
    if not windows:
        raise ValueError("at least one requested window is required")
    bands = [calibrated_band(sample, rate, domain) for sample in data["samples"]]
    journal = data.get("journal_sha256")
    receipt = {
        "schema_version": 1,
        "input_sha256": digest,
        "journal_sha256": digest_text(journal) if journal is not None else None,
        "temperature_coordinate": name(data["temperature_coordinate"]),
        "rate_domain_s": domain,
        "rate_bound_K_per_s": rate,
        "sample_bands": bands,
    }
    try:
        evidence = TemperatureEnvelope(
            ((row["time_s"], *row["point_band_K"]) for row in bands), rate
        )
    except InconsistentBands as error:
        return {
            **receipt,
            "status": "inconsistent",
            "reason": str(error),
            "windows": [window | {"status": "inconsistent"} for window in windows],
        }
    for request in windows:
        a, b = request["window_s"]
        allowed_lo, allowed_hi = request["temperature_band_K"]
        lo, hi = evidence.window_extrema(a, b)
        a_lo, a_hi = evidence.window_extrema(a, a)
        b_lo, b_hi = evidence.window_extrema(b, b)
        travel = rate * (b - a)
        signed = (max(b_lo - a_hi, -travel), min(b_hi - a_lo, travel))
        endpoint_delta = max(abs(signed[0]), abs(signed[1]))
        span = min(travel, hi - lo, (travel + endpoint_delta) / 2)
        band_ok = allowed_lo <= lo and hi <= allowed_hi
        span_ok = span <= request["maximum_span_K"]
        inner = evidence.inward_extrema(a, b)
        if request["window_s"] in mean_windows:
            request["mean_temperature_K"] = evidence.window_mean(a, b)
        request.update(
            extremal_temperature_K=(lo, hi),
            inward_extrema_K=inner,
            guaranteed_visited_temperature_K=inner if inner[0] <= inner[1] else None,
            endpoint_temperature_K=((a_lo, a_hi), (b_lo, b_hi)),
            signed_temperature_change_K=signed,
            endpoint_difference_upper_K=endpoint_delta,
            span_upper_K=span,
            band_guaranteed=band_ok,
            span_guaranteed=span_ok,
            status="guaranteed" if band_ok and span_ok else "not_guaranteed",
        )
    return {**receipt, "status": "consistent", "windows": windows}


def frozen_temperature(base, descriptor, reports):
    """Load a frozen thermometer input and check the declared scope of its data."""
    path = base / name(descriptor["path"])
    digest = digest_text(descriptor["sha256"])
    if (path, digest) not in reports:
        reports[path, digest] = audit(path, digest)
    evidence = reports[path, digest]
    if evidence["journal_sha256"] != digest_text(
        descriptor["source_journal_sha256"]
    ) or evidence["temperature_coordinate"] != name(
        descriptor["temperature_coordinate"]
    ):
        raise ValueError(
            "thermometer coordinate or source journal differs from the frozen descriptor"
        )
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.input)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
