"""Replay a rate-dependent C1 window policy from the primary T2 stream."""

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from formal.holdout.assess_family import interval, rational, read

COEFFICIENTS = (
    "endpoint_error_J",
    "timing_coefficient_J_s_per_K",
    "power_floor_W",
    "capacity_error_J_per_K",
    "drift_W_per_s",
    "curve_slope_W_per_K",
)


@dataclass(frozen=True)
class Budget:
    endpoint_error: Fraction
    timing_coefficient: Fraction
    power_floor: Fraction
    capacity_error: Fraction
    drift: Fraction
    curve_slope: Fraction

    def at(self, length, rate):
        return (
            (self.endpoint_error + self.timing_coefficient * rate) / length
            + self.power_floor
            + self.capacity_error * rate
            + (self.drift + self.curve_slope * rate / 2) * length
        )


@dataclass(frozen=True)
class Band:
    temperatures: tuple[Fraction, Fraction]
    span: Fraction
    budget: Budget


@dataclass(frozen=True)
class Policy:
    minimum: Fraction
    maximum: Fraction
    quantum: Fraction
    lookback: Fraction
    rate_margin: Fraction
    bands: tuple[Band, ...]


def parse_policy(raw, domain):
    fields = {
        "minimum_s",
        "maximum_s",
        "quantum_s",
        "lookback_s",
        "rate_margin_K_per_s",
        "bands",
    }
    if not isinstance(raw, dict) or raw.keys() != fields:
        raise ValueError("invalid adaptive cooldown policy fields")
    minimum, maximum, quantum, lookback, margin = (
        rational(raw[key])
        for key in (
            "minimum_s",
            "maximum_s",
            "quantum_s",
            "lookback_s",
            "rate_margin_K_per_s",
        )
    )
    if not (
        0 < minimum < maximum
        and 0 < quantum <= maximum - minimum
        and lookback > 0
        and margin >= 0
    ):
        raise ValueError("invalid adaptive cooldown duration, lookback or rate margin")
    if not isinstance(raw["bands"], list) or not raw["bands"]:
        raise ValueError("adaptive cooldown needs temperature bands")
    bands = []
    for spec in raw["bands"]:
        if not isinstance(spec, dict) or spec.keys() != {
            "temperature_band_K",
            "maximum_span_K",
            *COEFFICIENTS,
        }:
            raise ValueError("invalid adaptive cooldown band fields")
        temperatures = interval(spec["temperature_band_K"], strict=True)
        span = rational(spec["maximum_span_K"])
        terms = tuple(rational(spec[key]) for key in COEFFICIENTS)
        if temperatures[0] < 0 or span <= 0 or min(terms) < 0:
            raise ValueError("invalid adaptive cooldown band span or coefficients")
        if bands and bands[-1].temperatures[1] != temperatures[0]:
            raise ValueError("adaptive cooldown bands must be contiguous and ordered")
        bands.append(Band(temperatures, span, Budget(*terms)))
    if bands[0].temperatures[0] > domain[0] or bands[-1].temperatures[1] < domain[1]:
        raise ValueError("adaptive cooldown bands must cover the declared domain")
    return Policy(minimum, maximum, quantum, lookback, margin, tuple(bands))


def _first_true(lo, hi, predicate):
    """Find the first true index in a false-to-true range with a true sentinel."""
    while lo < hi:
        middle = (lo + hi) // 2
        if predicate(middle):
            hi = middle
        else:
            lo = middle + 1
    return lo


def choose_duration(policy, budget, rate, span, target):
    """Choose the shortest feasible duration, or the best diagnostic duration."""
    upper = min(policy.maximum, span / rate) if rate else policy.maximum
    if upper < policy.minimum:
        return policy.minimum, "span_unreachable"

    def duration(index):
        return policy.minimum + index * policy.quantum

    def error(index):
        return budget.at(duration(index), rate)

    last = (upper - policy.minimum) // policy.quantum
    # A/L + B + D*L has nondecreasing forward differences for A >= 0.
    best = _first_true(0, last, lambda i: error(i) <= error(i + 1))
    if error(best) > target:
        return duration(best), "budget_unreachable"
    first = _first_true(0, best, lambda i: error(i) <= target)
    return duration(first), "within_model_budget"


def replay_windows(policy, defaults, journal, channel, first, last):
    """Partition the record using the journal's normalized availability times.

    Some adapters record a lower bound for delivery. This is offline replay,
    and provides no claim about when a live process could have seen a sample.
    """
    events = sorted(
        (
            (rational(row["available_at_s"]), rational(row["t_s"]), row)
            for row in journal["records"]
            if row["channel"] == channel
        ),
        key=lambda event: event[:2],
    )
    recent = []
    next_event = 0
    start = first
    default_span = rational(defaults["maximum_span_K"])
    target = rational(defaults["maximum_capacity_half_width_W"])
    while start < last:
        while next_event < len(events) and events[next_event][0] <= start:
            recent = sorted([*recent, events[next_event]], key=lambda event: event[1])[
                -2:
            ]
            next_event += 1
        band = rate = None
        span = default_span
        length, status = policy.minimum, "rate_unavailable"
        if (
            len(recent) == 2
            and recent[1][1] <= start
            and start - recent[0][1] <= policy.lookback
            and all(row["quality"] == "good" for _, _, row in recent)
        ):
            (_, t0, row0), (_, t1, row1) = recent
            if t0 >= t1:
                raise ValueError("adaptive cooldown needs distinct T2 sample times")
            y0, y1 = rational(row0["value"]), rational(row1["value"])
            rate = abs(y1 - y0) / (t1 - t0) + policy.rate_margin
            band = next(
                (
                    band
                    for band in policy.bands
                    if band.temperatures[0] <= y1 < band.temperatures[1]
                ),
                None,
            )
            if y1 == policy.bands[-1].temperatures[1]:
                band = policy.bands[-1]
            if band is None:
                status = "temperature_outside_policy"
            else:
                span = min(span, band.span)
                length, status = choose_duration(
                    policy, band.budget, rate, span, target
                )
        stop = min(start + length, last)
        if stop - start < policy.minimum:
            status = "short_terminal_window"
        width = None if band is None else band.budget.at(stop - start, rate)
        if (
            status != "short_terminal_window"
            and stop - start < length
            and band is not None
        ):
            if rate * (stop - start) > span:
                status = "span_unreachable"
            elif width > target:
                status = "budget_unreachable"
            else:
                status = "within_model_budget"
        yield (
            (start, stop),
            span,
            {
                "planning_status": status,
                "planning_rate_K_per_s": rate,
                "planning_half_width_W": width,
            },
        )
        start = stop


def adaptive_plan(protocol, journal):
    """Build the exact window specs later reproduced by the physical checker."""
    channel = protocol["temperature_coordinate"]
    times = [
        rational(row["t_s"]) for row in journal["records"] if row["channel"] == channel
    ]
    if len(times) < 2 or min(times) == max(times):
        raise ValueError("adaptive cooldown needs at least two primary T2 records")
    domain = interval(protocol["plan_settings"]["temperature_domain_K"], strict=True)
    policy = parse_policy(protocol["adaptive_window_policy"], domain)
    first, last = min(times), max(times)
    defaults = protocol["window_defaults"]
    windows, forecast = [], []
    for i, (window, span, decision) in enumerate(
        replay_windows(policy, defaults, journal, channel, first, last)
    ):
        windows.append(
            {
                **defaults,
                "id": f"window-{i}",
                "window_s": list(map(str, window)),
                "maximum_span_K": str(span),
            }
        )
        forecast.append(decision)
    return {"window_s": [str(first), str(last)], "windows": windows}, forecast


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args(argv)
    protocol, _ = read(args.protocol)
    journal, _ = read(args.journal)
    plan, forecast = adaptive_plan(protocol, journal)
    print(json.dumps({**plan, "window_forecast": forecast}, default=str, indent=2))


if __name__ == "__main__":
    main()
