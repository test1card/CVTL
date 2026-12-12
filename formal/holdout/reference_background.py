"""Enclose elapsed-time reference background from calibrated temperature anchors."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

from formal.holdout.assess_family import interval, name, rational, read
from formal.holdout.thermometer_support import (
    InconsistentBands,
    TemperatureEnvelope,
    frozen_temperature,
)


def background_anchors(calibration, domain, slope):
    for row in calibration["anchors"]:
        nominal = rational(row["temperature_K"])
        error = rational(row["temperature_error_K"])
        if error < 0:
            raise ValueError("anchor temperature error must be nonnegative")
        if nominal - error < domain[0] or domain[1] < nominal + error:
            raise ValueError(
                "anchor temperature uncertainty leaves the calibration domain"
            )
        lo, hi = interval(row["reference_background_W"])
        yield nominal, lo - slope * error, hi + slope * error


def cell_energy(temperature, background, a, b):
    """Intersect the uniform and midpoint enclosures of one signed integral."""
    h = b - a
    uniform = background.window_extrema(*temperature.window_extrema(a, b))
    midpoint = (a + b) / 2
    mid = background.window_extrema(*temperature.window_extrema(midpoint, midpoint))
    allowance = background.rate * temperature.rate * h**2 / 4
    band = (
        max(h * uniform[0], h * mid[0] - allowance),
        min(h * uniform[1], h * mid[1] + allowance),
    )
    if band[1] < band[0]:
        raise ValueError("inconsistent integration cell bounds")
    return {
        "window_s": (a, b),
        "uniform_background_W": uniform,
        "midpoint_background_W": mid,
        "midpoint_allowance_J": allowance,
        "correction_J": band,
    }


def audit(path, expected=None, temperature_reports=None):
    data, digest = read(path, expected)
    origin = data["origin"]
    if origin not in {"test_only", "physical"}:
        raise ValueError("unknown calibration origin")
    edges = [rational(t) for t in data["cell_edges_s"]]
    if len(edges) < 2 or any(a >= b for a, b in pairwise(edges)):
        raise ValueError("time cells need strictly increasing edges")
    window = (edges[0], edges[-1])
    thermometer = frozen_temperature(
        path.parent,
        data["thermometer"],
        {} if temperature_reports is None else temperature_reports,
    )
    coordinate = name(data["temperature_coordinate"])
    calibration = data["calibration"]
    if (
        coordinate != thermometer["temperature_coordinate"]
        or coordinate != calibration["temperature_coordinate"]
    ):
        raise ValueError(
            "calibration and thermometer use different temperature coordinates"
        )
    domain = interval(calibration["domain_K"], strict=True)
    slope = rational(calibration["slope_W_per_K"])
    if slope < 0:
        raise ValueError("background temperature slope must be nonnegative")
    receipt = {
        "schema_version": 1,
        "input_sha256": digest,
        "origin": origin,
        "reference_regime": name(data["reference_regime"]),
        "temperature_coordinate": coordinate,
        "temperature_input_sha256": thermometer["input_sha256"],
        "temperature_journal_sha256": thermometer["journal_sha256"],
        "calibration_id": name(calibration["id"]),
        "calibration_domain_K": domain,
        "slope_W_per_K": slope,
        "temperature_rate_K_per_s": thermometer["rate_bound_K_per_s"],
        "window_s": window,
    }
    support = next((w for w in thermometer["windows"] if w["window_s"] == window), None)
    if support is None:
        raise ValueError("time cells do not cover one exact thermometer window")
    if support["status"] != "guaranteed":
        return {
            **receipt,
            "status": "unavailable",
            "reason": "temperature window not certified",
        }
    lo, hi = support["extremal_temperature_K"]
    if lo < domain[0] or domain[1] < hi:
        return {
            **receipt,
            "status": "unavailable",
            "reason": "foreground temperature support leaves the background calibration domain",
        }
    anchors = list(background_anchors(calibration, domain, slope))
    try:
        background = TemperatureEnvelope(anchors, slope)
    except InconsistentBands as error:
        return {
            **receipt,
            "transported_anchors": anchors,
            "status": "unavailable",
            "reason": f"inconsistent transported background anchors: {error}",
        }
    temperature = TemperatureEnvelope(
        ((s["time_s"], *s["point_band_K"]) for s in thermometer["sample_bands"]),
        thermometer["rate_bound_K_per_s"],
    )
    cells = [cell_energy(temperature, background, a, b) for a, b in pairwise(edges)]
    total = tuple(map(sum, zip(*(c["correction_J"] for c in cells), strict=True)))
    duration = window[1] - window[0]
    return {
        **receipt,
        "status": "available",
        "transported_anchors": anchors,
        "cells": cells,
        "correction_J": total,
        "mean_correction_W": tuple(bound / duration for bound in total),
        "midpoint_allowance_upper_W": sum(c["midpoint_allowance_J"] for c in cells)
        / duration,
    }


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
