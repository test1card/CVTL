"""Bound the distinct temperature span validated by the frozen C1 windows."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from formal.holdout.absolute_accuracy import audit_frozen
from formal.holdout.assess_family import (
    Row,
    digest_text,
    rational,
    read,
    read_frozen_family,
)
from formal.holdout.reference_watts import (
    MissingReference,
    band_temperature,
    read_frozen_measurements,
    required,
)


def merge_bands(bands):
    merged = []
    for lo, hi in sorted(bands):
        if merged and lo <= merged[-1][1]:
            previous_lo, previous_hi = merged[-1]
            merged[-1] = (previous_lo, max(previous_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def window_bands(band, span, support):
    """Return the guaranteed visits and an upper enclosure for eligible visits."""
    band_lo, band_hi = band
    inward_lo, inward_hi = support["inward_extrema_K"]
    possible_lo, possible_hi = support["extremal_temperature_K"]
    width = min(span, band_hi - band_lo)
    left = max(band_lo, inward_hi - width)
    right = min(band_hi - width, inward_lo)
    if left > right:
        return None, None
    lo, hi = max(left, possible_lo), min(right + width, possible_hi)
    # For qualified support the guaranteed interval is already inside the band.
    guaranteed = support["guaranteed_visited_temperature_K"]
    if support["status"] != "guaranteed":
        guaranteed = None
    return guaranteed, (lo, hi)


def score_window(window, row, measurement, group, coordinate, base, reports):
    band = group["temperature_band_K"]
    result = {
        "cycle": window["cycle"],
        "window_s": window["window_s"],
        "accuracy_status": window["status"],
        "accuracy_reason": window["reason"],
        "thermometer_sha256": None,
        "thermometer_journal_sha256": None,
        "thermometer_window_status": None,
        "guaranteed_K": None,
        "possible_K": None,
    }
    if window["status"] == "fail":
        return result | {"reason": "excluded_by_accuracy"}
    if measurement is None:
        return result | {"reason": "missing_measurement", "possible_K": band}
    try:
        descriptor = required(measurement, "band_thermometer")
        support = band_temperature(
            base, descriptor, row, coordinate, group["maximum_span_K"], reports
        )
    except MissingReference as error:
        return result | {"reason": str(error), "possible_K": band}
    guaranteed, possible = window_bands(band, group["maximum_span_K"], support)
    result.update(
        thermometer_sha256=descriptor["sha256"],
        thermometer_journal_sha256=descriptor["source_journal_sha256"],
        thermometer_window_status=support["status"],
        possible_K=possible,
    )
    if possible is None:
        return result | {"reason": "temperature_band_or_span_impossible"}
    if window["status"] != "pass" or support["status"] != "guaranteed":
        return result | {"reason": "temperature_or_accuracy_unresolved"}
    return result | {
        "reason": "qualified_window",
        "guaranteed_K": guaranteed,
    }


def summarize(windows, band, threshold):
    lower = merge_bands(
        row["guaranteed_K"] for row in windows if row["guaranteed_K"] is not None
    )
    upper = merge_bands(
        row["possible_K"] for row in windows if row["possible_K"] is not None
    )
    width = band[1] - band[0]
    lengths = tuple(
        sum((hi - lo for lo, hi in union), Fraction(0)) for union in (lower, upper)
    )
    fractions = tuple(length / width for length in lengths)
    decision = (
        "threshold_not_set"
        if threshold is None
        else "pass"
        if fractions[0] >= threshold
        else "fail"
        if fractions[1] < threshold
        else "unresolved"
    )
    return {
        "minimum_temperature_fraction": threshold,
        "guaranteed_intervals_K": lower,
        "possible_intervals_K": upper,
        "length_bounds_K": lengths,
        "fraction_bounds": fractions,
        "decision": decision,
        "windows": windows,
    }


def audit(plan_path, estimates_path, references_path, measurements_path):
    frozen = read_frozen_family(plan_path, estimates_path, references_path)
    accuracy = audit_frozen(frozen, estimates_path)
    return audit_temperature(frozen, accuracy, references_path, measurements_path)


def audit_temperature(frozen, accuracy, references_path, measurements_path):
    origin = accuracy["reference_origin"]
    _, measurements, measurement_digest = read_frozen_measurements(
        measurements_path, frozen.receipt, origin
    )
    references, _ = read(references_path, frozen.receipt["references_sha256"])
    if (
        "measurements_sha256" in references
        and digest_text(references["measurements_sha256"]) != measurement_digest
    ):
        raise ValueError("reference and temperature measurements differ")
    planned = {(cycle, row) for cycle, rows in frozen.families.items() for row in rows}
    if measurements.keys() - planned:
        raise ValueError("measurement row is absent from the frozen plan")
    for (cycle, _), measurement in measurements.items():
        journal = frozen.manifest[cycle]["journal_sha256"]
        if journal is None or journal != digest_text(
            measurement["estimation_journal_sha256"]
        ):
            raise ValueError(
                f"{cycle}: temperature measurements were matched to a different estimator journal"
            )
    thresholds = {
        group["id"]: rational(group["minimum_temperature_fraction"])
        for group in frozen.plan["absolute_accuracy"]
        if "minimum_temperature_fraction" in group
    }
    if any(not 0 <= f <= 1 for f in thresholds.values()):
        raise ValueError("minimum_temperature_fraction must be in [0, 1]")
    reports = {}
    groups = []
    for group in accuracy["groups"]:
        windows = []
        for result in group["rows"]:
            row = Row(
                result["target"],
                result["boundary"],
                result["temperature_band_K"],
                result["window_s"],
            )
            windows.append(
                score_window(
                    result,
                    row,
                    measurements.get((result["cycle"], row)),
                    group,
                    accuracy["temperature_coordinate"],
                    measurements_path.parent,
                    reports,
                )
            )
        groups.append(
            {
                **{
                    key: group[key]
                    for key in (
                        "id",
                        "target",
                        "boundary",
                        "operating_regime",
                        "window_family",
                        "temperature_band_K",
                        "maximum_span_K",
                        "reference_regime",
                    )
                },
                **summarize(
                    windows, group["temperature_band_K"], thresholds.get(group["id"])
                ),
            }
        )
    return {
        **frozen.receipt,
        "reference_origin": origin,
        "measurements_sha256": measurement_digest,
        "conditional_on": accuracy["conditional_on"]
        + ["qualified_thermometer_and_rate_bound"],
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "estimates", "references", "measurements"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.plan, args.estimates, args.references, args.measurements)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
