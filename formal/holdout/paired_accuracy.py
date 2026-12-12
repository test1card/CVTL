"""Compare frozen SciML and contact_flow point estimates on planned shared windows."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from formal.holdout.assess_family import (
    SCIML_BOUNDARY,
    digest_text,
    keyed,
    load_sciml_report,
    name,
    rational,
    read,
    read_frozen_family,
    read_json,
    window_key,
)

BASELINE_STATUSES = {"conditional_estimate", "not_determined"}
BASELINE_FORMULA = "(E_h_J+E_B_J-delta_H_object_J)/L_s"


def load_baseline(manifest_path, cycle_id, entry):
    baseline = entry["baseline"]
    if baseline is None:
        return {}
    base = manifest_path.parent
    receipt, _ = read(
        base / name(baseline["receipt_path"]), digest_text(baseline["receipt_sha256"])
    )
    windows, _ = read_json(
        base / name(baseline["windows_path"]), digest_text(baseline["windows_sha256"])
    )
    journal = digest_text(entry["journal_sha256"])
    passport = digest_text(baseline["passport_sha256"])
    expected = {"journal": journal, "passport": passport}
    if (
        receipt["boundary"] != SCIML_BOUNDARY
        or receipt["mode"] != "offline"
        or receipt["source_format"] != "journal"
        or receipt["formula"] != BASELINE_FORMULA
        or receipt["input_sha256"] != expected
    ):
        raise ValueError(
            f"{cycle_id}: contact_flow receipt disagrees with frozen inputs"
        )
    if entry["report"] is not None and entry["report"]["passport_sha256"] != passport:
        raise ValueError(f"{cycle_id}: methods use different passports")
    digest_text(receipt["code_sha256"])
    rows = keyed(windows, window_key)
    if receipt["rows"] != len(rows):
        raise ValueError(f"{cycle_id}: contact_flow receipt row count mismatch")
    points = {}
    for window, row in rows.items():
        status, point = row["status"], row["qc_W"]
        if (
            status not in BASELINE_STATUSES
            or row["protocol"] != "offline"
            or (status == "conditional_estimate") != (point is not None)
        ):
            raise ValueError(f"{cycle_id}: inconsistent contact_flow window status")
        reasons = row["reasons"]
        if not isinstance(reasons, list) or not all(
            isinstance(x, str) for x in reasons
        ):
            raise ValueError(f"{cycle_id}: invalid contact_flow window reasons")
        points[window] = (rational(point) if point is not None else None, reasons)
    determined = sum(point is not None for point, _ in points.values())
    if (
        receipt["determined"] != determined
        or receipt["not_determined"] != len(rows) - determined
    ):
        raise ValueError(f"{cycle_id}: contact_flow receipt availability mismatch")
    return points


def paired_bounds(sciml, baseline, reference):
    """Sharp bound for the signed difference with one common reference interval."""
    at_lo, at_hi = [abs(sciml - t) - abs(baseline - t) for t in reference]
    return min(at_lo, at_hi), max(at_lo, at_hi)


def availability(sciml, baseline):
    if sciml is None:
        return "contact_flow_only" if baseline is not None else "neither"
    return "sciml_only" if baseline is None else "both"


def sciml_unavailable(status, windows, window):
    if status is None:
        return "report_unavailable"
    if status != "suitable":
        return f"report_{status}"
    return "window_unavailable" if window not in windows else "median_unavailable"


def summarize(rows, minimum_fraction, margin):
    available = Counter(row["availability"] for row in rows)
    bounds = [
        row["absolute_error_difference_W"]
        for row in rows
        if row["absolute_error_difference_W"] is not None
    ]
    n = len(bounds)
    mean = None
    decision = "insufficient_support"
    if n:
        mean = tuple(sum(endpoint) / n for endpoint in zip(*bounds, strict=True))
        if n >= minimum_fraction * len(rows):
            decision = "inconclusive"
            if mean[1] < -margin:
                decision = "sciml_lower_error"
            elif margin < mean[0]:
                decision = "contact_flow_lower_error"
    return {
        "planned": len(rows),
        **{
            state: available[state]
            for state in ("both", "sciml_only", "contact_flow_only", "neither")
        },
        "references_available": sum(row["reference_W"] is not None for row in rows),
        "paired_with_reference": n,
        "mean_absolute_error_difference_W": mean,
        "decision_on_common_support": decision,
    }


def compare(plan_path, estimates_path, references_path):
    frozen = read_frozen_family(plan_path, estimates_path, references_path)
    policy = frozen.plan["paired_accuracy"]
    minimum_fraction = rational(policy["minimum_paired_fraction"])
    margin = rational(policy["minimum_gain_W"])
    if not 0 < minimum_fraction <= 1 or margin < 0:
        raise ValueError(
            "paired fraction must lie in (0, 1] and margin must be nonnegative"
        )
    groups = defaultdict(list)
    results = []
    for cycle_id, rows in frozen.families.items():
        entry = frozen.manifest[cycle_id]
        status, raw = load_sciml_report(
            estimates_path, cycle_id, entry, frozen.receipt["suitability_profile"]
        )
        medians = {
            window: rational(row["q_c_q50_W"])
            for window, row in raw.items()
            if row["q_c_q50_W"] is not None
        }
        baseline = load_baseline(estimates_path, cycle_id, entry)
        scored = []
        for row in rows:
            if row.target != "q_c" or row.boundary != SCIML_BOUNDARY:
                raise ValueError("paired q_c requires the object_to_stage2 boundary")
            first = medians.get(row.window) if status == "suitable" else None
            default_reason = (
                "report_unavailable"
                if entry["baseline"] is None
                else "window_unavailable"
            )
            second, reasons = baseline.get(row.window, (None, [default_reason]))
            reference = frozen.references.get((cycle_id, row))
            state = availability(first, second)
            bounds = (
                paired_bounds(first, second, reference)
                if state == "both" and reference is not None
                else None
            )
            result = {
                **row.report(),
                "availability": state,
                "sciml_W": first,
                "sciml_unavailable_reason": (
                    sciml_unavailable(status, raw, row.window)
                    if first is None
                    else None
                ),
                "contact_flow_W": second,
                "contact_flow_reasons": reasons,
                "reference_W": reference,
                "absolute_error_difference_W": bounds,
            }
            scored.append(result)
            groups[row.band].append(result)
        results.append({"id": cycle_id, "sciml_report_status": status, "rows": scored})
    return {
        **frozen.receipt,
        "minimum_paired_fraction": minimum_fraction,
        "minimum_gain_W": margin,
        "cycles": results,
        "by_temperature_band": [
            {"temperature_band_K": band, **summarize(rows, minimum_fraction, margin)}
            for band, rows in sorted(groups.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "estimates", "references"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.plan, args.estimates, args.references)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
