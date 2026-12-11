"""Check frozen SciML point accuracy and interval width on planned C1 rows."""

import argparse
import json
from math import ceil
from pathlib import Path

from formal.holdout.assess_family import (
    SCIML_BOUNDARY,
    SCIML_COLUMNS,
    keyed,
    load_sciml_report,
    name,
    rational,
    read_frozen_family,
)
from formal.holdout.reference_watts import BOUNDARIES


def nonnegative(value):
    value = rational(value)
    if value < 0:
        raise ValueError(
            "accuracy budgets and allowed temperature span must be nonnegative"
        )
    return value


def read_group(specification):
    fraction = rational(specification["minimum_fraction"])
    if not 0 < fraction <= 1:
        raise ValueError("minimum_fraction must be in (0, 1]")
    return {
        "id": name(specification["id"]),
        "operating_regime": name(specification["operating_regime"]),
        "window_family": name(specification["window_family"]),
        "minimum_fraction": fraction,
        "error_limit_W": nonnegative(specification["error_limit_W"]),
        "estimator_half_width_limit_W": nonnegative(
            specification["estimator_half_width_limit_W"]
        ),
    }


def error_bounds(point, reference):
    lo, hi = reference
    return max(0, lo - point, point - hi), max(abs(point - lo), abs(point - hi))


def score_row(row, report, reference, reference_limit, group):
    status, windows = report
    result = {
        "reference_W": reference,
        "reference_half_width_limit_W": reference_limit,
        "reference_status": "missing",
        "estimated_quantiles_W": None,
        "estimator_half_width_W": None,
        "within_half_width_limit": None,
        "absolute_error_W": None,
        "point_error_status": None,
        "status": "fail",
    }
    if reference is not None:
        lo, hi = reference
        result["reference_status"] = (
            "within_width_limit" if (hi - lo) / 2 <= reference_limit else "too_wide"
        )
    if status != "suitable":
        return result | {
            "reason": "no_report" if status is None else f"report_{status}"
        }
    if row.target not in SCIML_COLUMNS or row.boundary != SCIML_BOUNDARY:
        return result | {"reason": "target_or_boundary_unavailable"}
    window = windows.get(row.window)
    if window is None:
        return result | {"reason": "window_unavailable"}
    prefix = SCIML_COLUMNS[row.target]
    quantiles = tuple(window.get(f"{prefix}_q{q}_W") for q in ("05", "50", "95"))
    if None in quantiles:
        return result | {"reason": "quantiles_unavailable"}
    lo, point, hi = map(rational, quantiles)
    result["estimated_quantiles_W"] = (lo, point, hi)
    if not lo <= point <= hi:
        return result | {"reason": "invalid_quantile_order"}
    half_width = (hi - lo) / 2
    within_limit = half_width <= group["estimator_half_width_limit_W"]
    result.update(
        estimator_half_width_W=half_width, within_half_width_limit=within_limit
    )
    if result["reference_status"] == "within_width_limit":
        best, worst = result["absolute_error_W"] = error_bounds(point, reference)
        limit = group["error_limit_W"]
        result["point_error_status"] = (
            "pass" if worst <= limit else "fail" if best > limit else "unresolved"
        )
    if not within_limit:
        return result | {"reason": "estimator_interval_too_wide"}
    if result["point_error_status"] is None:
        reason = (
            "reference_interval_too_wide"
            if result["reference_status"] == "too_wide"
            else "no_qualified_reference"
        )
        return result | {"status": "unresolved", "reason": reason}
    state = result["point_error_status"]
    reason = {
        "pass": "reference_inside_error_limit",
        "fail": "reference_outside_error_limit",
        "unresolved": "reference_straddles_error_limit",
    }[state]
    return result | {"status": state, "reason": reason}


def rank_summary(states, fraction):
    planned = len(states)
    required = ceil(fraction * planned)
    definite = states.count("pass")
    possible = planned - states.count("fail")
    decision = (
        "insufficient_support"
        if not planned
        else "pass"
        if definite >= required
        else "fail"
        if possible < required
        else "unresolved"
    )
    return {
        "rows": planned,
        "required_pass": required,
        "definite_pass": definite,
        "possible_pass": possible,
        "decision": decision,
    }


def audit(plan_path, estimates_path, references_path):
    frozen = read_frozen_family(plan_path, estimates_path, references_path)
    return audit_frozen(frozen, estimates_path)


def audit_frozen(frozen, estimates_path):
    origin = frozen.plan["reference_origin"]
    if origin not in {"physical", "test_only"}:
        raise ValueError("reference_origin must be physical or test_only")
    groups = keyed(map(read_group, frozen.plan["absolute_accuracy"]), lambda g: g["id"])
    if not groups:
        raise ValueError("at least one accuracy group is required")
    identity = {}
    results = {group_id: [] for group_id in groups}
    for cycle in frozen.plan["cycles"]:
        cycle_id = cycle["id"]
        report = load_sciml_report(
            estimates_path,
            cycle_id,
            frozen.manifest[cycle_id],
            frozen.receipt["suitability_profile"],
        )
        for item, row in zip(cycle["rows"], frozen.families[cycle_id], strict=True):
            group_id = name(item["accuracy_group"])
            if group_id not in groups:
                raise ValueError(f"unknown accuracy group: {group_id}")
            if BOUNDARIES.get(row.target) != row.boundary:
                raise ValueError("accuracy row must use the declared target boundary")
            span = nonnegative(item["maximum_span_K"])
            regime = name(item["reference_regime"]) if row.target == "Q_2" else None
            claim = (row.target, row.boundary, row.band, span, regime)
            if identity.setdefault(group_id, claim) != claim:
                raise ValueError(
                    f"{group_id}: mixed target, band, span or reference regime"
                )
            reference = frozen.references.get((cycle_id, row))
            reference_limit = nonnegative(item["reference_half_width_limit_W"])
            score = score_row(row, report, reference, reference_limit, groups[group_id])
            results[group_id].append({"cycle": cycle_id, **row.report(), **score})

    summaries = []
    for group_id, rows in results.items():
        if not rows:
            raise ValueError(f"unused accuracy group: {group_id}")
        target, boundary, band, span, regime = identity[group_id]
        group = groups[group_id]
        fraction = group["minimum_fraction"]
        comparable = [
            row["point_error_status"]
            for row in rows
            if row["point_error_status"] is not None
        ]
        summaries.append(
            {
                **group,
                "target": target,
                "boundary": boundary,
                "temperature_band_K": band,
                "maximum_span_K": span,
                "reference_regime": regime,
                "estimates_with_valid_quantiles": sum(
                    row["within_half_width_limit"] is not None for row in rows
                ),
                "estimates_within_half_width_limit": sum(
                    row["within_half_width_limit"] is True for row in rows
                ),
                "planned_issue_width_and_accuracy": rank_summary(
                    [row["status"] for row in rows], fraction
                ),
                "point_accuracy_on_comparable_rows": rank_summary(comparable, fraction),
                "rows": rows,
            }
        )
    return {
        **frozen.receipt,
        "reference_origin": origin,
        "conditional_on": [
            "frozen_estimator_and_planned_regime",
            "planned_temperature_support_of_references",
            "joint_validity_of_independent_reference_bands",
        ],
        "groups": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "estimates", "references"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.plan, args.estimates, args.references)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
