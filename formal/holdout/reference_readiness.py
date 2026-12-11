"""Summarize qualified reference windows and their temperature support."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from formal.holdout.assess_family import Row, digest_text, keyed, name, rational, read
from formal.holdout.reference_watts import BOUNDARIES, build_references
from formal.holdout.temperature_coverage import summarize, window_bands


def group_conditions(cycle, item, row, families):
    family_id = item.get("accuracy_group")
    family = {} if family_id is None else families.get(name(family_id))
    if family is None:
        raise ValueError(f"{family_id}: unknown accuracy group")
    passport = cycle.get("passport_sha256")
    supported = row.target in BOUNDARIES
    return {
        "target": row.target,
        "boundary": row.boundary,
        "temperature_band_K": row.band,
        "window_duration_s": row.window[1] - row.window[0],
        "maximum_span_K": rational(item["maximum_span_K"]) if supported else None,
        "reference_half_width_limit_W": (
            rational(item["reference_half_width_limit_W"]) if supported else None
        ),
        "reference_regime": item["reference_regime"] if row.target == "Q_2" else None,
        "reference_temperature_coordinate": (
            item.get("reference_temperature_coordinate")
            if row.target == "Q_2"
            else None
        ),
        "accuracy_group": family_id,
        "operating_regime": name(family["operating_regime"]) if family else None,
        "window_family": name(family["window_family"]) if family else None,
        "passport_sha256": digest_text(passport) if passport is not None else None,
        "cycle_scope": cycle["id"] if family_id is None or passport is None else None,
    }


def energy_role_budgets(row):
    widths = Counter()
    for contribution in row["qualified_terms"]:
        widths[contribution["term"]] += contribution["half_width_W"]
    missing = {contribution["term"] for contribution in row["missing_terms"]}
    energy_update_needed = (
        row["temperature_support"]["status"] == "guaranteed"
        and not row["meets_reference_conditions"]
    )
    budgets = []
    for role in sorted(widths.keys() | missing):
        width = widths[role]
        ceiling = row["remaining_half_width_W"] + width
        other_missing = sorted(missing - {role})
        budgets.append(
            {
                "term": role,
                "current_qualified_half_width_W": Fraction(width),
                "allowance_before_other_missing_terms_W": ceiling,
                "role_incomplete": role in missing,
                "other_missing_roles": other_missing,
                "sole_energy_role_candidate": energy_update_needed
                and not other_missing
                and ceiling >= 0,
            }
        )
    return budgets


def summarize_group(conditions, rows):
    windows = [{"cycle": row["cycle"], "window_s": row["window_s"]} for row in rows]
    group = {
        **conditions,
        "planned_rows": len(rows),
        "cycle_ids": sorted({row["cycle"] for row in rows}),
        "windows": windows,
    }
    if conditions["target"] not in BOUNDARIES:
        return group | {"status": "unsupported", "reference_ready_fraction": None}

    ready = []
    temperature_status = Counter()
    missing_roles = Counter()
    missing_nodes = Counter()
    sole_role_candidates = Counter()
    supplied = energy_complete = joint_open = band_failures = span_failures = 0
    deficits = []
    for row, window in zip(rows, windows, strict=True):
        support = row["temperature_support"]
        status = support["status"]
        temperature_status[status] += 1
        band_failures += support.get("band_guaranteed") is False
        span_failures += support.get("span_guaranteed") is False
        has_measurement = row["measurement_row_supplied"]
        supplied += has_measurement
        missing = row["missing_terms"]
        energy_complete += not missing
        width_exceeded = not row["known_terms_fit_width_limit"]
        joint_open += (status != "guaranteed") and (bool(missing) or width_exceeded)
        if has_measurement:
            missing_roles.update({term["term"] for term in missing})
            missing_nodes.update(
                (term["term"], term["node_id"]) for term in missing if "node_id" in term
            )
            budgets = energy_role_budgets(row)
            window["energy_role_budgets"] = budgets
            sole_role_candidates.update(
                budget["term"]
                for budget in budgets
                if budget["sole_energy_role_candidate"]
            )
        window.update(
            reference_ready=row["meets_reference_conditions"],
            temperature_status=status,
            measurement_row_supplied=has_measurement,
            energy_complete=not missing,
            known_width_exceeds_limit=width_exceeded,
        )
        if width_exceeded:
            deficits.append((-row["remaining_half_width_J"], window))
        if row["meets_reference_conditions"]:
            inner, outer = window_bands(
                conditions["temperature_band_K"], conditions["maximum_span_K"], support
            )
            if outer is None:
                raise ValueError("qualified temperature support has no possible visits")
            window.update(
                guaranteed_K=inner,
                possible_K=outer,
                reference_half_width_W=row["known_half_width_J"]
                / conditions["window_duration_s"],
            )
            ready.append(window)

    coverage = summarize(ready, conditions["temperature_band_K"], None)
    largest_deficit = max((value for value, _ in deficits), default=None)
    return group | {
        "status": "assessed",
        "measurement_rows_supplied": supplied,
        "reference_ready_rows": len(ready),
        "reference_ready_fraction": Fraction(len(ready), len(rows)),
        "energy_complete_rows": energy_complete,
        "temperature_status_counts": dict(sorted(temperature_status.items())),
        "band_criterion_false_rows": band_failures,
        "span_criterion_false_rows": span_failures,
        "known_width_exceeds_limit_rows": len(deficits),
        "temperature_and_metrology_open_rows": joint_open,
        "missing_term_rows_among_supplied": dict(sorted(missing_roles.items())),
        "sole_energy_role_candidate_rows": dict(sorted(sole_role_candidates.items())),
        "missing_storage_node_rows_among_supplied": [
            {"term": role, "node_id": node, "rows": count}
            for (role, node), count in sorted(missing_nodes.items())
        ],
        "largest_width_deficit": (
            None
            if largest_deficit is None
            else {
                "J": largest_deficit,
                "W": largest_deficit / conditions["window_duration_s"],
                "windows": [
                    {"cycle": item["cycle"], "window_s": item["window_s"]}
                    for value, item in deficits
                    if value == largest_deficit
                ],
            }
        ),
        "worst_ready_reference_half_width_W": max(
            (row["reference_half_width_W"] for row in ready), default=None
        ),
        "ready_temperature_coverage": {
            key: coverage[key]
            for key in (
                "guaranteed_intervals_K",
                "possible_intervals_K",
                "length_bounds_K",
                "fraction_bounds",
            )
        },
    }


def audit(plan_path, estimates_path, measurements_path):
    ledger = build_references(
        plan_path, estimates_path, measurements_path, diagnostic=True
    )
    plan, _ = read(plan_path, ledger["plan_sha256"])
    planned_families = keyed(
        plan.get("absolute_accuracy", []), lambda entry: name(entry["id"])
    )
    windows = keyed(
        ledger["diagnostics"],
        lambda row: (
            row["cycle"],
            Row(
                row["target"],
                row["boundary"],
                row["temperature_band_K"],
                row["window_s"],
            ),
        ),
    )
    groups = {}
    for cycle in plan["cycles"]:
        for item in cycle["rows"]:
            row = Row.read(item)
            conditions = group_conditions(cycle, item, row, planned_families)
            groups.setdefault(tuple(conditions.items()), []).append(
                windows[cycle["id"], row]
            )
    return {
        **{
            key: ledger[key]
            for key in (
                "schema_version",
                "origin",
                "plan_sha256",
                "estimates_sha256",
                "measurements_sha256",
            )
        },
        "kind": "reference_readiness",
        "temperature_coordinate": plan["temperature_coordinate"],
        "conditional_on": [
            "frozen_cycle_plan_and_declared_assembly_scope",
            "joint_validity_of_temperature_and_energy_bounds",
            "independently_qualified_reference_inputs",
        ],
        "groups": [
            summarize_group(dict(conditions), rows)
            for conditions, rows in groups.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "estimates", "measurements"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.plan, args.estimates, args.measurements)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
