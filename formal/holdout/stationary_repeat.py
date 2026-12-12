"""Audit stationary repeat pairs and their separately qualified Q2 evidence."""

import argparse
import csv
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path

from formal.holdout.assess_family import (
    Row,
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
    read_json,
)
from formal.holdout.reference_watts import (
    BOUNDARIES,
    MissingReference,
    band_temperature,
    heater_energy,
    interval_for_row,
    required,
)
from formal.holdout.stationary_plot import audit_plot, plot_plan


def nonnegative(value):
    result = rational(value)
    if result < 0:
        raise ValueError("tolerances and slope bounds must be nonnegative")
    return result


def difference(before, after):
    return after[0] - before[1], after[1] - before[0]


def distance_bounds(before, after):
    lo, hi = difference(before, after)
    return max(Fraction(0), lo, -hi), max(hi, -lo)


def tolerance_status(bounds, limit):
    lo, hi = bounds
    return "within" if hi <= limit else "outside" if lo > limit else "unresolved"


def read_c1(base, descriptor, origin):
    path = base / name(descriptor["path"])
    receipt, digest = read(path, digest_text(descriptor["sha256"]))
    outputs = receipt["output_sha256"]
    summary, summary_digest = read_json(
        path.parent / "c1-summary.json", digest_text(outputs["c1-summary.json"])
    )
    if type(summary["schema_version"]) is not int or summary["schema_version"] != 2:
        raise ValueError("expected C1 summary schema version 2")
    valid_origins = {"test_only"} if origin == "test_only" else {"external", "cvtl"}
    if summary["origin"] not in valid_origins:
        raise ValueError("C1 report origin differs from the repeat plan")
    expected = digest_text(outputs["normalized-journal.json"])
    with (path.parent / "normalized-journal.json").open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError("SHA-256 mismatch: normalized-journal.json")
    return {
        "receipt_sha256": digest,
        "summary_sha256": summary_digest,
        "normalized_journal_sha256": expected,
        "passport_sha256": digest_text(receipt["input_sha256"]["passport"]),
        "run_id": name(summary["run_id"]),
    }, keyed(summary["plateau_diagnostics"], lambda row: name(row["plateau_id"]))


def read_roles(base, descriptor, source, plan, plan_digest):
    roles, digest = read(
        base / name(descriptor["path"]), digest_text(descriptor["sha256"])
    )
    if (
        roles["plan_sha256"] != plan_digest
        or roles["c1_receipt_sha256"] != source["receipt_sha256"]
        or roles["normalized_journal_sha256"] != source["normalized_journal_sha256"]
        or roles["selection_rule_id"] != plan["selection_rule_id"]
    ):
        raise ValueError(
            "frozen role selection does not bind the plan, run and selection rule"
        )
    external = keyed(
        roles.get("external_journals", []), lambda entry: digest_text(entry["sha256"])
    )
    alignments = {
        key: name(entry["alignment_evidence_id"]) for key, entry in external.items()
    }
    chosen = keyed(roles["roles"], lambda entry: name(entry["id"]))
    keyed(chosen.values(), lambda entry: name(entry["plateau_id"]))
    return chosen, alignments, digest


def check_journal(descriptor, allowed):
    if digest_text(descriptor["source_journal_sha256"]) not in allowed:
        raise ValueError(
            "measurement source has no frozen timebase link to the C1 journal"
        )


def observe(base, spec, role, plateau, journal, allowed, plan, reports):
    point_id = name(spec["id"])
    window = interval(role["window_s"], strict=True)
    if digest_text(spec["normalized_journal_sha256"]) != journal:
        raise ValueError(
            f"{point_id}: observation belongs to a different normalized journal"
        )
    if spec["operating_regime"] != plan["operating_regime"]:
        raise ValueError(
            f"{point_id}: observation belongs to a different operating regime"
        )
    if plateau["status"] not in {"accepted", "rejected"}:
        raise ValueError(f"{point_id}: unrecognized C1 plateau status")
    result = {
        "id": point_id,
        "plateau_id": plateau["plateau_id"],
        "window_s": window,
        "reported_direction": plateau["direction"],
        "reported_heater_W": plateau["mean_power_w"],
        "reported_T2_K": plateau["mean_t2_k"],
        "temperature_support_K": None,
        "applied_power_W": None,
        "condition_bands": {},
        "Q2_W": None,
        "missing": [],
        "Q2_missing": None,
    }
    if plateau["status"] != "accepted":
        return result | {"missing": ["stationary_plateau_rejected"]}
    band = interval(plan["temperature_band_K"], strict=True)
    span = nonnegative(plan["maximum_span_K"])
    q2_plan = plan.get("Q2")
    row = Row("Q_2", BOUNDARIES["Q_2"], band, window)
    try:
        result["role_evidence_id"] = name(required(role, "role_evidence_id"))
        result["condition_evidence_id"] = name(required(spec, "condition_evidence_id"))
        values = required(spec, "condition_bands")
        result["condition_bands"] = {
            key: interval(required(values, key)) for key in plan["condition_tolerances"]
        }
    except MissingReference as error:
        result["missing"].append(str(error))
    try:
        descriptor = required(spec, "band_thermometer")
        check_journal(descriptor, allowed)
        support = band_temperature(
            base, descriptor, row, plan["temperature_coordinate"], span, reports
        )
        if support["status"] != "guaranteed":
            raise MissingReference("planned T2 band or span not certified")
        result.update(
            temperature_support_K=support["extremal_temperature_K"],
            thermometer_sha256=descriptor["sha256"],
        )
    except MissingReference as error:
        result["missing"].append(str(error))
    except FileNotFoundError as error:
        if "plot_bands" not in plan:
            raise
        result["missing"].append(f"missing T2 certificate: {Path(error.filename).name}")
    try:
        name(required(spec, "applied_power_evidence_id"))
        if spec.get("heater_energy") is not None:
            check_journal(spec["heater_energy"], allowed)
        heater = heater_energy(base, spec, window, plan["origin"])
        if heater["heater_J"][1] < 0:
            raise MissingReference(
                "heater energy band excludes all nonnegative dissipated energy"
            )
        result.update(
            heater=heater,
            applied_power_W=tuple(
                e / (window[1] - window[0]) for e in heater["heater_J"]
            ),
        )
    except MissingReference as error:
        result["missing"].append(str(error))
    except FileNotFoundError as error:
        if "plot_bands" not in plan:
            raise
        result["missing"].append(
            f"missing heater certificate: {Path(error.filename).name}"
        )
    if q2_plan is not None and not result["missing"]:
        try:
            evidence = required(spec, "Q2")
            regime = name(required(evidence, "reference_regime"))
            if regime != q2_plan["reference_regime"]:
                raise ValueError(
                    f"{point_id}: Q2 evidence uses a different reference regime"
                )
            evidence_id = name(required(evidence, "independent_evidence_id"))
            if evidence["method"] == "qualified_reference":
                watts = interval(required(evidence, "interval_W"))
            elif evidence["method"] == "combined_balance":
                if evidence.get("joint_temperature_offset_groups"):
                    raise MissingReference(
                        "joint storage requires a frozen reference family"
                    )
                if evidence.keys() & {
                    "heater_J",
                    "heater_energy",
                    "band_thermometer",
                    "interval_W",
                }:
                    raise ValueError(
                        f"{point_id}: combined balance must reuse the qualified plateau inputs"
                    )
                for key in ("object_storage", "stage_storage"):
                    for node in required(evidence, key):
                        check_journal(required(node, "thermometer"), allowed)
                if evidence.get("reference_thermometer") is not None:
                    check_journal(evidence["reference_thermometer"], allowed)
                storage_details = []
                watts, _, correction = interval_for_row(
                    base,
                    row,
                    {
                        "maximum_span": span,
                        "origin": plan["origin"],
                        "reference_regime": regime,
                        "reference_temperature_coordinate": plan[
                            "temperature_coordinate"
                        ],
                        "passport_sha256": plan["passport_sha256"],
                    },
                    coordinate=plan["temperature_coordinate"],
                    measurement=evidence | {"band_thermometer": descriptor},
                    reports=reports,
                    resolved_heater=heater,
                    storage_details=storage_details,
                )
                result["Q2_reference_correction"] = correction
                if storage_details:
                    result["Q2_storage_calibrations"] = storage_details
            else:
                raise ValueError(f"{point_id}: unsupported Q2 qualification method")
            result.update(
                Q2_W=watts, Q2_evidence_id=evidence_id, Q2_method=evidence["method"]
            )
        except MissingReference as error:
            result["Q2_missing"] = str(error)
    return result


def compare(pair, before, after, plan):
    identifier = name(pair["id"])
    nominal = nonnegative(pair["nominal_applied_power_W"])
    nominal_tolerance = nonnegative(pair["nominal_tolerance_W"])
    power_tolerance = nonnegative(pair["maximum_power_difference_W"])
    shift_tolerance = nonnegative(pair["maximum_temperature_shift_K"])
    result = {
        "id": identifier,
        "before": pair["before"],
        "after": pair["after"],
        "nominal_applied_power_W": nominal,
        "nominal_tolerance_W": nominal_tolerance,
        "maximum_power_difference_W": power_tolerance,
        "maximum_temperature_shift_K": shift_tolerance,
        "status": "unresolved",
        "conditions": {},
        "power_difference_W": None,
        "signed_temperature_shift_K": None,
        "temperature_repeatability": "unresolved",
        "Q2": {
            "status": "criterion_not_declared"
            if plan.get("Q2") is None
            else "unresolved"
        },
    }
    if before is None or after is None:
        return result | {"reason": "missing_planned_observation"}
    if before["window_s"][1] > after["window_s"][0]:
        raise ValueError(
            f"{identifier}: repeat windows must be chronological and disjoint in time"
        )
    if before["missing"] or after["missing"]:
        return result | {"reason": "observation_unqualified"}
    first, second = before["applied_power_W"], after["applied_power_W"]
    bounds = distance_bounds(first, second)
    nominal_checks = [
        tolerance_status(distance_bounds((nominal, nominal), power), nominal_tolerance)
        for power in (first, second)
    ]
    power_check = tolerance_status(bounds, power_tolerance)
    result.update(
        power_difference_W=bounds,
        nominal_power_checks=nominal_checks,
        matched_power=power_check,
    )
    for key, limit in plan["condition_tolerances"].items():
        distance = distance_bounds(
            before["condition_bands"][key], after["condition_bands"][key]
        )
        result["conditions"][key] = {
            "absolute_difference": distance,
            "limit": limit,
            "status": tolerance_status(distance, limit),
        }
    checks = [
        power_check,
        *nominal_checks,
        *(item["status"] for item in result["conditions"].values()),
    ]
    if any(check != "within" for check in checks):
        return result | {
            "reason": "power_or_operating_conditions_not_matched",
            "status": "not_matched" if "outside" in checks else "unresolved",
        }
    t0, t1 = before["temperature_support_K"], after["temperature_support_K"]
    result.update(
        status="matched",
        reason="qualified_repeat_pair",
        signed_temperature_shift_K=difference(t0, t1),
        temperature_repeatability=tolerance_status(
            distance_bounds(t0, t1), shift_tolerance
        ),
    )
    if (
        plan.get("Q2") is not None
        and before["Q2_W"] is not None
        and after["Q2_W"] is not None
    ):
        slope = plan["Q2"]["maximum_slope_W_per_K"]
        gap = distance_bounds(before["Q2_W"], after["Q2_W"])[0]
        temperature_distance = distance_bounds(t0, t1)[1]
        lower = max(Fraction(0), gap - slope * temperature_distance)
        result["Q2"] = {
            "status": "common_curve_refuted" if lower > 0 else "not_refuted",
            "minimum_watt_separation_W": gap,
            "maximum_temperature_distance_K": temperature_distance,
            "minimum_total_misfit_W": lower,
        }
    return result


def audit(plan_path, evidence_path):
    plan, plan_digest = read(plan_path)
    evidence, evidence_digest = read(evidence_path)
    if evidence["plan_sha256"] != plan_digest or evidence["origin"] != plan["origin"]:
        raise ValueError("evidence does not bind the frozen repeat plan and origin")
    if plan["origin"] not in {"physical", "test_only"}:
        raise ValueError("repeat origin must be physical or test_only")
    name(plan["temperature_coordinate"])
    name(plan["operating_regime"])
    band = interval(plan["temperature_band_K"], strict=True)
    if band[0] < 0:
        raise ValueError("planned temperature band must be in kelvin")
    nonnegative(plan["maximum_span_K"])
    plan["condition_tolerances"] = {
        name(k): nonnegative(v) for k, v in plan["condition_tolerances"].items()
    }
    if not plan["condition_tolerances"]:
        raise ValueError(
            "plan must name the operating quantities used to match each repeat"
        )
    if plan.get("Q2") is not None:
        name(plan["Q2"]["reference_regime"])
        plan["Q2"]["maximum_slope_W_per_K"] = nonnegative(
            plan["Q2"]["maximum_slope_W_per_K"]
        )
    pairs = keyed(plan["pairs"], lambda item: name(item["id"]))
    if not pairs or any(
        name(pair["before"]) == name(pair["after"]) for pair in pairs.values()
    ):
        raise ValueError("plan needs repeat pairs with distinct before and after roles")
    if "plot_bands" in plan:
        plan["plot_bands"] = plot_plan(
            plan["plot_bands"], plan["condition_tolerances"], pairs
        )
    base = evidence_path.parent
    source, plateaus = read_c1(base, evidence["c1_receipt"], plan["origin"])
    if source["run_id"] != name(plan["run_id"]) or source[
        "passport_sha256"
    ] != digest_text(plan["passport_sha256"]):
        raise ValueError("C1 run or passport differs from the frozen repeat plan")
    passport, _ = read(base / name(evidence["c1_passport"]), source["passport_sha256"])
    if passport["temperatures"]["T2"] != plan["temperature_coordinate"]:
        raise ValueError(
            "repeat temperature coordinate differs from the passport's cold stage T2"
        )
    name(plan["selection_rule_id"])
    roles, alignments, selection_digest = read_roles(
        base, evidence["role_freeze"], source, plan, plan_digest
    )
    allowed = alignments.keys() | {source["normalized_journal_sha256"]}
    observations = keyed(evidence["observations"], lambda item: name(item["id"]))
    planned_roles = {
        pair[key] for pair in pairs.values() for key in ("before", "after")
    }
    if roles.keys() - planned_roles or observations.keys() - roles.keys():
        raise ValueError(
            "observation role is absent from the frozen role selection or repeat plan"
        )
    for role in roles.values():
        selected = plateaus[role["plateau_id"]]
        window = interval(role["window_s"], strict=True)
        if window != (rational(selected["start_s"]), rational(selected["end_s"])):
            raise ValueError("frozen role window differs from the C1 plateau")
    reports = {}
    results = {
        role: observe(
            base,
            item,
            roles[role],
            plateaus[roles[role]["plateau_id"]],
            source["normalized_journal_sha256"],
            allowed,
            plan,
            reports,
        )
        for role, item in observations.items()
    }
    compared = [
        compare(pair, results.get(pair["before"]), results.get(pair["after"]), plan)
        for pair in pairs.values()
    ]
    result = {
        "schema_version": 1,
        "plan_sha256": plan_digest,
        "evidence_sha256": evidence_digest,
        "origin": plan["origin"],
        "operating_regime": plan["operating_regime"],
        "temperature_coordinate": plan["temperature_coordinate"],
        "Q2_criterion": plan.get("Q2"),
        "role_freeze_sha256": selection_digest,
        "external_journal_alignment_evidence": alignments,
        "conditional_on": [
            "predeclared_role_selection_verified_before_reference_disclosure",
            "qualified_roles_and_operating_conditions",
            "qualified_thermometer_and_electrical_inputs",
            "qualified_window_mean_Q2_references_and_cross_band_slope_for_curve_test",
        ],
        **source,
        "planned_pair_count": len(compared),
        "matched_pair_count": sum(pair["status"] == "matched" for pair in compared),
        "observations": list(results.values()),
        "pairs": compared,
    }
    if "plot_bands" in plan:
        result["plot"] = audit_plot(
            base,
            evidence,
            plan,
            plan_digest,
            source,
            selection_digest,
            roles,
            observations,
            results,
            compared,
            allowed,
            reports,
            passport,
        )
    return result


def read_csv(path):
    raw = path.read_bytes()
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if not rows.fieldnames or len(set(rows.fieldnames)) != len(rows.fieldnames):
        raise ValueError(f"invalid CSV header: {path.name}")
    return list(rows), hashlib.sha256(raw).hexdigest()


def audit_archive(canonical_path, transcription_path):
    """Inventory the two checked-in views of Stage I, without inferring repeat roles."""
    canonical, digest = read_csv(canonical_path)
    transcription, raw_digest = read_csv(transcription_path)
    headers = ("T1_K", "P_published_W", "T2_K")
    original = keyed(transcription, lambda row: int(row["row"]))
    points = [
        tuple(rational(row[key]) for key in ("stage2_k", "p_net_w", "stage1_k"))
        for row in canonical
    ]
    if points != [
        tuple(rational(original[i][key]) for key in headers)
        for i in range(1, len(points) + 1)
    ]:
        raise ValueError(
            "canonical archive differs from the corresponding transcription rows"
        )
    loads = []
    for load in (Fraction(0), Fraction(26, 5)):
        observations = []
        for item in transcription:
            if rational(item["P_published_W"]) != load:
                continue
            values = [item[key] for key in ("I1_A", "U1_V", "I2_A", "U2_V")]
            vi_sum = None
            if all(values):
                i1, u1, i2, u2 = map(rational, values)
                vi_sum = i1 * u1 + i2 * u2
            observations.append(
                {
                    "transcription_row": int(item["row"]),
                    "unqualified_VI_sum_W": vi_sum,
                    "unqualified_VI_minus_published_W": vi_sum - load
                    if vi_sum is not None
                    else None,
                }
            )
        loads.append(
            {
                "published_load_W": load,
                "canonical_rows": sum(point[1] == load for point in points),
                "transcribed_observations": observations,
            }
        )
    return {
        "schema_version": 1,
        "canonical_sha256": digest,
        "transcription_sha256": raw_digest,
        "canonical_row_count": len(canonical),
        "transcription_row_count": len(transcription),
        "loads": loads,
        "qualified_repeat_pairs": 0,
        "missing_for_repeatability": [
            "frozen_protocol_roles_and_windows",
            "qualified_measurement_intervals",
            "matched_operating_conditions_and_reference_regime",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    repeat = subcommands.add_parser("compare")
    repeat.add_argument("plan", type=Path)
    repeat.add_argument("evidence", type=Path)
    archive = subcommands.add_parser("archive")
    archive.add_argument("canonical", type=Path)
    archive.add_argument("transcription", type=Path)
    args = parser.parse_args()
    try:
        result = (
            audit(args.plan, args.evidence)
            if args.command == "compare"
            else audit_archive(args.canonical, args.transcription)
        )
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        ZeroDivisionError,
        csv.Error,
    ) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
