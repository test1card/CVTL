"""Compare elapsed time on the same validated temperature support for two programmes."""

import argparse
import json
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from formal.holdout.absolute_accuracy import audit_frozen as audit_accuracy
from formal.holdout.assess_family import (
    audit_frozen as audit_cycles,
)
from formal.holdout.assess_family import (
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
    read_frozen_family,
)
from formal.holdout.temperature_coverage import audit_temperature, merge_bands

MATCHED = (
    "target",
    "boundary",
    "operating_regime",
    "temperature_band_K",
    "maximum_span_K",
    "reference_regime",
    "minimum_fraction",
    "error_limit_W",
    "estimator_half_width_limit_W",
)
DOMAIN_FIELDS = ("start_s", "end_s")
RECIPE_METADATA = {"code_version", "git_sha", *DOMAIN_FIELDS}
# Structural contract of schema_version=1 in cvtl_v2/sciml/cli.py.
INTEGER_SETTINGS = {
    "node_count",
    "seed",
    "starts",
    "lbfgs_maxiter",
    "newton_steps",
    "is_draws",
}
REAL_SETTINGS = {
    "grid_step_s",
    "window_step_s",
    "white_sd",
    "corr_sd",
    "tau_s",
    "cold_lead_loss_fraction",
    "r_cold_lead_ohm",
    "g_mli_w_per_k",
    "nuts_prior_power",
    "eta_min",
    "beta_sd",
    "effective_cold_lead_fraction",
}
REAL_LIST_SETTINGS = {
    "window_lengths_s",
    "knots_k",
    "rad_fractions",
    "beta_prior_center_log_w_k",
}
BOOLEAN_SETTINGS = {"compute_exact_hessian", "use_nuts", "auto_escalate_nuts"}
STRING_SETTINGS = {"solver", "step_mode"}
NULLABLE_REAL_SETTINGS = {
    "unshielded_ambient_k",
    "r_heater_ohm",
    "auto_escalate_ess_threshold",
}
NUTS_COUNTS = {"nuts_chains", "nuts_warmup", "nuts_samples"}
NUTS_INTEGER_FIELDS = {
    "chains",
    "warmup",
    "samples",
    "max_depth",
    "seed",
    "init_rng_seed",
}
NUTS_REAL_FIELDS = {"target_accept", "prior_power", "init_scale", "initial_step_size"}
NUTS_STRING_FIELDS = {"mass_matrix", "adaptation"}
NUMBERS = (int, Decimal)


def complete_nuts(settings):
    return (
        isinstance(settings, dict)
        and settings.keys()
        == NUTS_INTEGER_FIELDS | NUTS_REAL_FIELDS | NUTS_STRING_FIELDS
        and all(type(settings[k]) is int for k in NUTS_INTEGER_FIELDS)
        and all(type(settings[k]) in NUMBERS for k in NUTS_REAL_FIELDS)
        and all(
            isinstance(settings[k], str) and settings[k].strip()
            for k in NUTS_STRING_FIELDS
        )
    )


def complete_options(settings):
    if not isinstance(settings, dict) or settings.keys() != (
        INTEGER_SETTINGS
        | REAL_SETTINGS
        | REAL_LIST_SETTINGS
        | BOOLEAN_SETTINGS
        | STRING_SETTINGS
        | NULLABLE_REAL_SETTINGS
        | NUTS_COUNTS
        | {"requested_nuts_settings", "nuts_settings"}
    ):
        return False
    requested = settings["requested_nuts_settings"]
    realized = settings["nuts_settings"]
    uses_nuts = settings["use_nuts"] or settings["auto_escalate_nuts"]
    return (
        all(type(settings[k]) is int for k in INTEGER_SETTINGS)
        and all(type(settings[k]) in NUMBERS for k in REAL_SETTINGS)
        and all(
            isinstance(settings[k], list)
            and settings[k]
            and all(type(x) in NUMBERS for x in settings[k])
            for k in REAL_LIST_SETTINGS
        )
        and all(type(settings[k]) is bool for k in BOOLEAN_SETTINGS)
        and all(
            isinstance(settings[k], str) and settings[k].strip()
            for k in STRING_SETTINGS
        )
        and all(
            settings[k] is None or type(settings[k]) in NUMBERS
            for k in NULLABLE_REAL_SETTINGS
        )
        and (complete_nuts(requested) if uses_nuts else requested is None)
        and (
            (uses_nuts and complete_nuts(realized))
            if realized is not None
            else not settings["use_nuts"]
        )
        and all(
            type(settings[k]) is int if realized is not None else settings[k] is None
            for k in NUTS_COUNTS
        )
    )


def read_recipe(specification):
    revision = name(specification["git_sha"])
    if re.fullmatch(r"[a-f0-9]{40}", revision) is None:
        raise ValueError("estimator recipe requires a Git commit SHA")
    settings = specification["run_options"]
    if (
        type(specification["effective_options_schema"]) is not int
        or specification["effective_options_schema"] != 1
    ):
        raise ValueError("unsupported effective-options schema for estimator recipe")
    if not complete_options(settings):
        raise ValueError("freeze the complete version 1 effective estimator options")
    return {
        "effective_options_schema": 1,
        "git_sha": revision,
        "code_version": name(specification["code_version"]),
        "config_sha256": digest_text(specification["config_sha256"]),
        "run_options": settings,
    }


def analysis_domain(arm):
    raw = arm.get("analysis_domain_s", [None, None])
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError("analysis_domain_s must have two optional endpoints")
    start, stop = (rational(value) if value is not None else None for value in raw)
    if start is not None and stop is not None and start >= stop:
        raise ValueError("analysis domain endpoints must be increasing")
    return start, stop


def check_recipe(estimates, manifest, expected, domain):
    checked, unavailable, mismatched = [], [], []
    for cycle, entry in manifest.items():
        descriptor = entry["report"]
        if descriptor is None:
            continue  # The planned E1/S2 denominator already accounts for this cycle.
        report, _ = read(
            estimates.parent / name(descriptor["path"]),
            digest_text(descriptor["sha256"]),
        )
        options = report.get("effective_run_options")
        version = report["receipt"].get("code_version")
        revision = options.get("git_sha") if isinstance(options, dict) else None
        if not version or not revision or not RECIPE_METADATA.issubset(options):
            unavailable.append(cycle)
            continue
        settings = {k: v for k, v in options.items() if k not in RECIPE_METADATA}
        escalated = report.get("escalated_to_nuts")
        if (
            not complete_options(settings)
            or type(escalated) is not bool
            or (
                escalated
                and (settings["use_nuts"] or not settings["auto_escalate_nuts"])
            )
            or (
                (settings["use_nuts"] or escalated)
                != (settings["nuts_settings"] is not None)
            )
            or any(
                options[k] is not None and type(options[k]) not in NUMBERS
                for k in DOMAIN_FIELDS
            )
        ):
            unavailable.append(cycle)
            continue
        actual = {
            "effective_options_schema": report["schema_version"],
            "code_version": version,
            "git_sha": revision,
            "config_sha256": descriptor["config_sha256"],
            "run_options": settings,
        }
        checked.append(cycle)
        domain_matches = tuple(options[key] for key in DOMAIN_FIELDS) == domain
        if (
            actual != expected
            or not domain_matches
            or options["code_version"] != version
        ):
            mismatched.append(cycle)
    return {
        "status": "mismatch"
        if mismatched
        else "unresolved"
        if unavailable or not checked
        else "matched",
        "checked_cycles": checked,
        "missing_metadata_cycles": unavailable,
        "mismatched_cycles": mismatched,
    }


def intersection(left, right):
    """Intersect interval unions and count each point at most once."""
    overlaps = []
    for a, b in left:
        for c, d in right:
            lo, hi = max(a, c), min(b, d)
            if lo <= hi:
                overlaps.append((lo, hi))
    return merge_bands(overlaps)


def fraction(value, *, positive=False):
    value = rational(value)
    if not 0 <= value <= 1 or (positive and value == 0):
        raise ValueError("planned fraction outside its allowed range")
    return value


def timings(base, descriptor, arm, receipt, events):
    if descriptor is None:
        return {"status": "timing_missing", "elapsed_s": None}
    record, digest = read(
        base / name(descriptor["path"]), digest_text(descriptor["sha256"])
    )
    if record["campaign_id"] != arm or any(
        record[k] != receipt[k] for k in ("plan_sha256", "estimates_sha256")
    ):
        raise ValueError(f"{arm}: timing record does not bind the frozen campaign")
    source = name(record["clock_evidence_id"])
    clock = name(record["clock_id"])
    readings = record["events_s"]
    start, stop = (readings.get(event) for event in events)
    endpoints = {
        event: interval(value) if value is not None else None
        for event, value in zip(events, (start, stop), strict=True)
    }
    result = {
        "sha256": digest,
        "clock_evidence_id": source,
        "clock_id": clock,
        "events_s": endpoints,
    }
    if start is None or stop is None:
        return result | {"status": "timing_event_missing", "elapsed_s": None}
    s_lo, s_hi = endpoints[events[0]]
    e_lo, e_hi = endpoints[events[1]]
    if e_hi < s_lo:
        raise ValueError(f"{arm}: timing intervals do not allow chronological events")
    return result | {
        "status": "available",
        "elapsed_s": (max(0, e_lo - s_hi), e_hi - s_lo),
    }


def evaluate_arm(base, arm, evidence, events, recipe):
    frozen, estimates, references, measurements = read_arm(base, arm, evidence)
    result = evaluate_frozen_arm(
        frozen, estimates, references, measurements, arm, recipe
    )
    result["report"]["timing"] = timings(
        base, evidence.get("timing"), arm["campaign_id"], frozen.receipt, events
    )
    return result


def read_arm(base, arm, evidence, *, passport_sha256=None):
    arm_id = name(arm["campaign_id"])
    if evidence["campaign_id"] != arm_id:
        raise ValueError("evidence is assigned to a different campaign")
    plan, estimates, references, measurements = (
        base / name(evidence[key])
        for key in ("plan", "estimates", "references", "measurements")
    )
    frozen = read_frozen_family(
        plan, estimates, references, passport_sha256=passport_sha256
    )
    if frozen.receipt["plan_sha256"] != digest_text(arm["plan_sha256"]):
        raise ValueError(f"{arm_id}: plan differs from the frozen comparison")
    return frozen, estimates, references, measurements


def evaluate_frozen_arm(frozen, estimates, references, measurements, arm, recipe):
    accuracy = audit_accuracy(frozen, estimates)
    support = audit_temperature(frozen, accuracy, references, measurements)
    cycles = audit_cycles(frozen, estimates)["conditional_assessment"]
    domain = analysis_domain(arm)
    report = {
        **frozen.receipt,
        "campaign_id": arm["campaign_id"],
        "reference_origin": accuracy["reference_origin"],
        "measurements_sha256": support["measurements_sha256"],
        "analysis_domain_s": domain,
        "estimator_recipe": check_recipe(estimates, frozen.manifest, recipe, domain),
        "conditional_cycle_coverage": cycles,
    }
    return {
        "report": report,
        "accuracy": {group["id"]: group for group in accuracy["groups"]},
        "support": {group["id"]: group for group in support["groups"]},
        "journals": {
            entry["journal_sha256"]
            for entry in frozen.manifest.values()
            if entry["journal_sha256"] is not None
        },
    }


def compare_group(pair, candidate, comparator):
    ids = name(pair["candidate_group"]), name(pair["comparator_group"])
    a, b = candidate["accuracy"][ids[0]], comparator["accuracy"][ids[1]]
    x, y = candidate["support"][ids[0]], comparator["support"][ids[1]]
    if (
        any(a[k] != b[k] for k in MATCHED)
        or x["minimum_temperature_fraction"] != y["minimum_temperature_fraction"]
    ):
        raise ValueError("matched groups have different targets or acceptance criteria")
    durations = {
        row["window_s"][1] - row["window_s"][0]
        for group in (a, b)
        for row in group["rows"]
    }
    if len(durations) != 1:
        raise ValueError("matched groups must average over the same window duration")
    (duration,) = durations
    required = fraction(pair["minimum_common_temperature_fraction"], positive=True)
    band = a["temperature_band_K"]
    lower = intersection(x["guaranteed_intervals_K"], y["guaranteed_intervals_K"])
    upper = intersection(x["possible_intervals_K"], y["possible_intervals_K"])
    fractions = tuple(
        sum((hi - lo for lo, hi in ranges), Fraction(0)) / (band[1] - band[0])
        for ranges in (lower, upper)
    )
    e1 = [group["planned_issue_width_and_accuracy"] for group in (a, b)]
    e1_decisions = [result["decision"] for result in e1]
    arm_support = [group["decision"] for group in (x, y)]
    arm_decisions = e1_decisions + arm_support
    if "fail" in arm_decisions or fractions[1] < required:
        decision = "fail"
    elif "unresolved" in arm_decisions or fractions[0] < required:
        decision = "unresolved"
    else:
        decision = "pass"
    return {
        "candidate_group": ids[0],
        "comparator_group": ids[1],
        "candidate_window_family": a["window_family"],
        "comparator_window_family": b["window_family"],
        "window_duration_s": duration,
        **{key: a[key] for key in MATCHED},
        "candidate_accuracy": e1[0],
        "comparator_accuracy": e1[1],
        "candidate_temperature_decision": arm_support[0],
        "comparator_temperature_decision": arm_support[1],
        "minimum_common_temperature_fraction": required,
        "common_guaranteed_intervals_K": lower,
        "common_possible_intervals_K": upper,
        "common_fraction_bounds": fractions,
        "decision": decision,
    }


def observed_result(groups, gain, recipe_statuses):
    decisions = {group["decision"] for group in groups}
    if "fail" in decisions:
        return "matched_criteria_failed"
    if "unresolved" in decisions:
        return "matched_criteria_unresolved"
    if "mismatch" in recipe_statuses:
        return "estimator_recipe_mismatch"
    if "unresolved" in recipe_statuses:
        return "estimator_recipe_unresolved"
    if gain is None:
        return "timing_unresolved"
    if gain[0] > 0:
        return "candidate_faster"
    if gain[1] < 0:
        return "comparator_faster"
    if gain == (0, 0):
        return "equal_elapsed_time"
    return "time_order_unresolved"


def audit(comparison_path, evidence_path):
    plan, plan_digest = read(comparison_path)
    evidence, evidence_digest = read(evidence_path)
    if evidence["comparison_sha256"] != plan_digest:
        raise ValueError("evidence does not bind the frozen comparison")
    events = name(plan["start_event"]), name(plan["stop_event"])
    if events[0] == events[1]:
        raise ValueError("start and end must name distinct campaign events")
    estimator_recipe = read_recipe(plan["estimator_recipe"])
    maximum_risk = fraction(plan["maximum_combined_coverage_risk"])
    candidate, comparator = (
        evaluate_arm(
            evidence_path.parent, plan[key], evidence[key], events, estimator_recipe
        )
        for key in ("candidate", "comparator")
    )
    c, b = candidate["report"], comparator["report"]
    if (
        c["campaign_id"] == b["campaign_id"]
        or candidate["journals"] & comparator["journals"]
    ):
        raise ValueError(
            "elapsed-time comparison requires distinct acquisition campaigns"
        )
    for field in ("temperature_coordinate", "reference_origin", "suitability_profile"):
        if c[field] != b[field]:
            raise ValueError(f"comparison requires a common {field}")
    for key, arm in (("candidate_group", candidate), ("comparator_group", comparator)):
        if (
            keyed(plan["matched_groups"], lambda pair, key=key: name(pair[key])).keys()
            != arm["accuracy"].keys()
        ):
            raise ValueError(
                "comparison must match each frozen accuracy group exactly once"
            )
    groups = [
        compare_group(pair, candidate, comparator) for pair in plan["matched_groups"]
    ]
    c_time, b_time = c["timing"]["elapsed_s"], b["timing"]["elapsed_s"]
    gain = (
        (b_time[0] - c_time[1], b_time[1] - c_time[0])
        if c_time is not None and b_time is not None
        else None
    )
    observed = observed_result(
        groups, gain, [x["estimator_recipe"]["status"] for x in (c, b)]
    )
    c_cycles, b_cycles = (
        c["conditional_cycle_coverage"],
        b["conditional_cycle_coverage"],
    )
    if c_cycles["target"] != b_cycles["target"]:
        raise ValueError("cycle coverage targets differ between programmes")
    risk = min(1, c_cycles["above_error_bound"] + b_cycles["above_error_bound"])
    coverage = (
        "above_target"
        if c_cycles["status"] == b_cycles["status"] == "above_target"
        and risk <= maximum_risk
        else "unresolved"
    )
    return {
        "schema_version": 1,
        "comparison_sha256": plan_digest,
        "evidence_sha256": evidence_digest,
        "estimator_recipe": estimator_recipe,
        "campaign_events": {"start": events[0], "stop": events[1]},
        "reference_origin": c["reference_origin"],
        "candidate": c,
        "comparator": b,
        "groups": groups,
        "comparator_minus_candidate_elapsed_s": gain,
        "observed_comparison": observed,
        "conditional_joint_cycle_coverage": {
            "target": c_cycles["target"],
            "maximum_combined_risk": maximum_risk,
            "combined_above_error_bound": risk,
            "status": coverage,
        },
        "comparison_with_cycle_coverage": observed
        if coverage == "above_target"
        else "cycle_coverage_unresolved",
        "conditional_on": [
            "prespecified_comparison_and_reported_estimator_provenance",
            "qualified_thermometry_reference_bands_and_matching_conditions",
            "complete_acquisition_lifecycle_and_calibrated_elapsed_times",
            "fixed_n_iid_cycles_for_population_coverage",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.comparison, args.evidence)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
