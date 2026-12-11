"""Bound the fastest full programme in a frozen menu with incomplete evidence."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from formal.holdout.assess_family import digest_text, keyed, name, rational, read
from formal.holdout.programme_comparison import timings

PHASES = {
    "preparation",
    "cooldown",
    "stabilization",
    "calibration",
    "measurement",
    "recovery",
}


def verify_artifact(base, descriptor):
    path = name(descriptor["path"])
    expected = digest_text(descriptor["sha256"])
    if hashlib.sha256((base / path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return {"path": path, "sha256": expected}


def read_menu(path):
    plan, digest = read(path)
    if plan["origin"] not in {"physical", "test_only"}:
        raise ValueError("unknown menu origin")
    if plan["time_basis"] not in {"prospective_programmes", "recorded_campaigns"}:
        raise ValueError("unknown duration basis")
    timing = plan["full_time_scope"]
    if name(timing["start_event"]) == name(timing["end_event"]):
        raise ValueError("full time needs distinct start and end events")
    phases = keyed(timing["includes"], name)
    if not PHASES <= phases.keys():
        raise ValueError("full time scope omits an experimental phase")
    criteria = keyed(plan["criteria"], lambda item: name(item["id"]))
    programmes = keyed(plan["programmes"], lambda item: name(item["id"]))
    if not criteria or not programmes:
        raise ValueError("freeze at least one criterion and one programme")
    for requirement in criteria.values():
        name(requirement["requirement"])
    for programme in programmes.values():
        if type(programme["repeats"]) is not int or programme["repeats"] < 1:
            raise ValueError("programme repeat count must be a positive integer")
        if not isinstance(programme["design"], dict) or not programme["design"]:
            raise ValueError("freeze the design for each programme")
        if plan["time_basis"] == "recorded_campaigns":
            digest_text(programme["design"]["campaign_plan_sha256"])
    if plan["time_basis"] == "recorded_campaigns":
        keyed(
            programmes.values(),
            lambda programme: name(programme["design"]["campaign_id"]),
        )
    return plan, digest, criteria, programmes


def read_criterion(base, identifier, record):
    if record is None:
        return {"id": identifier, "status": "unresolved", "reason": "evidence_missing"}
    status = record["status"]
    if status not in {"met", "violated", "unresolved"}:
        raise ValueError(f"{identifier}: invalid qualification status")
    reason = name(record["reason"])
    artifact = record.get("evidence")
    if status != "unresolved" and artifact is None:
        raise ValueError(
            f"{identifier}: a decisive qualification needs supporting evidence"
        )
    return {
        "id": identifier,
        "status": status,
        "reason": reason,
        "evidence": None if artifact is None else verify_artifact(base, artifact),
    }


def read_duration(base, record, programme, plan):
    if record is None:
        lower = upper = evidence = None
    elif plan["time_basis"] == "recorded_campaigns":
        if {"lower_s", "upper_s"} & record.keys():
            raise ValueError("recorded duration comes from a clock receipt")
        scope = plan["full_time_scope"]
        design = programme["design"]
        descriptor = record["campaign_estimates"]
        estimates, estimate_digest = read(
            base / name(descriptor["path"]), digest_text(descriptor["sha256"])
        )
        if estimates["plan_sha256"] != design["campaign_plan_sha256"]:
            raise ValueError("recorded campaign estimate freeze binds a different plan")
        evidence = timings(
            base,
            record["clock_receipt"],
            design["campaign_id"],
            {
                "plan_sha256": design["campaign_plan_sha256"],
                "estimates_sha256": estimate_digest,
            },
            (scope["start_event"], scope["end_event"]),
        )
        lower, upper = evidence["elapsed_s"] or (None, None)
    else:
        if "clock_receipt" in record:
            raise ValueError(
                "a recorded campaign duration is not a prospective interval"
            )
        lower, upper = (
            rational(value) if value is not None else None
            for value in (record["lower_s"], record["upper_s"])
        )
        if any(value is not None and value < 0 for value in (lower, upper)):
            raise ValueError("full duration bounds must be nonnegative")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("full duration bounds are inverted")
        evidence = verify_artifact(base, record["evidence"])
    return {
        "certified_interval_s": (lower, upper),
        "comparison_lower_s": Fraction(0) if lower is None else lower,
        "lower_source": "nonnegative_full_duration" if lower is None else "evidence",
        "evidence": evidence,
    }


def assess_programme(base, programme, descriptor, bindings, criteria, plan):
    identifier = programme["id"]
    receipt_base = base
    if descriptor is None:
        receipt, digest = {}, None
    else:
        receipt_path = base / name(descriptor["path"])
        receipt_base = receipt_path.parent
        receipt, digest = read(receipt_path, digest_text(descriptor["sha256"]))
        expected = bindings | {"programme_id": identifier}
        if any(receipt[key] != value for key, value in expected.items()):
            raise ValueError(
                f"{identifier}: receipt scope differs from the frozen programme"
            )
    claims = keyed(receipt.get("criteria", []), lambda claim: name(claim["id"]))
    if claims.keys() - criteria.keys():
        raise ValueError(f"{identifier}: criterion not in frozen scope")
    outcomes = [read_criterion(receipt_base, key, claims.get(key)) for key in criteria]
    states = {outcome["status"] for outcome in outcomes}
    if "violated" in states:
        status = "excluded"
    elif states == {"met"}:
        status = "confirmed"
    else:
        status = "unresolved"
    return {
        "id": identifier,
        "repeats": programme["repeats"],
        "status": status,
        "criteria": outcomes,
        "receipt_sha256": digest,
        "full_duration": read_duration(
            receipt_base, receipt.get("full_duration"), programme, plan
        ),
    }


def summarize(rows):
    possible = [row for row in rows if row["status"] != "excluded"]
    confirmed = [row for row in possible if row["status"] == "confirmed"]
    timed = [
        row
        for row in confirmed
        if row["full_duration"]["certified_interval_s"][1] is not None
    ]
    best_lower = min(
        (row["full_duration"]["comparison_lower_s"] for row in possible), default=None
    )
    best_upper = min(
        (row["full_duration"]["certified_interval_s"][1] for row in timed), default=None
    )
    comparisons = []
    weak_winners, strict_winners = [], []
    for candidate in timed:
        upper = candidate["full_duration"]["certified_interval_s"][1]
        faster, tied_floor = [], []
        for rival in possible:
            if rival["id"] == candidate["id"]:
                continue
            lower = rival["full_duration"]["comparison_lower_s"]
            if lower < upper:
                faster.append(rival["id"])
            elif lower == upper:
                tied_floor.append(rival["id"])
        comparisons.append(
            {
                "programme_id": candidate["id"],
                "upper_s": upper,
                "rivals_with_lower_floor": faster,
                "rivals_with_equal_floor": tied_floor,
            }
        )
        if not faster:
            weak_winners.append(candidate["id"])
            if not tied_floor:
                strict_winners.append(candidate["id"])
    if not timed and len(possible) == len(confirmed) == 1:
        weak_winners.append(confirmed[0]["id"])
        strict_winners.append(confirmed[0]["id"])
    if confirmed:
        existence = "confirmed"
    elif possible:
        existence = "unresolved"
    else:
        existence = "excluded_for_entire_menu"
    return {
        "feasible_existence": existence,
        "possible_programmes": [row["id"] for row in possible],
        "confirmed_programmes": [row["id"] for row in confirmed],
        "minimum_full_duration_s": (best_lower, best_upper),
        "upper_bound_witnesses": [
            row["id"]
            for row in timed
            if row["full_duration"]["certified_interval_s"][1] == best_upper
        ],
        "certified_minimizers": weak_winners,
        "certified_unique_minimizers": strict_winners,
        "time_comparisons": comparisons,
    }


def audit(menu_path, evidence_path):
    plan, digest, criteria, programmes = read_menu(menu_path)
    evidence, evidence_digest = read(evidence_path)
    bindings = {
        "menu_sha256": digest,
        "origin": plan["origin"],
        "time_basis": plan["time_basis"],
    }
    if any(evidence[key] != value for key, value in bindings.items()):
        raise ValueError("evidence scope differs from the frozen menu")
    receipts = keyed(evidence["programmes"], lambda item: name(item["id"]))
    if receipts.keys() - programmes.keys():
        raise ValueError("evidence includes a programme outside the frozen menu")
    rows = [
        assess_programme(
            evidence_path.parent,
            programme,
            receipts[identifier]["receipt"] if identifier in receipts else None,
            bindings,
            criteria,
            plan,
        )
        for identifier, programme in programmes.items()
    ]
    return {
        "schema_version": 1,
        **bindings,
        "evidence_sha256": evidence_digest,
        "full_time_scope": plan["full_time_scope"],
        "criteria": plan["criteria"],
        "conditional_on": [
            "frozen_menu_complete_for_the_claimed_comparison",
            "common_scientific_requirements_and_qualified_eligibility_decisions",
            "simultaneously_valid_full_duration_bounds",
        ],
        "programmes": rows,
        **summarize(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("menu", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.menu, args.evidence)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
