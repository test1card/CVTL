"""Verify the frozen joint reference-risk budget and its evidence."""

import argparse
import hashlib
import json
from pathlib import Path

from formal.holdout.assess_family import (
    Row,
    audit_frozen,
    digest_text,
    keyed,
    name,
    rational,
    read,
    read_frozen_family,
)


def probability(value):
    p = rational(value)
    if not 0 <= p <= 1:
        raise ValueError("reference-risk probabilities must be in [0, 1]")
    return p


def checked_artifact(base, descriptor):
    path = name(descriptor["path"])
    declared = digest_text(descriptor["sha256"])
    with (base / path).open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != declared:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return {"path": path, "sha256": declared}


def read_scope(frozen, descriptor, base):
    law_id = name(descriptor["law_id"])
    law = checked_artifact(base, descriptor["law"])
    policy = checked_artifact(base, descriptor["release_policy"])
    events = keyed(descriptor["events"], lambda entry: name(entry["id"]))
    allowances = {
        event: probability(entry["risk_limit"]) for event, entry in events.items()
    }
    for entry in events.values():
        name(entry["definition"])
    assignments = keyed(
        descriptor["rows"], lambda row: (name(row["cycle"]), Row.read(row))
    )
    planned = {(cycle, row) for cycle, rows in frozen.families.items() for row in rows}
    if assignments.keys() - planned:
        raise ValueError("reference-risk scope contains a row outside the frozen plan")
    if frozen.references.keys() - assignments.keys():
        raise ValueError("released reference row is outside the frozen risk scope")
    dependencies = {}
    for row, item in assignments.items():
        used = keyed(item["events"], name).keys()
        if not used or not used <= allowances.keys():
            raise ValueError("each scoped row needs declared qualification events")
        dependencies[row] = set(used)
    used = set().union(*dependencies.values())
    if not used or used != allowances.keys():
        raise ValueError(
            "freeze the nonempty set of events used by permitted references"
        )
    return law_id, law, policy, allowances, dependencies


def read_evidence(path, bindings, allowances):
    receipt, digest = read(path)
    if any(receipt[key] != value for key, value in bindings.items()):
        raise ValueError(
            "reference-risk receipt differs from the frozen law, policy or data"
        )
    supplied = keyed(receipt["events"], lambda item: name(item["id"]))
    if supplied.keys() - allowances.keys():
        raise ValueError(
            "qualification event was not allocated in the frozen risk scope"
        )
    events = {}
    for identifier, claim in supplied.items():
        if claim["scope"] != "joint_for_all_assigned_rows":
            raise ValueError(
                f"{identifier}: reference event needs joint scope over all assigned rows"
            )
        events[identifier] = {
            "upper_failure_probability": probability(
                claim["upper_failure_probability"]
            ),
            "evidence_id": name(claim["evidence_id"]),
            "source": checked_artifact(path.parent, claim["source"]),
        }
    implication = receipt.get("release_implication")
    if implication is not None:
        if implication["scope"] != "all_permitted_releases":
            raise ValueError("release implication must cover every permitted release")
        implication = {
            "scope": implication["scope"],
            "evidence_id": name(implication["evidence_id"]),
            "source": checked_artifact(path.parent, implication["source"]),
        }
    return digest, events, implication


def verify_risk(frozen, plan_path, evidence_path=None):
    coverage = frozen.plan["coverage"]
    cap = probability(coverage["reference_risk"])
    descriptor = coverage.get("reference_risk_scope")
    released = set(frozen.references)
    result = {
        "declared_reference_risk": cap,
        "released_reference_count": len(released),
        "supported_reference_risk_upper": None,
    }
    if descriptor is None:
        if evidence_path is not None:
            raise ValueError(
                "reference-risk evidence requires a scope in the frozen plan"
            )
        return result | {"status": "scope_not_frozen"}

    origin = frozen.plan["reference_origin"]
    if origin not in {"physical", "test_only"}:
        raise ValueError("unknown planned reference origin")
    law_id, law, policy, allocations, uses = read_scope(
        frozen, descriptor, plan_path.parent
    )
    released_events = set().union(*(uses[row] for row in released))
    bindings = {
        key: frozen.receipt[key]
        for key in ("plan_sha256", "estimates_sha256", "references_sha256")
    } | {
        "origin": origin,
        "law_id": law_id,
        "law_sha256": law["sha256"],
        "release_policy_sha256": policy["sha256"],
    }
    digest, qualified, implication = (
        (None, {}, None)
        if evidence_path is None
        else read_evidence(evidence_path, bindings, allocations)
    )
    missing = sorted(allocations.keys() - qualified.keys())
    insufficient = sorted(
        event
        for event, claim in qualified.items()
        if claim["upper_failure_probability"] > allocations[event]
    )
    allocated = sum(allocations.values())
    envelope_upper = min(1, allocated)
    status = "budget_supported"
    if not released:
        status = "no_released_references"
    elif envelope_upper > cap:
        status = "budget_exceeded"
    elif missing or insufficient or implication is None:
        status = "evidence_incomplete"
    result.update(
        status=status,
        origin=origin,
        law_id=law_id,
        law=law,
        release_policy=policy,
        evidence_sha256=digest,
        allocated_sum=allocated,
        fixed_envelope_upper=envelope_upper,
        planned_budget_fits=envelope_upper <= cap,
        allocated_event_limits=allocations,
        events_assigned_to_released_rows=sorted(released_events),
        event_evidence=qualified,
        missing_event_evidence=missing,
        event_bounds_above_allocations=insufficient,
        release_implication=implication,
        permitted_reference_row_count=len(uses),
        conditional_on=[
            "frozen_release_policy_covers_all_possible_releases",
            "qualified_joint_event_bounds_under_the_declared_law",
            "event_success_implies_validity_of_each_released_reference",
        ],
    )
    if status == "budget_supported":
        above = probability(coverage["risk_above"])
        below = probability(coverage["risk_below"])
        result.update(
            supported_reference_risk_upper=envelope_upper,
            decision_bounds_given_cycle_law={
                "above_error_bound": min(1, above + envelope_upper),
                "below_error_bound": min(1, below + envelope_upper),
                "both_directions_error_bound": min(1, above + below + envelope_upper),
            },
        )
    return result


def audit(plan_path, estimates_path, references_path, evidence_path=None):
    frozen = read_frozen_family(plan_path, estimates_path, references_path)
    assessment = audit_frozen(frozen, estimates_path)
    return assessment | {
        "reference_risk_evidence": verify_risk(frozen, plan_path, evidence_path)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "estimates", "references"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.plan, args.estimates, args.references, args.evidence)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
