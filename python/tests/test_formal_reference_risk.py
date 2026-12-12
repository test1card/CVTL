import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_planned_family import ROW, freeze, write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.assess_family import audit as audit_conditional
    from formal.holdout.reference_risk import audit


ALPHA = Fraction("0.0485")


def fixture(
    root,
    *,
    count=4,
    shared=True,
    released=None,
    scoped=None,
    allowance=".001",
    cap=".0015",
):
    cycles = [f"cycle-{j}" for j in range(count)]
    selected = cycles if released is None else cycles[:released]
    allowed = cycles if scoped is None else cycles[:scoped]
    depends = {cycle: "common" if shared else cycle for cycle in allowed}
    policy_path = root / "policy.json"
    policy_digest = write(
        policy_path,
        {"test_only": "release a reference when its reported width meets the cap"},
    )
    law_path = root / "law.json"
    law_digest = write(
        law_path, {"test_only": "law of this synthetic validation fixture"}
    )
    coverage = {
        "target": "19/20",
        "risk_above": str(ALPHA),
        "risk_below": ".02",
        "reference_risk": cap,
        "reference_risk_scope": {
            "law_id": "test-law",
            "law": {"path": law_path.name, "sha256": law_digest},
            "release_policy": {"path": policy_path.name, "sha256": policy_digest},
            "events": [
                {
                    "id": event,
                    "definition": f"test event {event}",
                    "risk_limit": allowance,
                }
                for event in sorted(set(depends.values()))
            ],
            "rows": [
                ROW | {"cycle": cycle, "events": [event]}
                for cycle, event in depends.items()
            ],
        },
    }
    paths = freeze(
        root,
        [(cycle, "suitable", [{}]) for cycle in cycles],
        [(cycle, {}, [4.5, 4.5]) for cycle in selected],
        extra_plan={"coverage": coverage, "reference_origin": "test_only"},
    )
    references = json.loads(paths[2].read_bytes())
    references_sha = write(paths[2], references | {"origin": "test_only"})
    claim_path = root / "joint-guarantee.json"
    source = {
        "path": claim_path.name,
        "sha256": write(
            claim_path, {"test_only": "exact joint guarantee used in this fixture"}
        ),
    }
    evidence_path = root / "evidence.json"
    write(
        evidence_path,
        {
            "schema_version": 1,
            "plan_sha256": references["plan_sha256"],
            "estimates_sha256": references["estimates_sha256"],
            "references_sha256": references_sha,
            "origin": "test_only",
            "law_id": "test-law",
            "law_sha256": law_digest,
            "release_policy_sha256": policy_digest,
            "events": [
                {
                    "id": event,
                    "scope": "joint_for_all_assigned_rows",
                    "upper_failure_probability": allowance,
                    "evidence_id": f"test-qualified-{event}",
                    "source": source,
                }
                for event in sorted(set(depends.values()))
            ],
            "release_implication": {
                "scope": "all_permitted_releases",
                "evidence_id": "test-qualified-policy",
                "source": source,
            },
        },
    )
    return (*paths, evidence_path)


def test_shared_joint_event_is_charged_once_for_fixed_cycle_decision(tmp_path):
    paths = fixture(tmp_path, count=59)
    report = audit(*paths)
    assert (
        report["conditional_assessment"]
        == audit_conditional(*paths[:3])["conditional_assessment"]
    )
    assert report["conditional_assessment"]["definite_pass"] == 59
    assert report["conditional_assessment"]["above_null_tail"] == Fraction(19, 20) ** 59
    assert report["conditional_assessment"]["status"] == "above_target"
    risk = report["reference_risk_evidence"]
    assert risk["status"] == "budget_supported"
    assert risk["events_assigned_to_released_rows"] == ["common"]
    assert risk["supported_reference_risk_upper"] == Fraction(".001")
    assert risk["decision_bounds_given_cycle_law"] == {
        "above_error_bound": Fraction(".0495"),
        "below_error_bound": Fraction(".021"),
        "both_directions_error_bound": Fraction(".0695"),
    }


def test_selection_does_not_remove_frozen_events_or_replace_their_allowances(tmp_path):
    paths = fixture(tmp_path, count=2, shared=False, released=1)
    receipt = json.loads(paths[3].read_bytes())
    for event in receipt["events"]:
        event["upper_failure_probability"] = ".0005"
    write(paths[3], receipt)
    risk = audit(*paths)["reference_risk_evidence"]
    assert risk["status"] == "budget_exceeded"
    assert risk["allocated_sum"] == Fraction(".002")
    assert risk["events_assigned_to_released_rows"] == ["cycle-0"]
    assert risk["permitted_reference_row_count"] == 2
    assert risk["missing_event_evidence"] == []
    assert risk["supported_reference_risk_upper"] is None


def test_withheld_event_evidence_is_still_required_with_adaptive_release(tmp_path):
    paths = fixture(tmp_path, count=2, shared=False, released=1, cap=".002")
    receipt = json.loads(paths[3].read_bytes())
    receipt["events"].pop()
    write(paths[3], receipt)
    risk = audit(*paths)["reference_risk_evidence"]
    assert risk["status"] == "evidence_incomplete"
    assert risk["planned_budget_fits"]
    assert risk["missing_event_evidence"] == ["cycle-1"]
    assert risk["supported_reference_risk_upper"] is None


@pytest.mark.parametrize("cap", ["0", ".001"])
def test_zero_and_equality_need_explicit_joint_evidence(tmp_path, cap):
    paths = fixture(tmp_path, allowance=cap, cap=cap)
    unverified = audit(*paths[:3])["reference_risk_evidence"]
    assert unverified["status"] == "evidence_incomplete"
    assert unverified["supported_reference_risk_upper"] is None
    verified = audit(*paths)["reference_risk_evidence"]
    assert verified["status"] == "budget_supported"
    assert verified["supported_reference_risk_upper"] == Fraction(cap)


def test_empty_release_is_not_an_empirical_reference_claim(tmp_path):
    paths = fixture(tmp_path, released=0)
    risk = audit(*paths)["reference_risk_evidence"]
    assert risk["status"] == "no_released_references"
    assert risk["supported_reference_risk_upper"] is None
    assert risk["events_assigned_to_released_rows"] == []


def test_joint_event_alone_does_not_establish_the_release_implication(tmp_path):
    paths = fixture(tmp_path)
    receipt = json.loads(paths[3].read_bytes())
    receipt.pop("release_implication")
    write(paths[3], receipt)
    risk = audit(*paths)["reference_risk_evidence"]
    assert risk["missing_event_evidence"] == []
    assert risk["release_implication"] is None
    assert risk["status"] == "evidence_incomplete"
    assert "decision_bounds_given_cycle_law" not in risk


def test_no_frozen_scope_preserves_the_original_conditional_assessment(tmp_path):
    paths = freeze(
        tmp_path, [("single", "suitable", [{}])], [("single", {}, [4.5, 4.5])]
    )
    combined = audit(*paths)
    assert combined.pop("reference_risk_evidence") == {
        "status": "scope_not_frozen",
        "declared_reference_risk": Fraction(".01"),
        "released_reference_count": 1,
        "supported_reference_risk_upper": None,
    }
    assert combined == audit_conditional(*paths)


def test_release_outside_frozen_event_scope_is_rejected(tmp_path):
    paths = fixture(tmp_path, count=2, scoped=1)
    with pytest.raises(ValueError, match="released reference row is outside"):
        audit(*paths)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("wrong_law", "frozen law, policy or data"),
        ("changed_law", "SHA-256 mismatch"),
        ("changed_policy", "SHA-256 mismatch"),
        ("different_release", "frozen law, policy or data"),
        ("wrong_origin", "frozen law, policy or data"),
        ("marginal", "joint scope"),
        ("unallocated", "not allocated"),
        ("duplicate", "duplicate key"),
        ("not_adaptive", "every permitted release"),
        ("stale_source", "SHA-256 mismatch"),
    ],
)
def test_rejects_mismatched_guarantee_provenance(tmp_path, defect, message):
    paths = fixture(tmp_path)
    receipt = json.loads(paths[3].read_bytes())
    if defect == "wrong_law":
        receipt["law_id"] = "other-law"
    elif defect == "changed_law":
        (tmp_path / "law.json").write_text("{}")
    elif defect == "changed_policy":
        (tmp_path / "policy.json").write_text("{}")
    elif defect == "different_release":
        references = json.loads(paths[2].read_bytes())
        references["rows"][0]["interval_W"] = [4.5, 4.6]
        write(paths[2], references)
    elif defect == "wrong_origin":
        receipt["origin"] = "physical"
    elif defect == "marginal":
        receipt["events"][0]["scope"] = "marginal"
    elif defect == "unallocated":
        receipt["events"][0]["id"] = "new-event"
    elif defect == "duplicate":
        receipt["events"].append(receipt["events"][0])
    elif defect == "not_adaptive":
        receipt["release_implication"]["scope"] = "observed_releases_only"
    else:
        (tmp_path / "joint-guarantee.json").write_text("{}")
    write(paths[3], receipt)
    with pytest.raises(ValueError, match=message):
        audit(*paths)


def test_cli_reports_a_qualified_bound_that_is_too_loose(tmp_path):
    paths = fixture(tmp_path)
    receipt = json.loads(paths[3].read_bytes())
    receipt["events"][0]["upper_failure_probability"] = ".0011"
    write(paths[3], receipt)
    result = json.loads(
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "formal.holdout.reference_risk",
                *paths[:3],
                "--evidence",
                paths[3],
            ],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
    )
    risk = result["reference_risk_evidence"]
    assert risk["status"] == "evidence_incomplete"
    assert risk["event_bounds_above_allocations"] == ["common"]
    assert risk["supported_reference_risk_upper"] is None
