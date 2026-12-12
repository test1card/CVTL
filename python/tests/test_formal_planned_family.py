"""Verify the frozen report to cycle-count bridge against representative families."""

import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.assess_family import audit
    from formal.holdout.paired_accuracy import compare, paired_bounds


ROW = {
    "target": "q_c",
    "boundary": "object_to_stage2",
    "temperature_band_K": [4, 12],
    "window_s": [0, 60],
}


def write(path, content):
    raw = json.dumps(content).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def freeze(tmp_path, cycles, refs, change=None, *, extra_plan=None):
    plan = {
        "schema_version": 1,
        "temperature_coordinate": "stage2_k",
        "suitability_profile": "strict",
        "coverage": {
            "target": "19/20",
            "risk_above": ".05",
            "risk_below": ".05",
            "reference_risk": ".01",
        },
        "cycles": [
            {"id": key, "rows": [ROW | row for row in rows]} for key, _, rows in cycles
        ],
    }
    plan.update(extra_plan or {})
    plan_path = tmp_path / "plan.json"
    plan_sha = write(plan_path, plan)
    manifest = {"schema_version": 1, "plan_sha256": plan_sha, "cycles": []}
    for index, (key, status, _) in enumerate(cycles):
        record = {"id": key, "journal_sha256": None, "report": None}
        manifest["cycles"].append(record)
        if status is None:
            continue
        journal = hashlib.sha256(key.encode()).hexdigest()
        report = {
            "schema_version": 1,
            "kind": "cvtl_v2_sciml_offline_report",
            "target_quantity": "q_c",
            "boundary": "object_to_stage2",
            "receipt": {
                "journal": {"sha256": journal},
                "passport": {"sha256": "a" * 64},
                "config": {"sha256": "b" * 64},
            },
            "suitability": {"profile": "strict", "overall_status": status},
            "windows": [
                {
                    "a_s": 0.0,
                    "b_s": 60.0,
                    "q_c_q05_W": 4.25,
                    "q_c_q50_W": 4.5,
                    "q_c_q95_W": 5,
                    "q_c_minus_B_q05_W": 3.5,
                    "q_c_minus_B_q95_W": 4,
                }
            ],
        }
        path = tmp_path / f"report{index}.json"
        record["journal_sha256"] = journal
        record["report"] = {
            "path": path.name,
            "sha256": write(path, report),
            "passport_sha256": "a" * 64,
            "config_sha256": "b" * 64,
        }
    if change:
        change(manifest)
    estimates_path = tmp_path / "estimates.json"
    estimates_sha = write(estimates_path, manifest)
    reference_path = tmp_path / "references.json"
    write(
        reference_path,
        {
            "schema_version": 1,
            "plan_sha256": plan_sha,
            "estimates_sha256": estimates_sha,
            "rows": [
                ROW | fields | {"cycle": key, "interval_W": bounds}
                for key, fields, bounds in refs
            ],
        },
    )
    return plan_path, estimates_path, reference_path


def test_closed_bands_availability_and_complete_denominator(tmp_path):
    manifest = freeze(
        tmp_path,
        [
            ("hit", "suitable", [{}]),
            ("touch", "suitable", [{}]),
            ("disjoint", "suitable", [{}]),
            ("rejected", "rejected", [{}]),
            ("diagnostic", "diagnostic_only", [{}]),
            ("missing_report", None, [{}]),
            ("missing_ref", "suitable", [{}]),
            ("mixed", "suitable", [{}, {"target": "N"}]),
            ("wrong_boundary", "suitable", [{"boundary": "other"}]),
            ("adjacent_time", "suitable", [{"window_s": [0, "60.00000000000001"]}]),
        ],
        [
            ("hit", {}, [5, 5]),
            ("touch", {}, [5, 6]),
            ("disjoint", {}, ["5.000000000000001", 6]),
            ("rejected", {}, [4.5, 4.5]),
            ("diagnostic", {}, [4.5, 4.5]),
        ],
    )
    result = audit(*manifest)
    assert result["definite_fail"] == 7
    counts = result["conditional_assessment"]
    assert (
        counts["planned_cycles"],
        counts["definite_pass"],
        counts["possible_pass"],
    ) == (
        10,
        1,
        3,
    )
    assert counts["unresolved"] == 2
    states = {c["id"]: c for c in result["cycles"]}
    assert states["rejected"]["rows"][0]["estimate_W"] is None
    assert states["diagnostic"]["rows"][0]["reason"] == "report_diagnostic_only"
    assert states["touch"]["status"] == "unresolved"
    assert states["mixed"]["rows"][0]["status"] == "unresolved"
    assert states["mixed"]["status"] == "fail"
    assert states["mixed"]["rows"][1]["reason"] == "target_or_boundary_unavailable"
    assert (
        states["wrong_boundary"]["rows"][0]["reason"]
        == "target_or_boundary_unavailable"
    )
    assert states["adjacent_time"]["rows"][0]["reason"] == "window_unavailable"


def test_cli_checks_content_binding_before_scoring(tmp_path):
    paths = freeze(tmp_path, [("x", "suitable", [{}])], [("x", {}, [4.5, 4.5])])
    command = [sys.executable, "-B", "-m", "formal.holdout.assess_family", *paths]
    output = subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    assert json.loads(output.stdout)["conditional_assessment"]["definite_pass"] == 1

    report = tmp_path / "report0.json"
    report.write_bytes(report.read_bytes() + b"\n")
    failed = subprocess.run(command, cwd=ROOT, check=False, capture_output=True)
    assert failed.returncode == 2
    assert b"SHA-256 mismatch" in failed.stderr
    paths[1].write_bytes(paths[1].read_bytes() + b"\n")
    with pytest.raises(ValueError, match="bindings disagree"):
        audit(*paths)


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("swap", "receipt disagrees"),
        ("duplicate_journal", "more than one planned cycle"),
        ("missing_cycle", "each named planned cycle"),
    ],
)
def test_manifest_must_bind_one_record_to_each_cycle(tmp_path, damage, reason):
    def change(manifest):
        a, b = manifest["cycles"]
        if damage == "swap":
            a["report"], b["report"] = b["report"], a["report"]
        elif damage == "duplicate_journal":
            b["journal_sha256"] = a["journal_sha256"]
        else:
            manifest["cycles"].pop()

    paths = freeze(
        tmp_path, [("a", "suitable", [{}]), ("b", "suitable", [{}])], [], change
    )
    with pytest.raises(ValueError, match=reason):
        audit(*paths)


@pytest.mark.parametrize(
    ("rows", "refs", "reason"),
    [
        ([], [], "empty required family"),
        ([{}, {"temperature_band_K": [8, 12]}], [], "duplicate key"),
        ([{}], [("a", {}, [4, 5]), ("a", {}, [4, 5])], "duplicate key"),
        ([{}], [("a", {"temperature_band_K": [5, 12]}, [4, 5])], "does not match"),
        ([{}], [("a", {}, [5, 4])], "invalid interval"),
    ],
)
def test_invalid_family_or_reference_cannot_disappear(tmp_path, rows, refs, reason):
    paths = freeze(tmp_path, [("a", "rejected", rows)], refs)
    with pytest.raises(ValueError, match=reason):
        audit(*paths)


@pytest.mark.parametrize("duplicate", [True, False])
def test_report_window_validation_and_explicit_null_interval(tmp_path, duplicate):
    def change(manifest):
        record = manifest["cycles"][0]["report"]
        path = tmp_path / record["path"]
        document = json.loads(path.read_bytes())
        window = document["windows"][0]
        if duplicate:
            document["windows"].append(window | {"b_s": "60"})
        else:
            window["q_c_q95_W"] = None
        record["sha256"] = write(path, document)

    paths = freeze(tmp_path, [("x", "suitable", [{}])], [], change)
    if duplicate:
        with pytest.raises(ValueError, match="duplicate key"):
            audit(*paths)
    else:
        result = audit(*paths)
        assert result["cycles"][0]["rows"][0]["reason"] == "interval_unavailable"
        assert result["definite_fail"] == 1


@pytest.mark.parametrize(
    ("a", "b", "ref", "bounds"),
    [
        (6, 4, (0, 3), (2, 2)),
        (4, 6, (0, 3), (-2, -2)),
        (4, 6, (0, 9), (-2, 2)),
        (4, 6, (5, 6), (0, 2)),
        (4, 6, (5, 5), (0, 0)),
        (4, 4, (0, 9), (0, 0)),
    ],
)
def test_shared_reference_sharp_difference(a, b, ref, bounds):
    assert paired_bounds(a, b, ref) == bounds


def paired_freeze(tmp_path, minimum, *, wrong_passport=False):
    rows = [
        {},
        {"window_s": [60, 120]},
        {"window_s": [120, 180]},
        {"window_s": [180, 240]},
        {"window_s": [240, 300]},
    ]

    def attach_baseline(manifest):
        entry = manifest["cycles"][0]
        sciml_path = tmp_path / entry["report"]["path"]
        report = json.loads(sciml_path.read_bytes())
        initial = report["windows"][0]
        report["windows"].extend(
            initial | {"a_s": a, "b_s": b} for a, b in ((60, 120), (180, 240))
        )
        entry["report"]["sha256"] = write(sciml_path, report)
        passport = ("d" if wrong_passport else "a") * 64
        receipt = {
            "schema_version": 1,
            "boundary": "object_to_stage2",
            "formula": "(E_h_J+E_B_J-delta_H_object_J)/L_s",
            "mode": "offline",
            "source_format": "journal",
            "input_sha256": {
                "journal": entry["journal_sha256"],
                "passport": passport,
            },
            "code_sha256": "e" * 64,
            "rows": 4,
            "determined": 3,
            "not_determined": 1,
        }
        windows = [
            {
                "a_s": a,
                "b_s": a + 60,
                "qc_W": point,
                "reasons": ["missing_energy_input"] if point is None else [],
                "protocol": "offline",
                "status": "not_determined" if point is None else "conditional_estimate",
            }
            for a, point in ((0, 6), (120, 0), (180, 4), (240, None))
        ]
        entry["baseline"] = {
            "receipt_path": "base-receipt.json",
            "receipt_sha256": write(tmp_path / "base-receipt.json", receipt),
            "windows_path": "base-windows.json",
            "windows_sha256": write(tmp_path / "base-windows.json", windows),
            "passport_sha256": passport,
        }

    return freeze(
        tmp_path,
        [("paired", "suitable", rows)],
        [("paired", rows[0], [3, 4]), ("paired", rows[2], [4, 5])],
        attach_baseline,
        extra_plan={
            "paired_accuracy": {
                "minimum_paired_fraction": minimum,
                "minimum_gain_W": ".5",
            },
        },
    )


@pytest.mark.parametrize(
    ("required", "decision"),
    [("1/5", "sciml_lower_error"), ("1/4", "insufficient_support")],
)
def test_paired_uses_planned_denominator_and_common_reference(
    tmp_path, required, decision
):
    result = compare(*paired_freeze(tmp_path, required))
    (summary,) = result["by_temperature_band"]
    assert summary == {
        "temperature_band_K": (4, 12),
        "planned": 5,
        "both": 2,
        "sciml_only": 1,
        "contact_flow_only": 1,
        "neither": 1,
        "references_available": 2,
        "paired_with_reference": 1,
        "mean_absolute_error_difference_W": (Fraction(-3, 2), Fraction(-3, 2)),
        "decision_on_common_support": decision,
    }
    rows = result["cycles"][0]["rows"]
    assert rows[-1]["contact_flow_reasons"] == ["missing_energy_input"]
    assert rows[-1]["sciml_unavailable_reason"] == "window_unavailable"


def test_paired_requires_same_validated_passport(tmp_path):
    paths = paired_freeze(tmp_path, "1/5", wrong_passport=True)
    with pytest.raises(ValueError, match="different passports"):
        compare(*paths)


def test_paired_cli_refuses_changed_contact_flow_windows(tmp_path):
    paths = paired_freeze(tmp_path, "1/5")
    command = [sys.executable, "-B", "-m", "formal.holdout.paired_accuracy", *paths]
    output = subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    assert (
        json.loads(output.stdout)["by_temperature_band"][0]["paired_with_reference"]
        == 1
    )
    with (tmp_path / "base-windows.json").open("ab") as stream:
        stream.write(b"\n")
    failed = subprocess.run(command, cwd=ROOT, check=False, capture_output=True)
    assert failed.returncode == 2
    assert b"SHA-256 mismatch" in failed.stderr
