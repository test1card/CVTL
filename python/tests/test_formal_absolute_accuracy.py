"""Exercise the fixed-family E1 decision on receipts and independent bands."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_planned_family import freeze, write
from test_formal_reference_watts import make_case

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.absolute_accuracy import audit
    from formal.holdout.assess_family import audit as coverage
    from formal.holdout.reference_watts import BOUNDARIES, build_references


def group(identifier, fraction="3/4"):
    return {
        "id": identifier,
        "operating_regime": "test-regime",
        "window_family": "test-windows",
        "minimum_fraction": fraction,
        "error_limit_W": "1/2",
        "estimator_half_width_limit_W": "3/8",
    }


def row_settings(group_id="contact"):
    return {
        "accuracy_group": group_id,
        "maximum_span_K": 2,
        "reference_half_width_limit_W": 1,
    }


def freeze_accuracy(tmp_path, cycles, refs, change=None, *, groups=None):
    paths = freeze(
        tmp_path,
        [
            (key, status, [row_settings() | row for row in rows])
            for key, status, rows in cycles
        ],
        refs,
        change,
        extra_plan={
            "absolute_accuracy": [group("contact")] if groups is None else groups,
            "reference_origin": "test_only",
        },
    )
    references = json.loads(paths[2].read_bytes())
    write(paths[2], references | {"origin": "test_only"})
    return paths


def replace_quantiles(tmp_path, entry, **updates):
    record = entry["report"]
    path = tmp_path / record["path"]
    report = json.loads(path.read_bytes())
    report["windows"][0].update(updates)
    record["sha256"] = write(path, report)


def test_planned_rank_and_comparable_accuracy_have_distinct_denominators(tmp_path):
    def change(manifest):
        reports = {c["id"]: c for c in manifest["cycles"]}
        replace_quantiles(tmp_path, reports["wide"], q_c_q05_W=0, q_c_q95_W=20)
        replace_quantiles(tmp_path, reports["reversed"], q_c_q50_W=6)
        replace_quantiles(tmp_path, reports["no_point"], q_c_q50_W=None)
        replace_quantiles(tmp_path, reports["no_bound"], q_c_q05_W=None)

    cases = (
        "pass",
        "touch",
        "miss",
        "wide",
        "missing_ref",
        "wide_ref",
        "reversed",
        "no_point",
        "no_bound",
    )
    paths = freeze_accuracy(
        tmp_path,
        [(case, "suitable", [{}]) for case in cases]
        + [("rejected", "rejected", [{}]), ("missing", None, [{}])],
        [
            ("pass", {}, [4, 5]),
            ("touch", {}, [5, 6]),
            ("miss", {}, ["5.000000000000001", 6]),
            ("wide", {}, ["4.75", "4.75"]),
            ("wide_ref", {}, [3, 6]),
            ("rejected", {}, ["4.5", "4.5"]),
            ("no_bound", {}, ["4.5", "4.5"]),
        ],
        change,
    )
    result = audit(*paths)
    (summary,) = result["groups"]
    assert result["reference_origin"] == "test_only"
    assert summary["planned_issue_width_and_accuracy"] == {
        "rows": 11,
        "required_pass": 9,
        "definite_pass": 1,
        "possible_pass": 4,
        "decision": "fail",
    }
    assert summary["point_accuracy_on_comparable_rows"] == {
        "rows": 4,
        "required_pass": 3,
        "definite_pass": 2,
        "possible_pass": 3,
        "decision": "unresolved",
    }
    assert summary["estimates_with_valid_quantiles"] == 6
    assert summary["estimates_within_half_width_limit"] == 5
    scored = {row["cycle"]: row for row in summary["rows"]}
    assert scored["pass"]["absolute_error_W"] == (0, Fraction(1, 2))
    assert scored["pass"]["estimator_half_width_W"] == Fraction(3, 8)
    assert scored["touch"]["status"] == "unresolved"
    assert scored["miss"]["status"] == "fail"
    assert scored["wide"]["reason"] == "estimator_interval_too_wide"
    assert scored["wide"]["point_error_status"] == "pass"
    assert scored["wide_ref"]["reason"] == "reference_interval_too_wide"
    assert scored["missing_ref"]["absolute_error_W"] is None
    assert scored["reversed"]["reason"] == "invalid_quantile_order"
    assert scored["no_point"]["reason"] == "quantiles_unavailable"
    assert scored["no_bound"]["absolute_error_W"] is None
    assert scored["no_bound"]["reason"] == "quantiles_unavailable"
    assert scored["rejected"]["absolute_error_W"] is None
    assert scored["missing"]["reason"] == "no_report"
    shared = {cycle["id"]: cycle for cycle in coverage(*paths)["cycles"]}
    assert shared["pass"]["status"] == "unresolved"
    assert shared["wide"]["status"] == "pass"


@pytest.mark.parametrize(
    "field", ["maximum_span_K", "temperature_band_K", "accuracy_group"]
)
def test_group_cannot_silently_drop_or_mix_planned_rows(tmp_path, field):
    changed = {
        "maximum_span_K": 3,
        "temperature_band_K": [6, 12],
        "accuracy_group": "unused-id",
    }
    paths = freeze_accuracy(
        tmp_path,
        [("a", None, [{}]), ("b", None, [{field: changed[field]}])],
        [],
    )
    with pytest.raises(ValueError, match="mixed target|unknown accuracy group"):
        audit(*paths)


def make_frozen_accuracy_case(tmp_path, **options):
    plan_path, estimates_path, measurements_path = make_case(tmp_path, **options)
    plan = json.loads(plan_path.read_bytes())
    rows = plan["cycles"][0]["rows"]
    plan["absolute_accuracy"] = [
        group(row["target"]) | {"minimum_temperature_fraction": "1/4"} for row in rows
    ]
    for row in rows:
        row["accuracy_group"] = row["target"]
    plan_sha = write(plan_path, plan)
    estimates = json.loads(estimates_path.read_bytes())
    cycle = estimates["cycles"][0]
    journal = cycle["journal_sha256"]
    report_path = tmp_path / "sciml.json"
    report = {
        "schema_version": 1,
        "kind": "cvtl_v2_sciml_offline_report",
        "target_quantity": "q_c",
        "boundary": BOUNDARIES["q_c"],
        "receipt": {
            "journal": {"sha256": journal},
            "passport": {"sha256": "a" * 64},
            "config": {"sha256": "b" * 64},
        },
        "suitability": {"profile": "strict", "overall_status": "suitable"},
        "windows": [
            {
                "a_s": 0,
                "b_s": 10,
                "q_c_q05_W": "-.25",
                "q_c_q50_W": 0,
                "q_c_q95_W": ".5",
                "q_c_minus_B_q05_W": None,
                "q_c_minus_B_q95_W": None,
            }
        ],
    }
    cycle["report"] = {
        "path": report_path.name,
        "sha256": write(report_path, report),
        "passport_sha256": "a" * 64,
        "config_sha256": "b" * 64,
    }
    estimates_sha = write(estimates_path, estimates | {"plan_sha256": plan_sha})
    measurements = json.loads(measurements_path.read_bytes())
    write(
        measurements_path,
        measurements | {"plan_sha256": plan_sha, "estimates_sha256": estimates_sha},
    )
    return (
        plan_path,
        estimates_path,
        measurements_path,
        report_path,
        plan_sha,
        estimates_sha,
    )


def test_cli_consumes_references_from_energy_and_temperature_builder(tmp_path):
    (
        plan_path,
        estimates_path,
        measurements_path,
        report_path,
        plan_sha,
        estimates_sha,
    ) = make_frozen_accuracy_case(tmp_path)
    references = build_references(plan_path, estimates_path, measurements_path)
    assert {row["target"] for row in references["rows"]} == set(BOUNDARIES)
    refs_path = tmp_path / "references.json"
    refs_path.write_text(json.dumps(references, default=str))
    command = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.absolute_accuracy",
        plan_path,
        estimates_path,
        refs_path,
    ]
    output = subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    result = json.loads(output.stdout)
    assert (result["plan_sha256"], result["estimates_sha256"]) == (
        plan_sha,
        estimates_sha,
    )
    groups = {g["target"]: g for g in result["groups"]}
    assert groups["q_c"]["planned_issue_width_and_accuracy"]["decision"] == "pass"
    assert groups["q_c"]["rows"][0]["estimator_half_width_W"] == "3/8"
    for target in ("N", "Q_2"):
        assert groups[target]["planned_issue_width_and_accuracy"]["decision"] == "fail"
        assert groups[target]["point_accuracy_on_comparable_rows"]["rows"] == 0
        assert groups[target]["rows"][0]["reason"] == "target_or_boundary_unavailable"
    report_path.write_bytes(report_path.read_bytes() + b"\n")
    invalid = subprocess.run(command, cwd=ROOT, check=False, capture_output=True)
    assert invalid.returncode == 2
    assert b"SHA-256 mismatch" in invalid.stderr
