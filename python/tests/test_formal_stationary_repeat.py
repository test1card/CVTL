"""Check the stationary repeat audit using frozen windows and qualified bands."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_planned_family import write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.stationary_repeat import audit, audit_archive


def thermometer(base, coordinate, suffix, temperature, window, band, span, journal):
    path = base / f"thermometer-{coordinate}-{suffix}.json"
    digest = write(
        path,
        {
            "schema_version": 1,
            "temperature_coordinate": coordinate,
            "rate_domain_s": window,
            "rate_bound_K_per_s": 0,
            "journal_sha256": journal,
            "samples": [
                {
                    "time_s": window[0],
                    "temperature_K": temperature,
                    "reading_error_K": 0,
                    "aperture_support_offsets_s": [0, 0],
                    "aperture_first_abs_moment_upper_s": 0,
                    "timestamp_error_s": 0,
                }
            ],
            "windows": [
                {"window_s": window, "temperature_band_K": band, "maximum_span_K": span}
            ],
        },
    )
    return {
        "path": path.name,
        "sha256": digest,
        "source_journal_sha256": journal,
        "temperature_coordinate": coordinate,
    }


def fixture(
    base,
    *,
    missing=False,
    power_mismatch=False,
    missing_q2=False,
    foreign_source=False,
    negative=False,
    capacity_curve=False,
):
    passport_path = base / "passport.json"
    passport = write(passport_path, {"schema_version": 1, "temperatures": {"T2": "T2"}})
    journal = write(
        base / "normalized-journal.json", {"schema_version": 1, "run_id": "repeat-test"}
    )
    plan_path = base / "plan.json"
    plan = write(
        plan_path,
        {
            "schema_version": 1,
            "origin": "test_only",
            "run_id": "repeat-test",
            "passport_sha256": passport,
            "selection_rule_id": "preplanned-forward-return",
            "operating_regime": "test-regime",
            "temperature_coordinate": "T2",
            "temperature_band_K": [8, 12],
            "maximum_span_K": 1,
            "condition_tolerances": {"T1_K": ".25", "vacuum_Pa": ".00001"},
            "Q2": {"reference_regime": "test-reference", "maximum_slope_W_per_K": ".5"},
            "pairs": [
                {
                    "id": "5p2-up-down",
                    "before": "up",
                    "after": "down",
                    "nominal_applied_power_W": 0 if negative else "5.2",
                    "nominal_tolerance_W": ".02" if negative else ".01",
                    "maximum_power_difference_W": ".01",
                    "maximum_temperature_shift_K": ".1",
                }
            ],
        },
    )
    observations, roles, plateaus = [], [], []
    for i, (label, temperature, window, correction) in enumerate(
        [("up", 10, [0, 10], [-42, -32]), ("down", 11, [17, 32], [-18, -3])], start=1
    ):
        plateau_id = f"plateau-{i:03d}"
        plateaus.append(
            {
                "plateau_id": plateau_id,
                "start_s": window[0],
                "end_s": window[1],
                "status": "accepted",
                "direction": label,
                "mean_t2_k": temperature,
                "mean_power_w": 5.2,
            }
        )
        roles.append(
            {
                "id": label,
                "plateau_id": plateau_id,
                "window_s": window,
                "role_evidence_id": f"command-{label}",
            }
        )
        stage = thermometer(base, "T2", label, temperature, window, [8, 12], 1, journal)
        obj = thermometer(base, "Tf", label, 11, window, [9, 12], 1, journal)
        heater = (
            ([60, 60] if i == 1 else [90, 90])
            if power_mismatch
            else ([52, 52] if i == 1 else [78, 78])
        )
        if negative:
            heater = ["-.1", "-.1"] if i == 1 else ["-.15", "-.15"]
        if missing and i == 2:
            continue
        observations.append(
            {
                "id": label,
                "normalized_journal_sha256": journal,
                "operating_regime": "test-regime",
                "condition_evidence_id": f"qualified-conditions-{label}",
                "applied_power_evidence_id": f"qualified-energy-{label}",
                "condition_bands": {"T1_K": [30, 30], "vacuum_Pa": [".0001", ".0001"]},
                "band_thermometer": stage,
                "heater_J": heater,
                "Q2": {
                    "method": "combined_balance",
                    "reference_regime": "test-reference",
                    "independent_evidence_id": f"qualified-reference-{label}",
                    "object_storage": [
                        {
                            "id": "object",
                            "thermometer": obj,
                            "capacity_J_per_K": [1, 1],
                            "calibration_temperature_K": [9, 12],
                            "capacity_calibration_id": "C-object",
                        }
                    ],
                    "stage_storage": [
                        {
                            "id": "stage2",
                            "thermometer": stage,
                            "capacity_J_per_K": [1, 1],
                            "calibration_temperature_K": [8, 12],
                            "capacity_calibration_id": "C-stage2",
                        }
                    ],
                    "reference_correction_J": correction,
                },
            }
        )
        if capacity_curve:
            node = observations[-1]["Q2"]["stage_storage"][0]
            node.pop("capacity_J_per_K")
            node.pop("calibration_temperature_K")
            path = base / "stage-capacity.json"
            node["capacity_curve"] = {
                "path": path.name,
                "sha256": write(
                    path,
                    {
                        "schema_version": 1,
                        "origin": "test_only",
                        "storage_role": "stage",
                        "node_id": "stage2",
                        "capacity_calibration_id": "C-stage2",
                        "temperature_coordinate": "T2",
                        "passport_sha256": passport,
                        "coverage": "pointwise",
                        "knots": [
                            {"temperature_K": 8, "capacity_J_per_K": [1, 2]},
                            {"temperature_K": 12, "capacity_J_per_K": [5, 6]},
                        ],
                    },
                ),
            }
        if missing_q2 and i == 2:
            del observations[-1]["Q2"]["reference_correction_J"]
        if foreign_source and i == 2:
            foreign = "a" * 64
            data = json.loads((base / stage["path"]).read_bytes())
            stage.update(
                sha256=write(base / stage["path"], data | {"journal_sha256": foreign}),
                source_journal_sha256=foreign,
            )
    summary = write(
        base / "c1-summary.json",
        {
            "schema_version": 2,
            "origin": "test_only",
            "run_id": "repeat-test",
            "plateau_diagnostics": plateaus,
        },
    )
    receipt = write(
        base / "receipt.json",
        {
            "schema_version": 1,
            "input_sha256": {"passport": passport},
            "output_sha256": {
                "normalized-journal.json": journal,
                "c1-summary.json": summary,
            },
        },
    )
    role_freeze = write(
        base / "role-freeze.json",
        {
            "schema_version": 1,
            "plan_sha256": plan,
            "c1_receipt_sha256": receipt,
            "normalized_journal_sha256": journal,
            "selection_rule_id": "preplanned-forward-return",
            "roles": roles,
        },
    )
    evidence_path = base / "evidence.json"
    write(
        evidence_path,
        {
            "schema_version": 1,
            "origin": "test_only",
            "plan_sha256": plan,
            "c1_passport": passport_path.name,
            "c1_receipt": {"path": "receipt.json", "sha256": receipt},
            "role_freeze": {"path": "role-freeze.json", "sha256": role_freeze},
            "observations": observations,
        },
    )
    return plan_path, evidence_path


def test_combined_balance_and_signed_repeat_on_unequal_windows(tmp_path):
    paths = fixture(tmp_path)
    command = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.stationary_repeat",
        "compare",
        *paths,
    ]
    result = json.loads(
        subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    )
    assert result["origin"] == "test_only"
    assert result["planned_pair_count"] == result["matched_pair_count"] == 1
    assert [row["Q2_W"] for row in result["observations"]] == [["1", "2"], ["4", "5"]]
    (pair,) = result["pairs"]
    assert pair["signed_temperature_shift_K"] == ["1", "1"]
    assert pair["temperature_repeatability"] == "outside"
    assert pair["power_difference_W"] == ["0", "0"]
    assert pair["Q2"]["status"] == "common_curve_refuted"
    assert pair["Q2"]["minimum_total_misfit_W"] == "3/2"
    journal = tmp_path / "normalized-journal.json"
    journal.write_bytes(journal.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit(*paths)


def test_stationary_calorimetry_binds_stage_curve_to_passport(tmp_path):
    report = audit(*fixture(tmp_path, capacity_curve=True))
    for row in report["observations"]:
        (curve,) = row["Q2_storage_calibrations"]
        assert curve["storage_J"] == (0, 0)
        assert curve["passport_sha256"] == report["passport_sha256"]


def test_stationary_balance_cannot_release_an_unfrozen_joint_offset(tmp_path):
    plan_path, evidence_path = fixture(tmp_path)
    evidence = json.loads(evidence_path.read_bytes())
    first = evidence["observations"][0]
    first["Q2"].update(
        joint_temperature_offset_groups=[{"path": "unfrozen-group.json"}],
        estimation_journal_sha256="b" * 64,
        independent_source_journal_sha256=[first["normalized_journal_sha256"]],
    )
    write(evidence_path, evidence)
    report = audit(plan_path, evidence_path)
    assert report["observations"][0]["Q2_missing"] == (
        "joint storage requires a frozen reference family"
    )
    assert report["pairs"][0]["Q2"]["status"] == "unresolved"


@pytest.mark.parametrize(
    ("options", "status", "q_status"),
    [
        ({"missing": True}, "unresolved", "unresolved"),
        ({"missing_q2": True}, "matched", "unresolved"),
        ({"power_mismatch": True}, "not_matched", "unresolved"),
    ],
)
def test_missing_and_unmatched_repeats_keep_planned_denominator(
    tmp_path, options, status, q_status
):
    result = audit(*fixture(tmp_path, **options))
    assert result["planned_pair_count"] == 1
    (pair,) = result["pairs"]
    assert pair["status"] == status and pair["Q2"]["status"] == q_status


def test_same_relative_times_do_not_qualify_an_unlinked_journal(tmp_path):
    with pytest.raises(ValueError, match="timebase link"):
        audit(*fixture(tmp_path, foreign_source=True))


def test_wholly_negative_dissipation_cannot_qualify_as_a_zero_repeat(tmp_path):
    result = audit(*fixture(tmp_path, negative=True))
    assert result["matched_pair_count"] == 0
    assert result["pairs"][0]["reason"] == "observation_unqualified"
    assert all(
        "nonnegative dissipated energy" in observation["missing"][0]
        for observation in result["observations"]
    )


def test_six_canonical_points_are_the_same_stage_i_observations():
    result = audit_archive(
        ROOT / "data/machines/kde420sa_stage1_data.csv",
        ROOT / "data/old_tests/kde420sa_stage_i_legacy.csv",
    )
    assert (result["canonical_row_count"], result["transcription_row_count"]) == (6, 8)
    assert result["qualified_repeat_pairs"] == 0
    zero, applied = result["loads"]
    assert zero["canonical_rows"] == applied["canonical_rows"] == 1
    assert zero["transcribed_observations"][0]["unqualified_VI_sum_W"] is None
    assert applied["transcribed_observations"][0]["unqualified_VI_sum_W"] == Fraction(
        "5.32"
    )
    assert applied["transcribed_observations"][0][
        "unqualified_VI_minus_published_W"
    ] == Fraction(".12")
