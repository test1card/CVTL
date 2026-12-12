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


def plot_fixture(
    base,
    *,
    missing_stage=False,
    missing_return=False,
    bad_reading=False,
    wide_temperature=False,
    changed_window=False,
    rebound_storage=False,
    bad_passport=False,
    omitted_reading=False,
    changed_conditions=False,
    wrong_primary_run=False,
):
    """Two frozen ten-minute 5 W windows using only synthetic observations."""
    plan_path, evidence_path = base / "plan.json", base / "evidence.json"
    passport_path = base / "passport.json"
    conditions = {
        "T1_K": [30, 30],
        "vacuum_Pa": [".0001", ".0001"],
        "screen_K": [77, 77],
    }
    channels = {
        channel: {
            "unit": unit,
            "location": channel,
            "reconstruction": "linear",
            "max_gap_s": 600,
            "aperture_model": "point",
        }
        for channel, unit in {
            "T2": "K",
            "Tf": "K",
            "UA": "V",
            "IA": "A",
            "UB": "V",
            "IB": "A",
        }.items()
    }
    branches = {"A": ["UA", "IA"], "B": ["UB", "IB"]}
    passport = write(
        passport_path,
        {
            "schema_version": 1,
            "assembly_id": "test-fixture",
            "temperatures": {"T2": "T2"},
            "parts": [{"id": "object", "temperature_channel": "Tf"}],
            "branches": [
                {
                    "id": branch,
                    "voltage_channel": "UB"
                    if bad_passport and branch == "A"
                    else voltage,
                    "current_channel": current,
                    "current_sign": 1,
                    "physical_boundary": "heater_sense",
                }
                for branch, (voltage, current) in branches.items()
            ],
        },
    )
    plan = write(
        plan_path,
        {
            "schema_version": 1,
            "origin": "test_only",
            "run_id": "plot-test",
            "passport_sha256": passport,
            "temperature_coordinate": "T2",
            "selection_rule_id": "planned-five-watt-pair",
            "operating_regime": "stage1-free",
            "temperature_band_K": [8, 12],
            "maximum_span_K": ".35",
            "condition_tolerances": {key: 0 for key in conditions},
            "pairs": [
                {
                    "id": "five-watt",
                    "before": "out",
                    "after": "back",
                    "nominal_applied_power_W": 5,
                    "nominal_tolerance_W": ".05",
                    "maximum_power_difference_W": ".05",
                    "maximum_temperature_shift_K": ".1",
                }
            ],
            "plot_bands": {
                "minimum_window_s": 600,
                "maximum_T2_mean_half_width_K": ".05",
                "maximum_capacity_half_width_W": ".15",
                "heater_branches": branches,
                "condition_limits": {
                    "T1_K": [28, 32],
                    "vacuum_Pa": [0, ".0005"],
                    "screen_K": [76, 80],
                },
                "object_storage_nodes": {"object": "Tf"},
                "stage_storage_nodes": {"stage2": "T2"},
            },
        },
    )
    cases = (
        ("out", [0, 600], 10, [11, 11.06]),
        ("back", [700, 1300], 10.02, [11, 10.94]),
    )
    records, plateaus, roles = [], [], []
    for label, window, t2, tf in cases:
        plateau = f"plateau-{label}"
        roles.append(
            {
                "id": label,
                "plateau_id": plateau,
                "window_s": window,
                "role_evidence_id": label,
            }
        )
        plateaus.append(
            {
                "plateau_id": plateau,
                "start_s": window[0],
                "end_s": window[1],
                "status": "accepted",
                "direction": label,
                "mean_t2_k": t2,
                "mean_power_w": 5,
            }
        )
        for time, object_temperature in zip(window, tf, strict=True):
            for channel, value in {
                "Tf": object_temperature,
                "T2": t2,
                "UA": 10,
                "UB": 10,
                "IA": 0.25,
                "IB": 0.25,
            }.items():
                records.append(
                    {
                        "channel": channel,
                        "t_s": time,
                        "value": value,
                        "quality": "good",
                        "aperture_start_s": time,
                        "aperture_end_s": time,
                        "available_at_s": time,
                    }
                )
    if omitted_reading:
        records.insert(
            6,
            {
                "channel": "T2",
                "t_s": 300,
                "value": 10,
                "quality": "good",
                "aperture_start_s": 300,
                "aperture_end_s": 300,
                "available_at_s": 300,
            },
        )
    journal = write(
        base / "normalized-journal.json",
        {
            "schema_version": 1,
            "run_id": "other-run" if wrong_primary_run else "plot-test",
            "assembly_id": "test-fixture",
            "origin": {"kind": "test_only"},
            "channels": channels,
            "records": records,
            "commands": [],
            "snapshot": {
                "assembly": "test-fixture",
                "scheme": "test-wiring",
                "calibration": {"aperture": "point"},
                "software": "test",
                "clock": {"epoch": "test", "unit": "s", "monotonic": True},
            },
        },
    )
    summary = write(
        base / "c1-summary.json",
        {
            "schema_version": 2,
            "origin": "test_only",
            "run_id": "plot-test",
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
    selection = write(
        base / "selection.json",
        {
            "schema_version": 1,
            "plan_sha256": plan,
            "c1_receipt_sha256": receipt,
            "normalized_journal_sha256": journal,
            "selection_rule_id": "planned-five-watt-pair",
            "roles": roles,
        },
    )

    def samples(window, values, field, error_field, error):
        return [
            {
                "time_s": time,
                field: value,
                error_field: error,
                "timestamp_error_s": 0,
                "aperture_support_offsets_s": [0, 0],
                "aperture_first_abs_moment_upper_s": 0,
            }
            for time, value in zip(window, values, strict=True)
        ]

    def descriptor(filename, document):
        return {
            "path": filename,
            "sha256": write(base / filename, document),
            "source_journal_sha256": journal,
        }

    observations = []
    for (label, window, t2, tf), role in zip(cases, roles, strict=True):
        if label == "back" and missing_return:
            continue
        point_conditions = (
            conditions | {"T1_K": [31, 31]}
            if label == "back" and changed_conditions
            else conditions
        )
        thermometers = {}
        for channel, values, error in (
            (
                "T2",
                [t2 + (1 if bad_reading and label == "out" else 0)] * 2,
                ".1" if wide_temperature and label == "out" else ".005",
            ),
            ("Tf", tf, 0),
        ):
            thermometers[channel] = descriptor(
                f"{label}-{channel}.json",
                {
                    "schema_version": 1,
                    "temperature_coordinate": channel,
                    "journal_sha256": journal,
                    "rate_domain_s": window,
                    "rate_bound_K_per_s": "1/10000",
                    "samples": samples(
                        window, values, "temperature_K", "reading_error_K", error
                    ),
                    "windows": [
                        {
                            "window_s": window,
                            "temperature_band_K": [8, 12],
                            "maximum_span_K": ".35",
                            "include_mean": True,
                        }
                    ],
                },
            ) | {"temperature_coordinate": channel}
        heater = descriptor(
            f"{label}-heater.json",
            {
                "schema_version": 1,
                "origin": "test_only",
                "source_journal_sha256": journal,
                "window_s": window,
                "boundary": "object_to_stage2",
                "evidence_id": f"power-{label}",
                "branches": [
                    {
                        "id": branch,
                        "physical_boundary": "heater_sense",
                        "current_sign": 1,
                        "nonnegative_terminal_power": True,
                        "voltage_channel": u,
                        "current_channel": i,
                        "segments": [
                            {
                                "kind": "continuous",
                                "window_s": window,
                                "cell_edges_s": window,
                                **{
                                    kind: {
                                        "unit": unit,
                                        "channel": channel,
                                        "calibration_id": f"test-{channel}",
                                        "rate_domain_s": window,
                                        "rate_bound_per_s": 0,
                                        "samples": samples(
                                            window,
                                            [value, value],
                                            "reading",
                                            "reading_error",
                                            error,
                                        ),
                                    }
                                    for kind, unit, channel, value, error in (
                                        ("voltage", "V", u, 10, 0),
                                        ("current", "A", i, 0.25, ".001"),
                                    )
                                },
                            }
                        ],
                    }
                    for branch, (u, i) in branches.items()
                ],
            },
        )
        scope = {
            "schema_version": 1,
            "origin": "test_only",
            "plan_sha256": plan,
            "role_freeze_sha256": selection,
            "passport_sha256": passport,
            "normalized_journal_sha256": journal,
            "role_id": label,
            "window_s": [0, 601] if changed_window and label == "out" else window,
            "plateau_id": role["plateau_id"],
            "role_evidence_id": role["role_evidence_id"],
            "operating_regime": "stage1-free",
            "condition_evidence_id": "conditions",
            "condition_bands": point_conditions,
            "thermometer_sha256": thermometers["T2"]["sha256"],
            "heater_energy_sha256": heater["sha256"],
            "stage1_unloaded_evidence_id": "stage1-free",
            "steady_conditions_evidence_id": "steady",
            "storage_inventory_evidence_id": "inventory",
        }
        for name, node, channel, capacity in (
            ("object", "object", "Tf", 100),
            ("stage", "stage2", "T2", 20),
        ):
            if name == "stage" and missing_stage and label == "out":
                continue
            if name == "object" and rebound_storage and label == "out":
                channel = "T2"
            scope[f"{name}_storage"] = [
                {
                    "id": node,
                    "thermometer": thermometers[channel],
                    "capacity_calibration_id": f"test-{node}",
                    "capacity_J_per_K": [capacity, capacity],
                    "calibration_temperature_K": [8, 12],
                }
            ]
        observations.append(
            {
                "id": label,
                "normalized_journal_sha256": journal,
                "operating_regime": "stage1-free",
                "condition_evidence_id": "conditions",
                "condition_bands": point_conditions,
                "band_thermometer": thermometers["T2"],
                "heater_energy": heater,
                "applied_power_evidence_id": f"power-{label}",
                "plot_qualification": descriptor(f"{label}-qualification.json", scope),
            }
        )
    write(
        evidence_path,
        {
            "schema_version": 1,
            "origin": "test_only",
            "plan_sha256": plan,
            "c1_passport": passport_path.name,
            "c1_receipt": {"path": "receipt.json", "sha256": receipt},
            "role_freeze": {"path": "selection.json", "sha256": selection},
            "observations": observations,
        },
    )
    return plan_path, evidence_path


def test_five_watt_plot_uses_raw_certified_means_and_signed_storage(tmp_path):
    paths = plot_fixture(tmp_path)
    result = audit(*paths)
    plot = result["plot"]
    assert plot["origin"] == "test_only" and plot["repeat_status"] == "matched"
    out, back = plot["rows"]
    assert (out["role"], back["role"]) == ("forward", "return")
    assert out["T2_mean_K"] == (Fraction("9.98"), Fraction("10.02"))
    assert back["T2_mean_K"] == (Fraction(10), Fraction("10.04"))
    assert out["T2_support_K"] == (Fraction("9.965"), Fraction("10.035"))
    assert out["storage_J"]["object"] == (6, 6)
    assert back["storage_J"]["object"] == (-6, -6)
    for point, center in ((out, Fraction("4.99")), (back, Fraction("5.01"))):
        assert point["storage_J"]["stage"] == (Fraction("-0.2"), Fraction("0.2"))
        assert point["cooling_capacity_W"] == (
            center - Fraction(61, 3000),
            center + Fraction(61, 3000),
        )
    assert plot["comparison"]["return_minus_forward_T2_mean_K"] == (
        Fraction("-0.02"),
        Fraction("0.06"),
    )
    command = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.stationary_repeat",
        "compare",
        *paths,
    ]
    replay = subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    assert json.loads(replay)["plot"]["rows"][0]["T2_mean_K"] == ["499/50", "501/50"]
    assert (
        replay
        == subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    )


@pytest.mark.parametrize(
    ("option", "label", "reason"),
    [
        ("missing_stage", "forward", "stage: missing stage_storage"),
        ("missing_return", "return", "missing_plot_observation"),
        ("wide_temperature", "forward", "plot_T2_mean_half_width_exceeds_limit"),
    ],
)
def test_five_watt_plot_withholds_only_unqualified_point(
    tmp_path, option, label, reason
):
    plot = audit(*plot_fixture(tmp_path, **{option: True}))["plot"]
    (point,) = [point for point in plot["points"] if point["role"] == label]
    assert point["status"] == "unresolved" and reason in point["missing"]
    (other,) = plot["rows"]
    assert other["role"] != label


def test_five_watt_plot_can_keep_rows_without_a_matched_pair(tmp_path):
    plot = audit(*plot_fixture(tmp_path, changed_conditions=True))["plot"]
    assert plot["repeat_status"] == "not_matched"
    assert len(plot["rows"]) == 2 and plot["comparison"] is None


def test_five_watt_plot_withholds_a_missing_bound_input_file(tmp_path):
    paths = plot_fixture(tmp_path)
    (tmp_path / "out-heater.json").unlink()
    plot = audit(*paths)["plot"]
    first, _ = plot["points"]
    assert "missing heater certificate: out-heater.json" in first["missing"]
    assert [point["role"] for point in plot["rows"]] == ["return"]


@pytest.mark.parametrize(
    ("option", "match"),
    [
        ("bad_reading", r"journal|reading|sample"),
        ("changed_window", "plot qualification differs"),
        ("bad_passport", "heater inventory differs from the frozen assembly passport"),
        ("rebound_storage", "storage uses a different temperature coordinate"),
        ("omitted_reading", "omits a good journal reading"),
        ("wrong_primary_run", "differs from the frozen run"),
    ],
)
def test_five_watt_plot_rejects_replaced_samples_or_windows(tmp_path, option, match):
    with pytest.raises(ValueError, match=match):
        audit(*plot_fixture(tmp_path, **{option: True}))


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
