"""Reconstruct a three-window synthetic cooldown from one frozen primary journal."""

from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_planned_family import write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.cooldown_plot import audit, minimum_report
    from formal.holdout.reproduce import record


TIMES = (0, 100, 200, 210)
T2 = (300, 110, 4, 3.5)
OBJECT = (280, 120, 5, 4)
IDS = ("warm", "middle", "cold")
BRANCHES = {"A": ["UA", "IA"], "B": ["UB", "IB"]}


def descriptor(base, filename, document):
    return {
        "path": filename,
        "sha256": write(base / filename, {"schema_version": 1, **document}),
    }


def samples(window, values, field, error_field):
    return [
        {
            "time_s": time,
            field: value,
            error_field: 0,
            "timestamp_error_s": 0,
            "aperture_support_offsets_s": [0, 0],
            "aperture_first_abs_moment_upper_s": 0,
        }
        for time, value in zip(window, values, strict=True)
    ]


def heater_certificate(base, identifier, journal, window, current):
    branches = []
    for branch, (voltage_channel, current_channel) in BRANCHES.items():
        segment = {"kind": "continuous", "window_s": window, "cell_edges_s": window}
        for role, channel, unit, value in (
            ("voltage", voltage_channel, "V", 1),
            ("current", current_channel, "A", current),
        ):
            segment[role] = {
                "channel": channel,
                "unit": unit,
                "calibration_id": f"test-{channel}",
                "rate_domain_s": window,
                "rate_bound_per_s": 0,
                "samples": samples(window, [value, value], "reading", "reading_error"),
            }
        branches.append(
            {
                "id": branch,
                "voltage_channel": voltage_channel,
                "current_channel": current_channel,
                "physical_boundary": "heater_sense",
                "current_sign": 1,
                "nonnegative_terminal_power": True,
                "segments": [segment],
            }
        )
    return descriptor(
        base,
        f"{identifier}-power.json",
        {
            "origin": "test_only",
            "source_journal_sha256": journal,
            "boundary": "object_to_stage2",
            "evidence_id": f"test-power-{identifier}",
            "window_s": window,
            "branches": branches,
        },
    ) | {"source_journal_sha256": journal}


def cooldown_fixture(
    base,
    *,
    missing_middle=False,
    calibration_floor=3,
    tamper=False,
    gap=False,
    current=0,
    clipped_temperature_window=None,
    reference=False,
    free_cooling=True,
):
    plan_path, evidence_path = base / "plan.json", base / "evidence.json"
    passport = descriptor(
        base,
        "passport.json",
        {
            "assembly_id": "test-assembly",
            "temperatures": {"T2": "T2"},
            "parts": [{"id": "object", "temperature_channel": "Tf"}],
            "branches": [
                {
                    "id": branch,
                    "voltage_channel": u,
                    "current_channel": i,
                    "physical_boundary": "heater_sense",
                    "current_sign": 1,
                }
                for branch, (u, i) in BRANCHES.items()
            ],
        },
    )
    channels = {
        key: {
            "location": key,
            "unit": unit,
            "reconstruction": "linear",
            "aperture_model": "point",
            "max_gap_s": 100,
        }
        for key, unit in {
            "T2": "K",
            "Tf": "K",
            "UA": "V",
            "IA": "A",
            "UB": "V",
            "IB": "A",
        }.items()
    }
    records = []
    for index, time in enumerate(TIMES):
        readings = {
            "T2": T2[index],
            "Tf": OBJECT[index],
            "UA": 1,
            "UB": 1,
            "IA": current,
            "IB": current,
        }
        records.extend(
            record(channel, time, value) for channel, value in readings.items()
        )
    journal = descriptor(
        base,
        "normalized-journal.json",
        {
            "run_id": "test-cooldown",
            "assembly_id": "test-assembly",
            "origin": {"kind": "test_only"},
            "channels": channels,
            "records": records,
            "commands": [],
            "snapshot": {
                "assembly": "test-assembly",
                "scheme": "test-wiring",
                "calibration": {"aperture": "point"},
                "software": "test",
                "clock": {"epoch": "test", "unit": "s", "monotonic": True},
            },
        },
    )
    scope = {
        "origin": "test_only",
        "operating_regime": "stage1-unloaded",
        "journal_sha256": journal["sha256"],
        "passport_sha256": passport["sha256"],
    }
    windows = [
        {
            "id": identifier,
            "window_s": [TIMES[i], TIMES[i + 1]],
            "temperature_band_K": [T2[i + 1], T2[i]],
            "maximum_span_K": T2[i] - T2[i + 1],
            "maximum_T2_mean_half_width_K": "0.01",
            "maximum_capacity_half_width_W": "0.01",
        }
        for i, identifier in enumerate(IDS)
    ]
    if gap:
        windows[1]["window_s"][0] += 1
    if clipped_temperature_window == "warm":
        windows[0]["temperature_band_K"] = [110, 299]
    if clipped_temperature_window == "cold":
        windows[-1]["temperature_band_K"] = [3.75, 4]
    reference_plan, reference_evidence = {}, {}
    if reference:
        anchors = {
            "id": "test-background",
            "temperature_coordinate": "T2",
            "domain_K": [4, 300],
            "slope_W_per_K": 0,
            "anchors": [
                {
                    "temperature_K": 4,
                    "temperature_error_K": 0,
                    "reference_background_W": [".2", ".2"],
                }
            ],
        }
        source = descriptor(
            base, "background-source.json", {"data": "independent synthetic reference"}
        )
        frozen = descriptor(
            base,
            "background-calibration.json",
            {
                "origin": scope["origin"],
                "operating_regime": scope["operating_regime"],
                "passport_sha256": scope["passport_sha256"],
                "reference_regime": "test-reference",
                "correction_model": "object_background_plus_actual_minus_reference_stage2_background",
                "independent_evidence_id": "test-independent-anchors",
                "source": source,
                "calibration": anchors,
            },
        )
        reference_plan = {
            "Q2": {
                "reference_regime": "test-reference",
                "calibration_sha256": frozen["sha256"],
                "maximum_half_width_W": ".01",
            }
        }
        reference_evidence = {"background_calibration": frozen}
    plan_sha = write(
        plan_path,
        {
            "schema_version": 1,
            **scope,
            "run_id": "test-cooldown",
            "temperature_coordinate": "T2",
            "window_s": [0, 210],
            "temperature_domain_K": [3, 300],
            "minimum_goal_K": [3, 4],
            "heater_branches": BRANCHES,
            "object_storage_nodes": {"object": "Tf"},
            "stage_storage_nodes": {"stage2": "T2"},
            "windows": windows,
            **reference_plan,
            **({"maximum_residual_heater_W": "0.01"} if free_cooling else {}),
        },
    )
    curve = descriptor(
        base,
        "stage-capacity.json",
        {
            "origin": "test_only",
            "passport_sha256": passport["sha256"],
            "storage_role": "stage",
            "node_id": "stage2",
            "capacity_calibration_id": "test-stage2",
            "temperature_coordinate": "T2",
            "coverage": "pointwise",
            "knots": [
                {"temperature_K": t, "capacity_J_per_K": [3, 3]}
                for t in (calibration_floor, 300)
            ],
        },
    )
    observations = []
    for i, spec in enumerate(windows):
        identifier, window = spec["id"], spec["window_s"]
        if missing_middle and identifier == "middle":
            continue
        sensors = {}
        for channel, temperatures in (("T2", T2), ("Tf", OBJECT)):
            values = list(temperatures[i : i + 2])
            if tamper and identifier == "warm" and channel == "T2":
                values[0] -= 1
            sensor = descriptor(
                base,
                f"{identifier}-{channel}.json",
                {
                    "temperature_coordinate": channel,
                    "journal_sha256": journal["sha256"],
                    "rate_domain_s": window,
                    "rate_bound_K_per_s": str(
                        Fraction(temperatures[i] - temperatures[i + 1])
                        / (window[1] - window[0])
                    ),
                    "samples": samples(
                        window, values, "temperature_K", "reading_error_K"
                    ),
                    "windows": [
                        {
                            "window_s": window,
                            "temperature_band_K": spec["temperature_band_K"],
                            "maximum_span_K": spec["maximum_span_K"],
                            "include_mean": True,
                        }
                    ],
                },
            )
            sensors[channel] = sensor | {
                "temperature_coordinate": channel,
                "source_journal_sha256": journal["sha256"],
            }
        background = {}
        if reference:
            background = {
                "background_applicability_evidence_id": "test-qualification-of-transfer",
                "reference_background": descriptor(
                    base,
                    f"{identifier}-background.json",
                    {
                        "origin": "test_only",
                        "reference_regime": "test-reference",
                        "temperature_coordinate": "T2",
                        "thermometer": sensors["T2"],
                        "cell_edges_s": window,
                        "calibration": anchors,
                    },
                ),
            }
        qualification = descriptor(
            base,
            f"{identifier}-qualification.json",
            {
                **scope,
                "id": identifier,
                "window_s": window,
                "plan_sha256": plan_sha,
                **(
                    {"heater_off_evidence_id": "test-off-record"}
                    if free_cooling
                    else {}
                ),
                "stage1_unloaded_evidence_id": "test-stage1",
                "storage_inventory_evidence_id": "test-inventory",
                "band_thermometer": sensors["T2"],
                "heater_energy": heater_certificate(
                    base, identifier, journal["sha256"], window, current
                ),
                "object_storage": [
                    {
                        "id": "object",
                        "thermometer": sensors["Tf"],
                        "capacity_calibration_id": "test-object",
                        "capacity_J_per_K": [2, 2],
                        "calibration_temperature_K": [3, 300],
                    }
                ],
                "stage_storage": [
                    {
                        "id": "stage2",
                        "thermometer": sensors["T2"],
                        "capacity_calibration_id": "test-stage2",
                        "capacity_curve": curve,
                    }
                ],
                **background,
            },
        )
        observations.append({"id": identifier, "qualification": qualification})
    write(
        evidence_path,
        {
            "schema_version": 1,
            "origin": "test_only",
            "plan_sha256": plan_sha,
            "passport": passport,
            "journal": journal,
            "observations": observations,
            **reference_evidence,
        },
    )
    return plan_path, evidence_path


def test_cooldown_means_and_net_removal_from_two_storage_terms(tmp_path):
    result = audit(*cooldown_fixture(tmp_path))
    assert [row["id"] for row in result["rows"]] == list(IDS)
    assert [p["id"] for p in result["points"]] == list(IDS)
    for row, mean, watts in zip(
        result["rows"],
        [205, 57, Fraction(15, 4)],
        [Fraction("8.9"), Fraction("5.48"), Fraction(".35")],
        strict=True,
    ):
        assert row["T2_mean_K"] == (mean, mean)
        assert row["N_W"] == (watts, watts)
        assert row.get("Q2_W") is None
    assert result["minimum_T2_K"] == (Fraction("3.5"), Fraction("3.5"))
    assert result["start_T2_K"] == (300, 300)
    assert result["end_T2_K"] == (Fraction("3.5"), Fraction("3.5"))
    assert result["minimum_goal_status"] == "within"
    for channel in ("thermometry", "N"):
        assert not result["coverage"][channel]["time_gaps_s"]
        assert result["coverage"][channel]["temperature_gaps_K"] == [
            (3, Fraction("3.5"))
        ]


def test_missing_middle_keeps_denominator_and_withholds_run_minimum(tmp_path):
    result = audit(*cooldown_fixture(tmp_path, missing_middle=True))
    assert [p["id"] for p in result["points"]] == list(IDS)
    assert [p["id"] for p in result["rows"]] == ["warm", "cold"]
    assert result["points"][1]["status"] == "unresolved"
    assert result["minimum_T2_K"] is None
    assert result["minimum_goal_status"] == "unresolved"
    for channel in ("thermometry", "N"):
        assert result["coverage"][channel]["time_gaps_s"] == [(100, 200)]


def test_middle_window_cannot_change_temperature_with_zero_rate():
    points = [
        {"endpoint_T2_K": ((8, 8), (8, 8)), "signed_T2_change_K": (0, 0)},
        {"endpoint_T2_K": ((8, 10), (8, 10)), "signed_T2_change_K": (0, 0)},
        {"endpoint_T2_K": ((10, 10), (10, 10)), "signed_T2_change_K": (0, 0)},
    ]
    with pytest.raises(ValueError, match="do not share a compatible T2 path"):
        minimum_report(points, {"thermometry": {"time_gaps_s": []}}, (3, 4))


def test_nonstationary_cooling_with_recorded_heat_counts_actual_power(tmp_path):
    result = audit(*cooldown_fixture(tmp_path, current=1 / 32, free_cooling=False))
    assert result["heating_regime"] == "measured_heating"
    assert result["rows"][-1]["N_W"] == (Fraction("0.4125"), Fraction("0.4125"))


def test_reference_capacity_uses_qualified_background_and_keeps_cold_net_removal(
    tmp_path,
):
    result = audit(*cooldown_fixture(tmp_path, reference=True))
    assert len(result["rows"]) == 3
    assert [row["Q2_W"] for row in result["Q2_rows"]] == [
        (Fraction("9.1"), Fraction("9.1")),
        (Fraction("5.68"), Fraction("5.68")),
    ]
    assert result["points"][-1]["Q2_status"] == "unresolved"
    assert result["coverage"]["Q2"]["time_gaps_s"] == [(200, 210)]
    assert result["coverage"]["N"]["time_gaps_s"] == []


def test_four_kelvin_capacity_floor_withholds_only_cold_removal(tmp_path):
    result = audit(*cooldown_fixture(tmp_path, calibration_floor=4))
    assert [p["id"] for p in result["rows"]] == ["warm", "middle"]
    cold = result["points"][-1]
    assert cold["T2_mean_K"] == (Fraction(15, 4), Fraction(15, 4))
    assert cold["status"] == "unresolved" and cold.get("N_W") is None
    assert result["minimum_T2_K"] == (Fraction("3.5"), Fraction("3.5"))
    assert not result["coverage"]["thermometry"]["time_gaps_s"]
    assert result["coverage"]["N"]["time_gaps_s"] == [(200, 210)]


@pytest.mark.parametrize(("window", "gap"), [("warm", (0, 100)), ("cold", (200, 210))])
def test_temperature_exits_frozen_band_at_an_end_of_run(tmp_path, window, gap):
    result = audit(*cooldown_fixture(tmp_path, clipped_temperature_window=window))
    assert result["minimum_T2_K"] is None
    assert [row["id"] for row in result["rows"]] == [
        name for name in IDS if name != window
    ]
    for channel in ("thermometry", "N"):
        assert result["coverage"][channel]["time_gaps_s"] == [gap]


@pytest.mark.parametrize("current", [1 / 256, 1 / 32])
def test_off_qualification_checks_measured_residual_heater_power(tmp_path, current):
    result = audit(*cooldown_fixture(tmp_path, current=current))
    assert not result["coverage"]["thermometry"]["time_gaps_s"]
    if current == 1 / 256:
        # 1 V on each of two branches gives 2/256 W of residual power.
        cold = result["rows"][-1]
        net = Fraction("0.35") + Fraction(1, 128)
        assert cold["N_W"] == (net, net)
    else:
        assert result["rows"] == []
        assert result["coverage"]["N"]["time_gaps_s"] == [(0, 210)]


@pytest.mark.parametrize(
    ("option", "reason"),
    [("tamper", "journal|reading"), ("gap", "partition|contiguous|gap")],
)
def test_cooldown_rejects_replaced_reading_and_noncontiguous_plan(
    tmp_path, option, reason
):
    with pytest.raises(ValueError, match=reason):
        audit(*cooldown_fixture(tmp_path, **{option: True}))
