import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest
from formal.holdout.assess_family import audit, read_frozen_family
from formal.holdout.reference_watts import BOUNDARIES, build_references

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ("q_c", "N", "Q_2")
WINDOW = [0, 10]
BAND = [7, 9]
JOURNAL = "b" * 64


def write(path, document):
    content = json.dumps(document, default=str).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def thermometer(directory, label, endpoint_values, rate, band):
    source = hashlib.sha256(label.encode()).hexdigest()
    path = directory / f"{label}.json"
    digest = write(
        path,
        {
            "schema_version": 1,
            "temperature_coordinate": label,
            "journal_sha256": source,
            "rate_domain_s": WINDOW,
            "rate_bound_K_per_s": rate,
            "samples": [
                {
                    "time_s": time,
                    "temperature_K": value,
                    "reading_error_K": 0,
                    "aperture_support_offsets_s": [0, 0],
                    "aperture_first_abs_moment_upper_s": 0,
                    "timestamp_error_s": 0,
                }
                for time, value in zip(WINDOW, endpoint_values, strict=True)
            ],
            "windows": [
                {
                    "window_s": WINDOW,
                    "temperature_band_K": band,
                    "maximum_span_K": 2,
                }
            ],
        },
    )
    return {
        "path": path.name,
        "sha256": digest,
        "source_journal_sha256": source,
        "temperature_coordinate": label,
    }


def make_case(
    directory,
    *,
    cooling=False,
    width="1/5",
    change=None,
    targets=TARGETS,
    object_band=False,
):
    object_times = [11, 10] if cooling else [10, 11]
    stage_times = [8, "7.5"] if cooling else [8, "8.5"]
    obj = thermometer(directory, "Tobj", object_times, "1/10", [9, 12])
    stage = thermometer(directory, "T2", stage_times, "1/20", BAND)
    band_thermometer = obj if object_band else stage
    temperature_band = [9, 12] if object_band else BAND
    planned, rows = [], []
    for target in targets:
        identity = {
            "target": target,
            "boundary": BOUNDARIES[target],
            "temperature_band_K": temperature_band,
            "window_s": WINDOW,
        }
        planned.append(
            {
                **identity,
                "reference_half_width_limit_W": width,
                "maximum_span_K": 2,
                "reference_regime": "test-regime",
                "reference_temperature_coordinate": "T2",
            }
        )
        rows.append(
            {
                **identity,
                "cycle": "test",
                "independent_evidence_id": "test-meter-and-independent-thermometry",
                "estimation_journal_sha256": JOURNAL,
                "band_thermometer": band_thermometer,
                "heater_J": [10, 10],
                "object_background_J": [0, 0],
                "reference_correction_J": [4, 4],
                "reference_regime": "test-regime",
                "object_storage": [
                    {
                        "id": "object",
                        "capacity_J_per_K": [10, 10],
                        "calibration_temperature_K": [9, 12],
                        "capacity_calibration_id": "test-object",
                        "thermometer": obj,
                    }
                ],
                "stage_storage": [
                    {
                        "id": "stage",
                        "capacity_J_per_K": [4, 4],
                        "calibration_temperature_K": [7, 9],
                        "capacity_calibration_id": "test-stage",
                        "thermometer": stage,
                    }
                ],
            }
        )
    plan, estimates, input_path = (
        directory / f"{p}.json" for p in ("plan", "estimates", "measurements")
    )
    plan_digest = write(
        plan,
        {
            "schema_version": 1,
            "temperature_coordinate": band_thermometer["temperature_coordinate"],
            "suitability_profile": "strict",
            "reference_origin": "test_only",
            "coverage": {
                "target": "19/20",
                "risk_above": ".05",
                "risk_below": ".05",
                "reference_risk": 0,
            },
            "cycles": [{"id": "test", "rows": planned}],
        },
    )
    estimate_digest = write(
        estimates,
        {
            "schema_version": 1,
            "plan_sha256": plan_digest,
            "cycles": [{"id": "test", "journal_sha256": JOURNAL, "report": None}],
        },
    )
    measurements = {
        "schema_version": 1,
        "plan_sha256": plan_digest,
        "estimates_sha256": estimate_digest,
        "origin": "test_only",
        "rows": deepcopy(rows),
    }
    if change:
        change(measurements)
    write(input_path, measurements)
    return plan, estimates, input_path


@pytest.mark.parametrize(
    ("cooling", "expected"),
    [(False, (0, "-1/5", "1/5")), (True, (2, "11/5", "13/5"))],
)
def test_signed_heating_and_cooling_have_different_watt_bands(
    tmp_path, cooling, expected
):
    result = build_references(*make_case(tmp_path, cooling=cooling))
    assert [row["target"] for row in result["rows"]] == list(TARGETS)
    assert [row["interval_W"] for row in result["rows"]] == [
        (Fraction(value), Fraction(value)) for value in expected
    ]


@pytest.mark.parametrize(
    ("missing", "available"),
    [
        ("object_background_J", {"N", "Q_2"}),
        ("stage_storage", {"q_c"}),
        ("reference_correction_J", {"q_c", "N"}),
        ("object_storage", set()),
    ],
)
def test_unknown_term_withholds_only_dependent_targets(tmp_path, missing, available):
    def remove(document):
        for row in document["rows"]:
            row.pop(missing)
            row["actual_stage_background_J"] = [0, 0]

    reference = build_references(*make_case(tmp_path, change=remove))
    assert {row["target"] for row in reference["rows"]} == available
    assert len(reference["reference_details"]) == 3


def test_reference_correction_is_used_once_when_object_background_is_nonzero(tmp_path):
    def change(document):
        for row in document["rows"]:
            row["object_background_J"] = [2, 2]

    reference = build_references(*make_case(tmp_path, change=change))
    assert [row["interval_W"][0] for row in reference["rows"]] == [
        Fraction("1/5"),
        Fraction("-1/5"),
        Fraction("1/5"),
    ]


@pytest.mark.parametrize(("width", "included"), [("1/5", True), ("199/1000", False)])
def test_cooling_capacity_product_and_frozen_half_width(tmp_path, width, included):
    def vary(document):
        document["rows"][0]["object_storage"][0]["capacity_J_per_K"] = [8, 12]

    result = build_references(
        *make_case(tmp_path, cooling=True, width=width, change=vary, targets=("q_c",))
    )
    (detail,) = result["reference_details"]
    assert detail["interval_W"] == (Fraction("1.8"), Fraction("2.2"))
    assert bool(result["rows"]) == included


@pytest.mark.parametrize(
    ("attribute", "message"),
    [
        ("origin", "reference origin"),
        ("window", "absent from the frozen plan"),
        ("journal", "different estimator journal"),
        ("hash", "SHA-256 mismatch"),
        ("regime", "different reference regime"),
        ("duplicate", "inventories overlap"),
    ],
)
def test_rejects_mismatched_frozen_evidence(tmp_path, attribute, message):
    def change(document):
        first = document["rows"][0]
        if attribute == "origin":
            document["origin"] = "physical"
        elif attribute == "window":
            first["window_s"] = [1, 10]
        elif attribute == "journal":
            first["estimation_journal_sha256"] = "a" * 64
        elif attribute == "hash":
            first["band_thermometer"]["sha256"] = "a" * 64
        elif attribute == "regime":
            document["rows"][2]["reference_regime"] = "other-regime"
        else:
            document["rows"][1]["stage_storage"][0]["id"] = "object"

    with pytest.raises(ValueError, match=message):
        build_references(*make_case(tmp_path, change=change))


def test_material_calibration_and_empty_inventory_gate_storage(tmp_path):
    def change(document):
        document["rows"][0]["object_storage"][0]["calibration_temperature_K"] = [
            10,
            "10.5",
        ]
        document["rows"][1]["stage_storage"] = []

    reference = build_references(*make_case(tmp_path, change=change))
    assert [row["target"] for row in reference["rows"]] == ["Q_2"]
    first, second, _ = reference["reference_details"]
    assert "outside storage calibration" in first["reason"]
    assert "unqualified storage inventory" == second["reason"]


def test_continuous_temperature_support_gates_reference_eligibility(tmp_path):
    def change(document):
        descriptor = document["rows"][0]["band_thermometer"]
        path = tmp_path / descriptor["path"]
        thermometer_input = json.loads(path.read_bytes())
        thermometer_input["rate_bound_K_per_s"] = 1
        descriptor["sha256"] = write(path, thermometer_input)

    reference = build_references(*make_case(tmp_path, change=change, targets=("q_c",)))
    assert not reference["rows"]
    assert (
        reference["reference_details"][0]["reason"]
        == "planned temperature band or span not certified"
    )


def test_generated_reference_file_is_consumed_by_frozen_family(tmp_path):
    plan, estimates, measurements = make_case(tmp_path, targets=("q_c",))
    output = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "formal.holdout.reference_watts",
            plan,
            estimates,
            measurements,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    path = tmp_path / "references.json"
    path.write_bytes(output.stdout)
    frozen = read_frozen_family(plan, estimates, path)
    assert list(frozen.references.values()) == [(0, 0)]
    counts = audit(plan, estimates, path)["conditional_assessment"]
    assert (counts["planned_cycles"], counts["possible_pass"]) == (1, 0)
    document = json.loads(path.read_bytes())
    document["origin"] = "physical"
    write(path, document)
    with pytest.raises(ValueError, match="reference origin disagrees"):
        read_frozen_family(plan, estimates, path)


def link_background(tmp_path, row, break_field=None):
    reference_source = row["stage_storage"][0]["thermometer"]
    row["reference_thermometer"] = dict(reference_source)
    row.pop("reference_correction_J")
    document = {
        "schema_version": 1,
        "origin": "test_only",
        "reference_regime": "test-regime",
        "temperature_coordinate": "T2",
        "thermometer": reference_source,
        "cell_edges_s": [0, 3, 10],
        "calibration": {
            "id": "test-stage-2-reference",
            "temperature_coordinate": "T2",
            "domain_K": BAND,
            "slope_W_per_K": 0,
            "anchors": [
                {
                    "temperature_K": 8,
                    "temperature_error_K": 0,
                    "reference_background_W": ["0.4", "0.4"],
                }
            ],
        },
    }
    if break_field == "regime":
        document["reference_regime"] = "elsewhere"
    elif break_field == "origin":
        document["origin"] = "physical"
    elif break_field == "thermometer":
        row["reference_thermometer"]["sha256"] = "9" * 64
    elif break_field == "coordinate":
        row["reference_thermometer"]["temperature_coordinate"] = "Tobj"
    elif break_field == "two_sources":
        row["reference_correction_J"] = [4, 4]
    path = tmp_path / "reference-background.json"
    row["reference_background"] = {"path": path.name, "sha256": write(path, document)}


def test_anchored_q2_uses_separately_frozen_stage2_coordinate(tmp_path):
    def link(measurements):
        link_background(tmp_path, measurements["rows"][0])

    result = build_references(
        *make_case(tmp_path, change=link, targets=("Q_2",), object_band=True)
    )
    (reference,) = result["rows"]
    assert reference["temperature_band_K"] == (9, 12)
    assert reference["interval_W"] == (Fraction("0.2"), Fraction("0.2"))
    (details,) = result["reference_details"]
    assert details["reference_correction"]["method"] == "temperature_anchors"
    assert details["reference_correction"]["correction_J"] == (4, 4)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("regime", "same origin, regime, window and thermometer"),
        ("origin", "same origin, regime, window and thermometer"),
        ("thermometer", "SHA-256 mismatch"),
        ("coordinate", "planned stage-2 coordinate"),
        ("two_sources", "single reference correction source"),
    ],
)
def test_q2_rejects_incompatible_linked_anchor_inputs(tmp_path, field, message):
    def link(measurements):
        link_background(tmp_path, measurements["rows"][0], field)

    with pytest.raises(ValueError, match=message):
        build_references(*make_case(tmp_path, change=link, targets=("Q_2",)))


def link_heater(tmp_path, row, break_field=None):
    row.pop("heater_J")
    journal = "a" * 64
    document = {
        "schema_version": 1,
        "origin": "test_only",
        "source_journal_sha256": journal,
        "evidence_id": "test-independent-electrical-calibration",
        "boundary": "object_to_stage2",
        "window_s": [0, 10],
        "branches": [
            {
                "id": "test-branch",
                "physical_boundary": "heater_sense",
                "voltage_channel": "U",
                "current_channel": "I",
                "current_sign": 1,
                "nonnegative_terminal_power": True,
                "segments": [
                    {
                        "kind": "bounded_transition",
                        "window_s": [0, 10],
                        "terminal_power_W": [1, 1],
                        "bound_evidence_id": "test-independent-power-bound",
                    }
                ],
            }
        ],
    }
    if break_field == "origin":
        document["origin"] = "physical"
    elif break_field == "journal":
        document["source_journal_sha256"] = "c" * 64
    elif break_field == "window":
        document["window_s"] = [0, 9]
        document["branches"][0]["segments"][0]["window_s"] = [0, 9]
    elif break_field == "two_sources":
        row["heater_J"] = [10, 10]
    path = tmp_path / "electrical.json"
    row["heater_energy"] = {
        "path": path.name,
        "sha256": write(path, document),
        "source_journal_sha256": journal,
    }


def test_electrical_energy_feeds_all_three_target_bands(tmp_path):
    def link(measurements):
        for row in measurements["rows"]:
            link_heater(tmp_path, row)

    result = build_references(*make_case(tmp_path, change=link))
    assert [row["interval_W"][0] for row in result["rows"]] == [
        0,
        Fraction("-0.2"),
        Fraction("0.2"),
    ]
    assert all(
        row["heater_energy"]["heater_J"] == (10, 10)
        and row["heater_energy"]["method"] == "terminal_voltage_current"
        for row in result["reference_details"]
    )


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("origin", "same origin, window and electrical journal"),
        ("journal", "same origin, window and electrical journal"),
        ("window", "same origin, window and electrical journal"),
        ("two_sources", "single heater energy source"),
    ],
)
def test_reference_rejects_incompatible_heater_certificate(tmp_path, field, message):
    def link(measurements):
        link_heater(tmp_path, measurements["rows"][0], field)

    with pytest.raises(ValueError, match=message):
        build_references(*make_case(tmp_path, change=link, targets=("q_c",)))
