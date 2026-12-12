import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.assess_family import audit, read_frozen_family, read_frozen_plan
    from formal.holdout.joint_offset import ShiftedStorage, corner_extremum
    from formal.holdout.reference_readiness import audit as reference_readiness
    from formal.holdout.reference_watts import (
        BOUNDARIES,
        MissingReference,
        build_references,
        compatible_offset,
        curve_storage,
    )


TARGETS = ("q_c", "N", "Q_2")
WINDOW = [0, 10]
BAND = [7, 9]
JOURNAL = "b" * 64
PASSPORT = "a" * 64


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
            "cycles": [{"id": "test", "rows": planned, "passport_sha256": PASSPORT}],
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


def link_capacity_curve(directory, node, *, role="object", **overrides):
    node.pop("capacity_J_per_K")
    node.pop("calibration_temperature_K")
    curve = {
        "schema_version": 1,
        "origin": "test_only",
        "node_id": node["id"],
        "storage_role": role,
        "capacity_calibration_id": node["capacity_calibration_id"],
        "temperature_coordinate": node["thermometer"]["temperature_coordinate"],
        "passport_sha256": PASSPORT,
        "coverage": "pointwise",
        "knots": [
            {"temperature_K": t, "capacity_J_per_K": band}
            for t, band in [(9, [8, 9]), ("21/2", [10, 12]), (12, [14, 16])]
        ],
        **overrides,
    }
    path = directory / f"{role}-capacity.json"
    node["capacity_curve"] = {"path": path.name, "sha256": write(path, curve)}
    return node


def joint_offset_case(directory, *, offset_band=(-1, 1), **overrides):
    knots = [{"temperature_K": t, "capacity_J_per_K": [t, t]} for t in (3, 7, 11)]
    sources = {"group": "c" * 64, "object": "d" * 64, "stage": "e" * 64}

    def link(measurements):
        for row in measurements["rows"]:
            row["heater_J"] = ["19/2", "21/2"]
            other = deepcopy(row["stage_storage"][0])
            other.update(id="other", capacity_J_per_K=[2, 2])
            row["stage_storage"].append(other)
            members = []
            for role, endpoints in (("object", [8, 9]), ("stage", [6, 5])):
                node = row[f"{role}_storage"][0]
                coordinate = f"T-{role}"
                therm = thermometer(directory, coordinate, endpoints, "1/10", [3, 11])
                therm_path = directory / therm["path"]
                readings = json.loads(therm_path.read_bytes())
                for sample in readings["samples"]:
                    sample["reading_error_K"] = 1
                therm["sha256"] = write(therm_path, readings)
                node["thermometer"] = therm
                link_capacity_curve(directory, node, role=role, knots=knots)
                offset_path = directory / f"{role}-offset.json"
                offset = {
                    "schema_version": 1,
                    "model": "common_additive_at_endpoints",
                    "origin": "test_only",
                    "passport_sha256": PASSPORT,
                    "node_id": node["id"],
                    "storage_role": role,
                    "temperature_coordinate": coordinate,
                    "temperature_input_sha256": therm["sha256"],
                    "temperature_journal_sha256": therm["source_journal_sha256"],
                    "window_s": WINDOW,
                    "source_journal_sha256": sources[role],
                    "offset_K": [-1, 1],
                    "endpoint_nominal_K": endpoints,
                    "endpoint_residual_K": [[0, 0], [0, 0]],
                }
                node["common_temperature_offset"] = {
                    "path": offset_path.name,
                    "sha256": write(offset_path, offset),
                    "source_journal_sha256": sources[role],
                }
                members.append(
                    {
                        "node_id": node["id"],
                        "storage_role": role,
                        "capacity_input_sha256": node["capacity_curve"]["sha256"],
                        "offset_input_sha256": node["common_temperature_offset"][
                            "sha256"
                        ],
                    }
                )
            scope = {
                "schema_version": 1,
                "model": "one_additive_offset_for_all_listed_endpoints",
                "origin": "test_only",
                "passport_sha256": PASSPORT,
                "cycle": "test",
                "estimation_journal_sha256": JOURNAL,
                "source_journal_sha256": sources["group"],
                "window_s": WINDOW,
                "targets": ["N", "Q_2"],
                "boundary": BOUNDARIES["N"],
                "offset_K": offset_band,
                "members": members,
                **overrides,
            }
            group_path = directory / "joint-offset.json"
            row["independent_source_journal_sha256"] = list(sources.values())
            row["joint_temperature_offset_groups"] = [
                {
                    "path": group_path.name,
                    "sha256": write(group_path, scope),
                    "source_journal_sha256": sources["group"],
                }
            ]

    return make_case(directory, targets=("N", "Q_2"), width="1/20", change=link)


def test_joint_offset_releases_both_coupled_targets_at_frozen_width(tmp_path):
    paths = joint_offset_case(tmp_path)
    expected = [
        (Fraction(11, 20), Fraction(13, 20)),
        (Fraction(19, 20), Fraction(21, 20)),
    ]
    assert [row["interval_W"] for row in build_references(*paths)["rows"]] == expected
    for row, band in zip(
        build_references(*paths, diagnostic=True)["diagnostics"], expected, strict=True
    ):
        assert row["candidate_interval_W"] == band
        assert row["meets_reference_conditions"]
        assert row["remaining_half_width_W"] == 0
        assert not row["missing_terms"]
        (joint,) = [
            term for term in row["qualified_terms"] if term["term"] == "joint_storage"
        ]
        assert joint["signed_energy_J"] == (-3, -3)
        assert joint["evidence"]["individual_subtotal_J"] == (1, 5)
        (standalone,) = [term for term in row["qualified_terms"] if "node_id" in term]
        assert standalone["node_id"] == "other" and standalone["signed_energy_J"] == (
            -1,
            -1,
        )

    measurements = json.loads(paths[2].read_bytes())
    for row in measurements["rows"]:
        del row["joint_temperature_offset_groups"]
    write(paths[2], measurements)
    assert build_references(*paths)["rows"] == []
    independent = build_references(*paths, diagnostic=True)["diagnostics"]
    assert [row["known_half_width_J"] for row in independent] == [Fraction(5, 2)] * 2
    assert all(not row["meets_reference_conditions"] for row in independent)


@pytest.mark.parametrize(
    ("offset_band", "drop_source", "reason"),
    [
        ((2, 3), False, "no common offset"),
        ((-1, 1), True, "no independent source"),
    ],
)
def test_unqualified_joint_offset_keeps_individual_diagnostic_bands(
    tmp_path, offset_band, drop_source, reason
):
    paths = joint_offset_case(tmp_path, offset_band=offset_band)
    if drop_source:
        measurements = json.loads(paths[2].read_bytes())
        for row in measurements["rows"]:
            row["independent_source_journal_sha256"].pop()
        write(paths[2], measurements)
    assert build_references(*paths)["rows"] == []
    for row in build_references(*paths, diagnostic=True)["diagnostics"]:
        (missing,) = row["missing_terms"]
        assert missing["term"] == "joint_storage" and reason in missing["reason"]
        assert {
            term["node_id"] for term in row["qualified_terms"] if "node_id" in term
        } == {
            "object",
            "stage",
            "other",
        }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("estimation_journal_sha256", "9" * 64),
        ("window_s", [0, 5]),
        ("targets", ["q_c", "N"]),
    ],
)
def test_joint_offset_rejects_other_frozen_scope(tmp_path, field, value):
    with pytest.raises(ValueError, match="joint offset calibration differs"):
        build_references(*joint_offset_case(tmp_path, **{field: value}))


def test_joint_offset_rejects_groups_that_share_storage_members(tmp_path):
    paths = joint_offset_case(tmp_path)
    measurements = json.loads(paths[2].read_bytes())
    groups = measurements["rows"][0]["joint_temperature_offset_groups"]
    groups.append(groups[0])
    write(paths[2], measurements)
    with pytest.raises(ValueError, match="joint storage groups overlap"):
        build_references(*paths)


def test_joint_offset_rejects_rebinding_an_individual_calibration(tmp_path):
    paths = joint_offset_case(tmp_path)
    measurements = json.loads(paths[2].read_bytes())
    descriptor = measurements["rows"][0]["joint_temperature_offset_groups"][0]
    group_path = tmp_path / descriptor["path"]
    group = json.loads(group_path.read_bytes())
    group["members"][0]["offset_input_sha256"] = "9" * 64
    descriptor["sha256"] = write(group_path, group)
    write(paths[2], measurements)
    with pytest.raises(ValueError, match="joint storage member digest mismatch"):
        build_references(*paths)


def test_joint_offset_searches_cell_interior_for_stationary_point():
    # C(T) is V-shaped with a knot at 5 K, so the integral over [4+δ, 6+δ]
    # has its minimum at δ=0, inside the cell between the offset breakpoints.
    knots = tuple(
        (Fraction(t), (Fraction(c), Fraction(c))) for t, c in ((2, 4), (5, 1), (8, 4))
    )
    lower, upper = Fraction(-2), Fraction(2)
    start, end = (Fraction(4),) * 2, (Fraction(6),) * 2
    node = ShiftedStorage(knots, start, end, (lower, upper))
    assert corner_extremum([node], (lower, upper), 0) == (3, 0)
    assert corner_extremum([node], (lower, upper), 1)[0] == 6
    reversed_node = ShiftedStorage(knots, end, start, (lower, upper))
    assert corner_extremum([reversed_node], (lower, upper), 1) == (-3, 0)


@pytest.mark.parametrize("cooling", [False, True])
def test_capacity_curve_crosses_knot_and_feeds_all_watt_balances(tmp_path, cooling):
    def link(measurements):
        for row in measurements["rows"]:
            link_capacity_curve(tmp_path, row["object_storage"][0])

    report = build_references(*make_case(tmp_path, cooling=cooling, change=link))
    storage = (
        (Fraction(-145, 12), Fraction(-61, 6))
        if cooling
        else (Fraction(61, 6), Fraction(145, 12))
    )
    q_c = tuple((10 - endpoint) / 10 for endpoint in reversed(storage))
    stage = Fraction(-1 if cooling else 1, 5)
    assert [row["interval_W"] for row in report["rows"]] == [
        q_c,
        tuple(q - stage for q in q_c),
        tuple(q - stage + Fraction(2, 5) for q in q_c),
    ]
    for row in report["reference_details"]:
        (curve,) = row["storage_calibrations"]
        assert curve["storage_J"] == curve["endpoint_storage_J"] == storage
        assert curve["passport_sha256"] == PASSPORT
        assert curve["temperature_input_sha256"]
        assert curve["capacity_input_sha256"]


def offset_case(directory, *, cooling=False, slope=1, **overrides):
    source_journal = "d" * 64

    def link(measurements):
        thermometer_path = directory / "Tobj.json"
        thermometer = json.loads(thermometer_path.read_bytes())
        thermometer["rate_bound_K_per_s"] = "1/5"
        for sample in thermometer["samples"]:
            sample["reading_error_K"] = "1/10"
        input_digest = write(thermometer_path, thermometer)
        for row in measurements["rows"]:
            node = row["object_storage"][0]
            node["thermometer"]["sha256"] = input_digest
            link_capacity_curve(
                directory,
                node,
                knots=[
                    {
                        "temperature_K": t,
                        "capacity_J_per_K": [10 + slope * (t - 10)] * 2,
                    }
                    for t in (9, 12)
                ],
            )
            path = directory / "common-offset.json"
            evidence = {
                "schema_version": 1,
                "model": "common_additive_at_endpoints",
                "origin": "test_only",
                "passport_sha256": PASSPORT,
                "node_id": node["id"],
                "storage_role": "object",
                "temperature_coordinate": "Tobj",
                "temperature_input_sha256": input_digest,
                "temperature_journal_sha256": node["thermometer"][
                    "source_journal_sha256"
                ],
                "window_s": WINDOW,
                "source_journal_sha256": source_journal,
                "offset_K": ["-1/10", "1/10"],
                "endpoint_nominal_K": [11, 10] if cooling else [10, 11],
                "endpoint_residual_K": [[0, 0], [0, 0]],
                **overrides,
            }
            node["common_temperature_offset"] = {
                "path": path.name,
                "sha256": write(path, evidence),
                "source_journal_sha256": source_journal,
            }

    return make_case(directory, cooling=cooling, width="1/20", change=link)


@pytest.mark.parametrize("cooling", [False, True])
@pytest.mark.parametrize("slope", [0, 1])
def test_common_offset_changes_only_storage_budget_in_all_targets(
    tmp_path, cooling, slope
):
    paths = offset_case(tmp_path, cooling=cooling, slope=slope)
    measurements = json.loads(paths[2].read_bytes())
    report = build_references(*paths)
    center = (-1 if cooling else 1) * (10 + Fraction(slope, 2))
    radius = Fraction(slope, 10)
    expected_storage = center - radius, center + radius
    expected_thermal = tuple((10 - end) / 10 for end in reversed(expected_storage))
    expected_net = tuple(
        q + Fraction(1 if cooling else -1, 5) for q in expected_thermal
    )
    assert [row["interval_W"] for row in report["rows"]] == [
        expected_thermal,
        expected_net,
        tuple(q + Fraction(2, 5) for q in expected_net),
    ]
    for row in report["reference_details"]:
        (curve,) = row["storage_calibrations"]
        assert curve["storage_J"] == expected_storage
        details = curve["common_temperature_offset"]
        assert details["compatible_offset_K"] == (-Fraction(1, 10), Fraction(1, 10))
        assert details["envelope_slope_J_per_K2"] == slope
        assert details["shift_error_J"] == (radius, radius)
        assert details["source_journal_sha256"] == "d" * 64

    for row in measurements["rows"]:
        del row["object_storage"][0]["common_temperature_offset"]
    write(paths[2], measurements)
    assert build_references(*paths)["rows"] == []


def test_shared_offset_projection_uses_both_endpoints_and_the_change_bound():
    observed = {
        "endpoint_temperature_K": ((10, 10), (10, 11)),
        "signed_temperature_change_K": (0, Fraction(1, 2)),
    }
    assert compatible_offset((-2, 2), (10, 11), (11, 12), observed) == (
        -1,
        Fraction(-1, 2),
    )
    with pytest.raises(MissingReference, match="contradicts window thermometry"):
        compatible_offset((0, 1), (10, 11), (11, 12), observed)
    with pytest.raises(MissingReference, match="contradicts signed temperature change"):
        compatible_offset((-2, 2), (9, 9), (11, 12), observed)


def test_common_offset_keeps_residual_endpoint_errors_and_applies_width_limit(tmp_path):
    paths = offset_case(tmp_path, endpoint_residual_K=[["-1/20", "1/20"]] * 2)
    report = build_references(*paths)
    assert report["rows"] == []
    for row in report["reference_details"]:
        (curve,) = row["storage_calibrations"]
        details = curve["common_temperature_offset"]
        assert details["shift_error_J"] == (Fraction(9, 100), Fraction(11, 100))
        assert curve["storage_J"] == (Fraction("9.36"), Fraction("11.66"))


def test_common_offset_withholds_transition_outside_calibration(tmp_path):
    paths = offset_case(tmp_path, endpoint_residual_K=[[-3, 3], [0, 0]])
    report = build_references(*paths)
    assert report["rows"] == []
    assert all(
        "offset envelope outside storage calibration" in row["reason"]
        for row in report["reference_details"]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "separate_offsets"),
        ("window_s", [0, 9]),
        ("origin", "physical"),
        ("node_id", "other-object"),
        ("storage_role", "stage"),
        ("temperature_input_sha256", "e" * 64),
        ("temperature_journal_sha256", "e" * 64),
        ("source_journal_sha256", "e" * 64),
        ("passport_sha256", "e" * 64),
    ],
)
def test_common_offset_requires_same_window_and_qualified_source(
    tmp_path, field, value
):
    paths = offset_case(tmp_path, **{field: value})
    with pytest.raises(ValueError, match="shared offset calibration differs"):
        build_references(*paths)


@pytest.mark.parametrize("collapse", [False, True])
def test_curve_intersects_endpoint_enclosure_with_signed_change(tmp_path, collapse):
    node = link_capacity_curve(
        tmp_path,
        {
            "id": "object",
            "capacity_calibration_id": "test-capacity",
            "capacity_J_per_K": [8, 16],
            "calibration_temperature_K": [9, 12],
            "thermometer": {
                "temperature_coordinate": "Tobj",
                "sha256": "c" * 64,
                "source_journal_sha256": JOURNAL,
            },
        },
    )
    delta = Fraction(0 if collapse else 1, 10)
    report = curve_storage(
        tmp_path,
        node,
        {
            "extremal_temperature_K": (Fraction(10), Fraction(21, 2)),
            "endpoint_temperature_K": ((Fraction(10), Fraction(21, 2)),) * 2,
            "signed_temperature_change_K": (-delta, delta),
        },
        "object",
        {"origin": "test_only", "passport_sha256": PASSPORT},
    )
    assert report["endpoint_storage_J"] == (-Fraction(23, 4), Fraction(23, 4))
    assert report["storage_J"] == (-12 * delta, 12 * delta)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("passport_sha256", "d" * 64),
        ("temperature_coordinate", "T2"),
        ("capacity_calibration_id", "unrelated-calibration"),
        ("storage_role", "stage"),
        ("node_id", "different-node"),
        ("origin", "physical"),
    ],
)
def test_curve_rejects_calibration_for_other_scope(tmp_path, field, value):
    def link(measurements):
        link_capacity_curve(
            tmp_path, measurements["rows"][0]["object_storage"][0], **{field: value}
        )

    with pytest.raises(ValueError, match="capacity curve scope"):
        build_references(*make_case(tmp_path, change=link, targets=("q_c",)))


def test_curve_rejects_other_verified_campaign_passport(tmp_path):
    def link(measurements):
        link_capacity_curve(tmp_path, measurements["rows"][0]["object_storage"][0])

    paths = make_case(tmp_path, change=link, targets=("q_c",))
    with pytest.raises(ValueError, match="conflicting passport"):
        build_references(*paths, passport_sha256="d" * 64)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("hash", "SHA-256 mismatch"),
        ("journal", "source journal differs"),
        ("flat", "single storage calibration"),
        ("duplicate", "increasing knots"),
        ("zero", "positive bands"),
    ],
)
def test_curve_rejects_invalid_bytes_or_knots(tmp_path, field, message):
    def link(measurements):
        node = measurements["rows"][0]["object_storage"][0]
        link_capacity_curve(tmp_path, node, source_journal_sha256=JOURNAL)
        path = tmp_path / node["capacity_curve"]["path"]
        curve = json.loads(path.read_bytes())
        node["capacity_curve"]["source_journal_sha256"] = JOURNAL
        if field == "hash":
            path.write_bytes(path.read_bytes() + b"\n")
        elif field == "journal":
            node["capacity_curve"]["source_journal_sha256"] = "e" * 64
        elif field == "flat":
            node["capacity_J_per_K"] = [10, 11]
        else:
            if field == "duplicate":
                curve["knots"][1]["temperature_K"] = curve["knots"][0]["temperature_K"]
            else:
                curve["knots"][1]["capacity_J_per_K"] = [0, 5]
            node["capacity_curve"]["sha256"] = write(path, curve)

    with pytest.raises(ValueError, match=message):
        build_references(*make_case(tmp_path, change=link, targets=("q_c",)))


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("coverage", "knots_only", "between knots"),
        (
            "knots",
            [{"temperature_K": t, "capacity_J_per_K": [10, 12]} for t in (10, "21/2")],
            "temperature support outside",
        ),
    ],
)
def test_curve_reports_missing_physical_coverage(tmp_path, key, value, reason):
    def link(measurements):
        node = measurements["rows"][0]["stage_storage"][0]
        link_capacity_curve(tmp_path, node, role="stage", **{key: value})

    report = build_references(*make_case(tmp_path, change=link, targets=("N",)))
    assert report["rows"] == []
    assert reason in report["reference_details"][0]["reason"]


@pytest.mark.parametrize("cooling", [False, True])
def test_diagnostic_ledger_matches_reference_signs_and_width(tmp_path, cooling):
    def link(measurements):
        for row in measurements["rows"]:
            link_capacity_curve(tmp_path, row["object_storage"][0])
            row["object_background_J"] = [2, 2]

    paths = make_case(tmp_path, cooling=cooling, change=link)
    diagnostic = build_references(*paths, diagnostic=True)
    assert diagnostic["kind"] == "reference_budget_diagnostic"
    assert "rows" not in diagnostic
    references = build_references(*paths)
    assert len(references["rows"]) == len(diagnostic["diagnostics"]) == 3
    for row, issued in zip(diagnostic["diagnostics"], references["rows"], strict=True):
        assert row["meets_reference_conditions"]
        assert row["missing_terms"] == []
        assert row["candidate_interval_W"] == issued["interval_W"]
        assert row["known_half_width_J"] == Fraction(23, 24)
        assert row["remaining_half_width_J"] == Fraction(25, 24)
    assert {
        term["term"] for term in diagnostic["diagnostics"][2]["qualified_terms"]
    } == {"heater_energy", "object_storage", "stage_storage", "reference_correction"}


@pytest.mark.parametrize(
    ("heater", "remaining"),
    [(None, 2), ([9, 11], 1), ([8, 12], 0), ([7, 13], -1)],
)
def test_diagnostic_ledger_keeps_all_missing_terms_and_one_shared_budget(
    tmp_path, heater, remaining
):
    def remove(measurements):
        for row in measurements["rows"]:
            row["object_background_J"] = None
            row.pop("stage_storage")
            row["heater_J"] = heater

    paths = make_case(tmp_path, cooling=True, change=remove)
    report = build_references(*paths, diagnostic=True)
    rows = report["diagnostics"]
    assert len(rows) == 3
    for row, expected in zip(
        rows, ["object_background", "stage_storage", "stage_storage"], strict=True
    ):
        missing = {term["term"] for term in row["missing_terms"]}
        assert missing == (
            {expected, "heater_energy"} if heater is None else {expected}
        )
        assert row["known_terms_fit_width_limit"] == (remaining >= 0)
        assert row["remaining_half_width_J"] == Fraction(remaining)
        assert row["remaining_half_width_W"] == Fraction(remaining, 10)
        assert "candidate_interval_W" not in row
        assert not row["meets_reference_conditions"]
        term = next(i for i in row["qualified_terms"] if i["term"] == "object_storage")
        assert term["signed_energy_J"] == (10, 10)
    terms = {term["term"] for term in rows[2]["qualified_terms"]}
    assert "reference_correction" in terms
    assert build_references(*paths)["rows"] == []


def test_diagnostic_ledger_budget_equality_and_excess(tmp_path):
    def set_heater(measurements):
        for row in measurements["rows"]:
            row["heater_J"] = [8, 12] if row["target"] == "q_c" else [7, 12]

    paths = make_case(tmp_path, change=set_heater)
    diag = build_references(*paths, diagnostic=True)["diagnostics"]
    assert [row["remaining_half_width_J"] for row in diag] == [
        0,
        Fraction(-1, 2),
        Fraction(-1, 2),
    ]
    assert [row["meets_reference_conditions"] for row in diag] == [True, False, False]
    assert diag[0]["candidate_interval_W"] == (Fraction(-1, 5), Fraction(1, 5))
    assert [row["target"] for row in build_references(*paths)["rows"]] == ["q_c"]


def test_diagnostic_ledger_retains_valid_node_when_another_is_unresolved(tmp_path):
    def retain(measurements):
        row = measurements["rows"][0]
        first = row["object_storage"][0]
        first["capacity_J_per_K"] = [9, 11]
        row["object_storage"].append(
            first
            | {
                "id": "second",
                "capacity_calibration_id": None,
            }
        )

    (row,) = build_references(
        *make_case(tmp_path, change=retain, targets=("q_c",)), diagnostic=True
    )["diagnostics"]
    assert row["missing_terms"] == [
        {
            "term": "object_storage",
            "node_id": "second",
            "reason": "missing capacity_calibration_id",
        }
    ]
    assert row["remaining_half_width_J"] == 1
    assert row["known_signed_sum_J"] == (-1, 1)


def test_diagnostic_ledger_rejects_duplicate_declared_node_even_if_unresolved(tmp_path):
    def conflict(measurements):
        row = measurements["rows"][0]
        row["stage_storage"][0]["id"] = row["object_storage"][0]["id"]
        row["stage_storage"][0].pop("capacity_J_per_K")
        row.pop("heater_J")

    paths = make_case(tmp_path, change=conflict, targets=("N",))
    with pytest.raises(ValueError, match="storage inventories overlap"):
        build_references(*paths, diagnostic=True)


def test_diagnostic_ledger_still_checks_other_artifacts_when_heater_is_missing(
    tmp_path,
):
    def conflict(measurements):
        row = measurements["rows"][0]
        row.pop("heater_J")
        row["stage_storage"][0]["thermometer"]["sha256"] = "0" * 64

    paths = make_case(tmp_path, change=conflict, targets=("N",))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_references(*paths, diagnostic=True)


def test_diagnostic_ledger_retains_energy_when_temperature_support_is_inconsistent(
    tmp_path,
):
    def inconsistent(measurements):
        row = measurements["rows"][0]
        row["band_thermometer"] = thermometer(
            tmp_path, "separate", [8, 9], "1/20", BAND
        )
        path = tmp_path / "separate.json"
        data = json.loads(path.read_bytes())
        data["temperature_coordinate"] = "T2"
        row["band_thermometer"]["temperature_coordinate"] = "T2"
        row["band_thermometer"]["sha256"] = write(path, data)

    paths = make_case(tmp_path, change=inconsistent, targets=("q_c",))
    (row,) = build_references(*paths, diagnostic=True)["diagnostics"]
    assert row["temperature_support"]["status"] == "inconsistent"
    assert len(row["qualified_terms"]) == 3
    assert not row["meets_reference_conditions"]
    assert "candidate_interval_W" not in row


def test_diagnostic_cli_retains_wholly_absent_measurement_row(tmp_path):
    paths = make_case(
        tmp_path, targets=("N",), change=lambda document: document["rows"].clear()
    )
    command = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.reference_watts",
        "--diagnostic-ledger",
        *paths,
    ]
    report = json.loads(
        subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    )
    (row,) = report["diagnostics"]
    assert "rows" not in report
    assert not row["measurement_row_supplied"]
    assert row["qualified_terms"] == []
    assert row["known_signed_sum_J"] is None
    assert row["remaining_half_width_J"] == "2"
    assert row["temperature_support"]["status"] == "unavailable"
    assert {term["term"] for term in row["missing_terms"]} == {
        "heater_energy",
        "object_storage",
        "stage_storage",
    }


def readiness_family(paths, variants):
    plan_path, estimates_path, measurements_path = paths
    plan, receipt, measured = (json.loads(path.read_bytes()) for path in paths)
    planned_row = plan["cycles"][0]["rows"][0]
    measured_row = measured["rows"][0]
    plan["absolute_accuracy"] = [
        {
            "id": "early-pass",
            "operating_regime": "cooldown",
            "window_family": "contact",
            "minimum_fraction": "9/10",
            "error_limit_W": "1/2",
            "estimator_half_width_limit_W": "1/5",
        }
    ]
    plan["cycles"], receipt["cycles"], measured["rows"] = [], [], []
    for cycle, changes, evidence in variants:
        digest = hashlib.sha256(f"run-{cycle}".encode()).hexdigest()
        cycle_plan = {
            "id": cycle,
            "rows": [planned_row | {"accuracy_group": "early-pass"} | changes],
        }
        if cycle != "passport-absent":
            cycle_plan["passport_sha256"] = PASSPORT
        plan["cycles"].append(cycle_plan)
        receipt["cycles"].append(
            {"id": cycle, "report": None, "journal_sha256": digest}
        )
        if evidence is not None:
            measured["rows"].append(
                measured_row
                | changes
                | evidence
                | {
                    "cycle": cycle,
                    "estimation_journal_sha256": digest,
                }
            )
    receipt["plan_sha256"] = write(plan_path, plan)
    measured["plan_sha256"] = receipt["plan_sha256"]
    measured["estimates_sha256"] = write(estimates_path, receipt)
    write(measurements_path, measured)
    return paths


def readiness_thermometer(tmp_path, label, endpoints):
    directory = tmp_path / label
    directory.mkdir()
    descriptor = thermometer(directory, "T2", endpoints, "1/10", BAND)
    return {"band_thermometer": descriptor | {"path": f"{label}/T2.json"}}


def test_reference_ready_temperature_union_counts_overlap_once_and_keeps_denominator(
    tmp_path,
):
    paths = readiness_family(
        make_case(tmp_path, targets=("q_c",)),
        [
            ("ready-first", {}, readiness_thermometer(tmp_path, "same-a", [7, 8])),
            (
                "ready-second",
                {"window_s": ["0.0", "20/2"]},
                readiness_thermometer(tmp_path, "same-b", [7, 8]),
            ),
            (
                "budget-exceeded",
                {},
                readiness_thermometer(tmp_path, "outside", [8, 9])
                | {"heater_J": [0, 10]},
            ),
            ("missing", {}, None),
        ],
    )
    (group,) = reference_readiness(*paths)["groups"]
    assert group["planned_rows"] == 4
    assert group["measurement_rows_supplied"] == 3
    assert group["reference_ready_rows"] == 2
    assert group["reference_ready_fraction"] == Fraction(1, 2)
    assert group["temperature_status_counts"] == {"guaranteed": 3, "unavailable": 1}
    assert group["energy_complete_rows"] == 3
    assert group["known_width_exceeds_limit_rows"] == 1
    assert group["missing_term_rows_among_supplied"] == {}
    assert group["ready_temperature_coverage"] == {
        "guaranteed_intervals_K": [(7, 8)],
        "possible_intervals_K": [(7, 8)],
        "length_bounds_K": (1, 1),
        "fraction_bounds": (Fraction(1, 2), Fraction(1, 2)),
    }
    assert group["largest_width_deficit"] == {
        "J": 3,
        "W": Fraction(3, 10),
        "windows": [{"cycle": "budget-exceeded", "window_s": (0, 10)}],
    }
    assert "rows" not in reference_readiness(*paths)


def test_ready_plateau_has_zero_guaranteed_covered_length(tmp_path):
    paths = readiness_family(
        make_case(tmp_path, targets=("q_c",)),
        [
            (
                "plateau",
                {},
                readiness_thermometer(tmp_path, "constant-endpoints", [8, 8]),
            )
        ],
    )
    (group,) = reference_readiness(*paths)["groups"]
    assert group["reference_ready_fraction"] == 1
    assert group["ready_temperature_coverage"]["guaranteed_intervals_K"] == [(8, 8)]
    assert group["ready_temperature_coverage"]["fraction_bounds"] == (0, Fraction(1, 2))


def test_readiness_does_not_pool_duration_width_reference_regime_or_unknown_passport(
    tmp_path,
):
    paths = readiness_family(
        make_case(tmp_path, targets=("Q_2",)),
        [
            ("base", {}, None),
            ("passport-absent", {}, None),
            ("longer", {"window_s": [0, 20]}, None),
            ("different-width", {"reference_half_width_limit_W": "3/10"}, None),
            ("different-regime", {"reference_regime": "other-regime"}, None),
            (
                "different-coordinate",
                {"reference_temperature_coordinate": "T2_other"},
                None,
            ),
            (
                "unsupported",
                {"target": "q_c_minus_B_object", "boundary": "object_to_stage2"},
                None,
            ),
        ],
    )
    report = reference_readiness(*paths)
    groups = {group["cycle_ids"][0]: group for group in report["groups"]}
    assert len(groups) == 7
    assert groups["longer"]["window_duration_s"] == 20
    assert groups["different-width"]["reference_half_width_limit_W"] == Fraction(3, 10)
    assert groups["different-regime"]["reference_regime"] == "other-regime"
    assert (
        groups["different-coordinate"]["reference_temperature_coordinate"] == "T2_other"
    )
    assert groups["passport-absent"]["cycle_scope"] == "passport-absent"
    assert groups["base"]["reference_ready_fraction"] == 0
    assert groups["unsupported"]["reference_ready_fraction"] is None
    assert all(group["planned_rows"] == 1 for group in groups.values())


def test_readiness_counts_overlapping_blockers_and_all_largest_deficit_witnesses(
    tmp_path,
):
    paths = readiness_family(
        make_case(tmp_path, targets=("q_c",)),
        [
            ("at-limit", {}, {"heater_J": [8, 12]}),
            (
                "multiple-gaps",
                {},
                readiness_thermometer(tmp_path, "inconsistent", [7, 9])
                | {
                    "heater_J": [7, 13],
                    "object_background_J": None,
                    "object_storage": [{"id": "hot"}, {"id": "cold"}],
                },
            ),
            ("absent", {}, None),
            ("over-limit", {}, {"heater_J": [7, 13]}),
        ],
    )
    command = [sys.executable, "-B", "-m", "formal.holdout.reference_readiness", *paths]
    decoded = json.loads(
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True).stdout
    )
    (group,) = decoded["groups"]
    assert decoded["kind"] == "reference_readiness"
    assert decoded["origin"] == "test_only"
    assert group["planned_rows"] == 4
    assert group["measurement_rows_supplied"] == 3
    assert group["energy_complete_rows"] == 2
    assert group["known_width_exceeds_limit_rows"] == 2
    assert group["temperature_and_metrology_open_rows"] == 2
    assert group["reference_ready_fraction"] == "1/4"
    assert group["worst_ready_reference_half_width_W"] == "1/5"
    assert group["temperature_status_counts"] == {
        "guaranteed": 2,
        "inconsistent": 1,
        "unavailable": 1,
    }
    assert group["band_criterion_false_rows"] == group["span_criterion_false_rows"] == 0
    assert group["missing_term_rows_among_supplied"] == {
        "object_background": 1,
        "object_storage": 1,
    }
    assert group["missing_storage_node_rows_among_supplied"] == [
        {"term": "object_storage", "node_id": "cold", "rows": 1},
        {"term": "object_storage", "node_id": "hot", "rows": 1},
    ]
    assert group["sole_energy_role_candidate_rows"] == {"heater_energy": 1}
    assert group["largest_width_deficit"] == {
        "J": "1",
        "W": "1/10",
        "windows": [
            {"cycle": "multiple-gaps", "window_s": ["0", "10"]},
            {"cycle": "over-limit", "window_s": ["0", "10"]},
        ],
    }


def test_readiness_inverts_known_width_by_role_without_spending_missing_budget_twice(
    tmp_path,
):
    paths = make_case(tmp_path, targets=("q_c",))
    complete_object = json.loads(paths[2].read_bytes())["rows"][0]["object_storage"][0]
    varied_object = complete_object | {"capacity_J_per_K": [8, 12]}
    paths = readiness_family(
        paths,
        [
            (
                "heater-needs-zero-width",
                {},
                {"heater_J": [6, 14], "object_storage": [varied_object]},
            ),
            (
                "background-needs-zero-width",
                {},
                {"object_storage": [varied_object], "object_background_J": None},
            ),
            (
                "two-gaps",
                {},
                {
                    "heater_J": [9, 11],
                    "object_storage": [complete_object, {"id": "extra"}],
                    "object_background_J": None,
                },
            ),
            ("absent", {}, None),
        ],
    )
    (group,) = reference_readiness(*paths)["groups"]
    assert group["sole_energy_role_candidate_rows"] == {
        "heater_energy": 1,
        "object_background": 1,
    }
    assert group["reference_ready_rows"] == 0
    all_windows = {window["cycle"]: window for window in group["windows"]}
    assert "energy_role_budgets" not in all_windows["absent"]
    windows = {
        cycle: {item["term"]: item for item in window["energy_role_budgets"]}
        for cycle, window in all_windows.items()
        if "energy_role_budgets" in window
    }
    heater_case = windows["heater-needs-zero-width"]
    assert heater_case["heater_energy"] == {
        "term": "heater_energy",
        "current_qualified_half_width_W": Fraction(2, 5),
        "allowance_before_other_missing_terms_W": 0,
        "other_missing_roles": [],
        "role_incomplete": False,
        "sole_energy_role_candidate": True,
    }
    assert heater_case["object_storage"]["allowance_before_other_missing_terms_W"] == (
        Fraction(-1, 5)
    )
    assert not heater_case["object_storage"]["sole_energy_role_candidate"]
    background_case = windows["background-needs-zero-width"]
    assert (
        background_case["object_background"]["allowance_before_other_missing_terms_W"]
        == 0
    )
    assert background_case["object_background"]["sole_energy_role_candidate"]
    assert background_case["heater_energy"]["other_missing_roles"] == [
        "object_background"
    ]
    assert not background_case["heater_energy"]["sole_energy_role_candidate"]
    two_gaps = windows["two-gaps"]
    for role, other in [
        ("object_storage", "object_background"),
        ("object_background", "object_storage"),
    ]:
        assert two_gaps[role]["allowance_before_other_missing_terms_W"] == Fraction(
            1, 10
        )
        assert two_gaps[role]["role_incomplete"]
        assert two_gaps[role]["other_missing_roles"] == [other]
        assert not two_gaps[role]["sole_energy_role_candidate"]


def test_readiness_keeps_distinct_stage_and_reference_requirements(tmp_path):
    paths = make_case(tmp_path, width="1/10", targets=("N", "Q_2"))
    measurements = json.loads(paths[2].read_bytes())
    for row in measurements["rows"]:
        row["stage_storage"][0]["capacity_J_per_K"] = [2, 6]
        row["reference_correction_J"] = None
    write(paths[2], measurements)
    net, capacity = reference_readiness(*paths)["groups"]
    assert net["target"] == "N"
    assert net["reference_ready_rows"] == 1
    assert net["sole_energy_role_candidate_rows"] == {}
    assert capacity["target"] == "Q_2"
    assert capacity["sole_energy_role_candidate_rows"] == {"reference_correction": 1}
    terms = {
        item["term"]: item for item in capacity["windows"][0]["energy_role_budgets"]
    }
    assert set(terms) == {
        "heater_energy",
        "object_storage",
        "stage_storage",
        "reference_correction",
    }
    assert terms["stage_storage"]["current_qualified_half_width_W"] == Fraction(1, 10)
    assert terms["reference_correction"]["allowance_before_other_missing_terms_W"] == 0


def test_readiness_rejects_receipt_for_another_planned_passport(tmp_path):
    paths = make_case(tmp_path, targets=("q_c",))
    receipt = json.loads(paths[1].read_bytes())
    receipt["cycles"][0]["report"] = {"passport_sha256": "d" * 64}
    measured = json.loads(paths[2].read_bytes())
    measured["estimates_sha256"] = write(paths[1], receipt)
    write(paths[2], measured)
    with pytest.raises(ValueError, match="conflicting passport"):
        reference_readiness(*paths)


@pytest.mark.parametrize(
    ("planned", "reported", "verified"),
    tuple(product((None, PASSPORT, "d" * 64), repeat=3)),
)
def test_frozen_plan_reconciles_every_present_passport(
    tmp_path, planned, reported, verified
):
    plan_path, estimates_path, _ = make_case(tmp_path, targets=("q_c",))
    plan = json.loads(plan_path.read_bytes())
    estimates = json.loads(estimates_path.read_bytes())
    plan["cycles"][0]["passport_sha256"] = planned
    estimates["plan_sha256"] = write(plan_path, plan)
    estimates["cycles"][0].update(
        journal_sha256=None if reported is None else JOURNAL,
        report=None if reported is None else {"passport_sha256": reported},
    )
    write(estimates_path, estimates)
    supplied = {p for p in (planned, reported, verified) if p is not None}
    if len(supplied) > 1:
        with pytest.raises(ValueError, match="test: conflicting passport"):
            read_frozen_plan(plan_path, estimates_path, passport_sha256=verified)
    else:
        frozen = read_frozen_plan(plan_path, estimates_path, passport_sha256=verified)
        assert frozen.passports == {"test": next(iter(supplied), None)}


def test_reference_diagnostic_rejects_null_passport_in_present_report(tmp_path):
    paths = make_case(tmp_path, targets=("q_c",))
    receipt = json.loads(paths[1].read_bytes())
    receipt["cycles"][0]["report"] = {"passport_sha256": None}
    measured = json.loads(paths[2].read_bytes())
    measured["estimates_sha256"] = write(paths[1], receipt)
    write(paths[2], measured)
    with pytest.raises(ValueError, match="expected lowercase SHA-256"):
        build_references(*paths, diagnostic=True)


def test_scalar_references_remain_available_without_any_passport_declaration(tmp_path):
    paths = make_case(tmp_path, targets=("q_c",))
    plan = json.loads(paths[0].read_bytes())
    receipt = json.loads(paths[1].read_bytes())
    measured = json.loads(paths[2].read_bytes())
    plan["cycles"][0].pop("passport_sha256")
    receipt["plan_sha256"] = write(paths[0], plan)
    measured["plan_sha256"] = receipt["plan_sha256"]
    measured["estimates_sha256"] = write(paths[1], receipt)
    write(paths[2], measured)
    frozen = read_frozen_plan(*paths[:2])
    assert frozen.passports == {"test": None}
    (row,) = build_references(*paths)["rows"]
    assert row["interval_W"] == (0, 0)


def test_report_only_passport_does_not_pool_unscoped_cycles(tmp_path):
    paths = readiness_family(
        make_case(tmp_path, targets=("q_c",)),
        [("first", {}, None), ("second", {}, None)],
    )
    plan = json.loads(paths[0].read_bytes())
    receipt = json.loads(paths[1].read_bytes())
    for cycle in plan["cycles"]:
        cycle.pop("passport_sha256")
    for cycle in receipt["cycles"]:
        cycle["report"] = {"passport_sha256": PASSPORT}
    receipt["plan_sha256"] = write(paths[0], plan)
    measured = json.loads(paths[2].read_bytes())
    measured["plan_sha256"] = receipt["plan_sha256"]
    measured["estimates_sha256"] = write(paths[1], receipt)
    write(paths[2], measured)
    groups = reference_readiness(*paths)["groups"]
    assert [group["cycle_scope"] for group in groups] == ["first", "second"]
    assert all(group["passport_sha256"] is None for group in groups)
