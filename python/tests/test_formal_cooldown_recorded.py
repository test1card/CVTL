"""Check raw temperature coverage and compatible paths across cooldown windows."""

import json

import pytest
from test_formal_cooldown_physical import physical_fixture
from test_formal_cooldown_plot import audit, cooldown_fixture
from test_formal_planned_family import write


def test_complete_primary_record_without_window_qualification(tmp_path):
    plan_path, evidence_path = physical_fixture(tmp_path)
    evidence = json.loads(evidence_path.read_bytes())
    evidence["observations"] = []
    write(evidence_path, evidence)

    report = audit(plan_path, evidence_path)
    assert report["recorded_T2_time_coverage"]["time_fraction"] == 1
    (quality,) = report["points"][0]["raw_measurements"]
    assert quality["source_journal_sha256"] == evidence["journal"]["sha256"]
    assert quality["channel"] == "T2" and quality["good_sample_count"] == 257
    assert quality["maximum_observed_gap_s"] == 1 and quality["enforced"]
    assert report["full_cooldown_status"] == "unresolved"
    assert (
        "primary T2 record has unresolved time gaps"
        not in report["full_cooldown_missing"]
    )
    assert report["coverage"]["thermometry"]["time_fraction"] == 0
    assert report["minimum_T2_K"] is None and not report["rows"]
    assert report["full_capacity_status"] == {"N": "unresolved"}


def test_only_frozen_cadence_credits_windows_within_gap_limit(tmp_path):
    plan_path, evidence_path = cooldown_fixture(tmp_path, missing_middle=True)
    assert (
        audit(plan_path, evidence_path)["recorded_T2_time_coverage"]["time_fraction"]
        == 0
    )
    plan = json.loads(plan_path.read_bytes())
    evidence = json.loads(evidence_path.read_bytes())
    plan["cadence_limits_s"] = {"T2": 20}
    evidence["plan_sha256"] = write(plan_path, plan)
    evidence["observations"] = []
    write(evidence_path, evidence)

    report = audit(plan_path, evidence_path)
    assert report["full_cooldown_status"] == "not_physical"
    assert report["recorded_T2_time_coverage"]["covered_time_s"] == [(200, 210)]
    assert report["recorded_T2_time_coverage"]["time_gaps_s"] == [(0, 200)]
    assert [
        point["raw_measurements"][0]["maximum_observed_gap_s"]
        for point in report["points"]
    ] == [100, 100, 10]


@pytest.mark.parametrize("missing_middle", [False, True])
def test_storage_thermometer_must_join_at_shared_window_boundary(
    tmp_path, missing_middle
):
    plan_path, evidence_path = cooldown_fixture(tmp_path, missing_middle=missing_middle)
    evidence = json.loads(evidence_path.read_bytes())
    qualification = evidence["observations"][0]["qualification"]
    path = tmp_path / qualification["path"]
    record = json.loads(path.read_bytes())
    thermometer = record["object_storage"][0]["thermometer"]
    temperature_path = tmp_path / thermometer["path"]
    temperature = json.loads(temperature_path.read_bytes())
    # Warm Tf can only be 280 K. The common reading of 120 K has a 160 K error
    # in this certificate, but is exact in the next window's certificate.
    temperature["rate_bound_K_per_s"] = 0
    temperature["samples"][-1]["reading_error_K"] = 160
    thermometer["sha256"] = write(temperature_path, temperature)
    qualification["sha256"] = write(path, record)
    write(evidence_path, evidence)

    if not missing_middle:
        with pytest.raises(ValueError, match="do not share a compatible Tf path"):
            audit(plan_path, evidence_path)
    else:
        report = audit(plan_path, evidence_path)
        assert [row["id"] for row in report["rows"]] == ["warm", "cold"]
        assert report["coverage"]["N"]["time_gaps_s"] == [(100, 200)]
        assert report["minimum_T2_K"] is None
