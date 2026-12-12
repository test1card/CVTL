"""Exercise the frozen second-mass contract and identifiable data reuse."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_formal_programme_comparison import RECIPE, arm, write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.c2_transfer import (
        audit,
        copy_screen,
        file_sha256,
        reference_protection,
        scorer_sha256,
    )
    from formal.holdout.reference_watts import build_references
    from formal.holdout.reproduce import channel_metadata, record, synthetic_inputs


def archive(
    root,
    directory,
    plan,
    paths,
    mass,
    preprocessing,
    config_sha,
    *,
    alias=False,
    reused_raw=None,
    bad_raw=False,
    protected_journal=None,
    disclose=False,
):
    passport_path = directory / "bound-passport.json"
    assembly = directory.name
    channel = "renamed_temperature" if alias else "Tf_mid"
    source_paths, template_path, _ = synthetic_inputs(directory)
    passport = json.loads(template_path.read_bytes())
    passport["assembly_id"] = assembly
    target_part = next(p for p in passport["parts"] if p["id"] == "cu_mid_zone")
    target_part.update(temperature_channel=channel, mass_kg=mass)
    if passport["temperatures"]["Tf"] == "Tf_mid":
        passport["temperatures"]["Tf"] = channel
    passport_digest = write(passport_path, passport)
    plan_path = root / paths["plan"]
    cycle_plan = json.loads(plan_path.read_bytes())
    cycle_plan["cycles"][0]["passport_sha256"] = passport_digest
    plan_digest = write(plan_path, cycle_plan)
    capture = directory / "raw-acquisition.txt" if reused_raw is None else reused_raw
    if reused_raw is None:
        capture.write_text(f"test-only acquisition {assembly}\n")
    raw_sha = file_sha256(capture)
    journal_path = directory / "normalized-journal.json"
    journal = json.loads(source_paths[0].read_bytes())
    journal.update(
        assembly_id=assembly,
        run_id=assembly,
        origin={"kind": "test_only", "raw_sha256": "a" * 64 if bad_raw else raw_sha},
    )
    if alias:
        journal["channels"][channel] = journal["channels"].pop("Tf_mid")
    for row in journal["records"]:
        if row["channel"] == "Tf_mid":
            row["channel"] = channel
            row["value"] += (1 if alias or assembly == "c1" else 2) * row["t_s"]
        if alias:
            for key in ("t_s", "aperture_start_s", "aperture_end_s", "available_at_s"):
                row[key] += 100
    journal_digest = write(journal_path, journal)
    estimates_path = root / paths["estimates"]
    estimates = json.loads(estimates_path.read_bytes())
    estimates["plan_sha256"] = plan_digest
    cycle = estimates["cycles"][0]
    cycle["journal_sha256"] = journal_digest
    descriptor = cycle["report"]
    report_path = directory / descriptor["path"]
    report = json.loads(report_path.read_bytes())
    report["receipt"].update(
        journal={"sha256": journal_digest},
        passport={"sha256": passport_digest},
        config={"sha256": config_sha},
    )
    descriptor.update(
        sha256=write(report_path, report),
        passport_sha256=passport_digest,
        config_sha256=config_sha,
    )
    estimates_sha = write(estimates_path, estimates)
    measurements_path = root / paths["measurements"]
    measurements = json.loads(measurements_path.read_bytes())
    measurements["plan_sha256"] = plan_digest
    measurements["estimates_sha256"] = estimates_sha
    for row in measurements["rows"]:
        row["estimation_journal_sha256"] = journal_digest
        if protected_journal is not None:
            row["independent_source_journal_sha256"] = [
                journal_digest if disclose else protected_journal
            ]
        descriptors = [
            row["band_thermometer"],
            *(
                part["thermometer"]
                for part in row["object_storage"] + row["stage_storage"]
            ),
        ]
        for item in descriptors:
            thermometer_path = directory / item["path"]
            thermometer = json.loads(thermometer_path.read_bytes())
            item.update(
                sha256=write(
                    thermometer_path, thermometer | {"journal_sha256": journal_digest}
                ),
                source_journal_sha256=journal_digest,
            )
    measurement_sha = write(measurements_path, measurements)
    references_path = root / paths["references"]
    references = build_references(plan_path, estimates_path, measurements_path)
    references_path.write_text(json.dumps(references, default=str))
    plan.update(
        plan_sha256=plan_digest,
        assembly_id=assembly,
        passport_sha256=passport_digest,
        mass_part_id="cu_mid_zone",
        mass_band_kg=[mass, mass],
        physical_mass_id=f"balance-{assembly}",
        mass_evidence_id=f"test-only-mass-{assembly}",
    )
    paths["passport"] = str(passport_path.relative_to(root))
    entry = {
        "id": cycle["id"],
        "physical_acquisition_id": f"capture-{assembly}",
        "preprocessing_sha256": preprocessing,
        "passport": {"path": paths["passport"], "sha256": passport_digest},
        "journal": {
            "path": str(journal_path.relative_to(root)),
            "sha256": journal_digest,
        },
        "capture_files": [{"path": str(capture.relative_to(root)), "sha256": raw_sha}],
    }
    return (
        entry,
        estimates_sha,
        measurement_sha,
        file_sha256(references_path),
        measurements["rows"][0]["independent_evidence_id"],
        channel,
    )


def inputs(
    root,
    *,
    alias=False,
    reuse=False,
    disclose=False,
    shared_acquisition_id=False,
    early=False,
    missing_lineage=False,
    bad_raw=False,
    forged_reference=False,
    prior_disclosure=False,
):
    recipe_path = root / "preprocessing.txt"
    recipe_path.write_text("test-only canonicalization recipe\n")
    prep = file_sha256(recipe_path)
    c1, e1 = arm(root, "c1", (0, 0), (12, 12))
    c2, e2 = arm(root, "c2", (0, 0), (12, 12))
    config_path = root / "inference-config.json"
    config_sha = write(
        config_path,
        {
            "schema_version": 1,
            "target_quantity": "q_c",
            "seed": 7,
            "noise_model": "ar1",
            "model": {
                "node_count": 4,
                "boundary_mode": "stage2_boundary",
                "parameters": {},
            },
            "windows": {"lengths_s": [10], "step_s": 10},
            "holdout_policy": {"exclude_holdout_sections": True, "exclude_c2": True},
        },
    )
    dev, dev_estimates, dev_measurements, dev_references, *_ = archive(
        root, root / "c1", c1, e1, 1, prep, config_sha
    )
    c1.update(
        estimates_sha256=dev_estimates,
        measurements_sha256=dev_measurements,
        references_sha256=dev_references,
    )
    protected_raw = root / "raw-reference.txt"
    protected_raw.write_text("test-only held back acquisition\n")
    protected_raw_sha = file_sha256(protected_raw)
    protected_data = json.loads((root / dev["journal"]["path"]).read_bytes())
    protected_data.update(
        origin={"kind": "test_only", "raw_sha256": protected_raw_sha},
        run_id="reference-c2",
        assembly_id="c2",
        channels={"holdback_probe": channel_metadata("holdback_probe")},
        records=[record("holdback_probe", t, 8 + t / 10) for t in (0, 1, 2)],
    )
    protected_sha = write(root / "reference-journal.json", protected_data)
    raw = root / dev["capture_files"][0]["path"] if reuse else None
    ctl, estimates_sha, measurements_sha, references_sha, ref_id, channel = archive(
        root,
        root / "c2",
        c2,
        e2,
        1.5,
        prep,
        config_sha,
        alias=alias,
        reused_raw=raw,
        bad_raw=bad_raw,
        protected_journal=protected_sha,
        disclose=disclose,
    )
    if forged_reference:
        path = root / e2["references"]
        payload = json.loads(path.read_bytes())
        payload["rows"][0]["interval_W"] = ["1/20", "1/20"]
        references_sha = write(path, payload)
    ctl_sha = write(root / "control.json", {"schema_version": 1, "acquisitions": [ctl]})
    protected = {
        "id": "c2-protected",
        "physical_acquisition_id": (
            ctl["physical_acquisition_id"] if shared_acquisition_id else "c2-reference"
        ),
        "channels": [channel if disclose else "holdback_probe"],
        "journal": ctl["journal"]
        if disclose
        else {"path": "reference-journal.json", "sha256": protected_sha},
        "capture_files": ctl["capture_files"]
        if disclose
        else [{"path": protected_raw.name, "sha256": protected_raw_sha}],
        "independent_evidence_ids": [] if missing_lineage else [ref_id],
    }
    dev_sha = write(
        root / "development.json",
        {
            "schema_version": 1,
            "acquisitions": [dev],
            "exposed_references": [protected] if prior_disclosure else [],
        },
    )
    protected_inventory_sha = write(
        root / "protected.json", {"schema_version": 1, "acquisitions": [protected]}
    )
    protocol = root / "protocol.json"
    protocol_sha = write(
        protocol,
        {
            "schema_version": 1,
            "origin": "test_only",
            "development": c1,
            "control": c2,
            "development_inventory_sha256": dev_sha,
            "preprocessing": {"path": recipe_path.name, "sha256": prep},
            "scorer_sha256": scorer_sha256(),
            "estimator_recipe": RECIPE | {"config_sha256": config_sha},
            "estimator_config": {"path": config_path.name, "sha256": config_sha},
            "minimum_mass_separation_kg": ".5",
            "matched_groups": [
                {
                    "candidate_group": "q_c",
                    "comparator_group": "q_c",
                    "minimum_common_temperature_fraction": "1/4",
                }
            ],
        },
    )
    timeline_sha = write(
        root / "chronology.json",
        {
            "schema_version": 1,
            "protocol_sha256": protocol_sha,
            "control_inventory_sha256": ctl_sha,
            "protected_inventory_sha256": protected_inventory_sha,
            "estimates_sha256": estimates_sha,
            "measurements_sha256": measurements_sha,
            "references_sha256": references_sha,
            "clock_evidence_id": "test-only-prespecified-order",
            "events_s": {
                "protocol_frozen": [0, 1],
                "control_started": [2, 3],
                "control_completed": [12, 13],
                "estimates_frozen": [14, 15],
                "references_released": [13, 14] if early else [16, 17],
            },
        },
    )
    evidence = root / "evidence.json"
    write(
        evidence,
        {
            "schema_version": 1,
            "protocol_sha256": protocol_sha,
            "development": e1,
            "control": e2,
            "development_inventory": {"path": "development.json", "sha256": dev_sha},
            "control_inventory": {"path": "control.json", "sha256": ctl_sha},
            "protected_inventory": {
                "path": "protected.json",
                "sha256": protected_inventory_sha,
            },
            "chronology": {"path": "chronology.json", "sha256": timeline_sha},
        },
    )
    return protocol, evidence


def test_transfer_cli_accepts_the_prespecified_different_mass_on_common_support(
    tmp_path,
):
    protocol, evidence = inputs(tmp_path)
    command = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.c2_transfer",
        protocol,
        evidence,
    ]
    report = json.loads(
        subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    )
    assert report["origin"] == "test_only"
    assert report["control"]["assembly"]["passport_mass_kg"] == "3/2"
    assert report["minimum_observed_mass_separation_kg"] == "1/2"
    assert report["groups"][0]["common_fraction_bounds"] == ["1/4", "1/4"]
    assert report["observed_second_mass_transfer"] == "pass"


@pytest.mark.parametrize("arm_name", ["development", "control"])
@pytest.mark.parametrize("unrecorded", [False, True])
def test_transfer_rejects_conflicting_cycle_passport(tmp_path, arm_name, unrecorded):
    protocol_path, evidence_path = inputs(tmp_path)
    protocol = json.loads(protocol_path.read_bytes())
    evidence = json.loads(evidence_path.read_bytes())
    arm = protocol[arm_name]
    paths = {
        key: tmp_path / evidence[arm_name][key]
        for key in ("plan", "estimates", "measurements", "references")
    }
    plan = json.loads(paths["plan"].read_bytes())
    estimates = json.loads(paths["estimates"].read_bytes())
    different = "a" * 64
    assert different != arm["passport_sha256"]
    cycle_id = plan["cycles"][0]["id"]
    if unrecorded:
        cycle_id = "unrecorded"
        plan["cycles"].append(plan["cycles"][0] | {"id": cycle_id})
        estimates["cycles"].append(
            {"id": cycle_id, "journal_sha256": None, "report": None}
        )
    plan["cycles"][-1]["passport_sha256"] = different
    measurements = json.loads(paths["measurements"].read_bytes())
    references = json.loads(paths["references"].read_bytes())
    # Keep every dependent digest consistent to isolate the passport conflict.
    estimates["plan_sha256"] = write(paths["plan"], plan)
    hashes = {
        "plan_sha256": estimates["plan_sha256"],
        "estimates_sha256": write(paths["estimates"], estimates),
    }
    measurements.update(hashes)
    hashes["measurements_sha256"] = write(paths["measurements"], measurements)
    references.update(hashes)
    hashes["references_sha256"] = write(paths["references"], references)
    if arm_name == "development":
        arm.update(hashes)
    else:
        arm["plan_sha256"] = hashes["plan_sha256"]
    evidence["protocol_sha256"] = write(protocol_path, protocol)
    timeline_path = tmp_path / evidence["chronology"]["path"]
    timeline = json.loads(timeline_path.read_bytes())
    timeline["protocol_sha256"] = evidence["protocol_sha256"]
    if arm_name == "control":
        timeline.update(
            {
                key: hashes[key]
                for key in (
                    "estimates_sha256",
                    "measurements_sha256",
                    "references_sha256",
                )
            }
        )
    evidence["chronology"]["sha256"] = write(timeline_path, timeline)
    write(evidence_path, evidence)
    with pytest.raises(ValueError, match=f"{cycle_id}: conflicting passport"):
        audit(protocol_path, evidence_path)


def test_transfer_rejects_inventory_passport_bytes_that_changed(tmp_path):
    protocol, evidence = inputs(tmp_path)
    path = tmp_path / "c2" / "bound-passport.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit(protocol, evidence)


@pytest.mark.parametrize(
    ("options", "gate"),
    [
        ({"alias": True}, "exact_copy_screen"),
        ({"reuse": True}, "acquisition_separation"),
        ({"disclose": True}, "acquisition_separation"),
        ({"shared_acquisition_id": True}, "acquisition_separation"),
        ({"prior_disclosure": True}, "acquisition_separation"),
        ({"early": True}, "chronology"),
        ({"missing_lineage": True}, "reference_lineage"),
        ({"forged_reference": True}, "reference_reconstruction"),
    ],
)
def test_c2_provenance_vetoes_positive_window_comparison(tmp_path, options, gate):
    report = audit(*inputs(tmp_path, **options))
    assert report["groups"][0]["decision"] == "pass"
    assert report["gates"][gate] is False
    assert report["observed_second_mass_transfer"] == "evidence_unresolved"


@pytest.mark.parametrize("reused", [None, "group", "object", "stage"])
def test_joint_offset_calibrations_require_protected_nonestimator_sources(
    tmp_path, reused
):
    estimator = "e" * 64
    sources = {"group": "a" * 64, "object": "b" * 64, "stage": "c" * 64}
    if reused is not None:
        sources[reused] = estimator
    group = {
        "schema_version": 1,
        "source_journal_sha256": sources["group"],
        "members": [
            {"storage_role": role, "node_id": role} for role in ("object", "stage")
        ],
    }
    descriptor = {
        "path": "offset-group.json",
        "sha256": write(tmp_path / "offset-group.json", group),
        "source_journal_sha256": sources["group"],
    }
    row = {
        "joint_temperature_offset_groups": [descriptor],
        "estimation_journal_sha256": estimator,
        "independent_evidence_id": "calibration",
        "independent_source_journal_sha256": list(sources.values()),
    }
    for role in ("object", "stage"):
        row[f"{role}_storage"] = [
            {
                "id": role,
                "thermometer": {"source_journal_sha256": estimator},
                "common_temperature_offset": {"source_journal_sha256": sources[role]},
            }
        ]
    row["object_storage"].append(
        {
            "id": "outside-group",
            "common_temperature_offset": {"source_journal_sha256": estimator},
        }
    )
    frozen = SimpleNamespace(references={"row": (0, 0)})
    protected = {"calibration": set(sources.values())}
    assert reference_protection(frozen, {"row": row}, protected, tmp_path) is (
        reused is None
    )


def test_claimed_raw_digest_must_match_submitted_capture_bytes(tmp_path):
    with pytest.raises(ValueError, match="declared raw/export digest"):
        audit(*inputs(tmp_path, bad_raw=True))


def test_differently_named_cycles_from_one_raw_capture_are_flagged():
    first = {
        "id": "first",
        "physical_acquisition_id": "one",
        "journal_sha256": "a" * 64,
        "capture_sha256": ["b" * 64],
        "traces": {"T2": ("c" * 64, True)},
    }
    other = first | {
        "id": "second",
        "physical_acquisition_id": "two",
        "journal_sha256": "d" * 64,
        "traces": {"renamed_T2": ("c" * 64, True)},
    }
    result = copy_screen({}, {"first": first, "second": other}, {}, [])
    assert result["within_arm_reuse"] == [
        {"arm": "control", "first": "first", "second": "second"}
    ]
    assert (
        result["exact_trace_matches"][0]["kind"] == "identical_estimator_trace_multiset"
    )


@pytest.mark.parametrize("arm", ["development", "control"])
def test_one_copied_informative_trace_flags_cycles_within_each_arm(arm):
    first = {
        "id": "first",
        "physical_acquisition_id": "one",
        "journal_sha256": "a" * 64,
        "capture_sha256": ["b" * 64],
        "traces": {"T2": ("c" * 64, True), "heater": ("d" * 64, True)},
    }
    other = {
        "id": "second",
        "physical_acquisition_id": "two",
        "journal_sha256": "e" * 64,
        "capture_sha256": ["f" * 64],
        "traces": {"renamed_T2": ("c" * 64, True), "heater": ("0" * 64, True)},
    }
    sources = {"first": first, "second": other}
    result = copy_screen(
        sources if arm == "development" else {},
        sources if arm == "control" else {},
        {},
        sources.values() if arm == "development" else [],
    )
    assert result["within_arm_reuse"] == []
    assert result["exact_trace_matches"] == [
        {
            "arm": arm,
            "first": "first",
            "second": "second",
            "kind": "identical_informative_estimator_trace",
        }
    ]
