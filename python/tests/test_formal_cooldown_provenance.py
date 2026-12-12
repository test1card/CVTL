"""Offline byte-level replay and clock-scope checks on generated acquisition fixtures."""

import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest
from formal.holdout.assess_family import read
from formal.holdout.cooldown_provenance import (
    physical_provenance,
    read_replayed_acquisition,
)
from formal.holdout.reference_watts import MissingReference
from test_c1_cryodaq_v1 import (
    _base_mapping,
    _create_cryodaq_sqlite,
    _write_cryodaq_v1_csv,
)

from cvtl_v2._c1_cryodaq_v1 import adapt_cryodaq_v1_to_journal
from cvtl_v2._c1_tabular import adapt_tabular_to_journal
from cvtl_v2.c1 import _sha_input


def descriptor(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def emit(path, value):
    path.write_text(json.dumps(value))
    return descriptor(path)


def capture(
    base,
    label="one",
    flavor="tabular",
    t0_iso="2026-01-01T00:00:00Z",
    origin=None,
    final_delivery=None,
):
    folder = base / label
    folder.mkdir()
    mapping = _base_mapping()
    mapping["channels"] = {"T2": mapping["channels"]["T2"]}
    mapping["origin"].update(physical_acquisition_id=label, **(origin or {}))
    if flavor == "tabular":
        spec = mapping["channels"]["T2"]
        for key in ("source_channel", "instrument_id", "source_unit"):
            del spec[key]
        spec["column"] = "temperature"
        mapping.update(time_unit="s", time_column="time")
        raw_path = folder / "data.tsv"
        if final_delivery is None:
            raw_path.write_text("time\ttemperature\n0\t5.125\n2\t4.125\n")
        else:
            spec["availability_time_column"] = "received"
            raw_path.write_text(
                f"time\ttemperature\treceived\n0\t5.125\t1\n2\t4.125\t{final_delivery}\n"
            )
    else:
        if t0_iso is not None:
            mapping["t0_iso"] = t0_iso
        rows = [(1767225610, "LS218_1", "Т2 Криостат низ", 5.125, "K", "ok")]
        if flavor == "db-dir":
            raw_path = folder / "raw"
            raw_path.mkdir()
            _create_cryodaq_sqlite(raw_path / "daily.sqlite", rows)
            _write_cryodaq_v1_csv(raw_path / "measured_values.csv", rows)
        elif flavor == "db":
            raw_path = _create_cryodaq_sqlite(folder / "run.db", rows)
        else:
            raw_path = _write_cryodaq_v1_csv(folder / "raw.csv", rows)
    map_path = folder / "mapping.json"
    map_descriptor = emit(map_path, mapping)
    normalized = folder / "normalized.json"
    fmt = "tabular" if flavor == "tabular" else "cryodaq-v1"
    if fmt == "tabular":
        adapt_tabular_to_journal(raw_path, map_path, normalized)
    else:
        adapt_cryodaq_v1_to_journal(raw_path, map_path, normalized)
    raw_sha = _sha_input(raw_path, fmt)
    journal_sha = descriptor(normalized)["sha256"]
    receipt = {
        "schema_version": 1,
        "input_format": fmt,
        "settings": {"max_clock_rollback_s": 1},
        "input_sha256": {
            "input": raw_sha,
            "passport": descriptor(base / "passport.json")["sha256"],
            "mapping": map_descriptor["sha256"],
        },
        "output_sha256": {"normalized-journal.json": journal_sha},
    }
    entry = {
        "journal_sha256": journal_sha,
        "raw": {"path": str(raw_path), "sha256": raw_sha},
        "mapping": map_descriptor,
        "receipt": emit(folder / "receipt.json", receipt),
    }
    return entry, normalized


@pytest.fixture
def passport(tmp_path):
    template = (
        Path(__file__).resolve().parents[2]
        / "docs/bench/c1-fixture-passport.template.json"
    )
    doc = json.loads(template.read_bytes())
    doc.update(status="owner_accepted", assembly_id="C1_V1_TEST")
    path = tmp_path / "passport.json"
    desc = emit(path, doc)
    return desc, read(path)[0]


def test_anchor_delivery_retains_authenticated_decimal_past_the_normalized_cutoff(
    tmp_path, passport
):
    delivery = "2.2500000000000000000001"
    entry, normalized = capture(tmp_path, final_delivery=delivery)
    _, meta = read_replayed_acquisition(
        tmp_path,
        entry,
        normalized,
        passport_sha256=passport[0]["sha256"],
        track_availability=True,
    )
    assert str(meta["journal"]["records"][-1]["available_at_s"]) == "2.25"
    assert (
        meta["exact_tabular_last_available_s"] == Fraction(delivery) > Fraction("2.25")
    )
    assert meta["observed_delivery_channels"] == ["T2"]


@pytest.mark.parametrize("flavor", ["tabular", "csv", "db", "db-dir"])
def test_adapter_replay_preserves_files_channels_and_decimals(
    tmp_path, passport, flavor
):
    entry, normalized = capture(tmp_path, flavor=flavor)
    sha = entry["journal_sha256"]
    digests, metadata = physical_provenance(
        tmp_path,
        {
            "origin": "physical",
            "journal_sha256": sha,
            "passport_sha256": passport[0]["sha256"],
            "run_id": "cryodaq-v1-test",
        },
        {"passport": passport[0], "acquisition_sources": [entry]},
        passport[1],
        {sha: normalized},
    )
    meta = metadata[sha]
    assert set(meta["raw_files"].values()) | {sha, entry["raw"]["sha256"]} <= digests
    assert meta["journal"]["records"][0]["value"] == Decimal("5.125")
    assert meta["capture_ids"] == ["one"]
    assert meta["aliases"]["T2"] == (
        (None, "temperature") if flavor == "tabular" else ("LS218_1", "Т2 Криостат низ")
    )
    if flavor == "db-dir":
        assert set(meta["raw_files"]) == {"daily.sqlite"}
        assert (
            descriptor(Path(entry["raw"]["path"]) / "measured_values.csv")["sha256"]
            in digests
        )


def test_false_normalized_receipt_fails_replay_and_absence_is_unresolved(
    tmp_path, passport
):
    entry, normalized = capture(tmp_path)
    journal = json.loads(normalized.read_bytes())
    journal["records"][0]["value"] = 25
    entry["journal_sha256"] = emit(normalized, journal)["sha256"]
    receipt_path = Path(entry["receipt"]["path"])
    receipt = json.loads(receipt_path.read_bytes())
    receipt["output_sha256"]["normalized-journal.json"] = entry["journal_sha256"]
    entry["receipt"] = emit(receipt_path, receipt)
    with pytest.raises(ValueError, match="SHA-256 mismatch") as err:
        read_replayed_acquisition(tmp_path, entry, normalized)
    assert not isinstance(err.value, MissingReference)
    entry["raw"]["path"] = str(tmp_path / "missing.csv")
    with pytest.raises(MissingReference, match="missing acquisition file"):
        read_replayed_acquisition(tmp_path, entry, normalized)


def test_declared_export_requires_actual_bytes(tmp_path, passport):
    export = tmp_path / "other-export"
    export.write_bytes(b"fixture")
    desc = descriptor(export)
    entry, normalized = capture(tmp_path, origin={"export_sha256": desc["sha256"]})
    with pytest.raises(ValueError, match="no verified capture bytes"):
        read_replayed_acquisition(tmp_path, entry, normalized)
    entry["related_captures"] = [desc]
    digests, metadata = read_replayed_acquisition(tmp_path, entry, normalized)
    assert desc["sha256"] in digests and metadata["related_capture_sha256"] == [
        desc["sha256"]
    ]


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "narrow",
        "rebase",
        "implicit",
        "other-run",
        "other-primary",
        "overlimit",
    ],
)
def test_external_clock_receipt_is_frozen_and_covers_the_run(tmp_path, passport, case):
    primary, path = capture(tmp_path, flavor="csv")
    t0 = {"rebase": "2026-01-01T00:00:01Z", "implicit": None}.get(
        case, "2026-01-01T00:00:00Z"
    )
    other, other_path = capture(tmp_path, "external", "csv", t0)
    sha, ext = primary["journal_sha256"], other["journal_sha256"]
    doc = {
        "schema_version": 1,
        "model": "shared_acquisition_clock",
        "primary_journal_sha256": sha if case != "other-primary" else "0" * 64,
        "external_journal_sha256": ext,
        "alignment_evidence_id": "clock-log",
        "run_id": "other-run" if case == "other-run" else "cryodaq-v1-test",
        "assembly_id": "C1_V1_TEST",
        "window_s": [2 if case == "narrow" else 0, 10],
        "offset_bound_s": "1/100",
        "drift_bound_s_per_s": "1/1000",
    }
    other["alignment"] = emit(tmp_path / "alignment.json", doc)
    plan = {
        "origin": "physical",
        "passport_sha256": passport[0]["sha256"],
        "journal_sha256": sha,
        "run_id": "cryodaq-v1-test",
        "window_s": [1, 9],
        "external_journals": [
            {
                "sha256": ext,
                "alignment_evidence_id": "clock-log",
                "alignment_sha256": other["alignment"]["sha256"],
                "maximum_alignment_uncertainty_s": 0 if case == "overlimit" else "1/50",
            }
        ],
    }
    evidence = {"passport": passport[0], "acquisition_sources": [primary, other]}
    args = (tmp_path, plan, evidence, passport[1], {sha: path, ext: other_path})
    if case == "valid":
        _, sources = physical_provenance(*args)
        assert sources[ext]["alignment_window_s"] == (0, 10)
        assert sources[ext]["alignment_uncertainty_s"] == Fraction(1, 50)
    elif case in {"narrow", "overlimit"}:
        with pytest.raises(MissingReference):
            physical_provenance(*args)
    else:
        with pytest.raises(ValueError) as err:
            physical_provenance(*args)
        assert not isinstance(err.value, MissingReference)


def test_replays_issued_c1_receipt(tmp_path, passport):
    from cvtl_v2.c1 import run_c1_pipeline

    # Generated observations exercise the existing offline C1 receipt writer.
    mapping = _base_mapping()
    mapping_path = tmp_path / "source-mapping.json"
    mapped = emit(mapping_path, mapping)
    raw = _write_cryodaq_v1_csv(
        tmp_path / "source.csv",
        [
            (
                1767225600 + second,
                spec["instrument_id"],
                spec["source_channel"],
                5.125 if spec["unit"] == "K" else 0,
                spec["source_unit"],
                "ok",
            )
            for second in range(0, 25, 2)
            for spec in mapping["channels"].values()
        ],
    )
    passport_path = tmp_path / "passport.json"
    doc = json.loads(passport_path.read_bytes())
    doc.update(start_s=1, end_s=23, window_lengths_s=[10], step_s=10)
    doc["temperatures"]["screens"] = []
    doc["branches"] = [
        {
            "id": "A",
            "voltage_channel": "U_A",
            "current_channel": "I_A",
            "current_sign": 1,
            "physical_boundary": "heater_sense",
        }
    ]
    verified_passport = emit(passport_path, doc)
    report = tmp_path / "report"
    run_c1_pipeline(
        raw, passport_path, report, input_format="cryodaq-v1", mapping_path=mapping_path
    )
    normalized = report / "normalized-journal.json"
    entry = {
        "journal_sha256": descriptor(normalized)["sha256"],
        "raw": descriptor(raw),
        "mapping": mapped,
        "receipt": descriptor(report / "receipt.json"),
    }
    digests, meta = read_replayed_acquisition(
        tmp_path, entry, normalized, passport_sha256=verified_passport["sha256"]
    )
    assert meta["effective_t0_utc"] == "2026-01-01T00:00:00+00:00"
    assert entry["receipt"]["sha256"] in digests


@pytest.mark.parametrize("reason", ["source inventory", "acceptance", "canonical pair"])
def test_missing_inventory_unaccepted_or_incompatible_passport(
    tmp_path, passport, reason
):
    passport_path = tmp_path / "passport.json"
    doc = json.loads(passport_path.read_bytes())
    if reason == "acceptance":
        doc["status"] = "unconfirmed"
    elif reason == "canonical pair":
        doc["assembly_id"] = "other-assembly"
    emit(passport_path, doc)
    exact, passport_sha = read(passport_path)
    entry, normalized = capture(tmp_path)
    sha = entry["journal_sha256"]
    ext = [{"sha256": "a" * 64}] if reason == "source inventory" else []
    plan = {
        "origin": "physical",
        "journal_sha256": sha,
        "passport_sha256": passport_sha,
        "run_id": "cryodaq-v1-test",
        "external_journals": ext,
    }
    evidence = {"passport": descriptor(passport_path), "acquisition_sources": [entry]}
    with pytest.raises(ValueError) as err:
        physical_provenance(tmp_path, plan, evidence, exact, {sha: normalized})
    assert isinstance(err.value, MissingReference) == (reason != "canonical pair")
