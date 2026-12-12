"""Use the archived triangle ramp to check independently anchored cooldown Q2."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_reference_background import fixture_copy, write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.cooldown_background import (
        CORRECTION_MODEL,
        _anchor_chronology,
        _archive_availability,
        calibration_samples,
        correction,
        independent_acquisition,
        read_calibration,
    )
    from formal.holdout.reference_watts import MissingReference


def test_complete_anchor_archive_must_be_available_at_registration():
    meta = {
        "effective_t0_utc": "1970-01-01T03:00:00+03:00",
        "input_format": "tabular",
        "observed_delivery_channels": ["other", "T2"],
        "journal": {
            "channels": {"T2": {}, "other": {}},
            "records": [
                {
                    "channel": "other",
                    "quality": "bad",
                    "t_s": 0,
                    "available_at_s": "1.25",
                },
                {"channel": "T2", "quality": "good", "t_s": 1, "available_at_s": 1},
            ],
        },
    }
    receipt = _anchor_chronology(meta, "1970-01-01T00:00:01.25Z")
    assert receipt["independent_last_available_unix_s"] == Fraction(5, 4)
    with pytest.raises(MissingReference, match="1/10000000000000000000000 s after"):
        _anchor_chronology(
            meta
            | {"exact_tabular_last_available_s": Fraction("1.2500000000000000000001")},
            "1970-01-01T00:00:01.25Z",
        )
    with pytest.raises(MissingReference, match="1/100 s after registration"):
        _anchor_chronology(meta, "1970-01-01T00:00:01.24Z")
    with pytest.raises(MissingReference, match="no registration UTC"):
        _anchor_chronology(meta, None)

    cutoff = "1970-01-01T00:00:01.25Z"
    with pytest.raises(MissingReference, match="unobserved delivery"):
        _anchor_chronology(meta | {"observed_delivery_channels": ["T2"]}, cutoff)
    meta["journal"]["channels"]["other"]["availability_basis"] = (
        "aperture_end_not_observed"
    )
    with pytest.raises(MissingReference, match="unobserved delivery"):
        _anchor_chronology(meta, cutoff)
    with pytest.raises(MissingReference, match="precedes the last anchor"):
        _anchor_chronology(
            meta, cutoff, {"available_by_utc": "1970-01-01T00:00:01.249999999Z"}
        )
    with pytest.raises(MissingReference, match="exceeds the registration"):
        _anchor_chronology(
            meta, cutoff, {"available_by_utc": "1970-01-01T00:00:01.250000001Z"}
        )
    meta["input_format"] = "cryodaq-v1"
    receipt = _anchor_chronology(meta, cutoff, {"available_by_utc": cutoff})
    assert receipt["independent_available_by_unix_s"] == Fraction(5, 4)
    assert "independent_last_available_unix_s" not in receipt


def test_archive_receipt_binds_raw_bytes_and_external_claims(tmp_path):
    claims = {
        "available_by_utc": "2025-12-30T00:04:17Z",
        "authority": "synthetic custodian",
        "record_id": "archive-receipt",
        "raw_sha256": "a" * 64,
    }
    digest = write(tmp_path / "receipt.json", {"schema_version": 1, **claims})
    item = claims | {"source": {"path": "receipt.json", "sha256": digest}}
    with pytest.raises(ValueError, match="different independent raw"):
        _archive_availability(tmp_path, item, "b" * 64, set())
    with pytest.raises(ValueError, match="reuses acquisition bytes"):
        _archive_availability(tmp_path, item, "a" * 64, {digest})
    with pytest.raises(ValueError, match="differs from the qualification"):
        _archive_availability(tmp_path, item | {"record_id": "other"}, "a" * 64, set())


def setup_ramp(base):
    integration = fixture_copy(base, lambda _a, _t: None)
    data = json.loads(integration.read_bytes())
    raw = b"separately qualified anchor measurements"
    source_path = base / "source.txt"
    source_path.write_bytes(raw)
    source_sha = hashlib.sha256(raw).hexdigest()
    passport = "a" * 64
    calibration = {
        "schema_version": 1,
        "origin": "test_only",
        "passport_sha256": passport,
        "operating_regime": "cooldown",
        "reference_regime": data["reference_regime"],
        "correction_model": CORRECTION_MODEL,
        "independent_evidence_id": "independent-anchor-fit",
        "source": {"path": source_path.name, "sha256": source_sha},
        "calibration": data["calibration"],
    }
    digest = write(base / "calibration.json", calibration)
    evidence = {
        "background_calibration": {"path": "calibration.json", "sha256": digest}
    }
    plan = {
        "origin": "test_only",
        "passport_sha256": passport,
        "operating_regime": "cooldown",
        "temperature_coordinate": data["temperature_coordinate"],
        "Q2": {
            "reference_regime": data["reference_regime"],
            "calibration_sha256": digest,
        },
    }
    observation = {
        "reference_background": {
            "path": integration.name,
            "sha256": hashlib.sha256(integration.read_bytes()).hexdigest(),
        },
        "band_thermometer": data["thermometer"],
        "background_applicability_evidence_id": "transfer-certified-for-ramp",
    }
    return plan, evidence, observation, source_sha


def test_cooldown_correction_integrates_and_binds_anchor_source(tmp_path):
    plan, evidence, observation, source_sha = setup_ramp(tmp_path)
    acquisition = observation["band_thermometer"]["source_journal_sha256"]
    cal = read_calibration(tmp_path, plan, evidence, {acquisition})
    receipt = correction(tmp_path, plan, observation, (0, 2), {}, cal)
    assert receipt["correction_J"] == (Fraction("0.09"), Fraction("0.11"))
    assert receipt["source_sha256"] == source_sha
    assert (
        receipt["background_input_sha256"]
        == observation["reference_background"]["sha256"]
    )
    assert (
        receipt["temperature_input_sha256"] == observation["band_thermometer"]["sha256"]
    )
    with pytest.raises(ValueError, match="same origin, regime, window and thermometer"):
        correction(tmp_path, plan, observation, (1, 2), {}, cal)


def test_window_cannot_replace_the_frozen_anchors_or_scalar(tmp_path):
    plan, evidence, observation, _ = setup_ramp(tmp_path)
    cal = read_calibration(tmp_path, plan, evidence, set())
    with pytest.raises(ValueError, match="only the anchored"):
        correction(
            tmp_path,
            plan,
            observation | {"reference_correction_J": [0, 0]},
            (0, 2),
            {},
            cal,
        )
    path = tmp_path / observation["reference_background"]["path"]
    data = json.loads(path.read_bytes())
    data["calibration"]["anchors"][1]["reference_background_W"] = [0, 0]
    observation["reference_background"]["sha256"] = write(path, data)
    with pytest.raises(ValueError, match="differ from the frozen calibration"):
        correction(tmp_path, plan, observation, (0, 2), {}, cal)


def test_calibration_scope_duplicate_or_missing_source(tmp_path):
    plan, evidence, observation, source_sha = setup_ramp(tmp_path)
    with pytest.raises(ValueError, match="reuses a cooldown acquisition"):
        read_calibration(tmp_path, plan, evidence, {source_sha})
    with pytest.raises(ValueError, match="frozen cooldown scope"):
        read_calibration(
            tmp_path, plan | {"operating_regime": "steady"}, evidence, set()
        )
    path = tmp_path / "source.txt"
    path.write_text("changed")
    with pytest.raises(ValueError, match="source SHA-256 mismatch"):
        read_calibration(tmp_path, plan, evidence, set())
    path.unlink()
    assert read_calibration(tmp_path, plan, evidence, set()) is None
    with pytest.raises(MissingReference, match="independent frozen background"):
        correction(tmp_path, plan, observation, (0, 2), {}, None)


def test_unknown_anchor_uncertainty_leaves_calibration_unavailable(tmp_path):
    plan, evidence, _, _ = setup_ramp(tmp_path)
    descriptor = evidence["background_calibration"]
    path = tmp_path / descriptor["path"]
    document = json.loads(path.read_bytes())
    del document["calibration"]["anchors"][0]["temperature_error_K"]
    descriptor["sha256"] = plan["Q2"]["calibration_sha256"] = write(path, document)
    assert read_calibration(tmp_path, plan, evidence, set()) is None


def test_physical_anchors_must_enclose_their_independent_paired_readings():
    journal = {
        "channels": {"T2": {"unit": "K"}, "B": {"unit": "W"}},
        "records": [
            {"channel": "T2", "t_s": 0, "value": 4, "quality": "good"},
            {"channel": "B", "t_s": 0, "value": ".2", "quality": "good"},
        ],
    }
    pairs = [{"time_s": 0, "background_channel": "B", "background_error_W": ".01"}]
    anchors = [{"temperature_K": 4, "reference_background_W": [".19", ".21"]}]
    calibration_samples(journal, pairs, anchors, "T2")
    anchors[0]["reference_background_W"] = [".20", ".21"]
    with pytest.raises(ValueError, match="disagrees with"):
        calibration_samples(journal, pairs, anchors, "T2")


def test_reencoded_and_time_shifted_cooldown_is_not_independent_background(
    tmp_path, monkeypatch
):
    acquisition, normalized = "a" * 64, "b" * 64

    def journal(run, axis, offset):
        return {
            "run_id": run,
            "assembly_id": "stand",
            "channels": {axis: {"unit": "K"}},
            "records": [
                {
                    "channel": axis,
                    "t_s": offset + index,
                    "value": reading,
                    "quality": "good",
                }
                for index, reading in enumerate((300, 8, 4))
            ],
        }

    original = {"journal": journal("cooldown", "T2", 0), "capture_ids": ["one"]}
    relabeled = {"journal": journal("ref", "other", 100), "capture_ids": ["two"]}
    monkeypatch.setattr(
        "formal.holdout.cooldown_background.read_replayed_acquisition",
        lambda *args, **kwargs: ({normalized}, relabeled),
    )
    with pytest.raises(ValueError, match="reuses a cooldown measurement series"):
        independent_acquisition(
            tmp_path,
            {"path": "ref.json", "sha256": normalized},
            {"source_acquisition": {"journal_sha256": normalized}},
            {"journal_sha256": acquisition, "passport_sha256": "c" * 64},
            {acquisition: original},
            {acquisition},
        )
