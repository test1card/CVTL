"""Tests for legacy and native CryoDAQ ingestion into C1."""

import copy
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cvtl_v2._c1_cryodaq_v1 import (
    adapt_cryodaq2_to_journal,
    adapt_cryodaq_v1_to_journal,
)
from cvtl_v2._c1_plateaus import detect_stationary_plateaus
from cvtl_v2.c1 import run_c1_pipeline
from cvtl_v2.contracts import ContractError, load_passport

ROOT = Path(__file__).resolve().parents[2]


def _write_cryodaq_v1_csv(path: Path, rows: list[tuple]) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(["timestamp", "instrument_id", "channel", "value", "unit", "status"])
        writer.writerows(rows)
    return path


def _base_mapping() -> dict:
    return {
        "run_id": "cryodaq-v1-test",
        "assembly_id": "C1_V1_TEST",
        "origin": {"kind": "external", "description": "CryoDAQ v1 long CSV test"},
        "snapshot": {
            "assembly": "C1_V1_TEST",
            "scheme": "LS218S+Keithley2604B+VSP63D",
            "calibration": {
                "aperture": {
                    "model": "effective_midpoint",
                    "aperture_assumption": "host_poll_center_unvalidated",
                }
            },
            "software": "CryoDAQ v1",
            "clock": {"epoch": "UTC", "unit": "s", "monotonic": True},
        },
        "channels": {
            "T2": {
                "instrument_id": "LS218_1",
                "source_channel": "Т2 Криостат низ",
                "unit": "K",
                "source_unit": "K",
                "location": "stage2",
                "reconstruction": "linear",
                "aperture_model": "effective_midpoint",
                "aperture_s": 0.2,
                "max_gap_s": 10.0,
            },
            "T1": {
                "instrument_id": "LS218_1",
                "source_channel": "Т1 Криостат верх",
                "unit": "K",
                "source_unit": "K",
                "location": "stage1",
                "reconstruction": "linear",
                "aperture_model": "effective_midpoint",
                "aperture_s": 0.2,
                "max_gap_s": 10.0,
            },
            "Tf_hot": {
                "instrument_id": "LS218_1",
                "source_channel": "Т3 Горячая",
                "unit": "K",
                "source_unit": "K",
                "location": "cu_hot",
                "reconstruction": "linear",
                "aperture_model": "effective_midpoint",
                "aperture_s": 0.2,
                "max_gap_s": 10.0,
            },
            "Tf_mid": {
                "instrument_id": "LS218_1",
                "source_channel": "Т4 Средняя",
                "unit": "K",
                "source_unit": "K",
                "location": "cu_mid",
                "reconstruction": "linear",
                "aperture_model": "effective_midpoint",
                "aperture_s": 0.2,
                "max_gap_s": 10.0,
            },
            "Tf_tail": {
                "instrument_id": "LS218_1",
                "source_channel": "Т5 Нижняя",
                "unit": "K",
                "source_unit": "K",
                "location": "cu_tail",
                "reconstruction": "linear",
                "aperture_model": "effective_midpoint",
                "aperture_s": 0.2,
                "max_gap_s": 10.0,
            },
            "U_A": {
                "instrument_id": "Keithley_1",
                "source_channel": "Keithley_1/smua/voltage",
                "unit": "V",
                "source_unit": "V",
                "location": "heater_sense_A",
                "reconstruction": "previous",
                "aperture_model": "effective_midpoint",
                "aperture_s": 0.02,
                "max_gap_s": 10.0,
            },
            "I_A": {
                "instrument_id": "Keithley_1",
                "source_channel": "Keithley_1/smua/current",
                "unit": "A",
                "source_unit": "A",
                "location": "heater_branch_A",
                "reconstruction": "previous",
                "aperture_model": "effective_midpoint",
                "aperture_s": 0.02,
                "max_gap_s": 10.0,
            },
            "P_vac": {
                "instrument_id": "VSP63D_1",
                "source_channel": "pressure",
                "unit": "Pa",
                "source_unit": "mbar",
                "location": "chamber",
                "reconstruction": "previous",
                "aperture_model": "point",
                "aperture_s": 0,
                "max_gap_s": 30.0,
            },
        },
    }


def test_cryodaq_v1_long_csv_conversion_units_status_and_pipeline(tmp_path):
    t0 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    rows = []
    for sec in range(0, 722, 2):
        ts = t0 + timedelta(seconds=sec)
        # Microsecond offsets matching real CryoDAQ v1 async row timestamps
        rows.extend([
            ((ts + timedelta(microseconds=10)).isoformat(), "LS218_1", "Т1 Криостат верх", "28.50", "K", "ok"),
            ((ts + timedelta(microseconds=20)).isoformat(), "LS218_1", "Т2 Криостат низ",
             f"{4.95 if sec < 360 else 11.20:.4f}", "K", "ok"),
            ((ts + timedelta(microseconds=30)).isoformat(), "LS218_1", "Т3 Горячая",
             f"{5.15 if sec < 360 else 11.45:.4f}", "K", "ok"),
            ((ts + timedelta(microseconds=40)).isoformat(), "LS218_1", "Т4 Средняя",
             f"{5.10 if sec < 360 else 11.40:.4f}", "K", "ok"),
            ((ts + timedelta(microseconds=50)).isoformat(), "LS218_1", "Т5 Нижняя",
             f"{5.08 if sec < 360 else 11.35:.4f}", "K", "ok"),
            ((ts + timedelta(microseconds=200)).isoformat(), "Keithley_1", "Keithley_1/smua/voltage",
             "0.0" if sec < 360 else "5.2", "V", "ok"),
            ((ts + timedelta(microseconds=210)).isoformat(), "Keithley_1", "Keithley_1/smua/current",
             "1.0", "A", "ok"),
            ((ts + timedelta(microseconds=300)).isoformat(), "VSP63D_1", "pressure",
             "3.5e-6" if sec != 100 else "", "mbar", "ok" if sec != 100 else "timeout"),
        ])
    csv_path = _write_cryodaq_v1_csv(tmp_path / "measured_values.csv", rows)
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(_base_mapping(), ensure_ascii=False), encoding="utf-8")

    journal = adapt_cryodaq_v1_to_journal(csv_path, mapping_path)
    pvac = [r for r in journal["records"] if r["channel"] == "P_vac"]
    assert pvac[0]["value"] == pytest.approx(3.5e-4)  # mbar -> Pa (x100)
    assert any(r["quality"] == "bad" and r["value"] is None for r in pvac)

    # Full C1 pipeline end-to-end with --format cryodaq-v1 and nested calibration.aperture.aperture_assumption
    p = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    for part in p["parts"]:
        part["mass_kg"] = 0.1
    p["assembly_id"] = "C1_V1_TEST"
    p["status"] = "owner_accepted"
    p["branches"] = [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A",
                      "current_sign": 1, "physical_boundary": "heater_sense"}]
    p["temperatures"]["screens"] = []
    p["start_s"], p["end_s"] = 1., 719.
    p["window_lengths_s"], p["step_s"] = [12], 12
    passport_path = tmp_path / "passport.json"
    passport_path.write_text(json.dumps(p), encoding="utf-8")

    out = tmp_path / "report"
    summary = run_c1_pipeline(
        csv_path, passport_path, out, input_format="cryodaq-v1", mapping_path=mapping_path,
        min_duration_s=300., slope_limit_k_min=0.01, range_limit_k=0.1,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.2, allow_unvalidated_aperture=True,
    )
    assert summary["accepted_plateaus"] == 2
    assert summary["origin"] == "external"
    assert (out / "stationary_cooling_capacity.png").is_file()


def test_cryodaq_v1_rejects_bad_unit_and_nonmonotonic(tmp_path):
    t0 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(_base_mapping(), ensure_ascii=False), encoding="utf-8")
    csv_bad_unit = _write_cryodaq_v1_csv(
        tmp_path / "bad_unit.csv",
        [(t0.isoformat(), "LS218_1", "Т2 Криостат низ", "4.95", "C", "ok")],
    )
    with pytest.raises(ContractError, match="unexpected unit"):
        adapt_cryodaq_v1_to_journal(csv_bad_unit, mapping_path)

    # Clock regression (> 1.0 s) must fail, while small NTP rollback / duplicate drops cleanly
    csv_large_back = _write_cryodaq_v1_csv(
        tmp_path / "large_back.csv",
        [
            ((t0 + timedelta(seconds=200)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.95", "K", "ok"),
            ((t0 + timedelta(seconds=50)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.96", "K", "ok"),
        ],
    )
    with pytest.raises(ContractError, match="non-increasing timestamp"):
        adapt_cryodaq_v1_to_journal(csv_large_back, mapping_path)

    csv_ntp = _write_cryodaq_v1_csv(
        tmp_path / "ntp_jitter.csv",
        [
            ((t0 + timedelta(seconds=0)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.95", "K", "ok"),
            ((t0 + timedelta(seconds=2)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.96", "K", "ok"),
            ((t0 + timedelta(seconds=1.7)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.97", "K", "ok"),
            ((t0 + timedelta(seconds=2)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.96", "K", "ok"),
            ((t0 + timedelta(seconds=4)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.99", "K", "ok"),
        ],
    )
    journal = adapt_cryodaq_v1_to_journal(csv_ntp, mapping_path)
    assert len(journal["records"]) == 3
    assert journal["snapshot"]["clock_anomalies"]["dropped_nonmonotonic_records"] == 1
    assert journal["snapshot"]["clock_anomalies"]["exact_duplicate_records"] == 1
    assert journal["snapshot"]["clock_anomalies"]["max_rollback_s"] == pytest.approx(0.3, abs=1e-6)


def _create_cryodaq_sqlite(db_path: Path, rows: list[tuple]) -> Path:
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            "CREATE TABLE readings ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "timestamp REAL NOT NULL, "
            "instrument_id TEXT NOT NULL, "
            "channel TEXT NOT NULL, "
            "value REAL NOT NULL, "
            "unit TEXT NOT NULL, "
            "status TEXT NOT NULL)"
        )
        con.executemany(
            "INSERT INTO readings (timestamp, instrument_id, channel, value, unit, status) VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()
    finally:
        con.close()
    return db_path


def test_cryodaq_v1_sqlite_dir_zero_adc_noise_poll_jitter_vacuum_and_inst_u(tmp_path):
    """End-to-end daily SQLite directory with OFF-branch ADC noise, 3.5s poll jitter, vacuum, and instrumental u."""
    t0 = 1797242400.0
    day1_rows, day2_rows = [], []
    for sec in range(0, 722, 2):
        # Inject realistic 3.5 s poll jitter inside plateau 1 (still well under max_gap_s=10 s)
        if sec == 140:
            continue
        ts = t0 + sec + (0.5 if sec == 142 else 0.0)
        target = day1_rows if sec < 360 else day2_rows
        t2_val = 4.20 if sec < 360 else 10.50
        # Zero-power plateau has tiny negative ADC noise (-6e-12 W) that must NOT trigger polarity failure
        u_val = 1.5e-5 if sec < 360 else 5.0
        i_val = -4.0e-7 if sec < 360 else 1.0
        target.extend([
            (ts + 1e-5, "LS218_1", "Т1 Криостат верх", 28.5, "K", "ok"),
            (ts + 2e-5, "LS218_1", "Т2 Криостат низ", t2_val, "K", "ok"),
            (ts + 3e-5, "LS218_1", "Т3 Горячая", t2_val + 0.2, "K", "ok"),
            (ts + 4e-5, "LS218_1", "Т4 Средняя", t2_val + 0.15, "K", "ok"),
            (ts + 5e-5, "LS218_1", "Т5 Нижняя", t2_val + 0.1, "K", "ok"),
            (ts + 2e-4, "Keithley_1", "Keithley_1/smua/voltage", u_val, "V", "ok"),
            (ts + 2.1e-4, "Keithley_1", "Keithley_1/smua/current", i_val, "A", "ok"),
            (ts + 3e-4, "VSP63D_1", "pressure", 2.0e-6 if sec < 360 else 4.0e-6, "mbar", "ok"),
        ])

    db_dir = tmp_path / "daily_dbs"
    db_dir.mkdir()
    _create_cryodaq_sqlite(db_dir / "data_2026-12-14.db", day1_rows)
    _create_cryodaq_sqlite(db_dir / "data_2026-12-15.db", day2_rows)

    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(_base_mapping(), ensure_ascii=False), encoding="utf-8")

    p = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    p["assembly_id"] = "C1_V1_TEST"
    p["status"] = "owner_accepted"
    p["branches"] = [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A",
                      "current_sign": 1, "physical_boundary": "heater_sense"}]
    p["temperatures"]["screens"] = []
    p["start_s"], p["end_s"] = 1.0, 719.0
    p["window_lengths_s"], p["step_s"] = [60], 60
    passport_path = tmp_path / "passport.json"
    passport_path.write_text(json.dumps(p), encoding="utf-8")

    # Without respect_declared_max_gap, allow_unvalidated_aperture alone must NOT silently relax the 4.5 s gap
    out_strict_gap = tmp_path / "sqlite-report-strict-gap"
    strict_gap_summary = run_c1_pipeline(
        db_dir, passport_path, out_strict_gap, input_format="cryodaq-v1", mapping_path=mapping_path,
        min_duration_s=300.0, slope_limit_k_min=0.01, range_limit_k=0.1,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.2, allow_unvalidated_aperture=True,
        instrument_t2_u_k=0.05, instrument_p_rel=0.005, instrument_p_abs_w=0.005,
    )
    assert strict_gap_summary["accepted_plateaus"] == 1

    out = tmp_path / "sqlite-report"
    summary = run_c1_pipeline(
        db_dir, passport_path, out, input_format="cryodaq-v1", mapping_path=mapping_path,
        min_duration_s=300.0, slope_limit_k_min=0.01, range_limit_k=0.1,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.2, allow_unvalidated_aperture=True,
        respect_declared_max_gap=True,
        instrument_t2_u_k=0.05, instrument_p_rel=0.005, instrument_p_abs_w=0.005,
    )
    assert summary["accepted_plateaus"] == 2
    assert any(
        rel["rule"] == "respect_declared_max_gap" and rel["channel"] == "T2"
        and rel["gap_s"] == pytest.approx(4.5, abs=1e-6)
        for rel in summary["policy_relaxations"]
    )
    assert "cadence_gap_policy_relaxed:T2" in summary["limitations"]
    assert summary["plateau_p_vac_max_Pa"] == pytest.approx(4.0e-4)
    with (out / "plateaus.csv").open(encoding="utf-8") as handle:
        prows = list(csv.DictReader(handle))
    assert len(prows) == 2
    assert float(prows[0]["P_vac_max_Pa"]) == pytest.approx(2.0e-4)
    assert float(prows[1]["P_vac_max_Pa"]) == pytest.approx(4.0e-4)
    assert float(prows[0]["T2_u_combined_K"]) == pytest.approx(0.05, abs=1e-4)
    assert float(prows[1]["P_heater_u_combined_W"]) == pytest.approx(0.025495, abs=1e-4)
    receipt = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
    assert len(receipt["input_sha256"]["input"]) == 64


def test_cryodaq_v1_causal_aperture_chronological_sqlite_sort_and_clock_anomalies(tmp_path):
    """Regression: causal ADC aperture, chronological DB order (not filename), forward UTC jump, >1s rollback."""
    t0 = 1797242400.0
    # Deliberately name day1 AFTER day2 alphabetically to verify timestamp-based sorting!
    day1_rows = [(t0 + sec, "LS218_1", "Т2 Криостат низ", 5.0, "K", "ok") for sec in range(0, 20, 2)]
    # Inject a suspicious +8.0 s forward UTC jump inside day2 (cadence = 2 s, jump threshold = 7 s)
    day2_secs = [20, 22, 24, 26, 34, 36, 38, 40]
    day2_rows = [(t0 + sec, "LS218_1", "Т2 Криостат низ", 5.0, "K", "ok") for sec in day2_secs]

    db_dir = tmp_path / "out_of_order_dbs"
    db_dir.mkdir()
    _create_cryodaq_sqlite(db_dir / "z_first_day.db", day1_rows)
    _create_cryodaq_sqlite(db_dir / "a_second_day.db", day2_rows)

    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(_base_mapping(), ensure_ascii=False), encoding="utf-8")

    journal = adapt_cryodaq_v1_to_journal(db_dir, mapping_path)
    recs = journal["records"]
    assert len(recs) == len(day1_rows) + len(day2_rows)
    # Causal ADC aperture: [rel_s - 0.2, rel_s], midpoint t_s = rel_s - 0.1, available_at_s = rel_s
    for r in recs:
        assert r["aperture_start_s"] < r["t_s"] < r["aperture_end_s"]
        assert r["aperture_end_s"] == pytest.approx(r["available_at_s"])
        assert r["aperture_end_s"] - r["aperture_start_s"] == pytest.approx(0.2)
    # Forward jump of 8.0 s must be recorded in snapshot.clock_anomalies!
    anomalies = journal["snapshot"]["clock_anomalies"]
    assert anomalies["forward_jump_count"] == 1
    assert anomalies["max_forward_jump_s"] == pytest.approx(8.0)

    # Default max_clock_rollback_s tightened to 1.0 s: a 2.5 s rollback must now fail closed!
    csv_2p5 = _write_cryodaq_v1_csv(
        tmp_path / "rollback_2p5.csv",
        [
            (t0 + 10.0, "LS218_1", "Т2 Криостат низ", "5.0", "K", "ok"),
            (t0 + 7.5, "LS218_1", "Т2 Криостат низ", "5.0", "K", "ok"),
        ],
    )
    with pytest.raises(ContractError, match="non-increasing timestamp"):
        adapt_cryodaq_v1_to_journal(csv_2p5, mapping_path)

    # Verify run_c1_pipeline ALSO defaults to max_clock_rollback_s=1.0 (does not silently override to 5.0!)
    p = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    for part in p["parts"]:
        part["mass_kg"] = 0.1
    p["assembly_id"] = "C1_V1_ROLLBACK"
    p["status"] = "owner_accepted"
    p["branches"] = [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A",
                      "current_sign": 1, "physical_boundary": "heater_sense"}]
    p["temperatures"]["screens"] = []
    p["start_s"], p["end_s"] = 1.0, 20.0
    p["window_lengths_s"], p["step_s"] = [10], 10
    passport_path = tmp_path / "passport.json"
    passport_path.write_text(json.dumps(p), encoding="utf-8")
    with pytest.raises(ContractError, match="non-increasing timestamp"):
        run_c1_pipeline(csv_2p5, passport_path, tmp_path / "out_2p5", input_format="cryodaq-v1", mapping_path=mapping_path)


def test_cryodaq_v1_rejects_aliased_source_channel_and_empty_unit_on_ok(tmp_path):
    """Regression: forbid mapping one physical channel to two canonical names and fail-closed on empty unit."""
    t0 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    csv_ok = _write_cryodaq_v1_csv(
        tmp_path / "ok.csv",
        [(t0.isoformat(), "LS218_1", "Т2 Криостат низ", "4.95", "K", "ok")],
    )
    bad_map = _base_mapping()
    bad_map["channels"]["Tf_check"] = dict(bad_map["channels"]["T2"], location="cu_check")
    bad_map_path = tmp_path / "aliased_mapping.json"
    bad_map_path.write_text(json.dumps(bad_map, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate physical source channel"):
        adapt_cryodaq_v1_to_journal(csv_ok, bad_map_path)

    # Empty unit on an 'ok' mbar->Pa pressure row must NOT silently skip x100 conversion
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(_base_mapping(), ensure_ascii=False), encoding="utf-8")
    csv_empty_unit = _write_cryodaq_v1_csv(
        tmp_path / "empty_unit.csv",
        [(t0.isoformat(), "VSP63D_1", "pressure", "3.5e-6", "", "ok")],
    )
    with pytest.raises(ContractError, match="missing unit"):
        adapt_cryodaq_v1_to_journal(csv_empty_unit, mapping_path)

    # Non-ok row (e.g. timeout) with empty unit must still cleanly yield quality='bad'
    csv_timeout_empty = _write_cryodaq_v1_csv(
        tmp_path / "timeout_empty_unit.csv",
        [
            (t0.isoformat(), "VSP63D_1", "pressure", "3.5e-6", "mbar", "ok"),
            ((t0 + timedelta(seconds=2)).isoformat(), "VSP63D_1", "pressure", "", "", "timeout"),
        ],
    )
    j = adapt_cryodaq_v1_to_journal(csv_timeout_empty, mapping_path)
    assert j["records"][0]["value"] == pytest.approx(3.5e-4)
    assert j["records"][1]["quality"] == "bad" and j["records"][1]["value"] is None


def _write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    return path


def test_legacy_tabular_nested_aperture_keeps_replay_bytes(tmp_path):
    from cvtl_v2.c1 import adapt_tabular_to_journal

    mapping = _base_mapping()
    mapping.update(time_column="time", time_unit="s")
    del mapping["channels"]["P_vac"]
    keys = ("unit", "location", "reconstruction", "aperture_model", "aperture_s", "max_gap_s")
    mapping["channels"] = {name: {"column": name, **{k: spec[k] for k in keys}}
                           for name, spec in mapping["channels"].items()}
    raw = tmp_path / "source.csv"
    with raw.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", *mapping["channels"]])
        writer.writerows([t, 5.0, 51.0, 5.16, 5.1, 5.05, 3.0, 0.3] for t in range(0, 26, 2))
    mapping_path = _write_json(tmp_path / "mapping.json", mapping)
    passport = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    passport.update(assembly_id=mapping["assembly_id"], status="owner_accepted",
                    start_s=1, end_s=23, window_lengths_s=[10], step_s=10)
    passport["temperatures"]["screens"] = []
    passport["branches"] = [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A",
                             "current_sign": 1, "physical_boundary": "heater_sense"}]
    for part in passport["parts"]:
        part["mass_kg"] = 0.1
    passport_path = _write_json(tmp_path / "passport.json", passport)
    replayed = tmp_path / "replayed.json"
    adapt_tabular_to_journal(raw, mapping_path, replayed)
    output = tmp_path / "report"
    summary = run_c1_pipeline(raw, passport_path, output, input_format="tabular", mapping_path=mapping_path,
                              allow_unvalidated_aperture=True, min_duration_s=10, plateaus=[(2, 22)])
    assert (output / "normalized-journal.json").read_bytes() == replayed.read_bytes()
    assert summary["accepted_plateaus"] == 1
    assert all("unqualified_effective_aperture" not in reason for reason in summary["not_determined_reasons"])


def _write_wal(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def native_stationary(tmp_path_factory):
    """Same synthetic clocks, profiles and native envelopes as the Rust-encoder audit."""
    root = tmp_path_factory.mktemp("c1-cryodaq2")
    t0 = datetime(2026, 12, 14, tzinfo=UTC)
    utc0_us = int(t0.timestamp()) * 1_000_000
    channels, messages = {}, []

    def add(center, width, delay, instrument, channel, value, unit):
        finish = center + width // 2 + delay
        messages.append({
            "kind": "measurement", "producer_id": instrument, "epoch": "stationary-fixture-1",
            "monotonic_ns": finish * 1000, "utc_us": utc0_us + finish,
            "aperture_start_ns": (center - width // 2) * 1000,
            "aperture_end_ns": (center + width // 2) * 1000,
            "instrument_id": instrument, "channel": channel, "value": value,
            "unit": unit, "quality": "good", "clock_mode": "virtual_utc",
        })

    def spec(instrument, channel, unit, location, period, width):
        return {
            "instrument_id": instrument, "source_channel": channel, "source_unit": unit,
            "unit": unit, "location": location, "reconstruction": "linear" if unit == "K" else "previous",
            "aperture_model": "effective_midpoint", "aperture_s": width, "max_gap_s": 1.5 * period,
        }

    def t2(t):
        return 12 - 7 * t / 300 if t < 300 else 5.0 if t < 1000 else 6.2 if t < 1700 else 5.02

    boxes = (
        ("LS1", 375_000, 34_000, ((1, "T2", 0.0), (5, "T2_opp", 0.04))),
        ("LS2", 625_000, 71_000, ((1, "Tf_hot", 0.16), (3, "Tf_mid", 0.10), (5, "Tf_tail", 0.05))),
        ("LS3", 2_000_000, 97_000, ((1, "Tf_check", 0.11), (2, "T1", 51.0), (3, "T2_60", 0.022),
                                    (4, "T_heater", 0.25), (5, "T_screen", 67.0),
                                    (6, "T_screen_flange", 68.0), (7, "T_tank_plate", 70.0))),
    )
    for box, period, delay, ports in boxes:
        for index, (port, name, offset) in enumerate(ports):
            source = f"{box}_CH{port}"
            channels[name] = spec(box, source, "K", "T2_primary" if name == "T2" else name, period / 1e6, 0.05)
            phase = period * index // len(ports)
            for center in range(100_000 + phase, 2_420_000_000, period):
                t = center / 1e6
                value = (t2(t) + offset if offset < 1 else offset) + 0.0005 * math.sin(t / 8)
                if t >= 300:
                    value += 0.0003 * (t % 700) / 700
                add(center, 50_000, delay, box, source, value, "K")
    for index, (branch, prefix, u0, nominal) in enumerate((("A", "smua", 3.0, 0.90), ("B", "smub", 2.0, 0.60))):
        for role, suffix, unit, location in (("U", "V", "V", "sense"), ("I", "I", "A", "branch")):
            channels[f"{role}_{branch}"] = spec("keithley-1", f"{prefix}_{suffix}", unit, f"heater_{location}_{branch}",
                                                  1.0, 0.02)
        for center in range(200_000 + 100_000 * index, 2_420_000_000, 1_000_000):
            t = center / 1e6
            p0 = 0.0 if t < 300 else 2 * nominal if 1000 <= t < 1700 else nominal
            u = u0 + 0.0015 * math.sin(t / 10) if p0 else 0.0
            i = ((p0 + (0.01 if t >= 1700 else 0.0)) / u0
                 + 0.00025 * math.sin(t / 13) + 0.0001 * (t % 700) / 700) if p0 else 0.0
            for suffix, value, unit in (("V", u, "V"), ("I", i, "A"), ("P", u * i, "W"),
                                        ("R", u / i if i else 0.0, "Ohm"), ("output", float(bool(p0)), "1")):
                add(center, 20_000, 0, "keithley-1", f"{prefix}_{suffix}", value, unit)

    # Exporter's availability-anchored origin, with fixed 1 ms commit lag in this fixture.
    epoch_ns = utc0_us * 1000 + 76_000_000
    sequence, wal, journal_rows, catalog = Counter(), [], [], {}
    for ordinal, msg in enumerate(sorted(messages, key=lambda x: (x["utc_us"], x["instrument_id"], x["channel"])), 1):
        inst, name, unit = msg["instrument_id"], msg["channel"], msg["unit"]
        sequence[inst] += 1
        msg["sequence"] = sequence[inst]
        payload = hashlib.sha256(json.dumps(msg, separators=(",", ":")).encode()).hexdigest()
        wal.append({"ordinal": ordinal, "durable_utc_us": msg["utc_us"] + 1000,
                    "payload_sha256": payload, "message": msg})
        if unit == "1":
            continue
        catalog[name] = {"unit": unit, "location": inst, "aperture_model": "effective_midpoint",
                         "max_gap_s": 10.0, "reconstruction": "linear" if unit == "K" else "previous"}
        shift_ns = utc0_us * 1000 + 1_000_000 - epoch_ns
        start = (msg["aperture_start_ns"] + shift_ns) / 1e9
        end = (msg["aperture_end_ns"] + shift_ns) / 1e9
        avail = (msg["monotonic_ns"] + shift_ns) / 1e9
        journal_rows.append({"channel": name, "t_s": (start + end) / 2, "aperture_start_s": start,
                             "aperture_end_s": end, "available_at_s": avail, "value": msg["value"], "quality": "good"})
    assert len(wal) == 57_193 and len(journal_rows) == 52_353
    snapshot = {
        "assembly": "C1-STATIONARY-SYNTHETIC", "scheme": "cryodaq-v2-rust-process-plugins",
        "software": "cryodaq-core 2.0.0-alpha.1", "clock": {"epoch": f"core_origin_utc_ns:{epoch_ns}",
                                                          "unit": "s", "monotonic": True},
        "calibration": {"aperture": "effective_midpoint",
                        "aperture_assumption": "producer_reported_finite_aperture_unvalidated_in_cvtl"},
    }
    origin = {"kind": "external", "description": "Exported from CryoDAQ v2 Rust core availability-anchored WAL"}
    ids = {"run_id": "c1-stationary-format-audit", "assembly_id": snapshot["assembly"]}
    native = {"schema_version": 1, **ids, "origin": origin, "snapshot": snapshot, "channels": catalog,
              "records": journal_rows, "commands": []}
    mapping = {**ids, "t0_iso": t0.isoformat(), "channels": channels,
               "origin": {"kind": "test_only", "description": "Astra #65 synthetic regression"},
               "snapshot": {**snapshot, "calibration": {"aperture": {"model": "effective_midpoint",
                            "aperture_assumption": "producer_reported_finite_aperture_unvalidated_in_cvtl"}}}}
    wiring = {name: {key: chan[key] for key in ("instrument_id", "source_channel", "location")}
              for name, chan in channels.items()}
    uncertainty_iv = {"u_U_V": 0.002, "u_I_A": 0.0005, "VI_cov_VA": 0.0}
    evidence = {
        "wiring": wiring,
        "vacuum": {"source": "synthetic independent vacuum log", "max_pa": 0.001, "max_allowed_pa": 0.01,
                   "start_s": 0, "end_s": 2420},
        "calibration": {"u_T2_K": 0.01, "timing_T2_K": 0.0, "timing_P_W": 0.0,
                        "branches": {branch: uncertainty_iv for branch in "AB"}},
        "branches": {branch: {"iv_measured": True, "output_channel": f"smu{branch.lower()}_output"}
                     for branch in "AB"},
    }
    intervals = {
        "windows": [{"start_s": a, "end_s": b, "nominal_id": name}
                    for a, b, name in ((350, 970, "A"), (1050, 1670, "B"), (1750, 2370, "A"))],
        "stationary_evidence": evidence,
    }
    passport = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    passport.update(assembly_id=ids["assembly_id"], status="test_only", start_s=5, end_s=2400,
                    window_lengths_s=[30], step_s=30)
    passport["temperatures"]["screens"] = ["T_screen"]
    for part, mass in zip(passport["parts"], (0.05, 0.20, 0.10, 0.02, 0.01), strict=True):
        part.update(mass_kg=mass, source="Synthetic audit fixture mass only")
    passport["branches"] = [
        {"id": branch, "voltage_channel": f"U_{branch}", "current_channel": f"I_{branch}",
         "current_sign": 1, "physical_boundary": "heater_sense"} for branch in "AB"
    ]
    wal_dir = root / "wal"
    wal_dir.mkdir()
    return {
        "root": root, "cryodaq2-wal": wal_dir,
        "wal_file": _write_wal(wal_dir / "events-2026-12-14.ndjson", wal),
        "cryodaq2-journal": _write_json(root / "native.json", native),
        "mapping": _write_json(root / "mapping.json", mapping),
        "passport": _write_json(root / "passport.json", passport),
        "intervals": _write_json(root / "shelves.json", intervals),
    }


@pytest.fixture(scope="module", params=["cryodaq2-wal", "cryodaq2-journal"])
def native_report(native_stationary, request):
    fs = native_stationary
    input_format = request.param
    dest = fs["root"] / input_format
    summary = run_c1_pipeline(
        fs[input_format], fs["passport"], dest, input_format=input_format, mapping_path=fs["mapping"],
        plateaus=fs["intervals"], min_duration_s=600, t1_slope_limit_k_min=0.02,
        allow_unvalidated_aperture=True, range_limit_k=0.15, t2_range_limit_k=0.35,
        cooldown_end_s=270, plot_window_s=30, conditions="Q1 = 0",
    )
    return input_format, dest, summary


def test_native_cryodaq2_direct_stationary_curves_and_receipt(native_report, native_stationary):
    input_format, dest, summary = native_report
    is_wal = input_format == "cryodaq2-wal"
    assert summary["accepted_plateaus"] == summary["qualified_stationary_plateaus"] == 3
    assert (dest / "stationary_cooling_capacity.pdf").is_file()
    normalized = json.loads((dest / "normalized-journal.json").read_bytes())
    transport = normalized["snapshot"]["cryodaq2_import"]
    assert transport["source_records"] == (57_193 if is_wal else 52_353)
    assert transport["duplicates"] == 0
    excluded = {item["source_channel"]: item for item in transport["excluded_channels"]}
    for prefix in ("smua", "smub"):
        assert (excluded[f"{prefix}_R"]["unit"], excluded[f"{prefix}_R"]["count"]) == ("Ohm", 2420)
        if is_wal:
            assert (excluded[f"{prefix}_output"]["unit"], excluded[f"{prefix}_output"]["count"]) == ("1", 2420)
        else:
            assert f"{prefix}_output" not in excluded
    assert bool(normalized["snapshot"].get("record_wal_keys")) is is_wal
    assert bool(normalized["snapshot"].get("output_readbacks")) is is_wal
    receipt = json.loads((dest / "receipt.json").read_bytes())
    assert receipt["cryodaq2_import"] == transport
    for name in ("mapping", "plateaus"):
        source = native_stationary["intervals" if name == "plateaus" else name]
        assert receipt["input_sha256"][name] == hashlib.sha256(source.read_bytes()).hexdigest()
    with (dest / "plateaus.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    # Independent quadrature over the actual WAL aperture grid from the pinned audit.
    assert [float(row["T2_mean_K"]) for row in rows] == pytest.approx(
        [5.0001604054182165, 6.200156171768781, 5.020150933890723], abs=1e-8)
    assert [float(row["P_heater_mean_W"]) for row in rows] == pytest.approx(
        [1.5002306333897168, 3.0003108965045966, 1.5202161951853275], abs=1e-8)


def test_native_cryodaq2_wrong_required_unit_rejected(native_stationary, tmp_path):
    fs = native_stationary
    native = json.loads(fs["cryodaq2-journal"].read_bytes())
    native["channels"]["LS1_CH1"]["unit"] = "Ohm"
    source = _write_json(tmp_path / "bad-unit.json", native)
    dest = tmp_path / "invalid-report"
    with pytest.raises(ContractError, match="unit"):
        run_c1_pipeline(source, fs["passport"], dest, input_format="cryodaq2-journal", mapping_path=fs["mapping"])
    assert not dest.exists()


def test_native_cryodaq2_nested_aperture_uses_wal_bounds(native_report, native_stationary, tmp_path):
    input_format, dest, _ = native_report
    normalized = json.loads((dest / "normalized-journal.json").read_bytes())
    calibration = normalized["snapshot"]["calibration"]
    assert calibration["aperture_assumption"] == "producer_reported_finite_aperture_unvalidated_in_cvtl"
    # LS3 channel index 4 of 7. The Journal origin is 1 ms later than the
    # measurement clock due to the exporter's commit anchoring.
    t = (100_000 + 2_000_000 * 4 // 7) / 1e6 + (0.001 if input_format == "cryodaq2-journal" else 0)
    screen = next(row for row in normalized["records"] if row["channel"] == "T_screen")
    assert [screen[k] for k in ("aperture_start_s", "t_s", "aperture_end_s")] == pytest.approx(
        [t - 0.025, t, t + 0.025], abs=1e-10)
    assert screen["available_at_s"] - screen["aperture_end_s"] == pytest.approx(
        0.098 if input_format == "cryodaq2-wal" else 0.097, abs=1e-10)
    fs = native_stationary
    mapping = json.loads(fs["mapping"].read_bytes())
    mapping["snapshot"]["calibration"]["aperture_assumption"] = "contradictory_declaration"
    path = _write_json(tmp_path / "contradictory.json", mapping)
    invalid = tmp_path / "invalid-aperture"
    with pytest.raises((ContractError, ValueError), match="aperture"):
        run_c1_pipeline(fs[input_format], fs["passport"], invalid, input_format=input_format, mapping_path=path)
    assert not invalid.exists()


def test_native_cryodaq2_journal_rejects_conflicting_source_aperture(native_stationary, tmp_path):
    fs = native_stationary
    native = json.loads(fs["cryodaq2-journal"].read_bytes())
    calibration = native["snapshot"]["calibration"]
    calibration["aperture"] = {
        "model": "effective_midpoint",
        "aperture_assumption": "contradictory_declaration",
    }
    source = _write_json(tmp_path / "conflicting-journal.json", native)
    dest = tmp_path / "invalid-report"
    with pytest.raises(ValueError, match="conflicting_aperture_assumption"):
        run_c1_pipeline(source, fs["passport"], dest, input_format="cryodaq2-journal", mapping_path=fs["mapping"])
    assert not dest.exists()


def test_native_cryodaq2_duplicate_or_conflicting_readouts(native_stationary, tmp_path):
    fs = native_stationary
    # A short prefix has all mapped roles. Insert an alternative before or
    # after the original to exercise time and WAL key independently.
    with fs["wal_file"].open(encoding="utf-8") as file:
        rows = [json.loads(next(file)) for _ in range(300)]
    target = next(i for i, row in enumerate(rows) if row["message"]["channel"] == "LS1_CH1")
    original = rows[target]
    path = tmp_path / "events-2026-12-14.ndjson"

    def adapt(records):
        return adapt_cryodaq2_to_journal(_write_wal(path, records), fs["mapping"], input_format="cryodaq2-wal")

    control = adapt(rows)
    repeat = adapt([*rows[:target], original, *rows[target:]])
    assert repeat["records"] == control["records"]
    assert repeat["snapshot"]["cryodaq2_import"]["duplicates"] == 1

    for same_key in (True, False):
        altered = copy.deepcopy(original)
        msg = altered["message"]
        msg["value"] += 0.2
        if not same_key:
            msg["sequence"] += 1000
            altered["ordinal"] += 1000
        altered["payload_sha256"] = hashlib.sha256(json.dumps(msg, separators=(",", ":")).encode()).hexdigest()
        for first, second in ((original, altered), (altered, original)):
            with pytest.raises(ContractError, match="conflict"):
                adapt([*rows[:target], first, second, *rows[target + 1:]])


def _assess_first_native_shelf(journal, fs, *, slope=0.02, branch_a=None):
    intervals = json.loads(fs["intervals"].read_bytes())
    intervals["windows"] = intervals["windows"][:1]
    if branch_a is not None:
        intervals["stationary_evidence"]["branches"]["A"].update(branch_a)
    return detect_stationary_plateaus(
        journal, load_passport(fs["passport"]), plateaus=intervals, min_duration_s=600,
        t1_slope_limit_k_min=slope, allow_unvalidated_aperture=True, include_rejected=True,
    )[0]


@pytest.mark.parametrize("defect", ["heater_source", "swapped_t2"])
def test_native_cryodaq2_requires_independent_physical_wiring(native_report, native_stationary, defect):
    _, dest, _ = native_report
    journal = json.loads((dest / "normalized-journal.json").read_bytes())
    if defect == "heater_source":
        journal["channels"]["U_A"]["location"] = "heater_source"
        for row in journal["records"]:
            if row["channel"] == "U_A":
                row["value"] += 0.30
        with pytest.raises(ValueError, match="source voltage cannot be a heater-sense input"):
            _assess_first_native_shelf(journal, native_stationary)
        return
    a, b = [journal["channels"][key] for key in ("T2", "T2_opp")]
    a["source_channel"], b["source_channel"] = b["source_channel"], a["source_channel"]
    # The swapped port brings the opposite sensor's value, 40 mK warmer.
    for row in journal["records"]:
        if row["channel"] == "T2":
            row["value"] += 0.04
    row = _assess_first_native_shelf(journal, native_stationary)
    assert row["status"] == "rejected"
    assert "physical_wiring_unverified:T2" in row["rejection_reasons"]


@pytest.mark.parametrize("defect", ["drift", "no_t1_limit", "no_screen", "no_off"])
def test_native_cryodaq2_fail_closed_metrology(native_report, native_stationary, defect):
    _, dest, _ = native_report
    journal = json.loads((dest / "normalized-journal.json").read_bytes())
    if defect == "no_screen":
        journal["records"] = [row for row in journal["records"] if row["channel"] != "T_screen"]
    elif defect == "drift":
        for row in journal["records"]:
            if row["channel"] == "T1":
                row["value"] += 0.04 / 60 * row["t_s"]
    elif defect == "no_off":
        journal["snapshot"].pop("output_readbacks", None)
        for row in journal["records"]:
            if row["channel"] in {"U_A", "I_A"}:
                row["value"] = 0.0
    row = _assess_first_native_shelf(journal, native_stationary, slope=None if defect == "no_t1_limit" else 0.02)
    assert row["status"] == "rejected"
    expected = {"drift": "temperature_slope_exceeds_limit:T1", "no_t1_limit": "t1",
                "no_screen": "T_screen", "no_off": "off"}[defect]
    assert any(expected.lower() in reason.lower() for reason in row["rejection_reasons"])


def test_native_cryodaq2_off_requires_fresh_readback_and_residual_bound(native_report, native_stationary):
    input_format, dest, _ = native_report
    journal = json.loads((dest / "normalized-journal.json").read_bytes())
    for row in journal["records"]:
        if row["channel"] in {"U_A", "I_A"}:
            row["value"] = 0.0
    evidence = {"off_max_age_s": 1.5, "off_residual_bound_W": 0.002}
    if input_format == "cryodaq2-wal":
        for readback in journal["snapshot"]["output_readbacks"]:
            if readback["source_channel"] == "smua_output":
                readback["value"] = 0.0
    else:
        evidence["off_readbacks"] = [
            {"source": "synthetic independent readback log", "instrument_id": "keithley-1",
             "source_channel": "smua_output", "unit": "1", "quality": "good", "value": 0,
             "t_s": t, "available_at_s": t + 0.001}
            for t in range(349, 971)
        ]

    accepted = _assess_first_native_shelf(journal, native_stationary, branch_a=evidence)
    assert accepted["stationary_evidence_status"] == "qualified"
    assert accepted["off_residual_bound_W"] == pytest.approx(0.002)
    for change in ({"off_max_age_s": 0.25}, {"off_residual_bound_W": None}):
        rejected = _assess_first_native_shelf(journal, native_stationary, branch_a={**evidence, **change})
        assert rejected["status"] == "rejected"
        assert "off_readback_or_residual_unverified:A" in rejected["rejection_reasons"]


def test_native_cryodaq2_archive_can_revoke_but_not_establish_off(native_report, native_stationary):
    input_format, dest, _ = native_report
    journal = json.loads((dest / "normalized-journal.json").read_bytes())
    for row in journal["records"]:
        if row["channel"] in {"U_A", "I_A"}:
            row["value"] = 0.0
    off_rows = [
        {"source": "synthetic independent readback log", "instrument_id": "keithley-1",
         "source_channel": "smua_output", "unit": "1", "quality": "good", "value": 0.0,
         "t_s": t, "available_at_s": t + 0.001}
        for t in range(349, 970)
    ]
    evidence = {"off_max_age_s": 1.5, "off_residual_bound_W": 0.002}

    def assess(rows, independent=()):
        if input_format == "cryodaq2-wal":
            journal["snapshot"]["output_readbacks"] = rows
            evidence["off_readbacks"] = independent
        else:
            evidence["off_readbacks"] = rows
        return _assess_first_native_shelf(journal, native_stationary, branch_a=evidence)

    def rejected(row):
        assert row["status"] == "rejected"
        assert row["stationary_evidence_status"] == "diagnostic_only"
        assert row.get("off_residual_bound_W") is None
        assert "off_readback_or_residual_unverified:A" in row["rejection_reasons"]

    assert assess(off_rows)["stationary_evidence_status"] == "qualified"
    for availability in (969.98, 970.0, 970.01):
        readback = {**off_rows[-1], "t_s": 969.95, "available_at_s": availability}
        for contradiction in ({"value": 1.0}, {"quality": "bad"}, {"instrument_id": "other"}):
            rejected(assess([*off_rows, {**readback, **contradiction}]))
        if input_format == "cryodaq2-wal":
            rejected(assess(off_rows, independent=[{**readback, "value": 1.0}]))

    on = {**off_rows[-1], "value": 1.0, "available_at_s": 970.04}
    # The archive also covers the interval between the opening OFF and the shelf.
    rejected(assess([*off_rows, {**on, "t_s": 349.75}]))
    assert assess([*off_rows, {**on, "t_s": 970.0}])["status"] == "accepted"
    rejected(assess([*off_rows, {**on, "t_s": 970.01, "aperture_start_s": 969.99, "aperture_end_s": 970.03}]))

    # The penultimate readback covers to 969.5. Delivery at or after the
    # shelf end cannot fill the gap, nor can the independent source supplement WAL.
    for availability in (970.0, 970.01):
        rejected(assess([*off_rows[:-1], {**off_rows[-1], "available_at_s": availability}]))
    if input_format == "cryodaq2-wal":
        rejected(assess(off_rows[:-1], independent=[off_rows[-1]]))


def test_native_cryodaq2_wal_invalid_output_unit_revokes_off(native_stationary, tmp_path):
    fs = native_stationary
    off_channels = {"smua_V", "smua_I", "smua_output"}
    rows = []
    with fs["wal_file"].open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            msg = row["message"]
            if msg["monotonic_ns"] > 972_000_000_000:
                break
            if msg["channel"] in off_channels:
                msg["value"] = 0.0
                row["payload_sha256"] = hashlib.sha256(json.dumps(msg, separators=(",", ":")).encode()).hexdigest()
            rows.append(row)

    wal_path = tmp_path / "events-2026-12-14.ndjson"
    evidence = {"off_max_age_s": 1.5, "off_residual_bound_W": 0.002}

    def assess(records):
        journal = adapt_cryodaq2_to_journal(_write_wal(wal_path, records), fs["mapping"], input_format="cryodaq2-wal")
        return _assess_first_native_shelf(journal, fs, branch_a=evidence), journal["snapshot"]

    control, _ = assess(rows)
    assert control["stationary_evidence_status"] == "qualified"
    assert control["off_residual_bound_W"] == pytest.approx(0.002)
    original = next(row["message"] for row in reversed(rows) if row["message"]["channel"] == "smua_output")
    utc_origin_us = original["utc_us"] - original["monotonic_ns"] // 1000
    for available_us in (969_980_000, 970_010_000):
        for quality in ("good", "bad"):
            msg = {**original, "sequence": original["sequence"] + 100, "unit": "W", "quality": quality,
                   "value": 1.0 if quality == "good" else 0.0, "monotonic_ns": available_us * 1000,
                   "utc_us": utc_origin_us + available_us,
                   "aperture_start_ns": 969_940_000_000, "aperture_end_ns": 969_960_000_000}
            extra = {"ordinal": rows[-1]["ordinal"] + 1, "message": msg, "durable_utc_us": msg["utc_us"],
                     "payload_sha256": hashlib.sha256(json.dumps(msg, separators=(",", ":")).encode()).hexdigest()}
            rejected, snapshot = assess([*rows, extra])
            assert rejected["status"] == "rejected", (available_us, quality)
            assert rejected["stationary_evidence_status"] == "diagnostic_only"
            assert rejected.get("off_residual_bound_W") is None
            assert "off_readback_or_residual_unverified:A" in rejected["rejection_reasons"]
            readback = snapshot["output_readbacks"][-1]
            assert (readback["unit"], readback["quality"]) == ("W", quality)
            assert (readback["t_s"], readback["available_at_s"]) == pytest.approx((969.95, available_us / 1e6))
            assert any(row["source_channel"] == "smua_output" and row["reason"] == "invalid_output_readback_unit"
                       for row in snapshot["cryodaq2_import"]["excluded_channels"])


def test_stationary_graph_does_not_assert_unwitnessed_q1(native_report, monkeypatch):
    from matplotlib.text import Text

    from cvtl_v2 import _c1_plots

    _, _, summary = native_report
    assert summary["stationary_quantity"] == "P_useful_W"
    assert summary["stationary_Q2"] is None
    assert summary["stationary_Q1_zero_verified"] is False
    assert summary["background_unknown"]

    texts = []

    def collect(fig, path):
        texts.extend(artist.get_text() for artist in fig.findobj(match=Text))
        _c1_plots.plt.close(fig)

    monkeypatch.setattr(_c1_plots, "_save", collect)
    row = {
        "status": "accepted", "stationary_evidence_status": "qualified", "direction": "initial",
        "T2_mean_K": 5.0, "P_heater_mean_W": 1.5, "T2_sd_K": 0.001, "P_heater_sd_W": 0.001, "T1_mean_K": 51.0,
    }
    _c1_plots.plot_stationary_capacity("unused", [row], [], origin="test_only")
    assert texts
    assert not any("Q1=0" in label.replace("$", "").replace("_", "").replace(" ", "") for label in texts)


def test_native_cryodaq2_nominal_repeat_uncertainty_budget(native_report):
    _, dest, summary = native_report
    with (dest / "plateaus.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["direction"] for row in rows] == ["initial", "up", "down"]
    assert [row["nominal_id"] for row in rows] == ["A", "B", "A"]
    assert [float(rows[i]["T2_u_combined_K"]) for i in (0, 2)] == pytest.approx([0.014144, 0.014144], abs=1e-6)
    # Within-half spread and separate drift avoid counting the latter twice.
    assert [float(row["P_heater_u_combined_W"]) for row in rows] == pytest.approx(
        [0.010244, 0.002961, 0.010247], abs=1e-6)
    diagnostics = summary["plateau_diagnostics"]
    paired, unpaired, returned = [row["repeat_differences"] for row in diagnostics]
    assert paired == [{"plateau_id": "plateau-003", "delta_P_W": pytest.approx(0.019985562, abs=1e-8),
                       "delta_T2_K": pytest.approx(0.019990528, abs=1e-8)}]
    assert unpaired == []
    assert returned[0]["delta_P_W"] == -paired[0]["delta_P_W"]
    assert returned[0]["delta_T2_K"] == -paired[0]["delta_T2_K"]
    for key, expected in (("T2_uncertainty_components_K", 0.009995264), ("P_uncertainty_components_W", 0.009992781)):
        half_spans = [row[key]["repeat_envelope"] for row in diagnostics]
        assert half_spans[0] == pytest.approx(expected, abs=1e-8)
        assert half_spans[1] is None
        assert half_spans[2] == half_spans[0]
