"""Tests for direct CryoDAQ v1 long-CSV ingestion into cvtl_v2.c1."""

import csv
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cvtl_v2._c1_cryodaq_v1 import adapt_cryodaq_v1_to_journal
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
            ((t0 + timedelta(seconds=2)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.98", "K", "ok"),
            ((t0 + timedelta(seconds=4)).isoformat(), "LS218_1", "Т2 Криостат низ", "4.99", "K", "ok"),
        ],
    )
    journal = adapt_cryodaq_v1_to_journal(csv_ntp, mapping_path)
    assert len(journal["records"]) == 3
    assert journal["snapshot"]["clock_anomalies"]["dropped_nonmonotonic_records"] == 2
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
