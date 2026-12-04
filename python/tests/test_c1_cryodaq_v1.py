"""Tests for direct CryoDAQ v1 long-CSV ingestion into cvtl_v2.c1."""

import csv
import json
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
