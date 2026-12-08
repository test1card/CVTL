import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _c1_rehearsal import make_rehearsal

from cvtl_v2.c1 import run_c1_pipeline
from cvtl_v2.contracts import load_passport

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {"stationary_cooling_capacity.png", "stationary_cooling_capacity.pdf",
            "cooling_capacity_curve.png", "cooling_capacity_curve.pdf", "fixture_diagnostics.png",
            "fixture_diagnostics.pdf", "c1-summary.json", "plateaus.csv", "c1_three_outcomes.md",
            "fixture_diagnostics.csv", "transition.csv", "normalized-journal.json", "receipt.json"}


def _json(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def combined(tmp_path_factory):
    base = tmp_path_factory.mktemp("c1-combined")
    return base, make_rehearsal(base / "inputs")


def test_combined_cli_and_deterministic_repeat(combined):
    base, files = combined
    primary, repeat = base / "result", base / "repeat"
    cmd = [sys.executable, "-B", "-m", "cvtl_v2.c1", str(files["tabular"]), str(files["passport"]),
           "--format", "tabular", "--mapping", str(files["mapping"]),
           "--reference-stage1-csv", str(ROOT / "data/machines/kde420sa_stage1_data.csv"), "--output"]
    for dest in (primary, repeat):
        run = subprocess.run([*cmd, str(dest)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr

    # Open the independent fixture truth only after freezing both reports.
    ref = _json(files["truth"])
    summary = _json(primary / "c1-summary.json")
    assert EXPECTED <= {p.name for p in primary.iterdir()}
    assert summary["accepted_plateaus"] == 4
    assert summary["absolute_windows"] == 0 and summary["combination_windows"] > 0
    assert summary["background_unknown"] and summary["transition_quantity"] == "q_c_minus_B_object_W"
    assert summary["transition_interval_windows"] > 0 and summary["non_good_records"] > 0
    assert summary["historical_reference_points"] == 6
    assert "background_unknown" in (primary / "c1_three_outcomes.md").read_text()
    assert summary["independent_accuracy"] == "not_confirmed"
    with (primary / "plateaus.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    h, times = (np.array(ref[k]) for k in ("H_object_J", "times_s"))
    all_windows = _json(primary / "contact_flow/windows.json")
    assert all(w["qc_W"] is None and w["E_B_J"] is None for w in all_windows)
    for row, expected in zip(rows, ref["plateaus"], strict=True):
        assert float(row["T2_mean_K"]) == pytest.approx(expected["T2_K"], abs=.03)
        assert float(row["P_heater_mean_W"]) == pytest.approx(expected["P_heater_W"], abs=1e-10)
        a, b = map(float, (row["start_s"], row["end_s"]))
        ha, hb = np.interp([a, b], times, h)
        assert float(row["dH_residual_mW"]) == pytest.approx(abs(hb - ha) / (b - a) * 1e3, abs=1e-5)
        assert float(row["dH_residual_mW"]) < 2 and row["dH_status"] == "complete"
        assert row["qc_window_mean_W"] == ""
        values = [w["measurable_combination_W"] for w in all_windows if w["a_s"] >= a and w["b_s"] <= b
                  and w["measurable_combination_W"] is not None]
        assert values and np.median(values) == pytest.approx(expected["P_heater_W"], abs=.001)
    # The cooldown and rising held-power program are distinct histories. Verify
    # transient energy on identical windows, rather than demanding equal power
    # at equal T2 for trajectories with different stored energy.
    e = np.array(ref["E_qc_J"]) - np.array(ref["E_B_J"])
    checks = [(w, np.interp([w["a_s"], w["b_s"]], times, e)) for w in all_windows
              if w["measurable_combination_W"] is not None]
    errors = [abs(w["measurable_combination_W"] - (v[1] - v[0]) / w["L_s"]) for w, v in checks]
    assert len(errors) >= 300 and max(errors) < 1e-6
    with (primary / "fixture_diagnostics.csv").open() as handle:
        diag = list(csv.DictReader(handle))
    assert any(r["check_minus_mid_K"] for r in diag) and any(not r["hot_minus_tail_K"] for r in diag)
    receipt = _json(primary / "receipt.json")
    assert {"input", "mapping", "passport", "reference_stage1"} == set(receipt["input_sha256"])
    for relative, expected in receipt["output_sha256"].items():
        assert hashlib.sha256((primary / relative).read_bytes()).hexdigest() == expected
        assert (primary / relative).read_bytes() == (repeat / relative).read_bytes()
        assert (primary / relative).stat().st_size
    assert (primary / "receipt.json").read_bytes() == (repeat / "receipt.json").read_bytes()
    print(f"C1 {len(rows)} plateaus, {len(errors)} supported windows, maximum error {max(errors):.4g} W")


def test_unknown_inventory_preserved(combined):
    base, files = combined
    p = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    assert p["status"] == "unconfirmed" and all(x["mass_kg"] is None for x in p["parts"])
    j = _json(files["mapping"])
    synthetic = load_passport(files["passport"])
    # Map the unconfirmed inventory onto the synthetic acquisition's available
    # electronics and context, not onto invented readings.
    for key in ("assembly_id", "branches", "start_s", "end_s", "window_lengths_s", "step_s"):
        p[key] = synthetic[key]
    p["temperatures"]["screens"] = []
    assert p["assembly_id"] == j["assembly_id"]
    passport = base / "unconfirmed.json"
    passport.write_text(json.dumps(p), encoding="utf-8")
    out = base / "unconfirmed-result"
    summary = run_c1_pipeline(files["tabular"], passport, out, input_format="tabular", mapping_path=files["mapping"])
    assert summary["absolute_windows"] == summary["combination_windows"] == 0
    rows = _json(out / "contact_flow/windows.json")
    assert all(w["status"] == "not_determined" for w in rows)
    assert any(reason.startswith("unknown_object_mass:") for w in rows for reason in w["reasons"])
    with (out / "plateaus.csv").open() as handle:
        assert all(r["dH_status"] == "partial_or_unknown" and not r["dH_residual_mW"]
                   for r in csv.DictReader(handle))


def test_external_cryodaq_pipeline_with_gm_pulsation_3p8k_and_hysteresis(tmp_path):
    """Realistic external CryoDAQ run: effective_midpoint 218S, unknown field_correction, 3.85..301 K, hysteresis."""
    p = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    masses = {"cu_hot_zone": 0.118, "cu_mid_zone": 0.705, "cu_tail_zone": 0.152,
              "ss_fasteners": 0.045, "heaters_body": 0.025}
    for part in p["parts"]:
        part["mass_kg"] = masses[part["id"]]
    p["assembly_id"] = "C1_REAL_REHEARSAL"
    p["status"] = "owner_accepted"
    p["branches"] = [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A",
                      "current_sign": 1, "physical_boundary": "heater_sense"}]
    p["temperatures"]["screens"] = ["T_screen_1"]
    p["start_s"], p["end_s"] = 0., 2100.
    p["window_lengths_s"], p["step_s"] = [12, 24], 12
    passport_path = tmp_path / "passport.json"
    passport_path.write_text(json.dumps(p), encoding="utf-8")

    # Build a synthetic CryoDAQ CSV: cooldown 301.2 -> 3.85 K (0..300 s), then 4 plateaus:
    # 0 W (300..750), 5 W (750..1200), 12 W (1200..1650), return 5 W (1650..2100)
    t = np.arange(0., 2101., 2.)
    t2 = np.piecewise(
        t,
        [t < 300, (t >= 300) & (t < 750), (t >= 750) & (t < 1200), (t >= 1200) & (t < 1650), t >= 1650],
        [lambda x: 301.2 - (301.2 - 3.85) * (x / 300.),
         lambda x: 3.85 + 0.08 * np.cos(2 * np.pi * x / 4.0),
         lambda x: 11.2 + 0.05 * np.cos(2 * np.pi * x / 4.0),
         lambda x: 16.4 + 0.04 * np.cos(2 * np.pi * x / 4.0),
         lambda x: 11.25 + 0.05 * np.cos(2 * np.pi * x / 4.0)],
    )
    power = np.select([t < 750, t < 1200, t < 1650], [0.0, 5.0, 12.0], default=5.0)
    t1 = np.select([t < 300, t < 750, t < 1200, t < 1650],
                   [295.0 - 266.5 * (t / 300.), 28.5, 30.5, 39.0], default=30.6)
    csv_path = tmp_path / "cryodaq.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["time_s", "T2_K", "T1_K", "Tf_hot_K", "Tf_mid_K", "Tf_tail_K", "Tf_check_K", "T_scr_K", "U_A_V", "I_A_A"])
        for ti, v2, v1, pw in zip(t, t2, t1, power, strict=True):
            dt_cu = 0.02 * pw
            w.writerow([ti, round(float(v2), 5), round(float(v1), 4),
                        round(float(v2 + 0.25 + dt_cu), 5), round(float(v2 + 0.20 + 0.5 * dt_cu), 5),
                        round(float(v2 + 0.18), 5), round(float(v2 + 0.205 + 0.5 * dt_cu), 5),
                        round(float(v1 + 2.0), 4), round(float(pw), 5), 1.0])

    mapping = {
        "time_column": "time_s", "time_unit": "s", "run_id": "c1-external-check",
        "assembly_id": "C1_REAL_REHEARSAL",
        "origin": {"kind": "external", "description": "CryoDAQ external format rehearsal"},
        "snapshot": {
            "assembly": "C1_REAL_REHEARSAL",
            "scheme": "CryoDAQ_tabular_Q1_zero",
            "calibration": {
                "aperture": "effective_midpoint",
                "aperture_assumption": "lakeshore_218s_62p5ms_scan_center",
            },
            "software": "CryoDAQ",
            "clock": "host_monotonic_s",
        },
        "channels": {
            "T2": {"column": "T2_K", "unit": "K", "location": "stage2", "reconstruction": "linear",
                   "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "T1": {"column": "T1_K", "unit": "K", "location": "stage1", "reconstruction": "linear",
                   "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_hot": {"column": "Tf_hot_K", "unit": "K", "location": "cu_hot", "reconstruction": "linear",
                       "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_mid": {"column": "Tf_mid_K", "unit": "K", "location": "cu_mid", "reconstruction": "linear",
                       "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_tail": {"column": "Tf_tail_K", "unit": "K", "location": "cu_tail", "reconstruction": "linear",
                        "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_check": {"column": "Tf_check_K", "unit": "K", "location": "cu_check", "reconstruction": "linear",
                         "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "T_screen_1": {"column": "T_scr_K", "unit": "K", "location": "screen", "reconstruction": "linear",
                           "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "U_A": {"column": "U_A_V", "unit": "V", "location": "heater_sense", "reconstruction": "previous",
                    "aperture_model": "point", "aperture_s": 0, "max_gap_s": 6.0},
            "I_A": {"column": "I_A_A", "unit": "A", "location": "heater_sense", "reconstruction": "previous",
                    "aperture_model": "point", "aperture_s": 0, "max_gap_s": 6.0},
        },
    }
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")

    out = tmp_path / "external-report"
    summary = run_c1_pipeline(
        csv_path, passport_path, out, input_format="tabular", mapping_path=mapping_path,
        reference_stage1_csv=ROOT / "data/machines/kde420sa_stage1_data.csv",
        min_duration_s=300., slope_limit_k_min=0.01, range_limit_k=0.25,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.35, allow_unvalidated_aperture=True,
        conditions="Q1 = 0, тест внешнего CryoDAQ",
    )
    assert EXPECTED <= {f.name for f in out.iterdir()}
    assert summary["origin"] == "external"
    assert summary["accepted_plateaus"] == 4
    # Frozen contact_flow oracle stays strict (0 windows), while diagnostic sensor balance succeeds
    assert summary["absolute_windows"] == 0 and summary["combination_windows"] == 0
    assert summary["diagnostic_sensor_windows"] > 10
    assert "field_correction_unknown" in summary["limitations"]
    assert any("finite_aperture_response_and_timing_not_validated" in x for x in summary["limitations"])
    with (out / "plateaus.csv").open(encoding="utf-8") as handle:
        prows = list(csv.DictReader(handle))
    assert [r["direction"] for r in prows] == ["initial", "up", "up", "down"]
    assert float(prows[0]["T2_mean_K"]) == pytest.approx(3.85, abs=0.02)


def test_dress_rehearsal_missing_aperture_assumption_gm_ripple_and_rejected_diagnostics(tmp_path):
    """Dress rehearsal: missing aperture_assumption + +-75 mK GM ripple + accepted & rejected shelf diagnostics."""
    p = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    masses = {"cu_hot_zone": 0.118, "cu_mid_zone": 0.705, "cu_tail_zone": 0.152,
              "ss_fasteners": 0.045, "heaters_body": 0.025}
    for part in p["parts"]:
        part["mass_kg"] = masses[part["id"]]
    p["assembly_id"] = "C1_DRESS_REHEARSAL"
    p["status"] = "owner_accepted"
    p["branches"] = [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A",
                      "current_sign": 1, "physical_boundary": "heater_sense"}]
    p["temperatures"]["screens"] = ["T_screen_1"]
    p["start_s"], p["end_s"] = 0., 2700.
    p["window_lengths_s"], p["step_s"] = [12, 24], 24
    passport_path = tmp_path / "passport.json"
    passport_path.write_text(json.dumps(p), encoding="utf-8")

    # Cooldown 0..300 s (300 -> 4.5 K, 0 W), then 4 shelves of 600 s each:
    # 1) 300..900 s:  0 W steady @ 4.5 K + +-75 mK GM ripple (ACCEPTED)
    # 2) 900..1500 s: 5 W steady @ 10.8 K + +-75 mK GM ripple (ACCEPTED)
    # 3) 1500..2100 s: 10 W drifting T2 (+0.03 K/min) + GM ripple (REJECTED: T2 slope)
    # 4) 2100..2700 s: 15 W steady T2, drifting T1 (+0.05 K/min) + GM ripple (REJECTED: T1 slope)
    rng = np.random.default_rng(20261214)
    t = np.arange(0.0, 2701.0, 2.0)
    jitter = rng.normal(0.0, 0.08, len(t))
    gm_t2 = 0.075 * np.sin(2.0 * np.pi * 1.0 * (t + jitter)) + rng.normal(0.0, 0.004, len(t))
    gm_t1 = 0.050 * np.sin(2.0 * np.pi * 1.0 * (t + jitter) + 0.5) + rng.normal(0.0, 0.005, len(t))
    gm_cu = 0.012 * np.sin(2.0 * np.pi * 1.0 * (t + jitter) + 0.2) + rng.normal(0.0, 0.003, len(t))

    t2 = np.piecewise(
        t,
        [t < 300, (t >= 300) & (t < 900), (t >= 900) & (t < 1500), (t >= 1500) & (t < 2100), t >= 2100],
        [
            lambda x: 300.0 - (300.0 - 4.5) * (x / 300.0),
            lambda x: 4.5 + np.zeros_like(x),
            lambda x: 10.8 + np.zeros_like(x),
            lambda x: 15.0 + 0.030 * ((x - 1500.0) / 60.0),
            lambda x: 19.5 + np.zeros_like(x),
        ],
    ) + np.where(t >= 300.0, gm_t2, 0.0)
    t1 = np.piecewise(
        t,
        [t < 300, (t >= 300) & (t < 900), (t >= 900) & (t < 1500), (t >= 1500) & (t < 2100), t >= 2100],
        [
            lambda x: 295.0 - 266.0 * (x / 300.0),
            lambda x: 29.0 + np.zeros_like(x),
            lambda x: 32.0 + np.zeros_like(x),
            lambda x: 36.0 + np.zeros_like(x),
            lambda x: 40.0 + 0.050 * ((x - 2100.0) / 60.0),
        ],
    ) + np.where(t >= 300.0, gm_t1, 0.0)
    power = np.select([t < 900, t < 1500, t < 2100], [0.0, 5.0, 10.0], default=15.0)
    cu_base = np.piecewise(
        t,
        [t < 300, (t >= 300) & (t < 900), (t >= 900) & (t < 1500), (t >= 1500) & (t < 2100), t >= 2100],
        [
            lambda x: 300.2 - (300.2 - 4.7) * (x / 300.0),
            lambda x: 4.7 + np.zeros_like(x),
            lambda x: 11.1 + np.zeros_like(x),
            lambda x: 15.3 + 0.030 * ((x - 1500.0) / 60.0),
            lambda x: 19.9 + np.zeros_like(x),
        ],
    ) + np.where(t >= 300.0, gm_cu, 0.0)

    csv_path = tmp_path / "dress.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["time_s", "T2_K", "T1_K", "Tf_hot_K", "Tf_mid_K", "Tf_tail_K", "Tf_check_K", "T_scr_K", "U_A_V", "I_A_A"])
        for ti, v2, v1, vc, pw in zip(t, t2, t1, cu_base, power, strict=True):
            w.writerow([ti, round(float(v2), 5), round(float(v1), 5),
                        round(float(vc + 0.05), 5), round(float(vc), 5), round(float(vc - 0.04), 5),
                        round(float(vc + 0.01), 5), round(float(v1 + 2.0), 4), round(float(pw), 5), 1.0])

    # Deliberately omit aperture_assumption from snapshot.calibration!
    mapping = {
        "time_column": "time_s", "time_unit": "s", "run_id": "dec14-dress-rehearsal-test",
        "assembly_id": "C1_DRESS_REHEARSAL",
        "origin": {"kind": "external", "description": "Virtual CryoDAQ dress rehearsal"},
        "snapshot": {
            "assembly": "C1_DRESS_REHEARSAL",
            "scheme": "CryoDAQ_tabular_Q1_zero",
            "calibration": {"aperture": "effective_midpoint"},
            "software": "CryoDAQ",
            "clock": "host_monotonic_s",
        },
        "channels": {
            "T2": {"column": "T2_K", "unit": "K", "location": "stage2", "reconstruction": "linear",
                   "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "T1": {"column": "T1_K", "unit": "K", "location": "stage1", "reconstruction": "linear",
                   "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_hot": {"column": "Tf_hot_K", "unit": "K", "location": "cu_hot", "reconstruction": "linear",
                       "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_mid": {"column": "Tf_mid_K", "unit": "K", "location": "cu_mid", "reconstruction": "linear",
                       "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_tail": {"column": "Tf_tail_K", "unit": "K", "location": "cu_tail", "reconstruction": "linear",
                        "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "Tf_check": {"column": "Tf_check_K", "unit": "K", "location": "cu_check", "reconstruction": "linear",
                         "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "T_screen_1": {"column": "T_scr_K", "unit": "K", "location": "screen", "reconstruction": "linear",
                           "aperture_model": "effective_midpoint", "aperture_s": 0.0625, "max_gap_s": 6.0},
            "U_A": {"column": "U_A_V", "unit": "V", "location": "heater_sense", "reconstruction": "previous",
                    "aperture_model": "point", "aperture_s": 0, "max_gap_s": 6.0},
            "I_A": {"column": "I_A_A", "unit": "A", "location": "heater_sense", "reconstruction": "previous",
                    "aperture_model": "point", "aperture_s": 0, "max_gap_s": 6.0},
        },
    }
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")

    # 1) With allow_unvalidated_aperture=True: unblocked, 2 accepted + 2 rejected with full diagnostics
    out_opt = tmp_path / "dress-report"
    summary = run_c1_pipeline(
        csv_path, passport_path, out_opt, input_format="tabular", mapping_path=mapping_path,
        min_duration_s=300., slope_limit_k_min=0.005, range_limit_k=0.10,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.35, allow_unvalidated_aperture=True,
    )
    assert summary["plateau_candidates"] == 4
    assert summary["accepted_plateaus"] == 2
    assert summary["rejected_plateaus"] == 2
    assert "unvalidated_aperture" in summary["limitations"]
    assert "unvalidated_aperture" in (out_opt / "c1_three_outcomes.md").read_text(encoding="utf-8")
    assert summary["plateau_rejection_reasons"]["temperature_slope_exceeds_limit:T2"] == 1
    assert summary["plateau_rejection_reasons"]["temperature_slope_exceeds_limit:T1"] == 1
    diags = summary["plateau_diagnostics"]
    assert [d["status"] for d in diags] == ["accepted", "accepted", "rejected", "rejected"]
    assert diags[2]["mean_power_w"] == pytest.approx(10.0, abs=1e-6)
    assert diags[2]["t2_slope_k_min"] == pytest.approx(0.030, abs=0.005)
    assert "temperature_slope_exceeds_limit:T2" in diags[2]["rejection_reasons"]
    assert diags[3]["mean_power_w"] == pytest.approx(15.0, abs=1e-6)
    assert diags[3]["t1_slope_k_min"] == pytest.approx(0.050, abs=0.005)
    assert "temperature_slope_exceeds_limit:T1" in diags[3]["rejection_reasons"]

    with (out_opt / "plateaus.csv").open(encoding="utf-8") as handle:
        prows = list(csv.DictReader(handle))
    assert len(prows) == 4
    assert [r["status"] for r in prows] == ["accepted", "accepted", "rejected", "rejected"]
    for r in prows:
        for col in ("status", "rejection_reasons", "t2_slope_k_min", "t1_slope_k_min",
                    "t2_range_k", "duration_s", "mean_power_w", "mean_t2_k"):
            assert col in r and r[col] != ""
    assert json.loads(prows[0]["rejection_reasons"]) == []
    assert "temperature_slope_exceeds_limit:T2" in json.loads(prows[2]["rejection_reasons"])
    assert "temperature_slope_exceeds_limit:T1" in json.loads(prows[3]["rejection_reasons"])

    # 2) Without allow_unvalidated_aperture: 0 accepted, all 4 rejected with explicit aperture diagnostics
    out_strict = tmp_path / "dress-strict"
    strict_summary = run_c1_pipeline(
        csv_path, passport_path, out_strict, input_format="tabular", mapping_path=mapping_path,
        min_duration_s=300., slope_limit_k_min=0.005, range_limit_k=0.10,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.35, allow_unvalidated_aperture=False,
    )
    assert strict_summary["accepted_plateaus"] == 0
    assert strict_summary["rejected_plateaus"] == 4
    assert strict_summary["plateau_candidates"] == 4
    assert strict_summary["plateau_rejection_reasons"]["unqualified_effective_aperture:T2"] == 4
    with (out_strict / "plateaus.csv").open(encoding="utf-8") as handle:
        strict_rows = list(csv.DictReader(handle))
    assert len(strict_rows) == 4
    assert all(r["status"] == "rejected" for r in strict_rows)
    assert all("unqualified_effective_aperture:T2" in json.loads(r["rejection_reasons"]) for r in strict_rows)
