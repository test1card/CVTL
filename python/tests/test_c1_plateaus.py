import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cvtl_v2._c1_plateaus import (
    _hf_noise_scale,
    _Trace,
    channel_trace,
    detect_stationary_plateaus,
    sensor_window_balance,
)

ROOT = Path(__file__).resolve().parents[2]


def _record(name, t, value, quality="good"):
    return {"channel": name, "t_s": float(t), "value": value, "quality": quality,
            "aperture_start_s": float(t), "aperture_end_s": float(t), "available_at_s": float(t) + 0.1}


def _replace(journal, name, times, values):
    journal["records"] = [r for r in journal["records"] if r["channel"] != name] + [
        _record(name, t, float(v)) for t, v in zip(times, values, strict=True)]


def _fixture(end=1200, step=1):
    specs = {"Tf": ("K", "linear", 5), "T2": ("K", "linear", 4), "T1": ("K", "linear", 50),
             "screen": ("K", "linear", 30), "Tf_hot": ("K", "linear", 5.2),
             "Tf_check": ("K", "linear", 8), "U_sense": ("V", "previous", 1),
             "I_sense": ("A", "previous", .5), "U_force": ("V", "previous", 50)}
    journal = {"schema_version": 1, "run_id": "test-c1", "assembly_id": "c1",
               "origin": {"kind": "test_only"}, "snapshot": {"calibration": {"aperture": "point"}},
               "channels": {n: {"unit": unit, "location": n, "reconstruction": kind,
                                "max_gap_s": 4 * step, "aperture_model": "point"}
                            for n, (unit, kind, _) in specs.items()},
               "records": [_record(n, t, value) for t in range(0, end + 1, step)
                           for n, (_, _, value) in specs.items()],
               "commands": [{"t_s": 100, "value_W": 400}]}
    passport = {"schema_version": 1, "assembly_id": "c1", "status": "test_only",
                "boundary": "object_to_stage2", "parts": [
                    {"id": "fixture", "mass_kg": 2., "temperature_channel": "Tf", "source": "fixture",
                     "model": {"kind": "constant_cp", "cp_J_kg_K": 20, "T_min_K": 1, "T_max_K": 20}}],
                "branches": [{"id": "A", "voltage_channel": "U_sense", "current_channel": "I_sense",
                              "current_sign": 1, "physical_boundary": "heater_sense"}],
                "temperatures": {"Tf": "Tf", "T2": "T2", "T1": "T1", "screens": ["screen"]},
                "background": {"status": "known", "constant_W": .03, "source": "fixture"},
                "field_correction": {"status": "test_only", "constant_W": .001, "source": "fixture"},
                "uncertainty": {"kind": "scenario", "parameters": []},
                "start_s": 0., "end_s": float(end), "step_s": 1., "window_lengths_s": [float(end)]}
    return journal, passport


def test_sorted_channel_trace_and_bad_mask():
    j = {"records": [_record("Tf", 3, 5), _record("Tf", 2, 99, "bad"), _record("T2", 0, 4),
                     _record("Tf", 1, 4)]}
    t, y = channel_trace(j, "Tf")
    np.testing.assert_array_equal(t, [1, 2, 3])
    np.testing.assert_array_equal(y, [4, np.nan, 5])
    assert all(v.shape == (0,) for v in channel_trace(j, "absent"))


def test_manual_checks_duration_slope_span_and_actual_object_channels():
    j, p = _fixture(600)
    t = np.arange(601, dtype=float)
    _replace(j, "Tf_hot", t, 5.2 + t * .006 / 60)  # .03 K/300 s: slope only
    _replace(j, "T2", t, 4 + .07 * (1 - abs(t - 150) / 150).clip(0, 1))  # range only, 0 trend
    _replace(j, "Tf_check", t, 8 + t / 10)  # held-out check sensor, excluded
    _replace(j, "T1", t, 50 + t / 10)  # diagnostic only, never a gate here
    rows = detect_stationary_plateaus(j, p, plateaus=[(0, 300), (400, 500)])
    assert [r["status"] for r in rows] == ["rejected", "rejected"]
    assert set(rows[0]["reasons"]) == {"temperature_slope_exceeds_limit:Tf_hot", "temperature_span_exceeds_limit:T2"}
    assert rows[0]["object_temperatures"]["Tf_hot"]["slope_K_min"] == pytest.approx(.006)
    assert rows[0]["T2_span_K"] == pytest.approx(.07)
    assert rows[0]["T1_std_K"] == pytest.approx(30 / math.sqrt(12))
    assert "shorter_than_minimum_duration" in rows[1]["reasons"]
    assert rows[0]["source"] == "manual"
    assert "Tf_check" not in rows[0]["object_temperatures"]
    assert detect_stationary_plateaus(j, p) == []


def test_missing_raw_row_bad_row_and_optional_conditions():
    j, p = _fixture()
    j["records"] = [r for r in j["records"] if not (r["channel"] in {"T1", "screen"}
                    or (r["channel"] == "U_sense" and r["t_s"] == 400.))]
    bad = next(r for r in j["records"] if r["channel"] == "Tf" and r["t_s"] == 800)
    bad.update(quality="bad", value=None)
    rows = detect_stationary_plateaus(j, p)
    assert [(r["a_s"], r["b_s"]) for r in rows] == [(0., 399.), (401., 799.), (801., 1200.)]
    assert all(r["qc_window_mean_W"] == pytest.approx(.529) for r in rows)
    assert all(r["T1_mean_K"] is None and r["screen_conditions"] == {"screen": None} for r in rows)
    manual = detect_stationary_plateaus(j, p, plateaus=[(500, 900), (0, 500)])
    assert [r["a_s"] for r in manual] == [0, 500]
    assert all(not r["is_stationary_candidate"] for r in manual)
    assert manual[0]["gap_spans"] == [{"channel": "U_sense", "a_s": 399., "b_s": 401., "reason": "measurement_gap"}]
    assert manual[1]["gap_spans"][0]["channel"] == "Tf"


def test_basic_and_budget_temperature_gap_are_distinguished():
    j, p = _fixture(600)
    j["records"] = [r for r in j["records"] if r["channel"] != "screen"]
    p["background"]["radiation"] = [{"screen": "screen", "coefficient_W_K4": 1e-8}]
    assert detect_stationary_plateaus(j, p) == []
    row, = detect_stationary_plateaus(j, p, plateaus=[[0, 600]])
    assert row["status"] == "rejected"
    assert row["background_mean_W"] is None and row["qc_window_mean_W"] is None
    assert row["qc_minus_background_W"] == pytest.approx(.499)


def test_same_power_plateaus_remain_independent_with_observed_transition():
    j, p = _fixture(1200)
    t = np.arange(1201, dtype=float)
    _replace(j, "Tf", t, 5 + ((t - 550) / 100).clip(0, 1) * .2)
    rows = detect_stationary_plateaus(j, p)
    assert len(rows) == 2
    assert rows[0]["b_s"] < rows[1]["a_s"]
    assert [r["power_mean_W"] for r in rows] == pytest.approx([.5, .5])
    assert [r["Tf_mean_K"] for r in rows] == pytest.approx([5., 5.2], abs=.004)
    assert detect_stationary_plateaus(j, p, plateaus=[]) == []
    manual = detect_stationary_plateaus(j, p, plateaus=[(400, 800), (200, 300), (0, 500)])
    assert [r["status"] for r in manual] == ["accepted", "rejected", "rejected"]


def test_previous_is_evaluated_on_asynchronous_union_and_each_power_step_separates():
    j, p = _fixture(1200)
    u = np.arange(1201, dtype=float)
    i = np.r_[0., np.arange(.25, 1200, 1.), 1200.]
    _replace(j, "U_sense", u, 1 + (u >= 600))
    _replace(j, "I_sense", i, .5 + .01 * ((i >= 200.25) & (i < 300.25)))
    rows = detect_stationary_plateaus(j, p)
    assert [(r["a_s"], r["b_s"]) for r in rows] == [(0., 600.), (600., 1200.)]
    fraction = 100 / 600
    assert rows[0]["power_mean_W"] == pytest.approx(.5 + .01 * fraction)
    assert rows[0]["power_std_W"] == pytest.approx(.01 * math.sqrt(fraction * (1 - fraction)))
    assert rows[0]["power_ptp_W"] == pytest.approx(.01)
    assert rows[1]["power_mean_W"] == pytest.approx(1.)
    assert rows[1]["power_std_W"] == pytest.approx(0., abs=1e-14)


def test_linear_power_interior_extremum_and_sum_of_branches():
    j, p = _fixture(600, step=60)
    j["channels"]["U_sense"]["reconstruction"] = "linear"
    j["channels"]["I_sense"]["reconstruction"] = "linear"
    t = np.arange(0, 601., 60.)
    _replace(j, "U_sense", t, 1 + .2 * (np.arange(len(t)) % 2))
    _replace(j, "I_sense", t, 1.2 - .2 * (np.arange(len(t)) % 2))
    row, = detect_stationary_plateaus(j, p, plateaus=[(0, 600)])
    assert row["power_mean_W"] == pytest.approx(1.2 + .01 * 2 / 3)
    assert row["power_ptp_W"] == pytest.approx(.01)
    assert row["power_std_W"] == pytest.approx(.01 * 2 / math.sqrt(45))
    assert row["is_stationary_candidate"]
    # Exchange equal power across heater branches at a simultaneous step.
    j, p = _fixture(600)
    j["channels"].update(U_B=dict(j["channels"]["U_sense"]), I_B=dict(j["channels"]["I_sense"]))
    t = np.arange(601.)
    _replace(j, "U_sense", t, (t < 300).astype(float))
    _replace(j, "U_B", t, (t >= 300).astype(float))
    _replace(j, "I_B", t, np.full_like(t, -.5))
    p["branches"].append(dict(p["branches"][0], id="B", voltage_channel="U_B", current_channel="I_B", current_sign=-1))
    row, = detect_stationary_plateaus(j, p)
    assert (row["a_s"], row["b_s"], row["power_mean_W"], row["power_ptp_W"]) == pytest.approx((0, 600, .5, 0))


def test_unknown_enthalpy_has_partial_value_only_with_a_known_part():
    j, p = _fixture(600)
    t = np.arange(601.)
    _replace(j, "Tf", t, 5 + .001 * t / 60)
    p["parts"].append(dict(p["parts"][0], id="fastener", mass_kg=None, model=None))
    row, = detect_stationary_plateaus(j, p)
    assert row["status"] == "accepted"
    assert row["enthalpy_residual_status"] == "partial_or_unknown"
    assert row["physical_stationarity_status"] == "partial_or_unknown"
    assert row["delta_H_known_parts_J"] == pytest.approx(.4)
    assert row["dH_residual_mW"] == pytest.approx(.4 / .6)
    assert row["delta_H_object_J"] is None and row["qc_window_mean_W"] is None
    assert row["qc_minus_background_W"] is None
    p["parts"][0]["model"] = None
    row, = detect_stationary_plateaus(j, p)
    assert row["delta_H_known_parts_J"] is None
    assert row["dH_residual_mW"] is None


def test_known_background_and_field_match_unmodified_contact_flow(tmp_path):
    j, p = _fixture(600)
    t = np.arange(601.)
    _replace(j, "Tf", t, 5 + .001 * t / 60)
    _replace(j, "screen", t, 30 + .4 * (t / 600)**2)
    p["background"]["radiation"] = [{"screen": "screen", "coefficient_W_K4": 1e-8}]
    p["background"]["conduction"] = [{"warm_channel": "T1", "conductance_W_K": .0002}]
    p["parts"].append(dict(p["parts"][0], id="anchor", mass_kg=1., model={
        "kind": "cp_table", "T_K": [4., 6.], "cp_J_kg_K": [10., 14.]}))
    row, = detect_stationary_plateaus(j, p)
    jp, pp, out = tmp_path / "journal.json", tmp_path / "passport.json", tmp_path / "oracle"
    jp.write_text(json.dumps(j))
    pp.write_text(json.dumps(p))
    subprocess.run([sys.executable, "-B", "-m", "tools.contact_flow.analyze", str(jp), str(pp),
                    "--output", str(out)], cwd=ROOT, check=True, capture_output=True)
    reference, = json.loads((out / "windows.json").read_text())
    for ours, theirs in [("qc_window_mean_W", "qc_W"), ("qc_minus_background_W", "measurable_combination_W"),
                         ("delta_H_object_J", "delta_H_object_J"), ("E_B_J", "E_B_J"), ("E_h_J", "E_h_J")]:
        assert row[ours] == pytest.approx(reference[theirs], abs=1e-11, rel=0.)
    assert row["delta_H_object_J"] == pytest.approx(.4 + .1201 + .6)
    assert row["physical_stationarity_status"] == "not_established"
    p["background"].update(status="unknown", constant_W=None)
    row, = detect_stationary_plateaus(j, p)
    assert row["background_mean_W"] is None and row["qc_window_mean_W"] is None
    assert row["qc_minus_background_W"] == pytest.approx(reference["measurable_combination_W"])


def test_aperture_support_previous_boundaries_and_negative_polarity():
    j, p = _fixture(600)
    sample = next(r for r in j["records"] if r["channel"] == "I_sense" and r["t_s"] == 1)
    sample["aperture_start_s"] = .9
    row, = detect_stationary_plateaus(j, p, plateaus=[(.5, 450.)])
    assert "aperture_not_point:I_sense" in row["reasons"]
    sample["aperture_start_s"] = 1.
    p["branches"][0]["current_sign"] = -1
    assert detect_stationary_plateaus(j, p) == []
    row, = detect_stationary_plateaus(j, p, plateaus=[(.5, 450.)])
    assert "negative_dissipative_heater_power_check_polarity" in row["reasons"]
    assert row["power_mean_W"] is None


def test_effective_midpoint_scope_and_unknown_field_status():
    j, p = _fixture(600)
    j["channels"]["Tf"]["aperture_model"] = "effective_midpoint"
    for sample in j["records"]:
        if sample["channel"] == "Tf":
            sample["aperture_start_s"] -= .05
            sample["aperture_end_s"] += .05
    row, = detect_stationary_plateaus(j, p, plateaus=[(0, 600)])
    assert "unqualified_effective_aperture:Tf" in row["reasons"]
    j["snapshot"]["calibration"]["aperture_assumption"] = "test_time_center"
    p["field_correction"].update(status="unvalidated", constant_W=None)
    row, = detect_stationary_plateaus(j, p, slope_limit_k_min=0., range_limit_k=0.)
    assert {"plateau_id", "start_s", "end_s", "duration_s", "T2_mean_K", "T2_sd_K", "T1_mean_K",
            "Tf_hot_mean_K", "Tf_mid_mean_K", "Tf_tail_mean_K", "delta_T_cu_K", "P_heater_mean_W",
            "P_heater_sd_W", "dH_residual_mW", "dH_status", "qc_window_mean_W", "screens_mean_K",
            "source", "status", "qc_minus_background_W"} <= row.keys()
    assert (row["start_s"], row["end_s"], row["P_heater_mean_W"], row["T2_sd_K"]) == (0., 600., .5, 0.)
    assert row["dH_status"] == "partial_or_unknown" and row["delta_H_known_parts_J"] == 0.
    assert row["dH_dt_W"] is None and row["qc_window_mean_W"] is None
    assert p["field_correction"]["status"] == "unvalidated"
    j["origin"]["kind"], p["status"] = "external", "owner_accepted"
    row, = detect_stationary_plateaus(j, p, plateaus=[(0, 600)])
    assert "finite_aperture_response_and_timing_not_validated:Tf" in row["reasons"]


def test_invalid_force_mapping_and_manual_bounds():
    j, p = _fixture(600)
    with pytest.raises(ValueError, match="requires a_s < b_s"):
        detect_stationary_plateaus(j, p, plateaus=[(300, 0)])
    row, = detect_stationary_plateaus(j, p, plateaus=[(-1, 600)])
    assert row["source"] == "manual" and row["status"] == "rejected"
    assert "outside_passport_bounds" in row["reasons"]
    p["branches"][0]["voltage_channel"] = "U_force"
    with pytest.raises(ValueError, match="force voltage cannot be a heater-sense input"):
        detect_stationary_plateaus(j, p)


def test_long_irregular_trace_with_no_stationary_segment():
    j, p = _fixture(20000, step=4)
    rng = np.random.default_rng(94217)
    t = np.r_[0., np.arange(4., 20000., 4.) + rng.uniform(-.2, .2, size=4999), 20000.]
    _replace(j, "Tf", t, 5 + t * .015 / 60)
    assert detect_stationary_plateaus(j, p) == []


def test_external_effective_midpoint_t1_gate_and_t2_pulsation_tolerance():
    j, p = _fixture(1200, step=2)
    j["origin"]["kind"], p["status"] = "external", "owner_accepted"
    p["field_correction"].update(status="unknown", constant_W=None)
    j["snapshot"]["calibration"]["aperture_assumption"] = "lakeshore_218s_62p5ms_scan_center"
    t = np.arange(0., 1201., 2.)
    # 0.18 K peak-to-peak GM pulsation on T2 (above 50 mK default, below 0.35 K T2 cap)
    _replace(j, "T2", t, 4.8 + 0.09 * np.cos(2 * np.pi * t / 4.0))
    # T1 drifts at 0.06 K/min on [0, 600], settles at 0.002 K/min on [600, 1200]
    t1_vals = np.where(t <= 600., 35.0 - 0.06 * (t / 60.), 34.4 - 0.002 * ((t - 600.) / 60.))
    _replace(j, "T1", t, t1_vals)
    for ch in ("Tf", "Tf_hot", "T2", "T1"):
        j["channels"][ch]["aperture_model"] = "effective_midpoint"
    for r in j["records"]:
        if r["channel"] in ("Tf", "Tf_hot", "T2", "T1"):
            r["aperture_start_s"] -= 0.03125
            r["aperture_end_s"] += 0.03125
    # Default strict call still rejects unvalidated aperture on external origin
    strict = detect_stationary_plateaus(j, p, plateaus=[(600, 1200)])
    assert strict[0]["status"] == "rejected"
    assert any("finite_aperture_response_and_timing_not_validated" in r for r in strict[0]["reasons"])
    # Opt-in external plateau mode with T1 slope gate & T2 pulsation cap
    manual = detect_stationary_plateaus(
        j, p, plateaus=[(0, 600), (600, 1200)],
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.35, allow_unvalidated_aperture=True,
    )
    assert manual[0]["status"] == "rejected"
    assert "temperature_slope_exceeds_limit:T1" in manual[0]["reasons"]
    assert manual[1]["status"] == "accepted"
    assert manual[1]["T2_span_K"] == pytest.approx(0.18, abs=0.02)
    assert any("finite_aperture_response_and_timing_not_validated" in note
               for note in manual[1]["aperture_limitations"])
    auto = detect_stationary_plateaus(
        j, p, min_duration_s=300., t1_slope_limit_k_min=0.02,
        t2_range_limit_k=0.35, allow_unvalidated_aperture=True,
    )
    assert len(auto) == 1 and auto[0]["start_s"] > 400. and abs(auto[0]["T1_slope_K_min"]) <= 0.02 + 1e-9


def test_plateau_direction_labels_for_hysteresis_check():
    j, p = _fixture(2400, step=4)
    t = np.arange(0., 2401., 4.)
    # 0 W -> 5 W -> 10 W -> 5 W -> 5 W -> 0 W (each 400 s)
    power = np.select([t < 400, t < 800, t < 1200, t < 1600, t < 2000], [0.0, 5.0, 10.0, 5.0, 5.0], default=0.0)
    _replace(j, "U_sense", t, power)
    _replace(j, "I_sense", t, np.ones_like(t))
    rows = detect_stationary_plateaus(
        j, p, min_duration_s=300., plateaus=[(0, 396), (404, 796), (804, 1196), (1204, 1596), (1604, 1996), (2004, 2400)]
    )
    assert [r["direction"] for r in rows] == ["initial", "up", "up", "down", "repeat", "down"]


def test_previous_channel_right_edge_max_gap_enforced_under_external_effective_midpoint():
    """Regression: stale previous U/I (last sample at 3.99 s, max_gap=10 s) must NOT bridge to 601.9 s."""
    j, p = _fixture(700, step=2)
    j["origin"]["kind"], p["status"] = "external", "owner_accepted"
    p["field_correction"].update(status="unknown", constant_W=None)
    j["snapshot"]["calibration"]["aperture_assumption"] = "host_poll_center_unvalidated"
    for ch in ("U_sense", "I_sense"):
        j["channels"][ch]["aperture_model"] = "effective_midpoint"
        j["channels"][ch]["max_gap_s"] = 10.0
    # Keep only U/I samples up to t = 3.99 s
    j["records"] = [r for r in j["records"] if r["channel"] not in {"U_sense", "I_sense"}]
    for t_val in (0.0, 1.99, 3.99):
        for ch, val in (("U_sense", 5.0), ("I_sense", 1.0)):
            j["records"].append({
                "channel": ch, "t_s": t_val, "value": val, "quality": "good",
                "aperture_start_s": t_val - 0.01, "aperture_end_s": t_val + 0.01,
                "available_at_s": t_val + 0.01,
            })
    manual, = detect_stationary_plateaus(
        j, p, min_duration_s=300., plateaus=[(1.9, 601.9)], allow_unvalidated_aperture=True,
    )
    assert manual["status"] == "rejected"
    assert any("measurement_gap:U_sense" in r or "measurement_gap:I_sense" in r for r in manual["reasons"])
    assert manual["gap_spans"]
    assert manual["E_h_J"] is None

    # Diagnostic sensor_window_balance on [100, 200] s must also return empty (undetermined)
    vals, _ = sensor_window_balance(
        j, p, [{"window_id": "w1", "a_s": 100.0, "b_s": 200.0}], allow_unvalidated_aperture=True,
    )
    assert vals == {}


def test_utc_forward_jump_excludes_crossing_auto_and_manual_plateaus():
    """Regression: +6 s UTC forward jump (8 s dt < 10 s max_gap) must block crossing windows."""
    j, p = _fixture(800, step=2)
    j["origin"]["kind"], p["status"] = "external", "owner_accepted"
    p["field_correction"].update(status="unknown", constant_W=None)
    for ch in j["channels"]:
        j["channels"][ch]["max_gap_s"] = 10.0
    # Shift all timestamps after 200 s by +6 s (leaving a 8 s interval [200, 208])
    for r in j["records"]:
        if r["t_s"] > 200.0:
            r["t_s"] += 6.0
            r["aperture_start_s"] += 6.0
            r["aperture_end_s"] += 6.0
            r["available_at_s"] += 6.0
    p["end_s"] = 806.0
    j["snapshot"]["clock_anomalies"] = {
        "dropped_nonmonotonic_records": 0,
        "max_rollback_s": 0.0,
        "tolerance_s": 1.0,
        "rollback_channels": [],
        "rollback_power_records": 0,
        "forward_jump_count": 1,
        "max_forward_jump_s": 8.0,
        "forward_jumps": [{"channel": "T2", "t_from_s": 200.0, "t_to_s": 208.0, "dt_s": 8.0, "median_cadence_s": 2.0}],
        "forward_jumps_sample": [{"channel": "T2", "t_from_s": 200.0, "t_to_s": 208.0, "dt_s": 8.0, "median_cadence_s": 2.0}],
    }
    manual, = detect_stationary_plateaus(j, p, min_duration_s=600., plateaus=[(0.0, 600.0)])
    assert manual["status"] == "rejected"
    assert any(r.startswith("utc_forward_jump_in_window:") for r in manual["reasons"])
    # Auto plateaus must NOT cross [200, 208]
    auto = detect_stationary_plateaus(j, p, min_duration_s=300.)
    assert auto
    assert all(r["b_s"] <= 200.0 + 1e-9 or r["a_s"] >= 208.0 - 1e-9 for r in auto)

    # Codex PR #1 regression: a jump recorded ONLY on held-out Tf_check must NEVER affect window selection!
    j2, p2 = _fixture(600, step=2)
    j2["origin"]["kind"], p2["status"] = "external", "owner_accepted"
    p2["field_correction"].update(status="unknown", constant_W=None)
    j2["snapshot"]["clock_anomalies"] = {
        "dropped_nonmonotonic_records": 0, "max_rollback_s": 0.0, "tolerance_s": 1.0,
        "rollback_channels": [], "rollback_power_records": 0,
        "forward_jump_count": 1, "max_forward_jump_s": 8.0,
        "forward_jumps": [{"channel": "Tf_check", "t_from_s": 200.0, "t_to_s": 208.0, "dt_s": 8.0, "median_cadence_s": 2.0}],
        "forward_jumps_sample": [{"channel": "Tf_check", "t_from_s": 200.0, "t_to_s": 208.0, "dt_s": 8.0, "median_cadence_s": 2.0}],
    }
    manual_chk, = detect_stationary_plateaus(j2, p2, min_duration_s=600., plateaus=[(0.0, 600.0)])
    assert manual_chk["status"] == "accepted"
    auto_chk = detect_stationary_plateaus(j2, p2, min_duration_s=600.)
    assert len(auto_chk) == 1 and auto_chk[0]["start_s"] == 0.0 and auto_chk[0]["end_s"] == 600.0


def test_t1_symmetric_hump_rejected_by_local_subwindow_slope():
    """Regression: T1 = 30->32->30 K over 600 s (0 global slope, ±0.4 K/min local) must be rejected."""
    j, p = _fixture(600, step=2)
    t = np.arange(0., 601., 2.)
    t1_hump = 30.0 + 2.0 * (1.0 - np.abs(t - 300.0) / 300.0)
    _replace(j, "T1", t, t1_hump)
    manual, = detect_stationary_plateaus(
        j, p, min_duration_s=600., plateaus=[(0.0, 600.0)], t1_slope_limit_k_min=0.02,
    )
    assert manual["status"] == "rejected"
    assert "temperature_local_slope_exceeds_limit:T1" in manual["reasons"]
    assert manual["T1_max_local_slope_K_min"] == pytest.approx(0.4, abs=1e-3)
    assert manual["T1_local_slope_satisfied_s"] == pytest.approx(0.0, abs=1e-6)
    # Automatic detector must also reject the hump
    auto = detect_stationary_plateaus(j, p, min_duration_s=600., t1_slope_limit_k_min=0.02)
    assert auto == []


def test_t1_quarter_window_cosine_rejected_consistently_with_satisfied_duration():
    """Unstable 150 s cosine T1 with T1_local_slope_satisfied_s == 0 must be rejected."""
    j, p = _fixture(600, step=2)
    times = np.arange(0., 601., 2.)
    t1_cos = 30.0 + 0.1 * np.cos(2.0 * np.pi * times / 150.0)
    _replace(j, "T1", times, t1_cos)
    manual, = detect_stationary_plateaus(
        j, p, plateaus=[(0., 600.)], min_duration_s=600., t1_slope_limit_k_min=0.02,
    )
    assert manual["T1_local_slope_satisfied_s"] == pytest.approx(0.0, abs=1e-6)
    assert manual["status"] == "rejected"
    assert "temperature_local_slope_exceeds_limit:T1" in manual["reasons"]
    auto = detect_stationary_plateaus(j, p, min_duration_s=600., t1_slope_limit_k_min=0.02)
    assert auto == []


def test_allow_unvalidated_aperture_unblocks_missing_aperture_assumption():
    """Missing aperture_assumption blocks by default, but is honored when allow_unvalidated_aperture=True."""
    j, p = _fixture(600, step=2)
    j["origin"]["kind"], p["status"] = "external", "owner_accepted"
    p["field_correction"].update(status="unknown", constant_W=None)
    j["snapshot"]["calibration"] = {"aperture": "effective_midpoint"}  # deliberately no aperture_assumption
    for ch in ("Tf", "Tf_hot", "T2", "T1"):
        j["channels"][ch]["aperture_model"] = "effective_midpoint"
    for r in j["records"]:
        if r["channel"] in ("Tf", "Tf_hot", "T2", "T1"):
            r["aperture_start_s"] -= 0.03125
            r["aperture_end_s"] += 0.03125

    # Default fail-closed: 0 accepted, and include_rejected surfaces the exact aperture rejection
    assert detect_stationary_plateaus(j, p, min_duration_s=300.) == []
    diag = detect_stationary_plateaus(j, p, min_duration_s=300., include_rejected=True)
    assert len(diag) == 1
    assert diag[0]["status"] == "rejected"
    assert "unqualified_effective_aperture:T2" in diag[0]["rejection_reasons"]
    vals_strict, _ = sensor_window_balance(j, p, [{"window_id": "w1", "a_s": 0.0, "b_s": 600.0}])
    assert vals_strict == {}

    # Opt-in allow_unvalidated_aperture=True unblocks before plateau detection and records limitations
    accepted = detect_stationary_plateaus(j, p, min_duration_s=300., allow_unvalidated_aperture=True)
    assert len(accepted) == 1
    assert accepted[0]["status"] == "accepted"
    assert accepted[0]["rejection_reasons"] == []
    assert "unqualified_effective_aperture:T2" in accepted[0]["aperture_limitations"]
    assert "finite_aperture_response_and_timing_not_validated:T2" in accepted[0]["aperture_limitations"]
    vals_opt, lims_opt = sensor_window_balance(
        j, p, [{"window_id": "w1", "a_s": 0.0, "b_s": 600.0}], allow_unvalidated_aperture=True
    )
    assert "w1" in vals_opt
    assert "unqualified_effective_aperture:T2" in lims_opt


@pytest.mark.parametrize("mode", ["jittered_1hz", "aliased_1p05hz"])
def test_gm_75mk_ripple_steady_shelf_accepted_and_drifting_shelf_rejected(mode):
    """Steady shelf with +-75 mK ~1 Hz GM ripple + LS218S noise at 2 s cadence passes; genuine drift fails."""
    j, p = _fixture(600, step=2)
    rng = np.random.default_rng(20261214)
    t = np.arange(0.0, 601.0, 2.0)
    if mode == "jittered_1hz":
        jitter = rng.normal(0.0, 0.08, len(t))
        ripple_t2 = 0.075 * np.sin(2.0 * np.pi * 1.0 * (t + jitter)) + rng.normal(0.0, 0.005, len(t))
        ripple_t1 = 0.060 * np.sin(2.0 * np.pi * 1.0 * (t + jitter) + 0.7) + rng.normal(0.0, 0.006, len(t))
        ripple_cu = 0.015 * np.sin(2.0 * np.pi * 1.0 * (t + jitter) + 0.3) + rng.normal(0.0, 0.003, len(t))
    else:
        ripple_t2 = 0.075 * np.sin(2.0 * np.pi * 1.05 * t + 0.3) + rng.normal(0.0, 0.004, len(t))
        ripple_t1 = 0.055 * np.sin(2.0 * np.pi * 1.05 * t + 1.1) + rng.normal(0.0, 0.005, len(t))
        ripple_cu = 0.012 * np.sin(2.0 * np.pi * 1.05 * t + 0.5) + rng.normal(0.0, 0.003, len(t))

    _replace(j, "T2", t, 4.5 + ripple_t2)
    _replace(j, "T1", t, 30.0 + ripple_t1)
    _replace(j, "Tf", t, 5.0 + ripple_cu)
    _replace(j, "Tf_hot", t, 5.2 + ripple_cu)

    steady = detect_stationary_plateaus(
        j, p, min_duration_s=300., slope_limit_k_min=0.005, range_limit_k=0.10,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.35,
    )
    assert len(steady) == 1
    row = steady[0]
    assert row["status"] == "accepted"
    assert row["rejection_reasons"] == []
    assert abs(row["t2_slope_k_min"]) <= 0.005
    assert abs(row["t1_slope_k_min"]) <= 0.02
    assert 0.14 <= row["t2_range_k"] <= 0.35
    assert row["mean_t2_k"] == pytest.approx(4.5, abs=0.02)
    assert row["mean_power_w"] == pytest.approx(0.5, abs=1e-9)

    # Now superimpose a genuine 0.020 K/min T2 drift on top of the exact same +-75 mK GM ripple
    _replace(j, "T2", t, 4.5 + 0.020 * (t / 60.0) + ripple_t2)
    assert detect_stationary_plateaus(
        j, p, min_duration_s=300., slope_limit_k_min=0.005, range_limit_k=0.10,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.50,
    ) == []
    rejected = detect_stationary_plateaus(
        j, p, min_duration_s=300., slope_limit_k_min=0.005, range_limit_k=0.10,
        t1_slope_limit_k_min=0.02, t2_range_limit_k=0.50, include_rejected=True,
    )
    assert len(rejected) == 1
    assert rejected[0]["status"] == "rejected"
    assert "temperature_slope_exceeds_limit:T2" in rejected[0]["rejection_reasons"]
    assert rejected[0]["t2_slope_k_min"] == pytest.approx(0.020, abs=0.005)


def test_slow_cadence_does_not_inflate_hf_noise_allowance_and_rejects_150s_t1_oscillation():
    """Codex PR #10 regression: 30 s cadence (>10 s HF limit) must yield sigma_hf=0 and reject 150 s T1 cosine."""
    j, p = _fixture(600, step=30)
    times = np.arange(0.0, 601.0, 30.0)
    t1_cos = 30.0 + 0.1 * np.cos(2.0 * np.pi * times / 150.0)
    _replace(j, "T1", times, t1_cos)

    tr = _Trace("T1", times, t1_cos, False, np.ones(len(times), dtype=bool), np.zeros(len(times) - 1, dtype=bool), None)
    assert _hf_noise_scale(tr, 0.0, 600.0) == (0.0, 0.0)

    # Also verify timestamp-level triplet filtering: dt_med == 2 s and len >= 14 (max_lag == 1),
    # yet every triplet spans 28 s (> 10 s) on one side so all triplets must be excluded.
    sparse_t = np.array([
        0.0, 2.0, 30.0, 32.0, 60.0, 62.0, 90.0, 92.0, 120.0, 122.0, 150.0, 152.0, 180.0, 182.0,
    ])
    sparse_y = 30.0 + 0.1 * np.cos(2.0 * np.pi * sparse_t / 150.0)
    sparse_tr = _Trace(
        "T1", sparse_t, sparse_y, False,
        np.ones(len(sparse_t), dtype=bool), np.zeros(len(sparse_t) - 1, dtype=bool), None,
    )
    assert _hf_noise_scale(sparse_tr, 0.0, 182.0) == (0.0, 0.0)

    manual, = detect_stationary_plateaus(
        j, p, plateaus=[(0.0, 600.0)], min_duration_s=600.0, t1_slope_limit_k_min=0.02,
    )
    assert manual["status"] == "rejected"
    assert "temperature_local_slope_exceeds_limit:T1" in manual["rejection_reasons"]
    assert manual["T1_local_slope_satisfied_s"] == pytest.approx(0.0, abs=1e-6)
    assert detect_stationary_plateaus(j, p, min_duration_s=600.0, t1_slope_limit_k_min=0.02) == []


def test_r2_p1_2a_alternating_ripple_cannot_mask_slow_triangular_drift():
    """Round-2 P1-2a: 300 s +-0.020 K/min triangle + +-0.075 K alternating ripple MUST be rejected;
    flat 0.0 K/min + +-0.075 K GM/alternating ripple MUST still be accepted."""
    j, p = _fixture(300, step=2)
    t = np.arange(0.0, 301.0, 2.0)
    tri = 4.5 + 0.020 * (150.0 - np.abs(t - 150.0)) / 60.0
    alt = 0.075 * np.where(np.arange(len(t)) % 2 == 0, 1.0, -1.0)

    # 1) Pure triangular slow drift (+-0.020 K/min, net full-window slope ~0): REJECTED
    _replace(j, "T2", t, tri)
    m_tri, = detect_stationary_plateaus(
        j, p, plateaus=[(0.0, 300.0)], min_duration_s=300.0,
        slope_limit_k_min=0.005, t2_range_limit_k=0.35,
    )
    assert m_tri["status"] == "rejected"
    assert "temperature_local_slope_exceeds_limit:T2" in m_tri["rejection_reasons"]
    assert detect_stationary_plateaus(
        j, p, min_duration_s=300.0, slope_limit_k_min=0.005, t2_range_limit_k=0.35,
    ) == []

    # 2) Same +-0.020 K/min triangular drift PLUS +-0.075 K alternating ripple: MUST STILL BE REJECTED
    _replace(j, "T2", t, tri + alt)
    m_tri_alt, = detect_stationary_plateaus(
        j, p, plateaus=[(0.0, 300.0)], min_duration_s=300.0,
        slope_limit_k_min=0.005, t2_range_limit_k=0.35,
    )
    assert m_tri_alt["status"] == "rejected"
    assert "temperature_local_slope_exceeds_limit:T2" in m_tri_alt["rejection_reasons"]
    assert detect_stationary_plateaus(
        j, p, min_duration_s=300.0, slope_limit_k_min=0.005, t2_range_limit_k=0.35,
    ) == []

    # Also verify with 1.05 Hz aliased +-0.075 K GM ripple on top of the +-0.020 K/min triangle: REJECTED
    aliased = 0.075 * np.sin(2.0 * np.pi * 1.05 * t + 0.3)
    _replace(j, "T2", t, tri + aliased)
    m_tri_ali, = detect_stationary_plateaus(
        j, p, plateaus=[(0.0, 300.0)], min_duration_s=300.0,
        slope_limit_k_min=0.005, t2_range_limit_k=0.35,
    )
    assert m_tri_ali["status"] == "rejected"
    assert "temperature_local_slope_exceeds_limit:T2" in m_tri_ali["rejection_reasons"]

    # 3) Genuinely flat 0.0 K/min plateau with +-0.075 K alternating OR aliased GM ripple: ACCEPTED
    for rip in (alt, aliased):
        _replace(j, "T2", t, 4.5 + rip)
        m_flat, = detect_stationary_plateaus(
            j, p, plateaus=[(0.0, 300.0)], min_duration_s=300.0,
            slope_limit_k_min=0.005, t2_range_limit_k=0.35,
        )
        assert m_flat["status"] == "accepted", m_flat["rejection_reasons"]
        auto_flat = detect_stationary_plateaus(
            j, p, min_duration_s=300.0, slope_limit_k_min=0.005, t2_range_limit_k=0.35,
        )
        assert len(auto_flat) == 1 and auto_flat[0]["status"] == "accepted"


def test_r2_p1_2b_aperture_flag_does_not_relax_point_channel_gap_policy():
    """Round-2 P1-2b: allow_unvalidated_aperture=True must NEVER weaken cadence/gap checks for point channels,
    and explicit respect_declared_max_gap=True must record the relaxed rule, channel, and bridged gap."""
    j, p = _fixture(400, step=2)
    j["origin"]["kind"], p["status"] = "external", "owner_accepted"
    p["field_correction"].update(status="unknown", constant_W=None)
    # All channels remain aperture_model='point' with max_gap_s=8 s and 2 s cadence;
    # drop a single tick at t=200 s on T2 to create one 4 s gap (within declared max_gap_s=8 s).
    j["records"] = [r for r in j["records"] if not (r["channel"] == "T2" and r["t_s"] == 200.0)]

    # 1) Strict default: REJECTED due to 4 s gap (> 1.5 * 2 s cadence)
    strict, = detect_stationary_plateaus(j, p, plateaus=[(0.0, 400.0)], min_duration_s=300.0)
    assert strict["status"] == "rejected"
    assert "measurement_gap:T2" in strict["rejection_reasons"]
    assert detect_stationary_plateaus(j, p, min_duration_s=300.0) == []

    # 2) allow_unvalidated_aperture=True alone: MUST STILL BE REJECTED!
    ap_only, = detect_stationary_plateaus(
        j, p, plateaus=[(0.0, 400.0)], min_duration_s=300.0, allow_unvalidated_aperture=True,
    )
    assert ap_only["status"] == "rejected"
    assert "measurement_gap:T2" in ap_only["rejection_reasons"]
    assert detect_stationary_plateaus(j, p, min_duration_s=300.0, allow_unvalidated_aperture=True) == []

    # 3) Explicit respect_declared_max_gap=True: ACCEPTED and policy_relaxations is non-empty with exact details
    relaxed, = detect_stationary_plateaus(
        j, p, plateaus=[(0.0, 400.0)], min_duration_s=300.0, respect_declared_max_gap=True,
    )
    assert relaxed["status"] == "accepted"
    assert relaxed["aperture_limitations"] == []
    assert relaxed["policy_relaxations"], "policy_relaxations must never be empty when gap policy was relaxed"
    t2_relax = [
        rel for rel in relaxed["policy_relaxations"]
        if rel["rule"] == "respect_declared_max_gap" and rel["channel"] == "T2"
    ]
    assert len(t2_relax) == 1
    assert t2_relax[0]["a_s"] == pytest.approx(198.0)
    assert t2_relax[0]["b_s"] == pytest.approx(202.0)
    assert t2_relax[0]["gap_s"] == pytest.approx(4.0)
    assert t2_relax[0]["strict_limit_s"] == pytest.approx(3.0, abs=1e-6)
    assert t2_relax[0]["declared_max_gap_s"] == pytest.approx(8.0, abs=1e-6)


def test_r2_p2_2_short_power_dwell_emitted_in_rejected_diagnostics():
    """Round-2 P2-2: A 298 s constant-power dwell between two 300 s dwells must be reported in rejected
    diagnostics with reason='duration_below_min' and actual duration, without being accepted."""
    j, p = _fixture(900, step=2)
    t = np.arange(0.0, 901.0, 2.0)
    # Three constant-power dwells:
    # [0, 300] (300 s, 2 W), [300, 598] (298 s, 5 W), [598, 900] (302 s, 10 W)
    power = np.select([t < 300.0, t < 598.0], [2.0, 5.0], default=10.0)
    _replace(j, "U_sense", t, power)
    _replace(j, "I_sense", t, np.ones_like(t))

    # Default (include_rejected=False): only the two >= 300 s dwells are accepted
    accepted = detect_stationary_plateaus(j, p, min_duration_s=300.0)
    assert len(accepted) == 2
    assert [(r["start_s"], r["end_s"]) for r in accepted] == [(0.0, 300.0), (598.0, 900.0)]

    # With include_rejected=True: the 298 s dwell appears as rejected with duration_below_min and actual duration
    all_rows = detect_stationary_plateaus(j, p, min_duration_s=300.0, include_rejected=True)
    assert len(all_rows) == 3
    assert [r["status"] for r in all_rows] == ["accepted", "rejected", "accepted"]
    short_row = all_rows[1]
    assert short_row["start_s"] == pytest.approx(300.0)
    assert short_row["end_s"] == pytest.approx(598.0)
    assert short_row["duration_s"] == pytest.approx(298.0)
    assert short_row["mean_power_w"] == pytest.approx(5.0)
    assert "duration_below_min" in short_row["rejection_reasons"]
    assert not short_row["is_stationary_candidate"]
