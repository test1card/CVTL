"""PR B1 regression tests: Journal Integrity & Retrospective Evidence Support.

Covers all 5 Astra #17 counterexamples (F4, F5, CE-A, CE-B, CE-C), permanent trailing
sense dropout (CE-D), partial multi-branch dropout, `Tf_check` quarantine, `quality='bad'`
sensor faults, multi-segment Node-0 cartridge & OU whitener resets, and in-place
multi-segment 1D `(B0, bg_fix_frac)` quadrature parity in `solve_map_laplace`.
"""

from __future__ import annotations

import copy
import csv
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT / "python" / "src"), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.contracts import AssemblyPriorSpec, PlantConfig
from formal.adaptive_oed.inference import (
    IDX_B0,
    IDX_BG_FIX_FRAC,
    CartridgeWindowInput,
    NoiseModelConfig,
    build_default_prior,
    propagate_cartridge_trajectory,
    solve_map_laplace,
)
from formal.adaptive_oed.physics import specific_heat_j_kg_k
from formal.adaptive_oed.replay import (
    JournalSupportValidator,
    run_journal_shadow_replay_objects,
)
from test_adaptive_oed_pr25_regressions import (
    _build_4node_isothermal_journal_and_passport,
)
from tools.contact_flow.examples import analytic_case


def _nist_cu_case() -> tuple[dict[str, Any], dict[str, Any]]:
    j, p = analytic_case()
    t_grid = [4.0, 6.0, 10.0, 20.0, 40.0, 70.0, 110.0, 170.0, 240.0, 300.0]
    cp_grid = [float(specific_heat_j_kg_k("copper_ofhc", t)) for t in t_grid]
    p["parts"][0]["model"] = {"kind": "cp_table", "T_K": t_grid, "cp_J_kg_K": cp_grid}
    p["parts"][0]["mass_kg"] = 0.972
    return j, p


# ---------------------------------------------------------------------------
# F4: Thermal Physical Admissibility, Kelvin Units & Tf_check Quarantine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channel", "bad_value"),
    [
        ("T2", -10.0),
        ("T2", 0.0),
        ("T2", 0.5),
        ("T2", 5000.0),
        ("Tf", -10.0),
        ("screen", -10.0),
        ("T1", -10.0),
    ],
)
def test_b1_f4_rejects_nonphysical_temperature_on_every_consumed_channel(
    tmp_path: Path, channel: str, bad_value: float
) -> None:
    j, p = _nist_cu_case()
    injected = False
    for r in j["records"]:
        if r["channel"] == channel and float(r["t_s"]) >= 5.0:
            r["value"] = bad_value
            r["quality"] = "good"
            injected = True
            break
    assert injected
    with pytest.raises(ValueError, match="nonphysical_thermal_value"):
        run_journal_shadow_replay_objects(
            j, p, tmp_path / f"f4_{channel}_{bad_value}", target_window_s=6.0
        )


def test_b1_f4_rejects_non_kelvin_unit_on_consumed_thermal_and_bad_sense_unit(
    tmp_path: Path,
) -> None:
    j_t2_v, p = _nist_cu_case()
    j_t2_v["channels"]["T2"]["unit"] = "V"
    with pytest.raises(ValueError, match="consumed_thermal_channel_non_kelvin_unit:T2"):
        run_journal_shadow_replay_objects(
            j_t2_v, copy.deepcopy(p), tmp_path / "f4_t2_unit_v", target_window_s=6.0
        )

    j_u_a, _ = _nist_cu_case()
    j_u_a["channels"]["U_sense"]["unit"] = "A"
    with pytest.raises(ValueError, match="branch_voltage_channel_wrong_unit:U_sense"):
        run_journal_shadow_replay_objects(
            j_u_a, copy.deepcopy(p), tmp_path / "f4_u_unit_a", target_window_s=6.0
        )


def test_b1_f4_quarantines_poisoned_tf_check_before_validation_and_inference(
    tmp_path: Path,
) -> None:
    j_base, p_base = _nist_cu_case()
    j_tfc = copy.deepcopy(j_base)
    j_tfc["channels"]["Tf_check"] = {
        "unit": "K",
        "location": "fixture_check",
        "reconstruction": "linear",
        "max_gap_s": 5.0,
        "aperture_model": "point",
    }
    j_tfc["records"].extend(
        [
            {
                "channel": "Tf_check",
                "t_s": 5.0,
                "aperture_start_s": 5.0,
                "aperture_end_s": 5.0,
                "available_at_s": 5.0,
                "value": -10.0,
                "quality": "good",
            },
            {
                "channel": "Tf_check",
                "t_s": 10.0,
                "aperture_start_s": 10.0,
                "aperture_end_s": 10.0,
                "available_at_s": 10.0,
                "value": 999.0,
                "quality": "good",
            },
        ]
    )
    s_base = run_journal_shadow_replay_objects(
        j_base, copy.deepcopy(p_base), tmp_path / "base", target_window_s=6.0
    )
    s_tfc = run_journal_shadow_replay_objects(
        j_tfc, copy.deepcopy(p_base), tmp_path / "tfc", target_window_s=6.0
    )
    assert s_tfc["quarantined_tf_check_records"] == 2
    assert s_tfc["retrospective"]["q2_mean_w"] == s_base["retrospective"]["q2_mean_w"]
    assert s_tfc["retrospective"]["q2_sd_w"] == s_base["retrospective"]["q2_sd_w"]


def test_b1_f4_allows_bad_quality_sensor_fault_record_and_breaks_window_instead(
    tmp_path: Path,
) -> None:
    """A sensor fault flagged `quality='bad'` with `value=-999` acts as a break, not F4 error."""
    j, p = _nist_cu_case()
    for r in j["records"]:
        if r["channel"] == "T2" and float(r["t_s"]) == 10.0:
            r["value"] = -999.0
            r["quality"] = "bad"
            break
    out_dir = tmp_path / "bad_qual_fault"
    s = run_journal_shadow_replay_objects(j, p, out_dir, target_window_s=6.0)
    assert s["windows_spanning_gap_or_bad"] == 0
    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        a, b = float(r["t_start_s"]), float(r["t_end_s"])
        assert not (a - 1e-9 <= 10.0 <= b + 1e-9)


# ---------------------------------------------------------------------------
# F5: U_sense Gap (4, 14) -> Online Diagnostic Preserved, Zero Retro Leakage
# ---------------------------------------------------------------------------


def test_b1_f5_u_sense_gap_excludes_flagged_0_6_from_retro_and_preserves_online(
    tmp_path: Path,
) -> None:
    j, p = _nist_cu_case()
    j["channels"]["U_sense"]["max_gap_s"] = 5.0
    j["records"] = [
        r for r in j["records"] if not (r["channel"] == "U_sense" and 4.0 < float(r["t_s"]) < 14.0)
    ]
    out_dir = tmp_path / "f5_b1"
    s = run_journal_shadow_replay_objects(j, p, out_dir, target_window_s=6.0)

    sv = s["support_validation"]
    assert sv["online_windows_flagged"] >= 1
    assert any(
        abs(w["t_start_s"] - 0.0) <= 1e-6
        and abs(w["t_end_s"] - 6.0) <= 1e-6
        and any("gap:U_sense" in rsn for rsn in w["reasons"])
        for w in sv["online_flagged_windows"]
    )
    segs = sv["supported_segments"]
    assert all(not (lo < 14.0 - 1e-9 and hi > 4.0 + 1e-9) for lo, hi in segs)
    assert s["windows_spanning_gap_or_bad"] == 0
    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 3
    for r in rows:
        a, b = float(r["t_start_s"]), float(r["t_end_s"])
        assert not (a < 14.0 - 1e-9 and b > 4.0 + 1e-9)
        assert a >= 14.0 - 1e-9
        assert r["spans_gap_or_bad"] == "False"
    assert s["retrospective"]["n_windows"] >= 3


# ---------------------------------------------------------------------------
# Astra #17 Counterexamples A, B, C & Permanent Trailing Dropout D
# ---------------------------------------------------------------------------


def test_b1_ce_a_missing_all_u_and_i_seals_zero_windows_never_invented_0w(
    tmp_path: Path,
) -> None:
    j, p = _nist_cu_case()
    j["records"] = [r for r in j["records"] if r["channel"] not in ("U_sense", "I_sense")]
    out_dir = tmp_path / "ce_a"
    s = run_journal_shadow_replay_objects(j, p, out_dir, target_window_s=6.0)

    assert s["windows_sealed"] == 0
    assert s["windows_clean"] == 0
    assert s["support_validation"]["supported_segments"] == []
    assert s["support_validation"]["online_windows_sealed"] == 0
    assert s["retrospective"]["n_windows"] == 0
    assert not any(s["retrospective"]["visited_mask"])


def test_b1_ce_b_late_u_and_i_starting_at_15s_blocks_all_windows_before_15s(
    tmp_path: Path,
) -> None:
    j, p = _nist_cu_case()
    j["records"] = [
        r
        for r in j["records"]
        if not (r["channel"] in ("U_sense", "I_sense") and float(r["t_s"]) < 15.0)
    ]
    out_dir = tmp_path / "ce_b"
    s = run_journal_shadow_replay_objects(j, p, out_dir, target_window_s=6.0)

    assert s["support_validation"]["supported_segments"]
    for lo, _hi in s["support_validation"]["supported_segments"]:
        assert lo >= 15.0 - 1e-9
    assert s["windows_spanning_gap_or_bad"] == 0
    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 2
    for r in rows:
        a = float(r["t_start_s"])
        assert a >= 15.0 - 1e-9
        assert float(r["power_avg_w"]) == pytest.approx(2.0, abs=1e-9)
    for w_fl in s["support_validation"]["online_flagged_windows"]:
        assert w_fl["t_start_s"] >= 15.0 - 1e-9
        assert any("I_sense" in rsn for rsn in w_fl["reasons"])


def test_b1_ce_c_explicit_excluded_interval_2p9_3p1_blocks_0_6_window(
    tmp_path: Path,
) -> None:
    j, p = _nist_cu_case()
    out_dir = tmp_path / "ce_c"
    s = run_journal_shadow_replay_objects(
        j, p, out_dir, target_window_s=6.0, exclude_intervals=[[2.9, 3.1]]
    )

    assert s["excluded_interval_records"] > 0
    assert s["windows_spanning_gap_or_bad"] == 0
    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 3
    for r in rows:
        a, b = float(r["t_start_s"]), float(r["t_end_s"])
        assert not (a <= 3.1 + 1e-9 and b >= 2.9 - 1e-9)
    for w_fl in s["support_validation"]["online_flagged_windows"]:
        assert not (w_fl["t_start_s"] <= 3.1 + 1e-9 and w_fl["t_end_s"] >= 2.9 - 1e-9)
        assert any("I_sense" in rsn for rsn in w_fl["reasons"])


def test_b1_partial_two_branch_missing_branch_b_blocks_all_windows(tmp_path: Path) -> None:
    j, p = _nist_cu_case()
    j["channels"]["U_B"] = dict(j["channels"]["U_sense"])
    j["channels"]["I_B"] = dict(j["channels"]["I_sense"])
    p["branches"].append(
        {
            "id": "B",
            "voltage_channel": "U_B",
            "current_channel": "I_B",
            "current_sign": 1,
            "physical_boundary": "heater_sense",
        }
    )
    s = run_journal_shadow_replay_objects(j, p, tmp_path / "missing_b", target_window_s=6.0)
    assert s["windows_sealed"] == 0
    assert s["support_validation"]["online_windows_sealed"] == 0
    assert s["retrospective"]["n_windows"] == 0


def test_b1_trailing_power_dropout_blocks_windows_after_last_good_sample(
    tmp_path: Path,
) -> None:
    """Counterexample D: permanent U_sense dropout after t=4 s (max_gap=5 s) rejects [0, 6]."""
    j_d1, p_d1 = _nist_cu_case()
    j_d1["channels"]["U_sense"]["max_gap_s"] = 5.0
    j_d1["records"] = [
        r for r in j_d1["records"] if not (r["channel"] == "U_sense" and float(r["t_s"]) > 4.0)
    ]
    s_d1 = run_journal_shadow_replay_objects(
        j_d1, p_d1, tmp_path / "ce_d_perm_drop_4s", target_window_s=6.0
    )
    assert s_d1["windows_sealed"] == 0
    assert s_d1["retrospective"]["n_windows"] == 0

    j_d2, p_d2 = _nist_cu_case()
    j_d2["records"] = [
        r for r in j_d2["records"] if not (r["channel"] == "U_sense" and float(r["t_s"]) > 10.0)
    ]
    out_dir = tmp_path / "trailing_drop_10s"
    run_journal_shadow_replay_objects(j_d2, p_d2, out_dir, target_window_s=6.0)
    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1
    for r in rows:
        assert float(r["t_end_s"]) <= 10.0 + 1e-9


def test_b1_strict_previous_trailing_bracket_matches_contact_flow_exact_endpoints(
    tmp_path: Path,
) -> None:
    j, p = _nist_cu_case()
    out_dir = tmp_path / "strict_tail"
    s = run_journal_shadow_replay_objects(j, p, out_dir, target_window_s=6.0)
    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    for r in rows:
        assert float(r["t_end_s"]) <= 37.0 + 1e-9
        assert r["contact_flow_pairing_status"] == "exact_same_window"
    assert s["contact_flow_comparison"]["n_unpaired_windows"] == 0

    # Verify JournalSupportValidator directly reports the trailing unbracketed interval
    v = JournalSupportValidator(
        journal=j,
        passport=p,
        channel_map={"T2": "T2", "Tf": "Tf_mid", "screen": "T_screen"},
        filtered_records=j["records"],
    )
    assert v.check_window(0.0, 37.0).supported is True
    assert v.check_window(35.0, 39.0).supported is False


# ---------------------------------------------------------------------------
# Multi-Segment Cartridge Reset, OU Reset & In-Place 1D Quadrature Parity
# ---------------------------------------------------------------------------


def test_b1_two_active_segments_end_to_end_resets_cartridge_across_mid_run_gap(
    tmp_path: Path,
) -> None:
    j, p = _build_4node_isothermal_journal_and_passport(
        t_end_s=70,
        dt_s=1.0,
        rate_k_per_s=0.05,
        include_t_heater=False,
        max_gap_by_ch={"U_A": 2.0, "I_A": 2.0},
        omit_times_by_ch={"U_A": {22, 23, 24, 25, 26, 27, 28, 29}},
    )
    for r in j["records"]:
        t_s = float(r["t_s"])
        if r["channel"] == "U_A":
            r["value"] = 4.0 if t_s <= 21.0 else 0.0
        elif r["channel"] == "I_A":
            r["value"] = 1.0 if t_s <= 21.0 else 0.0

    out_dir = tmp_path / "two_active_segs"
    s = run_journal_shadow_replay_objects(j, p, out_dir, target_window_s=10.0)

    assert len(s["support_validation"]["supported_segments"]) == 2
    assert s["retrospective"]["cartridge_state_resets"] == 1
    assert s["windows_spanning_gap_or_bad"] == 0
    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {int(r["segment_id"]) for r in rows} == {0, 1}
    for r in rows:
        a, b = float(r["t_start_s"]), float(r["t_end_s"])
        assert not (a < 30.0 - 1e-9 and b > 21.0 + 1e-9)


def test_b1_multisegment_cartridge_reset_does_not_inherit_pre_gap_heated_state() -> None:
    """`propagate_cartridge_trajectory` resets T_h and w_dth0 cleanly at segment boundaries."""
    w0 = CartridgeWindowInput(
        t_start_s=0.0,
        t_end_s=10.0,
        tf_top_start_k=50.0,
        tf_top_end_k=50.0,
        power_avg_w=20.0,
        segment_id=0,
    )
    w1_cont = CartridgeWindowInput(
        t_start_s=40.0,
        t_end_s=50.0,
        tf_top_start_k=45.0,
        tf_top_end_k=45.0,
        power_avg_w=0.0,
        segment_id=0,
    )
    w1_seg = replace(w1_cont, segment_id=1)

    out_cont = propagate_cartridge_trajectory([w0, w1_cont], s_cp=1.0, ln_gh=math.log(0.85))
    out_seg = propagate_cartridge_trajectory([w0, w1_seg], s_cp=1.0, ln_gh=math.log(0.85))
    out_alone = propagate_cartridge_trajectory([w1_seg], s_cp=1.0, ln_gh=math.log(0.85))

    assert out_cont[1].t_h_start_k > 46.0
    assert out_seg[1].t_h_start_k == pytest.approx(45.0, abs=1e-12)
    assert abs(out_seg[1].dq01_dth0) > 2.0 * abs(out_cont[1].dq01_dth0)
    assert out_seg[1].q01_bar_w == pytest.approx(out_alone[0].q01_bar_w, abs=1e-12)
    assert out_seg[1].dq01_dth0 == pytest.approx(out_alone[0].dq01_dth0, abs=1e-12)


def test_b1_multisegment_solve_map_laplace_retains_1d_quadrature_and_spd_covariance() -> None:
    """In-place multi-segment `solve_map_laplace` preserves 1D (B0, f_bg) quadrature & SPD cov."""
    from formal.adaptive_oed.contracts import InputEvent
    from formal.adaptive_oed.inference import _CausalWindowBuilder

    ap = AssemblyPriorSpec(background_b0_w_mean=0.08, background_b0_w_sd=0.25)
    cfg = PlantConfig(assembly_prior=ap)
    prior = build_default_prior(assembly_prior=ap)
    noise = NoiseModelConfig(power_reconstruction="zoh", min_window_s=6.0)

    def _make_seg_windows(t0: float, tf_start: float, power_w: float, seg_id: int) -> list[Any]:
        wb = _CausalWindowBuilder(cfg, noise, prior.t_grid_k, declared_power_channels=("power_a",))
        cid = 1
        for k in range(25):
            t_s = t0 + float(k)
            tf = tf_start - 0.08 * float(k)
            for ch, val, unit in (
                ("T2", tf - 1.5, "K"),
                ("Tf_top", tf + 0.1, "K"),
                ("Tf_mid", tf, "K"),
                ("Tf_bot", tf - 0.1, "K"),
                ("T_screen", 80.0, "K"),
                ("P_a", power_w, "W"),
            ):
                wb.ingest_event(
                    InputEvent(
                        channel=ch,
                        conversion_id=cid,
                        sample_time_s=t_s,
                        available_time_s=t_s,
                        aperture_s=0.0,
                        value=val,
                        unit=unit,
                        quality="good",
                    )
                )
                cid += 1
        ws = wb.try_seal_windows(target_duration_s=10.0, flush_final=False)
        return [
            replace(
                w,
                segment_id=seg_id,
                gap_profile=None if i == 0 else w.gap_profile,
                gap_power_w=None if i == 0 else w.gap_power_w,
            )
            for i, w in enumerate(ws)
        ]

    seg0 = _make_seg_windows(0.0, 28.0, 12.0, seg_id=0)
    seg1 = _make_seg_windows(60.0, 24.0, 0.0, seg_id=1)
    assert len(seg0) >= 2 and len(seg1) >= 2

    # Multi-segment solve with reset & restart sigma_th0 vs naive unsegmented solve
    wins_multi = [*seg0, *seg1]
    wins_unseg = [replace(w, segment_id=0) for w in wins_multi]
    t2_vals = [w.t2_mid_k for w in wins_multi]

    res_multi = solve_map_laplace(wins_multi, prior, noise, t2_samples_k=t2_vals, now_s=90.0)
    res_unseg = solve_map_laplace(wins_unseg, prior, noise, t2_samples_k=t2_vals, now_s=90.0)

    # Covariance is strictly finite, symmetric, and positive definite
    assert np.all(np.isfinite(res_multi.theta_map))
    assert np.all(np.isfinite(res_multi.cov))
    assert np.allclose(res_multi.cov, res_multi.cov.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(res_multi.cov))) > 0.0
    # 1D quadrature ran and preserved theta_mode alongside marginalized theta_map
    assert res_multi.theta_mode is not None
    assert np.all(np.isfinite(res_multi.theta_mode))
    # Segment reset + restart sigma_th0 genuinely changes posterior vs naive bridging across 12 W -> 0 W gap
    assert not np.allclose(res_multi.theta_map, res_unseg.theta_map, atol=1e-6)
    b0_idx = prior.n_knots + IDX_B0
    f_idx = prior.n_knots + IDX_BG_FIX_FRAC
    assert res_multi.cov[b0_idx, b0_idx] > 0.0
    assert res_multi.cov[f_idx, f_idx] > 0.0
