"""Unit and scientific-gate tests for Basket 2 physics, stage diagnostics, and LOO-PIT/cut-feedback."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from cvtl_v2._c1_plateaus import (
    detect_stationary_plateaus,
    diagnose_stage_anticorrelation,
)
from cvtl_v2.sciml.inference import verify_gradient_ad_vs_fd
from cvtl_v2.sciml.loo_pit import psis_loo_pit, two_stage_cut_feedback_summary
from cvtl_v2.sciml.model import BayesV2Model, build_gp_prior_cholesky


def _record(name: str, t: float, value: float, quality: str = "good") -> dict:
    return {
        "channel": name,
        "t_s": float(t),
        "value": float(value),
        "quality": quality,
        "aperture_start_s": float(t),
        "aperture_end_s": float(t),
        "available_at_s": float(t) + 0.1,
    }


def _c1_journal_and_passport(end: int = 900, step: int = 5):
    specs = {
        "Tf": ("K", "linear", 5.0),
        "T2": ("K", "linear", 4.8),
        "T1": ("K", "linear", 32.0),
        "screen": ("K", "linear", 30.0),
        "Tf_hot": ("K", "linear", 5.2),
        "Tf_check": ("K", "linear", 8.0),
        "U_sense": ("V", "previous", 1.0),
        "I_sense": ("A", "previous", 0.5),
    }
    journal = {
        "schema_version": 1,
        "run_id": "bucket2-diag-test",
        "assembly_id": "c1",
        "origin": {"kind": "test_only"},
        "snapshot": {"calibration": {"aperture": "point"}},
        "channels": {
            n: {
                "unit": unit,
                "location": n,
                "reconstruction": kind,
                "max_gap_s": 4 * step,
                "aperture_model": "point",
            }
            for n, (unit, kind, _) in specs.items()
        },
        "records": [
            _record(n, t, val)
            for t in range(0, end + 1, step)
            for n, (_, _, val) in specs.items()
        ],
        "commands": [],
    }
    passport = {
        "schema_version": 1,
        "assembly_id": "c1",
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": [
            {
                "id": "fixture",
                "mass_kg": 2.0,
                "temperature_channel": "Tf",
                "source": "fixture",
                "model": {"kind": "constant_cp", "cp_J_kg_K": 20.0, "T_min_K": 1.0, "T_max_K": 20.0},
            }
        ],
        "branches": [
            {
                "id": "A",
                "voltage_channel": "U_sense",
                "current_channel": "I_sense",
                "current_sign": 1,
                "physical_boundary": "heater_sense",
            }
        ],
        "temperatures": {"Tf": "Tf", "T2": "T2", "T1": "T1", "screens": ["screen"]},
        "background": {"status": "known", "constant_W": 0.03, "source": "fixture"},
        "field_correction": {"status": "test_only", "constant_W": 0.0, "source": "fixture"},
        "uncertainty": {"kind": "scenario", "parameters": []},
        "start_s": 0.0,
        "end_s": float(end),
        "step_s": float(step),
        "window_lengths_s": [float(end)],
    }
    return journal, passport


def _replace_channel(journal: dict, name: str, times: np.ndarray, values: np.ndarray) -> None:
    journal["records"] = [r for r in journal["records"] if r["channel"] != name] + [
        _record(name, t, float(v)) for t, v in zip(times, values, strict=True)
    ]


def _make_sciml_model(
    *,
    topology: str = "c1_t_branch",
    cold_lead_loss_fraction: float = 0.0,
    r_cold_lead_ohm: float = 0.0,
    r_heater_ohm: float | None = None,
    g_mli_w_per_k: float = 0.0,
    t_screen_k: float = 35.0,
) -> BayesV2Model:
    times = np.arange(0.0, 121.0, 10.0)
    t2 = 4.6 + 2.0 * np.exp(-times / 40.0)
    power = np.where(times < 60.0, 0.0, 4.0)
    forcing = np.column_stack(
        (t2, np.full_like(times, t_screen_k), np.full_like(times, 30.0), power)
    )
    assembly = np.array([0.12, 0.70, 0.15, 5.0, 0.010, 0.025], dtype=float)
    initial_k = np.array([7.0, 6.8, 6.6, 6.6], dtype=float)
    windows = np.array([[10.0, 50.0], [70.0, 110.0]], dtype=float)
    knots = (4.0, 15.0, 60.0, 300.0)
    theta0 = np.array(
        [
            0.0, 0.0, 0.0, 0.0,
            0.4, 0.9, 1.4, 1.8,
            math.log(3.5), math.log(0.8), math.log(1.5e-3), math.log(2.0e-3),
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            math.log(50.0), 0.0,
        ],
        dtype=float,
    )
    chol = build_gp_prior_cholesky(
        knots,
        alpha_sd=0.04,
        beta_sd=0.50,
        kernel="matern32",
        other_sds=[0.3, 0.3, 0.5, 0.5, 0.03, 0.4, 0.4, 0.05, 0.005, 0.02, 0.02, 0.02, 0.9, 0.5],
    )
    return BayesV2Model(
        times,
        forcing,
        assembly,
        initial_k,
        (1, 2, 3),
        windows,
        theta0,
        chol,
        white_sd=0.015,
        corr_sd=0.020,
        tau_s=20.0,
        rtol=1e-8,
        knots_k=knots,
        fit_eta=True,
        fit_rrr=True,
        topology=topology,
        ss304_mass_by_node=(0.0, 0.045, 0.0) if topology == "c1_t_branch" else (0.0, 0.0, 0.0),
        channel_corr=0.4,
        cold_lead_loss_fraction=cold_lead_loss_fraction,
        r_cold_lead_ohm=r_cold_lead_ohm,
        r_heater_ohm=r_heater_ohm,
        g_mli_w_per_k=g_mli_w_per_k,
    )


def test_diagnose_stage_anticorrelation_noncausal_tags_and_regime_tags():
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    # Sustained anticorrelation step at interval 2->3 (t=4->6): dT2 = +0.12 K (> +0.05 K), dT1 = -0.15 K (< -0.05 K)
    t1 = np.array([32.00, 31.98, 31.97, 31.82, 31.70, 31.71])
    t2 = np.array([4.75, 4.76, 4.77, 4.89, 4.97, 4.96])
    diag = diagnose_stage_anticorrelation(t1, t2, t)
    assert diag["n_samples"] == 6
    assert diag["status"] == "ok"
    assert diag["outcome"] == "stage_anticorrelation_observed"
    assert diag["diagnostic_role"] == "non_admission_diagnostic_tag_only"
    assert diag["gating"] is False
    assert "BIMA Memo 28" in diag["plambeck_scope"]
    assert diag["corr_t1_t2"] < -0.9
    assert diag["corr_dt1_dt2"] < -0.9
    assert diag["anticorrelation_detected"] is True
    assert diag["anticorrelation_event_count"] == 2
    assert diag["anticorrelation_tag"] == "stage_anticorrelation_event"
    assert diag["anticorrelation_events"][0]["t_from_s"] == pytest.approx(4.0)
    assert diag["anticorrelation_events"][0]["t_to_s"] == pytest.approx(6.0)
    assert diag["anticorrelation_events"][0]["dT1_K"] == pytest.approx(-0.15)
    assert diag["anticorrelation_events"][0]["dT2_K"] == pytest.approx(0.12)
    assert "plambeck_seal_leak_detected" not in diag
    assert "seal_leak_event_count" not in diag
    assert "seal_leak_events" not in diag
    assert diag["regime_tags_exploratory"] is True
    assert diag["regime_tags_gating"] is False
    assert diag["regime_tags_scope"] == "non_admission_diagnostic_tag_only"
    assert "excess_cooling_lt_5K" in diag["regime_tags"]
    assert "hocu2_inversion_6_to_8p5K" not in diag["regime_tags"]

    # HoCu2 inversion transition zone [6.0, 8.5] K without anticorrelation event
    t1_ho = np.array([34.0, 34.02, 34.05, 34.08])
    t2_ho = np.array([6.8, 6.82, 6.84, 6.86])
    diag_ho = diagnose_stage_anticorrelation(t1_ho, t2_ho)
    assert diag_ho["status"] == "ok"
    assert diag_ho["outcome"] == "no_event_observed"
    assert diag_ho["corr_t1_t2"] > 0.99
    assert diag_ho["anticorrelation_detected"] is False
    assert diag_ho["anticorrelation_event_count"] == 0
    assert diag_ho["anticorrelation_events"] == []
    assert diag_ho["anticorrelation_tag"] == "no_event_observed"
    assert diag_ho["regime_tags"] == ["hocu2_inversion_6_to_8p5K"]

    # Constant trace + NaNs + unsorted times -> insufficient samples => not_estimated (None, not False!)
    diag_flat = diagnose_stage_anticorrelation(
        np.array([30.0, np.nan, 30.0, 30.0]),
        np.array([12.0, 12.0, 12.0, 12.0]),
        np.array([10.0, 5.0, 0.0, 2.0]),
    )
    assert diag_flat["n_samples"] == 3
    assert diag_flat["status"] == "not_estimated"
    assert diag_flat["outcome"] == "not_estimated"
    assert diag_flat["anticorrelation_detected"] is None
    assert diag_flat["anticorrelation_event_count"] is None
    assert diag_flat["anticorrelation_events"] is None
    assert diag_flat["corr_t1_t2"] is None
    assert diag_flat["corr_dt1_dt2"] is None
    assert diag_flat["regime_tags"] == []
    json.dumps(diag_flat, allow_nan=False)


def test_c1_plateaus_records_regime_and_stage_metadata_without_unexpected_rejections():
    j, p = _c1_journal_and_passport(end=900, step=5)
    t = np.arange(0.0, 901.0, 5.0)
    # Plateau 1 [0, 400]: T2 ~ 4.8 K (excess-cooling zone), T1 flat
    # Plateau 2 [500, 900]: T2 ~ 7.2 K (HoCu2 inversion zone), T1 flat
    t2_vals = np.where(t <= 450.0, 4.8, 7.2)
    tf_vals = np.where(t <= 450.0, 5.0, 7.4)
    tf_hot_vals = np.where(t <= 450.0, 5.2, 7.6)
    _replace_channel(j, "T2", t, t2_vals)
    _replace_channel(j, "Tf", t, tf_vals)
    _replace_channel(j, "Tf_hot", t, tf_hot_vals)

    rows = detect_stationary_plateaus(j, p, min_duration_s=300.0, plateaus=[(0.0, 400.0), (500.0, 900.0)])
    assert [r["status"] for r in rows] == ["accepted", "accepted"]
    assert rows[0]["T2_regime_tags"] == ["excess_cooling_lt_5K"]
    assert rows[1]["T2_regime_tags"] == ["hocu2_inversion_6_to_8p5K"]
    assert rows[0]["stage_anticorrelation"]["status"] == "ok"
    assert rows[0]["stage_anticorrelation"]["outcome"] == "no_event_observed"
    assert rows[0]["stage_anticorrelation"]["anticorrelation_detected"] is False
    # Strictly JSON-serializable without NaN
    json.dumps(rows, allow_nan=False)

    # Automatic detection on 4.8 K steady plateau also remains accepted
    auto_4p8 = detect_stationary_plateaus(
        j, p, min_duration_s=300.0, range_limit_k=0.10, t2_range_limit_k=0.35
    )
    assert len(auto_4p8) == 2
    assert all(r["status"] == "accepted" for r in auto_4p8)


def test_anticorrelation_detector_ignores_1hz_gm_ripple_jitter_async_and_gaps():
    # (a) 1 Hz GM ripple with alternating, 3-sample, random, and phase-dependent jitter across initial phases
    j, p = _c1_journal_and_passport(end=900, step=5)
    n = np.arange(181)
    for phi in (0.0, math.pi / 4.0, math.pi / 2.0):
        for jitter in ((-1.0) ** n, np.where((n // 3) % 2, 1.0, -1.0)):
            t = 5.0 * n + 0.025 * jitter
            t[[0, -1]] = [0.0, 900.0]
            ripple = 0.3 * np.sin(2.0 * math.pi * t + phi)
            _replace_channel(j, "T2", t, 4.8 + ripple)
            _replace_channel(j, "T1", t, 32.0 - ripple)
            for bounds in ([(0.0, 900.0)], None):
                (row,) = detect_stationary_plateaus(
                    j, p, plateaus=bounds, min_duration_s=300.0, range_limit_k=0.10, t2_range_limit_k=0.35
                )
                assert row["status"] == "accepted"
                anti = row["stage_anticorrelation"]
                assert anti["status"] == "ok"
                assert anti["anticorrelation_detected"] is False
                assert anti["anticorrelation_event_count"] == 0
                assert anti["anticorrelation_events"] == []

    # 4 Hz (dt=0.25 s) 900 s with phase-dependent jitter +/-25 ms (R4 counterexample B across phi)
    n4 = np.arange(3601)
    u4 = n4 / 4.0
    for phi in (0.0, math.pi / 4.0, math.pi / 2.0):
        t4 = u4 + 0.025 * np.sign(np.cos(2.0 * math.pi * u4 + phi)) * np.where((n4 // 64) % 2, 1.0, -1.0)
        t4[[0, -1]] = [0.0, 900.0]
        r4 = 0.3 * np.sin(2.0 * math.pi * t4 + phi)
        diag_4hz = diagnose_stage_anticorrelation(32.0 - r4, 4.8 + r4, t4)
        assert diag_4hz["status"] == "ok"
        assert diag_4hz["anticorrelation_detected"] is False
        assert diag_4hz["anticorrelation_event_count"] == 0

    # Random +/-25 ms jitter over 900 s with 1 Hz 0.3 K ripple -> 0 false events
    rng = np.random.default_rng(101)
    t_rand = 5.0 * n + rng.uniform(-0.025, 0.025, size=n.size)
    t_rand[[0, -1]] = [0.0, 900.0]
    r_rand = 0.3 * np.sin(2.0 * math.pi * t_rand)
    diag_rand = diagnose_stage_anticorrelation(32.0 - r_rand, 4.8 + r_rand, t_rand)
    assert diag_rand["anticorrelation_detected"] is False
    assert diag_rand["anticorrelation_event_count"] == 0

    # Genuine sustained step superimposed on 1 Hz ripple IS detected
    t_alt = 5.0 * n + ((-1.0) ** n) * 0.025
    t_alt[[0, -1]] = [0.0, 900.0]
    r_alt = 0.3 * np.sin(2.0 * math.pi * t_alt)
    step_mask = t_alt >= 450.0
    t2_step = 4.8 + r_alt + np.where(step_mask, 0.22, 0.0)
    t1_step = 32.0 - r_alt - np.where(step_mask, 0.28, 0.0)
    diag_real = diagnose_stage_anticorrelation(t1_step, t2_step, t_alt)
    assert diag_real["anticorrelation_detected"] is True
    assert diag_real["anticorrelation_event_count"] >= 1

    # (b) Asynchronous T1 vs T2 cadences / staggered timestamps -> not_estimated (never false trigger!)
    t_t2 = np.arange(0.0, 900.0 + 1e-9, 2.0)
    t_t1_stagger = np.arange(0.5, 900.0 + 1e-9, 2.0)  # 0.5 s phase inversion on 1 Hz ripple!
    diag_async_stagger = diagnose_stage_anticorrelation(
        32.0 - 0.3 * np.sin(2.0 * math.pi * t_t1_stagger),
        4.8 + 0.3 * np.sin(2.0 * math.pi * t_t2),
        t1_times_s=t_t1_stagger,
        t2_times_s=t_t2,
    )
    assert diag_async_stagger["status"] == "not_estimated"
    assert diag_async_stagger["not_estimated_reason"] == "asynchronous_t1_t2_cadence"
    assert diag_async_stagger["anticorrelation_detected"] is None

    j_async, p_async = _c1_journal_and_passport(end=900, step=5)
    t_fast = np.arange(0.0, 900.0 + 1e-9, 2.0)
    t_slow = np.arange(0.0, 900.0 + 1e-9, 10.0)
    _replace_channel(j_async, "T2", t_fast, 4.8 + 0.05 * np.sin(2.0 * math.pi * t_fast))
    _replace_channel(j_async, "T1", t_slow, 32.0 - 0.05 * np.sin(2.0 * math.pi * t_slow))
    j_async["channels"]["T1"]["max_gap_s"] = 20.0
    (row_async,) = detect_stationary_plateaus(
        j_async, p_async, plateaus=[(0.0, 900.0)], min_duration_s=300.0, range_limit_k=0.2, t2_range_limit_k=0.2
    )
    assert row_async["stage_anticorrelation"]["status"] == "not_estimated"
    assert row_async["stage_anticorrelation"]["anticorrelation_detected"] is None

    # (c) Large time gap inside window (R4 counterexample: 990 s gap before 1000->1005 step)
    t_gap = np.array([0.0, 5.0, 10.0, 1000.0, 1005.0, 1010.0, 1015.0, 1020.0])
    r_gap = np.array([0.0, 0.0, 0.0, 0.09, 0.15, 0.09, 0.09, 0.09])
    diag_gap = diagnose_stage_anticorrelation(32.0 - r_gap, 4.8 + r_gap, t_gap, max_gap_s=7.5)
    assert diag_gap["anticorrelation_detected"] is not True
    assert not diag_gap["anticorrelation_events"]

    # 100 s cutout in a 900 s plateau -> no event bridges the gap
    t_cut = np.r_[np.arange(0.0, 400.0, 5.0), np.arange(500.0, 905.0, 5.0)]
    r_cut = np.where(t_cut >= 500.0, 0.15, 0.0)
    diag_cut = diagnose_stage_anticorrelation(32.0 - r_cut, 4.8 + r_cut, t_cut)
    assert diag_cut["anticorrelation_detected"] is False
    assert diag_cut["anticorrelation_event_count"] == 0

    # Duplicate timestamps do not create 0-second events
    diag_dup = diagnose_stage_anticorrelation(
        [32.0, 32.0, 31.8, 31.8],
        [4.8, 4.8, 5.0, 5.0],
        [0.0, 2.0, 2.0, 4.0],
    )
    assert diag_dup["status"] == "not_estimated"
    assert diag_dup["anticorrelation_events"] is None


@pytest.mark.parametrize("topology", ["c1_t_branch", "serial"])
def test_sciml_cold_lead_and_mli_conductance_energy_balance_and_ad(topology: str):
    m_base = _make_sciml_model(topology=topology)
    m_lead_only = _make_sciml_model(topology=topology, cold_lead_loss_fraction=0.03)
    m_mli_only = _make_sciml_model(topology=topology, g_mli_w_per_k=2.5e-4)
    m_mli_cold_screen = _make_sciml_model(topology=topology, g_mli_w_per_k=2.5e-4, t_screen_k=4.0)
    m_phys = _make_sciml_model(
        topology=topology,
        cold_lead_loss_fraction=0.03,
        g_mli_w_per_k=2.5e-4,
    )
    m_ohm = _make_sciml_model(
        topology=topology,
        r_cold_lead_ohm=0.66,  # 0.5 * 0.66 / 11.0 == 0.03
        r_heater_ohm=11.0,
        g_mli_w_per_k=2.5e-4,
    )

    z0 = jnp.zeros(m_base.dimension, dtype=jnp.float64)
    run_base = m_base.forward(z0)
    run_lead = m_lead_only.forward(z0)
    run_mli = m_mli_only.forward(z0)
    run_mli_cold = m_mli_cold_screen.forward(z0)
    run_phys = m_phys.forward(z0)
    run_ohm = m_ohm.forward(z0)
    assert bool(run_base.ok) and bool(run_phys.ok) and bool(run_ohm.ok)

    # r_cold_lead_ohm / r_heater_ohm formulation matches cold_lead_loss_fraction identically
    np.testing.assert_allclose(run_phys.temperatures_k, run_ohm.temperatures_k, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(run_phys.states_j, run_ohm.states_j, atol=1e-12, rtol=0.0)

    # Strict <= 1 uW per-interval AND cumulative enthalpy balance conservation
    for r_chk in (run_lead, run_mli, run_mli_cold, run_phys):
        st = np.asarray(r_chk.states_j)
        h_tot = st[:, :4].sum(axis=1)
        net_step = np.diff((st[:, 4] + st[:, 5] - st[:, 6]) - (h_tot - h_tot[0]))
        dt_step = np.diff(m_phys.times_s)
        max_step_err_w = float(np.max(np.abs(net_step) / dt_step))
        dur_s = float(m_phys.times_s[-1] - m_phys.times_s[0])
        bal_err_w = float(np.max(np.abs((st[:, 4] + st[:, 5] - st[:, 6]) - (h_tot - h_tot[0]))) / dur_s)
        assert max_step_err_w <= 1e-6, f"per-interval energy residual {max_step_err_w:.3e} W exceeds 1 uW"
        assert bal_err_w <= 1e-6, f"cumulative energy residual {bal_err_w:.3e} W exceeds 1 uW"

    # Separate physical directionality checks:
    # 1) Cold lead heating alone warms cu_hot and increases E_B
    assert float(run_lead.temperatures_k[-1, 1]) > float(run_base.temperatures_k[-1, 1])
    assert float(run_lead.states_j[-1, 5]) > float(run_base.states_j[-1, 5])
    # 2) MLI conductance with warm screen warms copper nodes and raises E_B; cold screen lowers E_B
    assert float(run_mli.temperatures_k[-1, 1]) > float(run_base.temperatures_k[-1, 1])
    assert float(run_mli.states_j[-1, 5]) > float(run_base.states_j[-1, 5])
    assert float(run_mli_cold.states_j[-1, 5]) < float(run_base.states_j[-1, 5])

    # AD vs ForwardMode (< 1e-7) and central FD (< 1e-5) stay exact with both terms enabled
    y_obs = np.asarray(m_phys.predict(z0), dtype=float) + 0.005
    mask = np.ones_like(y_obs, dtype=bool)
    mask[0, :] = False
    gchk = verify_gradient_ad_vs_fd(m_phys, np.zeros(m_phys.dimension), y_obs, mask, eps=1e-5)
    assert gchk["passed_rev_vs_fwd_1e7"], gchk
    assert gchk["passed_1e5"], gchk

    # Validation guards (including mandatory explicit positive r_heater_ohm when r_cold_lead_ohm > 0)
    with pytest.raises(ValueError, match="r_heater_ohm must be explicitly provided"):
        _make_sciml_model(topology=topology, r_cold_lead_ohm=0.66)
    with pytest.raises(ValueError, match="strictly positive"):
        _make_sciml_model(topology=topology, r_cold_lead_ohm=0.66, r_heater_ohm=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        _make_sciml_model(topology=topology, r_cold_lead_ohm=0.66, r_heater_ohm=-11.0)
    with pytest.raises(ValueError, match="strictly positive"):
        _make_sciml_model(topology=topology, r_heater_ohm=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        _make_sciml_model(topology=topology, cold_lead_loss_fraction=-0.01)
    with pytest.raises(ValueError, match="nonnegative"):
        _make_sciml_model(topology=topology, g_mli_w_per_k=-1e-5)
    with pytest.raises(ValueError, match="at most one"):
        _make_sciml_model(topology=topology, cold_lead_loss_fraction=0.02, r_cold_lead_ohm=0.2, r_heater_ohm=11.0)

    # Negative dissipative heater power must fail closed (never silent abs(P) or negative Joule heating)
    times = np.arange(0.0, 121.0, 10.0)
    forcing_neg = np.column_stack(
        (4.6 + 2.0 * np.exp(-times / 40.0), np.full_like(times, 35.0), np.full_like(times, 30.0), np.where(times < 60.0, 0.0, -0.25))
    )
    with pytest.raises(ValueError, match="negative dissipative heater power"):
        BayesV2Model(
            times,
            forcing_neg,
            m_ohm.assembly,
            m_ohm.initial_k,
            m_ohm.sensor_nodes,
            m_ohm.windows_s,
            m_ohm.theta0,
            m_ohm.prior_cholesky,
            white_sd=0.015,
            corr_sd=0.020,
            tau_s=20.0,
            knots_k=m_ohm.knots_k,
            fit_eta=True,
            fit_rrr=True,
            topology=topology,
            r_cold_lead_ohm=0.66,
            r_heater_ohm=11.0,
        )


def test_psis_loo_pit_calibrated_vs_miscalibrated_and_multichannel():
    rng = np.random.default_rng(202604)
    # Normal-Normal conjugate setup: mu ~ N(0, 1), y_i | mu ~ N(mu, sigma^2), exact LOO-PIT is uniform
    n_obs = 60
    n_draws = 800
    sigma = 0.5
    true_mu = 0.3
    y_obs = rng.normal(true_mu, sigma, size=n_obs)
    # Posterior mu | y_1..N
    post_var = 1.0 / (1.0 + n_obs / (sigma**2))
    post_mean = post_var * np.sum(y_obs) / (sigma**2)
    mu_draws = rng.normal(post_mean, math.sqrt(post_var), size=n_draws)
    y_rep = mu_draws[:, None] + rng.normal(0.0, sigma, size=(n_draws, n_obs))
    log_lik = -0.5 * math.log(2.0 * math.pi * sigma**2) - 0.5 * ((y_obs[None, :] - mu_draws[:, None]) / sigma) ** 2

    res_ok = psis_loo_pit(y_obs, y_rep, log_lik, seed=1)
    assert res_ok["n_valid_obs"] == n_obs
    assert res_ok["max_pareto_k"] < 0.7
    assert res_ok["ks_p_value"] > 0.05
    assert res_ok["cauchy_combination_p"] > 0.05
    assert 0.35 <= res_ok["pit_mean"] <= 0.65

    # Miscalibrated / overconfident + biased y_rep -> KS and Cauchy combination strongly reject
    y_rep_bad = (mu_draws[:, None] + 1.5) + rng.normal(0.0, 0.1 * sigma, size=(n_draws, n_obs))
    res_bad = psis_loo_pit(y_obs, y_rep_bad, log_lik, seed=1)
    assert res_bad["n_boundary_ranks"] == n_obs
    assert res_bad["ks_p_value"] < 1e-4
    assert res_bad["cauchy_combination_p"] < 1e-2

    # 2D (T, C) sensor matrix with missing entries + per-channel summary + khat_draws scalar check
    y_2d = y_obs.reshape(20, 3).copy()
    mask_2d = np.ones((20, 3), dtype=bool)
    mask_2d[0, :] = False
    y_2d[0, 1] = np.nan
    res_2d = psis_loo_pit(
        y_2d,
        y_rep.reshape(n_draws, 20, 3),
        log_lik.reshape(n_draws, 20, 3),
        khat_draws=np.asarray(0.25),
        mask=mask_2d,
        seed=2,
    )
    assert res_2d["n_valid_obs"] == 57
    assert res_2d["n_missing_obs"] == 3
    assert np.all(np.isnan(res_2d["pit_values"][0, :]))
    assert np.all(np.isfinite(res_2d["pit_values"][1:, :]))
    assert len(res_2d["by_channel"]) == 3
    assert res_2d["channel_cauchy_combination_p"] > 0.05
    assert res_2d["input_base_khat"] == pytest.approx(0.25)


def test_psis_loo_pit_finite_sample_calibration_and_guards():
    from cvtl_v2.sciml.loo_pit import ou_conditional_loo_pit

    # Default seed=None (no seed reuse!) at S=20, 40 with masks & ties -> calibrated near nominal 5%
    rng = np.random.default_rng(42)
    for s_draws in (20, 40):
        for tied, masked in ((False, False), (False, True), (True, True)):
            cct_rejects = 0
            ks_rejects = 0
            seen_seeds: set[int] = set()
            for _ in range(200):
                y_raw = rng.random(80)
                rep_raw = rng.random((s_draws, 80))
                y = np.floor(4.0 * y_raw) if tied else y_raw
                rep = np.floor(4.0 * rep_raw) if tied else rep_raw
                ll = np.full_like(rep, -math.log(4.0) if tied else 0.0)
                kw: dict = {}
                if masked:
                    m = np.arange(80) % 4 != 0
                    kw["mask"] = m
                    y[~m] = np.nan
                    rep[:, ~m] = np.nan
                    ll[:, ~m] = np.nan
                d = psis_loo_pit(y, rep, ll, **kw)
                assert d["calibration_reliable"] is True
                assert d["seed"] is not None
                seen_seeds.add(int(d["seed"]))
                cct_rejects += int(d["cauchy_combination_p"] < 0.05)
                ks_rejects += int(d["ks_p_value"] < 0.05)
            assert len(seen_seeds) >= 195
            assert cct_rejects <= 20, f"S={s_draws} tied={tied} masked={masked} CCT={cct_rejects}/200"
            assert ks_rejects <= 20, f"S={s_draws} tied={tied} masked={masked} KS={ks_rejects}/200"

    # Point-mass all-ties default call must NOT repeat identical p-values across trials
    y_tie_all = np.zeros(80)
    rep_tie_all = np.zeros((20, 80))
    ll_tie_all = np.zeros((20, 80))
    p_vals_tie = {psis_loo_pit(y_tie_all, rep_tie_all, ll_tie_all)["ks_p_value"] for _ in range(10)}
    assert len(p_vals_tie) >= 9

    # Guard against unfactored joint OU likelihoods, unverified conditional_loo, and mismatched replicates
    y_test = rng.normal(size=10)
    rep_test = rng.normal(size=(30, 10))
    ll_valid = rng.normal(size=(30, 10))
    with pytest.raises(ValueError, match="unfactored joint OU"):
        psis_loo_pit(y_test, rep_test, ll_valid, likelihood_structure="joint_ou")
    with pytest.raises(ValueError, match="requires explicit conditional_params"):
        psis_loo_pit(y_test, rep_test, ll_valid, likelihood_structure="conditional_loo")
    ll_broadcast = np.broadcast_to(rng.normal(size=(30, 1)), (30, 10)).copy()
    with pytest.raises(ValueError, match="broadcasted joint/draw-level log-likelihood"):
        psis_loo_pit(y_test, rep_test, ll_broadcast)

    # iid Bernoulli with identical observations y=[0, 0] is NOT falsely rejected as broadcasted joint log-lik
    p_draws = rng.uniform(0.2, 0.8, size=40)
    y_bern = np.zeros(2)
    rep_bern = (rng.random((40, 2)) < p_draws[:, None]).astype(float)
    ll_bern = np.column_stack((np.log(1.0 - p_draws), np.log(1.0 - p_draws)))
    d_bern = psis_loo_pit(y_bern, rep_bern, ll_bern)
    assert d_bern["n_valid_obs"] == 2

    # Correlated Gaussian oracle [0, 2] with rho=0.9: exact conditional law passes; marginal mismatch fails closed
    rho = 0.9
    y_ou2 = np.array([0.0, 2.0])
    cond_var = 1.0 - rho**2
    cond_sd = math.sqrt(cond_var)
    cond_mean_rep = np.broadcast_to(np.array([[rho * 2.0, rho * 0.0]]), (64, 2)).copy()
    cond_sd_rep = np.full((64, 2), cond_sd)
    ll_ou2 = -0.5 * math.log(2.0 * math.pi * cond_var) - 0.5 * ((y_ou2[None, :] - cond_mean_rep) / cond_sd) ** 2
    rep_ou2_exact = cond_mean_rep + cond_sd_rep * rng.normal(size=(64, 2))
    d_ou2 = psis_loo_pit(
        y_ou2,
        rep_ou2_exact,
        ll_ou2,
        likelihood_structure="conditional_loo",
        conditional_params=(cond_mean_rep, cond_sd_rep),
    )
    assert d_ou2["conditional_law_verified"] is True
    assert d_ou2["calibration_reliable"] is True
    # With S=64 draws, randomized rank smoothing (0 + 1*V)/65 is bounded by 1/65 (~0.0154)
    assert d_ou2["pit_values"][0] < 0.02

    # Marginal N(0, 1) replicates paired with conditional LOO log-likelihoods MUST fail closed!
    rep_ou2_marg = rng.normal(0.0, 1.0, size=(64, 2))
    with pytest.raises(ValueError, match="inconsistent with conditional_params"):
        psis_loo_pit(
            y_ou2,
            rep_ou2_marg,
            ll_ou2,
            likelihood_structure="conditional_loo",
            conditional_params=(cond_mean_rep, cond_sd_rep),
        )

    # Full BayesV2Model correlated OU + white exact conditional LOO-PIT helper
    m_ou = _make_sciml_model(topology="c1_t_branch")
    z_draws_ou = np.zeros((40, m_ou.dimension), dtype=float)
    pred_ou = np.asarray(m_ou.predict(jnp.zeros(m_ou.dimension)), dtype=float)
    mask_ou = np.ones_like(pred_ou, dtype=bool)
    mask_ou[0, :] = False
    from cvtl_v2.sciml.observation import _simulate_ar1_obs

    y_ou_sim = _simulate_ar1_obs(m_ou, np.zeros(m_ou.dimension), mask_ou, np.random.default_rng(77), pred=pred_ou)
    d_ou_model = ou_conditional_loo_pit(m_ou, z_draws_ou, y_ou_sim, mask_ou, seed=np.random.SeedSequence(7))
    assert d_ou_model["conditional_law_verified"] is True
    assert d_ou_model["calibration_reliable"] is True
    assert d_ou_model["ks_p_value"] is None
    assert d_ou_model["ks_status"] == "withheld_dependent_conditional_loo"
    assert d_ou_model["ks_p_value_status"] == "withheld_dependent_conditional_loo"
    assert "mutually dependent" in d_ou_model["calibration_note"]
    assert all(ch["ks_p_value"] is None and ch["ks_status"] == "withheld_dependent_conditional_loo" for ch in d_ou_model["by_channel"])
    assert d_ou_model["cauchy_combination_p"] > 0.05
    assert d_ou_model["channel_cauchy_combination_p"] > 0.05
    d_ou_replay = ou_conditional_loo_pit(m_ou, z_draws_ou, y_ou_sim, mask_ou, seed=d_ou_model["seed"])
    np.testing.assert_array_equal(d_ou_model["pit_values"], d_ou_replay["pit_values"])

    # SeedSequence replay reproducibility: seed=result["seed"] reproduces exact PITs
    d_ss = psis_loo_pit(y_tie_all, rep_tie_all, ll_tie_all, seed=np.random.SeedSequence(12345))
    d_ss_replay = psis_loo_pit(y_tie_all, rep_tie_all, ll_tie_all, seed=d_ss["seed"])
    np.testing.assert_array_equal(d_ss["pit_values"], d_ss_replay["pit_values"])
    assert d_ss["ks_p_value"] == d_ss_replay["ks_p_value"]

    # Guard against NaN in float mask
    bad_mask = np.ones(10, dtype=float)
    bad_mask[0] = np.nan
    with pytest.raises(ValueError, match="without NaN"):
        psis_loo_pit(y_test, rep_test, ll_valid, mask=bad_mask)

    # Pareto-k reliability gating: S=4 gives NaN khat -> gates p-values to None and requires exact LOO
    d_small = psis_loo_pit(y_test[:3], rep_test[:4, :3], ll_valid[:4, :3], seed=0)
    assert math.isnan(d_small["max_pareto_k"])
    assert d_small["n_nonfinite_khat"] == 3
    assert d_small["calibration_reliable"] is False
    assert d_small["requires_exact_loo_refit"] is True
    assert d_small["ks_p_value"] is None
    assert d_small["cauchy_combination_p"] is None

    # External khat_draws=zeros cannot mask bad computed Pareto-k (tail jump > 500 -> khat=inf)
    ll_bad_tail = np.zeros((20, 1), dtype=float)
    ll_bad_tail[0, 0] = -800.0
    d_tail = psis_loo_pit(
        y_test[:1],
        rep_test[:20, :1],
        ll_bad_tail,
        khat_draws=np.zeros(1, dtype=float),
        seed=0,
    )
    assert math.isinf(d_tail["max_pareto_k"])
    assert d_tail["external_max_pareto_k"] == pytest.approx(0.0)
    assert d_tail["calibration_reliable"] is False
    assert d_tail["requires_exact_loo_refit"] is True
    assert d_tail["ks_p_value"] is None
    assert d_tail["cauchy_combination_p"] is None


def test_two_stage_cut_feedback_summary_variance_decomposition():
    rng = np.random.default_rng(77)
    # Analytical two-stage Gaussian model:
    # Stage-1 nuisance phi ~ N(1.0, 0.3^2), Stage-2 conditional psi | phi ~ N(2 * phi, 0.2^2)
    # -> plug-in variance = 0.04, true cut-feedback variance = (2*0.3)^2 + 0.2^2 = 0.36 + 0.04 = 0.40
    # -> variance_inflation_ratio ~ 10.0
    stage1 = rng.normal(1.0, 0.3, size=400)

    def eval_stage2(phi: float) -> np.ndarray:
        local_rng = np.random.default_rng(round((float(phi) + 100.0) * 1000.0) & 0xFFFFFFFF)
        return 2.0 * float(phi) + local_rng.normal(0.0, 0.2, size=250)

    summary = two_stage_cut_feedback_summary(stage1, eval_stage2, seed=0, max_j=30)
    assert summary["n_stage1_total"] == 400
    assert summary["n_stage1_resamples"] == 30
    assert summary["total_cut_draws"] == 30 * 250
    assert summary["cut_mean"] == pytest.approx(2.0, abs=0.35)
    assert summary["plugin_var"] == pytest.approx(0.04, abs=0.01)
    assert summary["within_stage2_var"] == pytest.approx(0.04, abs=0.01)
    assert summary["between_stage1_var"] > 0.20
    assert summary["cut_var"] > 5.0 * summary["plugin_var"]
    assert summary["variance_inflation_ratio"] > 5.0
    # Law of total variance holds cleanly: cut_var ~ within_stage2_var + between_stage1_var
    assert summary["cut_var"] == pytest.approx(
        summary["within_stage2_var"] + summary["between_stage1_var"], rel=0.05
    )

    # Multi-target 2D stage2 output
    def eval_stage2_vec(phi: float) -> np.ndarray:
        local_rng = np.random.default_rng(123)
        noise = local_rng.normal(0.0, 0.1, size=(120, 2))
        return np.column_stack((float(phi) + noise[:, 0], 3.0 * float(phi) + noise[:, 1]))

    vec_summary = two_stage_cut_feedback_summary(stage1, eval_stage2_vec, seed=9, max_j=20)
    assert vec_summary["n_stage1_resamples"] == 20
    assert vec_summary["n_targets"] == 2
    assert len(vec_summary["cut_var"]) == 2
    assert vec_summary["variance_inflation_ratio"][1] > vec_summary["variance_inflation_ratio"][0]

    with pytest.raises(ValueError, match="\\[1, 30\\]"):
        two_stage_cut_feedback_summary(stage1, eval_stage2, max_j=31)
    with pytest.raises(ValueError, match="\\[1, 30\\]"):
        two_stage_cut_feedback_summary(stage1, eval_stage2, max_j=0)


def test_two_stage_cut_feedback_exact_mixture_counterexamples():
    # Counterexample 4 from R3 audit: stage1=[0, 2] with constant conditional draws and K=(2,2) or (2,8)
    # Previously returned between_var_fraction = 1.5 and 2.8125; exact 1/J mixture must return 1.0!
    stage1_two = np.array([0.0, 2.0])
    for k2 in (2, 8):
        d = two_stage_cut_feedback_summary(
            stage1_two, lambda x, k2=k2: np.repeat(x, k2 if x == 2.0 else 2)
        )
        assert d["cut_mean"] == pytest.approx(1.0)
        assert d["cut_var"] == pytest.approx(1.0)
        assert d["within_stage2_var"] == pytest.approx(0.0)
        assert d["between_stage1_var"] == pytest.approx(1.0)
        assert d["between_var_fraction"] == pytest.approx(1.0)
        assert 0.0 <= d["between_var_fraction"] <= 1.0
        # Zero plugin variance -> None (not 1e30)
        assert d["variance_inflation_ratio"] is None
        assert d["sd_inflation_ratio"] is None

    # Exact invariance to duplicating samples inside a single Stage-1 group
    def eval_unbalanced(x: float, mult_hi: int) -> np.ndarray:
        base = np.array([float(x) - 0.5, float(x) + 0.5])
        return np.tile(base, mult_hi if float(x) == 2.0 else 1)

    d_bal = two_stage_cut_feedback_summary(stage1_two, lambda x: eval_unbalanced(x, 1))
    d_dup = two_stage_cut_feedback_summary(stage1_two, lambda x: eval_unbalanced(x, 4))
    for key in (
        "cut_mean",
        "cut_var",
        "within_stage2_var",
        "between_stage1_var",
        "between_var_fraction",
        "cut_q05",
        "cut_q50",
        "cut_q95",
    ):
        assert d_dup[key] == pytest.approx(d_bal[key])

    # J=1 single-point empirical mixture and vector target with one constant column
    d_j1 = two_stage_cut_feedback_summary(
        np.array([1.5]), lambda x: np.column_stack((np.array([x, x, x]), np.array([x - 1.0, x, x + 1.0])))
    )
    assert d_j1["n_stage1_resamples"] == 1
    assert d_j1["stage1_uncertainty_identifiable"] is False
    assert d_j1["between_stage1_var"] == [0.0, 0.0]
    assert d_j1["between_var_fraction"] == [None, 0.0]
    assert d_j1["variance_inflation_ratio"] == [None, pytest.approx(1.0)]


def _write_sciml_wiring_fixture(tmp_path: Path, *, params: dict | None = None, i_val: float = 0.5):
    import hashlib

    import yaml

    from cvtl_v2.contracts import load_passport

    root = Path(__file__).resolve().parents[2]
    passport = load_passport(root / "docs/bench/c1-fixture-passport.template.json")
    masses = {
        "cu_hot_zone": 0.118,
        "cu_mid_zone": 0.705,
        "cu_tail_zone": 0.152,
        "ss_fasteners": 0.045,
        "heaters_body": 0.025,
    }
    for part in passport["parts"]:
        part["mass_kg"] = masses[part["id"]]
    passport["assembly_id"] = "C1_WIRING_TEST"
    passport["status"] = "owner_accepted"
    passport["branches"] = [
        {
            "id": "A",
            "voltage_channel": "U_A",
            "current_channel": "I_A",
            "current_sign": 1,
            "physical_boundary": "heater_sense",
        }
    ]
    passport["temperatures"]["screens"] = ["T_screen_1"]
    passport["start_s"], passport["end_s"] = 0.0, 120.0

    ts = np.arange(0.0, 121.0, 20.0)
    ch_names = ["T1", "T2", "Tf_hot", "Tf_mid", "Tf_tail", "T_screen_1"]
    channels = {
        ch: {"unit": "K", "location": ch, "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 40.0}
        for ch in ch_names
    }
    channels["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 40.0}
    channels["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 40.0}
    base_vals = [
        ("T1", 45.0),
        ("T2", 4.5),
        ("Tf_hot", 5.5),
        ("Tf_mid", 5.2),
        ("Tf_tail", 5.1),
        ("T_screen_1", 32.0),
        ("U_A", 2.0),
        ("I_A", i_val),
    ]
    records = [
        {
            "channel": ch,
            "t_s": float(t),
            "value": float(val),
            "quality": "good",
            "aperture_start_s": float(t),
            "aperture_end_s": float(t),
            "available_at_s": float(t),
        }
        for t in ts
        for ch, val in base_vals
    ]
    journal = {
        "schema_version": 1,
        "run_id": "run-wiring-test",
        "assembly_id": "C1_WIRING_TEST",
        "origin": {"kind": "external"},
        "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
        "channels": channels,
        "records": records,
        "commands": [],
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    j_path = tmp_path / "journal.json"
    p_path = tmp_path / "passport.json"
    j_bytes = json.dumps(journal).encode("utf-8")
    p_bytes = json.dumps(passport).encode("utf-8")
    j_path.write_bytes(j_bytes)
    p_path.write_bytes(p_bytes)
    cfg = {
        "schema_version": 1,
        "target_quantity": "q_c",
        "model": {
            "node_count": 4,
            "boundary_mode": "stage2_boundary",
            "parameters": {"white_sd_k": 0.015, "corr_sd_k": 0.020, "tau_s": 25.0, **(params or {})},
            "spline_nodes": [4.0, 15.0, 60.0, 300.0],
        },
        "noise_model": "ar1",
        "windows": {"lengths_s": [60.0], "step_s": 60.0},
        "seed": 11,
        "holdout_policy": {"exclude_holdout_sections": True, "exclude_c2": True},
        "journal_ref": {"path": "journal.json", "sha256": hashlib.sha256(j_bytes).hexdigest()},
        "passport_ref": {"path": "passport.json", "sha256": hashlib.sha256(p_bytes).hexdigest()},
    }
    c_path = tmp_path / "inference-config.yaml"
    c_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return journal, passport, j_path, p_path, c_path


def test_sciml_cli_wiring_and_mli_config_integration_and_negative_power_rejection(tmp_path: Path, monkeypatch):
    from cvtl_v2.contracts import ContractError
    from cvtl_v2.sciml import cli as sciml_cli
    from cvtl_v2.sciml.adapter import from_journal_and_passport

    # 1. Absent wiring args -> (r_heater_ohm=None, r_cold_lead_ohm=0.0, effective_cold_lead_fraction=0.0)
    _, _, j_abs, p_abs, c_abs = _write_sciml_wiring_fixture(tmp_path / "absent")
    built_models: list[BayesV2Model] = []
    orig_adapter = sciml_cli.from_journal_and_passport

    def _spy_adapter(*args, **kwargs):
        m, y_obs, mask, meta = orig_adapter(*args, **kwargs)
        built_models.append(m)
        return m, y_obs, mask, meta

    monkeypatch.setattr(sciml_cli, "from_journal_and_passport", _spy_adapter)

    rep_abs = sciml_cli.run_sciml_offline(
        j_abs,
        p_abs,
        c_abs,
        output_dir=tmp_path / "out_absent",
        grid_step_s=30.0,
        starts=1,
        lbfgs_maxiter=5,
        newton_steps=0,
        compute_exact_hessian=False,
        is_draws=16,
    )
    m_abs = built_models[-1]
    assert (m_abs.r_heater_ohm, m_abs.r_cold_lead_ohm, m_abs.effective_cold_lead_fraction) == (None, 0.0, 0.0)
    assert rep_abs["effective_run_options"]["r_heater_ohm"] is None
    assert rep_abs["effective_run_options"]["r_cold_lead_ohm"] == 0.0
    assert rep_abs["effective_run_options"]["effective_cold_lead_fraction"] == 0.0
    assert rep_abs["adapter_meta"]["r_heater_ohm"] is None
    assert rep_abs["adapter_meta"]["r_cold_lead_ohm"] == 0.0
    assert rep_abs["adapter_meta"]["effective_cold_lead_fraction"] == 0.0

    # 2. Valid pair (r_heater_ohm=11.0, r_cold_lead_ohm=0.66) + g_mli_w_per_k via YAML -> exact 0.03 in model AND receipt
    _, _, j_ok, p_ok, c_ok = _write_sciml_wiring_fixture(
        tmp_path / "valid_pair",
        params={"r_heater_ohm": 11.0, "r_cold_lead_ohm": 0.66, "g_mli_w_per_k": 2.5e-4},
    )
    rep_ok = sciml_cli.run_sciml_offline(
        j_ok,
        p_ok,
        c_ok,
        output_dir=tmp_path / "out_valid_pair",
        grid_step_s=30.0,
        starts=1,
        lbfgs_maxiter=5,
        newton_steps=0,
        compute_exact_hessian=False,
        is_draws=16,
    )
    m_ok = built_models[-1]
    assert m_ok.r_heater_ohm == pytest.approx(11.0)
    assert m_ok.r_cold_lead_ohm == pytest.approx(0.66)
    assert m_ok.effective_cold_lead_fraction == pytest.approx(0.03)
    assert m_ok.g_mli_w_per_k == pytest.approx(2.5e-4)
    for sec in (rep_ok["effective_run_options"], rep_ok["adapter_meta"]):
        assert sec["r_heater_ohm"] == pytest.approx(11.0)
        assert sec["r_cold_lead_ohm"] == pytest.approx(0.66)
        assert sec["effective_cold_lead_fraction"] == pytest.approx(0.03)
        assert sec["g_mli_w_per_k"] == pytest.approx(2.5e-4)
    saved_report = json.loads((tmp_path / "out_valid_pair" / "sciml_report.json").read_text(encoding="utf-8"))
    assert saved_report["adapter_meta"]["effective_cold_lead_fraction"] == pytest.approx(0.03)

    # 3. CLI main() flags propagate r_cold_lead_ohm, r_heater_ohm, and g_mli_w_per_k
    sciml_cli.main(
        [
            str(j_abs),
            str(p_abs),
            "--config",
            str(c_abs),
            "--output",
            str(tmp_path / "out_cli_flags"),
            "--grid-step-s",
            "30.0",
            "--starts",
            "1",
            "--lbfgs-maxiter",
            "5",
            "--newton-steps",
            "0",
            "--no-exact-hessian",
            "--is-draws",
            "16",
            "--r-cold-lead-ohm",
            "0.66",
            "--r-heater-ohm",
            "11.0",
            "--g-mli-w-per-k",
            "0.00025",
        ]
    )
    cli_report = json.loads((tmp_path / "out_cli_flags" / "sciml_report.json").read_text(encoding="utf-8"))
    assert cli_report["adapter_meta"]["effective_cold_lead_fraction"] == pytest.approx(0.03)
    assert cli_report["adapter_meta"]["g_mli_w_per_k"] == pytest.approx(2.5e-4)

    # 4. Incomplete pair (r_cold_lead_ohm > 0 with r_heater_ohm=None or <= 0) -> fail-closed ValueError
    for bad_params in (
        {"r_cold_lead_ohm": 0.66},
        {"r_cold_lead_ohm": 0.66, "r_heater_ohm": 0.0},
        {"r_cold_lead_ohm": 0.66, "r_heater_ohm": -11.0},
    ):
        _, _, jb, pb, cb = _write_sciml_wiring_fixture(tmp_path / f"bad_{len(bad_params)}_{bad_params.get('r_heater_ohm')}", params=bad_params)
        with pytest.raises(ValueError, match="r_heater_ohm"):
            sciml_cli.run_sciml_offline(jb, pb, cb, output_dir=tmp_path / f"out_bad_{id(bad_params)}")

    # 5. Unsupported MLI/wiring parameter key in model.parameters -> fail-closed ContractError
    _, _, ju, pu, cu = _write_sciml_wiring_fixture(tmp_path / "unsupported_mli", params={"mli_n_layers": 12})
    with pytest.raises(ContractError, match="unsupported model.parameters"):
        sciml_cli.run_sciml_offline(ju, pu, cu, output_dir=tmp_path / "out_unsupported")

    # 6. Negative P in journal -> explicit fail-closed ContractError (never silent abs(P))
    j_neg, p_neg, jn_path, pn_path, cn_path = _write_sciml_wiring_fixture(
        tmp_path / "neg_p", params={"r_heater_ohm": 11.0, "r_cold_lead_ohm": 0.66}, i_val=-0.25
    )
    with pytest.raises(ContractError, match="negative dissipative heater power"):
        from_journal_and_passport(j_neg, p_neg, r_cold_lead_ohm=0.66, r_heater_ohm=11.0)
    with pytest.raises(ContractError, match="negative dissipative heater power"):
        sciml_cli.run_sciml_offline(jn_path, pn_path, cn_path, output_dir=tmp_path / "out_neg_p")


def test_c1_pipeline_stable_csv_and_json_contract_with_zero_one_and_multiple_plateaus(tmp_path: Path):
    import csv

    from cvtl_v2.c1 import (
        PLATEAUS_CSV_COLUMNS,
        PLATEAUS_CSV_SCHEMA_VERSION,
        run_c1_pipeline,
    )

    j, p = _c1_journal_and_passport(end=900, step=5)
    j["snapshot"] = {
        "assembly": "c1",
        "scheme": "test",
        "calibration": {"aperture": "point"},
        "software": "v2",
        "clock": "s",
    }
    p["window_lengths_s"] = [60.0]
    p["step_s"] = 60.0
    t = np.arange(0.0, 901.0, 5.0)
    _replace_channel(j, "T2", t, np.where(t <= 450.0, 4.8, 7.2))
    _replace_channel(j, "Tf", t, np.where(t <= 450.0, 5.0, 7.4))
    _replace_channel(j, "Tf_hot", t, np.where(t <= 450.0, 5.2, 7.6))

    j_path = tmp_path / "journal.json"
    p_path = tmp_path / "passport.json"
    j_path.write_text(json.dumps(j), encoding="utf-8")
    p_path.write_text(json.dumps(p), encoding="utf-8")

    # 0 plateaus vs 1 plateau vs 2 plateaus (with inst u) MUST emit identical CSV column headers
    s0 = run_c1_pipeline(j_path, p_path, tmp_path / "out_0", plateaus=[])
    s1 = run_c1_pipeline(j_path, p_path, tmp_path / "out_1", plateaus=[(0.0, 400.0)])
    s2 = run_c1_pipeline(
        j_path,
        p_path,
        tmp_path / "out_2",
        plateaus=[(0.0, 400.0), (500.0, 900.0)],
        instrument_t2_u_k=0.05,
    )

    for s in (s0, s1, s2):
        assert s["schema_version"] == 2
        assert s["plateaus_csv_schema_version"] == PLATEAUS_CSV_SCHEMA_VERSION == 2
        assert s["plateaus_csv_columns"] == list(PLATEAUS_CSV_COLUMNS)

    headers = []
    for name in ("out_0", "out_1", "out_2"):
        with (tmp_path / name / "plateaus.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            headers.append(next(reader))
    assert headers[0] == headers[1] == headers[2] == list(PLATEAUS_CSV_COLUMNS)

    # Asynchronous T1/T2 cadence distinguishes "not_estimated" (None/"") from "no_event_observed" (False)
    j_async, p_async = _c1_journal_and_passport(end=900, step=5)
    j_async["snapshot"] = dict(j["snapshot"])
    p_async["window_lengths_s"] = [60.0]
    p_async["step_s"] = 60.0
    t_fast = np.arange(0.0, 900.0 + 1e-9, 5.0)
    t_slow = np.arange(0.0, 900.0 + 1e-9, 10.0)
    _replace_channel(j_async, "T2", t_fast, np.full_like(t_fast, 10.0))
    _replace_channel(j_async, "T1", t_slow, np.full_like(t_slow, 32.0))
    j_async["channels"]["T1"]["max_gap_s"] = 20.0
    ja_path = tmp_path / "journal_async.json"
    pa_path = tmp_path / "passport_async.json"
    ja_path.write_text(json.dumps(j_async), encoding="utf-8")
    pa_path.write_text(json.dumps(p_async), encoding="utf-8")

    s_async = run_c1_pipeline(ja_path, pa_path, tmp_path / "out_async", plateaus=[(0.0, 400.0)])
    diag_async = s_async["plateau_diagnostics"][0]
    assert diag_async["T2_regime_tags"] == []
    assert diag_async["T2_regime_tags_gating"] is False
    assert diag_async["T2_regime_tags_scope"] == "non_admission_diagnostic_tag_only"
    assert diag_async["stage_anticorrelation"]["status"] == "not_estimated"
    assert diag_async["stage_anticorrelation"]["anticorrelation_detected"] is None
    assert diag_async["stage_anticorrelation"]["gating"] is False

    with (tmp_path / "out_async" / "plateaus.csv").open(encoding="utf-8", newline="") as handle:
        row_async = next(csv.DictReader(handle))
    assert row_async["T2_regime_tags"] == "[]"
    assert row_async["stage_anticorrelation_status"] == "not_estimated"
    assert row_async["stage_anticorrelation_detected"] == ""
    assert row_async["stage_anticorrelation_scope"] == "non_admission_diagnostic_tag_only"

    with (tmp_path / "out_1" / "plateaus.csv").open(encoding="utf-8", newline="") as handle:
        row_1 = next(csv.DictReader(handle))
    assert row_1["T2_regime_tags"] == '["excess_cooling_lt_5K"]'
    assert row_1["stage_anticorrelation_status"] == "ok"
    assert row_1["stage_anticorrelation_outcome"] == "no_event_observed"
    assert row_1["stage_anticorrelation_detected"] == "False"
    assert row_1["stage_anticorrelation_gating"] == "False"
