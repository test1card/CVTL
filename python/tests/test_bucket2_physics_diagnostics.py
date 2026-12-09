"""Unit and scientific-gate tests for Basket 2 physics, stage diagnostics, and LOO-PIT/cut-feedback."""

from __future__ import annotations

import json
import math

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


def test_diagnose_stage_anticorrelation_seal_leak_and_regime_tags():
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    # Seal-leak event at interval 2->3 (t=4->6): dT2 = +0.12 K (> +0.05 K) while dT1 = -0.15 K (< -0.05 K)
    t1 = np.array([32.00, 31.98, 31.97, 31.82, 31.70, 31.71])
    t2 = np.array([4.75, 4.76, 4.77, 4.89, 4.97, 4.96])
    diag = diagnose_stage_anticorrelation(t1, t2, t)
    assert diag["n_samples"] == 6
    assert diag["corr_t1_t2"] < -0.9
    assert diag["corr_dt1_dt2"] < -0.9
    assert diag["plambeck_seal_leak_detected"] is True
    assert diag["seal_leak_event_count"] == 2
    assert diag["seal_leak_events"][0]["t_from_s"] == pytest.approx(4.0)
    assert diag["seal_leak_events"][0]["t_to_s"] == pytest.approx(6.0)
    assert diag["seal_leak_events"][0]["dT1_K"] == pytest.approx(-0.15)
    assert diag["seal_leak_events"][0]["dT2_K"] == pytest.approx(0.12)
    assert diag["regime_tags_exploratory"] is True
    assert diag["regime_tags_gating"] is False
    assert "excess_cooling_lt_5K" in diag["regime_tags"]
    assert "hocu2_inversion_6_to_8p5K" not in diag["regime_tags"]

    # HoCu2 inversion transition zone [6.0, 8.5] K without seal leak
    t1_ho = np.array([34.0, 34.02, 34.05, 34.08])
    t2_ho = np.array([6.8, 6.82, 6.84, 6.86])
    diag_ho = diagnose_stage_anticorrelation(t1_ho, t2_ho)
    assert diag_ho["corr_t1_t2"] > 0.99
    assert diag_ho["plambeck_seal_leak_detected"] is False
    assert diag_ho["seal_leak_event_count"] == 0
    assert diag_ho["regime_tags"] == ["hocu2_inversion_6_to_8p5K"]

    # Constant trace + NaNs + unsorted times must emit None (never NaN) for undefined correlations
    diag_flat = diagnose_stage_anticorrelation(
        np.array([30.0, np.nan, 30.0, 30.0]),
        np.array([12.0, 12.0, 12.0, 12.0]),
        np.array([10.0, 5.0, 0.0, 2.0]),
    )
    assert diag_flat["n_samples"] == 3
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
    assert rows[0]["stage_anticorrelation"]["plambeck_seal_leak_detected"] is False
    # Strictly JSON-serializable without NaN
    json.dumps(rows, allow_nan=False)

    # Automatic detection on 4.8 K steady plateau also remains accepted
    auto_4p8 = detect_stationary_plateaus(
        j, p, min_duration_s=300.0, range_limit_k=0.10, t2_range_limit_k=0.35
    )
    assert len(auto_4p8) == 2
    assert all(r["status"] == "accepted" for r in auto_4p8)


def test_plambeck_detector_ignores_1hz_gm_ripple_and_jitter_on_clean_plateau():
    # Counterexample 1 from R3 audit: 900 s plateau at 5 s cadence + +/-25 ms alternating jitter
    # with 1 Hz 0.3 K sinusoidal GM ripple produces 0 false events (previously 89!).
    j, p = _c1_journal_and_passport(end=900, step=5)
    n = np.arange(181)
    t = 5.0 * n + ((-1.0) ** n) * 0.025
    t[[0, -1]] = [0.0, 900.0]
    ripple = 0.3 * np.sin(2.0 * math.pi * t)
    _replace_channel(j, "T2", t, 4.8 + ripple)
    _replace_channel(j, "T1", t, 32.0 - ripple)

    for bounds in ([(0.0, 900.0)], None):
        (row,) = detect_stationary_plateaus(
            j, p, plateaus=bounds, min_duration_s=300.0, range_limit_k=0.10, t2_range_limit_k=0.35
        )
        assert row["status"] == "accepted"
        anti = row["stage_anticorrelation"]
        assert anti["plambeck_seal_leak_detected"] is False
        assert anti["seal_leak_event_count"] == 0
        assert anti["seal_leak_events"] == []

    # 10 s 4 Hz (dt=0.25 s) 1 Hz 0.3 K GM ripple -> 0 false events (previously 19/39)
    t_fast = np.arange(0.0, 10.0 + 1e-9, 0.25)
    r_fast = 0.3 * np.sin(2.0 * math.pi * t_fast)
    diag_fast = diagnose_stage_anticorrelation(32.0 - r_fast, 4.8 + r_fast, t_fast)
    assert diag_fast["plambeck_seal_leak_detected"] is False
    assert diag_fast["seal_leak_event_count"] == 0

    # Random +/-25 ms jitter over 900 s with 1 Hz 0.3 K ripple -> 0 false events
    rng = np.random.default_rng(101)
    t_rand = 5.0 * n + rng.uniform(-0.025, 0.025, size=n.size)
    t_rand[[0, -1]] = [0.0, 900.0]
    r_rand = 0.3 * np.sin(2.0 * math.pi * t_rand)
    diag_rand = diagnose_stage_anticorrelation(32.0 - r_rand, 4.8 + r_rand, t_rand)
    assert diag_rand["plambeck_seal_leak_detected"] is False
    assert diag_rand["seal_leak_event_count"] == 0

    # Genuine sustained Plambeck-style step superimposed on 1 Hz ripple IS detected
    step_mask = t >= 450.0
    t2_step = 4.8 + ripple + np.where(step_mask, 0.22, 0.0)
    t1_step = 32.0 - ripple - np.where(step_mask, 0.28, 0.0)
    diag_real = diagnose_stage_anticorrelation(t1_step, t2_step, t)
    assert diag_real["plambeck_seal_leak_detected"] is True
    assert diag_real["seal_leak_event_count"] >= 1

    # Duplicate timestamps do not create 0-second events
    diag_dup = diagnose_stage_anticorrelation(
        [32.0, 32.0, 31.8, 31.8],
        [4.8, 4.8, 5.0, 5.0],
        [0.0, 2.0, 2.0, 4.0],
    )
    assert all(ev["t_to_s"] > ev["t_from_s"] for ev in diag_dup["seal_leak_events"])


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
    # Counterexample 3a from R3 audit: well-specified independent Uniform(0,1) with S=40, n=80, B=200
    # Previously produced 135/200 (67.5%) Cauchy rejections; must now sit near nominal 5% (~10/200).
    rng = np.random.default_rng(42)
    cct_rejects = 0
    ks_rejects = 0
    for trial in range(200):
        y = rng.random(80)
        rep = rng.random((40, 80))
        d = psis_loo_pit(y, rep, np.zeros_like(rep), seed=trial)
        assert d["calibration_reliable"] is True
        cct_rejects += int(d["cauchy_combination_p"] < 0.05)
        ks_rejects += int(d["ks_p_value"] < 0.05)
    assert cct_rejects <= 20, f"expected nominal ~5% FPR (<=20/200), got {cct_rejects}/200"
    assert ks_rejects <= 20, f"expected nominal ~5% FPR (<=20/200), got {ks_rejects}/200"

    # Guard against unfactored joint OU likelihoods and broadcasted scalar log-likelihoods
    y_test = rng.normal(size=10)
    rep_test = rng.normal(size=(30, 10))
    ll_valid = rng.normal(size=(30, 10))
    with pytest.raises(ValueError, match="unfactored joint OU"):
        psis_loo_pit(y_test, rep_test, ll_valid, likelihood_structure="joint_ou")
    ll_broadcast = np.broadcast_to(rng.normal(size=(30, 1)), (30, 10)).copy()
    with pytest.raises(ValueError, match="broadcasted joint/draw-level log-likelihood"):
        psis_loo_pit(y_test, rep_test, ll_broadcast)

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
