"""Regression suite for Panel D exact matching fixes (`inference.py` + `sbc_coupled.py`).

Uses fixed open regression seeds below 810000 and synthetic unit checks.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed import sbc_coupled as sbc
from formal.adaptive_oed.contracts import (
    AssemblyPriorSpec,
    BeliefSnapshot,
    BenchmarkScenario,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.inference import (
    B2A_NAT17_MID_T_GRID_K,
    DEFAULT_T_GRID_K,
    IDX_B0,
    IDX_BG_FIX_FRAC,
    IDX_CU_RRR,
    IDX_STAGE2_MASS,
    NoiseModelConfig,
    QuadratureMixtureComponents,
    SequentialBayesianEstimator,
    UnifiedCartridgeState,
    WindowSummary,
    _clip_physical_theta,
    _forward_window_channels,
    build_prior_from_assembly,
    predict_information_gain,
    q2_basis_weights,
    solve_map_laplace,
)
from formal.adaptive_oed.physics import T_MIN_K
from formal.adaptive_oed.sbc_coupled import (
    MATCHED_TAPER_SAFE_TF_MIN_K,
    MatchedPriorPredictivePlant,
    PriorDrawRecord,
    PriorPredictivePlant,
    TrialSpec,
    _aggregate_stage,
    _conditional_mixture_hpd_rank_with_se,
    _evaluate_snapshot_sbc,
    _f_bg_trapezoidal_cdf,
    _f_bg_trapezoidal_cdf_and_z,
    _neg_b0_fixture_taper,
    _run_single_trial,
    build_matched_sbc_configs,
    draw_prior_theta_matched,
    evaluate_mixture_sbc_diagnostics,
    main,
    relinearize_matched_estimator,
    run_sbc_campaign,
)


def _make_dummy_grad_window(n_knots: int, *, with_zone_dh: bool = True) -> WindowSummary:
    t_grid = B2A_NAT17_MID_T_GRID_K if n_knots == 17 else DEFAULT_T_GRID_K
    phi = q2_basis_weights(25.0, t_grid)
    return WindowSummary(
        window_idx=0,
        t_start_s=100.0,
        t_end_s=115.0,
        t_mid_s=107.5,
        duration_s=15.0,
        n_t2=25,
        t2_start_k=26.0,
        t2_end_k=24.0,
        t2_mid_k=25.0,
        tf_top_mid_k=28.0,
        tf_mid_k=27.0,
        tf_bot_mid_k=26.2,
        t_screen_mid_k=82.0,
        power_avg_w=6.0,
        power_var_w2=1e-6,
        power_covered_frac=1.0,
        dh_fixture_rate_w=-4.0,
        dh_stage2_rate_w=-2.0,
        dh_nom_rate_w=-6.0,
        y_obs_w=6.0,
        y_fix_w=4.0,
        y_s2_w=2.0,
        y_grad_k=1.8,
        var_fix_w2=1e-4,
        var_s2_w2=1e-4,
        var_tot_w2=2e-4,
        var_grad_k2=1e-5,
        var_corr_w2=0.0,
        phi_bar=phi,
        rad_drive_w_per_m2=2.5,
        rad_frac_top=0.25,
        rad_frac_bot=0.25,
        dt_contact_k=1.2,
        t34_mid_k=25.6,
        t12_mid_k=27.5,
        t23_mid_k=26.6,
        c_fix_nom_j_per_k=12.0,
        c_s2_cu_per_kg_j_per_k=12.0,
        c_s2_ss_nom_j_per_k=0.5,
        c_heater_nom_j_per_k=0.8,
        local_c_j_per_k=20.0,
        w_top_cap=0.15,
        w_bot_cap=0.20,
        has_fixture_sensor=True,
        has_internal_grad=True,
        in_q2_domain=True,
        nominal_stage2_mass_cu_kg=0.65,
        tf_top_start_k=29.0,
        tf_top_end_k=27.0,
        dh_top_rate_w=-0.8 if with_zone_dh else None,
        dh_bot_rate_w=-0.9 if with_zone_dh else None,
    )


def _run_short_matched_trajectory(
    *,
    grid: tuple[float, ...],
    seed: int,
    horizon_s: float = 1200.0,
) -> tuple[
    PlantConfig,
    PriorDrawRecord,
    SequentialBayesianEstimator,
    MatchedPriorPredictivePlant,
    float,
]:
    cfg, prior, noise = build_matched_sbc_configs(t_grid_k=grid, max_horizon_s=horizon_s)
    draw, obs_seed = draw_prior_theta_matched(prior, seed)
    sc = BenchmarkScenario(
        scenario_id=f"test_panel_d_{len(grid)}_{seed}",
        seed=obs_seed,
        split="held_out",
        background_b0_w=draw.background_b0_w,
        screen_final_k=82.0,
        contact_g20_w_per_k=draw.contact_g20_w_per_k,
        heater_contact_w_per_k=draw.heater_contact_w_per_k,
        cp_scale=draw.cu_cp_scale,
        memory_strength_w=0.0,
        gm_ripple_amp_k=0.0,
        gm_ripple_hz=noise.gm_ripple_hz,
        white_noise_k=noise.white_k,
        ou_noise_k=noise.ou_k,
        ou_tau_s=noise.ou_tau_s,
        origin="test_only",
    )
    plant = MatchedPriorPredictivePlant(
        draw=draw, scenario=sc, config=cfg, t_grid_k=prior.t_grid_k
    )
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise, relin_every_windows=10_000)
    st = plant.state()
    n_steps = round(horizon_s / cfg.dt_control_s)
    for _ in range(n_steps):
        ev = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, ev, target_window_s=15.0)
        p_cmd = 0.0 if st.now_s < 300.0 else 6.0
        st = plant.advance(p_cmd, cfg.dt_control_s)
    return cfg, draw, est, plant, float(st.now_s)


def test_production_defaults_unchanged() -> None:
    """Matched SBC helpers must never mutate production NoiseModelConfig or AssemblyPriorSpec defaults."""
    ap = AssemblyPriorSpec()
    nm = NoiseModelConfig()
    assert DEFAULT_T_GRID_K == (
        4.5,
        6.0,
        8.0,
        10.0,
        14.0,
        20.0,
        30.0,
        45.0,
        70.0,
        110.0,
        170.0,
        240.0,
        280.0,
    )
    assert nm.power_noise_w == pytest.approx(0.008)
    assert nm.power_rel_noise == pytest.approx(0.002)
    assert nm.corr_residual_w == pytest.approx(0.015)
    assert nm.grad_model_floor_k == pytest.approx(0.001)
    assert ap.initial_heater_temp_sd_k == pytest.approx(0.5)
    assert ap.fixture_weighing_sd_kg == pytest.approx(0.002)


@pytest.mark.parametrize("with_zone_dh", [True, False])
def test_cu_rrr_clip_boundary_derivative_zeroed(with_zone_dh: bool) -> None:
    """dk/drrr must be strictly 0.0 outside (10.0, 500.0) and nonzero inside in all Jacobian paths."""
    prior = build_prior_from_assembly(AssemblyPriorSpec())
    n = prior.n_knots
    win = _make_dummy_grad_window(n, with_zone_dh=with_zone_dh)

    for raw_rrr, expect_zero in (
        (5.225, True),
        (10.0, True),
        (100.0, False),
        (500.0, True),
        (550.0, True),
    ):
        theta = prior.mean.copy()
        theta[n + IDX_CU_RRR] = raw_rrr
        rows = _forward_window_channels(theta, win, n, UnifiedCartridgeState())
        grad_rows = [r for r in rows if r[0] == "grad"]
        assert len(grad_rows) == 1
        jac_rrr = float(grad_rows[0][3][n + IDX_CU_RRR])
        if expect_zero:
            assert jac_rrr == 0.0
        else:
            assert abs(jac_rrr) > 1e-8

    # Also verify solve_map_laplace at clipped boundary (max_iters=0) keeps prior RRR variance
    theta_bnd = prior.mean.copy()
    theta_bnd[n + IDX_CU_RRR] = 10.0
    res_bnd = solve_map_laplace(
        windows=[win],
        prior=prior,
        noise=NoiseModelConfig(corr_residual_w=0.0, grad_model_floor_k=0.0),
        t2_samples_k=[24.0, 25.0, 26.0],
        now_s=115.0,
        theta_init=theta_bnd,
        max_iters=0,
        n_outer_var_iters=1,
    )
    rrr_post_sd = math.sqrt(float(res_bnd.cov[n + IDX_CU_RRR, n + IDX_CU_RRR]))
    assert rrr_post_sd == pytest.approx(AssemblyPriorSpec().cu_rrr_sd, rel=1e-4)

    # Also verify predict_information_gain at boundary does not inject spurious RRR info
    snap = res_bnd.snapshot
    cfg = PlantConfig()
    local_state = PlantState(
        now_s=115.0,
        last_applied_power_w=5.0,
        power_a_w=10.0 / 3.0,
        power_b_w=5.0 / 3.0,
        t2_latest_k=25.0,
        t1_latest_k=70.0,
        tf_top_latest_k=25.8,
        tf_mid_latest_k=25.5,
        tf_bot_latest_k=25.2,
        t_screen_latest_k=82.0,
        heater_temp_est_k=26.5,
    )
    gain = predict_information_gain(
        belief=snap,
        candidate_power_w=5.0,
        horizon_s=30.0,
        local_state=local_state,
        config=cfg,
        posterior_cov=res_bnd.cov,
        posterior_mean=theta_bnd,
        prior=prior,
        noise_params=NoiseModelConfig(corr_residual_w=0.0, grad_model_floor_k=0.0),
        has_fixture_sensor=True,
    )
    assert all(math.isfinite(s) and s > 0.0 for s in gain.predicted_q2_sd_w)


@pytest.mark.parametrize(
    "grid",
    [DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K],
    ids=["24d_13knot", "28d_17knot"],
)
def test_seed_60244_no_cu_rrr_laplace_explosion(grid: tuple[float, ...]) -> None:
    """Open seed 60244 (raw draw #0 has cu_rrr=4.399<10) is rejected cleanly with O(1) D^2/df."""
    _cfg, draw, est, _plant, t_end = _run_short_matched_trajectory(
        grid=grid, seed=60244, horizon_s=1200.0
    )
    assert draw.n_rejected_draws == 1
    assert 10.0 <= draw.cu_rrr <= 500.0
    assert draw.any_physical_clipped is False

    belief = est.relinearize(
        now_s=t_end,
        compute_mixture_summary=True,
        t_screen_ref_k=82.0,
        return_mixture_components=True,
    )
    comp = est.latest_mixture_components
    assert comp is not None
    snap = _evaluate_snapshot_sbc(
        draw=draw,
        belief=belief,
        post_mean=est.posterior_mean,
        post_cov=est.posterior_cov,
        t_grid_k=est.prior.t_grid_k,
        mixture_components=comp,
        hpd_seed=60244,
    )
    # Historically D^2 exploded to > 1e6; must now be well-behaved O(dim)
    assert snap["maha_full_d2"] < 120.0
    assert snap["maha_full_mix_d2"] < 120.0
    assert snap["maha_full_mix_df"] == est.prior.dim
    assert 0.0 <= snap["maha_full_mix_rank"] <= 1.0
    assert 0.0 <= snap["q2_mix_hpd_rank"] <= 1.0


@pytest.mark.parametrize(
    "grid",
    [DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K],
    ids=["24d_13knot", "28d_17knot"],
)
def test_seed_64401_negative_b0_energy_ledger_under_1uW(grid: tuple[float, ...]) -> None:
    """Open seed 64401 (B0=-0.489 W) must keep Nodes 0-3 above 2.02 K and ledger <= 1.0 uW."""
    assert _neg_b0_fixture_taper(3.5) == 1.0
    assert _neg_b0_fixture_taper(4.5) == 1.0
    assert _neg_b0_fixture_taper(280.0) == 1.0
    assert _neg_b0_fixture_taper(2.3) == 0.0
    assert 0.0 < _neg_b0_fixture_taper(2.9) < 1.0

    cfg, prior, noise = build_matched_sbc_configs(t_grid_k=grid, max_horizon_s=3600.0)
    draw, obs_seed = draw_prior_theta_matched(prior, 64401)
    assert draw.background_b0_w < -0.45
    assert draw.n_rejected_draws == 0

    sc = BenchmarkScenario(
        scenario_id=f"live14_{len(grid)}",
        seed=obs_seed,
        split="held_out",
        background_b0_w=draw.background_b0_w,
        screen_final_k=82.0,
        contact_g20_w_per_k=draw.contact_g20_w_per_k,
        heater_contact_w_per_k=draw.heater_contact_w_per_k,
        cp_scale=draw.cu_cp_scale,
        memory_strength_w=0.0,
        gm_ripple_amp_k=0.0,
        gm_ripple_hz=noise.gm_ripple_hz,
        white_noise_k=noise.white_k,
        ou_noise_k=noise.ou_k,
        ou_tau_s=noise.ou_tau_s,
        origin="test_only",
    )
    plant = MatchedPriorPredictivePlant(
        draw=draw, scenario=sc, config=cfg, t_grid_k=prior.t_grid_k
    )
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise, relin_every_windows=10_000)
    st = plant.state()
    min_nodes = [999.0] * 5
    for _ in range(round(3200.0 / cfg.dt_control_s)):
        for i in range(5):
            min_nodes[i] = min(min_nodes[i], float(plant._temps[i]))
        ev = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, ev, target_window_s=15.0)
        st = plant.advance(0.0, cfg.dt_control_s)

    truth = plant.truth_for_evaluator()
    ledger_uW = float(truth.energy_ledger_max_residual_w * 1e6)
    assert ledger_uW <= 1.0, f"Expected <= 1.0 uW, got {ledger_uW:.4f} uW"
    assert min(min_nodes) > T_MIN_K + 0.25

    # Matched causal taper-safe window filter (< 3.6 K) eliminates fix/grad mismatch below 3.5 K
    snap, _mu, _cov, comp, n_filtered = relinearize_matched_estimator(
        est,
        now_s=float(st.now_s),
        t_screen_ref_k=82.0,
        min_tf_k=MATCHED_TAPER_SAFE_TF_MIN_K,
    )
    assert n_filtered >= 20, f"Expected cold taper windows (<3.6 K) filtered, got {n_filtered}"
    assert comp is not None
    diag = evaluate_mixture_sbc_diagnostics(
        draw=draw,
        components=comp,
        t_grid_k=prior.t_grid_k,
        hpd_seed=64401,
    )
    assert snap.nis_chi2 < 2.5, f"Expected NIS < 2.5 on 64401, got {snap.nis_chi2:.3f}"
    assert diag["maha_full_mix_d2"] < 100.0, (
        f"Expected maha_full_mix_d2 < 100 on 64401, got {diag['maha_full_mix_d2']:.2f}"
    )


@pytest.mark.parametrize(
    "grid",
    [DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K],
    ids=["24d_13knot", "28d_17knot"],
)
def test_return_mixture_components_exact_parity_and_backward_compat(
    grid: tuple[float, ...],
) -> None:
    """return_mixture_components=True reconstructs mean/cov to <1e-12; default False stays None."""
    _cfg, draw, est, _plant, t_end = _run_short_matched_trajectory(
        grid=grid, seed=60801, horizon_s=900.0
    )

    # Default False: 100% backward compatible (no components attached)
    est.relinearize(now_s=t_end, compute_mixture_summary=True, t_screen_ref_k=82.0)
    assert est.latest_map_result is not None
    assert est.latest_map_result.mixture_components is None
    assert est.latest_mixture_summary is not None
    assert est.latest_mixture_summary.components is None
    assert est.latest_mixture_components is None

    # Opt-in True via relinearize()
    est.relinearize(
        now_s=t_end,
        compute_mixture_summary=True,
        t_screen_ref_k=82.0,
        return_mixture_components=True,
    )
    comp = est.latest_mixture_components
    assert isinstance(comp, QuadratureMixtureComponents)
    assert est.latest_map_result is not None
    assert est.latest_map_result.mixture_components is comp
    assert est.latest_mixture_summary is not None
    assert est.latest_mixture_summary.components is comp

    # Strict read-only immutability on every exported NumPy array
    w0_before = float(comp.w_norm[0])
    for arr in (
        comp.f_nodes,
        comp.w_norm,
        comp.log_dens_arr,
        comp.mu_mat,
        comp.cov_eta_batch,
        comp.eta_idx,
    ):
        assert arr.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        comp.w_norm[0] = 999.0
    assert float(est.latest_mixture_components.w_norm[0]) == w0_before

    # Exact law-of-total-covariance parity (< 1e-12)
    theta_rec = comp.mu_mat @ comp.w_norm
    diff_m = comp.mu_mat - theta_rec[:, None]
    cov_rec = (diff_m * comp.w_norm[None, :]) @ diff_m.T
    cov_rec[np.ix_(comp.eta_idx, comp.eta_idx)] += np.tensordot(
        comp.w_norm, comp.cov_eta_batch, axes=(0, 0)
    )
    cov_rec = 0.5 * (cov_rec + cov_rec.T)
    _clip_physical_theta(theta_rec, est.prior.n_knots)

    assert float(np.max(np.abs(theta_rec - est.posterior_mean))) < 1e-12
    assert float(np.max(np.abs(cov_rec - est.raw_posterior_cov))) < 1e-12

    # Exact conditional_eta parity against batched quadrature nodes
    for q_idx in (0, comp.f_nodes.size // 2, comp.f_nodes.size - 1):
        mu_c, cov_c = comp.conditional_eta(float(comp.f_nodes[q_idx]))
        assert np.allclose(mu_c, comp.mu_mat[comp.eta_idx, q_idx], rtol=1e-11, atol=1e-11)
        assert np.allclose(cov_c, comp.cov_eta_batch[q_idx], rtol=1e-11, atol=1e-11)

    # Opt-in True via freeze_summary() & retrospective_map()
    summ_fr = est.freeze_summary(
        now_s=t_end, t_screen_ref_k=82.0, return_mixture_components=True
    )
    assert summ_fr is not None and isinstance(summ_fr.components, QuadratureMixtureComponents)
    res_ret = est.retrospective_map(
        now_s=t_end, t_screen_ref_k=82.0, return_mixture_components=True
    )
    assert isinstance(res_ret.mixture_components, QuadratureMixtureComponents)

    # Exact mixture SBC diagnostics on both 13-knot and 17-knot grids
    diag = evaluate_mixture_sbc_diagnostics(
        draw=draw,
        components=comp,
        t_grid_k=est.prior.t_grid_k,
        hpd_seed=60801,
    )
    assert len(diag["q2_rank_mix"]) == len(grid)
    assert len(diag["asm_rank_mix"]) == len(draw.param_names)
    assert diag["maha_full_mix_df"] == est.prior.dim
    assert diag["maha_asm11_mix_df"] == len(draw.param_names)
    assert diag["maha_b0_fbg_2d_mix_df"] == 2
    assert all(0.0 <= float(u) <= 1.0 for u in diag["q2_rank_mix"])
    assert all(0.0 <= float(u) <= 1.0 for u in diag["asm_rank_mix"])
    assert math.isfinite(diag["maha_full_mix_d2"]) and diag["maha_full_mix_d2"] >= 0.0
    assert 0.0 <= diag["q2_mix_hpd_rank"] <= 1.0


def test_unconstrained_bg_fix_frac_not_flagged_and_matched_rejection() -> None:
    """Keep the Gaussian draw and the evaluator's forward clip (TV = 0 for this coordinate)."""
    prior13 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=DEFAULT_T_GRID_K)
    prior17 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=B2A_NAT17_MID_T_GRID_K)

    # Confirm split-RNG assembly parity across 13 vs 17 on open seed 60801
    d13, obs13 = draw_prior_theta_matched(prior13, 60801)
    d17, obs17 = draw_prior_theta_matched(prior17, 60801)
    assert obs13 == obs17
    assert np.array_equal(d13.theta_true[13:], d17.theta_true[17:])

    wide_ap = AssemblyPriorSpec(bg_fix_frac_sd=0.40)
    for grid in (DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K):
        wide_prior = build_prior_from_assembly(wide_ap, t_grid_k=grid)
        n = wide_prior.n_knots
        for seed, clip_edge in ((60801, None), (60816, 0.05), (60828, 0.95)):
            assembly_seed = np.random.SeedSequence(seed).spawn(4)[0]
            rng = np.random.default_rng(assembly_seed)
            first_assembly = rng.multivariate_normal(wide_prior.mean[n:], wide_prior.cov[n:, n:])
            rec, _ = draw_prior_theta_matched(wide_prior, seed, max_rejections=0)
            raw_f = float(rec.theta_true[n + IDX_BG_FIX_FRAC])
            assert raw_f == float(first_assembly[IDX_BG_FIX_FRAC])
            assert rec.n_rejected_draws == 0
            assert rec.bg_fix_frac == float(np.clip(raw_f, 0.05, 0.95))
            assert rec.bg_fix_frac == (raw_f if clip_edge is None else clip_edge)
            assert rec.bg_fix_frac_saturated is (clip_edge is not None)
            assert "bg_fix_frac" not in rec.clipped_fields
            assert rec.any_physical_clipped is False

    # Verify MatchedPriorPredictivePlant does NOT hard-clamp negative spline values inside [4.5, 280] K
    # while PriorPredictivePlant clamps them to 0.0
    neg_theta = d13.theta_true.copy()
    neg_theta[0] = -0.25
    neg_theta[1] = -0.25
    neg_draw = PriorDrawRecord(
        theta_true=neg_theta,
        param_names=d13.param_names,
        q2_knots_w=tuple(float(x) for x in neg_theta[:13]),
        background_b0_w=0.05,
        rad_eps_a_m2=d13.rad_eps_a_m2,
        cu_cp_scale=d13.cu_cp_scale,
        stage2_mass_cu_kg=0.03,
        contact_g20_w_per_k=d13.contact_g20_w_per_k,
        contact_exp=d13.contact_exp,
        cu_k_scale=d13.cu_k_scale,
        cu_rrr=d13.cu_rrr,
        heater_contact_w_per_k=d13.heater_contact_w_per_k,
        bg_fix_frac=d13.bg_fix_frac,
        power_gain=d13.power_gain,
        b0_truncated=False,
        any_physical_clipped=False,
        clipped_fields=(),
    )
    cfg = PlantConfig()
    sc = BenchmarkScenario(
        scenario_id="lin_q2", split="dev", seed=60801, origin="test_only"
    )
    p_matched = MatchedPriorPredictivePlant(draw=neg_draw, scenario=sc, config=cfg)
    p_stock = PriorPredictivePlant(draw=neg_draw, scenario=sc, config=cfg)
    assert p_matched._q2_effective(4.5, 50.0, 0.0, sc) == pytest.approx(-0.25)
    assert p_stock._q2_effective(4.5, 50.0, 0.0, sc) == pytest.approx(0.0)
    assert p_matched._m_cu[4] == pytest.approx(0.03)
    assert float(prior13.mean[prior13.n_knots + IDX_STAGE2_MASS]) > 0.02


def test_f_bg_trapezoidal_cdf_analytic_tail_continuation() -> None:
    """Out-of-grid f_true uses analytic Gaussian/exponential tails with unbounded monotonic z_f."""
    mu, sigma = 0.45, 0.15
    f_nodes = np.linspace(mu - 6.0 * sigma, mu + 6.0 * sigma, 123, dtype=np.float64)
    log_dens = -0.5 * ((f_nodes - mu) / sigma) ** 2

    # Exact Gaussian tail recovery strictly beyond [f_nodes[0], f_nodes[-1]]
    cdf_m7, z_m7 = _f_bg_trapezoidal_cdf_and_z(mu - 7.0 * sigma, f_nodes, log_dens)
    cdf_m10, z_m10 = _f_bg_trapezoidal_cdf_and_z(mu - 10.0 * sigma, f_nodes, log_dens)
    cdf_p7, z_p7 = _f_bg_trapezoidal_cdf_and_z(mu + 7.0 * sigma, f_nodes, log_dens)
    cdf_p10, z_p10 = _f_bg_trapezoidal_cdf_and_z(mu + 10.0 * sigma, f_nodes, log_dens)

    assert z_m7 == pytest.approx(-7.0, abs=5e-3)
    assert z_m10 == pytest.approx(-10.0, abs=5e-3)
    assert z_p7 == pytest.approx(7.0, abs=5e-3)
    assert z_p10 == pytest.approx(10.0, abs=5e-3)
    assert z_m10 < z_m7 < 0.0 < z_p7 < z_p10
    assert z_m10 * z_m10 > 80.0 and z_p10 * z_p10 > 80.0
    assert 0.0 < cdf_m10 < cdf_m7 < 1e-10
    assert 1.0 - 1e-10 < cdf_p7 < cdf_p10 <= 1.0
    assert _f_bg_trapezoidal_cdf(mu - 7.0 * sigma, f_nodes, log_dens) == pytest.approx(cdf_m7)
    assert _f_bg_trapezoidal_cdf(mu + 7.0 * sigma, f_nodes, log_dens) == pytest.approx(cdf_p7)

    # Exponential (Laplace) tail fallback when edge curvature a == 0
    f_lap = np.linspace(-2.0, 2.0, 81, dtype=np.float64)
    ld_lap = -3.0 * np.abs(f_lap)
    cdf_l1, z_l1 = _f_bg_trapezoidal_cdf_and_z(-3.0, f_lap, ld_lap)
    cdf_l2, z_l2 = _f_bg_trapezoidal_cdf_and_z(-6.0, f_lap, ld_lap)
    cdf_r1, z_r1 = _f_bg_trapezoidal_cdf_and_z(3.0, f_lap, ld_lap)
    cdf_r2, z_r2 = _f_bg_trapezoidal_cdf_and_z(6.0, f_lap, ld_lap)
    assert 0.0 < cdf_l2 < cdf_l1 < 0.01
    assert 0.99 < cdf_r1 < cdf_r2 < 1.0
    assert z_l2 < z_l1 < 0.0 < z_r1 < z_r2
    assert z_l2 == pytest.approx(-z_r2, abs=1e-9)


def _build_analytic_28d_mixture_components(
    prior_cov: np.ndarray,
    prior_mean: np.ndarray,
    *,
    n_knots: int,
    f_idx: int,
    b0_idx: int,
    bimodal: bool = True,
) -> tuple[QuadratureMixtureComponents, np.ndarray, np.ndarray]:
    """Construct an exact 1D-quadrature conditional-Gaussian mixture on 28-D (or 24-D)."""
    dim = int(prior_mean.size)
    eta_idx = np.array([k for k in range(dim) if k != f_idx], dtype=int)
    b0_loc = int(np.flatnonzero(eta_idx == b0_idx)[0])
    cov_sym = 0.5 * (prior_cov + prior_cov.T)
    cov_eta = cov_sym[np.ix_(eta_idx, eta_idx)]
    cov_eta_f = cov_sym[eta_idx, f_idx]
    var_f = float(cov_sym[f_idx, f_idx])
    cov_eta_cond = cov_eta - np.outer(cov_eta_f, cov_eta_f) / var_f
    cov_eta_cond = 0.5 * (cov_eta_cond + cov_eta_cond.T)
    slope = cov_eta_f / var_f
    f_mean = float(prior_mean[f_idx])
    f_sd = math.sqrt(var_f)

    if bimodal:
        f_nodes = np.linspace(f_mean - 6.0 * f_sd, f_mean + 6.0 * f_sd, 61, dtype=np.float64)
        # Non-Gaussian two-lobe marginal in f_bg with analytic conditional Gaussian eta | f
        l1 = -0.5 * ((f_nodes - (f_mean - 0.12)) / (0.65 * f_sd)) ** 2
        l2 = -0.5 * ((f_nodes - (f_mean + 0.12)) / (0.65 * f_sd)) ** 2
        log_dens = np.logaddexp(l1, l2)
        ml = float(np.max(log_dens))
        p_raw = np.exp(log_dens - ml)
        dx = np.diff(f_nodes)
        trap_w = np.zeros_like(f_nodes)
        trap_w[:-1] += 0.5 * dx
        trap_w[1:] += 0.5 * dx
        w_raw = p_raw * trap_w
        w_norm = w_raw / float(np.sum(w_raw))
    else:
        f_nodes = np.array([f_mean - f_sd, f_mean, f_mean + f_sd], dtype=np.float64)
        log_dens = np.array([-0.5, 0.0, -0.5], dtype=np.float64)
        w_norm = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    n_q = int(f_nodes.size)
    mu_mat = np.empty((dim, n_q), dtype=np.float64)
    cov_eta_batch = np.empty((n_q, dim - 1, dim - 1), dtype=np.float64)
    for q in range(n_q):
        fv = float(f_nodes[q])
        df = fv - f_mean
        mu_eta_q = prior_mean[eta_idx] + slope * df
        if bimodal:
            # Weak quadratic coupling in B0 and Q2 so mixture differs genuinely from Gaussian
            mu_eta_q = mu_eta_q.copy()
            mu_eta_q[b0_loc] += 0.35 * (df * df - var_f)
        mu_mat[eta_idx, q] = mu_eta_q
        mu_mat[f_idx, q] = fv
        cov_eta_batch[q] = cov_eta_cond

    def _cond_eval(fv: float) -> tuple[np.ndarray, np.ndarray]:
        df = float(fv) - f_mean
        mu_eta_q = prior_mean[eta_idx] + slope * df
        if bimodal:
            mu_eta_q = mu_eta_q.copy()
            mu_eta_q[b0_loc] += 0.35 * (df * df - var_f)
        return (mu_eta_q, cov_eta_cond.copy())

    mean_mix = mu_mat @ w_norm
    diff_m = mu_mat - mean_mix[:, None]
    cov_mix = (diff_m * w_norm[None, :]) @ diff_m.T
    cov_mix[np.ix_(eta_idx, eta_idx)] += np.tensordot(w_norm, cov_eta_batch, axes=(0, 0))
    cov_mix = 0.5 * (cov_mix + cov_mix.T)

    comp = QuadratureMixtureComponents(
        grid_profile="analytic_test",
        f_nodes=f_nodes,
        w_norm=w_norm,
        log_dens_arr=log_dens,
        mu_mat=mu_mat,
        cov_eta_batch=cov_eta_batch,
        eta_idx=eta_idx,
        f_idx=f_idx,
        b0_idx=b0_idx,
        b0_loc=b0_loc,
        ess_q=float(1.0 / max(float(np.sum(w_norm * w_norm)), 1e-30)),
        includes_clip_knots=True,
        _cond_eval_fn=_cond_eval,
    )
    return (comp, mean_mix, cov_mix)


def _make_analytic_trial_record(
    *,
    trial_idx: int,
    theta_true: np.ndarray,
    prior: Any,
    post_mean: np.ndarray,
    post_cov: np.ndarray,
    components: QuadratureMixtureComponents | None,
    reached_checkpoint: bool = True,
    n_rejected_draws: int = 0,
    any_physical_clipped: bool = False,
    bg_fix_frac_saturated: bool = False,
) -> dict[str, Any]:
    n = prior.n_knots
    names = prior.param_names
    q2_sd = tuple(float(math.sqrt(max(float(post_cov[i, i]), 1e-16))) for i in range(n))
    belief = BeliefSnapshot(
        now_s=2400.0,
        unique_conversions=1200,
        t_grid_k=prior.t_grid_k,
        q2_mean_w=tuple(float(post_mean[i]) for i in range(n)),
        q2_sd_w=q2_sd,
        visited_mask=tuple(True for _ in range(n)),
        qc_latest_mean_w=0.0,
        qc_latest_sd_w=0.05,
        net_latest_mean_w=0.0,
        net_latest_sd_w=0.05,
        background_mean_w=float(post_mean[n + IDX_B0]),
        background_sd_w=float(math.sqrt(max(float(post_cov[n + IDX_B0, n + IDX_B0]), 1e-16))),
        nis_chi2=1.0,
        miscalibration_flag=False,
        covariance_inflated=False,
        relin_count=1,
        last_map_relin_s=2400.0,
    )
    draw = PriorDrawRecord(
        theta_true=theta_true.astype(np.float64),
        param_names=names,
        q2_knots_w=tuple(float(x) for x in theta_true[:n]),
        background_b0_w=float(theta_true[n + IDX_B0]),
        rad_eps_a_m2=0.008,
        cu_cp_scale=1.0,
        stage2_mass_cu_kg=0.65,
        contact_g20_w_per_k=1.2,
        contact_exp=0.5,
        cu_k_scale=1.0,
        cu_rrr=100.0,
        heater_contact_w_per_k=0.85,
        bg_fix_frac=float(np.clip(theta_true[n + IDX_BG_FIX_FRAC], 0.05, 0.95)),
        power_gain=1.0,
        b0_truncated=False,
        any_physical_clipped=any_physical_clipped,
        clipped_fields=("cu_cp_scale",) if any_physical_clipped else (),
        n_rejected_draws=n_rejected_draws,
        bg_fix_frac_saturated=bg_fix_frac_saturated,
    )
    snap = _evaluate_snapshot_sbc(
        draw=draw,
        belief=belief,
        post_mean=post_mean,
        post_cov=post_cov,
        t_grid_k=prior.t_grid_k,
        mixture_components=components,
        hpd_seed=9000 + trial_idx,
    )
    return {
        "trial_idx": trial_idx,
        "seed": 60801 + trial_idx,
        "policy": "free",
        "mode": "matched",
        "param_names": list(names),
        "t_grid_k": list(prior.t_grid_k),
        "b0_truncated": False,
        "any_physical_clipped": any_physical_clipped,
        "clipped_fields": list(draw.clipped_fields),
        "n_rejected_draws": n_rejected_draws,
        "bg_fix_frac_saturated": bg_fix_frac_saturated,
        "stop_status": "settled",
        "stop_reason": "base_settled",
        "total_time_s": 2400.0 if reached_checkpoint else 1800.0,
        "heater_energy_j": 0.0,
        "checkpoint_s": 2400.0,
        "reached_checkpoint": reached_checkpoint,
        "checkpoint_evidence": {
            "tick_index": 12000, "t_s": 2400.0, "dt_s": 0.2, "belief_time_s": 2400.0,
            "journal_prefix_sha256": "a" * 64,
            "accepted_count": 1200, "bad_count": 0, "conflict_count": 0,
        } if reached_checkpoint else None,
        "reached_2400s": reached_checkpoint,
        "energy_ledger_max_uW": 0.05,
        "n_windows": 120,
        "n_taper_filtered_windows": 0,
        "unique_conversions": 1200,
        "wall_time_s": 0.1,
        "checkpoint": copy.deepcopy(snap) if reached_checkpoint else None,
        "stop": snap,
        "final_at_stop": snap,
    }


def test_phase2_p1_right_tail_precision_and_hpd_mc_se() -> None:
    """Phase 2 P1: standard normal [-12, 12] step 0.01 keeps |z_f - f| < 1e-3 on BOTH tails + HPD MC SE."""
    f_nodes = np.linspace(-12.0, 12.0, 2401, dtype=np.float64)
    log_dens = -0.5 * (f_nodes * f_nodes)

    z_by_f: dict[float, float] = {}
    for f_val in (-10.0, -9.0, -5.0, 0.0, 5.0, 9.0, 10.0):
        cdf, z_f = _f_bg_trapezoidal_cdf_and_z(f_val, f_nodes, log_dens)
        z_by_f[f_val] = z_f
        assert abs(z_f - f_val) < 1e-3, f"At f={f_val}, got z_f={z_f} (err={abs(z_f - f_val):.3e})"
        assert 0.0 <= cdf <= 1.0

    # Exact left/right mirror symmetry (eliminating +9 -> +12 right-tail cancellation)
    assert abs(z_by_f[9.0] + z_by_f[-9.0]) < 1e-9
    assert abs(z_by_f[10.0] + z_by_f[-10.0]) < 1e-9
    assert abs(z_by_f[5.0] + z_by_f[-5.0]) < 1e-9

    # Explicit HPD Monte Carlo standard error near 0.90 (sqrt(0.9 * 0.1 / 1500) ~= 0.007746)
    prior17 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=B2A_NAT17_MID_T_GRID_K)
    n = prior17.n_knots
    comp, _m, _c = _build_analytic_28d_mixture_components(
        prior17.cov,
        prior17.mean,
        n_knots=n,
        f_idx=n + IDX_BG_FIX_FRAC,
        b0_idx=n + IDX_B0,
        bimodal=True,
    )
    rng = np.random.default_rng(60855)
    theta_draw = rng.multivariate_normal(prior17.mean, prior17.cov)
    draw = PriorDrawRecord(
        theta_true=theta_draw,
        param_names=prior17.param_names,
        q2_knots_w=tuple(float(x) for x in theta_draw[:n]),
        background_b0_w=float(theta_draw[n + IDX_B0]),
        rad_eps_a_m2=0.008,
        cu_cp_scale=1.0,
        stage2_mass_cu_kg=0.65,
        contact_g20_w_per_k=1.2,
        contact_exp=0.5,
        cu_k_scale=1.0,
        cu_rrr=100.0,
        heater_contact_w_per_k=0.85,
        bg_fix_frac=float(np.clip(theta_draw[n + IDX_BG_FIX_FRAC], 0.05, 0.95)),
        power_gain=1.0,
        b0_truncated=False,
        any_physical_clipped=False,
        clipped_fields=(),
    )
    diag = evaluate_mixture_sbc_diagnostics(
        draw=draw,
        components=comp,
        t_grid_k=prior17.t_grid_k,
        hpd_seed=60855,
        hpd_draws=1500,
    )
    expected_se90 = math.sqrt(0.9 * 0.1 / 1500.0)
    for prefix in ("q2_mix_hpd", "common13_mix_hpd", "extra4_given_13_mix_hpd"):
        assert diag[f"{prefix}_n_mc"] == 1500
        assert diag[f"{prefix}_mc_se_at_90"] == pytest.approx(expected_se90, rel=1e-12)
        p_est = diag[f"{prefix}_rank"]
        assert diag[f"{prefix}_mc_se"] == pytest.approx(
            math.sqrt(p_est * (1.0 - p_est) / 1500.0), abs=1e-12
        )


def test_phase2_p0_mixture_aggregation_replaces_gaussian_and_zeroing_collapses_holm() -> None:
    """Phase 2 P0 counterexample: zeroing all mixture PIT/hits collapses Holm p (<1e-10) & cov90 (0.0)."""
    prior17 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=B2A_NAT17_MID_T_GRID_K)
    n = prior17.n_knots
    f_idx = n + IDX_BG_FIX_FRAC
    comp, post_mean, post_cov = _build_analytic_28d_mixture_components(
        prior17.cov, prior17.mean, n_knots=n, f_idx=f_idx, b0_idx=n + IDX_B0, bimodal=True
    )

    rng = np.random.default_rng(60871)
    trials: list[dict[str, Any]] = []
    for r in range(16):
        q_idx = int(rng.choice(comp.f_nodes.size, p=comp.w_norm))
        f_val = float(comp.f_nodes[q_idx])
        mu_eta, cov_eta = comp.conditional_eta(f_val)
        theta = np.empty(prior17.dim, dtype=np.float64)
        theta[comp.eta_idx] = rng.multivariate_normal(mu_eta, cov_eta)
        theta[f_idx] = f_val
        trials.append(
            _make_analytic_trial_record(
                trial_idx=r,
                theta_true=theta,
                prior=prior17,
                post_mean=post_mean,
                post_cov=post_cov,
                components=comp,
                reached_checkpoint=(r < 14),
                n_rejected_draws=(1 if r == 2 else 0),
                any_physical_clipped=(r == 3),
                bg_fix_frac_saturated=(r in (4, 5)),
            )
        )

    # Baseline 17-knot mixture aggregation
    agg_base = _aggregate_stage(trials, "stop", prior17)
    assert agg_base["scoring_source"] == "exact_mixture"
    assert agg_base["n_knots"] == 17
    assert "q2_13d" not in agg_base["multivariate_chi2"]
    assert agg_base["multivariate_chi2"]["q2_17d"]["df"] == 17
    assert agg_base["min_knot_ks_p_holm"] > 0.05
    assert agg_base["q2_pooled_all_knots_cov90"] > 0.70

    # Denominators & strict no-backfill on unreached checkpoint (14 reached, 2 missing)
    # Even if stale checkpoint data is injected on unreached trials, it must be rejected
    trials_stale = copy.deepcopy(trials)
    trials_stale[14]["checkpoint"] = copy.deepcopy(trials_stale[14]["stop"])
    trials_stale[15]["checkpoint"] = copy.deepcopy(trials_stale[15]["stop"])
    agg_ckpt = _aggregate_stage(trials_stale, "checkpoint", prior17)
    assert agg_ckpt["complete"] is False
    assert agg_ckpt["incomplete_reason"] == "missing_trials_for_stage"
    den = agg_ckpt["denominators"]
    assert den["assigned"] == 16
    assert den["reached"] == 14
    assert den["missing"] == 2
    assert den["rejected_draws"] == 1
    assert den["clipped"] == 1
    assert den["bg_fix_frac_saturated"] == 2
    assert den["projected"] >= 2

    # Phase 2 P0 attack: zero EVERY mixture PIT & hit while keeping Gaussian fields intact!
    trials_zero = copy.deepcopy(trials)
    for tr in trials_zero:
        st = tr["stop"]
        st["q2_rank_mix"] = [0.0] * n
        st["q2_hit90_mix"] = [False] * n
        st["asm_rank_mix"] = [0.0] * len(prior17.param_names)
        st["asm_hit90_mix"] = [False] * len(prior17.param_names)

    agg_zero = _aggregate_stage(trials_zero, "stop", prior17)
    assert agg_zero["scoring_source"] == "exact_mixture"
    assert agg_zero["min_knot_ks_p_holm"] < 1e-10
    assert agg_zero["min_asm_ks_p_holm"] < 1e-10
    assert agg_zero["min_marginal_ks_p_holm"] < 1e-10
    assert agg_zero["q2_pooled_all_knots_cov90"] == 0.0
    assert agg_zero["q2_pooled_visited_knots_cov90"] == 0.0
    assert agg_zero["pooled_descriptive"]["q2_pooled_all"]["cov90"] == 0.0
    # Gaussian moment-matched diagnostics remain explicitly separated & unaffected
    assert agg_zero["gaussian_moment_matched_min_knot_ks_p_holm"] == pytest.approx(
        agg_base["gaussian_moment_matched_min_knot_ks_p_holm"]
    )
    assert agg_zero["gaussian_moment_matched_q2_pooled_all_knots_cov90"] == pytest.approx(
        agg_base["gaussian_moment_matched_q2_pooled_all_knots_cov90"]
    )
    assert agg_zero["gaussian_moment_matched_q2_pooled_all_knots_cov90"] > 0.50


def test_phase2_five_blocks_analytic_multivariate_and_fail_closed_missing() -> None:
    """Validate all 5 blocks on analytic 28-D Gaussian/mixture models + fail-closed missing-block checks."""
    prior17 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=B2A_NAT17_MID_T_GRID_K)
    n = prior17.n_knots
    f_idx = n + IDX_BG_FIX_FRAC

    # 1. Exact single-component Gaussian: analytical Schur parity & exact D^2_full == D^2_asm11 + D^2_{Q|A}
    comp_g, _mean_g, _cov_g = _build_analytic_28d_mixture_components(
        prior17.cov, prior17.mean, n_knots=n, f_idx=f_idx, b0_idx=n + IDX_B0, bimodal=False
    )
    rng_g = np.random.default_rng(60881)
    theta_g = rng_g.multivariate_normal(prior17.mean, prior17.cov)
    tr_g = _make_analytic_trial_record(
        trial_idx=0,
        theta_true=theta_g,
        prior=prior17,
        post_mean=prior17.mean,
        post_cov=prior17.cov,
        components=comp_g,
    )
    st_g = tr_g["stop"]
    # Exact algebraic Schur identity on BOTH mixture Rosenblatt and Gaussian blocks
    assert st_g["maha_full_mix_d2"] == pytest.approx(
        st_g["maha_asm11_mix_d2"] + st_g["q_given_assembly_mix_d2"], rel=1e-9, abs=1e-9
    )
    assert st_g["maha_full_d2"] == pytest.approx(
        st_g["maha_asm11_d2"] + st_g["maha_q_given_asm_d2"], rel=1e-9, abs=1e-9
    )
    # Single-component HPD has zero MC error and exact chi^2 parity with Gaussian conditional blocks
    assert st_g["common13_mix_hpd_mc_se"] == 0.0
    assert st_g["extra4_given_13_mix_hpd_mc_se"] == 0.0
    assert st_g["common13_mix_hpd_rank"] == pytest.approx(st_g["maha_common13_rank"], abs=1e-9)
    assert st_g["extra4_given_13_mix_hpd_rank"] == pytest.approx(
        st_g["maha_extra4_given_13_rank"], abs=1e-9
    )
    assert st_g["q_given_assembly_mix_df"] == 17
    assert st_g["common13_mix_hpd_df"] == 13
    assert st_g["extra4_given_13_mix_hpd_df"] == 4
    assert st_g["maha_asm11_mix_df"] == 11
    assert st_g["maha_full_mix_df"] == 28

    # 2. Analytic 64-trial calibrated 28-D non-Gaussian mixture cohort covering all 5 blocks
    comp_m, mean_m, cov_m = _build_analytic_28d_mixture_components(
        prior17.cov, prior17.mean, n_knots=n, f_idx=f_idx, b0_idx=n + IDX_B0, bimodal=True
    )
    rng_m = np.random.default_rng(60891)
    trials_m: list[dict[str, Any]] = []
    for r in range(64):
        q_idx = int(rng_m.choice(comp_m.f_nodes.size, p=comp_m.w_norm))
        f_val = float(comp_m.f_nodes[q_idx])
        mu_eta, cov_eta = comp_m.conditional_eta(f_val)
        th = np.empty(prior17.dim, dtype=np.float64)
        th[comp_m.eta_idx] = rng_m.multivariate_normal(mu_eta, cov_eta)
        th[f_idx] = f_val
        trials_m.append(
            _make_analytic_trial_record(
                trial_idx=r,
                theta_true=th,
                prior=prior17,
                post_mean=mean_m,
                post_cov=cov_m,
                components=comp_m,
            )
        )

    agg = _aggregate_stage(trials_m, "stop", prior17, require_mixture=True)
    assert agg["scoring_source"] == "exact_mixture"
    assert agg["complete"] is True
    assert "q2_13d" not in agg["multivariate_chi2"]
    assert agg["multivariate_chi2"]["q2_17d"]["df"] == 17

    expected_dfs = {
        "full": 28,
        "common13": 13,
        "extra4_given_13": 4,
        "assembly11": 11,
        "q_given_assembly": 17,
    }
    for b_name, exp_df in expected_dfs.items():
        blk = agg["blocks"][b_name]
        assert blk is not None
        assert blk["df"] == exp_df
        assert blk["n_trials"] == 64
        assert 0.75 <= blk["cov90"] <= 1.0
        assert blk["rank"]["ks_pvalue"] > 0.01
        g_blk = agg["gaussian_moment_matched_blocks"][b_name]
        assert g_blk is not None and g_blk["df"] == exp_df

    # HPD blocks expose MC SE explicitly at aggregate level
    for hpd_key in ("q2_mix_hpd", "common13_mix_hpd", "extra4_given_13_mix_hpd"):
        hb = agg["multivariate_chi2"][hpd_key]
        assert hb["hpd_n_mc"] == 1500
        assert hb["hpd_mc_se_at_90"] == pytest.approx(math.sqrt(0.09 / 1500.0), rel=1e-12)
        assert hb["hpd_mean_mc_se"] is not None and hb["hpd_mean_mc_se"] > 0.0

    # 3. Fail-closed checks on missing / non-finite / partial blocks
    for drop_key in (
        "extra4_given_13_mix_hpd_rank",
        "q_given_assembly_mix_rank",
        "common13_mix_hpd_rank",
        "maha_full_mix_rank",
        "maha_asm11_mix_rank",
    ):
        bad = copy.deepcopy(trials_m[:4])
        del bad[2]["stop"][drop_key]
        with pytest.raises(ValueError, match="Missing required SBC block|Incomplete mixture"):
            _aggregate_stage(bad, "stop", prior17)

    # Non-finite rank fails closed
    bad_nan = copy.deepcopy(trials_m[:4])
    bad_nan[1]["stop"]["q_given_assembly_mix_rank"] = float("nan")
    with pytest.raises(ValueError, match="Non-finite SBC rank"):
        _aggregate_stage(bad_nan, "stop", prior17)

    # Mixing mixture and non-mixture trials fails closed
    tr_nomix = _make_analytic_trial_record(
        trial_idx=99,
        theta_true=theta_g,
        prior=prior17,
        post_mean=mean_m,
        post_cov=cov_m,
        components=None,
    )
    with pytest.raises(ValueError, match="Incomplete mixture SBC blocks"):
        _aggregate_stage([trials_m[0], tr_nomix], "stop", prior17)

    # require_mixture=True fails closed on Gaussian-only trials
    with pytest.raises(ValueError, match="Mixture SBC blocks required"):
        _aggregate_stage([tr_nomix], "stop", prior17, require_mixture=True)


def test_conditional_mixture_pruning_occurs_after_bayesian_reweighting() -> None:
    """Codex P2: low-prior-weight component (1e-13) favored by x_b=10 must survive reweighting."""
    w_prior = np.array([1.0 - 1e-13, 1e-13], dtype=np.float64)
    mu_b = np.array([[0.0, 10.0]], dtype=np.float64)
    mu_a = np.array([[0.0, 100.0]], dtype=np.float64)
    cov_bb = np.array([[[1.0]], [[1.0]]], dtype=np.float64)
    cov_aa = np.array([[[1.0]], [[1.0]]], dtype=np.float64)
    cov_ab = np.zeros((2, 1, 1), dtype=np.float64)
    x_b = np.array([10.0], dtype=np.float64)

    # Analytical posterior weight of component 1 at x_b=10:
    # log_ratio = log(1e-13 / (1 - 1e-13)) + 0.5 * 10^2 = +20.066394 -> w_post[1] ~= 0.999999998
    log_w0 = math.log(float(w_prior[0])) - 0.5 * (10.0**2)
    log_w1 = math.log(float(w_prior[1]))
    w1_post = 1.0 / (1.0 + math.exp(log_w0 - log_w1))
    assert w1_post == pytest.approx(0.999999998074, rel=1e-9)

    # At x_a = 100.0 (exact mode of favored component 1), conditional HPD rank must be ~0.0 (NOT 1.0!)
    rank_mode, se_mode = _conditional_mixture_hpd_rank_with_se(
        np.array([100.0], dtype=np.float64),
        x_b,
        w_prior,
        mu_a,
        mu_b,
        cov_aa,
        cov_bb,
        cov_ab,
        seed=60899,
        n_draws=4000,
    )
    assert rank_mode < 0.02
    assert math.isfinite(se_mode)

    # At x_a = 101.0 (1 sigma from component 1 mode), HPD rank matches N(100, 1) (~0.6827, NOT 1.0!)
    rank_1sig, se_1sig = _conditional_mixture_hpd_rank_with_se(
        np.array([101.0], dtype=np.float64),
        x_b,
        w_prior,
        mu_a,
        mu_b,
        cov_aa,
        cov_bb,
        cov_ab,
        seed=60899,
        n_draws=4000,
    )
    assert abs(rank_1sig - 0.6827) < 0.04
    assert se_1sig == pytest.approx(math.sqrt(rank_1sig * (1.0 - rank_1sig) / 4000.0), abs=1e-12)

    # Even when w_prior[1] = 1e-20 and x_b = 14 (w_post[0] ~= 2.7e-23 < 1e-12 pruned AFTER reweighting),
    # component 1 becomes exact single surviving Gaussian -> exact chi^2 CDF with mc_se == 0.0
    w_extreme = np.array([1.0, 1e-20], dtype=np.float64)
    w_extreme = w_extreme / float(np.sum(w_extreme))
    rank_ext, se_ext = _conditional_mixture_hpd_rank_with_se(
        np.array([101.0], dtype=np.float64),
        np.array([14.0], dtype=np.float64),
        w_extreme,
        mu_a,
        np.array([[0.0, 14.0]], dtype=np.float64),
        cov_aa,
        cov_bb,
        cov_ab,
        seed=60899,
        n_draws=1500,
    )
    assert se_ext == 0.0
    assert rank_ext == pytest.approx(0.682689492137, abs=1e-9)


@pytest.mark.parametrize("grid", [DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K])
@pytest.mark.parametrize("gain_status,assembly_dim", [("known", 10), ("unknown", 11)])
@pytest.mark.parametrize(("mode", "policy"), [
    ("matched/free", "free"), ("matched/heated", "continuous_vb"), ("production", "b3_oed2"),
])
def test_panel_d_missing_qualified_product_preserves_both_assignments(
    grid, gain_status, assembly_dim, mode, policy, tmp_path, monkeypatch,
) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("A held Panel D assignment attempted a trial or applied a fallback")

    monkeypatch.setattr(sbc, "_run_single_trial", forbidden)
    monkeypatch.setattr(sbc, "_aggregate_stage", forbidden)
    summary = run_sbc_campaign(
        n_trials=2, workers=1, policy=policy, output_dir=tmp_path, seed_base=1001,
        mode=mode, t_grid_k=grid, qualify_panel_d=True, gain_status=gain_status,
    )
    assert summary["status"] == "HOLD"
    assert summary["reason"] == "QUALIFIED_POSTERIOR_UNAVAILABLE"
    assert summary["posterior_version"] is None
    assert summary["mode"] == mode
    assert summary["gain_status"] == gain_status
    assert summary["t_grid_k"] == list(grid)
    assert summary["free_dimension"] == len(grid) + assembly_dim
    assert summary["assigned_seeds"] == [1001, 1002]
    assert set(summary["slices"]) == {"2400s", "terminal"}
    for row in summary["slices"].values():
        assert row["status"] == "HOLD"
        assert row["conditional_coverage"] is None
        assert row["released_and_covered_rate"] == 0.0
        assert row["denominators"] == {
            "assigned": 2, "launched": 0, "reached": 0, "completed": 0,
            "calculated": 0, "numerically_valid": 0, "released": 0, "covered": 0,
        }
    assert json.loads((tmp_path / "sbc_summary.json").read_text()) == summary
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sbc_summary.json"]


def test_panel_d_cli_uses_same_hold_path(tmp_path, capsys, monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("A held Panel D CLI request attempted a trial")

    monkeypatch.setattr(sbc, "_run_single_trial", forbidden)
    assert main([
        "--output", str(tmp_path), "--n-trials", "1", "--grid", "17", "--gain-status", "known",
        "--mode", "matched", "--policy", "free", "--qualify-panel-d", "--workers", "1",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["status"], result["mode"], result["free_dimension"]) == ("HOLD", "matched/free", 27)


@pytest.mark.parametrize("grid", [DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K])
def test_panel_d_checkpoint_evidence_and_grid_blocks(grid) -> None:
    prior = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=grid)
    n = prior.n_knots
    components, _, _ = _build_analytic_28d_mixture_components(
        prior.cov, prior.mean, n_knots=n, f_idx=n + IDX_BG_FIX_FRAC, b0_idx=n + IDX_B0, bimodal=False,
    )
    trial = _make_analytic_trial_record(
        trial_idx=0, theta_true=prior.mean, prior=prior,
        post_mean=prior.mean, post_cov=prior.cov, components=components,
    )
    agg = _aggregate_stage([trial], "checkpoint", prior, require_mixture=True)
    assert agg["n_trials"] == agg["denominators"]["reached_checkpoint"] == 1
    keys = {"full", "assembly11", "q_given_assembly", "q2_hpd"}
    if n == 17:
        keys |= {"common13", "extra4_given_13"}
    assert set(agg["blocks"]) == keys
    assert agg["blocks"]["q2_hpd"]["df"] == n
    cached = copy.deepcopy(trial)
    cached["checkpoint_evidence"]["belief_time_s"] = cached["checkpoint"]["now_s"] = 2399.8
    assert _aggregate_stage([cached], "checkpoint", prior, require_mixture=True)["n_trials"] == 1
    rejects = [
        {"reached_checkpoint": 1}, {"reached_checkpoint": "False"}, {"checkpoint_evidence": None},
        {"total_time_s": 2399.8},
        {"checkpoint_evidence": dict(trial["checkpoint_evidence"], tick_index=11999)},
        {"checkpoint_evidence": dict(trial["checkpoint_evidence"], t_s=2399.8)},
        {
            "checkpoint_evidence": dict(trial["checkpoint_evidence"], belief_time_s=math.nextafter(2400.0, math.inf)),
            "checkpoint": dict(trial["checkpoint"], now_s=math.nextafter(2400.0, math.inf)),
        },
    ]
    for invalid in rejects:
        agg = _aggregate_stage([{**trial, **invalid}], "checkpoint", prior, require_mixture=True)
        assert agg["n_trials"] == agg["denominators"]["reached_checkpoint"] == 0
        assert agg["denominators"]["assigned"] == agg["denominators"]["missing"] == 1

    bad_cov = components.cov_eta_batch.copy()
    bad_cov[0, 0, 0] = -1
    with pytest.raises(ValueError, match="positive semidefinite"):
        _make_analytic_trial_record(
            trial_idx=0, theta_true=prior.mean, prior=prior,
            post_mean=prior.mean, post_cov=prior.cov, components=replace(components, cov_eta_batch=bad_cov),
        )


@pytest.mark.parametrize("grid", [DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K])
def test_panel_d_early_stop_and_empty_windows_do_not_create_exact_ranks(grid) -> None:
    spec = TrialSpec(
        trial_idx=0, seed=1001, policy="free", checkpoint_s=0.2, max_horizon_s=0.4,
        dt_control_s=0.2, target_sd_w=0.15, with_ripple=False, t_grid_k=grid,
    )
    diagnostic = _run_single_trial(spec)
    assert diagnostic["role"] == "legacy_diagnostic"
    assert diagnostic["qualification_status"] == "HOLD"
    assert diagnostic["reached_checkpoint"] is True
    assert diagnostic["checkpoint_evidence"]["tick_index"] == 1
    assert diagnostic["terminal"] is None
    assert diagnostic["stop"]["visited_count"] == 0

    requested_exact = _run_single_trial(replace(spec, mode="matched"))
    assert requested_exact["reached_checkpoint"] is True
    assert requested_exact["n_windows"] == 0
    assert requested_exact["checkpoint_status"] == "MISSING_MIXTURE"
    assert requested_exact["checkpoint"] is requested_exact["terminal"] is requested_exact["stop"] is None

    early = _run_single_trial(replace(spec, mode="matched", checkpoint_s=2400.0))
    assert early["reached_checkpoint"] is early["reached_2400s"] is False
    assert early["checkpoint_evidence"] is early["checkpoint"] is early["terminal"] is None


def test_sbc_worker_forwards_trip_to_plant(monkeypatch) -> None:
    make_controller = sbc._make_controller
    advance = PriorPredictivePlant.advance
    modes = []

    def controller_with_trip(*args, **kwargs):
        controller = make_controller(*args, **kwargs)
        step = controller.step
        controller.step = lambda *args: replace(step(*args), actuator_mode="TRIP")
        return controller

    def record_mode(self, power_cmd_w, dt_s=None, actuator_mode="TRACK"):
        modes.append(actuator_mode)
        return advance(self, power_cmd_w, dt_s, actuator_mode=actuator_mode)

    monkeypatch.setattr(sbc, "_make_controller", controller_with_trip)
    monkeypatch.setattr(PriorPredictivePlant, "advance", record_mode)
    _run_single_trial(TrialSpec(0, 1001, "free", 2400.0, 0.4, 0.2, 0.15, False))
    assert modes == ["TRIP", "TRIP"]
