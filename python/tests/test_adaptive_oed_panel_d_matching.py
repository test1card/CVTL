"""Regression suite for Panel D exact matching fixes (`inference.py` + `sbc_coupled.py`).

Uses strictly open Panel A seeds (`20260801..20260899`) and synthetic unit checks.
Never touches sealed confirmation seeds (`810000+`, `820000+`, `20261001+`, or physical `C2`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.contracts import (
    AssemblyPriorSpec,
    BenchmarkScenario,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.inference import (
    B2A_NAT17_MID_T_GRID_K,
    DEFAULT_T_GRID_K,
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
    _evaluate_snapshot_sbc,
    _f_bg_trapezoidal_cdf,
    _f_bg_trapezoidal_cdf_and_z,
    _neg_b0_fixture_taper,
    build_matched_sbc_configs,
    draw_prior_theta_matched,
    evaluate_mixture_sbc_diagnostics,
    relinearize_matched_estimator,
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
def test_seed_20260806_no_cu_rrr_laplace_explosion(grid: tuple[float, ...]) -> None:
    """Open seed 20260806 (raw draw #0 has cu_rrr=5.225<10) is rejected cleanly with O(1) D^2/df."""
    _cfg, draw, est, _plant, t_end = _run_short_matched_trajectory(
        grid=grid, seed=20260806, horizon_s=1200.0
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
        hpd_seed=20260806,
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
def test_seed_20260814_negative_b0_energy_ledger_under_1uW(grid: tuple[float, ...]) -> None:
    """Open seed 20260814 (B0=-0.490 W) must keep Nodes 0-3 above 2.02 K and ledger <= 1.0 uW."""
    assert _neg_b0_fixture_taper(3.5) == 1.0
    assert _neg_b0_fixture_taper(4.5) == 1.0
    assert _neg_b0_fixture_taper(280.0) == 1.0
    assert _neg_b0_fixture_taper(2.3) == 0.0
    assert 0.0 < _neg_b0_fixture_taper(2.9) < 1.0

    cfg, prior, noise = build_matched_sbc_configs(t_grid_k=grid, max_horizon_s=3600.0)
    draw, obs_seed = draw_prior_theta_matched(prior, 20260814)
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
        hpd_seed=20260814,
    )
    assert snap.nis_chi2 < 2.5, f"Expected NIS < 2.5 on 20260814, got {snap.nis_chi2:.3f}"
    assert diag["maha_full_mix_d2"] < 100.0, (
        f"Expected maha_full_mix_d2 < 100 on 20260814, got {diag['maha_full_mix_d2']:.2f}"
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
        grid=grid, seed=20260801, horizon_s=900.0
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
        hpd_seed=20260801,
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
    """bg_fix_frac outside [0.05, 0.95] is accepted (TV=0 with forward clip) and not flagged."""
    prior13 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=DEFAULT_T_GRID_K)
    prior17 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=B2A_NAT17_MID_T_GRID_K)
    f_idx13 = prior13.n_knots + IDX_BG_FIX_FRAC

    # Confirm split-RNG assembly parity across 13 vs 17 on open seed 20260801
    d13, obs13 = draw_prior_theta_matched(prior13, 20260801)
    d17, obs17 = draw_prior_theta_matched(prior17, 20260801)
    assert obs13 == obs17
    assert np.array_equal(d13.theta_true[13:], d17.theta_true[17:])

    # Search small synthetic prior with wide bg_fix_frac SD so raw draw exits [0.05, 0.95] deterministically
    wide_ap = AssemblyPriorSpec(bg_fix_frac_sd=0.40)
    wide_prior = build_prior_from_assembly(wide_ap, t_grid_k=DEFAULT_T_GRID_K)
    found_out_of_box = False
    for s in range(20260801, 20260840):
        rec, _ = draw_prior_theta_matched(wide_prior, s)
        raw_f = float(rec.theta_true[f_idx13])
        if raw_f < 0.05 or raw_f > 0.95:
            found_out_of_box = True
            assert "bg_fix_frac" not in rec.clipped_fields
            assert rec.any_physical_clipped is False
            assert rec.bg_fix_frac == pytest.approx(float(np.clip(raw_f, 0.05, 0.95)))
            break
    assert found_out_of_box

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
        scenario_id="lin_q2", split="dev", seed=20260801, origin="test_only"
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
