"""Regression tests for PR E1a (`formal/adaptive_oed/inference.py`).

Covers all 4 Astra #15 / #20 / #26 E1a components and all 5 independent-audit findings
(`P1-1`, `P1-2`, `P1-3`, `P2-1`, `P2-2`) without relying on external scratch artifacts
or Lean toolchain availability:
  1. Strict separation of internal linearized SRIF (`_R_lin`, `_rhs_lin`, `_quad_stats`)
     from published 1D-quadrature marginalized moments (`_theta_mean`, `_cov_raw`) +
     `predict_information_gain` non-mutation.
  2. Exact online predictive NIS before `_R_lin` update (`P1-2`).
  3. Full B1 (`de74dd4`) constructor kwargs & `segment_id` boundary resets (`P1-3`).
  4. `_rhs_lin` residual-gradient preservation after early-stop `relinearize(max_iters=1)` (`P2-2`).
  5. Clipping-boundary `{0.05, 0.95}` quadrature grid, exact Gaussian-mixture asymmetric
     quantiles `[q05, q50, q95]` & skewness (`B0`, `bg_fix_frac`, `Q2`, `N_ref`) converging
     to `ref_1501` (`< 0.5 mW`), while preserving `(theta_map, cov, R_factor)` API.
  6. Prior-whitened Nielsen Levenberg-Marquardt damping (`monotone_descent=True`, active-bound
     projection at `cu_rrr = 10` without pinning `R_laplace`, multi-start convergence) (`P2-1`).
  7. Strict local-support `_compute_visited_mask` closing all 4 Astra #26 §2 Gate 17 #4
     counterexamples (`4.53 K`, `279.6 K`, `20×[8.5, 9.5 K]+stray 4.5 K`, `20×137 K+stray 4.5 K`),
     plus warm top-knot straddling & sub-4.5 K grids (`P1-1`).
  8. Dimension-agnostic 17-knot (28-D) compatibility (zero hardcoded 13/24 assumptions).
"""

from __future__ import annotations

import math
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_triangular

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "python" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.contracts import ObservationLedger, PlantConfig, PlantState
from formal.adaptive_oed.inference import (
    DEFAULT_T_GRID_K,
    IDX_B0,
    IDX_BG_FIX_FRAC,
    IDX_CU_RRR,
    IDX_LN_G20,
    IDX_LN_HEATER_G,
    SIGMA_SB,
    NoiseModelConfig,
    QuadratureMixtureSummary,
    SequentialBayesianEstimator,
    WindowSummary,
    _BilinearQuadStats,
    _bivariate_lognormal_nref_moments,
    _cartridge_segment_initial_power,
    _compute_visited_mask,
    _cov_from_r,
    _evaluate_miscalibration,
    _run_1d_quadrature_from_stats,
    build_prior_from_assembly,
    predict_information_gain,
    q2_basis_weights,
    solve_map_laplace,
)
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios


def _simulate_windows(
    *,
    scenario_id: str = "dev_01_nominal",
    seed: int = 1001,
    t_init_k: float = 40.0,
    n_ticks: int = 900,
    power_fn=None,
    t_grid_k: tuple[float, ...] = DEFAULT_T_GRID_K,
    scenario_overrides: dict | None = None,
) -> tuple[list[WindowSummary], list[float], PlantConfig, NoiseModelConfig, PlantState]:
    """Generate real causal `CoupledCryoPlant` sealed windows quickly for deterministic tests."""
    scens = {s.scenario_id: s for s in make_benchmark_scenarios()}
    scen = scens[scenario_id]
    overrides = {"seed": int(seed)}
    if scenario_overrides:
        overrides.update(scenario_overrides)
    scen = replace(scen, **overrides)
    cfg = PlantConfig(dt_control_s=0.2, target_sd_w=0.15, t_init_k=float(t_init_k))
    prior = build_prior_from_assembly(cfg.assembly_prior, t_grid_k=t_grid_k)
    noise = NoiseModelConfig(target_window_span_k=cfg.target_resolution_k)
    plant = CoupledCryoPlant(scen, cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise, relin_every_windows=999)
    est.reset(cfg)

    state = plant.state()
    for step in range(n_ticks):
        evs = ledger.ingest(plant.observe(), state.now_s)
        est.update(state, evs, ledger)
        if state.done or state.t2_latest_k <= 4.6:
            break
        p_cmd = float(power_fn(state, step)) if power_fn is not None else 1.5
        state = plant.advance(p_cmd, cfg.dt_control_s)

    extra = est._builder.try_seal_windows(flush_final=True)
    all_wins = list(est.windows) + extra
    return all_wins, list(est._builder.all_t2_values), cfg, noise, state


def _make_dummy_window(
    t_lo: float,
    t_hi: float,
    *,
    idx: int = 0,
    grid: tuple[float, ...] = DEFAULT_T_GRID_K,
    in_dom: bool = True,
    phi_override: np.ndarray | None = None,
) -> WindowSummary:
    t_mid = 0.5 * (t_lo + t_hi)
    phi = phi_override if phi_override is not None else q2_basis_weights(t_mid, grid)
    return WindowSummary(
        window_idx=idx,
        t_start_s=float(idx * 10.0),
        t_end_s=float((idx + 1) * 10.0),
        t_mid_s=float(idx * 10.0 + 5.0),
        duration_s=10.0,
        n_t2=10,
        t2_start_k=t_hi,
        t2_end_k=t_lo,
        t2_mid_k=t_mid,
        tf_top_mid_k=t_mid + 0.5,
        tf_mid_k=t_mid + 0.3,
        tf_bot_mid_k=t_mid + 0.1,
        t_screen_mid_k=90.0,
        power_avg_w=1.0,
        power_var_w2=1e-4,
        power_covered_frac=1.0,
        dh_fixture_rate_w=-0.5,
        dh_stage2_rate_w=-0.5,
        dh_nom_rate_w=-1.0,
        y_obs_w=1.0,
        y_fix_w=0.5,
        y_s2_w=0.5,
        y_grad_k=0.4,
        var_fix_w2=1e-3,
        var_s2_w2=1e-3,
        var_tot_w2=1e-3,
        var_grad_k2=1e-4,
        var_corr_w2=2.25e-4,
        phi_bar=phi,
        rad_drive_w_per_m2=10.0,
        rad_frac_top=0.5,
        rad_frac_bot=0.5,
        dt_contact_k=0.1,
        t34_mid_k=t_mid,
        t12_mid_k=t_mid + 0.4,
        t23_mid_k=t_mid + 0.2,
        c_fix_nom_j_per_k=10.0,
        c_s2_cu_per_kg_j_per_k=10.0,
        c_s2_ss_nom_j_per_k=1.0,
        c_heater_nom_j_per_k=1.0,
        local_c_j_per_k=15.0,
        w_top_cap=0.5,
        w_bot_cap=0.5,
        has_fixture_sensor=True,
        has_internal_grad=True,
        in_q2_domain=in_dom,
        nominal_stage2_mass_cu_kg=0.25,
    )


def test_e1a_visited_mask_closes_all_astra26_counterexamples_and_boundaries() -> None:
    """P1-1: Zero exterior extrapolation, local `in_q2_domain` support, and warm top-knot straddling."""
    grid = DEFAULT_T_GRID_K

    # CE1: 4.53 K above 4.5 K must be False
    ce1_wins = [_make_dummy_window(4.53, 5.20, idx=0), _make_dummy_window(5.20, 6.20, idx=1)]
    ce1 = _compute_visited_mask(grid, ce1_wins, [6.20, 5.50, 5.00, 4.70, 4.53], 5.0)
    assert ce1[0] is False

    # CE2: 279.6 K below 280 K must be False
    ce2_wins = [_make_dummy_window(270.0, 279.6, idx=0), _make_dummy_window(240.0, 270.0, idx=1)]
    ce2 = _compute_visited_mask(grid, ce2_wins, [279.6, 275.0, 260.0, 240.0], 5.0)
    assert ce2[-1] is False

    # CE3a: 20 windows strictly in [8.5, 9.5 K] (positive cubic spline lobe at 4.5 K) + 1 stray 4.5 K sample
    ce3a_wins = [_make_dummy_window(8.5, 9.5, idx=k) for k in range(20)]
    ce3a = _compute_visited_mask(grid, ce3a_wins, [9.5, 9.0, 8.5, 4.5], 5.0)
    assert ce3a[0] is False

    # CE3b: 20 warm windows at 137 K with positive tail lobe + 1 stray 4.5 K sample
    phi_lobe = q2_basis_weights(137.0, grid).copy()
    phi_lobe[0] = 0.01
    ce3b_wins = [
        _make_dummy_window(135.0, 140.0, idx=k, phi_override=phi_lobe) for k in range(20)
    ]
    ce3b = _compute_visited_mask(grid, ce3b_wins, [140.0, 137.0, 135.0, 4.5], 5.0)
    assert ce3b[0] is False

    # CE6 (P2-2): warm window [282.4, 297.0 K] strictly above 280 K must NOT mark 280 K visited
    ce6_wins = [_make_dummy_window(282.4, 297.0, idx=0)]
    ce6 = _compute_visited_mask(grid, ce6_wins, [297.0, 290.0, 282.4, 280.0], 5.0)
    assert ce6[-1] is False

    # 1-knot grid safety (P2-2): must never raise IndexError
    grid_1 = (20.0,)
    win_1 = _make_dummy_window(
        19.0, 21.0, idx=0, grid=grid_1, phi_override=np.array([1.0], dtype=np.float64)
    )
    mask_1 = _compute_visited_mask(grid_1, [win_1], [21.0, 20.0, 19.0], 5.0)
    assert mask_1 == (True,)
    mask_1_miss = _compute_visited_mask(grid_1, [win_1], [25.0, 22.0], 5.0)
    assert mask_1_miss == (False,)

    # Positive control: warm window straddling 280 K (span = 13 K <= 0.5 * 40 K = 20 K) + cold reached
    warm_straddle = [
        _make_dummy_window(270.4, 283.4, idx=0),
        _make_dummy_window(4.50, 5.30, idx=1),
    ]
    pos = _compute_visited_mask(grid, warm_straddle, [285.0, 280.0, 270.4, 5.30, 4.50], 5.0)
    assert pos[0] is True
    assert pos[-1] is True

    # Sub-4.5 K grid readiness: reaching 3.647 K visits 3.8 K and 4.5 K, NOT 3.2 K
    grid_sub = (3.2, 3.8, 4.5, 6.0, 8.0, 11.0, 15.0, 22.0, 32.0, 48.0, 70.0, 110.0, 160.0, 220.0, 280.0)
    ts_sub = list(np.geomspace(297.0, 3.647, 400))
    wins_sub = []
    for k in range(0, len(ts_sub) - 4, 4):
        seg = ts_sub[k : k + 5]
        ta, tb = float(seg[0]), float(seg[-1])
        phi = np.mean([q2_basis_weights(tv, grid_sub) for tv in seg], axis=0)
        wins_sub.append(
            _make_dummy_window(
                min(ta, tb),
                max(ta, tb),
                idx=k // 4,
                grid=grid_sub,
                in_dom=min(ta, tb) >= grid_sub[0] - 0.10,
                phi_override=phi,
            )
        )
    sub_mask = _compute_visited_mask(grid_sub, wins_sub, ts_sub, 5.0)
    assert sub_mask[0] is False  # 3.2 K unreached
    assert sub_mask[1] is True   # 3.8 K reached
    assert sub_mask[2] is True   # 4.5 K reached


def test_e1a_srif_quadrature_separation_and_eig_isolation() -> None:
    """Component 1: Online `_R_lin` stays strictly separated from 1D quadrature and EIG does not mutate it."""
    wins, t2_vals, cfg, noise, last_state = _simulate_windows(
        scenario_id="dev_01_nominal",
        seed=1001,
        t_init_k=75.0,
        n_ticks=1400,
        power_fn=lambda st, _: 2.0 if st.t2_latest_k > 15.0 else 0.6,
    )
    assert len(wins) >= 12
    prior = build_prior_from_assembly(cfg.assembly_prior)

    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise, relin_every_windows=999)
    est._windows = list(wins[:-4])
    est._builder._t2_vals = list(t2_vals)
    est.relinearize(now_s=wins[-5].t_end_s)

    # Apply 4 additional windows online WITHOUT relinearization
    for w in wins[-4:]:
        est._apply_window_online(w)

    batch = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=noise,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=100,
        theta_init=est._theta_lin,
        grid_profile="online",
    )

    # Online marginalized posterior matches exact batch closely (zero tangent collapse)
    b0_idx = prior.n_knots + IDX_B0
    online_b0_sd = math.sqrt(float(est.raw_posterior_cov[b0_idx, b0_idx]))
    batch_b0_sd = math.sqrt(float(batch.cov[b0_idx, b0_idx]))
    laplace_b0_sd = math.sqrt(float(_cov_from_r(est._R_lin)[b0_idx, b0_idx]))
    assert abs(online_b0_sd - batch_b0_sd) < 5e-3
    assert online_b0_sd >= laplace_b0_sd - 1e-6

    # predict_information_gain must NOT mutate _R_lin, _rhs_lin, or _quad_stats
    r_lin_before = est._R_lin.copy()
    rhs_lin_before = est._rhs_lin.copy()
    h_full_before = est._quad_stats.H_full.copy()
    eig = predict_information_gain(
        est.snapshot(),
        1.5,
        40.0,
        last_state,
        posterior_cov=est.posterior_cov,
        posterior_mean=est.posterior_mean,
        config=cfg,
        prior=prior,
        noise_params=noise,
    )
    assert math.isfinite(eig.sd_reduction_rms_w)
    assert np.array_equal(r_lin_before, est._R_lin)
    assert np.array_equal(rhs_lin_before, est._rhs_lin)
    assert np.array_equal(h_full_before, est._quad_stats.H_full)


def test_e1a_online_predictive_nis_does_not_explode_pre_relin() -> None:
    """P1-2: Pre-relin online NIS uses predictive innovation (NOT frozen `_theta_lin` raw `z_k^2`)."""
    wins, _, cfg, noise, _ = _simulate_windows(
        scenario_id="dev_08_elevated_bg",
        seed=3001,
        t_init_k=55.0,
        n_ticks=650,
        power_fn=lambda st, _: 2.5 if st.t2_latest_k > 20.0 else 0.8,
    )
    assert len(wins) >= 12
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise, relin_every_windows=999)

    max_nis = 0.0
    for w in wins[:12]:
        est._apply_window_online(w)
        if len(est._nis_history) >= 3:
            rn = min(len(est._nis_history), 16)
            roll = float(np.mean(est._nis_history[-rn:]))
            nis_val, _, _, _, _ = _evaluate_miscalibration(
                np.sqrt(np.asarray(est._nis_history, dtype=np.float64)),
                np.asarray(est._raw_resids, dtype=np.float64),
                np.asarray(est._var_totals, dtype=np.float64),
                len(est._nis_history),
                roll,
            )
            max_nis = max(max_nis, nis_val)

    # Pre-fix frozen-linearization bug inflated online NIS to > 100..1,749; predictive NIS stays O(1)
    assert math.isfinite(max_nis)
    assert max_nis < 10.0


def test_e1a_b1_multisegment_kwargs_and_segment_resets_match_batch() -> None:
    """P1-3: All 4 B1 constructor kwargs & `segment_id` boundary resets work identically in batch & online."""
    wins, t2_vals, cfg, noise, _ = _simulate_windows(
        scenario_id="dev_01_nominal",
        seed=1001,
        t_init_k=50.0,
        n_ticks=700,
        power_fn=lambda st, _: 3.0 if st.t2_latest_k > 25.0 else 1.0,
    )
    assert len(wins) >= 12
    assert wins[0].segment_id == 0 and _cartridge_segment_initial_power(wins[0]) > noise.power_noise_w
    split = len(wins) // 2
    seg_wins: list[WindowSummary] = []
    for idx, w in enumerate(wins):
        if idx >= split:
            seg_wins.append(
                replace(
                    w,
                    segment_id=1,
                    gap_power_w=None if idx == split else w.gap_power_w,
                    gap_profile=None if idx == split else w.gap_profile,
                )
            )
        else:
            seg_wins.append(w)

    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(
        cfg,
        prior=prior,
        noise=noise,
        relin_every_windows=999,
        declared_power_channels=("P_a", "P_b"),
        exclude_intervals=((100.0, 110.0),),
        power_max_gap_s=8.0,
        power_max_gap_by_channel={"P_a": 4.0, "P_b": 4.0},
    )
    assert est._declared_power_channels == ("P_a", "P_b")
    assert est._exclude_intervals == ((100.0, 110.0),)
    assert est._power_max_gap_s == 8.0
    assert est._power_max_gap_by_channel == {"power_a": 4.0, "power_b": 4.0}

    est._builder._t2_vals = list(t2_vals)
    for idx, w in enumerate(seg_wins):
        est._apply_window_online(w)
        if idx == split - 1:
            est.relinearize(now_s=w.t_end_s)

    # Compare both implementations at the same starting point for the
    # nonlinear solve. The independent at-prior SRIF comparison follows below.
    theta_init = est._theta_lin_post.copy()
    max_iters = 12
    est.relinearize(now_s=seg_wins[-1].t_end_s, compute_mixture_summary=True, max_iters=max_iters)
    batch = solve_map_laplace(
        windows=seg_wins,
        prior=prior,
        noise=noise,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=seg_wins[-1].t_end_s,
        unique_conversions=100,
        theta_init=theta_init,
        max_iters=max_iters,
        grid_profile="freeze",
        compute_mixture_summary=True,
    )
    np.testing.assert_allclose(est.posterior_mean, batch.theta_map, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(est.raw_posterior_cov, batch.cov, rtol=0.0, atol=1e-9)
    assert abs(est.snapshot().nis_chi2 - batch.nis_chi2) < 1e-9

    # Online multi-segment parity WITHOUT any relinearize() call (direct linear-SRIF + 1D-quad match)
    est_no_relin = SequentialBayesianEstimator(
        cfg,
        prior=prior,
        noise=noise,
        relin_every_windows=999,
        declared_power_channels=("P_a", "P_b"),
        exclude_intervals=((100.0, 110.0),),
        power_max_gap_s=8.0,
        power_max_gap_by_channel={"P_a": 4.0, "P_b": 4.0},
    )
    est_no_relin._builder._t2_vals = list(t2_vals)
    for w in seg_wins:
        est_no_relin._apply_window_online(w)
    assert est_no_relin._relin_count == 0
    batch_at_prior = solve_map_laplace(
        windows=seg_wins,
        prior=prior,
        noise=noise,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=seg_wins[-1].t_end_s,
        unique_conversions=100,
        theta_init=prior.mean.copy(),
        max_iters=0,
        grid_profile="online",
    )
    assert batch_at_prior._quad_stats is not None
    assert float(np.max(np.abs(est_no_relin._quad_stats.H_full - batch_at_prior._quad_stats.H_full))) < 1e-9
    assert float(np.max(np.abs(est_no_relin._quad_stats.b_full - batch_at_prior._quad_stats.b_full))) < 1e-9
    assert float(np.max(np.abs(est_no_relin.posterior_mean - batch_at_prior.theta_map))) < 1e-9
    assert float(np.max(np.abs(est_no_relin.raw_posterior_cov - batch_at_prior.cov))) < 1e-9


def test_e1a_quadrature_nonfinite_inputs_fail_closed_without_warnings() -> None:
    """P2-1: Non-finite `stats`/`theta_lin`/`cov_laplace` or `f_lap_var <= 0` fail closed cleanly."""
    cfg = PlantConfig(dt_control_s=0.2, target_sd_w=0.15)
    prior = build_prior_from_assembly(cfg.assembly_prior)
    dim = prior.dim
    f_idx = prior.n_knots + IDX_BG_FIX_FRAC
    base_stats = _BilinearQuadStats(
        H_full=(prior.R_prior.T @ prior.R_prior).copy(),
        b_full=np.zeros(dim, dtype=np.float64),
        v_ag_full=np.zeros(dim, dtype=np.float64),
        r0_r0=0.0,
        g2=1.0,
        g_r0=0.0,
    )
    base_theta = prior.mean.copy()
    base_cov = prior.cov.copy()

    bad_cases: list[tuple[_BilinearQuadStats, np.ndarray, np.ndarray]] = []
    for bad_g2 in (float("nan"), float("inf"), float("-inf")):
        st = base_stats.copy()
        st.g2 = bad_g2
        bad_cases.append((st, base_theta.copy(), base_cov.copy()))

    st_nan_h = base_stats.copy()
    st_nan_h.H_full[0, 0] = float("nan")
    bad_cases.append((st_nan_h, base_theta.copy(), base_cov.copy()))

    th_nan = base_theta.copy()
    th_nan[f_idx] = float("nan")
    bad_cases.append((base_stats, th_nan, base_cov.copy()))

    for bad_fvar in (float("nan"), float("inf"), 0.0, -1.0):
        cov_bad = base_cov.copy()
        cov_bad[f_idx, f_idx] = bad_fvar
        bad_cases.append((base_stats, base_theta.copy(), cov_bad))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for st_c, th_c, cov_c in bad_cases:
            th_out, cov_out, r_out, applied, summ = _run_1d_quadrature_from_stats(
                stats=st_c,
                theta_lin=th_c,
                cov_laplace=cov_c,
                prior=prior,
                grid_profile="online",
                compute_mixture_summary=True,
            )
            assert applied is False
            assert summ is None
            assert r_out.shape == (dim, dim) and float(np.max(np.abs(r_out))) == 0.0
            assert np.array_equal(th_out, th_c, equal_nan=True)
            assert np.array_equal(cov_out, cov_c, equal_nan=True)
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns, f"Unexpected RuntimeWarnings: {runtime_warns}"


def test_e1a_rhs_lin_preserves_nonzero_gradient_on_early_stop() -> None:
    """P2-2: `_rhs_lin` after early-stop `relinearize(max_iters=1)` retains `R_lin^{-T} b_full`."""
    wins, t2_vals, cfg, noise, _ = _simulate_windows(
        scenario_id="dev_08_elevated_bg",
        seed=3001,
        t_init_k=50.0,
        n_ticks=550,
    )
    assert len(wins) >= 8
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise, relin_every_windows=999)
    est._windows = list(wins)
    est._builder._t2_vals = list(t2_vals)
    est.relinearize(now_s=wins[-1].t_end_s, max_iters=1)

    d_exact = np.linalg.solve(est._quad_stats.H_full, est._quad_stats.b_full)
    d_rlin = solve_triangular(est._R_lin, est._rhs_lin, lower=False) - (
        est._theta_lin - prior.mean
    )
    assert float(np.linalg.norm(d_exact - d_rlin)) < 1e-10


def test_e1a_nielsen_lm_monotone_active_bound_and_no_cu_rrr_pinning() -> None:
    """P2-1 / Component 3: Prior-whitened Nielsen LM is monotone, handles `cu_rrr=10` active bound cleanly."""
    # Scale measured internal gradient to emulate low-RRR copper (< 10) hitting the active lower bound
    wins_base, t2_vals, cfg, noise, _ = _simulate_windows(
        scenario_id="dev_01_nominal",
        seed=2026,
        t_init_k=65.0,
        n_ticks=1200,
        power_fn=lambda st, _: 3.0 if st.t2_latest_k > 18.0 else 1.0,
    )
    assert len(wins_base) >= 10
    # Emulate low-RRR copper (< 10): residual impurity scattering selectively raises cold T < 35 K gradient
    wins = [
        replace(w, y_grad_k=float(w.y_grad_k) * (8.0 if w.t12_mid_k < 35.0 else 1.0))
        for w in wins_base
    ]
    prior = build_prior_from_assembly(cfg.assembly_prior)
    res_nom = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=noise,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=100,
        theta_init=prior.mean.copy(),
        max_iters=20,
    )
    assert res_nom.monotone_descent is True
    assert res_nom.R_lin_factor is not None
    rrr_idx = prior.n_knots + IDX_CU_RRR
    assert res_nom.theta_mode is not None
    assert float(res_nom.theta_mode[rrr_idx]) <= 10.0 + 1e-6
    # Stock copper_conductivity_and_drrr preserved: no D^2-pinning collapse of cu_rrr SD
    rrr_sd = math.sqrt(float(res_nom.cov[rrr_idx, rrr_idx]))
    assert rrr_sd > 10.0

    # Perturbed starts (extreme_high_G & boundary_pinned) on nominal windows converge monotonically to same MAP
    res_clean = solve_map_laplace(
        windows=wins_base,
        prior=prior,
        noise=noise,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins_base[-1].t_end_s,
        unique_conversions=100,
        theta_init=prior.mean.copy(),
        max_iters=20,
    )
    assert res_clean.monotone_descent is True
    assert res_clean.nis_chi2 < 5.0
    for name, mut in (
        ("extreme_high_G", {IDX_LN_G20: 3.5, IDX_LN_HEATER_G: 3.5}),
        ("boundary_pinned", {IDX_BG_FIX_FRAC: 0.05, IDX_CU_RRR: 10.0, IDX_B0: 1.5}),
    ):
        th0 = prior.mean.copy()
        for off, val in mut.items():
            th0[prior.n_knots + off] = val
        res_p = solve_map_laplace(
            windows=wins_base,
            prior=prior,
            noise=noise,
            t2_samples_k=t2_vals,
            target_resolution_k=cfg.target_resolution_k,
            now_s=wins_base[-1].t_end_s,
            unique_conversions=100,
            theta_init=th0,
            max_iters=30,
        )
        assert res_p.monotone_descent is True, f"{name} broke monotone descent"
        assert res_p.theta_mode is not None and res_clean.theta_mode is not None
        whitened_diff = float(np.linalg.norm(prior.R_prior @ (res_p.theta_mode - res_clean.theta_mode)))
        assert whitened_diff < 5e-3, f"{name} converged to different mode (whitened diff={whitened_diff})"
        assert float(np.max(np.abs(res_p.theta_mode[:13] - res_clean.theta_mode[:13]))) < 5e-3


def test_e1a_asymmetric_quantiles_clip_knots_convergence_and_api_compat() -> None:
    """Component 2: `{0.05, 0.95}` clip knots, `< 0.5 mW` freeze vs `ref_1501`, and backward API parity."""
    wins, t2_vals, cfg, noise, _ = _simulate_windows(
        scenario_id="dev_08_elevated_bg",
        seed=3001,
        t_init_k=70.0,
        n_ticks=1400,
        power_fn=lambda st, _: 2.0 if st.t2_latest_k > 15.0 else 0.5,
    )
    assert len(wins) >= 10
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise, relin_every_windows=999)
    est._windows = list(wins)
    est._builder._t2_vals = list(t2_vals)
    est._now_s = wins[-1].t_end_s

    summ_fr = est.freeze_summary(t_screen_ref_k=95.0, grid_profile="freeze", relinearize_first=True)
    summ_ref = est.freeze_summary(t_screen_ref_k=95.0, grid_profile="ref_1501", relinearize_first=False)
    assert isinstance(summ_fr, QuadratureMixtureSummary)
    assert isinstance(summ_ref, QuadratureMixtureSummary)
    assert summ_fr.includes_clip_knots is True
    assert summ_fr.n_ref_knots is not None and len(summ_fr.n_ref_knots) == prior.n_knots
    assert summ_fr.b0.q05 <= summ_fr.b0.q50 <= summ_fr.b0.q95
    assert summ_fr.bg_fix_frac.q05 <= summ_fr.bg_fix_frac.q50 <= summ_fr.bg_fix_frac.q95

    # Freeze grid converges to 1,501-node reference well under 0.5 mW across B0, Q2, and N_ref
    b0_err_mw = 1e3 * max(
        abs(summ_fr.b0.q05 - summ_ref.b0.q05),
        abs(summ_fr.b0.q50 - summ_ref.b0.q50),
        abs(summ_fr.b0.q95 - summ_ref.b0.q95),
    )
    q2_err_mw = 1e3 * max(
        max(abs(a.q05 - b.q05), abs(a.q50 - b.q50), abs(a.q95 - b.q95))
        for a, b in zip(summ_fr.q2_knots, summ_ref.q2_knots)
    )
    assert summ_ref.n_ref_knots is not None and len(summ_ref.n_ref_knots) == prior.n_knots
    nref_err_mw = 1e3 * max(
        max(abs(a.q05 - b.q05), abs(a.q50 - b.q50), abs(a.q95 - b.q95), abs(a.mean - b.mean))
        for a, b in zip(summ_fr.n_ref_knots, summ_ref.n_ref_knots)
    )
    assert b0_err_mw < 0.5
    assert q2_err_mw < 0.5
    assert nref_err_mw < 0.5

    # Backward API parity: retrospective_map preserves theta_map, cov, R_factor matching mixture mean/SD
    mres = est.retrospective_map(now_s=wins[-1].t_end_s, t_screen_ref_k=95.0, grid_profile="freeze")
    assert mres.mixture_summary is not None
    b0_idx = prior.n_knots + IDX_B0
    assert abs(float(mres.theta_map[b0_idx]) - mres.mixture_summary.b0.mean) < 1e-12
    assert abs(math.sqrt(float(mres.cov[b0_idx, b0_idx])) - mres.mixture_summary.b0.sd) < 1e-12


def test_e1a_dimension_agnostic_17knot_28d_compatibility() -> None:
    """Verify zero hardcoded 13/24 assumptions for future E1b 17-knot (28-D) spline grids."""
    t_grid_17 = tuple(sorted([*DEFAULT_T_GRID_K, 56.0, 88.0, 137.0, 202.0]))
    wins, t2_vals, cfg, noise, _ = _simulate_windows(
        scenario_id="dev_01_nominal",
        seed=1001,
        t_init_k=45.0,
        n_ticks=500,
        t_grid_k=t_grid_17,
    )
    assert len(wins) >= 8
    prior17 = build_prior_from_assembly(cfg.assembly_prior, t_grid_k=t_grid_17)
    assert prior17.n_knots == 17 and prior17.dim == 28

    est = SequentialBayesianEstimator(cfg, prior=prior17, noise=noise, relin_every_windows=999)
    est._windows = list(wins[:-2])
    est._builder._t2_vals = list(t2_vals)
    est.relinearize(now_s=wins[-3].t_end_s)
    for w in wins[-2:]:
        est._apply_window_online(w)
    summ = est.freeze_summary(t_screen_ref_k=90.0, grid_profile="freeze", relinearize_first=True)
    assert summ is not None
    assert len(summ.q2_knots) == 17
    assert est.posterior_mean.shape == (28,)
    assert est.posterior_cov.shape == (28, 28)
    assert np.all(np.isfinite(est.posterior_mean))
    assert np.all(np.isfinite(est.posterior_cov))
    eigvals = np.linalg.eigvalsh(0.5 * (est.posterior_cov + est.posterior_cov.T))
    assert float(np.min(eigvals)) > 0.0


def test_e1a_a8a_retrospective_map_idempotence_and_fail_closed_now_s() -> None:
    """A8a+E1a seam: `retrospective_map` deepcopy idempotence and fail-closed `now_s` checks."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    sc = replace(scenarios["dev_01_nominal"], seed=1001)
    cfg = PlantConfig(t_init_k=75.0)
    plant = CoupledCryoPlant(sc, cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator()
    est.reset(cfg)

    for k in range(215):
        st = plant.state()
        evs = plant.observe()
        fresh = ledger.ingest(evs, st.now_s)
        est.update(st, fresh, ledger)
        if k < 214:
            plant.advance(2.0, 0.2)

    assert abs(est._now_s - 42.8) < 1e-6

    # (a) Idempotence via A8a deepcopy: two calls return identical window counts & bit-exact Q2
    r1 = est.retrospective_map()
    r2 = est.retrospective_map()
    assert r1.n_windows == 4
    assert r2.n_windows == r1.n_windows
    assert float(np.max(np.abs(r1.theta_map[:13] - r2.theta_map[:13]))) == 0.0

    # (b) Fail-closed causal `now_s`: backdated, non-finite, and bool values MUST raise ValueError
    for bad_now in (18.0, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            est.retrospective_map(now_s=bad_now)
        with pytest.raises(ValueError):
            est.relinearize(now_s=bad_now)
        with pytest.raises(ValueError):
            est.freeze_summary(now_s=bad_now)


def test_e1a_nref_marginal_propagates_nonlinear_lognormal_radiation() -> None:
    """@codex P2: `N_ref` integrates nonlinear `exp(ln_rad)` (mean shift ~47.2 vs 36.9 mW, skewness, quantiles)."""
    from scipy.optimize import brentq
    from scipy.special import ndtr

    t_scr = 95.0
    t_cold = 4.5
    rad_coeff = SIGMA_SB * (t_scr**4 - t_cold**4)
    mu_z_val = math.log(0.008)
    sd_z_val = 0.70
    var_z_val = sd_z_val**2
    mu_x_val = 2.000
    sd_x_val = 0.020
    var_x_val = sd_x_val**2

    # Uncorrelated exact @codex benchmark: stock 0.008 m^2, log-SD = 0.70, T_scr = 95 K, 4.5 K knot
    mom = _bivariate_lognormal_nref_moments(
        weights=np.array([1.0]),
        mu_x=np.array([mu_x_val]),
        var_x=np.array([var_x_val]),
        mu_z=np.array([mu_z_val]),
        var_z=np.array([var_z_val]),
        cov_xz=np.array([0.0]),
        rad_coeff=rad_coeff,
    )
    # Radiative mean shift is ~47.206 mW (NOT naive plugin 36.948 mW)
    rad_mean_mw = (mu_x_val - mom.mean) * 1e3
    naive_rad_mw = 0.008 * rad_coeff * 1e3
    expected_rad_mw = 0.008 * math.exp(0.5 * var_z_val) * rad_coeff * 1e3
    assert abs(naive_rad_mw - 36.948) < 0.02
    assert abs(expected_rad_mw - 47.206) < 0.02
    assert abs(rad_mean_mw - expected_rad_mw) < 1e-9
    # Strong lognormal radiative tail creates left-skewed N_ref (q50 > mean, skewness < 0)
    assert mom.q05 < mom.q50 < mom.q95
    assert mom.q50 > mom.mean
    assert mom.skewness < -0.5

    # Correlated 2-component mixture verified against independent 4001-pt reference 2D quadrature
    w_mix = np.array([0.35, 0.65], dtype=np.float64)
    mx_mix = np.array([1.95, 2.05], dtype=np.float64)
    vx_mix = np.array([0.018**2, 0.024**2], dtype=np.float64)
    mz_mix = np.array([math.log(0.0075), math.log(0.0085)], dtype=np.float64)
    vz_mix = np.array([0.65**2, 0.75**2], dtype=np.float64)
    cxz_mix = np.array([-0.30 * 0.018 * 0.65, 0.25 * 0.024 * 0.75], dtype=np.float64)
    mom_corr = _bivariate_lognormal_nref_moments(
        w_mix, mx_mix, vx_mix, mz_mix, vz_mix, cxz_mix, rad_coeff
    )

    u_ref = np.linspace(-7.5, 7.5, 4001, dtype=np.float64)
    w_u = np.exp(-0.5 * u_ref * u_ref)
    w_u /= float(np.sum(w_u))
    sz_mix = np.sqrt(vz_mix)
    beta_mix = cxz_mix / vz_mix
    csd_mix = np.sqrt(np.maximum(vx_mix - cxz_mix * beta_mix, 1e-18))
    m_ref = (
        mx_mix[:, None]
        + (beta_mix * sz_mix)[:, None] * u_ref[None, :]
        - rad_coeff * np.exp(mz_mix[:, None] + sz_mix[:, None] * u_ref[None, :])
    )
    w_ref = (w_mix[:, None] * w_u[None, :]).ravel()
    m_flat = m_ref.ravel()
    s_flat = np.broadcast_to(csd_mix[:, None], m_ref.shape).ravel()
    mu_ref = float(np.dot(w_ref, m_flat))
    dm_ref = m_flat - mu_ref
    var_ref = float(np.dot(w_ref, dm_ref * dm_ref + s_flat * s_flat))
    m3_ref = float(np.dot(w_ref, dm_ref**3 + 3.0 * dm_ref * (s_flat * s_flat)))
    q_ref = [
        float(
            brentq(
                lambda x, pt=p: float(np.dot(w_ref, ndtr((x - m_flat) / s_flat))) - pt,
                -5.0,
                5.0,
                xtol=1e-11,
            )
        )
        for p in (0.05, 0.50, 0.95)
    ]
    assert abs(mom_corr.mean - mu_ref) < 1e-9
    assert abs(mom_corr.sd - math.sqrt(var_ref)) < 1e-9
    assert abs(mom_corr.third_central_moment - m3_ref) < 1e-9
    assert abs(mom_corr.q05 - q_ref[0]) < 1e-5
    assert abs(mom_corr.q50 - q_ref[1]) < 1e-5
    assert abs(mom_corr.q95 - q_ref[2]) < 1e-5

    # Degenerate regimes: sd_z == 0 and rad_coeff == 0 collapse cleanly to exact Gaussian
    mom_z0 = _bivariate_lognormal_nref_moments(
        np.array([1.0]), np.array([2.0]), np.array([0.02**2]),
        np.array([mu_z_val]), np.array([0.0]), np.array([0.0]), rad_coeff,
    )
    assert abs(mom_z0.mean - (2.0 - 0.008 * rad_coeff)) < 1e-12
    assert abs(mom_z0.sd - 0.02) < 1e-12
    assert abs(mom_z0.skewness) < 1e-12

    mom_r0 = _bivariate_lognormal_nref_moments(
        np.array([1.0]), np.array([2.0]), np.array([0.02**2]),
        np.array([mu_z_val]), np.array([var_z_val]), np.array([0.0]), 0.0,
    )
    assert abs(mom_r0.mean - 2.0) < 1e-12
    assert abs(mom_r0.sd - 0.02) < 1e-12
    assert abs(mom_r0.skewness) < 1e-12

    # Degenerate cond_sd == 0 (pure lognormal radiation, zero X variance) is exact to machine precision
    mom_x0 = _bivariate_lognormal_nref_moments(
        np.array([1.0]), np.array([2.0]), np.array([0.0]),
        np.array([mu_z_val]), np.array([var_z_val]), np.array([0.0]), rad_coeff,
    )
    from scipy.integrate import quad
    from scipy.special import ndtri
    assert abs(mom_x0.mean - (2.0 - expected_rad_mw * 1e-3)) < 1e-12
    assert abs(mom_x0.q05 - (2.0 - rad_coeff * math.exp(mu_z_val + sd_z_val * float(ndtri(0.95))))) < 1e-10
    assert abs(mom_x0.q50 - (2.0 - rad_coeff * math.exp(mu_z_val))) < 1e-10
    assert abs(mom_x0.q95 - (2.0 - rad_coeff * math.exp(mu_z_val + sd_z_val * float(ndtri(0.05))))) < 1e-10

    # @codex narrow-variance counterexample: sd_x = 0.001 W -> q05 == 1.88313275 W within < 1e-6 W
    mom_narrow = _bivariate_lognormal_nref_moments(
        np.array([1.0]), np.array([2.0]), np.array([0.001**2]),
        np.array([mu_z_val]), np.array([var_z_val]), np.array([0.0]), rad_coeff,
    )
    assert abs(mom_narrow.q05 - 1.88313275) < 1e-6

    # Narrow-variance & extreme-correlation matrix against independent scipy.integrate.quad oracle (< 1e-5 W)
    for sd_x_c in (1e-5, 1e-3, 1e-2):
        vx_c = sd_x_c**2
        for rho_c in (-0.95, 0.0, 0.95):
            cxz_c = rho_c * sd_x_c * sd_z_val
            mom_c = _bivariate_lognormal_nref_moments(
                np.array([1.0]), np.array([2.0]), np.array([vx_c]),
                np.array([mu_z_val]), np.array([var_z_val]), np.array([cxz_c]), rad_coeff,
            )
            gamma_c = cxz_c / vx_c
            s_zx_c = math.sqrt(max(var_z_val - cxz_c * gamma_c, 0.0))

            def _oracle_cdf(y: float, _sx=sd_x_c, _g=gamma_c, _szx=s_zx_c) -> float:
                def _integ(u: float) -> float:
                    xv = 2.0 + _sx * u
                    mu_zx = mu_z_val + (_g * _sx) * u
                    phi = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
                    pv = 1.0 if xv <= y else float(ndtr((mu_zx - math.log((xv - y) / rad_coeff)) / _szx))
                    return phi * pv

                u_cut = (y - 2.0) / _sx
                pts = [u_cut] if -10.0 < u_cut < 10.0 else None
                val, _ = quad(_integ, -10.0, 10.0, points=pts, epsabs=1e-11, epsrel=1e-11, limit=200)
                return float(val)

            for p_tgt, q_got in ((0.05, mom_c.q05), (0.50, mom_c.q50), (0.95, mom_c.q95)):
                q_or = float(brentq(lambda y, pt=p_tgt: _oracle_cdf(y) - pt, 0.0, 3.0, xtol=1e-11))
                assert abs(q_got - q_or) < 1e-5, (
                    f"sd_x={sd_x_c}, rho={rho_c}, p={p_tgt}: got={q_got}, oracle={q_or}"
                )
