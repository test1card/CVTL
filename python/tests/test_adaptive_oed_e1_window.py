"""Targeted regression suite for E1-window (`M3_joint_2x2` + `E1a` + Astra #31 closures).

Covers:
1. Exact trapezoidal contact quadrature weights, opposite-sign contact cancellation,
   and strict SPD under `corr_residual_w = 0.0` and `100x` contact conductance.
2. Exact Cholesky channel-order invariance (`fix_then_s2` vs `s2_then_fix` <= 1e-11).
3. Exact 4-state boundary-anchored trapezoidal OU Kalman whitener equivalence to dense
   batch `L_joint` Cholesky (`Astra #31 P1.2`).
4. Joint `L_fs^-1 g_nl_comb` whitening convergence vs `ref_1501` (`< 0.5 mW`) plus
   negative control vs uncoupled 1D whitening (`use_joint_gnl_whitening=False`).
5. Online vs batch parity BEFORE `relinearize()` (`Astra #31 P1.1`), zero post-relin
   SRIF collapse, and strict separation of full-joint `I + G P G^T` predictive NIS vs
   post-fit residuals (`Astra #31 Item 4`).
6. Strict fail-closed causal `now_s` guard on `retrospective_map`/`relinearize`/`freeze_summary`
   (`806be2c` contract: refuses backdated/non-finite/bool `now_s` with `ValueError`) +
   `A8a` `deepcopy` idempotence (`Astra #31 Item 3`).
7. Trial-5 box-bound (`cu_rrr < 10.0`) LM monotone convergence to the same solution
   from two distinct starting points.
8. Positive control: `+0.25 W` unmodeled fixture OOD anomaly caught by `NIS_full >= 2.2`
   and `nis_fix > 3.0`, with strictly Watts-only `nis_r_channels`.
9. Zero false alarms (`NIS_full < 2.2`, `miscalibration_flag=False`) across all 5 clean
   open `dev` scenarios (`dev_01/02/03/06/08`).
10. Full `B1` multi-segment compatibility (`segment_id` resets on 4-state whitener and
    cartridge state, cross-segment OU/corr zeroing, and empty segment-0 `P1-2` inflation).
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_triangular

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from formal.adaptive_oed.contracts import (
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.inference import (
    DEFAULT_Q2_PRIOR_MEAN_W,
    DEFAULT_T_GRID_K,
    IDX_B0,
    IDX_CP_SCALE,
    IDX_CU_RRR,
    IDX_LN_G20,
    IDX_STAGE2_MASS,
    NoiseModelConfig,
    SequentialBayesianEstimator,
    WindowSummary,
    _build_exact_window_noise_aux,
    _CausalWindowBuilder,
    _Joint2x2OuWhitenerState,
    _resolve_single_window_contact_aux,
    batch_map_laplace,
    build_prior_from_assembly,
    exact_trapezoidal_weights,
    q2_basis_deriv_weights,
    q2_basis_weights,
    solve_map_laplace,
    window_mean_q2_slope,
)
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios


def _get_dev_scenario(scenario_id: str, *, seed: int | None = None):
    sc = next(s for s in make_benchmark_scenarios() if s.scenario_id == scenario_id)
    return replace(sc, seed=seed) if seed is not None else sc


def _collect_cooldown(
    scenario_id: str = "dev_01_nominal",
    *,
    seed: int = 1001,
    t_init_k: float = 75.0,
    n_ticks: int = 1200,
    power_fn=None,
    scenario_overrides: dict | None = None,
    stop_below_k: float | None = 4.35,
) -> tuple[
    list[WindowSummary],
    list[float],
    list[tuple[PlantState, tuple[InputEvent, ...]]],
    ObservationLedger,
    PlantConfig,
    NoiseModelConfig,
]:
    sc = _get_dev_scenario(scenario_id, seed=seed)
    if scenario_overrides:
        sc = replace(sc, **scenario_overrides)
    cfg = PlantConfig(t_init_k=t_init_k)
    plant = CoupledCryoPlant(sc, cfg)
    nm = NoiseModelConfig(target_window_span_k=cfg.target_resolution_k)
    prior = build_prior_from_assembly(cfg.assembly_prior)
    builder = _CausalWindowBuilder(cfg, nm, t_grid_k=prior.t_grid_k)
    ledger = ObservationLedger()
    steps: list[tuple[PlantState, tuple[InputEvent, ...]]] = []
    wins: list[WindowSummary] = []

    for tick in range(n_ticks):
        st_cur = plant.state()
        t2_now = st_cur.t2_latest_k if st_cur.t2_latest_k is not None else t_init_k
        if power_fn is not None:
            p_cmd = float(power_fn(tick, t2_now))
        else:
            p_cmd = 1.8 if (tick >= 40 and t2_now > 5.0) else 0.0
        plant.advance(p_cmd)
        st = plant.state()
        evs = tuple(plant.observe())
        ledger.ingest(list(evs), st.now_s)
        steps.append((st, evs))
        builder.push_state_context(st)
        for ev in evs:
            if ev.quality == "good" and math.isfinite(ev.value):
                builder.ingest_event(ev)
        wins.extend(builder.try_seal_windows())
        if stop_below_k is not None and t2_now < stop_below_k and tick > 200:
            break
    wins.extend(builder.try_seal_windows(flush_final=True))
    return wins, list(builder.all_t2_values), steps, ledger, cfg, nm


def test_e1_window_trapezoidal_weights_and_contact_cancellation() -> None:
    """Exact trapezoidal weights, opposite-sign contact cancellation, and extreme SPD."""
    rng = np.random.default_rng(7)
    ts = np.cumsum(rng.uniform(0.15, 0.45, size=60))
    vals = 15.0 + 0.3 * np.sin(0.2 * ts) - 0.05 * ts
    t_a, t_b = float(ts[8] + 0.07), float(ts[47] - 0.05)

    t_sub, w_sub = exact_trapezoidal_weights(ts, t_a, t_b)
    v_sub = np.interp(t_sub, ts, vals)
    weighted_mean = float(np.dot(w_sub, v_sub))

    # Direct exact piecewise-linear trapezoidal integral over [t_a, t_b]
    mask = (ts > t_a) & (ts < t_b)
    pts_t = np.concatenate([[t_a], ts[mask], [t_b]])
    pts_v = np.interp(pts_t, ts, vals)
    direct_mean = float(np.trapezoid(pts_v, pts_t) / (t_b - t_a))
    assert abs(weighted_mean - direct_mean) < 1e-12
    assert abs(float(np.sum(w_sub)) - 1.0) < 1e-12

    # Opposite-sign contact noise cancellation: [s_cp, kappa_s2] Sigma_contact [s_cp; kappa_s2] == 0
    s_cp, kappa_s2, g_c, v_c = 1.13, 0.87, 2.45, 1.8e-4
    a_f, a_s = g_c / s_cp, g_c / kappa_s2
    sig_c = v_c * np.array([[a_f * a_f, -a_f * a_s], [-a_f * a_s, a_s * a_s]], dtype=np.float64)
    vec = np.array([s_cp, kappa_s2], dtype=np.float64)
    assert float(vec @ sig_c @ vec) < 1e-18

    # Strict SPD even at corr_residual_w=0.0 and extreme 100x conductance
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(n_ticks=700, t_init_k=55.0)
    assert len(wins) >= 8
    prior = build_prior_from_assembly(cfg.assembly_prior)
    nm_zero = replace(nm, corr_residual_w=0.0)
    theta_extreme = prior.mean.copy()
    theta_extreme[prior.n_knots + IDX_LN_G20] += math.log(100.0)
    res_spd = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm_zero,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        theta_init=theta_extreme,
        max_iters=4,
        n_outer_var_iters=2,
        compute_mixture_summary=True,
    )
    assert res_spd.min_eig_sigma_fs is not None and res_spd.min_eig_sigma_fs > 0.0
    assert res_spd.min_chol_diag_sq_sigma_fs >= res_spd.min_eig_sigma_fs - 1e-12
    assert np.all(np.isfinite(res_spd.theta_map))
    assert float(np.min(np.linalg.eigvalsh(res_spd.cov))) > 0.0


def test_e1_window_channel_order_invariance_fix_vs_s2() -> None:
    """Cholesky ordering [fix, s2] vs [s2, fix] is invariant to <= 1e-11 on NIS and <= 1e-9 on MAP."""
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(n_ticks=900, t_init_k=65.0)
    assert len(wins) >= 10
    prior = build_prior_from_assembly(cfg.assembly_prior)

    res_fs = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        channel_order="fix_then_s2",
        grid_profile="freeze",
        compute_mixture_summary=True,
    )
    res_sf = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        channel_order="s2_then_fix",
        grid_profile="freeze",
        compute_mixture_summary=True,
    )

    b0_idx = prior.n_knots + IDX_B0
    b0_sd_fs = math.sqrt(float(res_fs.cov[b0_idx, b0_idx]))
    b0_sd_sf = math.sqrt(float(res_sf.cov[b0_idx, b0_idx]))
    assert abs(res_fs.nis_chi2 - res_sf.nis_chi2) <= 1e-11
    assert float(np.max(np.abs(res_fs.theta_map - res_sf.theta_map))) <= 1e-9
    assert abs(b0_sd_fs - b0_sd_sf) <= 1e-9


def test_e1_window_exact_4state_boundary_ou_kalman_matches_batch_cholesky() -> None:
    """Astra #31 P1.2: 4-state boundary OU Kalman matches dense batch trapezoidal OU Cholesky."""
    wins, _, _, _, cfg, nm = _collect_cooldown(n_ticks=1200, t_init_k=70.0)
    assert len(wins) >= 12
    prior = build_prior_from_assembly(cfg.assembly_prior)
    seg_arr = np.zeros(len(wins), dtype=np.int64)
    aux = _build_exact_window_noise_aux(wins, prior, nm, seg_arr)

    # Confirm trapezoidal correlation genuinely differs from naive midpoint exponential
    c_adj = aux.cov_contact_ou_k2[2, 3]
    rho_batch = c_adj / math.sqrt(aux.var_contact_ou_k2[2] * aux.var_contact_ou_k2[3])
    rho_mid = math.exp(-(wins[3].t_mid_s - wins[2].t_mid_s) / nm.ou_tau_s)
    assert rho_batch > rho_mid + 0.05

    rng = np.random.default_rng(123)
    m = len(wins)
    a_f_all = rng.uniform(0.4, 2.5, size=m)
    a_s_all = rng.uniform(0.4, 2.5, size=m)
    b_s_all = a_s_all + rng.uniform(0.2, 1.8, size=m)  # non-zero Q_2'(T_2) EIV loading
    rf_all = rng.standard_normal(m)
    rs_all = rng.standard_normal(m)
    Jf_all = rng.standard_normal((m, prior.dim))
    Js_all = rng.standard_normal((m, prior.dim))
    gf_all = rng.standard_normal(m)
    gs_all = rng.standard_normal(m)

    # Dense exact interleaved covariance matching sequential chronological order (separated T2/Tf_bot)
    v_corr = nm.corr_residual_w**2
    rows_meta: list[tuple[str, int]] = []
    for k, w in enumerate(wins):
        if w.has_fixture_sensor:
            rows_meta.append(("fix", k))
            if w.in_q2_domain:
                rows_meta.append(("s2", k))
    n_tot = len(rows_meta)
    S_dense = np.zeros((n_tot, n_tot), dtype=np.float64)
    r_dense = np.zeros(n_tot, dtype=np.float64)
    g_dense = np.zeros(n_tot, dtype=np.float64)
    for a_i, (ta, ka) in enumerate(rows_meta):
        r_dense[a_i] = rf_all[ka] if ta == "fix" else rs_all[ka]
        g_dense[a_i] = gf_all[ka] if ta == "fix" else gs_all[ka]
        for b_i, (tb, kb) in enumerate(rows_meta):
            sa_fb = a_f_all[ka] if ta == "fix" else -a_s_all[ka]
            sb_fb = a_f_all[kb] if tb == "fix" else -a_s_all[kb]
            sa_t2 = a_f_all[ka] if ta == "fix" else -b_s_all[ka]
            sb_t2 = a_f_all[kb] if tb == "fix" else -b_s_all[kb]
            val = (
                sa_fb * sb_fb * aux.cov_tfb_ou_k2[ka, kb]
                + sa_t2 * sb_t2 * aux.cov_t2_ou_k2[ka, kb]
            )
            if ka == kb:
                val += (
                    sa_fb * sb_fb * (aux.var_tfb_ind_k2[ka] + aux.var_qc_quad_unit_k2[ka])
                    + sa_t2 * sb_t2 * aux.var_t2_ind_k2[ka]
                )
                if ta == tb:
                    val += aux.var_fix_base_w2[ka] if ta == "fix" else aux.var_s2_base_w2[ka]
            if ta == tb:
                rho_c = math.exp(-abs(wins[ka].t_mid_s - wins[kb].t_mid_s) / nm.corr_residual_tau_s)
                val += (0.25 if ta == "fix" else 1.0) * v_corr * rho_c
            S_dense[a_i, b_i] = val
    S_dense = 0.5 * (S_dense + S_dense.T)
    S_dense[np.diag_indices(n_tot)] += 1e-10
    L_dense = np.linalg.cholesky(S_dense)
    z_dense = solve_triangular(L_dense, r_dense, lower=True)
    gnl_dense = solve_triangular(L_dense, g_dense, lower=True)

    # Sequential 4-state boundary-anchored trapezoidal OU Kalman whitener (with Q_2' EIV b_s != a_s)
    kf = _Joint2x2OuWhitenerState()
    z_kf: list[float] = []
    gnl_kf: list[float] = []
    for k, w in enumerate(wins):
        if not w.has_fixture_sensor:
            continue
        (
            v_ci,
            _,
            vt2i,
            vfbi,
            _,
            _,
            v_fb,
            v_sb,
            qcu,
            tw2,
            twb,
        ) = _resolve_single_window_contact_aux(w, prior, nm)
        if w.in_q2_domain:
            z_w, _, g_w, _, _ = kf.step(
                t_end_s=w.t_end_s,
                t_mid_s=w.t_mid_s,
                r_vec=np.array([rf_all[k], rs_all[k]]),
                J_mat=np.vstack([Jf_all[k], Js_all[k]]),
                g_nl_vec=np.array([gf_all[k], gs_all[k]]),
                a_f=float(a_f_all[k]),
                a_s=float(a_s_all[k]),
                b_s=float(b_s_all[k]),
                v_f_base=v_fb,
                v_s_base=v_sb,
                v_c_ind=v_ci,
                v_t2_ind=vt2i,
                v_tfb_ind=vfbi,
                v_qc_quad=qcu,
                t2_tw=tw2,
                fb_tw=twb,
                sigma_ou_k=nm.ou_k,
                v_corr=v_corr,
                tau_ou=nm.ou_tau_s,
                tau_corr=nm.corr_residual_tau_s,
            )
        else:
            z_w, _, g_w, _, _ = kf.step(
                t_end_s=w.t_end_s,
                t_mid_s=w.t_mid_s,
                r_vec=np.array([rf_all[k]]),
                J_mat=Jf_all[k][None, :],
                g_nl_vec=np.array([gf_all[k]]),
                a_f=float(a_f_all[k]),
                a_s=None,
                v_f_base=v_fb,
                v_s_base=None,
                v_c_ind=v_ci,
                v_t2_ind=vt2i,
                v_tfb_ind=vfbi,
                v_qc_quad=qcu,
                t2_tw=tw2,
                fb_tw=twb,
                sigma_ou_k=nm.ou_k,
                v_corr=v_corr,
                tau_ou=nm.ou_tau_s,
                tau_corr=nm.corr_residual_tau_s,
            )
        z_kf.extend(z_w.tolist())
        gnl_kf.extend(g_w.tolist())

    # Separate per-channel OU anchors (T2, Tf_bot) achieve exact machine-precision parity (<1e-12)!
    z_kf_arr = np.asarray(z_kf, dtype=np.float64)
    gnl_kf_arr = np.asarray(gnl_kf, dtype=np.float64)
    assert kf.had_support_overlap is False
    assert float(np.linalg.norm(z_kf_arr - z_dense) / np.linalg.norm(z_dense)) < 1e-12
    assert float(np.linalg.norm(gnl_kf_arr - gnl_dense) / np.linalg.norm(gnl_dense)) < 1e-12
    assert float(np.min(np.linalg.eigvalsh(kf.P))) > 0.0

    # Strictly non-overlapping window timestamps (with distinct b_s != a_s) match Cholesky <= 1e-12
    kf_exact = _Joint2x2OuWhitenerState()
    t_seg = [np.linspace(10.0 * i + 0.5, 10.0 * (i + 1) - 0.5, 12) for i in range(6)]
    w_seg = [np.full(12, 1.0 / 12.0) for _ in range(6)]
    S_ex = np.zeros((12, 12), dtype=np.float64)
    r_ex = rng.standard_normal(12)
    af_ex = rng.uniform(0.5, 2.0, size=6)
    as_ex = rng.uniform(0.5, 2.0, size=6)
    bs_ex = as_ex + rng.uniform(0.3, 2.0, size=6)
    ou2 = nm.ou_k**2
    for i in range(6):
        for j in range(6):
            c_ou_one = ou2 * float(
                w_seg[i] @ (np.exp(-np.abs(t_seg[i][:, None] - t_seg[j][None, :]) / nm.ou_tau_s) @ w_seg[j])
            )
            rho_c = math.exp(-abs(10.0 * (i - j)) / nm.corr_residual_tau_s)
            for ci, (si_fb, si_t2) in ((0, (af_ex[i], af_ex[i])), (1, (-as_ex[i], -bs_ex[i]))):
                for cj, (sj_fb, sj_t2) in ((0, (af_ex[j], af_ex[j])), (1, (-as_ex[j], -bs_ex[j]))):
                    val = (si_fb * sj_fb + si_t2 * sj_t2) * c_ou_one
                    if i == j:
                        val += si_fb * sj_fb * 4e-5 + si_t2 * sj_t2 * 6e-5 + (2e-3 if ci == cj else 0.0)
                    if ci == cj:
                        val += (0.25 if ci == 0 else 1.0) * v_corr * rho_c
                    S_ex[2 * i + ci, 2 * j + cj] = val
    S_ex[np.diag_indices(12)] += 1e-10
    z_ex_dense = solve_triangular(np.linalg.cholesky(S_ex), r_ex, lower=True)
    z_ex_kf: list[float] = []
    for i in range(6):
        zw, _, _, _, _ = kf_exact.step(
            t_end_s=10.0 * (i + 1),
            t_mid_s=10.0 * i + 5.0,
            r_vec=r_ex[2 * i : 2 * i + 2],
            J_mat=np.zeros((2, 3), dtype=np.float64),
            g_nl_vec=np.array([-1.0, 1.0]),
            a_f=float(af_ex[i]),
            a_s=float(as_ex[i]),
            b_s=float(bs_ex[i]),
            v_f_base=2e-3,
            v_s_base=2e-3,
            v_c_ind=1e-4,
            v_t2_ind=6e-5,
            v_tfb_ind=4e-5,
            v_qc_quad=0.0,
            t2_tw=(t_seg[i], w_seg[i]),
            fb_tw=(t_seg[i], w_seg[i]),
            sigma_ou_k=nm.ou_k,
            v_corr=v_corr,
            tau_ou=nm.ou_tau_s,
            tau_corr=nm.corr_residual_tau_s,
        )
        z_ex_kf.extend(zw.tolist())
    assert float(np.max(np.abs(np.asarray(z_ex_kf) - z_ex_dense))) < 1e-12


def test_e1_window_joint_gnl_whitening_vs_ref1501_and_negative_control() -> None:
    """Joint L_fs^-1 g_nl_comb freeze quantiles match ref_1501 < 0.5 mW & beat uncoupled 1D."""
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(
        n_ticks=1400,
        t_init_k=28.0,
        power_fn=lambda tick, t2: 2.8 if t2 > 9.0 else (1.5 if t2 > 5.0 else 0.4),
        stop_below_k=None,
    )
    assert len(wins) >= 12
    prior = build_prior_from_assembly(cfg.assembly_prior)

    res_fr = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        grid_profile="freeze",
        compute_mixture_summary=True,
        use_joint_gnl_whitening=True,
    )
    res_ref = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        grid_profile="ref_1501",
        compute_mixture_summary=True,
        use_joint_gnl_whitening=True,
    )
    res_bad1d = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        grid_profile="freeze",
        compute_mixture_summary=True,
        use_joint_gnl_whitening=False,
    )

    assert res_fr.mixture_summary is not None and res_ref.mixture_summary is not None
    assert res_fr.mixture_summary.includes_clip_knots is True
    b0_err_mw = 1e3 * max(
        abs(res_fr.mixture_summary.b0.q05 - res_ref.mixture_summary.b0.q05),
        abs(res_fr.mixture_summary.b0.q50 - res_ref.mixture_summary.b0.q50),
        abs(res_fr.mixture_summary.b0.q95 - res_ref.mixture_summary.b0.q95),
    )
    q2_err_mw = 1e3 * max(
        max(abs(a.q05 - b.q05), abs(a.q50 - b.q50), abs(a.q95 - b.q95))
        for a, b in zip(res_fr.mixture_summary.q2_knots, res_ref.mixture_summary.q2_knots)
    )
    assert b0_err_mw < 0.5
    assert q2_err_mw < 0.5

    # Negative control: wrong uncoupled 1D g_nl whitening genuinely alters bilinear g2 & B0 SD
    assert res_fr._quad_stats is not None and res_bad1d._quad_stats is not None
    assert abs(res_fr._quad_stats.g2 - res_bad1d._quad_stats.g2) > 1e-3 * res_fr._quad_stats.g2
    b0_idx = prior.n_knots + IDX_B0
    b0_sd_joint = math.sqrt(float(res_fr.cov[b0_idx, b0_idx]))
    b0_sd_bad1d = math.sqrt(float(res_bad1d.cov[b0_idx, b0_idx]))
    assert abs(b0_sd_joint - b0_sd_bad1d) > 5e-5


def test_e1_window_online_parity_before_relinearize_and_no_srif_collapse() -> None:
    """Astra #31 P1.1 & Item 4: honest online parity BEFORE relin, zero SRIF collapse, pred vs postfit NIS."""
    _, _, steps, ledger, cfg, nm = _collect_cooldown(n_ticks=1500, t_init_k=55.0)
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=24)

    for st, evs in steps:
        est.update(st, evs, ledger)

    # Honest online parity BEFORE calling forced relinearize()!
    online_mean = est.posterior_mean.copy()
    batch_res = solve_map_laplace(
        windows=est.windows,
        prior=prior,
        noise=nm,
        t2_samples_k=est._builder.all_t2_values,
        target_resolution_k=cfg.target_resolution_k,
        now_s=est._now_s,
        unique_conversions=est._unique_count,
        grid_profile="online",
    )
    max_q2_diff_mw = float(np.max(np.abs(online_mean[: prior.n_knots] - batch_res.theta_map[: prior.n_knots]))) * 1e3
    assert max_q2_diff_mw < 15.0
    assert abs(float(online_mean[0] - batch_res.theta_map[0])) * 1e3 < 5.0

    # Strict separation of predictive NIS (full I + G P G^T) vs post-fit NIS
    assert est.online_predictive_nis_chi2 > 0.0
    assert est.postfit_nis_chi2 > 0.0
    assert len(est._pred_nis_history) > 0
    assert len(est._postfit_nis_history) > 0

    # Verify zero post-relin SRIF collapse over 4 manual post-relin windows (manual mode)
    est_man = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=999)
    wins_all = list(est.windows)
    assert len(wins_all) >= 12
    for w in wins_all[:-4]:
        est_man._apply_window_online(w)
    est_man.relinearize(now_s=wins_all[-5].t_end_s)
    b0_idx = prior.n_knots + IDX_B0
    b0_sd_at_relin = math.sqrt(float(est_man.raw_posterior_cov[b0_idx, b0_idx]))
    for w in wins_all[-4:]:
        est_man._apply_window_online(w)
    b0_sd_after_4 = math.sqrt(float(est_man.raw_posterior_cov[b0_idx, b0_idx]))
    # B0 SD must stay well-calibrated (never collapse toward zero!)
    assert b0_sd_after_4 > 0.5 * b0_sd_at_relin


def test_e1_window_retrospective_map_prevents_future_leakage() -> None:
    """Astra #31 Item 3 + 806be2c fail-closed contract: refuses backdated/invalid now_s & preserves A8a deepcopy."""
    _, _, steps, ledger, cfg, nm = _collect_cooldown(n_ticks=600, t_init_k=70.0)
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=24)

    t_first_seal: float | None = None
    for st, evs in steps:
        est.update(st, evs, ledger)
        if t_first_seal is None and len(est.windows) == 1:
            t_first_seal = float(st.now_s)
    assert t_first_seal is not None
    assert len(est.windows) >= 4

    # Historical / backdated, non-finite, negative, or bool now_s MUST fail closed with ValueError
    for bad_now in (t_first_seal, -1.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            est.retrospective_map(now_s=bad_now, compute_mixture_summary=False)
        with pytest.raises(ValueError):
            est.relinearize(now_s=bad_now)
        with pytest.raises(ValueError):
            est.freeze_summary(now_s=bad_now)

    # Querying at current horizon is non-mutating & idempotent via A8a deepcopy
    r1 = est.retrospective_map(compute_mixture_summary=False)
    r2 = est.retrospective_map(compute_mixture_summary=False)
    assert r1.n_windows == r2.n_windows >= len(est.windows)
    assert float(np.max(np.abs(r1.theta_map - r2.theta_map))) == 0.0

    # Independent historical batch_map_laplace on the ledger still works cleanly for early now_s
    batch_early = batch_map_laplace(ledger, cfg, prior=prior, noise=nm, now_s=t_first_seal)
    assert batch_early.n_windows < len(est.windows)

    # Direct window injection without an event stream must also refuse backdated now_s (fail-closed)
    est_direct = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=999)
    for w in est.windows[:4]:
        est_direct._apply_window_online(w)
    with pytest.raises(ValueError, match="backdated_now_s"):
        est_direct.retrospective_map(now_s=est.windows[0].t_end_s)


def test_e1_window_trial5_box_bound_lm_monotone_convergence() -> None:
    """Box-bound OOD regime (cu_rrr near lower bound 10.0) converges monotonically from two starts."""
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(
        n_ticks=900,
        t_init_k=55.0,
        scenario_overrides={"contact_g20_w_per_k": 1.15, "cp_scale": 1.12},
    )
    assert len(wins) >= 10
    prior = build_prior_from_assembly(cfg.assembly_prior)

    # Start 1: prior mean; Start 2: perturbed onto lower box bound (cu_rrr=10.0)
    theta_alt = prior.mean.copy()
    theta_alt[prior.n_knots + IDX_CU_RRR] = 10.0
    theta_alt[prior.n_knots + IDX_CP_SCALE] = 0.92
    theta_alt[prior.n_knots + IDX_STAGE2_MASS] = 0.65
    theta_alt[prior.n_knots + IDX_LN_G20] += 0.25

    res_a = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        theta_init=prior.mean,
        max_iters=18,
    )
    res_b = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        theta_init=theta_alt,
        max_iters=18,
    )
    assert res_a.monotone_descent is True
    assert res_b.monotone_descent is True
    # Same solution from two starts (avoiding claiming global optimality)
    assert float(np.max(np.abs(res_a.theta_map[: prior.n_knots] - res_b.theta_map[: prior.n_knots]))) < 5e-4


def test_e1_window_fix_ood_positive_control_and_watts_only_nis_r_channels() -> None:
    """Positive control: +0.25 W unmodeled fixture anomaly triggers NIS_full >= 2.2 with Watts-only nis_r."""
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(
        n_ticks=1200,
        t_init_k=28.0,
        power_fn=lambda tick, t2: 2.8 if t2 > 9.0 else (1.4 if t2 > 5.0 else 0.4),
        stop_below_k=None,
    )
    assert len(wins) >= 10
    prior = build_prior_from_assembly(cfg.assembly_prior)

    # Clean baseline
    res_clean = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
    )
    assert res_clean.nis_chi2 < 2.2
    assert res_clean.miscalibration_flag is False
    assert set(res_clean.nis_r_channels).issubset({"tot", "fix", "s2"})
    assert "grad" not in res_clean.nis_r_channels

    # Inject +0.25 W unmodeled fixture enthalpy perturbation on interior half of windows
    k_lo = len(wins) // 4
    k_hi = (3 * len(wins)) // 4
    wins_ood = [
        replace(w, y_fix_w=w.y_fix_w + 0.25, dh_fixture_rate_w=w.dh_fixture_rate_w - 0.25)
        if k_lo <= idx < k_hi
        else w
        for idx, w in enumerate(wins)
    ]
    res_ood = solve_map_laplace(
        windows=wins_ood,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
    )
    assert res_ood.nis_fix > 3.0
    assert res_ood.nis_chi2 >= 2.2
    assert res_ood.miscalibration_flag is True
    assert set(res_ood.nis_r_channels).issubset({"tot", "fix", "s2"})
    assert "grad" not in res_ood.nis_r_channels


@pytest.mark.parametrize(
    "scenario_id",
    [
        "dev_01_nominal",
        "dev_02_strong_cooler",
        "dev_03_weak_cooler",
        "dev_06_low_contact",
        "dev_08_elevated_bg",
    ],
)
def test_e1_window_clean_dev_scenarios_zero_false_alarms(scenario_id: str) -> None:
    """All 5 clean open dev scenarios maintain NIS_full < 2.2, zero false alarms, and SPD cov."""
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(
        scenario_id=scenario_id,
        seed=1001 if scenario_id == "dev_01_nominal" else 3001,
        t_init_k=55.0,
        n_ticks=800,
    )
    assert len(wins) >= 8
    prior = build_prior_from_assembly(cfg.assembly_prior)
    res = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
    )
    assert res.nis_chi2 < 2.2
    assert res.miscalibration_flag is False
    assert res.min_eig_sigma_fs is not None and res.min_eig_sigma_fs > 0.0
    assert res.min_chol_diag_sq_sigma_fs >= res.min_eig_sigma_fs - 1e-12
    assert res.monotone_descent is True


def test_e1_window_b1_multi_segment_compatibility() -> None:
    """B1 multi-segment: segment breaks reset 4-state OU & cartridge, empty seg-0 inflates sigma_th0."""
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(n_ticks=800, t_init_k=60.0)
    assert len(wins) >= 10
    prior = build_prior_from_assembly(cfg.assembly_prior)

    # 1. Cross-segment OU covariance strictly zero between segment 0 and segment 1
    mid = len(wins) // 2
    wins_2seg = [
        replace(w, segment_id=(0 if i < mid else 1))
        for i, w in enumerate(wins)
    ]
    seg_arr = np.array([w.segment_id for w in wins_2seg], dtype=np.int64)
    aux = _build_exact_window_noise_aux(wins_2seg, prior, nm, seg_arr)
    assert float(np.max(np.abs(aux.cov_contact_ou_k2[:mid, mid:]))) == 0.0
    assert float(np.max(np.abs(aux.cov_contact_ou_k2[mid:, :mid]))) == 0.0

    # Batch and online relinearize both handle 2-segment cleanly
    est_2seg = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=999)
    for w in wins_2seg:
        est_2seg._apply_window_online(w)
    est_2seg.relinearize(now_s=wins_2seg[-1].t_end_s)
    res_2seg = solve_map_laplace(
        windows=wins_2seg,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins_2seg[-1].t_end_s,
        unique_conversions=len(t2_vals),
        grid_profile="online",
    )
    assert np.allclose(est_2seg.posterior_mean, res_2seg.theta_map, atol=5e-4)

    # 2. B1 P1-2 invariant: empty segment 0 (all windows have segment_id=1) MUST inflate sigma_th0
    wins_seg0 = [replace(w, segment_id=0) for w in wins[:6]]
    wins_seg1_only = [replace(w, segment_id=1) for w in wins[:6]]
    res_seg0 = solve_map_laplace(
        windows=wins_seg0,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins_seg0[-1].t_end_s,
        unique_conversions=len(t2_vals),
    )
    res_seg1 = solve_map_laplace(
        windows=wins_seg1_only,
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins_seg1_only[-1].t_end_s,
        unique_conversions=len(t2_vals),
    )
    assert np.all(np.isfinite(res_seg1.theta_map))
    # Restart segment variance inflation changes fixture residual weighting vs segment 0
    assert not np.isclose(res_seg0.nis_fix, res_seg1.nis_fix, rtol=1e-10, atol=1e-10)
    # Keep ControlAction imported and validated for strict linter hygiene
    assert ControlAction(power_w=0.0, mode="zero", reason="check").power_w == 0.0


def test_e1_window_q2_eiv_term_exact_and_channel_order_invariant() -> None:
    """Parameter-free Q_2'(T_2) EIV loading b_s=(G_c+Q_2')/kappa_s2 satisfies exact identities."""
    # Production default corr_residual_w = 15 mW MUST remain untouched
    assert abs(NoiseModelConfig().corr_residual_w - 0.015) < 1e-12

    wins, t2_vals, _, _, cfg, nm_15 = _collect_cooldown(
        n_ticks=1400,
        t_init_k=22.0,
        power_fn=lambda tick, t2: 1.8 if t2 > 8.0 else 0.5,
        stop_below_k=None,
    )
    assert len(wins) >= 8
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=nm_15)
    cold_win = next(w for w in reversed(wins) if w.in_q2_domain and w.has_fixture_sensor)

    # 1. Exact total-balance physical identity:
    #    s_cp * (+a_f) + kappa_s2 * (-a_s) == 0  (exact Tf_bot cancellation)
    #    s_cp * (+a_f) + kappa_s2 * (-b_s) == -window_mean_q2_slope(cold_win)
    theta = prior.mean.copy()
    a_f, a_s, b_s = est._dyn_contact_scales(theta, cold_win)
    n_k = prior.n_knots
    s_cp = float(theta[n_k + IDX_CP_SCALE])
    m_s2 = float(theta[n_k + IDX_STAGE2_MASS])
    c_s2_nom = (
        cold_win.nominal_stage2_mass_cu_kg * cold_win.c_s2_cu_per_kg_j_per_k
        + cold_win.c_s2_ss_nom_j_per_k
    )
    kappa_s2 = (
        m_s2 * cold_win.c_s2_cu_per_kg_j_per_k + s_cp * cold_win.c_s2_ss_nom_j_per_k
    ) / c_s2_nom
    t_grid = prior.t_grid_k
    dq2_dt = window_mean_q2_slope(cold_win, theta[:n_k], t_grid)
    assert dq2_dt > 0.2, f"Expected positive Q_2'(T_2) on cold window, got {dq2_dt}"
    assert b_s > a_s
    assert abs(s_cp * a_f - kappa_s2 * a_s) < 1e-12
    assert abs((s_cp * a_f - kappa_s2 * b_s) + dq2_dt) < 1e-12

    # 2. Exact [fix, s2] vs [s2, fix] invariance AND SPD at BOTH 15 mW and 0 mW
    nm_0 = NoiseModelConfig(corr_residual_w=0.0, target_window_span_k=cfg.target_resolution_k)
    for nm in (nm_15, nm_0):
        res_fs = solve_map_laplace(
            windows=wins,
            prior=prior,
            noise=nm,
            t2_samples_k=t2_vals,
            target_resolution_k=cfg.target_resolution_k,
            now_s=wins[-1].t_end_s,
            unique_conversions=len(t2_vals),
            channel_order="fix_then_s2",
            use_q2_eiv=True,
        )
        res_sf = solve_map_laplace(
            windows=wins,
            prior=prior,
            noise=nm,
            t2_samples_k=t2_vals,
            target_resolution_k=cfg.target_resolution_k,
            now_s=wins[-1].t_end_s,
            unique_conversions=len(t2_vals),
            channel_order="s2_then_fix",
            use_q2_eiv=True,
        )
        assert float(np.max(np.abs(res_fs.theta_map - res_sf.theta_map))) < 1e-11
        assert np.allclose(res_fs.cov, res_sf.cov, rtol=1e-11, atol=1e-11)
        assert float(np.max(np.abs(res_fs.theta_map[:13] - res_sf.theta_map[:13]))) < 1e-12
        assert abs(res_fs.nis_chi2 - res_sf.nis_chi2) < 1e-11
        assert res_fs.min_eig_sigma_fs is not None and res_fs.min_eig_sigma_fs > 0.0
        assert res_fs.min_chol_diag_sq_sigma_fs >= res_fs.min_eig_sigma_fs - 1e-12
        assert float(np.min(np.linalg.eigvalsh(res_fs.cov))) > 0.0

    # 3. EIV term is active (changes s2 NIS/variance vs use_q2_eiv=False at 0 mW)
    res_eiv_on = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm_0,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        use_q2_eiv=True,
    )
    res_eiv_off = solve_map_laplace(
        windows=wins,
        prior=prior,
        noise=nm_0,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[-1].t_end_s,
        unique_conversions=len(t2_vals),
        use_q2_eiv=False,
    )
    assert res_eiv_on.nis_s2_marginal != res_eiv_off.nis_s2_marginal
    assert float(np.max(np.abs(res_eiv_on.theta_map - res_eiv_off.theta_map))) > 1e-4


def test_e1_window_async_cold_ou_whitener_machine_precision() -> None:
    """Astra #35 P1.2: Separate T2/Tf_bot OU anchors hit <1e-12 on real async cold windows."""
    wins, _, _, _, cfg, nm = _collect_cooldown(
        n_ticks=1400,
        t_init_k=24.0,
        power_fn=lambda tick, t2: 2.0 if t2 > 8.0 else 0.4,
        stop_below_k=None,
    )
    assert len(wins) >= 10
    # Verify real asynchronous right-bracketing exists (T2 or Tf_bot sample strictly past t_end_s)
    async_count = 0
    for w in wins:
        for tw in (w.contact_t2_tw, w.contact_tfb_tw):
            if tw is not None:
                ts_w, ws_w = tw
                nz = np.abs(ws_w) > 1e-15
                if np.any(nz) and float(np.max(ts_w[nz])) > w.t_end_s + 1e-6:
                    async_count += 1
                    break
    assert async_count >= 1, "Expected real asynchronous T2/Tf_bot right-bracket samples past t_end_s"

    prior = build_prior_from_assembly(cfg.assembly_prior)
    seg_arr = np.zeros(len(wins), dtype=np.int64)
    aux = _build_exact_window_noise_aux(wins, prior, nm, seg_arr)

    rng = np.random.default_rng(35)
    m = len(wins)
    a_f_all = rng.uniform(0.5, 2.0, size=m)
    a_s_all = rng.uniform(0.5, 2.0, size=m)
    b_s_all = a_s_all + rng.uniform(0.3, 1.5, size=m)
    v_corr = nm.corr_residual_w**2

    rows_meta: list[tuple[str, int]] = []
    for k, w in enumerate(wins):
        if w.has_fixture_sensor:
            rows_meta.append(("fix", k))
            if w.in_q2_domain:
                rows_meta.append(("s2", k))
    n_tot = len(rows_meta)
    S_dense = np.zeros((n_tot, n_tot), dtype=np.float64)
    for a_i, (ta, ka) in enumerate(rows_meta):
        for b_i, (tb, kb) in enumerate(rows_meta):
            sa_fb = a_f_all[ka] if ta == "fix" else -a_s_all[ka]
            sb_fb = a_f_all[kb] if tb == "fix" else -a_s_all[kb]
            sa_t2 = a_f_all[ka] if ta == "fix" else -b_s_all[ka]
            sb_t2 = a_f_all[kb] if tb == "fix" else -b_s_all[kb]
            val = (
                sa_fb * sb_fb * aux.cov_tfb_ou_k2[ka, kb]
                + sa_t2 * sb_t2 * aux.cov_t2_ou_k2[ka, kb]
            )
            if ka == kb:
                val += (
                    sa_fb * sb_fb * (aux.var_tfb_ind_k2[ka] + aux.var_qc_quad_unit_k2[ka])
                    + sa_t2 * sb_t2 * aux.var_t2_ind_k2[ka]
                )
                if ta == tb:
                    val += aux.var_fix_base_w2[ka] if ta == "fix" else aux.var_s2_base_w2[ka]
            if ta == tb:
                rho_c = math.exp(-abs(wins[ka].t_mid_s - wins[kb].t_mid_s) / nm.corr_residual_tau_s)
                val += (0.25 if ta == "fix" else 1.0) * v_corr * rho_c
            S_dense[a_i, b_i] = val
    S_dense = 0.5 * (S_dense + S_dense.T)
    S_dense[np.diag_indices(n_tot)] += 1e-10
    L_dense = np.linalg.cholesky(S_dense)
    W_dense = solve_triangular(L_dense, np.eye(n_tot, dtype=np.float64), lower=True)

    kf = _Joint2x2OuWhitenerState()
    W_rows: list[np.ndarray] = []
    row_offset = 0
    for k, w in enumerate(wins):
        if not w.has_fixture_sensor:
            continue
        v_ci, _, vt2i, vfbi, _, _, v_fb, v_sb, qcu, tw2, twb = _resolve_single_window_contact_aux(
            w, prior, nm
        )
        m_k = 2 if w.in_q2_domain else 1
        J_id = np.zeros((m_k, n_tot), dtype=np.float64)
        for j in range(m_k):
            J_id[j, row_offset + j] = 1.0
        row_offset += m_k
        _, G_w, _, _, _ = kf.step(
            t_end_s=w.t_end_s,
            t_mid_s=w.t_mid_s,
            r_vec=np.zeros(m_k, dtype=np.float64),
            J_mat=J_id,
            g_nl_vec=np.zeros(m_k, dtype=np.float64),
            a_f=float(a_f_all[k]),
            a_s=(float(a_s_all[k]) if m_k == 2 else None),
            b_s=(float(b_s_all[k]) if m_k == 2 else None),
            v_f_base=v_fb,
            v_s_base=(v_sb if m_k == 2 else None),
            v_c_ind=v_ci,
            v_t2_ind=vt2i,
            v_tfb_ind=vfbi,
            v_qc_quad=qcu,
            t2_tw=tw2,
            fb_tw=twb,
            sigma_ou_k=nm.ou_k,
            v_corr=v_corr,
            tau_ou=nm.ou_tau_s,
            tau_corr=nm.corr_residual_tau_s,
        )
        W_rows.append(G_w)
    W_kf = np.vstack(W_rows)
    rel_err = float(np.linalg.norm(W_kf - W_dense) / np.linalg.norm(W_dense))
    assert kf.had_support_overlap is False
    assert rel_err < 1e-12, f"Expected <1e-12 whitening matrix parity, got {rel_err:.3e}"

    # Also verify staggered Tf_bot (+0.2 s past t_end_s) alongside T2 hits <1e-12 vs dense Cholesky
    wins_staggered = [
        replace(
            w,
            contact_tfb_tw=(w.contact_tfb_tw[0] + 0.2, w.contact_tfb_tw[1]),
        )
        if w.contact_tfb_tw is not None
        else w
        for w in wins
    ]
    aux_st = _build_exact_window_noise_aux(wins_staggered, prior, nm, seg_arr)
    S_st = np.zeros((n_tot, n_tot), dtype=np.float64)
    for a_i, (ta, ka) in enumerate(rows_meta):
        for b_i, (tb, kb) in enumerate(rows_meta):
            sa_fb = a_f_all[ka] if ta == "fix" else -a_s_all[ka]
            sb_fb = a_f_all[kb] if tb == "fix" else -a_s_all[kb]
            sa_t2 = a_f_all[ka] if ta == "fix" else -b_s_all[ka]
            sb_t2 = a_f_all[kb] if tb == "fix" else -b_s_all[kb]
            val = (
                sa_fb * sb_fb * aux_st.cov_tfb_ou_k2[ka, kb]
                + sa_t2 * sb_t2 * aux_st.cov_t2_ou_k2[ka, kb]
            )
            if ka == kb:
                val += (
                    sa_fb * sb_fb * (aux_st.var_tfb_ind_k2[ka] + aux_st.var_qc_quad_unit_k2[ka])
                    + sa_t2 * sb_t2 * aux_st.var_t2_ind_k2[ka]
                )
                if ta == tb:
                    val += aux_st.var_fix_base_w2[ka] if ta == "fix" else aux_st.var_s2_base_w2[ka]
            if ta == tb:
                rho_c = math.exp(-abs(wins_staggered[ka].t_mid_s - wins_staggered[kb].t_mid_s) / nm.corr_residual_tau_s)
                val += (0.25 if ta == "fix" else 1.0) * v_corr * rho_c
            S_st[a_i, b_i] = val
    S_st = 0.5 * (S_st + S_st.T)
    S_st[np.diag_indices(n_tot)] += 1e-10
    W_st_dense = solve_triangular(np.linalg.cholesky(S_st), np.eye(n_tot, dtype=np.float64), lower=True)
    kf_st = _Joint2x2OuWhitenerState()
    W_st_rows: list[np.ndarray] = []
    row_off = 0
    for k, w in enumerate(wins_staggered):
        if not w.has_fixture_sensor:
            continue
        v_ci, _, vt2i, vfbi, _, _, v_fb, v_sb, qcu, tw2, twb = _resolve_single_window_contact_aux(
            w, prior, nm
        )
        m_k = 2 if w.in_q2_domain else 1
        J_id = np.zeros((m_k, n_tot), dtype=np.float64)
        for j in range(m_k):
            J_id[j, row_off + j] = 1.0
        row_off += m_k
        _, G_w, _, _, _ = kf_st.step(
            t_end_s=w.t_end_s,
            t_mid_s=w.t_mid_s,
            r_vec=np.zeros(m_k, dtype=np.float64),
            J_mat=J_id,
            g_nl_vec=np.zeros(m_k, dtype=np.float64),
            a_f=float(a_f_all[k]),
            a_s=(float(a_s_all[k]) if m_k == 2 else None),
            b_s=(float(b_s_all[k]) if m_k == 2 else None),
            v_f_base=v_fb,
            v_s_base=(v_sb if m_k == 2 else None),
            v_c_ind=v_ci,
            v_t2_ind=vt2i,
            v_tfb_ind=vfbi,
            v_qc_quad=qcu,
            t2_tw=tw2,
            fb_tw=twb,
            sigma_ou_k=nm.ou_k,
            v_corr=v_corr,
            tau_ou=nm.ou_tau_s,
            tau_corr=nm.corr_residual_tau_s,
        )
        W_st_rows.append(G_w)
    W_st_kf = np.vstack(W_st_rows)
    rel_err_st = float(np.linalg.norm(W_st_kf - W_st_dense) / np.linalg.norm(W_st_dense))
    assert kf_st.had_support_overlap is False
    assert rel_err_st < 1e-12, f"Staggered Tf_bot whitening parity error {rel_err_st:.3e}"

    # Verify genuine support overlap is explicitly flagged via `had_support_overlap`
    kf_ov = _Joint2x2OuWhitenerState()
    t_ov1 = np.array([1.0, 2.0, 5.0])
    t_ov2 = np.array([4.0, 6.0, 8.0])  # overlaps t_ov1[-1]=5.0
    w_ov = np.array([0.25, 0.5, 0.25])
    for idx, (ts_i, te_i, tm_i) in enumerate(((t_ov1, 5.0, 3.0), (t_ov2, 8.0, 6.0))):
        kf_ov.step(
            t_end_s=te_i,
            t_mid_s=tm_i,
            r_vec=np.zeros(2),
            J_mat=np.zeros((2, 2)),
            g_nl_vec=np.zeros(2),
            a_f=1.0,
            a_s=1.0,
            v_f_base=1e-3,
            v_s_base=1e-3,
            v_c_ind=1e-4,
            v_qc_quad=0.0,
            t2_tw=(ts_i, w_ov),
            fb_tw=(ts_i, w_ov),
            sigma_ou_k=nm.ou_k,
            v_corr=v_corr,
            tau_ou=nm.ou_tau_s,
            tau_corr=nm.corr_residual_tau_s,
        )
        assert kf_ov.had_support_overlap is (idx == 1)


def test_e1_window_joint_3channel_pred_nis_and_immutable_history_across_relin() -> None:
    """Astra #35 P1.3: Full 3-channel (fix, s2, grad) S_pred cross-terms + immutable predictive NIS."""
    wins, _, _, _, cfg, nm = _collect_cooldown(
        n_ticks=900,
        t_init_k=55.0,
        power_fn=lambda tick, t2: 2.5 if t2 > 15.0 else 0.8,
    )
    three_chan = [w for w in wins if w.has_fixture_sensor and w.in_q2_domain and w.has_internal_grad]
    assert len(three_chan) >= 6
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=999)

    # Apply first 3 windows so estimator has a non-trivial posterior covariance P_prev
    for w in three_chan[:3]:
        est._apply_window_online(w)

    # Probe exact 3x3 joint predictive NIS on window #3 (including G_fs P G_grad^T!)
    w_probe = three_chan[3]
    cov_prev = est._cov_lin.copy()
    delta_cur = (est._theta_lin_post - est._theta_lin).copy()
    n_before = len(est._pred_nis_history)

    # Capture whitened 3-channel rows directly via a dry-run copy of the estimator state
    import copy

    est_shadow = copy.deepcopy(est)
    est._apply_window_online(w_probe)
    added_nis = est._pred_nis_history[n_before:]
    assert len(added_nis) == 3

    # Reconstruct exact G_win and z_rel from shadow step and compare 3x3 vs block-diag (2x2 + 1x1)
    q01_box: list[float] = []
    gnl_box: list[float] = []
    from formal.adaptive_oed.inference import _forward_window_channels

    # Recover the start of the first affine heater substep from its SDIRK stages.
    _, p1, p2, _, _ = three_chan[0].substep_profile[0]
    gamma = 1.0 - math.sqrt(0.5)
    startup_power_w = (p1 - gamma * p2) / (1.0 - gamma)
    assert startup_power_w > nm.power_noise_w
    gh_prior = prior.assembly_prior.heater_contact_w_per_k_mean
    sigma_th0_k = math.hypot(prior.assembly_prior.initial_heater_temp_sd_k, 2.0 + startup_power_w / gh_prior)
    chans = _forward_window_channels(
        est_shadow._theta_lin,
        w_probe,
        prior.n_knots,
        est_shadow._cart_state,
        sigma_th0_k=sigma_th0_k,
        table=est_shadow._node0_table,
        q01_out=q01_box,
        is_restart_seg=True,
        clear_gap=False,
        gnl_out=gnl_box,
    )
    cmap = {c[0]: (c, g) for c, g in zip(chans, gnl_box)}
    (_, yo_f, yp_f, jf, vf_eff, _), gf_raw = cmap["fix"]
    (_, yo_s, yp_s, js, _, _), gs_raw = cmap["s2"]
    (_, yo_g, yp_g, jg, vg_eff, vg_cor), _ = cmap["grad"]
    v_ci, v_co, vt2i, vfbi, _, _, v_fb, v_sb, qcu, tw2, twb = _resolve_single_window_contact_aux(
        w_probe, prior, nm
    )
    a_f, a_s, b_s = est_shadow._dyn_contact_scales(est_shadow._theta_lin, w_probe)
    v_f_base = v_fb + max(float(vf_eff) - float(w_probe.var_fix_w2), 0.0)
    z_fs, G_fs, _, _, _ = est_shadow._joint_whitener.step(
        t_end_s=w_probe.t_end_s,
        t_mid_s=w_probe.t_mid_s,
        r_vec=np.array([yo_f - yp_f, yo_s - yp_s]),
        J_mat=np.vstack([jf, js]),
        g_nl_vec=np.array([gf_raw, gs_raw]),
        a_f=a_f,
        a_s=a_s,
        b_s=b_s,
        v_f_base=v_f_base,
        v_s_base=v_sb,
        v_c_ind=v_ci,
        v_t2_ind=vt2i,
        v_tfb_ind=vfbi,
        v_qc_quad=qcu,
        t2_tw=tw2,
        fb_tw=twb,
        sigma_ou_k=(nm.ou_k if v_co > 0.0 else 0.0),
        v_corr=nm.corr_residual_w**2,
        tau_ou=nm.ou_tau_s,
        tau_corr=nm.corr_residual_tau_s,
    )
    z_g, g_g, _ = est_shadow._whiteners["grad"].step(
        w_probe.t_mid_s, yo_g - yp_g, jg, vg_eff, vg_cor, nm.ou_tau_s
    )
    G_3 = np.vstack([G_fs, g_g[None, :]])
    z_3 = np.array([float(z_fs[0]), float(z_fs[1]), float(z_g)])
    innov_3 = z_3 - G_3 @ delta_cur
    S_3 = np.eye(3) + G_3 @ (cov_prev @ G_3.T)
    z_pred_3 = solve_triangular(np.linalg.cholesky(0.5 * (S_3 + S_3.T)), innov_3, lower=True)
    assert np.allclose(added_nis, [float(v * v) for v in z_pred_3], rtol=1e-12, atol=1e-12)
    # Confirm cross-term G_fs P G_grad^T is genuinely nonzero and changes grad predictive NIS
    cross_vec = G_fs @ (cov_prev @ g_g)
    assert float(np.linalg.norm(cross_vec)) > 1e-4
    grad_indep_nis = float((innov_3[2] ** 2) / (1.0 + float(g_g @ (cov_prev @ g_g))))
    assert abs(added_nis[2] - grad_indep_nis) > 1e-6

    # Inject a strong OOD spike so predictive NIS triggers, then verify immutability across relinearize()
    w_spike = replace(three_chan[4], y_fix_w=three_chan[4].y_fix_w + 1.5, y_s2_w=three_chan[4].y_s2_w - 1.5)
    est._apply_window_online(w_spike)
    assert est.miscalibration_ever_triggered is True
    assert est.max_rolling_predictive_nis > 2.2
    assert est.max_rolling_predictive_nis_window_idx == int(w_spike.window_idx)

    pred_hist_before = list(est._pred_nis_history)
    pred_nis_before = est.online_predictive_nis_chi2
    max_roll_before = est.max_rolling_predictive_nis
    max_idx_before = est.max_rolling_predictive_nis_window_idx

    est.relinearize(now_s=w_spike.t_end_s)
    assert est._pred_nis_history == pred_hist_before
    assert est._nis_history == pred_hist_before
    assert est.online_predictive_nis_chi2 == pred_nis_before
    assert est.miscalibration_ever_triggered is True
    assert est.max_rolling_predictive_nis == max_roll_before
    assert est.max_rolling_predictive_nis_window_idx == max_idx_before
    assert len(est._postfit_nis_history) > 0
    assert est.postfit_nis_chi2 != pred_nis_before


def test_e1_window_warm_q2_deriv_w0_and_trapezoidal_slope() -> None:
    """Astra #35 §2: Warm Q_2'(T_2) preserves W0 above 280 K (0.045251 W/K @ 290 K) & trapezoidal mean."""
    grid = DEFAULT_T_GRID_K
    q2_prior = np.asarray(DEFAULT_Q2_PRIOR_MEAN_W, dtype=np.float64)

    # 1. Analytical derivative matches Astra #35 value at 290 K and centered FD everywhere smooth
    slope_290 = float(np.dot(q2_basis_deriv_weights(290.0, grid), q2_prior))
    assert abs(slope_290 - 0.04525130) < 1e-5
    for tk in (4.55, 10.0, 25.0, 70.0, 180.0, 279.9, 285.0, 290.0, 305.0):
        eps = 1e-4
        fd_w = (q2_basis_weights(tk + eps, grid) - q2_basis_weights(tk - eps, grid)) / (2.0 * eps)
        an_w = q2_basis_deriv_weights(tk, grid)
        assert float(np.max(np.abs(an_w - fd_w))) < 1e-7, f"Deriv mismatch at T={tk} K"
        assert abs(float(np.sum(an_w))) < 1e-12

    # Zero outside flat-clamped boundaries (< 4.5 K and >= T_cap ~ 315.88 K)
    assert float(np.max(np.abs(q2_basis_deriv_weights(4.0, grid)))) == 0.0
    assert float(np.max(np.abs(q2_basis_deriv_weights(318.0, grid)))) == 0.0

    # 2. Real warm cooldown windows (>280 K) get non-zero W0 slope identically in online & batch
    wins_warm, _, _, _, cfg, nm = _collect_cooldown(
        n_ticks=400,
        t_init_k=296.0,
        power_fn=lambda tick, t2: 0.0,
        stop_below_k=None,
    )
    warm_above_280 = [w for w in wins_warm if w.in_q2_domain and w.t2_mid_k > 280.0 and w.has_fixture_sensor]
    assert len(warm_above_280) >= 1
    w_hi = warm_above_280[0]
    assert w_hi.contact_t2_temps is not None
    slope_win = window_mean_q2_slope(w_hi, q2_prior, grid)
    assert 0.040 < slope_win < 0.055

    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=999)
    _a_f, a_s, b_s = est._dyn_contact_scales(prior.mean, w_hi)
    assert b_s > a_s  # non-zero warm Q_2' active above 280 K!

    # Verify batch and online at prior match to <1e-11 on warm windows > 280 K
    for w in warm_above_280[:3]:
        est._apply_window_online(w)
    batch_warm = solve_map_laplace(
        windows=warm_above_280[:3],
        prior=prior,
        noise=nm,
        t2_samples_k=[w.t2_mid_k for w in warm_above_280[:3]],
        target_resolution_k=cfg.target_resolution_k,
        now_s=warm_above_280[2].t_end_s,
        unique_conversions=50,
        theta_init=prior.mean.copy(),
        max_iters=0,
        grid_profile="online",
    )
    assert float(np.max(np.abs(est.posterior_mean - batch_warm.theta_map))) < 1e-11


def test_e1_window_honest_spd_diagnostics_and_schur_pivot_fail_closed() -> None:
    """Astra #35 §2: Separate min_chol_diag_sq vs exact min_eig (None when skipped) + fail-closed Schur."""
    wins, t2_vals, _, _, cfg, nm = _collect_cooldown(n_ticks=600, t_init_k=55.0)
    assert len(wins) >= 5
    prior = build_prior_from_assembly(cfg.assembly_prior)

    # Small system (nf + ns <= 200): exact min_eig is computed and <= min_chol_diag_sq
    res_small = solve_map_laplace(
        windows=wins[:5],
        prior=prior,
        noise=nm,
        t2_samples_k=t2_vals,
        target_resolution_k=cfg.target_resolution_k,
        now_s=wins[4].t_end_s,
        unique_conversions=len(t2_vals),
        max_iters=0,
        compute_mixture_summary=False,
    )
    assert res_small.min_chol_diag_sq_sigma_fs > 0.0
    assert res_small.min_eig_sigma_fs is not None and res_small.min_eig_sigma_fs > 0.0
    assert res_small.min_eig_sigma_fs <= res_small.min_chol_diag_sq_sigma_fs + 1e-12

    # Large system (nf + ns > 200) with compute_mixture_summary=False: min_eig_sigma_fs MUST be None!
    w0 = next(w for w in wins if w.has_fixture_sensor and w.in_q2_domain)
    big_wins = [
        replace(
            w0,
            window_idx=i,
            t_start_s=float(10 * i),
            t_end_s=float(10 * i + 8),
            t_mid_s=float(10 * i + 4),
            segment_id=i,
            contact_t2_tw=(np.array([10.0 * i + 1.0, 10.0 * i + 7.0]), np.array([0.5, 0.5])),
            contact_tfb_tw=(np.array([10.0 * i + 1.0, 10.0 * i + 7.0]), np.array([0.5, 0.5])),
            contact_t2_temps=np.array([w0.t2_mid_k, w0.t2_mid_k]),
        )
        for i in range(105)
    ]
    res_big = solve_map_laplace(
        windows=big_wins,
        prior=prior,
        noise=nm,
        t2_samples_k=[w0.t2_mid_k],
        target_resolution_k=cfg.target_resolution_k,
        now_s=big_wins[-1].t_end_s,
        unique_conversions=105,
        max_iters=0,
        compute_mixture_summary=False,
    )
    assert res_big.min_chol_diag_sq_sigma_fs > 0.0
    assert res_big.min_eig_sigma_fs is None

    # Fail-closed Schur pivot check in _Joint2x2OuWhitenerState._chol_and_solve_12
    z2 = np.zeros(2, dtype=np.float64)
    J2 = np.zeros((2, 2), dtype=np.float64)
    G42 = np.zeros((4, 2), dtype=np.float64)

    # Significantly negative Schur pivot (-1e-8 < -1e-12) MUST raise LinAlgError
    S_neg_schur = np.array([[1.0, 1.0], [1.0, 1.0 - 1e-8]], dtype=np.float64)
    with pytest.raises(np.linalg.LinAlgError, match="Schur"):
        _Joint2x2OuWhitenerState._chol_and_solve_12(S_neg_schur, z2, J2, z2, G42)

    # Non-positive leading pivot or NaN MUST raise LinAlgError
    with pytest.raises(np.linalg.LinAlgError):
        _Joint2x2OuWhitenerState._chol_and_solve_12(
            np.array([[-1e-6]], dtype=np.float64), np.zeros(1), np.zeros((1, 2)), np.zeros(1), np.zeros((4, 1))
        )
    with pytest.raises(np.linalg.LinAlgError):
        _Joint2x2OuWhitenerState._chol_and_solve_12(
            np.array([[1.0, float("nan")], [float("nan"), 1.0]], dtype=np.float64), z2, J2, z2, G42
        )

    # Tiny floating-point roundoff (-1e-13 >= -1e-12) is tolerated cleanly
    S_tiny = np.array([[1.0, 1.0], [1.0, 1.0 - 1e-13]], dtype=np.float64)
    L_ok, _, _, _, _ = _Joint2x2OuWhitenerState._chol_and_solve_12(S_tiny, z2, J2, z2, G42)
    assert float(L_ok[1, 1]) > 0.0


def test_e1_window_exclude_intervals_noise_weights_and_real_update_cold_prefixes() -> None:
    """Astra #35 Fix 5 & P1.1: exclude_intervals isolates noise weights + real update() cold prefixes <15 mW."""
    # Part A: exclude_intervals strictly prevents excluded samples from entering contact trapezoidal weights
    _, _, steps, _, cfg, nm = _collect_cooldown(n_ticks=650, t_init_k=55.0)
    prior = build_prior_from_assembly(cfg.assembly_prior)
    ex_lo, ex_hi = 35.0, 45.0
    builder = _CausalWindowBuilder(
        cfg,
        nm,
        t_grid_k=prior.t_grid_k,
        exclude_intervals=((ex_lo, ex_hi),),
    )
    ex_wins: list[WindowSummary] = []
    for st, evs in steps:
        builder.push_state_context(st)
        for ev in evs:
            if ev.quality == "good" and math.isfinite(ev.value):
                builder.ingest_event(ev)
        ex_wins.extend(builder.try_seal_windows())
    ex_wins.extend(builder.try_seal_windows(flush_final=True))
    pre_ex = [w for w in ex_wins if w.t_end_s <= ex_lo + 1e-9]
    post_ex = [w for w in ex_wins if w.t_start_s >= ex_hi - 1e-9]
    assert len(pre_ex) >= 1 and len(post_ex) >= 1
    for w in pre_ex:
        assert w.contact_t2_tw is not None and w.contact_tfb_tw is not None
        assert float(np.max(w.contact_t2_tw[0])) <= ex_lo + 1e-9
        assert float(np.max(w.contact_tfb_tw[0])) <= ex_lo + 1e-9
    for w in post_ex:
        assert w.contact_t2_tw is not None and w.contact_tfb_tw is not None
        assert float(np.min(w.contact_t2_tw[0])) >= ex_hi - 1e-9
        assert float(np.min(w.contact_tfb_tw[0])) >= ex_hi - 1e-9

    # Part B (P1.1): Real stock `est.update()` over braked cold descent (ZERO manual relin-policy duplication!)
    _, _, cold_steps, cold_ledger, cold_cfg, cold_nm = _collect_cooldown(
        n_ticks=2200,
        t_init_k=45.0,
        power_fn=lambda tick, t2: (
            14.0 if t2 > 22.0 else (9.5 if t2 > 14.0 else (5.5 if t2 > 9.0 else (2.8 if t2 > 6.0 else 1.4)))
        ),
        stop_below_k=4.4,
    )
    cold_prior = build_prior_from_assembly(cold_cfg.assembly_prior)
    est = SequentialBayesianEstimator(cold_cfg, prior=cold_prior, noise=cold_nm, relin_every_windows=24)

    max_prefix_q2_err_mw = 0.0
    max_tick_ms = 0.0
    checked_cold_prefixes = 0
    prev_n_win = 0
    for st, evs in cold_steps:
        t0 = time.perf_counter()
        est.update(st, evs, cold_ledger)
        dt_ms = (time.perf_counter() - t0) * 1e3
        max_tick_ms = max(max_tick_ms, dt_ms)
        if len(est.windows) > prev_n_win:
            prev_n_win = len(est.windows)
            w_last = est.windows[-1]
            # Check EVERY cold prefix (<= 20 K), including intermediate windows between relins!
            if w_last.t2_end_k <= 20.0 and w_last.in_q2_domain:
                batch_p = solve_map_laplace(
                    windows=est.windows,
                    prior=cold_prior,
                    noise=cold_nm,
                    t2_samples_k=est._builder.all_t2_values,
                    target_resolution_k=cold_cfg.target_resolution_k,
                    now_s=est._now_s,
                    unique_conversions=est._unique_count,
                    grid_profile="online",
                )
                err_mw = float(
                    np.max(np.abs(est.posterior_mean[: cold_prior.n_knots] - batch_p.theta_map[: cold_prior.n_knots]))
                ) * 1e3
                max_prefix_q2_err_mw = max(max_prefix_q2_err_mw, err_mw)
                checked_cold_prefixes += 1

    assert checked_cold_prefixes >= 5
    assert max_prefix_q2_err_mw < 15.0, f"Cold prefix max ΔQ2 = {max_prefix_q2_err_mw:.3f} mW >= 15 mW"
    assert max_tick_ms < 500.0, f"Unexpectedly slow tick latency {max_tick_ms:.1f} ms"


def test_e1_window_codex_p2_1_predictive_alarm_survives_auto_relinearize_in_update() -> None:
    """Codex P2-1: Live predictive alarm & covariance inflation MUST survive auto-relinearize in update()."""
    _, _, steps, ledger, cfg, nm = _collect_cooldown(
        n_ticks=700,
        t_init_k=55.0,
        power_fn=lambda tick, t2: 2.0 if t2 > 12.0 else 0.6,
    )
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=nm, relin_every_windows=4)

    # Stream cleanly until 3 windows are sealed (next window #4 triggers automatic relinearize!)
    idx_stop = 0
    for idx, (st, evs) in enumerate(steps):
        est.update(st, evs, ledger)
        if len(est.windows) == 3:
            idx_stop = idx + 1
            break
    assert len(est.windows) == 3
    relin_before = est._relin_count
    assert est.snapshot().miscalibration_flag is False

    # Inject a transient +1.5 K Tf_bot/Tf_mid/Tf_top spike starting mid-window #4 so the 4th window
    # creates a sharp predictive innovation spike right on an auto-relinearize boundary while MAP
    # post-fit can still absorb much of the shift via assembly/Q2 degrees of freedom.
    est._windows_since_relin = est._relin_every - 1
    snap_at_relin = None
    for st, evs in steps[idx_stop:]:
        perturbed: list[InputEvent] = []
        for ev in evs:
            if ev.channel in ("Tf_top", "Tf_mid", "Tf_bot"):
                perturbed.append(replace(ev, value=float(ev.value) + 1.5))
            else:
                perturbed.append(ev)
        snap = est.update(st, perturbed, ledger)
        if len(est.windows) >= 4:
            snap_at_relin = snap
            break

    assert snap_at_relin is not None
    assert est._relin_count == relin_before + 1, "Expected automatic relinearization to fire on window #4"
    assert snap_at_relin.miscalibration_flag is True
    assert snap_at_relin.covariance_inflated is True
    assert snap_at_relin.nis_chi2 > 2.2
    assert est.miscalibration_ever_triggered is True
    assert est.online_predictive_nis_chi2 > 2.2

    # Explicitly test the exact absorption case where MAP post-fit drops below alarm threshold
    # (postfit_miscalibration_flag == False, postfit_map_nis_chi2 < 2.2) while live predictive
    # history still exceeds threshold: BOTH update()-triggered and direct relinearize() MUST
    # preserve snap.miscalibration_flag=True & covariance_inflated=True!
    wins_clean, _, _, _, cfg2, nm2 = _collect_cooldown(n_ticks=900, t_init_k=55.0)
    assert len(wins_clean) >= 9
    prior2 = build_prior_from_assembly(cfg2.assembly_prior)
    est2 = SequentialBayesianEstimator(cfg2, prior=prior2, noise=nm2, relin_every_windows=999)
    for w in wins_clean[:8]:
        est2._apply_window_online(w)
    # Inject a +1.2 W stage-2 / -0.18 W fixture jump absorbed by MAP (postfit ~0.75 < 2.2)
    w_anom = replace(
        wins_clean[8],
        y_s2_w=wins_clean[8].y_s2_w + 1.2,
        y_fix_w=wins_clean[8].y_fix_w - 0.18,
    )
    est2._apply_window_online(w_anom)
    pred_nis_live, pred_miscal_live, _, _, _ = est2._evaluate_predictive_miscalibration()
    assert pred_miscal_live is True and pred_nis_live > 2.2
    snap_post_relin = est2.relinearize(now_s=w_anom.t_end_s, _from_online_update=True)
    # Post-fit absorbed the jump (< 2.2, False), yet live snapshot preserves predictive alarm!
    assert est2.postfit_miscalibration_flag is False
    assert est2.postfit_map_nis_chi2 < 2.2
    assert snap_post_relin.miscalibration_flag is True
    assert snap_post_relin.covariance_inflated is True
    assert snap_post_relin.nis_chi2 >= pred_nis_live - 1e-12
    assert est2.snapshot().miscalibration_flag is True
    # Direct relinearize() without _from_online_update MUST also refuse to silence active alarm!
    snap_direct = est2.relinearize(now_s=w_anom.t_end_s)
    assert snap_direct.miscalibration_flag is True
    assert snap_direct.covariance_inflated is True
    assert snap_direct.nis_chi2 >= pred_nis_live - 1e-12


def test_e1_window_codex_p2_2_overlapping_supports_match_dense_cholesky_exact() -> None:
    """Codex P2-2: Overlapping OU supports match dense batch Cholesky <1e-12 (incl. [-1, 10] 0.775888)."""
    tau_ou = 20.0
    tau_corr = 120.0
    sigma_ou = 0.035
    v_corr = 0.015**2
    ou2 = sigma_ou * sigma_ou

    # Case A: Exact Codex counterexample — sparse Tf_bot at [-1, 10], windows [0, 3] and [3.6, 6.6]
    ts_fb = np.array([-1.0, 10.0], dtype=np.float64)
    fb0_t, fb0_w = exact_trapezoidal_weights(ts_fb, 0.0, 3.0)
    fb1_t, fb1_w = exact_trapezoidal_weights(ts_fb, 3.6, 6.6)
    k_fb = np.exp(-np.abs(fb0_t[:, None] - fb1_t[None, :]) / tau_ou)
    true_unit_cov = float(fb0_w @ (k_fb @ fb1_w))
    assert abs(true_unit_cov - 0.775888) < 1e-5

    t2_0_t, t2_0_w = np.array([0.0, 1.5, 3.0]), np.array([0.25, 0.5, 0.25])
    t2_1_t, t2_1_w = np.array([3.6, 5.1, 6.6]), np.array([0.25, 0.5, 0.25])
    specs_a = [
        (3.0, 1.5, 1.4, 1.2, 1.6, (t2_0_t, t2_0_w), (fb0_t, fb0_w)),
        (6.6, 5.1, 1.1, 0.9, 1.3, (t2_1_t, t2_1_w), (fb1_t, fb1_w)),
    ]
    rng = np.random.default_rng(22)
    r_a = rng.standard_normal(4)
    g_a = rng.standard_normal(4)
    J_a = np.eye(4, dtype=np.float64)

    S_a = np.zeros((4, 4), dtype=np.float64)
    for i, (_, tmi, afi, asi, bsi, (t2i, w2i), (fbi, wbi)) in enumerate(specs_a):
        for j, (_, tmj, afj, asj, bsj, (t2j, w2j), (fbj, wbj)) in enumerate(specs_a):
            c2 = ou2 * float(w2i @ (np.exp(-np.abs(t2i[:, None] - t2j[None, :]) / tau_ou) @ w2j))
            cb = ou2 * float(wbi @ (np.exp(-np.abs(fbi[:, None] - fbj[None, :]) / tau_ou) @ wbj))
            rc = math.exp(-abs(tmi - tmj) / tau_corr)
            l2i, lbi = np.array([afi, -bsi]), np.array([afi, -asi])
            l2j, lbj = np.array([afj, -bsj]), np.array([afj, -asj])
            blk = np.outer(l2i, l2j) * c2 + np.outer(lbi, lbj) * cb
            blk[0, 0] += 0.25 * v_corr * rc
            blk[1, 1] += v_corr * rc
            if i == j:
                blk += np.diag([2e-3, 1.5e-3]) + np.outer(l2i, l2i) * 5e-5 + np.outer(lbi, lbi) * 4e-5
            S_a[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = blk
    S_a = 0.5 * (S_a + S_a.T)
    S_a[np.diag_indices(4)] += 1e-10
    L_a = np.linalg.cholesky(S_a)
    z_a_dense = solve_triangular(L_a, r_a, lower=True)
    g_a_dense = solve_triangular(L_a, g_a, lower=True)
    W_a_dense = solve_triangular(L_a, J_a, lower=True)

    kf_a = _Joint2x2OuWhitenerState()
    z_a_kf, g_a_kf, W_a_rows = [], [], []
    for i, (tei, tmi, afi, asi, bsi, tw2i, twbi) in enumerate(specs_a):
        zw, Gw, gw, _, _ = kf_a.step(
            t_end_s=tei,
            t_mid_s=tmi,
            r_vec=r_a[2 * i : 2 * i + 2],
            J_mat=J_a[2 * i : 2 * i + 2],
            g_nl_vec=g_a[2 * i : 2 * i + 2],
            a_f=afi,
            a_s=asi,
            b_s=bsi,
            v_f_base=2e-3,
            v_s_base=1.5e-3,
            v_c_ind=9e-5,
            v_t2_ind=5e-5,
            v_tfb_ind=4e-5,
            v_qc_quad=0.0,
            t2_tw=tw2i,
            fb_tw=twbi,
            sigma_ou_k=sigma_ou,
            v_corr=v_corr,
            tau_ou=tau_ou,
            tau_corr=tau_corr,
        )
        z_a_kf.extend(zw.tolist())
        g_a_kf.extend(gw.tolist())
        W_a_rows.append(Gw)
    assert kf_a.had_support_overlap is True
    assert float(np.max(np.abs(np.asarray(z_a_kf) - z_a_dense))) < 1e-12
    assert float(np.max(np.abs(np.asarray(g_a_kf) - g_a_dense))) < 1e-12
    assert float(np.max(np.abs(np.vstack(W_a_rows) - W_a_dense))) < 1e-12

    # Case B: Series of 19 overlapping windows (0.8 s support overlap, mixing 2D & 1D windows)
    n_win = 19
    ts_grid = np.linspace(0.0, 90.0, 451)
    win_specs = []
    for k in range(n_win):
        ta = 4.0 * k
        tb = ta + 4.8  # 0.8 s overlap with previous window!
        t2k, w2k = exact_trapezoidal_weights(ts_grid, ta, tb)
        fbk, wbk = exact_trapezoidal_weights(ts_grid[::3], ta, tb)
        has_s2 = k != 17  # include a 1D fix-only transition inside the overlapping sequence
        win_specs.append(
            (
                tb,
                0.5 * (ta + tb),
                float(rng.uniform(0.6, 2.2)),
                float(rng.uniform(0.5, 1.8)) if has_s2 else None,
                float(rng.uniform(0.8, 3.0)) if has_s2 else None,
                (t2k, w2k),
                (fbk, wbk),
            )
        )
    row_slices: list[tuple[int, int]] = []
    n_tot = 0
    for sp in win_specs:
        mk = 2 if sp[3] is not None else 1
        row_slices.append((n_tot, n_tot + mk))
        n_tot += mk
    S_b = np.zeros((n_tot, n_tot), dtype=np.float64)
    for i, (_, tmi, afi, asi, bsi, (t2i, w2i), (fbi, wbi)) in enumerate(win_specs):
        li = np.array([afi, -bsi]) if bsi is not None else np.array([afi])
        lbi = np.array([afi, -asi]) if asi is not None else np.array([afi])
        i0, i1 = row_slices[i]
        for j, (_, tmj, afj, asj, bsj, (t2j, w2j), (fbj, wbj)) in enumerate(win_specs):
            lj = np.array([afj, -bsj]) if bsj is not None else np.array([afj])
            lbj = np.array([afj, -asj]) if asj is not None else np.array([afj])
            j0, j1 = row_slices[j]
            c2 = ou2 * float(w2i @ (np.exp(-np.abs(t2i[:, None] - t2j[None, :]) / tau_ou) @ w2j))
            cb = ou2 * float(wbi @ (np.exp(-np.abs(fbi[:, None] - fbj[None, :]) / tau_ou) @ wbj))
            rc = math.exp(-abs(tmi - tmj) / tau_corr)
            blk = np.outer(li, lj) * c2 + np.outer(lbi, lbj) * cb
            blk[0, 0] += 0.25 * v_corr * rc
            if (i1 - i0) == 2 and (j1 - j0) == 2:
                blk[1, 1] += v_corr * rc
            if i == j:
                diag_base = np.diag([2e-3, 1.5e-3]) if (i1 - i0) == 2 else np.array([[2e-3]])
                blk += diag_base + np.outer(li, li) * 5e-5 + np.outer(lbi, lbi) * 4e-5
            S_b[i0:i1, j0:j1] = blk
    S_b = 0.5 * (S_b + S_b.T)
    S_b[np.diag_indices(n_tot)] += 1e-10
    L_b = np.linalg.cholesky(S_b)
    W_b_dense = solve_triangular(L_b, np.eye(n_tot, dtype=np.float64), lower=True)

    kf_b = _Joint2x2OuWhitenerState()
    W_b_rows: list[np.ndarray] = []
    for i, (tei, tmi, afi, asi, bsi, tw2i, twbi) in enumerate(win_specs):
        i0, i1 = row_slices[i]
        mk = i1 - i0
        J_id = np.zeros((mk, n_tot), dtype=np.float64)
        for c in range(mk):
            J_id[c, i0 + c] = 1.0
        _, Gw, _, _, _ = kf_b.step(
            t_end_s=tei,
            t_mid_s=tmi,
            r_vec=np.zeros(mk, dtype=np.float64),
            J_mat=J_id,
            g_nl_vec=np.zeros(mk, dtype=np.float64),
            a_f=afi,
            a_s=asi,
            b_s=bsi,
            v_f_base=2e-3,
            v_s_base=(1.5e-3 if mk == 2 else None),
            v_c_ind=9e-5,
            v_t2_ind=5e-5,
            v_tfb_ind=4e-5,
            v_qc_quad=0.0,
            t2_tw=tw2i,
            fb_tw=twbi,
            sigma_ou_k=sigma_ou,
            v_corr=v_corr,
            tau_ou=tau_ou,
            tau_corr=tau_corr,
        )
        W_b_rows.append(Gw)
    W_b_kf = np.vstack(W_b_rows)
    rel_err_19 = float(np.linalg.norm(W_b_kf - W_b_dense) / np.linalg.norm(W_b_dense))
    assert kf_b.had_support_overlap is True
    assert rel_err_19 < 1e-12, f"19-window overlap parity error {rel_err_19:.3e}"
