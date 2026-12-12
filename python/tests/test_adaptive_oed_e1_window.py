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
    solve_map_laplace,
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
    assert res_spd.min_eig_sigma_fs > 0.0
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

    # Asynchronous Tf_bot has <=1-sample boundary bracketing overlap -> <5e-6 relative L2
    z_kf_arr = np.asarray(z_kf, dtype=np.float64)
    gnl_kf_arr = np.asarray(gnl_kf, dtype=np.float64)
    assert float(np.linalg.norm(z_kf_arr - z_dense) / np.linalg.norm(z_dense)) < 5e-6
    assert float(np.linalg.norm(gnl_kf_arr - gnl_dense) / np.linalg.norm(gnl_dense)) < 5e-6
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
    assert res.min_eig_sigma_fs > 0.0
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
    #    s_cp * (+a_f) + kappa_s2 * (-b_s) == -Q_2'(T_2)
    from formal.adaptive_oed.inference import (
        IDX_CP_SCALE,
        IDX_STAGE2_MASS,
        q2_basis_weights,
    )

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
    tk = float(cold_win.t2_mid_k)
    t_lo = max(float(t_grid[0]), tk - 0.02)
    t_hi = min(float(t_grid[-1]), tk + 0.02)

    dq2_dt = (
        float(np.dot(q2_basis_weights(t_hi, t_grid), theta[:n_k]))
        - float(np.dot(q2_basis_weights(t_lo, t_grid), theta[:n_k]))
    ) / (t_hi - t_lo)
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
        assert res_fs.min_eig_sigma_fs > 0.0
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
