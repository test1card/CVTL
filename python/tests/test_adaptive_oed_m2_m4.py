"""Comprehensive tests for OED2 M2 (inference.py), M3 (windows.py), and M4 (planner.py).

Covers:
- Strict causality (atomic future-leakage rejection even on empty ledger) & exact deduplication
- Honest ZOH power integration (no backward extrapolation, exact w^T Sigma w variance)
- Common-boundary 3-zone fixture alignment & exact analytical Jacobians vs finite differences
- Sequential vs retrospective batch MAP + Laplace agreement (prior added once) & strict SPD
- Matched-model SBC across fresh unseen seeds on BOTH free (P=0) and causal heated schedules
  with untruncated prior draws and zero truth leakage
- Paired (Q2, B0) gauge-invariance counterexample
- Joint AssemblyPriorSpec inference, Schur conditional SD gains D_g [mW], unidentifiable params,
  and informative power excitation
- Out-of-model NIS chi-square miscalibration detection & SPD covariance inflation
- Continuous M3 window coefficients (zero band jumps) + posterior assembly propagation
- Unified M4 stopping rule including skipped-4.5K counterexample
- Hard warm heater & no-reversal guards, deadline fallback, deterministic replay & 5 Hz latency
- End-to-end CoupledCryoPlant integration (dev & stress) + B0/B1/B2 BeliefEstimatorProtocol
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "python" / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest
from formal.adaptive_oed.baselines import (
    B0StationaryController,
    B1FreeCooldownController,
    B2CvtlController,
    audit_continuous_heating,
)
from formal.adaptive_oed.contracts import (
    AssemblyPriorSpec,
    BeliefSnapshot,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.inference import (
    DEFAULT_T_GRID_K,
    IDX_B0,
    IDX_BG_FIX_FRAC,
    IDX_CONTACT_EXP,
    IDX_CP_SCALE,
    IDX_CU_RRR,
    IDX_LN_G20,
    IDX_LN_HEATER_G,
    IDX_LN_K_SCALE,
    IDX_LN_POWER_GAIN,
    IDX_LN_RAD,
    IDX_STAGE2_MASS,
    N_ASSEMBLY_PARAMS,
    SIGMA_SB,
    CartridgeWindowInput,
    ColdTailEstimate,
    FastNode0EnthalpyTable,
    NoiseModelConfig,
    PriorSpec,
    SequentialBayesianEstimator,
    UnifiedCartridgeState,
    _CausalWindowBuilder,
    _forward_window_channels,
    batch_map_laplace,
    build_prior_from_assembly,
    copper_cp_j_per_kg_k,
    estimate_local_cold_tail,
    integrate_power_zoh,
    predict_information_gain,
    propagate_cartridge_window,
    q2_basis_weights,
    q2_prior_curve_w,
    ss304_cp_j_per_kg_k,
)
from formal.adaptive_oed.physics import true_q2_curve_w
from formal.adaptive_oed.planner import (
    HEATER_THERMAL_MARGIN_K,
    WORST_HEATER_CONTACT_W_PER_K,
    B3FrozenPlanner,
    Oed2Planner,
    PlannerConfig,
    _interp_q2_and_sd,
    apply_physical_guards,
    continuous_domain_coverage_frac,
    evaluate_stopping_rule,
    transfer_belief_for_repeat,
)
from formal.adaptive_oed.plant import (
    CoupledCryoPlant,
    make_benchmark_scenarios,
)
from formal.adaptive_oed.windows import (
    WindowPhysicsConfig,
    continuous_budget_coefficients,
    select_window,
)
from scipy.stats import norm


def _simulate_single_node_cooldown(
    *,
    theta_true: np.ndarray,
    config: PlantConfig,
    noise: NoiseModelConfig,
    seed: int,
    t_start_k: float = 285.0,
    t_end_k: float = 4.4,
    power_schedule_fn=None,
    extra_discrepancy_fn=None,
    max_time_s: float = 12_000.0,
) -> tuple[list[tuple[PlantState, list[InputEvent]]], ObservationLedger]:
    """Generate a matched single-node cooldown with causal power schedule (zero truth leakage)."""
    rng = np.random.default_rng(seed)
    n_knots = len(DEFAULT_T_GRID_K)
    q2_knots = theta_true[:n_knots]
    b0 = float(theta_true[n_knots + IDX_B0])
    eps_a = math.exp(float(np.clip(theta_true[n_knots + IDX_LN_RAD], -14.0, 0.0)))
    s_cp = max(float(theta_true[n_knots + IDX_CP_SCALE]), 0.35)
    m_s2 = max(float(theta_true[n_knots + IDX_STAGE2_MASS]), 0.05)

    m_fix_cu = config.assembly_prior.fixture_mass_cu_kg_mean
    m_fix_ss = noise.ss304_fixture_kg
    m_s2_ss = noise.ss304_stage2_kg

    dt_meas = config.ls218_poll_interval_s
    t_now = 0.0
    t2 = float(t_start_k)
    conv_id = 0

    ou_t = float(rng.normal(0.0, noise.ou_k)) if noise.ou_k > 0.0 else 0.0
    ou_res = float(rng.normal(0.0, noise.corr_residual_w)) if noise.corr_residual_w > 0.0 else 0.0
    rho_t = math.exp(-dt_meas / max(noise.ou_tau_s, 1e-3))
    rho_r = math.exp(-dt_meas / max(noise.corr_residual_tau_s, 1e-3))
    sd_ou_t = noise.ou_k * math.sqrt(max(1.0 - rho_t * rho_t, 0.0))
    sd_ou_r = noise.corr_residual_w * math.sqrt(max(1.0 - rho_r * rho_r, 0.0))

    ledger = ObservationLedger()
    steps: list[tuple[PlantState, list[InputEvent]]] = []

    n_sub = 8
    dt_sub = dt_meas / n_sub
    cold_stall_ticks = 0
    while t_now < max_time_s and t2 > t_end_k:
        t_screen = max(78.0, 78.0 + 0.72 * (t2 - 4.5))
        t2_meas = t2 + ou_t + (float(rng.normal(0.0, noise.white_k)) if noise.white_k > 0.0 else 0.0)
        # Power schedule depends ONLY on causal (t_now, t2_meas) — NEVER hidden truth!
        p_h = 0.0 if power_schedule_fn is None else float(power_schedule_fn(t_now, t2_meas))
        p_sig = noise.power_noise_w + noise.power_rel_noise * abs(p_h)
        p_meas = max(0.0, p_h + (float(rng.normal(0.0, p_sig)) if p_sig > 0.0 else 0.0))

        evs = [
            InputEvent(
                channel="T2",
                conversion_id=conv_id,
                sample_time_s=t_now,
                available_time_s=t_now + 0.05,
                aperture_s=0.06,
                value=t2_meas,
                unit="K",
            ),
            InputEvent(
                channel="T_screen",
                conversion_id=conv_id,
                sample_time_s=t_now,
                available_time_s=t_now + 0.05,
                aperture_s=0.06,
                value=t_screen,
                unit="K",
            ),
            InputEvent(
                channel="P_total",
                conversion_id=conv_id,
                sample_time_s=t_now,
                available_time_s=t_now + 0.05,
                aperture_s=0.02,
                value=p_meas,
                unit="W",
            ),
        ]
        now_avail = t_now + 0.06
        accepted = ledger.ingest(evs, now_avail)
        state = PlantState(
            now_s=now_avail,
            last_applied_power_w=p_h,
            power_a_w=0.5 * p_h,
            power_b_w=0.5 * p_h,
            t2_latest_k=t2_meas,
            t1_latest_k=t_screen,
            tf_top_latest_k=None,
            tf_mid_latest_k=None,
            tf_bot_latest_k=None,
            t_screen_latest_k=t_screen,
            heater_temp_est_k=t2_meas + p_h / 0.85,
        )
        steps.append((state, accepted))

        t2_prev = t2
        for _ in range(n_sub):
            t_scr_s = max(78.0, 78.0 + 0.72 * (t2 - 4.5))
            phi_s = q2_basis_weights(t2, DEFAULT_T_GRID_K)
            q2_s = float(np.dot(phi_s, q2_knots))
            rad_s = eps_a * SIGMA_SB * (t_scr_s**4 - t2**4)
            disc_s = 0.0 if extra_discrepancy_fn is None else float(extra_discrepancy_fn(t_now, t2))
            cp_cu = copper_cp_j_per_kg_k(t2)
            cp_ss = ss304_cp_j_per_kg_k(t2)
            c_true = max(s_cp * (m_fix_cu * cp_cu + m_fix_ss * cp_ss) + m_s2 * cp_cu + s_cp * m_s2_ss * cp_ss, 0.15)
            q_net_true = p_h + b0 + rad_s + disc_s + ou_res - q2_s
            t2 = max(t_end_k - 0.02, min(310.0, t2 + (q_net_true / c_true) * dt_sub))

        if noise.ou_k > 0.0:
            ou_t = rho_t * ou_t + float(rng.normal(0.0, sd_ou_t))
        if noise.corr_residual_w > 0.0:
            ou_res = rho_r * ou_res + float(rng.normal(0.0, sd_ou_r))
        t_now += dt_meas
        conv_id += 1

        if t2 >= t2_prev - 1e-7 and t2 < 6.0:
            cold_stall_ticks += 1
            if cold_stall_ticks >= 25:
                break
        else:
            cold_stall_ticks = 0

    return steps, ledger


# ---------------------------------------------------------------------------
# M2: Causality, Deduplication, Power ZOH, Jacobians, SBC, Gauge, Joint Assembly
# ---------------------------------------------------------------------------


def test_deduplication_invariance_exact_and_future_leakage_rejected() -> None:
    """Duplicate polls leave posterior bit-for-bit unchanged; future events raise ValueError atomically."""
    config = PlantConfig()
    prior = build_prior_from_assembly(config.assembly_prior)
    noise = NoiseModelConfig(gm_ripple_k=0.0, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0)

    # 1. Atomic future-leakage rejection even when ledger is empty at t=0
    empty_est = SequentialBayesianEstimator(config, prior=prior, noise=noise)
    empty_ledger = ObservationLedger()
    t0_state = PlantState(
        now_s=0.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=297.0,
        t1_latest_k=297.0,
        tf_top_latest_k=None,
        tf_mid_latest_k=None,
        tf_bot_latest_k=None,
        t_screen_latest_k=297.0,
        heater_temp_est_k=297.0,
    )
    future_ev = InputEvent("T2", 1, 9.9, 10.0, 0.05, 290.0, "K")
    mean_init = empty_est.posterior_mean.copy()
    with pytest.raises(ValueError, match="future leakage"):
        empty_est.update(t0_state, [future_ev], empty_ledger)
    assert np.array_equal(empty_est.posterior_mean, mean_init)
    assert empty_est.snapshot().unique_conversions == 0

    # Non-finite state.now_s also rejected
    nan_state = PlantState(
        now_s=float("nan"),
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=297.0,
        t1_latest_k=None,
        tf_top_latest_k=None,
        tf_mid_latest_k=None,
        tf_bot_latest_k=None,
        t_screen_latest_k=None,
        heater_temp_est_k=None,
    )
    with pytest.raises(ValueError, match="finite"):
        empty_est.update(nan_state, [], empty_ledger)

    # 2. Exact deduplication invariance
    steps, ledger = _simulate_single_node_cooldown(
        theta_true=prior.mean,
        config=config,
        noise=noise,
        seed=101,
        t_start_k=120.0,
        t_end_k=60.0,
        max_time_s=600.0,
    )
    est = SequentialBayesianEstimator(config, prior=prior, noise=noise)
    for st, evs in steps:
        est.update(st, evs, ledger)

    assert len(est.windows) >= 5
    mean_before = est.posterior_mean.copy()
    cov_before = est.posterior_cov.copy()
    snap_before = est.snapshot()

    dup_state, dup_events = steps[-1]
    duplicates_before = ledger.duplicate_count
    for _ in range(25):
        accepted = ledger.ingest(dup_events, dup_state.now_s + 1.0)
        assert accepted == []
        snap_after = est.update(dup_state, dup_events, ledger)
        assert np.array_equal(est.posterior_mean, mean_before)
        assert np.array_equal(est.posterior_cov, cov_before)
        assert snap_after == snap_before
    assert {ev.channel for ev in dup_events} == {"P_total", "T2", "T_screen"}
    assert ledger.duplicate_count - duplicates_before == 25 * len(dup_events)
    assert ledger.conflict_count == 0


def test_power_zoh_no_backward_extrapolation_and_weighted_variance() -> None:
    """Single sample 10 W at t=9s MUST NOT extrapolate backward to [0,10]s; variance uses w^T Sigma w."""
    # Case 1: Single 10 W sample at t=9s over [0, 10]s -> [0, 9]s is unknown (NOT 10 W!)
    res = integrate_power_zoh(
        times=[9.0],
        vals=[10.0],
        t_start=0.0,
        t_end=10.0,
        power_noise_w=0.01,
        power_rel_noise=0.0,
    )
    assert math.isclose(res.power_avg_w, 1.0, abs_tol=1e-9)
    assert math.isclose(res.covered_frac, 0.1, abs_tol=1e-9)
    assert math.isclose(res.unknown_duration_s, 9.0, abs_tol=1e-9)
    # Unknown [0, 9]s segment must contribute honest large variance (not tiny 0.01^2!)
    assert res.var_w2 > 50.0

    # Case 2: Unequal segment weights (9s + 1s) vs equal segments (5s + 5s)
    # For w = (0.9, 0.1): sum w_i^2 = 0.82 > 0.50 (equal weights)
    res_uneq = integrate_power_zoh(
        times=[0.0, 9.0],
        vals=[5.0, 5.0],
        t_start=0.0,
        t_end=10.0,
        power_noise_w=0.1,
        power_rel_noise=0.0,
        max_hold_gap_s=20.0,
    )
    res_eq = integrate_power_zoh(
        times=[0.0, 5.0],
        vals=[5.0, 5.0],
        t_start=0.0,
        t_end=10.0,
        power_noise_w=0.1,
        power_rel_noise=0.0,
        max_hold_gap_s=20.0,
    )
    assert math.isclose(res_uneq.power_avg_w, 5.0, abs_tol=1e-12)
    assert math.isclose(res_uneq.var_w2, 0.82 * 0.01, rel_tol=1e-9)
    assert math.isclose(res_eq.var_w2, 0.50 * 0.01, rel_tol=1e-9)
    assert res_uneq.var_w2 > res_eq.var_w2


def test_forward_channel_jacobians_match_finite_differences() -> None:
    """Exact 24-dim analytical Jacobians match central FD across fix/s2/grad/tot + BE energy conservation."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig()
    plant = CoupledCryoPlant(sc, cfg)
    st = plant.state()
    led = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    for k in range(100):
        evs = led.ingest(plant.observe(), st.now_s)
        est.update(st, evs, led)
        st = plant.advance(10.0 if 25 <= k < 60 else 0.0, 1.0)
    assert len(est.windows) >= 5

    th = est.posterior_mean.copy()
    n_k = est.prior.n_knots
    assert th.size == n_k + N_ASSEMBLY_PARAMS == n_k + 11
    th[n_k + IDX_BG_FIX_FRAC] = 0.42
    th[n_k + IDX_LN_POWER_GAIN] = 0.003

    def _eval_vec(theta_v: np.ndarray, windows_sub) -> tuple[np.ndarray, np.ndarray]:
        cart = UnifiedCartridgeState()
        ys, js = [], []
        for w in windows_sub:
            for _, _, pr, jac, _, _ in _forward_window_channels(theta_v, w, n_k, cart):
                ys.append(pr)
                js.append(jac)
        return np.asarray(ys, dtype=np.float64), np.asarray(js, dtype=np.float64)

    # 1. Warm P=0 + stepped heating 5-node coupled windows (fix, s2, grad)
    _, j_an = _eval_vec(th, est.windows[:5])
    j_fd = np.zeros_like(j_an)
    eps = 1e-6
    for col in range(th.size):
        tp = th.copy()
        tm = th.copy()
        tp[col] += eps
        tm[col] -= eps
        j_fd[:, col] = (_eval_vec(tp, est.windows[:5])[0] - _eval_vec(tm, est.windows[:5])[0]) / (2.0 * eps)
    assert float(np.max(np.abs(j_an - j_fd))) < 1e-5

    # 2. Cold 14 -> 2.9 K regime (verifies L-stable BE zero ringing & exact cold Jacobians)
    from dataclasses import replace

    sc_cold = replace(make_benchmark_scenarios()[0], screen_init_k=58.0)
    cfg_cold = PlantConfig(t_init_k=14.0)
    p_cold = CoupledCryoPlant(sc_cold, cfg_cold)
    st_c = p_cold.state()
    led_c = ObservationLedger()
    est_c = SequentialBayesianEstimator(cfg_cold)
    for k in range(50):
        evs = led_c.ingest(p_cold.observe(), st_c.now_s)
        est_c.update(st_c, evs, led_c)
        st_c = p_cold.advance(0.6 if k < 20 else 0.0, 1.0)
    assert len(est_c.windows) >= 2
    assert min(w.t2_end_k for w in est_c.windows) < 5.0
    _, jc_an = _eval_vec(th, est_c.windows)
    jc_fd = np.zeros_like(jc_an)
    for col in range(th.size):
        tp = th.copy()
        tm = th.copy()
        tp[col] += eps
        tm[col] -= eps
        jc_fd[:, col] = (_eval_vec(tp, est_c.windows)[0] - _eval_vec(tm, est_c.windows)[0]) / (2.0 * eps)
    assert float(np.max(np.abs(jc_an - jc_fd))) < 1e-5

    # 3. Single-node total-balance (`tot`) 24-dim Jacobian including ln_power_gain
    _, led_s = _simulate_single_node_cooldown(
        theta_true=th,
        config=cfg,
        noise=NoiseModelConfig(gm_ripple_k=0.0, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0),
        seed=707,
        t_start_k=140.0,
        t_end_k=110.0,
        power_schedule_fn=lambda t_s, _t2: 8.0 if t_s >= 30.0 else 0.0,
        max_time_s=400.0,
    )
    b_s = _CausalWindowBuilder(cfg, NoiseModelConfig(gm_ripple_k=0.0))
    for ev in led_s.events:
        b_s.ingest_event(ev)
    wins_s = b_s.try_seal_windows(flush_final=True)
    assert len(wins_s) >= 2
    _, js_an = _eval_vec(th, wins_s[:3])
    js_fd = np.zeros_like(js_an)
    for col in range(th.size):
        tp = th.copy()
        tm = th.copy()
        tp[col] += eps
        tm[col] -= eps
        js_fd[:, col] = (_eval_vec(tp, wins_s[:3])[0] - _eval_vec(tm, wins_s[:3])[0]) / (2.0 * eps)
    assert float(np.max(np.abs(js_an - js_fd))) < 1e-5

    # 4. Exact Node-0 BE energy conservation & zero cold-end oscillatory ringing at 2.9 K
    tbl = FastNode0EnthalpyTable()
    st_ring = UnifiedCartridgeState(t_s=0.0, t_h_k=5.0, tf_top_k=2.9, initialized=True)
    w_cold = CartridgeWindowInput(
        t_start_s=0.0,
        t_end_s=10.0,
        tf_top_start_k=2.9,
        tf_top_end_k=2.9,
        power_avg_w=0.0,
    )
    out_c = propagate_cartridge_window(
        st_ring, w_cold, s_cp=1.0, ln_gh=math.log(0.85), ln_pg=0.0, table=tbl
    )
    # L-stability: strictly monotone decay toward 2.9 K (never rings below 2.9 K!)
    assert 2.9 <= out_c.t_h_end_k < 5.0
    # Exact energy conservation: q01_bar == (P_eff - dH_0) / L and q01_bar == q01_integral to machine precision
    dh0_exact = tbl.eval_h_and_c(out_c.t_h_end_k)[0] - tbl.eval_h_and_c(5.0)[0]
    assert abs(out_c.q01_bar_w - (0.0 - dh0_exact) / 10.0) < 1e-12
    assert abs(out_c.q01_bar_w - out_c.q01_integral_w) < 1e-12


def test_sequential_vs_batch_map_laplace_agreement_and_psd() -> None:
    """Sequential estimator agrees with retrospective batch MAP+Laplace and stays symmetric SPD."""
    config = PlantConfig()
    prior = build_prior_from_assembly(config.assembly_prior)
    noise = NoiseModelConfig(gm_ripple_k=0.0, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0)

    theta_true = prior.mean.copy()
    theta_true[: len(DEFAULT_T_GRID_K)] *= 1.07
    theta_true[len(DEFAULT_T_GRID_K) + IDX_B0] = 0.14
    theta_true[len(DEFAULT_T_GRID_K) + IDX_CP_SCALE] = 1.04

    def causal_power(t_s: float, t2_meas_k: float) -> float:
        if 80.0 <= t_s <= 140.0 or 260.0 <= t_s <= 320.0:
            return 10.0 if t2_meas_k > 30.0 else 0.0
        return 0.0

    steps, ledger = _simulate_single_node_cooldown(
        theta_true=theta_true,
        config=config,
        noise=noise,
        seed=202,
        t_start_k=220.0,
        t_end_k=12.0,
        power_schedule_fn=causal_power,
        max_time_s=4500.0,
    )
    est = SequentialBayesianEstimator(config, prior=prior, noise=noise, relin_every_windows=12)
    for idx, (st, evs) in enumerate(steps):
        est.update(st, evs, ledger)
        if idx % 200 == 0:
            cov = est.posterior_cov
            assert cov.shape == (prior.dim, prior.dim)
            assert np.allclose(cov, cov.T, atol=1e-12)
            assert float(np.min(np.linalg.eigvalsh(cov))) > 0.0

    seq_snap = est.relinearize(now_s=steps[-1][0].now_s, max_iters=20, tol=1e-8)
    retro_res = est.retrospective_map(now_s=steps[-1][0].now_s)
    batch_res = batch_map_laplace(ledger, config, prior=prior, noise=noise, now_s=steps[-1][0].now_s)

    assert len(est.windows) == batch_res.n_windows
    assert np.allclose(est.posterior_mean, batch_res.theta_map, rtol=5e-3, atol=2e-2)
    assert np.allclose(est.raw_posterior_cov, batch_res.cov, rtol=5e-3, atol=5e-3)
    assert np.allclose(retro_res.theta_map, batch_res.theta_map, rtol=5e-3, atol=2e-2)
    assert seq_snap.visited_mask == batch_res.visited_mask

    # Strict causality prefix check on batch_map_laplace(..., now_s=...)
    batch_t0 = batch_map_laplace(ledger, config, prior=prior, noise=noise, now_s=0.0)
    assert batch_t0.n_windows == 0
    assert batch_t0.snapshot.unique_conversions == 0
    assert np.allclose(batch_t0.theta_map, prior.mean, atol=1e-12)
    t_mid = 0.25 * steps[-1][0].now_s
    batch_mid = batch_map_laplace(ledger, config, prior=prior, noise=noise, now_s=t_mid)
    assert 0 < batch_mid.n_windows < batch_res.n_windows
    assert batch_mid.snapshot.unique_conversions == sum(
        1 for ev in ledger.events if ev.available_time_s <= t_mid + 1e-12
    )


def test_unvisited_knots_keep_full_prior_uncertainty() -> None:
    """Partial cooldown over [175, 285] K must leave unvisited cold knots at full prior SD."""
    config = PlantConfig()
    prior = build_prior_from_assembly(config.assembly_prior)
    noise = NoiseModelConfig(gm_ripple_k=0.0, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0)
    steps, ledger = _simulate_single_node_cooldown(
        theta_true=prior.mean,
        config=config,
        noise=noise,
        seed=303,
        t_start_k=285.0,
        t_end_k=175.0,
        max_time_s=1200.0,
    )
    est = SequentialBayesianEstimator(config, prior=prior, noise=noise)
    for st, evs in steps:
        est.update(st, evs, ledger)
    snap = est.snapshot()

    for i, tk in enumerate(snap.t_grid_k):
        if tk <= 110.0:
            assert snap.visited_mask[i] is False
            assert snap.q2_sd_w[i] >= float(prior.q2_prior_sd[i]) - 1e-12
    assert any(snap.visited_mask[i] for i, tk in enumerate(snap.t_grid_k) if tk >= 170.0)


def test_matched_model_sbc_free_and_heated_calibration() -> None:
    """Matched-model SBC on fresh unseen seeds: untruncated prior draws, zero truth leakage.

    Verifies BOTH free cooldown (P=0) AND causal fixed-schedule heated cooldown achieve
    calibrated pointwise 90% coverage, simultaneous 90% coverage, and uniform SBC ranks
    without collapsing on 45..280 K or skipping 4.5 K.
    """
    # Use a well-posed Gaussian prior whose draws stay physically positive without truncation
    ap = AssemblyPriorSpec(
        cu_cp_scale_mean=1.0,
        cu_cp_scale_sd=0.04,
        stage2_mass_cu_kg_mean=0.65,
        stage2_mass_cu_kg_sd=0.06,
        background_b0_w_mean=0.08,
        background_b0_w_sd=0.10,
        rad_eps_a_m2_mean=0.004,
        rad_eps_a_log_sd=0.30,
        q2_prior_rel_sd=0.12,
        q2_prior_floor_w=0.30,
        q2_corr_length_log_t=0.85,
    )
    config = PlantConfig(assembly_prior=ap)
    prior = build_prior_from_assembly(ap)
    noise = NoiseModelConfig(
        white_k=0.002,
        ou_k=0.005,
        ou_tau_s=20.0,
        gm_ripple_k=0.0,
        corr_residual_w=0.02,
        corr_residual_tau_s=20.0,
        ss304_fixture_kg=0.020,
        ss304_stage2_kg=0.080,
        # _simulate_single_node_cooldown holds p_h constant forward over each 2.0 s step (ZOH)
        power_reconstruction="zoh",
    )
    chol = np.linalg.cholesky(prior.cov)
    n_knots = len(DEFAULT_T_GRID_K)
    z90 = 1.6448536269514722
    chi2_90_13 = 19.81192930712796  # chi2.ppf(0.90, df=13)

    def _make_causal_step_power():
        # Purely causal smooth schedule + cold proportional brake (zero truth leakage!)
        # using ONLY public nominal prior curve and measured T2(t).
        hold = {"cold_t0": None, "p_cmd": 0.0, "next_t": 0.0}

        def _sched(t_s: float, t2_meas_k: float) -> float:
            if t2_meas_k < 6.0 and hold["cold_t0"] is None:
                hold["cold_t0"] = t_s
            if hold["cold_t0"] is not None:
                dt_c = t_s - float(hold["cold_t0"])
                if dt_c < 45.0:
                    # Target 4.45 K so the synthetic cold brake genuinely crosses 4.5 K under
                    # strict zero-exterior-tolerance `_compute_visited_mask` (Astra #26 §2).
                    t_tgt = max(4.45, 5.60 - 0.03 * dt_c)
                    return float(
                        np.clip(q2_prior_curve_w(4.65) + 1.8 * (t_tgt - t2_meas_k), 0.0, 4.0)
                    )
                return 0.0
            if t_s >= hold["next_t"] - 1e-9:
                hold["next_t"] = t_s + 20.0
                if t2_meas_k < 22.0:
                    hold["p_cmd"] = 0.65 * q2_prior_curve_w(t2_meas_k)
                else:
                    hold["p_cmd"] = 8.0 if int(t_s // 150.0) % 2 == 1 else 0.0
            return float(hold["p_cmd"])

        return _sched

    for schedule_name, make_p_fn, seed_base, require_cold_45 in (
        ("free_P0", None, 27271, False),
        ("causal_heated", _make_causal_step_power, 37371, True),
    ):
        rng = np.random.default_rng(seed_base)
        pt_hits = 0
        pt_total = 0
        hi_hits = 0
        hi_total = 0
        sim_hits = 0
        cold_45_visited = 0
        ranks: list[float] = []
        n_trials = 16

        for trial in range(n_trials):
            # Strictly untruncated draw from the exact Gaussian prior
            theta_true = prior.mean + chol @ rng.standard_normal(prior.dim)
            p_fn = None if make_p_fn is None else make_p_fn()
            _, ledger = _simulate_single_node_cooldown(
                theta_true=theta_true,
                config=config,
                noise=noise,
                seed=seed_base * 10 + trial,
                t_start_k=285.0,
                t_end_k=4.42,
                power_schedule_fn=p_fn,
                max_time_s=9000.0,
            )
            res = batch_map_laplace(ledger, config, prior=prior, noise=noise)
            snap = res.snapshot
            if snap.visited_mask[0]:
                cold_45_visited += 1
            for k in range(n_knots):
                if snap.visited_mask[k]:
                    pt_total += 1
                    zval = (float(theta_true[k]) - snap.q2_mean_w[k]) / max(snap.q2_sd_w[k], 1e-12)
                    ranks.append(float(norm.cdf(zval)))
                    ok = abs(zval) <= z90
                    pt_hits += int(ok)
                    if DEFAULT_T_GRID_K[k] >= 45.0:
                        hi_total += 1
                        hi_hits += int(ok)
            # Whole-curve simultaneous 90% ellipsoid coverage on Q2
            diff_q = theta_true[:n_knots] - res.theta_map[:n_knots]
            cov_q = res.cov[:n_knots, :n_knots]
            mahal = float(diff_q @ np.linalg.solve(cov_q, diff_q))
            sim_hits += int(mahal <= chi2_90_13)

        pt_cov = pt_hits / max(pt_total, 1)
        hi_cov = hi_hits / max(hi_total, 1)
        sim_cov = sim_hits / n_trials
        rank_mean = float(np.mean(ranks))
        rank_sd = float(np.std(ranks))

        assert pt_total >= n_trials * 9
        if require_cold_45:
            assert cold_45_visited >= int(0.5 * n_trials), (
                f"{schedule_name}: 4.5 K knot rarely visited ({cold_45_visited}/{n_trials})"
            )
        assert 0.72 <= pt_cov <= 0.995, (
            f"{schedule_name}: broken pointwise 90% coverage {pt_cov:.3f} (rank={rank_mean:.3f}+/-{rank_sd:.3f})"
        )
        assert 0.70 <= hi_cov <= 1.0, (
            f"{schedule_name}: collapsed 45..280K 90% coverage {hi_cov:.3f}"
        )
        assert 0.65 <= sim_cov <= 1.0, (
            f"{schedule_name}: collapsed simultaneous 90% coverage {sim_cov:.3f}"
        )


def test_gauge_invariance_q2_background_shift() -> None:
    """Verify all 4 mathematically exact invariants of the (Q2, B0) gauge symmetry.

    In the total-balance / single-sensor observation model (where total B0 enters only as
    Q2 - B0; note: in the multi-node T_obj model with fixed 45/55 split, total-balance y_tot
    carries the exact (Q2 + delta, B0 + delta) symmetry while contact channel y_s2 has exact
    (Q2 + delta, B_2 + delta) symmetry at fixed B_obj):
      1. Observation & forward-model invariance under theta -> theta + delta * v_gauge.
      2. Likelihood / residual vector invariance along v_gauge.
      3. Exact zero Fisher information along v_gauge: v_gauge^T (J^T R^{-1} J) v_gauge == 0.
      4. Posterior prior-dependence along v_gauge:
         - Shifting prior mean along +delta * v_gauge shifts posterior (Q2, B0) by (+delta, +delta)
           while leaving posterior N = Q2 - B0 - q_rad and all posterior covariances invariant.
         - Inflating prior SD(B0) inflates Var(Q2 | y) far more strongly than Var(N | y)
           once data dominates, while keeping background_b0_w unidentifiable.
    """
    delta = 0.75  # W
    n_knots = len(DEFAULT_T_GRID_K)
    noise_zero = NoiseModelConfig(
        white_k=0.0,
        ou_k=0.0,
        gm_ripple_k=0.0,
        power_noise_w=0.0,
        power_rel_noise=0.0,
        corr_residual_w=0.0,
        ss304_fixture_kg=0.0,
        ss304_stage2_kg=0.0,
    )
    # Realistic assembly prior widths (NO artificial pinning of cp_scale or stage2_mass!)
    cfg_wide = PlantConfig(assembly_prior=AssemblyPriorSpec(background_b0_w_sd=0.50))
    cfg_narrow = PlantConfig(assembly_prior=AssemblyPriorSpec(background_b0_w_sd=0.03))
    pr_wide = build_prior_from_assembly(cfg_wide.assembly_prior)
    pr_narrow = build_prior_from_assembly(cfg_narrow.assembly_prior)

    v_gauge = np.zeros(pr_wide.dim, dtype=np.float64)
    v_gauge[:n_knots] = 1.0
    v_gauge[n_knots + IDX_B0] = 1.0

    th_a = pr_wide.mean.copy()
    th_b = th_a + delta * v_gauge

    _, led_a = _simulate_single_node_cooldown(
        theta_true=th_a, config=cfg_wide, noise=noise_zero, seed=55, t_start_k=120.0, t_end_k=60.0
    )
    _, led_b = _simulate_single_node_cooldown(
        theta_true=th_b, config=cfg_wide, noise=noise_zero, seed=55, t_start_k=120.0, t_end_k=60.0
    )
    # 1. Exact observation invariance under (Q2 + delta, B0 + delta)
    t2_a = [ev.value for ev in led_a.channel_series("T2")]
    t2_b = [ev.value for ev in led_b.channel_series("T2")]
    assert len(t2_a) == len(t2_b) and np.allclose(t2_a, t2_b, atol=1e-12)

    # 2 & 3. Exact likelihood invariance & ZERO data Fisher information along v_gauge
    nm_est = NoiseModelConfig(gm_ripple_k=0.0, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0)
    builder = _CausalWindowBuilder(cfg_wide, nm_est)
    wins = []
    for ev in led_a.events:
        builder.ingest_event(ev)
        wins.extend(builder.try_seal_windows())
    wins.extend(builder.try_seal_windows(flush_final=True))
    assert len(wins) >= 5

    fisher_gauge = 0.0
    cart_a = UnifiedCartridgeState()
    cart_b = UnifiedCartridgeState()
    for w in wins:
        _, y_a, pred_a, jac_a, vi_a, vc_a = _forward_window_channels(th_a, w, n_knots, cart_a)[0]
        _, y_b, pred_b, _, _, _ = _forward_window_channels(th_b, w, n_knots, cart_b)[0]
        assert abs(pred_a - pred_b) < 1e-12
        assert abs((y_a - pred_a) - (y_b - pred_b)) < 1e-12
        jv = float(np.dot(jac_a, v_gauge))
        fisher_gauge += (jv * jv) / max(vi_a + vc_a, 1e-12)
    assert fisher_gauge < 1e-20, f"Nonzero Fisher info along gauge direction: {fisher_gauge}"

    # 4a. Exact prior-mean shift invariance of N and equivariance of (Q2, B0)
    pr_shifted = PriorSpec(
        t_grid_k=pr_wide.t_grid_k,
        mean=pr_wide.mean + delta * v_gauge,
        cov=pr_wide.cov.copy(),
        R_prior=pr_wide.R_prior.copy(),
        q2_prior_sd=pr_wide.q2_prior_sd.copy(),
        gp_lengthscale_log_t=pr_wide.gp_lengthscale_log_t,
        assembly_prior=pr_wide.assembly_prior,
    )
    res_wide = batch_map_laplace(led_a, cfg_wide, prior=pr_wide, noise=nm_est)
    res_shifted = batch_map_laplace(led_a, cfg_wide, prior=pr_shifted, noise=nm_est)
    snap_w = res_wide.snapshot
    snap_sh = res_shifted.snapshot

    assert np.allclose(res_shifted.theta_map - res_wide.theta_map, delta * v_gauge, atol=1e-4)
    assert np.allclose(res_shifted.cov, res_wide.cov, atol=1e-6)
    assert abs(snap_sh.net_latest_mean_w - snap_w.net_latest_mean_w) < 1e-4
    assert abs(snap_sh.net_latest_sd_w - snap_w.net_latest_sd_w) < 1e-5

    # 4b. Inflating prior SD(B0) inflates Var(Q2|y) >> Var(N|y); narrow prior != data
    res_narrow = batch_map_laplace(led_a, cfg_narrow, prior=pr_narrow, noise=nm_est)
    snap_n = res_narrow.snapshot
    assert "background_b0_w" in snap_w.unidentifiable_params
    assert snap_w.background_sd_w >= 0.45
    dvar_net = max(0.0, snap_w.net_latest_sd_w**2 - snap_n.net_latest_sd_w**2)
    for i, vis in enumerate(snap_w.visited_mask):
        if vis:
            dvar_q2 = snap_w.q2_sd_w[i] ** 2 - snap_n.q2_sd_w[i] ** 2
            assert dvar_q2 > 0.15  # ~0.50^2 - 0.03^2
            assert dvar_q2 > 10.0 * max(dvar_net, 1e-6)


def test_joint_assembly_prior_schur_sensitivity_and_excitation() -> None:
    """Verify AssemblyPriorSpec responsiveness, separate G_c/m_s2/RRR inference, Schur D_g, & excitation."""
    sc = make_benchmark_scenarios()[5]  # dev_06_low_contact (G_c20 = 0.78 W/K vs default prior 1.15)
    cfg_default = PlantConfig()
    cfg_alt = PlantConfig(
        assembly_prior=AssemblyPriorSpec(
            contact_g20_w_per_k_mean=0.65,
            contact_g20_log_sd=0.25,
            cu_rrr_mean=130.0,
            stage2_mass_cu_kg_mean=0.80,
        )
    )

    # Run coupled cooldown spanning warm -> cold (dt=2s for speed) so G_c(20K) & exp separate
    def _run_coupled(cfg: PlantConfig, excite: bool) -> BeliefSnapshot:
        plant = CoupledCryoPlant(sc, cfg)
        st = plant.state()
        led = ObservationLedger()
        est = SequentialBayesianEstimator(cfg)
        for k in range(1500):
            evs = led.ingest(plant.observe(), st.now_s)
            est.update(st, evs, led)
            if st.t2_latest_k is not None and st.t2_latest_k < 12.0:
                break
            p_cmd = (14.0 if (300 <= k < 380 or 700 <= k < 780) else 0.0) if excite else 0.0
            st = plant.advance(p_cmd, 2.0)
        return est.relinearize(now_s=st.now_s)

    snap_free = _run_coupled(cfg_default, excite=False)
    snap_excite = _run_coupled(cfg_default, excite=True)
    snap_alt = _run_coupled(cfg_alt, excite=False)

    # (a) Changing AssemblyPriorSpec changes prior and posterior
    assert snap_alt.param_prior_mean != snap_free.param_prior_mean
    assert snap_alt.stage2_mass_post_mean_kg != snap_free.stage2_mass_post_mean_kg

    # (b) Physical contact conductance G_c20 inferred cleanly toward true 0.78 W/K (from prior 1.15)
    assert snap_free.contact_g20_post_mean_w_per_k is not None
    assert snap_free.contact_g20_post_sd_w_per_k is not None
    assert abs(snap_free.contact_g20_post_mean_w_per_k - 0.78) < 0.15
    assert snap_free.stage2_mass_post_mean_kg is not None
    assert snap_free.cu_rrr_post_mean is not None

    # (c) Schur conditional SD gains [mW], param sensitivities, top correlations, and unidentifiable populated
    assert len(snap_free.param_names) == N_ASSEMBLY_PARAMS == 11
    assert len(snap_free.q2_conditional_sd_gain_by_group_mw) == 7
    assert any(v > 1.0 for v in snap_free.q2_conditional_sd_gain_by_group_mw.values())
    assert len(snap_free.q2_sensitivity_by_param) == N_ASSEMBLY_PARAMS == 11
    assert len(snap_free.param_corr_top) >= 1
    assert "ln_power_gain" in snap_free.unidentifiable_params  # unexcited P=0 cannot observe Watt-reference gain
    assert "cu_cp_scale" in snap_free.unidentifiable_params  # P=0 exact multiplicative scale symmetry

    # (d) Power excitation reduces cu_cp_scale uncertainty and visited Q2 uncertainty
    cp_sd_free = snap_free.param_post_sd[IDX_CP_SCALE]
    cp_sd_excite = snap_excite.param_post_sd[IDX_CP_SCALE]
    assert cp_sd_excite < cp_sd_free
    vis_both = [
        i for i in range(len(DEFAULT_T_GRID_K)) if snap_free.visited_mask[i] and snap_excite.visited_mask[i]
    ]
    assert vis_both
    mean_sd_free = float(np.mean([snap_free.q2_sd_w[i] for i in vis_both]))
    mean_sd_excite = float(np.mean([snap_excite.q2_sd_w[i] for i in vis_both]))
    assert mean_sd_excite < mean_sd_free


def test_out_of_model_miscalibration_triggers_inflation() -> None:
    """Out-of-model systematic discrepancy MUST trigger miscalibration_flag and covariance inflation."""
    config = PlantConfig()
    prior = build_prior_from_assembly(config.assembly_prior)
    noise = NoiseModelConfig(
        gm_ripple_k=0.0, corr_residual_w=0.01, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0
    )

    def unmodeled_bias(t_s: float, t2_k: float) -> float:
        _ = t2_k
        return 3.0 * math.sin(2.0 * math.pi * t_s / 55.0)

    steps, ledger = _simulate_single_node_cooldown(
        theta_true=prior.mean,
        config=config,
        noise=noise,
        seed=404,
        t_start_k=140.0,
        t_end_k=20.0,
        extra_discrepancy_fn=unmodeled_bias,
        max_time_s=3000.0,
    )
    est = SequentialBayesianEstimator(config, prior=prior, noise=noise)
    for st, evs in steps:
        est.update(st, evs, ledger)
    snap = est.snapshot()

    assert snap.miscalibration_flag is True
    assert snap.covariance_inflated is True
    assert snap.nis_chi2 > 2.2
    raw_sd = np.sqrt(np.diag(est.raw_posterior_cov[: len(DEFAULT_T_GRID_K), : len(DEFAULT_T_GRID_K)]))
    visited_indices = [i for i, v in enumerate(snap.visited_mask) if v]
    assert visited_indices
    for i in visited_indices:
        assert snap.q2_sd_w[i] > float(raw_sd[i]) * 1.15


def test_predict_information_gain_non_mutating() -> None:
    """predict_information_gain predicts sensible SD reduction without mutating live belief."""
    config = PlantConfig()
    prior = build_prior_from_assembly(config.assembly_prior)
    est = SequentialBayesianEstimator(config, prior=prior)
    snap_before = est.snapshot()
    cov_before = est.posterior_cov.copy()

    state = PlantState(
        now_s=100.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=45.0,
        t1_latest_k=90.0,
        tf_top_latest_k=46.0,
        tf_mid_latest_k=45.5,
        tf_bot_latest_k=45.2,
        t_screen_latest_k=90.0,
        heater_temp_est_k=46.0,
    )
    gain = predict_information_gain(
        belief=snap_before,
        candidate_power_w=5.0,
        horizon_s=40.0,
        local_state=state,
        config=config,
        posterior_cov=cov_before,
        posterior_mean=est.posterior_mean,
        prior=prior,
    )

    assert gain.predicted_cooling_rate_k_per_s > 0.0
    assert gain.predicted_span_k > 0.0
    assert gain.sd_reduction_rms_w >= 0.0
    assert est.snapshot() == snap_before
    assert np.array_equal(est.posterior_cov, cov_before)


# ---------------------------------------------------------------------------
# M3: Continuous Adaptive Window Selector tests
# ---------------------------------------------------------------------------


def test_continuous_coefficients_no_band_jumps_and_posterior_propagation() -> None:
    """Physical coefficients vary continuously across 10/30/100 K and use updated belief assembly."""
    config = PlantConfig()
    est = SequentialBayesianEstimator(config)
    belief = est.snapshot()

    for t_boundary in (10.0, 30.0, 100.0):
        b_lo = continuous_budget_coefficients(t_boundary - 0.1, belief, config)
        b_hi = continuous_budget_coefficients(t_boundary + 0.1, belief, config)
        for field_name in (
            "endpoint_error_j",
            "timing_coeff_j_s_per_k",
            "power_floor_w",
            "capacity_error_j_per_k",
            "drift_w_per_s",
            "curve_slope_w_per_k",
            "local_c_j_per_k",
            "local_cu_k_w_per_m_k",
        ):
            v_lo = getattr(b_lo, field_name)
            v_hi = getattr(b_hi, field_name)
            scale = max(abs(v_lo), abs(v_hi), 1e-6)
            rel_jump = abs(v_hi - v_lo) / scale
            assert rel_jump < 0.08, (
                f"Discontinuity in {field_name} across {t_boundary} K: "
                f"{v_lo:.6g} -> {v_hi:.6g} (rel={rel_jump:.3f})"
            )

    # Updating belief assembly parameters MUST propagate into ContinuousBudget (never revert!)
    alt_cfg = PlantConfig(
        assembly_prior=AssemblyPriorSpec(
            contact_g20_w_per_k_mean=2.20,
            cu_rrr_mean=220.0,
            stage2_mass_cu_kg_mean=1.10,
        )
    )
    alt_belief = SequentialBayesianEstimator(alt_cfg).snapshot()
    b_nom = continuous_budget_coefficients(10.0, belief, config)
    b_upd = continuous_budget_coefficients(10.0, alt_belief, config)
    assert b_upd.local_contact_g_w_per_k > b_nom.local_contact_g_w_per_k * 1.5
    assert b_upd.local_c_j_per_k > b_nom.local_c_j_per_k * 1.2
    assert b_upd.local_cu_k_w_per_m_k > b_nom.local_cu_k_w_per_m_k * 1.5


def test_window_shortest_sufficient_optimality() -> None:
    """select_window picks exact shortest feasible L_k <= target_error_w matching brute force."""
    config = PlantConfig(target_sd_w=0.35, target_resolution_k=5.0)
    phys = WindowPhysicsConfig(quantum_s=0.6)
    belief = SequentialBayesianEstimator(config).snapshot()

    temp_k = 25.0
    rate = 0.04
    dec = select_window(
        now_s=100.0,
        temp_k=temp_k,
        cooling_rate_k_per_s=rate,
        belief=belief,
        config=config,
        physics=phys,
        target_error_w=0.35,
        target_span_k=5.0,
        cp_rel_unc_override=0.012,
    )
    assert dec.status == "within_model_budget"
    assert dec.predicted_error_w <= 0.35 + 1e-12
    assert dec.predicted_span_k <= 5.0 + 1e-9
    assert dec.local_c_j_per_k > 0.0

    budget = continuous_budget_coefficients(
        temp_k, belief, config, physics=phys, cp_rel_unc_override=0.012
    )
    assert math.isclose(dec.predicted_error_w, budget.error_at(dec.duration_s, rate), rel_tol=1e-12)
    if dec.duration_s - phys.quantum_s >= 3 * config.ls218_poll_interval_s:
        err_shorter = budget.error_at(dec.duration_s - phys.quantum_s, rate)
        assert err_shorter > 0.35 or dec.reason.startswith("shortest_sufficient_k=0")


def test_window_unreachable_and_unresolved_statuses() -> None:
    """Verify exact handling of budget_unreachable, span_unreachable, and unresolved."""
    config = PlantConfig()
    belief = SequentialBayesianEstimator(config).snapshot()

    dec_budget = select_window(
        now_s=10.0,
        temp_k=120.0,
        cooling_rate_k_per_s=0.08,
        belief=belief,
        config=config,
        target_error_w=1e-4,
        target_span_k=5.0,
    )
    assert dec_budget.status == "budget_unreachable"
    assert dec_budget.predicted_error_w > 1e-4

    dec_span = select_window(
        now_s=10.0,
        temp_k=20.0,
        cooling_rate_k_per_s=5.0,
        belief=belief,
        config=config,
        target_error_w=1.0,
        target_span_k=2.0,
    )
    assert dec_span.status == "span_unreachable"

    dec_unres = select_window(
        now_s=10.0,
        temp_k=float("nan"),
        cooling_rate_k_per_s=0.05,
        belief=belief,
        config=config,
    )
    assert dec_unres.status == "unresolved"


# ---------------------------------------------------------------------------
# M4: Oed2Planner, Guards, Stopping Counterexample, Replay, Latency, E2E
# ---------------------------------------------------------------------------


def test_no_reversal_guard_and_warm_heater_protection() -> None:
    """Hard physical guards enforce warm heater cap (< 305 K @ 0.38 W/K) and no-reversal cap."""
    config = PlantConfig()
    est = SequentialBayesianEstimator(config)
    belief = est.snapshot()

    warm_state = PlantState(
        now_s=10.0,
        last_applied_power_w=30.0,
        power_a_w=15.0,
        power_b_w=15.0,
        t2_latest_k=285.0,
        t1_latest_k=290.0,
        tf_top_latest_k=286.0,
        tf_mid_latest_k=285.5,
        tf_bot_latest_k=285.0,
        t_screen_latest_k=290.0,
        heater_temp_est_k=295.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    g_warm = apply_physical_guards(
        raw_power_w=38.0,
        state=warm_state,
        belief=belief,
        config=config,
        mode="slow_brake",
        dt_s=0.2,
    )
    max_safe_p = WORST_HEATER_CONTACT_W_PER_K * (
        config.t_heater_max_safe_k - HEATER_THERMAL_MARGIN_K - 286.0
    )
    assert g_warm.heater_guard_capped is True
    assert g_warm.power_w <= max_safe_p + 1e-9
    assert 286.0 + g_warm.power_w / WORST_HEATER_CONTACT_W_PER_K < config.t_heater_max_safe_k

    cold_state = PlantState(
        now_s=500.0,
        last_applied_power_w=20.0,
        power_a_w=10.0,
        power_b_w=10.0,
        t2_latest_k=14.0,
        t1_latest_k=45.0,
        tf_top_latest_k=14.5,
        tf_mid_latest_k=14.2,
        tf_bot_latest_k=14.0,
        t_screen_latest_k=55.0,
        heater_temp_est_k=20.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    g_cold = apply_physical_guards(
        raw_power_w=25.0,
        state=cold_state,
        belief=belief,
        config=config,
        mode="slow_brake",
        dt_s=0.2,
    )
    assert g_cold.no_reversal_capped is True
    idx_14 = DEFAULT_T_GRID_K.index(14.0)
    q14 = belief.q2_mean_w[idx_14]
    sd14 = belief.q2_sd_w[idx_14]
    assert g_cold.power_w <= 0.85 * (q14 - sd14 - belief.background_mean_w) + 1e-6

    g_rev = apply_physical_guards(
        raw_power_w=4.0,
        state=cold_state,
        belief=belief,
        config=config,
        mode="hold_pace",
        dt_s=0.2,
        observed_cooling_rate_k_per_s=-0.02,
    )
    assert g_rev.no_reversal_capped is True
    assert g_rev.power_w < 4.0

    # Regression for guard safety-cap bypass / non-monotonicity at zero heater headroom:
    # When p_heater_safe == 0.0 and p_prev == 2.0 W, slew_down MUST NEVER raise power above 0.0!
    zero_headroom_state = PlantState(
        now_s=20.0,
        last_applied_power_w=2.0,
        power_a_w=1.0,
        power_b_w=1.0,
        t2_latest_k=295.0,
        t1_latest_k=298.0,
        tf_top_latest_k=301.0,
        tf_mid_latest_k=300.0,
        tf_bot_latest_k=299.0,
        t_screen_latest_k=298.0,
        heater_temp_est_k=303.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    for req_p in (0.0, 0.05, 0.1, 0.5, 2.0, 10.0):
        g_zero = apply_physical_guards(
            raw_power_w=req_p,
            state=zero_headroom_state,
            belief=belief,
            config=config,
            mode="hold_pace",
            dt_s=0.2,
        )
        assert g_zero.power_w == 0.0, (
            f"Safety bypass at zero heater headroom: req={req_p} -> out={g_zero.power_w}"
        )
        assert g_zero.heater_guard_capped is True

    # Strict monotonicity g(p1) <= g(p2) across operating regimes
    grid_p = (0.0, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 15.0, 35.0)
    for st_case, rate_case in ((warm_state, 0.05), (cold_state, 0.05), (cold_state, -0.02), (zero_headroom_state, 0.05)):
        outs = [
            apply_physical_guards(
                raw_power_w=p,
                state=st_case,
                belief=belief,
                config=config,
                mode="hold_pace",
                dt_s=0.2,
                observed_cooling_rate_k_per_s=rate_case,
            ).power_w
            for p in grid_p
        ]
        assert all(outs[i] <= outs[i + 1] + 1e-12 for i in range(len(outs) - 1)), (
            f"Non-monotonic guard output: {outs}"
        )


def test_stopping_status_separation_and_cold_end_counterexample() -> None:
    """Separate target_reached vs diminishing_returns vs incomplete; skipping 4.5K NEVER reaches target."""
    config = PlantConfig(target_sd_w=0.15, max_horizon_s=10_000.0)
    pcfg = PlannerConfig(min_gain_w_per_hr=0.03)
    n = len(DEFAULT_T_GRID_K)
    base_state = PlantState(
        now_s=1000.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=5.0,
        t1_latest_k=30.0,
        tf_top_latest_k=5.0,
        tf_mid_latest_k=5.0,
        tf_bot_latest_k=5.0,
        t_screen_latest_k=50.0,
        heater_temp_est_k=5.0,
    )

    def _make_belief(
        sds: tuple[float, ...],
        vis: tuple[bool, ...],
        miscal: bool = False,
        unique_conversions: int = 500,
    ) -> BeliefSnapshot:
        return BeliefSnapshot(
            now_s=1000.0,
            unique_conversions=unique_conversions,
            t_grid_k=DEFAULT_T_GRID_K,
            q2_mean_w=tuple(10.0 for _ in range(n)),
            q2_sd_w=sds,
            qc_latest_mean_w=10.0,
            qc_latest_sd_w=sds[0],
            net_latest_mean_w=10.0,
            net_latest_sd_w=sds[0],
            background_mean_w=0.08,
            background_sd_w=0.05,
            visited_mask=vis,
            nis_chi2=3.5 if miscal else 1.0,
            miscalibration_flag=miscal,
            covariance_inflated=miscal,
            relin_count=2,
            last_map_relin_s=950.0,
        )

    # COUNTEREXAMPLE 0: empty / spoofed ledger (unique_conversions < 10) NEVER reaches target!
    d_empty = evaluate_stopping_rule(
        state=base_state,
        belief=_make_belief((0.01,) * n, (True,) * n, miscal=False, unique_conversions=0),
        config=config,
        planner_cfg=pcfg,
        best_marginal_gain_w_per_hr=0.01,
        has_improving_action=True,
    )
    assert d_empty.status != "target_reached"

    # COUNTEREXAMPLE: 4.5 K skipped (vis=False, SD=1.0 W) while other 12/13 knots have SD=0.01 W!
    # Must NEVER produce target_reached!
    vis_skip_45 = (False,) + (True,) * (n - 1)
    sds_skip_45 = (1.0,) + (0.01,) * (n - 1)
    assert continuous_domain_coverage_frac(DEFAULT_T_GRID_K, vis_skip_45) < 1.0
    d_skip45 = evaluate_stopping_rule(
        state=base_state,
        belief=_make_belief(sds_skip_45, vis_skip_45, miscal=False),
        config=config,
        planner_cfg=pcfg,
        best_marginal_gain_w_per_hr=0.01,
        has_improving_action=True,
    )
    assert d_skip45.status != "target_reached"
    assert d_skip45.achieved_max_sd_w == pytest.approx(1.0)

    # 1. target_reached: full coverage including extremes, ALL knots <= 0.15 W, calibrated
    all_vis = (True,) * n
    d_target = evaluate_stopping_rule(
        state=base_state,
        belief=_make_belief((0.10,) * n, all_vis, miscal=False),
        config=config,
        planner_cfg=pcfg,
        best_marginal_gain_w_per_hr=0.01,
        has_improving_action=True,
    )
    assert d_target.status == "target_reached"

    # 2. Miscalibration MUST block target_reached even if SD looks small
    d_miscal = evaluate_stopping_rule(
        state=base_state,
        belief=_make_belief((0.10,) * n, all_vis, miscal=True),
        config=config,
        planner_cfg=pcfg,
        best_marginal_gain_w_per_hr=0.005,
        has_improving_action=True,
    )
    assert d_miscal.status != "target_reached"

    # 3. diminishing_returns: calibrated, cold end covered, max_sd > target, gain < min_gain
    d_dim = evaluate_stopping_rule(
        state=base_state,
        belief=_make_belief((0.25,) * n, all_vis, miscal=False),
        config=config,
        planner_cfg=pcfg,
        best_marginal_gain_w_per_hr=0.005,
        has_improving_action=True,
    )
    assert d_dim.status == "diminishing_returns"

    # 4. incomplete: horizon reached without meeting target
    end_state = PlantState(
        now_s=config.max_horizon_s,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=40.0,
        t1_latest_k=80.0,
        tf_top_latest_k=40.0,
        tf_mid_latest_k=40.0,
        tf_bot_latest_k=40.0,
        t_screen_latest_k=80.0,
        heater_temp_est_k=40.0,
    )
    d_inc = evaluate_stopping_rule(
        state=end_state,
        belief=_make_belief((0.60,) * n, tuple(i < 6 for i in range(n)), miscal=False),
        config=config,
        planner_cfg=pcfg,
        best_marginal_gain_w_per_hr=0.20,
        has_improving_action=True,
    )
    assert d_inc.status == "incomplete"


def test_exact_deterministic_replay_and_5hz_latency() -> None:
    """Identical input streams produce bit-for-bit identical traces, logged replan cadence, & p99 << 200ms."""
    config = PlantConfig()
    prior = build_prior_from_assembly(config.assembly_prior)
    noise = NoiseModelConfig(gm_ripple_k=0.0, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0)

    n_ticks = 600
    dt = config.dt_control_s  # 0.2 s (5 Hz)
    m_total = config.nominal_fixture_mass_cu_kg + config.nominal_stage2_mass_cu_kg

    def run_stream() -> tuple[Oed2Planner, list[float]]:
        planner = Oed2Planner(prior=prior, noise_config=noise, clock_fn=lambda: 0.0)
        planner.reset(config)
        ledger = ObservationLedger()
        t2 = 65.0
        p_applied = 0.0
        conv_id = 0
        latencies_ms: list[float] = []

        for tick in range(n_ticks):
            now_s = tick * dt
            t_screen = 75.0 + 0.3 * t2
            phi = q2_basis_weights(t2, DEFAULT_T_GRID_K)
            q2_val = float(np.dot(phi, prior.mean[: len(DEFAULT_T_GRID_K)]))
            c_loc = max(m_total * copper_cp_j_per_kg_k(t2), 0.2)
            t2 = max(4.6, t2 - max(0.0, q2_val - 0.08 - p_applied) * dt / c_loc)

            new_evs: list[InputEvent] = []
            if tick % 3 == 0:
                raw_evs = [
                    InputEvent("T2", conv_id, now_s, now_s, 0.06, t2, "K"),
                    InputEvent("T_screen", conv_id, now_s, now_s, 0.06, t_screen, "K"),
                    InputEvent("P_h", conv_id, now_s, now_s, 0.02, p_applied, "W"),
                ]
                new_evs = ledger.ingest(raw_evs, now_s)
                conv_id += 1

            state = PlantState(
                now_s=now_s,
                last_applied_power_w=p_applied,
                power_a_w=0.5 * p_applied,
                power_b_w=0.5 * p_applied,
                t2_latest_k=t2,
                t1_latest_k=t_screen,
                tf_top_latest_k=None,
                tf_mid_latest_k=None,
                tf_bot_latest_k=None,
                t_screen_latest_k=t_screen,
                heater_temp_est_k=t2 + p_applied / 0.85,
                actuator_mode="TRACK",
                tripped=False,
            )
            t_start = time.perf_counter()
            action = planner.step(state, new_evs, ledger)
            latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
            assert 0.0 <= action.power_w <= config.p_max_w
            assert action.fallback_used is False
            p_applied = action.power_w
        return planner, latencies_ms

    p1, lat1 = run_stream()
    p2, _ = run_stream()

    assert p1.deterministic_trace() == p2.deterministic_trace()
    assert len(p1.trace) == n_ticks
    # Verify actual replanning cadence logging (decision_period_s vs dt_control_s)
    replan_rows = [r for r in p1.trace if r["replanned"]]
    assert len(replan_rows) >= 15
    assert all(r["dt_control_s"] == pytest.approx(0.2) for r in p1.trace)
    assert all(r["decision_period_s"] == pytest.approx(5.0) for r in p1.trace)

    p99_ms = float(np.percentile(lat1, 99))
    max_ms = float(np.max(lat1))
    assert p99_ms < 200.0, f"5 Hz deadline violated: p99={p99_ms:.2f} ms"
    assert max_ms < 200.0, f"5 Hz max latency exceeded: max={max_ms:.2f} ms"


def test_deadline_guard_fallback() -> None:
    """When elapsed wall time exceeds deadline_ms, planner emits verified safe fallback."""
    config = PlantConfig()
    calls = {"n": 0}

    def slow_clock() -> float:
        calls["n"] += 1
        return 0.0 if calls["n"] == 1 else 0.25

    planner = Oed2Planner(
        planner_config=PlannerConfig(deadline_ms=180.0),
        clock_fn=slow_clock,
    )
    planner.reset(config)
    ledger = ObservationLedger()
    state = PlantState(
        now_s=10.0,
        last_applied_power_w=5.0,
        power_a_w=2.5,
        power_b_w=2.5,
        t2_latest_k=50.0,
        t1_latest_k=90.0,
        tf_top_latest_k=50.0,
        tf_mid_latest_k=50.0,
        tf_bot_latest_k=50.0,
        t_screen_latest_k=90.0,
        heater_temp_est_k=55.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    action = planner.step(state, [], ledger)
    assert action.fallback_used is True
    assert action.menu_id == "deadline_fallback"
    assert action.window_decision is None
    expected_fb = max(0.0, 5.0 - config.slew_down_w_per_s * config.dt_control_s)
    assert action.power_w == pytest.approx(expected_fb, abs=1e-12)
    assert planner.trace[-1]["fallback_used"] is True
    rec = planner.last_decision_record
    assert rec["decision_kind"] == "fallback"
    assert rec["evaluated_candidates"] == ()
    assert rec["window_choice"] is None
    assert rec["menu_id"] == "deadline_fallback"


def test_e2e_oed2_and_baselines_with_m2_estimator_on_coupled_plant() -> None:
    """End-to-end integration of Oed2Planner (B3) and B0/B1/B2+M2 on real CoupledCryoPlant (dev + stress)."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    cfg = PlantConfig()

    # 1. Oed2Planner (B3_oed2) on dev_01_nominal and stress_04_strong_memory
    for sid in ("dev_01_nominal", "stress_04_strong_memory"):
        sc = scenarios[sid]
        plant = CoupledCryoPlant(sc, cfg)
        st = plant.state()
        ledger = ObservationLedger()
        planner = Oed2Planner(clock_fn=lambda: 0.0)
        planner.reset(cfg)
        lats_ms: list[float] = []

        applied_trace: list[tuple[float, float]] = [(st.now_s, st.last_applied_power_w)]
        branch_trace: list[tuple[float, float, float]] = [(st.now_s, st.power_a_w, st.power_b_w)]
        for _ in range(7300):
            raw = plant.observe()
            new_evs = ledger.ingest(raw, st.now_s)
            t0 = time.perf_counter()
            act = planner.step(st, new_evs, ledger)
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            assert math.isfinite(act.power_w) and 0.0 <= act.power_w <= cfg.p_max_w + 1e-9
            if act.mode == "stop":
                break
            st = plant.advance(act.power_w, dt_s=1.0, actuator_mode=act.actuator_mode)
            applied_trace.append((st.now_s, st.last_applied_power_w))
            branch_trace.append((st.now_s, st.power_a_w, st.power_b_w))

        belief = planner.belief()
        assert all(math.isfinite(x) for x in belief.q2_mean_w)
        assert all(math.isfinite(x) and x > 0.0 for x in belief.q2_sd_w)
        # Stage 2C 6-phase continuous lifecycle + Hermite terminal ramp visits all 13/13 knots!
        assert sum(belief.visited_mask) >= 12
        assert belief.visited_mask[0] is True
        aud_e2e = audit_continuous_heating(
            applied_trace,
            lifecycle_events=planner.lifecycle_events,
            branch_powers=branch_trace,
        )
        assert aud_e2e["strictly_continuous_positive"] is True
        assert aud_e2e["verdict"] == "nominal_continuous"
        assert len(belief.q2_conditional_sd_gain_by_group_mw) == 7
        assert float(np.percentile(lats_ms, 99)) < 200.0
        assert act.mode == "stop"
        assert act.lifecycle_phase == "RUN_COMPLETE"

        if sid == "dev_01_nominal":
            # Verify no systematic bias and calibrated 90% coverage on nominal coupled plant
            q_true = np.array([true_q2_curve_w(t, sc) for t in DEFAULT_T_GRID_K])
            q_mean = np.array(belief.q2_mean_w, dtype=np.float64)
            q_sd = np.array(belief.q2_sd_w, dtype=np.float64)
            err = q_mean - q_true
            mean_bias = float(np.mean(err))
            rmse = float(np.sqrt(np.mean(err**2)))
            cov90 = float(np.mean(np.abs(err) <= 1.6448536269514722 * q_sd))
            assert abs(mean_bias) < 0.30, f"Systematic bias on dev_01_nominal: {mean_bias:+.3f} W"
            assert rmse < 0.50, f"High RMSE on dev_01_nominal: {rmse:.3f} W"
            assert cov90 >= 0.75, f"Low 90% coverage on dev_01_nominal: {cov90:.3f}"

    # 2. SequentialBayesianEstimator plugged cleanly into B0, B1, B2 via BeliefEstimatorProtocol
    cfg_5hz = PlantConfig(dt_control_s=0.2, max_horizon_s=40.0)
    sc_dev = scenarios["dev_01_nominal"]
    for ctrl_cls in (B0StationaryController, B1FreeCooldownController, B2CvtlController):
        est = SequentialBayesianEstimator()
        ctrl = ctrl_cls(estimator=est)
        plant = CoupledCryoPlant(sc_dev, cfg_5hz)
        st = plant.state()
        ctrl.reset(cfg_5hz)
        ledger = ObservationLedger()
        lats_5hz: list[float] = []
        for _ in range(150):  # 30 s at 5 Hz -> deduplication + multiple windows
            raw = plant.observe()
            new_evs = ledger.ingest(raw, st.now_s)
            t0 = time.perf_counter()
            act = ctrl.step(st, new_evs, ledger)
            lats_5hz.append((time.perf_counter() - t0) * 1000.0)
            assert math.isfinite(act.power_w) and 0.0 <= act.power_w <= cfg_5hz.p_max_w + 1e-9
            st = plant.advance(act.power_w, dt_s=0.2)
        b = ctrl.belief()
        assert b.unique_conversions == ledger.unique_count
        assert ledger.duplicate_count > 100
        assert all(math.isfinite(x) for x in b.q2_mean_w)
        assert all(math.isfinite(x) and x > 0.0 for x in b.q2_sd_w)
        assert len(b.param_names) == N_ASSEMBLY_PARAMS == 11
        assert float(np.percentile(lats_5hz, 99)) < 50.0


# ---------------------------------------------------------------------------
# Stage 2A Audit Regressions: Unified Cartridge, G_h Ladder, Audit Bugs, Cold Tail, Windows
# ---------------------------------------------------------------------------


def test_stage2a_astra_gh_ladder_unified_cartridge_recovery() -> None:
    """Astra paired G_h = 0.35, 0.60, 0.85, 1.15 W/K ladder: bias < 0.25 W, cov90 >= 11/13, G_h recovered."""
    from dataclasses import replace

    base_sc = make_benchmark_scenarios()[0]  # dev_01_nominal (seed=1001)
    cfg = PlantConfig()
    q_true = np.array([true_q2_curve_w(t, base_sc) for t in DEFAULT_T_GRID_K], dtype=np.float64)

    for gh_true in (0.35, 0.60, 0.85, 1.15):
        sc = replace(base_sc, heater_contact_w_per_k=gh_true)
        plant = CoupledCryoPlant(sc, cfg)
        st = plant.state()
        led = ObservationLedger()
        est = SequentialBayesianEstimator(cfg)
        ctrl = B2CvtlController(estimator=est)
        ctrl.reset(cfg)
        for _ in range(3600):
            evs = led.ingest(plant.observe(), st.now_s)
            act = ctrl.step(st, evs, led)
            if act.mode == "stop":
                break
            st = plant.advance(act.power_w, dt_s=2.0)

        snap = est.relinearize(now_s=st.now_s)
        q_mean = np.array(snap.q2_mean_w, dtype=np.float64)
        q_sd = np.array(snap.q2_sd_w, dtype=np.float64)
        err = q_mean - q_true
        bias = float(np.mean(err))
        hits = int(np.sum(np.abs(err) <= 1.6448536269514722 * q_sd))
        gh_est = math.exp(float(est.posterior_mean[est.prior.n_knots + IDX_LN_HEATER_G]))

        assert abs(bias) < 0.25, f"G_h={gh_true}: bias={bias:+.3f} W exceeds 0.25 W"
        assert hits >= 11, f"G_h={gh_true}: 90% coverage {hits}/13 < 11/13"
        assert abs(gh_est - gh_true) / gh_true < 0.15, (
            f"G_h={gh_true}: recovered G_h={gh_est:.3f} W/K outside +/-15%"
        )


def test_stage2a_single_node_qc_latest_includes_background_and_radiation() -> None:
    """Single-node qc_latest_mean_w must include + bg_fix_frac*B0 + q_rad and matching Jacobian."""
    ap = AssemblyPriorSpec(
        background_b0_w_mean=0.50,
        background_b0_w_sd=0.25,
        bg_fix_frac_mean=0.45,
        bg_fix_frac_sd=0.10,
        rad_eps_a_m2_mean=0.005,
    )
    cfg = PlantConfig(assembly_prior=ap)
    prior = build_prior_from_assembly(ap)
    noise = NoiseModelConfig(gm_ripple_k=0.0, ss304_fixture_kg=0.0, ss304_stage2_kg=0.0)
    steps, led = _simulate_single_node_cooldown(
        theta_true=prior.mean,
        config=cfg,
        noise=noise,
        seed=808,
        t_start_k=120.0,
        t_end_k=95.0,
        max_time_s=400.0,
    )
    est = SequentialBayesianEstimator(cfg, prior=prior, noise=noise)
    for st, evs in steps:
        est.update(st, evs, led)
    snap = est.snapshot()
    w = est.windows[-1]
    n_k = prior.n_knots
    th = est.posterior_mean
    s_cp = max(float(th[n_k + IDX_CP_SCALE]), 0.25)
    m_s2 = max(float(th[n_k + IDX_STAGE2_MASS]), 0.02)
    b0 = float(th[n_k + IDX_B0])
    f_bg = float(np.clip(th[n_k + IDX_BG_FIX_FRAC], 0.05, 0.95))
    eps_a = math.exp(float(np.clip(th[n_k + IDX_LN_RAD], -14.0, 0.0)))
    q_rad = eps_a * w.rad_drive_w_per_m2
    c_s2_nom = w.nominal_stage2_mass_cu_kg * w.c_s2_cu_per_kg_j_per_k + w.c_s2_ss_nom_j_per_k
    kappa_s2 = (m_s2 * w.c_s2_cu_per_kg_j_per_k + s_cp * w.c_s2_ss_nom_j_per_k) / max(c_s2_nom, 1e-6)
    expected_qc = snap.net_latest_mean_w + f_bg * b0 + q_rad + kappa_s2 * w.dh_stage2_rate_w

    assert math.isclose(snap.qc_latest_mean_w, expected_qc, rel_tol=1e-9, abs_tol=1e-9)
    # Without + f_bg*B0 + q_rad, single-node qc would be off by f_bg*B0 + q_rad (~0.225+ W)!
    assert abs(snap.qc_latest_mean_w - (snap.net_latest_mean_w + kappa_s2 * w.dh_stage2_rate_w)) > 0.15
    assert snap.qc_latest_sd_w > 0.05


def test_stage2a_full_interval_domain_gating_and_empirical_cold_net() -> None:
    """Reject 4.2 K flat-clamp & 8.3->3.5 K cold-cliff from Q2 spline; settled 2.9 K uses empirical balance."""
    from dataclasses import replace

    cfg = PlantConfig()
    nm = NoiseModelConfig(gm_ripple_k=0.0)

    # 1. Constant 4.2 K window -> excluded from [4.5, 280 K] Q2 spline domain
    b1 = _CausalWindowBuilder(cfg, nm)
    for k in range(25):
        t = k * 0.6
        b1.ingest_event(InputEvent("T2", k, t, t, 0.06, 4.20, "K"))
        b1.ingest_event(InputEvent("P_h", k, t, t, 0.02, 0.0, "W"))
    w_42 = b1.try_seal_windows(flush_final=True)
    assert len(w_42) >= 1
    assert all(not w.in_q2_domain for w in w_42)

    # 2. Cold-cliff window spanning 8.29 K -> 3.47 K in 6 s -> excluded because min(t2) < 4.40 K
    nm_cliff = NoiseModelConfig(gm_ripple_k=0.0, min_window_s=4.0, target_window_span_k=6.0)
    b2 = _CausalWindowBuilder(cfg, nm_cliff)
    for k in range(11):
        t = k * 0.6
        t2_val = 8.29 - (8.29 - 3.47) * (k / 10.0)
        b2.ingest_event(InputEvent("T2", k, t, t, 0.06, t2_val, "K"))
        b2.ingest_event(InputEvent("P_h", k, t, t, 0.02, 0.0, "W"))
    w_cliff = b2.try_seal_windows(target_duration_s=6.0, flush_final=True)
    assert len(w_cliff) >= 1
    assert any(w.t2_start_k > 8.0 and w.t2_end_k < 4.0 and not w.in_q2_domain for w in w_cliff)

    # 3. Settled ~2.9 K plant -> net_latest_mean_w uses empirical balance (~0 W), NOT clamped Q2(4.5)-B0 (~2.2 W)
    sc = replace(make_benchmark_scenarios()[0], screen_init_k=54.0)
    cfg_29 = PlantConfig(t_init_k=3.0)
    plant = CoupledCryoPlant(sc, cfg_29)
    st = plant.state()
    led = ObservationLedger()
    est = SequentialBayesianEstimator(cfg_29)
    for _ in range(45):
        evs = led.ingest(plant.observe(), st.now_s)
        est.update(st, evs, led)
        st = plant.advance(0.0, dt_s=1.0)
    snap = est.snapshot()
    assert len(est.windows) >= 1
    assert est.windows[-1].t2_mid_k < 3.2
    assert abs(snap.net_latest_mean_w) < 0.05


def test_stage2a_t_screen_alias_bad_events_and_max_gap_rejection() -> None:
    """T_screen_1 maps to t_screen; windows never span bad_events or inter-sample gaps > max_gap_s."""
    cfg = PlantConfig()
    nm = NoiseModelConfig(gm_ripple_k=0.0, max_gap_s=15.0)
    led = ObservationLedger()
    est = SequentialBayesianEstimator(cfg, noise=nm)

    # Phase A: clean data [0..24 s] with T_screen_1 alias
    # Phase B: bad T2 event at t=25.8 s + 26 s telemetry gap [25.8..52 s]
    # Phase C: clean resumed data [52..80 s]
    bad_t_s = 25.8  # exact multiple of 0.6 s (43 * 0.6)
    gap_start_s, gap_end_s = 25.8, 52.0
    cid = 0
    for k in range(140):
        t = k * 0.6
        if gap_start_s < t < gap_end_s:
            continue
        t2_val = 120.0 - 0.1 * t
        qual = "bad" if abs(t - bad_t_s) < 1e-6 else "good"
        raw = [
            InputEvent("T2", cid, t, t, 0.06, t2_val, "K", quality=qual),
            InputEvent("T_screen_1", cid, t, t, 0.06, 92.5, "K"),
            InputEvent("P_h", cid, t, t, 0.02, 0.0, "W"),
        ]
        new_evs = led.ingest(raw, t)
        st = PlantState(
            now_s=t,
            last_applied_power_w=0.0,
            power_a_w=0.0,
            power_b_w=0.0,
            t2_latest_k=t2_val,
            t1_latest_k=92.5,
            tf_top_latest_k=None,
            tf_mid_latest_k=None,
            tf_bot_latest_k=None,
            t_screen_latest_k=92.5,
            heater_temp_est_k=t2_val,
        )
        est.update(st, new_evs, led)
        cid += 1

    assert len(led.bad_events) == 1
    assert len(est.windows) >= 4
    # Must have sealed windows BOTH before and after the bad/gap region
    assert any(w.t_end_s <= bad_t_s for w in est.windows)
    assert any(w.t_start_s >= gap_end_s - 1e-6 for w in est.windows)
    for w in est.windows:
        # T_screen_1 was recognized (not fallen back to default 90 K / T2)
        assert abs(w.t_screen_mid_k - 92.5) < 1e-6
        # Zero windows span the bad event or the > 15 s telemetry gap
        assert not (w.t_start_s <= bad_t_s <= w.t_end_s)
        assert not (w.t_start_s < gap_end_s and w.t_end_s > gap_start_s)


def test_stage2a_local_cold_tail_estimator() -> None:
    """estimate_local_cold_tail fits narrow <=0.35 K band and gates N(4.2 K)/Q2(4.2 K) on support."""
    from dataclasses import replace

    sc = replace(make_benchmark_scenarios()[0], screen_init_k=52.0)
    cfg_lo = PlantConfig(t_init_k=3.6)
    plant = CoupledCryoPlant(sc, cfg_lo)
    st = plant.state()
    led = ObservationLedger()
    est = SequentialBayesianEstimator(cfg_lo)
    for k in range(120):
        evs = led.ingest(plant.observe(), st.now_s)
        est.update(st, evs, led)
        p = 0.55 if k < 40 else (0.25 if k < 80 else 0.0)
        st = plant.advance(p, dt_s=1.0)

    ct = estimate_local_cold_tail(est.windows, est.snapshot())
    assert isinstance(ct, ColdTailEstimate)
    assert ct.t2_min_measured_k is not None and ct.t2_min_measured_k < 3.4
    assert ct.n_fit_windows >= 2
    assert ct.t_min_loaded_k is not None and abs(ct.t_min_loaded_k - ct.t2_min_measured_k) < 0.6
    assert ct.slope_cold_w_per_k is not None and ct.slope_cold_w_per_k > 0.0
    # No windows near 4.2 K -> conditional 4.2 K estimates MUST be None
    assert ct.has_4p2k_support is False
    assert ct.net_4p2k_w is None and ct.q2_4p2k_w is None
    assert ct.t1_mean_k is not None and ct.t_screen_mean_k is not None

    # Now include support across 4.2 K -> has_4p2k_support is True and finite N(4.2)/Q2(4.2) returned
    cfg_42 = PlantConfig(t_init_k=4.35)
    plant2 = CoupledCryoPlant(sc, cfg_42)
    st2 = plant2.state()
    led2 = ObservationLedger()
    est2 = SequentialBayesianEstimator(cfg_42)
    for _ in range(60):
        evs = led2.ingest(plant2.observe(), st2.now_s)
        est2.update(st2, evs, led2)
        st2 = plant2.advance(2.0, dt_s=1.0)
    ct2 = estimate_local_cold_tail(est2.windows, est2.snapshot())
    assert ct2.has_4p2k_support is True
    assert ct2.net_4p2k_w is not None and math.isfinite(ct2.net_4p2k_w)
    assert ct2.q2_4p2k_w is not None and math.isfinite(ct2.q2_4p2k_w)


def test_stage2a_windows_gc_sensitivity_and_normal_budget_feasibility() -> None:
    """G_c=0.35 vs 3.5 W/K gives distinct continuous budgets; normal cooldown returns within_model_budget."""
    c_lo = PlantConfig(assembly_prior=AssemblyPriorSpec(contact_g20_w_per_k_mean=0.35))
    c_hi = PlantConfig(assembly_prior=AssemblyPriorSpec(contact_g20_w_per_k_mean=3.50))

    # Distinct budgets both with belief=None and with updated belief
    for use_belief in (False, True):
        bel_lo = SequentialBayesianEstimator(c_lo).snapshot() if use_belief else None
        bel_hi = SequentialBayesianEstimator(c_hi).snapshot() if use_belief else None
        b_lo = continuous_budget_coefficients(40.0, bel_lo, c_lo)
        b_hi = continuous_budget_coefficients(40.0, bel_hi, c_hi)
        assert b_lo.timing_coeff_j_s_per_k > b_hi.timing_coeff_j_s_per_k * 1.5
        assert b_lo.capacity_error_j_per_k > b_hi.capacity_error_j_per_k
        assert b_lo.curve_slope_w_per_k > b_hi.curve_slope_w_per_k

    # Normal cooldown rates from 250 K down to 5 K satisfy within_model_budget
    cfg = PlantConfig()
    bel = SequentialBayesianEstimator(cfg).snapshot()
    for temp_k, rate in (
        (250.0, 0.08),
        (150.0, 0.08),
        (80.0, 0.09),
        (40.0, 0.15),
        (20.0, 0.25),
        (10.0, 0.40),
        (5.0, 0.10),
    ):
        dec = select_window(
            now_s=100.0,
            temp_k=temp_k,
            cooling_rate_k_per_s=rate,
            belief=bel,
            config=cfg,
        )
        assert dec.status == "within_model_budget", (
            f"Unexpected {dec.status} at T={temp_k} K, r={rate} K/s (err={dec.predicted_error_w:.4f} W)"
        )
        assert dec.predicted_error_w <= cfg.target_sd_w + 1e-12


# ---------------------------------------------------------------------------
# Stage 2B Tests: Continuous Smooth Heating, Cold 4.5 K Visit, B3_frozen, Repeat Transfer, Cov/TRIP
# ---------------------------------------------------------------------------


def test_stage2b_strictly_continuous_heating_cold_4p5k_and_scale_breaking() -> None:
    """B3_oed2 maintains strictly continuous positive heating, visits 4.5 K, and breaks scale symmetry."""
    sc = make_benchmark_scenarios()[0]  # dev_01_nominal
    cfg = PlantConfig(dt_control_s=1.0)
    plant = CoupledCryoPlant(sc, cfg)
    st = plant.state()
    led = ObservationLedger()
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)

    applied: list[tuple[float, float]] = [(st.now_s, st.last_applied_power_w)]
    branches: list[tuple[float, float, float]] = [(st.now_s, st.power_a_w, st.power_b_w)]
    energy_j = 0.0
    for _ in range(7300):
        evs = led.ingest(plant.observe(), st.now_s)
        act = planner.step(st, evs, led)
        assert act.actuator_mode == "TRACK"
        if act.mode == "stop":
            break
        st = plant.advance(act.power_w, dt_s=1.0, actuator_mode=act.actuator_mode)
        energy_j += st.last_applied_power_w * 1.0
        applied.append((st.now_s, st.last_applied_power_w))
        branches.append((st.now_s, st.power_a_w, st.power_b_w))

    aud = audit_continuous_heating(
        applied,
        lifecycle_events=planner.lifecycle_events,
        branch_powers=branches,
    )
    assert aud["engaged"] is True
    assert aud["strictly_continuous_positive"] is True
    assert aud["verdict"] == "nominal_continuous"
    assert aud["zero_drop_count"] == 0
    assert aud["branch_zero_count"] == 0
    assert aud["abrupt_step_count"] == 0
    assert energy_j > 10_000.0  # far above old slew-clamped 55.8 J!

    bel = planner.belief()
    assert bel.visited_mask[0] is True  # 4.5 K genuinely visited with in_q2_domain=True!
    assert sum(bel.visited_mask) == len(DEFAULT_T_GRID_K) == 13
    # Scale symmetry genuinely broken (SD(280 K) collapsed well below Astra's 2.73 W P=0 floor!)
    assert bel.q2_sd_w[-1] < 0.35
    # No legacy pulses / mid-descent shelves during nominal descent
    menu_ids = {r["menu_id"] for r in planner.trace}
    assert "step_down_excite" not in menu_ids
    assert "cold_shelf" not in menu_ids
    assert "cold_margin_w" in planner.trace[-1]
    assert "cold_resolution_feasible" in planner.trace[-1]


def test_stage2b_b3_frozen_ablation_parity_and_posterior_freeze() -> None:
    """B3FrozenPlanner keeps identical continuous controller + live M2 while freezing design belief."""
    sc = make_benchmark_scenarios()[0]  # dev_01_nominal
    cfg = PlantConfig(dt_control_s=1.0, t_init_k=195.0)

    def _run(ctrl_cls):
        plant = CoupledCryoPlant(sc, cfg)
        st = plant.state()
        led = ObservationLedger()
        ctrl = ctrl_cls(clock_fn=lambda: 0.0)
        ctrl.reset(cfg)
        applied = [(st.now_s, st.last_applied_power_w)]
        branches = [(st.now_s, st.power_a_w, st.power_b_w)]
        for _ in range(7300):
            evs = led.ingest(plant.observe(), st.now_s)
            act = ctrl.step(st, evs, led)
            if act.mode == "stop":
                break
            st = plant.advance(act.power_w, dt_s=1.0, actuator_mode=act.actuator_mode)
            applied.append((st.now_s, st.last_applied_power_w))
            branches.append((st.now_s, st.power_a_w, st.power_b_w))
        return ctrl, applied, branches

    b3, app_b3, br_b3 = _run(Oed2Planner)
    frz, app_frz, br_frz = _run(B3FrozenPlanner)

    assert frz.name == "B3_frozen"
    assert (
        audit_continuous_heating(
            app_b3, lifecycle_events=b3.lifecycle_events, branch_powers=br_b3
        )["strictly_continuous_positive"]
        is True
    )
    assert (
        audit_continuous_heating(
            app_frz, lifecycle_events=frz.lifecycle_events, branch_powers=br_frz
        )["strictly_continuous_positive"]
        is True
    )

    # Live estimator on B3_frozen MUST still update sharply from data
    live_bel = frz.belief()
    assert sum(live_bel.visited_mask) >= 11
    assert live_bel.q2_sd_w[5] < frz.estimator.prior.q2_prior_sd[5] * 0.5

    # Design belief/posterior inside B3_frozen MUST remain frozen at initial development prior!
    design_bel, design_mean, design_cov = frz._design_belief_and_posterior(live_bel)
    assert np.allclose(design_mean, frz.estimator.prior.mean, atol=1e-12)
    assert np.allclose(design_cov, frz.estimator.prior.cov, atol=1e-12)
    assert np.allclose(design_bel.q2_sd_w, frz.estimator.prior.q2_prior_sd, atol=1e-12)
    assert design_bel.visited_mask == live_bel.visited_mask
    # Online posterior-adaptive modulation produces a genuinely distinct trajectory from B3_frozen
    assert [r["menu_id"] for r in b3.trace] != [r["menu_id"] for r in frz.trace]


def test_stage2b_transfer_belief_for_repeat_same_mount_and_remount() -> None:
    """transfer_belief_for_repeat preserves SPD & RepeatPass.lean block structure for same_mount/remount."""
    cfg = PlantConfig()
    prior = build_prior_from_assembly(cfg.assembly_prior)
    n = prior.n_knots
    dim = prior.dim

    # Create a synthetic correlated SPD posterior different from the prior
    rng = np.random.default_rng(909)
    a_mat = rng.normal(0.0, 0.02, size=(dim, dim))
    cov_post = 0.25 * prior.cov + 0.05 * (a_mat @ a_mat.T)
    cov_post = 0.5 * (cov_post + cov_post.T)

    est = SequentialBayesianEstimator(cfg, prior=prior)
    snap0 = est.snapshot()
    shifted_q2 = tuple(float(x) + 0.4 for x in snap0.q2_mean_w)
    shifted_params = tuple(float(x) + 0.05 for x in snap0.param_post_mean)
    bel_post = BeliefSnapshot(
        now_s=3600.0,
        unique_conversions=5000,
        t_grid_k=snap0.t_grid_k,
        q2_mean_w=shifted_q2,
        q2_sd_w=tuple(float(math.sqrt(cov_post[i, i])) for i in range(n)),
        qc_latest_mean_w=snap0.qc_latest_mean_w,
        qc_latest_sd_w=snap0.qc_latest_sd_w,
        net_latest_mean_w=snap0.net_latest_mean_w,
        net_latest_sd_w=snap0.net_latest_sd_w,
        background_mean_w=shifted_params[IDX_B0],
        background_sd_w=float(math.sqrt(cov_post[n + IDX_B0, n + IDX_B0])),
        visited_mask=(True,) * n,
        nis_chi2=1.0,
        miscalibration_flag=False,
        covariance_inflated=False,
        relin_count=5,
        last_map_relin_s=3500.0,
        param_names=snap0.param_names,
        param_prior_mean=snap0.param_prior_mean,
        param_prior_sd=snap0.param_prior_sd,
        param_post_mean=shifted_params,
        param_post_sd=tuple(float(math.sqrt(cov_post[n + j, n + j])) for j in range(N_ASSEMBLY_PARAMS)),
    )

    # 1. same_mount: retains ALL means, inflates covariance by history_inflation**2 EXCEPT
    #    shared Watt-reference ln_power_gain when same_calibration=True (default!), strict SPD
    infl_same = 1.15
    pr_same = transfer_belief_for_repeat(
        bel_post, cov_post, prior, mode="same_mount", history_inflation=infl_same, same_calibration=True
    )
    scales_same = np.full(dim, infl_same, dtype=np.float64)
    scales_same[n + IDX_LN_POWER_GAIN] = 1.0
    expected_cov_same = (scales_same[:, None] * cov_post) * scales_same[None, :]
    assert np.allclose(pr_same.mean[:n], shifted_q2, atol=1e-12)
    assert np.allclose(pr_same.mean[n:], shifted_params, atol=1e-12)
    assert np.allclose(pr_same.cov, expected_cov_same, rtol=1e-10, atol=1e-12)
    # Repeated no-data transfer with same_calibration=True MUST NOT grow ln_power_gain SD!
    pg_idx = n + IDX_LN_POWER_GAIN
    assert math.isclose(pr_same.cov[pg_idx, pg_idx], cov_post[pg_idx, pg_idx], rel_tol=1e-12)
    pr_same_repeat = transfer_belief_for_repeat(
        bel_post, pr_same.cov, pr_same, mode="same_mount", history_inflation=infl_same, same_calibration=True
    )
    assert math.isclose(pr_same_repeat.cov[pg_idx, pg_idx], cov_post[pg_idx, pg_idx], rel_tol=1e-12)
    # With same_calibration=False, ln_power_gain IS inflated by history_inflation**2
    pr_diff_cal = transfer_belief_for_repeat(
        bel_post, cov_post, prior, mode="same_mount", history_inflation=infl_same, same_calibration=False
    )
    assert np.allclose(pr_diff_cal.cov, (infl_same**2) * cov_post, rtol=1e-10, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(pr_same.cov))) > 0.0
    assert np.allclose(pr_same.R_prior.T @ pr_same.R_prior, np.linalg.inv(pr_same.cov), rtol=1e-6, atol=1e-6)

    # 2. remount: retains inflated shared params (with same_calibration=True gain protection),
    #    resets mount-specific params & cross-covariances
    infl_re = 1.20
    pr_re = transfer_belief_for_repeat(
        bel_post, cov_post, prior, mode="remount", history_inflation=infl_re, same_calibration=True
    )
    mount_offsets = (IDX_LN_G20, IDX_CONTACT_EXP, IDX_LN_HEATER_G, IDX_B0, IDX_BG_FIX_FRAC, IDX_LN_RAD)
    keep_offsets = (IDX_CP_SCALE, IDX_STAGE2_MASS, IDX_LN_K_SCALE, IDX_CU_RRR, IDX_LN_POWER_GAIN)
    reset_idx = [n + j for j in mount_offsets]
    keep_idx = list(range(n)) + [n + j for j in keep_offsets]

    scales_re = np.full(dim, infl_re, dtype=np.float64)
    scales_re[pg_idx] = 1.0
    expected_cov_re_keep = ((scales_re[:, None] * cov_post) * scales_re[None, :])[np.ix_(keep_idx, keep_idx)]
    assert np.allclose(pr_re.mean[keep_idx], np.concatenate([shifted_q2, [shifted_params[j] for j in keep_offsets]]))
    assert np.allclose(pr_re.mean[reset_idx], prior.mean[reset_idx], atol=1e-12)
    assert np.allclose(
        pr_re.cov[np.ix_(keep_idx, keep_idx)],
        expected_cov_re_keep,
        rtol=1e-10,
        atol=1e-12,
    )
    assert math.isclose(pr_re.cov[pg_idx, pg_idx], cov_post[pg_idx, pg_idx], rel_tol=1e-12)
    assert np.allclose(
        pr_re.cov[np.ix_(reset_idx, reset_idx)],
        prior.cov[np.ix_(reset_idx, reset_idx)],
        atol=1e-12,
    )
    assert np.allclose(pr_re.cov[np.ix_(keep_idx, reset_idx)], 0.0, atol=1e-15)
    assert float(np.min(np.linalg.eigvalsh(pr_re.cov))) > 0.0
    assert np.allclose(pr_re.R_prior.T @ pr_re.R_prior, np.linalg.inv(pr_re.cov), rtol=1e-6, atol=1e-6)

    # 3. Invalid arguments rejected
    with pytest.raises(ValueError, match="history_inflation"):
        transfer_belief_for_repeat(bel_post, cov_post, prior, history_inflation=0.9)
    with pytest.raises(ValueError, match="mode"):
        transfer_belief_for_repeat(bel_post, cov_post, prior, mode="invalid")  # type: ignore[arg-type]


def test_stage2b_exact_cov_interpolation_cold_no_reversal_and_trip_latching() -> None:
    """Exact sqrt(phi^T Sigma phi) interpolation, cold predictive no-reversal, and latched TRIP."""
    cfg = PlantConfig()
    prior = build_prior_from_assembly(cfg.assembly_prior)
    est = SequentialBayesianEstimator(cfg, prior=prior)
    bel = est.snapshot()

    # 1. Exact sqrt(phi^T Sigma_QQ phi) strictly smaller than linear SD interpolation between knots
    t_mid = 12.0  # strictly between 10 K and 14 K
    q_exact, sd_exact = _interp_q2_and_sd(t_mid, bel, posterior_cov=prior.cov)
    q_lin, sd_lin = _interp_q2_and_sd(t_mid, bel, posterior_cov=None)
    phi = q2_basis_weights(t_mid, bel.t_grid_k)
    n = len(bel.t_grid_k)
    sd_ref = math.sqrt(float(phi @ (prior.cov[:n, :n] @ phi)))
    assert math.isclose(q_exact, q_lin, abs_tol=1e-12)
    assert math.isclose(sd_exact, sd_ref, rel_tol=1e-12)
    assert sd_exact < sd_lin

    # 2. Cold predictive no-reversal headroom (>0.85 when actively cooling) vs smooth reversal clamp
    cold_st = PlantState(
        now_s=2000.0,
        last_applied_power_w=2.0,
        power_a_w=1.0,
        power_b_w=1.0,
        t2_latest_k=6.0,
        t1_latest_k=45.0,
        tf_top_latest_k=6.8,
        tf_mid_latest_k=6.5,
        tf_bot_latest_k=6.2,
        t_screen_latest_k=55.0,
        heater_temp_est_k=8.5,
        actuator_mode="TRACK",
        tripped=False,
    )
    g_cool = apply_physical_guards(
        raw_power_w=4.0,
        state=cold_st,
        belief=bel,
        config=cfg,
        mode="slow_brake",
        dt_s=0.2,
        observed_cooling_rate_k_per_s=0.05,
        posterior_cov=prior.cov,
        ignore_slew=True,
    )
    g_stall = apply_physical_guards(
        raw_power_w=4.0,
        state=cold_st,
        belief=bel,
        config=cfg,
        mode="slow_brake",
        dt_s=0.2,
        observed_cooling_rate_k_per_s=0.0,
        posterior_cov=prior.cov,
        ignore_slew=True,
    )
    g_rev = apply_physical_guards(
        raw_power_w=4.0,
        state=cold_st,
        belief=bel,
        config=cfg,
        mode="slow_brake",
        dt_s=0.2,
        observed_cooling_rate_k_per_s=-0.01,
        posterior_cov=prior.cov,
    )
    assert g_cool.actuator_mode == "TRACK"
    assert g_cool.power_w > g_stall.power_w  # predictive headroom unlocked while actively cooling
    assert g_rev.no_reversal_capped is True
    assert g_rev.power_w < cold_st.last_applied_power_w

    # 3. Unconditional heater thermal TRIP & latching inside Oed2Planner until reset()
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)
    led = ObservationLedger()
    hot_st = PlantState(
        now_s=10.0,
        last_applied_power_w=2.0,
        power_a_w=1.0,
        power_b_w=1.0,
        t2_latest_k=298.0,
        t1_latest_k=299.0,
        tf_top_latest_k=300.0,
        tf_mid_latest_k=299.5,
        tf_bot_latest_k=299.0,
        t_screen_latest_k=299.0,
        heater_temp_est_k=cfg.t_heater_max_safe_k - 2.0,  # exceeds t_heater_max_safe_k - 3.0!
        actuator_mode="TRACK",
        tripped=False,
    )
    g_trip = apply_physical_guards(
        raw_power_w=5.0,
        state=hot_st,
        belief=bel,
        config=cfg,
        mode="hold_pace",
        dt_s=0.2,
    )
    assert g_trip.actuator_mode == "TRIP"
    assert g_trip.power_w == 0.0
    assert g_trip.heater_guard_capped is True

    act_trip = planner.step(hot_st, [], led)
    assert act_trip.actuator_mode == "TRIP"
    assert act_trip.power_w == 0.0
    assert act_trip.mode == "stop"

    # Subsequent tick at safe cold temperature MUST stay latched in TRIP with 0.0 W!
    cool_after = PlantState(
        now_s=10.2,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=120.0,
        t1_latest_k=150.0,
        tf_top_latest_k=120.0,
        tf_mid_latest_k=120.0,
        tf_bot_latest_k=120.0,
        t_screen_latest_k=150.0,
        heater_temp_est_k=120.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    act_latched = planner.step(cool_after, [], led)
    assert act_latched.actuator_mode == "TRIP"
    assert act_latched.power_w == 0.0
    assert act_latched.mode == "stop"

    # reset() clears TRIP latch cleanly
    planner.reset(cfg)
    act_fresh = planner.step(cool_after, [], led)
    assert act_fresh.actuator_mode == "TRACK"


# ---------------------------------------------------------------------------
# Stage 2C Tests: Hardened Audit Probe, Full 6-Phase 5 Hz Lifecycle, Frozen Zero-Leakage
# ---------------------------------------------------------------------------


def test_stage2c_audit_continuous_heating_probe_and_branch_checks() -> None:
    """Exact review-05/audit_probe.py regression + branch A/B checks + lifecycle boundary verdicts."""
    # 1. Exact 3 cases from review-05/audit_probe.py (no stop/TRIP declared -> all 3 MUST be rejected!)
    early_zero = [(i / 5.0, 0.0 if 35 <= i <= 40 else 1.0) for i in range(101)]
    late_zero = [(i / 5.0, 0.0 if 85 <= i <= 90 else 1.0) for i in range(101)]
    nan_sample = [(i / 5.0, float("nan") if i == 30 else 1.0) for i in range(101)]

    r_early = audit_continuous_heating(early_zero)
    assert r_early["strictly_continuous_positive"] is False
    assert r_early["zero_drop_count"] >= 1
    assert r_early["verdict"] == "premature_zero_violation"

    r_late = audit_continuous_heating(late_zero)
    assert r_late["strictly_continuous_positive"] is False
    assert r_late["zero_drop_count"] >= 1
    assert r_late["verdict"] == "premature_zero_violation"

    r_nan = audit_continuous_heating(nan_sample)
    assert r_nan["strictly_continuous_positive"] is False
    assert r_nan["nonfinite_power_count"] == 1
    assert r_nan["evidence_status"] == "insufficient_evidence"
    assert r_nan["verdict"] == "insufficient_evidence"

    # 2. Explicit lifecycle boundary (TERMINAL_RAMP_DOWN) permits terminal ramp to 0 W cleanly
    trace_full = [
        (
            float(i),
            0.0
            if i < 5
            else (0.5 + 0.05 * (i - 5) if i < 20 else max(0.0, 1.2 - 0.2 * (i - 20))),
        )
        for i in range(30)
    ]
    lc = [(5.0, "ACTIVE_CONTINUOUS_HEATING"), (20.0, "TERMINAL_RAMP_DOWN"), (26.0, "ZERO_LOAD_COOLDOWN_SETTLE")]
    br_ok = [(t, 0.67 * p, 0.33 * p) for t, p in trace_full]
    r_nom = audit_continuous_heating(trace_full, lifecycle_events=lc, branch_powers=br_ok)
    assert r_nom["strictly_continuous_positive"] is True
    assert r_nom["verdict"] == "nominal_continuous"
    assert r_nom["branch_zero_count"] == 0

    # 3. Single-branch zero during ACTIVE_CONTINUOUS_HEATING is strictly caught
    br_bad = [(t, p, 0.0 if abs(t - 12.0) < 0.1 else 0.33 * p) for t, p in trace_full]
    r_br = audit_continuous_heating(trace_full, lifecycle_events=lc, branch_powers=br_bad)
    assert r_br["strictly_continuous_positive"] is False
    assert r_br["branch_zero_count"] >= 1
    assert r_br["verdict"] == "premature_zero_violation"

    # 4. Emergency TRIP verdict
    r_trip = audit_continuous_heating(trace_full, lifecycle_events=[(5.0, "ACTIVE_CONTINUOUS_HEATING"), (15.0, "TRIP")])
    assert r_trip["strictly_continuous_positive"] is False
    assert r_trip["verdict"] == "emergency_trip"


def test_stage2c_full_6phase_lifecycle_at_5hz_with_settlement_witness() -> None:
    """B3_oed2 executes all 6 lifecycle phases at 5 Hz with monotone ramp, A/B OFF, & SettlementWitness."""
    sc = make_benchmark_scenarios()[0]  # dev_01_nominal
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=9000.0)
    plant = CoupledCryoPlant(sc, cfg)
    st = plant.state()
    led = ObservationLedger()
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)

    applied: list[tuple[float, float]] = [(st.now_s, st.last_applied_power_w)]
    branches: list[tuple[float, float, float]] = [(st.now_s, st.power_a_w, st.power_b_w)]
    ramp_powers: list[float] = []
    lats_ms: list[float] = []
    min_t2 = math.inf

    for _ in range(int(cfg.max_horizon_s / 0.2) + 5):
        evs = led.ingest(plant.observe(), st.now_s)
        t0 = time.perf_counter()
        act = planner.step(st, evs, led)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        if st.t2_latest_k is not None:
            min_t2 = min(min_t2, st.t2_latest_k)
        if act.lifecycle_phase == "TERMINAL_RAMP_DOWN":
            ramp_powers.append(act.power_w)
        if act.mode == "stop":
            break
        st = plant.advance(act.power_w, dt_s=0.2, actuator_mode=act.actuator_mode)
        applied.append((st.now_s, st.last_applied_power_w))
        branches.append((st.now_s, st.power_a_w, st.power_b_w))

    # All 6 phases visited in strict causal order
    phase_seq = [lbl for _, lbl in planner.lifecycle_events]
    assert phase_seq == [
        "ACTIVE_CONTINUOUS_HEATING",
        "TERMINAL_RAMP_DOWN",
        "ZERO_LOAD_COOLDOWN_SETTLE",
        "BASE_SETTLED",
        "RUN_COMPLETE",
    ]
    assert act.lifecycle_phase == "RUN_COMPLETE"
    assert act.mode == "stop"

    # Monotonically nonincreasing terminal Hermite ramp-down (zero reactivation!)
    assert len(ramp_powers) >= 100
    assert all(ramp_powers[i + 1] <= ramp_powers[i] + 1e-9 for i in range(len(ramp_powers) - 1))

    # Verified SettlementWitness with confirmed A/B OFF and T_min_initial < 3.0 K
    w = planner.settlement_witness
    assert w is not None and act.settlement_witness == w
    assert w.settled is True and w.status == "settled"
    assert w.branch_a_off_confirmed is True and w.branch_b_off_confirmed is True
    assert w.t_min_initial_k is not None and w.t_min_initial_k < 3.0
    assert w.t_min_initial_sd_k is not None and w.t_min_initial_sd_k > 0.0
    assert w.block_drift_upper_95_k is not None and w.block_drift_upper_95_k <= 0.005 + 1e-12
    assert w.env_displacement_upper_k is not None and w.env_displacement_upper_k <= 0.005 + 1e-12
    assert min_t2 < 3.0

    # Continuity audit & estimation accuracy
    aud = audit_continuous_heating(
        applied,
        lifecycle_events=planner.lifecycle_events,
        branch_powers=branches,
    )
    assert aud["strictly_continuous_positive"] is True
    assert aud["verdict"] == "nominal_continuous"
    assert aud["branch_zero_count"] == 0

    bel = planner.belief()
    assert bel.visited_mask[0] is True
    assert sum(bel.visited_mask) == len(DEFAULT_T_GRID_K) == 13
    assert float(np.percentile(lats_ms, 99)) < 50.0


def test_stage2c_b3_frozen_zero_posterior_leakage_invariance() -> None:
    """Mutating live posterior on B3FrozenPlanner MUST leave ALL heating design outputs bit-identical."""
    cfg = PlantConfig(dt_control_s=0.2)
    frz = B3FrozenPlanner(
        planner_config=PlannerConfig(use_continuous_alpha=False),
        clock_fn=lambda: 0.0,
    )
    frz.reset(cfg)
    frz._engaged = True
    frz._engage_time_s = 10.0
    frz._lifecycle_phase = "ACTIVE_CONTINUOUS_HEATING"

    st = PlantState(
        now_s=3200.0,
        last_applied_power_w=4.5,
        power_a_w=3.0,
        power_b_w=1.5,
        t2_latest_k=11.0,
        t1_latest_k=52.0,
        tf_top_latest_k=13.5,
        tf_mid_latest_k=12.4,
        tf_bot_latest_k=11.6,
        t_screen_latest_k=88.0,
        heater_temp_est_k=17.0,
    )
    bel_before = frz.belief()
    db1, _, dc1 = frz._design_belief_and_posterior(bel_before)
    menu1 = frz._build_admissible_menu(st, db1, dc1, vb_power_w=3.8, obs_cool_rate=0.06)
    eval1 = frz._evaluate_menu(st, bel_before, menu1)
    brake1 = frz._cold_brake_power(st, db1, dc1, obs_cool_rate=0.06)
    ramp1 = frz._evaluate_terminal_ramp_onset(state=st, design_belief=db1, design_cov=dc1, obs_cool_rate=0.06)

    # Heavily perturb live estimator posterior mean and covariance!
    frz.estimator._theta_mean = frz.estimator._theta_mean.copy() * 0.72 + 1.5
    frz.estimator._cov_raw = frz.estimator._cov_raw.copy() * 0.08
    frz.estimator._cached_snapshot = frz.estimator._build_snapshot()
    bel_after = frz.belief()
    assert not np.allclose(bel_after.q2_mean_w, bel_before.q2_mean_w)

    db2, _, dc2 = frz._design_belief_and_posterior(bel_after)
    menu2 = frz._build_admissible_menu(st, db2, dc2, vb_power_w=3.8, obs_cool_rate=0.06)
    eval2 = frz._evaluate_menu(st, bel_after, menu2)
    brake2 = frz._cold_brake_power(st, db2, dc2, obs_cool_rate=0.06)
    ramp2 = frz._evaluate_terminal_ramp_onset(state=st, design_belief=db2, design_cov=dc2, obs_cool_rate=0.06)

    assert [(m, g.power_w) for m, _, g in menu1] == [(m, g.power_w) for m, _, g in menu2]
    assert [(e.menu_id, e.objective_j, e.target_power_w) for e in eval1] == [
        (e.menu_id, e.objective_j, e.target_power_w) for e in eval2
    ]
    assert brake1 == brake2
    assert ramp1 == ramp2

    # Also smoke-check continuous alpha mode builds alpha_* candidates cleanly
    p_alpha = Oed2Planner(
        planner_config=PlannerConfig(use_continuous_alpha=True),
        clock_fn=lambda: 0.0,
    )
    p_alpha.reset(cfg)
    p_alpha._engaged = True
    p_alpha._lifecycle_phase = "ACTIVE_CONTINUOUS_HEATING"
    m_alpha = p_alpha._build_admissible_menu(
        st, p_alpha.belief(), p_alpha.estimator.posterior_cov, vb_power_w=3.8, obs_cool_rate=0.06
    )
    assert any(mid.startswith("alpha_") for mid, _, _ in m_alpha)


def test_stage2c_decision_record_candidates_and_applied_interval() -> None:
    """M5 addendum: exact decision_kind, evaluated_candidates, and applied_interval_s on every step."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=200.0)
    plant = CoupledCryoPlant(sc, cfg)
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)
    ledger = ObservationLedger()
    state = plant.state()

    seen_kinds: set[str] = set()
    req_cand_keys = {
        "menu_id",
        "mode",
        "target_power_w",
        "executed_power_w",
        "objective_j",
        "cost_lo",
        "cost_hi",
        "window_duration_s",
        "window_status",
        "guard_reason",
    }

    prev_t = 0.0
    for step_idx in range(120):
        evs = ledger.ingest(plant.observe(), state.now_s)
        act = planner.step(state, evs, ledger)
        rec = planner.last_decision_record
        assert rec == planner.trace[-1]
        seen_kinds.add(rec["decision_kind"])

        # Exact half-open applied_interval_s = [t_prev_s, now_s] binding applied & A/B powers
        assert rec["applied_interval_s"] == [pytest.approx(prev_t), pytest.approx(state.now_s)]
        assert rec["last_applied_power_w"] == pytest.approx(state.last_applied_power_w)
        assert rec["power_a_w"] == pytest.approx(state.power_a_w)
        assert rec["power_b_w"] == pytest.approx(state.power_b_w)

        if rec["decision_kind"] == "replan":
            cands = rec["evaluated_candidates"]
            assert len(cands) >= 1
            for c in cands:
                assert req_cand_keys.issubset(c.keys())
                assert c["cost_lo"] <= c["objective_j"] <= c["cost_hi"]
            chosen_cands = [c for c in cands if c["menu_id"] == act.menu_id]
            assert len(chosen_cands) == 1
            chosen = chosen_cands[0]
            assert chosen["executed_power_w"] == pytest.approx(act.power_w, abs=1e-12)
            # Lean checkMenu non-domination invariant: chosen.cost_lo <= opt.cost_hi for all options
            assert all(chosen["cost_lo"] <= c["cost_hi"] + 1e-12 for c in cands)
        else:
            assert rec["evaluated_candidates"] == ()

        prev_t = float(state.now_s)
        state = plant.advance(act.power_w, dt_s=cfg.dt_control_s, actuator_mode=act.actuator_mode)
        if step_idx == 119:
            break

    assert "replan" in seen_kinds and "hold" in seen_kinds

    # Verify fallback, terminal_ramp, zero_load_settle, and trip decision_kinds explicitly
    t_clock = [0.0]

    def _slow_clock() -> float:
        t_clock[0] += 0.25  # 250 ms > 180 ms deadline
        return t_clock[0]

    p_fb = Oed2Planner(clock_fn=_slow_clock)
    p_fb.reset(cfg)
    st_fb = PlantState(
        now_s=10.0,
        last_applied_power_w=1.0,
        power_a_w=0.5,
        power_b_w=0.5,
        t2_latest_k=200.0,
        t1_latest_k=210.0,
        tf_top_latest_k=201.0,
        tf_mid_latest_k=200.5,
        tf_bot_latest_k=200.2,
        t_screen_latest_k=220.0,
        heater_temp_est_k=202.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    act_fb = p_fb.step(st_fb, [], ObservationLedger())
    assert act_fb.fallback_used is True
    assert p_fb.last_decision_record["decision_kind"] == "fallback"

    # Terminal ramp -> zero_load_settle -> trip
    p_lc = Oed2Planner(clock_fn=lambda: 0.0)
    p_lc.reset(cfg)
    p_lc._engaged = True
    p_lc._lifecycle_phase = "TERMINAL_RAMP_DOWN"
    p_lc._ramp_start_s = 100.0
    p_lc._ramp_start_power_w = 2.0
    p_lc._ramp_duration_s = 120.0
    p_lc._ramp_power_ceiling_w = 2.0
    st_ramp = PlantState(
        now_s=110.0,
        last_applied_power_w=1.9,
        power_a_w=1.2,
        power_b_w=0.7,
        t2_latest_k=6.0,
        t1_latest_k=45.0,
        tf_top_latest_k=7.5,
        tf_mid_latest_k=7.0,
        tf_bot_latest_k=6.5,
        t_screen_latest_k=60.0,
        heater_temp_est_k=9.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    p_lc.step(st_ramp, [], ObservationLedger())
    assert p_lc.last_decision_record["decision_kind"] == "terminal_ramp"

    st_off = PlantState(
        now_s=230.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=3.0,
        t1_latest_k=44.0,
        tf_top_latest_k=3.1,
        tf_mid_latest_k=3.1,
        tf_bot_latest_k=3.05,
        t_screen_latest_k=58.0,
        heater_temp_est_k=3.1,
        actuator_mode="TRACK",
        tripped=False,
    )
    off_ledger = _settlement_off_ledger(st_off.now_s, st_off.now_s)
    p_lc.step(st_off, list(off_ledger.events), off_ledger)
    assert p_lc.last_decision_record["decision_kind"] == "zero_load_settle"
    assert p_lc.last_decision_record["applied_interval_s"] == [110.0, 230.0]

    st_trip = PlantState(
        now_s=230.2,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=3.0,
        t1_latest_k=44.0,
        tf_top_latest_k=3.1,
        tf_mid_latest_k=3.1,
        tf_bot_latest_k=3.05,
        t_screen_latest_k=58.0,
        heater_temp_est_k=cfg.t_heater_max_safe_k,
        actuator_mode="TRACK",
        tripped=False,
    )
    act_trip = p_lc.step(st_trip, [], ObservationLedger())
    assert act_trip.actuator_mode == "TRIP"
    assert p_lc.last_decision_record["decision_kind"] == "trip"


def _settlement_off_ledger(start_s: float, end_s: float) -> ObservationLedger:
    ledger = ObservationLedger()
    ledger.ingest(
        [
            InputEvent(channel, i, start_s + i, start_s + i, 0.0, value, "W")
            for i in range(math.floor(end_s - start_s) + 1)
            for channel, value in (("P_a", 1e-5), ("P_b", -1e-5))
        ],
        end_s,
    )
    return ledger


def test_settlement_rejects_588s_gap_and_missing_environment_astra_c5() -> None:
    """Astra Consultation #5 P0 regression: reject 588 s T2 gap AND missing/stale T_screen/T1."""
    from dataclasses import replace

    cfg = PlantConfig(dt_control_s=0.2, ls218_poll_interval_s=0.6)
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)
    bel = planner.belief()

    t0 = 1000.0
    t_now = 1600.0  # 600 s zero-load window -> L = 300 s, blocks [1000, 1300) and [1300, 1600]
    planner._lifecycle_phase = "ZERO_LOAD_COOLDOWN_SETTLE"
    planner._zero_load_start_s = t0
    planner._ramp_start_s = t0 - 120.0
    planner._emitted_active_tick = True
    off_ledger = _settlement_off_ledger(t0, t_now)
    planner._t2_raw_min_k = 3.2

    st_no_env = PlantState(
        now_s=t_now,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=3.2,
        t1_latest_k=None,
        tf_top_latest_k=None,
        tf_mid_latest_k=None,
        tf_bot_latest_k=None,
        t_screen_latest_k=None,
        heater_temp_est_k=None,
        actuator_mode="TRACK",
        tripped=False,
    )

    # 1. Exact Astra C5 counterexample: two clusters of 10 identical 3.2 K conversions 588 s apart,
    #    latest age 0.6 s, ZERO T1 / T_screen / Tf observations!
    c1 = [(t0 + 0.6 * (i + 1), 3.2) for i in range(10)]  # 1000.6 .. 1006.0
    c2 = [(t_now - 0.6 * (10 - i), 3.2) for i in range(10)]  # 1594.0 .. 1599.4 (latest age 0.6 s)
    planner._zl_t2 = c1 + c2
    planner._zl_tscr = []
    planner._zl_t1 = []
    planner._zl_tf_top = []

    w_gap = planner._evaluate_zero_load_settlement(st_no_env, bel, off_ledger)
    assert w_gap.settled is False
    assert w_gap.status == "unresolved_settlement"
    assert w_gap.env_displacement_upper_k is None
    assert "t2_block_gap_or_sparsity_violation" in w_gap.reason

    # 2. Even WITH dense fresh environmental channels, 588 s gap & interior 10 s gap are rejected
    fresh_scr = [(t_now - 60.0 + 1.0 * i, 52.0) for i in range(60)]
    fresh_t1 = [(t_now - 60.0 + 1.0 * i, 48.0) for i in range(60)]
    planner._zl_tscr = list(fresh_scr)
    planner._zl_t1 = list(fresh_t1)
    st_with_env = replace(st_no_env, t1_latest_k=48.0, t_screen_latest_k=52.0)

    w_gap_env = planner._evaluate_zero_load_settlement(st_with_env, bel, off_ledger)
    assert w_gap_env.settled is False
    assert w_gap_env.status == "unresolved_settlement"

    # Dense 0.6 s T2 everywhere EXCEPT a 10 s interior gap in Block 2 -> rejected!
    dense_t2 = [(t0 + 0.6 * k, 3.2) for k in range(1, 1000) if t0 + 0.6 * k <= t_now]
    planner._zl_t2 = [(ts, v) for ts, v in dense_t2 if not (1450.0 < ts < 1460.0)]
    w_int_gap = planner._evaluate_zero_load_settlement(st_with_env, bel, off_ledger)
    assert w_int_gap.settled is False
    assert w_int_gap.status == "unresolved_settlement"
    assert "t2_block_gap_or_sparsity_violation" in w_int_gap.reason

    # Stale latest T2 (age 4.0 s > max_gap_s = 2.4 s) -> rejected!
    planner._zl_t2 = [(ts, v) for ts, v in dense_t2 if ts <= t_now - 4.0]
    w_stale_t2 = planner._evaluate_zero_load_settlement(st_with_env, bel, off_ledger)
    assert w_stale_t2.settled is False
    assert w_stale_t2.status == "unresolved_settlement"

    # 3. Dense gap-free T2, but MISSING T_screen -> unresolved, env_displacement_upper_k is None!
    planner._zl_t2 = list(dense_t2)
    planner._zl_tscr = []
    planner._zl_t1 = list(fresh_t1)
    w_no_scr = planner._evaluate_zero_load_settlement(st_with_env, bel, off_ledger)
    assert w_no_scr.settled is False
    assert w_no_scr.status == "unresolved_settlement"
    assert w_no_scr.env_displacement_upper_k is None
    assert w_no_scr.reason == "missing_environmental_settlement_evidence"

    # Stale T_screen (> 60 s old) -> also rejected!
    planner._zl_tscr = [(t_now - 120.0 + 1.0 * i, 52.0) for i in range(40)]
    w_stale_scr = planner._evaluate_zero_load_settlement(st_with_env, bel, off_ledger)
    assert w_stale_scr.settled is False
    assert w_stale_scr.status == "unresolved_settlement"
    assert w_stale_scr.env_displacement_upper_k is None
    assert w_stale_scr.reason == "missing_environmental_settlement_evidence"

    # Fresh T_screen, but T1 present in state and completely missing from settlement buffer -> rejected!
    planner._zl_tscr = list(fresh_scr)
    planner._zl_t1 = []
    w_no_t1 = planner._evaluate_zero_load_settlement(st_with_env, bel, off_ledger)
    assert w_no_t1.settled is False
    assert w_no_t1.status == "unresolved_settlement"
    assert w_no_t1.env_displacement_upper_k is None
    assert w_no_t1.reason == "missing_environmental_settlement_evidence"

    # 4. Positive control: dense gap-free T2 + fresh steady T_screen & T1 + A/B OFF -> settled!
    planner._zl_t1 = list(fresh_t1)
    planner._zl_tf_top = [(ts, 3.25) for ts, _ in fresh_t1]
    w_ok = planner._evaluate_zero_load_settlement(st_with_env, bel, off_ledger)
    assert w_ok.settled is True
    assert w_ok.status == "settled"
    assert w_ok.block_drift_k is not None and w_ok.block_drift_k <= 0.005
    assert w_ok.block_drift_upper_95_k is not None and w_ok.block_drift_upper_95_k <= 0.005
    assert w_ok.env_displacement_upper_k is not None and w_ok.env_displacement_upper_k <= 0.005


def test_deadline_fallback_all_phases_empty_corridor_and_protective_zero() -> None:
    """Astra #6 §4 & fullpass Finding #1 regression for `_deadline_fallback` and `apply_physical_guards`."""
    from dataclasses import replace

    cfg = PlantConfig(dt_control_s=0.2, slew_down_w_per_s=2.0)  # 0.4 W/tick at 5 Hz
    ledger = ObservationLedger()

    def _make_always_late_planner() -> Oed2Planner:
        clk = [0.0]

        def _late() -> float:
            clk[0] += 0.25  # 250 ms > 180 ms deadline on every tick
            return clk[0]

        p = Oed2Planner(planner_config=PlannerConfig(deadline_ms=180.0), clock_fn=_late)
        p.reset(cfg)
        return p

    base_active_st = PlantState(
        now_s=500.0,
        last_applied_power_w=6.0,
        power_a_w=4.0,
        power_b_w=2.0,
        t2_latest_k=60.0,
        t1_latest_k=95.0,
        tf_top_latest_k=65.0,
        tf_mid_latest_k=63.0,
        tf_bot_latest_k=61.5,
        t_screen_latest_k=100.0,
        heater_temp_est_k=72.0,
        actuator_mode="TRACK",
        tripped=False,
    )

    # (a) Active positive power: fallback computed strictly from state.last_applied_power_w
    #     (NOT _last_safe_power_w), matching ClosedLoop.lean::safeFallbackPowerRat!
    p_act = _make_always_late_planner()
    p_act._engaged = True
    p_act._lifecycle_phase = "ACTIVE_CONTINUOUS_HEATING"
    p_act._active_mode = "hold_pace"
    p_act._last_safe_power_w = 12.0  # intentionally stale != last_applied_power_w (6.0)
    act_a = p_act.step(base_active_st, [], ledger)
    assert act_a.fallback_used is True
    assert act_a.actuator_mode == "TRACK"
    assert act_a.menu_id == "deadline_fallback"
    assert act_a.window_decision is None
    assert act_a.power_w == pytest.approx(5.6, abs=1e-12)
    rec_a = p_act.last_decision_record
    assert rec_a["decision_kind"] == "fallback"
    assert rec_a["evaluated_candidates"] == ()
    assert rec_a["window_choice"] is None
    assert rec_a["menu_id"] == "deadline_fallback"

    # (b) Repeated timeouts driving small positive power (0.6 -> 0.2 -> 0.0 W) during
    #     ACTIVE_CONTINUOUS_HEATING: explicit protective zero, NO retrospective terminal ramp,
    #     and audit_continuous_heating honestly flags premature_zero_violation!
    p_rep = _make_always_late_planner()
    p_rep._engaged = True
    p_rep._engage_time_s = 10.0
    p_rep._lifecycle_phase = "ACTIVE_CONTINUOUS_HEATING"
    p_rep._active_mode = "hold_pace"
    p_rep._record_lifecycle_event(10.0, "ACTIVE_CONTINUOUS_HEATING")

    st1 = replace(base_active_st, now_s=500.0, last_applied_power_w=0.6, power_a_w=0.4, power_b_w=0.2)
    a1 = p_rep.step(st1, [], ledger)
    assert a1.power_w == pytest.approx(0.2, abs=1e-12)
    assert a1.reason.startswith("deadline_guard_fallback:")

    st2 = replace(base_active_st, now_s=500.2, last_applied_power_w=0.2, power_a_w=0.133, power_b_w=0.067)
    a2 = p_rep.step(st2, [], ledger)
    assert a2.power_w == 0.0
    assert a2.actuator_mode == "TRACK"
    assert a2.reason == "deadline_fallback_protective_zero"
    assert a2.lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING"
    assert a2.menu_id == "deadline_fallback"
    assert all(lbl != "TERMINAL_RAMP_DOWN" for _, lbl in p_rep.lifecycle_events)
    assert any(lbl == "DEADLINE_FALLBACK_PROTECTIVE_ZERO" for _, lbl in p_rep.lifecycle_events)

    aud_rep = audit_continuous_heating(
        [(10.0, 0.6), (500.0, 0.6), (500.2, 0.2), (500.4, 0.0)],
        lifecycle_events=p_rep.lifecycle_events,
    )
    assert aud_rep["strictly_continuous_positive"] is False
    assert aud_rep["verdict"] == "premature_zero_violation"
    assert aud_rep["zero_drop_count"] >= 1

    # (c) Empty admissible corridor (p_slew_lo > p_hard_upper) MUST latch TRIP (0.0 W),
    #     never silently lowering p_lo!
    p_emp = _make_always_late_planner()
    p_emp._engaged = True
    p_emp._lifecycle_phase = "ACTIVE_CONTINUOUS_HEATING"
    p_emp._active_mode = "slow_brake"
    st_empty = PlantState(
        now_s=20.0,
        last_applied_power_w=10.0,  # p_slew_lo = 9.6 W > p_heater_safe (~4.9 W at Tf_top=286 K)
        power_a_w=6.67,
        power_b_w=3.33,
        t2_latest_k=285.0,
        t1_latest_k=290.0,
        tf_top_latest_k=286.0,
        tf_mid_latest_k=285.5,
        tf_bot_latest_k=285.0,
        t_screen_latest_k=290.0,
        heater_temp_est_k=295.0,  # below 302 K thermal trip, so empty corridor triggers TRIP!
        actuator_mode="TRACK",
        tripped=False,
    )
    g_emp = apply_physical_guards(
        raw_power_w=9.6,
        state=st_empty,
        belief=p_emp.belief(),
        config=cfg,
        mode="slow_brake",
        dt_s=0.2,
    )
    assert g_emp.actuator_mode == "TRIP"
    assert g_emp.power_w == 0.0
    assert "empty_admissible_corridor_trip" in g_emp.reason

    a_emp = p_emp.step(st_empty, [], ledger)
    assert a_emp.actuator_mode == "TRIP"
    assert a_emp.power_w == 0.0
    assert a_emp.menu_id == "trip"
    assert a_emp.lifecycle_phase == "RUN_COMPLETE"
    assert p_emp.last_decision_record["decision_kind"] == "trip"
    assert p_emp.last_decision_record["evaluated_candidates"] == ()
    assert p_emp.last_decision_record["window_choice"] is None
    # Verify TRIP stays latched on subsequent normal tick
    a_after = p_emp.step(replace(base_active_st, now_s=20.2), [], ledger)
    assert a_after.actuator_mode == "TRIP" and a_after.power_w == 0.0

    # (d) TERMINAL_RAMP_DOWN fallback respects monotonic nonincreasing power (<= p_prev)
    p_ramp = _make_always_late_planner()
    p_ramp._engaged = True
    p_ramp._lifecycle_phase = "TERMINAL_RAMP_DOWN"
    p_ramp._active_mode = "terminal_ramp"
    p_ramp._ramp_start_s = 3000.0
    p_ramp._ramp_start_power_w = 2.0
    p_ramp._ramp_duration_s = 120.0
    p_ramp._ramp_power_ceiling_w = 1.8
    st_ramp = PlantState(
        now_s=3020.0,
        last_applied_power_w=1.8,
        power_a_w=1.2,
        power_b_w=0.6,
        t2_latest_k=6.5,
        t1_latest_k=48.0,
        tf_top_latest_k=8.0,
        tf_mid_latest_k=7.5,
        tf_bot_latest_k=7.0,
        t_screen_latest_k=60.0,
        heater_temp_est_k=9.5,
        actuator_mode="TRACK",
        tripped=False,
    )
    a_ramp = p_ramp.step(st_ramp, [], ledger)
    assert a_ramp.fallback_used is True
    assert a_ramp.actuator_mode == "TRACK"
    assert a_ramp.power_w == pytest.approx(1.4, abs=1e-12)
    assert a_ramp.power_w <= st_ramp.last_applied_power_w
    assert p_ramp._ramp_power_ceiling_w <= a_ramp.power_w + 1e-12
    assert p_ramp.last_decision_record["decision_kind"] == "fallback"
    assert p_ramp.last_decision_record["evaluated_candidates"] == ()
    assert p_ramp.last_decision_record["window_choice"] is None

    # (e) ZERO_LOAD_COOLDOWN_SETTLE / RUN_COMPLETE stay at 0.0 W on deadline fallback
    #     (BASE_SETTLED runs O(1) deterministic RUN_COMPLETE dispatch ahead of deadline fallback!)
    for phase_name in ("ZERO_LOAD_COOLDOWN_SETTLE", "RUN_COMPLETE"):
        p_zl = _make_always_late_planner()
        p_zl._engaged = True
        p_zl._lifecycle_phase = phase_name
        p_zl._active_mode = "zero_load_settle"
        p_zl._zero_load_start_s = 3500.0
        st_zl = PlantState(
            now_s=3600.0,
            last_applied_power_w=0.0,
            power_a_w=0.0,
            power_b_w=0.0,
            t2_latest_k=2.9,
            t1_latest_k=48.0,
            tf_top_latest_k=3.0,
            tf_mid_latest_k=3.0,
            tf_bot_latest_k=2.95,
            t_screen_latest_k=58.0,
            heater_temp_est_k=3.0,
            actuator_mode="TRACK",
            tripped=False,
        )
        a_zl = p_zl.step(st_zl, [], ledger)
        assert a_zl.power_w == 0.0
        assert a_zl.actuator_mode == "TRACK"
        assert a_zl.fallback_used is True
        assert a_zl.menu_id == "deadline_fallback"
        rec_zl = p_zl.last_decision_record
        assert rec_zl["decision_kind"] == "fallback"
        assert rec_zl["evaluated_candidates"] == ()
        assert rec_zl["window_choice"] is None


def test_b3_frozen_active_refinement_does_not_terminate_run_closed_loop_early() -> None:
    """@codex [P1]: active refinement diagnostics MUST NOT stop B3FrozenPlanner before RUN_COMPLETE."""
    from dataclasses import replace

    from formal.adaptive_oed.evaluator import run_closed_loop

    # 1. Direct active-phase replan check: live belief already meets target_reached,
    #    yet action.stopping_decision MUST remain None (stopping_status == 'continue').
    cfg_u = PlantConfig(dt_control_s=0.2, target_sd_w=50.0)
    for cls in (B3FrozenPlanner, Oed2Planner):
        pl = cls(
            planner_config=PlannerConfig(
                require_warm_end=False,
                require_cold_end=False,
                target_coverage_frac=0.05,
            ),
            clock_fn=lambda: 0.0,
        )
        pl.reset(cfg_u)
        pl._engaged = True
        pl._engage_time_s = 10.0
        pl._lifecycle_phase = "ACTIVE_CONTINUOUS_HEATING"
        pl.estimator._visited_mask = tuple(True for _ in DEFAULT_T_GRID_K)
        pl.estimator._unique_count = 50
        pl.estimator._cached_snapshot = pl.estimator._build_snapshot()
        st = PlantState(
            now_s=100.0,
            last_applied_power_w=4.0,
            power_a_w=2.67,
            power_b_w=1.33,
            t2_latest_k=80.0,
            t1_latest_k=110.0,
            tf_top_latest_k=84.0,
            tf_mid_latest_k=82.5,
            tf_bot_latest_k=81.0,
            t_screen_latest_k=120.0,
            heater_temp_est_k=90.0,
            actuator_mode="TRACK",
            tripped=False,
        )
        act = pl.step(st, [], ObservationLedger())
        assert pl.refinement_diagnostic is not None
        assert pl.refinement_diagnostic.status == "target_reached"
        assert act.stopping_decision is None
        assert pl.last_decision_record["stopping_status"] == "continue"
        assert pl.last_decision_record["refinement_status"] == "target_reached"

    # 2. Full closed-loop run_closed_loop with B3FrozenPlanner where live refinement reaches
    #    target_reached mid-descent: MUST NOT terminate early, MUST complete ramp + settlement!
    sc = replace(make_benchmark_scenarios()[0], screen_init_k=52.0, screen_final_k=50.0)
    cfg = PlantConfig(
        dt_control_s=1.0,
        t_init_k=28.0,
        target_sd_w=25.0,
        max_horizon_s=1800.0,
    )
    pcfg = PlannerConfig(
        engage_min_time_s=2.0,
        engage_drop_k=0.2,
        require_warm_end=False,
        require_cold_end=False,
        target_coverage_frac=0.05,
        diminishing_coverage_frac=0.05,
    )
    frz = B3FrozenPlanner(planner_config=pcfg, clock_fn=lambda: 0.0)
    outcome, eval_trace = run_closed_loop(sc, cfg, frz, record_trace=True)

    phases = [row["action"]["lifecycle_phase"] for row in eval_trace]
    assert "ACTIVE_CONTINUOUS_HEATING" in phases
    assert "TERMINAL_RAMP_DOWN" in phases
    assert "ZERO_LOAD_COOLDOWN_SETTLE" in phases
    assert "BASE_SETTLED" in phases
    assert phases[-1] == "RUN_COMPLETE"
    # Verify refinement hit target_reached during active descent yet stopping_status stayed continue!
    active_ref_hits = [
        r for r in frz.trace
        if r["lifecycle_phase"] == "ACTIVE_CONTINUOUS_HEATING"
        and r["refinement_status"] == "target_reached"
    ]
    assert len(active_ref_hits) >= 1
    assert all(r["stopping_status"] == "continue" for r in active_ref_hits)
    assert outcome.extra.get("settlement_status") == "settled"


def test_sdirk2_cartridge_profile_matches_window_zoh_electrical_integral() -> None:
    """On a 0.5 W/s 1 Hz ramp, SDIRK2 profile electrical energy matches window.power_avg_w * dur_eff < 1e-9."""
    cfg = PlantConfig(dt_control_s=0.2, ls218_poll_interval_s=0.6, keithley_poll_interval_s=1.0)
    est = SequentialBayesianEstimator(cfg)
    ledger = ObservationLedger()
    gamma = 1.0 - 1.0 / math.sqrt(2.0)

    cid = 0
    for k in range(1, 31):
        t_s = float(k)
        p_tot = 1.0 + 0.5 * t_s  # 0.5 W/s 1 Hz ramp
        p_a = (2.0 / 3.0) * p_tot
        p_b = (1.0 / 3.0) * p_tot
        t2 = 120.0 - 0.08 * t_s
        evs = [
            InputEvent("P_a", k, t_s, t_s, 0.02, p_a, "W", "good", "k", "k"),
            InputEvent("P_b", k, t_s, t_s, 0.02, p_b, "W", "good", "k", "k"),
        ]
        for sub in (0.0, 0.5):
            ts = t_s - 0.5 + sub
            if ts <= 0.0:
                continue
            cid += 1
            t_cur = 120.0 - 0.08 * ts
            evs.extend(
                [
                    InputEvent("T2", cid, ts, t_s, 0.05, t_cur, "K", "good", "c", "ls218"),
                    InputEvent("Tf_top", cid, ts, t_s, 0.05, t_cur + 3.0, "K", "good", "c", "ls218"),
                    InputEvent("Tf_mid", cid, ts, t_s, 0.05, t_cur + 2.0, "K", "good", "c", "ls218"),
                    InputEvent("Tf_bot", cid, ts, t_s, 0.05, t_cur + 1.0, "K", "good", "c", "ls218"),
                    InputEvent("T_screen", cid, ts, t_s, 0.05, 160.0, "K", "good", "c", "ls218"),
                ]
            )
        accepted = ledger.ingest(evs, t_s)
        st = PlantState(
            now_s=t_s,
            last_applied_power_w=p_tot,
            power_a_w=p_a,
            power_b_w=p_b,
            t2_latest_k=t2,
            t1_latest_k=140.0,
            tf_top_latest_k=t2 + 3.0,
            tf_mid_latest_k=t2 + 2.0,
            tf_bot_latest_k=t2 + 1.0,
            t_screen_latest_k=160.0,
            heater_temp_est_k=t2 + 6.0,
        )
        est.update(st, accepted, ledger, target_window_s=6.0)

    profiled = [w for w in est.windows if w.substep_profile]
    assert len(profiled) >= 2
    for w in profiled:
        dur_eff = sum(dt for dt, *_ in w.substep_profile)
        assert dur_eff > 0.0
        e_prof = sum(
            dt * ((1.0 - gamma) * p1 + gamma * p2)
            for dt, p1, p2, _, _ in w.substep_profile
        )
        p_prof_avg = e_prof / dur_eff
        assert abs(p_prof_avg - w.power_avg_w) < 1e-9, (
            f"SDIRK2 profile avg {p_prof_avg:.12f} != ZOH window avg {w.power_avg_w:.12f}"
        )
        assert abs(e_prof - w.power_avg_w * dur_eff) < 1e-9


def test_bg_fix_frac_quadrature_resolves_narrow_posterior() -> None:
    """Concentrated bg_fix_frac posterior keeps positive variance and an accurate off-grid mean."""
    from dataclasses import replace

    from formal.adaptive_oed.inference import (
        IDX_B0,
        IDX_BG_FIX_FRAC,
        UnifiedCartridgeState,
        _forward_window_channels,
        solve_map_laplace,
    )

    ap = AssemblyPriorSpec(
        background_b0_w_mean=5.0,
        background_b0_w_sd=0.002,  # tightly anchored B0 so f*B0 constrains f
        bg_fix_frac_mean=0.45,
        bg_fix_frac_sd=0.15,  # coarse 35-point spacing is ~0.035, wider than the target SD
        rad_eps_a_log_sd=1e-4,
        cu_cp_scale_sd=1e-4,
        stage2_mass_cu_kg_sd=1e-4,
        contact_g20_log_sd=1e-4,
        contact_exp_sd=1e-4,
        heater_contact_log_sd=1e-4,
        power_gain_sd=1e-5,
    )
    cfg = PlantConfig(dt_control_s=1.0, t_init_k=120.0, assembly_prior=ap)
    prior = build_prior_from_assembly(ap)
    n_knots = prior.n_knots
    f_true = 0.4373  # strictly off any coarse grid node
    theta_true = prior.mean.copy()
    theta_true[n_knots + IDX_B0] = 5.0
    theta_true[n_knots + IDX_BG_FIX_FRAC] = f_true

    # Seal real WindowSummary records from a brief plant snippet, then assign exact noise-free
    # observations at theta_true with tight fixture/s2 variances.
    sc = make_benchmark_scenarios()[0]
    plant = CoupledCryoPlant(sc, cfg)
    st = plant.state()
    led = ObservationLedger()
    est = SequentialBayesianEstimator(cfg, prior=prior)
    # Keep the heater off through the first sealed window to establish the
    # equilibrium initial condition used to generate the synthetic observations.
    heater_on_s = 8.0
    for _ in range(70):
        evs = led.ingest(plant.observe(), st.now_s)
        est.update(st, evs, led, target_window_s=6.0)
        st = plant.advance(0.0 if st.now_s < heater_on_s else 10.0, dt_s=1.0)

    assert len(est.windows) >= 6
    noise = NoiseModelConfig()
    assert est.windows[0].t_end_s <= heater_on_s
    assert abs(est.windows[0].power_avg_w) < noise.power_noise_w
    cart_st = UnifiedCartridgeState()
    synth_wins = []
    for w in est.windows[:8]:
        w_tight = replace(
            w,
            var_fix_w2=2e-4,
            var_s2_w2=2e-4,
            var_tot_w2=2e-4,
            var_corr_w2=0.0,
            var_contact_ou_w2=0.0,
        )
        ch_out = _forward_window_channels(theta_true, w_tight, n_knots, cart_st)
        pred_map = {name: pred for name, _, pred, _, _, _ in ch_out}
        synth_wins.append(
            replace(
                w_tight,
                y_fix_w=pred_map["fix"],
                y_s2_w=pred_map["s2"],
                y_grad_k=pred_map.get("grad", w_tight.y_grad_k),
            )
        )

    res = solve_map_laplace(
        windows=synth_wins,
        prior=prior,
        noise=noise,
        t2_samples_k=[w.t2_mid_k for w in synth_wins],
        target_resolution_k=2.0,
        now_s=float(synth_wins[-1].t_end_s),
        unique_conversions=100,
    )
    f_idx = n_knots + IDX_BG_FIX_FRAC
    f_post_mean = float(res.theta_map[f_idx])
    f_post_var = float(res.cov[f_idx, f_idx])
    f_post_sd = math.sqrt(max(f_post_var, 0.0))

    assert f_post_var > 0.0
    assert 3e-4 < f_post_sd < 0.01, f"Expected narrow positive posterior SD below 0.01, got {f_post_sd}"
    assert abs(f_post_mean - f_true) < 0.003, (
        f"Expected off-grid f_true={f_true}, got f_post_mean={f_post_mean} (snapped to coarse grid?)"
    )


def test_trip_emits_incomplete_stopping_and_terminates_closed_loop_immediately() -> None:
    """@codex [P2]: latched TRIP emits StoppingDecision('incomplete') and stops run_closed_loop immediately."""
    from formal.adaptive_oed.evaluator import run_closed_loop

    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(
        dt_control_s=0.2,
        t_init_k=303.0,  # exceeds t_heater_max_safe_k (305 K) - HEATER_TRIP_MARGIN_K (3 K) = 302 K
        max_horizon_s=600.0,
        target_sd_w=50.0,  # intentionally huge so target_reached must still NEVER override TRIP!
    )

    for ctrl_cls in (Oed2Planner, B3FrozenPlanner):
        ctrl = ctrl_cls(clock_fn=lambda: 0.0)
        outcome, eval_trace = run_closed_loop(sc, cfg, ctrl, record_trace=True)

        assert outcome.total_time_s < 50.0, (
            f"{ctrl_cls.__name__} failed to terminate immediately on TRIP: t={outcome.total_time_s}s"
        )
        assert outcome.stopping_status == "incomplete"
        assert outcome.succeeded is False
        assert len(eval_trace) >= 1
        last_act = eval_trace[-1]["action"]
        assert last_act["actuator_mode"] == "TRIP"
        assert last_act["power_w"] == 0.0
        assert last_act["lifecycle_phase"] == "RUN_COMPLETE"
        assert last_act["stopping_status"] == "incomplete"
        assert ctrl.last_decision_record["decision_kind"] == "trip"
        assert ctrl.last_decision_record["stopping_status"] == "incomplete"

        # Calling step() again after TRIP with a tight belief MUST stay latched at TRIP + incomplete
        ctrl.estimator._visited_mask = tuple(True for _ in DEFAULT_T_GRID_K)
        ctrl.estimator._unique_count = 100
        ctrl.estimator._cached_snapshot = ctrl.estimator._build_snapshot()
        st_cool = PlantState(
            now_s=10.0,
            last_applied_power_w=0.0,
            power_a_w=0.0,
            power_b_w=0.0,
            t2_latest_k=50.0,
            t1_latest_k=90.0,
            tf_top_latest_k=52.0,
            tf_mid_latest_k=51.0,
            tf_bot_latest_k=50.5,
            t_screen_latest_k=95.0,
            heater_temp_est_k=53.0,
        )
        act_post = ctrl.step(st_cool, [], ObservationLedger())
        assert act_post.actuator_mode == "TRIP"
        assert act_post.power_w == 0.0
        assert act_post.stopping_decision is not None
        assert act_post.stopping_decision.status == "incomplete"


def test_settlement_live_witness_forwarding_and_unresolved_hit_cap_incomplete() -> None:
    """Seam §6.3: live ZERO_LOAD_COOLDOWN_SETTLE forwards witness; unresolved hit_cap emits incomplete."""
    cfg = PlantConfig(dt_control_s=0.2, target_sd_w=50.0, max_horizon_s=9000.0)
    pl = Oed2Planner(
        planner_config=PlannerConfig(
            max_settle_s=1200.0,
            require_warm_end=False,
            require_cold_end=False,
            target_coverage_frac=0.05,
        ),
        clock_fn=lambda: 0.0,
    )
    pl.reset(cfg)
    # Give belief full coverage & tiny SD vs target_sd_w=50 so evaluate_stopping_rule WOULD say target_reached
    pl.estimator._visited_mask = tuple(True for _ in DEFAULT_T_GRID_K)
    pl.estimator._unique_count = 100
    pl.estimator._cached_snapshot = pl.estimator._build_snapshot()

    # 1. Entry tick TERMINAL_RAMP_DOWN -> ZERO_LOAD_COOLDOWN_SETTLE forwards live witness (A/B OFF)
    pl._engaged = True
    pl._lifecycle_phase = "TERMINAL_RAMP_DOWN"
    pl._ramp_start_s = 100.0
    pl._ramp_start_power_w = 1.0
    pl._ramp_duration_s = 120.0
    st_entry = PlantState(
        now_s=220.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=3.0,
        t1_latest_k=48.0,
        tf_top_latest_k=3.1,
        tf_mid_latest_k=3.1,
        tf_bot_latest_k=3.05,
        t_screen_latest_k=58.0,
        heater_temp_est_k=3.1,
        actuator_mode="TRACK",
        tripped=False,
    )
    ledger = _settlement_off_ledger(220.0, 220.0)
    act_entry = pl.step(st_entry, list(ledger.events), ledger)
    assert act_entry.lifecycle_phase == "ZERO_LOAD_COOLDOWN_SETTLE"
    assert act_entry.settlement_witness is not None
    assert act_entry.settlement_witness.settled is False
    assert act_entry.settlement_witness.branch_a_off_confirmed is True
    assert act_entry.settlement_witness.branch_b_off_confirmed is True
    assert act_entry.stopping_decision is None

    # 2. Waiting tick during ZERO_LOAD_COOLDOWN_SETTLE also forwards live witness (settled=False, A/B OFF)
    st_wait = PlantState(
        now_s=300.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=2.95,
        t1_latest_k=48.0,
        tf_top_latest_k=3.0,
        tf_mid_latest_k=3.0,
        tf_bot_latest_k=2.98,
        t_screen_latest_k=58.0,
        heater_temp_est_k=3.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    wait_events = ledger.ingest(list(_settlement_off_ledger(220.0, 300.0).events), st_wait.now_s)
    act_wait = pl.step(st_wait, wait_events, ledger)
    assert act_wait.lifecycle_phase == "ZERO_LOAD_COOLDOWN_SETTLE"
    assert act_wait.settlement_witness is not None
    assert act_wait.settlement_witness.settled is False
    assert act_wait.settlement_witness.branch_a_off_confirmed is True
    assert act_wait.settlement_witness.branch_b_off_confirmed is True
    assert act_wait.stopping_decision is None

    # 3. Hitting max_settle_s (1200 s) unresolved MUST emit StoppingDecision(status="incomplete"),
    #    NEVER target_reached or diminishing_returns!
    st_cap = PlantState(
        now_s=220.0 + 1200.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=2.95,
        t1_latest_k=48.0,
        tf_top_latest_k=3.0,
        tf_mid_latest_k=3.0,
        tf_bot_latest_k=2.98,
        t_screen_latest_k=58.0,
        heater_temp_est_k=3.0,
        actuator_mode="TRACK",
        tripped=False,
    )
    cap_events = ledger.ingest(list(_settlement_off_ledger(220.0, 1420.0).events), st_cap.now_s)
    act_cap = pl.step(st_cap, cap_events, ledger)
    assert act_cap.lifecycle_phase == "RUN_COMPLETE"
    assert act_cap.settlement_witness is not None
    assert act_cap.settlement_witness.settled is False
    assert act_cap.settlement_witness.status == "unresolved_settlement"
    assert act_cap.stopping_decision is not None
    assert act_cap.stopping_decision.status == "incomplete"
    assert "settle_cap_or_horizon_reached" in act_cap.stopping_decision.reason


def test_settlement_requires_t1_evidence_even_when_t1_never_reported() -> None:
    """P1 regression: missing T1 (`t1_latest_k=None` and `_zl_t1=[]`) fails closed in planner & comparator FSM."""
    from formal.adaptive_oed.benchmark import _TerminalZeroLoadSettleFSM

    cfg = PlantConfig(dt_control_s=0.2, ls218_poll_interval_s=0.6)
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)
    bel = planner.belief()

    t0 = 1000.0
    t_now = 1600.0
    dense_t2 = [(t0 + 0.6 * k, 3.2) for k in range(1, 1000) if t0 + 0.6 * k <= t_now]
    fresh_scr = [(t_now - 60.0 + 1.0 * i, 52.0) for i in range(60)]
    st_never_t1 = PlantState(
        now_s=t_now,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=3.2,
        t1_latest_k=None,
        tf_top_latest_k=None,
        tf_mid_latest_k=None,
        tf_bot_latest_k=None,
        t_screen_latest_k=52.0,
        heater_temp_est_k=None,
        actuator_mode="TRACK",
        tripped=False,
    )

    planner._lifecycle_phase = "ZERO_LOAD_COOLDOWN_SETTLE"
    planner._zero_load_start_s = t0
    planner._ramp_start_s = t0 - 120.0
    planner._emitted_active_tick = True
    off_ledger = _settlement_off_ledger(t0, t_now)
    planner._t2_raw_min_k = 3.2
    planner._zl_t2 = list(dense_t2)
    planner._zl_tscr = list(fresh_scr)
    planner._zl_t1 = []
    planner._zl_tf_top = []
    w_planner = planner._evaluate_zero_load_settlement(st_never_t1, bel, off_ledger)
    assert w_planner.settled is False
    assert w_planner.status == "unresolved_settlement"
    assert w_planner.env_displacement_upper_k is None
    assert "missing_environmental_settlement_evidence" in w_planner.reason

    fsm = _TerminalZeroLoadSettleFSM()
    fsm.phase = "ZERO_LOAD_COOLDOWN_SETTLE"
    fsm.zero_confirmed_at_s = t0
    fsm._t2_raw_min_k = 3.2
    fsm._zl_t2 = list(dense_t2)
    fsm._zl_tscr = list(fresh_scr)
    fsm._zl_t1 = []
    fsm._zl_tf_top = []
    w_fsm = fsm._evaluate_zero_load_settlement(
        state=st_never_t1,
        live_belief=bel,
        config=cfg,
        estimator=planner.estimator,
        planner_cfg=PlannerConfig(),
    )
    assert w_fsm.settled is False
    assert w_fsm.status == "unresolved_settlement"
    assert w_fsm.env_displacement_upper_k is None
    assert "missing_environmental_settlement_evidence" in w_fsm.reason


def test_settlement_entry_tick_retention_and_exact_validator_parity_astra_c11() -> None:
    """Astra #11 §1 regression: retain entry-tick conversions & exact 0.0 parity with validate_settlement_witness."""
    from formal.adaptive_oed.evaluator import validate_settlement_witness

    cfg = PlantConfig(dt_control_s=0.6, ls218_poll_interval_s=0.6, max_horizon_s=9000.0)
    pl = Oed2Planner(clock_fn=lambda: 0.0)
    pl.reset(cfg)
    ledger = ObservationLedger()

    # Position planner at end of TERMINAL_RAMP_DOWN (t_entry = 220.0 s)
    pl._engaged = True
    pl._lifecycle_phase = "TERMINAL_RAMP_DOWN"
    pl._ramp_start_s = 100.0
    pl._ramp_start_power_w = 1.0
    pl._ramp_duration_s = 120.0

    # Pre-entry ramp conversion at t = 219.4 s (MUST be pruned when zero_load_start_s = 220.0 s)
    pre_evs = ledger.ingest(
        [
            InputEvent("T2", 1, 219.4, 219.4, 0.05, 3.10, "K", "good", "c", "ls218"),
            InputEvent("T1", 1, 219.4, 219.4, 0.05, 48.0, "K", "good", "c", "ls218"),
            InputEvent("T_screen", 1, 219.4, 219.4, 0.05, 58.0, "K", "good", "c", "ls218"),
            InputEvent("Tf_top", 1, 219.4, 219.4, 0.05, 3.15, "K", "good", "c", "ls218"),
        ],
        219.4,
    )
    st_pre = PlantState(
        now_s=219.4,
        last_applied_power_w=0.01,
        power_a_w=0.007,
        power_b_w=0.003,
        t2_latest_k=3.10,
        t1_latest_k=48.0,
        tf_top_latest_k=3.15,
        tf_mid_latest_k=3.12,
        tf_bot_latest_k=3.11,
        t_screen_latest_k=58.0,
        heater_temp_est_k=3.16,
        actuator_mode="TRACK",
        tripped=False,
    )
    pl.step(st_pre, pre_evs, ledger)
    assert pl.lifecycle_phase == "TERMINAL_RAMP_DOWN"

    # Entry tick at t = 220.0 s (confirmed A/B OFF): delivers causal conversion AT sample_time_s = 220.0 s!
    # Also supply an intentionally lower non-ledger state.t2_latest_k = 2.50 to verify _t2_raw_min_k ignores it.
    t_entry = 220.0
    entry_evs = ledger.ingest(
        [
            InputEvent("T2", 2, t_entry, t_entry, 0.05, 2.950, "K", "good", "c", "ls218"),
            InputEvent("T1", 2, t_entry, t_entry, 0.05, 48.0, "K", "good", "c", "ls218"),
            InputEvent("T_screen", 2, t_entry, t_entry, 0.05, 58.0, "K", "good", "c", "ls218"),
            InputEvent("Tf_top", 2, t_entry, t_entry, 0.05, 3.00, "K", "good", "c", "ls218"),
            InputEvent("P_a", 2, t_entry, t_entry, 0.0, 1e-5, "W"),
            InputEvent("P_b", 2, t_entry, t_entry, 0.0, -1e-5, "W"),
        ],
        t_entry,
    )
    st_entry = PlantState(
        now_s=t_entry,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=2.50,  # non-ledger estimate must NOT pollute _t2_raw_min_k!
        t1_latest_k=48.0,
        tf_top_latest_k=3.00,
        tf_mid_latest_k=2.99,
        tf_bot_latest_k=2.97,
        t_screen_latest_k=58.0,
        heater_temp_est_k=3.00,
        actuator_mode="TRACK",
        tripped=False,
    )
    act_entry = pl.step(st_entry, entry_evs, ledger)
    assert act_entry.lifecycle_phase == "ZERO_LOAD_COOLDOWN_SETTLE"
    assert pl._zl_t2 == [(t_entry, 2.950)], f"Entry-tick T2 conversion dropped or pre-entry leaked: {pl._zl_t2}"
    assert pl._zl_t1 == [(t_entry, 48.0)]
    assert pl._zl_tscr == [(t_entry, 58.0)]
    assert pl._zl_tf_top == [(t_entry, 3.00)]
    assert pl._t2_raw_min_k == 2.950

    # Continue dense 0.6 s steady zero-load conversions until BASE_SETTLED is reached with b_eff < 300 s
    # (so b1_start == t_entry == 220.0 s exercises the exact entry-tick boundary!).
    applied_powers: list[tuple[float, float]] = [(219.4, 0.01), (t_entry, 0.0)]
    branch_powers: list[tuple[float, float, float]] = [(219.4, 0.007, 0.003), (t_entry, 0.0, 0.0)]
    cid = 2
    settled_t: float | None = None
    settled_witness = None

    for k in range(1, 900):
        t_k = round(t_entry + 0.6 * k, 6)
        cid += 1
        # Slight steady cold value 2.948 K (with entry point 2.950 K strictly inside Block 1!)
        evs_k = ledger.ingest(
            [
                InputEvent("T2", cid, t_k, t_k, 0.05, 2.948, "K", "good", "c", "ls218"),
                InputEvent("T1", cid, t_k, t_k, 0.05, 48.0, "K", "good", "c", "ls218"),
                InputEvent("T_screen", cid, t_k, t_k, 0.05, 58.0, "K", "good", "c", "ls218"),
                InputEvent("Tf_top", cid, t_k, t_k, 0.05, 2.99, "K", "good", "c", "ls218"),
                InputEvent("P_a", cid, t_k, t_k, 0.0, 1e-5, "W"),
                InputEvent("P_b", cid, t_k, t_k, 0.0, -1e-5, "W"),
            ],
            t_k,
        )
        applied_powers.append((t_k, 0.0))
        branch_powers.append((t_k, 0.0, 0.0))
        st_k = PlantState(
            now_s=t_k,
            last_applied_power_w=0.0,
            power_a_w=0.0,
            power_b_w=0.0,
            t2_latest_k=2.948,
            t1_latest_k=48.0,
            tf_top_latest_k=2.99,
            tf_mid_latest_k=2.98,
            tf_bot_latest_k=2.96,
            t_screen_latest_k=58.0,
            heater_temp_est_k=2.99,
            actuator_mode="TRACK",
            tripped=False,
        )
        act_k = pl.step(st_k, evs_k, ledger)
        if act_k.lifecycle_phase == "BASE_SETTLED":
            settled_t = t_k
            settled_witness = act_k.settlement_witness
            break

    assert settled_t is not None and settled_witness is not None
    assert settled_witness.settled is True
    assert settled_t - t_entry < 600.0, (
        f"Expected b_eff < 300 s reaching back to t_entry, got dur={settled_t - t_entry:.1f}s"
    )

    ok, err_reason, recomp = validate_settlement_witness(
        settled_witness,
        config=cfg,
        planner_config=pl._planner_cfg,
        noise_config=pl.estimator.noise,
        ledger=ledger,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events={
            "zero_confirmed_s": t_entry,
            "base_settled_s": settled_t,
        },
        belief=pl.belief(),
        total_time_s=settled_t,
        require_tail_binding=True,
    )
    assert ok is True, f"validate_settlement_witness rejected planner witness: {err_reason}"
    assert err_reason is None and recomp is not None
    min_ledger_t2 = min(
        ev.value for ev in ledger.events if ev.channel == "T2" and ev.quality == "good"
    )
    # Exact 0.0 binary64 parity on t_raw_min_k, t_min_initial_k, block_drift_k, drift_u95!
    assert abs(float(settled_witness.t_raw_min_k) - float(min_ledger_t2)) == 0.0
    assert abs(float(settled_witness.t_min_initial_k) - float(recomp.t_min_initial_k)) == 0.0
    assert abs(float(settled_witness.block_drift_k) - float(recomp.block_drift_k)) == 0.0
    assert (
        abs(float(settled_witness.block_drift_upper_95_k) - float(recomp.block_drift_upper_95_k))
        == 0.0
    )


def test_base_settled_completes_in_one_tick_despite_deadline_spike_astra_c12() -> None:
    """Astra #12 §2 regression: wall-clock spike after BASE_SETTLED still completes in 1 tick (t_B + dt)."""
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=9000.0)
    spike_armed = [False]
    call_cnt = [0]

    def _spike_clock() -> float:
        if not spike_armed[0]:
            return 0.0
        call_cnt[0] += 1
        return 0.0 if call_cnt[0] == 1 else 0.50  # 500 ms > 180 ms deadline

    pl = Oed2Planner(planner_config=PlannerConfig(deadline_ms=180.0), clock_fn=_spike_clock)
    pl.reset(cfg)
    ledger = ObservationLedger()

    t_b = 3600.0
    pl._engaged = True
    pl._lifecycle_phase = "BASE_SETTLED"
    pl._active_mode = "zero_load_settle"
    pl._zero_load_start_s = 3000.0
    pl._last_tick_s = t_b
    pl._record_lifecycle_event(t_b, "BASE_SETTLED")

    # Arm wall-clock deadline spike on the exact tick immediately after BASE_SETTLED (t = t_B + dt)
    spike_armed[0] = True
    t_complete = round(t_b + cfg.dt_control_s, 6)
    st_next = PlantState(
        now_s=t_complete,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=2.90,
        t1_latest_k=48.0,
        tf_top_latest_k=2.95,
        tf_mid_latest_k=2.94,
        tf_bot_latest_k=2.92,
        t_screen_latest_k=58.0,
        heater_temp_est_k=2.95,
        actuator_mode="TRACK",
        tripped=False,
    )
    act = pl.step(st_next, [], ledger)
    assert act.lifecycle_phase == "RUN_COMPLETE"
    assert act.fallback_used is False
    assert act.power_w == 0.0
    assert act.actuator_mode == "TRACK"
    assert act.menu_id == "run_complete"
    assert act.stopping_decision is not None
    assert act.stopping_decision.status in ("target_reached", "diminishing_returns", "incomplete")
    assert pl.last_decision_record["now_s"] == pytest.approx(t_b + cfg.dt_control_s, abs=1e-9)
    assert pl.last_decision_record["fallback_used"] is False
    # Verify unconditional TRIP still beats BASE_SETTLED -> RUN_COMPLETE when heater ceiling is violated!
    pl_trip = Oed2Planner(planner_config=PlannerConfig(deadline_ms=180.0), clock_fn=_spike_clock)
    pl_trip.reset(cfg)
    pl_trip._engaged = True
    pl_trip._lifecycle_phase = "BASE_SETTLED"
    pl_trip._last_tick_s = t_b
    st_hot = PlantState(
        now_s=t_complete,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=2.90,
        t1_latest_k=48.0,
        tf_top_latest_k=2.95,
        tf_mid_latest_k=2.94,
        tf_bot_latest_k=2.92,
        t_screen_latest_k=58.0,
        heater_temp_est_k=cfg.t_heater_max_safe_k,  # thermal TRIP ceiling!
        actuator_mode="TRACK",
        tripped=False,
    )
    act_trip = pl_trip.step(st_hot, [], ledger)
    assert act_trip.actuator_mode == "TRIP"
    assert act_trip.power_w == 0.0
    assert act_trip.stopping_decision is not None
    assert act_trip.stopping_decision.status == "incomplete"
