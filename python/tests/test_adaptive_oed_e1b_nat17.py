"""Regression suite for Wave C PR #40 (`E1b`: 17-knot `B2a_nat17_mid` natural cubic spline basis).

Covers:
1. Canonical 17-knot constant `B2A_NAT17_MID_T_GRID_K` geometry, `DEFAULT_T_GRID_K` preservation,
   `W0` linear-in-log(T) continuation above 280 K, strict `validate_t_grid_k` checks, and
   fail-closed `(prior, t_grid_k)` consistency guards.
2. 28-D (`17 Q2 + 11 assembly`) `E1a + E1-window` (`M3_joint_2x2` + 4-state OU + `Q2'(T2)` EIV +
   1D quadrature): online-vs-batch parity without `relinearize()` (`< 1e-9`), `[fix, s2]` vs
   `[s2, fix]` channel-order invariance (`< 1e-11`), and clean `relinearize()`/`retrospective_map()`.
3. End-to-end provenance (`verify_release_by_replay` + `evaluate_release_against_truth`) with
   `expected_t_grid_k=B2A_NAT17_MID_T_GRID_K` across `online_snapshot`, `terminal_relinearize=True`,
   and `retrospective_grid_profile="freeze"`, plus fail-closed rejection on forged knot `137 -> 140 K`
   or default 13-knot `expected_t_grid_k=None`.
4. Full 5 Hz closed-loop `dev_01_nominal` in 28-D with `t_grid_k=B2A_NAT17_MID_T_GRID_K` and
   `deadline_ms=180.0`: 17/17 knots visited, `protocol_adherence.passed=True`,
   `settlement_verified=True`, finite error metrics, and `B3FrozenPlanner` 28-D compatibility.
5. Real 17-knot `Oed2Planner` trace slice certified through `certify_trace.py` and Lean 4
   `FastClosedLoop` (`decide +kernel`, zero edits to `ClosedLoop.lean`; skipped cleanly in
   Lean-less CI unless `OED2_REQUIRE_LEAN=1`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import formal.adaptive_oed as aoed
from formal.adaptive_oed.certify_trace import (
    TraceCertificateCollector,
    audit_certificates,
    resolve_lean_toolchain,
    seal_publication_bundle,
    snapshot_plant_energy,
    verify_chunked_trace_in_lean,
    verify_trace_chain_in_lean,
)
from formal.adaptive_oed.contracts import (
    AssemblyPriorSpec,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.evaluator import (
    DEFAULT_BASIS_KIND,
    _align_belief_to_grid,
    compute_prior_spec_digest,
    evaluate_belief_against_truth,
    evaluate_release_against_truth,
    project_belief_to_diagnostic_grid,
    run_closed_loop,
    verify_release_by_replay,
)
from formal.adaptive_oed.inference import (
    B2A_NAT17_MID_T_GRID_K as INFERENCE_B2A_NAT17_MID_T_GRID_K,
)
from formal.adaptive_oed.inference import (
    IDX_CU_RRR,
    N_ASSEMBLY_PARAMS,
    NoiseModelConfig,
    SequentialBayesianEstimator,
    _CausalWindowBuilder,
    build_default_prior,
    build_prior_from_assembly,
    q2_basis_deriv_weights,
    q2_basis_weights,
    solve_map_laplace,
)
from formal.adaptive_oed.physics import (
    B2A_NAT17_MID_T_GRID_K,
    DEFAULT_T_GRID_K,
    specific_heat_j_kg_k,
    validate_t_grid_k,
)
from formal.adaptive_oed.planner import B3FrozenPlanner, Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import (
    load_trace_bundle,
    replay_trace,
    replay_trace_file,
    run_journal_shadow_replay_objects,
    save_trace_bundle,
)


def _has_lean_mathlib() -> bool:
    """Return True when Lean 4 + Mathlib are installed (or forced via OED2_REQUIRE_LEAN=1)."""
    if os.environ.get("OED2_REQUIRE_LEAN", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        resolve_lean_toolchain()
    except (FileNotFoundError, RuntimeError):
        return False
    return True


def _get_dev_scenario(scenario_id: str = "dev_01_nominal", *, seed: int | None = None):
    sc = next(s for s in make_benchmark_scenarios() if s.scenario_id == scenario_id)
    return replace(sc, seed=seed) if seed is not None else sc


def _collect_17knot_cooldown(
    scenario_id: str = "dev_01_nominal",
    *,
    seed: int = 1001,
    t_init_k: float = 75.0,
    n_ticks: int = 800,
    stop_below_k: float | None = 4.35,
) -> dict[str, Any]:
    """Generate a deterministic short open-dev cooldown stream with real 17-knot windows."""
    sc = _get_dev_scenario(scenario_id, seed=seed)
    cfg = PlantConfig(t_init_k=t_init_k, dt_control_s=0.2, max_horizon_s=float(n_ticks) * 0.2)
    plant = CoupledCryoPlant(sc, cfg)
    nm = NoiseModelConfig(target_window_span_k=cfg.target_resolution_k)
    builder = _CausalWindowBuilder(cfg, nm, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    ledger = ObservationLedger()
    steps: list[tuple[PlantState, list[Any]]] = []
    applied_powers: list[tuple[float, float]] = []
    wins = []

    st = plant.state()
    for tick in range(n_ticks):
        evs = ledger.ingest(plant.observe(), st.now_s)
        steps.append((st, list(evs)))
        applied_powers.append((float(st.now_s), float(st.last_applied_power_w)))
        builder.push_state_context(st)
        for ev in evs:
            if ev.quality == "good" and math.isfinite(ev.value):
                builder.ingest_event(ev)
        wins.extend(builder.try_seal_windows())
        t2_now = st.t2_latest_k if st.t2_latest_k is not None else t_init_k
        if stop_below_k is not None and t2_now < stop_below_k and tick > 200:
            break
        p_cmd = 1.8 if (tick >= 30 and t2_now > 5.0) else 0.0
        st = plant.advance(p_cmd, dt_s=cfg.dt_control_s)

    wins.extend(builder.try_seal_windows(flush_final=True))
    return {
        "scenario": sc,
        "config": cfg,
        "noise": nm,
        "truth_17": plant.truth_for_evaluator(t_grid_k=B2A_NAT17_MID_T_GRID_K),
        "truth_13": plant.truth_for_evaluator(),
        "ledger": ledger,
        "steps": steps,
        "applied_powers": applied_powers,
        "windows": wins,
        "t2_values": list(builder.all_t2_values),
        "t_final_s": float(steps[-1][0].now_s),
    }


def test_e1b_grid_geometry_w0_continuation_and_validation() -> None:
    """17-knot constant geometry, exports, 28-D prior, W0 derivative > 0 at 290 K, and fail-closed guards."""
    expected_17 = (
        4.5,
        6.0,
        8.0,
        10.0,
        14.0,
        20.0,
        30.0,
        45.0,
        56.0,
        70.0,
        88.0,
        110.0,
        137.0,
        170.0,
        202.0,
        240.0,
        280.0,
    )
    assert B2A_NAT17_MID_T_GRID_K == expected_17
    assert aoed.B2A_NAT17_MID_T_GRID_K == expected_17
    assert INFERENCE_B2A_NAT17_MID_T_GRID_K == expected_17
    assert len(DEFAULT_T_GRID_K) == 13
    assert aoed.DEFAULT_T_GRID_K == DEFAULT_T_GRID_K

    # Strictly increasing superset of DEFAULT_T_GRID_K with exact 4 inserted mid-range knots
    assert all(b > a > 0.0 for a, b in pairwise(B2A_NAT17_MID_T_GRID_K))
    assert set(DEFAULT_T_GRID_K).issubset(set(B2A_NAT17_MID_T_GRID_K))
    added_knots = tuple(sorted(set(B2A_NAT17_MID_T_GRID_K) - set(DEFAULT_T_GRID_K)))
    assert added_knots == (56.0, 88.0, 137.0, 202.0)

    # 28-D prior (17 Q2 knots + 11 assembly params) with SPD covariance
    prior17 = build_prior_from_assembly(AssemblyPriorSpec(), t_grid_k=B2A_NAT17_MID_T_GRID_K)
    assert prior17.n_knots == 17
    assert prior17.dim == 17 + N_ASSEMBLY_PARAMS == 28
    assert prior17.t_grid_k == B2A_NAT17_MID_T_GRID_K
    eigvals = np.linalg.eigvalsh(prior17.cov)
    assert float(np.min(eigvals)) > 0.0

    # build_default_prior also supports t_grid_k=B2A_NAT17_MID_T_GRID_K and defaults to 13 knots
    assert build_default_prior().n_knots == 13
    assert build_default_prior(t_grid_k=B2A_NAT17_MID_T_GRID_K).dim == 28

    # W0 linear-in-log(T) continuation above 280 K: derivative at 290 K > 0 and matches FD
    q2_knots = prior17.mean[:17]
    d_w = q2_basis_deriv_weights(290.0, B2A_NAT17_MID_T_GRID_K)
    slope_290 = float(d_w @ q2_knots)
    assert slope_290 > 0.0
    eps_t = 1e-4
    q_hi = float(q2_basis_weights(290.0 + eps_t, B2A_NAT17_MID_T_GRID_K) @ q2_knots)
    q_lo = float(q2_basis_weights(290.0 - eps_t, B2A_NAT17_MID_T_GRID_K) @ q2_knots)
    fd_slope_290 = (q_hi - q_lo) / (2.0 * eps_t)
    assert abs(slope_290 - fd_slope_290) < 1e-8

    # Strict validation fails closed on malformed grids (including complex numbers with zero ComplexWarning!)
    for bad_grid in (
        (4.5,),
        (4.5, 4.5, 10.0),
        (10.0, 4.5, 20.0),
        (0.0, 10.0, 20.0),
        (-4.5, 10.0, 20.0),
        (4.5, float("nan"), 20.0),
        (4.5, float("inf"), 20.0),
        (True, 10.0, 20.0),
        (4.5, np.bool_(True), 20.0),
        (4.5, np.complex128(6.0 + 99.0j), 20.0),
        (4.5, 6.0 + 99.0j, 20.0),
        "4.5,10.0",
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError):
                validate_t_grid_k(bad_grid)  # type: ignore[arg-type]

    # Fail-closed conflict checks when both prior and t_grid_k are supplied
    prior13 = build_default_prior()
    with pytest.raises(ValueError, match="conflicting"):
        SequentialBayesianEstimator(prior=prior13, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    with pytest.raises(ValueError, match="conflicting"):
        Oed2Planner(prior=prior13, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    with pytest.raises(ValueError, match="conflicting"):
        B3FrozenPlanner(prior=prior13, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    with pytest.raises(ValueError, match="pass either controller or t_grid_k"):
        replay_trace([], PlantConfig(), controller=Oed2Planner(), t_grid_k=B2A_NAT17_MID_T_GRID_K)


def _assert_theta_channel_order_invariant(
    theta_a: np.ndarray,
    theta_b: np.ndarray,
    *,
    n_knots: int = 17,
    tol: float = 1e-11,
) -> None:
    """Enforce strict `< tol` absolute on all non-`cu_rrr` coordinates and `< tol` relative on `cu_rrr`."""
    diff = np.abs(np.asarray(theta_a, dtype=np.float64) - np.asarray(theta_b, dtype=np.float64))
    rrr_idx = n_knots + IDX_CU_RRR
    non_rrr_diff = np.delete(diff, rrr_idx)
    assert float(np.max(non_rrr_diff)) < tol
    rrr_scale = max(abs(float(theta_a[rrr_idx])), abs(float(theta_b[rrr_idx])), 1.0)
    assert float(diff[rrr_idx]) / rrr_scale < tol


def test_e1b_28d_online_batch_parity_and_channel_order_invariance() -> None:
    """28-D E1a + E1-window online vs batch parity (< 1e-9) and [fix, s2] vs [s2, fix] (< 1e-11)."""
    data = _collect_17knot_cooldown(n_ticks=700, t_init_k=75.0)
    cfg: PlantConfig = data["config"]
    nm: NoiseModelConfig = data["noise"]
    steps = data["steps"]
    wins = data["windows"]
    assert len(wins) >= 4

    # 1. Online vs batch parity WITHOUT relinearize() in 28-D
    est = SequentialBayesianEstimator(
        cfg,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
        noise=nm,
        relin_every_windows=10_000,
    )
    ld = ObservationLedger()
    for st, evs in steps:
        est.update(st, ld.ingest(evs, st.now_s), ld)

    assert len(est.windows) >= 4
    assert est.posterior_mean.shape == (28,)
    assert est.posterior_cov.shape == (28, 28)

    prior17 = build_prior_from_assembly(cfg.assembly_prior, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    batch_no_relin = solve_map_laplace(
        est.windows,
        prior17,
        nm,
        t2_samples_k=est._builder.all_t2_values,
        target_resolution_k=cfg.target_resolution_k,
        now_s=est._now_s,
        unique_conversions=est._unique_count,
        theta_init=prior17.mean.copy(),
        max_iters=0,
        relin_count=0,
        grid_profile="online",
        use_q2_eiv=True,
    )

    # Online vs batch parity WITHOUT relinearize() across H_full, b_full, posterior_mean, raw_posterior_cov, and snapshot
    assert est._quad_stats is not None and batch_no_relin._quad_stats is not None
    assert float(np.max(np.abs(est._quad_stats.H_full - batch_no_relin._quad_stats.H_full))) < 1e-9
    assert float(np.max(np.abs(est._quad_stats.b_full - batch_no_relin._quad_stats.b_full))) < 1e-9
    assert float(np.max(np.abs(est.posterior_mean - batch_no_relin.theta_map))) < 1e-9
    assert float(np.max(np.abs(est.raw_posterior_cov - batch_no_relin.cov))) < 1e-9

    snap_online = est.snapshot()
    snap_batch = batch_no_relin.snapshot
    assert len(snap_online.t_grid_k) == 17
    assert tuple(snap_online.t_grid_k) == B2A_NAT17_MID_T_GRID_K
    assert float(np.max(np.abs(np.asarray(snap_online.q2_mean_w) - np.asarray(snap_batch.q2_mean_w)))) < 1e-9
    assert float(np.max(np.abs(np.asarray(snap_online.q2_sd_w) - np.asarray(snap_batch.q2_sd_w)))) < 1e-9

    # 2. [fix, s2] vs [s2, fix] channel-order invariance in 28-D:
    #    (a) exact algebraic Cholesky invariance at fixed linearization (< 1e-11 on every entry)
    res_fix_lin = solve_map_laplace(
        est.windows,
        prior17,
        nm,
        t2_samples_k=est._builder.all_t2_values,
        target_resolution_k=cfg.target_resolution_k,
        now_s=est._now_s,
        unique_conversions=est._unique_count,
        theta_init=prior17.mean.copy(),
        max_iters=0,
        grid_profile="freeze",
        use_q2_eiv=True,
        channel_order="fix_then_s2",
    )
    res_s2_lin = solve_map_laplace(
        est.windows,
        prior17,
        nm,
        t2_samples_k=est._builder.all_t2_values,
        target_resolution_k=cfg.target_resolution_k,
        now_s=est._now_s,
        unique_conversions=est._unique_count,
        theta_init=prior17.mean.copy(),
        max_iters=0,
        grid_profile="freeze",
        use_q2_eiv=True,
        channel_order="s2_then_fix",
    )
    assert abs(res_fix_lin.nis_chi2 - res_s2_lin.nis_chi2) < 1e-11
    _assert_theta_channel_order_invariant(res_fix_lin.theta_map, res_s2_lin.theta_map, n_knots=17)
    assert float(np.max(np.abs(res_fix_lin.cov - res_s2_lin.cov))) / float(np.max(np.abs(res_fix_lin.cov))) < 1e-11
    assert float(np.max(np.abs(np.asarray(res_fix_lin.snapshot.q2_mean_w) - np.asarray(res_s2_lin.snapshot.q2_mean_w)))) < 1e-11
    sd_lin_a = np.asarray(res_fix_lin.snapshot.q2_sd_w)
    sd_lin_b = np.asarray(res_s2_lin.snapshot.q2_sd_w)
    assert float(np.max(np.abs(sd_lin_a - sd_lin_b) / np.maximum(sd_lin_a, 1.0))) < 1e-11

    #    (b) full converged LM + freeze quadrature invariance
    res_fix_first = solve_map_laplace(
        est.windows,
        prior17,
        nm,
        t2_samples_k=est._builder.all_t2_values,
        target_resolution_k=cfg.target_resolution_k,
        now_s=est._now_s,
        unique_conversions=est._unique_count,
        grid_profile="freeze",
        use_q2_eiv=True,
        channel_order="fix_then_s2",
    )
    res_s2_first = solve_map_laplace(
        est.windows,
        prior17,
        nm,
        t2_samples_k=est._builder.all_t2_values,
        target_resolution_k=cfg.target_resolution_k,
        now_s=est._now_s,
        unique_conversions=est._unique_count,
        grid_profile="freeze",
        use_q2_eiv=True,
        channel_order="s2_then_fix",
    )
    assert abs(res_fix_first.nis_chi2 - res_s2_first.nis_chi2) < 1e-11
    _assert_theta_channel_order_invariant(res_fix_first.theta_map, res_s2_first.theta_map, n_knots=17)
    # Negative check: degradation > 1e-11 on any non-cu_rrr coordinate (e.g. Q2(280 K) or B0) MUST fail
    for idx_probe in (16, 17):
        degraded = res_s2_first.theta_map.copy()
        degraded[idx_probe] += 2e-11
        with pytest.raises(AssertionError):
            _assert_theta_channel_order_invariant(res_fix_first.theta_map, degraded, n_knots=17)
    assert float(np.max(np.abs(res_fix_first.cov - res_s2_first.cov))) / float(np.max(np.abs(res_fix_first.cov))) < 1e-11
    assert float(np.max(np.abs(np.asarray(res_fix_first.snapshot.q2_mean_w) - np.asarray(res_s2_first.snapshot.q2_mean_w)))) < 1e-11
    sd_lm_a = np.asarray(res_fix_first.snapshot.q2_sd_w)
    sd_lm_b = np.asarray(res_s2_first.snapshot.q2_sd_w)
    assert float(np.max(np.abs(sd_lm_a - sd_lm_b) / np.maximum(sd_lm_a, 1.0))) < 1e-11

    # 3. Clean relinearize() and retrospective_map() with zero NaN/Inf and SPD covariance
    snap_relin = est.relinearize()
    retro = est.retrospective_map(grid_profile="freeze")
    for snap in (snap_online, snap_relin, retro.snapshot):
        mean_arr = np.asarray(snap.q2_mean_w, dtype=np.float64)
        sd_arr = np.asarray(snap.q2_sd_w, dtype=np.float64)
        assert mean_arr.shape == (17,)
        assert sd_arr.shape == (17,)
        assert np.all(np.isfinite(mean_arr))
        assert np.all(np.isfinite(sd_arr))
        assert np.all(sd_arr > 0.0)
    assert np.all(np.isfinite(est.posterior_cov))
    assert float(np.min(np.linalg.eigvalsh(est.posterior_cov))) > 0.0
    assert np.all(np.isfinite(retro.cov))
    assert float(np.min(np.linalg.eigvalsh(retro.cov))) > 0.0


def test_e1b_17knot_provenance_replay_and_fail_closed_tampering() -> None:
    """Genuine 17-knot replay passes across all 3 release modes; forged 137->140 K & 13-knot default fail closed."""
    data = _collect_17knot_cooldown(n_ticks=260, t_init_k=75.0, stop_below_k=None)
    cfg: PlantConfig = data["config"]
    nm: NoiseModelConfig = data["noise"]
    ledger: ObservationLedger = data["ledger"]
    applied_powers = data["applied_powers"]
    steps = data["steps"]

    est = SequentialBayesianEstimator(cfg, t_grid_k=B2A_NAT17_MID_T_GRID_K, noise=nm)
    ld = ObservationLedger()
    for st, evs in steps:
        est.update(st, ld.ingest(evs, st.now_s), ld)

    snap_online = est.snapshot()
    snap_retro = est.retrospective_map(grid_profile="freeze").snapshot
    snap_relin = est.relinearize()

    # (a) online_snapshot
    rep_online = verify_release_by_replay(
        ledger,
        applied_powers,
        cfg,
        snap_online,
        expected_t_grid_k=B2A_NAT17_MID_T_GRID_K,
        noise_config=nm,
    )
    assert rep_online["passed"] is True
    assert rep_online["t_grid_k_match"] is True
    assert rep_online["basis_kind"] == DEFAULT_BASIS_KIND
    assert rep_online["max_mean_diff_w"] < 1e-12

    # (b) terminal_relinearize=True
    rep_relin = verify_release_by_replay(
        ledger,
        applied_powers,
        cfg,
        snap_relin,
        expected_t_grid_k=B2A_NAT17_MID_T_GRID_K,
        noise_config=nm,
        terminal_relinearize=True,
    )
    assert rep_relin["passed"] is True
    assert rep_relin["t_grid_k_match"] is True
    assert rep_relin["max_mean_diff_w"] < 1e-12

    # (c) retrospective_grid_profile="freeze"
    rep_freeze = verify_release_by_replay(
        ledger,
        applied_powers,
        cfg,
        snap_retro,
        expected_t_grid_k=B2A_NAT17_MID_T_GRID_K,
        noise_config=nm,
        retrospective_grid_profile="freeze",
    )
    assert rep_freeze["passed"] is True
    assert rep_freeze["t_grid_k_match"] is True
    assert rep_freeze["max_mean_diff_w"] < 1e-12

    # End-to-end evaluate_release_against_truth with 17-knot truth & expected_t_grid_k
    truth17 = data["truth_17"]
    assert truth17.t_grid_k == B2A_NAT17_MID_T_GRID_K
    outcome = evaluate_release_against_truth(
        scenario=data["scenario"],
        config=cfg,
        method="B3_oed2_nat17",
        stopping_status="incomplete",
        stopping_reason="short_provenance_check",
        total_time_s=data["t_final_s"],
        belief=snap_online,
        truth=truth17,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=applied_powers,
        expected_t_grid_k=B2A_NAT17_MID_T_GRID_K,
        noise_config=nm,
    )
    assert outcome.extra["provenance_replay"]["passed"] is True
    assert "provenance_replay_failed" not in outcome.extra.get("certification_failures", ())
    assert len(outcome.extra["accuracy_by_temperature"]) == 17

    # Negative 1: Forged knot 137.0 -> 140.0 K MUST fail closed
    forged_grid = tuple(140.0 if t == 137.0 else t for t in B2A_NAT17_MID_T_GRID_K)
    forged_belief = replace(snap_online, t_grid_k=forged_grid)
    rep_forged = verify_release_by_replay(
        ledger,
        applied_powers,
        cfg,
        forged_belief,
        expected_t_grid_k=B2A_NAT17_MID_T_GRID_K,
        noise_config=nm,
    )
    assert rep_forged["passed"] is False
    assert rep_forged["t_grid_k_match"] is False
    assert any(r.startswith("t_grid_k_mismatch_vs_replay") for r in rep_forged["reasons"])

    # Negative 2: Checking 17-knot belief against default 13-knot expected_t_grid_k=None MUST fail closed
    rep_default13 = verify_release_by_replay(
        ledger,
        applied_powers,
        cfg,
        snap_online,
        noise_config=nm,
    )
    assert rep_default13["passed"] is False
    assert rep_default13["t_grid_k_match"] is False
    assert "t_grid_k_shape_mismatch" in rep_default13["reasons"]


def test_e1b_full_5hz_closed_loop_dev01_nominal_28d() -> None:
    """Full 5 Hz closed-loop dev_01_nominal in 28-D (B2A_NAT17_MID_T_GRID_K, deadline_ms=180.0)."""
    sc = _get_dev_scenario("dev_01_nominal", seed=1001)
    cfg = PlantConfig()
    planner_cfg = PlannerConfig(deadline_ms=180.0)
    planner = Oed2Planner(
        planner_config=planner_cfg,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
        clock_fn=lambda: 0.0,
    )

    outcome, _ = run_closed_loop(
        sc,
        cfg,
        planner,
        record_trace=False,
        deadline_ms=180.0,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
    )

    final_belief = planner.belief()
    assert tuple(final_belief.t_grid_k) == B2A_NAT17_MID_T_GRID_K
    assert len(final_belief.q2_mean_w) == 17
    assert len(final_belief.q2_sd_w) == 17
    assert sum(1 for v in final_belief.visited_mask if v) == 17
    assert planner.estimator.posterior_cov.shape == (28, 28)
    assert outcome.extra["protocol_adherence"]["passed"] is True
    assert outcome.extra["protocol_adherence"]["settlement_verified"] is True
    assert len(outcome.extra["accuracy_by_temperature"]) == 17
    assert math.isfinite(outcome.rmse_q2_w)
    assert outcome.rmse_q2_w < 1.0
    assert outcome.max_sd_q2_w > 0.0 and math.isfinite(outcome.max_sd_q2_w)
    assert planner.settlement_witness is not None and planner.settlement_witness.settled is True

    # B3FrozenPlanner also runs cleanly in 28-D
    frozen = B3FrozenPlanner(
        planner_config=planner_cfg,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
        clock_fn=lambda: 0.0,
    )
    frozen.reset(cfg)
    assert tuple(frozen.belief().t_grid_k) == B2A_NAT17_MID_T_GRID_K
    assert frozen.estimator.posterior_cov.shape == (28, 28)


def test_e1b_17knot_trace_slice_certify_and_lean_fast_closed_loop() -> None:
    """Real 17-knot Oed2Planner trace slice passes certify_trace + Lean 4 FastClosedLoop (zero ClosedLoop edits)."""
    sc = _get_dev_scenario("dev_01_nominal", seed=1001)
    cfg = PlantConfig(t_init_k=140.0, dt_control_s=1.0, max_horizon_s=60.0)
    plant = CoupledCryoPlant(sc, cfg)
    state = plant.state()
    ledger = ObservationLedger()

    planner_cfg = PlannerConfig(
        decision_period_s=3.0,
        deadline_ms=2000.0,
        engage_drop_k=0.5,
        min_warm_dwell_s=0.0,
    )
    planner = Oed2Planner(
        planner_config=planner_cfg,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
        clock_fn=lambda: 0.0,
    )
    planner.reset(cfg)

    collector = TraceCertificateCollector(
        cfg,
        min_coverage=planner_cfg.target_coverage_frac,
        min_required_samples=10,
        gain_threshold=planner_cfg.min_gain_w_per_hr,
        allow_diminishing_stop=False,
        default_c_virt_j_per_k=max(planner_cfg.virtual_body_c_min_j_per_k, 18.0),
    )

    replan_pos_count = 0
    hold_pos_count = 0
    for tick in range(24):
        raw = plant.observe()
        accepted = ledger.ingest(raw, state.now_s)
        action = planner.step(state, accepted, ledger)
        belief = planner.belief()
        assert tuple(belief.t_grid_k) == B2A_NAT17_MID_T_GRID_K
        decision_record = planner.last_decision_record

        e_before = snapshot_plant_energy(plant)
        next_state = plant.advance(action.power_w, dt_s=cfg.dt_control_s)
        e_after = snapshot_plant_energy(plant)

        cert = collector.record_step(
            state_before=state,
            applied_state=next_state,
            decision_record=decision_record,
            action=action,
            belief=belief,
            accepted_events=accepted,
            dt_s=cfg.dt_control_s,
            energy_before=e_before,
            energy_after=e_after,
            c_virt_j_per_k=max(planner_cfg.virtual_body_c_min_j_per_k, 18.0),
            label=f"e1b_nat17_tick_{tick}_{decision_record['decision_kind']}",
        )
        if cert.power_w > 0:
            assert cert.power_a_w > cert.power_b_w > 0
            if cert.decision_kind == "REPLAN":
                replan_pos_count += 1
            elif cert.decision_kind == "HOLD":
                hold_pos_count += 1
        state = next_state
        if replan_pos_count >= 2 and hold_pos_count >= 2:
            break

    assert replan_pos_count >= 2
    assert hold_pos_count >= 2

    final_belief = planner.belief()
    base_pub = {
        "t_grid_k": list(final_belief.t_grid_k),
        "q2_mean_w": list(final_belief.q2_mean_w),
        "q2_sd_w": list(final_belief.q2_sd_w),
        "visited_mask": list(final_belief.visited_mask),
        "recovered_mask": list(final_belief.visited_mask),
    }
    sealed_certs, sealed_pub = seal_publication_bundle(list(collector.certificates), base_pub)
    assert len(sealed_pub["t_grid_k"]) == 17

    rep_py = audit_certificates(
        sealed_certs,
        publication=sealed_pub,
        require_terminal_release=False,
        run_lean=False,
    )
    assert rep_py.passed is True, f"Python certify_trace rejected 17-knot slice: {rep_py.chain_failures}"
    assert rep_py.experiment_execution_ok is True

    if not _has_lean_mathlib():
        pytest.skip("Lean 4 + Mathlib toolchain unavailable in Lean-less CI environment")

    # Verify via Lean 4 `FastClosedLoop` (`decide +kernel`) on both chain & chunked compositional bridge
    lean_chain = verify_trace_chain_in_lean(
        sealed_certs,
        require_fresh_start=True,
        expected=True,
        use_fast_equivalence=True,
    )
    assert lean_chain.exit_code == 0, f"Lean FastClosedLoop chain rejected:\n{lean_chain.stderr}"
    assert lean_chain.passed is True

    mid = max(1, len(sealed_certs) // 2)
    chunks = [sealed_certs[:mid], sealed_certs[mid:]]
    lean_chunked = verify_chunked_trace_in_lean(
        chunks,
        require_fresh_start=True,
        require_nominal_descent=False,
        require_settlement_evidence=False,
        workers=2,
    )
    assert lean_chunked.passed is True, f"Lean FastClosedLoop chunked bridge rejected:\n{lean_chunked.stderr}"


def test_e1b_800s_4000tick_replay_trace_file_roundtrip_and_tamper_fail_closed(
    tmp_path: Path,
) -> None:
    """Astra Phase 2 Defect #1: exact 800 s / 4,000-tick 17-knot replay_trace_file roundtrip & tamper rejection."""
    sc = _get_dev_scenario("dev_01_nominal", seed=1001)
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=800.0)
    planner = Oed2Planner(t_grid_k=B2A_NAT17_MID_T_GRID_K, clock_fn=lambda: 0.0)

    outcome, trace = run_closed_loop(
        sc,
        cfg,
        planner,
        record_trace=True,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
    )
    assert len(trace) == 4000
    assert outcome.extra["grid_match_vs_truth"] is True
    assert trace[0]["trace_metadata"]["t_grid_k"] == list(B2A_NAT17_MID_T_GRID_K)
    assert trace[0]["trace_metadata"]["basis_kind"] == DEFAULT_BASIS_KIND

    # 1. Save WITHOUT passing explicit t_grid_k -> preserves 17-knot metadata automatically from trace
    bundle_path = save_trace_bundle(
        tmp_path / "nat17_800s_auto.json",
        config=cfg,
        trace=trace,
        scenario_id=sc.scenario_id,
        controller_name=planner.name,
    )
    loaded = load_trace_bundle(bundle_path)
    assert loaded["t_grid_k"] == list(B2A_NAT17_MID_T_GRID_K)
    assert loaded["basis_kind"] == DEFAULT_BASIS_KIND
    assert loaded["noise_config"] is not None

    # Exact bit-for-bit replay across all 4,000 ticks.
    rep_file = replay_trace_file(bundle_path)
    assert rep_file.passed is True, f"replay_trace_file diverged: {rep_file.mismatches[:3]}"
    assert rep_file.total_ticks == 4000
    assert rep_file.mismatches == ()
    assert rep_file.unique_conversions == outcome.unique_conversions

    # Explicit matching t_grid_k also passes identically
    rep_explicit = replay_trace_file(bundle_path, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    assert rep_explicit.passed is True
    assert rep_explicit.mismatches == ()

    # 2. Fail-closed on conflicting explicit t_grid_k vs saved 17-knot bundle
    with pytest.raises(ValueError, match="conflicting_t_grid_k"):
        replay_trace_file(bundle_path, t_grid_k=DEFAULT_T_GRID_K)

    # 3. Fail-closed on tampered top-level t_grid_k or basis_kind in file
    raw_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    for bad_name, bad_patch in (
        ("forged_knot_140", {"t_grid_k": [140.0 if t == 137.0 else t for t in B2A_NAT17_MID_T_GRID_K]}),
        ("swapped_13knot", {"t_grid_k": list(DEFAULT_T_GRID_K)}),
        ("null_grid", {"t_grid_k": None}),
        ("non_monotonic", {"t_grid_k": [10.0, 5.0, 20.0]}),
        ("bad_basis", {"basis_kind": "piecewise_linear_forged"}),
    ):
        tampered = dict(raw_bundle)
        tampered.update(bad_patch)
        p_bad = tmp_path / f"tampered_{bad_name}.json"
        p_bad.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError):
            replay_trace_file(p_bad)

    # 4. If attacker strips trace_metadata AND rewrites top-level t_grid_k to 13 knots:
    #    (a) with prior_digest intact, prior_digest binding rejects immediately (fail-closed)
    stripped_13_pd = json.loads(bundle_path.read_text(encoding="utf-8"))
    stripped_13_pd["t_grid_k"] = list(DEFAULT_T_GRID_K)
    stripped_13_pd["ticks"][0].pop("trace_metadata", None)
    p_strip13_pd = tmp_path / "stripped_forced_13knot_pd.json"
    p_strip13_pd.write_text(json.dumps(stripped_13_pd), encoding="utf-8")
    with pytest.raises(ValueError, match="prior_digest_mismatch"):
        replay_trace_file(p_strip13_pd)

    #    (b) with prior_digest/uses_default_prior stripped, decision replay still
    #        detects the wrong grid via a different measurement window duration.
    stripped_13 = json.loads(bundle_path.read_text(encoding="utf-8"))
    stripped_13["t_grid_k"] = list(DEFAULT_T_GRID_K)
    stripped_13.pop("prior_digest", None)
    stripped_13.pop("uses_default_prior", None)
    stripped_13["ticks"][0].pop("trace_metadata", None)
    p_strip13 = tmp_path / "stripped_forced_13knot.json"
    p_strip13.write_text(json.dumps(stripped_13), encoding="utf-8")
    rep_wrong = replay_trace_file(p_strip13)
    assert rep_wrong.passed is False
    assert rep_wrong.mismatches
    first_mismatch = rep_wrong.mismatches[0]
    duration = first_mismatch["diffs"]["window_duration_s"]
    assert duration["recorded"] == trace[first_mismatch["tick_index"]]["action"]["window_duration_s"]
    assert duration["recorded"] != duration["replayed"]

    # 5. Backward compatibility: legacy 13-knot bundle without t_grid_k/basis_kind/trace_metadata passes
    cfg_short = PlantConfig(dt_control_s=0.2, max_horizon_s=20.0)
    p13 = Oed2Planner(clock_fn=lambda: 0.0)
    _, trace13 = run_closed_loop(sc, cfg_short, p13, record_trace=True)
    legacy_ticks = [dict(row) for row in trace13]
    legacy_ticks[0].pop("trace_metadata", None)
    legacy_bundle = {
        "schema_version": "oed2_trace_v1",
        "scenario_id": sc.scenario_id,
        "controller_name": p13.name,
        "config": json.loads(bundle_path.read_text(encoding="utf-8"))["config"],
        "planner_config": None,
        "ticks": legacy_ticks,
    }
    legacy_bundle["config"]["max_horizon_s"] = 20.0
    p_legacy = tmp_path / "legacy_13knot.json"
    p_legacy.write_text(json.dumps(legacy_bundle), encoding="utf-8")
    rep_legacy = replay_trace_file(p_legacy)
    assert rep_legacy.passed is True
    assert rep_legacy.total_ticks == len(legacy_ticks)


def test_e1b_certified_scoring_rejects_mismatched_grids_both_directions() -> None:
    """Astra Phase 2 Defect #2: certified scoring fails closed on 13->17, 17->13, and mutated-knot mismatches."""
    data = _collect_17knot_cooldown(n_ticks=260, t_init_k=75.0, stop_below_k=None)
    sc = data["scenario"]
    cfg: PlantConfig = data["config"]
    nm: NoiseModelConfig = data["noise"]
    ledger: ObservationLedger = data["ledger"]
    applied_powers = data["applied_powers"]
    truth_17 = data["truth_17"]
    truth_13 = data["truth_13"]

    est13 = SequentialBayesianEstimator(cfg, t_grid_k=DEFAULT_T_GRID_K, noise=nm)
    est17 = SequentialBayesianEstimator(cfg, t_grid_k=B2A_NAT17_MID_T_GRID_K, noise=nm)
    ld13 = ObservationLedger()
    ld17 = ObservationLedger()
    for st, evs in data["steps"]:
        est13.update(st, ld13.ingest(evs, st.now_s), ld13)
        est17.update(st, ld17.ingest(evs, st.now_s), ld17)
    snap13 = est13.snapshot()
    snap17 = est17.snapshot()

    # 1. Direct certified evaluation: 13-knot belief vs 17-knot truth (13 -> 17) MUST fail closed
    out_13_to_17 = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="mismatch_13_to_17",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=data["t_final_s"],
        belief=snap13,
        truth=truth_17,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_13_to_17.succeeded is False
    assert out_13_to_17.extra["external_certified"] is False
    assert out_13_to_17.extra["grid_match_vs_truth"] is False
    assert "t_grid_k_mismatch_vs_truth" in out_13_to_17.extra["certification_failures"]
    assert math.isnan(out_13_to_17.rmse_q2_w)
    assert math.isnan(out_13_to_17.max_sd_q2_w)

    # 2. Direct certified evaluation: 17-knot belief vs 13-knot truth (17 -> 13) MUST fail closed
    out_17_to_13 = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="mismatch_17_to_13",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=data["t_final_s"],
        belief=snap17,
        truth=truth_13,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_17_to_13.succeeded is False
    assert out_17_to_13.extra["external_certified"] is False
    assert out_17_to_13.extra["grid_match_vs_truth"] is False
    assert "t_grid_k_mismatch_vs_truth" in out_17_to_13.extra["certification_failures"]
    assert math.isnan(out_17_to_13.rmse_q2_w)
    assert math.isnan(out_17_to_13.max_sd_q2_w)

    # 3. Single-knot mutation (137 -> 140 K) vs 17-knot truth MUST fail closed
    mutated_grid = tuple(140.0 if t == 137.0 else t for t in B2A_NAT17_MID_T_GRID_K)
    mutated_snap17 = replace(snap17, t_grid_k=mutated_grid)
    out_mut = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="mismatch_mutated_knot",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=data["t_final_s"],
        belief=mutated_snap17,
        truth=truth_17,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_mut.succeeded is False
    assert out_mut.extra["grid_match_vs_truth"] is False
    assert "t_grid_k_mismatch_vs_truth" in out_mut.extra["certification_failures"]
    assert math.isnan(out_mut.rmse_q2_w)

    # 4. Release evaluation with mismatched truth grid (17-knot belief/replay vs 13-knot truth)
    #    MUST NOT certify and MUST mark t_grid_k_mismatch_vs_truth with NaN certified score
    out_rel_mismatch = evaluate_release_against_truth(
        scenario=sc,
        config=cfg,
        method="release_grid_mismatch",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=data["t_final_s"],
        belief=snap17,
        truth=truth_13,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=applied_powers,
        expected_t_grid_k=B2A_NAT17_MID_T_GRID_K,
        noise_config=nm,
    )
    assert out_rel_mismatch.succeeded is False
    assert out_rel_mismatch.extra["external_certified"] is False
    assert "t_grid_k_mismatch_vs_truth" in out_rel_mismatch.extra["certification_failures"]
    assert math.isnan(out_rel_mismatch.rmse_q2_w)

    # 5. Closed-loop run_closed_loop with mismatched controller vs evaluation grid fails closed (both directions)
    cfg_short = PlantConfig(dt_control_s=0.2, max_horizon_s=20.0)
    cl_13_to_17, _ = run_closed_loop(
        sc,
        cfg_short,
        Oed2Planner(clock_fn=lambda: 0.0),
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
    )
    assert cl_13_to_17.succeeded is False
    assert cl_13_to_17.extra["grid_match_vs_truth"] is False
    assert "t_grid_k_mismatch_vs_truth" in cl_13_to_17.extra["certification_failures"]
    assert math.isnan(cl_13_to_17.rmse_q2_w)

    cl_17_to_13, _ = run_closed_loop(
        sc,
        cfg_short,
        Oed2Planner(t_grid_k=B2A_NAT17_MID_T_GRID_K, clock_fn=lambda: 0.0),
    )
    assert cl_17_to_13.succeeded is False
    assert cl_17_to_13.extra["grid_match_vs_truth"] is False
    assert "t_grid_k_mismatch_vs_truth" in cl_17_to_13.extra["certification_failures"]
    assert math.isnan(cl_17_to_13.rmse_q2_w)

    # 6. Certified _align_belief_to_grid stays fail-closed NaN on mismatch, while explicit opt-in
    #    diagnostic projection `project_belief_to_diagnostic_grid` remains available separately
    m_cert, sd_cert, vis_cert = _align_belief_to_grid(snap17, DEFAULT_T_GRID_K)
    assert np.all(np.isnan(m_cert))
    assert np.all(np.isnan(sd_cert))
    assert vis_cert == (False,) * len(DEFAULT_T_GRID_K)

    m_diag, sd_diag, vis_diag = project_belief_to_diagnostic_grid(snap17, DEFAULT_T_GRID_K)
    assert m_diag.shape == (13,) and np.all(np.isfinite(m_diag))
    assert sd_diag.shape == (13,) and np.all(np.isfinite(sd_diag)) and np.all(sd_diag > 0.0)
    assert len(vis_diag) == 13


def test_e1b_shadow_replay_objects_accepts_17knot_grid_and_rejects_invalid_grid(
    tmp_path: Path,
) -> None:
    """P2-2: `run_journal_shadow_replay_objects` runs natively on 17 knots and fails closed on invalid grids."""
    t_dense = [float(x) for x in np.linspace(3.0, 315.0, 625)]
    cu_cp = [float(specific_heat_j_kg_k("copper_ofhc", t)) for t in t_dense]
    ss_cp = [float(specific_heat_j_kg_k("ss304", t)) for t in t_dense]
    ch_meta: dict[str, Any] = {
        ch: {
            "unit": "K",
            "location": ch,
            "reconstruction": "linear",
            "max_gap_s": 5.0,
            "aperture_model": "point",
        }
        for ch in ("T2", "T1", "Tf_hot", "Tf_mid", "Tf_tail", "T_screen", "T_heater")
    }
    ch_meta["U_A"] = {
        "unit": "V",
        "location": "A",
        "reconstruction": "previous",
        "max_gap_s": 5.0,
        "aperture_model": "point",
    }
    ch_meta["I_A"] = {
        "unit": "A",
        "location": "A",
        "reconstruction": "previous",
        "max_gap_s": 5.0,
        "aperture_model": "point",
    }
    i_a = math.sqrt(4.0 / 50.0)
    u_a = 50.0 * i_a
    duration_s = 36.0
    records: list[dict[str, Any]] = []
    for k in range(int(duration_s) + 1):
        tk = float(k)
        vals = {
            "T_heater": 45.0 - 0.8 * tk,
            "Tf_hot": 34.0 - 0.20 * tk,
            "Tf_mid": 30.0 - 0.10 * tk,
            "Tf_tail": 27.0 - 0.06 * tk,
            "T2": 22.0 - 0.06 * tk,
            "T1": 75.0 - 0.05 * tk,
            "T_screen": 85.0,
            "U_A": u_a,
            "I_A": i_a,
        }
        for ch, val in vals.items():
            records.append(
                {
                    "channel": ch,
                    "t_s": tk,
                    "aperture_start_s": tk,
                    "aperture_end_s": tk,
                    "available_at_s": tk,
                    "value": float(val),
                    "quality": "good",
                }
            )
    journal = {
        "schema_version": 1,
        "run_id": "e1b_nat17_shadow_test",
        "assembly_id": "e1b_nat17_shadow_test",
        "origin": {"kind": "test_only", "description": "E1b 17-knot shadow replay test"},
        "snapshot": {
            "assembly": "e1b_nat17_shadow_test",
            "scheme": "synthetic",
            "calibration": {"aperture": "point"},
            "software": "pytest",
            "clock": {"epoch": "0", "unit": "s", "monotonic": True},
        },
        "channels": ch_meta,
        "records": records,
        "commands": [],
    }
    passport = {
        "schema_version": 1,
        "assembly_id": "e1b_nat17_shadow_test",
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": [
            {
                "id": "htr_cu",
                "mass_kg": 0.052,
                "temperature_channel": "T_heater",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
                "source": "pytest",
            },
            {
                "id": "cu_mid_zone",
                "mass_kg": 0.920,
                "temperature_channel": "Tf_mid",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
                "source": "pytest",
            },
            {
                "id": "htr_ss",
                "mass_kg": 0.020,
                "temperature_channel": "T_heater",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
                "source": "pytest",
            },
        ],
        "branches": [
            {
                "id": "A",
                "voltage_channel": "U_A",
                "current_channel": "I_A",
                "current_sign": 1,
                "physical_boundary": "heater_sense",
            }
        ],
        "temperatures": {"Tf": "Tf_mid", "T2": "T2", "T1": "T1", "screens": ["T_screen"]},
        "background": {"status": "unknown", "constant_W": None, "source": "pytest"},
        "field_correction": {"status": "test_only", "constant_W": 0.0, "source": "pytest"},
        "uncertainty": {"kind": "unknown", "parameters": []},
        "window_lengths_s": [10],
        "step_s": 10,
        "start_s": 0,
        "end_s": duration_s,
    }

    # 1. Valid 17-knot shadow replay succeeds and exports 17-knot online & retrospective curves
    out_ok = tmp_path / "shadow_nat17"
    summary = run_journal_shadow_replay_objects(
        journal,
        passport,
        out_ok,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
    )
    assert summary["windows_sealed"] >= 2
    assert summary["online"]["t_grid_k"] == list(B2A_NAT17_MID_T_GRID_K)
    assert summary["retrospective"]["t_grid_k"] == list(B2A_NAT17_MID_T_GRID_K)
    assert len(summary["online"]["q2_mean_w"]) == 17
    assert len(summary["retrospective"]["q2_mean_w"]) == 17
    assert all(math.isfinite(x) for x in summary["retrospective"]["q2_mean_w"])
    assert all(math.isfinite(x) and x > 0.0 for x in summary["retrospective"]["q2_sd_w"])

    # 2. Invalid t_grid_k fails closed BEFORE creating any output artifacts
    for bad_idx, bad_grid in enumerate(
        (
            (10.0, 5.0),
            (4.5, np.complex128(6.0 + 1.0j), 20.0),
        )
    ):
        out_bad = tmp_path / f"shadow_bad_{bad_idx}"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="invalid_t_grid_k"):
                run_journal_shadow_replay_objects(
                    journal,
                    passport,
                    out_bad,
                    t_grid_k=bad_grid,  # type: ignore[arg-type]
                )
        assert not out_bad.exists()


def test_e1b_trace_bundle_strict_config_validation_and_custom_prior_digest(
    tmp_path: Path,
) -> None:
    """Cross-audit P1 + P2: strict planner/noise config validation, cross-checks, and custom PriorSpec binding."""
    sc = _get_dev_scenario("dev_01_nominal", seed=1001)
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=10.0)
    planner = Oed2Planner(t_grid_k=B2A_NAT17_MID_T_GRID_K, clock_fn=lambda: 0.0)
    _, trace = run_closed_loop(
        sc,
        cfg,
        planner,
        record_trace=True,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
    )
    bundle_path = save_trace_bundle(
        tmp_path / "base_17.json",
        config=cfg,
        trace=trace,
        scenario_id=sc.scenario_id,
        controller_name=planner.name,
    )
    base_raw = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert base_raw["uses_default_prior"] is True
    assert isinstance(base_raw["prior_digest"], str) and len(base_raw["prior_digest"]) == 64

    # 1. save_trace_bundle rejects conflicting explicit planner_config or noise_config vs trace_metadata
    with pytest.raises(ValueError, match="conflicting_planner_config"):
        save_trace_bundle(
            tmp_path / "conflict_pcfg.json",
            config=cfg,
            trace=trace,
            planner_config=PlannerConfig(deadline_ms=999.0),
        )
    with pytest.raises(ValueError, match="conflicting_noise_config"):
        save_trace_bundle(
            tmp_path / "conflict_ncfg.json",
            config=cfg,
            trace=trace,
            noise_config=NoiseModelConfig(white_k=0.123),
        )

    # 2. load_trace_bundle rejects top-level vs trace_metadata conflicts for noise_config,
    #    planner_config, prior_digest, and uses_default_prior
    conflict_cases: list[tuple[str, dict[str, Any], str]] = [
        (
            "noise_conflict",
            {"noise_config": {**base_raw["noise_config"], "white_k": 0.099}},
            "conflicting_noise_config",
        ),
        (
            "planner_conflict",
            {"planner_config": {**base_raw["planner_config"], "deadline_ms": 999.0}},
            "conflicting_planner_config",
        ),
        (
            "prior_digest_conflict",
            {"prior_digest": "0" * 64},
            "conflicting_prior_digest",
        ),
        (
            "uses_default_prior_conflict",
            {"uses_default_prior": False},
            "conflicting_uses_default_prior",
        ),
    ]
    for name, patch, match_re in conflict_cases:
        tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
        tampered.update(patch)
        p_bad = tmp_path / f"{name}.json"
        p_bad.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match=match_re):
            load_trace_bundle(p_bad)

    # 3. load_trace_bundle immediately rejects unknown keys, bool-in-float/tuple, and garbage types
    malformed_cases: list[tuple[str, dict[str, Any]]] = [
        ("planner_unknown_key", {"planner_config": {**base_raw["planner_config"], "unknown_key": 1}}),
        ("noise_unknown_key", {"noise_config": {**base_raw["noise_config"], "unknown_key": 1}}),
        (
            "planner_alpha_bools",
            {"planner_config": {**base_raw["planner_config"], "continuous_alpha_grid": [True, False]}},
        ),
        (
            "planner_ramp_bools",
            {"planner_config": {**base_raw["planner_config"], "terminal_ramp_durations_s": [True]}},
        ),
        ("planner_garbage_str", {"planner_config": "garbage"}),
        ("planner_garbage_int", {"planner_config": 123}),
        (
            "planner_not_a_float",
            {"planner_config": {**base_raw["planner_config"], "deadline_ms": "not_a_float"}},
        ),
        (
            "planner_bool_for_float",
            {"planner_config": {**base_raw["planner_config"], "deadline_ms": True}},
        ),
        (
            "planner_int_for_bool",
            {"planner_config": {**base_raw["planner_config"], "require_cold_end": 1}},
        ),
        (
            "planner_bad_literal",
            {"planner_config": {**base_raw["planner_config"], "engagement_mode": "bogus"}},
        ),
        ("noise_garbage_str", {"noise_config": "garbage"}),
        ("noise_garbage_int", {"noise_config": 123}),
        (
            "noise_not_a_float",
            {"noise_config": {**base_raw["noise_config"], "white_k": "not_a_float"}},
        ),
        (
            "noise_bool_for_float",
            {"noise_config": {**base_raw["noise_config"], "white_k": True}},
        ),
        (
            "noise_float_for_int",
            {"noise_config": {**base_raw["noise_config"], "min_window_samples": 3.5}},
        ),
        (
            "noise_bad_literal",
            {"noise_config": {**base_raw["noise_config"], "power_reconstruction": "bogus"}},
        ),
        ("bad_prior_digest", {"prior_digest": "not_a_sha256"}),
        ("bad_uses_default_prior", {"uses_default_prior": "yes"}),
    ]
    for name, patch in malformed_cases:
        tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
        tampered.update(patch)
        p_bad = tmp_path / f"malformed_{name}.json"
        p_bad.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError):
            load_trace_bundle(p_bad)

    # 4. P2: Custom PriorSpec trace fails closed in replay_trace_file without explicit controller=,
    #    fails closed with wrong controller prior, and passes bit-for-bit with matching controller=
    default_prior17 = build_prior_from_assembly(cfg.assembly_prior, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    custom_mean = default_prior17.mean.copy()
    custom_mean[:17] *= 1.07
    custom_prior17 = replace(default_prior17, mean=custom_mean)
    custom_digest = compute_prior_spec_digest(custom_prior17)
    assert custom_digest != compute_prior_spec_digest(default_prior17)

    p_custom = Oed2Planner(prior=custom_prior17, clock_fn=lambda: 0.0)
    _, trace_custom = run_closed_loop(
        sc,
        cfg,
        p_custom,
        record_trace=True,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
    )
    custom_path = save_trace_bundle(
        tmp_path / "custom_prior_17.json",
        config=cfg,
        trace=trace_custom,
        scenario_id=sc.scenario_id,
        controller_name=p_custom.name,
    )
    loaded_custom = load_trace_bundle(custom_path)
    assert loaded_custom["uses_default_prior"] is False
    assert loaded_custom["prior_digest"] == custom_digest

    # Replaying custom-prior trace without explicit controller MUST fail closed
    with pytest.raises(ValueError, match="custom_prior_requires_explicit_controller"):
        replay_trace_file(custom_path)

    # Replaying with mismatched default controller MUST fail closed on prior_digest
    with pytest.raises(ValueError, match="prior_digest_mismatch"):
        replay_trace_file(
            custom_path,
            controller=Oed2Planner(t_grid_k=B2A_NAT17_MID_T_GRID_K, clock_fn=lambda: 0.0),
        )

    # Replaying with the matching custom-prior controller PASSES bit-for-bit
    rep_custom = replay_trace_file(
        custom_path,
        controller=Oed2Planner(prior=custom_prior17, clock_fn=lambda: 0.0),
    )
    assert rep_custom.passed is True
    assert rep_custom.mismatches == ()
    assert rep_custom.total_ticks == len(trace_custom)

    # 5. Codex P2-1: PriorSpec differing ONLY in assembly_prior fields that do not alter
    #    (mean, cov) — e.g. initial_heater_temp_sd_k & fixture_mass_cu_kg_mean — MUST yield
    #    a distinct prior_digest, uses_default_prior=False, and fail closed without matching controller!
    alt_ap = replace(
        cfg.assembly_prior,
        initial_heater_temp_sd_k=float(cfg.assembly_prior.initial_heater_temp_sd_k) + 12.0,
        fixture_mass_cu_kg_mean=float(cfg.assembly_prior.fixture_mass_cu_kg_mean) + 0.15,
    )
    prior_alt_ap = build_prior_from_assembly(alt_ap, t_grid_k=B2A_NAT17_MID_T_GRID_K)
    assert np.array_equal(prior_alt_ap.mean, default_prior17.mean)
    assert np.array_equal(prior_alt_ap.cov, default_prior17.cov)
    alt_ap_digest = compute_prior_spec_digest(prior_alt_ap)
    assert alt_ap_digest != compute_prior_spec_digest(default_prior17)
    # Also verify assembly_prior=None hashes canonically and distinctly
    prior_none_ap = replace(default_prior17, assembly_prior=None)  # type: ignore[arg-type]
    assert compute_prior_spec_digest(prior_none_ap) != compute_prior_spec_digest(default_prior17)

    p_alt_ap = Oed2Planner(prior=prior_alt_ap, clock_fn=lambda: 0.0)
    _, trace_alt_ap = run_closed_loop(
        sc,
        cfg,
        p_alt_ap,
        record_trace=True,
        t_grid_k=B2A_NAT17_MID_T_GRID_K,
    )
    alt_ap_path = save_trace_bundle(
        tmp_path / "alt_assembly_prior_17.json",
        config=cfg,
        trace=trace_alt_ap,
        scenario_id=sc.scenario_id,
        controller_name=p_alt_ap.name,
    )
    loaded_alt_ap = load_trace_bundle(alt_ap_path)
    assert loaded_alt_ap["uses_default_prior"] is False
    assert loaded_alt_ap["prior_digest"] == alt_ap_digest

    with pytest.raises(ValueError, match="custom_prior_requires_explicit_controller"):
        replay_trace_file(alt_ap_path)
    with pytest.raises(ValueError, match="prior_digest_mismatch"):
        replay_trace_file(
            alt_ap_path,
            controller=Oed2Planner(t_grid_k=B2A_NAT17_MID_T_GRID_K, clock_fn=lambda: 0.0),
        )
    rep_alt_ap = replay_trace_file(
        alt_ap_path,
        controller=Oed2Planner(prior=prior_alt_ap, clock_fn=lambda: 0.0),
    )
    assert rep_alt_ap.passed is True
    assert rep_alt_ap.mismatches == ()

    # 6. Codex P2-2: Explicit controller with matching PriorSpec and t_grid_k, but mismatched
    #    noise_config OR planner_config (e.g. terminal_ramp_durations_s), MUST fail closed even on a short prefix!
    with pytest.raises(ValueError, match="conflicting_noise_config"):
        replay_trace_file(
            bundle_path,
            controller=Oed2Planner(
                t_grid_k=B2A_NAT17_MID_T_GRID_K,
                noise_config=NoiseModelConfig(
                    target_window_span_k=cfg.target_resolution_k,
                    white_k=0.075,
                ),
                clock_fn=lambda: 0.0,
            ),
        )
    with pytest.raises(ValueError, match="conflicting_planner_config"):
        replay_trace_file(
            bundle_path,
            controller=Oed2Planner(
                t_grid_k=B2A_NAT17_MID_T_GRID_K,
                planner_config=PlannerConfig(terminal_ramp_durations_s=(180.0, 240.0, 300.0)),
                clock_fn=lambda: 0.0,
            ),
        )
    # Matching explicit controller passes cleanly
    rep_match_explicit = replay_trace_file(
        bundle_path,
        controller=Oed2Planner(t_grid_k=B2A_NAT17_MID_T_GRID_K, clock_fn=lambda: 0.0),
    )
    assert rep_match_explicit.passed is True
    assert rep_match_explicit.mismatches == ()
