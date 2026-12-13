"""Regression tests for Mini-PR #44A: bit-exact hot-path perf, B3FrozenPlanner guard isolation,
and decoupling `planning_settle_reserve_s` from `max_settle_s`."""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from formal.adaptive_oed import inference as inf
from formal.adaptive_oed.contracts import ObservationLedger, PlantConfig
from formal.adaptive_oed.evaluator import run_closed_loop
from formal.adaptive_oed.inference import (
    DEFAULT_T_GRID_K,
    NoiseModelConfig,
    _build_exact_window_noise_aux,
    _IncrementalWindowNoiseAuxCache,
    build_default_prior,
    q2_basis_weights,
    window_mean_q2_slope,
)
from formal.adaptive_oed.physics import B2A_NAT17_MID_T_GRID_K
from formal.adaptive_oed.planner import B3FrozenPlanner, Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import (
    load_trace_bundle,
    replay_trace_file,
    save_trace_bundle,
)


def _run_short_nominal(n_ticks: int = 320, *, dt_s: float = 1.0) -> tuple[Oed2Planner, CoupledCryoPlant, ObservationLedger]:
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    sc = scenarios["dev_01_nominal"]
    cfg = PlantConfig(dt_control_s=dt_s)
    plant = CoupledCryoPlant(sc, cfg)
    st = plant.state()
    ledger = ObservationLedger()
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)
    for _ in range(n_ticks):
        raw = plant.observe()
        new_evs = ledger.ingest(raw, st.now_s)
        act = planner.step(st, new_evs, ledger)
        if act.mode == "stop":
            break
        st = plant.advance(act.power_w, dt_s=dt_s, actuator_mode=act.actuator_mode)
    return planner, plant, ledger


# ---------------------------------------------------------------------------
# 1. Bit-exact inference hot-path optimizations
# ---------------------------------------------------------------------------


def test_q2_basis_weights_direct_eval_matches_cubic_spline_bit_exact() -> None:
    """Direct polynomial evaluation in `q2_basis_weights` matches `CubicSpline` to 0.0 ULP."""
    custom_grid = (4.5, 8.0, 15.0, 35.0, 80.0, 160.0, 280.0)
    for grid in (DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K, custom_grid):
        g_arr, log_grid, cs = inf._cached_log_grid(grid)
        span = max(float(log_grid[-1] - log_grid[-2]), 1e-9)
        test_temps = list(np.geomspace(2.5, 330.0, 300)) + list(grid)
        for t in test_temps:
            t_f = float(t)
            w_fast = q2_basis_weights(t_f, grid)
            w_list = q2_basis_weights(t_f, list(grid))
            np.testing.assert_array_equal(w_fast, w_list)
            if t_f <= g_arr[0]:
                w_ref = np.zeros(g_arr.size, dtype=np.float64)
                w_ref[0] = 1.0
            elif t_f >= g_arr[-1]:
                lt = math.log(min(t_f, 320.0))
                frac = min((lt - float(log_grid[-1])) / span, 0.5)
                w_ref = np.zeros(g_arr.size, dtype=np.float64)
                w_ref[-1] = 1.0 + frac
                w_ref[-2] = -frac
            else:
                w_ref = np.asarray(cs(math.log(t_f)), dtype=np.float64)
            np.testing.assert_array_equal(w_fast, w_ref)


def test_window_mean_q2_slope_cache_hit_invalidation_and_gc() -> None:
    """`window_mean_q2_slope` cache matches uncached math, invalidates on mutation, and evicts on GC."""
    planner, _, _ = _run_short_nominal(n_ticks=260)
    wins = planner._estimator.windows
    assert len(wins) >= 2
    w_copy = copy.deepcopy(wins[-1])
    q2_knots = np.asarray(planner._estimator.posterior_mean[: len(DEFAULT_T_GRID_K)], dtype=np.float64)

    wid = id(w_copy)
    val1 = window_mean_q2_slope(w_copy, q2_knots, DEFAULT_T_GRID_K)
    assert wid in inf._WINDOW_DPHI_BAR_CACHE
    val2 = window_mean_q2_slope(w_copy, q2_knots, DEFAULT_T_GRID_K)
    assert val1 == val2

    # Content-verified invalidation if underlying contact_t2_temps is mutated in place
    assert w_copy.contact_t2_temps is not None
    w_copy.contact_t2_temps[0] = max(5.0, float(w_copy.contact_t2_temps[0]) - 25.0)
    val_mut = window_mean_q2_slope(w_copy, q2_knots, DEFAULT_T_GRID_K)
    # Recompute fresh on a detached clone without touching cache
    w_fresh = copy.deepcopy(w_copy)
    val_fresh = window_mean_q2_slope(w_fresh, q2_knots, DEFAULT_T_GRID_K)
    assert val_mut == val_fresh

    # Weakref finalizer evicts entry when window object is garbage-collected
    del w_copy, w_fresh
    gc.collect()
    assert wid not in inf._WINDOW_DPHI_BAR_CACHE


def test_incremental_window_noise_aux_cache_append_and_fail_closed() -> None:
    """`_IncrementalWindowNoiseAuxCache` matches fresh `_build_exact_window_noise_aux` bit-for-bit."""
    planner, _, _ = _run_short_nominal(n_ticks=360)
    est = planner._estimator
    wins = list(est.windows)
    assert len(wins) >= 6
    prior = est.prior
    noise = est.noise
    cache = _IncrementalWindowNoiseAuxCache()

    aux_fields = (
        "var_contact_ind_k2",
        "var_contact_ou_k2",
        "cov_contact_ou_k2",
        "var_t2_ind_k2",
        "var_tfb_ind_k2",
        "var_t2_ou_k2",
        "var_tfb_ou_k2",
        "cov_t2_ou_k2",
        "cov_tfb_ou_k2",
        "var_fix_base_w2",
        "var_s2_base_w2",
        "var_qc_quad_unit_k2",
    )

    def _assert_aux_equal(a: Any, b: Any) -> None:
        for fname in aux_fields:
            np.testing.assert_array_equal(getattr(a, fname), getattr(b, fname))

    # Append-only growth
    for k in range(1, len(wins) + 1):
        sub = wins[:k]
        seg = np.array([int(w.segment_id) for w in sub], dtype=np.int64)
        got = cache.get_or_update(sub, prior, noise, seg)
        ref = _build_exact_window_noise_aux(sub, prior, noise, seg)
        _assert_aux_equal(got, ref)

    # Fail-closed rebuild on noise parameter change
    seg_all = np.array([int(w.segment_id) for w in wins], dtype=np.int64)
    noise_alt = replace(noise, ou_tau_s=noise.ou_tau_s * 1.5, ou_k=noise.ou_k * 1.2)
    _assert_aux_equal(
        cache.get_or_update(wins, prior, noise_alt, seg_all),
        _build_exact_window_noise_aux(wins, prior, noise_alt, seg_all),
    )

    # Fail-closed rebuild on prior change
    prior_alt = build_default_prior(t_grid_k=B2A_NAT17_MID_T_GRID_K)
    _assert_aux_equal(
        cache.get_or_update(wins, prior_alt, noise, seg_all),
        _build_exact_window_noise_aux(wins, prior_alt, noise, seg_all),
    )

    # Fail-closed rebuild on truncation
    sub_trunc = wins[:3]
    seg_trunc = seg_all[:3]
    _assert_aux_equal(
        cache.get_or_update(sub_trunc, prior, noise, seg_trunc),
        _build_exact_window_noise_aux(sub_trunc, prior, noise, seg_trunc),
    )

    # Fail-closed rebuild on segment boundary change & prefix replacement
    seg_split = seg_all.copy()
    seg_split[len(wins) // 2 :] = 1
    _assert_aux_equal(
        cache.get_or_update(wins, prior, noise, seg_split),
        _build_exact_window_noise_aux(wins, prior, noise, seg_split),
    )
    wins_rep = list(wins)
    wins_rep[0] = copy.deepcopy(wins[0])
    _assert_aux_equal(
        cache.get_or_update(wins_rep, prior, noise, seg_all),
        _build_exact_window_noise_aux(wins_rep, prior, noise, seg_all),
    )


def test_relinearize_sync_matches_fallback_bit_exact() -> None:
    """Unified `relinearize()` sync reusing `solve_map_laplace` cart/aux matches fallback to 0.0."""
    planner, _, _ = _run_short_nominal(n_ticks=400)
    est_a = copy.deepcopy(planner._estimator)
    est_b = copy.deepcopy(planner._estimator)

    orig_solve = inf.solve_map_laplace

    def _solve_no_sync(*args: Any, **kwargs: Any) -> Any:
        kwargs["_return_relin_sync"] = False
        return orig_solve(*args, **kwargs)

    snap_a = est_a.relinearize(now_s=est_a._now_s)
    inf.solve_map_laplace = _solve_no_sync  # type: ignore[assignment]
    try:
        snap_b = est_b.relinearize(now_s=est_b._now_s)
    finally:
        inf.solve_map_laplace = orig_solve  # type: ignore[assignment]

    np.testing.assert_array_equal(est_a._theta_mean, est_b._theta_mean)
    np.testing.assert_array_equal(est_a._R, est_b._R)
    assert snap_a.q2_mean_w == snap_b.q2_mean_w
    assert snap_a.q2_sd_w == snap_b.q2_sd_w
    assert list(est_a._postfit_nis_history) == list(est_b._postfit_nis_history)
    assert est_a._cart_state.t_h_k == est_b._cart_state.t_h_k
    assert est_a._latest_q01_bar_w == est_b._latest_q01_bar_w
    np.testing.assert_array_equal(est_a._joint_whitener.x_r, est_b._joint_whitener.x_r)
    np.testing.assert_array_equal(est_a._joint_whitener.x_J, est_b._joint_whitener.x_J)
    np.testing.assert_array_equal(est_a._joint_whitener.x_g, est_b._joint_whitener.x_g)
    np.testing.assert_array_equal(est_a._joint_whitener.P, est_b._joint_whitener.P)


def test_non_sealing_update_cached_snapshot_matches_full_build() -> None:
    """Non-sealing fresh ticks reuse `_cached_snapshot` via `replace(...)` identically to `_build_snapshot`."""
    planner, plant, ledger = _run_short_nominal(n_ticks=250)
    est = planner._estimator
    st = plant.state()
    prev_n_win = len(est.windows)
    found_non_sealing = False
    for _ in range(15):
        raw = plant.observe()
        new_evs = ledger.ingest(raw, st.now_s)
        snap = est.update(st, new_evs, ledger)
        if len(est.windows) == prev_n_win:
            fresh = est._build_snapshot()
            assert snap == fresh
            found_non_sealing = True
            break
        prev_n_win = len(est.windows)
        st = plant.advance(2.0, dt_s=1.0)
    assert found_non_sealing


# ---------------------------------------------------------------------------
# 2. B3FrozenPlanner zero live-posterior leakage in guards & deadline fallback
# ---------------------------------------------------------------------------


def test_b3_frozen_zero_live_posterior_leakage_in_guards_and_fallback() -> None:
    """Mutating live posterior in `B3FrozenPlanner` changes commanded power by exactly 0.0 W."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    sc = scenarios["dev_01_nominal"]
    cfg = PlantConfig(dt_control_s=1.0)
    plant = CoupledCryoPlant(sc, cfg)
    st = plant.state()
    ledger = ObservationLedger()
    frozen = B3FrozenPlanner(clock_fn=lambda: 0.0)
    frozen.reset(cfg)

    # Advance until ACTIVE_CONTINUOUS_HEATING is engaged with positive power
    for _ in range(120):
        raw = plant.observe()
        new_evs = ledger.ingest(raw, st.now_s)
        act = frozen.step(st, new_evs, ledger)
        st = plant.advance(act.power_w, dt_s=1.0, actuator_mode=act.actuator_mode)
        if frozen._lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING" and st.last_applied_power_w > 0.5:
            break
    assert frozen._lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING"

    # Clone frozen planner and severely corrupt live posterior & live belief (extreme low Q2, huge SD & bg)
    frozen_perturbed = copy.deepcopy(frozen)
    live_belief = frozen.belief()
    corrupted_belief = replace(
        live_belief,
        q2_mean_w=tuple(0.05 for _ in live_belief.q2_mean_w),
        q2_sd_w=tuple(5.0 for _ in live_belief.q2_sd_w),
        background_mean_w=10.0,
    )
    frozen_perturbed._estimator._theta_mean = frozen_perturbed._estimator._theta_mean.copy()
    frozen_perturbed._estimator._theta_mean[: len(DEFAULT_T_GRID_K)] = 0.05
    frozen_perturbed._estimator._cov_raw = np.eye(frozen_perturbed._estimator.prior.dim) * 25.0

    # (a) `_compute_smooth_command` (including aggressive high target hitting no-reversal cap)
    for target_w in (0.5, 5.0, 25.0, 38.0):
        g_clean = frozen._compute_smooth_command(
            target_power_w=target_w,
            state=st,
            live_belief=live_belief,
            mode="slow_brake",
            dt_s=1.0,
            obs_cool_rate=0.05,
            mutate=False,
        )
        g_pert = frozen_perturbed._compute_smooth_command(
            target_power_w=target_w,
            state=st,
            live_belief=corrupted_belief,
            mode="slow_brake",
            dt_s=1.0,
            obs_cool_rate=0.05,
            mutate=False,
        )
        assert abs(g_clean.power_w - g_pert.power_w) == 0.0
        assert g_clean == g_pert

    # (b) `_deadline_fallback`
    fb_a = copy.deepcopy(frozen)
    fb_b = copy.deepcopy(frozen_perturbed)
    act_fb_a = fb_a._deadline_fallback(
        st, live_belief, 1.0, 0.05, ledger, 0.0, (st.now_s - 1.0, st.now_s)
    )
    act_fb_b = fb_b._deadline_fallback(
        st, corrupted_belief, 1.0, 0.05, ledger, 0.0, (st.now_s - 1.0, st.now_s)
    )
    assert abs(act_fb_a.power_w - act_fb_b.power_w) == 0.0
    assert act_fb_a.actuator_mode == act_fb_b.actuator_mode
    assert act_fb_a.no_reversal_capped == act_fb_b.no_reversal_capped

    # (c) Post-stop guard path (`self._stopped = True`, positive last_applied_power_w)
    st_a = copy.deepcopy(frozen)
    st_b = copy.deepcopy(frozen_perturbed)
    st_a._stopped = True
    st_b._stopped = True
    raw_next = plant.observe()
    evs_next = ledger.ingest(raw_next, st.now_s)
    act_st_a = st_a.step(st, evs_next, ledger)
    act_st_b = st_b.step(st, evs_next, ledger)
    assert abs(act_st_a.power_w - act_st_b.power_w) == 0.0
    assert act_st_a.actuator_mode == act_st_b.actuator_mode

    # (d) Live multi-tick `step()` invariance under continuously mutated live posterior
    p1 = copy.deepcopy(frozen)
    p2 = copy.deepcopy(frozen)
    pl_cur = copy.deepcopy(plant)
    st_cur = pl_cur.state()
    led_cur = copy.deepcopy(ledger)
    max_dp = 0.0
    for _ in range(30):
        raw_k = pl_cur.observe()
        evs_k = led_cur.ingest(raw_k, st_cur.now_s)
        # Perturb p2's live posterior before every tick
        p2._estimator._theta_mean[: len(DEFAULT_T_GRID_K)] = 0.02
        p2._estimator._cov_raw = np.eye(p2._estimator.prior.dim) * 16.0
        a1 = p1.step(st_cur, evs_k, led_cur)
        a2 = p2.step(st_cur, evs_k, led_cur)
        max_dp = max(max_dp, abs(a1.power_w - a2.power_w))
        assert a1.actuator_mode == a2.actuator_mode
        assert a1.menu_id == a2.menu_id
        st_cur = pl_cur.advance(a1.power_w, dt_s=1.0, actuator_mode=a1.actuator_mode)
    assert max_dp == 0.0


# ---------------------------------------------------------------------------
# 3. Decoupling `planning_settle_reserve_s` from `max_settle_s` (Astra #42 §5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_val",
    [True, False, -0.01, -100.0, float("nan"), float("inf"), -float("inf"), "1200", None],
)
def test_planner_config_planning_settle_reserve_validation(bad_val: Any) -> None:
    """`PlannerConfig` strictly rejects non-finite, negative, bool, or non-numeric reserves."""
    with pytest.raises(ValueError, match="planning_settle_reserve_s"):
        PlannerConfig(planning_settle_reserve_s=bad_val)
    with pytest.raises(ValueError, match="max_settle_s"):
        PlannerConfig(max_settle_s=bad_val)

    ok_zero = PlannerConfig(planning_settle_reserve_s=0)
    assert ok_zero.planning_settle_reserve_s == 0.0
    assert type(ok_zero.planning_settle_reserve_s) is float


def test_planning_settle_reserve_decoupled_from_max_settle_s_dev02() -> None:
    """Astra #42 §5: changing `max_settle_s` (1200 -> 2400 s) with fixed `planning_settle_reserve_s=1200 s`
    leaves the entire command prefix before OFF, ramp start time, OFF time, and pre-OFF energy bit-identical."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    sc = scenarios["dev_02_strong_cooler"]
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=5400.0)

    def _run_to_off(max_settle_s: float) -> tuple[list[float], float, float, float]:
        plant = CoupledCryoPlant(sc, cfg)
        st = plant.state()
        ledger = ObservationLedger()
        pcfg = PlannerConfig(planning_settle_reserve_s=1200.0, max_settle_s=max_settle_s)
        planner = Oed2Planner(planner_config=pcfg, clock_fn=lambda: 0.0)
        planner.reset(cfg)
        cmds: list[float] = []
        ramp_start_s: float | None = None
        off_time_s: float | None = None
        energy_j = 0.0
        for _ in range(5500):
            raw = plant.observe()
            new_evs = ledger.ingest(raw, st.now_s)
            act = planner.step(st, new_evs, ledger)
            cmds.append(float(act.power_w))
            if ramp_start_s is None and act.lifecycle_phase == "TERMINAL_RAMP_DOWN":
                ramp_start_s = float(st.now_s)
            if act.lifecycle_phase == "ZERO_LOAD_COOLDOWN_SETTLE":
                off_time_s = float(st.now_s)
                break
            if act.mode == "stop":
                break
            energy_j += float(act.power_w) * 1.0
            st = plant.advance(act.power_w, dt_s=1.0, actuator_mode=act.actuator_mode)
        assert ramp_start_s is not None
        assert off_time_s is not None
        return cmds, ramp_start_s, off_time_s, energy_j

    cmds_1200, ramp_1200, off_1200, energy_1200 = _run_to_off(1200.0)
    cmds_2400, ramp_2400, off_2400, energy_2400 = _run_to_off(2400.0)

    assert len(cmds_1200) == len(cmds_2400)
    assert max(abs(a - b) for a, b in zip(cmds_1200, cmds_2400)) == 0.0
    assert ramp_1200 == ramp_2400
    assert off_1200 == off_2400
    assert energy_1200 == energy_2400


@pytest.mark.parametrize("recorded_reserve", [1200.0, 900.0])
def test_replay_trace_bundle_roundtrip_and_legacy_default_planning_settle_reserve(
    tmp_path: Path, recorded_reserve: float,
) -> None:
    """`save_trace_bundle` / `load_trace_bundle` / `replay_trace_file` preserve `planning_settle_reserve_s`,
    reject invalid JSON values, and default legacy bundles missing the key to `1200.0`."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    sc = scenarios["dev_01_nominal"]
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=40.0)
    pcfg = PlannerConfig(planning_settle_reserve_s=recorded_reserve, max_settle_s=2400.0)
    planner = Oed2Planner(planner_config=pcfg, clock_fn=lambda: 0.0)
    _, trace = run_closed_loop(sc, cfg, planner, record_trace=True)

    bundle_path = tmp_path / "trace_reserve.json"
    save_trace_bundle(
        bundle_path,
        config=cfg,
        trace=trace,
        scenario_id="dev_01_nominal",
        planner_config=pcfg,
        noise_config=NoiseModelConfig(),
    )
    loaded = load_trace_bundle(bundle_path)
    assert loaded["planner_config"]["planning_settle_reserve_s"] == recorded_reserve
    assert loaded["planner_config"]["max_settle_s"] == 2400.0

    rep = replay_trace_file(bundle_path)
    assert rep.passed is True

    # The legacy omission defaults to 1200 s, but leaves the recorded digest intact.
    raw_doc = json.loads(bundle_path.read_text(encoding="utf-8"))
    raw_doc["planner_config"].pop("planning_settle_reserve_s", None)
    if raw_doc.get("ticks") and "trace_metadata" in raw_doc["ticks"][0]:
        meta_pc = raw_doc["ticks"][0]["trace_metadata"].get("planner_config")
        if isinstance(meta_pc, dict):
            meta_pc.pop("planning_settle_reserve_s", None)
    legacy_path = tmp_path / "trace_legacy.json"
    legacy_path.write_text(json.dumps(raw_doc), encoding="utf-8")
    loaded_legacy = load_trace_bundle(legacy_path)
    assert loaded_legacy["planner_config"] is not None
    assert "planning_settle_reserve_s" not in loaded_legacy["planner_config"]
    from formal.adaptive_oed.replay import _deserialize_planner_config

    deser_legacy = _deserialize_planner_config(loaded_legacy["planner_config"])
    assert deser_legacy is not None
    assert deser_legacy.planning_settle_reserve_s == 1200.0
    assert deser_legacy.max_settle_s == 2400.0
    rep_legacy = replay_trace_file(legacy_path)
    assert rep_legacy.passed is (recorded_reserve == 1200.0)
    if recorded_reserve == 900.0:
        assert any(
            row["diffs"]["clock_witness"]["reason"] == "witness_config_digest_mismatch"
            for row in rep_legacy.mismatches
        ), rep_legacy.mismatches

    # Invalid `planning_settle_reserve_s` in JSON fails closed on load
    for bad in (-1.0, True, "bad"):
        bad_doc = copy.deepcopy(raw_doc)
        bad_doc["planner_config"]["planning_settle_reserve_s"] = bad
        bad_path = tmp_path / f"trace_bad_{type(bad).__name__}.json"
        bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(ValueError):
            load_trace_bundle(bad_path)
