"""Regression tests for the BASE_SETTLED -> RUN_COMPLETE settlement-belief seam (seed 41003).

Covers Astra Consultation #22 §2:
1. Positive control: `Oed2Planner.settlement_belief` (frozen at `BASE_SETTLED`, 55 windows)
   passed into `run_terminal_stationary_shelves_post_freeze(..., settlement_belief=ctrl.settlement_belief)`
   certifies initial settlement and runs A-B-A post-freeze shelves on `seed 41003` with a
   fixture-specific minimum engagement time, preserving `RUN_COMPLETE` one tick after `BASE_SETTLED`,
   strict `1e-9 / 1e-12` recomputation tolerances, and
   unmutated `frozen_descent`.
2. Negative control A: omitting `settlement_belief` (`settlement_belief=None`) on the `55 -> 56`
   seam fails closed with `witness_env_displacement_mismatch_recomputation` and executes `0` shelf
   commands (`0` `plant.advance` calls).
3. Negative control B: forged `settlement_belief` (`now_s=0.0`, future `now_s`, mismatched
   `t_grid_k`, future `unique_conversions`, non-`BeliefSnapshot`, and direct
   `validate_settlement_witness` off-seam `belief.now_s`) fails closed with
   `settlement_belief_clock_mismatch` and executes `0` shelf commands.
4. `B3FrozenPlanner` inherits the read-only `settlement_belief` property cleanly.
5. The original seed 41003 settings exercise the curvature-limited ramp join and confirmed OFF
   with no additional window between `BASE_SETTLED` and `RUN_COMPLETE`.
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "python" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.contracts import (
    DEFAULT_SIM_ZERO_POWER_TOL_W,
    BeliefSnapshot,
    BenchmarkScenario,
    ControlAction,
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
    verify_dual_branch_off,
)
from formal.adaptive_oed.evaluator import (
    _extract_causal_channel_samples,
    _recompute_env_displacement_upper_k,
    run_terminal_stationary_shelves_post_freeze,
    validate_settlement_witness,
)
from formal.adaptive_oed.inference import IDX_CP_SCALE, IDX_LN_RAD
from formal.adaptive_oed.physics import T_MAX_K, T_MIN_K
from formal.adaptive_oed.planner import B3FrozenPlanner, Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import (
    _SDIRK2_GAMMA,
    CoupledCryoPlant,
    _z_eq,
    make_benchmark_scenarios,
)


class _FixedScreenSeed41003Plant(CoupledCryoPlant):
    """Exact 5-node plant holding constant pre-cooled LN2 shield (`82 K`) and `T1(0)=48 K`."""

    def __init__(self, *, fixed_screen_k: float = 82.0, t1_init_k: float = 48.0) -> None:
        super().__init__()
        self._fixed_screen_k = float(fixed_screen_k)
        self._t1_init_override_k = float(t1_init_k)

    def reset(self, scenario: BenchmarkScenario, config: PlantConfig | None = None) -> PlantState:
        st = super().reset(scenario, config)
        t1_new = min(max(self._t1_init_override_k, T_MIN_K + 1.0), T_MAX_K - 1.0)
        self._t1_k = t1_new
        ev0 = self._latest_event["T1"]
        noise_off = ev0.value - st.t1_latest_k if st.t1_latest_k is not None else 0.0
        ev0_new = replace(ev0, value=t1_new + noise_off)
        self._latest_event["T1"] = ev0_new
        self._pending_events["T1"] = [ev0_new]
        self._latest_good_value["T1"] = ev0_new.value
        qc0, q2_0, bg0 = self._instantaneous_diagnostics(
            self._temps, self._t1_k, self._t_screen_k, self._z_mem
        )
        self._hist_qc_w = [qc0]
        self._hist_q2_w = [q2_0]
        self._hist_bg_w = [bg0]
        return self.state()

    def _integrate_substep(self, dt_sub: float, p_applied_w: float, sc: BenchmarkScenario) -> None:
        gamma = _SDIRK2_GAMMA
        g_h = gamma * dt_sub
        w1 = 1.0 - gamma
        w2 = gamma

        tau1 = 750.0
        t1_eq_base = 48.0 + 0.04 * max(0.0, self._temps[4] - 4.2)
        t1_stage1 = (self._t1_k + g_h * t1_eq_base / tau1) / (1.0 + g_h / tau1)
        t1_end = (self._t1_k + dt_sub * t1_eq_base / tau1) / (1.0 + dt_sub / tau1)

        t_scr = self._fixed_screen_k
        h_old = list(self._enthalpies)
        z_old = self._z_mem
        tau_mem = max(sc.memory_tau_s, 1.0)

        t1_nodes, f1, z1, q_bg_1, q_cool_1 = self._solve_sdirk2_stage(
            h_base=h_old,
            t_guess=self._temps,
            t1_stage=t1_stage1,
            t_screen_stage=t_scr,
            z_base=z_old,
            z_coeff=0.0,
            gamma_h=g_h,
            p_applied_w=p_applied_w,
            sc=sc,
        )
        h_base_2 = [h_old[i] + w1 * dt_sub * f1[i] for i in range(5)]
        z_coeff_2 = w1 * dt_sub * (_z_eq(t1_nodes[4]) - z1) / tau_mem
        t2_nodes, _f2, z2, q_bg_2, q_cool_2 = self._solve_sdirk2_stage(
            h_base=h_base_2,
            t_guess=t1_nodes,
            t1_stage=t1_end,
            t_screen_stage=t_scr,
            z_base=z_old,
            z_coeff=z_coeff_2,
            gamma_h=g_h,
            p_applied_w=p_applied_w,
            sc=sc,
        )

        h_new = [self._node_enthalpy_j(i, t2_nodes[i]) for i in range(5)]
        dh_step = sum(h_new) - sum(h_old)
        e_in_step = dt_sub * p_applied_w
        e_bg_step = dt_sub * (w1 * q_bg_1 + w2 * q_bg_2)
        e_cool_step = dt_sub * (w1 * q_cool_1 + w2 * q_cool_2)
        step_resid_w = abs((e_in_step + e_bg_step - e_cool_step) - dh_step) / max(dt_sub, 1e-12)

        self._temps = t2_nodes
        self._enthalpies = h_new
        self._t1_k = t1_end
        self._t_screen_k = t_scr
        self._z_mem = z2

        self._cum_e_in_j += e_in_step
        self._cum_e_bg_j += e_bg_step
        self._cum_e_cool_j += e_cool_step
        cum_dh = sum(self._enthalpies) - self._h_init_total_j
        cum_resid_w = abs((self._cum_e_in_j + self._cum_e_bg_j - self._cum_e_cool_j) - cum_dh) / max(
            self._now_s + dt_sub, dt_sub
        )
        self._energy_ledger_max_residual_w = max(
            self._energy_ledger_max_residual_w, step_resid_w, cum_resid_w
        )


class _CountingPlantProxy:
    """Wrap a plant to count every `advance()` call during fail-closed post-freeze checks."""

    def __init__(self, inner: CoupledCryoPlant) -> None:
        self._inner = inner
        self.advance_calls: int = 0

    def state(self) -> PlantState:
        return self._inner.state()

    def observe(self) -> list[Any]:
        return self._inner.observe()

    def advance(self, power_cmd_w: float, dt_s: float | None = None, **kwargs: Any) -> PlantState:
        self.advance_calls += 1
        return self._inner.advance(power_cmd_w, dt_s=dt_s, **kwargs)


def _assert_applied_curvature(
    applied_powers: list[tuple[float, float]],
    branch_powers: list[tuple[float, float, float]],
    commands: list[tuple[ControlAction, float]],
    dt_s: float,
) -> None:
    """Audit the applied trajectory, including causally attributable safety excursions."""
    dt_squared = dt_s**2
    recovering = False
    for i in range(2, len(applied_powers)):
        time_s, power = applied_powers[i]
        _, previous = applied_powers[i - 1]
        _, before = applied_powers[i - 2]
        command, limit = commands[i - 1]
        assert not command.fallback_used
        assert power == pytest.approx(command.power_w, abs=1e-12)
        delta = power - 2.0 * previous + before
        bound = limit * dt_squared
        if abs(delta) <= bound + 1e-12:
            for branch, share in ((1, 2 / 3), (2, 1 / 3)):
                a, b, c = (branch_powers[j][branch] for j in (i - 2, i - 1, i))
                assert abs(c - 2.0 * b + a) <= share * bound + 1e-12
            recovering = False
        elif "+safety_cap_nominal_w=" in command.reason:
            nominal_power = float(command.reason.rsplit("+safety_cap_nominal_w=", 1)[1])
            # The cap must force a reduction and the uncapped command must have been feasible.
            assert abs(nominal_power - 2.0 * previous + before) <= bound + 1e-12
            assert delta < -bound and power < nominal_power
            assert command.no_reversal_capped
            recovering = True
        else:
            # An immediately preceding safety cut may leave even the highest
            # curvature-feasible next power below zero, until the slope reaches zero.
            assert recovering and "+curvature_infeasible_at_zero" in command.reason, (time_s, command)
            assert 2.0 * previous - before + bound < 0.0
            assert power == 0.0


def _run_seed_41003(planner_config: PlannerConfig) -> dict[str, Any]:
    """Run the synthetic descent to completion and retain both sides of the settlement seam."""
    base_sc = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")
    sc = replace(
        base_sc,
        scenario_id="dev_01_nominal_seed_41003_seam",
        seed=41003,
        t1_coupling_w_per_k=0.0,
        memory_strength_w=0.0,
        memory_tau_s=45.0,
        screen_init_k=float(base_sc.screen_final_k),
    )
    cfg = PlantConfig(t_init_k=30.0, dt_control_s=0.2, max_horizon_s=2400.0)
    plant = _FixedScreenSeed41003Plant(fixed_screen_k=float(base_sc.screen_final_k), t1_init_k=48.0)
    st = plant.reset(sc, cfg)
    ledger = ObservationLedger()
    # Preserve the PR #28 fixture's pre-V3 terminal ramp selection for both trajectories.
    if "terminal_ramp_veto_v_guard_k_per_s" in {f.name for f in fields(PlannerConfig)}:
        planner_config = replace(planner_config, terminal_ramp_veto_v_guard_k_per_s=math.inf)
    ctrl = Oed2Planner(planner_config=planner_config, clock_fn=lambda: 0.0)
    ctrl.reset(cfg)
    assert ctrl.settlement_belief is None

    applied_powers: list[tuple[float, float]] = []
    branch_powers: list[tuple[float, float, float]] = []
    commands: list[tuple[ControlAction, float]] = []
    phases_seen: list[str] = []
    lc: dict[str, Any] = {
        "phases_seen": phases_seen,
        "engage_time_s": None,
        "ramp_begin_s": None,
        "zero_confirmed_s": None,
        "base_settled_s": None,
        "trip_time_s": None,
        "stop_time_s": None,
        "trip_count": 0,
        "uses_6phase_lifecycle": False,
    }
    sw_final: SettlementWitness | None = None
    b_settled: BeliefSnapshot | None = None
    n_win_settled: int | None = None

    while True:
        raw_ev = plant.observe()
        new_ev = ledger.ingest(raw_ev, st.now_s)
        act = ctrl.step(st, new_ev, ledger)
        now_t = float(st.now_s)
        applied_powers.append((now_t, float(st.last_applied_power_w)))
        branch_powers.append((now_t, float(st.power_a_w), float(st.power_b_w)))
        commands.append((act, 0.15 if st.t2_latest_k is not None and st.t2_latest_k <= 22.0 else 0.05))
        ph = str(act.lifecycle_phase)
        if not phases_seen or phases_seen[-1] != ph:
            phases_seen.append(ph)
        if ph == "ACTIVE_CONTINUOUS_HEATING" and lc["engage_time_s"] is None:
            lc["engage_time_s"] = now_t
        elif ph == "TERMINAL_RAMP_DOWN":
            lc["uses_6phase_lifecycle"] = True
            if lc["ramp_begin_s"] is None:
                lc["ramp_begin_s"] = now_t
        elif ph == "ZERO_LOAD_COOLDOWN_SETTLE":
            lc["uses_6phase_lifecycle"] = True
            if lc["zero_confirmed_s"] is None:
                lc["zero_confirmed_s"] = now_t
        elif ph in ("BASE_SETTLED", "RUN_COMPLETE"):
            lc["uses_6phase_lifecycle"] = True
            if ph == "BASE_SETTLED" and lc["base_settled_s"] is None:
                lc["base_settled_s"] = now_t
                b_settled = ctrl.belief()
                n_win_settled = len(ctrl.estimator.windows)
        if act.settlement_witness is not None:
            sw_final = act.settlement_witness
            lc["uses_6phase_lifecycle"] = True
        sd = act.stopping_decision
        if (sd is not None and sd.status != "continue") or st.done or st.now_s >= cfg.max_horizon_s - 1e-9:
            lc["stop_time_s"] = now_t
            break
        st = plant.advance(act.power_w, dt_s=cfg.dt_control_s, actuator_mode=act.actuator_mode)

    b_complete = ctrl.belief()
    n_win_complete = len(ctrl.estimator.windows)

    assert sw_final is not None and sw_final.settled is True
    assert b_settled is not None
    assert ctrl.settlement_belief == b_settled
    assert lc["base_settled_s"] is not None and lc["stop_time_s"] is not None
    assert float(lc["stop_time_s"]) - float(lc["base_settled_s"]) == pytest.approx(cfg.dt_control_s, abs=1e-9)
    assert b_complete.now_s - b_settled.now_s == pytest.approx(cfg.dt_control_s, abs=1e-9)
    assert phases_seen[-2:] == ["BASE_SETTLED", "RUN_COMPLETE"]

    ramp_tick = next(k for k, (t_s, _) in enumerate(applied_powers) if t_s == lc["ramp_begin_s"])
    p_before, p_join, p_ramp = (p for _, p in applied_powers[ramp_tick - 1 : ramp_tick + 2])
    assert 0.0 < p_ramp <= p_join
    curvature = (p_ramp - 2.0 * p_join + p_before) / cfg.dt_control_s**2
    assert abs(curvature) <= 0.15 + 1e-12
    _assert_applied_curvature(applied_powers, branch_powers, commands, cfg.dt_control_s)
    assert [p for _, p in applied_powers] == pytest.approx([pa + pb for _, pa, pb in branch_powers], abs=1e-12)
    zero_s = lc["zero_confirmed_s"]
    assert zero_s is not None
    assert max(abs(p) for t_s, p in applied_powers if t_s >= zero_s) <= DEFAULT_SIM_ZERO_POWER_TOL_W
    assert max(max(abs(pa), abs(pb)) for t_s, pa, pb in branch_powers if t_s >= zero_s) <= DEFAULT_SIM_ZERO_POWER_TOL_W
    off = verify_dual_branch_off(
        ledger, t_off_s=zero_s, t_end_s=lc["stop_time_s"],
        max_gap_s=max(2.0, 4.0 * cfg.keithley_poll_interval_s),
    )
    assert off.confirmed, off.reason
    assert sw_final.branch_a_off_confirmed and sw_final.branch_b_off_confirmed
    assert all(tick["actuator_mode"] == "TRACK" for tick in ctrl.trace)

    return {
        "cfg": cfg,
        "plant": plant,
        "ledger": ledger,
        "ctrl": ctrl,
        "applied_powers": applied_powers,
        "branch_powers": branch_powers,
        "lifecycle_events": lc,
        "witness": sw_final,
        "b_settled": b_settled,
        "b_complete": b_complete,
        "window_counts": (n_win_settled, n_win_complete),
    }


@pytest.fixture(scope="module")
def seed_41003_seam_run() -> dict[str, Any]:
    # The curvature-limited join shifts the original window schedule. In this synthetic
    # variant, the 9 s engagement gate puts window 56's causal closure on RUN_COMPLETE.
    run = _run_seed_41003(PlannerConfig(engage_min_time_s=9.0))
    n_win_settled, n_win_complete = run["window_counts"]
    assert n_win_settled == 55 and n_win_complete == 56
    return run


def test_original_seed_41003_completes_smoothly_without_additional_window() -> None:
    run = _run_seed_41003(PlannerConfig())
    assert run["window_counts"] == (56, 56)


def test_seed_41003_settlement_belief_positive_control(seed_41003_seam_run: dict[str, Any]) -> None:
    """Passing `ctrl.settlement_belief` certifies the `55 -> 56` seam at `RUN_COMPLETE` and executes A-B-A."""
    plant = copy.deepcopy(seed_41003_seam_run["plant"])
    ledger = copy.deepcopy(seed_41003_seam_run["ledger"])
    ctrl = copy.deepcopy(seed_41003_seam_run["ctrl"])
    cfg = seed_41003_seam_run["cfg"]
    b_complete = seed_41003_seam_run["b_complete"]
    sw = seed_41003_seam_run["witness"]
    t_run_complete = float(seed_41003_seam_run["lifecycle_events"]["stop_time_s"])

    # Read-only property on Oed2Planner
    with pytest.raises(AttributeError):
        ctrl.settlement_belief = None  # type: ignore[misc]

    res = run_terminal_stationary_shelves_post_freeze(
        plant=plant,
        ledger=ledger,
        estimator=ctrl.estimator,
        config=cfg,
        shelf_powers_w=(1.2, 0.0),
        aba_return_check=True,
        shelf_dwell_s=20.0,
        max_shelf_s=120.0,
        slope_limit_k_per_min=0.04,
        tol_w=0.05,
        settlement_witness=sw,
        settlement_belief=ctrl.settlement_belief,
        require_initial_settlement=True,
        planner_config=ctrl._planner_cfg,
        applied_powers=seed_41003_seam_run["applied_powers"],
        branch_powers=seed_41003_seam_run["branch_powers"],
        lifecycle_events=seed_41003_seam_run["lifecycle_events"],
    )

    tc = res["terminal_stationary_controls"]
    assert res["initial_settlement_certified"] is True
    assert tc["initial_settlement_certified"] is True
    assert tc["initial_settlement_failure_reason"] is None
    assert tc["control_heating_allowed"] is True
    assert tc["control_heating_blocked_reason"] is None
    assert res["t_min_initial_k"] == pytest.approx(float(sw.t_min_initial_k), abs=1e-9)
    assert res["t_min_initial_sd_k"] == pytest.approx(float(sw.t_min_initial_sd_k), abs=1e-12)
    assert res["frozen_descent"] == b_complete
    assert len(tc["shelves"]) >= 2
    assert float(plant.state().now_s) > t_run_complete


def test_seed_41003_omitted_settlement_belief_fails_closed(seed_41003_seam_run: dict[str, Any]) -> None:
    """Omitting `settlement_belief` on the `55 -> 56` seam preserves strict `1e-9` fail-closed rejection (`0` commands)."""
    plant_proxy = _CountingPlantProxy(copy.deepcopy(seed_41003_seam_run["plant"]))
    ledger = copy.deepcopy(seed_41003_seam_run["ledger"])
    ctrl = copy.deepcopy(seed_41003_seam_run["ctrl"])
    cfg = seed_41003_seam_run["cfg"]
    t_run_complete = float(seed_41003_seam_run["lifecycle_events"]["stop_time_s"])

    res = run_terminal_stationary_shelves_post_freeze(
        plant=plant_proxy,  # type: ignore[arg-type]
        ledger=ledger,
        estimator=ctrl.estimator,
        config=cfg,
        shelf_powers_w=(1.2, 0.0),
        aba_return_check=True,
        shelf_dwell_s=20.0,
        max_shelf_s=120.0,
        settlement_witness=seed_41003_seam_run["witness"],
        settlement_belief=None,
        require_initial_settlement=True,
        planner_config=ctrl._planner_cfg,
        applied_powers=seed_41003_seam_run["applied_powers"],
        branch_powers=seed_41003_seam_run["branch_powers"],
        lifecycle_events=seed_41003_seam_run["lifecycle_events"],
    )

    tc = res["terminal_stationary_controls"]
    assert res["initial_settlement_certified"] is False
    assert tc["control_heating_allowed"] is False
    assert tc["control_heating_blocked_reason"] == "witness_env_displacement_mismatch_recomputation"
    assert tc["initial_settlement_failure_reason"] == "witness_env_displacement_mismatch_recomputation"
    assert tc["shelves"] == []
    assert plant_proxy.advance_calls == 0
    assert float(plant_proxy.state().now_s) == pytest.approx(t_run_complete, abs=1e-12)


def test_seed_41003_forged_settlement_belief_fails_closed(seed_41003_seam_run: dict[str, Any]) -> None:
    """Off-seam / causal-prefix / grid-mismatched `settlement_belief` fails closed with `settlement_belief_clock_mismatch` (`0` commands)."""
    cfg = seed_41003_seam_run["cfg"]
    b_settled = seed_41003_seam_run["b_settled"]
    b_complete = seed_41003_seam_run["b_complete"]
    t_b = float(seed_41003_seam_run["lifecycle_events"]["base_settled_s"])
    t_e = float(seed_41003_seam_run["lifecycle_events"]["stop_time_s"])

    clock_bad_candidates: list[BeliefSnapshot] = [
        replace(b_settled, now_s=0.0),
        replace(b_settled, now_s=t_e),  # RUN_COMPLETE clock instead of BASE_SETTLED when passed explicitly
        replace(b_settled, now_s=t_e + cfg.dt_control_s),
        replace(b_settled, unique_conversions=b_complete.unique_conversions + 1),
        replace(b_settled, t_grid_k=b_settled.t_grid_k[:-1] + (281.0,)),
    ]

    for forged in clock_bad_candidates:
        plant_proxy = _CountingPlantProxy(copy.deepcopy(seed_41003_seam_run["plant"]))
        ledger = copy.deepcopy(seed_41003_seam_run["ledger"])
        ctrl = copy.deepcopy(seed_41003_seam_run["ctrl"])

        res = run_terminal_stationary_shelves_post_freeze(
            plant=plant_proxy,  # type: ignore[arg-type]
            ledger=ledger,
            estimator=ctrl.estimator,
            config=cfg,
            shelf_powers_w=(1.2, 0.0),
            aba_return_check=True,
            shelf_dwell_s=20.0,
            max_shelf_s=120.0,
            settlement_witness=seed_41003_seam_run["witness"],
            settlement_belief=forged,
            require_initial_settlement=True,
            planner_config=ctrl._planner_cfg,
            applied_powers=seed_41003_seam_run["applied_powers"],
            branch_powers=seed_41003_seam_run["branch_powers"],
            lifecycle_events=seed_41003_seam_run["lifecycle_events"],
        )

        tc = res["terminal_stationary_controls"]
        assert res["initial_settlement_certified"] is False
        assert tc["control_heating_allowed"] is False
        assert tc["control_heating_blocked_reason"] == "settlement_belief_clock_mismatch"
        assert tc["initial_settlement_failure_reason"] == "settlement_belief_clock_mismatch"
        assert tc["shelves"] == []
        assert plant_proxy.advance_calls == 0
        assert float(plant_proxy.state().now_s) == pytest.approx(t_e, abs=1e-12)

    # Direct two-sided `validate_settlement_witness` clock-seam checks (`belief.now_s in {t_B, t_B + dt}`)
    for bad_now_s in (0.0, t_b - cfg.dt_control_s, t_b + 2.0 * cfg.dt_control_s):
        ok, reason, canon = validate_settlement_witness(
            seed_41003_seam_run["witness"],
            config=cfg,
            planner_config=seed_41003_seam_run["ctrl"]._planner_cfg,
            noise_config=seed_41003_seam_run["ctrl"].estimator.noise,
            ledger=seed_41003_seam_run["ledger"],
            applied_powers=seed_41003_seam_run["applied_powers"],
            branch_powers=seed_41003_seam_run["branch_powers"],
            lifecycle_events=seed_41003_seam_run["lifecycle_events"],
            belief=replace(b_settled, now_s=bad_now_s),
            total_time_s=t_e,
            require_tail_binding=True,
        )
        assert ok is False
        assert reason == "settlement_belief_clock_mismatch"
        assert canon is None


def test_p1_1_invalid_settlement_belief_structure_fails_closed(seed_41003_seam_run: dict[str, Any]) -> None:
    """Malformed / NaN / ±inf / bool `BeliefSnapshot` fields fail closed with `invalid_settlement_belief_structure`."""
    cfg = seed_41003_seam_run["cfg"]
    b_s = seed_41003_seam_run["b_settled"]
    t_e = float(seed_41003_seam_run["lifecycle_events"]["stop_time_s"])

    malformed: list[Any] = [
        object(),
        replace(b_s, now_s=math.nan),
        replace(b_s, now_s=True),  # type: ignore[arg-type]
        replace(b_s, unique_conversions=True),  # type: ignore[arg-type]
        replace(b_s, unique_conversions=-1),
        replace(b_s, t_grid_k=None),  # type: ignore[arg-type]
        replace(b_s, t_grid_k=(10.0, 5.0) + tuple(b_s.t_grid_k[2:])),
        replace(b_s, q2_mean_w=(1.0,)),
        replace(b_s, q2_mean_w=tuple(b_s.q2_mean_w[:-1]) + (True,)),  # type: ignore[arg-type]
        replace(b_s, q2_sd_w=(math.nan,) + tuple(b_s.q2_sd_w[1:])),
        replace(b_s, q2_sd_w=(-5.0,) + tuple(b_s.q2_sd_w[1:])),
        replace(b_s, q2_sd_w=(True,) + tuple(b_s.q2_sd_w[1:])),  # type: ignore[arg-type]
        replace(b_s, background_mean_w=math.nan),
        replace(b_s, background_sd_w=-0.1),
        replace(b_s, stage2_mass_post_mean_kg=True),  # type: ignore[arg-type]
        replace(b_s, stage2_mass_post_mean_kg=0.0),
        replace(b_s, relin_count=True),  # type: ignore[arg-type]
        replace(b_s, relin_count=-1),
        replace(b_s, relin_count=math.nan),  # type: ignore[arg-type]
        replace(b_s, param_post_sd=(math.nan,) + tuple(b_s.param_post_sd[1:])),
        replace(b_s, param_post_sd=(-1.0,) + tuple(b_s.param_post_sd[1:])),
        replace(b_s, stage2_mass_post_sd_kg=math.nan),
        replace(b_s, stage2_mass_post_sd_kg=True),  # type: ignore[arg-type]
        replace(b_s, q2_sensitivity_by_param={"k": math.nan}),
        replace(b_s, q2_sensitivity_by_param={"k": True}),  # type: ignore[dict-item]
        replace(b_s, q2_conditional_sd_gain_by_group_mw=None),  # type: ignore[arg-type]
        replace(b_s, q2_conditional_sd_gain_by_group_mw={"g": math.nan}),
        replace(
            b_s,
            param_post_mean=tuple(
                float("-inf") if i == IDX_LN_RAD else v for i, v in enumerate(b_s.param_post_mean)
            ),
        ),
        replace(
            b_s,
            param_post_mean=tuple(
                float("inf") if i == IDX_LN_RAD else v for i, v in enumerate(b_s.param_post_mean)
            ),
        ),
        replace(
            b_s,
            param_post_mean=tuple(
                math.nan if i not in (IDX_LN_RAD, IDX_CP_SCALE) else v
                for i, v in enumerate(b_s.param_post_mean)
            ),
        ),
    ]

    for bad in malformed:
        ok, reason, canon = validate_settlement_witness(
            seed_41003_seam_run["witness"],
            config=cfg,
            planner_config=seed_41003_seam_run["ctrl"]._planner_cfg,
            noise_config=seed_41003_seam_run["ctrl"].estimator.noise,
            ledger=seed_41003_seam_run["ledger"],
            applied_powers=seed_41003_seam_run["applied_powers"],
            branch_powers=seed_41003_seam_run["branch_powers"],
            lifecycle_events=seed_41003_seam_run["lifecycle_events"],
            belief=bad,
            total_time_s=t_e,
            require_tail_binding=True,
        )
        assert ok is False and reason == "invalid_settlement_belief_structure" and canon is None

        proxy = _CountingPlantProxy(copy.deepcopy(seed_41003_seam_run["plant"]))
        ledger = copy.deepcopy(seed_41003_seam_run["ledger"])
        ctrl = copy.deepcopy(seed_41003_seam_run["ctrl"])
        res = run_terminal_stationary_shelves_post_freeze(
            plant=proxy,  # type: ignore[arg-type]
            ledger=ledger,
            estimator=ctrl.estimator,
            config=cfg,
            shelf_powers_w=(1.2, 0.0),
            aba_return_check=True,
            shelf_dwell_s=20.0,
            max_shelf_s=40.0,
            settlement_witness=seed_41003_seam_run["witness"],
            settlement_belief=bad,
            require_initial_settlement=True,
            planner_config=ctrl._planner_cfg,
            applied_powers=seed_41003_seam_run["applied_powers"],
            branch_powers=seed_41003_seam_run["branch_powers"],
            lifecycle_events=seed_41003_seam_run["lifecycle_events"],
        )
        tc = res["terminal_stationary_controls"]
        assert res["initial_settlement_certified"] is False
        assert tc["control_heating_blocked_reason"] == "invalid_settlement_belief_structure"
        assert tc["shelves"] == []
        assert proxy.advance_calls == 0

    # Even in diagnostic mode (`require_initial_settlement=False`), malformed belief leaks no T_min_initial
    diag_res = run_terminal_stationary_shelves_post_freeze(
        plant=copy.deepcopy(seed_41003_seam_run["plant"]),
        ledger=copy.deepcopy(seed_41003_seam_run["ledger"]),
        estimator=copy.deepcopy(seed_41003_seam_run["ctrl"]).estimator,
        config=cfg,
        shelf_powers_w=(1.2, 0.0),
        aba_return_check=True,
        shelf_dwell_s=10.0,
        max_shelf_s=20.0,
        settlement_witness=seed_41003_seam_run["witness"],
        settlement_belief=replace(b_s, q2_sd_w=(math.nan,) + tuple(b_s.q2_sd_w[1:])),
        require_initial_settlement=False,
        planner_config=seed_41003_seam_run["ctrl"]._planner_cfg,
        applied_powers=seed_41003_seam_run["applied_powers"],
        branch_powers=seed_41003_seam_run["branch_powers"],
        lifecycle_events=seed_41003_seam_run["lifecycle_events"],
    )
    assert diag_res["initial_settlement_certified"] is False
    assert diag_res["t_min_initial_k"] is None
    assert diag_res["delta_t_min_hysteresis_k"] is None
    assert (
        diag_res["terminal_stationary_controls"]["initial_settlement_failure_reason"]
        == "invalid_settlement_belief_structure"
    )


def test_p1_2_forged_settlement_belief_values_rejected_against_frozen_descent(
    seed_41003_seam_run: dict[str, Any],
) -> None:
    """Forged `q2_mean_w=(1e6,...)` or `IDX_LN_RAD=-14.0` with matching forged `sw` fail closed (`0` commands)."""
    cfg = seed_41003_seam_run["cfg"]
    b_s = seed_41003_seam_run["b_settled"]
    b_c = seed_41003_seam_run["b_complete"]
    sw = seed_41003_seam_run["witness"]
    t_b = float(seed_41003_seam_run["lifecycle_events"]["base_settled_s"])
    scr = _extract_causal_channel_samples(
        seed_41003_seam_run["ledger"], "T_screen", t_start=t_b - 60.0, t_end=t_b, enforce_available_cutoff=True
    )
    t1 = _extract_causal_channel_samples(
        seed_41003_seam_run["ledger"], "T1", t_start=t_b - 60.0, t_end=t_b, enforce_available_cutoff=True
    )
    tf = _extract_causal_channel_samples(
        seed_41003_seam_run["ledger"], "Tf_top", t_start=t_b - 60.0, t_end=t_b, enforce_available_cutoff=True
    )

    forged_cases: list[BeliefSnapshot] = [
        # < conversions (1-tick seam) with forged q2_mean_w = 1e6
        replace(b_s, q2_mean_w=(1e6,) + tuple(b_s.q2_mean_w[1:])),
        # < conversions (1-tick seam) with forged finite IDX_LN_RAD = -14.0
        replace(
            b_s,
            param_post_mean=tuple(
                -14.0 if i == IDX_LN_RAD else v for i, v in enumerate(b_s.param_post_mean)
            ),
        ),
        # == conversions with forged q2_mean_w = 1e6
        replace(b_s, unique_conversions=b_c.unique_conversions, q2_mean_w=(1e6,) + tuple(b_c.q2_mean_w[1:])),
        # == conversions with subtle 1e-4 W perturbation
        replace(
            b_s,
            unique_conversions=b_c.unique_conversions,
            q2_mean_w=(float(b_c.q2_mean_w[0]) + 1e-4,) + tuple(b_c.q2_mean_w[1:]),
        ),
        # < conversions with forged relin_count=0 (when last_map_relin_s <= t_B) widening tolerances
        replace(
            b_s,
            relin_count=0,
            q2_mean_w=(float(b_s.q2_mean_w[0]) + 0.1735,) + tuple(b_s.q2_mean_w[1:]),
        ),
        # < conversions with huge 14,114-conversion lag (`unique_conversions=0`)
        replace(b_s, unique_conversions=0),
    ]

    for forged_b in forged_cases:
        env_u_forged = _recompute_env_displacement_upper_k(
            forged_b,
            cfg,
            scr_recent=scr,
            t1_recent=t1,
            tf_recent=tf,
            recomp_t_min=float(sw.t_min_initial_k),
        )
        sw_forged = replace(sw, env_displacement_upper_k=env_u_forged)
        proxy = _CountingPlantProxy(copy.deepcopy(seed_41003_seam_run["plant"]))
        ledger = copy.deepcopy(seed_41003_seam_run["ledger"])
        ctrl = copy.deepcopy(seed_41003_seam_run["ctrl"])
        res = run_terminal_stationary_shelves_post_freeze(
            plant=proxy,  # type: ignore[arg-type]
            ledger=ledger,
            estimator=ctrl.estimator,
            config=cfg,
            shelf_powers_w=(1.2, 0.0),
            aba_return_check=True,
            shelf_dwell_s=20.0,
            max_shelf_s=40.0,
            settlement_witness=sw_forged,
            settlement_belief=forged_b,
            require_initial_settlement=True,
            planner_config=ctrl._planner_cfg,
            applied_powers=seed_41003_seam_run["applied_powers"],
            branch_powers=seed_41003_seam_run["branch_powers"],
            lifecycle_events=seed_41003_seam_run["lifecycle_events"],
        )
        tc = res["terminal_stationary_controls"]
        assert res["initial_settlement_certified"] is False
        assert tc["control_heating_allowed"] is False
        assert tc["control_heating_blocked_reason"] == "settlement_belief_inconsistent_with_frozen_descent"
        assert tc["shelves"] == []
        assert proxy.advance_calls == 0


def test_p2_1_hit_cap_unresolved_settlement_belief_is_none() -> None:
    """When `Oed2Planner` hits `max_settle_s` (`unresolved_settlement`), `settlement_belief` stays `None`."""
    base_sc = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")
    cfg = PlantConfig(t_init_k=12.0, dt_control_s=0.2, max_horizon_s=400.0)
    plant = CoupledCryoPlant()
    st = plant.reset(replace(base_sc, seed=41003), cfg)
    ledger = ObservationLedger()
    ctrl = Oed2Planner(planner_config=PlannerConfig(max_settle_s=20.0), clock_fn=lambda: 0.0)
    ctrl.reset(cfg)
    sw = None
    while True:
        raw_ev = plant.observe()
        new_ev = ledger.ingest(raw_ev, st.now_s)
        act = ctrl.step(st, new_ev, ledger)
        if act.settlement_witness is not None:
            sw = act.settlement_witness
        if (act.stopping_decision is not None and act.stopping_decision.status != "continue") or st.done:
            break
        st = plant.advance(act.power_w, dt_s=cfg.dt_control_s, actuator_mode=act.actuator_mode)

    assert sw is not None and sw.settled is False and sw.status == "unresolved_settlement"
    assert ctrl.settlement_belief is None


def test_p2_2_settlement_belief_dict_mutation_does_not_corrupt_internal_state(
    seed_41003_seam_run: dict[str, Any],
) -> None:
    """Mutating dict fields on the returned `settlement_belief` never mutates `ctrl._frozen_descent_belief`."""
    ctrl = copy.deepcopy(seed_41003_seam_run["ctrl"])
    sb1 = ctrl.settlement_belief
    assert sb1 is not None
    sb1.q2_sensitivity_by_param["POISON"] = 999.0
    sb1.q2_conditional_sd_gain_by_group_mw["POISON"] = 999.0

    sb2 = ctrl.settlement_belief
    assert sb2 is not None
    assert "POISON" not in sb2.q2_sensitivity_by_param
    assert "POISON" not in sb2.q2_conditional_sd_gain_by_group_mw
    assert ctrl._frozen_descent_belief is not None
    assert "POISON" not in ctrl._frozen_descent_belief.q2_sensitivity_by_param
    assert "POISON" not in ctrl._frozen_descent_belief.q2_conditional_sd_gain_by_group_mw


def test_b3_frozen_planner_inherits_settlement_belief_property() -> None:
    """`B3FrozenPlanner` inherits the public read-only `settlement_belief` property."""
    cfg = PlantConfig(t_init_k=30.0, dt_control_s=0.2, max_horizon_s=120.0)
    ctrl = B3FrozenPlanner(clock_fn=lambda: 0.0)
    ctrl.reset(cfg)
    assert ctrl.settlement_belief is None
    with pytest.raises(AttributeError):
        ctrl.settlement_belief = None  # type: ignore[misc]
