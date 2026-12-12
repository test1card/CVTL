"""Deterministic regression suite for Follow-Up PR P1 (`V3_band_4p8_0p90_nowindup` + Astra #15
refinements #1-#5) and Track 8 F2 `PRE_ENGAGE -> TERMINAL_RAMP_DOWN` phase-skip guard.

Covers:
1. Cold starts (`12 K`, `20 K`) on both `Oed2Planner` and `B3FrozenPlanner`:
   zero `PRE_ENGAGE -> TERMINAL_RAMP_DOWN` jumps, `active_ticks >= 1`, zero ramp power increases,
   valid `check_trace_chain`.
2. Natural untampered `p_prev = 0.047 W` (`slew_up = 0.235 W/s`) and cold active floor
   `p_prev = 0.020 W` (`slew_up = 0.10 W/s`) ramp-entry boundaries:
   strict `power_w <= p_prev` (never jumps up to `0.05 W`), Fix #2 unblocked below `0.045 W`,
   verified by Python `check_trace_chain` and Lean 4 `verify_trace_chain_in_lean` (`OED2_REQUIRE_LEAN=1`).
3. Explicit `horizon_release` (`30 K`, `max_horizon_s = 1365 s`): releases veto cleanly into all 6 phases,
   passes `check_trace_chain`, `check_nominal_descent`, and `validate_settlement_witness`.
4. Track 8 F2 negative test: `evaluate_belief_against_truth` strictly rejects a synthetic
   `continuous_six_phase` trace with `PRE_ENGAGE -> TERMINAL_RAMP_DOWN` (`0` active ticks) and blocks
   `target_reached` certification.
5. Deterministic `1`-tick, `3`-tick, and `8`-tick consecutive pre-commit deadline misses:
   - Fix #4 zeros `_cmd_rate_w_per_s` and preserves exact Lean `safeFallbackPowerRat` equality;
   - `1`-tick & `3`-tick bursts recover cleanly without windup (`nominal_continuous`, `abInc = 0`);
   - `8`-tick burst driving `ACTIVE_CONTINUOUS_HEATING` to `0 W` (`protective_zero`) is explicitly
     flagged as `premature_zero_violation` (`strictly_continuous_positive is False`).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.baselines import audit_continuous_heating
from formal.adaptive_oed.certify_trace import (
    TraceCertificateCollector,
    check_nominal_descent,
    check_trace_chain,
    resolve_lean_toolchain,
    snapshot_plant_energy,
    verify_trace_chain_in_lean,
)
from formal.adaptive_oed.contracts import (
    ObservationLedger,
    PlantConfig,
    SettlementWitness,
)
from formal.adaptive_oed.evaluator import (
    evaluate_belief_against_truth,
    validate_settlement_witness,
)
from formal.adaptive_oed.planner import B3FrozenPlanner, Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios


def _has_lean_mathlib() -> bool:
    require_lean = os.environ.get("OED2_REQUIRE_LEAN", "").strip().lower() in {"1", "true", "yes"}
    try:
        resolve_lean_toolchain()
        return True
    except (FileNotFoundError, RuntimeError):
        if require_lean:
            pytest.fail("OED2_REQUIRE_LEAN=1 is set, but Lean 4 / Mathlib toolchain is unavailable")
        return False


def _make_dev_scenario(sc_key: str, seed: int, t_init_k: float) -> Any:
    sc_map = {s.scenario_id: s for s in make_benchmark_scenarios()}
    sc = replace(sc_map[sc_key], scenario_id=f"{sc_key}_s{seed}", seed=seed)
    if t_init_k <= 35.0:
        sc = replace(sc, screen_init_k=min(float(sc.screen_final_k) + 6.0, 175.0))
    return sc


class _ExactTickBurstClock:
    """Deterministic clock injecting an exact deadline miss on `burst_len` consecutive control ticks."""

    def __init__(
        self,
        *,
        trigger_t2_k: float | None = None,
        trigger_now_s: float | None = None,
        burst_len: int = 0,
        miss_s: float = 0.35,
    ) -> None:
        self.trigger_t2_k = trigger_t2_k
        self.trigger_now_s = trigger_now_s
        self.burst_len = int(burst_len)
        self.miss_s = float(miss_s)
        self._t = 0.0
        self._remaining = 0
        self._triggered = False
        self._miss_this_tick = False
        self._first_call_done = False
        self.injected_ticks: list[int] = []

    def on_tick_start(self, tick: int, now_s: float, t2_k: float | None) -> None:
        self._first_call_done = False
        if not self._triggered and self.burst_len > 0:
            fire = False
            if (
                self.trigger_t2_k is not None
                and t2_k is not None
                and math.isfinite(t2_k)
                and t2_k <= self.trigger_t2_k
            ):
                fire = True
            if self.trigger_now_s is not None and now_s >= self.trigger_now_s - 1e-9:
                fire = True
            if fire:
                self._triggered = True
                self._remaining = self.burst_len
        if self._remaining > 0:
            self._miss_this_tick = True
            self._remaining -= 1
            self.injected_ticks.append(tick)
        else:
            self._miss_this_tick = False

    def __call__(self) -> float:
        if not self._first_call_done:
            self._first_call_done = True
            return self._t
        if self._miss_this_tick:
            return self._t + self.miss_s
        return self._t


def _run_short_loop(
    *,
    planner_cls: type[Oed2Planner],
    t_init_k: float,
    slew_up_w_per_s: float = 0.50,
    max_horizon_s: float = 180.0,
    max_ticks_after_ramp: int | None = 15,
    clock: Any | None = None,
    collect_certs: bool = True,
    sc_key: str = "dev_01_nominal",
    seed: int = 1001,
) -> dict[str, Any]:
    sc = _make_dev_scenario(sc_key, seed, t_init_k)
    cfg = PlantConfig(
        t_init_k=t_init_k,
        max_horizon_s=max_horizon_s,
        slew_up_w_per_s=slew_up_w_per_s,
    )
    p_cfg = PlannerConfig()
    clk = clock if clock is not None else (lambda: 0.0)
    ctrl = planner_cls(planner_config=p_cfg, clock_fn=clk)
    ctrl.reset(cfg)
    plant = CoupledCryoPlant(sc, cfg)
    ledger = ObservationLedger()
    state = plant.state()

    collector = (
        TraceCertificateCollector(
            cfg,
            min_coverage=p_cfg.target_coverage_frac,
            min_required_samples=10,
            gain_threshold=p_cfg.min_gain_w_per_hr,
            allow_diminishing_stop=False,
            default_c_virt_j_per_k=max(p_cfg.virtual_body_c_min_j_per_k, 18.0),
        )
        if collect_certs
        else None
    )

    phases_seen: list[str] = []
    applied_powers: list[tuple[float, float]] = []
    branch_powers: list[tuple[float, float, float]] = []
    pre_to_ramp_jumps = 0
    active_ticks = 0
    ramp_inc_viols = 0
    ramp_ab_inc_viols = 0
    fallback_ticks: list[int] = []
    fallback_rates_after: list[float] = []
    protective_zero_ticks = 0
    ramp_tick: int | None = None
    p_prev_at_ramp: float | None = None
    p_at_ramp: float | None = None
    prev_phase: str | None = None
    prev_ramp_pa: float | None = None
    prev_ramp_pb: float | None = None
    final_action = None

    max_ticks = math.ceil(cfg.max_horizon_s / cfg.dt_control_s) + 5
    for tick in range(max_ticks):
        raw = plant.observe()
        accepted = ledger.ingest(raw, state.now_s)
        if isinstance(clk, _ExactTickBurstClock):
            clk.on_tick_start(tick, float(state.now_s), state.t2_latest_k)

        action = ctrl.step(state, accepted, ledger)
        belief = ctrl.belief()
        dr = getattr(ctrl, "last_decision_record", None)
        ph = str(action.lifecycle_phase)

        if not phases_seen or phases_seen[-1] != ph:
            phases_seen.append(ph)
        if prev_phase == "PRE_ENGAGE" and ph == "TERMINAL_RAMP_DOWN":
            pre_to_ramp_jumps += 1
        if ph == "ACTIVE_CONTINUOUS_HEATING":
            active_ticks += 1
        if ph == "TERMINAL_RAMP_DOWN":
            if ramp_tick is None:
                ramp_tick = tick
                p_prev_at_ramp = float(state.last_applied_power_w)
                p_at_ramp = float(action.power_w)
            if action.power_w > float(state.last_applied_power_w) + 1e-9:
                ramp_inc_viols += 1
        if action.fallback_used:
            fallback_ticks.append(tick)
            fallback_rates_after.append(float(ctrl._cmd_rate_w_per_s))
        if "protective_zero" in str(action.reason):
            protective_zero_ticks += 1
        prev_phase = ph

        now_t = float(state.now_s)
        applied_powers.append((now_t, float(state.last_applied_power_w)))
        branch_powers.append((now_t, float(state.power_a_w), float(state.power_b_w)))

        stop_dec = action.stopping_decision
        stop_status = stop_dec.status if stop_dec is not None else "continue"
        is_stop_tick = stop_status != "continue" or action.mode == "stop" or ph == "RUN_COMPLETE"

        e_before = snapshot_plant_energy(plant)
        next_state = plant.advance(
            action.power_w,
            dt_s=cfg.dt_control_s,
            actuator_mode=action.actuator_mode,
        )
        e_after = snapshot_plant_energy(plant)

        if ph == "TERMINAL_RAMP_DOWN":
            pa_now = float(next_state.power_a_w)
            pb_now = float(next_state.power_b_w)
            if prev_ramp_pa is not None and (pa_now > prev_ramp_pa + 1e-9 or pb_now > prev_ramp_pb + 1e-9):
                ramp_ab_inc_viols += 1
            prev_ramp_pa = pa_now
            prev_ramp_pb = pb_now

        if collector is not None:
            is_frozen_complete = ph == "RUN_COMPLETE" and bool(
                action.settlement_witness is not None and action.settlement_witness.settled
            )
            collector.record_step(
                state_before=state,
                applied_state=next_state,
                decision_record=dr if isinstance(dr, dict) else None,
                action=action,
                belief=belief,
                accepted_events=accepted,
                dt_s=cfg.dt_control_s,
                energy_before=e_before,
                energy_after=e_after,
                c_virt_j_per_k=max(p_cfg.virtual_body_c_min_j_per_k, 18.0),
                frozen_before_post_heat=is_frozen_complete,
                label=f"tick_{tick}_{ph}",
            )

        final_action = action
        if is_stop_tick or next_state.done:
            break
        state = next_state
        if (
            max_ticks_after_ramp is not None
            and ramp_tick is not None
            and tick >= ramp_tick + max_ticks_after_ramp
        ):
            break

    return {
        "ctrl": ctrl,
        "cfg": cfg,
        "plant": plant,
        "ledger": ledger,
        "state": state,
        "final_action": final_action,
        "phases_seen": phases_seen,
        "applied_powers": applied_powers,
        "branch_powers": branch_powers,
        "pre_to_ramp_jumps": pre_to_ramp_jumps,
        "active_ticks": active_ticks,
        "ramp_inc_viols": ramp_inc_viols,
        "ramp_ab_inc_viols": ramp_ab_inc_viols,
        "fallback_ticks": fallback_ticks,
        "fallback_rates_after": fallback_rates_after,
        "protective_zero_ticks": protective_zero_ticks,
        "ramp_tick": ramp_tick,
        "p_prev_at_ramp": p_prev_at_ramp,
        "p_at_ramp": p_at_ramp,
        "certs": list(collector.certificates) if collector is not None else [],
    }


@pytest.mark.parametrize("planner_cls", [Oed2Planner, B3FrozenPlanner])
@pytest.mark.parametrize("t_init_k", [12.0, 20.0])
def test_p1_cold_starts_12k_20k_zero_phase_skip_both_planners(
    planner_cls: type[Oed2Planner],
    t_init_k: float,
) -> None:
    """Fix #2 + Fix #3: 12 K and 20 K cold starts NEVER jump PRE_ENGAGE -> TERMINAL_RAMP_DOWN."""
    res = _run_short_loop(
        planner_cls=planner_cls,
        t_init_k=t_init_k,
        max_horizon_s=180.0,
        max_ticks_after_ramp=8,
        collect_certs=True,
    )
    assert res["pre_to_ramp_jumps"] == 0
    assert res["active_ticks"] >= 1
    assert res["ramp_tick"] is not None
    assert res["ramp_inc_viols"] == 0
    assert res["ramp_ab_inc_viols"] == 0
    assert res["phases_seen"][:3] == [
        "PRE_ENGAGE",
        "ACTIVE_CONTINUOUS_HEATING",
        "TERMINAL_RAMP_DOWN",
    ]
    py_chain_ok, py_chain_fails = check_trace_chain(res["certs"])
    assert py_chain_ok is True, f"check_trace_chain failed: {py_chain_fails[:5]}"


@pytest.mark.parametrize(
    ("slew_up_w_per_s", "expected_p_prev_w"),
    [
        (0.235, 0.047),  # Astra #15 #2 exact boundary below 0.05 W
        (0.100, 0.020),  # Astra #15 #1 cold active floor (proves no 0.045 W block!)
    ],
)
def test_p1_ramp_entry_below_0p05w_p047_and_p020_lean_verified(
    slew_up_w_per_s: float,
    expected_p_prev_w: float,
) -> None:
    """Astra #15 #1 & #2: natural `p_prev = 0.047 W` & `0.020 W` commit monotonically without jumping to `0.05 W`."""
    res = _run_short_loop(
        planner_cls=Oed2Planner,
        t_init_k=12.0,
        slew_up_w_per_s=slew_up_w_per_s,
        max_horizon_s=180.0,
        max_ticks_after_ramp=4,
        collect_certs=True,
    )
    assert res["pre_to_ramp_jumps"] == 0
    assert res["active_ticks"] >= 1
    assert res["ramp_tick"] is not None
    assert res["p_prev_at_ramp"] == pytest.approx(expected_p_prev_w, abs=1e-6)
    assert res["p_at_ramp"] is not None
    assert res["p_at_ramp"] <= res["p_prev_at_ramp"] + 1e-12
    assert res["p_at_ramp"] < 0.05
    assert res["ramp_inc_viols"] == 0
    assert res["ramp_ab_inc_viols"] == 0

    # Legitimate 1-tick active interval (`0.020 W` / `0.047 W`) MUST still pass continuity audit!
    cont_1tick = audit_continuous_heating(
        res["applied_powers"],
        lifecycle_events=tuple(res["ctrl"].lifecycle_events),
        branch_powers=res["branch_powers"],
        require_branch_powers=True,
    )
    assert cont_1tick["strictly_continuous_positive"] is True
    assert cont_1tick["verdict"] == "nominal_continuous"
    assert cont_1tick["branch_evidence_complete"] is True

    certs = res["certs"]
    py_chain_ok, py_chain_fails = check_trace_chain(certs)
    assert py_chain_ok is True, f"check_trace_chain failed: {py_chain_fails[:5]}"

    if _has_lean_mathlib():
        lo = max(0, int(res["ramp_tick"]) - 2)
        lean_res = verify_trace_chain_in_lean(
            certs[lo:],
            require_fresh_start=(lo == 0),
            expected=True,
        )
        assert lean_res.passed is True, f"Lean verify_trace_chain_in_lean failed: {lean_res.stderr}"


def test_p1_horizon_release_under_tight_horizon() -> None:
    """Astra #15 #4: tight `max_horizon_s = 1365 s` releases V3 veto cleanly and settles all 6 phases."""
    res = _run_short_loop(
        planner_cls=Oed2Planner,
        t_init_k=30.0,
        max_horizon_s=1365.0,
        max_ticks_after_ramp=None,
        collect_certs=True,
    )
    ctrl: Oed2Planner = res["ctrl"]
    assert ctrl._ramp_horizon_release_count >= 1
    assert ctrl._ramp_veto_count == 0
    assert res["phases_seen"] == [
        "PRE_ENGAGE",
        "ACTIVE_CONTINUOUS_HEATING",
        "TERMINAL_RAMP_DOWN",
        "ZERO_LOAD_COOLDOWN_SETTLE",
        "BASE_SETTLED",
        "RUN_COMPLETE",
    ]
    assert res["pre_to_ramp_jumps"] == 0
    assert res["ramp_inc_viols"] == 0
    assert res["ramp_ab_inc_viols"] == 0

    witness: SettlementWitness | None = res["final_action"].settlement_witness
    assert witness is not None and witness.settled is True

    lc_raw = tuple(ctrl.lifecycle_events)
    cont = audit_continuous_heating(
        res["applied_powers"],
        lifecycle_events=lc_raw,
        branch_powers=res["branch_powers"],
    )
    assert cont["verdict"] == "nominal_continuous"
    assert cont["strictly_continuous_positive"] is True

    lc_dict = {
        "engage_s": next((t for t, ev in lc_raw if ev == "ACTIVE_CONTINUOUS_HEATING"), None),
        "ramp_begin_s": next((t for t, ev in lc_raw if ev == "TERMINAL_RAMP_DOWN"), None),
        "zero_confirmed_s": next((t for t, ev in lc_raw if ev == "ZERO_LOAD_COOLDOWN_SETTLE"), None),
        "base_settled_s": next((t for t, ev in lc_raw if ev == "BASE_SETTLED"), None),
        "stop_time_s": next((t for t, ev in lc_raw if ev == "RUN_COMPLETE"), float(res["state"].now_s)),
        "phases_seen": tuple(res["phases_seen"]),
        "trip_count": 0,
    }
    val_ok, val_reason, _ = validate_settlement_witness(
        witness,
        config=res["cfg"],
        planner_config=ctrl._planner_cfg,
        noise_config=ctrl.estimator.noise,
        ledger=res["ledger"],
        applied_powers=res["applied_powers"],
        branch_powers=res["branch_powers"],
        lifecycle_events=lc_dict,
        belief=ctrl.belief(),
        total_time_s=float(res["state"].now_s),
        require_tail_binding=True,
    )
    assert val_ok is True, f"validate_settlement_witness failed: {val_reason}"

    py_chain_ok, py_chain_fails = check_trace_chain(res["certs"])
    assert py_chain_ok is True, f"check_trace_chain failed: {py_chain_fails[:5]}"
    py_nom_ok, py_nom_fails = check_nominal_descent(res["certs"])
    assert py_nom_ok is True, f"check_nominal_descent failed: {py_nom_fails[:5]}"


def test_f2_evaluator_rejects_pre_engage_to_terminal_ramp_skip() -> None:
    """Track 8 F2: `evaluate_belief_against_truth` rejects `PRE_ENGAGE -> TERMINAL_RAMP_DOWN` with 0 active ticks."""
    sc = _make_dev_scenario("dev_01_nominal", 1001, 12.0)
    cfg = PlantConfig(t_init_k=12.0, max_horizon_s=180.0)
    res = _run_short_loop(
        planner_cls=Oed2Planner,
        t_init_k=12.0,
        max_horizon_s=180.0,
        max_ticks_after_ramp=8,
        collect_certs=False,
    )
    truth = res["plant"].truth_for_evaluator()
    belief = res["ctrl"].belief()

    forged_lifecycle = {
        "phases_seen": [
            "PRE_ENGAGE",
            "TERMINAL_RAMP_DOWN",
            "ZERO_LOAD_COOLDOWN_SETTLE",
            "BASE_SETTLED",
            "RUN_COMPLETE",
        ],
        "engage_time_s": None,
        "ramp_begin_s": 6.8,
        "zero_confirmed_s": 126.8,
        "base_settled_s": 1015.4,
        "stop_time_s": float(res["state"].now_s),
        "trip_count": 0,
        "trip_time_s": None,
        "uses_6phase_lifecycle": True,
    }
    outcome = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="synthetic_f2_probe",
        total_time_s=float(res["state"].now_s),
        belief=belief,
        truth=truth,
        ledger=res["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=res["applied_powers"],
        branch_powers=res["branch_powers"],
        lifecycle_events=forged_lifecycle,
        required_protocol_profile="continuous_six_phase",
    )
    pa = outcome.extra["protocol_adherence"]
    assert "illegal_pre_engage_to_terminal_ramp_skip" in pa["violations"]
    assert pa["continuity_passed"] is False
    assert pa["passed"] is False
    assert "protocol_adherence_failed" in outcome.extra["certification_failures"]
    assert outcome.succeeded is False


def test_p1_deadline_bursts_1_3_rescue_and_8_protective_zero_continuity_failure() -> None:
    """Fix #4 + Astra #15 #3/#4/#5:
    - 1-tick & 3-tick pre-commit bursts zero `_cmd_rate_w_per_s`, stay strictly positive,
      preserve `ramp_inc == 0` / `abInc == 0`, and 1-tick burst passes Lean `safeFallbackPowerRat`;
    - 8-tick pre-commit burst drives `ACTIVE` to `0.0 W` (`protective_zero`) and fails
      `audit_continuous_heating` explicitly with `premature_zero_violation`.
    """
    # 1-tick pre-commit deadline miss at t = 20.0 s on 30 K dev_01 (where P_active ~ 2.0 W)
    clk1 = _ExactTickBurstClock(trigger_now_s=20.0, burst_len=1, miss_s=0.35)
    res1 = _run_short_loop(
        planner_cls=Oed2Planner,
        t_init_k=30.0,
        max_horizon_s=180.0,
        max_ticks_after_ramp=8,
        clock=clk1,
        collect_certs=True,
    )
    assert len(res1["fallback_ticks"]) == 1
    assert res1["fallback_rates_after"] == [0.0]
    assert res1["protective_zero_ticks"] == 0
    assert res1["ramp_inc_viols"] == 0
    assert res1["ramp_ab_inc_viols"] == 0
    cont1 = audit_continuous_heating(
        res1["applied_powers"],
        lifecycle_events=tuple(res1["ctrl"].lifecycle_events),
        branch_powers=res1["branch_powers"],
    )
    assert cont1["verdict"] == "nominal_continuous"
    assert cont1["strictly_continuous_positive"] is True

    py_chain_ok, py_chain_fails = check_trace_chain(res1["certs"])
    assert py_chain_ok is True, f"1-tick fallback check_trace_chain failed: {py_chain_fails[:5]}"
    if _has_lean_mathlib():
        fb_tick = res1["fallback_ticks"][0]
        lo = max(0, fb_tick - 2)
        hi = min(len(res1["certs"]), fb_tick + 5)
        lean_fb = verify_trace_chain_in_lean(
            res1["certs"][lo:hi],
            require_fresh_start=(lo == 0),
            expected=True,
        )
        assert lean_fb.passed is True, f"Lean Fix #4 fallback check failed: {lean_fb.stderr}"

    # 3-tick consecutive pre-commit deadline misses (-1.20 W drop, still > 0 W)
    clk3 = _ExactTickBurstClock(trigger_now_s=20.0, burst_len=3, miss_s=0.35)
    res3 = _run_short_loop(
        planner_cls=Oed2Planner,
        t_init_k=30.0,
        max_horizon_s=180.0,
        max_ticks_after_ramp=8,
        clock=clk3,
        collect_certs=False,
    )
    assert len(res3["fallback_ticks"]) == 3
    assert res3["fallback_rates_after"] == [0.0, 0.0, 0.0]
    assert res3["protective_zero_ticks"] == 0
    assert res3["ramp_inc_viols"] == 0
    assert res3["ramp_ab_inc_viols"] == 0
    cont3 = audit_continuous_heating(
        res3["applied_powers"],
        lifecycle_events=tuple(res3["ctrl"].lifecycle_events),
        branch_powers=res3["branch_powers"],
    )
    assert cont3["verdict"] == "nominal_continuous"
    assert cont3["strictly_continuous_positive"] is True

    # 8-tick consecutive pre-commit deadline misses (-3.20 W drop -> hits 0 W protective zero in ACTIVE!)
    clk8 = _ExactTickBurstClock(trigger_now_s=20.0, burst_len=8, miss_s=0.35)
    res8 = _run_short_loop(
        planner_cls=Oed2Planner,
        t_init_k=30.0,
        max_horizon_s=180.0,
        max_ticks_after_ramp=8,
        clock=clk8,
        collect_certs=False,
    )
    assert len(res8["fallback_ticks"]) == 8
    assert res8["protective_zero_ticks"] >= 1
    assert res8["ramp_inc_viols"] == 0
    assert res8["ramp_ab_inc_viols"] == 0
    cont8 = audit_continuous_heating(
        res8["applied_powers"],
        lifecycle_events=tuple(res8["ctrl"].lifecycle_events),
        branch_powers=res8["branch_powers"],
    )
    assert cont8["verdict"] == "premature_zero_violation"
    assert cont8["strictly_continuous_positive"] is False
    assert cont8["zero_drop_count"] >= 1
    assert cont8["branch_zero_count"] >= 1


def test_f2_astra23_zero_length_active_and_three_phase_skip_bypasses_rejected() -> None:
    """Astra #23 P1 + `thr_q66etc8hw7` 3 bypasses: reject `ramp_begin_s == engage_s`, empty active
    interval, and all phase-skip sequences even when `engage_s`/`engage_time_s` is populated."""
    res = _run_short_loop(
        planner_cls=Oed2Planner,
        t_init_k=30.0,
        max_horizon_s=1365.0,
        max_ticks_after_ramp=None,
        collect_certs=False,
    )
    ctrl: Oed2Planner = res["ctrl"]
    sc = _make_dev_scenario("dev_01_nominal", 1001, 30.0)
    truth = res["plant"].truth_for_evaluator()
    belief = ctrl.belief()
    lc_raw = tuple(ctrl.lifecycle_events)
    t_eng = next(t for t, ev in lc_raw if ev == "ACTIVE_CONTINUOUS_HEATING")
    t_ramp = next(t for t, ev in lc_raw if ev == "TERMINAL_RAMP_DOWN")
    t_zero = next(t for t, ev in lc_raw if ev == "ZERO_LOAD_COOLDOWN_SETTLE")
    t_settled = next(t for t, ev in lc_raw if ev == "BASE_SETTLED")
    assert t_eng < t_ramp

    # 1. Direct audit_continuous_heating MUST reject `ramp == engage` (no fabricated singleton!)
    aud_eq = audit_continuous_heating(
        res["applied_powers"],
        lifecycle_events=[(t_eng, "ACTIVE_CONTINUOUS_HEATING"), (t_eng, "TERMINAL_RAMP_DOWN")],
        branch_powers=res["branch_powers"],
        require_branch_powers=True,
    )
    assert aud_eq["strictly_continuous_positive"] is False
    assert aud_eq["verdict"] == "insufficient_evidence"
    assert aud_eq["engaged"] is False

    # 2. Evaluator MUST reject Astra #23 (`ramp_begin_s == engage_s` and `engage == ramp`) +
    #    all 3 `thr_q66etc8hw7` phase-skip bypasses!
    base_lc = {
        "phases_seen": list(res["phases_seen"]),
        "engage_time_s": t_eng,
        "ramp_begin_s": t_ramp,
        "zero_confirmed_s": t_zero,
        "base_settled_s": t_settled,
        "stop_time_s": float(res["state"].now_s),
        "trip_count": 0,
        "trip_time_s": None,
        "uses_6phase_lifecycle": True,
    }
    cases = [
        ("astra23_ramp_eq_engage", {**base_lc, "ramp_begin_s": t_eng}),
        ("astra23_engage_eq_ramp", {**base_lc, "engage_time_s": t_ramp}),
        (
            "bypass_i_ramp_first_with_engage_s",
            {
                **base_lc,
                "phases_seen": [
                    "TERMINAL_RAMP_DOWN",
                    "ZERO_LOAD_COOLDOWN_SETTLE",
                    "BASE_SETTLED",
                    "RUN_COMPLETE",
                ],
                "engage_time_s": None,
                "engage_s": 0.0,
            },
        ),
        (
            "bypass_ii_warmup_gap_with_engage_time_s",
            {
                **base_lc,
                "phases_seen": [
                    "PRE_ENGAGE",
                    "WARMUP",
                    "TERMINAL_RAMP_DOWN",
                    "ZERO_LOAD_COOLDOWN_SETTLE",
                    "BASE_SETTLED",
                    "RUN_COMPLETE",
                ],
                "engage_time_s": 0.0,
            },
        ),
        (
            "bypass_iii_pre_to_zero_load_skip",
            {
                **base_lc,
                "phases_seen": [
                    "PRE_ENGAGE",
                    "ZERO_LOAD_COOLDOWN_SETTLE",
                    "BASE_SETTLED",
                    "RUN_COMPLETE",
                ],
                "engage_time_s": None,
                "ramp_begin_s": None,
            },
        ),
    ]
    for label, forged_lc in cases:
        outcome = evaluate_belief_against_truth(
            scenario=sc,
            config=res["cfg"],
            method="B3_oed2",
            stopping_status="target_reached",
            stopping_reason=f"f2_{label}",
            total_time_s=float(res["state"].now_s),
            belief=belief,
            truth=truth,
            ledger=res["ledger"],
            latencies_ms=[1.0],
            deadline_miss_count=0,
            fallback_count=0,
            wall_time_s=0.1,
            applied_powers=res["applied_powers"],
            branch_powers=res["branch_powers"],
            lifecycle_events=forged_lc,
            settlement_witness=res["final_action"].settlement_witness,
            planner_config=ctrl._planner_cfg,
            noise_config=ctrl.estimator.noise,
            required_protocol_profile="continuous_six_phase",
        )
        pa = outcome.extra["protocol_adherence"]
        assert pa["continuity_passed"] is False, label
        assert pa["passed"] is False, label
        assert "illegal_pre_engage_to_terminal_ramp_skip" in pa["violations"], label
        assert "protocol_adherence_failed" in outcome.extra["certification_failures"], label
        assert outcome.succeeded is False, label


def test_p1_v3_veto_fails_closed_on_nan_obs_cool_rate() -> None:
    """P2 #1: non-finite `obs_cool_rate` (NaN) MUST trigger the V3 braking veto fail-closed."""
    from formal.adaptive_oed.contracts import PlantState

    cfg = PlantConfig(t_init_k=30.0, max_horizon_s=5000.0)
    ctrl = Oed2Planner(planner_config=PlannerConfig(), clock_fn=lambda: 0.0)
    ctrl.reset(cfg)
    ctrl._emitted_active_tick = True
    belief = ctrl.belief()
    cov = ctrl.estimator.posterior_cov

    st_veto = PlantState(
        now_s=100.0,
        last_applied_power_w=0.20,
        power_a_w=0.10,
        power_b_w=0.10,
        t2_latest_k=6.0,  # > t_guard (4.8 K) and <= 6.2 K (would affirm without veto!)
        t1_latest_k=50.0,
        tf_top_latest_k=6.1,
        tf_mid_latest_k=6.05,
        tf_bot_latest_k=6.02,
        t_screen_latest_k=82.0,
        heater_temp_est_k=6.5,
        done=False,
    )
    should_ramp, _best_r = ctrl._evaluate_terminal_ramp_onset(
        state=st_veto,
        design_belief=belief,
        design_cov=cov,
        obs_cool_rate=float("nan"),
    )
    assert should_ramp is False
    assert ctrl._ramp_veto_count == 1
    assert ctrl._ramp_horizon_release_count == 0

    # Under tight remaining horizon, horizon release still fires cleanly without NaN propagation
    st_tight = replace(st_veto, now_s=4900.0)
    should_ramp_tight, best_r_tight = ctrl._evaluate_terminal_ramp_onset(
        state=st_tight,
        design_belief=belief,
        design_cov=cov,
        obs_cool_rate=float("nan"),
    )
    assert math.isfinite(best_r_tight)
    assert should_ramp_tight is True
    assert ctrl._ramp_horizon_release_count == 1
