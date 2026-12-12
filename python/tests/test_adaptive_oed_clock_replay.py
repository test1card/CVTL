"""Regression and adversarial tests for Follow-Up PR B2 (`RecordedClock` & `TickClockWitness`).

Covers all GPT-6.3 Astra Consultation #17 §1 requirements:
- All 3 planner clock branches preserved (`t_post_infer_s`, `t_budget_check_s`, `t_post_plan_s`)
- Strict separation of `deadline_fallback_triggered`, `deferred_for_budget`, and external
  `controller_wall_deadline_exceeded`
- All 4 Astra #17 prototype defect closures:
    D1. First tick 120 ms budget spike -> actual `replan`, `had_prior_decision=False`, `deferred=False`
    D2. Subsequent tick 250 ms budget spike -> `hold`, `deferred=True`, `deadline_fallback_triggered=False`
    D3. Wrong/swapped `stage_labels`, forged `now_s=-333`, tampered config/publication digests -> fail closed
    D4. Extra unused trailing witness & missing witness -> fail closed
- Live multi-phase deadline-injected replay (`0` mismatches with `RecordedClock`, `> 0` without)
  on both `Oed2Planner` and `B3FrozenPlanner`, plus active-phase fallback-to-zero nominal descent failure
- Full Red-Team battery T1–T6 (including real live T6 `5c-hard` trust-boundary demonstration with
  `external_wall_clock_authenticity == "unverified_offline"`).
"""

from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "python" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.baselines import audit_continuous_heating
from formal.adaptive_oed.certify_trace import (
    build_step_certificate,
    check_step_certificate,
)
from formal.adaptive_oed.clock_witness import (
    EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE,
    ClockWitnessError,
    RecordedClock,
    TickClockWitness,
    compute_clock_config_digest,
    compute_tick_publication_digest,
    validate_clock_witnesses,
)
from formal.adaptive_oed.contracts import PlantConfig
from formal.adaptive_oed.evaluator import (
    _coerce_input_event_for_replay,
    _coerce_plant_state_for_replay,
    _execute_closed_loop_core,
    run_closed_loop,
    verify_closed_loop_decisions_by_replay,
)
from formal.adaptive_oed.planner import B3FrozenPlanner, Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import make_benchmark_scenarios


class _ScriptedStageClock:
    """Deterministic synthetic monotonic clock that injects stage delays on scripted ticks.

    `schedule` maps `tick_index -> {call_ordinal_in_tick: extra_delay_s}` where call ordinal
    0=`t_start`, 1=`t_post_infer`, 2=`t_budget_check`, 3=`t_post_plan`, last=`t_end`.
    """

    def __init__(self, schedule: dict[int, dict[int, float]], base_t: float = 1000.0) -> None:
        self._schedule = schedule
        self._t = float(base_t)
        self._tick = -1
        self._call_in_tick = 0

    def next_tick(self) -> None:
        self._tick += 1
        self._call_in_tick = 0
        self._t += 0.001

    def __call__(self) -> float:
        idx = self._call_in_tick
        self._call_in_tick += 1
        extra = self._schedule.get(self._tick, {}).get(idx, 0.0)
        self._t += 0.0002 + float(extra)
        return float(self._t)


def _run_scripted_closed_loop(
    *,
    schedule: dict[int, dict[int, float]],
    max_horizon_s: float = 30.0,
    t_init_k: float = 30.0,
    planner_cls: type[Oed2Planner] = Oed2Planner,
    planner_cfg: PlannerConfig | None = None,
) -> tuple[PlantConfig, list[dict[str, Any]], list[dict[str, Any]], Oed2Planner, Any]:
    sc = replace(
        make_benchmark_scenarios()[0],
        scenario_id="dev_01_clock_test",
        seed=1001,
        screen_init_k=88.0,
    )
    cfg = PlantConfig(dt_control_s=0.2, t_init_k=t_init_k, max_horizon_s=max_horizon_s)
    clk = _ScriptedStageClock(schedule)

    class _SteppingWrapper(planner_cls):  # type: ignore[valid-type, misc]
        def step(self, state: Any, new_events: Any, ledger: Any) -> Any:
            clk.next_tick()
            return super().step(state, new_events, ledger)

    ctrl = _SteppingWrapper(planner_config=planner_cfg, clock_fn=clk)
    outcome, trace, _ledger, _truth, _lat, _wall = _execute_closed_loop_core(
        sc,
        cfg,
        ctrl,
        record_trace=True,
    )
    return cfg, trace, list(ctrl.trace), ctrl, outcome


# ---------------------------------------------------------------------------
# Astra Consultation #17 — Four Prototype Defect Closure Tests
# ---------------------------------------------------------------------------


def test_astra17_defect1_first_tick_120ms_budget_spike_replans_and_matches_witness() -> None:
    """Astra #17 D1: 120 ms budget spike on tick 0 (`_last_decision_t2_k is None`) MUST replan,
    report `had_prior_decision=False`, `deferred_for_budget=False`, and pass audit + replay.
    """
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(
        schedule={0: {2: 0.120}},  # tick 0, call #2 = t_budget_check (+120 ms > 99 ms)
        max_horizon_s=3.0,
    )
    dr0 = dec[0]
    cw0 = dr0["clock_witness"]
    assert dr0["decision_kind"] == "replan"
    assert dr0["replanned"] is True
    assert dr0["fallback_used"] is False
    assert dr0["deadline_fallback_triggered"] is False
    assert dr0["deferred_for_budget"] is False
    assert cw0["had_prior_decision"] is False
    assert cw0["deferred_for_budget"] is False
    assert cw0["deadline_fallback_triggered"] is False
    assert cw0["stage_labels"] == [
        "t_start",
        "t_post_infer",
        "t_budget_check",
        "t_post_plan",
        "t_end",
    ]
    assert cw0["t_budget_check_s"] > cw0["t_post_infer_s"] + 0.100

    res = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res["passed"] is True
    assert res["mismatches"] == []
    assert res["clock_replay_used"] is True
    assert res["clock_witness_audit"]["structural_valid"] is True
    assert res["external_wall_clock_authenticity"] == EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE


def test_astra17_defect2_subsequent_tick_250ms_budget_spike_holds_separating_three_flags() -> None:
    """Astra #17 D2: 250 ms spike at `t_budget_check` on tick > 0 triggers `defer_for_budget=True`
    -> `HOLD` (NOT fallback!), keeping `deadline_fallback_triggered=False`, `deferred_for_budget=True`,
    `t_post_plan_s=None`, and preserving external `controller_wall_deadline_exceeded` separately.
    """
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(
        schedule={5: {2: 0.250}},  # tick 5 (>0), call #2 = t_budget_check (+250 ms > 180 ms)
        max_horizon_s=3.0,
    )
    dr5 = dec[5]
    cw5 = dr5["clock_witness"]
    assert dr5["decision_kind"] == "hold"
    assert dr5["replanned"] is False
    assert dr5["fallback_used"] is False
    assert dr5["deadline_fallback_triggered"] is False
    assert dr5["deferred_for_budget"] is True
    assert cw5["had_prior_decision"] is True
    assert cw5["deferred_for_budget"] is True
    assert cw5["deadline_fallback_triggered"] is False
    assert cw5["t_post_plan_s"] is None
    assert cw5["stage_labels"] == ["t_start", "t_post_infer", "t_budget_check", "t_end"]
    assert (cw5["t_end_monotonic_s"] - cw5["t_start_monotonic_s"]) * 1000.0 > 240.0
    # External wall-clock field is explicitly present and independent of internal fallback flag
    assert "controller_wall_deadline_exceeded" in trace[5]
    assert trace[5]["deadline_fallback_triggered"] is False
    assert trace[5]["deferred_for_budget"] is True

    res = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res["passed"] is True
    assert res["mismatches"] == []
    assert res["clock_witness_audit"]["structural_valid"] is True
    assert res["clock_witness_audit"]["defer_count"] == 1
    assert res["clock_witness_audit"]["fallback_count"] == 0


def test_astra17_defect3_rejects_wrong_stage_labels_forged_now_s_and_bad_digests() -> None:
    """Astra #17 D3: wrong stage labels, forged `now_s=-333`, bad digests, or forged authenticity
    MUST fail closed immediately in both `validate_clock_witnesses` and `RecordedClock` replay.
    """
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)

    # (a) Forged now_s = -333.0
    tr_now = copy.deepcopy(trace)
    dr_now = copy.deepcopy(dec)
    tr_now[2]["clock_witness"]["now_s"] = -333.0
    dr_now[2]["clock_witness"]["now_s"] = -333.0
    res_now = verify_closed_loop_decisions_by_replay(
        tr_now, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dr_now
    )
    assert res_now["passed"] is False
    reasons_now = {str(m.get("reason", "")) for m in res_now["mismatches"]}
    assert "witness_now_s_mismatch" in reasons_now
    assert any("tick_now_s_mismatch" in r for r in reasons_now)

    # (b) Wrong / swapped stage_labels
    tr_lbl = copy.deepcopy(trace)
    dr_lbl = copy.deepcopy(dec)
    tr_lbl[0]["clock_witness"]["stage_labels"] = [
        "t_start",
        "t_budget_check",
        "t_post_infer",
        "t_post_plan",
        "t_end",
    ]
    dr_lbl[0]["clock_witness"]["stage_labels"] = list(tr_lbl[0]["clock_witness"]["stage_labels"])
    res_lbl = verify_closed_loop_decisions_by_replay(
        tr_lbl, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dr_lbl
    )
    assert res_lbl["passed"] is False
    assert any("stage_labels_mismatch" in str(m.get("reason", "")) for m in res_lbl["mismatches"])

    # (c) Tampered config_digest and publication_digest
    tr_dig = copy.deepcopy(trace)
    dr_dig = copy.deepcopy(dec)
    tr_dig[1]["clock_witness"]["config_digest"] = "0" * 64
    tr_dig[2]["clock_witness"]["publication_digest"] = "f" * 64
    dr_dig[1]["clock_witness"]["config_digest"] = "0" * 64
    dr_dig[2]["clock_witness"]["publication_digest"] = "f" * 64
    res_dig = verify_closed_loop_decisions_by_replay(
        tr_dig, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dr_dig
    )
    assert res_dig["passed"] is False
    reasons_dig = {str(m.get("reason", "")) for m in res_dig["mismatches"]}
    assert "witness_config_digest_mismatch" in reasons_dig
    assert "witness_publication_digest_mismatch" in reasons_dig

    # (d) Forged authenticity claim ("verified")
    tr_auth = copy.deepcopy(trace)
    tr_auth[0]["clock_witness"]["external_wall_clock_authenticity"] = "verified"
    res_auth = verify_closed_loop_decisions_by_replay(
        tr_auth, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dec
    )
    assert res_auth["passed"] is False
    assert any(
        "invalid_external_wall_clock_authenticity" in str(m.get("reason", ""))
        for m in res_auth["mismatches"]
    )


def test_astra17_defect4_rejects_extra_trailing_and_missing_witnesses() -> None:
    """Astra #17 D4: an extra unused trailing witness OR a missing witness MUST fail closed."""
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)
    witnesses = [copy.deepcopy(row["clock_witness"]) for row in trace]

    # Extra trailing witness (len = N + 1)
    extra = copy.deepcopy(witnesses[-1])
    extra["tick_index"] = len(witnesses)
    extra["now_s"] = float(extra["now_s"]) + 0.2
    extra["t_start_monotonic_s"] = float(extra["t_end_monotonic_s"]) + 0.001
    extra["t_post_infer_s"] = None
    extra["t_budget_check_s"] = None
    extra["t_post_plan_s"] = None
    extra["t_end_monotonic_s"] = float(extra["t_start_monotonic_s"]) + 0.001
    extra["stage_labels"] = ["t_start", "t_end"]
    extra["clock_call_count"] = 2
    extra["deadline_fallback_triggered"] = False
    extra["deferred_for_budget"] = False

    res_extra = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        clock_witnesses=[*witnesses, extra],
    )
    assert res_extra["passed"] is False
    reasons_extra = {str(m.get("reason", "")) for m in res_extra["mismatches"]}
    assert "clock_witness_count_mismatch" in reasons_extra
    assert any("unused_trailing_clock_witnesses" in r for r in reasons_extra)

    # Missing last witness (len = N - 1)
    res_short = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        clock_witnesses=witnesses[:-1],
    )
    assert res_short["passed"] is False
    reasons_short = {str(m.get("reason", "")) for m in res_short["mismatches"]}
    assert "clock_witness_count_mismatch" in reasons_short
    assert any("clock_witness_exhausted" in r for r in reasons_short)


# ---------------------------------------------------------------------------
# Live Multi-Phase Deadline-Injected Replay + Active Protective-Zero Check
# ---------------------------------------------------------------------------


def test_live_multiphase_deadline_and_defer_replay_zero_mismatches_and_active_zero_fails_nominal() -> None:
    """Live closed-loop run with injected post-plan deadline miss, budget deferral, and post-infer
    deadline misses:
    - Replay WITHOUT RecordedClock (`use_recorded_clock=False`) diverges (`mismatches > 0`).
    - Replay WITH RecordedClock (`use_recorded_clock=True`) achieves `0 / N` mismatches.
    - Active-phase fallback driving power to `0 W` STILL fails nominal continuity audit.
    """
    # Tick 49 (~9.8s, ACTIVE): post-plan 250 ms -> fallback (drives small active power -> 0 W!)
    # Tick 79 (~15.8s, ACTIVE): budget check 120 ms -> defer_for_budget (hold!)
    schedule = {
        49: {3: 0.250},
        79: {2: 0.120},
    }
    # Find the ramp entry after both active-phase injections, then trigger a
    # post-infer miss on the next tick, when the ramp is already committed.
    _, _, reference, _, _ = _run_scripted_closed_loop(
        schedule=schedule,
        max_horizon_s=35.0,
        t_init_k=30.0,
    )
    ramp_start = next(
        i for i, decision in enumerate(reference)
        if decision["lifecycle_phase"] == "TERMINAL_RAMP_DOWN"
    )
    ramp_fallback_tick = ramp_start + 1
    schedule[ramp_fallback_tick] = {1: 0.240}
    cfg, trace, dec, ctrl, _ = _run_scripted_closed_loop(
        schedule=schedule,
        max_horizon_s=35.0,
        t_init_k=30.0,
    )
    assert dec[49]["lifecycle_phase"] == "ACTIVE_CONTINUOUS_HEATING"
    assert dec[49]["decision_kind"] == "fallback"
    assert dec[49]["deadline_fallback_triggered"] is True
    assert dec[49]["power_w"] == 0.0
    assert dec[79]["lifecycle_phase"] == "ACTIVE_CONTINUOUS_HEATING"
    assert dec[79]["deferred_for_budget"] is True
    assert dec[79]["decision_kind"] == "hold"
    assert dec[ramp_start - 1]["lifecycle_phase"] == "ACTIVE_CONTINUOUS_HEATING"
    assert dec[ramp_start]["decision_kind"] == "terminal_ramp"
    assert dec[ramp_fallback_tick]["lifecycle_phase"] == "TERMINAL_RAMP_DOWN"
    assert dec[ramp_fallback_tick]["decision_kind"] == "fallback"
    assert dec[ramp_fallback_tick]["deadline_fallback_triggered"] is True

    # Without RecordedClock -> diverges!
    res_no_clk = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=False,
    )
    assert res_no_clk["passed"] is False
    assert len(res_no_clk["mismatches"]) > 0
    assert res_no_clk["clock_replay_used"] is False

    # With RecordedClock -> 0 mismatches!
    res_rec = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res_rec["passed"] is True
    assert res_rec["mismatches"] == []
    assert res_rec["ticks_replayed"] == len(trace)
    assert res_rec["clock_replay_used"] is True
    assert res_rec["clock_witness_audit"]["structural_valid"] is True
    assert res_rec["clock_witness_audit"]["fallback_count"] == 2
    assert res_rec["clock_witness_audit"]["defer_count"] == 1
    assert res_rec["external_wall_clock_authenticity"] == EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE

    # Verify Astra #17 invariant UNCONDITIONALLY: active-phase fallback to 0 W STILL fails nominal continuity!
    applied = [(float(r["now_s"]), float(r["state"]["last_applied_power_w"])) for r in trace]
    branches = [
        (
            float(r["now_s"]),
            float(r["state"]["power_a_w"]),
            float(r["state"]["power_b_w"]),
        )
        for r in trace
    ]
    aud = audit_continuous_heating(
        applied,
        lifecycle_events=ctrl.lifecycle_events,
        branch_powers=branches,
    )
    assert aud["strictly_continuous_positive"] is False


def test_b3_frozen_planner_inherits_recorded_clock_replay_parity() -> None:
    """`B3FrozenPlanner` inherits `step()` identically and replays with `0` mismatches."""
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(
        schedule={10: {2: 0.130}, 20: {1: 0.220}},
        max_horizon_s=8.0,
        planner_cls=B3FrozenPlanner,
    )
    res = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda c: B3FrozenPlanner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res["passed"] is True
    assert res["mismatches"] == []
    assert res["clock_replay_used"] is True
    assert res["clock_witness_audit"]["fallback_count"] == 1
    assert res["clock_witness_audit"]["defer_count"] == 1


# ---------------------------------------------------------------------------
# Red-Team Tampering Battery T1–T6
# ---------------------------------------------------------------------------


def test_red_team_t1_t2_t3_t4_tampering_caught() -> None:
    """T1 candidate cost tamper, T2 fallback power tamper (+ StepCertificate), T3 5c-naive
    forged fallback without spike, and T4 intra-/cross-tick clock regressions are 100% caught.
    """
    cfg, trace, dec, ctrl, _ = _run_scripted_closed_loop(
        schedule={49: {3: 0.250}},
        max_horizon_s=12.0,
        t_init_k=30.0,
    )

    # T1: Perturb evaluated_candidates[0].objective_j by +0.01 on tick 0
    d_t1 = copy.deepcopy(dec)
    cands0 = [dict(c) for c in d_t1[0]["evaluated_candidates"]]
    cands0[0]["objective_j"] = float(cands0[0]["objective_j"]) + 0.01
    d_t1[0]["evaluated_candidates"] = tuple(cands0)
    r_t1 = verify_closed_loop_decisions_by_replay(
        trace, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=d_t1
    )
    assert r_t1["passed"] is False
    assert any("evaluated_candidates[0].objective_j" in str(m["field"]) for m in r_t1["mismatches"])

    # T2: Perturb fallback power_w by +0.05 W at tick 49 -> caught by BOTH replay & StepCertificate
    t_t2 = copy.deepcopy(trace)
    d_t2 = copy.deepcopy(dec)
    t_t2[49]["action"]["power_w"] = float(t_t2[49]["action"]["power_w"]) + 0.05
    d_t2[49]["power_w"] = float(d_t2[49]["power_w"]) + 0.05
    r_t2 = verify_closed_loop_decisions_by_replay(
        t_t2, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=d_t2
    )
    assert r_t2["passed"] is False
    assert any("power_w" in str(m["field"]) for m in r_t2["mismatches"])

    st49 = _coerce_plant_state_for_replay(t_t2[49]["state"])
    from formal.adaptive_oed.contracts import ControlAction

    tampered_act = ControlAction(
        power_w=float(t_t2[49]["action"]["power_w"]),
        mode=t_t2[49]["action"]["mode"],
        reason="tampered_fallback",
        menu_id="deadline_fallback",
        no_reversal_capped=False,
        fallback_used=True,
        actuator_mode="TRACK",
        lifecycle_phase=t_t2[49]["action"]["lifecycle_phase"],
    )
    cert = build_step_certificate(
        state=st49,
        config=cfg,
        action=tampered_act,
        belief=ctrl.belief(),
        events=[_coerce_input_event_for_replay(e) for e in t_t2[49]["raw_events"]],
        decision_record=d_t2[49],
        step_index=49,
    )
    cert_res = check_step_certificate(cert)
    assert cert_res.passed is False

    # T3 (5c-naive): Forge fallback_used=True at tick 0 without a clock spike
    d_t3 = copy.deepcopy(dec)
    d_t3[0]["fallback_used"] = True
    d_t3[0]["decision_kind"] = "fallback"
    r_t3 = verify_closed_loop_decisions_by_replay(
        trace, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=d_t3
    )
    assert r_t3["passed"] is False
    assert any(
        m.get("reason") == "decision_record_fallback_mismatch_with_clock_witness"
        for m in r_t3["mismatches"]
    )

    # T4: Intra-tick clock regression (t_post_plan_s < t_start_monotonic_s)
    t_t4 = copy.deepcopy(trace)
    t_t4[49]["clock_witness"]["t_post_plan_s"] = (
        float(t_t4[49]["clock_witness"]["t_start_monotonic_s"]) - 0.05
    )
    r_t4 = verify_closed_loop_decisions_by_replay(
        t_t4, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dec
    )
    assert r_t4["passed"] is False
    assert any(m.get("reason") == "intra_tick_clock_regression" for m in r_t4["mismatches"])

    # T4b: Cross-tick clock regression (tick 1 t_start < tick 0 t_end)
    t_t4b = copy.deepcopy(trace)
    t_t4b[1]["clock_witness"]["t_start_monotonic_s"] = (
        float(t_t4b[0]["clock_witness"]["t_end_monotonic_s"]) - 0.5
    )
    r_t4b = verify_closed_loop_decisions_by_replay(
        t_t4b, cfg, lambda c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dec
    )
    assert r_t4b["passed"] is False
    assert any(m.get("reason") == "cross_tick_clock_regression" for m in r_t4b["mismatches"])


def test_red_team_t5_storm_diagnostics_and_t6_5c_hard_honest_trust_boundary() -> None:
    """T5 (`5c-storm`): 5 consecutive fallbacks trigger operational policy diagnostic warning.
    T6 (`5c-hard`, REAL live experiment): replacing 1 ordinary pre-engagement 0 W decision in a
    120-tick prefix with a self-consistent +250 ms fallback preserves every physical state and raw
    event, passes deterministic replay AND rate diagnostics (< 1%), while explicitly reporting
    `external_wall_clock_authenticity == "unverified_offline"`.
    """
    # T5: 5 consecutive self-consistent fallbacks (ticks 10..14)
    cfg5, tr5, dec5, _, _ = _run_scripted_closed_loop(
        schedule={k: {1: 0.250} for k in range(10, 15)},
        max_horizon_s=5.0,
        t_init_k=30.0,
    )
    res_t5_diag = verify_closed_loop_decisions_by_replay(
        tr5,
        cfg5,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec5,
        max_consecutive_fallbacks=3,
        enforce_policy_diagnostics=False,
    )
    assert res_t5_diag["passed"] is True  # deterministic consequence given clock IS valid
    assert res_t5_diag["clock_witness_audit"]["policy_diagnostics_ok"] is False
    assert any(
        w["reason"] == "consecutive_fallbacks_exceeded"
        for w in res_t5_diag["clock_witness_audit"]["policy_diagnostic_warnings"]
    )
    assert res_t5_diag["external_wall_clock_authenticity"] == EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE

    res_t5_enf = verify_closed_loop_decisions_by_replay(
        tr5,
        cfg5,
        lambda c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec5,
        max_consecutive_fallbacks=3,
        enforce_policy_diagnostics=True,
    )
    assert res_t5_enf["passed"] is False

    # T6 (5c-hard — REAL 120-tick experiment per Astra #17):
    # Compare clean 120-tick prefix vs 1 self-consistent +250 ms post-infer fallback at pre-engage tick 10
    _cfg6_clean, tr6_clean, _dec6_clean, _, _ = _run_scripted_closed_loop(
        schedule={},
        max_horizon_s=24.0,  # 120 ticks at dt=0.2 s
        t_init_k=297.0,
        planner_cfg=PlannerConfig(engagement_mode="190K"),
    )
    cfg6_forge, tr6_forge, dec6_forge, _, _ = _run_scripted_closed_loop(
        schedule={10: {1: 0.250}},  # single pre-engage 0 W fallback -> 1/120 = 0.833% < 1%
        max_horizon_s=24.0,
        t_init_k=297.0,
        planner_cfg=PlannerConfig(engagement_mode="190K"),
    )
    assert len(tr6_clean) == len(tr6_forge) >= 120
    # Every physical state and raw event is identical because pre-engage fallback still outputs 0.0 W
    for r_c, r_f in zip(tr6_clean, tr6_forge):
        assert r_c["state"] == r_f["state"]
        assert r_c["raw_events"] == r_f["raw_events"]
    assert dec6_forge[10]["decision_kind"] == "fallback"
    assert dec6_forge[10]["power_w"] == 0.0

    # Deterministic replay AND rate diagnostics PASS, and authenticity is explicitly unverified_offline!
    res_t6 = verify_closed_loop_decisions_by_replay(
        tr6_forge,
        cfg6_forge,
        lambda c: Oed2Planner(planner_config=PlannerConfig(engagement_mode="190K"), clock_fn=lambda: 0.0),
        decision_records=dec6_forge,
        max_fallback_rate=0.01,
        max_consecutive_fallbacks=3,
        enforce_policy_diagnostics=True,
    )
    assert res_t6["passed"] is True
    assert res_t6["mismatches"] == []
    assert res_t6["clock_witness_audit"]["structural_valid"] is True
    assert res_t6["clock_witness_audit"]["policy_diagnostics_ok"] is True
    assert res_t6["clock_witness_audit"]["fallback_rate"] < 0.01
    assert res_t6["external_wall_clock_authenticity"] == EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE


def test_recorded_clock_forbids_unstaged_call_and_validates_standalone() -> None:
    """`RecordedClock.__call__` fails closed; standalone `validate_clock_witnesses` catches
    impossible stage paths (e.g. `t_post_plan` present after `deferred_for_budget`).
    """
    cfg = PlantConfig(dt_control_s=0.2)
    pcfg = PlannerConfig()
    cfg_d = compute_clock_config_digest(cfg, pcfg)
    w_ok = TickClockWitness(
        tick_index=0,
        now_s=0.0,
        config_digest=cfg_d,
        publication_digest="a" * 64,
        t_start_monotonic_s=10.0,
        t_post_infer_s=10.001,
        t_budget_check_s=10.120,
        t_post_plan_s=10.125,  # impossible after defer_for_budget with had_prior_decision=True!
        t_end_monotonic_s=10.126,
        stage_labels=("t_start", "t_post_infer", "t_budget_check", "t_post_plan", "t_end"),
        deadline_budget_ms=180.0,
        defer_budget_frac=0.55,
        had_prior_decision=True,
        deadline_fallback_triggered=False,
        deferred_for_budget=True,
        clock_call_count=5,
    )
    clk = RecordedClock([w_ok])
    with pytest.raises(ClockWitnessError, match="forbids unstaged calls"):
        clk()

    aud = validate_clock_witnesses(
        [w_ok],
        expected_deadline_budget_ms=180.0,
        expected_tick_count=1,
        expected_now_s_seq=[0.0],
        expected_config_digest=cfg_d,
        expected_publication_digests=["a" * 64],
    )
    assert aud["structural_valid"] is False
    assert any(
        f["reason"] == "post_plan_present_after_budget_deferral" for f in aud["structural_failures"]
    )


# ---------------------------------------------------------------------------
# Red-Team Audit Closures (P1-1, P1-2, P2-1, P2-2, P2-3)
# ---------------------------------------------------------------------------


def test_redteam_p1_1_trace_level_timing_and_clock_metadata_tampering_rejected() -> None:
    """P1-1: `verify_closed_loop_decisions_by_replay` enforces exact parity on trace-level
    `deadline_fallback_triggered`, `deferred_for_budget`, `clock_witness`,
    `controller_wall_deadline_exceeded`, and finite `tick_ms`.
    """
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)
    clean_witnesses = [copy.deepcopy(dr["clock_witness"]) for dr in dec]

    # Positive control
    res_ok = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res_ok["passed"] is True
    assert res_ok["mismatches"] == []

    # 1. Flip trace[1]["deadline_fallback_triggered"]
    tr_fb = copy.deepcopy(trace)
    tr_fb[1]["deadline_fallback_triggered"] = not bool(tr_fb[1]["deadline_fallback_triggered"])
    r_fb = verify_closed_loop_decisions_by_replay(
        tr_fb, cfg, lambda _c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dec
    )
    assert r_fb["passed"] is False
    assert any(m["field"] == "trace.deadline_fallback_triggered" for m in r_fb["mismatches"])

    # 2. Flip trace[1]["deferred_for_budget"]
    tr_def = copy.deepcopy(trace)
    tr_def[1]["deferred_for_budget"] = not bool(tr_def[1]["deferred_for_budget"])
    r_def = verify_closed_loop_decisions_by_replay(
        tr_def, cfg, lambda _c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dec
    )
    assert r_def["passed"] is False
    assert any(m["field"] == "trace.deferred_for_budget" for m in r_def["mismatches"])

    # 3. Tamper trace[1]["clock_witness"] while passing clean explicit clock_witnesses
    tr_cw = copy.deepcopy(trace)
    tr_cw[1]["clock_witness"]["t_end_monotonic_s"] += 0.05
    r_cw = verify_closed_loop_decisions_by_replay(
        tr_cw,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        clock_witnesses=clean_witnesses,
    )
    assert r_cw["passed"] is False
    assert any(m["field"] == "trace.clock_witness" for m in r_cw["mismatches"])

    # 4. Flip trace[1]["controller_wall_deadline_exceeded"]
    tr_wall = copy.deepcopy(trace)
    tr_wall[1]["controller_wall_deadline_exceeded"] = not bool(
        tr_wall[1]["controller_wall_deadline_exceeded"]
    )
    r_wall = verify_closed_loop_decisions_by_replay(
        tr_wall, cfg, lambda _c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dec
    )
    assert r_wall["passed"] is False
    assert any(
        m["field"] == "trace.controller_wall_deadline_exceeded" for m in r_wall["mismatches"]
    )

    # 5. Non-finite trace[1]["tick_ms"]
    tr_nan = copy.deepcopy(trace)
    tr_nan[1]["tick_ms"] = float("nan")
    r_nan = verify_closed_loop_decisions_by_replay(
        tr_nan, cfg, lambda _c: Oed2Planner(clock_fn=lambda: 0.0), decision_records=dec
    )
    assert r_nan["passed"] is False
    assert any(m["field"] == "trace.tick_ms" for m in r_nan["mismatches"])


def test_redteam_p1_2_decision_record_clock_witness_and_tick_ms_parity() -> None:
    """P1-2: (a) `decision_records[i]["clock_witness"]` must match validated `raw_witnesses[i]`
    even when `use_recorded_clock=False`; (b) `decision_records[i]["tick_ms"]` must match replayed
    value within `1e-6` when `clock_replay_used=True`.
    """
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)
    clean_witnesses = [copy.deepcopy(dr["clock_witness"]) for dr in dec]

    # (a) use_recorded_clock=False, tamper decision_records[1]["clock_witness"]
    dec_cw = copy.deepcopy(dec)
    dec_cw[1]["clock_witness"]["t_end_monotonic_s"] += 0.0123
    r_no_clk = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec_cw,
        clock_witnesses=clean_witnesses,
        use_recorded_clock=False,
    )
    assert r_no_clk["clock_replay_used"] is False
    assert r_no_clk["passed"] is False
    assert any(m["field"] == "decision_record.clock_witness" for m in r_no_clk["mismatches"])

    # (b) use_recorded_clock=True, tamper decision_records[1]["tick_ms"]
    dec_ms = copy.deepcopy(dec)
    dec_ms[1]["tick_ms"] = float(dec_ms[1]["tick_ms"]) + 5.0
    r_ms = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec_ms,
        use_recorded_clock=True,
    )
    assert r_ms["clock_replay_used"] is True
    assert r_ms["passed"] is False
    assert any(
        m["field"] == "decision_record.tick_ms"
        and m.get("reason") == "recorded_clock_tick_ms_mismatch"
        for m in r_ms["mismatches"]
    )


def test_redteam_p2_1_validate_clock_witnesses_lengths_tick0_prior_and_dr_flags() -> None:
    """P2-1: standalone `validate_clock_witnesses` checks exact sequence lengths, forbids
    `had_prior_decision=True` on tick 0, and cross-checks `deferred_for_budget` and
    `deadline_fallback_triggered` against `decision_records`.
    """
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)
    pcfg = PlannerConfig()
    cfg_d = compute_clock_config_digest(cfg, pcfg)
    witnesses = [copy.deepcopy(dr["clock_witness"]) for dr in dec]
    now_seq = [float(r["now_s"]) for r in trace]
    pub_seq = [str(w["publication_digest"]) for w in witnesses]
    assert len(witnesses) >= 4

    # 1. Truncated expected_now_s_seq, expected_publication_digests, and decision_records
    aud_len = validate_clock_witnesses(
        witnesses,
        expected_deadline_budget_ms=180.0,
        expected_now_s_seq=now_seq[:-1],
        expected_config_digest=cfg_d,
        expected_publication_digests=pub_seq[:-1],
        decision_records=dec[:-1],
    )
    assert aud_len["structural_valid"] is False
    reasons = {f["reason"] for f in aud_len["structural_failures"]}
    assert "expected_now_s_seq_length_mismatch" in reasons
    assert "expected_publication_digests_length_mismatch" in reasons
    assert "decision_records_length_mismatch" in reasons

    # 2. had_prior_decision=True on tick 0 forbidden
    w_t0 = copy.deepcopy(witnesses)
    w_t0[0]["had_prior_decision"] = True
    aud_t0 = validate_clock_witnesses(
        w_t0,
        expected_deadline_budget_ms=180.0,
        expected_now_s_seq=now_seq,
        expected_config_digest=cfg_d,
        expected_publication_digests=pub_seq,
    )
    assert aud_t0["structural_valid"] is False
    assert any(
        f["reason"] == "had_prior_decision_true_on_first_tick"
        for f in aud_t0["structural_failures"]
    )

    # 3. decision_records["deferred_for_budget"] and ["deadline_fallback_triggered"] cross-checked
    dec_bad = copy.deepcopy(dec)
    dec_bad[1]["deferred_for_budget"] = not bool(dec_bad[1]["deferred_for_budget"])
    dec_bad[2]["deadline_fallback_triggered"] = not bool(
        dec_bad[2]["deadline_fallback_triggered"]
    )
    aud_dr = validate_clock_witnesses(
        witnesses,
        expected_deadline_budget_ms=180.0,
        expected_now_s_seq=now_seq,
        expected_config_digest=cfg_d,
        expected_publication_digests=pub_seq,
        decision_records=dec_bad,
    )
    assert aud_dr["structural_valid"] is False
    dr_reasons = {f["reason"] for f in aud_dr["structural_failures"]}
    assert "decision_record_deferred_for_budget_mismatch" in dr_reasons
    assert "decision_record_deadline_fallback_triggered_mismatch" in dr_reasons


def test_redteam_p2_2_full_state_and_branch_config_digests() -> None:
    """P2-2: `compute_tick_publication_digest` binds full `PlantState` fields and
    `compute_clock_config_digest` binds `PlannerConfig` branching thresholds/mode.
    """
    cfg, trace, _dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=1.0)
    st0 = _coerce_plant_state_for_replay(trace[0]["state"])
    evs0 = [_coerce_input_event_for_replay(e) for e in trace[0]["raw_events"]]

    base_pub = compute_tick_publication_digest(
        tick_index=0, state=st0, new_events=evs0, ledger_unique_count=len(evs0)
    )
    for field_name, alt_val in (
        ("heater_temp_est_k", float(st0.heater_temp_est_k) + 1.5),
        ("done", not bool(st0.done)),
        ("t1_latest_k", float(st0.t1_latest_k or 50.0) + 2.0),
        ("tf_top_latest_k", float(st0.tf_top_latest_k or 30.0) + 0.5),
        ("tf_mid_latest_k", float(st0.tf_mid_latest_k or 30.0) + 0.5),
        ("tf_bot_latest_k", float(st0.tf_bot_latest_k or 30.0) + 0.5),
        ("t_screen_latest_k", float(st0.t_screen_latest_k or 88.0) + 3.0),
        ("virtual_body_t_k", 19.5),
        ("energy_delivered_j", float(st0.energy_delivered_j) + 10.0),
    ):
        alt_st = replace(st0, **{field_name: alt_val})
        alt_pub = compute_tick_publication_digest(
            tick_index=0, state=alt_st, new_events=evs0, ledger_unique_count=len(evs0)
        )
        assert alt_pub != base_pub, f"publication digest ignored state.{field_name}"

    base_pcfg = PlannerConfig()
    base_cfg_d = compute_clock_config_digest(cfg, base_pcfg)
    for pfield, pval in (
        ("cold_replan_t2_k", base_pcfg.cold_replan_t2_k + 2.0),
        ("cold_brake_entry_k", base_pcfg.cold_brake_entry_k + 2.0),
        ("engagement_mode", "190K"),
    ):
        alt_pcfg = replace(base_pcfg, **{pfield: pval})
        assert (
            compute_clock_config_digest(cfg, alt_pcfg) != base_cfg_d
        ), f"config digest ignored PlannerConfig.{pfield}"


def test_redteam_p2_3_custom_planner_deadline_aligns_external_wall_deadline() -> None:
    """P2-3: custom `PlannerConfig(deadline_ms=50.0)` aligns external `external_deadline_ms` and
    `controller_wall_deadline_exceeded` in `_execute_closed_loop_core` and replay verification.
    """
    custom_pcfg = PlannerConfig(deadline_ms=50.0)
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(
        schedule={},
        max_horizon_s=2.0,
        planner_cfg=custom_pcfg,
    )
    assert len(trace) >= 3
    for row in trace:
        assert row["external_deadline_ms"] == pytest.approx(50.0)
        assert row["controller_wall_deadline_exceeded"] is (float(row["tick_ms"]) > 50.0)

    res_ok = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        lambda _c: Oed2Planner(planner_config=custom_pcfg, clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res_ok["passed"] is True
    assert res_ok["mismatches"] == []

    # If external_deadline_ms is removed, replay still uses custom_pcfg.deadline_ms (50.0) and
    # catches a false wall-deadline flag at tick_ms = 60.0 (> 50.0, < 180.0)!
    tr_bad = copy.deepcopy(trace)
    del tr_bad[1]["external_deadline_ms"]
    tr_bad[1]["tick_ms"] = 60.0
    tr_bad[1]["controller_wall_deadline_exceeded"] = False
    res_bad = verify_closed_loop_decisions_by_replay(
        tr_bad,
        cfg,
        lambda _c: Oed2Planner(planner_config=custom_pcfg, clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res_bad["passed"] is False
    assert any(
        m["field"] == "trace.controller_wall_deadline_exceeded" for m in res_bad["mismatches"]
    )


def test_redteam_p2_3_external_deadline_ms_constant_and_bound_to_expected() -> None:
    """P2-3 hardening (A4): `trace[i]["external_deadline_ms"]` must stay constant across ticks
    and match `exp_deadline_ms` unless an explicit `expected_external_deadline_ms` override is
    supplied (so tampering `external_deadline_ms=999.0` cannot hide a slow `tick_ms`).
    """
    cfg, trace, dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)

    # 1. Single-tick tamper to hide a 250 ms external wall-deadline exceedance -> REJECTED!
    tr_one = copy.deepcopy(trace)
    tr_one[2]["external_deadline_ms"] = 999.0
    tr_one[2]["tick_ms"] = 250.0
    tr_one[2]["controller_wall_deadline_exceeded"] = False
    res_one = verify_closed_loop_decisions_by_replay(
        tr_one,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res_one["passed"] is False
    reasons_one = {str(m.get("reason", m.get("field"))) for m in res_one["mismatches"]}
    assert "non_constant_external_deadline_ms" in reasons_one
    assert "external_deadline_ms_mismatch" in reasons_one
    assert any(
        m["field"] == "trace.controller_wall_deadline_exceeded" for m in res_one["mismatches"]
    )

    # 2. Uniform tamper across all ticks without explicit expected override -> REJECTED!
    tr_all = copy.deepcopy(trace)
    for row in tr_all:
        row["external_deadline_ms"] = 120.0
        row["controller_wall_deadline_exceeded"] = bool(float(row["tick_ms"]) > 120.0)
    res_all_rej = verify_closed_loop_decisions_by_replay(
        tr_all,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
    )
    assert res_all_rej["passed"] is False
    assert any(m.get("reason") == "external_deadline_ms_mismatch" for m in res_all_rej["mismatches"])

    # 3. Same trace WITH explicit expected_external_deadline_ms=120.0 -> PASSES cleanly!
    res_all_ok = verify_closed_loop_decisions_by_replay(
        tr_all,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=dec,
        use_recorded_clock=True,
        expected_external_deadline_ms=120.0,
    )
    assert res_all_ok["passed"] is True
    assert res_all_ok["mismatches"] == []


def test_codex_p2_1_typed_tick_clock_witness_rejects_nan_and_bad_types() -> None:
    """PR #32 review P2-1: typed `TickClockWitness` instances passed directly into
    `validate_clock_witnesses` must undergo the exact same finite/strict-type validation as
    dict inputs (no bypass on `NaN` or bool-as-int fields).
    """
    _, _, dec, _, _ = _run_scripted_closed_loop(schedule={}, max_horizon_s=1.0)
    typed_list = [TickClockWitness.from_dict(d["clock_witness"]) for d in dec]
    assert len(typed_list) >= 2

    exp_dl = float(typed_list[0].deadline_budget_ms)

    # Mutate typed witness with NaN fields (matching review repro) -> structural_valid MUST be False
    bad_nan = list(typed_list)
    bad_nan[1] = replace(
        bad_nan[1],
        now_s=float("nan"),
        t_post_infer_s=float("nan"),
        deadline_budget_ms=float("nan"),
    )
    aud_nan = validate_clock_witnesses(
        bad_nan,
        expected_deadline_budget_ms=exp_dl,
        expected_tick_count=len(bad_nan),
    )
    assert aud_nan["structural_valid"] is False
    assert aud_nan["structural_failures"]

    # Mutate typed witness with bool where strict int is required -> MUST also fail (no coercion!)
    bad_bool = list(typed_list)
    bad_bool[1] = replace(bad_bool[1], tick_index=True)  # type: ignore[arg-type]
    aud_bool = validate_clock_witnesses(
        bad_bool,
        expected_deadline_budget_ms=exp_dl,
        expected_tick_count=len(bad_bool),
    )
    assert aud_bool["structural_valid"] is False
    assert aud_bool["structural_failures"]


def test_codex_p2_2_deterministic_trace_ignores_monotonic_clock_offsets() -> None:
    """PR #32 review P2-2: two identical runs with different live monotonic clock offsets/jitter
    must produce identical `deterministic_trace()` while retaining full `clock_witness` in `trace`.
    """
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=2.0, target_sd_w=0.25)

    def _make_offset_clock(offset_s: float, step_s: float) -> Any:
        t = [offset_s]

        def _clk() -> float:
            val = t[0]
            t[0] += step_s
            return val

        return _clk

    p1 = Oed2Planner(clock_fn=_make_offset_clock(10.0, 0.0005))
    p2 = Oed2Planner(clock_fn=_make_offset_clock(5000.0, 0.0012))
    run_closed_loop(scenario, cfg, p1, record_trace=False)
    run_closed_loop(scenario, cfg, p2, record_trace=False)

    assert len(p1.trace) >= 3 and len(p1.trace) == len(p2.trace)
    # Full trace preserves distinct raw monotonic timestamps in `clock_witness`
    assert p1.trace[0]["clock_witness"]["t_start_monotonic_s"] != pytest.approx(
        p2.trace[0]["clock_witness"]["t_start_monotonic_s"]
    )
    # `deterministic_trace()` strips `tick_ms` and raw `clock_witness` so runs compare equal
    dt1 = p1.deterministic_trace()
    dt2 = p2.deterministic_trace()
    assert dt1 == dt2
    assert all("tick_ms" not in r and "clock_witness" not in r for r in dt1)


def test_codex_p2_3_explicit_deadline_ms_200_preserved_for_oed2_planner() -> None:
    """PR #32 review P2-3: explicitly passing `deadline_ms=200.0` (equal to `DEFAULT_DEADLINE_MS`)
    to `run_closed_loop` must be preserved verbatim even when `Oed2Planner` has internal `180 ms`,
    while omitting `deadline_ms` (`None`) inherits the planner's `180 ms` budget.
    """
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=1.2, target_sd_w=0.25)

    p_explicit = Oed2Planner(clock_fn=lambda: 0.0)
    _, tr_explicit = run_closed_loop(
        scenario, cfg, p_explicit, record_trace=True, deadline_ms=200.0
    )
    assert len(tr_explicit) >= 3
    for row in tr_explicit:
        assert row["external_deadline_ms"] == pytest.approx(200.0)
    # Replay passes when matching expected_external_deadline_ms=200.0
    res_200 = verify_closed_loop_decisions_by_replay(
        tr_explicit,
        cfg,
        lambda _c: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=list(p_explicit.trace),
        use_recorded_clock=True,
        expected_external_deadline_ms=200.0,
    )
    assert res_200["passed"] is True

    # Omitting deadline_ms inherits Oed2Planner's internal 180.0 ms deadline
    p_default = Oed2Planner(clock_fn=lambda: 0.0)
    _, tr_default = run_closed_loop(scenario, cfg, p_default, record_trace=True)
    for row in tr_default:
        assert row["external_deadline_ms"] == pytest.approx(180.0)
