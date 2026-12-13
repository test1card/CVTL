"""Stage Review 3 Phase 2 counterexamples on open synthetic data."""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.contracts import (
    DEFAULT_OFF_READBACK_TOL_W,
    DEFAULT_SIM_ZERO_POWER_TOL_W,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    validate_external_actuator_permission,
    verify_dual_branch_off,
)
from formal.adaptive_oed.evaluator import (
    serialize_control_action,
    serialize_input_event,
    serialize_plant_state,
    validate_settlement_witness,
    verify_closed_loop_decisions_by_replay,
    verify_release_by_replay,
)
from formal.adaptive_oed.inference import (
    IDX_LN_G20,
    NoiseModelConfig,
    _CausalWindowBuilder,
    _make_belief_snapshot,
    _ols_trend_and_weights,
)
from formal.adaptive_oed.planner import (
    Oed2Planner,
    PlannerConfig,
    apply_physical_guards,
)
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import replay_trace
from test_adaptive_oed_replay_provenance import (
    _record_short_nominal_trace,
    _run_estimator,
)


def _nominal():
    return next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")


@pytest.mark.parametrize("tick", [34, 35, 52])
@pytest.mark.parametrize(
    ("mode", "tripped"), [("UNKNOWN", None), ("TRIP", True), ("HOLD", False), ("TRACK", None), ("TRACK", True)]
)
def test_external_status_interrupts_engage_replan_and_hold(tick, mode, tripped):
    cfg = PlantConfig()
    plant = CoupledCryoPlant(_nominal(), cfg)
    ledger = ObservationLedger()
    controller = Oed2Planner(clock_fn=lambda: 0.0)
    controller.reset(cfg)
    state = plant.state()
    for _ in range(tick):
        action = controller.step(state, ledger.ingest(plant.observe(), state.now_s), ledger)
        state = plant.advance(action.power_w, actuator_mode=action.actuator_mode)
    events = ledger.ingest(plant.observe(), state.now_s)
    frozen = deepcopy(controller)
    state = replace(state, actuator_mode=mode, tripped=tripped)
    permission = validate_external_actuator_permission(state)
    assert not permission.heat_allowed and not permission.nominal_completion_allowed
    for action in (
        controller.step(state, events, ledger),
        frozen._deadline_fallback(
            state, frozen.belief(), cfg.dt_control_s, 0.0, ledger, 0.0,
            (state.now_s - cfg.dt_control_s, state.now_s),
        ),
    ):
        assert action.power_w == 0.0
        assert action.mode == "stop" and action.actuator_mode == "TRIP"
        assert action.lifecycle_phase != "ACTIVE_CONTINUOUS_HEATING"
        assert action.stopping_decision.status == "incomplete"
        assert action.settlement_witness is None or not action.settlement_witness.settled
    healthy = plant.advance(0.0)
    assert controller.step(healthy, [], ledger).power_w == 0.0


def _plateau(t2_k, *, off=True, fixture=True):
    cfg = PlantConfig()
    controller = Oed2Planner(clock_fn=lambda: 0.0)
    controller.reset(cfg)
    ledger = ObservationLedger()
    state = replace(CoupledCryoPlant(_nominal(), cfg).state(), now_s=600.0, t2_latest_k=t2_k)
    controller._lifecycle_phase = "ZERO_LOAD_COOLDOWN_SETTLE"
    controller._emitted_active_tick = True
    controller._zero_load_start_s = 0.0
    values = {"T2": t2_k, "T1": 43.0, "T_screen": 82.0}
    if fixture:
        values["Tf_top"] = t2_k + 0.05
    if off:
        values.update(P_a=1e-5, P_b=-1e-5)
    events = ledger.ingest(
        [
            InputEvent(ch, i, float(i), float(i), 0.0, val, "W" if ch.startswith("P_") else "K")
            for i in range(601)
            for ch, val in values.items()
        ],
        state.now_s,
    )
    controller._ingest_lifecycle_samples(state, events)
    return cfg, controller, state, ledger


def test_planner_and_evaluator_require_cold_domain_fixture_and_off():
    cfg, controller, state, ledger = _plateau(3.2)
    belief = controller.belief()
    healthy = controller._evaluate_zero_load_settlement(state, belief, ledger)
    assert healthy.settled and healthy.t_min_initial_k == pytest.approx(3.2)
    off = verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=600.0, max_gap_s=2.0, block_s=300.0)
    assert off.confirmed and len(off.branch_a) == len(off.branch_b) == 601
    assert DEFAULT_SIM_ZERO_POWER_TOL_W == 1e-6
    assert DEFAULT_OFF_READBACK_TOL_W == 1e-3
    assert abs(off.branch_a[-1].value) == abs(off.branch_b[-1].value) == 1e-5

    phases = [
        "PRE_ENGAGE", "ACTIVE_CONTINUOUS_HEATING", "TERMINAL_RAMP_DOWN",
        "ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED", "RUN_COMPLETE",
    ]
    clock = [i / 5 for i in range(3002)]
    tail = {
        "config": cfg,
        "belief": replace(belief, now_s=600.0),
        "applied_powers": [(t, 0.0) for t in clock],
        "branch_powers": [(t, 0.0, 0.0) for t in clock],
        "total_time_s": clock[-1],
        "lifecycle_events": {
            "zero_confirmed_s": 0.0, "base_settled_s": 600.0, "stop_time_s": clock[-1],
            "uses_6phase_lifecycle": True, "phases_seen": phases,
        },
        "require_tail_binding": True,
    }
    assert validate_settlement_witness(healthy, ledger=ledger, **tail) == (False, "UNVERIFIED", None)
    # The final controller tick polls the same conversions on the 1 Hz ADC grid.
    ledger.ingest(list(ledger.latest_by_channel().values()), now_s=clock[-1])
    assert validate_settlement_witness(healthy, ledger=ledger, **tail)[0]

    for t2, has_off, has_fixture, planner_reason, evaluator_reason in (
        (90.0, False, True, "dual_branch_off_unconfirmed", "outside_cold_domain"),
        (90.0, True, True, "outside_cold_domain", "outside_cold_domain"),
        (3.2, False, True, "dual_branch_off_unconfirmed", "dual_branch_off_unconfirmed"),
        (3.2, True, False, "tf_top", "tf_top"),
    ):
        _, bad_controller, bad_state, bad_ledger = _plateau(t2, off=has_off, fixture=has_fixture)
        observed = bad_controller._evaluate_zero_load_settlement(bad_state, belief, bad_ledger)
        assert not observed.settled and planner_reason in observed.reason
        claim = replace(healthy, t_min_initial_k=t2, t_raw_min_k=t2)
        bad_ledger.ingest(list(bad_ledger.latest_by_channel().values()), now_s=clock[-1])
        accepted, reason, _ = validate_settlement_witness(claim, ledger=bad_ledger, **tail)
        assert not accepted and evaluator_reason in reason

    inhibited = controller._evaluate_zero_load_settlement(
        replace(state, actuator_mode="UNKNOWN", tripped=None), belief, ledger,
    )
    assert not inhibited.settled


@pytest.mark.parametrize(("mode", "tripped"), [("UNKNOWN", None), ("TRIP", True), ("HOLD", False)])
def test_external_status_invalidates_existing_settlement_at_completion(mode, tripped):
    _, controller, state, ledger = _plateau(3.2)
    witness = controller._evaluate_zero_load_settlement(state, controller.belief(), ledger)
    assert witness.settled
    controller._lifecycle_phase = "BASE_SETTLED"
    controller._settlement_witness = witness
    action = controller.step(replace(state, now_s=600.2, actuator_mode=mode, tripped=tripped), [], ledger)
    assert action.power_w == 0.0
    assert action.stopping_decision.status == "incomplete"
    assert action.settlement_witness is not None and not action.settlement_witness.settled


@pytest.mark.parametrize(("fault", "reason"), [
    ("applied", "applied_power_not_off_at_completion"),
    ("readback", "dual_branch_off_unconfirmed_at_completion:branch_off_readback_exceeds_tol:P_b"),
])
def test_off_contradiction_after_base_settled_revokes_completion(fault, reason):
    cfg, controller, state, ledger = _plateau(3.2)
    settled = controller.step(state, [], ledger)
    assert settled.lifecycle_phase == "BASE_SETTLED"
    assert settled.settlement_witness is not None and settled.settlement_witness.settled
    assert controller.settlement_belief is not None

    now = state.now_s + cfg.dt_control_s
    state = replace(state, now_s=now)
    new_events = []
    if fault == "applied":
        state = replace(state, last_applied_power_w=0.020)
    else:
        new_events = ledger.ingest([InputEvent("P_b", 601, now, now, 0.0, 0.020, "W")], now)
    action = controller.step(state, new_events, ledger)
    assert action.power_w == 0.0
    assert action.stopping_decision.status == "incomplete"
    assert action.stopping_decision.reason == reason
    assert action.settlement_witness is not None and not action.settlement_witness.settled
    assert controller._frozen_descent_belief is None
    assert controller.settlement_belief is None


def test_replay_rejects_empty_broken_clock_and_contradictory_actions():
    cfg = PlantConfig()
    plant = CoupledCryoPlant(_nominal(), cfg)
    controller = Oed2Planner(clock_fn=lambda: 0.0)
    controller.reset(cfg)
    ledger = ObservationLedger()
    trace = []
    state = plant.state()
    for i in range(36):
        raw = plant.observe()
        action = controller.step(state, ledger.ingest(raw, state.now_s), ledger)
        trace.append({
            "tick_index": i, "now_s": state.now_s, "state": serialize_plant_state(state),
            "raw_events": [serialize_input_event(ev) for ev in raw], "action": serialize_control_action(action),
            "clock_witness": controller.last_decision_record["clock_witness"],
        })
        state = plant.advance(action.power_w, actuator_mode=action.actuator_mode)
    assert replay_trace(trace, cfg).passed

    invalid_clock = deepcopy(trace)
    invalid_clock[1]["state"]["now_s"] = math.nan
    repeats_clock = deepcopy(trace)
    repeats_clock[1]["state"]["now_s"] = repeats_clock[1]["now_s"] = 0.0
    bad_witness = deepcopy(trace)
    bad_witness[1]["clock_witness"]["t_end_monotonic_s"] = math.nan
    contradictory = deepcopy(trace)
    contradictory[34]["action"].update(power_w=0.020, actuator_mode="TRIP", settled=True)
    for invalid in ([], invalid_clock, repeats_clock, bad_witness, contradictory):
        report = replay_trace(invalid, cfg)
        assert not report.passed and report.mismatches
        strict = verify_closed_loop_decisions_by_replay(
            trace=invalid, config=cfg, controller_factory=lambda _: Oed2Planner(clock_fn=lambda: 0.0),
        )
        assert not strict["passed"]
    assert "contradictory_settlement" in replay_trace(contradictory, cfg).mismatches[0]["diffs"]
    for field, value, reason in (
        ("power_w", 10**400, "invalid_recorded_power_w"),
        ("window_duration_s", "invalid", "invalid_recorded_window_duration_s"),
    ):
        malformed = deepcopy(trace)
        tick = next(i for i, row in enumerate(trace) if row["action"][field] is not None)
        malformed[tick]["action"][field] = value
        report = replay_trace(malformed, cfg)
        assert not report.passed
        assert report.mismatches[0]["diffs"][field]["reason"] == reason
        strict = verify_closed_loop_decisions_by_replay(
            trace=malformed, config=cfg, controller_factory=lambda _: Oed2Planner(clock_fn=lambda: 0.0),
        )
        assert not strict["passed"]
        assert any(item["tick_index"] == tick and item["field"] == field for item in strict["mismatches"])


def test_release_recomputes_net_contact_flux_and_assembly():
    trace = _record_short_nominal_trace()
    estimator = _run_estimator(trace)
    measured = estimator.snapshot()
    args = (trace["ledger"], trace["applied_powers"], trace["config"])
    assert verify_release_by_replay(*args, measured)["passed"]
    for field, value, flag in (
        ("net_latest_mean_w", 9999.0, "net_match"),
        ("qc_latest_mean_w", -9999.0, "contact_flux_match"),
        ("param_post_mean", (777.0,) * len(measured.param_post_mean), "assembly_params_match"),
        ("param_post_sd", (777.0,) * len(measured.param_post_sd), "assembly_params_match"),
    ):
        receipt = verify_release_by_replay(*args, replace(measured, **{field: value}))
        assert not receipt["passed"] and not receipt[flag]


def test_single_t2_conversion_fails_closed_when_stale():
    builder = _CausalWindowBuilder(PlantConfig(ls218_poll_interval_s=0.125), NoiseModelConfig())
    builder.ingest_event(InputEvent("T2", 0, 0.0, 0.0, 0.0, 3.2, "K"))
    builder.advance_clock_s(6.0)
    assert builder.latest_cooling_rate_k_per_s() == 0.0
    builder.advance_clock_s(6.125)
    assert math.isnan(builder.latest_cooling_rate_k_per_s())


def test_elapsed_window_suppresses_ripple_and_keeps_default_cadence_bit_exact():
    def rate(times, values, cadence):
        builder = _CausalWindowBuilder(PlantConfig(ls218_poll_interval_s=cadence), NoiseModelConfig())
        builder._t2_times = list(times)
        builder._t2_vals = list(values)
        builder.advance_clock_s(float(times[-1]))
        return builder.latest_cooling_rate_k_per_s()

    times = np.arange(60) * 0.6
    values = 50.0 - 0.02 * times + 0.035 * np.sin(2.0 * np.pi * 1.2 * times)
    for end in range(8, len(times) + 1):
        a, b = times[:end], values[:end]
        old = float(-_ols_trend_and_weights(a[-8:], b[-8:])[2])
        assert rate(a, b, 0.6).hex() == old.hex()

    t8 = np.arange(35) / 8.0
    peaks = []
    for phase in np.linspace(0.0, 2.0 * np.pi, 721):
        v8 = 0.035 * np.sin(2.0 * np.pi * 1.2 * t8 + phase)
        old = abs(_ols_trend_and_weights(t8[-8:], v8[-8:])[2])
        new = abs(rate(t8, v8, 0.125))
        peaks.append((old, new))
        assert rate(np.repeat(t8, 2), np.repeat(v8, 2), 0.125).hex() == rate(t8, v8, 0.125).hex()
    assert np.max(peaks, axis=0) == pytest.approx((0.039050, 0.002018), abs=1e-6)
    assert rate(t8[:8], v8[:8], 0.125) == 0.0

    # At a true 20 mK/s descent a ripple crest must not trigger the cold reversal clamp.
    cfg = PlantConfig(ls218_poll_interval_s=0.125, slew_down_w_per_s=0.25)
    state = replace(CoupledCryoPlant(_nominal(), cfg).state(), t2_latest_k=10.0, last_applied_power_w=0.2)
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)
    true_descent = 10.0 - 0.020 * t8
    traces = [true_descent + 0.035 * np.sin(2.0 * np.pi * 1.2 * t8 + p) for p in np.linspace(0.0, 2 * np.pi, 721)]
    worst = max(traces, key=lambda v: _ols_trend_and_weights(t8[-8:], v[-8:])[2])
    old_rate = -_ols_trend_and_weights(t8[-8:], worst[-8:])[2]
    new_rate = rate(t8, worst, 0.125)
    old_guard, new_guard = [
        apply_physical_guards(
            0.2, state, planner.belief(), cfg, mode="virtual_body", dt_s=cfg.dt_control_s,
            observed_cooling_rate_k_per_s=value,
        )
        for value in (old_rate, new_rate)
    ]
    assert old_guard.actuator_mode == "TRIP" and old_guard.power_w == 0.0
    assert new_guard.actuator_mode == "TRACK" and new_guard.power_w == pytest.approx(0.2)


def test_contact_sd_includes_measurement_variance_even_at_zero_delta_t():
    estimator = _run_estimator(_record_short_nominal_trace())
    last_window = estimator.windows[-1]
    measured = estimator.snapshot()
    variances = {
        "var_t2_ind_k2": 0.0, "var_tfb_ind_k2": 0.0, "var_t2_ou_k2": 0.0,
        "var_tfb_ou_k2": 0.0, "var_qc_quad_unit_k2": 0.0,
    }

    def snapshot(var_t2, var_tf):
        window = replace(
            last_window, dt_contact_k=0.0, t34_mid_k=20.0, has_fixture_sensor=True,
            **(variances | {"var_t2_ind_k2": var_t2, "var_tfb_ind_k2": var_tf}),
        )
        return _make_belief_snapshot(
            measured.now_s, measured.unique_conversions, estimator.prior, estimator.posterior_mean,
            estimator.posterior_cov, measured.visited_mask, 0.0, False, False, 1.0, 0.0, 0, 0.0,
            window,
        )

    quiet = snapshot(0.0, 0.0)
    noisy = snapshot(2.5e-5, 2.5e-5)
    g20 = math.exp(estimator.posterior_mean[estimator.prior.n_knots + IDX_LN_G20])
    expected_sd = g20 * math.sqrt(5e-5)
    assert quiet.qc_latest_mean_w == noisy.qc_latest_mean_w == 0.0
    assert noisy.qc_latest_sd_w == pytest.approx(expected_sd, rel=1e-12)
    assert noisy.qc_latest_sd_w > quiet.qc_latest_sd_w


def test_applied_curvature_at_turn_on_and_near_active_floor():
    cfg = PlantConfig()
    planner_cfg = PlannerConfig()
    plant = CoupledCryoPlant(_nominal(), cfg)
    ledger = ObservationLedger()
    controller = Oed2Planner(planner_config=planner_cfg, clock_fn=lambda: 0.0)
    controller.reset(cfg)
    state = plant.state()
    powers = [(0.0, 0.0, 0.0)]
    for _ in range(85):
        action = controller.step(state, ledger.ingest(plant.observe(), state.now_s), ledger)
        state = plant.advance(action.power_w, actuator_mode=action.actuator_mode)
        powers.append((state.last_applied_power_w, state.power_a_w, state.power_b_w))
    first = next(values for values in powers if values[0] > 0.0)
    assert first == pytest.approx((0.002, 0.002 * 2 / 3, 0.002 / 3), abs=1e-12)
    cap = planner_cfg.max_power_accel_w_per_s2
    for signal, fraction in zip(np.asarray(powers).T, (1.0, 2 / 3, 1 / 3)):
        assert np.max(abs(np.diff(signal, n=2))) / cfg.dt_control_s**2 <= fraction * cap + 1e-10

    controller._engage_time_s = 0.0
    state = replace(state, now_s=100.0, t2_latest_k=26.9, heater_temp_est_k=27.0)
    floor = controller._p_min_active_w(10.0, 26.9)
    power = [floor + 0.014, floor + 0.010]
    for _ in range(20):
        controller._prev_applied_power_w = power[-2]
        controller._prev_applied_dt_s = cfg.dt_control_s
        state = replace(state, last_applied_power_w=power[-1])
        guard = controller._compute_smooth_command(
            target_power_w=0.0, state=state, live_belief=controller.belief(),
            mode="virtual_body", dt_s=cfg.dt_control_s, obs_cool_rate=0.0,
        )
        assert guard.actuator_mode == "TRACK"
        power.append(guard.power_w)
    assert floor <= power[-1] < floor + 0.004
    assert np.max(abs(np.diff(power, n=2))) / cfg.dt_control_s**2 <= cap + 1e-10
