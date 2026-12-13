"""Open regression checks for the Stage Review 4 phase-one findings."""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed import certify_trace, evaluator
from formal.adaptive_oed import confirmation_dispatcher as dispatcher
from formal.adaptive_oed import sbc_coupled as sbc
from formal.adaptive_oed.baselines import (
    B1FreeCooldownController,
    audit_continuous_heating,
)
from formal.adaptive_oed.contracts import (
    REPLAY_CONFLICT_CHANNELS,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    check_claim_eligibility,
    verify_dual_branch_off,
)
from formal.adaptive_oed.evaluator import (
    _invoke_audit_continuous_heating,
    run_terminal_stationary_shelves_post_freeze,
)
from formal.adaptive_oed.inference import SequentialBayesianEstimator
from formal.adaptive_oed.physics import (
    specific_enthalpy_j_kg,
    temperature_from_specific_enthalpy_k,
)
from formal.adaptive_oed.planner import Oed2Planner
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import (
    replay_trace,
    replay_trace_file,
    save_trace_bundle,
)
from test_adaptive_oed_aba_regressions import (
    _AbaPlantProxy,
    _build_producer_settled_matched_env_bundle,
    _clone_bundle,
)
from test_adaptive_oed_witness_cert_audit import _run_short_certified_trace


def _pr54_primary_power_trace(scale, *, terminal_menu=None, off_tick=1110, resumed_power=False, wait_for_b=False):
    scenario = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")
    complete = terminal_menu is not None
    cfg = PlantConfig(t_init_k=300.0, ls218_poll_interval_s=0.125, dt_control_s=1.0 if complete else 0.2)
    if wait_for_b:
        # A is delivered at 219.987 s, B at 220.007 s, straddling the wait tick.
        cfg = replace(cfg, keithley_poll_interval_s=1.9997)
    plant = CoupledCryoPlant()
    state = plant.reset(replace(scenario, seed=1001), cfg)
    ledger = ObservationLedger()
    trace = []
    pulse_start, ramp_tick, pulse_end = (10, 100, 110) if complete else (100, 1000, 1100)
    stop_tick = off_tick + 10 if complete else 1200
    linear_ramp = terminal_menu in ("b2_preopt_terminal_ramp", "snodgrass_m2_terminal_ramp")
    drive_end = off_tick - 2 if wait_for_b else pulse_end
    for tick in range(stop_tick + 1):
        events = plant.observe()
        accepted = ledger.ingest(events, state.now_s)
        command = 0.0
        if pulse_start < tick < pulse_end:
            command = scale * math.sin(math.pi * (tick - pulse_start) / (pulse_end - pulse_start))**2
            if complete:
                command += 0.002
        if (linear_ramp or wait_for_b) and ramp_tick <= tick < drive_end:
            if tick == ramp_tick:
                ramp_start_w = state.last_applied_power_w
            command = ramp_start_w * (drive_end - tick) / (drive_end - ramp_tick)
        if resumed_power and tick == off_tick - 3:
            command = 0.1
        if tick == stop_tick:
            phase = "RUN_COMPLETE"
        elif complete and tick == stop_tick - 1:
            phase = "BASE_SETTLED"
        elif tick >= off_tick:
            phase = "ZERO_LOAD_COOLDOWN_SETTLE"
        elif tick >= ramp_tick:
            phase = "TERMINAL_RAMP_DOWN"
        elif tick > pulse_start:
            phase = "ACTIVE_CONTINUOUS_HEATING"
        else:
            phase = "PRE_ENGAGE"
        menu = terminal_menu if complete and phase == "TERMINAL_RAMP_DOWN" else "test_only"
        if wait_for_b and tick == off_tick - 1:
            menu = "terminal_ramp_waiting_off"
        trace.append({
            "tick_index": tick, "run_id": "primary-power-control", "now_s": state.now_s,
            "state": evaluator.serialize_plant_state(state),
            "raw_events": [evaluator.serialize_input_event(event) for event in events],
            "new_event_count": len(accepted), "ledger_unique_count": ledger.unique_count,
            "ledger_duplicate_count": ledger.duplicate_count, "ledger_prefix_schema_version": 2,
            "action": {
                "power_w": command, "actuator_mode": "TRACK", "lifecycle_phase": phase,
                "mode": "stop" if tick == stop_tick else "virtual_body",
                "stopping_status": ("target_reached" if complete else "incomplete") if tick == stop_tick else "continue",
                "menu_id": menu,
            },
        })
        if tick < stop_tick:
            state = plant.advance(command, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    trace[0]["trace_metadata"] = {
        "plant_config_sha256": evaluator._sha256_json(asdict(cfg)), "initial_t2_error_bound_k": 0.1,
    }
    return trace, ledger, cfg


@pytest.mark.parametrize(("scale", "energy", "status"), [(1.0, 100, "RUN_INCOMPLETE"), (1.5, 150, "RUN_INCOMPLETE"),
                                                        (0.0, 0, "MISSING_ACTIVE_DESCENT")])
def test_pr54_primary_power_apertures_and_incomplete_stop(scale, energy, status):
    trace, ledger, cfg = _pr54_primary_power_trace(scale)
    proof = evaluator.verify_confirmation_trace(trace, ledger, run_id="primary-power-control", config=cfg)
    assert proof["status"] == status, proof
    assert proof["physical_complete"] is False
    assert proof["elapsed_s"] is None
    # CoupledCryoPlant's joint minimum drive threshold clips the tiny skirts of the pulse.
    assert proof["applied_energy_j"] == pytest.approx(energy, abs=0.003)
    assert proof["stop_s"] == pytest.approx(240.0, abs=1e-10)
    if scale:
        assert proof["measured_ab_energy_j"] == pytest.approx(energy, abs=0.004)
        assert set(proof["branch_measurements"]) == {"P_a", "P_b"}
        for branch in proof["branch_measurements"].values():
            assert abs(branch["residual_j"]) < branch["bound_j"]
            assert branch["energy_zoh_j"] - branch["applied_energy_j"] == pytest.approx(
                branch["aperture_correction_j"] + branch["residual_j"], abs=1e-13,
            )


@pytest.mark.parametrize(("menu", "off_tick"), [
    ("terminal_ramp_R120", 220), ("terminal_ramp_R240", 340), ("terminal_ramp_R320", 420),
    ("b2_preopt_terminal_ramp", 111), ("snodgrass_m2_terminal_ramp", 111),
])
def test_pr54_primary_off_requires_nominal_hermite_end(menu, off_tick):
    trace, ledger, cfg = _pr54_primary_power_trace(1.5, terminal_menu=menu, off_tick=off_tick)
    assert trace[111]["state"]["power_a_w"] == trace[111]["state"]["power_b_w"] == 0.0
    assert verify_dual_branch_off(ledger, t_off_s=110.0, t_end_s=111.0, max_gap_s=2.0, require_continuous=False).confirmed
    proof = evaluator.verify_confirmation_trace(trace, ledger, run_id="primary-power-control", config=cfg)
    assert proof["status"] == "VERIFIED", proof.get("reasons")
    assert proof["off_tick"] == off_tick
    assert proof["off_candidate_since_s"] == trace[110]["now_s"]


@pytest.mark.parametrize("command_w", [0.0, 1e-7])
def test_pr54_primary_off_waits_for_causal_branch_b(command_w):
    trace, ledger, cfg = _pr54_primary_power_trace(1.5, terminal_menu="terminal_ramp_R120", off_tick=221, wait_for_b=True)
    wait = trace[220]
    assert wait["action"]["menu_id"] == "terminal_ramp_waiting_off"
    assert wait["state"]["power_a_w"] == wait["state"]["power_b_w"] == wait["action"]["power_w"] == 0.0
    witness = verify_dual_branch_off(ledger, t_off_s=219.0, t_end_s=220.0, max_gap_s=2.0, require_continuous=False)
    assert witness.branch_a_confirmed and witness.reason_b == "missing_branch_off_measurements:P_b"
    wait["action"]["power_w"] = command_w
    proof = evaluator.verify_confirmation_trace(trace, ledger, run_id="primary-power-control", config=cfg)
    if command_w == 0.0:
        assert proof["status"] == "VERIFIED", proof.get("reasons")
        assert proof["off_tick"] == 221
    else:
        assert proof["status"] == "UNVERIFIED"
        assert proof["reasons"] == ["invalid_terminal_ramp_waiting_off"]


@pytest.mark.parametrize(("mutation", "reason"), [
    ("one_tick_early", "first_confirmed_off_missing"),
    ("one_tick_late", "first_confirmed_off_tick_disagrees"),
    ("missing_b", "power_readback_incomplete:P_b"),
    ("conflicting_b", "conflicting_applied_power_readback"),
    ("resumed_power", "nonmonotone_applied_terminal_ramp"),
    ("empty_menu", "not enough values to unpack"),
    ("mixed_menu", "too many values to unpack"),
    ("unknown_menu", "unknown_ramp"),
    ("longer_r", "first_confirmed_off_missing"),
    ("shorter_r", "first_confirmed_off_tick_disagrees"),
    ("hermite_as_linear", "first_confirmed_off_tick_disagrees"),
    ("waiting_with_power", "invalid_terminal_ramp_waiting_off"),
    ("waiting_before_hermite_end", "invalid_terminal_ramp_waiting_off"),
    ("waiting_after_off", "invalid_terminal_ramp_waiting_off"),
    ("waiting_with_power_incomplete", "invalid_terminal_ramp_waiting_off"),
])
def test_pr54_primary_off_rejects_unqualified_terminal_trace(mutation, reason):
    duration = 240 if mutation == "shorter_r" else 120
    off_tick = 100 + duration
    menu = f"terminal_ramp_R{duration}"
    trace, ledger, cfg = _pr54_primary_power_trace(
        1.5, terminal_menu=menu, off_tick=off_tick, resumed_power=mutation == "resumed_power",
    )
    if mutation == "one_tick_early":
        trace[off_tick - 1]["action"]["lifecycle_phase"] = "ZERO_LOAD_COOLDOWN_SETTLE"
    elif mutation == "one_tick_late":
        trace[off_tick]["action"].update(lifecycle_phase="TERMINAL_RAMP_DOWN", menu_id="terminal_ramp_waiting_off")
    elif mutation == "mixed_menu":
        trace[101]["action"]["menu_id"] = "b2_preopt_terminal_ramp"
    elif mutation.startswith("waiting_"):
        tick = {"waiting_with_power": 101, "waiting_before_hermite_end": 111,
                "waiting_after_off": off_tick, "waiting_with_power_incomplete": 101}[mutation]
        trace[tick]["action"]["menu_id"] = "terminal_ramp_waiting_off"
        if mutation == "waiting_with_power_incomplete":
            trace[-1]["action"]["stopping_status"] = "incomplete"
    elif mutation in ("empty_menu", "unknown_menu", "longer_r", "shorter_r", "hermite_as_linear"):
        replacement = {
            "empty_menu": "terminal_ramp_waiting_off", "unknown_menu": "unknown_ramp",
            "longer_r": "terminal_ramp_R240", "shorter_r": "terminal_ramp_R120",
            "hermite_as_linear": "b2_preopt_terminal_ramp",
        }[mutation]
        for row in trace[100:off_tick]:
            if row["action"]["menu_id"] == menu:
                row["action"]["menu_id"] = replacement
    elif mutation in ("missing_b", "conflicting_b"):
        ledger = ObservationLedger()
        for row in trace:
            events = [evaluator._confirmation_event(raw) for raw in row["raw_events"]]
            if mutation == "missing_b":
                events = [event for event in events if event.channel != "P_b"]
            elif row["tick_index"] == off_tick:
                event = next(event for event in events if event.channel == "P_b")
                events.append(replace(event, value=event.value + 0.7))
            accepted = ledger.ingest(events, row["now_s"])
            row.update(
                raw_events=[evaluator.serialize_input_event(event) for event in events],
                new_event_count=len(accepted), ledger_unique_count=ledger.unique_count,
                ledger_duplicate_count=ledger.duplicate_count,
            )
    proof = evaluator.verify_confirmation_trace(trace, ledger, run_id="primary-power-control", config=cfg)
    assert proof["status"] == "UNVERIFIED", proof
    assert reason in proof["reasons"][0], proof["reasons"]


@pytest.fixture(scope="module")
def _pr54_primary_power_bundle():
    return _pr54_primary_power_trace(1.5)


@pytest.mark.parametrize(("change", "reason"), [
    ("tick", "tick_index"), ("clock", "primary_tick_clock_or_run_id"), ("drop_last", "primary_trace_does_not_end_at_stop"),
    ("branches", "applied_branches_disagree_with_previous_action"), ("bool", "invalid_applied_power_or_energy"),
    ("zero_command_binding", "applied_branches_disagree_with_previous_action"),
    ("nan", "invalid_applied_power_or_energy"), ("energy", "applied_energy_recurrence"),
    ("late_first", "primary_journal_arrival_mismatch"), ("wrong_t2_unit", "invalid_primary_channel_metadata:T2"),
    ("drop_b_conversion", "power_readback_incomplete:P_b"), ("drop_b_branch", "power_readback_incomplete:P_b"),
])
def test_pr54_primary_trace_rejects_resource_mutations(_pr54_primary_power_bundle, change, reason):
    trace, ledger, cfg = _pr54_primary_power_bundle
    trace = copy.deepcopy(trace)
    if change == "tick":
        trace.pop(300)
    elif change == "clock":
        now = math.nextafter(trace[300]["now_s"], math.inf)
        trace[300]["now_s"] = trace[300]["state"]["now_s"] = now
    elif change == "drop_last":
        trace.pop()
    elif change == "branches":
        state = trace[300]["state"]
        state["power_a_w"], state["power_b_w"] = state["power_b_w"], state["power_a_w"]
    elif change == "zero_command_binding":
        trace[0]["action"]["power_w"] = 1.0
    elif change in ("bool", "nan", "energy"):
        trace[-1]["state"]["energy_delivered_j"] = {"bool": True, "nan": math.nan, "energy": 100.0}[change]
    elif change == "wrong_t2_unit":
        next(raw for raw in trace[300]["raw_events"] if raw["channel"] == "T2")["unit"] = "degC"
    else:
        ledger = ObservationLedger()
        delayed = trace[2]["raw_events"]
        for row in trace:
            original = row["raw_events"]
            replayed = original
            if change == "late_first":
                if row["tick_index"] == 2:
                    replayed = []
                elif row["tick_index"] == 3:
                    replayed = delayed + original
            else:
                replayed = [
                    raw for raw in original
                    if not (raw["channel"] == "P_b" and (change == "drop_b_branch" or raw["conversion_id"] == 1))
                ]
                row["raw_events"] = replayed
            accepted = ledger.ingest([evaluator._coerce_input_event_for_replay(raw) for raw in replayed], row["now_s"])
            if change != "late_first":
                row.update(
                    new_event_count=len(accepted), ledger_unique_count=ledger.unique_count,
                    ledger_duplicate_count=ledger.duplicate_count,
                )
    proof = evaluator.verify_confirmation_trace(trace, ledger, run_id="primary-power-control", config=cfg)
    assert proof["status"] == "UNVERIFIED", proof
    assert reason in proof["reasons"][0], proof
    assert proof["physical_complete"] is False


@pytest.mark.parametrize("diagnostic", [None, "Tf_check", "T_screen_flange"])
def test_pr54_window_inputs_reconstruct_without_a_second_fit(_pr54_primary_power_bundle, monkeypatch, diagnostic):
    source, ledger, cfg = _pr54_primary_power_bundle
    trace = copy.deepcopy(source)
    estimator = SequentialBayesianEstimator(cfg)
    trace[0]["trace_metadata"]["confirmation_window_model"] = evaluator._confirmation_window_model(estimator)
    trace[-2]["action"]["lifecycle_phase"] = "BASE_SETTLED"
    replayed = ObservationLedger()
    for row in trace[:-1]:
        target = 7.0 if row["tick_index"] % 20 < 10 else 13.0
        row["estimator_window_target_s"] = target
        now = row["now_s"]
        if diagnostic is not None and row["tick_index"] == 10:
            event = InputEvent(diagnostic, 1, now, now, 0.0, math.nan, "K", quality="bad")
            row["raw_events"].extend(
                evaluator.serialize_input_event(record) for record in (event, event, replace(event, value=120.0))
            )
        new = replayed.ingest([evaluator._coerce_input_event_for_replay(raw) for raw in row["raw_events"]], now)
        estimator.update(evaluator._coerce_plant_state_for_replay(row["state"]), new, replayed, target_window_s=target)
    support = evaluator.confirmation_window_support(estimator)
    assert len(support["windows"]) >= 2
    before = estimator.snapshot()
    calls = []

    def fitted(windows, prior, noise, **kwargs):
        calls.append((windows, kwargs))
        return "fit result"

    monkeypatch.setattr(evaluator, "solve_map_laplace", fitted)
    freeze_s = trace[-2]["now_s"]
    fit_inputs = evaluator.confirmation_release_fit_inputs(estimator, freeze_s)
    assert fit_inputs["windows"][0] is not estimator.windows[0]
    assert evaluator.fit_confirmation_release(fit_inputs) == "fit result"
    verified, *_ = evaluator._verify_confirmation_clock_and_journal(trace, ledger, "primary-power-control", cfg)
    assert len(calls) == 1
    assert calls[0][1]["now_s"] == freeze_s
    assert calls[0][1]["return_mixture_components"] is True
    assert verified["window_support"] == support
    assert estimator.snapshot() == before


def test_pr54_publication_finalizer_runs_after_last_action_before_truth(monkeypatch):
    scenario = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")
    cfg = PlantConfig(max_horizon_s=0.6)
    ctrl = B1FreeCooldownController()
    order = []
    step = ctrl.step
    truth_for_evaluator = CoupledCryoPlant.truth_for_evaluator

    def controller_step(*args):
        order.append("step")
        return step(*args)

    def read_truth(plant, *args, **kwargs):
        order.append("truth")
        return truth_for_evaluator(plant, *args, **kwargs)

    monkeypatch.setattr(ctrl, "step", controller_step)
    monkeypatch.setattr(CoupledCryoPlant, "truth_for_evaluator", read_truth)
    _, trace, *_ = evaluator._execute_closed_loop_core(
        scenario, cfg, ctrl, record_trace=True, trace_run_id="publication-order",
        before_truth=lambda: order.append("finalize"),
    )
    assert order == ["step"] * len(trace) + ["finalize", "truth"]


def _stage4_branch_reading(branch, second):
    return InputEvent(branch, second, float(second), float(second), 0.0, 0.0, "W")


@pytest.mark.parametrize("nonzero_first", [False, True])
def test_stage4_conflicting_branch_conversion_blocks_off_in_both_arrival_orders(nonzero_first):
    ledger = ObservationLedger()
    readings = [_stage4_branch_reading(branch, second) for second in range(12) for branch in ("P_a", "P_b")]
    zero = _stage4_branch_reading("P_a", 6)
    nonzero = replace(zero, value=0.7)
    if nonzero_first:
        readings[12] = nonzero
        readings.append(zero)
    else:
        readings.append(nonzero)
    ledger.ingest(readings, now_s=11.0)
    witness = verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0)

    assert ledger.conflict_count == 1
    assert ledger.conflicting_ids == (("sim_plant", "P_a", 6),)
    assert {event.value for event in ledger.conflicting_events[0]} == {0.0, 0.7}
    assert ledger.duplicate_count == 0
    assert witness.confirmed is False
    assert witness.reason == "conflicting_branch_power_event_in_zero_load:P_a"

    ledger.ingest([replace(zero), replace(nonzero)], now_s=11.0)
    assert ledger.conflict_count == 1
    assert ledger.duplicate_count == 2


@pytest.mark.parametrize(
    "change", [{"unit": "mW"}, {"quality": "bad"}, {"sample_time_s": 5.0}, {"channel": "power_a"}],
)
def test_stage4_branch_content_conflict_respects_causal_cutoff(change):
    ledger = ObservationLedger()
    readings = [_stage4_branch_reading(branch, second) for second in range(13) for branch in ("P_a", "P_b")]
    ledger.ingest(readings[:-2], now_s=11.0)
    initial = _stage4_branch_reading("P_a", 6)
    ledger.ingest([replace(initial)], now_s=11.0)
    assert ledger.duplicate_count == 1
    ledger.ingest([*readings[-2:], replace(initial, available_time_s=12.0, **change)], now_s=12.0)
    assert ledger.conflict_count == 1

    assert verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0).confirmed
    assert not verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=12.0, max_gap_s=2.0).confirmed
    assert verify_dual_branch_off(ledger, t_off_s=8.0, t_end_s=12.0, max_gap_s=2.0).confirmed




def test_stage4_off_keeps_a_causal_readback_delivered_out_of_order():
    ledger = ObservationLedger()
    readings = [
        _stage4_branch_reading(branch, second)
        for second in (0, 1, 2, 3, 4, 6, 7)
        for branch in ("P_a", "P_b")
    ]
    ledger.ingest(readings, now_s=7.0)
    interval = {"t_off_s": 4.0, "t_end_s": 7.0, "max_gap_s": 1.5}
    assert not verify_dual_branch_off(ledger, **interval).confirmed
    ledger.ingest([_stage4_branch_reading(branch, 5) for branch in ("P_a", "P_b")], now_s=7.0)
    assert ledger.late_arrival_count == 2
    assert verify_dual_branch_off(ledger, **interval).confirmed


def test_stage4_equal_bad_nan_observations_remain_idempotent():
    ledger = ObservationLedger()
    event = replace(_stage4_branch_reading("P_a", 1), value=float("nan"), quality="bad")
    ledger.ingest([event, replace(event, value=float("nan"))], now_s=1.0)
    assert ledger.duplicate_count == 1
    assert ledger.rejected_bad_count == 1
    assert ledger.conflict_count == 0


@pytest.fixture(scope="module")
def _stage4_aba_bundle():
    return _build_producer_settled_matched_env_bundle()


@pytest.mark.parametrize("drop_before_heat", [False, True])
def test_stage4_aba_requires_continuous_measured_off(_stage4_aba_bundle, drop_before_heat):
    cfg, pcfg, plant, ledger, est, witness, _, applied, branches, lifecycle, _ = _clone_bundle(_stage4_aba_bundle)
    power = ("P_a", "P_b")
    proxy = _AbaPlantProxy(
        plant, match_env_t1_k=40.0, match_env_t_screen_k=45.0,
        drop_all_channels=power if drop_before_heat else (),
        drop_post_channels=power,
    )
    result = run_terminal_stationary_shelves_post_freeze(
        proxy, ledger, est, cfg, shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0, max_shelf_s=180.0, slope_limit_k_per_min=0.08,
        settlement_witness=witness, planner_config=pcfg, applied_powers=applied,
        branch_powers=branches, lifecycle_events=lifecycle,
    )
    controls = result["terminal_stationary_controls"]
    assert controls["initial_settlement_certified"] is True
    assert controls["power_return_check"]["post_off_confirmed"] is False
    assert controls["power_return_check"]["pre_off_confirmed"] is not drop_before_heat
    assert controls["control_heating_allowed"] is not drop_before_heat
    assert controls["temp_return_check"]["status"] == "unresolved"
    assert controls["aba_return_check"]["status"] == "unresolved"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("temp_drift_budget_k", -0.2),
        ("temp_drift_budget_k", float("nan")),
        ("temp_drift_budget_k", float("inf")),
        ("temp_drift_budget_k", True),
        ("temp_equivalence_margin_k", -0.02),
        ("environment_budget_k", np.bool_(False)),
        ("env_k1_max_w_per_k", float("nan")),
        ("env_s_cold_min_w_per_k", 0.0),
        ("env_eps_a_max_m2", -1.0),
        ("tol_w", float("-inf")),
    ],
)
def test_stage4_aba_rejects_invalid_budget_before_touching_simulation(name, value):
    with pytest.raises(ValueError, match=name):
        run_terminal_stationary_shelves_post_freeze(None, None, None, None, **{name: value})


@pytest.mark.parametrize("material", ["copper_ofhc", "ss304", "aluminum_6061"])
def test_stage4_specific_enthalpy_inverse_accuracy(material):
    grid = np.geomspace(2.1, 300.0, 1200)
    enthalpy = [specific_enthalpy_j_kg(material, temp) for temp in grid]
    restored = [temperature_from_specific_enthalpy_k(material, value) for value in enthalpy]
    assert np.all(np.diff(enthalpy) > 0.0)
    assert max(np.abs(restored - grid)) < 1e-9


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("sum", "branch_power_sum_mismatch"),
        ("alternation", "oscillatory_alternation_violation"),
        ("stairs", "flat_plateau_violation"),
        ("smooth", "nominal_continuous"),
    ],
)
def test_stage4_continuous_heating_rejects_conflicting_and_discrete_waveforms(pattern, expected):
    def power(k):
        if pattern == "alternation":
            return 1.0 + 0.0008 * (k % 2)
        if pattern == "stairs":
            return 1.0 + 0.0009 * (k // 8)
        return 1.0 + 0.001 * k

    applied = [(0.2 * k, power(k)) for k in range(100)]
    branches = [(t, 0.01, 0.01) if pattern == "sum" else (t, p * 2 / 3, p / 3) for t, p in applied]
    result = audit_continuous_heating(
        applied,
        branch_powers=branches,
        require_branch_powers=True,
        max_curvature_w_per_s2=0.05,
    )

    assert result["verdict"] == expected
    assert result["strictly_continuous_positive"] is (pattern == "smooth")
    assert result["branch_sum_mismatch_count"] == (100 if pattern == "sum" else 0)
    if pattern == "alternation":
        assert result["max_subdeadband_sign_flips"] == 98
        assert result["sign_flip_count"] == 0
        assert result["curvature_violation"] is False
    if pattern == "stairs":
        assert result["max_flat_run_ticks"] == 8
        assert result["flat_violation_count"] == 1


@pytest.mark.parametrize("duplicate_first", [False, True])
def test_stage4_continuous_heating_rejects_conflicting_same_time_branch_pairs(duplicate_first):
    applied = [(0.2 * k, 1.0 + 0.001 * k) for k in range(100)]
    branches = [(t, p / 2.0, p / 2.0) for t, p in applied]
    branches.insert(30 if duplicate_first else 31, (applied[30][0], 0.01, 0.01))
    result = audit_continuous_heating(applied, branch_powers=branches, require_branch_powers=True)
    assert result["verdict"] == "branch_power_sum_mismatch"
    assert result["branch_sum_mismatch_count"] == 1
    assert result["strictly_continuous_positive"] is False


@pytest.fixture(scope="module")
def stage4_replay_fixture():
    scenario, config, _, _, _, _ = _run_short_certified_trace()
    config = replace(config, max_horizon_s=2.0)
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    _, trace, *_ = evaluator._execute_closed_loop_core(scenario, config, planner, record_trace=True)
    return trace, config


@pytest.mark.parametrize(
    ("field", "invalid_value", "reason"),
    [
        ("config_digest", "a" * 64, "config_digest"),
        ("publication_digest", "a" * 64, "publication_digest"),
        ("t_end_monotonic_s", -1.0, "intra_tick_clock_regression"),
    ],
)
def test_stage4_replay_catches_clock_inconsistency_with_zero_diagnostics(
    stage4_replay_fixture, field, invalid_value, reason,
):
    trace, config = stage4_replay_fixture
    assert replay_trace(trace, config, max_mismatches=0).passed
    invalid_trace = copy.deepcopy(trace)
    invalid_trace[1]["clock_witness"][field] = invalid_value

    visible = replay_trace(invalid_trace, config)
    hidden = replay_trace(invalid_trace, config, max_mismatches=0)
    assert visible.passed is False
    assert reason in visible.mismatches[0]["diffs"]["clock_witness"]["reason"]
    assert hidden.passed is False
    assert hidden.mismatches == ()


@pytest.mark.parametrize("change_t2", [False, True])
def test_stage4_root_checks_t2_and_requires_independent_posterior_evidence(change_t2):
    scenario, _, plant, manifest, reusable_certs, publication = _run_short_certified_trace()
    certs, clean_publication = certify_trace.seal_publication_bundle(
        reusable_certs, publication, require_snapshot_provenance=True,
    )
    plant.reset(scenario)
    original = certify_trace.verify_thermal_provenance_against_root(
        certs, expected_manifest=manifest, publication=clean_publication, independent_replay_plant=plant,
    )
    assert original["passed"] is True, original["failures"]
    assert original["independent_plant_replay_verified"] is True
    assert original["posterior_replay_verified"] is False

    original_t2 = [e for e in reusable_certs[0].events if e.channel == "T2"]
    assert original_t2
    if change_t2:
        reusable_certs[0] = replace(
            reusable_certs[0],
            events=tuple(
                replace(e, value=e.value - 10) if e.channel == "T2" else e
                for e in reusable_certs[0].events
            ),
        )
    changed = dict(
        publication,
        q2_mean_w=[mean + 5.0 for mean in publication["q2_mean_w"]],
        replay_verified=True,
        replay_max_mean_diff_w=0.0,
        replay_min_sd_ratio=1.0,
        replay_max_sd_ratio=1.0,
        replay_visited_mask_match=True,
    )
    rebound_certs, rebound_publication = certify_trace.seal_publication_bundle(
        reusable_certs, changed, require_snapshot_provenance=True,
    )
    plant.reset(scenario)
    verdict = certify_trace.verify_thermal_provenance_against_root(
        rebound_certs,
        expected_manifest=manifest,
        expected_manifest_sha256=manifest.manifest_sha256,
        publication=rebound_publication,
        independent_replay_plant=plant,
        require_replay_verified=True,
    )
    assert verdict["passed"] is False
    assert verdict["thermal_publication_binding_verified"] is True
    assert verdict["posterior_replay_verified"] is False
    assert verdict["posterior_replay_status"] == "requires_verified_observations_and_recompute"
    assert verdict["independent_plant_replay_verified"] is not change_t2
    assert any("t2_event_mismatch" in failure for failure in verdict["failures"]) is change_t2


@pytest.mark.parametrize("entry", ["api", "cli", "multi-cli"])
def test_sbc_lock_gets_entire_range_before_any_trial(tmp_path: Path, monkeypatch, entry: str):
    class EndBeforeTrial(Exception):
        pass

    seen = []
    actual_lock = dispatcher.enforce_confirmation_lock

    def detect_lock(**kwargs):
        seen.append(("lock", tuple(kwargs["planned_seeds"])))
        return actual_lock(**kwargs)

    def intercept_trial(spec):
        seen.append(("trial_intercepted", spec.seed))
        raise EndBeforeTrial

    monkeypatch.setattr(dispatcher, "enforce_confirmation_lock", detect_lock)
    monkeypatch.setattr(sbc, "_run_single_trial", intercept_trial)
    output = tmp_path / "output"

    def call(seed_base: int | None):
        if entry == "api":
            seed_args = {} if seed_base is None else {"seed_base": seed_base}
            return sbc.run_sbc_campaign(
                n_trials=2, workers=1, policy="free", output_dir=output, **seed_args,
            )
        seeds = [] if seed_base is None else ["--seed-base", str(seed_base)]
        policies = ["--policies", "free,continuous_vb"] if entry == "multi-cli" else []
        return sbc.main([
            "--n-trials", "2", "--workers", "1", "--output", str(output), *seeds, *policies,
        ])

    with pytest.raises(dispatcher.ConfirmationLockError):
        call(809999)
    assert seen == [("lock", (809999, 810000))]
    assert not output.exists()
    seen.clear()
    with pytest.raises(EndBeforeTrial):
        call(None)
    assert seen == [("lock", (1001, 1002)), ("trial_intercepted", 1001)]


@pytest.mark.parametrize(
    ("rank", "hit"),
    [(1.4, "False"), (-0.1, np.nan), (np.nan, False), (True, False),
     (0.25, "False"), (0.25, np.nan), (0.25, 1)],
)
def test_sbc_rejects_malformed_rank_or_hit(rank, hit):
    def score(rank, hit):
        return sbc._aggregate_block_strict(
            [{"stop": {"rank": rank, "hit": hit}}],
            "stop", block_name="probe", rank_key="rank", hit_key="hit", df_val=2,
        )

    with pytest.raises((ValueError, TypeError), match="SBC (rank|hit)"):
        score(rank, hit)
    assert score(0.99, False)["cov90"] == 0.0


@pytest.mark.parametrize(
    ("covariance", "reason"),
    [(np.diag([-1.0, 1.0]), "positive semidefinite"),
     (np.array([[1.0, 0.1], [0.2, 1.0]]), "symmetric"),
     (np.diag([np.nan, 1.0]), "finite")],
)
def test_sbc_rejects_invalid_covariance(covariance: np.ndarray, reason: str):
    with pytest.raises(ValueError, match=reason):
        sbc._mahalanobis_chi2_rank(np.zeros(2), covariance)
    assert sbc._mahalanobis_chi2_rank(np.zeros(2), np.eye(2)) == (0.0, 0.0, 2)


def test_sbc_scores_only_completed_stop_and_exact_mode_requires_mixture(tmp_path: Path, monkeypatch):
    example = sbc._run_single_trial(sbc.TrialSpec(
        trial_idx=0, seed=1001, policy="free", checkpoint_s=2.0, max_horizon_s=24.0,
        dt_control_s=2.0, target_sd_w=0.25, with_ripple=False,
    ))

    def fake_run(spec):
        trial = copy.deepcopy(example)
        trial.update(seed=spec.seed, trial_idx=spec.trial_idx)
        if spec.trial_idx == 0:
            trial.update(
                reached_checkpoint=True, checkpoint=copy.deepcopy(example["checkpoint"]),
                checkpoint_evidence=copy.deepcopy(example["checkpoint_evidence"]),
                stop_status="target_reached", stop_reason="probe_completed",
            )
        else:
            trial.update(reached_checkpoint=False, checkpoint=None, checkpoint_evidence=None)
        return trial

    monkeypatch.setattr(sbc, "_run_single_trial", fake_run)
    kwargs = {
        "n_trials": 2, "workers": 1, "policy": "free", "output_dir": tmp_path, "seed_base": 1001,
        "checkpoint_s": 2.0, "dt_control_s": 2.0,
    }
    summary = sbc.run_sbc_campaign(**kwargs)
    expected = {"launched": 2, "reached_checkpoint": 1, "completed": 1, "aborted": 1}
    assert {key: summary["denominators"][key] for key in expected} == expected
    assert summary["stages"]["completed_stop"]["n_trials"] == 1
    comparison = sbc._render_comparison_markdown([summary])
    assert "Completed / launched" in comparison
    assert "| `free` | 1 / 2 |" in comparison
    assert summary["stages"]["final_at_stop"]["scoring_scope"] == "final_snapshot_diagnostic"
    with pytest.raises(ValueError, match="Mixture SBC blocks required"):
        sbc.run_sbc_campaign(**kwargs, mode="matched")

    malformed = fake_run(sbc.TrialSpec(
        trial_idx=0, seed=1001, policy="free", checkpoint_s=2.0, max_horizon_s=24.0,
        dt_control_s=2.0, target_sd_w=0.25, with_ripple=False,
    ))
    malformed["stop"]["net_hit90"][0] = "False"
    prior = sbc.build_prior_from_assembly(sbc.AssemblyPriorSpec())
    with pytest.raises(TypeError, match="SBC hit"):
        sbc._aggregate_stage([malformed], "stop", prior, completed_only=True)



def test_stage4_branch_conversion_id_is_local_to_its_source():
    ledger = ObservationLedger()
    readings = [_stage4_branch_reading(branch, second) for second in range(12) for branch in ("P_a", "P_b")]
    extra = replace(readings[12], source_id="second_readback", sample_time_s=6.125, available_time_s=6.125)
    ledger.ingest([*readings, extra], now_s=11.0)
    assert ledger.unique_count == 25
    assert ledger.conflict_count == ledger.duplicate_count == 0
    interval = {"t_off_s": 0.0, "t_end_s": 11.0, "max_gap_s": 2.0}
    assert verify_dual_branch_off(ledger, **interval).confirmed

    ledger.ingest([replace(extra, value=0.7)], now_s=11.0)
    assert ledger.conflicting_ids == (("second_readback", "P_a", 6),)
    assert verify_dual_branch_off(ledger, **interval).reason == "conflicting_branch_power_event_in_zero_load:P_a"


def test_stage4_root_rejects_omitted_t2_but_accepts_poll_without_new_conversion():
    scenario, _, plant, manifest, chain, publication = _run_short_certified_trace()
    assert sum(ev.channel == "T2" for ev in chain[0].events) == 1
    assert not any(ev.channel == "T2" for ev in chain[1].events)
    certs, sealed = certify_trace.seal_publication_bundle(chain, publication, require_snapshot_provenance=True)
    plant.reset(scenario)
    assert certify_trace.verify_thermal_provenance_against_root(
        certs, expected_manifest=manifest, publication=sealed, independent_replay_plant=plant,
    )["passed"]

    chain = [
        replace(cert, events=tuple(ev for ev in cert.events if ev.channel != "T2"))
        if i == 0 else replace(cert, prior_unique_count=cert.prior_unique_count - 1)
        for i, cert in enumerate(chain)
    ]
    certs, sealed = certify_trace.seal_publication_bundle(chain, publication, require_snapshot_provenance=True)
    plant.reset(scenario)
    verdict = certify_trace.verify_thermal_provenance_against_root(
        certs, expected_manifest=manifest, publication=sealed, independent_replay_plant=plant,
    )
    assert verdict["passed"] is False
    assert verdict["independent_plant_replay_verified"] is False
    assert any("missing_t2_observations" in failure for failure in verdict["failures"])


@pytest.mark.parametrize("loss", ["all_readback", "readback_gap", "isolated_positive", "periodic_positive"])
def test_stage4_aba_requires_continuous_measured_heating(_stage4_aba_bundle, loss):
    cfg, pcfg, plant, ledger, est, witness, _, applied, branches, lifecycle, _ = _clone_bundle(_stage4_aba_bundle)
    keep_readback: dict[str, dict[int, bool]] = {"P_a": {}, "P_b": {}}

    class HeatedPowerLoss(_AbaPlantProxy):
        heat_start_s = None
        dropped = 0

        def advance(self, power_w, **kwargs):
            if power_w > 0.0 and self.heat_start_s is None:
                self.heat_start_s = self.state().now_s
            return super().advance(power_w, **kwargs)

        def observe(self):
            events = super().observe()
            if self.heat_start_s is None:
                return events
            if loss in ("isolated_positive", "periodic_positive"):
                remaining = []
                for ev in events:
                    if ev.channel in keep_readback and ev.sample_time_s - 0.5 * ev.aperture_s >= self.heat_start_s:
                        branch = keep_readback[ev.channel]
                        if self._post_start_s is None and ev.conversion_id not in branch:
                            keep_next = not branch if loss == "isolated_positive" else len(branch) % 4 == 0
                            assert not keep_next or ev.value > 1e-6
                            branch[ev.conversion_id] = keep_next
                        if branch.get(ev.conversion_id) is False:
                            ev = replace(ev, value=0.0)
                            self.dropped += 1
                    remaining.append(ev)
            elif self._post_start_s is not None:
                return events
            elif loss == "readback_gap":
                remaining = [
                    ev for ev in events
                    if ev.channel != "P_a"
                    or not 15.0 <= ev.sample_time_s - self.heat_start_s < 21.0
                ]
            else:
                remaining = [ev for ev in events if ev.channel not in ("P_a", "P_b")]
            self.dropped += len(events) - len(remaining)
            return remaining

    proxy = HeatedPowerLoss(plant, match_env_t1_k=40.0, match_env_t_screen_k=45.0)
    controls = run_terminal_stationary_shelves_post_freeze(
        proxy, ledger, est, cfg, shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0, max_shelf_s=180.0, slope_limit_k_per_min=0.08,
        settlement_witness=witness, planner_config=pcfg, applied_powers=applied,
        branch_powers=branches, lifecycle_events=lifecycle,
    )["terminal_stationary_controls"]

    assert proxy.dropped > 0
    assert controls["initial_settlement_certified"] is True
    powers = controls["power_return_check"]
    assert powers["pre_off_confirmed"] is True
    assert powers["post_off_confirmed"] is True
    assert powers["intervening_heating_occurred"] is True
    if loss == "periodic_positive":
        assert [len(branch) for branch in keep_readback.values()] == [226, 226]
        assert [sum(branch.values()) for branch in keep_readback.values()] == [57, 57]
        assert ledger.conflict_count == 0
    assert powers["heated_power_confirmed"] is False
    if loss in ("isolated_positive", "periodic_positive"):
        if loss == "isolated_positive":
            assert [sum(branch.values()) for branch in keep_readback.values()] == [1, 1]
        assert powers["heated_power_reason"] == "heated_branch_power_not_sustained:P_a"
    else:
        assert powers["heated_power_reason"] == "missing_continuous_heated_branch_power_evidence:P_a"
    assert powers["status"] == "unresolved"
    assert controls["temp_return_check"]["status"] == "unresolved"
    assert controls["aba_return_check"]["status"] == "unresolved"


@pytest.mark.parametrize("jump_w", [-0.09, 0.09])
def test_stage4_evaluator_rejects_an_isolated_applied_power_jump(jump_w):
    applied = [(0.2 * k, 1.0 + 0.0001 * k + (jump_w if k >= 25 else 0.0)) for k in range(100)]
    branches = [(t, 2.0 * p / 3.0, p / 3.0) for t, p in applied]
    result = _invoke_audit_continuous_heating(
        applied, branch_powers=branches, require_branch_powers=True,
    )
    assert result["max_abs_curvature_w_per_s2"] == pytest.approx(2.25)
    assert result["verdict"] == "curvature_violation"
    assert result["strictly_continuous_positive"] is False


def test_stage4_isolated_jump_limit_preserves_sustained_slope_transition():
    applied = [(0.2 * k, 1.0 + 0.0001 * k - 0.09 * min(max(k - 25, 0), 5)) for k in range(100)]
    branches = [(t, 2.0 * p / 3.0, p / 3.0) for t, p in applied]
    result = _invoke_audit_continuous_heating(
        applied, branch_powers=branches, require_branch_powers=True,
    )
    assert result["max_abs_curvature_w_per_s2"] == pytest.approx(2.25)
    assert result["verdict"] == "nominal_continuous"
    assert audit_continuous_heating(applied, max_curvature_w_per_s2=0.15)["verdict"] == "curvature_violation"


def test_sbc_hpd_mc_seed_addresses_are_unique_and_order_independent():
    grid13 = sbc.DEFAULT_T_GRID_K
    grid17 = sbc.B2A_NAT17_MID_T_GRID_K
    shifted17 = (grid17[0] - 0.25, *grid17[1:])
    addresses = tuple(product(
        range(1001, 1011),
        (grid13, grid17, shifted17),
        ("checkpoint", "stop"),
        ("q2", "common13", "extra_given_common"),
    ))

    def states(address):
        seed, grid, snapshot, block = address
        root = sbc._hpd_seed_sequence(seed, grid, snapshot=snapshot, block=block)
        return tuple(
            json.dumps(rng.bit_generator.state, sort_keys=True)
            for rng in sbc._hpd_mc_rngs(root)
        )

    forward = {address: states(address) for address in addresses}
    assert forward == {address: states(address) for address in reversed(addresses)}
    assert len({state for roles in forward.values() for state in roles}) == 2 * len(addresses)
    # Previously these streams both started from the integer 10042.
    assert forward[(1001, grid17, "checkpoint", "extra_given_common")] != forward[
        (1004, grid17, "stop", "q2")
    ]


@pytest.mark.parametrize(("rank", "hit"), [(0.99, True), (0.25, False)])
def test_sbc_rejects_joint_hit_that_disagrees_with_rank(rank, hit):
    def score(rank, hit):
        return sbc._aggregate_block_strict(
            [{"stop": {"rank": rank, "hit": hit}}],
            "stop", block_name="probe", rank_key="rank", hit_key="hit", df_val=2,
        )

    with pytest.raises(ValueError, match="disagrees with rank"):
        score(rank, hit)
    assert score(0.90, True)["cov90"] == 1.0
    assert score(0.99, False)["cov90"] == 0.0


@pytest.mark.parametrize(("rank", "hit"), [(0.99, True), (0.01, True), (0.95, False)])
def test_sbc_rejects_marginal_hit_outside_central_rank_rule(rank, hit):
    def score(rank, hit):
        trials = [{"stop": {
            "q2_err": [0.0], "q2_sd": [1.0], "visited_mask": [True],
            "rank": [rank], "hit": [hit],
        }}]
        return sbc._build_q2_marginal_summary(
            trials, "stop", (4.5,), rank_key="rank", hit_key="hit",
        )

    with pytest.raises(ValueError, match="disagrees with rank"):
        score(rank, hit)
    assert score(0.05, True)["all_cov90"] == 1.0
    assert score(0.95, True)["all_cov90"] == 1.0


def test_sbc_rejects_singular_free_block_without_inflating_degrees_of_freedom():
    covariance = np.diag([0.0, 1.0])
    with pytest.raises(ValueError, match="positive definite"):
        sbc._mahalanobis_chi2_rank(np.zeros(2), covariance)
    with pytest.raises(ValueError, match="positive definite"):
        sbc._mixture_hpd_rank_with_se(
            np.zeros(2), np.array([0.5, 0.5]), np.zeros((2, 2)),
            np.stack([covariance, np.eye(2)]),
        )
    # A caller with a known coordinate can explicitly restrict to the free axis.
    assert sbc._mahalanobis_chi2_rank(np.zeros(1), covariance[1:, 1:]) == (0.0, 0.0, 1)


def _conflict_opener(channel="T2"):
    readings = [_stage4_branch_reading(branch, second) for second in range(12) for branch in ("P_a", "P_b")]
    temp_channel = "T2" if channel in ("P_a", "P_b") else channel
    readings.append(InputEvent(temp_channel, 6, 6.0, 6.0, 0.0, 4.2, "K"))
    target = next(ev for ev in readings if ev.channel == channel and ev.conversion_id == 6)
    return readings, target


@pytest.mark.parametrize(
    ("reading", "review_s", "expected"),
    [
        (InputEvent("P_a", 999, 5.25, 5.25, 0.0, 0.7, "W"), 12.0, "POST_FREEZE_CONFLICT"),
        (InputEvent("P_a", 999, 5.25, 12.0, 0.0, 0.7, "W"), 12.0, "POST_FREEZE_CONFLICT"),
        (InputEvent("P_b", 999, 5.25, 5.25, 0.0, -0.0001, "W"), 12.0, "POST_FREEZE_CONFLICT"),
        (InputEvent("p_h", 999, 5.25, 5.25, 0.0, 0.7, "W"), 12.0, "POST_FREEZE_CONFLICT"),
        (InputEvent("P_a", 999, 5.25, 5.25, 0.0, 0.0, "mW"), 12.0, "POST_FREEZE_CONFLICT"),
        (InputEvent("P_b", 999, 5.25, 5.25, 0.1, 0.0, "W"), 12.0, "POST_FREEZE_CONFLICT"),
        (InputEvent("T2", 999, 5.25, 5.25, 0.0, math.nan, "K", "bad"), 12.0, "POST_FREEZE_CONFLICT"),
        (InputEvent("P_a", 999, 10.95, 11.05, 0.0, 0.0, "W"), 11.2, "ELIGIBLE"),
        (InputEvent("T2", 999, 10.99, 11.035, 0.05, 4.2, "K"), 11.2, "ELIGIBLE"),
        (InputEvent("P_a", 999, 11.01, 11.05, 0.0, 0.7, "W"), 11.2, "ELIGIBLE"),
    ],
)
def test_stage4_review_checks_new_readbacks_without_rewriting_off(reading, review_s, expected):
    readings, _ = _conflict_opener("P_a")
    ledger = ObservationLedger()
    ledger.ingest(readings, now_s=11.0)
    intervals = ((0.0, 11.0),)
    support = {"channels": REPLAY_CONFLICT_CHANNELS, "intervals": intervals}
    bounds = {"t_off_s": 0.0, "t_end_s": 11.0, "max_gap_s": 2.0}
    historical = verify_dual_branch_off(ledger, **bounds)
    assert historical.confirmed
    digest = ledger.canonical_prefix_digest(11.0)

    ledger.ingest([reading], now_s=review_s)
    assert ledger.conflict_count == 0
    assert ledger.canonical_prefix_digest(11.0) == digest
    assert verify_dual_branch_off(ledger, **bounds) == historical
    assert check_claim_eligibility(True, support, 11.0, review_s, ledger, off_intervals=intervals) == expected


def test_stage4_estimator_preserves_distinct_source_local_conversion_ids():
    config = PlantConfig()
    plant = CoupledCryoPlant(make_benchmark_scenarios()[0], config)
    ledger = ObservationLedger()
    estimator = evaluator.SequentialBayesianEstimator(config)
    events = [
        InputEvent("T2", 1, 0.0, 0.0, 0.0, 4.22, "K", source_id="LS1_B"),
        InputEvent("T2", 1, 0.0, 0.0, 0.0, 4.21, "K", source_id="LS1_A"),
    ]

    fresh = ledger.ingest(events, now_s=0.0)
    belief = estimator.update(plant.state(), fresh, ledger)
    assert len(fresh) == ledger.unique_count == belief.unique_conversions == 2
    assert estimator._builder.all_t2_values == [4.21, 4.22]
    assert estimator.update(plant.state(), events, ledger).unique_conversions == 2


@pytest.mark.parametrize("channel", ["P_a", "P_b", "T2", "T1", "T_screen", "Tf_top"])
@pytest.mark.parametrize("alternative_first", [False, True])
def test_stage4_seam_conflicts_bind_prefix_and_eligibility_in_both_arrival_orders(channel, alternative_first):
    readings, original = _conflict_opener(channel)
    alternative = replace(original, value=original.value + (0.7 if original.unit == "W" else 10.0), available_time_s=7.0)
    ledger = ObservationLedger()
    control = ObservationLedger()
    ledger.ingest([ev for ev in readings if ev is not original], now_s=11.0)
    first, second = (alternative, original) if alternative_first else (original, alternative)
    ledger.ingest([first], now_s=11.0)
    control.ingest([ev for ev in readings if ev is not original], now_s=11.0)
    control.ingest([first], now_s=11.0)
    ledger.ingest([second], now_s=11.0)

    digest, *counts = ledger.canonical_prefix_digest(11.0)
    plain, *plain_counts = control.canonical_prefix_digest(11.0)
    assert counts == [25, 0, 1]
    assert plain_counts == [25, 0, 0]
    assert digest != plain
    assert ledger.relevant_conflicts([channel], [(0.0, 11.0)], cutoff_s=11.0) == ((first, second),)
    support = {"channels": [channel], "intervals": [(0.0, 11.0)]}
    assert check_claim_eligibility(True, support, 11.0, 11.0, ledger) == "CONFLICTING_CONVERSION"
    assert verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0).confirmed is (
        channel not in ("P_a", "P_b")
    )

    ledger.ingest([replace(first), replace(second)], now_s=12.0)
    assert ledger.duplicate_count == 2
    assert ledger.canonical_prefix_digest(12.0) == ledger.canonical_prefix_digest(11.0)


@pytest.mark.parametrize("channel", ["P_a", "P_b", "T2", "T1", "T_screen", "Tf_top"])
@pytest.mark.parametrize(
    ("available_s", "arrival_s"),
    [
        (math.nextafter(11.0, math.inf), math.nextafter(11.0, math.inf)),
        (math.nextafter(11.0, -math.inf), math.nextafter(11.0, math.inf)),
        (12.0, 12.0),
    ],
)
def test_stage4_seam_late_conflict_revokes_without_rewriting_frozen_prefix(channel, available_s, arrival_s):
    readings, original = _conflict_opener(channel)
    ledger = ObservationLedger()
    ledger.ingest(readings, now_s=11.0)
    frozen = ledger.canonical_prefix_digest(11.0)
    support = {"channels": [channel], "intervals": [(0.0, 11.0)]}
    assert check_claim_eligibility(True, support, 11.0, 11.0, ledger) == "ELIGIBLE"
    assert check_claim_eligibility(True, support, 11.0, arrival_s, None) == "UNVERIFIED"
    assert check_claim_eligibility(True, support, 11.0, arrival_s, ledger) == "UNVERIFIED"

    ledger.ingest([replace(original, available_time_s=available_s)], now_s=arrival_s)
    assert ledger.canonical_prefix_digest(11.0) == frozen
    assert ledger.canonical_prefix_digest(12.0, arrival_cutoff_s=11.0) == frozen
    assert ledger.canonical_prefix_digest(arrival_s)[1:] == (25, 0, 1)
    assert check_claim_eligibility(True, support, 11.0, arrival_s, ledger) == "POST_FREEZE_CONFLICT"
    disjoint = {"channels": [channel], "intervals": [(8.0, 11.0)]}
    assert check_claim_eligibility(True, disjoint, 11.0, arrival_s, ledger) == "ELIGIBLE"
    assert verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0).confirmed
    assert verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=arrival_s, max_gap_s=2.0).confirmed is (
        channel not in ("P_a", "P_b")
    )


def test_stage4_seam_cutoff_is_inclusive_and_payloads_preserve_nonfinite_values():
    readings, original = _conflict_opener("T2")
    ledger = ObservationLedger()
    ledger.ingest(readings, now_s=11.0)
    variants = [
        replace(original, channel="t2", value=value, quality="bad", available_time_s=11.0)
        for value in (float("nan"), float("inf"), float("-inf"))
    ]
    failed_reading = replace(variants[0], conversion_id=9)
    ledger.ingest([failed_reading, *variants, *variants], now_s=11.0)
    projection = ledger.canonical_prefix(11.0)
    assert projection["schema_version"] == 2
    assert len(projection["accepted"]) == 25
    assert len(projection["bad"]) == 1
    assert {version[-1] for _, version in projection["conflicts"]} == {"nan", "+inf", "-inf"}
    assert ledger.canonical_prefix_digest(11.0)[1:] == (25, 1, 3)
    assert ledger.canonical_prefix_digest(math.nextafter(11.0, -math.inf))[3] == 0
    assert ledger.duplicate_count == 3


def test_stage4_seam_pinned_source_is_checked_and_tf_check_is_outside_science():
    readings, power = _conflict_opener("P_a")
    ledger = ObservationLedger(pinned_sources={"power_a": "sim_plant"})
    ledger.ingest(readings, now_s=11.0)
    before = ledger.canonical_prefix_digest(11.0)
    with pytest.raises(ValueError, match="source mismatch for pinned channel P_a"):
        ledger.ingest([replace(power, source_id="different_instrument")], now_s=11.0)

    holdout = replace(power, channel="Tf_check", unit="K")
    alternative = replace(holdout, value=35.0)
    ledger.ingest([holdout, replace(holdout), alternative, replace(alternative)], now_s=11.0)
    assert ledger.canonical_prefix_digest(11.0) == before
    assert ledger.quarantined_holdout_count == 1
    assert ledger.duplicate_count == 0
    assert not ledger.relevant_conflicts(["Tf_check"], [(0.0, 11.0)], cutoff_s=11.0)
    assert verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0).confirmed


@pytest.mark.parametrize("channel", ["P_a", "P_b", "T2", "T1", "T_screen", "Tf_top", "Tf_mid", "Tf_bot"])
def test_stage4_seam_replay_rejects_conflict_with_unchanged_actions(stage4_replay_fixture, channel):
    trace, config = stage4_replay_fixture
    control = replay_trace(trace, config)
    assert control.passed
    assert control.journal_prefix_schema_version == 2
    changed = copy.deepcopy(trace)
    original = next(
        event for row in trace for event in row["raw_events"]
        if event["channel"] == channel and event["quality"] == "good"
    )
    changed[-1]["raw_events"].append({
        **original, "available_time_s": changed[-1]["now_s"], "value": original["value"] + 0.7,
    })

    result = replay_trace(changed, config)
    assert not result.passed
    assert result.unique_conversions == control.unique_conversions
    assert result.journal_prefix_conflict_count == 1
    assert result.journal_prefix_sha256 != control.journal_prefix_sha256
    assert len(result.mismatches) == 1
    assert result.mismatches[0]["diffs"] == {"journal_conflict": {"reason": "CONFLICTING_CONVERSION"}}
    hidden = replay_trace(changed, config, max_mismatches=0)
    assert not hidden.passed
    assert hidden.mismatches == ()


@pytest.mark.parametrize("legacy", [False, True])
def test_stage4_seam_replay_ignores_holdout_conflicts_and_repeats(stage4_replay_fixture, legacy):
    trace, config = stage4_replay_fixture
    changed = copy.deepcopy(trace)
    if legacy:
        for row in changed:
            row.pop("ledger_prefix_schema_version", None)
    clean = copy.deepcopy(changed)
    tf_check = next(
        event for row in trace for event in row["raw_events"]
        if event["channel"] == "T2" and event["quality"] == "good"
    ) | {"channel": "Tf_check", "value": 5.0}
    alternative = tf_check | {"value": None, "value_hex": "-inf"}
    changed[-1]["raw_events"].extend([tf_check, tf_check, alternative, alternative])
    if legacy:
        changed[-1]["ledger_duplicate_count"] += 2

    before = replay_trace(clean, config)
    after = replay_trace(changed, config)
    assert before.passed
    assert before == after


def test_stage4_seam_replay_roundtrips_nonfinite_conflicting_alternatives(stage4_replay_fixture, tmp_path):
    trace, config = stage4_replay_fixture
    original = next(
        event for row in trace for event in row["raw_events"]
        if event["channel"] == "T2" and event["quality"] == "good"
    )
    digests = set()
    for spelling in ("nan", "inf", "-inf"):
        changed = copy.deepcopy(trace)
        changed[-1]["raw_events"].append({
            **original, "available_time_s": changed[-1]["now_s"], "value": None, "value_hex": spelling,
        })
        bundle = save_trace_bundle(tmp_path / f"trace_{spelling}.json", config=config, trace=changed)
        result = replay_trace_file(bundle)
        assert not result.passed
        assert result.journal_prefix_conflict_count == 1
        assert result.journal_prefix_sha256 is not None
        digests.add(result.journal_prefix_sha256)

    assert len(digests) == 3


def test_stage4_seam_evaluator_replays_historical_release_then_revokes(stage4_replay_fixture):
    trace, config = stage4_replay_fixture
    ledger = ObservationLedger()
    estimator = evaluator.SequentialBayesianEstimator(config)
    powers = []
    for row in trace:
        state = evaluator._coerce_plant_state_for_replay(row["state"])
        events = [evaluator._coerce_input_event_for_replay(event) for event in row["raw_events"]]
        estimator.update(state, ledger.ingest(events, state.now_s), ledger)
        powers.append((state.now_s, state.last_applied_power_w))
    belief = estimator.snapshot()
    freeze_s = belief.now_s
    review_s = float(np.nextafter(freeze_s, np.inf))
    initial = evaluator.verify_release_by_replay(ledger, powers, config, belief)
    assert initial["passed"] is True, initial["reasons"]
    assert initial["ledger_digest"] == ledger.canonical_prefix_digest(freeze_s)[0]
    original = next(event for event in ledger.events if event.channel == "T2")
    ledger.ingest([replace(original, value=original.value + 0.7)], review_s)

    historical = evaluator.verify_release_by_replay(ledger, powers, config, belief, review_s=freeze_s)
    assert historical == initial
    reviewed = evaluator.verify_release_by_replay(ledger, powers, config, belief, review_s=review_s)
    assert reviewed["verified_at_freeze"] is True
    assert reviewed["passed"] is False
    assert reviewed["claim_eligibility"] == "POST_FREEZE_CONFLICT"
    assert reviewed["ledger_digest"] == initial["ledger_digest"]


def test_stage4_seam_evaluator_strict_trace_requires_review_rows():
    from test_adaptive_oed_clock_replay import _run_scripted_closed_loop

    config, trace, records, *_ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)

    def verify(rows, **kwargs):
        return evaluator.verify_closed_loop_decisions_by_replay(
            rows, config, lambda _cfg: Oed2Planner(clock_fn=lambda: 0.0),
            decision_records=records, **kwargs,
        )

    initial = verify(trace)
    assert initial["passed"] is True, initial["mismatches"]
    freeze_s = trace[-1]["now_s"]
    review_s = float(np.nextafter(freeze_s, np.inf))
    original = next(
        event for row in trace for event in row["raw_events"]
        if event["channel"] == "T2" and event["quality"] == "good"
    )
    review_row = {
        "now_s": review_s,
        "state": {**trace[-1]["state"], "now_s": review_s},
        "raw_events": [{**original, "value": original["value"] + 0.7}],
    }
    reviewed = verify([*trace, review_row], freeze_s=freeze_s, review_s=review_s)
    assert reviewed["actions_matched"] is True
    assert reviewed["passed"] is False
    assert reviewed["verified_at_freeze"] is True
    assert reviewed["claim_eligibility"] == "POST_FREEZE_CONFLICT"
    assert reviewed["ledger_digest"] == initial["ledger_digest"]

    del review_row["raw_events"]
    missing_review = verify([*trace, review_row], freeze_s=freeze_s, review_s=review_s)
    assert missing_review["passed"] is False
    assert missing_review["claim_eligibility"] == "UNVERIFIED"


@pytest.mark.parametrize("first_seen_bad", [False, True])
def test_stage4_seam_aba_revokes_heated_readback_conflict_delivered_after_shelf(_stage4_aba_bundle, first_seen_bad):
    cfg, pcfg, plant, ledger, est, witness, _, applied, branches, lifecycle, _ = _clone_bundle(_stage4_aba_bundle)

    class LateHeatedPowerConflict(_AbaPlantProxy):
        original = None
        delivered = False

        def observe(self):
            events = super().observe()
            if self._heated and self._post_start_s is None and self.original is None:
                self.original = next(
                    (ev for ev in events if ev.channel == "P_a" and ev.value > 0.01),
                    None,
                )
            if self._post_start_s is not None and not self.delivered:
                assert self.original is not None
                if first_seen_bad:
                    events.append(replace(self.original, conversion_id=1_000_000, quality="bad", value=math.nan))
                else:
                    events.append(replace(self.original, value=self.original.value + 0.7))
                self.delivered = True
            return events

    proxy = LateHeatedPowerConflict(plant, match_env_t1_k=40.0, match_env_t_screen_k=45.0)
    controls = run_terminal_stationary_shelves_post_freeze(
        proxy, ledger, est, cfg, shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0, max_shelf_s=180.0, slope_limit_k_per_min=0.08,
        settlement_witness=witness, planner_config=pcfg, applied_powers=applied,
        branch_powers=branches, lifecycle_events=lifecycle,
    )["terminal_stationary_controls"]

    assert proxy.delivered
    assert controls["initial_settlement_certified"] is True
    assert controls["power_return_check"]["post_off_confirmed"] is True
    expected = "POST_FREEZE_CONFLICT" if first_seen_bad else "CONFLICTING_CONVERSION"
    assert controls["power_return_check"]["claim_eligibility"] == expected
    assert controls["aba_return_check"]["status"] == "unresolved"



def test_stage4_seam_uses_one_identity_for_total_power_aliases():
    ledger = ObservationLedger()
    reading = _stage4_branch_reading("P_total", 6)
    ledger.ingest([reading], now_s=6.0)
    changed = replace(reading, channel="p_h", value=0.7)
    ledger.ingest([changed], now_s=11.0)
    assert ledger.unique_count == 1
    assert ledger.conflicting_ids == (("sim_plant", "P_total", 6),)
    assert ledger.relevant_conflicts(REPLAY_CONFLICT_CHANNELS, [(0.0, 11.0)], cutoff_s=11.0) == ((reading, changed),)



def test_stage4_seam_off_rejects_nonzero_branch_alias():
    readings, power = _conflict_opener("P_a")
    ledger = ObservationLedger()
    extra = replace(
        power, channel="smua_p", conversion_id=77, sample_time_s=6.125, available_time_s=6.125, value=0.7,
    )
    ledger.ingest([*readings, extra], now_s=11.0)
    verdict = verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0)
    assert verdict.reason == "branch_off_readback_exceeds_tol:P_a"


def test_stage4_seam_replay_rejects_future_input_at_its_delivery_tick(stage4_replay_fixture):
    trace, config = stage4_replay_fixture
    changed = copy.deepcopy(trace)
    for row in changed:
        row.pop("clock_witness", None)
    tick_index = 4
    produced = {
        (event["channel"], event["conversion_id"], event["source_id"])
        for row in changed[:tick_index] for event in row["raw_events"]
    }
    tick = changed[tick_index]
    event = next(
        event for event in tick["raw_events"]
        if event["channel"] == "T2" and event["quality"] == "good"
        and (event["channel"], event["conversion_id"], event["source_id"]) not in produced
    )
    assert tick["now_s"] == 0.8
    event["available_time_s"] = math.nextafter(tick["now_s"], math.inf)
    ledger = ObservationLedger()
    before = ledger.canonical_prefix_digest(tick["now_s"])
    with pytest.raises(ValueError, match="future leakage detected"):
        ledger.ingest([evaluator._coerce_input_event_for_replay(event)], tick["now_s"])
    assert ledger.canonical_prefix_digest(tick["now_s"]) == before
    result = replay_trace(changed, config)
    assert result.passed is False
    assert result.journal_prefix_count == result.unique_conversions
    assert result.mismatches[0]["tick_index"] == tick_index
    assert "future leakage detected" in result.mismatches[0]["diffs"]["input"]["reason"]


def test_plant_holds_a_conversion_until_its_exact_availability():
    available_s = 0.27  # First P_a conversion after its aperture and transport delay.
    before_s = math.nextafter(available_s, -math.inf)
    plant = CoupledCryoPlant(make_benchmark_scenarios()[0])
    ledger = ObservationLedger()
    ledger.ingest(plant.observe(), 0.0)

    state = plant.advance(0.0, dt_s=before_s)
    assert state.now_s == before_s
    assert all(ev.available_time_s <= before_s for ev in plant.observe())

    state = plant.advance(0.0, dt_s=0.2)
    events = ledger.ingest(plant.observe(), state.now_s)
    assert any(ev.channel == "P_a" and ev.available_time_s == available_s for ev in events)


@pytest.mark.parametrize("first_seen", [False, True])
def test_stage4_seam_settlement_off_is_revoked_at_review(_stage4_aba_bundle, first_seen):
    cfg, pcfg, _, ledger, est, witness, belief, applied, branches, lifecycle, total = _clone_bundle(_stage4_aba_bundle)

    def verify():
        return evaluator.validate_settlement_witness(
            witness, config=cfg, planner_config=pcfg, noise_config=est.noise,
            ledger=ledger, applied_powers=applied, branch_powers=branches,
            lifecycle_events=lifecycle, belief=belief, total_time_s=total, require_tail_binding=True,
        )

    assert verify()[0] is True
    reading = next(
        event for event in ledger.channel_series("P_a")
        if lifecycle["zero_confirmed_s"] < event.sample_time_s <= total
    )
    if first_seen:
        reading = replace(reading, conversion_id=max(event.conversion_id for event in ledger.events) + 1)
    frozen = ledger.canonical_prefix_digest(total)
    historical = verify_dual_branch_off(ledger, t_off_s=lifecycle["zero_confirmed_s"], t_end_s=total, max_gap_s=2.0)
    ledger.ingest([replace(reading, value=0.7)], now_s=total + 1.0)
    assert ledger.canonical_prefix_digest(total) == frozen
    assert verify_dual_branch_off(
        ledger, t_off_s=lifecycle["zero_confirmed_s"], t_end_s=total, max_gap_s=2.0,
    ) == historical
    assert verify() == (False, "POST_FREEZE_CONFLICT", None)


@pytest.mark.parametrize("support", ["initial_conflict", "initial_first_seen", "pre_first_seen", "pre_bad_temperature"])
def test_stage4_seam_aba_revokes_off_if_conflict_arrives_on_heated_shelf(_stage4_aba_bundle, support):
    cfg, pcfg, plant, ledger, est, witness, _, applied, branches, lifecycle, total = _clone_bundle(_stage4_aba_bundle)
    original = next(
        event for event in ledger.channel_series("P_a")
        if lifecycle["zero_confirmed_s"] < event.sample_time_s < total
    )

    class LateInitialOffConflict(_AbaPlantProxy):
        delivered = False

        def observe(self):
            events = super().observe()
            if self._heated and not self.delivered:
                reading = original
                if support in ("pre_first_seen", "pre_bad_temperature"):
                    channel = "T2" if support == "pre_bad_temperature" else "P_a"
                    reading = ledger.channel_series(channel)[-4]
                    assert reading.sample_time_s > total
                if support != "initial_conflict":
                    reading = replace(reading, conversion_id=1_000_000)
                if support == "pre_bad_temperature":
                    events.append(replace(reading, quality="bad", value=math.nan))
                else:
                    events.append(replace(reading, value=0.7))
                self.delivered = True
            return events

    proxy = LateInitialOffConflict(plant, match_env_t1_k=40.0, match_env_t_screen_k=45.0)
    result = run_terminal_stationary_shelves_post_freeze(
        proxy, ledger, est, cfg, shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0, max_shelf_s=180.0, slope_limit_k_per_min=0.08,
        settlement_witness=witness, planner_config=pcfg, applied_powers=applied,
        branch_powers=branches, lifecycle_events=lifecycle,
    )
    controls = result["terminal_stationary_controls"]

    assert proxy.delivered
    assert controls["control_heating_allowed"] is True
    if support == "pre_bad_temperature":
        assert result["initial_settlement_certified"] is True
        assert controls["temp_return_check"]["claim_eligibility"] == "POST_FREEZE_CONFLICT"
    elif support == "pre_first_seen":
        assert result["initial_settlement_certified"] is True
        assert controls["power_return_check"]["claim_eligibility"] == "POST_FREEZE_CONFLICT"
    else:
        assert result["initial_settlement_certified"] is False
        assert result["t_min_initial_k"] is None
        assert controls["initial_settlement_failure_reason"] == "POST_FREEZE_CONFLICT"
        assert controls["power_return_check"]["claim_eligibility"] == "ELIGIBLE"
    assert controls["aba_return_check"]["status"] == "unresolved"


@pytest.mark.parametrize("invalid", ["nan", "wrong_size", "nonpositive_sd"])
def test_stage4_seam_release_rejects_malformed_belief_with_complete_receipt(stage4_replay_fixture, invalid):
    _, config = stage4_replay_fixture
    ledger = ObservationLedger()
    belief = evaluator.SequentialBayesianEstimator(config).snapshot()
    ledger.ingest([], now_s=belief.now_s)
    changed = {
        "nan": {"q2_mean_w": (float("nan"), *belief.q2_mean_w[1:])},
        "wrong_size": {"q2_mean_w": belief.q2_mean_w[:-1]},
        "nonpositive_sd": {"q2_sd_w": (0.0, *belief.q2_sd_w[1:])},
    }
    receipt = evaluator.verify_release_by_replay(ledger, [], config, replace(belief, **changed[invalid]))
    assert receipt["passed"] is False
    assert receipt["numeric_match"] is False
    assert receipt["verified_at_freeze"] is False
    assert receipt["claim_eligibility"] == "UNVERIFIED"
    assert receipt["ledger_digest"] == ledger.canonical_prefix_digest(belief.now_s)[0]


def test_stage4_seam_strict_decisions_reject_unobserved_freeze():
    from test_adaptive_oed_clock_replay import _run_scripted_closed_loop

    config, trace, records, *_ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)
    between_ticks_s = 0.5 * (trace[-2]["now_s"] + trace[-1]["now_s"])
    receipt = evaluator.verify_closed_loop_decisions_by_replay(
        trace, config, lambda _cfg: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=records, freeze_s=between_ticks_s,
    )
    assert receipt["actions_matched"] is True
    assert receipt["verified_at_freeze"] is False
    assert receipt["passed"] is False
    assert receipt["claim_eligibility"] == "UNVERIFIED"


@pytest.mark.parametrize("during_review", [False, True])
def test_strict_evaluator_rejects_future_input_at_its_delivery_tick(during_review):
    from test_adaptive_oed_clock_replay import _run_scripted_closed_loop

    config, trace, records, *_ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)
    reading = next(ev for ev in trace[0]["raw_events"] if ev["channel"] == "T2")
    tick = trace[4]
    assert tick["now_s"] == 0.8
    tick["raw_events"].append({
        **reading, "conversion_id": 10000,
        "available_time_s": math.nextafter(tick["now_s"], math.inf),
    })
    verdict = evaluator.verify_closed_loop_decisions_by_replay(
        trace, config, lambda _cfg: Oed2Planner(clock_fn=lambda: 0.0),
        decision_records=records, require_clock_witness=True,
        freeze_s=trace[3]["now_s"] if during_review else None,
    )
    assert verdict["passed"] is False
    assert verdict["verified_at_freeze"] is False
    assert verdict["claim_eligibility"] == "UNVERIFIED"
    assert verdict["mismatches"] == [
        {"tick_index": 4, "field": "trace.raw_events", "reason": "future_input_event"}
    ]


@pytest.mark.parametrize(
    ("corruption", "reason"),
    [
        ("missing", "non_sequential_tick_index"),
        ("duplicate", "non_sequential_tick_index"),
        ("renumbered_rows", "non_sequential_tick_index"),
        ("renumbered_all", "missing_control_tick"),
        ("explicit_clock", "non_sequential_tick_index"),
        ("decision_clock", "non_sequential_tick_index"),
        ("witness_time", "review_witness_now_s_mismatch"),
    ],
)
def test_strict_evaluator_cannot_skip_a_tick_with_post_freeze_conflict(corruption, reason):
    from test_adaptive_oed_clock_replay import _run_scripted_closed_loop

    config, trace, records, *_ = _run_scripted_closed_loop(schedule={}, max_horizon_s=2.0)
    freeze_s = trace[7]["now_s"]
    original = next(ev for ev in trace[0]["raw_events"] if ev["channel"] == "T2")
    trace[8]["raw_events"].append({**original, "value": original["value"] + 0.7})
    witnesses = [copy.deepcopy(row["clock_witness"]) for row in trace]

    def verify(review_s=None):
        return evaluator.verify_closed_loop_decisions_by_replay(
            trace, config, lambda _cfg: Oed2Planner(clock_fn=lambda: 0.0),
            decision_records=records, clock_witnesses=witnesses, require_clock_witness=True,
            freeze_s=freeze_s, review_s=review_s,
        )

    assert verify()["claim_eligibility"] == "POST_FREEZE_CONFLICT"
    if corruption in ("missing", "renumbered_rows", "renumbered_all"):
        del trace[8], records[8], witnesses[8]
        if corruption != "missing":
            for index in range(8, len(trace)):
                trace[index]["tick_index"] = index
                if corruption == "renumbered_all":
                    trace[index]["clock_witness"]["tick_index"] = index
                    records[index]["clock_witness"]["tick_index"] = index
                    witnesses[index]["tick_index"] = index
    elif corruption == "duplicate":
        trace[8]["tick_index"] = 7
    elif corruption == "decision_clock":
        records[8]["clock_witness"]["tick_index"] = 723
    elif corruption == "explicit_clock":
        witnesses[8]["tick_index"] = 723
    else:
        witnesses[8]["now_s"] = 10.0
    receipt = verify()
    assert receipt["passed"] is False
    assert receipt["claim_eligibility"] == "UNVERIFIED"
    assert reason in receipt["mismatches"][0]["reason"]
    assert verify(review_s=freeze_s)["passed"] is True
