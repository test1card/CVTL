"""Numerical and qualification gates for the offline R4 and Blackman modules."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import struct
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed import confirmation_dispatcher as dispatcher
from formal.adaptive_oed import rmax_blackman, settlement_v2
from formal.adaptive_oed.contracts import (
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
)
from formal.adaptive_oed.physics import B2A_NAT17_MID_T_GRID_K
from formal.adaptive_oed.planner import Oed2Planner
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios

_FIRST_LOOK_S = 3200.0
_EXACT_SINGLE_TAIL = settlement_v2.SequentialSettlementConfig(
    tail_envelope_class="single_exp", tail_remainder_bounds_k=(0.0, 0.0, 0.0),
)


@pytest.mark.parametrize("case", ["CE1", "CE2"])
def test_settlement_discrete_screen_cascade(case: str) -> None:
    times = np.arange(3700.0, 5200.125, 0.125)
    weights = settlement_v2.compute_ols_drift_weights(times)
    if case == "CE1":
        elapsed = times - 5200.0
        x = np.exp(-elapsed / 900.0)
        y = 8.0 * np.exp(-elapsed / 1200.0) - 3.0 * x
        expected = 5.000000
    else:
        elapsed = times - 900.0 * math.log(252.0 / 218.0)
        x = 218.0 * np.exp(-elapsed / 900.0)
        y = 872.0 * np.exp(-elapsed / 1200.0) - 3.0 * x
        expected = 10.417712
    screen, stage1, coupling, poles = settlement_v2.bound_2pole_screen_cascade_discrete(
        t_scr=times,
        w_scr=weights,
        d_scr_upper_k=float(weights @ y),
        t_t1=times,
        w_t1=weights,
        d_t1_upper_k=float(weights @ x),
        t_end_s=5200.0,
    )
    assert y[-1] == pytest.approx(expected, abs=5e-7)
    assert screen == pytest.approx(y[-1], abs=2e-12)
    assert stage1 == pytest.approx(x[-1], abs=2e-12)
    assert poles == (900.0, 1200.0)
    # 2.07613 is the continuous OLS reference. On this inclusive 8 Hz grid,
    # the exact discrete coefficient differs in the fifth decimal place.
    assert coupling == pytest.approx(2.076159353386, abs=1e-10)
    assert coupling == pytest.approx(2.07613, abs=3e-5)


def test_settlement_cascade_equal_reversed_and_thinned_timestamps() -> None:
    times = np.arange(0.0, 1500.125, 0.125)
    weights = settlement_v2.compute_ols_drift_weights(times)
    coupling = settlement_v2.cascade_coupling_coeff_discrete
    equal = coupling(times, weights, 1000.0, 1000.0)
    assert equal == pytest.approx(1.86075414, abs=1e-8)
    assert coupling(times, weights, 999.999, 1000.0) == pytest.approx(equal, abs=2e-6)
    assert coupling(times, weights, 1000.001, 1000.0) == pytest.approx(equal, abs=2e-6)

    elapsed = times - 1500.0
    x = 0.4 * np.exp(-elapsed / 900.0)
    y = 0.8 * np.exp(-elapsed / 600.0) + 3.0 * x
    positive_tail = {"tail_envelope_class": "single_exp", "tail_origin_s": 0.0}
    rho = settlement_v2.rho_discrete_ols(times + 1, weights, 600.0, **positive_tail)
    assert rho * (weights @ y) + coupling(times, weights, 900.0, 600.0) * x[-1] == pytest.approx(y[-1])

    thin = np.r_[np.arange(0.0, 750.0, 1.0), times[times >= 750.0]]
    thin_weights = settlement_v2.compute_ols_drift_weights(thin)
    assert settlement_v2.rho_discrete_ols(thin + 1, thin_weights, 1200.0, **positive_tail) > 2.0595
    assert settlement_v2.rho_mean600_discrete_ols(times + 1, weights, 1200.0, **positive_tail) == pytest.approx(2.672034829324)


@pytest.fixture(scope="module")
def settlement_samples() -> dict[str, list[settlement_v2.CausalSample]]:
    times = np.arange(0.0, _FIRST_LOOK_S + 0.125, 0.125)
    return {
        channel: [(float(t), float(t), value, i, 0.0) for i, t in enumerate(times)]
        for channel, value in (("t2", 3.2), ("t_scr", 82.0), ("t1", 48.0), ("tf_top", 3.3))
    }


def _v26_settlement_look(
    samples: dict[str, list[settlement_v2.CausalSample]], *, now: float = _FIRST_LOOK_S, **qualification,
) -> settlement_v2.SequentialLookResult:
    # This synthetic fixture declares a positive single-exponential tail.
    options = {
        "branch_a_off_confirmed": True, "branch_b_off_confirmed": True,
        "cfg": _EXACT_SINGLE_TAIL,
    } | qualification
    return settlement_v2.evaluate_r4_seq1500_look(
        look_index=0, scheduled_s_k=options["cfg"].look_times_s[0], t_off_s=0.0, t_now_s=now,
        t2_samples=samples["t2"], t_scr_samples=samples["t_scr"], t1_samples=samples["t1"],
        tf_top_samples=samples["tf_top"], **options,
    )


def _settlement_look(samples: dict[str, list[settlement_v2.CausalSample]]) -> settlement_v2.SequentialLookResult:
    # The unchanged C1 projection test supplies a recorded v2.2 diagnostic grid.
    cfg = replace(
        _EXACT_SINGLE_TAIL, look_times_s=(2000.0, 2200.0, 2400.0),
        ols_window_s=1500.0, shape_sub_window_s=750.0, eq_tol_primary_k=0.010,
    )
    return _v26_settlement_look(samples, now=2000.0, cfg=cfg)


def test_settlement_default_and_causal_reaudit(settlement_samples) -> None:
    config = settlement_v2.SequentialSettlementConfig()
    assert config.look_times_s == (3200.0, 3400.0, 3600.0)
    assert config.ols_window_s == 2400.0 and config.shape_sub_window_s == 1200.0
    assert config.eq_tol_primary_k == 0.005
    assert config.z_seq == pytest.approx(2.1361564, abs=4e-9)
    assert config.gm_harmonics == (1, 2, 3)
    assert settlement_v2.R4_SAMPLE_INTERVAL_S == 0.125
    assert settlement_v2.R4_HORIZON_S == 7200.0
    planner = settlement_v2.build_sequential_r4_planner_class()
    assert inspect.signature(planner).parameters["require_eq_proximity_for_settle"].default is True
    live = _v26_settlement_look(settlement_samples)
    right_after = math.nextafter(_FIRST_LOOK_S, math.inf)
    full_log = {
        key: [
            (_FIRST_LOOK_S, right_after, 90.0, samples[-1][3], 0.0),
            *samples,
            (_FIRST_LOOK_S + 1.0, _FIRST_LOOK_S + 1.0, 99.0, 50_000, 0.0),
        ]
        for key, samples in settlement_samples.items()
    }
    replay = _v26_settlement_look(full_log)
    assert live.settled_accepted
    assert live.drift_verified_5mK
    assert live.equilibrium_proximity_verified_10mK and live.equilibrium_proximity_verified_15mK
    assert live.t_min_initial_uncertainty_verified is False
    assert replay == live
    assert struct.pack("!d", live.u_seq_guarded_k) == struct.pack("!d", replay.u_seq_guarded_k)


def test_settlement_mean_uses_same_irregular_weights_as_its_uncertainty(settlement_samples) -> None:
    samples = settlement_samples.copy()
    samples["t2"] = [
        (t, at, 3.204 if t < 2900.0 else 3.200, cid, aperture)
        for t, at, _, cid, aperture in samples["t2"]
        if not (2600.0 <= t < 2900.0 and cid % 8 == 0)
    ]
    result = _v26_settlement_look(samples)
    tail = [row[2] for row in samples["t2"] if row[0] >= 2600.0]
    assert result.two_block_ok
    assert result.two_block_abs_k == pytest.approx(0.004)
    assert result.t_min_est_k == pytest.approx(float(np.mean(tail)), abs=1e-12)
    assert result.t_min_est_k != pytest.approx(3.202)


def test_settlement_cooling_rate_requires_full_elapsed_span() -> None:
    controller = settlement_v2.build_sequential_r4_planner_class()()
    assert controller._planner_cfg.planning_settle_reserve_s == 1200.0
    assert controller._planner_cfg.max_settle_s == 3600.0
    builder = controller.estimator._builder
    builder._t2_times = [i * 0.125 for i in range(8)]
    builder._t2_vals = [5.0 - 0.01 * t for t in builder._t2_times]
    assert builder.latest_cooling_rate_k_per_s() == 0.0
    builder._t2_times = [i * 0.125 for i in range(35)]
    builder._t2_vals = [5.0 - 0.01 * t for t in builder._t2_times]
    assert builder.latest_cooling_rate_k_per_s() == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("case", "status", "reason"),
    [
        ("warm", "failed", "cold_domain_violation"),
        ("no_tf", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:Tf_top"),
        ("nan_tf", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:Tf_top"),
        ("nan_t1", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:T1"),
        ("nan_t_scr", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:T_screen"),
        ("early", "failed", "schedule_violation"),
        ("late", "failed", "schedule_violation"),
        ("unavailable", "insufficient_data", "ols_window_gap_or_short"),
    ],
)
def test_settlement_fails_closed(settlement_samples, case: str, status: str, reason: str) -> None:
    samples = settlement_samples.copy()
    if case == "warm":
        samples["t2"] = [(t, at, 90.0, cid, aperture) for t, at, _, cid, aperture in samples["t2"]]
    elif case == "no_tf":
        samples["tf_top"] = []
    elif case.startswith("nan_"):
        channel = case.removeprefix("nan_")
        channel = "tf_top" if channel == "tf" else channel
        samples[channel] = [(t, at, math.nan, cid, aperture) for t, at, _, cid, aperture in samples[channel]]
    elif case == "unavailable":
        samples["t2"] = [
            (t, at + 5.0 if at > 3195.0 else at, value, cid, aperture)
            for t, at, value, cid, aperture in samples["t2"]
        ]
    now = {"early": 3100.0, "late": 3200.2}.get(case, _FIRST_LOOK_S)
    result = _v26_settlement_look(samples, now=now)
    assert result.status == status
    assert reason in result.reason
    assert not result.settled_accepted
    assert not result.equilibrium_proximity_verified_5mK
    assert not result.equilibrium_proximity_verified_10mK
    assert not result.equilibrium_proximity_verified_15mK


@pytest.mark.parametrize(("qualification", "reason"), [
    ({"branch_a_off_confirmed": math.nan}, "branches_not_confirmed_off"),
    ({"branch_b_off_confirmed": "False"}, "branches_not_confirmed_off"),
    ({"descent_qualified": "no"}, "unqualified_descent_lifecycle"),
    ({"cfg": settlement_v2.SequentialSettlementConfig(z_seq=0.0)}, "settlement_parameters_outside_r4_passport"),
])
def test_settlement_requires_explicit_lifecycle_and_the_frozen_passport(settlement_samples, qualification, reason):
    result = _v26_settlement_look(settlement_samples, **qualification)
    assert result.status == "failed"
    assert result.reason == reason
    assert not result.settled_accepted


@pytest.mark.parametrize("change", ["mixed_timestamp_grid", "almost_all_4hz", "wrong_reported_interval"])
def test_settlement_rejects_an_unqualified_8hz_tract(settlement_samples, change):
    samples = settlement_samples
    qualification = {}
    if change == "mixed_timestamp_grid":
        times = np.round(np.r_[np.arange(0.0, 900.0, 0.125), np.arange(900.0, 3200.01, 0.2)], 9)
    elif change == "almost_all_4hz":
        times = np.r_[0.0, 0.125, np.arange(0.25, 3200.01, 0.25)]
    else:
        qualification["ls218_poll_interval_s"] = 0.2
        times = None
    if times is not None:
        samples = {
            channel: [(float(t), float(t), rows[0][2], i, 0.0) for i, t in enumerate(times)]
            for channel, rows in settlement_samples.items()
        }
    result = _v26_settlement_look(samples, **qualification)
    assert result.status == "failed"
    assert result.reason == "unqualified_t2_cadence_for_r4"
    assert not result.settled_accepted


@pytest.mark.parametrize(("channels", "reported"), [
    (("t1",), "T1"),
    (("t_scr",), "T_screen"),
    (("tf_top",), "Tf_top"),
    (("t1", "t_scr", "tf_top"), "T1,T_screen,Tf_top"),
])
def test_settlement_rejects_2hz_on_each_required_auxiliary_channel(settlement_samples, channels, reported):
    samples = settlement_samples | {name: settlement_samples[name][::4] for name in channels}
    look = _v26_settlement_look(samples)
    assert look.status == "failed"
    assert look.reason == f"unqualified_r4_cadence:{reported}"
    assert not look.settled_accepted


@pytest.mark.parametrize(("channel", "label", "keep"), [
    ("t1", "T1", lambda t, cid: t < 900.0 or cid % 4 == 0),
    ("t_scr", "T_screen", lambda t, cid: not 810.0 <= t < 3190.0),
    ("tf_top", "Tf_top", lambda t, cid: t >= 10.0),
    ("t_scr", "T_screen", lambda t, cid: t < 3140.0 or cid % 4 == 0),
    ("t1", "T1", lambda t, cid: t >= 500.0 or cid % 4 == 0),
])
def test_settlement_rejects_partial_interval_coverage(settlement_samples, channel, label, keep):
    samples = settlement_samples | {
        channel: [row for row in settlement_samples[channel] if keep(row[0], row[3])],
    }
    look = _v26_settlement_look(samples)
    assert not look.settled_accepted
    assert label in look.reason


@pytest.mark.parametrize("arm", dispatcher.COMPARISON_ARMS)
def test_common_r4_inhibits_live_heating_and_latches_the_abort(arm):
    scenario = next(item for item in make_benchmark_scenarios() if item.scenario_id == "dev_01_nominal")
    config = PlantConfig(
        ls218_poll_interval_s=settlement_v2.R4_SAMPLE_INTERVAL_S, max_horizon_s=settlement_v2.R4_HORIZON_S,
    )
    controller = dispatcher.build_dispatcher_controller(arm, config)
    plant = CoupledCryoPlant(scenario, config)
    ledger = ObservationLedger()
    for _ in range(10):
        state = plant.advance(5.0)
    assert state.last_applied_power_w > 0.0
    unknown = replace(state, actuator_mode="UNKNOWN", tripped=None)
    action = controller.step(unknown, [], ledger)
    assert action.power_w == 0.0
    assert action.actuator_mode == "TRIP"
    assert action.menu_id == "external_status_inhibit"
    assert action.stopping_decision.status == "incomplete"
    assert not controller.r4_completed
    assert controller.step(state, [], ledger) == action
    interrupted = plant.advance(action.power_w, actuator_mode=action.actuator_mode)
    assert interrupted.power_a_w == interrupted.power_b_w == 0.0


def test_common_r4_trips_if_applied_power_resumes_after_confirmed_off():
    scenario = next(item for item in make_benchmark_scenarios() if item.scenario_id == "dev_01_nominal")
    config = PlantConfig(
        t_init_k=24.0, ls218_poll_interval_s=settlement_v2.R4_SAMPLE_INTERVAL_S,
        max_horizon_s=settlement_v2.R4_HORIZON_S,
    )
    controller = dispatcher.build_dispatcher_controller("ClassicFeedback", config)
    plant = CoupledCryoPlant(replace(scenario, seed=1001), config)
    ledger = ObservationLedger()
    state = plant.state()
    while controller.off_time_s is None and state.now_s < 200.0:
        action = controller.step(state, ledger.ingest(plant.observe(), state.now_s), ledger)
        state = plant.advance(action.power_w, actuator_mode=action.actuator_mode)
    assert controller.off_time_s is not None
    assert state.power_a_w == state.power_b_w == 0.0
    resumed = replace(state, power_b_w=0.25, last_applied_power_w=0.25)
    action = controller.step(resumed, [], ledger)
    assert action.actuator_mode == "TRIP"
    assert action.power_w == 0.0
    assert action.reason == "applied_power_resumed_after_confirmed_off"
    assert not controller.r4_completed


def test_terminal_timeout_cannot_complete_r4_scientifically(monkeypatch) -> None:
    config = PlantConfig(ls218_poll_interval_s=0.125, max_horizon_s=7200.0)
    controller = dispatcher.build_dispatcher_controller("B3_oed2", config, settlement_cfg=_EXACT_SINGLE_TAIL)
    scenario = next(item for item in make_benchmark_scenarios() if item.scenario_id == "dev_01_nominal")
    state = replace(CoupledCryoPlant(scenario, config).state(), now_s=3600.0)
    witness = controller._settlement_result(state, "settlement_timeout")
    native = ControlAction(
        power_w=0.0, mode="stop", reason="settlement_timeout", lifecycle_phase="RUN_COMPLETE",
        settlement_witness=witness,
    )
    monkeypatch.setattr(controller._controller, "step", lambda *_: native)
    action = controller.step(state, [], ObservationLedger())
    assert not controller.r4_completed
    assert action.stopping_decision.status == "incomplete"
    assert action.settlement_witness.status == "unresolved_settlement"
    assert action.settlement_witness.reason == "settlement_timeout"
    snapshot = _snapshot_probe(SimpleNamespace(belief=_snap_belief), ObservationLedger())
    bands = dispatcher.score_frozen_descent(
        snapshot, _OBSERVED_DESCENT, np.ones(len(_OBSERVED_DESCENT)), tripped_or_inhibited=False,
        completed=controller.r4_completed,
    )
    assert {band["status"] for band in bands.values()} == {"RUN_INCOMPLETE"}


def test_v26_rejects_a_look_without_time_for_the_completion_tick() -> None:
    config = PlantConfig(ls218_poll_interval_s=0.125, max_horizon_s=7200.0)
    controller = dispatcher.build_dispatcher_controller("B3_oed2", config, settlement_cfg=_EXACT_SINGLE_TAIL)
    scenario = next(item for item in make_benchmark_scenarios() if item.scenario_id == "dev_01_nominal")
    state = replace(CoupledCryoPlant(scenario, config).state(), now_s=7200.0)
    controller.off_time_s = state.now_s - _FIRST_LOOK_S
    controller.off_tick_idx = round(controller.off_time_s / config.dt_control_s)
    controller.tick_index = round(state.now_s / config.dt_control_s)
    ledger = ObservationLedger()
    ledger.ingest([], state.now_s)
    witness = controller._evaluate_look(state, controller.belief(), ledger)
    assert not witness.settled and witness.reason == "no_completion_tick_after_r4_look"
    assert not controller.r4_completed


def test_classic_feedback_distinguishes_sources_with_the_same_conversion_id() -> None:
    config = PlantConfig(t_init_k=24.0)
    scenario = next(item for item in make_benchmark_scenarios() if item.scenario_id == "dev_01_nominal")
    state = replace(CoupledCryoPlant(scenario, config).state(), now_s=1.0, t2_latest_k=23.90)
    controller = dispatcher._build_classic_feedback_controller(config)
    samples = [
        InputEvent("T2_primary", 5, 0.0, 0.0, 0.0, 24.0, "K", source_id="source-a"),
        InputEvent("T2", 6, 0.5, 0.5, 0.0, 23.95, "K", source_id="source-a"),
        InputEvent("T2", 5, 1.0, 1.0, 0.0, 23.90, "K", source_id="source-b"),
    ]
    controller._ingest_lifecycle_samples(state, samples[:2])
    controller._ingest_lifecycle_samples(state, samples[2:])
    expected = [(event.sample_time_s, event.value) for event in samples]
    assert list(controller._classic_t2) == expected
    assert controller._classic_rate_k_per_s == pytest.approx(0.100)
    controller._ingest_lifecycle_samples(state, samples)
    assert list(controller._classic_t2) == expected
    assert controller._classic_rate_k_per_s == pytest.approx(0.100)


def _blackman(
    end_s: float, left_s: float, right_s: float, *, rebound_at_s: float = math.inf, protocol: str = "E1",
    tol_k: float = rmax_blackman.PASSPORT_TOL_K,
    max_qualified_gap_s: float = rmax_blackman.MAX_QUALIFIED_GAP_S, time_offset_s: float = 0.0,
):
    time_s = np.arange(0.0, end_s + 0.125, 0.125)
    temperatures = np.where(time_s >= rebound_at_s, 20.350, 20.0)
    return rmax_blackman.evaluate_rmax_blackman_v2(
        time_s + time_offset_s, temperatures, t_eval_start_s=left_s + time_offset_s,
        t_eval_end_s=right_s + time_offset_s, protocol=protocol, tol_k=tol_k,
        max_qualified_gap_s=max_qualified_gap_s,
    )


@pytest.mark.parametrize(("left", "right", "missing"), [(3.375, 26.720, "right"), (3.280, 26.625, "left")])
def test_blackman_e1_checks_real_buffers(left: float, right: float, missing: str) -> None:
    result = _blackman(30.0, left, right)
    assert result["verdict"] == result["verdict_full"] == "UNRESOLVED"
    assert result["full_unqualified_reason"] == "eval_window_endpoint_buffer_lt_3p375s"
    assert not result["eval_endpoint_audit"][f"{missing}_buffer_ok"]
    assert result["eval_endpoint_audit"][f"{missing}_buffer_s"] == pytest.approx(3.280)


def test_blackman_e1_accounts_for_a_gap_straddling_buffer_edge() -> None:
    times = np.r_[0.0, np.arange(0.255, 31.0, 0.125)]
    result = rmax_blackman.evaluate_rmax_blackman_v2(
        times, np.full_like(times, 3.2), t_eval_start_s=3.376, t_eval_end_s=26.720,
    )
    assert result["max_qualified_support_gap_s"] == pytest.approx(0.255)
    assert result["full_unqualified_reason"] == "gap_exceeds_qualified_limit"
    assert result["verdict_full"] == "UNRESOLVED"


def test_blackman_e1_endpoint_and_gm_band() -> None:
    assert rmax_blackman.DEFAULT_F_BAND_HZ == (0.95, 1.35)
    assert rmax_blackman.DEFAULT_HARMONICS == (1, 2, 3)
    result = _blackman(31.0, 3.375, 26.720)
    assert result["last_center_s"] == 26.720
    assert result["eval_endpoint_audit"]["explicit_right_endpoint_evaluated"]
    assert result["eval_endpoint_audit"]["right_floor_gap_s"] == pytest.approx(0.095)
    assert result["verdict"] == result["verdict_full"] == "PASS"
    assert result["harmonic_bound_meta"]["b_max_all_mk"] == pytest.approx(0.0156, abs=0.0003)
    floored = _blackman(31.0, 3.375, 26.625, rebound_at_s=26.875)
    assert floored["verdict_full"] == "UNRESOLVED"
    rebound = _blackman(31.0, 3.375, 26.720, rebound_at_s=26.875)
    assert rebound["last_center_s"] == 26.720
    assert rebound["verdict"] == rebound["verdict_full"] == "FAIL"


def test_blackman_e2_reports_interior_without_promoting_full() -> None:
    result = _blackman(30.0, 0.0, 30.0, protocol="E2")
    assert result["verdict"] == result["verdict_full"] == "UNRESOLVED"
    assert result["rmax_full_status"] == "UNRESOLVED"
    assert result["verdict_interior"] == "PASS"
    assert result["full_qualified"] is False
    assert result["n_centers_interior"] > 0
    low_rate_t = np.arange(31.0)
    low_rate = rmax_blackman.evaluate_rmax_blackman_v2(
        low_rate_t, np.full_like(low_rate_t, 20.0), t_eval_start_s=3.375, t_eval_end_s=26.720,
    )
    assert low_rate["verdict"] == low_rate["verdict_full"] == "UNRESOLVED"


def test_blackman_e2_preserves_certified_interior_failure() -> None:
    # Independent oracle case 6: 350 mK rebound at 17 s with no buffers.
    times = np.arange(0.0, 30.125, 0.125)
    temperatures = 4.2 + 0.350 * (times >= 17.0)
    result = rmax_blackman.evaluate_rmax_blackman_v2(times, temperatures, protocol="E2")
    assert result["verdict"] == result["verdict_interior"] == result["verdict_full"] == "FAIL"
    assert result["rmax_full_status"] == "FAIL"
    assert result["interior_qualified"] is True
    assert result["full_qualified"] is False
    assert result["full_unqualified_reason"] == "e2_interior_only"


@pytest.mark.parametrize("override", [
    {"tol_k": 0.30}, {"q_k": 0.0}, {"f_band_hz": (0.95, 1.25)},
    {"a_gm_sum_k": 0.0}, {"correct_irregular": "never"},
])
def test_blackman_custom_operator_parameters_cannot_publish_a_pass(override) -> None:
    times = np.arange(0.0, 31.0, 0.125)
    result = rmax_blackman.evaluate_rmax_blackman_v2(
        times, np.full_like(times, 20.0), t_eval_start_s=3.375, t_eval_end_s=26.720, **override,
    )
    assert result["verdict"] == result["verdict_full"] == "UNRESOLVED"
    assert result["reason"] == "operator_parameters_outside_calibrated_passport"


@pytest.mark.parametrize(("panel", "seed"), [
    ("panel-b", 810000), ("panel-c-v2", 820000), ("panel-d-v2", 20261001),
    ("open", 810000), ("open", 820000), ("open", 830000), ("open", 20261001),
    ("c2", 1001),
])
def test_dispatcher_locks_panel_selection_and_seed_namespaces(panel: str, seed: int) -> None:
    # This calls only the lock. No jobs are constructed for these requests.
    with pytest.raises(dispatcher.ConfirmationLockError):
        dispatcher.enforce_confirmation_lock(panel=panel, planned_seeds=(seed,))
    if panel == "c2":
        with pytest.raises(dispatcher.ConfirmationLockError):
            dispatcher.enforce_confirmation_lock(panel="open", planned_seeds=(1001,), scenario_id="C2")


@pytest.mark.parametrize("field", ["panel", "scenario_id", "stage_review_receipt_sha256"])
@pytest.mark.parametrize("value", [True, False, 8, b"open"])
def test_dispatcher_rejects_nonstring_lock_arguments(field: str, value: bool | int | bytes) -> None:
    arguments = {"panel": "open", field: value}
    with pytest.raises(dispatcher.ConfirmationLockError, match=field):
        dispatcher.enforce_confirmation_lock(planned_seeds=(1001,), **arguments)


def test_dispatcher_open_lock_has_explicit_optional_digest_contract() -> None:
    assert dispatcher.enforce_confirmation_lock(
        panel="open", planned_seeds=(1001,), scenario_id="dev_01_nominal",
    ) == (1001,)
    with pytest.raises(dispatcher.ConfirmationLockError, match="stage_review_receipt_sha256"):
        dispatcher.enforce_confirmation_lock(panel="open", planned_seeds=(1001,), stage_review_receipt_sha256=None)
    for bad_scenario in (None, "", " "):
        with pytest.raises(dispatcher.ConfirmationLockError, match="scenario_id"):
            dispatcher.enforce_confirmation_lock(panel="open", planned_seeds=(1001,), scenario_id=bad_scenario)


@pytest.mark.parametrize("with_fake_signature", [False, True])
def test_dispatcher_sha_of_self_declared_approval_does_not_unlock(tmp_path: Path, with_fake_signature: bool) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"stage_review": 4, "verdict": "PASS", "signed": True}), encoding="utf-8")
    digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
    signature = None
    if with_fake_signature:
        signature = tmp_path / "receipt.sig"
        signature.write_text("self-declared signature", encoding="utf-8")
    with pytest.raises(dispatcher.ConfirmationLockError):
        dispatcher.enforce_confirmation_lock(
            panel="panel-b", planned_seeds=(810000,), unlock_confirmation_panels=True,
            stage_review_receipt=receipt, stage_review_receipt_sha256=digest,
            stage_review_signature=signature, qualification_request={},
        )


def test_dispatcher_open_cli_runs_only_open_synthetic_telemetry(capsys) -> None:
    assert dispatcher.main(["--panel", "open", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["panel"] == "open" and plan["dry_run"]
    assert plan["seeds"] == [1001]
    assert plan["horizon_s"] == 7200.0
    assert dispatcher.main(["--panel", "open", "--horizon-s", "2"]) == 0
    run, = json.loads(capsys.readouterr().out)["runs"]
    assert (run["seed"], run["origin"], run["run_complete"]) == (1001, "test_only", False)
    assert run["t_init_k"] == 300.0
    assert run["run_complete"] is False
    assert all(band["status"] == "RUN_INCOMPLETE" for band in run["temperature_bands"].values())
    assert run["resources_vs_reference"]["status"] in ("UNDEFINED", "PROTOCOL_INCOMPARABLE")
    assert run["rmax"]["verdict_full"].upper() == "UNRESOLVED"


@pytest.mark.parametrize(("energy", "elapsed", "reference_energy", "status"), [
    (98.0, 102.0, 100.0, "MATCHED_RESOURCES"),
    (102.0, 98.0, 100.0, "MATCHED_RESOURCES"),
    (102.000001, 100.0, 100.0, "NEAR_BUDGET_UNMATCHED"),
    (110.0, 98.0, 100.0, "NEAR_BUDGET_UNMATCHED"),
    (111.0, 100.0, 100.0, "RESOURCE_UNMATCHED"),
    (100.0, 103.0, 100.0, "RESOURCE_UNMATCHED"),
    (100.0, 100.0, 0.0, "UNDEFINED"),
    (0.0, 100.0, 100.0, "UNDEFINED"),
    (-1.0, 100.0, 100.0, "UNDEFINED"),
    (True, 100.0, 100.0, "UNDEFINED"),
    (math.nan, 100.0, 100.0, "UNDEFINED"),
    (math.nextafter(98.0, -math.inf), 100.0, 100.0, "NEAR_BUDGET_UNMATCHED"),
    (math.nextafter(102.0, math.inf), 100.0, 100.0, "NEAR_BUDGET_UNMATCHED"),
    (100.0, math.nan, 100.0, "UNDEFINED"),
])
def test_dispatcher_classifies_resources(energy: float, elapsed: float, reference_energy: float, status: str) -> None:
    result = dispatcher.classify_resources(energy, elapsed, reference_energy, 100.0, **_SAME_PROTOCOL)
    assert result["status"] == status
    if status != "UNDEFINED":
        assert result["r_E"] == energy / reference_energy
        assert result["r_t"] == elapsed / 100.0


_SAME_PROTOCOL = {
    "stopping_rule_id": settlement_v2.R4_STOPPING_RULE_ID,
    "reference_stopping_rule_id": settlement_v2.R4_STOPPING_RULE_ID,
    "cadence_hz": 8.0, "reference_cadence_hz": 8.0,
    "protocol_digest": "a" * 64, "reference_protocol_digest": "a" * 64,
    "completed": True, "reference_completed": True,
}


@pytest.mark.parametrize(("override", "status", "reason"), [
    ({"stopping_rule_id": "legacy"}, "PROTOCOL_INCOMPARABLE", "stopping_rule_id_mismatch"),
    ({"cadence_hz": 5.0}, "PROTOCOL_INCOMPARABLE", "cadence_hz_mismatch"),
    ({"cadence_hz": None, "completed": False}, "PROTOCOL_INCOMPARABLE", "run_cadence_hz_missing_or_invalid"),
    ({"reference_protocol_digest": "b" * 64}, "PROTOCOL_INCOMPARABLE", "protocol_digest_mismatch"),
    ({"reference_protocol_digest": None}, "PROTOCOL_INCOMPARABLE", "reference_protocol_digest_missing_or_invalid"),
    ({"completed": False}, "UNDEFINED", "run_incomplete"),
    ({"reference_completed": False}, "UNDEFINED", "reference_incomplete"),
])
def test_dispatcher_resource_protocol_precedes_energy_and_time(override, status, reason) -> None:
    result = dispatcher.classify_resources(100.0, 100.0, 100.0, 100.0, **(_SAME_PROTOCOL | override))
    assert result == {"status": status, "reason": reason, "r_E": None, "r_t": None}


def _comparison_run(
    arm, *, completed=True, evaluated=True, group="common_r4", rmax_mode="E1",
    warm=False, settlement_cfg=None, time_offset=1700.0, thinned=False, ledger=None, r4_look=None,
):
    config = PlantConfig(
        t_init_k=300.0, ls218_poll_interval_s=settlement_v2.R4_SAMPLE_INTERVAL_S,
        max_horizon_s=settlement_v2.R4_HORIZON_S,
    )
    passport = settlement_cfg if settlement_cfg is not None else _EXACT_SINGLE_TAIL
    controller = dispatcher.build_dispatcher_controller(arm, config, rmax_mode=rmax_mode, settlement_cfg=passport)
    common = group == "common_r4"
    scenario, seed, run_id = "dev_01_nominal", 1001, f"open-{arm}"
    engage, off = time_offset + 3.375, time_offset + 26.720
    scheduled = passport.look_times_s[0]
    settled = off + scheduled
    off_tick = round(off / config.dt_control_s)
    eval_tick = off_tick + round(scheduled / config.dt_control_s)
    if r4_look is not None:
        scheduled, settled, eval_tick = r4_look.scheduled_s_k, r4_look.eval_time_s, r4_look.eval_tick_idx
    drift_terms = {"d_hat_full_k": 0.0003, "se_full_k": 0.0002, "b_gm_k": 0.0001, "b_init_k": 1e-8, "b_shape_k": 0.0}
    drift_base, drift = settlement_v2.r4_drift_budget_k(passport, **drift_terms)
    times = off + np.arange(round(scheduled / 0.125) + 1) * 0.125
    if thinned:
        times = times[np.arange(times.size) % 11 != 1]
    rho, rho_mean = settlement_v2.replay_r4_ols_tail_ratios(
        times, off_s=off, look_s=settled, scheduled_s=scheduled,
        cfg=replace(passport, tail_origin_s=off),
    )
    n_samples_ols = int(np.count_nonzero(times >= settled - passport.ols_window_s - 1e-9))
    b_d, b_end, b_mean = passport.tail_remainder_bounds_k
    bound_a = settlement_v2.r4_bound_k(rho, drift, b_d, b_end)
    if r4_look is not None:
        bound_a = r4_look.eq_bounds.r_eq_upper_t2_1200_k
    snapshot = dispatcher.capture_descent_snapshot(
        SimpleNamespace(belief=_snap_belief), run_id=run_id, arm=arm, scenario_id=scenario, seed=seed,
        tick_index=eval_tick, t_s=settled, ledger=ObservationLedger() if ledger is None else ledger,
        configuration={
            "protocol": controller.protocol,
            "r4_origin": {"off_time_s": off, "off_tick_idx": off_tick, "off_candidate_since_s": off},
        } if common else {},
    )
    temperatures = np.geomspace(300.0, 4.5, 128) if warm else (
        np.linspace(7.0, 4.5, 25) if evaluated else [7.0, 6.5]
    )
    bands = dispatcher.score_frozen_descent(
        snapshot, temperatures, [1.0] * len(temperatures), tripped_or_inhibited=False, completed=completed,
    )
    snapshot_sha256 = snapshot["snapshot_sha256"]
    return {
        "scenario": scenario, "seed": seed, "run_id": run_id, "arm": arm, "comparison_group": group,
        "t_init_k": config.t_init_k, "energy_j": 100.0, "elapsed_s": settled + 0.2, "run_complete": completed, "cadence_hz": 8.0,
        "stopping_rule_id": controller.stopping_rule_id if common else "legacy",
        "common_protocol": controller.protocol if common else None,
        "protocol_digest": controller.protocol_digest if common else None,
        "rmax": _blackman(31.0, 3.375, 26.720, protocol=rmax_mode, time_offset_s=time_offset),
        "temperature_bands": bands, "band_results_sha256": dispatcher._band_results_sha256(snapshot_sha256, bands),
        "snapshot": snapshot, "snapshot_sha256": snapshot_sha256,
        "descent_claim_eligibility": "ELIGIBLE",
        "rmax_claim_eligibility": "ELIGIBLE",
        "lifecycle": {
            "engage_time_s": engage, "zero_confirmed_s": off, "base_settled_s": settled,
            "phases_seen": ["ACTIVE_CONTINUOUS_HEATING", "ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED", "RUN_COMPLETE"],
            "trip_time_s": None,
        },
        "tripped_or_inhibited": False, "off_ab_confirmed": completed, "descent_quality_ok": True,
        "r4_settlement": {
            "accepted": completed, "run_complete": completed,
            "accepted_look_after_off_s": scheduled, "bound_a_1200_k": bound_a,
        },
        "settlement_looks": [asdict(r4_look)] if r4_look is not None else [{
            "settled_accepted": completed, "status": "passed", "scheduled_s_k": scheduled,
            "eval_time_s": settled, "eval_tick_idx": eval_tick, "look_index": 0,
            "off_time_s": off, "off_tick_idx": off_tick,
            "actual_elapsed_s": scheduled, "schedule_ok": True,
            "n_samples_ols": n_samples_ols, "t2_post_off_sample_times_s": times.tolist(),
            "channels_complete": True, "cold_domain_ok": True, "shape_sign_ok": True,
            "two_block_ok": True, "drift_verified_5mK": True,
            **drift_terms, "u_seq_base_k": drift_base, "u_seq_guarded_k": drift,
            "two_block_diff_k": 0.001, "two_block_abs_k": 0.001,
            "proximity_verified": True,
            "eq_bounds": {
                "channels_complete": True, "r_eq_upper_t2_1200_k": bound_a, "rho_disc_t2_1200": rho,
                "rho_mean600_t2_1200": rho_mean,
                "r_eq_upper_t2_mean600_1200_k": settlement_v2.r4_bound_k(rho_mean, drift, b_d, b_mean),
                "eq_verified_by_tol": {"5mK": {"t2_1200": True}, "10mK": {"t2_1200": True}},
                "tail_envelope_class": passport.tail_envelope_class, "tail_origin_s": off,
                "off_tick_idx": off_tick, "tail_remainder_bounds_k": passport.tail_remainder_bounds_k,
            },
        }],
    }


def test_dispatcher_separates_pair_denominators_and_legacy_group() -> None:
    runs = [
        _comparison_run("ClassicFeedback"), _comparison_run("B2_preopt", completed=False),
        _comparison_run("B3_frozen", evaluated=False), _comparison_run("B3_oed2"),
        _comparison_run("B0", group="legacy_diagnostic"),
    ]
    counts = dispatcher.compare_dispatcher_runs(runs, reference_arm="B3_oed2")
    assert counts["common_r4"] == {
        "assigned": 3, "launched": 3, "completed_qualified": 0, "matched_resources": 0, "evaluated_valid": 0,
        "evaluated_by_band": dict.fromkeys(dispatcher.TEMPERATURE_BANDS, 0),
    }
    assert counts["legacy_diagnostic"]["launched"] == 1
    assert counts["legacy_diagnostic"]["evaluated_valid"] == 0
    assert runs[-1]["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"


def test_dispatcher_rmax_e1_and_e2_preclude_matching_equal_resources() -> None:
    reference = _comparison_run("B3_oed2", rmax_mode="E1")
    run = _comparison_run("B3_frozen", rmax_mode="E2")
    assert run["energy_j"] == reference["energy_j"] and run["elapsed_s"] == reference["elapsed_s"]
    assert run["common_protocol"]["rmax_rule_id"] == reference["common_protocol"]["rmax_rule_id"]
    assert run["common_protocol"]["rmax"]["mode"] == "E2"
    assert reference["common_protocol"]["rmax"]["mode"] == "E1"
    assert run["protocol_digest"] != reference["protocol_digest"]
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert run["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"
    assert run["resources_vs_reference"]["reason"] == "protocol_digest_mismatch"
    assert counts["common_r4"]["evaluated_valid"] == 0

    reference["rmax"]["protocol"] = "E2"
    dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert run["resources_vs_reference"]["reason"] == "reference_protocol_digest_missing_or_invalid"


def test_dispatcher_rejects_actual_blackman_with_out_of_passport_tolerance() -> None:
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("B3_frozen")
    dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert run["resources_vs_reference"]["status"] == "UNDEFINED"
    run["rmax"] = _blackman(31.0, 3.375, 26.720, tol_k=0.20)
    assert run["rmax"]["tol_k"] == 0.20
    assert run["rmax"]["reason"] == "operator_parameters_outside_calibrated_passport"
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert run["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"
    assert counts["common_r4"]["evaluated_valid"] == 0


def test_dispatcher_rejects_blackman_with_a_different_gap_limit() -> None:
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("B3_frozen")
    run["rmax"] = _blackman(31.0, 3.375, 26.720, max_qualified_gap_s=0.25)
    assert run["rmax"]["verdict_full"] == "PASS"
    dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert run["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"


@pytest.mark.parametrize(("section", "key", "value"), [
    ("operator_audit", "window_dur_s", 8.0),
    ("harmonic_bound_meta", "f_band_hz", [0.95, 1.30]),
    ("harmonic_bound_meta", "harmonics", [True, 2, 3]),
    ("eval_endpoint_audit", "required_buffer_s", 3.0),
])
def test_dispatcher_rejects_conflicting_blackman_audit(section, key, value):
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("B3_frozen")
    run["rmax"][section][key] = value
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert run["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"
    assert counts["common_r4"]["evaluated_valid"] == 0


def test_dispatcher_rejects_missing_blackman_audit_after_evaluation() -> None:
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("B3_frozen")
    assert run["rmax"]["verdict_full"] == "PASS"
    del run["rmax"]["harmonic_bound_meta"]
    dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert run["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"


@pytest.mark.parametrize(("field", "value"), [
    ("n_scored", 0), ("n_scored", True), ("n_scored", 10), ("n_points", 10),
    ("support_k", [4.6, 6.0]), ("rmse_w", None), ("rmse_w", False),
    ("e_inf_w", True), ("e_2_w", None), ("observed_temperature_band_fully_covered", False),
    ("window_supported_knots_k", []),
])
def test_dispatcher_excludes_rehashed_invalid_band_metrics(field, value):
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("B3_frozen")
    bands = run["temperature_bands"]
    bands["3_6K"][field] = value
    run["band_results_sha256"] = dispatcher._band_results_sha256(run["snapshot_sha256"], bands)
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert counts["common_r4"]["evaluated_valid"] == 0
    assert counts["common_r4"]["evaluated_by_band"]["3_6K"] == 0
    assert run["band_results_integrity"] == {"status": "INVALID", "reason": "invalid_band_metrics:3_6K"}


def test_dispatcher_excludes_band_record_with_transplanted_snapshot() -> None:
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("B3_frozen")
    run["snapshot"], run["snapshot_sha256"] = reference["snapshot"], reference["snapshot_sha256"]
    run["band_results_sha256"] = dispatcher._band_results_sha256(run["snapshot_sha256"], run["temperature_bands"])
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert counts["common_r4"]["evaluated_valid"] == 0
    assert run["band_results_integrity"]["status"] == "INVALID"


def test_dispatcher_excludes_rehashed_snapshot_with_missing_estimate() -> None:
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("B3_frozen")
    payload = run["snapshot"]["payload"]
    payload["belief"]["q2_mean_w"][0] = None
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    snapshot_sha256 = hashlib.sha256(encoded.encode()).hexdigest()
    run["snapshot_sha256"] = run["snapshot"]["snapshot_sha256"] = snapshot_sha256
    run["band_results_sha256"] = dispatcher._band_results_sha256(snapshot_sha256, run["temperature_bands"])
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")
    assert counts["common_r4"]["evaluated_valid"] == 0
    assert run["band_results_integrity"] == {"status": "INVALID", "reason": "band_snapshot_estimate_nonfinite"}


def test_dispatcher_scores_four_log_temperature_bands_at_first_crossing() -> None:
    temperatures = np.array([300.0, 80.0, 120.0, 20.0, 6.0, 4.5, 6.0, 4.5])
    ref = np.ones(temperatures.size)
    estimate = np.array([1.05, 1.05, 2.0, 1.05, 1.05, 1.05, 8.0, 9.0])
    scored = dispatcher.evaluate_temperature_bands(temperatures, estimate, ref)
    assert tuple(scored) == ("3_6K", "6_20K", "20_80K", "80_280K", dispatcher.FULL_PATH_BAND)
    assert scored["3_6K"]["unsupported_cold_continuation_k"] == [3.0, 4.5]
    for band in scored.values():
        grid = dispatcher.log_temperature_grid(*band["support_k"])
        assert grid.size == band["n_points"] == 2049
        np.testing.assert_allclose(np.diff(np.log(grid)), np.log(grid[-1] / grid[0]) / 2048, rtol=0, atol=2e-15)
        assert band["status"] == "SCORED"
    assert scored["80_280K"]["e_inf_w"] == pytest.approx(0.05)
    assert scored["3_6K"]["e_2_w"] == pytest.approx(0.05)
    assert scored["20_80K"]["e_inf_w"] > 0.05


def test_dispatcher_reports_localized_feature_loss() -> None:
    response = dispatcher.check_localized_feature_response(B2A_NAT17_MID_T_GRID_K)
    assert response["center_k"] == 137.0
    assert response["fwhm_k"] == 5.0
    assert response["retained_peak"] == pytest.approx(0.2190851, abs=1e-6)
    assert response["response_at_center"] == pytest.approx(0.2189675, abs=1e-6)


_OBSERVED_DESCENT = tuple(np.linspace(300.0, 4.5, 1200))


def _snap_belief(*, supported: bool = True):
    belief = Oed2Planner().belief()
    return replace(
        belief, q2_mean_w=(1.05,) * len(belief.t_grid_k),
        visited_mask=(supported,) * len(belief.t_grid_k), q2_sensitivity_by_param={"original": 10.0},
    )


def _snapshot_probe(controller, ledger):
    return dispatcher.capture_descent_snapshot(
        controller, run_id="run-open", arm="B3_frozen", scenario_id="dev_01_nominal", seed=1001,
        tick_index=4, t_s=4.0, ledger=ledger, configuration={"rule": "R4_seq1500"},
    )


@pytest.mark.parametrize(("channel", "value", "prefix"), [
    ("P_a", 0.7, "f3a80aca747b5ad880b68e66e7681d191ce79e0b9d068bd1f6f54c982b18015f"),
    ("T2", 14.2, "dd1971e4bffc54b38e0f40a6110405ecf0d5d0d9a2941ff7ab488c3b5192fb56"),
])
@pytest.mark.parametrize("delivery", ["freeze", "late_conflict", "late_new_invalid"])
def test_dispatcher_conflicts_change_or_revoke_the_appropriate_snapshot(channel, value, prefix, delivery) -> None:
    freeze, review = 11.0, 12.0
    freeze_inputs = {
        "run_id": "seam-audit-open", "arm": "B3_frozen", "scenario_id": "dev_01_nominal",
        "seed": 1001, "tick_index": 11, "t_s": freeze, "configuration": {},
    }
    baseline = [
        InputEvent(branch, i, float(i), float(i), 0.0, 0.0, "W")
        for i in range(12)
        for branch in ("P_a", "P_b")
    ]
    baseline.append(InputEvent("T2", 6, 6.0, 6.0, 0.0, 4.2, "K"))
    original = next(event for event in baseline if event.channel == channel and event.conversion_id == 6)
    ledger = ObservationLedger()
    ledger.ingest(baseline, freeze)
    controller = SimpleNamespace(belief=_snap_belief)
    snapshot = dispatcher.capture_descent_snapshot(controller, ledger=ledger, **freeze_inputs)
    baseline_hash = "e8ed7e69635a2308af8dd3cf47796460294c3ff3b47e5190aac55d9379277e3e"
    assert snapshot["payload"]["journal_prefix_sha256"] == baseline_hash
    assert dispatcher._descent_claim_status(ledger, freeze, 1.0, freeze) == "ELIGIBLE"
    change = replace(original, available_time_s=7.0, value=value)
    if delivery == "late_new_invalid":
        # A first-seen bad/contradictory observation can also invalidate old support.
        change = replace(change, conversion_id=90, quality="bad" if channel == "T2" else "good")
    ledger.ingest([change], freeze if delivery == "freeze" else review)
    bindings = dispatcher.descent_snapshot_bindings(ledger=ledger, **freeze_inputs)
    at_freeze = delivery == "freeze"
    assert bindings["journal_prefix_schema_version"] == 2
    assert (
        bindings["journal_prefix_sha256"], bindings["journal_prefix_count"],
        bindings["journal_prefix_bad_count"], bindings["journal_prefix_conflict_count"],
    ) == (prefix if at_freeze else baseline_hash, 25, 0, int(at_freeze))
    expected = "CONFLICTING_CONVERSION" if at_freeze else "POST_FREEZE_CONFLICT"
    status = dispatcher._descent_claim_status(ledger, freeze, 1.0, review)
    assert status == expected
    assert snapshot["payload"]["journal_prefix_sha256"] == baseline_hash
    bands = dispatcher.score_frozen_descent(
        snapshot, _OBSERVED_DESCENT, np.ones(len(_OBSERVED_DESCENT)),
        tripped_or_inhibited=False, completed=True, expected_bindings=bindings, claim_eligibility=status,
    )
    assert {(band["status"], band["reason"]) for band in bands.values()} == {("SNAPSHOT_INVALID", expected)}
    for changed_side in (0, 1):
        pair = [_comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")]
        pair[changed_side]["descent_claim_eligibility"] = status
        counts = dispatcher.compare_dispatcher_runs(json.loads(json.dumps(pair)), reference_arm="B3_oed2")["common_r4"]
        assert counts["launched"] == 1
        assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


_REVIEW_OFF_S = 28.0
_REVIEW_DT_S = 0.2
_REVIEW_OFF_TICK = round(_REVIEW_OFF_S / _REVIEW_DT_S)


def _r4_review_journal(case: str = "flat", look_index: int = 0) -> tuple[ObservationLedger, list[float]]:
    ledger = ObservationLedger()
    off = _REVIEW_OFF_S
    off_readings = [InputEvent(channel, 0, off, off, 0.0, 0.0, "W") for channel in ("P_a", "P_b")]
    ledger.ingest(off_readings[:1] if case == "late_off" else off_readings, off)
    channels = [("T2_primary", 3.2)]
    if case != "missing_aux":
        channels += [("T1", 48.0), ("T_screen_1", 1e110 if case == "overflow" else 82.0), ("Tf_hot", 3.3)]

    def t2_excess_k(elapsed_s: float) -> float:
        if case == "drift":
            return 0.050 * (1.0 - elapsed_s / _FIRST_LOOK_S)
        if case == "settling":
            return 0.060 * math.exp(-elapsed_s / 1200.0)
        return 0.0

    look_s = previous_s = off
    previous_ticks = 0
    look_times = []
    for scheduled_s in _EXACT_SINGLE_TAIL.look_times_s[:look_index + 1]:
        ticks = round(scheduled_s / _REVIEW_DT_S)
        for _ in range(ticks - previous_ticks):
            look_s += _REVIEW_DT_S
        powers = [
            InputEvent(channel, i, off + i, off + i, 0.0, 0.0, "W")
            for i in range(1, int(scheduled_s) + 1)
            if previous_s < off + i <= look_s
            for channel in ("P_a", "P_b")
        ]
        if case == "late_off" and not look_times:
            powers.append(off_readings[1])
        temperatures = [
            InputEvent(
                channel, i, off + i / 8, off + i / 8, 0.0,
                value + (t2_excess_k(i / 8) if channel == "T2_primary" else 0.0), "K",
            )
            for i in range(round(scheduled_s * 8) + 1)
            if off + i / 8 <= look_s and (not look_times or off + i / 8 > previous_s)
            for channel, value in channels
        ]
        if case == "aperture" and not look_times:
            sample = next(event for event in temperatures if event.channel == "T2_primary" and event.conversion_id == 12000)
            temperatures.append(replace(sample, conversion_id=1000001, aperture_s=0.01))
        ledger.ingest(powers + temperatures, look_s)
        look_times.append(look_s)
        previous_s, previous_ticks = look_s, ticks
    return ledger, look_times


def _r4_review_look(
    ledger: ObservationLedger, look_s: float, look_index: int = 0,
) -> settlement_v2.SequentialLookResult:
    cfg = _EXACT_SINGLE_TAIL
    look, _ = settlement_v2.evaluate_r4_ledger_look(
        ledger, cfg=cfg, off_s=_REVIEW_OFF_S, off_tick_idx=_REVIEW_OFF_TICK, look_s=look_s,
        look_index=look_index, eval_tick_idx=_REVIEW_OFF_TICK + round(cfg.look_times_s[look_index] / _REVIEW_DT_S),
        max_off_gap_s=2.0,
    )
    return look


def _r4_review_pair(ledger, look):
    pair = [
        _comparison_run(arm, time_offset=1.28, ledger=ledger, r4_look=look)
        for arm in ("B3_oed2", "ClassicFeedback")
    ]
    return json.loads(json.dumps(pair))


def _r4_review_journals(pair, reference_ledger, competitor_ledger):
    return {
        (row["arm"], row["scenario"], row["seed"]): ledger
        for row, ledger in zip(pair, (reference_ledger, competitor_ledger), strict=True)
    }


def test_dispatcher_rechecks_exported_pair_against_the_current_journal() -> None:
    reference_ledger, (freeze_s,) = _r4_review_journal()
    competitor_ledger = deepcopy(reference_ledger)
    look = _r4_review_look(reference_ledger, freeze_s)
    assert look.settled_accepted
    event = competitor_ledger.channel_series("T2")[6]
    pair = _r4_review_pair(reference_ledger, look)
    ledgers = _r4_review_journals(pair, reference_ledger, competitor_ledger)
    counts = dispatcher.compare_dispatcher_runs(pair, reference_arm="B3_oed2", review_ledgers=ledgers)["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert all(
        row["descent_claim_eligibility"] == row["rmax_claim_eligibility"] == "UNVERIFIED" for row in pair
    )
    for row, ledger in zip(pair, (reference_ledger, competitor_ledger), strict=True):
        ledger.ingest([], row["elapsed_s"])
    counts = dispatcher.compare_dispatcher_runs(pair, reference_arm="B3_oed2", review_ledgers=ledgers)["common_r4"]
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    frozen = deepcopy(pair[1]["snapshot"])
    competitor_ledger.ingest([replace(event, value=14.2)], pair[1]["elapsed_s"] + 1.0)
    counts = dispatcher.compare_dispatcher_runs(pair, reference_arm="B3_oed2", review_ledgers=ledgers)["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert pair[1]["descent_claim_eligibility"] == "POST_FREEZE_CONFLICT"
    assert pair[1]["snapshot"] == frozen


@pytest.mark.parametrize("rewire_reference", [False, True])
@pytest.mark.parametrize("loaded_copy", [False, True])
def test_pr54_off_only_journal_cannot_supply_a_descent(rewire_reference, loaded_copy) -> None:
    ledger, (freeze_s,) = _r4_review_journal()
    look = _r4_review_look(ledger, freeze_s)
    assert look.settled_accepted
    rows = [
        _comparison_run(arm, time_offset=1.28, warm=True, ledger=ledger, r4_look=look)
        for arm in ("B3_oed2", "ClassicFeedback")
    ]
    ledger.ingest([], rows[0]["elapsed_s"])
    jobs = [(row["arm"], row["scenario"], row["seed"]) for row in rows]
    for row in rows:
        if rewire_reference:
            row["temperature_bands"]["80_280K"]["reference_w"] = [2.4] * dispatcher.LOG_T_POINTS
            row["band_results_sha256"] = dispatcher._band_results_sha256(row["snapshot_sha256"], row["temperature_bands"])
    sources = {
        job: dispatcher.DispatcherReviewSource(
            row["run_id"], PlantConfig(**row["common_protocol"]["simulator"]),
            ({"tick_index": 0, "now_s": 28.0},), ledger, row["snapshot_sha256"],
            {"protocol": row["common_protocol"]}, "open", (0., freeze_s), (300., 4.5), (1., 1.),
        )
        for job, row in zip(jobs, rows, strict=True)
    }
    options = {
        "reference_arm": "B3_oed2", "planned_jobs": dict.fromkeys(jobs, "common_r4"),
        "expected_protocol": rows[0]["common_protocol"], "review_sources": sources,
        "review_ledgers": dict.fromkeys(jobs, deepcopy(ledger) if loaded_copy else ledger),
    }
    submitted = [deepcopy(row["temperature_bands"]) for row in rows]
    review = dispatcher.compare_dispatcher_runs(rows, **options)["common_r4"]
    assert review["assigned"] == 1
    assert review["completed_qualified"] == 0
    assert all(value == 0 for value in review["evaluated_by_band"].values())
    assert all(row["independent_review"]["status"] == "MISSING_ACTIVE_DESCENT" for row in rows)
    assert [row["submitted_temperature_bands"] for row in rows] == submitted
    for row in rows:
        assert row["independent_review"]["band_statuses"] == dict.fromkeys(dispatcher.SCORING_BANDS, "MISSING_ACTIVE_DESCENT")
        assert row["band_results_sha256"] == dispatcher._band_results_sha256(row["snapshot_sha256"], row["temperature_bands"])
        for band in row["temperature_bands"].values():
            assert band["status"] == "MISSING_ACTIVE_DESCENT" and band["n_scored"] == 0
            assert all(band[key] is None for key in ("rmse_w", "e_inf_w", "e_2_w", "targets_met"))
    reviewed = json.loads(json.dumps(rows))
    assert dispatcher.compare_dispatcher_runs(reviewed, **options)["common_r4"] == review
    assert reviewed == json.loads(json.dumps(rows))


@pytest.mark.parametrize("change", ["prefix_payload", "initial_arrival", "swap_good_bad_arrivals", "conflict_arrival"])
def test_pr54_archive_review_rejects_rewritten_freeze_history(change) -> None:
    original = ObservationLedger()
    loaded = ObservationLedger()
    event = InputEvent("T2", 1, 0.5, 1.0, 0.0, 300.0, "K")
    original.ingest([event], 1.0)
    if change == "prefix_payload":
        loaded.ingest([replace(event, value=301.0)], 1.0)
    elif change == "swap_good_bad_arrivals":
        rejected = replace(event, conversion_id=2, quality="bad")
        original.ingest([rejected], 2.0)
        loaded.ingest([rejected], 1.0)
        loaded.ingest([event], 2.0)
    elif change == "conflict_arrival":
        conflict = replace(event, value=301.0)
        original.ingest([conflict], 2.0)
        loaded.ingest([event], 1.0)
        loaded.ingest([conflict], 2.5)
    else:
        loaded.ingest([event], 2.0)
    if change != "prefix_payload":
        assert loaded.canonical_prefix_digest(3.0) == original.canonical_prefix_digest(3.0)
    assert not dispatcher._review_ledger_matches_freeze({"lifecycle": {"base_settled_s": 3.0}}, original, loaded)


@pytest.mark.parametrize(("product", "targets"), [
    ("path", [(0.150, 0.110), (0.200, 0.150), (0.400, 0.300), (0.700, 0.550), (0.700, 0.360)]),
    ("ref", [(0.190, 0.150), (0.240, 0.190), (0.440, 0.340), (0.780, 0.630), (0.780, 0.415)]),
])
@pytest.mark.parametrize("size", [0.0, 0.55])
def test_pr54_scores_five_independent_log_norms(product, targets, size) -> None:
    temps = np.geomspace(300.0, 4.5, 400)

    def peak(grid):
        return size * np.maximum(0.0, 1.0 - abs(np.log(grid / 9.0)))

    scored = dispatcher.evaluate_temperature_bands(temps, peak, np.zeros_like(temps), product=product)
    for (band, (lo, hi)), (target_inf, target_2) in zip(dispatcher.SCORING_BANDS.items(), targets, strict=True):
        x = np.linspace(math.log(lo), math.log(hi), 2049)
        errors = peak(np.exp(x))
        expected_inf = np.max(errors)
        expected_2 = np.sqrt(np.trapezoid(errors**2, x) / (x[-1] - x[0]))
        assert scored[band]["e_inf_w"] == pytest.approx(expected_inf, abs=1e-14)
        assert scored[band]["e_2_w"] == pytest.approx(expected_2, abs=1e-14)
        assert scored[band]["targets_met"] == (expected_inf <= target_inf and expected_2 <= target_2)


@pytest.mark.parametrize("change", [None, "late_start", "gap", "upward", "return"])
def test_pr54_crossings_require_the_actual_first_descent(change) -> None:
    temps = np.array([9.0, 7.5, 7.0, 6.0, 4.5, 3.9])
    ticks = np.arange(len(temps)) / 8.0
    if change == "late_start":
        temps, ticks = temps[1:], ticks[1:]
    elif change == "gap":
        ticks[3:] += 0.125
    elif change == "upward":
        temps = temps[::-1]
    elif change == "return":
        temps = np.r_[9.0, 4.4, temps]
        ticks = np.r_[0.0, 0.25, 0.375 + ticks]
    grid = dispatcher.log_temperature_grid(4.5, 8.0)
    assert (dispatcher._observed_crossings(temps, ticks, grid, max_gap_s=0.125) is not None) is (change is None)


def _band_support_pass(knots, *, reheated):
    from formal.adaptive_oed.inference import _trapezoidal_basis_weights

    end = 3360.0 if reheated else 2960.0
    times = np.arange(round(end * 8) + 1) / 8.0
    temperatures = 300.0 - 0.1 * times
    if reheated:
        temperatures = np.where(
            times <= 2400.0, temperatures, np.where(times <= 2600.0, 60.0 + 0.1 * (times - 2400.0), 80.0 - 0.1 * (times - 2600.0)),
        )
    edges = np.sort(np.r_[np.arange(0.0, end + 1.0, 10.0), end - 5.0])
    windows = []
    for i, (start, stop) in enumerate(pairwise(edges)):
        raw_times = times[round(start * 8):round(stop * 8) + 1]
        left, right = float(raw_times[:8].mean()), float(raw_times[-8:].mean())
        effective = np.r_[left, raw_times[(raw_times > left) & (raw_times < right)], right]
        temp = np.interp(effective, times, temperatures)
        windows.append({
            "window_idx": i, "t_raw_start_s": float(start), "t_raw_end_s": float(stop),
            "t_eff_start_s": left, "t_eff_end_s": right,
            "t2_start_k": float(temp[0]), "t2_end_k": float(temp[-1]), "t2_mid_k": float((temp[0] + temp[-1]) / 2.0),
            "phi_bar": _trapezoidal_basis_weights(effective, temp, knots).tolist(),
            "in_q2_domain": bool(knots[0] <= min(temp[0], temp[-1]) <= max(temp[0], temp[-1]) <= knots[-1]),
            "power_covered_frac": 1.0, "var_tot_w2": 1.0,
        })
    return times, temperatures, windows


@pytest.mark.parametrize("knots", [dispatcher.DEFAULT_T_GRID_K, B2A_NAT17_MID_T_GRID_K], ids=["13", "17"])
@pytest.mark.parametrize("case", ["terminal", "missing_70k", "reheated", "sealed_after_freeze", "raw_nextafter"])
def test_astra58_first_descent_support_at_band_brackets(knots, case) -> None:
    from formal.adaptive_oed.inference import IDX_BG_FIX_FRAC, N_ASSEMBLY_PARAMS

    times, temps, windows = _band_support_pass(knots, reheated=case == "reheated")
    freeze = float(times[-1])
    local_starts = range(2260, 2340, 10)
    if case in ("missing_70k", "reheated"):
        windows = [row for row in windows if row["t_raw_start_s"] not in local_starts]
    elif case == "sealed_after_freeze":
        seals = [math.nextafter(freeze, math.inf) if row["t_raw_start_s"] in local_starts else row["t_raw_end_s"] for row in windows]
        windows = [row for row, sealed in zip(windows, seals, strict=True) if sealed <= freeze]
    elif case == "raw_nextafter":
        for row in windows:
            if row["t_raw_start_s"] in local_starts:
                row["t_raw_end_s"] = math.nextafter(freeze, math.inf)

    support = {"windows": windows, "visited_mask": [True] * len(knots)}
    config = PlantConfig(ls218_poll_interval_s=0.125, target_resolution_k=5.0)
    shape = len(knots) + N_ASSEMBLY_PARAMS
    f_idx = len(knots) + IDX_BG_FIX_FRAC
    means = np.ones((shape, 2))
    means[f_idx] = (0.25, 0.75)
    belief = replace(_snap_belief(), t_grid_k=knots, q2_mean_w=(1.0,) * len(knots), q2_sd_w=(0.1,) * len(knots),
                     visited_mask=(True,) * len(knots))
    snapshot = dispatcher.capture_descent_snapshot(
        None, run_id="synthetic-brackets", arm="B3_oed2", scenario_id="dev_01_nominal", seed=1001,
        tick_index=round(freeze / 0.125), t_s=freeze, ledger=ObservationLedger(),
        configuration={"protocol": {"simulator": asdict(config)}}, role="scientific_release",
        posterior_version=dispatcher.M2_PUBLICATION_VERSION, support=support, belief=belief,
        distribution={
            "grid_profile": "freeze", "f_idx": f_idx, "eta_idx": [i for i in range(shape) if i != f_idx],
            "f_nodes": [0.25, 0.75], "w_norm": [0.5, 0.5], "mu_mat": means,
            "cov_eta_batch": np.repeat(np.eye(shape - 1)[None, :, :], 2, axis=0),
        },
    )
    scored = dispatcher.score_frozen_descent(
        snapshot, temps, np.ones_like(temps), tripped_or_inhibited=False, completed=True,
        observed_temperature_k=temps, observed_times_s=times, observed_available_s=times, time_s=times,
        expected_snapshot_sha256=snapshot["snapshot_sha256"], verified_window_support=support,
    )
    descent_windows, visited = dispatcher._first_descent_window_support(
        support, knots, temps, times, freeze_s=freeze, max_gap_s=0.125, target_resolution_k=5.0,
    )
    hot = dispatcher.log_temperature_grid(80.0, 280.0)
    crossings = dispatcher._observed_crossings(temps, times, hot, max_gap_s=0.125)
    assert crossings == (200.0, 2200.0)
    assert dispatcher._window_band_support(descent_windows, visited, knots, hot, crossings) is (case == "terminal")
    if case == "terminal":
        assert all(result["status"] == "EVALUATED" and result["n_scored"] == 2049 for result in scored.values())
        outside = [row for row in descent_windows if row["t_raw_start_s"] in local_starts]
        assert outside and all(row["t_eff_start_s"] > crossings[1] for row in outside)
        assert 70.0 not in scored["80_280K"]["window_supported_knots_k"]
        one_inside = next(row for row in descent_windows if row["t_eff_start_s"] >= crossings[0] and row["t_eff_end_s"] <= crossings[1])
        assert not dispatcher._window_band_support([one_inside, *outside], visited, knots, hot, crossings)
        early = {"windows": [row for row in windows if row["t_raw_end_s"] <= crossings[1]]}
        early_windows, early_visited = dispatcher._first_descent_window_support(
            early, knots, temps, times, freeze_s=crossings[1], max_gap_s=0.125, target_resolution_k=5.0,
        )
        assert not early_visited[knots.index(70.0)]
        assert not dispatcher._window_band_support(early_windows, early_visited, knots, hot, crossings)
    else:
        assert not visited[knots.index(70.0)]
        assert [row["status"] for row in scored.values()] == ["EVALUATED"] * 2 + ["NO_ESTIMATE_SUPPORT"] * 3
        for name in ("80_280K", dispatcher.FULL_PATH_BAND):
            assert scored[name]["n_scored"] == 0 and scored[name]["e_2_w"] is scored[name]["targets_met"] is None


@pytest.mark.parametrize("cool_rate", [0.0, 0.2, math.nan])
def test_pr54_b_veto_mode_changes_only_the_finite_rate_onset_veto(cool_rate) -> None:
    cfg = PlantConfig(ls218_poll_interval_s=0.125, max_horizon_s=7200.0)
    enabled, disabled = [
        dispatcher.build_dispatcher_controller(arm, cfg) for arm in ("B3_oed2", dispatcher.VETO_OFF_ARM)
    ]
    for arm in (enabled, disabled):
        arm.reset(cfg)
        arm._controller._emitted_active_tick = True
    assert asdict(enabled._planner_cfg) | {"terminal_ramp_veto_mode": dispatcher.VETO_OFF_ARM} == asdict(disabled._planner_cfg)
    assert enabled.protocol_digest == disabled.protocol_digest
    scenario = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")
    state = replace(
        CoupledCryoPlant(scenario, cfg).state(), now_s=1000.0, t2_latest_k=5.2,
        last_applied_power_w=0.10, power_a_w=0.07, power_b_w=0.03,
    )
    decisions = [arm._evaluate_terminal_ramp_onset(
        state=state, design_belief=arm.belief(), design_cov=None, obs_cool_rate=cool_rate,
    ) for arm in (enabled, disabled)]
    if cool_rate == 0.2:
        assert [begin for begin, _ in decisions] == [False, True]
        assert enabled._ramp_veto_count == 1 and disabled._ramp_veto_count == 0
    else:
        assert decisions[0] == decisions[1]
    no_power = replace(state, power_a_w=0.0)
    for arm in (enabled, disabled):
        assert arm._evaluate_terminal_ramp_onset(
            state=no_power, design_belief=arm.belief(), design_cov=None, obs_cool_rate=0.2,
        )[0] is False


@pytest.mark.parametrize(("change", "status", "tick"), [
    ("none", "IDENTICAL_WITHOUT_EFFECTIVE_VETO", None),
    ("veto", "PARITY_BEFORE_VETO", 1),
    ("early_state", "UNVERIFIED", None),
    ("unexplained_command", "UNVERIFIED", None),
    ("wrong_recorded_mode", "UNVERIFIED", None),
    ("missing_trace_mode", "UNVERIFIED", None),
    ("late_mode_change", "UNVERIFIED", None),
])
def test_pr54_b_compares_full_bitwise_prefix(change, status, tick) -> None:
    trace = [{
        "tick_index": i, "now_s": i * 0.2, "state": {"power_a_w": 0.0}, "raw_events": [],
        "action": {"power_w": 0.0}, "ramp_veto_count": 0,
    } for i in range(3)]
    ablation = deepcopy(trace)
    if change in ("veto", "unexplained_command"):
        ablation[1]["action"]["power_w"] = 0.001
    if change == "veto":
        trace[1]["ramp_veto_count"] = 1
    if change == "early_state":
        ablation[0]["state"]["power_a_w"] = -0.0
    on_planner = {"terminal_ramp_veto_mode": "current_planner"}
    off_planner = {"terminal_ramp_veto_mode": dispatcher.VETO_OFF_ARM}
    trace[0]["trace_metadata"] = {"planner_config": on_planner}
    ablation[0]["trace_metadata"] = {"planner_config": on_planner if change == "wrong_recorded_mode" else off_planner}
    if change == "missing_trace_mode":
        ablation[0]["trace_metadata"] = {"planner_config": {}}
    if change == "late_mode_change":
        ablation[-1]["trace_metadata"] = {"planner_config": on_planner}
    on = SimpleNamespace(trace=trace, configuration={"planner": on_planner})
    off = SimpleNamespace(trace=ablation, configuration={"planner": off_planner})
    assert dispatcher._review_veto_pair(on, off) == {"status": status, "first_effective_veto_tick": tick}


def test_pr54_b_actual_recorded_modes_replay_without_effective_veto() -> None:
    from formal.adaptive_oed.evaluator import _execute_closed_loop_core
    from formal.adaptive_oed.replay import replay_trace

    scenario = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")
    cfg = PlantConfig(max_horizon_s=2.0, ls218_poll_interval_s=0.125)
    sources = []
    for arm, mode in (("B3_oed2", "current_planner"), (dispatcher.VETO_OFF_ARM, dispatcher.VETO_OFF_ARM)):
        controller = dispatcher.build_dispatcher_controller(arm, cfg)
        _, trace, _, _, _, _ = _execute_closed_loop_core(scenario, cfg, controller, record_trace=True, trace_run_id=arm)
        recorded = trace[0]["trace_metadata"]["planner_config"]
        assert recorded["terminal_ramp_veto_mode"] == mode
        replayed = replay_trace(trace, cfg, controller=dispatcher.build_dispatcher_controller(arm, cfg))
        assert replayed.passed, replayed.mismatches
        sources.append(SimpleNamespace(trace=trace, configuration={"planner": asdict(controller._planner_cfg)}))
    assert dispatcher._review_veto_pair(*sources)["status"] == "IDENTICAL_WITHOUT_EFFECTIVE_VETO"


def test_pr54_live_publication_freezes_once_and_rejects_rehashed_report(monkeypatch) -> None:
    from formal.adaptive_oed import evaluator

    calls = []
    original_fit = evaluator.fit_confirmation_release

    def tracked_fit(inputs):
        calls.append(inputs["now_s"])
        return original_fit(inputs)

    monkeypatch.setattr(evaluator, "fit_confirmation_release", tracked_fit)
    scenario = replace(next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal"), seed=1001)
    sources = {}
    row = dispatcher._run_descent(scenario, "B3_oed2", 7200.0, settlement_cfg=_EXACT_SINGLE_TAIL, review_sources=sources)
    job, = sources
    source = sources[job]
    assert row["run_complete"] and calls == [row["lifecycle"]["base_settled_s"]]
    assert row["snapshot_sha256"] == source.snapshot_sha256
    assert row["snapshot"]["payload"]["role"] == "scientific_release", row["snapshot"]
    assert row["applied_energy_j"] == pytest.approx(24480.8816596)
    assert row["measured_ab_energy_j"] == pytest.approx(24480.8877680)
    row = json.loads(json.dumps(row, allow_nan=False))
    archived_copy = deepcopy(source.ledger)
    review_options = {
        "reference_arm": "B3_oed2", "planned_jobs": {job: "common_r4"},
        "expected_protocol": source.configuration["protocol"], "review_sources": sources,
        "review_ledgers": {job: archived_copy},
    }
    d = dispatcher.compare_dispatcher_runs([row], **review_options)
    review = row["independent_review"]
    assert review["qualified"], (review["status"], review.get("reasons"), row["temperature_bands"].keys())
    assert review["snapshot_sha256"] == source.snapshot_sha256 and calls == [row["lifecycle"]["base_settled_s"]]
    assert d["success_by_arm"]["B3_oed2"]["n_assigned"] == 1

    # Changes after publication cannot be authorized by recomputing a local digest.
    primary = {key: value for key, value in review.items() if key not in ("qualified", "evaluated", "snapshot_sha256")}
    monkeypatch.setattr(evaluator, "verify_confirmation_trace", lambda *a, **k: primary)
    for edit, value in (("energy_j", 100.0), ("elapsed_s", math.nextafter(row["elapsed_s"], math.inf))):
        forged = deepcopy(row)
        forged[edit] = value
        assert dispatcher._review_dispatcher_row(forged, source, source.ledger)["status"] == "PRIMARY_RESOURCES_MISMATCH"
    for field, value in (("role", "online_decision"), ("slice", "2400s"), ("posterior_version", "future")):
        forged = deepcopy(row)
        forged["snapshot"]["payload"][field] = value
        forged["snapshot"]["snapshot_sha256"] = evaluator._sha256_json(forged["snapshot"]["payload"])
        forged["snapshot_sha256"] = forged["snapshot"]["snapshot_sha256"]
        assert dispatcher._review_dispatcher_row(forged, source, source.ledger)["status"] == "SNAPSHOT_INVALID"
    forged = deepcopy(row)
    forged["temperature_bands"]["80_280K"]["targets_met"] = not forged["temperature_bands"]["80_280K"]["targets_met"]
    forged["band_results_sha256"] = dispatcher._band_results_sha256(forged["snapshot_sha256"], forged["temperature_bands"])
    assert dispatcher._review_dispatcher_row(forged, source, source.ledger)["status"] == "INDEPENDENT_BAND_SCORE_MISMATCH"
    assert row["snapshot_sha256"] == source.snapshot_sha256 and len(calls) == 1

    forged = deepcopy(row)
    payload = forged["snapshot"]["payload"]
    windows = payload["support"]["windows"]["windows"]
    windows[-1]["t_raw_end_s"] = math.nextafter(payload["t_s"], math.inf)
    forged["snapshot"]["snapshot_sha256"] = evaluator._sha256_json(payload)
    forged["snapshot_sha256"] = forged["snapshot"]["snapshot_sha256"]
    forged_source = replace(source, snapshot_sha256=forged["snapshot_sha256"])
    assert dispatcher._review_dispatcher_row(forged, forged_source, source.ledger)["status"] == "PUBLICATION_SUPPORT_MISMATCH"

    original = archived_copy.channel_series("T2")[0]
    conflict = replace(original, value=original.value + 10.0)
    current = deepcopy(archived_copy)
    freeze = row["snapshot"]["payload"]["t_s"]
    current.ingest([conflict], row["elapsed_s"] + 1.0)
    assert current.canonical_prefix_digest(freeze) == archived_copy.canonical_prefix_digest(freeze)
    revoked = deepcopy(row)
    dispatcher.compare_dispatcher_runs([revoked], **(review_options | {"review_ledgers": {job: current}}))
    assert revoked["independent_review"]["status"] == "POST_FREEZE_CONFLICT"
    assert revoked["snapshot_sha256"] == source.snapshot_sha256
    assert all(band["status"] == "POST_FREEZE_CONFLICT" for band in revoked["temperature_bands"].values())

    # A stale archive must not erase a late conflict in the retained journal.
    source.ledger.ingest([conflict], row["elapsed_s"] + 1.0)
    stale = deepcopy(row)
    dispatcher.compare_dispatcher_runs([stale], **review_options)
    assert stale["independent_review"]["status"] == "POST_FREEZE_CONFLICT"


def test_pr54_single_verified_table_drives_pareto_and_success_with_lost_rows(monkeypatch) -> None:
    arms = ("B3_oed2", "ClassicFeedback")
    runs = [_comparison_run(arm, warm=True) for arm in arms]
    jobs = [(arm, "dev_01_nominal", 1001) for arm in arms]
    lost = (arms[1], "dev_01_nominal", 1002)
    plan = dict.fromkeys([*jobs, lost], "common_r4")
    data = [(100.0, 100.0, 0.3, 0.2), (101.0, 101.0, 0.4, 0.3)]
    for row, (_, _, e_inf, e_2) in zip(runs, data, strict=True):
        row["temperature_bands"][dispatcher.FULL_PATH_BAND].update(e_inf_w=e_inf, e_2_w=e_2)
    source = SimpleNamespace(ledger=ObservationLedger(), panel="open", configuration={})
    sources = dict.fromkeys(jobs, source)

    def already_verified(row, source, ledger):
        energy, elapsed, _, _ = data[arms.index(row["arm"])]
        return {
            "status": "VERIFIED", "qualified": True, "physical_complete": True, "scientific_eligible": True,
            "applied_energy_j": energy, "elapsed_s": elapsed, "evaluated": set(dispatcher.SCORING_BANDS),
        }

    monkeypatch.setattr(dispatcher, "_review_dispatcher_row", already_verified)
    monkeypatch.setattr(dispatcher, "_verified_evaluated_bands", lambda *a, **k: set(dispatcher.SCORING_BANDS))
    result = dispatcher.compare_dispatcher_runs(
        runs, reference_arm=arms[0], planned_jobs=plan, review_sources=sources,
        expected_protocol=runs[0]["common_protocol"], success_budgets=[(101.0, 101.0)],
    )
    observed, absent = result["pair_outcomes"]
    assert observed["resources"]["status"] == "MATCHED_RESOURCES"
    assert observed["pareto"] == "DOMINATED" and observed["coordinates"] == data[1]
    assert observed["primary_path_difference_w"] == pytest.approx(0.9 * 0.3 - 0.2)
    assert absent["resources"]["reason"] == "run_result_missing"
    assert result["common_r4"]["assigned"] == 2 and result["common_r4"]["launched"] == 1
    budget, = result["success_by_arm"][arms[1]]["budgets"]
    assert budget["F"] == 0.5 and budget["time_at_budget"][-1] == {"job": lost, "t_s": math.inf}


@pytest.mark.parametrize("case", ["missing_aux", "drift", "aperture", "overflow"])
def test_dispatcher_rejects_r4_report_that_contradicts_the_journal(case) -> None:
    valid_ledger, (freeze_s,) = _r4_review_journal()
    valid_look = _r4_review_look(valid_ledger, freeze_s)
    assert valid_look.settled_accepted
    contradiction, (other_freeze_s,) = _r4_review_journal(case)
    assert other_freeze_s == freeze_s
    if case == "drift":
        replayed = _r4_review_look(contradiction, freeze_s)
        assert not replayed.settled_accepted
        assert replayed.u_seq_guarded_k * 1000 == pytest.approx(5.518, abs=0.001)
        assert not replayed.drift_verified_5mK
    elif case == "missing_aux":
        replayed = _r4_review_look(contradiction, freeze_s)
        assert not replayed.settled_accepted
        assert "T1" in replayed.reason
        assert not replayed.channels_complete
    elif case == "aperture":
        replayed = _r4_review_look(contradiction, freeze_s)
        assert not replayed.settled_accepted
        assert replayed.reason == "CONFLICTING_CONVERSION"

    for journal in (valid_ledger, contradiction):
        journal.ingest([], freeze_s + _REVIEW_DT_S)
    for challenged in (0, 1):
        journals = [valid_ledger, valid_ledger]
        journals[challenged] = contradiction
        pair = json.loads(json.dumps([
            _comparison_run(arm, time_offset=1.28, warm=True, ledger=journal, r4_look=valid_look)
            for arm, journal in zip(("B3_oed2", "ClassicFeedback"), journals, strict=True)
        ]))
        counts = dispatcher.compare_dispatcher_runs(deepcopy(pair), reference_arm="B3_oed2")["common_r4"]
        assert counts["matched_resources"] == counts["evaluated_valid"] == 0
        counts = dispatcher.compare_dispatcher_runs(
            pair, reference_arm="B3_oed2", review_ledgers=_r4_review_journals(pair, *journals),
        )["common_r4"]
        assert counts["launched"] == 1
        assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


@pytest.mark.parametrize("suppression", ["omit", "claim_failed"])
def test_dispatcher_rejects_suppression_of_an_earlier_acceptable_r4_look(suppression) -> None:
    ledger, (earlier_s, later_s) = _r4_review_journal(look_index=1)
    first = _r4_review_look(ledger, earlier_s)
    later = _r4_review_look(ledger, later_s, look_index=1)
    assert first.settled_accepted and later.settled_accepted
    ledger.ingest([], later_s + _REVIEW_DT_S)
    pair = _r4_review_pair(ledger, later)
    if suppression == "claim_failed":
        hidden = asdict(replace(first, settled_accepted=False, proximity_verified=False, status="failed"))
        for row in pair:
            row["settlement_looks"].insert(0, deepcopy(hidden))

    counts = dispatcher.compare_dispatcher_runs(deepcopy(pair), reference_arm="B3_oed2")["common_r4"]
    assert counts["matched_resources"] == counts["evaluated_valid"] == 0
    counts = dispatcher.compare_dispatcher_runs(
        pair, reference_arm="B3_oed2", review_ledgers=_r4_review_journals(pair, ledger, ledger),
    )["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


def test_dispatcher_replays_the_first_acceptable_look_after_a_rejected_look() -> None:
    ledger, (earlier_s, later_s) = _r4_review_journal("settling", look_index=1)
    first = _r4_review_look(ledger, earlier_s)
    later = _r4_review_look(ledger, later_s, look_index=1)
    assert not first.settled_accepted and first.drift_verified_5mK
    assert later.settled_accepted
    ledger.ingest([], later_s + _REVIEW_DT_S)
    pair = _r4_review_pair(ledger, later)
    for row in pair:
        row["settlement_looks"].insert(0, json.loads(json.dumps(asdict(first))))
    counts = dispatcher.compare_dispatcher_runs(
        pair, reference_arm="B3_oed2", review_ledgers=_r4_review_journals(pair, ledger, ledger),
    )["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


@pytest.mark.parametrize("tamper", ["statistics", "release_tick", "late_off"])
def test_dispatcher_rejects_r4_claim_without_matching_statistics_off_and_release(tamper) -> None:
    ledger, (freeze_s,) = _r4_review_journal("late_off" if tamper == "late_off" else "flat")
    look = _r4_review_look(ledger, freeze_s)
    assert look.settled_accepted
    pair = _r4_review_pair(ledger, look)
    if tamper == "statistics":
        claimed = _set_r4_reported_bound(pair[1], _EXACT_SINGLE_TAIL, 0.004)
        assert claimed == pytest.approx(0.004)
        assert not math.isclose(claimed, look.eq_bounds.r_eq_upper_t2_1200_k)
    elif tamper == "release_tick":
        pair[1]["elapsed_s"] = math.nextafter(pair[1]["elapsed_s"], math.inf)
    ledger.ingest([], max(row["elapsed_s"] for row in pair))

    counts = dispatcher.compare_dispatcher_runs(deepcopy(pair), reference_arm="B3_oed2")["common_r4"]
    assert counts["matched_resources"] == counts["evaluated_valid"] == 0
    counts = dispatcher.compare_dispatcher_runs(
        pair, reference_arm="B3_oed2", review_ledgers=_r4_review_journals(pair, ledger, ledger),
    )["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


def test_v26_uses_ledger_roles_for_snapshot_settlement_and_blackman() -> None:
    config = PlantConfig(ls218_poll_interval_s=0.125, max_horizon_s=7200.0)
    controller = dispatcher.build_dispatcher_controller("B3_oed2", config, settlement_cfg=_EXACT_SINGLE_TAIL)
    scenario = next(item for item in make_benchmark_scenarios() if item.scenario_id == "dev_01_nominal")
    off, freeze = 28.0, 28.0 + _FIRST_LOOK_S
    state = replace(CoupledCryoPlant(scenario, config).state(), now_s=freeze)
    controller.off_time_s, controller.off_tick_idx = off, round(off / config.dt_control_s)
    controller.tick_index = round(freeze / config.dt_control_s)
    controller._active_seen = controller._terminal_started = True
    ledger = ObservationLedger()
    temperatures = [
        InputEvent(channel, i, i / 8, i / 8, 0.0, value, "K")
        for i in range(round(freeze * 8) + 1)
        for channel, value in (("T2_primary", 3.2), ("T1", 48.0), ("T_screen_1", 82.0), ("Tf_hot", 3.3))
    ]
    power = [
        InputEvent(channel, i, float(i), float(i), 0.0, 0.0, "W")
        for i in range(int(off), int(freeze) + 1)
        for channel in ("P_a", "P_b")
    ]
    late = ObservationLedger()
    late.ingest(power, freeze)
    prefix = late.canonical_prefix_digest(freeze)
    assert not controller._evaluate_look(state, controller.belief(), late).settled
    late.ingest(temperatures, math.nextafter(freeze, math.inf))
    assert late.canonical_prefix_digest(freeze) == prefix
    historical = controller._evaluate_look(state, controller.belief(), late)
    assert not historical.settled and historical.reason == "UNVERIFIED"

    ledger.ingest(temperatures + power, freeze)

    def measure():
        bindings = dispatcher.descent_snapshot_bindings(
            run_id="routing", arm="B3_oed2", scenario_id="dev_01_nominal", seed=1001,
            tick_index=controller.tick_index, t_s=freeze, ledger=ledger, configuration={},
        )
        witness = controller._evaluate_look(state, controller.belief(), ledger)
        obs = [event for event in ledger.channel_series("T2") if event.sample_time_s <= 31.0]
        blackman = rmax_blackman.evaluate_rmax_blackman_v2(
            np.asarray([event.sample_time_s for event in obs]), np.asarray([event.value for event in obs]),
            t_eval_start_s=3.375, t_eval_end_s=26.720, protocol="E1",
        )
        return bindings, witness, controller.sequential_looks[-1], blackman

    baseline = measure()
    assert baseline[1].settled
    assert baseline[3]["verdict_full"] == "PASS"
    archive_only = ("T_screen_flange", "T_tank_plate", "T2_60", "T2_opp", "T_heater", "Tf_check")
    for channel in archive_only:
        event = InputEvent(channel, 232, 29.0, 29.0, 0.0, 110.0, "K")
        ledger.ingest([event, event, replace(event, value=140.0), replace(event, conversion_id=233, quality="bad")], freeze)
    assert measure() == baseline
    assert dispatcher._blackman_claim_status(ledger, baseline[3], freeze) == "ELIGIBLE"
    original = next(event for event in temperatures if event.channel == "T2_primary" and event.conversion_id == 232)
    ledger.ingest([replace(original, value=14.2)], freeze)
    assert dispatcher._blackman_claim_status(ledger, baseline[3], freeze) == "CONFLICTING_CONVERSION"
    witness = controller._evaluate_look(state, controller.belief(), ledger)
    assert not witness.settled and witness.reason == "CONFLICTING_CONVERSION"


def test_dispatcher_freezes_first_base_settled_across_mutation_shelves_and_json() -> None:
    class Controller:
        def __init__(self):
            self.live = _snap_belief()
            self.phase = "ACTIVE_CONTINUOUS_HEATING"

        def belief(self):
            return self.live

        def step(self, state, new_events, ledger):
            return SimpleNamespace(lifecycle_phase=self.phase)

    controller = Controller()
    recorder = dispatcher._RecordDescent(
        controller, run_id="run-open", arm="B3_frozen", scenario_id="dev_01_nominal",
        seed=1001, configuration={"rule": "R4_seq1500"},
    )
    ledger = ObservationLedger()
    for i, t2 in enumerate(_OBSERVED_DESCENT):
        events = ledger.ingest([InputEvent("T2", i, float(i), float(i), 0.0, t2, "K")], float(i))
        if i == len(_OBSERVED_DESCENT) - 1:
            controller.phase = "BASE_SETTLED"
        recorder.step(SimpleNamespace(now_s=float(i), energy_delivered_j=float(i)), events, ledger)
    snap = recorder.snapshot
    freeze = len(_OBSERVED_DESCENT) - 1
    assert snap == dispatcher.capture_descent_snapshot(
        controller, **recorder.identity, tick_index=freeze, t_s=float(freeze),
        ledger=ledger, configuration=recorder.configuration,
    )
    expected = dispatcher.descent_snapshot_bindings(
        **recorder.identity, tick_index=freeze, t_s=float(freeze), ledger=ledger, configuration=recorder.configuration,
    )
    original_digest = snap["snapshot_sha256"]
    before = dispatcher.score_frozen_descent(
        snap, _OBSERVED_DESCENT, np.ones(freeze + 1), tripped_or_inhibited=False, completed=True,
        expected_bindings=expected, time_s=np.arange(freeze + 1, dtype=float),
    )
    controller.live.q2_sensitivity_by_param["original"] = -100.0
    controller.live = replace(controller.live, q2_mean_w=(10.0,) * len(controller.live.t_grid_k))
    for i, phase in enumerate(("BASE_SETTLED", "RUN_COMPLETE", "POST_HEAT"), start=freeze + 1):
        events = ledger.ingest([InputEvent("T2", i, float(i), float(i), 0.0, 9.0, "K")], float(i))
        controller.phase = phase
        recorder.step(SimpleNamespace(now_s=float(i), energy_delivered_j=1000.0), events, ledger)
    assert recorder.freeze_tick_index == freeze
    assert recorder.snapshot["snapshot_sha256"] == original_digest
    assert recorder.snapshot["payload"]["belief"]["q2_sensitivity_by_param"] == {"original": 10.0}
    round_trip = json.loads(json.dumps(recorder.snapshot, allow_nan=False))
    assert dispatcher.descent_snapshot_bindings(
        **recorder.identity, tick_index=freeze, t_s=float(freeze), ledger=ledger, configuration=recorder.configuration,
    ) == expected
    after = dispatcher.score_frozen_descent(
        round_trip, [*_OBSERVED_DESCENT, 9.0, 8.0, 7.0], [1.0] * (freeze + 1) + [99.0] * 3,
        tripped_or_inhibited=False, completed=True, expected_bindings=expected,
        time_s=np.arange(freeze + 4, dtype=float),
    )
    assert before == after
    assert {band["status"] for band in after.values()} == {"EVALUATED"}
    assert all(band["rmse_w"] == pytest.approx(0.05) and band["n_scored"] == 2049 for band in after.values())


@pytest.mark.parametrize(("problem", "expected"), [
    ("tripped", "TRIP_OR_INHIBITED"), ("incomplete", "RUN_INCOMPLETE"),
    ("missing", "SNAPSHOT_MISSING"), ("tampered", "SNAPSHOT_INVALID"), ("foreign", "SNAPSHOT_INVALID"),
    ("coverage", "NO_TEMPERATURE_SUPPORT"), ("support", "NO_ESTIMATE_SUPPORT"),
    ("above_target", "EVALUATED"),
])
def test_dispatcher_band_statuses_preserve_measured_coverage(problem: str, expected: str) -> None:
    belief = _snap_belief(supported=problem != "support")
    snapshot = _snapshot_probe(SimpleNamespace(belief=lambda: belief), ObservationLedger())
    if problem in ("tripped", "incomplete", "missing"):
        snapshot = None
    elif problem == "tampered":
        snapshot["payload"]["belief"]["q2_mean_w"][0] = 100.0
    observed = [t for t in _OBSERVED_DESCENT if t >= 4.75] if problem == "coverage" else _OBSERVED_DESCENT
    bands = dispatcher.score_frozen_descent(
        snapshot, _OBSERVED_DESCENT, np.full(len(_OBSERVED_DESCENT), 4.0 if problem == "above_target" else 1.0),
        tripped_or_inhibited=problem == "tripped", completed=problem not in ("tripped", "incomplete"),
        expected_bindings={"arm": "ClassicFeedback"} if problem == "foreign" else None,
        observed_temperature_k=observed,
    )
    band = bands["3_6K"]
    assert band["status"] == expected
    assert band["observed_temperature_coverage_k"] == [observed[-1], 6.0]
    if expected == "EVALUATED":
        assert band["targets_met"] is False
        assert band["rmse_w"] == pytest.approx(2.95)
        assert band["n_scored"] == 2049
    else:
        assert (band["rmse_w"], band["targets_met"], band["n_scored"]) == (None, None, 0)


def test_dispatcher_coverage_excludes_conversions_unavailable_at_freeze() -> None:
    snapshot = _snapshot_probe(SimpleNamespace(belief=_snap_belief), ObservationLedger())
    temperatures = np.geomspace(6.0, 4.5, 9)
    times = np.linspace(0.0, 4.0, 9)
    arrival = times.copy()
    arrival[-1] += 0.1
    band = dispatcher.score_frozen_descent(
        snapshot, temperatures, np.ones(9), tripped_or_inhibited=False, completed=True,
        observed_temperature_k=temperatures, time_s=times,
        observed_times_s=times, observed_available_s=arrival,
    )["3_6K"]
    assert band["status"] == "NO_TEMPERATURE_SUPPORT"
    assert band["observed_temperature_coverage_k"] == [temperatures[-2], 6.0]


@pytest.mark.parametrize("visited_knot", [70.0, 110.0])
def test_dispatcher_requires_multiple_visited_knots_inside_band(visited_knot: float) -> None:
    belief = _snap_belief()
    belief = replace(belief, visited_mask=tuple(t == visited_knot for t in belief.t_grid_k))
    snapshot = _snapshot_probe(SimpleNamespace(belief=lambda: belief), ObservationLedger())
    band = dispatcher.score_frozen_descent(
        snapshot, _OBSERVED_DESCENT, np.ones(len(_OBSERVED_DESCENT)), tripped_or_inhibited=False, completed=True,
    )["80_280K"]
    assert band["status"] == "NO_ESTIMATE_SUPPORT"
    assert band["observed_temperature_band_fully_covered"] is True
    assert band["window_supported_knots_k"] == ([110.0] if visited_knot == 110.0 else [])


def test_dispatcher_real_cold_open_runs_freeze_without_qualifying_pairs() -> None:
    # Use a cold start to keep qualification quick. The simulator still runs
    # the complete native descent and the full, unshortened 8 Hz R4 protocol.
    code = """
import json
from dataclasses import replace
from formal.adaptive_oed.confirmation_dispatcher import (
    COMPARISON_ARMS, _json_safe, _run_descent, compare_dispatcher_runs,
)
from formal.adaptive_oed.plant import make_benchmark_scenarios
from formal.adaptive_oed.settlement_v2 import SequentialSettlementConfig

scenario = next(item for item in make_benchmark_scenarios() if item.scenario_id == "dev_01_nominal")
passport = SequentialSettlementConfig(tail_envelope_class="single_exp", tail_remainder_bounds_k=(0.0, 0.0, 0.0))
runs = [
    _run_descent(
        replace(scenario, seed=1001), arm, 7200.0,
        t_init_k=24.0, settlement_cfg=passport,
    )
    for arm in COMPARISON_ARMS
]
counts = compare_dispatcher_runs(runs, reference_arm="B3_oed2")
print(json.dumps(_json_safe({"runs": runs, "counts": counts}), allow_nan=False))
"""
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=_REPO_ROOT, env=env,
        check=True, capture_output=True, text=True, timeout=600,
    )
    result = json.loads(process.stdout)
    runs = result["runs"]
    assert tuple(run["arm"] for run in runs) == dispatcher.COMPARISON_ARMS
    assert len({run["protocol_digest"] for run in runs}) == 1
    assert len({run["snapshot_sha256"] for run in runs}) == len(runs)
    for run in runs:
        arm = run["arm"]
        assert run["run_complete"] is True, (arm, run["lifecycle"], run["settlement_looks"])
        assert run["tripped_or_inhibited"] is False
        assert run["cadence_hz"] == 8.0
        assert run["stopping_rule_id"] == settlement_v2.R4_STOPPING_RULE_ID
        assert run["r4_decision"]["equilibrium_bound"] == "A"
        assert run["r4_decision"]["equilibrium_max_k"] == 0.005
        assert run["r4_settlement"]["accepted"] is True
        assert run["legacy_evaluator_settlement_check"]["witness_source"] == settlement_v2.R4_STOPPING_RULE_ID
        assert run["legacy_evaluator_settlement_check"]["env_displacement_upper_k"] is None
        assert run["descent_quality_ok"] is False
        assert run["band_results_integrity"] == {
            "status": "INVALID", "reason": "evaluated_bands_without_qualified_descent",
        }
        accepted = run["settlement_looks"][-1]
        assert accepted["settled_accepted"] is True
        assert accepted["scheduled_s_k"] in (3200.0, 3400.0, 3600.0)
        replayed = settlement_v2.replay_r4_ols_tail_ratios(
            np.asarray(accepted["t2_post_off_sample_times_s"]),
            off_s=run["lifecycle"]["zero_confirmed_s"], look_s=accepted["eval_time_s"],
            scheduled_s=accepted["scheduled_s_k"], n_samples_ols=accepted["n_samples_ols"],
            cfg=_EXACT_SINGLE_TAIL,
        )
        assert replayed == (accepted["eq_bounds"]["rho_disc_t2_1200"], accepted["eq_bounds"]["rho_mean600_t2_1200"])
        snapshot = run["snapshot"]
        payload = dispatcher.validate_descent_snapshot(
            snapshot, expected_bindings={
                "run_id": run["run_id"], "arm": arm, "scenario_id": run["scenario"], "seed": run["seed"],
                "t_s": run["lifecycle"]["base_settled_s"], "tick_index": accepted["eval_tick_idx"],
            },
        )
        assert payload["journal_prefix_count"] > 0
        assert any(payload["belief"]["visited_mask"])
        assert all(band["n_scored"] == 0 for band in run["temperature_bands"].values())
        bands = run["submitted_temperature_bands"]
        assert bands["3_6K"]["status"] == "NO_ESTIMATE_SUPPORT"
        assert bands["3_6K"]["window_supported_knots_k"] == [6.0]
        assert bands["6_20K"]["status"] == "EVALUATED", (arm, bands["6_20K"])
        assert bands["6_20K"]["n_scored"] == 2049
        assert math.isfinite(bands["6_20K"]["rmse_w"])
        for name in ("20_80K", "80_280K"):
            assert bands[name]["status"] == "NO_TEMPERATURE_SUPPORT", (arm, bands[name])
    assert result["counts"]["common_r4"] == {
        "assigned": 4, "launched": 4, "completed_qualified": 0, "matched_resources": 0, "evaluated_valid": 0,
        "evaluated_by_band": dict.fromkeys(dispatcher.TEMPERATURE_BANDS, 0),
    }
    # Replay the audit's status-only edit on two real cold-run JSON records.
    tampered_runs = deepcopy([runs[0], runs[1]])
    for run in tampered_runs:
        warm_band = run["submitted_temperature_bands"]["80_280K"]
        assert warm_band["rmse_w"] is None and warm_band["n_scored"] == 0
        warm_band["status"] = "EVALUATED"
    counts = dispatcher.compare_dispatcher_runs(tampered_runs, reference_arm="B3_oed2")
    assert counts["common_r4"]["evaluated_by_band"]["80_280K"] == 0
    for run in tampered_runs:
        assert run["band_results_integrity"] == {"status": "INVALID", "reason": "band_results_digest_mismatch"}

    for run in tampered_runs:
        bands = run["submitted_temperature_bands"]
        bands["80_280K"] = bands["6_20K"] | {
            "observed_temperature_coverage_k": [80.0, 280.0],
            "window_supported_knots_k": [110.0],
        }
        run["submitted_band_results_sha256"] = dispatcher._band_results_sha256(run["snapshot_sha256"], bands)
    counts = dispatcher.compare_dispatcher_runs(tampered_runs, reference_arm="B3_oed2")
    assert counts["common_r4"]["evaluated_by_band"]["80_280K"] == 0
    for run in tampered_runs:
        assert run["band_results_integrity"] == {"status": "INVALID", "reason": "invalid_band_metrics:80_280K"}


@pytest.mark.parametrize("observed", [[300.0, 3.0], [250.0, 6.0], [300.0, 277.0, 278.0, 279.0, 3.0]])
def test_dispatcher_requires_interior_temperature_observations_without_large_gaps(observed) -> None:
    snapshot = _snapshot_probe(SimpleNamespace(belief=_snap_belief), ObservationLedger())
    bands = dispatcher.score_frozen_descent(
        snapshot, _OBSERVED_DESCENT, np.ones(len(_OBSERVED_DESCENT)),
        tripped_or_inhibited=False, completed=True, observed_temperature_k=observed,
    )
    assert bands["80_280K"]["status"] == "NO_TEMPERATURE_SUPPORT"
    if observed == [300.0, 3.0]:
        assert {band["status"] for band in bands.values()} == {"NO_TEMPERATURE_SUPPORT"}


@pytest.mark.parametrize("band", dispatcher.TEMPERATURE_BANDS)
def test_dispatcher_accepts_exact_temperature_gap_boundary(band) -> None:
    lo, hi = dispatcher.TEMPERATURE_BANDS[band]
    snapshot = _snapshot_probe(SimpleNamespace(belief=_snap_belief), ObservationLedger())
    result = dispatcher.score_frozen_descent(
        snapshot, _OBSERVED_DESCENT, np.ones(len(_OBSERVED_DESCENT)),
        tripped_or_inhibited=False, completed=True, observed_temperature_k=np.geomspace(hi, lo, 5),
    )[band]
    assert result["status"] == "EVALUATED"
    assert result["observed_interior_count"] == 3


@pytest.mark.parametrize("sd", ["missing", None, float("nan"), 0.0, -0.5, True])
def test_dispatcher_rejects_rehashed_snapshot_without_positive_finite_sd(sd) -> None:
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("ClassicFeedback")
    payload = run["snapshot"]["payload"]
    if sd == "missing":
        del payload["belief"]["q2_sd_w"]
    else:
        payload["belief"]["q2_sd_w"][0] = sd
    # A permissive sender can hash NaN, but the canonical snapshot format rejects it.
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=True)
    run["snapshot_sha256"] = run["snapshot"]["snapshot_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    run["band_results_sha256"] = dispatcher._band_results_sha256(run["snapshot_sha256"], run["temperature_bands"])
    bands = dispatcher.score_frozen_descent(
        run["snapshot"], _OBSERVED_DESCENT, np.ones(len(_OBSERVED_DESCENT)),
        tripped_or_inhibited=False, completed=True,
    )
    assert {band["status"] for band in bands.values()} == {"SNAPSHOT_INVALID"}
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")["common_r4"]
    assert counts["evaluated_valid"] == 0
    assert run["band_results_integrity"]["status"] == "INVALID"


@pytest.mark.parametrize("failure", [
    "r4", "looks", "last_look", "off", "blackman", "descent",
    "trip", "inhibit", "off_time", "schedule", "bound_a", "blackman_end", "blackman_upper", "blackman_interior",
])
@pytest.mark.parametrize("on_reference", [False, True])
def test_dispatcher_does_not_admit_unqualified_descent_pairs(failure, on_reference) -> None:
    reference = _comparison_run("B3_oed2")
    run = _comparison_run("ClassicFeedback")
    changed = reference if on_reference else run
    if failure == "r4":
        changed["r4_settlement"]["accepted"] = False
    elif failure == "looks":
        changed["settlement_looks"] = []
    elif failure == "last_look":
        changed["settlement_looks"][-1]["settled_accepted"] = False
    elif failure == "off":
        changed["off_ab_confirmed"] = False
    elif failure == "blackman":
        changed["rmax"]["verdict_full"] = "FAIL"
    elif failure == "descent":
        changed["descent_quality_ok"] = False
    elif failure == "trip":
        changed["lifecycle"]["trip_time_s"] = 10.0
    elif failure == "inhibit":
        changed["lifecycle"]["external_inhibit_count"] = 1
    elif failure == "off_time":
        changed["lifecycle"]["zero_confirmed_s"] += 1.0
    elif failure == "schedule":
        changed["settlement_looks"][-1]["schedule_ok"] = False
    elif failure == "bound_a":
        changed["r4_settlement"]["bound_a_1200_k"] = 0.020
    elif failure == "blackman_end":
        changed["rmax"]["eval_window_s"][-1] -= 2.0
    elif failure == "blackman_upper":
        changed["rmax"]["u_full_k"] = 0.110
    elif failure == "blackman_interior":
        changed["rmax"]["interior_qualified"] = False
    assert changed["run_complete"] is True
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    expected = "PROTOCOL_INCOMPARABLE" if failure == "blackman_end" else "UNDEFINED"
    assert run["resources_vs_reference"]["status"] == expected
    assert changed["band_results_integrity"]["status"] == "INVALID"


def test_dispatcher_constant_curve_error_stays_at_the_e_inf_boundary() -> None:
    grid = dispatcher.log_temperature_grid(4.5, 6.0)
    error = np.full_like(grid, 0.0001105209851505233)
    e_inf, e_2 = dispatcher._log_band_errors(error, np.zeros_like(grid))
    assert e_2 == e_inf == error[0]


@pytest.mark.parametrize("edit", [
    {"e_inf_w": 0.0, "e_2_w": 1.0, "rmse_w": 1.0, "targets_met": True},
    {"e_inf_w": 0.5, "e_2_w": 0.4, "rmse_w": 0.4, "targets_met": True},
    {"targets_met": False},
    {"target_e_inf_w": 99.0},
])
def test_dispatcher_rejects_rehashed_inconsistent_curve_metrics(edit) -> None:
    reference, run = _comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")
    run["temperature_bands"]["3_6K"].update(edit)
    run["band_results_sha256"] = dispatcher._band_results_sha256(run["snapshot_sha256"], run["temperature_bands"])
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2")["common_r4"]
    assert counts["evaluated_valid"] == 0
    assert run["band_results_integrity"] == {"status": "INVALID", "reason": "invalid_band_metrics:3_6K"}


def test_dispatcher_preserves_predeclared_denominators_and_separates_resources() -> None:
    reference, run = _comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")
    plan = {(arm, "dev_01_nominal", 1001): "common_r4" for arm in ("B3_oed2", "ClassicFeedback")}
    with pytest.raises(ValueError, match="duplicate dispatcher job"):
        dispatcher.compare_dispatcher_runs([reference, run, deepcopy(run)], reference_arm="B3_oed2", planned_jobs=plan)
    for received in ([run], [reference], []):
        counts = dispatcher.compare_dispatcher_runs(received, reference_arm="B3_oed2", planned_jobs=plan)["common_r4"]
        assert counts["assigned"] == 1
        assert counts["launched"] == int(run in received)
        assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert run["resources_vs_reference"]["reason"] == "reference_result_missing"
    run["energy_j"] = 1.5 * reference["energy_j"]
    counts = dispatcher.compare_dispatcher_runs([reference, run], reference_arm="B3_oed2", planned_jobs=plan)["common_r4"]
    assert run["resources_vs_reference"]["status"] == "UNDEFINED"
    assert counts["assigned"] == counts["launched"] == 1
    assert counts["completed_qualified"] == counts["evaluated_valid"] == counts["matched_resources"] == 0


def test_dispatcher_implicit_300_k_has_the_explicit_run_identity(monkeypatch) -> None:
    from formal.adaptive_oed import evaluator

    def stop_before_run(scenario, config, recorder, **kwargs):
        raise RuntimeError(f"{config.t_init_k}:{recorder.identity['run_id']}")

    monkeypatch.setattr(evaluator, "_execute_closed_loop_core", stop_before_run)
    scenario = replace(next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal"), seed=1001)
    args = (scenario, "B3_oed2", 7200.0)
    with pytest.raises(RuntimeError, match=r"^300\.0:") as default:
        dispatcher._run_descent(*args)
    with pytest.raises(RuntimeError) as explicit:
        dispatcher._run_descent(*args, t_init_k=300.0)
    assert default.value.args == explicit.value.args


def test_blackman_conformal_rank_fails_closed_and_keeps_passport_rank(monkeypatch) -> None:
    calls = []

    def synthetic_noise(times, **kwargs):
        calls.append(1)
        return np.zeros_like(times)

    monkeypatch.setattr(rmax_blackman, "_simulate_irregular_ou_white", synthetic_noise)
    times = np.arange(0.0, 12.0, 0.125)
    operator = rmax_blackman.build_blackman_operator(times)
    with pytest.raises(ValueError, match=r"insufficient n_cal=20.*21"):
        rmax_blackman.calibrate_full_range_q(operator, n_cal=20, delta_mc=0.001)
    assert not calls
    result = rmax_blackman.calibrate_full_range_q(operator, n_cal=16384, multiplicity=3)
    assert result["rank_1based"] == 15675
    assert len(calls) == 16384


@pytest.mark.parametrize(("scope", "point", "mean"), [
    ("single_exp", 2.05945, 2.67203),
    ("cascade_monotone", 2.76003, 3.45530),
    ("cascade_cone", 3.35185, 4.11698),
])
def test_phase2_discrete_tail_coefficients(scope, point, mean) -> None:
    times = np.arange(2200.0, 3700.1, 0.125)  # R4 trailing 1500 s within the 1700–3700 s record.
    weights = settlement_v2.compute_ols_drift_weights(times)
    kwargs = {"t_end_s": 3700.0, "tail_envelope_class": scope, "tail_origin_s": 0.0}
    assert settlement_v2.rho_discrete_ols(times, weights, 1200.0, **kwargs) == pytest.approx(point, abs=5e-6)
    assert settlement_v2.rho_mean600_discrete_ols(times, weights, 1200.0, **kwargs) == pytest.approx(mean, abs=5e-6)


@pytest.mark.parametrize("scheduled_s", [3200.0, 3400.0, 3600.0])
@pytest.mark.parametrize("delta_k", [0.005, 0.010])
@pytest.mark.parametrize("perturbation_k", [-1e-5, 1e-5])
def test_v26_cone_off_coefficients_recover_analytic_point_and_mean(scheduled_s, delta_k, perturbation_k) -> None:
    off_s = 1726.720
    times = off_s + np.arange(round(scheduled_s * 8) + 1) * 0.125
    ols_times = times[times >= off_s + scheduled_s - 2400.0 - 1e-9]
    elapsed = ols_times - off_s
    profile = np.exp(-elapsed / 1200.0) - np.exp(-elapsed / 900.0)
    weights = settlement_v2.compute_ols_drift_weights(elapsed)
    cfg = replace(_EXACT_SINGLE_TAIL, tail_envelope_class="cascade_cone", eq_tol_primary_k=delta_k)
    coefficients = settlement_v2.replay_r4_ols_tail_ratios(
        times, off_s=off_s, look_s=off_s + scheduled_s, scheduled_s=scheduled_s, cfg=cfg,
    )
    mean_response = np.mean(profile[ols_times >= off_s + scheduled_s - 600.0 - 1e-9])
    for ratio, response in zip(coefficients, (profile[-1], mean_response), strict=True):
        amplitude = (delta_k + perturbation_k) / response
        drift = float(weights @ (amplitude * profile))
        bound = settlement_v2.r4_bound_k(ratio, drift, 0.0, 0.0)
        assert bound == pytest.approx(delta_k + perturbation_k, abs=1e-13)
        assert settlement_v2.r4_proximity_verified(bound, delta_k) == (perturbation_k < 0.0)
        assert settlement_v2.r4_bound_k(ratio, drift, 0.0002, 0.0003) == pytest.approx(
            bound + ratio * 0.0002 + 0.0003,
        )


@pytest.mark.parametrize("origin", [float("nan"), -1.0, 1.0, 800.0, 10**400])
def test_settlement_without_a_valid_prior_origin_preserves_drift_only(settlement_samples, origin) -> None:
    result = _v26_settlement_look(settlement_samples, cfg=replace(_EXACT_SINGLE_TAIL, tail_origin_s=origin))
    assert result.drift_verified_5mK
    assert result.status == "unresolved_tail_envelope" and "UNRESOLVED_TAIL_ENVELOPE" in result.reason
    assert not result.settled_accepted
    assert not result.equilibrium_proximity_verified_10mK


def test_v26_unsubstantiated_slow_screen_cannot_certify_proximity(settlement_samples) -> None:
    # A slow hidden mode can pass the measured drift gate despite exceeding the proximity tolerance.
    samples = settlement_samples | {
        "t2": [(t, at, 3.2 + 0.020 * math.exp(-t / 6000.0), cid, a) for t, at, _, cid, a in settlement_samples["t2"]],
        "t_scr": [(t, at, 82.0 + math.exp(-t / 6000.0), cid, a) for t, at, _, cid, a in settlement_samples["t_scr"]],
    }
    assert samples["t2"][-1][2] - 3.2 > 0.010
    result = _v26_settlement_look(samples, cfg=settlement_v2.SequentialSettlementConfig())
    assert result.drift_verified_5mK
    assert result.status == "unresolved_tail_envelope"
    assert not result.settled_accepted and not result.proximity_verified


def test_v26_remainder_budget_can_preclude_proximity_without_changing_drift(settlement_samples) -> None:
    exact = _v26_settlement_look(settlement_samples)
    with_remainder = _v26_settlement_look(
        settlement_samples, cfg=replace(_EXACT_SINGLE_TAIL, tail_remainder_bounds_k=(0.0001, 0.010, 0.0003)),
    )
    assert exact.settled_accepted
    assert with_remainder.drift_verified_5mK and not with_remainder.settled_accepted
    assert with_remainder.u_seq_guarded_k == exact.u_seq_guarded_k
    assert with_remainder.eq_bounds.r_eq_upper_t2_1200_k == pytest.approx(
        exact.eq_bounds.r_eq_upper_t2_1200_k + with_remainder.eq_bounds.rho_disc_t2_1200 * 0.0001 + 0.010,
    )


def test_tail_coefficients_fail_closed_on_invalid_denominator_or_trailing_mean() -> None:
    kwargs = {"tail_envelope_class": "single_exp", "tail_origin_s": 0.0}
    point = settlement_v2.rho_discrete_ols
    mean = settlement_v2.rho_mean600_discrete_ols
    t = np.linspace(2200.0, 3700.0, 9)
    w = settlement_v2.compute_ols_drift_weights(t)
    for invalid_weights in (-w, w * 1e-22, np.full_like(w, math.nan), np.zeros_like(w)):
        assert math.isinf(point(t, invalid_weights, 1200.0, **kwargs))
    assert math.isinf(point(np.array([]), np.array([]), 1200.0, **kwargs))
    assert math.isinf(point(t, w, 1200.0))
    assert math.isinf(mean(t, w, 1200.0, t_end_s=5000.0, **kwargs))
    assert math.isinf(mean(t, w, 1200.0, mean_window_s=1300.0, **kwargs))


@pytest.mark.parametrize("reference_side", [False, True])
@pytest.mark.parametrize(("section", "key", "value"), [
    ("look", "channels_complete", False), ("look", "drift_verified_5mK", False),
    ("look", "two_block_ok", False), ("look", "u_seq_guarded_k", 0.080),
    ("look", "proximity_verified", False),
    ("look", "u_seq_guarded_k", 0.005), ("look", "u_seq_base_k", 0.080),
    ("look", "d_hat_full_k", 0.080), ("look", "two_block_abs_k", 0.080),
    ("eq", "rho_disc_t2_1200", 30.0), ("eq", "eq_verified_by_tol", {"5mK": {"t2_1200": False}}),
    ("eq", "tail_origin_s", 0.0), ("eq", "tail_envelope_class", "cascade_cone"),
    ("eq", "tail_remainder_bounds_k", [0.001, 0.0, 0.0]),
    ("eq", "tail_remainder_bounds_k", [0.0, 0.001, 0.0]),
    ("eq", "tail_remainder_bounds_k", [0.0, 0.0, 0.001]),
    ("endpoint", "requested_end_s", 1724.720), ("endpoint", "right_buffer_ok", False),
    ("endpoint", "explicit_right_endpoint_evaluated", False),
    ("endpoint", "requested_start_s", 1.0), ("endpoint", "left_buffer_ok", False),
    ("endpoint", "left_buffer_s", 0.0), ("endpoint", "right_buffer_s", 0.0),
])
def test_dispatcher_fails_closed_on_nested_r4_or_e1_tampering(reference_side, section, key, value) -> None:
    reference, competitor = _comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")
    changed = reference if reference_side else competitor
    look = changed["settlement_looks"][-1]
    target = {"look": look, "eq": look["eq_bounds"], "endpoint": changed["rmax"]["eval_endpoint_audit"]}
    target[section][key] = value
    counts = dispatcher.compare_dispatcher_runs([reference, competitor], reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


@pytest.mark.parametrize("reference_side", [False, True])
@pytest.mark.parametrize("forgery", ["geometry", "zero_error", "reference_vector", "initial_temperature"])
def test_dispatcher_rejects_rehashed_impossible_warm_bands_and_t0(reference_side, forgery) -> None:
    reference = _comparison_run("B3_oed2", warm=True)
    competitor = _comparison_run("ClassicFeedback", warm=True)
    changed = reference if reference_side else competitor
    bands = changed["temperature_bands"]
    warm = bands["80_280K"]
    assert warm["status"] == "EVALUATED" and warm["rmse_w"] > 0
    if forgery == "geometry":
        warm.update(observed_interior_count=3, observed_max_log_gap=0.001)
    elif forgery == "zero_error":
        warm.update(e_inf_w=0.0, e_2_w=0.0, rmse_w=0.0, targets_met=True)
    elif forgery == "reference_vector":
        warm["reference_w"][0] += 0.1
    else:
        changed["t_init_k"] = 297.0
    changed["band_results_sha256"] = dispatcher._band_results_sha256(changed["snapshot_sha256"], bands)
    counts = dispatcher.compare_dispatcher_runs([reference, competitor], reference_arm="B3_oed2")["common_r4"]
    assert counts["evaluated_valid"] == 0
    if forgery == "reference_vector":
        # A diagnostic row supplies no independent reference. The +/- error
        # can retain the same norms, but the row cannot gain qualification.
        assert changed["independent_review"]["status"] == "UNVERIFIED"
        assert changed["independent_review"]["evaluated"] == []
    else:
        assert changed["band_results_integrity"]["status"] == "INVALID"
    if forgery == "initial_temperature":
        assert counts["completed_qualified"] == counts["matched_resources"] == 0
        assert competitor["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"


@pytest.mark.parametrize("changes", [
    {"tail_envelope_class": "cascade_cone"}, {"eq_tol_primary_k": 0.010},
    {"tail_remainder_bounds_k": (0.0001, 0.0001, 0.0001)},
])
def test_dispatcher_tail_envelope_is_bound_to_protocol_and_accepted_look(changes) -> None:
    reference = _comparison_run("B3_oed2")
    competitor = _comparison_run("ClassicFeedback", settlement_cfg=replace(_EXACT_SINGLE_TAIL, **changes))
    counts = dispatcher.compare_dispatcher_runs([reference, competitor], reference_arm="B3_oed2")["common_r4"]
    assert counts["completed_qualified"] == 0
    assert counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert competitor["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"
    competitor["settlement_looks"][-1]["eq_bounds"]["tail_origin_s"] = 2.0
    counts = dispatcher.compare_dispatcher_runs([reference, competitor], reference_arm="B3_oed2")["common_r4"]
    assert counts["completed_qualified"] == 0


def test_dispatcher_common_passport_excludes_the_actual_off_time() -> None:
    reference = _comparison_run("B3_oed2", time_offset=1700.0)
    competitor = _comparison_run("ClassicFeedback", time_offset=1701.0)
    assert reference["lifecycle"]["zero_confirmed_s"] != competitor["lifecycle"]["zero_confirmed_s"]
    assert reference["protocol_digest"] == competitor["protocol_digest"]
    passport = competitor["common_protocol"]["settlement"]
    assert passport["tail_origin_rule"] == "first_confirmed_dual_off"
    assert "tail_origin_s" not in passport
    counts = dispatcher.compare_dispatcher_runs([reference, competitor], reference_arm="B3_oed2")["common_r4"]
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


@pytest.mark.parametrize(("section", "key", "value"), [
    ("settlement", "tail_origin_s", 0.0), ("settlement", "ols_window_s", 1800.0),
    ("decision", "equilibrium_max_k", 0.010), ("settlement", "tail_remainder_bounds_k", [0.001, 0.0, 0.0]),
])
def test_dispatcher_rejects_rehashed_tampered_v26_manifest(section, key, value) -> None:
    reference, competitor = _comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")
    manifest = competitor["common_protocol"]
    manifest[section][key] = value
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    competitor["protocol_digest"] = hashlib.sha256(encoded.encode()).hexdigest()
    counts = dispatcher.compare_dispatcher_runs([reference, competitor], reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert competitor["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"


def _set_r4_reported_bound(row, passport, unbudgeted_bound_k) -> float:
    look = row["settlement_looks"][-1]
    eq = look["eq_bounds"]
    rho, rho_mean = eq["rho_disc_t2_1200"], eq["rho_mean600_t2_1200"]
    terms = {key: look[key] for key in ("d_hat_full_k", "se_full_k", "b_gm_k", "b_init_k", "b_shape_k")}
    terms["d_hat_full_k"] = 0.0
    _, additive = settlement_v2.r4_drift_budget_k(passport, **terms)
    terms["d_hat_full_k"] = unbudgeted_bound_k / rho - additive
    base, drift = settlement_v2.r4_drift_budget_k(passport, **terms)
    b_d, b_end, b_mean = passport.tail_remainder_bounds_k
    end = settlement_v2.r4_bound_k(rho, drift, b_d, b_end)
    look.update(terms, u_seq_base_k=base, u_seq_guarded_k=drift, proximity_verified=end <= passport.eq_tol_primary_k)
    eq.update(
        r_eq_upper_t2_1200_k=end,
        r_eq_upper_t2_mean600_1200_k=settlement_v2.r4_bound_k(rho_mean, drift, b_d, b_mean),
        tail_remainder_bounds_k=list(passport.tail_remainder_bounds_k),
        eq_verified_by_tol={f"{tol * 1000:g}mK": {"t2_1200": end <= tol} for tol in (0.005, 0.010)},
    )
    row["r4_settlement"]["bound_a_1200_k"] = end
    return end


@pytest.mark.parametrize("case", ["threshold", "remainder"])
def test_dispatcher_rejects_bilateral_r4_passport_substitution_with_frozen_snapshots(case) -> None:
    if case == "threshold":
        original = _EXACT_SINGLE_TAIL
        substituted = replace(original, eq_tol_primary_k=0.010)
        raw_bound = 0.006
    else:
        original = replace(_EXACT_SINGLE_TAIL, tail_remainder_bounds_k=(0.0, 0.002, 0.003))
        substituted = _EXACT_SINGLE_TAIL
        raw_bound = 0.004

    pair = json.loads(json.dumps([
        _comparison_run(arm, warm=True, settlement_cfg=original) for arm in ("B3_oed2", "ClassicFeedback")
    ]))
    frozen = [deepcopy(row["snapshot"]) for row in pair]
    for row in pair:
        assert _set_r4_reported_bound(row, original, raw_bound) == pytest.approx(0.006)
    counts = dispatcher.compare_dispatcher_runs(pair, reference_arm="B3_oed2")["common_r4"]
    assert counts["matched_resources"] == counts["evaluated_valid"] == 0

    for row in pair:
        protocol = row["common_protocol"]
        protocol["settlement"]["eq_tol_primary_k"] = substituted.eq_tol_primary_k
        protocol["decision"]["equilibrium_max_k"] = substituted.eq_tol_primary_k
        protocol["settlement"]["tail_remainder_bounds_k"] = list(substituted.tail_remainder_bounds_k)
        encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
        row["protocol_digest"] = hashlib.sha256(encoded.encode()).hexdigest()
        assert _set_r4_reported_bound(row, substituted, raw_bound) == pytest.approx(raw_bound)
        assert raw_bound <= substituted.eq_tol_primary_k
    assert [row["snapshot"] for row in pair] == frozen
    counts = dispatcher.compare_dispatcher_runs(pair, reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


def test_dispatcher_compares_the_snapshot_passport_with_the_approved_manifest() -> None:
    alt = replace(_EXACT_SINGLE_TAIL, eq_tol_primary_k=0.010)
    pair = [_comparison_run(arm, settlement_cfg=alt) for arm in ("B3_oed2", "ClassicFeedback")]
    counts = dispatcher.compare_dispatcher_runs(
        pair, reference_arm="B3_oed2", expected_protocol=pair[0]["common_protocol"],
    )["common_r4"]
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    approved_other = _comparison_run("B3_oed2")["common_protocol"]
    counts = dispatcher.compare_dispatcher_runs(
        pair, reference_arm="B3_oed2", expected_protocol=approved_other,
    )["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


@pytest.mark.parametrize(("field", "value"), [
    ("ls218_poll_interval_s", 0.2), ("max_horizon_s", 10000.0), ("dt_control_s", 0.21),
    ("dt_control_s", 1e-9), ("dt_control_s", 1e20),
])
def test_dispatcher_requires_the_same_clock_and_horizon_as_the_r4_controller(field, value) -> None:
    runs = [_comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")]
    for run in runs:
        manifest = run["common_protocol"]
        manifest["simulator"][field] = value
        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
        run["protocol_digest"] = hashlib.sha256(encoded.encode()).hexdigest()
    config = PlantConfig(**runs[0]["common_protocol"]["simulator"])
    with pytest.raises(ValueError, match="8 Hz tract"):
        settlement_v2.r4_protocol_manifest(config, settlement_cfg=_EXACT_SINGLE_TAIL)
    counts = dispatcher.compare_dispatcher_runs(runs, reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0


@pytest.mark.parametrize("reference_side", [False, True])
@pytest.mark.parametrize(("field", "value"), [("max_qualified_support_gap_s", 0.500), ("n_truncated_edge_rows", 1)])
def test_dispatcher_rejects_e1_contradictory_support(reference_side, field, value) -> None:
    reference, competitor = _comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")
    changed = reference if reference_side else competitor
    changed["rmax"][field] = value
    counts = dispatcher.compare_dispatcher_runs([reference, competitor], reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert competitor["resources_vs_reference"]["status"] == "PROTOCOL_INCOMPARABLE"


def _set_reported_r4_grid(run, times: np.ndarray) -> tuple[float, float]:
    look = run["settlement_looks"][-1]
    bounds = look["eq_bounds"]
    ols_window_s = settlement_v2.SequentialSettlementConfig().ols_window_s
    ols_times = times[times >= look["eval_time_s"] - ols_window_s - 1e-9]
    look.update(t2_post_off_sample_times_s=times.tolist(), n_samples_ols=ols_times.size)
    weights = settlement_v2.compute_ols_drift_weights(ols_times)
    options = {
        "t_end_s": look["eval_time_s"], "tail_envelope_class": bounds["tail_envelope_class"],
        "tail_origin_s": bounds["tail_origin_s"],
    }
    rho = settlement_v2.rho_discrete_ols(ols_times, weights, 1200.0, **options)
    rho_mean = settlement_v2.rho_mean600_discrete_ols(ols_times, weights, 1200.0, **options)
    assert math.isfinite(rho) and math.isfinite(rho_mean)
    b_d, b_end, b_mean = bounds["tail_remainder_bounds_k"]
    bound_a = settlement_v2.r4_bound_k(rho, look["u_seq_guarded_k"], b_d, b_end)
    bounds.update(
        rho_disc_t2_1200=rho, r_eq_upper_t2_1200_k=bound_a,
        rho_mean600_t2_1200=rho_mean,
        r_eq_upper_t2_mean600_1200_k=settlement_v2.r4_bound_k(rho_mean, look["u_seq_guarded_k"], b_d, b_mean),
    )
    run["r4_settlement"]["bound_a_1200_k"] = bound_a
    return rho, rho_mean


@pytest.mark.parametrize("reference_side", [False, True])
@pytest.mark.parametrize("target", [
    "point", "mean", "legacy_ols_grid", "truncated_grid", "broken_grid", "wrong_ols_count",
    "sparse_mean_tail", "sparse_environment_tail", "sparse_post_off", "sparse_before_ols",
])
def test_dispatcher_replays_both_r4_ratios_on_reported_grid(reference_side, target) -> None:
    reference, competitor = _comparison_run("B3_oed2"), _comparison_run("ClassicFeedback", thinned=True)
    records = json.loads(json.dumps([reference, competitor]))
    reference, competitor = records
    counts = dispatcher.compare_dispatcher_runs(records, reference_arm="B3_oed2")["common_r4"]
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    changed = reference if reference_side else competitor
    look = changed["settlement_looks"][-1]
    bounds = look["eq_bounds"]
    forged_bound = 0.01 * look["u_seq_guarded_k"]
    if target == "point":
        bounds["rho_disc_t2_1200"] = 0.01
        bounds["r_eq_upper_t2_1200_k"] = changed["r4_settlement"]["bound_a_1200_k"] = forged_bound
    elif target == "mean":
        bounds["rho_mean600_t2_1200"] = 0.01
        bounds["r_eq_upper_t2_mean600_1200_k"] = forged_bound
    elif target == "legacy_ols_grid":
        look["ols_sample_times_s"] = look.pop("t2_post_off_sample_times_s")[-look["n_samples_ols"]:]
    elif target == "truncated_grid":
        look["t2_post_off_sample_times_s"] = look["t2_post_off_sample_times_s"][-look["n_samples_ols"]:]
    elif target == "broken_grid":
        look["t2_post_off_sample_times_s"][100] += 0.010
    elif target == "wrong_ols_count":
        look["n_samples_ols"] -= 1
    else:
        # Keep an 8 Hz OLS grid with high total coverage and thin one required window.
        look_s = look["eval_time_s"]
        off = changed["lifecycle"]["zero_confirmed_s"]
        times = np.asarray(look["t2_post_off_sample_times_s"])
        if target == "sparse_before_ols":
            start, end = off, off + 300
        elif target == "sparse_post_off":
            start, end = off + 600, off + 900
        else:
            duration = 300 if target == "sparse_mean_tail" else 60
            start, end = look_s - duration, look_s
        times = times[(times < start) | (times > end) | (np.arange(times.size) % 2 == 0)]
        _set_reported_r4_grid(changed, times)
    counts = dispatcher.compare_dispatcher_runs(records, reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert changed["band_results_integrity"]["status"] == "INVALID"


@pytest.mark.parametrize("reference_side", [False, True])
@pytest.mark.parametrize(("removed", "edge_tick", "accepted"), [
    (533, "present", False), (400, "present", True), (482, "present", False), (481, "present", True),
    (481, "absent", False), (481, "hidden", True),
])
def test_r4_partial_post_off_coverage_uses_full_block(reference_side, removed, edge_tick, accepted) -> None:
    records = [_comparison_run("B3_oed2"), _comparison_run("ClassicFeedback")]
    changed = records[0 if reference_side else 1]
    off_s = changed["lifecycle"]["zero_confirmed_s"]
    look_s = changed["lifecycle"]["base_settled_s"]
    scheduled_s = _FIRST_LOOK_S
    cfg = _EXACT_SINGLE_TAIL
    times = off_s + np.arange(round(scheduled_s * 8) + 1) * 0.125
    # Thin the last 100 s of post-OFF block 3, keeping both endpoints.
    drop = np.linspace(6401, 7199, removed, dtype=int)
    t2_times = np.delete(times, drop)
    if edge_tick == "absent":
        t2_times = np.delete(t2_times, 6400)
    elif edge_tick == "hidden":
        t2_times[6400] = look_s - cfg.ols_window_s - 2e-9
    if edge_tick != "present":
        # Both red probes have exactly the same OLS suffix.
        np.testing.assert_array_equal(
            t2_times[t2_times >= look_s - cfg.ols_window_s - 1e-9],
            np.delete(times, drop)[6401:],
        )
    live = settlement_v2.evaluate_r4_seq1500_look(
        look_index=0, scheduled_s_k=scheduled_s, t_off_s=off_s, t_now_s=look_s,
        branch_a_off_confirmed=True, branch_b_off_confirmed=True, cfg=cfg,
        t2_samples=[(float(t), 3.2) for t in t2_times],
        t1_samples=[(float(t), 48.0) for t in times],
        t_scr_samples=[(float(t), 82.0) for t in times],
        tf_top_samples=[(float(t), 3.3) for t in times],
    )
    assert live.settled_accepted is accepted
    reported = _set_reported_r4_grid(changed, t2_times)
    replayed = settlement_v2.replay_r4_ols_tail_ratios(
        t2_times, off_s=off_s, look_s=look_s, scheduled_s=scheduled_s, cfg=cfg,
    )
    if accepted:
        assert live.eq_bounds is not None
        assert live.t2_post_off_sample_times_s == tuple(t2_times)
        assert replayed == reported == (live.eq_bounds.rho_disc_t2_1200, live.eq_bounds.rho_mean600_t2_1200)
    else:
        count = 2401 - removed - (edge_tick == "absent")
        assert live.reason == f"r4_temperature_coverage:T2:post_off_block_3:n={count}<1920"
        assert replayed == (math.inf, math.inf)
    records = json.loads(json.dumps(records))
    counts = dispatcher.compare_dispatcher_runs(records, reference_arm="B3_oed2")["common_r4"]
    assert counts["launched"] == 1
    assert counts["completed_qualified"] == counts["matched_resources"] == counts["evaluated_valid"] == 0
    assert records[0 if reference_side else 1]["band_results_integrity"]["status"] == ("VALID" if accepted else "INVALID")


@pytest.mark.parametrize(("phase_s", "look_shift_s", "edge_tick_shift_s", "first_tick_shift_s", "accepted"), [
    (0.0, 2e-9, 0.0, 0.0, True),
    (0.08, 2e-9, 0.0, 0.0, False),
    (0.0, 2e-9, 0.0, -2e-9, True),
    (0.0, 0.0, -2e-9, 0.0, True),
])
def test_r4_replay_matches_live_with_staggered_grid(
    phase_s, look_shift_s, edge_tick_shift_s, first_tick_shift_s, accepted,
) -> None:
    off_s, scheduled_s = 1726.720, _FIRST_LOOK_S
    look_s = off_s + scheduled_s + look_shift_s
    cfg = _EXACT_SINGLE_TAIL
    times = off_s + phase_s + np.arange(round(scheduled_s * 8) + 1) * 0.125
    times = times[times <= look_s]
    start_s = look_s - cfg.ols_window_s
    t2_times = times.copy()
    t2_times[6400] += edge_tick_shift_s
    visible = np.flatnonzero((t2_times >= start_s - 1e-9) & (t2_times <= off_s + 900 + 1e-9))
    # 319 visible ticks need 1601 unseen ticks, possible when the boundary tick is hidden.
    drop = np.linspace(visible[1], visible[-2], visible.size - 319, dtype=int)
    t2_times = np.delete(t2_times, drop)
    t2_times[visible[0]] += first_tick_shift_s
    live = settlement_v2.evaluate_r4_seq1500_look(
        look_index=0, scheduled_s_k=scheduled_s, t_off_s=off_s, t_now_s=look_s,
        branch_a_off_confirmed=True, branch_b_off_confirmed=True, cfg=cfg,
        t2_samples=[(float(t), 3.2) for t in t2_times],
        t1_samples=[(float(t), 48.0) for t in times],
        t_scr_samples=[(float(t), 82.0) for t in times],
        tf_top_samples=[(float(t), 3.3) for t in times],
    )
    assert live.settled_accepted is accepted
    ratios = settlement_v2.replay_r4_ols_tail_ratios(
        t2_times, off_s=off_s, look_s=look_s, scheduled_s=scheduled_s, cfg=cfg,
    )
    expected = (math.inf, math.inf) if live.eq_bounds is None else (
        live.eq_bounds.rho_disc_t2_1200, live.eq_bounds.rho_mean600_t2_1200,
    )
    assert ratios == expected


def test_r4_replay_matches_live_after_clock_accumulation() -> None:
    clock = np.cumsum(np.full(26500, 0.2))
    off_s, look_s = float(clock[8499]), float(clock[-1])
    scheduled_s = 3600.0
    times = np.arange(1700.08, 5300.0, 0.125)
    samples = {
        channel: [(float(t), value) for t in times]
        for channel, value in (("t2", 3.2), ("t1", 48.0), ("t_scr", 82.0), ("tf_top", 3.3))
    }
    cfg = _EXACT_SINGLE_TAIL
    live = settlement_v2.evaluate_r4_seq1500_look(
        look_index=2, scheduled_s_k=scheduled_s, t_off_s=off_s, t_now_s=look_s,
        branch_a_off_confirmed=True, branch_b_off_confirmed=True, cfg=cfg,
        t2_samples=samples["t2"], t1_samples=samples["t1"], t_scr_samples=samples["t_scr"],
        tf_top_samples=samples["tf_top"],
    )
    assert live.settled_accepted and live.eq_bounds is not None
    assert settlement_v2.replay_r4_ols_tail_ratios(
        np.asarray(live.t2_post_off_sample_times_s), off_s=off_s, look_s=look_s, scheduled_s=scheduled_s, cfg=cfg,
    ) == (live.eq_bounds.rho_disc_t2_1200, live.eq_bounds.rho_mean600_t2_1200)


@pytest.mark.parametrize("channel", ["t2", "t1", "t_scr", "tf_top"])
@pytest.mark.parametrize("kind", [
    "legacy", "conversion", "same_time", "overflow_time", "nan_time", "infinite_time",
])
def test_direct_r4_conflict_is_invariant_to_order(settlement_samples, channel, kind) -> None:
    samples = settlement_samples.copy()
    rows = samples[channel]
    index = 8000
    ts, ta, value, cid, aperture = rows[index]
    if kind == "legacy":
        first, alternative = (ts, value), (ts, value + 1)
    elif kind in ("conversion", "same_time"):
        first = rows[index]
        alt_id = cid if kind == "conversion" else len(rows) + cid
        alternative = (ts, ta, value + 1, alt_id, aperture)
    else:
        first = rows[index]
        invalid_time = {"overflow_time": 10**400, "nan_time": math.nan, "infinite_time": math.inf}[kind]
        alternative = (invalid_time, ta, value, cid, aperture)
    for pair in ((first, alternative), (alternative, first)):
        samples[channel] = [*rows[:index], *pair, *rows[index + 1:]]
        result = _v26_settlement_look(samples)
        assert not result.settled_accepted
        assert result.reason == "CONFLICTING_CONVERSION"


@pytest.mark.parametrize("changed", ["availability", "aperture", "sample_time", "nonfinite_value", "overflow_value", "overflow_aperture"])
def test_direct_r4_conflict_compares_conversion_payload(settlement_samples, changed) -> None:
    samples = settlement_samples.copy()
    rows = samples["t2"]
    index = 8000
    first = rows[index]
    ts, ta, value, cid, aperture = first
    alternative = {
        "availability": (ts, ta + 0.1, value, cid, aperture),
        "aperture": (ts, ta, value, cid, aperture + 0.1),
        "sample_time": (-0.125, ta, value, cid, aperture),
        "nonfinite_value": (ts, ta, math.nan, cid, aperture),
        "overflow_value": (ts, ta, 10**400, cid, aperture),
        "overflow_aperture": (ts, ta, value, cid, 10**400),
    }[changed]
    for pair in ((first, alternative), (alternative, first)):
        samples["t2"] = [*rows[:index], *pair, *rows[index + 1:]]
        result = _v26_settlement_look(samples)
        assert not result.settled_accepted
        assert result.reason == "CONFLICTING_CONVERSION"


def test_direct_r4_exact_repeat_and_future_conflict_preserve_causal_look(settlement_samples) -> None:
    samples = settlement_samples.copy()
    row = samples["t2"][-1]
    ts, ta, value, cid, aperture = row
    available_after = math.nextafter(ta, math.inf)
    future_payload = (ts, available_after, 10**400, cid, aperture)
    future_time = (10**400, available_after, value, cid, aperture)
    original = _v26_settlement_look(settlement_samples)
    assert original.settled_accepted
    samples["t2"] = [future_time, future_payload, *samples["t2"], row, future_payload, future_time]
    assert _v26_settlement_look(samples) == original
