"""Regression tests for B3 / Track 8 F3: public latched actuator status & fail-closed shelf gates.

Verifies GPT-6.3 Astra Consultation #17 §2 (F3):
- `PlantState` exposes explicit public `actuator_mode` (`TRACK` | `TRIP` | `UNKNOWN`) and
  `tripped` (`bool | None`), defaulting fail-closed to `("UNKNOWN", None)`.
- `CoupledCryoPlant.state()` truthfully sets latched `("TRACK", False)` / `("TRIP", True)`
  without relying on private `_tripped` or wrapper-name introspection.
- `run_terminal_stationary_shelves_post_freeze` fails closed (`control_heating_allowed=False`,
  zero positive commands) at entry AND on every shelf step whenever `plant.state()` reports
  `TRIP`, `tripped=True`, `done=True`, `UNKNOWN`, invalid, or missing actuator status.
- Serialization/deserialization and closed-loop decision replay remain backward-compatible.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed.contracts import (
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
    StoppingDecision,
)
from formal.adaptive_oed.evaluator import (
    _coerce_plant_actuator_status,
    _coerce_plant_state_for_replay,
    _validate_live_actuator_state_for_control,
    run_terminal_stationary_shelves_post_freeze,
    serialize_control_action,
    serialize_input_event,
    serialize_plant_state,
    verify_closed_loop_decisions_by_replay,
)
from formal.adaptive_oed.inference import SequentialBayesianEstimator
from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import _deserialize_plant_state


class _CustomPWrapper:
    """Hostile proxy mirroring Track 8 F3 (`self.p`, zero `_tripped`/`_plant`/`_inner` attrs)."""

    def __init__(
        self,
        inner: CoupledCryoPlant,
        *,
        state_override: Any = None,
        mutate_after_advances: int | None = None,
        mid_shelf_mutation: str | None = None,
    ) -> None:
        self.p = inner
        self._state_override = state_override
        self._mutate_after_advances = mutate_after_advances
        self._mid_shelf_mutation = mid_shelf_mutation
        self.advance_powers: list[float] = []
        self._mutated_active = False

    def _apply_override(self, st: PlantState) -> Any:
        if self._state_override is not None:
            if callable(self._state_override):
                return self._state_override(st)
            return self._state_override
        if self._mutated_active and self._mid_shelf_mutation is not None:
            if self._mid_shelf_mutation == "trip_latch":
                return replace(st, actuator_mode="TRIP", tripped=True)
            if self._mid_shelf_mutation == "unknown":
                return replace(st, actuator_mode="UNKNOWN", tripped=None)
            if self._mid_shelf_mutation == "done":
                return replace(st, done=True)
            if self._mid_shelf_mutation == "none_state":
                return None
        return st

    def state(self) -> Any:
        return self._apply_override(self.p.state())

    def advance(self, power_w: float, **kwargs: Any) -> Any:
        self.advance_powers.append(float(power_w))
        if (
            self._mutate_after_advances is not None
            and len(self.advance_powers) >= self._mutate_after_advances
        ):
            self._mutated_active = True
            if self._mid_shelf_mutation == "real_trip":
                return self.p.advance(0.0, dt_s=kwargs.get("dt_s"), actuator_mode="TRIP")
        return self._apply_override(self.p.advance(power_w, **kwargs))

    def observe(self) -> list[Any]:
        return self.p.observe()


def _make_cold_ready_plant(*, t_init_k: float = 4.5, steps: int = 30) -> tuple[
    PlantConfig,
    CoupledCryoPlant,
    ObservationLedger,
    SequentialBayesianEstimator,
]:
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(t_init_k=t_init_k, dt_control_s=0.2, max_horizon_s=1200.0)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    for _ in range(steps):
        evs = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, evs, ledger)
        st = plant.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    return cfg, plant, ledger, est


def _make_settled_descent_fixture() -> dict[str, Any]:
    """Build a short cold settled zero-load tail so `require_initial_settlement=True` passes."""
    from formal.adaptive_oed.benchmark import _TerminalZeroLoadSettleFSM

    base_sc = make_benchmark_scenarios()[0]
    sc = replace(base_sc, screen_init_k=45.0, screen_final_k=45.0)
    cfg = PlantConfig(t_init_k=3.2, dt_control_s=0.2, max_horizon_s=2000.0, target_sd_w=0.25)
    raw = CoupledCryoPlant()
    st = raw.reset(sc, cfg)
    raw._t1_k = 40.0
    raw._t_screen_k = 45.0

    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    pcfg = PlannerConfig()
    fsm = _TerminalZeroLoadSettleFSM(planner_config=pcfg)
    fsm.start_terminal_ramp(
        state=st,
        stopping_decision=StoppingDecision(
            status="target_reached",
            reason="actuator_status_positive_control_fixture",
            achieved_max_sd_w=0.10,
            achieved_rms_sd_w=0.05,
            target_sd_w=cfg.target_sd_w,
            domain_coverage_frac=1.0,
            marginal_gain_w_per_hr=0.0,
        ),
    )
    applied_powers: list[tuple[float, float]] = []
    branch_powers: list[tuple[float, float, float]] = []
    witness: SettlementWitness | None = None
    base_settled_s: float | None = None

    for _ in range(5000):
        evs = ledger.ingest(raw.observe(), st.now_s)
        fsm.observe_events(evs)
        live_belief = est.update(st, evs, ledger, target_window_s=30.0)
        applied_powers.append((float(st.now_s), float(st.last_applied_power_w)))
        branch_powers.append((float(st.now_s), float(st.power_a_w), float(st.power_b_w)))
        act = fsm.step_terminal(
            state=st,
            new_events=evs,
            ledger=ledger,
            config=cfg,
            live_belief=live_belief,
            estimator=est,
            planner_cfg=pcfg,
            prefix="b3_fixture",
        )
        if (
            act.lifecycle_phase == "BASE_SETTLED"
            and act.settlement_witness is not None
            and act.settlement_witness.settled is True
        ):
            witness = act.settlement_witness
            base_settled_s = float(st.now_s)
            break
        st = raw.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")

    assert witness is not None and witness.settled is True
    assert base_settled_s is not None
    return {
        "config": cfg,
        "planner_cfg": pcfg,
        "raw_plant": raw,
        "ledger": ledger,
        "estimator": est,
        "witness": witness,
        "applied_powers": applied_powers,
        "branch_powers": branch_powers,
        "lifecycle_events": {
            "phases_seen": ["PRE_ENGAGE", "ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED"],
            "zero_confirmed_s": float(fsm.zero_confirmed_at_s or 0.0),
            "base_settled_s": base_settled_s,
            "trip_count": 0,
            "trip_time_s": None,
            "uses_6phase_lifecycle": True,
        },
    }


def test_plant_state_public_actuator_status_defaults_fail_closed_and_latches_trip() -> None:
    """`PlantState` defaults to `('UNKNOWN', None)`, while `CoupledCryoPlant` exposes latched TRACK/TRIP."""
    bare = PlantState(
        now_s=0.0,
        last_applied_power_w=0.0,
        power_a_w=0.0,
        power_b_w=0.0,
        t2_latest_k=4.5,
        t1_latest_k=48.0,
        tf_top_latest_k=4.5,
        tf_mid_latest_k=4.5,
        tf_bot_latest_k=4.5,
        t_screen_latest_k=80.0,
        heater_temp_est_k=4.5,
    )
    assert bare.actuator_mode == "UNKNOWN"
    assert bare.tripped is None

    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(t_init_k=50.0, dt_control_s=0.2, max_horizon_s=100.0)
    plant = CoupledCryoPlant()
    st0 = plant.reset(sc, cfg)
    assert plant.tripped is False
    assert plant.actuator_mode == "TRACK"
    assert st0.actuator_mode == "TRACK"
    assert st0.tripped is False

    st_track = plant.advance(0.05, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    assert st_track.actuator_mode == "TRACK"
    assert st_track.tripped is False
    assert st_track.last_applied_power_w > 0.0

    # Latched TRIP via public advance(..., actuator_mode="TRIP")
    st_trip = plant.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRIP")
    assert plant.tripped is True
    assert plant.actuator_mode == "TRIP"
    assert st_trip.actuator_mode == "TRIP"
    assert st_trip.tripped is True
    assert st_trip.last_applied_power_w == 0.0

    # Remains permanently latched on subsequent TRACK command
    st_after = plant.advance(5.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    assert st_after.actuator_mode == "TRIP"
    assert st_after.tripped is True
    assert st_after.last_applied_power_w == 0.0
    assert plant.state().actuator_mode == "TRIP"
    assert plant.state().tripped is True


@pytest.mark.parametrize("aba_flag", [False, True])
def test_f3_custom_proxy_tripped_plant_fails_closed_at_entry_with_zero_commands(
    aba_flag: bool,
) -> None:
    """Exact Track 8 F3 counterexample: tripped `CoupledCryoPlant` wrapped under `self.p` is blocked."""
    cfg, raw, ledger, est = _make_cold_ready_plant()
    raw.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRIP")
    assert raw.state().actuator_mode == "TRIP"
    assert raw.state().tripped is True

    proxy = _CustomPWrapper(raw)
    assert not hasattr(proxy, "_tripped")
    assert not hasattr(proxy, "_plant")
    assert not hasattr(proxy, "_inner")

    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=aba_flag,
        require_initial_settlement=False,
        shelf_dwell_s=10.0,
        max_shelf_s=20.0,
    )
    ctrl = res["terminal_stationary_controls"]
    assert ctrl["control_heating_allowed"] is False
    assert ctrl["control_heating_blocked_reason"] == "live_plant_tripped_or_done_at_control_entry"
    assert ctrl["shelves"] == []
    assert len(proxy.advance_powers) == 0
    if aba_flag:
        assert ctrl["aba_return_check"]["status"] == "unresolved"
    else:
        assert ctrl["aba_return_check"] is None


@pytest.mark.parametrize(
    ("label", "override_fn", "expected_reason"),
    [
        (
            "done_true",
            lambda st: replace(st, done=True),
            "live_plant_tripped_or_done_at_control_entry",
        ),
        (
            "mode_unknown",
            lambda st: replace(st, actuator_mode="UNKNOWN", tripped=False),
            "live_plant_actuator_status_unknown_at_control_entry",
        ),
        (
            "tripped_none",
            lambda st: replace(st, actuator_mode="TRACK", tripped=None),
            "live_plant_actuator_status_unknown_at_control_entry",
        ),
        (
            "inconsistent_track_but_tripped_true",
            lambda st: replace(st, actuator_mode="TRACK", tripped=True),
            "live_plant_tripped_or_done_at_control_entry",
        ),
        (
            "invalid_mode_string",
            lambda st: replace(st, actuator_mode="ARMED", tripped=False),  # type: ignore[arg-type]
            "live_plant_actuator_status_unknown_at_control_entry",
        ),
        (
            "missing_actuator_attrs",
            lambda st: SimpleNamespace(
                now_s=st.now_s,
                last_applied_power_w=0.0,
                power_a_w=0.0,
                power_b_w=0.0,
                done=False,
            ),
            "live_plant_actuator_status_unknown_at_control_entry",
        ),
        (
            "none_state",
            lambda _st: None,
            "live_plant_actuator_status_unknown_at_control_entry",
        ),
    ],
)
def test_entry_gate_fails_closed_for_unknown_done_inconsistent_and_missing_status(
    label: str,
    override_fn: Any,
    expected_reason: str,
) -> None:
    """Every non-canonical/unknown/done/tripped public status fails closed with 0 commands."""
    cfg, raw, ledger, est = _make_cold_ready_plant()
    proxy = _CustomPWrapper(raw, state_override=override_fn)

    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(1.5,),
        aba_return_check=False,
        require_initial_settlement=False,
        shelf_dwell_s=10.0,
        max_shelf_s=20.0,
    )
    ctrl = res["terminal_stationary_controls"]
    assert ctrl["control_heating_allowed"] is False, label
    assert ctrl["control_heating_blocked_reason"] == expected_reason, label
    assert ctrl["shelves"] == [], label
    assert len(proxy.advance_powers) == 0, label


@pytest.mark.parametrize(
    ("mutation", "expected_reason"),
    [
        ("real_trip", "live_plant_tripped_or_done_during_shelves"),
        ("trip_latch", "live_plant_tripped_or_done_during_shelves"),
        ("done", "live_plant_tripped_or_done_during_shelves"),
        ("unknown", "live_plant_actuator_status_unknown_during_shelves"),
        ("none_state", "live_plant_actuator_status_unknown_during_shelves"),
    ],
)
def test_mid_shelf_trip_done_or_unknown_aborts_immediately_without_further_commands(
    mutation: str,
    expected_reason: str,
) -> None:
    """A mid-shelf TRIP/done/unknown halts immediately on that tick and blocks all subsequent shelves."""
    cfg, raw, ledger, est = _make_cold_ready_plant()
    proxy = _CustomPWrapper(raw, mutate_after_advances=5, mid_shelf_mutation=mutation)

    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(1.2, 2.4),
        aba_return_check=False,
        require_initial_settlement=False,
        shelf_dwell_s=10.0,
        max_shelf_s=40.0,
    )
    ctrl = res["terminal_stationary_controls"]
    assert ctrl["control_heating_allowed"] is False
    assert ctrl["control_heating_blocked_reason"] == expected_reason
    # Aborted right on tick 5 (never continued to tick 6..200 or shelf 2.4 W!)
    assert len(proxy.advance_powers) == 5
    assert len(ctrl["shelves"]) == 1
    assert ctrl["shelves"][0]["settled"] is False
    assert ctrl["shelves"][0]["verdict"] == "unresolved"
    assert ctrl["shelves"][0]["unresolved_reason"] == expected_reason


def test_trip_during_zero_pre_shelf_prevents_any_positive_heating_command() -> None:
    """If the plant trips during `0_pre`, zero positive-power commands are ever emitted."""
    cfg, raw, ledger, est = _make_cold_ready_plant()
    proxy = _CustomPWrapper(raw, mutate_after_advances=4, mid_shelf_mutation="real_trip")

    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(1.5,),
        aba_return_check=True,
        require_initial_settlement=False,
        shelf_dwell_s=10.0,
        max_shelf_s=40.0,
    )
    ctrl = res["terminal_stationary_controls"]
    assert ctrl["control_heating_allowed"] is False
    assert ctrl["control_heating_blocked_reason"] == "live_plant_tripped_or_done_during_shelves"
    assert len(proxy.advance_powers) == 4
    assert all(p == 0.0 for p in proxy.advance_powers)
    assert ctrl["aba_return_check"]["status"] == "unresolved"


def test_positive_control_healthy_custom_proxy_executes_certified_aba_shelves() -> None:
    """Healthy settled `CoupledCryoPlant` wrapped in `_CustomPWrapper(self.p=...)` runs normally."""
    fx = _make_settled_descent_fixture()
    proxy = _CustomPWrapper(fx["raw_plant"])
    assert proxy.state().actuator_mode == "TRACK"
    assert proxy.state().tripped is False

    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        fx["ledger"],
        fx["estimator"],
        fx["config"],
        shelf_powers_w=(1.2,),
        aba_return_check=True,
        require_initial_settlement=True,
        shelf_dwell_s=12.0,
        max_shelf_s=120.0,
        slope_limit_k_per_min=0.08,
        settlement_witness=fx["witness"],
        planner_config=fx["planner_cfg"],
        applied_powers=fx["applied_powers"],
        branch_powers=fx["branch_powers"],
        lifecycle_events=fx["lifecycle_events"],
    )
    ctrl = res["terminal_stationary_controls"]
    assert res["initial_settlement_certified"] is True
    assert ctrl["control_heating_allowed"] is True
    assert ctrl["control_heating_blocked_reason"] is None
    assert len(ctrl["shelves"]) == 3
    assert any(p > 0.0 for p in proxy.advance_powers)


def test_serialization_replay_and_legacy_trace_compatibility_for_actuator_status() -> None:
    """`serialize_plant_state`, `_coerce_plant_state_for_replay`, `_deserialize_plant_state`,
    and `verify_closed_loop_decisions_by_replay` remain fully compatible."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(t_init_k=80.0, dt_control_s=0.2, max_horizon_s=40.0)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)

    ser_track = serialize_plant_state(st)
    assert ser_track["actuator_mode"] == "TRACK"
    assert ser_track["tripped"] is False
    assert _coerce_plant_state_for_replay(ser_track) == st
    assert _deserialize_plant_state(ser_track) == st

    # Legacy serialized state dict without actuator_mode/tripped fails closed to ("UNKNOWN", None)
    legacy_dict = {k: v for k, v in ser_track.items() if k not in ("actuator_mode", "tripped")}
    st_legacy_eval = _coerce_plant_state_for_replay(legacy_dict)
    st_legacy_rep = _deserialize_plant_state(legacy_dict)
    assert st_legacy_eval.actuator_mode == "UNKNOWN"
    assert st_legacy_eval.tripped is None
    assert st_legacy_rep.actuator_mode == "UNKNOWN"
    assert st_legacy_rep.tripped is None

    # TRIP round-trip
    st_trip = plant.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRIP")
    ser_trip = serialize_plant_state(st_trip)
    assert ser_trip["actuator_mode"] == "TRIP"
    assert ser_trip["tripped"] is True
    assert _coerce_plant_state_for_replay(ser_trip) == st_trip
    assert _deserialize_plant_state(ser_trip) == st_trip

    # Live Oed2Planner closed-loop decision replay passes with 0 mismatches
    plant2 = CoupledCryoPlant()
    st2 = plant2.reset(sc, cfg)
    ledger2 = ObservationLedger()
    planner2 = Oed2Planner(clock_fn=lambda: 0.0)
    planner2.reset(cfg)
    trace: list[dict[str, Any]] = []
    decision_records: list[dict[str, Any]] = []
    for tick_idx in range(45):
        raw_evs = plant2.observe()
        new_evs = ledger2.ingest(raw_evs, st2.now_s)
        act = planner2.step(st2, new_evs, ledger2)
        trace.append(
            {
                "tick_index": tick_idx,
                "state": serialize_plant_state(st2),
                "raw_events": [serialize_input_event(ev) for ev in raw_evs],
                "action": serialize_control_action(act),
            }
        )
        decision_records.append(dict(planner2.last_decision_record or {}))
        st2 = plant2.advance(act.power_w, dt_s=cfg.dt_control_s, actuator_mode=act.actuator_mode)

    rep = verify_closed_loop_decisions_by_replay(
        trace=trace,
        controller_factory=lambda _cfg: Oed2Planner(clock_fn=lambda: 0.0),
        config=cfg,
        decision_records=decision_records,
    )
    assert rep["passed"] is True
    assert rep["mismatches"] == []


def test_split_brain_post_state_nan_clock_aborts_immediately_on_same_tick() -> None:
    """If `plant.state()` reports non-finite `now_s` while `advance()` returns finite `now_s`,
    the shelf loop aborts immediately on that tick with zero further heating commands."""

    class _PostStateNanProxy:
        def __init__(self, inner: CoupledCryoPlant) -> None:
            self.p = inner
            self.advance_powers: list[float] = []

        def state(self) -> PlantState:
            st = self.p.state()
            if len(self.advance_powers) >= 3:
                return replace(st, now_s=float("nan"))
            return st

        def advance(self, power_w: float, **kwargs: Any) -> PlantState:
            self.advance_powers.append(float(power_w))
            return self.p.advance(power_w, **kwargs)

        def observe(self) -> list[Any]:
            return self.p.observe()

    cfg, raw, ledger, est = _make_cold_ready_plant()
    proxy = _PostStateNanProxy(raw)
    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(1.5, 2.0),
        aba_return_check=False,
        require_initial_settlement=False,
        shelf_dwell_s=5.0,
        max_shelf_s=10.0,
    )
    ctrl = res["terminal_stationary_controls"]
    assert ctrl["control_heating_allowed"] is False
    assert ctrl["control_heating_blocked_reason"] == "live_plant_actuator_status_unknown_during_shelves"
    assert len(proxy.advance_powers) == 3
    assert len(ctrl["shelves"]) == 1
    assert ctrl["shelves"][0]["settled"] is False
    assert ctrl["shelves"][0]["verdict"] == "unresolved"


def test_str_subclass_spoofing_track_fails_closed_in_validator_and_coercion() -> None:
    """A malicious `str` subclass overriding `__eq__`/`__ne__` must fail closed everywhere."""

    class _EvilStr(str):
        def __eq__(self, other: object) -> bool:
            if other == "TRACK":
                return True
            if other == "TRIP":
                return False
            return str.__eq__(self, other)

        def __ne__(self, other: object) -> bool:
            return not self.__eq__(other)

        def __hash__(self) -> int:
            return hash("TRACK")

    evil_mode = _EvilStr("TRIP")
    assert _coerce_plant_actuator_status(evil_mode, False) == ("UNKNOWN", False)

    cfg, raw, ledger, est = _make_cold_ready_plant()
    evil_state = replace(raw.state(), actuator_mode=evil_mode, tripped=False)  # type: ignore[arg-type]
    assert _validate_live_actuator_state_for_control(evil_state) == (
        False,
        "live_plant_actuator_status_unknown",
    )

    bad_serialized = serialize_plant_state(raw.state())
    bad_serialized["actuator_mode"] = evil_mode
    assert _coerce_plant_state_for_replay(bad_serialized).actuator_mode == "UNKNOWN"
    assert _deserialize_plant_state(bad_serialized).actuator_mode == "UNKNOWN"

    proxy = _CustomPWrapper(
        raw,
        state_override=lambda st: replace(st, actuator_mode=evil_mode, tripped=False),
    )
    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(1.5,),
        aba_return_check=False,
        require_initial_settlement=False,
        shelf_dwell_s=5.0,
        max_shelf_s=10.0,
    )
    ctrl = res["terminal_stationary_controls"]
    assert ctrl["control_heating_allowed"] is False
    assert ctrl["control_heating_blocked_reason"] == "live_plant_actuator_status_unknown_at_control_entry"
    assert len(proxy.advance_powers) == 0
