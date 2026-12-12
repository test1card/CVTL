"""Independent regression suite for Consultation #9 & #10 A-B-A return, settlement binding & frozen joint covariance.

Covers:
1. All 4 `aba74.py` counterexamples (cold-start T1 drift, +150 mK shift, zero post-T2 samples,
   and stale mid-dwell post-T2 halt) + default `require_initial_settlement=True` Bonney guard.
2. Producer-generated matched-environment A-B-A controls (genuine `_TerminalZeroLoadSettleFSM`
   settlement from `t=0`, passing `validate_settlement_witness`, `run_terminal_stationary_shelves_post_freeze`,
   and `evaluate_belief_against_truth`; positive equivalence, negative +150 mK shift with neutral
   attribution, and missing T1 / T_screen during `0_post`).
3. All 5 `check_settle84.py` witness corruptions + 3 zero-load tail mismatches verified across
   BOTH `run_terminal_stationary_shelves_post_freeze` and `evaluate_belief_against_truth` with
   identical rejection reasons.
4. Independent `continuous_six_phase` A/B branch completeness & `Oed2Planner` thermal `TRIP`
   immediate-termination + `StepCertificate` / `check_terminal_release` regressions.
5. Frozen joint spline + background + Watt-gain covariance & signed radiation regressions
   (rank-one `(Q2 + c, B0 + c)` gauge invariance off-knot, non-local off-grid cubic spline SD,
   `frozen_cov=None`, missing `T_screen`, non-clamped signed radiation, and bit-for-bit
   `frozen_descent` immutability).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed.benchmark import _TerminalZeroLoadSettleFSM
from formal.adaptive_oed.certify_trace import (
    build_step_certificate,
    check_step_certificate,
    check_terminal_release,
)
from formal.adaptive_oed.contracts import (
    BeliefSnapshot,
    BenchmarkScenario,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
    StoppingDecision,
)
from formal.adaptive_oed.evaluator import (
    _execute_closed_loop_core,
    _interp_frozen_q2_and_sd,
    _predict_frozen_contrast_and_sd,
    _predict_frozen_net_cooling_and_sd,
    _signed_three_zone_rad_drive,
    evaluate_belief_against_truth,
    run_terminal_stationary_shelves_post_freeze,
    validate_settlement_witness,
)
from formal.adaptive_oed.inference import (
    IDX_B0,
    N_ASSEMBLY_PARAMS,
    SequentialBayesianEstimator,
)
from formal.adaptive_oed.physics import DEFAULT_T_GRID_K, SIGMA_SB
from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios


class _AbaPlantProxy:
    """Deterministic wrapper around `CoupledCryoPlant` for A-B-A & telemetry fault injection."""

    def __init__(
        self,
        plant: CoupledCryoPlant,
        *,
        shift_post_t2_k: float = 0.0,
        post_t2_gap_after_s: float | None = None,
        match_env_t1_k: float | None = None,
        match_env_t_screen_k: float | None = None,
        drop_post_channels: tuple[str, ...] = (),
        drop_all_channels: tuple[str, ...] = (),
    ) -> None:
        self._plant = plant
        self._shift_post_t2_k = float(shift_post_t2_k)
        self._post_t2_gap_after_s = post_t2_gap_after_s
        self._match_env_t1_k = match_env_t1_k
        self._match_env_t_screen_k = match_env_t_screen_k
        self._drop_post_channels = frozenset(drop_post_channels)
        self._drop_all_channels = frozenset(drop_all_channels)
        self._heated = False
        self._post_start_s: float | None = None
        self.last_post_t2_sample_s: float | None = None

    def state(self) -> PlantState:
        return self._plant.state()

    def advance(self, power_w: float, **kwargs: Any) -> PlantState:
        if float(power_w) > 0.0:
            self._heated = True
        if self._heated and float(power_w) == 0.0 and self._post_start_s is None:
            self._post_start_s = float(self._plant.state().now_s)
        return self._plant.advance(power_w, **kwargs)

    def observe(self) -> list[InputEvent]:
        events = list(self._plant.observe())
        now_s = float(self._plant.state().now_s)
        in_post = self._post_start_s is not None

        out: list[InputEvent] = []
        for ev in events:
            if ev.channel in self._drop_all_channels:
                continue
            if in_post and ev.channel in self._drop_post_channels:
                continue
            if (
                in_post
                and ev.channel == "T2"
                and self._post_t2_gap_after_s is not None
                and now_s >= float(self._post_start_s) + float(self._post_t2_gap_after_s)
            ):
                continue

            val = float(ev.value)
            if ev.channel == "T1" and self._match_env_t1_k is not None:
                val = float(self._match_env_t1_k)
            elif ev.channel == "T_screen" and self._match_env_t_screen_k is not None:
                val = float(self._match_env_t_screen_k)
            elif in_post and ev.channel == "T2" and ev.sample_time_s >= float(self._post_start_s):
                self.last_post_t2_sample_s = float(ev.sample_time_s)
                val = val + self._shift_post_t2_k

            out.append(replace(ev, value=val) if val != ev.value else ev)
        return out


@dataclass(frozen=True)
class _ProducerSettledBundle:
    """Immutable template of a genuine producer-settled matched-environment run."""

    scenario: BenchmarkScenario
    config: PlantConfig
    planner_config: PlannerConfig
    plant: CoupledCryoPlant
    ledger: ObservationLedger
    estimator: SequentialBayesianEstimator
    witness: SettlementWitness
    settlement_belief: BeliefSnapshot
    applied_powers: tuple[tuple[float, float], ...]
    branch_powers: tuple[tuple[float, float, float], ...]
    lifecycle_events: dict[str, Any]
    total_time_s: float


def _build_producer_settled_matched_env_bundle() -> _ProducerSettledBundle:
    """Run `_TerminalZeroLoadSettleFSM` from `t=0` on matched T1/T_screen until genuinely settled."""
    cfg = PlantConfig(t_init_k=3.2, dt_control_s=0.2, max_horizon_s=2000.0)
    scenario = make_benchmark_scenarios()[0]
    raw_plant = CoupledCryoPlant()
    st = raw_plant.reset(scenario, cfg)
    env_proxy = _AbaPlantProxy(raw_plant, match_env_t1_k=40.0, match_env_t_screen_k=45.0)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    planner_cfg = PlannerConfig()
    fsm = _TerminalZeroLoadSettleFSM(planner_config=planner_cfg)
    fsm.start_terminal_ramp(
        state=st,
        stopping_decision=StoppingDecision(
            status="target_reached",
            reason="producer_settled_matched_env_fixture",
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
    settlement_belief: BeliefSnapshot | None = None
    lifecycle_events: dict[str, Any] | None = None

    for _ in range(5000):
        raw_ev = env_proxy.observe()
        new_ev = ledger.ingest(raw_ev, st.now_s)
        fsm.observe_events(new_ev)
        live_belief = est.update(st, new_ev, ledger, target_window_s=30.0)
        applied_powers.append((float(st.now_s), float(st.last_applied_power_w)))
        branch_powers.append((float(st.now_s), float(st.power_a_w), float(st.power_b_w)))
        action = fsm.step_terminal(
            state=st,
            new_events=new_ev,
            ledger=ledger,
            config=cfg,
            live_belief=live_belief,
            estimator=est,
            planner_cfg=planner_cfg,
            prefix="fixture",
        )
        if (
            action.lifecycle_phase == "BASE_SETTLED"
            and action.settlement_witness is not None
            and action.settlement_witness.settled is True
        ):
            witness = action.settlement_witness
            settlement_belief = est.snapshot()
            lifecycle_events = {
                "phases_seen": ["PRE_ENGAGE", "ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED"],
                "zero_confirmed_s": float(fsm.zero_confirmed_at_s or 0.0),
                "base_settled_s": float(st.now_s),
                "trip_count": 0,
                "trip_time_s": None,
                "uses_6phase_lifecycle": True,
            }
            break
        st = env_proxy.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")

    assert witness is not None, "Producer matched-env fixture failed to settle within 1000 s"
    assert settlement_belief is not None
    assert lifecycle_events is not None
    assert witness.zero_load_duration_s >= 120.0
    assert witness.t1_at_settle_k is not None
    assert witness.t_screen_at_settle_k is not None
    assert witness.block_drift_upper_95_k is not None and witness.block_drift_upper_95_k <= 0.005
    assert witness.env_displacement_upper_k is not None and witness.env_displacement_upper_k <= 0.005

    return _ProducerSettledBundle(
        scenario=scenario,
        config=cfg,
        planner_config=planner_cfg,
        plant=raw_plant,
        ledger=ledger,
        estimator=est,
        witness=witness,
        settlement_belief=settlement_belief,
        applied_powers=tuple(applied_powers),
        branch_powers=tuple(branch_powers),
        lifecycle_events=lifecycle_events,
        total_time_s=float(st.now_s),
    )


@pytest.fixture(scope="module")
def producer_settled_template() -> _ProducerSettledBundle:
    """Module-scoped producer-settled template (cloned cleanly per test via deepcopy)."""
    return _build_producer_settled_matched_env_bundle()


def _clone_bundle(
    template: _ProducerSettledBundle,
    *,
    mark_all_visited: bool = True,
) -> tuple[
    PlantConfig,
    PlannerConfig,
    CoupledCryoPlant,
    ObservationLedger,
    SequentialBayesianEstimator,
    SettlementWitness,
    BeliefSnapshot,
    list[tuple[float, float]],
    list[tuple[float, float, float]],
    dict[str, Any],
    float,
]:
    """Return an isolated deep copy of the producer-settled matched-env fixture."""
    plant = copy.deepcopy(template.plant)
    ledger = copy.deepcopy(template.ledger)
    est = copy.deepcopy(template.estimator)
    if mark_all_visited:
        est._cached_snapshot = replace(
            est.snapshot(),
            visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        )
    return (
        template.config,
        template.planner_config,
        plant,
        ledger,
        est,
        replace(template.witness),
        template.settlement_belief,
        list(template.applied_powers),
        list(template.branch_powers),
        copy.deepcopy(template.lifecycle_events),
        template.total_time_s,
    )


def _prepare_aba74_cold_fixture(
    *,
    warmup_ticks: int = 300,
    mark_all_visited: bool = True,
) -> tuple[PlantConfig, CoupledCryoPlant, ObservationLedger, SequentialBayesianEstimator]:
    """Build the exact cold-start (`t_init_k=3.2 K`) fixture used by `aba74.py`."""
    cfg = PlantConfig(t_init_k=3.2, dt_control_s=0.2, max_horizon_s=2000.0)
    plant = CoupledCryoPlant()
    st = plant.reset(make_benchmark_scenarios()[0], cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    for _ in range(warmup_ticks):
        new_ev = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, new_ev, ledger)
        st = plant.advance(0.0, dt_s=cfg.dt_control_s)
    if mark_all_visited:
        est._cached_snapshot = replace(
            est.snapshot(),
            visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        )
    return cfg, plant, ledger, est


def _snapshot_canonical_digest(snap: BeliefSnapshot) -> str:
    """Compute canonical SHA-256 digest of a `BeliefSnapshot`'s full numerical payload."""
    raw = json.dumps(asdict(snap), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ===========================================================================
# 1. All 4 `aba74.py` counterexamples + default Bonney guard
# ===========================================================================


def test_aba74_case1_unshifted_cold_start_unresolved_by_t1_drift() -> None:
    """aba74 (shift=0.0, gap=None): +4.88 K T1 drift forces `unresolved`, no initial witness -> None."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.0, post_t2_gap_after_s=None)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]
    temp = ctrl["temp_return_check"]

    assert aba["status"] == "unresolved"
    assert aba["env_comparable"] is False
    assert temp["env_comparable"] is False
    assert temp["delta_t1_k"] is not None and temp["delta_t1_k"] > 4.0
    assert temp["raw_shift_detected"] is False
    assert result["t_min_initial_k"] is None
    assert result["delta_t_min_hysteresis_k"] is None
    assert isinstance(result["t_min_post_heat_k"], float)
    assert 2.75 <= result["t_min_post_heat_k"] <= 2.95


def test_aba74_case2_shifted_150mk_never_consistent_and_raw_shift_detected() -> None:
    """aba74 (shift=+0.15, gap=None): MUST NOT claim consistent/equivalent; flags raw shift > 0.14 K."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.15, post_t2_gap_after_s=None)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]
    temp = ctrl["temp_return_check"]

    assert aba["return_consistent"] is not True
    assert aba["status"] not in ("consistent", "equivalent")
    assert temp["raw_shift_detected"] is True
    assert temp["delta_t2_k"] is not None and temp["delta_t2_k"] > 0.14


def test_aba74_case3_zero_post_t2_samples_prevents_pre_leakage() -> None:
    """aba74 (shift=+0.15, gap=0.0): zero T2 in `0_post` -> unsettled, None minima, zero `0_pre` leak."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.15, post_t2_gap_after_s=0.0)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]

    assert aba["post_settled"] is False
    assert aba["status"] == "unresolved"
    assert result["t_min_post_heat_k"] is None
    assert result["t_min_post_heat_observed_k"] is None
    assert result["delta_t_min_hysteresis_k"] is None


def test_aba74_case4_stale_post_t2_mid_dwell_never_advances_settlement() -> None:
    """aba74 (shift=+0.15, gap=40.0): stale T2 halt mid-dwell -> `post_settled=False`, `t_min_post_heat_k=None`."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(raw_plant, shift_post_t2_k=0.15, post_t2_gap_after_s=40.0)

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]

    assert aba["post_settled"] is False
    assert aba["status"] == "unresolved"
    assert result["t_min_post_heat_k"] is None


def test_default_require_initial_settlement_blocks_positive_power_shelves() -> None:
    """Default `require_initial_settlement=True` blocks heating when `settlement_witness` is None."""
    cfg, raw_plant, ledger, est = _prepare_aba74_cold_fixture()
    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
    )
    ctrl = result["terminal_stationary_controls"]
    aba = ctrl["aba_return_check"]

    assert ctrl["control_heating_allowed"] is False
    assert ctrl["shelves"] == []
    assert proxy._heated is False
    assert aba["status"] == "unresolved"
    assert aba["return_consistent"] is None
    assert result["t_min_initial_k"] is None
    assert result["t_min_post_heat_k"] is None
    assert result["delta_t_min_hysteresis_k"] is None


# ===========================================================================
# 2. Producer-generated matched-environment A-B-A controls (Astra #10 §4)
# ===========================================================================


def test_producer_settled_positive_control_passes_validator_shelves_and_evaluator(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """Producer-settled matched-env fixture (`shift=0.0`) passes validator, shelves (`equivalent`), and evaluator."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        total_time_s,
    ) = _clone_bundle(producer_settled_template)

    # 1) Strict fail-closed validator with full tail binding
    valid, reason, validated_w = validate_settlement_witness(
        witness,
        config=cfg,
        planner_config=pcfg,
        noise_config=est.noise,
        ledger=ledger,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        belief=settle_belief,
        total_time_s=total_time_s,
        require_tail_binding=True,
    )
    assert valid is True
    assert reason is None
    assert validated_w is not None

    # 2) External evaluator settlement verification on frozen pre-shelf prefix
    truth = raw_plant.truth_for_evaluator()
    outcome = evaluate_belief_against_truth(
        scenario=producer_settled_template.scenario,
        config=cfg,
        method="B2_preopt",
        stopping_status="target_reached",
        stopping_reason="producer_settled_positive_control",
        total_time_s=total_time_s,
        belief=settle_belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        settlement_witness=witness,
        required_protocol_profile="comparator_with_terminal_settle",
        planner_config=pcfg,
        noise_config=est.noise,
        settlement_belief=settle_belief,
    )
    pa = outcome.extra["protocol_adherence"]
    assert pa["settlement_verified"] is True
    assert pa["settlement_failure_reason"] is None
    assert pa["passed"] is True
    assert outcome.extra["settlement_status"] == "settled"
    assert outcome.extra["t_min_initial_k"] == pytest.approx(witness.t_min_initial_k)
    assert outcome.extra["t_raw_min_k"] == pytest.approx(witness.t_raw_min_k)
    assert outcome.extra["settlement_witness"] is not None
    assert outcome.extra["unverified_witness_diagnostic"] is None

    # 3) Post-freeze matched-env A-B-A shelves (`shift=0.0` -> `equivalent`)
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
    )
    ctrl = result["terminal_stationary_controls"]
    temp = ctrl["temp_return_check"]
    aba = ctrl["aba_return_check"]

    assert ctrl["control_heating_allowed"] is True
    assert temp["env_comparable"] is True
    assert temp["b_env_k"] is not None and temp["b_env_k"] <= 0.005
    assert temp["status"] == "equivalent"
    assert aba["status"] == "equivalent"
    assert aba["return_consistent"] is True
    assert isinstance(result["t_min_initial_k"], float)
    assert isinstance(result["t_min_post_heat_k"], float)
    assert result["delta_t_min_hysteresis_k"] is not None
    assert abs(result["delta_t_min_hysteresis_k"]) < 0.020


def test_aba_matched_env_negative_control_shift_detected_neutral_label(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """Producer-settled matched T1 & T_screen, shift=+0.15 K -> `shift_detected`, neutral label."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        _settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.15,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
    )
    ctrl = result["terminal_stationary_controls"]
    temp = ctrl["temp_return_check"]
    aba = ctrl["aba_return_check"]

    assert ctrl["control_heating_allowed"] is True
    assert temp["env_comparable"] is True
    assert temp["b_env_k"] is not None and temp["b_env_k"] <= 0.005
    assert temp["status"] == "shift_detected"
    assert aba["status"] == "shift_detected"
    assert aba["return_consistent"] is False
    # Neutral attribution: must NOT claim regenerator-only cause
    combined_labels = f"{temp['status']} {temp['reason']} {aba['status']}".lower()
    assert "regenerator" not in combined_labels


@pytest.mark.parametrize("missing_channel", ["T1", "T_screen"])
def test_aba_matched_env_missing_env_channel_during_post_unresolved(
    producer_settled_template: _ProducerSettledBundle,
    missing_channel: str,
) -> None:
    """Missing T1 or T_screen during `0_post` -> `env_comparable=False`, `unresolved`, `return_consistent=None`."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        _settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
        drop_post_channels=(missing_channel,),
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
    )
    ctrl = result["terminal_stationary_controls"]
    temp = ctrl["temp_return_check"]
    aba = ctrl["aba_return_check"]

    assert temp["env_comparable"] is False
    assert aba["env_comparable"] is False
    assert aba["status"] == "unresolved"
    assert aba["return_consistent"] is None
    assert temp["reason"] == "missing_environmental_evidence"


# ===========================================================================
# 3. All 5 `check_settle84.py` corruptions + tail mismatches (both boundaries!)
# ===========================================================================


@pytest.mark.parametrize(
    ("case_name", "witness_patch", "tail_mutation", "expected_reason"),
    [
        (
            "bad_status",
            {"status": "unresolved_settlement"},
            None,
            "witness_not_settled_or_bad_status",
        ),
        (
            "zero_load_duration_zero",
            {"zero_load_duration_s": 0.0},
            None,
            "invalid_zero_load_duration_s",
        ),
        (
            "excessive_env_displacement",
            {"env_displacement_upper_k": 0.3},
            None,
            "invalid_or_excessive_env_displacement",
        ),
        (
            "excessive_block_drift",
            {"block_drift_upper_95_k": 0.3},
            None,
            "invalid_or_excessive_block_drift",
        ),
        (
            "negative_t_min_initial",
            {"t_min_initial_k": -5.0},
            None,
            "invalid_t_min_initial_k",
        ),
        (
            "tail_reheat_applied_powers",
            {},
            "reheat_applied",
            "reheating_or_gap_in_zero_load_applied_powers",
        ),
        (
            "tail_reheat_branch_powers",
            {},
            "reheat_branch",
            "reheating_or_gap_in_zero_load_branch_powers",
        ),
        (
            "tail_duration_exceeds_recorded_tail",
            {},
            "truncate_applied_tail",
            "insufficient_zero_load_applied_power_tail",
        ),
    ],
)
def test_check_settle84_corruptions_and_tail_mismatch_fail_closed_identically(
    producer_settled_template: _ProducerSettledBundle,
    case_name: str,
    witness_patch: dict[str, Any],
    tail_mutation: str | None,
    expected_reason: str,
) -> None:
    """Every `check_settle84` corruption & tail mismatch blocks heating & fails evaluator identically."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        total_time_s,
    ) = _clone_bundle(producer_settled_template)

    mut_witness = replace(witness, **witness_patch) if witness_patch else witness
    mut_applied = list(applied_powers)
    mut_branch = list(branch_powers)
    mut_lc: dict[str, Any] | None = lifecycle_events

    if tail_mutation == "reheat_applied":
        t_last, _ = mut_applied[-5]
        mut_applied[-5] = (t_last, 0.5)
    elif tail_mutation == "reheat_branch":
        t_last, _, _ = mut_branch[-5]
        mut_branch[-5] = (t_last, 0.25, 0.25)
    elif tail_mutation == "truncate_applied_tail":
        # Keep only last 40 s of zero-load applied_powers while witness claims ~448 s
        cutoff_s = total_time_s - 40.0
        mut_applied = [(t, p) for t, p in mut_applied if t >= cutoff_s]

    # Boundary A: `run_terminal_stationary_shelves_post_freeze` must apply ZERO heating
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    shelf_res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=mut_witness,
        planner_config=pcfg,
        applied_powers=mut_applied,
        branch_powers=mut_branch,
        lifecycle_events=mut_lc,
    )
    shelf_ctrl = shelf_res["terminal_stationary_controls"]
    shelf_reason = shelf_ctrl["control_heating_blocked_reason"]

    assert proxy._heated is False, f"{case_name}: heating must be blocked!"
    assert shelf_ctrl["control_heating_allowed"] is False
    assert shelf_ctrl["shelves"] == []
    assert shelf_res["t_min_initial_k"] is None
    assert shelf_res["t_min_post_heat_k"] is None
    assert shelf_ctrl["aba_return_check"]["status"] == "unresolved"
    assert shelf_reason == expected_reason

    # Boundary B: `evaluate_belief_against_truth` must fail settlement with identical reason
    truth = raw_plant.truth_for_evaluator()
    eval_outcome = evaluate_belief_against_truth(
        scenario=producer_settled_template.scenario,
        config=cfg,
        method="B2_preopt",
        stopping_status="target_reached",
        stopping_reason=f"check_settle84_{case_name}",
        total_time_s=total_time_s,
        belief=settle_belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=mut_applied,
        branch_powers=mut_branch,
        lifecycle_events=mut_lc,
        settlement_witness=mut_witness,
        required_protocol_profile="comparator_with_terminal_settle",
        planner_config=pcfg,
        noise_config=est.noise,
        settlement_belief=settle_belief,
    )
    pa = eval_outcome.extra["protocol_adherence"]
    eval_reason = pa["settlement_failure_reason"]

    assert pa["settlement_verified"] is False
    assert eval_outcome.succeeded is False
    assert eval_outcome.extra["t_min_initial_k"] is None
    assert eval_reason == expected_reason
    assert eval_reason == shelf_reason


# ===========================================================================
# 4. A/B branch completeness & `Oed2Planner` thermal `TRIP` regressions
# ===========================================================================


def _build_smooth_six_phase_power_traces() -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float, float]],
    dict[str, Any],
]:
    """Build a valid smooth 6-phase `(applied_powers, branch_powers, lifecycle_events)` trace."""
    dt = 0.2
    applied: list[tuple[float, float]] = []
    branches: list[tuple[float, float, float]] = []
    # Pre-engage (0..1 s), smooth ramp-up (1..4 s), active positive hold (4..14 s),
    # smooth terminal ramp-down (14..17 s), zero-load settle (17..25 s)
    n_ticks = round(25.0 / dt) + 1
    for i in range(n_ticks):
        t = round(i * dt, 6)
        if t < 1.0:
            p = 0.0
        elif t < 4.0:
            p = 0.06 + 0.54 * ((t - 1.0) / 3.0)
        elif t < 14.0:
            p = 0.60
        elif t < 17.0:
            p = max(0.0, 0.60 * (1.0 - (t - 14.0) / 3.0))
        else:
            p = 0.0
        applied.append((t, p))
        branches.append((t, (2.0 / 3.0) * p, (1.0 / 3.0) * p))

    lc = {
        "phases_seen": [
            "PRE_ENGAGE",
            "ACTIVE_CONTINUOUS_HEATING",
            "TERMINAL_RAMP_DOWN",
            "ZERO_LOAD_COOLDOWN_SETTLE",
        ],
        "engage_time_s": 1.0,
        "ramp_begin_s": 14.0,
        "zero_confirmed_s": 17.0,
        "trip_count": 0,
        "trip_time_s": None,
        "uses_6phase_lifecycle": True,
    }
    return applied, branches, lc


def test_continuous_six_phase_branch_powers_completeness_gate(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """`continuous_six_phase` rejects `None`, `[]`, and single-sample `branch_powers`; accepts complete A/B."""
    cfg, pcfg, raw_plant, ledger, est, _w, settle_belief, _, _, _, _ = _clone_bundle(
        producer_settled_template
    )
    truth = raw_plant.truth_for_evaluator()
    applied, complete_branches, lc = _build_smooth_six_phase_power_traces()

    def _eval_with_branches(bp: list[tuple[float, float, float]] | None) -> dict[str, Any]:
        out = evaluate_belief_against_truth(
            scenario=producer_settled_template.scenario,
            config=cfg,
            method="B3_oed2",
            stopping_status="target_reached",
            stopping_reason="branch_completeness_check",
            total_time_s=applied[-1][0],
            belief=settle_belief,
            truth=truth,
            ledger=ledger,
            latencies_ms=[0.5],
            deadline_miss_count=0,
            fallback_count=0,
            wall_time_s=0.1,
            applied_powers=applied,
            branch_powers=bp,
            lifecycle_events=lc,
            required_protocol_profile="continuous_six_phase",
            planner_config=pcfg,
            noise_config=est.noise,
        )
        return out.extra

    for bad_bp in (None, [], [complete_branches[5]]):
        extra = _eval_with_branches(bad_bp)
        pa = extra["protocol_adherence"]
        assert pa["continuity_passed"] is False
        assert "missing_branch_powers_evidence" in pa["violations"]
        assert pa["passed"] is False

    extra_ok = _eval_with_branches(complete_branches)
    pa_ok = extra_ok["protocol_adherence"]
    ca_ok = extra_ok["continuity_audit"]
    assert pa_ok["continuity_passed"] is True
    assert ca_ok["branch_evidence_complete"] is True
    assert "missing_branch_powers_evidence" not in pa_ok["violations"]


def test_oed2_planner_thermal_trip_terminates_immediately_and_certifies_step_not_release() -> None:
    """Thermal `TRIP` exits `_execute_closed_loop_core` immediately and passes step cert but fails release."""
    scenario = make_benchmark_scenarios()[0]
    cfg_trip = PlantConfig(
        t_init_k=315.0,
        t_heater_max_safe_k=315.0,
        max_horizon_s=2000.0,
        dt_control_s=0.2,
    )
    planner = Oed2Planner(clock_fn=lambda: 0.0)

    outcome, trace, _ledger, _truth, _lat, _wall = _execute_closed_loop_core(
        scenario,
        cfg_trip,
        planner,
        record_trace=True,
    )
    assert outcome.total_time_s < 50.0
    assert outcome.stopping_status == "incomplete"
    assert outcome.succeeded is False
    assert len(trace) >= 1
    assert trace[-1]["action"]["actuator_mode"] == "TRIP"

    # Independent single-tick StepCertificate check (`horizon_exhausted=False`, `applied_state=None`)
    plant = CoupledCryoPlant()
    st = plant.reset(scenario, cfg_trip)
    ledger = ObservationLedger()
    p2 = Oed2Planner(clock_fn=lambda: 0.0)
    p2.reset(cfg_trip)
    raw_ev = plant.observe()
    accepted = ledger.ingest(raw_ev, st.now_s)
    action = p2.step(st, accepted, ledger)
    assert action.actuator_mode == "TRIP"
    assert action.power_w == 0.0
    assert action.stopping_decision is not None
    assert action.stopping_decision.status == "incomplete"

    cert = build_step_certificate(
        state=st,
        config=cfg_trip,
        action=action,
        belief=p2.belief(),
        events=accepted,
        decision_record=p2.last_decision_record,
        applied_state=None,
        horizon_exhausted=False,
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        nonthermal_audit=True,
    )
    assert check_step_certificate(cert).passed is False
    step_res = check_step_certificate(cert, allow_nonthermal_audit=True)
    assert step_res.passed is True, f"Expected valid structural TRIP step cert, got {step_res.failures}"
    assert step_res.thermal_certified is False

    release_ok, release_failures = check_terminal_release([cert])
    assert release_ok is False
    assert any("trip" in f.lower() or "target_reached" in f.lower() for f in release_failures)


# ===========================================================================
# 5. Frozen joint spline + background + Watt-gain covariance & signed radiation
# ===========================================================================


def test_frozen_joint_cov_rank_one_gauge_invariance_off_knot() -> None:
    """Adding `lam * v v^T` with `v_Q2=1, v_B0=1, lam=100` leaves `N` & contrast SD invariant to < 1e-6 W."""
    cfg = PlantConfig(t_init_k=30.0, dt_control_s=0.2, max_horizon_s=2000.0)
    plant = CoupledCryoPlant()
    st = plant.reset(make_benchmark_scenarios()[0], cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    for _ in range(150):
        new_ev = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, new_ev, ledger)
        st = plant.advance(1.0, dt_s=cfg.dt_control_s)

    frozen = est.snapshot()
    cov_base = est.posterior_cov.copy()
    n = len(frozen.t_grid_k)
    assert cov_base.shape == (n + N_ASSEMBLY_PARAMS, n + N_ASSEMBLY_PARAMS)

    # Off-knot temperature strictly between 10.0 K and 14.0 K
    t_off_knot = 12.0
    assert t_off_knot not in frozen.t_grid_k

    v = np.zeros(cov_base.shape[0], dtype=np.float64)
    v[:n] = 1.0
    v[n + IDX_B0] = 1.0
    lam = 100.0
    cov_gauge = cov_base + lam * np.outer(v, v)

    # Sanity: marginal Q2(12 K) SD genuinely inflates by ~sqrt(100) = 10 W
    _, q2_sd_base = _interp_frozen_q2_and_sd(frozen, t_off_knot, frozen_cov=cov_base)
    _, q2_sd_gauge = _interp_frozen_q2_and_sd(frozen, t_off_knot, frozen_cov=cov_gauge)
    assert q2_sd_gauge - q2_sd_base > 8.0

    # Joint net cooling prediction N = Q2(12 K) - B0 - Q_rad is exact gauge-invariant
    n_base, n_sd_base, _ = _predict_frozen_net_cooling_and_sd(
        frozen, t_off_knot, 45.0, cfg, frozen_cov=cov_base
    )
    n_gauge, n_sd_gauge, _ = _predict_frozen_net_cooling_and_sd(
        frozen, t_off_knot, 45.0, cfg, frozen_cov=cov_gauge
    )
    assert abs(n_gauge - n_base) < 1e-12
    assert abs(n_sd_gauge - n_sd_base) < 1e-6

    # Joint contrast D = N_pred - g_P * P_bar + dH/dt is equally exact gauge-invariant
    _, cn_sd_base, _, d_base, d_sd_base = _predict_frozen_contrast_and_sd(
        frozen, t_off_knot, 45.0, 2.0, -0.01, cfg, frozen_cov=cov_base
    )
    _, cn_sd_gauge, _, d_gauge, d_sd_gauge = _predict_frozen_contrast_and_sd(
        frozen, t_off_knot, 45.0, 2.0, -0.01, cfg, frozen_cov=cov_gauge
    )
    assert abs(d_gauge - d_base) < 1e-12
    assert abs(cn_sd_gauge - cn_sd_base) < 1e-6
    assert abs(d_sd_gauge - d_sd_base) < 1e-6


def test_frozen_off_grid_spline_covariance_nonlocal_knot_influence() -> None:
    """Diagonal `(4.5, 9.0, 18.0) K` with SDs `(0.01, 0.01, 1.0) W` at `sqrt(4.5*9.0) K` gives SD >= 0.09 W."""
    grid = (4.5, 9.0, 18.0)
    sds = (0.01, 0.01, 1.0)
    n = len(grid)
    dim = n + N_ASSEMBLY_PARAMS
    cov = np.zeros((dim, dim), dtype=np.float64)
    for idx, sd in enumerate(sds):
        cov[idx, idx] = sd**2

    base_snap = SequentialBayesianEstimator(PlantConfig()).snapshot()
    snap = replace(
        base_snap,
        now_s=100.0,
        t_grid_k=grid,
        q2_mean_w=(1.5, 6.0, 18.0),
        q2_sd_w=sds,
        visited_mask=(True, True, True),
        background_mean_w=0.05,
        background_sd_w=0.0,
        param_post_mean=tuple(0.0 for _ in range(N_ASSEMBLY_PARAMS)),
        param_post_sd=tuple(0.0 for _ in range(N_ASSEMBLY_PARAMS)),
    )
    t_mid = math.sqrt(4.5 * 9.0)
    _, q2_sd = _interp_frozen_q2_and_sd(snap, t_mid, frozen_cov=cov)
    _, n_sd, _ = _predict_frozen_net_cooling_and_sd(
        snap, t_mid, 50.0, PlantConfig(), frozen_cov=cov
    )

    assert q2_sd >= 0.09
    assert n_sd >= 0.09


def test_missing_frozen_cov_forces_unresolved_missing_joint_covariance(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """`frozen_cov=None` on an in-support shelf forces `verdict='unresolved'` + `missing_joint_covariance`."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        _settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)
    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=False,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        frozen_cov=None,
    )
    shelves = result["terminal_stationary_controls"]["shelves"]
    assert len(shelves) == 1
    shelf = shelves[0]
    assert shelf["in_descent_support"] is True
    assert shelf["verdict"] == "unresolved"
    assert shelf["unresolved_reason"] == "missing_joint_covariance"
    assert shelf["n_descent_frozen_sd_w"] is None
    assert shelf["contrast_sd_w"] is None


def test_missing_screen_temperature_forces_unresolved(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """Missing `T_screen` on an in-support shelf forces `verdict='unresolved'` + `missing_screen_temperature`."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        _settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)
    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        drop_all_channels=("T_screen",),
    )

    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=False,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
    )
    shelves = result["terminal_stationary_controls"]["shelves"]
    assert len(shelves) == 1
    shelf = shelves[0]
    assert shelf["in_descent_support"] is True
    assert shelf["t_screen_settled_k"] is None
    assert shelf["verdict"] == "unresolved"
    assert shelf["unresolved_reason"] == "missing_screen_temperature"


def test_signed_radiation_not_clamped_when_screen_colder_than_fixture() -> None:
    """`T_screen < T_fix` yields negative radiative drive (NO positive clamp) in both 1-zone & 3-zone."""
    t_scr = 40.0
    t2 = 80.0
    expected_1z = SIGMA_SB * (t_scr**4 - t2**4)
    drive_1z = _signed_three_zone_rad_drive(t_scr, t2)
    assert drive_1z < 0.0
    assert math.isclose(drive_1z, expected_1z, rel_tol=1e-12, abs_tol=0.0)

    tf_top, tf_mid, tf_bot = 85.0, 80.0, 75.0
    expected_3z = SIGMA_SB * (
        0.25 * (t_scr**4 - tf_top**4)
        + 0.50 * (t_scr**4 - tf_mid**4)
        + 0.25 * (t_scr**4 - tf_bot**4)
    )
    drive_3z = _signed_three_zone_rad_drive(
        t_scr, t2, tf_top_k=tf_top, tf_mid_k=tf_mid, tf_bot_k=tf_bot
    )
    assert drive_3z < 0.0
    assert math.isclose(drive_3z, expected_3z, rel_tol=1e-12, abs_tol=0.0)

    # Full prediction helper also preserves negative Q_rad (increases net cooling N = Q2 - B0 - Q_rad)
    cfg = PlantConfig()
    est = SequentialBayesianEstimator(cfg)
    snap = est.snapshot()
    cov = est.posterior_cov.copy()
    n_cold_scr, _, q_rad_cold = _predict_frozen_net_cooling_and_sd(
        snap,
        t2,
        t_scr,
        cfg,
        frozen_cov=cov,
        tf_top_k=tf_top,
        tf_mid_k=tf_mid,
        tf_bot_k=tf_bot,
    )
    n_eq_scr, _, q_rad_eq = _predict_frozen_net_cooling_and_sd(
        snap,
        t2,
        t2,
        cfg,
        frozen_cov=cov,
        tf_top_k=t2,
        tf_mid_k=t2,
        tf_bot_k=t2,
    )
    assert q_rad_cold < 0.0
    assert math.isclose(q_rad_eq, 0.0, abs_tol=1e-15)
    assert n_cold_scr > n_eq_scr


def test_frozen_descent_curve_bit_for_bit_immutable_after_shelves(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """`frozen_descent` mean, SD, and SHA-256 digest before vs after shelves are bit-for-bit identical."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        _settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)
    snap_before = est.snapshot()
    q2_mean_before = tuple(snap_before.q2_mean_w)
    q2_sd_before = tuple(snap_before.q2_sd_w)
    digest_before = _snapshot_canonical_digest(snap_before)

    proxy = _AbaPlantProxy(
        raw_plant,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    result = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
    )

    frozen_after = result["frozen_descent"]
    refined_after = result["post_shelf_refined_posterior"]

    assert tuple(frozen_after.q2_mean_w) == q2_mean_before
    assert tuple(frozen_after.q2_sd_w) == q2_sd_before
    assert _snapshot_canonical_digest(frozen_after) == digest_before
    # Confirm shelves actually refined the separate post-shelf posterior (non-vacuous check)
    assert _snapshot_canonical_digest(refined_after) != digest_before


def test_validate_settlement_witness_rejects_shifted_zero_power_tails(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """Shifting zero-power applied/branch tails by +10,000 s (or -10,000 s) fails closed everywhere."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        total_time_s,
    ) = _clone_bundle(producer_settled_template)

    # Positive control passes with aligned clocks
    ok, reason, validated = validate_settlement_witness(
        witness,
        config=cfg,
        planner_config=pcfg,
        noise_config=est.noise,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        ledger=ledger,
        belief=settle_belief,
        total_time_s=total_time_s,
        require_tail_binding=True,
    )
    assert ok is True, f"Positive control unexpectedly failed: {reason}"
    assert validated is not None

    # Attack: shift both zero-power tails forward by +10,000 s (no OFF evidence during settlement clock)
    shifted_fwd_applied = [(t + 10000.0, p) for t, p in applied_powers]
    shifted_fwd_branch = [(t + 10000.0, pa, pb) for t, pa, pb in branch_powers]
    ok_fwd, reason_fwd, val_fwd = validate_settlement_witness(
        witness,
        config=cfg,
        planner_config=pcfg,
        noise_config=est.noise,
        applied_powers=shifted_fwd_applied,
        branch_powers=shifted_fwd_branch,
        lifecycle_events=lifecycle_events,
        ledger=ledger,
        belief=settle_belief,
        total_time_s=total_time_s,
        require_tail_binding=True,
    )
    assert ok_fwd is False
    assert val_fwd is None
    assert "clock_mismatch" in reason_fwd

    # Attack 2: keep initial active-like sample at t=0, then shift zero-power tail +10,000 s
    spliced_applied = [(0.0, 1.5)] + shifted_fwd_applied
    spliced_branch = [(0.0, 1.0, 0.5)] + shifted_fwd_branch
    ok_spl, reason_spl, val_spl = validate_settlement_witness(
        witness,
        config=cfg,
        planner_config=pcfg,
        noise_config=est.noise,
        applied_powers=spliced_applied,
        branch_powers=spliced_branch,
        lifecycle_events=lifecycle_events,
        ledger=ledger,
        belief=settle_belief,
        total_time_s=total_time_s,
        require_tail_binding=True,
    )
    assert ok_spl is False
    assert val_spl is None
    assert "clock_mismatch" in reason_spl

    # Verify BOTH pre-heating shelf guard and truth evaluator reject the +10,000 s shifted tails
    proxy = _AbaPlantProxy(raw_plant, match_env_t1_k=40.0, match_env_t_screen_k=45.0)
    shelf_res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=shifted_fwd_applied,
        branch_powers=shifted_fwd_branch,
        lifecycle_events=lifecycle_events,
    )
    shelf_ctrl = shelf_res["terminal_stationary_controls"]
    assert shelf_ctrl["control_heating_allowed"] is False
    assert proxy._heated is False
    assert shelf_res["t_min_initial_k"] is None
    assert "clock_mismatch" in str(shelf_ctrl["control_heating_blocked_reason"])

    truth = raw_plant.truth_for_evaluator()
    eval_out = evaluate_belief_against_truth(
        scenario=producer_settled_template.scenario,
        config=cfg,
        method="B2_preopt",
        stopping_status="target_reached",
        stopping_reason="shifted_tail_check",
        total_time_s=total_time_s,
        belief=settle_belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=shifted_fwd_applied,
        branch_powers=shifted_fwd_branch,
        lifecycle_events=lifecycle_events,
        settlement_witness=witness,
        required_protocol_profile="comparator_with_terminal_settle",
        planner_config=pcfg,
        noise_config=est.noise,
        settlement_belief=settle_belief,
    )
    pa = eval_out.extra["protocol_adherence"]
    assert eval_out.succeeded is False
    assert pa["settlement_verified"] is False
    assert eval_out.extra["t_min_initial_k"] is None
    assert "clock_mismatch" in str(pa["settlement_failure_reason"])


def test_oed2_planner_horizon_during_terminal_ramp_returns_incomplete_without_unbound_error() -> None:
    """Reaching max_horizon_s during TERMINAL_RAMP_DOWN returns incomplete cleanly (no UnboundLocalError)."""
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(
        t_init_k=6.0,
        max_horizon_s=5.0,
        dt_control_s=0.2,
    )
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    plant = CoupledCryoPlant()
    state = plant.reset(scenario, cfg)
    ledger = ObservationLedger()
    planner.reset(cfg)

    # Put planner into TERMINAL_RAMP_DOWN with positive power and drive directly to horizon
    planner._lifecycle_phase = "TERMINAL_RAMP_DOWN"
    planner._terminal_ramp_start_s = 0.0
    planner._terminal_ramp_start_power_w = 2.0
    planner._terminal_ramp_duration_s = 120.0
    planner._last_power_w = 1.5

    raw_ev = plant.observe()
    accepted = ledger.ingest(raw_ev, state.now_s)
    state_at_horizon = replace(
        state,
        now_s=cfg.max_horizon_s,
        done=True,
        last_applied_power_w=1.5,
        power_a_w=1.0,
        power_b_w=0.5,
    )
    action = planner.step(state_at_horizon, accepted, ledger)

    assert action.lifecycle_phase == "RUN_COMPLETE"
    assert action.mode == "stop"
    assert action.power_w == 0.0
    assert action.stopping_decision is not None
    assert action.stopping_decision.status == "incomplete"
    assert "horizon_reached_during_terminal_ramp" in action.stopping_decision.reason
    assert action.settlement_witness is not None
    assert action.settlement_witness.settled is False
    assert action.settlement_witness.reason == "horizon_reached_during_terminal_ramp"


# ===========================================================================
# 6. Consultation #11 & `tail94.py` symmetric fail-closed regressions
# ===========================================================================


def _assert_symmetric_gate_rejection(
    template: _ProducerSettledBundle,
    *,
    tag: str,
    cfg: PlantConfig,
    pcfg: PlannerConfig,
    raw_plant: CoupledCryoPlant,
    ledger: ObservationLedger,
    est: SequentialBayesianEstimator,
    witness: SettlementWitness,
    settle_belief: BeliefSnapshot,
    applied_powers: list[tuple[float, float]] | None,
    branch_powers: list[tuple[float, float, float]] | None,
    lifecycle_events: dict[str, Any] | None,
    total_time_s: float,
    expected_reason: str,
) -> None:
    """Assert 100% symmetric rejection across `evaluate_belief_against_truth` and post-freeze shelves."""
    # Gate A: `evaluate_belief_against_truth`
    truth = raw_plant.truth_for_evaluator()
    eval_out = evaluate_belief_against_truth(
        scenario=template.scenario,
        config=cfg,
        method="B2_preopt",
        stopping_status="target_reached",
        stopping_reason=f"tail94_sym_{tag}",
        total_time_s=total_time_s,
        belief=settle_belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        settlement_witness=witness,
        required_protocol_profile="comparator_with_terminal_settle",
        planner_config=pcfg,
        noise_config=est.noise,
        settlement_belief=settle_belief,
    )
    pa = eval_out.extra["protocol_adherence"]
    eval_reason = pa["settlement_failure_reason"]

    assert pa["settlement_verified"] is False
    assert eval_out.succeeded is False
    assert eval_out.extra["t_min_initial_k"] is None
    assert eval_out.extra["t_min_initial_sd_k"] is None
    assert eval_out.extra["t_raw_min_k"] is None
    assert eval_out.extra["settlement_witness"] is None
    assert eval_out.extra["unverified_witness_diagnostic"] is not None
    assert eval_reason == expected_reason

    # Gate B: `run_terminal_stationary_shelves_post_freeze` (ZERO positive power!)
    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    shelf_res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=pcfg,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
    )
    ctrl = shelf_res["terminal_stationary_controls"]
    shelf_reason = ctrl["control_heating_blocked_reason"]

    assert ctrl["control_heating_allowed"] is False
    assert proxy._heated is False
    assert ctrl["shelves"] == []
    assert ctrl["aba_return_check"]["status"] == "unresolved"
    assert shelf_res["t_min_initial_k"] is None
    assert shelf_res["t_min_post_heat_k"] is None
    assert shelf_reason == expected_reason
    assert shelf_reason == eval_reason


@pytest.mark.parametrize(
    ("case_name", "expected_reason"),
    [
        ("lostAB", "insufficient_evidence:missing_branch_powers"),
        ("lostBoth", "insufficient_evidence:missing_applied_powers"),
        ("lostAll", "insufficient_evidence:missing_applied_powers"),
        ("emptyAB", "insufficient_evidence:missing_branch_powers"),
        ("emptyApplied", "insufficient_evidence:missing_applied_powers"),
        ("singleBranch", "insufficient_zero_load_branch_power_tail"),
    ],
)
def test_missing_or_empty_power_matrix_symmetric_at_both_gates(
    producer_settled_template: _ProducerSettledBundle,
    case_name: str,
    expected_reason: str,
) -> None:
    """Missing/empty/single-sample power series fail identically at BOTH certification and shelf gates."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        total_time_s,
    ) = _clone_bundle(producer_settled_template)

    mut_app: list[tuple[float, float]] | None = applied_powers
    mut_br: list[tuple[float, float, float]] | None = branch_powers
    mut_lc: dict[str, Any] | None = lifecycle_events

    if case_name == "lostAB":
        mut_br = None
    elif case_name == "lostBoth":
        mut_app = None
        mut_br = None
    elif case_name == "lostAll":
        mut_app = None
        mut_br = None
        mut_lc = None
    elif case_name == "emptyAB":
        mut_br = []
    elif case_name == "emptyApplied":
        mut_app = []
    elif case_name == "singleBranch":
        mut_br = [branch_powers[-1]]

    _assert_symmetric_gate_rejection(
        producer_settled_template,
        tag=case_name,
        cfg=cfg,
        pcfg=pcfg,
        raw_plant=raw_plant,
        ledger=ledger,
        est=est,
        witness=witness,
        settle_belief=settle_belief,
        applied_powers=mut_app,
        branch_powers=mut_br,
        lifecycle_events=mut_lc,
        total_time_s=total_time_s,
        expected_reason=expected_reason,
    )


@pytest.mark.parametrize(
    ("case_name", "expected_reason"),
    [
        ("sd_minus_0p95mk", "witness_t2_stats_mismatch_ledger_recomputation"),
        ("t_raw_min_2p51", "witness_t_raw_min_mismatch_ledger_min"),
        ("t1_plus_9mk", "witness_t1_mismatch_ledger"),
    ],
)
def test_tail94_numerical_tampers_fail_closed_identically_at_both_gates(
    producer_settled_template: _ProducerSettledBundle,
    case_name: str,
    expected_reason: str,
) -> None:
    """`tail94.py` sub-mK SD tamper, forged `t_raw_min_k=2.51 K`, and `+9 mK` T1 tamper fail identically."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        total_time_s,
    ) = _clone_bundle(producer_settled_template)

    if case_name == "sd_minus_0p95mk":
        assert witness.t_min_initial_sd_k is not None
        mut_witness = replace(witness, t_min_initial_sd_k=witness.t_min_initial_sd_k - 0.00095)
    elif case_name == "t_raw_min_2p51":
        mut_witness = replace(witness, t_raw_min_k=2.51)
    else:
        assert witness.t1_at_settle_k is not None
        mut_witness = replace(witness, t1_at_settle_k=witness.t1_at_settle_k + 0.009)

    _assert_symmetric_gate_rejection(
        producer_settled_template,
        tag=case_name,
        cfg=cfg,
        pcfg=pcfg,
        raw_plant=raw_plant,
        ledger=ledger,
        est=est,
        witness=mut_witness,
        settle_belief=settle_belief,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        total_time_s=total_time_s,
        expected_reason=expected_reason,
    )


@pytest.mark.parametrize(
    ("case_name", "expected_reason"),
    [
        ("power_hole_4s", "reheating_or_gap_in_zero_load_applied_powers"),
        ("duplicate_branch_timestamp", "nonfinite_or_nonmonotonic_branch_powers"),
        ("missing_1_branch_tick", "reheating_or_gap_in_zero_load_branch_powers"),
        ("branch_timestamp_offset_0p5ms", "branch_vs_applied_power_mismatch"),
        ("power_ends_0p4s_early", "zero_load_applied_power_clock_mismatch"),
        ("missing_lifecycle_anchors", "insufficient_evidence:missing_lifecycle_anchors"),
    ],
)
def test_astra11_cadence_alignment_and_lifecycle_bypasses_fail_closed_identically(
    producer_settled_template: _ProducerSettledBundle,
    case_name: str,
    expected_reason: str,
) -> None:
    """Astra #11 §4 cadence, 1-to-1 A/B alignment, early cutoff, and missing lifecycle anchors fail identically."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        total_time_s,
    ) = _clone_bundle(producer_settled_template)

    mut_app = list(applied_powers)
    mut_br = list(branch_powers)
    mut_lc: dict[str, Any] | None = lifecycle_events

    if case_name == "power_hole_4s":
        # Remove 20 ticks (4.0 s hole) in the interior of both power traces
        del mut_app[500:520]
        del mut_br[500:520]
    elif case_name == "duplicate_branch_timestamp":
        mut_br.insert(500, mut_br[500])
    elif case_name == "missing_1_branch_tick":
        del mut_br[500]
    elif case_name == "branch_timestamp_offset_0p5ms":
        # +0.5 ms offset stays inside dt_control_s + 1e-3 cadence, isolating 1-to-1 A/B timestamp check
        t_b, pa_b, pb_b = mut_br[500]
        mut_br[500] = (t_b + 0.0005, pa_b, pb_b)
    elif case_name == "power_ends_0p4s_early":
        mut_app = mut_app[:-2]
        mut_br = mut_br[:-2]
    elif case_name == "missing_lifecycle_anchors":
        mut_lc = None

    _assert_symmetric_gate_rejection(
        producer_settled_template,
        tag=case_name,
        cfg=cfg,
        pcfg=pcfg,
        raw_plant=raw_plant,
        ledger=ledger,
        est=est,
        witness=witness,
        settle_belief=settle_belief,
        applied_powers=mut_app,
        branch_powers=mut_br,
        lifecycle_events=mut_lc,
        total_time_s=total_time_s,
        expected_reason=expected_reason,
    )


def test_astra11_missing_settlement_belief_rejected_under_tail_binding(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """`validate_settlement_witness(..., require_tail_binding=True)` requires settlement-time belief."""
    (
        cfg,
        pcfg,
        _raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        total_time_s,
    ) = _clone_bundle(producer_settled_template)

    ok_no_belief, reason_no_belief, val_no_belief = validate_settlement_witness(
        witness,
        config=cfg,
        planner_config=pcfg,
        noise_config=est.noise,
        ledger=ledger,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        belief=None,
        total_time_s=total_time_s,
        require_tail_binding=True,
    )
    assert ok_no_belief is False
    assert reason_no_belief == "insufficient_evidence:missing_settlement_belief"
    assert val_no_belief is None

    ok_with_belief, reason_with_belief, val_with_belief = validate_settlement_witness(
        witness,
        config=cfg,
        planner_config=pcfg,
        noise_config=est.noise,
        ledger=ledger,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        belief=settle_belief,
        total_time_s=total_time_s,
        require_tail_binding=True,
    )
    assert ok_with_belief is True
    assert reason_with_belief is None
    assert val_with_belief is not None
    assert val_with_belief.t_min_initial_k == pytest.approx(witness.t_min_initial_k, abs=1e-12)
    assert val_with_belief.t_min_initial_sd_k == pytest.approx(witness.t_min_initial_sd_k, abs=1e-12)


def test_collector_freezes_observed_min_t2_at_base_settled_on_lower_run_complete_tick() -> None:
    """A slightly lower T2 on RUN_COMPLETE must not invalidate the witness frozen at BASE_SETTLED."""
    from formal.adaptive_oed.certify_trace import (
        TraceCertificateCollector,
        check_step_certificate,
    )
    from formal.adaptive_oed.contracts import (
        ControlAction,
        InputEvent,
        StoppingDecision,
    )
    from formal.adaptive_oed.inference import NoiseModelConfig

    cfg = PlantConfig(t_init_k=10.0, dt_control_s=0.2, max_horizon_s=1000.0)
    plant = CoupledCryoPlant()
    scenario = make_benchmark_scenarios()[0]
    st0 = plant.reset(scenario, cfg)
    est = SequentialBayesianEstimator(cfg, noise=NoiseModelConfig())
    raw_belief = est.snapshot()
    belief = replace(
        raw_belief,
        q2_sd_w=tuple(0.05 for _ in raw_belief.q2_sd_w),
        visited_mask=tuple(True for _ in raw_belief.visited_mask),
    )
    collector = TraceCertificateCollector(cfg, min_required_samples=1)

    w_settled = SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=3.02,
        t_min_initial_sd_k=0.0015,
        t_raw_min_k=3.0,
        block_drift_k=0.0005,
        block_drift_upper_95_k=0.0045,
        env_displacement_upper_k=0.0002,
        zero_load_duration_s=240.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        t1_at_settle_k=40.0,
        t_screen_at_settle_k=45.0,
        reason="settled_test",
    )

    st_settled_before = replace(st0, now_s=300.0, last_applied_power_w=0.0, power_a_w=0.0, power_b_w=0.0, t2_latest_k=3.0)
    st_settled_after = replace(st_settled_before, now_s=300.2)
    ev_settled = [
        InputEvent(
            channel="T2",
            value=3.0,
            unit="K",
            sample_time_s=300.0,
            available_time_s=300.0,
            aperture_s=0.1,
            quality="good",
            conversion_id=101,
        )
    ]
    act_settled = ControlAction(
        power_w=0.0,
        mode="zero_load_settle",
        reason="base_settled",
        menu_id="base_settled",
        actuator_mode="TRACK",
        lifecycle_phase="BASE_SETTLED",
        settlement_witness=w_settled,
    )
    cert_settled = collector.record_step(
        state_before=st_settled_before,
        applied_state=st_settled_after,
        action=act_settled,
        belief=belief,
        accepted_events=ev_settled,
        bad_events=(),
        dt_s=0.2,
        nonthermal_audit=True,
    )
    assert cert_settled.settlement_verified is True

    # Next tick (RUN_COMPLETE) observes a slightly lower 2.9999 K T2 while reusing frozen w_settled
    st_done_before = replace(st_settled_after, t2_latest_k=2.9999)
    st_done_after = replace(st_done_before, now_s=300.4, done=True)
    ev_done = [
        InputEvent(
            channel="T2",
            value=2.9999,
            unit="K",
            sample_time_s=300.2,
            available_time_s=300.2,
            aperture_s=0.1,
            quality="good",
            conversion_id=102,
        )
    ]
    act_done = ControlAction(
        power_w=0.0,
        mode="stop",
        reason="run_complete",
        menu_id="run_complete",
        actuator_mode="TRACK",
        lifecycle_phase="RUN_COMPLETE",
        settlement_witness=w_settled,
        stopping_decision=StoppingDecision(
            status="target_reached",
            reason="done",
            achieved_max_sd_w=0.1,
            achieved_rms_sd_w=0.05,
            target_sd_w=0.15,
            domain_coverage_frac=1.0,
            marginal_gain_w_per_hr=0.0,
        ),
    )
    cert_done = collector.record_step(
        state_before=st_done_before,
        applied_state=st_done_after,
        action=act_done,
        belief=belief,
        accepted_events=ev_done,
        bad_events=(),
        dt_s=0.2,
        frozen_before_post_heat=True,
        nonthermal_audit=True,
    )
    assert cert_done.settlement_verified is True
    assert check_step_certificate(cert_done).passed is False
    step_res = check_step_certificate(cert_done, allow_nonthermal_audit=True)
    assert step_res.passed is True, f"RUN_COMPLETE step cert failed: {step_res.failures}"
    assert step_res.thermal_certified is False


def test_out_of_order_t1_and_t_screen_arrival_matches_reducer_chronology(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """Out-of-order causal T1/T_screen arrivals produce exact 0.0 parity between producers and reducer."""
    from formal.adaptive_oed.benchmark import _TerminalZeroLoadSettleFSM

    (
        cfg,
        pcfg,
        raw_plant,
        _ledger,
        est,
        _witness,
        settle_belief,
        _applied_powers,
        _branch_powers,
        _lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)

    # Construct 141 samples with T1(t)=40 - 1e-6*t and T_screen(t)=45 - 1e-6*t,
    # delivering the t=80 s reading last (arrival out of sample-time order!)
    t_now = 140.0
    ordered_t1 = [(float(k), 40.0 - 1e-6 * float(k)) for k in range(141)]
    ordered_tscr = [(float(k), 45.0 - 1e-6 * float(k)) for k in range(141)]
    ooo_t1 = [p for p in ordered_t1 if p[0] != 80.0] + [(80.0, 40.0 - 80e-6)]
    ooo_tscr = [p for p in ordered_tscr if p[0] != 80.0] + [(80.0, 45.0 - 80e-6)]

    expected_t1_mean = float(np.mean([v for _, v in ordered_t1[-30:]]))
    expected_tscr_mean = float(np.mean([v for _, v in ordered_tscr[-30:]]))

    st = replace(
        raw_plant.state(),
        now_s=t_now,
        power_a_w=0.0,
        power_b_w=0.0,
        last_applied_power_w=0.0,
    )
    t2_samples = [(float(k), 2.855) for k in range(141)]
    tf_samples = [(float(k), 2.90) for k in range(80, 141)]

    planner = Oed2Planner(clock_fn=lambda: 0.0, planner_config=pcfg)
    planner.reset(cfg)
    planner._zero_load_start_s = 0.0
    planner._t2_raw_min_k = 2.855
    planner._zl_t2 = list(t2_samples)
    planner._zl_t1 = list(ooo_t1)
    planner._zl_tscr = list(ooo_tscr)
    planner._zl_tf_top = list(tf_samples)
    w_planner = planner._evaluate_zero_load_settlement(state=st, live_belief=settle_belief)
    assert w_planner.t1_at_settle_k is not None
    assert w_planner.t_screen_at_settle_k is not None
    assert abs(w_planner.t1_at_settle_k - expected_t1_mean) == 0.0
    assert abs(w_planner.t_screen_at_settle_k - expected_tscr_mean) == 0.0

    fsm = _TerminalZeroLoadSettleFSM()
    fsm.zero_confirmed_at_s = 0.0
    fsm._t2_raw_min_k = 2.855
    fsm._zl_t2 = list(t2_samples)
    fsm._zl_t1 = list(ooo_t1)
    fsm._zl_tscr = list(ooo_tscr)
    fsm._zl_tf_top = list(tf_samples)
    w_fsm = fsm._evaluate_zero_load_settlement(
        state=st,
        live_belief=settle_belief,
        config=cfg,
        estimator=est,
        planner_cfg=pcfg,
    )
    assert w_fsm.t1_at_settle_k is not None
    assert w_fsm.t_screen_at_settle_k is not None
    assert abs(w_fsm.t1_at_settle_k - expected_t1_mean) == 0.0
    assert abs(w_fsm.t_screen_at_settle_k - expected_tscr_mean) == 0.0


# ===========================================================================
# 7. Consultation #12 & `clock104.py` clock-gap & live-plant OFF regressions
# ===========================================================================


@pytest.mark.parametrize(
    "case_name",
    [
        "nominal",
        "later",
        "hidden_heat",
        "stale_noaba",
        "diag_noab",
        "diag_bad",
        "diag_nothing",
    ],
)
def test_clock104_all_seven_cases_strict_clock_and_diagnostic_separation(
    producer_settled_template: _ProducerSettledBundle,
    case_name: str,
) -> None:
    """All 7 `clock104.py` cases: strict clock binding, live OFF check, and diagnostic non-certification."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        witness,
        settle_belief,
        applied_powers,
        branch_powers,
        lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)

    mut_app: list[tuple[float, float]] | None = applied_powers
    mut_br: list[tuple[float, float, float]] | None = branch_powers
    mut_lc: dict[str, Any] | None = lifecycle_events
    mut_w: SettlementWitness | None = witness

    if case_name in ("later", "hidden_heat", "stale_noaba"):
        p_extra = 0.0 if case_name == "later" else 0.3
        for _ in range(100):
            raw_plant.advance(p_extra, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    elif case_name == "diag_noab":
        mut_br = None
    elif case_name == "diag_bad":
        mut_w = replace(witness, t_min_initial_k=-5.0)
    elif case_name == "diag_nothing":
        mut_app = None
        mut_br = None
        mut_lc = None
        mut_w = None

    now_s = float(raw_plant.state().now_s)
    eval_out = evaluate_belief_against_truth(
        scenario=producer_settled_template.scenario,
        config=cfg,
        method="B2_preopt",
        stopping_status="target_reached",
        stopping_reason=f"clock104_{case_name}",
        total_time_s=now_s,
        belief=settle_belief,
        truth=raw_plant.truth_for_evaluator(),
        ledger=ledger,
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=mut_app,
        branch_powers=mut_br,
        lifecycle_events=mut_lc,
        settlement_witness=mut_w,
        required_protocol_profile="comparator_with_terminal_settle",
        planner_config=pcfg,
        noise_config=est.noise,
        settlement_belief=settle_belief,
    )
    pa = eval_out.extra["protocol_adherence"]

    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=not case_name.startswith("diag"),
        aba_return_check=case_name != "stale_noaba",
        applied_powers=mut_app,
        branch_powers=mut_br,
        lifecycle_events=mut_lc,
        settlement_witness=mut_w,
        planner_config=pcfg,
    )
    ctrl = res["terminal_stationary_controls"]

    if case_name == "nominal":
        assert pa["settlement_verified"] is True
        assert pa["settlement_failure_reason"] is None
        assert ctrl["control_heating_allowed"] is True
        assert proxy._heated is True
        assert res["initial_settlement_certified"] is True
        assert ctrl["initial_settlement_certified"] is True
        assert isinstance(res["t_min_initial_k"], float)
        assert isinstance(res["t_min_initial_sd_k"], float)
        assert isinstance(res["delta_t_min_hysteresis_k"], float)
        assert abs(res["delta_t_min_hysteresis_k"]) < 0.020
        assert ctrl["aba_return_check"]["status"] == "equivalent"
    elif case_name in ("later", "hidden_heat", "stale_noaba"):
        assert pa["settlement_verified"] is False
        assert pa["settlement_failure_reason"] == "settlement_clock_gap_to_completion"
        assert ctrl["control_heating_allowed"] is False
        assert proxy._heated is False
        assert res["initial_settlement_certified"] is False
        assert ctrl["initial_settlement_certified"] is False
        assert res["t_min_initial_k"] is None
        assert res["t_min_initial_sd_k"] is None
        assert res["delta_t_min_hysteresis_k"] is None
        if case_name == "stale_noaba":
            assert ctrl["aba_return_check"] is None
        else:
            assert ctrl["aba_return_check"]["status"] == "unresolved"
    else:
        # Diagnostic mode (`diag_noab`, `diag_bad`, `diag_nothing`):
        # NEVER certifies or leaks initial minima/hysteresis, yet preserves diagnostic A-B-A delta_t2_k!
        assert pa["settlement_verified"] is False
        assert res["initial_settlement_certified"] is False
        assert ctrl["initial_settlement_certified"] is False
        assert res["t_min_initial_k"] is None
        assert res["t_min_initial_sd_k"] is None
        assert res["delta_t_min_hysteresis_k"] is None
        aba = ctrl["aba_return_check"]
        assert aba is not None
        assert isinstance(aba["delta_t2_k"], float)
        assert math.isfinite(aba["delta_t2_k"])
        assert abs(aba["delta_t2_k"]) < 0.020


def test_clock104_live_powered_plant_blocks_heating_even_in_diagnostic_no_aba_mode(
    producer_settled_template: _ProducerSettledBundle,
) -> None:
    """Live powered plant (`P_a=0.2, P_b=0.1 W`) blocks heating even with `require_initial_settlement=False, aba_return_check=False`."""
    (
        cfg,
        pcfg,
        raw_plant,
        ledger,
        est,
        _witness,
        _settle_belief,
        _applied_powers,
        _branch_powers,
        _lifecycle_events,
        _total_time_s,
    ) = _clone_bundle(producer_settled_template)

    # Ramp smoothly to 0.3 W (slew 0.5 W/s -> 0.1 W/tick; 5 ticks reaches exact P_a = 0.2 W, P_b = 0.1 W)
    for _ in range(5):
        raw_plant.advance(0.3, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    assert raw_plant.state().power_a_w == pytest.approx(0.2, abs=1e-6)
    assert raw_plant.state().power_b_w == pytest.approx(0.1, abs=1e-6)

    proxy = _AbaPlantProxy(
        raw_plant,
        shift_post_t2_k=0.0,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    res = run_terminal_stationary_shelves_post_freeze(
        proxy,  # type: ignore[arg-type]
        ledger,
        est,
        cfg,
        shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
        aba_return_check=False,
        planner_config=pcfg,
    )
    ctrl = res["terminal_stationary_controls"]

    assert ctrl["control_heating_allowed"] is False
    assert ctrl["control_heating_blocked_reason"] == "live_plant_not_confirmed_off_at_control_entry"
    assert proxy._heated is False
    assert ctrl["shelves"] == []
    assert res["initial_settlement_certified"] is False
    assert ctrl["initial_settlement_certified"] is False
    assert res["t_min_initial_k"] is None
    assert res["t_min_initial_sd_k"] is None
    assert res["t_min_post_heat_k"] is None
    assert res["delta_t_min_hysteresis_k"] is None
