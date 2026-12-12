"""M0 frozen contracts for OED2: events, deduplicated ledger, plant/planner boundary, and benchmark schemas.

Strict anti-leakage boundary:
- `TruthReference` is ONLY produced by `plant.truth_for_evaluator()` and consumed by the
  independent benchmark evaluator. No planner, filter, or window selector ever imports or
  receives `TruthReference`.
- `ObservationLedger` enforces causality (`available_time_s <= now_s`), monotonic arrival
  order, and strict deduplication by `(channel, conversion_id)` so repeated polling of the
  same ADC conversion NEVER inflates Fisher information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

QualityFlag = Literal["good", "suspect", "bad"]
WindowStatus = Literal[
    "within_model_budget",
    "budget_unreachable",
    "span_unreachable",
    "unresolved",
]
StoppingStatus = Literal[
    "continue",
    "target_reached",
    "diminishing_returns",
    "incomplete",
]
ActionMode = Literal[
    "free",
    "virtual_body",
    "hold_pace",
    "slow_brake",
    "step_down_excite",
    "cold_shelf",
    "stationary_shelf",
    "terminal_ramp",
    "zero_load_settle",
    "stop",
]
ActuatorMode = Literal["TRACK", "TRIP"]
PlantActuatorStatus = Literal["TRACK", "TRIP", "UNKNOWN"]
LifecyclePhase = Literal[
    "PRE_ENGAGE",
    "ACTIVE_CONTINUOUS_HEATING",
    "TERMINAL_RAMP_DOWN",
    "ZERO_LOAD_COOLDOWN_SETTLE",
    "BASE_SETTLED",
    "RUN_COMPLETE",
]


@dataclass(frozen=True)
class SettlementWitness:
    """Verified initial zero-load base-temperature settlement record (frozen before post-run heat)."""

    settled: bool
    status: Literal["settled", "unresolved_settlement", "not_reached"]
    t_min_initial_k: float | None
    t_min_initial_sd_k: float | None
    t_raw_min_k: float | None
    block_drift_k: float | None
    block_drift_upper_95_k: float | None
    env_displacement_upper_k: float | None
    zero_load_duration_s: float
    branch_a_off_confirmed: bool
    branch_b_off_confirmed: bool
    t1_at_settle_k: float | None = None
    t_screen_at_settle_k: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class InputEvent:
    """Minimal M0 measurement contract with unique conversion identity and availability time."""

    channel: str
    conversion_id: int
    sample_time_s: float
    available_time_s: float
    aperture_s: float
    value: float
    unit: str
    quality: QualityFlag = "good"
    calibration_id: str = "nominal_dt670"
    source_id: str = "sim_plant"

    def __post_init__(self) -> None:
        if not self.channel:
            raise ValueError("channel must be nonempty")
        if self.conversion_id < 0:
            raise ValueError("conversion_id must be nonnegative")
        if not (
            math.isfinite(self.sample_time_s)
            and math.isfinite(self.available_time_s)
            and math.isfinite(self.aperture_s)
            and self.aperture_s >= 0.0
        ):
            raise ValueError("event timestamps and aperture must be finite (aperture >= 0)")
        if self.available_time_s + 1e-12 < self.sample_time_s:
            raise ValueError("available_time_s cannot precede sample_time_s")


class ObservationLedger:
    """Append-only causal observation ledger rejecting duplicates and future samples atomically."""

    def __init__(self) -> None:
        self._events: list[InputEvent] = []
        self._seen: set[tuple[str, int]] = set()
        self._last_available_s: float = -math.inf
        self._duplicate_count: int = 0
        self._rejected_bad_count: int = 0
        self._late_arrival_count: int = 0
        self._quarantined_holdout_count: int = 0
        self._bad_event_records: list[tuple[str, float, float]] = []

    def ingest(self, events: list[InputEvent], now_s: float) -> list[InputEvent]:
        """Atomically validate and accept only new, causal, good-quality unique conversions.

        If `now_s` is non-finite or ANY event in `events` violates causality
        (`available_time_s > now_s`), raises ValueError without mutating ledger state.
        """
        if not math.isfinite(now_s):
            raise ValueError(f"now_s must be finite, got {now_s}")
        ordered = sorted(
            events,
            key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id),
        )
        # Phase 1: atomic validation — reject entire batch on any future leakage before mutating state
        for ev in ordered:
            if not (math.isfinite(ev.available_time_s) and math.isfinite(ev.sample_time_s)):
                raise ValueError(f"non-finite timestamp in event {ev.channel}#{ev.conversion_id}")
            if ev.available_time_s > now_s + 1e-12:
                raise ValueError(
                    f"future leakage detected: event {ev.channel}#{ev.conversion_id} "
                    f"available at {ev.available_time_s} > now {now_s}"
                )

        # Phase 2: commit validated batch
        accepted: list[InputEvent] = []
        for ev in ordered:
            key = (ev.channel, ev.conversion_id)
            if key in self._seen:
                self._duplicate_count += 1
                continue
            if ev.channel.strip().lower() == "tf_check":
                self._seen.add(key)
                self._quarantined_holdout_count += 1
                continue
            if ev.quality != "good" or not math.isfinite(ev.value):
                self._seen.add(key)
                self._rejected_bad_count += 1
                self._bad_event_records.append(
                    (ev.channel, float(ev.sample_time_s), float(ev.available_time_s))
                )
                continue
            if ev.available_time_s + 1e-12 < self._last_available_s:
                self._late_arrival_count += 1
            else:
                self._last_available_s = ev.available_time_s
            self._seen.add(key)
            self._events.append(ev)
            accepted.append(ev)
        return accepted

    @property
    def events(self) -> tuple[InputEvent, ...]:
        return tuple(self._events)

    @property
    def unique_count(self) -> int:
        return len(self._events)

    @property
    def duplicate_count(self) -> int:
        return self._duplicate_count

    @property
    def rejected_bad_count(self) -> int:
        return self._rejected_bad_count

    @property
    def late_arrival_count(self) -> int:
        return self._late_arrival_count

    @property
    def quarantined_holdout_count(self) -> int:
        return self._quarantined_holdout_count

    @property
    def bad_events(self) -> tuple[tuple[str, float], ...]:
        return tuple((ch, t_s) for ch, t_s, _ in self._bad_event_records)

    @property
    def bad_event_records(self) -> tuple[tuple[str, float, float], ...]:
        """Full `(channel, sample_time_s, available_time_s)` records for rejected bad events."""
        return tuple(self._bad_event_records)

    def bad_events_as_of(self, now_s: float) -> tuple[tuple[str, float], ...]:
        """Return rejected `(channel, sample_time_s)` causally available by `available_time_s <= now_s`."""
        if not math.isfinite(now_s):
            raise ValueError(f"now_s must be finite, got {now_s}")
        cutoff = float(now_s)
        return tuple(
            (ch, t_s)
            for ch, t_s, t_avail in self._bad_event_records
            if t_avail <= cutoff + 1e-12
        )

    def latest_by_channel(self) -> dict[str, InputEvent]:
        out: dict[str, InputEvent] = {}
        for ev in self._events:
            prev = out.get(ev.channel)
            if prev is None or (ev.sample_time_s, ev.conversion_id) >= (
                prev.sample_time_s,
                prev.conversion_id,
            ):
                out[ev.channel] = ev
        return out

    def channel_series(self, channel: str) -> list[InputEvent]:
        """Return good unique events for `channel` strictly ordered by sample_time_s."""
        return sorted(
            (ev for ev in self._events if ev.channel == channel),
            key=lambda e: (e.sample_time_s, e.available_time_s, e.conversion_id),
        )


@dataclass(frozen=True)
class AssemblyPriorSpec:
    """Researcher-specified prior distributions over physical assembly properties before the run.

    Strictly separates physical contact conductance G_c(T) from effective thermal lag,
    and separately tracks fixture vs Stage-2 heat capacities, Cu conductivity & RRR,
    heater contact, and background/radiation coupling.
    """

    origin: str = "prior_spec"
    # Copper fixture specific heat scale & thermal conductivity / RRR
    cu_cp_scale_mean: float = 1.0
    cu_cp_scale_sd: float = 0.05
    cu_k_scale_mean: float = 1.0
    cu_k_scale_sd: float = 0.20
    cu_rrr_mean: float = 100.0
    cu_rrr_sd: float = 35.0
    # Physical contact conductance G_c(T) = G_20 * (T / 20 K)^exponent (distinct from lag tau!)
    contact_g20_w_per_k_mean: float = 1.15
    contact_g20_log_sd: float = 0.45
    contact_exp_mean: float = 0.35
    contact_exp_sd: float = 0.15
    # Heater-to-fixture contact conductance G_h-f
    heater_contact_w_per_k_mean: float = 0.85
    heater_contact_log_sd: float = 0.45
    # Separate fixture mass (fixed passport nominal; weighing uncertainty tracked separately —
    # never introduce simultaneous free mass and cp scale!) vs Stage-2 thermal capacity H2(T)
    fixture_mass_cu_kg_mean: float = 0.972
    fixture_weighing_sd_kg: float = 0.002
    stage2_mass_cu_kg_mean: float = 0.65
    stage2_mass_cu_kg_sd: float = 0.15
    # Background heat leak and radiative coupling
    background_b0_w_mean: float = 0.08
    background_b0_w_sd: float = 0.25
    bg_fix_frac_mean: float = 0.45
    bg_fix_frac_sd: float = 0.15
    rad_eps_a_m2_mean: float = 0.008
    rad_eps_a_log_sd: float = 0.70
    # Calibrated 4-wire Watt-reference common gain uncertainty & initial heater temperature SD
    power_gain_mean: float = 1.0
    power_gain_sd: float = 0.002
    initial_heater_temp_sd_k: float = 0.5
    # Prior over unknown cooling capacity Q2(T2)
    q2_prior_rel_sd: float = 0.25
    q2_prior_floor_w: float = 0.80
    q2_corr_length_log_t: float = 0.85


@dataclass(frozen=True)
class PlantConfig:
    """Publicly known plant/hardware limits shared with controllers (NO unknown truth parameters)."""

    dt_control_s: float = 0.2  # 5 Hz control tick
    max_horizon_s: float = 28_800.0  # 8 hours upper cap
    t_init_k: float = 297.0
    t_domain_min_k: float = 4.5
    t_domain_max_k: float = 280.0
    r_branch_a_ohm: float = 50.0
    r_branch_b_ohm: float = 25.0
    k_v: float = 0.9
    k_i: float = 0.9
    p_max_w: float = 38.88
    slew_up_w_per_s: float = 0.5
    slew_down_w_per_s: float = 2.0
    t_max_safe_k: float = 315.0
    t_heater_max_safe_k: float = 305.0
    nominal_fixture_mass_cu_kg: float = 0.972
    nominal_stage2_mass_cu_kg: float = 0.65
    ls218_poll_interval_s: float = 0.6  # unique conversion cadence (~1.67 Hz per channel)
    keithley_poll_interval_s: float = 0.25
    target_sd_w: float = 0.15  # default target half-width/SD in W (configurable per benchmark)
    target_resolution_k: float = 5.0
    assembly_prior: AssemblyPriorSpec = field(default_factory=AssemblyPriorSpec)


@dataclass(frozen=True)
class PlantState:
    """Publicly observable plant telemetry snapshot (never contains hidden truth)."""

    now_s: float
    last_applied_power_w: float
    power_a_w: float
    power_b_w: float
    t2_latest_k: float | None
    t1_latest_k: float | None
    tf_top_latest_k: float | None
    tf_mid_latest_k: float | None
    tf_bot_latest_k: float | None
    t_screen_latest_k: float | None
    heater_temp_est_k: float | None
    virtual_body_t_k: float | None = None
    energy_delivered_j: float = 0.0
    done: bool = False
    actuator_mode: PlantActuatorStatus = "UNKNOWN"
    tripped: bool | None = None


@dataclass(frozen=True)
class TruthReference:
    """Strictly evaluator-only hidden ground truth (never exposed to planner/filter)."""

    scenario_id: str
    t_grid_k: tuple[float, ...]
    q2_true_w: tuple[float, ...]
    background_true_w: float
    contact_g20_w_per_k: float
    heater_contact_w_per_k: float
    cp_scale_true: float
    memory_strength_w: float
    memory_tau_s: float
    screen_final_k: float
    gm_ripple_amp_k: float
    is_out_of_model: bool = False
    energy_ledger_max_residual_w: float = 0.0
    history_t_s: tuple[float, ...] = ()
    history_t2_k: tuple[float, ...] = ()
    history_qc_w: tuple[float, ...] = ()
    history_q2_w: tuple[float, ...] = ()
    history_background_w: tuple[float, ...] = ()


@dataclass(frozen=True)
class WindowDecision:
    """Continuous adaptive window selection output (M3)."""

    start_s: float
    duration_s: float
    cooling_rate_k_per_s: float
    predicted_error_w: float
    predicted_span_k: float
    status: WindowStatus
    reason: str
    local_c_j_per_k: float = 0.0


@dataclass(frozen=True)
class BeliefSnapshot:
    """Sequential Bayesian posterior state over Q2(T), contact, and background (M2)."""

    now_s: float
    unique_conversions: int
    t_grid_k: tuple[float, ...]
    q2_mean_w: tuple[float, ...]
    q2_sd_w: tuple[float, ...]
    qc_latest_mean_w: float
    qc_latest_sd_w: float
    net_latest_mean_w: float
    net_latest_sd_w: float
    background_mean_w: float
    background_sd_w: float
    visited_mask: tuple[bool, ...]
    nis_chi2: float
    miscalibration_flag: bool
    covariance_inflated: bool
    relin_count: int
    last_map_relin_s: float
    prior_dominated_params: tuple[str, ...] = ()
    # Full prior-vs-posterior assembly parameter summary (for researcher report & M6)
    param_names: tuple[str, ...] = ()
    param_prior_mean: tuple[float, ...] = ()
    param_prior_sd: tuple[float, ...] = ()
    param_post_mean: tuple[float, ...] = ()
    param_post_sd: tuple[float, ...] = ()
    param_sd_ratio: tuple[float, ...] = ()
    param_corr_top: tuple[tuple[str, str, float], ...] = ()
    # Schur conditional SD gain: sqrt(Sigma_QQ) - sqrt(Sigma_QQ - Sigma_Qg Sigma_gg^+ Sigma_gQ) in mW
    # (non-additive across correlated groups!)
    q2_sensitivity_by_param: dict[str, float] = field(default_factory=dict)
    q2_conditional_sd_gain_by_group_mw: dict[str, float] = field(default_factory=dict)
    unidentifiable_params: tuple[str, ...] = ()
    contact_g20_post_mean_w_per_k: float | None = None
    contact_g20_post_sd_w_per_k: float | None = None
    cu_rrr_post_mean: float | None = None
    cu_rrr_post_sd: float | None = None
    stage2_mass_post_mean_kg: float | None = None
    stage2_mass_post_sd_kg: float | None = None


@dataclass(frozen=True)
class StoppingDecision:
    """Verified stopping rule output distinguishing target_reached vs diminishing_returns vs incomplete."""

    status: StoppingStatus
    reason: str
    achieved_max_sd_w: float
    achieved_rms_sd_w: float
    target_sd_w: float
    domain_coverage_frac: float
    marginal_gain_w_per_hr: float | None = None


@dataclass(frozen=True)
class ControlAction:
    """Verified command emitted at each control tick."""

    power_w: float
    mode: ActionMode
    reason: str
    menu_id: str = ""
    no_reversal_capped: bool = False
    fallback_used: bool = False
    window_decision: WindowDecision | None = None
    stopping_decision: StoppingDecision | None = None
    evidence_event_count: int = 0
    actuator_mode: ActuatorMode = "TRACK"
    lifecycle_phase: LifecyclePhase = "PRE_ENGAGE"
    settlement_witness: SettlementWitness | None = None


@dataclass(frozen=True)
class BenchmarkScenario:
    """Paired scenario specification shared identically across B0, B1, B2, and B3."""

    scenario_id: str
    seed: int
    split: Literal["dev", "held_out", "stress"]
    cooler_scale: float = 1.0
    cooler_tilt: float = 0.0
    background_b0_w: float = 0.06
    screen_final_k: float = 82.0
    contact_g20_w_per_k: float = 1.15
    heater_contact_w_per_k: float = 0.85
    cp_scale: float = 1.0
    memory_strength_w: float = 0.0
    memory_tau_s: float = 45.0
    gm_ripple_amp_k: float = 0.025
    gm_ripple_hz: float = 1.2
    white_noise_k: float = 0.002
    ou_noise_k: float = 0.005
    ou_tau_s: float = 20.0
    sensor_offset_common_k: float = 0.0
    dropout_prob: float = 0.0
    is_out_of_model: bool = False
    t1_coupling_w_per_k: float = 0.0
    origin: str = "test_only"
    # Generator-only mismatch & sensitivity hooks (defaults preserve all 27 legacy scenarios bit-for-bit)
    background_fix_frac: float = 0.45
    stage2_mass_cu_kg_override: float | None = None
    ss304_fasteners_kg_override: float | None = None
    ss304_stage2_kg_override: float | None = None
    cp_bump_amp: float = 0.0
    cp_bump_t_k: float = 9.0
    cp_bump_sigma_ln: float = 0.45
    contact_exp_cold: float | None = None
    contact_exp_warm: float | None = None
    contact_crossover_k: float = 20.0
    warm_rad_leak_eps_a_m2: float = 0.0
    screen_init_k: float | None = None
    power_gain_true: float = 1.0
    q2_shape_distortion: bool | None = None
    ls218_poll_interval_override_s: float | None = None


@dataclass(frozen=True)
class BenchmarkOutcome:
    """Standardized evaluation result per (scenario, method) computed solely by independent evaluator."""

    scenario_id: str
    split: str
    method: str  # "B0_stationary", "B1_free", "B2_cvtl", "B3_oed2", or ablation tag
    stopping_status: StoppingStatus
    succeeded: bool
    total_time_s: float
    mae_q2_w: float
    rmse_q2_w: float
    max_err_q2_w: float
    mean_bias_q2_w: float
    mean_sd_q2_w: float
    max_sd_q2_w: float
    coverage_68_pointwise: float
    coverage_90_pointwise: float
    coverage_90_simultaneous: bool
    false_confidence: bool
    domain_coverage_frac: float
    temp_resolution_k: float
    energy_ledger_max_uW: float
    tick_latency_p50_ms: float
    tick_latency_p95_ms: float
    tick_latency_p99_ms: float
    tick_latency_max_ms: float
    deadline_miss_count: int
    fallback_count: int
    unique_conversions: int
    duplicate_polls_ignored: int
    extra: dict[str, Any] = field(default_factory=dict)


class ControllerProtocol(Protocol):
    """Common online closed-loop interface implemented by B0, B1, B2, and B3."""

    name: str

    def reset(self, config: PlantConfig) -> None:
        ...

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        ...

    def belief(self) -> BeliefSnapshot:
        ...
