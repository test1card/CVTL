"""M0 frozen contracts for OED2: events, deduplicated ledger, plant/planner boundary, and benchmark schemas.

Strict anti-leakage boundary:
- `TruthReference` is ONLY produced by `plant.truth_for_evaluator()` and consumed by the
  independent benchmark evaluator. No planner, filter, or window selector ever imports or
  receives `TruthReference`.
- `ObservationLedger` enforces causality (`available_time_s <= now_s`), monotonic arrival
  order, and strict deduplication by `(source_id, channel, conversion_id)` so repeated polling of the
  same ADC conversion NEVER inflates Fisher information.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from itertools import pairwise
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



_TEMPERATURE_ALIASES = {
    "T2": ("t2", "t2_primary", "stage2", "stage2_k", "t_stage2", "t2_k"),
    "T1": ("t1", "stage1", "stage1_k", "t_stage1", "t1_k"),
    "Tf_top": ("tf_top", "tf_hot", "tf1"),
    "Tf_mid": ("tf_mid", "tf2", "tf", "t_fixture", "tf_k"),
    "Tf_bot": ("tf_bot", "tf_tail", "tf3"),
    "T_screen": ("t_screen", "t_screen_1", "screen", "screen_k", "t_shield"),
}
_DIAGNOSTIC_ALIASES = {
    "T2_opp": ("t2_opp",),
    "T2_60": ("t2_60",),
    "T_heater": ("t_heater", "t_htr"),
    "T_screen_flange": ("t_screen_flange",),
    "T_tank_plate": ("t_tank_plate",),
}
ACTIVE_TEMPERATURE_CHANNELS = frozenset(_TEMPERATURE_ALIASES)
DIAGNOSTIC_TEMPERATURE_CHANNELS = frozenset(_DIAGNOSTIC_ALIASES)
TEMPERATURE_ROLES = ACTIVE_TEMPERATURE_CHANNELS | DIAGNOSTIC_TEMPERATURE_CHANNELS | {"Tf_check"}
OFF_READBACK_CHANNELS = ("P_a", "P_b", "P_total")
REPLAY_CONFLICT_CHANNELS = (*OFF_READBACK_CHANNELS, *_TEMPERATURE_ALIASES)
SCIENTIFIC_CHANNELS = frozenset(REPLAY_CONFLICT_CHANNELS)

_OBSERVATION_ALIASES = {
    alias: canonical
    for canonical, aliases in {
        **_TEMPERATURE_ALIASES,
        **_DIAGNOSTIC_ALIASES,
        "Tf_check": ("tf_check",),
        "P_total": ("p_h", "p_total", "power_total", "power", "power_w", "p_heater", "heater_w"),
    }.items()
    for alias in aliases
}


def _observation_channel(channel: str) -> str:
    """Resolve an exact semantic token. Unknown names remain archive-only."""
    label = channel.strip()
    lower = label.lower()
    return _OBSERVATION_ALIASES.get(lower) or normalize_branch_power_channel(label) or label


def _conversion_key(event: InputEvent) -> tuple[str, str, int]:
    return event.source_id, _observation_channel(event.channel), event.conversion_id


def _conversion_payload(event: InputEvent) -> tuple:
    # Preserve the decoded binary64 bits, including signed zero. JSON receives
    # strings for all float fields, including the three nonfinite spellings.
    def encode(value: float) -> str:
        value_hex = float(value).hex()
        return "+inf" if value_hex == "inf" else value_hex

    return (
        event.channel, event.conversion_id, event.unit, event.quality,
        event.calibration_id, event.source_id,
        encode(event.sample_time_s), encode(event.available_time_s),
        encode(event.aperture_s), encode(event.value),
    )


class ObservationLedger:
    """Append-only causal ledger retaining conflicting copies of a conversion."""

    def __init__(self, *, pinned_sources: Mapping[str, str] | None = None) -> None:
        pins: dict[str, str] = {}
        for channel, source in (pinned_sources or {}).items():
            canonical = _observation_channel(channel)
            if pins.setdefault(canonical, source) != source:
                raise ValueError(f"conflicting pinned sources for channel {canonical}: {pins[canonical]!r} vs {source!r}")
        self._events: list[InputEvent] = []
        self._seen: dict[tuple[str, str, int], tuple[InputEvent, float]] = {}
        self._conflicts: dict[tuple[str, str, int], list[tuple[InputEvent, float]]] = {}
        self._pinned_sources = pins
        self._latest_ingest_s = -math.inf
        self._last_available_s: float = -math.inf
        self._availability_sorted = True
        self._duplicate_count: int = 0
        self._rejected_bad_count: int = 0
        self._late_arrival_count: int = 0
        self._quarantined_holdout_count: int = 0
        self._bad_event_records: list[tuple[str, float, float, float]] = []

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
            if ev.available_time_s > now_s:
                raise ValueError(
                    f"future leakage detected: event {ev.channel}#{ev.conversion_id} "
                    f"available at {ev.available_time_s} > now {now_s}"
                )

        if self._pinned_sources:
            for ev in ordered:
                channel = _observation_channel(ev.channel)
                source = self._pinned_sources.get(channel)
                if channel != "Tf_check" and source is not None and ev.source_id != source:
                    raise ValueError(f"source mismatch for pinned channel {channel}: {ev.source_id!r}")

        # Phase 2: commit validated batch. An earlier claimed timestamp cannot
        # backdate delivery in a ledger that has already advanced farther.
        arrival_s = self._latest_ingest_s = max(self._latest_ingest_s, float(now_s))
        accepted: list[InputEvent] = []
        for ev in ordered:
            key = _conversion_key(ev)
            channel = key[1]
            scientific = channel in SCIENTIFIC_CHANNELS
            first_record = self._seen.get(key)
            if first_record is not None:
                first, _ = first_record
                if ev is first or (
                    (payload := _conversion_payload(ev)) == _conversion_payload(first)
                    or any(payload == _conversion_payload(other) for other, _ in self._conflicts.get(key, ()))
                ):
                    if scientific:
                        self._duplicate_count += 1
                else:
                    self._conflicts.setdefault(key, []).append((ev, arrival_s))
                continue
            self._seen[key] = (ev, arrival_s)
            if channel == "Tf_check":
                self._quarantined_holdout_count += 1
            if not scientific:
                continue
            if ev.quality != "good" or not math.isfinite(ev.value):
                self._rejected_bad_count += 1
                self._bad_event_records.append(
                    (channel, float(ev.sample_time_s), float(ev.available_time_s), arrival_s)
                )
                continue
            if ev.available_time_s + 1e-12 < self._last_available_s:
                self._late_arrival_count += 1
            else:
                self._last_available_s = ev.available_time_s
            if self._events and ev.available_time_s < self._events[-1].available_time_s:
                self._availability_sorted = False
            projected = ev if ev.channel == channel else replace(ev, channel=channel)
            self._events.append(projected)
            accepted.append(projected)
        return accepted

    @property
    def events(self) -> tuple[InputEvent, ...]:
        return tuple(self._events)

    def _events_available_from(self, cutoff_s: float) -> Iterator[InputEvent]:
        """Skip the earlier journal prefix when accepted records arrived in time order."""
        if not self._availability_sorted:
            return (ev for ev in self._events if ev.available_time_s >= cutoff_s)
        start = bisect_left(self._events, cutoff_s, key=lambda ev: ev.available_time_s)
        return iter(self._events[start:])

    @property
    def unique_count(self) -> int:
        return len(self._events)

    @property
    def duplicate_count(self) -> int:
        return self._duplicate_count

    @property
    def conflict_count(self) -> int:
        return sum(len(alternatives) for alternatives in self._conflicts.values())

    @property
    def conflicting_ids(self) -> tuple[tuple[str, str, int], ...]:
        return tuple(self._conflicts)

    @property
    def conflicting_events(self) -> tuple[tuple[InputEvent, InputEvent], ...]:
        """Pairs of original and contradictory records in the same conversion stream."""
        return tuple(
            (self._seen[key][0], alternative)
            for key, alternatives in self._conflicts.items()
            for alternative, _ in alternatives
        )

    @property
    def latest_ingest_s(self) -> float:
        """Last observed journal tick, including ticks carrying no conversions."""
        return self._latest_ingest_s

    @staticmethod
    def _prefix_cutoffs(cutoff_s: float, arrival_cutoff_s: float | None) -> tuple[float, float]:
        arrival_cutoff = cutoff_s if arrival_cutoff_s is None else arrival_cutoff_s
        if not (_is_strict_finite_real(cutoff_s) and _is_strict_finite_real(arrival_cutoff)):
            raise ValueError("observation prefix cutoffs must be finite real numbers")
        return float(cutoff_s), float(arrival_cutoff)

    def _scientific_prefix_records(
        self, cutoff_s: float, *, arrival_cutoff_s: float | None = None,
    ) -> Iterator[tuple[float, InputEvent]]:
        cutoff, arrival_cutoff = self._prefix_cutoffs(cutoff_s, arrival_cutoff_s)
        for key, (event, arrived) in self._seen.items():
            if key[1] in SCIENTIFIC_CHANNELS and event.available_time_s <= cutoff and arrived <= arrival_cutoff:
                yield arrived, event

    def _new_scientific_records(self, freeze_s: float, review_s: float) -> Iterator[tuple[str, InputEvent]]:
        """Yield first-seen observations received since freeze, newest arrivals first."""
        for (_, channel, _), (event, arrived) in reversed(self._seen.items()):
            if arrived <= freeze_s:
                break
            if channel in SCIENTIFIC_CHANNELS and arrived <= review_s and event.available_time_s <= review_s:
                yield channel, event

    def _prefix_conflicts(
        self, cutoff_s: float, arrival_cutoff_s: float | None,
    ) -> Iterator[tuple[tuple[str, str, int], InputEvent, InputEvent]]:
        cutoff, arrival_cutoff = self._prefix_cutoffs(cutoff_s, arrival_cutoff_s)
        for key, alternatives in self._conflicts.items():
            first, first_arrival = self._seen[key]
            if key[1] not in SCIENTIFIC_CHANNELS or first.available_time_s > cutoff or first_arrival > arrival_cutoff:
                continue
            for event, arrived in alternatives:
                if event.available_time_s <= cutoff and arrived <= arrival_cutoff:
                    yield key, first, event

    def canonical_prefix(self, cutoff_s: float, *, arrival_cutoff_s: float | None = None) -> dict[str, Any]:
        """Lossless scientific journal projection at the two inclusive causal cutoffs."""
        accepted, bad = [], []
        for _, event in self._scientific_prefix_records(cutoff_s, arrival_cutoff_s=arrival_cutoff_s):
            target = accepted if event.quality == "good" and math.isfinite(event.value) else bad
            target.append(_conversion_payload(event))
        conflicts = sorted(
            (key, _conversion_payload(first), _conversion_payload(alternative))
            for key, first, alternative in self._prefix_conflicts(cutoff_s, arrival_cutoff_s)
        )
        return {
            "schema_version": 2,
            "accepted": accepted,
            "bad": bad,
            "conflicts": [[first, alternative] for _, first, alternative in conflicts],
        }

    def canonical_prefix_digest(
        self, cutoff_s: float, *, arrival_cutoff_s: float | None = None,
    ) -> tuple[str, int, int, int]:
        prefix = self.canonical_prefix(cutoff_s, arrival_cutoff_s=arrival_cutoff_s)
        encoded = json.dumps(prefix, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return (
            hashlib.sha256(encoded).hexdigest(),
            len(prefix["accepted"]), len(prefix["bad"]), len(prefix["conflicts"]),
        )

    def relevant_conflicts(
        self,
        channels: Iterable[str],
        intervals: Iterable[tuple[float, float]],
        *,
        used_conv_ids: Iterable[tuple[str, str, int]] = (),
        cutoff_s: float,
        arrival_cutoff_s: float | None = None,
    ) -> tuple[tuple[InputEvent, InputEvent], ...]:
        """Conflicts on used conversions or with either aperture intersecting the support."""
        names = {_observation_channel(channel) for channel in channels}
        support = tuple(intervals)
        used = {(src, _observation_channel(ch), cid) for src, ch, cid in used_conv_ids}
        return tuple(
            (first, alternative)
            for key, first, alternative in self._prefix_conflicts(cutoff_s, arrival_cutoff_s)
            if key[1] in names and (
                key in used or any(
                    event.sample_time_s + 0.5 * event.aperture_s >= start
                    and event.sample_time_s - 0.5 * event.aperture_s <= end
                    for event in (first, alternative)
                    for start, end in support
                )
            )
        )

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
        return tuple((ch, t_s) for ch, t_s, _, _ in self._bad_event_records)

    @property
    def bad_event_records(self) -> tuple[tuple[str, float, float], ...]:
        """Full `(channel, sample_time_s, available_time_s)` records for rejected bad events."""
        return tuple((ch, ts, ta) for ch, ts, ta, _ in self._bad_event_records)

    def bad_events_as_of(self, now_s: float) -> tuple[tuple[str, float], ...]:
        """Return rejected `(channel, sample_time_s)` causally available by `available_time_s <= now_s`."""
        if not math.isfinite(now_s):
            raise ValueError(f"now_s must be finite, got {now_s}")
        cutoff = float(now_s)
        return tuple(
            (ch, t_s)
            for ch, t_s, t_avail, arrived in self._bad_event_records
            if t_avail <= cutoff and arrived <= cutoff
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
        channel = _observation_channel(channel)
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


# ---------------------------------------------------------------------------
# Fail-closed external actuator permission & dual-branch OFF witness contracts
# ---------------------------------------------------------------------------

DEFAULT_OFF_READBACK_TOL_W: float = 1e-3  # 1 mW metrological readback bound (matches ClosedLoop.lean)
DEFAULT_SIM_ZERO_POWER_TOL_W: float = 1e-6  # 1 uW simulator applied/branch array bound
DEFAULT_SETTLE_COLD_MAX_K: float = 20.0  # Cold-domain ceiling for initial base settlement


def _is_strict_finite_real(val: Any) -> bool:
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        return False
    if not isinstance(val, numbers.Real):
        return False
    return math.isfinite(float(val))


@dataclass(frozen=True)
class ExternalActuatorPermission:
    """Single fail-closed permission decision over public `PlantState` actuator status.

    Never relies on private attributes or wrapper internals.
    - `TRIP` / `tripped is True` (including inconsistent pairs) -> `latch_trip=True`,
      `heat_allowed=False`, `nominal_completion_allowed=False`.
    - `UNKNOWN` / `tripped is None` / invalid external mode (including raw `"HOLD"`,
      normalized to `"UNKNOWN"`) / non-bool `done` / non-finite clock -> `inhibit=True`,
      `heat_allowed=False`, `nominal_completion_allowed=False`.
    - Valid `("TRACK", False, done=True)` -> `heat_allowed=False`, `nominal_completion_allowed=True`.
    - Valid `("TRACK", False, done=False)` with finite `now_s` -> `heat_allowed=True`,
      `nominal_completion_allowed=True`.
    """

    heat_allowed: bool
    latch_trip: bool
    inhibit: bool
    nominal_completion_allowed: bool
    normalized_mode: PlantActuatorStatus
    reason: str | None = None


def validate_external_actuator_permission(state: Any) -> ExternalActuatorPermission:
    """Fail-closed validator for external actuator status prior to every control decision."""
    if state is None:
        return ExternalActuatorPermission(
            heat_allowed=False,
            latch_trip=False,
            inhibit=True,
            nominal_completion_allowed=False,
            normalized_mode="UNKNOWN",
            reason="live_plant_actuator_status_unknown",
        )

    mode_raw = getattr(state, "actuator_mode", None)
    tripped_raw = getattr(state, "tripped", None)
    done_raw = getattr(state, "done", None)
    now_raw = getattr(state, "now_s", None)

    is_trip_mode = type(mode_raw) is str and mode_raw == "TRIP"
    is_tripped_true = type(tripped_raw) is bool and tripped_raw is True
    if is_trip_mode or is_tripped_true:
        reason = (
            "live_plant_tripped"
            if (is_trip_mode and is_tripped_true)
            else "inconsistent_external_trip_status"
        )
        return ExternalActuatorPermission(
            heat_allowed=False,
            latch_trip=True,
            inhibit=False,
            nominal_completion_allowed=False,
            normalized_mode="TRIP",
            reason=reason,
        )

    is_track_mode = type(mode_raw) is str and mode_raw == "TRACK"
    is_tripped_false = type(tripped_raw) is bool and tripped_raw is False
    is_done_bool = type(done_raw) is bool
    now_ok = _is_strict_finite_real(now_raw)

    if not (is_track_mode and is_tripped_false and is_done_bool and now_ok):
        return ExternalActuatorPermission(
            heat_allowed=False,
            latch_trip=False,
            inhibit=True,
            nominal_completion_allowed=False,
            normalized_mode="UNKNOWN",
            reason="live_plant_actuator_status_unknown",
        )

    if done_raw is True:
        return ExternalActuatorPermission(
            heat_allowed=False,
            latch_trip=False,
            inhibit=False,
            nominal_completion_allowed=True,
            normalized_mode="TRACK",
            reason="live_plant_done",
        )

    return ExternalActuatorPermission(
        heat_allowed=True,
        latch_trip=False,
        inhibit=False,
        nominal_completion_allowed=True,
        normalized_mode="TRACK",
        reason=None,
    )


def normalize_branch_power_channel(channel: str) -> Literal["P_a", "P_b"] | None:
    """Normalize branch power measurement channel aliases to canonical `'P_a'` / `'P_b'`."""
    ch = str(channel).strip().lower()
    if ch in ("p_a", "pa", "power_a", "power_a_w", "branch_a_w", "smua_p"):
        return "P_a"
    if ch in ("p_b", "pb", "power_b", "power_b_w", "branch_b_w", "smub_p"):
        return "P_b"
    return None



def _readback_is_valid(event: InputEvent, expected_unit: str) -> bool:
    return (
        event.quality == "good"
        and math.isfinite(event.value)
        and event.sample_time_s + 0.5 * event.aperture_s <= event.available_time_s + 1e-9
        and event.unit == expected_unit
        and isinstance(event.unit, str)
        and bool(event.unit.strip())
        and isinstance(event.source_id, str)
        and bool(event.source_id.strip())
        and isinstance(event.calibration_id, str)
        and bool(event.calibration_id.strip())
    )


def _off_readback_exceeds_tol(event: InputEvent) -> bool:
    return abs(event.value) > DEFAULT_OFF_READBACK_TOL_W + 1e-12


def check_claim_eligibility(
    verified_at_freeze: bool,
    support: Mapping[str, Any],
    freeze_s: float,
    review_s: float,
    ledger: ObservationLedger | None,
    *,
    off_intervals: Iterable[tuple[float, float]] = (),
) -> Literal["ELIGIBLE", "UNVERIFIED", "CONFLICTING_CONVERSION", "POST_FREEZE_CONFLICT"]:
    """Recheck frozen support; apply the OFF bound only on declared zero-load intervals."""
    if (
        verified_at_freeze is not True
        or ledger is None
        or not (_is_strict_finite_real(freeze_s) and _is_strict_finite_real(review_s))
        or freeze_s > review_s
        or ledger.latest_ingest_s < review_s
    ):
        return "UNVERIFIED"
    channels, intervals = tuple(support.get("channels", ())), tuple(support.get("intervals", ()))
    used = tuple(support.get("used_conv_ids", ()))
    if not channels or not (intervals or used):
        return "UNVERIFIED"
    if ledger.relevant_conflicts(channels, intervals, used_conv_ids=used, cutoff_s=freeze_s):
        return "CONFLICTING_CONVERSION"
    if ledger.relevant_conflicts(channels, intervals, used_conv_ids=used, cutoff_s=review_s):
        return "POST_FREEZE_CONFLICT"
    if review_s > freeze_s:
        names = {_observation_channel(channel) for channel in channels}
        off_support = tuple(off_intervals)
        for channel, event in ledger._new_scientific_records(freeze_s, review_s):
            ts = event.sample_time_s
            if channel not in names or not any(start <= ts <= end for start, end in intervals):
                continue
            is_power = channel in OFF_READBACK_CHANNELS
            is_temperature = channel in ACTIVE_TEMPERATURE_CHANNELS
            unit = "W" if is_power else "K" if is_temperature else event.unit
            if not _readback_is_valid(event, unit) or (is_temperature and event.value <= 0.0):
                return "POST_FREEZE_CONFLICT"
            if is_power and any(start <= ts <= end for start, end in off_support) and (
                event.value < 0.0 or _off_readback_exceeds_tol(event)
            ):
                return "POST_FREEZE_CONFLICT"
    return "ELIGIBLE"


@dataclass(frozen=True)
class DualBranchOffWitness:
    """Independent A/B conversions supporting continuous OFF in the simulator."""

    branch_a: tuple[InputEvent, ...]
    branch_b: tuple[InputEvent, ...]
    reason_a: str | None
    reason_b: str | None

    @property
    def branch_a_confirmed(self) -> bool:
        return self.reason_a is None

    @property
    def branch_b_confirmed(self) -> bool:
        return self.reason_b is None

    @property
    def confirmed(self) -> bool:
        return self.branch_a_confirmed and self.branch_b_confirmed

    @property
    def reason(self) -> str:
        return self.reason_a or self.reason_b or "dual_branch_off_confirmed"


def verify_dual_branch_off(
    ledger: ObservationLedger,
    *,
    t_off_s: float,
    t_end_s: float,
    max_gap_s: float,
    block_s: float | None = None,
    require_continuous: bool = True,
    block_end_s: float | None = None,
) -> DualBranchOffWitness:
    """Check branch readbacks over the command-OFF interval with causal availability.

    The simulator's applied-power arrays have a separate, tighter threshold.
    Two trailing settlement blocks each require ten distinct readings per branch.
    """
    if not (
        all(_is_strict_finite_real(x) for x in (t_off_s, t_end_s, max_gap_s))
        and t_end_s >= t_off_s
        and max_gap_s > 0.0
    ):
        return DualBranchOffWitness((), (), "invalid_off_witness_bounds", "invalid_off_witness_bounds")

    eps = 1e-9
    branches: dict[str, list[InputEvent]] = {"P_a": [], "P_b": []}
    bad_channels = {
        normalize_branch_power_channel(channel)
        for channel, ts in ledger.bad_events_as_of(t_end_s)
        if t_off_s - eps <= ts <= t_end_s + eps
    }
    conflicted_channels = {
        _observation_channel(first.channel)
        for first, _ in ledger.relevant_conflicts(
            branches, ((t_off_s - eps, t_end_s + eps),), cutoff_s=t_end_s,
        )
    }
    historical_cutoff = ledger.latest_ingest_s > t_end_s
    # InputEvent allows up to 1 ps of roundoff between sample and availability.
    for event in ledger._events_available_from(t_off_s - eps - 1e-12):
        ts, ta, aperture = event.sample_time_s, event.available_time_s, event.aperture_s
        if ts - 0.5 * aperture < t_off_s - eps or ta > t_end_s:
            continue
        channel = normalize_branch_power_channel(event.channel)
        if channel is None or (
            historical_cutoff and ledger._seen[(event.source_id, channel, event.conversion_id)][1] > t_end_s
        ):
            continue
        if not _readback_is_valid(event, "W"):
            bad_channels.add(channel)
        else:
            branches[channel].append(event)

    def branch_reason(channel: str, events: tuple[InputEvent, ...]) -> str | None:
        if channel in conflicted_channels:
            return f"conflicting_branch_power_event_in_zero_load:{channel}"
        if channel in bad_channels:
            return f"bad_branch_power_event_in_zero_load:{channel}"
        if not events:
            return f"missing_branch_off_measurements:{channel}"
        if any(_off_readback_exceeds_tol(event) for event in events):
            return f"branch_off_readback_exceeds_tol:{channel}"
        if not require_continuous:
            if t_end_s - events[-1].sample_time_s > max_gap_s + eps:
                return f"stale_branch_off_measurement:{channel}"
            return None

        def has_gap(start: float, times: list[float], end: float) -> bool:
            edges = [start, *times, end]
            return any(b - a > max_gap_s + eps for a, b in pairwise(edges))

        # Alias names and repeated timestamps cannot manufacture independent conversions.
        seen_ids: set[tuple[str, int]] = set()
        times: list[float] = []
        for event in events:
            key = (event.source_id, event.conversion_id)
            if key not in seen_ids and (not times or event.sample_time_s > times[-1] + eps):
                times.append(event.sample_time_s)
            seen_ids.add(key)
        if has_gap(t_off_s, times, t_end_s):
            return f"branch_off_measurement_gap:{channel}"
        if block_s is not None:
            end = t_end_s if block_end_s is None else block_end_s
            mid = end - block_s
            start = mid - block_s
            first = [t for t in times if start - eps <= t < mid - eps]
            second = [t for t in times if mid - eps <= t <= end + eps]
            if min(len(first), len(second)) < 10:
                return f"branch_off_block_sparsity:{channel}"
            if has_gap(start, first, mid) or has_gap(mid, second, end):
                return f"branch_off_block_gap:{channel}"
        return None

    a, b = (tuple(sorted(branches[channel], key=lambda event: event.sample_time_s)) for channel in branches)
    return DualBranchOffWitness(a, b, branch_reason("P_a", a), branch_reason("P_b", b))
