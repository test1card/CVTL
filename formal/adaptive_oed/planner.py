"""M4 — Strictly Continuous 6-Phase Adaptive Bayesian OED2 Controller (`Oed2Planner` / `B3_oed2`)
and Zero-Leakage Posterior-Frozen Ablation (`B3FrozenPlanner` / `B3_frozen`).

Implements the full 6-phase Stage 2C lifecycle state machine (`LifecyclePhase`) with
orthogonal latched hardware safety (`ActuatorMode = "TRACK" | "TRIP"`):
    PRE_ENGAGE
      -> ACTIVE_CONTINUOUS_HEATING
      -> TERMINAL_RAMP_DOWN
      -> ZERO_LOAD_COOLDOWN_SETTLE
      -> BASE_SETTLED
      -> RUN_COMPLETE

Key invariants:
- Reaching `target_sd`, `diminishing_returns`, or passing `4.5 K` is a refinement diagnostic
  ONLY and NEVER terminates the physical pass while `P > 0`.
- Engagement supports `"causal_cooling_onset"` (sustained negative cooling slope across
  distinct `T2` conversions + positive safe headroom at reconciled `WORST_HEATER_CONTACT = 0.35 W/K`)
  and legacy `"190K"`, followed by a C^1 cosine ramp over `smooth_engage_s = 30.0 s`.
- Active heating uses a curvature-limited smooth power tracker (`|d^2P/dt^2| <= 0.05 W/s^2`),
  warm dwell hysteresis (`10 s`, released immediately for cold braking `<= 22 K` and safety),
  optional continuous load-fraction mode (`use_continuous_alpha`), and per-conversion cold
  replanning (`T2 <= 18 K`).
- Causal terminal Hermite ramp-down (`P(u) = P_start * (1-u)^2 * (1+2u)`, `R in (120, 240, 320) s`)
  is strictly monotonically nonincreasing to `0.0 W` on BOTH branches A/B (honoring
  `allocate_ab_equal_current`'s `3 uW` cutoff with zero reactivation).
- Zero-load cooldown enters `ZERO_LOAD_COOLDOWN_SETTLE` ONLY after confirmed `P_a == 0` AND
  `P_b == 0`, tracks disjoint cycle-averaged `T2` blocks with correlated-noise 95% drift upper
  bound (`<= 5 mK`) and environmental displacement upper bound (`<= 5 mK`), and freezes
  `SettlementWitness` (`T_min_initial ± sd`) before emitting `RUN_COMPLETE`.
- `B3FrozenPlanner` freezes design belief/posterior across ALL heating decisions (menu scoring,
  inner cold braking, and terminal ramp onset/duration) while sharing live state feedback,
  live M2 estimation, window selection, safety guards, and terminal settlement.
- `transfer_belief_for_repeat(..., same_calibration=True)` preserves SPD and avoids inflating
  the shared Watt-reference `ln_power_gain` on repeated passes under the same calibration.

Strict anti-leakage boundary: uses ONLY `PlantState`, `InputEvent`, and `ObservationLedger`;
never imports or accesses `TruthReference`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .clock_witness import (
    DEFAULT_DEFER_BUDGET_FRAC,
    RecordedClock,
    build_tick_clock_witness,
    compute_clock_config_digest,
    compute_tick_publication_digest,
)
from .contracts import (
    DEFAULT_SETTLE_COLD_MAX_K,
    DEFAULT_SIM_ZERO_POWER_TOL_W,
    ActionMode,
    ActuatorMode,
    BeliefSnapshot,
    ControlAction,
    ControllerProtocol,
    InputEvent,
    LifecyclePhase,
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
    StoppingDecision,
    WindowDecision,
    _observation_channel,
    validate_external_actuator_permission,
    verify_dual_branch_off,
)
from .inference import (
    IDX_B0,
    IDX_BG_FIX_FRAC,
    IDX_CONTACT_EXP,
    IDX_CP_SCALE,
    IDX_LN_G20,
    IDX_LN_HEATER_G,
    IDX_LN_POWER_GAIN,
    IDX_LN_RAD,
    IDX_STAGE2_MASS,
    N_ASSEMBLY_PARAMS,
    SIGMA_SB,
    NoiseModelConfig,
    PredictedGain,
    PriorSpec,
    SequentialBayesianEstimator,
    build_prior_from_assembly,
    copper_cp_j_per_kg_k,
    predict_information_gain,
    q2_basis_weights,
    resolve_fixture_cu_masses,
    ss304_cp_j_per_kg_k,
    validate_t_grid_k,
)
from .physics import T_MIN_K
from .windows import WindowPhysicsConfig, select_window

# Worst-case heater-to-fixture contact conductance [W/K] reconciled with stress_02 / stress_06
WORST_HEATER_CONTACT_W_PER_K: float = 0.35
HEATER_THERMAL_MARGIN_K: float = 5.0
WARM_HEATER_GUARD_THRESHOLD_K: float = 220.0
HEATER_TRIP_MARGIN_K: float = 3.0
ALLOCATE_AB_CUTOFF_W: float = 3.5e-6

DecisionKind = Literal[
    "replan",
    "hold",
    "fallback",
    "terminal_ramp",
    "zero_load_settle",
    "trip",
]


@dataclass(frozen=True)
class PlannerConfig:
    """Tunable OED2 planner parameters (kept cleanly separate from hidden truth)."""

    decision_period_s: float = 5.0
    deadline_ms: float = 180.0
    plan_horizon_s: float = 120.0
    lambda_time_w_per_hr: float = 0.06  # time weight [W/hr] in J(a) = R(a) + lambda * T
    min_gain_w_per_hr: float = 0.025  # diminishing-returns diagnostic threshold [W/hr]
    switch_penalty_w: float = 0.004  # mild hysteresis against menu chattering
    target_coverage_frac: float = 0.90
    diminishing_coverage_frac: float = 0.85
    min_unique_conversions: int = 10
    require_cold_end: bool = True
    require_warm_end: bool = True
    # Smooth engagement parameters
    engagement_mode: Literal["190K", "causal_cooling_onset"] = "causal_cooling_onset"
    t_engage_k: float = 190.0
    engage_min_time_s: float = 6.0
    engage_drop_k: float = 0.35
    smooth_engage_s: float = 30.0
    # Curvature-limited smooth power tracker & dwell hysteresis
    planner_max_slew_w_per_s: float = 1.0  # smooth ramp ceiling (< 1.5 W/tick even at dt=1 s)
    max_power_accel_w_per_s2: float = 0.05  # curvature limit in warm/mid descent [W/s^2]
    min_warm_dwell_s: float = 15.0  # dwell hysteresis above 22 K (released for cold braking & safety)
    use_continuous_alpha: bool = False  # nested ablation: menu+tracker (False) vs alpha*N_hat (True)
    continuous_alpha_grid: tuple[float, ...] = (0.14, 0.28, 0.42, 0.56, 0.70)
    # Continuous load-modulation targets & cold-end responsiveness
    fast_smooth_fraction: float = 0.16
    slow_smooth_fraction: float = 0.55
    cold_brake_entry_k: float = 24.0
    cold_replan_t2_k: float = 18.0
    cold_no_reversal_max_factor: float = 0.97
    no_reversal_safety_factor: float = 0.85
    no_reversal_sigma_mult: float = 1.0
    virtual_body_mass_kg: float = 0.55
    virtual_body_c_min_j_per_k: float = 18.0
    virtual_body_bridge_w_per_k: float = 1.6
    # Causal terminal Hermite ramp-down & zero-load base settlement
    terminal_ramp_entry_t2_k: float = 12.0
    terminal_ramp_durations_s: tuple[float, ...] = (120.0, 240.0, 320.0)
    # Power-aware braking veto before terminal ramp onset (P1 V3_band_4p8_0p90_nowindup)
    terminal_ramp_veto_mode: Literal["current_planner", "current_planner_veto_off"] = "current_planner"
    terminal_ramp_veto_t_guard_k: float = 4.8
    terminal_ramp_veto_v_guard_k_per_s: float = 0.10
    terminal_ramp_veto_power_frac: float = 0.90
    terminal_ramp_veto_horizon_margin_s: float = 30.0
    settle_block_s: float = 60.0
    settle_drift_tol_k: float = 0.005
    settle_env_tol_k: float = 0.005
    planning_settle_reserve_s: float = 1200.0
    max_settle_s: float = 1200.0
    # Backwards-compatible legacy aliases
    cold_shelf_max_t2_k: float = 14.0
    slow_brake_fraction: float = 0.55
    step_down_fraction: float = 0.25
    cold_shelf_fraction: float = 0.72
    max_slew_bypass_on_stop: bool = False

    def __post_init__(self) -> None:
        if self.terminal_ramp_veto_mode not in ("current_planner", "current_planner_veto_off"):
            raise ValueError(f"unknown terminal ramp veto mode: {self.terminal_ramp_veto_mode!r}")
        for fname in ("planning_settle_reserve_s", "max_settle_s"):
            val = getattr(self, fname)
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(
                    f"{fname} must be a finite non-negative number, got {val!r}"
                )
            object.__setattr__(self, fname, float(val))


@dataclass(frozen=True)
class GuardResult:
    """Output of hard physical safety guards on a candidate heater power."""

    power_w: float
    no_reversal_capped: bool
    heater_guard_capped: bool
    slew_capped: bool
    envelope_capped: bool
    reason: str
    actuator_mode: ActuatorMode = "TRACK"


@dataclass(frozen=True)
class _MenuCandidateEval:
    menu_id: str
    mode: ActionMode
    target_power_w: float
    horizon_mean_power_w: float
    guard: GuardResult
    window_decision: WindowDecision
    gain: PredictedGain
    objective_j: float
    marginal_gain_w_per_hr: float


def continuous_domain_coverage_frac(
    t_grid_k: Sequence[float],
    visited_mask: Sequence[bool],
) -> float:
    """Continuous log-temperature domain coverage fraction across `[log(T_min), log(T_max)]`."""
    n = len(t_grid_k)
    if n == 0 or len(visited_mask) != n:
        return 0.0
    if n == 1:
        return 1.0 if visited_mask[0] else 0.0
    log_t = [math.log(max(float(t), 1e-6)) for t in t_grid_k]
    total_span = log_t[-1] - log_t[0]
    if total_span <= 1e-12:
        return float(sum(1 for v in visited_mask if v)) / float(n)
    covered = 0.0
    for i in range(n - 1):
        seg = log_t[i + 1] - log_t[i]
        v0 = bool(visited_mask[i])
        v1 = bool(visited_mask[i + 1])
        if v0 and v1:
            covered += seg
        elif v0 or v1:
            covered += 0.5 * seg
    return float(min(max(covered / total_span, 0.0), 1.0))


def _interp_q2_and_sd(
    temp_k: float,
    belief: BeliefSnapshot,
    posterior_cov: np.ndarray | None = None,
) -> tuple[float, float]:
    """Interpolate Q2(T) mean and exact SD = sqrt(phi^T Sigma_QQ phi) when covariance is given."""
    phi = q2_basis_weights(temp_k, belief.t_grid_k)
    n = len(belief.t_grid_k)
    q2_est = float(np.dot(phi, np.asarray(belief.q2_mean_w, dtype=np.float64)))
    if (
        posterior_cov is not None
        and posterior_cov.ndim == 2
        and posterior_cov.shape[0] >= n
        and posterior_cov.shape[1] >= n
    ):
        sig_qq = posterior_cov[:n, :n]
        var_q = float(phi @ (sig_qq @ phi))
        q2_sd = math.sqrt(max(var_q, 1e-16))
    else:
        q2_sd = float(np.dot(phi, np.asarray(belief.q2_sd_w, dtype=np.float64)))
    return q2_est, q2_sd


def _warm_heater_safe_cap_w(state: PlantState, config: PlantConfig) -> tuple[float, bool]:
    """Return `(p_heater_safe_w, is_trip)` using reconciled `WORST_HEATER_CONTACT_W_PER_K = 0.35`."""
    t_ref = (
        float(state.tf_top_latest_k)
        if state.tf_top_latest_k is not None and math.isfinite(state.tf_top_latest_k)
        else (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(config.t_init_k)
        )
    )
    t_h_est = (
        float(state.heater_temp_est_k)
        if state.heater_temp_est_k is not None and math.isfinite(state.heater_temp_est_k)
        else None
    )
    t2_cur = (
        float(state.t2_latest_k)
        if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
        else t_ref
    )

    is_trip = False
    p_heater_safe = math.inf
    if (
        t2_cur > WARM_HEATER_GUARD_THRESHOLD_K
        or t_ref > WARM_HEATER_GUARD_THRESHOLD_K
        or (t_h_est is not None and t_h_est > WARM_HEATER_GUARD_THRESHOLD_K)
    ):
        t_base = max(t_ref, t2_cur)
        if t_h_est is not None:
            implied_base = (
                t_h_est - max(state.last_applied_power_w, 0.0) / WORST_HEATER_CONTACT_W_PER_K
            )
            t_base = max(t_base, implied_base)
        headroom_k = max(0.0, config.t_heater_max_safe_k - HEATER_THERMAL_MARGIN_K - t_base)
        p_heater_safe = WORST_HEATER_CONTACT_W_PER_K * headroom_k
        if t_h_est is not None and t_h_est >= config.t_heater_max_safe_k - HEATER_TRIP_MARGIN_K:
            p_heater_safe = 0.0
            is_trip = True
    return p_heater_safe, is_trip


def _simulator_power_is_off(state: PlantState) -> bool:
    return all(
        math.isfinite(p) and abs(p) <= DEFAULT_SIM_ZERO_POWER_TOL_W
        for p in (state.power_a_w, state.power_b_w, state.last_applied_power_w)
    )


def apply_physical_guards(
    raw_power_w: float,
    state: PlantState,
    belief: BeliefSnapshot,
    config: PlantConfig,
    *,
    mode: ActionMode,
    dt_s: float,
    observed_cooling_rate_k_per_s: float = 0.0,
    no_reversal_safety_factor: float = 0.85,
    no_reversal_sigma_mult: float = 1.0,
    cold_no_reversal_max_factor: float = 0.97,
    posterior_cov: np.ndarray | None = None,
    ignore_slew: bool = False,
    latched_trip: bool = False,
) -> GuardResult:
    """Enforce hard safety (`TRACK`/`TRIP`), Keithley envelope, slew limits, and no-reversal cap.

    Strictly monotone in `raw_power_w` and fail-closed whenever any hard safety cap
    falls below `p_prev - slew_down * dt`.
    """
    reasons: list[str] = []
    p_req = float(raw_power_w) if math.isfinite(raw_power_w) else 0.0
    p_req = max(0.0, p_req)

    permission = validate_external_actuator_permission(state)
    if not permission.nominal_completion_allowed:
        return GuardResult(
            power_w=0.0,
            no_reversal_capped=False,
            heater_guard_capped=False,
            slew_capped=False,
            envelope_capped=False,
            reason=permission.reason or "external_status_inhibit",
            actuator_mode="TRIP",
        )

    # 1. Hard actuator envelope
    p_env = max(0.0, float(config.p_max_w))

    # 2. Unconditional hard warm heater cartridge thermal cap & TRIP
    p_heater_safe, thermal_trip = _warm_heater_safe_cap_w(state, config)
    is_trip = bool(latched_trip or thermal_trip)
    if is_trip:
        return GuardResult(
            power_w=0.0,
            no_reversal_capped=False,
            heater_guard_capped=True,
            slew_capped=False,
            envelope_capped=p_req > p_env + 1e-12,
            reason="heater_thermal_trip+warm_heater_guard",
            actuator_mode="TRIP",
        )

    if not permission.heat_allowed:
        return GuardResult(
            power_w=0.0, no_reversal_capped=False, heater_guard_capped=False,
            slew_capped=False, envelope_capped=False, reason="live_plant_done", actuator_mode="TRACK",
        )

    t2_cur = (
        float(state.t2_latest_k)
        if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
        else float(config.t_init_k)
    )

    # 3. Descent no-reversal upper cap
    q2_est, q2_sd = _interp_q2_and_sd(t2_cur, belief, posterior_cov=posterior_cov)
    bg_pos = max(float(belief.background_mean_w), 0.0)
    n_est = max(0.0, q2_est - bg_pos)
    q2_lower_bound = max(0.0, q2_est - no_reversal_sigma_mult * q2_sd - bg_pos)
    conservative_no_rev = max(0.0, no_reversal_safety_factor * q2_lower_bound)

    if t2_cur <= 22.0 and observed_cooling_rate_k_per_s > 0.002:
        cool_blend = min(max((observed_cooling_rate_k_per_s - 0.002) / 0.015, 0.0), 1.0)
        cold_pred_cap = max(0.0, min(cold_no_reversal_max_factor, 0.985) * n_est)
        no_rev_limit = max(
            conservative_no_rev,
            (1.0 - cool_blend) * conservative_no_rev + cool_blend * cold_pred_cap,
        )
    else:
        no_rev_limit = conservative_no_rev

    dt_eff = max(float(dt_s), 1e-3)
    p_prev = max(0.0, float(state.last_applied_power_w))
    p_slew_lo_ref = max(0.0, p_prev - config.slew_down_w_per_s * dt_eff)

    reversal_cap = math.inf
    if observed_cooling_rate_k_per_s < -0.001 and mode not in ("terminal_ramp", "zero_load_settle", "stop"):
        p_rev_floor = 0.05 if (p_prev >= 0.05 and t2_cur > 3.15 and n_est > 0.15) else 0.0
        p_rev_slew = max(p_rev_floor, p_prev - 0.5 * config.slew_down_w_per_s * max(dt_eff, 0.2))
        if p_prev <= 3.5 and t2_cur <= 12.0:
            reversal_cap = max(p_rev_floor, min(p_rev_slew, max(p_rev_floor, p_prev - 0.8 * dt_eff)))
        else:
            reversal_cap = max(p_rev_floor, min(p_rev_slew, max(p_slew_lo_ref, conservative_no_rev * 0.5)))
    elif observed_cooling_rate_k_per_s < -0.001 and mode == "terminal_ramp":
        # Inside terminal ramp-down, monotonically pull downward toward 0 W on warming reversal
        reversal_cap = max(0.0, p_prev - 0.5 * config.slew_down_w_per_s * max(dt_eff, 0.2))

    p_no_rev_eff = min(no_rev_limit, reversal_cap)

    # Hard physical safety ceiling: NEVER exceeded regardless of slew_down or raw_power_w!
    p_hard_upper = max(0.0, min(p_env, p_heater_safe, p_no_rev_eff))

    # 4. Slew corridor strictly intersected with [0, p_hard_upper].
    #    NEVER silently lower p_lo below p_slew_lo to hide an empty admissible TRACK corridor:
    #    if [p_lo, p_hi] is empty (p_lo > p_hi), fail closed and latch TRIP (0.0 W).
    if ignore_slew:
        p_lo = 0.0
        p_hi = p_hard_upper
    else:
        p_slew_hi = p_prev + config.slew_up_w_per_s * dt_eff
        p_slew_lo = p_slew_lo_ref
        p_lo = p_slew_lo
        p_hi = min(p_slew_hi, p_hard_upper)
        if p_lo > p_hi + 1e-12:
            empty_reasons: list[str] = ["empty_admissible_corridor_trip"]
            env_cap = (p_req > p_env + 1e-12) or (p_env < p_slew_lo - 1e-12)
            htr_cap = (p_req > p_heater_safe + 1e-12) or (p_heater_safe < p_slew_lo - 1e-12)
            nrv_cap = (p_req > p_no_rev_eff + 1e-12) or (p_no_rev_eff < p_slew_lo - 1e-12)
            if env_cap:
                empty_reasons.append("keithley_p_max")
            if htr_cap:
                empty_reasons.append("warm_heater_guard")
            if nrv_cap:
                empty_reasons.append(
                    "active_reversal_clamp" if reversal_cap <= no_rev_limit else "no_reversal_q2_lower_bound"
                )
            return GuardResult(
                power_w=0.0,
                no_reversal_capped=nrv_cap,
                heater_guard_capped=htr_cap,
                slew_capped=False,
                envelope_capped=env_cap,
                reason="+".join(empty_reasons),
                actuator_mode="TRIP",
            )

    p = float(min(max(p_req, p_lo), p_hi))

    # Diagnostic cap flags
    slew_lo_unclamped = max(0.0, p_prev - config.slew_down_w_per_s * dt_eff)
    envelope_capped = p_req > p_env + 1e-12
    heater_capped = (p_req > p_heater_safe + 1e-12) or (
        not ignore_slew and p_heater_safe < slew_lo_unclamped - 1e-12
    )
    no_reversal_capped = (p_req > p_no_rev_eff + 1e-12) or (
        not ignore_slew and p_no_rev_eff < slew_lo_unclamped - 1e-12
    )
    slew_capped = (not ignore_slew) and (
        (p < min(p_req, p_hard_upper) - 1e-12) or (p > p_req + 1e-12)
    )

    if envelope_capped:
        reasons.append("keithley_p_max")
    if heater_capped:
        reasons.append("warm_heater_guard")
    if no_reversal_capped:
        reasons.append(
            "active_reversal_clamp" if reversal_cap <= no_rev_limit else "no_reversal_q2_lower_bound"
        )
    if slew_capped:
        reasons.append("slew_up_limit" if p < p_req else "slew_down_limit")

    return GuardResult(
        power_w=p,
        no_reversal_capped=no_reversal_capped,
        heater_guard_capped=heater_capped,
        slew_capped=slew_capped,
        envelope_capped=envelope_capped,
        reason="+".join(reasons) if reasons else "admissible",
        actuator_mode="TRACK",
    )


def evaluate_stopping_rule(
    *,
    state: PlantState,
    belief: BeliefSnapshot,
    config: PlantConfig,
    planner_cfg: PlannerConfig,
    best_marginal_gain_w_per_hr: float | None,
    has_improving_action: bool,
    observed_cooling_rate_k_per_s: float = 0.0,
) -> StoppingDecision:
    """Unified verified refinement & stopping rule separating `target_reached`, `diminishing_returns`, `incomplete`."""
    coverage_frac = continuous_domain_coverage_frac(belief.t_grid_k, belief.visited_mask)

    all_sds = [float(sd) for sd in belief.q2_sd_w]
    achieved_max_sd = max(all_sds) if all_sds else math.inf
    achieved_rms_sd = (
        float(math.sqrt(sum(s * s for s in all_sds) / len(all_sds)))
        if all_sds
        else math.inf
    )

    cold_visited = bool(belief.visited_mask[0]) if belief.visited_mask else False
    warm_visited = bool(belief.visited_mask[-1]) if belief.visited_mask else False
    extremes_ok = (cold_visited or not planner_cfg.require_cold_end) and (
        warm_visited or not planner_cfg.require_warm_end
    )

    # 1. Verified Q2 certification (`target_reached`)
    if (
        belief.unique_conversions >= planner_cfg.min_unique_conversions
        and coverage_frac >= planner_cfg.target_coverage_frac
        and extremes_ok
        and achieved_max_sd <= config.target_sd_w
        and not belief.miscalibration_flag
    ):
        return StoppingDecision(
            status="target_reached",
            reason=(
                f"q2_certified:cov={coverage_frac:.2f}>={planner_cfg.target_coverage_frac:.2f}_"
                f"extremes_ok_max_sd={achieved_max_sd:.4f}W<={config.target_sd_w:.4f}W"
            ),
            achieved_max_sd_w=achieved_max_sd,
            achieved_rms_sd_w=achieved_rms_sd,
            target_sd_w=config.target_sd_w,
            domain_coverage_frac=coverage_frac,
            marginal_gain_w_per_hr=best_marginal_gain_w_per_hr,
        )

    # 2. Explicit `incomplete`: horizon exhausted or plant done
    if state.done or state.now_s >= config.max_horizon_s - config.dt_control_s:
        reason = (
            "horizon_reached_miscalibrated"
            if belief.miscalibration_flag
            else f"horizon_reached_cov={coverage_frac:.2f}_max_sd={achieved_max_sd:.4f}W"
        )
        return StoppingDecision(
            status="incomplete",
            reason=reason,
            achieved_max_sd_w=achieved_max_sd,
            achieved_rms_sd_w=achieved_rms_sd,
            target_sd_w=config.target_sd_w,
            domain_coverage_frac=coverage_frac,
            marginal_gain_w_per_hr=best_marginal_gain_w_per_hr,
        )

    t2_cur = state.t2_latest_k
    at_cold_base = (
        t2_cur is not None
        and math.isfinite(t2_cur)
        and t2_cur <= config.t_domain_min_k + 0.5
        and abs(observed_cooling_rate_k_per_s) <= 0.004
        and state.now_s > 180.0
    )

    # 3. `diminishing_returns`
    if (
        not belief.miscalibration_flag
        and coverage_frac >= planner_cfg.diminishing_coverage_frac
        and (cold_visited or at_cold_base)
        and best_marginal_gain_w_per_hr is not None
        and best_marginal_gain_w_per_hr < planner_cfg.min_gain_w_per_hr
    ):
        return StoppingDecision(
            status="diminishing_returns",
            reason=(
                f"run_stop_diminishing_returns:cov={coverage_frac:.2f}_"
                f"best_gain={best_marginal_gain_w_per_hr:.4f}W/hr"
                f"<min_gain={planner_cfg.min_gain_w_per_hr:.4f}W/hr"
            ),
            achieved_max_sd_w=achieved_max_sd,
            achieved_rms_sd_w=achieved_rms_sd,
            target_sd_w=config.target_sd_w,
            domain_coverage_frac=coverage_frac,
            marginal_gain_w_per_hr=best_marginal_gain_w_per_hr,
        )

    # 4. Miscalibrated cold-end stall or no improving action -> explicit `incomplete`
    if (
        belief.miscalibration_flag
        and at_cold_base
        and best_marginal_gain_w_per_hr is not None
        and best_marginal_gain_w_per_hr < planner_cfg.min_gain_w_per_hr
    ):
        return StoppingDecision(
            status="incomplete",
            reason=(
                f"miscalibrated_cold_base_stall:cov={coverage_frac:.2f}_"
                f"nis={belief.nis_chi2:.2f}_max_sd={achieved_max_sd:.4f}W"
            ),
            achieved_max_sd_w=achieved_max_sd,
            achieved_rms_sd_w=achieved_rms_sd,
            target_sd_w=config.target_sd_w,
            domain_coverage_frac=coverage_frac,
            marginal_gain_w_per_hr=best_marginal_gain_w_per_hr,
        )

    if not has_improving_action and state.now_s > 60.0:
        return StoppingDecision(
            status="incomplete",
            reason=(
                "miscalibrated_no_improving_action"
                if belief.miscalibration_flag
                else f"no_admissible_improving_action_cov={coverage_frac:.2f}"
            ),
            achieved_max_sd_w=achieved_max_sd,
            achieved_rms_sd_w=achieved_rms_sd,
            target_sd_w=config.target_sd_w,
            domain_coverage_frac=coverage_frac,
            marginal_gain_w_per_hr=best_marginal_gain_w_per_hr,
        )

    return StoppingDecision(
        status="continue",
        reason=f"cov={coverage_frac:.2f}_max_sd={achieved_max_sd:.4f}W",
        achieved_max_sd_w=achieved_max_sd,
        achieved_rms_sd_w=achieved_rms_sd,
        target_sd_w=config.target_sd_w,
        domain_coverage_frac=coverage_frac,
        marginal_gain_w_per_hr=best_marginal_gain_w_per_hr,
    )


def transfer_belief_for_repeat(
    belief: BeliefSnapshot,
    posterior_cov: np.ndarray,
    prior: PriorSpec,
    *,
    mode: Literal["same_mount", "remount"] = "same_mount",
    history_inflation: float = 1.15,
    same_calibration: bool = True,
) -> PriorSpec:
    """Construct a strictly SPD prior for a repeat cooldown pass (`RepeatPass.lean` compliant).

    Modes:
    - `same_mount`: retains `Q2(T)` and all assembly posteriors with variance inflation
      `history_inflation**2 >= 1.0`. When `same_calibration=True` (default), the shared
      Watt-reference `ln_power_gain` is NOT inflated (scale factor `1.0`) so repeated
      no-data transfers never artificially grow calibration uncertainty.
    - `remount`: retains shared physical parameters (`Q2(T)`, `cu_cp_scale`, `stage2_mass_cu_kg`,
      `ln_cu_k_scale`, `cu_rrr`, `ln_power_gain`) with `same_calibration` gain protection, while
      resetting mount-specific parameters (`ln_contact_g20`, `contact_exp`, `ln_heater_contact`,
      `background_b0_w`, `bg_fix_frac`, `ln_rad_eps_a`) back to fresh prior means & variances
      with zero cross-covariance to retained parameters.
    """
    if mode not in ("same_mount", "remount"):
        raise ValueError(f"Unsupported repeat transfer mode: {mode!r}")
    if not math.isfinite(history_inflation) or history_inflation < 1.0:
        raise ValueError(f"history_inflation must be finite and >= 1.0, got {history_inflation}")

    dim = prior.dim
    n = prior.n_knots
    cov_arr = np.asarray(posterior_cov, dtype=np.float64)
    if cov_arr.shape != (dim, dim) or not np.all(np.isfinite(cov_arr)):
        raise ValueError(f"posterior_cov must be finite with shape ({dim}, {dim})")
    if len(belief.q2_mean_w) != n:
        raise ValueError(f"belief.q2_mean_w length {len(belief.q2_mean_w)} != prior.n_knots {n}")

    mean_post = prior.mean.copy()
    mean_post[:n] = np.asarray(belief.q2_mean_w, dtype=np.float64)
    if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS:
        mean_post[n:] = np.asarray(belief.param_post_mean, dtype=np.float64)
    else:
        mean_post[n + IDX_B0] = float(belief.background_mean_w)

    # Symmetrize & project posterior covariance onto strict SPD cone
    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    eigvals = np.maximum(eigvals, 1e-12)
    cov_spd = (eigvecs * eigvals) @ eigvecs.T
    cov_spd = 0.5 * (cov_spd + cov_spd.T)

    # Per-parameter congruence scaling D @ Sigma @ D preserves strict SPD and exact correlations
    scales = np.full(dim, float(history_inflation), dtype=np.float64)
    if same_calibration and (n + IDX_LN_POWER_GAIN) < dim:
        scales[n + IDX_LN_POWER_GAIN] = 1.0
    cov_infl = (scales[:, None] * cov_spd) * scales[None, :]

    if mode == "same_mount":
        mean_new = mean_post.copy()
        cov_new = cov_infl
    else:
        mount_offsets = (
            IDX_LN_G20,
            IDX_CONTACT_EXP,
            IDX_LN_HEATER_G,
            IDX_B0,
            IDX_BG_FIX_FRAC,
            IDX_LN_RAD,
        )
        reset_idx = [n + j for j in mount_offsets]
        reset_set = set(reset_idx)
        keep_idx = [i for i in range(dim) if i not in reset_set]

        mean_new = prior.mean.copy()
        mean_new[keep_idx] = mean_post[keep_idx]

        cov_new = np.zeros((dim, dim), dtype=np.float64)
        cov_new[np.ix_(keep_idx, keep_idx)] = cov_infl[np.ix_(keep_idx, keep_idx)]
        cov_new[np.ix_(reset_idx, reset_idx)] = prior.cov[np.ix_(reset_idx, reset_idx)]

    cov_new = 0.5 * (cov_new + cov_new.T)
    l_chol = np.linalg.cholesky(cov_new)
    inv_l = solve_triangular(l_chol, np.eye(dim, dtype=np.float64), lower=True)
    _, r_prior = np.linalg.qr(inv_l, mode="reduced")
    signs = np.where(np.diag(r_prior) >= 0.0, 1.0, -1.0)
    r_prior = signs[:, None] * r_prior

    return PriorSpec(
        t_grid_k=prior.t_grid_k,
        mean=mean_new,
        cov=cov_new,
        R_prior=r_prior,
        q2_prior_sd=np.sqrt(np.maximum(np.diag(cov_new[:n, :n]), 1e-16)),
        gp_lengthscale_log_t=prior.gp_lengthscale_log_t,
        assembly_prior=prior.assembly_prior,
    )


def _hermite_ramp_power_w(p_start_w: float, elapsed_s: float, duration_s: float) -> float:
    """Smooth C^1 monotonic cubic Hermite ramp `P_start * (1 - u)^2 * (1 + 2u)` down to 0 W."""
    dur = max(float(duration_s), 1e-3)
    u = min(max(float(elapsed_s) / dur, 0.0), 1.0)
    if u >= 1.0 - 1e-9:
        return 0.0
    p = max(0.0, float(p_start_w)) * ((1.0 - u) ** 2) * (1.0 + 2.0 * u)
    return 0.0 if p < ALLOCATE_AB_CUTOFF_W else float(p)


def _check_block_density_and_gaps(
    samples: Sequence[tuple[float, float]],
    *,
    start_s: float,
    end_s: float,
    max_gap_s: float,
    min_samples: int = 10,
) -> tuple[bool, float, list[tuple[float, float]]]:
    """Verify a settlement block has >= `min_samples` unique finite points and bounded gaps.

    Checks leading endpoint (`first - start_s`), every consecutive interior gap
    (`t[i+1] - t[i]`), and trailing endpoint (`end_s - last`) against `max_gap_s`.
    """
    valid = sorted(
        ((float(ts), float(v)) for ts, v in samples if math.isfinite(ts) and math.isfinite(v)),
        key=lambda p: p[0],
    )
    # Deduplicate identical timestamps so repeated timestamps cannot inflate sample counts
    dedup: list[tuple[float, float]] = []
    for ts, v in valid:
        if not dedup or ts > dedup[-1][0] + 1e-12:
            dedup.append((ts, v))
    if len(dedup) < min_samples:
        return False, float(max(end_s - start_s, 0.0)), dedup

    max_obs_gap = max(dedup[0][0] - start_s, end_s - dedup[-1][0])
    for i in range(len(dedup) - 1):
        max_obs_gap = max(max_obs_gap, dedup[i + 1][0] - dedup[i][0])
    return bool(max_obs_gap <= max_gap_s + 1e-9), float(max_obs_gap), dedup


def _ou_block_diff_se_k(
    block_dur_s: float,
    b1_samples: Sequence[tuple[float, float]],
    b2_samples: Sequence[tuple[float, float]],
    ou_k: float,
    ou_tau_s: float,
    white_k: float,
) -> tuple[float, float]:
    """Return `(se_diff_k, se_mean_2b_k)` accounting for OU + white + cycle-averaged sub-block noise.

    Uses 10 s sub-chunk averages (~12 GM cycles) for empirical variance estimation so periodic
    1.2 Hz GM ripple (which averages out over >= 60 s blocks) does not spuriously inflate the
    drift SE, while genuinely preserving low-frequency OU and drift variance.
    """
    b = max(float(block_dur_s), 1.0)
    tau = max(float(ou_tau_s), 1e-3)
    x = b / tau
    var_ou_b = (ou_k**2) * (2.0 / x) * (1.0 - (1.0 - math.exp(-x)) / x)
    cov_ou_adj = (ou_k**2) * ((1.0 - math.exp(-x)) / x) ** 2
    var_ou_diff = max(0.0, 2.0 * (var_ou_b - cov_ou_adj))

    n1 = max(len(b1_samples), 1)
    n2 = max(len(b2_samples), 1)
    var_w_diff = (white_k**2) * (1.0 / n1 + 1.0 / n2)
    var_an_diff = var_ou_diff + var_w_diff

    def _subchunk_var_of_mean(samples: Sequence[tuple[float, float]]) -> float:
        if len(samples) < 6:
            return 0.0
        t0 = samples[0][0]
        chunks: dict[int, list[float]] = {}
        for ts, val in samples:
            cid = int((ts - t0) // 10.0)
            chunks.setdefault(cid, []).append(val)
        c_means = [float(np.mean(vs)) for vs in chunks.values() if vs]
        if len(c_means) < 3:
            return 0.0
        # Account for lag-1 autocorrelation across 10 s chunks (exp(-10 / tau))
        rho_c = math.exp(-10.0 / tau)
        s2_c = float(np.var(c_means, ddof=1))
        inflate = (1.0 + rho_c) / max(1.0 - rho_c, 0.1)
        return (s2_c / len(c_means)) * min(inflate, 4.0)

    var_emp_diff = _subchunk_var_of_mean(b1_samples) + _subchunk_var_of_mean(b2_samples)
    var_diff = max(var_an_diff, 0.5 * var_an_diff + 0.5 * min(var_emp_diff, 3.0 * var_an_diff + 1e-7))

    x2 = 2.0 * x
    var_ou_2b = (ou_k**2) * (2.0 / x2) * (1.0 - (1.0 - math.exp(-x2)) / x2)
    var_w_2b = (white_k**2) / max(n1 + n2, 1)
    se_mean_2b = math.sqrt(max(var_ou_2b + var_w_2b, 1e-12))
    return math.sqrt(max(var_diff, 1e-12)), se_mean_2b


class Oed2Planner(ControllerProtocol):
    """M4 Strictly Continuous 6-Phase Adaptive Bayesian OED2 Controller (`B3_oed2`)."""

    name: str = "B3_oed2"

    def __init__(
        self,
        *,
        planner_config: PlannerConfig | None = None,
        prior: PriorSpec | None = None,
        t_grid_k: Sequence[float] | None = None,
        noise_config: NoiseModelConfig | None = None,
        window_physics: WindowPhysicsConfig | None = None,
        clock_fn: Callable[[], float] | RecordedClock | None = None,
    ) -> None:
        validated_grid = None if t_grid_k is None else validate_t_grid_k(t_grid_k)
        if prior is not None and validated_grid is not None:
            prior_grid = tuple(float(x) for x in prior.t_grid_k)
            if len(prior_grid) != len(validated_grid) or any(
                abs(a - b) > 1e-9 for a, b in zip(prior_grid, validated_grid)
            ):
                raise ValueError(
                    "conflicting prior.t_grid_k and t_grid_k: "
                    f"prior has {len(prior_grid)} knots vs t_grid_k has {len(validated_grid)} knots"
                )
        self._planner_cfg = planner_config if planner_config is not None else PlannerConfig()
        self._prior_init = prior
        self._t_grid_k: tuple[float, ...] | None = validated_grid
        self._noise_init = noise_config
        self._win_phys_init = window_physics
        self._clock: Callable[[], float] | RecordedClock = (
            clock_fn if clock_fn is not None else time.perf_counter
        )
        self._config = PlantConfig()
        self._estimator = SequentialBayesianEstimator(
            self._config,
            prior=self._prior_init,
            t_grid_k=self._t_grid_k,
            noise=self._noise_init,
            relin_every_windows=36,
        )
        self._win_phys = (
            self._win_phys_init
            if self._win_phys_init is not None
            else WindowPhysicsConfig(quantum_s=self._config.ls218_poll_interval_s)
        )
        self.trace: list[dict[str, Any]] = []
        self._reset_internal()

    def _reset_internal(self) -> None:
        self._lifecycle_phase: LifecyclePhase = "PRE_ENGAGE"
        self._lifecycle_events: list[tuple[float, str]] = []
        self._vb_temp_k: float = float(self._config.t_init_k)
        self._t2_initial_obs_k: float | None = None
        self._t2_raw_min_k: float = math.inf
        self._pre_engage_t2: list[tuple[float, float]] = []
        self._last_t2_conv_id: int = -1
        self._seen_t2_conv_ids: set[tuple[str, int]] = set()
        self._engaged: bool = False
        self._engage_time_s: float = math.inf
        self._emitted_active_tick: bool = False
        self._ramp_veto_count: int = 0
        self._ramp_horizon_release_count: int = 0
        self._tripped: bool = False
        self._external_status_inhibited: bool = False
        self._external_inhibit_reason: str | None = None
        # Curvature-limited smooth power tracker & dwell state
        self._cmd_power_w: float = 0.0
        self._cmd_rate_w_per_s: float = 0.0
        self._prev_applied_power_w: float | None = None
        self._prev_applied_dt_s: float | None = None
        self._last_mode_switch_s: float = -math.inf
        # Terminal Hermite ramp-down state
        self._ramp_start_s: float = math.inf
        self._ramp_start_power_w: float = 0.0
        self._ramp_duration_s: float = 240.0
        self._ramp_power_ceiling_w: float = math.inf
        self._zero_cmd_since_s: float = math.inf
        # Zero-load base settlement state
        self._zero_load_start_s: float = math.inf
        self._zl_t2: list[tuple[float, float]] = []
        self._zl_t1: list[tuple[float, float]] = []
        self._zl_tscr: list[tuple[float, float]] = []
        self._zl_tf_top: list[tuple[float, float]] = []
        self._settlement_witness: SettlementWitness | None = None
        self._frozen_descent_belief: BeliefSnapshot | None = None
        # Decision & trace state
        self._last_tick_s: float | None = None
        self._last_decision_s: float = -math.inf
        self._last_decision_t2_k: float | None = None
        self._last_window_count: int = 0
        self._replan_count: int = 0
        self._active_menu_id: str = "pre_engage_free"
        self._active_mode: ActionMode = "free"
        self._active_target_power_w: float = 0.0
        self._active_window: WindowDecision | None = None
        self._active_stopping: StoppingDecision | None = None
        self._refinement_diagnostic: StoppingDecision | None = None
        self._active_reason: str = "init"
        self._last_safe_power_w: float = 0.0
        self._stopped: bool = False
        self._frozen_prior_snapshot: BeliefSnapshot = self._estimator.snapshot()
        self._last_cold_margin_w: float = 0.0
        self._last_cold_feasible: bool = True
        self._last_decision_record: dict[str, Any] = {}
        self._tick_counter: int = 0
        self._active_clock_ctx: dict[str, Any] | None = None
        if isinstance(self._clock, RecordedClock):
            self._clock.reset()
        self.trace = []

    def set_clock_fn(self, clock_fn: Callable[[], float] | RecordedClock | None) -> None:
        """Bind a live or recorded monotonic clock source (resets `RecordedClock` cursor)."""
        self._clock = clock_fn if clock_fn is not None else time.perf_counter
        if isinstance(self._clock, RecordedClock):
            self._clock.reset()

    def _read_clock_stage(self, stage: str) -> float:
        """Read monotonic clock for a named stage inside `step()`."""
        if isinstance(self._clock, RecordedClock):
            val = float(self._clock.read_stage(stage))
        else:
            val = float(self._clock())
        if self._active_clock_ctx is not None:
            self._active_clock_ctx["stages"].append(stage)
            self._active_clock_ctx[stage] = val
        return val

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._win_phys = (
            self._win_phys_init
            if self._win_phys_init is not None
            else WindowPhysicsConfig(quantum_s=config.ls218_poll_interval_s)
        )
        self._estimator = SequentialBayesianEstimator(
            config,
            prior=(
                self._prior_init
                if self._prior_init is not None
                else build_prior_from_assembly(
                    config.assembly_prior,
                    t_grid_k=self._t_grid_k,
                )
            ),
            t_grid_k=self._t_grid_k,
            noise=(
                self._noise_init
                if self._noise_init is not None
                else NoiseModelConfig(target_window_span_k=config.target_resolution_k)
            ),
            relin_every_windows=36,
        )
        self._reset_internal()

    @property
    def estimator(self) -> SequentialBayesianEstimator:
        return self._estimator

    @property
    def lifecycle_phase(self) -> LifecyclePhase:
        return self._lifecycle_phase

    @property
    def lifecycle_events(self) -> tuple[tuple[float, str], ...]:
        return tuple(self._lifecycle_events)

    @property
    def settlement_witness(self) -> SettlementWitness | None:
        return self._settlement_witness

    @property
    def settlement_belief(self) -> BeliefSnapshot | None:
        if (
            self._frozen_descent_belief is None
            or self._settlement_witness is None
            or self._settlement_witness.settled is not True
        ):
            return None
        b = self._frozen_descent_belief
        return replace(
            b,
            q2_sensitivity_by_param=dict(b.q2_sensitivity_by_param),
            q2_conditional_sd_gain_by_group_mw=dict(b.q2_conditional_sd_gain_by_group_mw),
        )

    @property
    def refinement_diagnostic(self) -> StoppingDecision | None:
        """Latest live refinement diagnostic (never emitted as a pre-completion stop)."""
        return self._refinement_diagnostic

    @property
    def last_decision_record(self) -> dict[str, Any]:
        """Exact decision-time record (identical to `self.trace[-1]`) for M5 Lean export."""
        return dict(self._last_decision_record)

    def belief(self) -> BeliefSnapshot:
        return self._estimator.snapshot()

    def deterministic_trace(self) -> list[dict[str, Any]]:
        """Return trace without wall-clock `tick_ms` and raw `clock_witness` timestamps."""
        return [
            {k: v for k, v in row.items() if k not in ("tick_ms", "clock_witness")}
            for row in self.trace
        ]

    def _record_lifecycle_event(self, now_s: float, label: str) -> None:
        if not self._lifecycle_events or self._lifecycle_events[-1][1] != label:
            self._lifecycle_events.append((float(now_s), str(label)))

    def _build_incomplete_stopping(
        self,
        belief: BeliefSnapshot,
        reason: str,
    ) -> StoppingDecision:
        """Construct an explicit `incomplete` StoppingDecision from current belief diagnostics."""
        sds = [float(s) for s in belief.q2_sd_w]
        max_sd = max(sds) if sds else math.inf
        rms_sd = float(math.sqrt(sum(s * s for s in sds) / len(sds))) if sds else math.inf
        cov_frac = continuous_domain_coverage_frac(belief.t_grid_k, belief.visited_mask)
        return StoppingDecision(
            status="incomplete",
            reason=reason,
            achieved_max_sd_w=max_sd,
            achieved_rms_sd_w=rms_sd,
            target_sd_w=float(self._config.target_sd_w),
            domain_coverage_frac=cov_frac,
            marginal_gain_w_per_hr=0.0,
        )

    def _latch_trip(
        self,
        *,
        state: PlantState,
        belief: BeliefSnapshot,
        reason: str,
    ) -> StoppingDecision:
        """Latch unconditional safety `TRIP` with explicit `incomplete` StoppingDecision.

        Ensures `_execute_closed_loop_core` terminates immediately at the trip tick
        (never coasting to `max_horizon_s`) and never overwrites a tripped run to
        `target_reached` or `diminishing_returns`.
        """
        was_tripped = self._tripped
        self._tripped = True
        self._lifecycle_phase = "RUN_COMPLETE"
        if not was_tripped:
            self._record_lifecycle_event(state.now_s, "TRIP")
        if self._settlement_witness is None:
            self._settlement_witness = SettlementWitness(
                settled=False,
                status="not_reached",
                t_min_initial_k=None,
                t_min_initial_sd_k=None,
                t_raw_min_k=float(self._t2_raw_min_k) if math.isfinite(self._t2_raw_min_k) else None,
                block_drift_k=None,
                block_drift_upper_95_k=None,
                env_displacement_upper_k=None,
                zero_load_duration_s=0.0,
                branch_a_off_confirmed=math.isfinite(state.power_a_w) and abs(state.power_a_w) <= 1e-6,
                branch_b_off_confirmed=math.isfinite(state.power_b_w) and abs(state.power_b_w) <= 1e-6,
                reason=reason,
            )
        elif self._settlement_witness.settled:
            self._settlement_witness = replace(
                self._settlement_witness, settled=False, status="unresolved_settlement", reason=reason,
            )
        if self._active_stopping is None or self._active_stopping.status != "incomplete":
            self._active_stopping = self._build_incomplete_stopping(belief, reason)
        return self._active_stopping

    def _design_belief_and_posterior(
        self,
        live_belief: BeliefSnapshot,
    ) -> tuple[BeliefSnapshot, np.ndarray, np.ndarray]:
        """Belief & posterior used for ALL heating design decisions (frozen in `B3FrozenPlanner`)."""
        return live_belief, self._estimator.posterior_mean, self._estimator.posterior_cov

    def _p_min_active_w(self, n_est_w: float, t2_cur: float) -> float:
        """Strictly positive continuous heating floor during `ACTIVE_CONTINUOUS_HEATING`."""
        if t2_cur <= 3.15:
            return max(0.02, min(0.05, 0.25 * max(n_est_w, 0.08)))
        return max(0.05, min(0.15, 0.08 * max(n_est_w, 0.5)))

    def _step_virtual_body(self, t_port_k: float, dt_s: float) -> float:
        """Advance lightweight internal VirtualBody state and return smooth tracking power [W]."""
        dt = max(min(float(dt_s), 5.0), 0.0)
        t_port = min(max(float(t_port_k), 2.0), self._config.t_max_safe_k)
        if not self._engaged:
            self._vb_temp_k = t_port
            return 0.0
        c_eff = max(
            self._planner_cfg.virtual_body_mass_kg * copper_cp_j_per_kg_k(self._vb_temp_k),
            self._planner_cfg.virtual_body_c_min_j_per_k,
        )
        g_bridge = self._planner_cfg.virtual_body_bridge_w_per_k * (
            (max(0.5 * (self._vb_temp_k + t_port), 2.0) / 20.0) ** 0.5
        )
        p_flow = g_bridge * max(0.0, self._vb_temp_k - t_port)
        p_clamped = min(p_flow, self._config.p_max_w)
        if dt > 0.0:
            self._vb_temp_k = max(
                t_port,
                self._vb_temp_k - (p_clamped * dt) / max(c_eff, 1e-6),
            )
        return float(p_clamped)

    def _local_updated_capacity_j_per_k(self, temp_k: float, belief: BeliefSnapshot) -> float:
        """Compute local assembly heat capacity from belief's `cu_cp_scale`, `stage2_mass`, and actual inventory."""
        s_cp = (
            max(float(belief.param_post_mean[IDX_CP_SCALE]), 0.25)
            if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS
            else max(float(self._config.assembly_prior.cu_cp_scale_mean), 0.25)
        )
        m_s2 = (
            max(float(belief.stage2_mass_post_mean_kg), 0.02)
            if belief.stage2_mass_post_mean_kg is not None
            else max(float(self._config.assembly_prior.stage2_mass_cu_kg_mean), 0.02)
        )
        noise = self._estimator.noise
        m_cu_n0, m_cu_top, m_cu_mid, m_cu_bot = resolve_fixture_cu_masses(
            self._config.assembly_prior.fixture_mass_cu_kg_mean,
            noise,
        )
        m_fix = max(m_cu_n0 + m_cu_top + m_cu_mid + m_cu_bot, 0.05)
        m_ss_tot = float(
            noise.ss304_fixture_kg + noise.ss304_fixture_body_kg + noise.ss304_stage2_kg
        )
        cp_cu = copper_cp_j_per_kg_k(temp_k)
        cp_ss = ss304_cp_j_per_kg_k(temp_k)
        return max((s_cp * m_fix + m_s2) * cp_cu + s_cp * m_ss_tot * cp_ss, 0.08)

    def _local_path_capacity_j_per_k(self, state: PlantState, belief: BeliefSnapshot) -> float:
        """Non-isothermal full-state path heat capacity `C_path` [J/K] (Astra Consultation #3)."""
        t2 = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        s_cp = (
            max(float(belief.param_post_mean[IDX_CP_SCALE]), 0.25)
            if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS
            else max(float(self._config.assembly_prior.cu_cp_scale_mean), 0.25)
        )
        m_s2 = (
            max(float(belief.stage2_mass_post_mean_kg), 0.02)
            if belief.stage2_mass_post_mean_kg is not None
            else max(float(self._config.assembly_prior.stage2_mass_cu_kg_mean), 0.02)
        )
        noise = self._estimator.noise
        m_fix = max(float(self._config.assembly_prior.fixture_mass_cu_kg_mean), 0.05)
        m_cu_n0, m_cu_top, m_cu_mid, m_cu_bot = resolve_fixture_cu_masses(m_fix, noise)

        t_top = (
            float(state.tf_top_latest_k)
            if state.tf_top_latest_k is not None and math.isfinite(state.tf_top_latest_k)
            else t2
        )
        t_mid = (
            float(state.tf_mid_latest_k)
            if state.tf_mid_latest_k is not None and math.isfinite(state.tf_mid_latest_k)
            else t_top
        )
        t_bot = (
            float(state.tf_bot_latest_k)
            if state.tf_bot_latest_k is not None and math.isfinite(state.tf_bot_latest_k)
            else t2
        )
        t_h = (
            float(state.heater_temp_est_k)
            if state.heater_temp_est_k is not None and math.isfinite(state.heater_temp_est_k)
            else t_top
        )

        c_h = s_cp * (
            m_cu_n0 * copper_cp_j_per_kg_k(t_h)
            + float(noise.ss304_fixture_kg) * ss304_cp_j_per_kg_k(t_h)
        )
        c_top = s_cp * (
            m_cu_top * copper_cp_j_per_kg_k(t_top)
            + float(noise.ss304_tf_top_kg) * ss304_cp_j_per_kg_k(t_top)
        )
        c_mid = s_cp * (
            m_cu_mid * copper_cp_j_per_kg_k(t_mid)
            + float(noise.ss304_tf_mid_kg) * ss304_cp_j_per_kg_k(t_mid)
        )
        c_bot = s_cp * (
            m_cu_bot * copper_cp_j_per_kg_k(t_bot)
            + float(noise.ss304_tf_bot_kg) * ss304_cp_j_per_kg_k(t_bot)
        )
        c_s2 = (
            m_s2 * copper_cp_j_per_kg_k(t2)
            + s_cp * float(noise.ss304_stage2_kg) * ss304_cp_j_per_kg_k(t2)
        )
        return max(c_h + c_top + c_mid + c_bot + c_s2, 0.12)

    def _compute_cold_feasibility(
        self,
        state: PlantState,
        belief: BeliefSnapshot,
        posterior_cov: np.ndarray | None,
    ) -> tuple[float, bool]:
        """Astra Consultation #3 local feasibility criterion: `N_hi - C_path * D / L <= N_lo`."""
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        q2_est, q2_sd = _interp_q2_and_sd(t2_cur, belief, posterior_cov=posterior_cov)
        bg_pos = max(float(belief.background_mean_w), 0.0)
        n_hi = max(0.0, q2_est + q2_sd - bg_pos)
        n_lo = max(0.0, q2_est - q2_sd - bg_pos)
        c_path = self._local_path_capacity_j_per_k(state, belief)
        d_loc = min(self._config.target_resolution_k, max(0.10, 0.25 * max(t2_cur - 4.0, 0.4)))
        l_loc = max(self._estimator.noise.min_window_s, 10.0)
        margin_w = n_lo - (n_hi - c_path * (d_loc / l_loc))
        return float(margin_w), bool(margin_w >= 0.0)

    def _estimate_remaining_cooldown_hr(
        self,
        t_end_k: float,
        visited_mask: tuple[bool, ...],
        belief: BeliefSnapshot,
        posterior_cov: np.ndarray | None = None,
    ) -> float:
        """Estimate remaining cooldown time [hr] to sweep unvisited colder knots."""
        unvisited_colder = [
            float(tk)
            for tk, vis in zip(belief.t_grid_k, visited_mask)
            if not vis and tk < t_end_k
        ]
        if not unvisited_colder:
            return 0.0
        t_target = min(unvisited_colder)
        t_mid = max(0.5 * (t_end_k + t_target), 4.5)
        q2_mid, _ = _interp_q2_and_sd(t_mid, belief, posterior_cov=posterior_cov)
        c_mid = self._local_updated_capacity_j_per_k(t_mid, belief)
        net_cool = max(q2_mid - max(belief.background_mean_w, 0.0), 0.25)
        est_s = (t_end_k - t_target) * c_mid / net_cool
        return float(est_s / 3600.0)

    def _engagement_ramp_factor(self, now_s: float) -> float:
        """C^1 cosine ramp in [0, 1] over `smooth_engage_s` after engagement."""
        if not self._engaged:
            return 0.0
        dur = max(float(self._planner_cfg.smooth_engage_s), 1e-3)
        tau = max(0.0, float(now_s) - self._engage_time_s)
        if tau >= dur:
            return 1.0
        return 0.5 * (1.0 - math.cos(math.pi * (tau / dur)))

    def _ingest_lifecycle_samples(
        self,
        state: PlantState,
        new_events: list[InputEvent],
    ) -> bool:
        """Track fresh causal `T2` conversions and zero-load settlement channel buffers.

        `self._t2_raw_min_k` is updated STRICTLY from causal good `T2` ledger/event
        conversions (never from non-ledger `PlantState` estimates) for exact binary64
        parity with `validate_settlement_witness`.
        """
        fresh_t2 = False
        now_s = float(state.now_s)
        collect_zl = self._lifecycle_phase in (
            "TERMINAL_RAMP_DOWN",
            "ZERO_LOAD_COOLDOWN_SETTLE",
        )
        for ev in new_events:
            if ev.quality != "good" or not math.isfinite(ev.value):
                continue
            if not math.isfinite(ev.sample_time_s) or not math.isfinite(ev.available_time_s):
                continue
            if float(ev.available_time_s) > now_s + 1e-12:
                continue
            ch = _observation_channel(ev.channel)
            ts = float(ev.sample_time_s)
            val = float(ev.value)
            if ch == "T2":
                key = (ev.source_id, ev.conversion_id)
                if key not in self._seen_t2_conv_ids:
                    self._seen_t2_conv_ids.add(key)
                    self._last_t2_conv_id = max(self._last_t2_conv_id, ev.conversion_id)
                    fresh_t2 = True
                    self._t2_raw_min_k = min(self._t2_raw_min_k, val)
                    if self._lifecycle_phase == "PRE_ENGAGE":
                        self._pre_engage_t2.append((ts, val))
                    elif collect_zl:
                        self._zl_t2.append((ts, val))
            elif collect_zl:
                if ch == "T1":
                    self._zl_t1.append((ts, val))
                elif ch == "T_screen":
                    self._zl_tscr.append((ts, val))
                elif ch == "Tf_top":
                    self._zl_tf_top.append((ts, val))

        return fresh_t2

    def _update_engagement_state(
        self,
        state: PlantState,
        t2_cur: float,
        obs_cool_rate: float,
    ) -> None:
        """Confirm active cooldown drop and safe thermal headroom before engaging."""
        if self._t2_initial_obs_k is None:
            self._t2_initial_obs_k = float(t2_cur)
        if self._engaged or self._tripped or self._lifecycle_phase != "PRE_ENGAGE":
            return

        t_ref = (
            float(state.tf_top_latest_k)
            if state.tf_top_latest_k is not None and math.isfinite(state.tf_top_latest_k)
            else t2_cur
        )
        p_heater_safe, thermal_trip = _warm_heater_safe_cap_w(state, self._config)
        if thermal_trip:
            return

        if self._planner_cfg.engagement_mode == "190K":
            drop_k = self._t2_initial_obs_k - t2_cur
            cooling_confirmed = (drop_k >= 1.0) or (
                state.now_s >= 6.0 and obs_cool_rate > 0.015 and drop_k >= 0.35
            )
            ready = (
                cooling_confirmed
                and t_ref <= self._planner_cfg.t_engage_k
                and t2_cur <= self._planner_cfg.t_engage_k
                and p_heater_safe >= 0.50
            )
        else:
            # Causal cooling onset: sustained observed temperature decline across distinct T2
            # conversions + positive safe headroom at worst-case G_h = 0.35 W/K.
            if len(self._pre_engage_t2) >= 2:
                t0_s, t2_0 = self._pre_engage_t2[0]
                t1_s, t2_1 = self._pre_engage_t2[-1]
                span_s = t1_s - t0_s
                drop_k = t2_0 - t2_1
                n_convs = len(self._pre_engage_t2)
            else:
                span_s = float(state.now_s)
                drop_k = self._t2_initial_obs_k - t2_cur
                n_convs = 0
            slope_cool = drop_k / max(span_s, 1e-6)
            cooling_confirmed = (
                span_s >= self._planner_cfg.engage_min_time_s
                and n_convs >= 5
                and drop_k >= self._planner_cfg.engage_drop_k
                and (slope_cool >= 0.015 or obs_cool_rate >= 0.015)
            )
            ready = cooling_confirmed and p_heater_safe >= 0.50

        if ready:
            self._engaged = True
            self._engage_time_s = float(state.now_s)
            self._lifecycle_phase = "ACTIVE_CONTINUOUS_HEATING"
            self._vb_temp_k = float(t2_cur) + 1.5
            self._cmd_power_w = 0.0
            self._cmd_rate_w_per_s = 0.0
            self._last_mode_switch_s = float(state.now_s)
            self._record_lifecycle_event(state.now_s, "ACTIVE_CONTINUOUS_HEATING")

    def _cold_brake_power(
        self,
        state: PlantState,
        design_belief: BeliefSnapshot,
        design_cov: np.ndarray | None,
        obs_cool_rate: float,
    ) -> float:
        """Predictive smooth cold-end braking target using ONLY `design_belief` / `design_cov`."""
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        q2_est, _ = _interp_q2_and_sd(t2_cur, design_belief, posterior_cov=design_cov)
        bg_pos = max(float(design_belief.background_mean_w), 0.0)
        n_est = max(0.0, q2_est - bg_pos)
        p_min = self._p_min_active_w(n_est, t2_cur)
        c_path = self._local_path_capacity_j_per_k(state, design_belief)

        d_target_k = min(0.85, max(0.18, 0.30 * max(t2_cur - 4.20, 0.60)))
        l_target_s = max(self._estimator.noise.min_window_s, 10.0)
        r_target = d_target_k / l_target_s

        p_prev = max(0.0, float(state.last_applied_power_w))
        if self._engaged and obs_cool_rate > -0.02 and p_prev > 0.05:
            n_emp = max(0.0, p_prev + c_path * obs_cool_rate)
            n_ref = 0.45 * n_est + 0.55 * n_emp
        else:
            n_ref = n_est

        return max(p_min, n_ref - c_path * r_target)

    def _simulate_terminal_ramp_score(
        self,
        *,
        t2_start_k: float,
        p_start_w: float,
        ramp_duration_s: float,
        design_belief: BeliefSnapshot,
        design_cov: np.ndarray | None,
        c_path_init: float,
        t_screen_k: float,
    ) -> tuple[float, float, float]:
        """Fast 1D causal rollout for Hermite ramp `R` returning `(score_j, span_4p5_k, span_4p2_k)`."""
        bg_pos = max(float(design_belief.background_mean_w), 0.0)
        q2_4p5, _ = _interp_q2_and_sd(4.5, design_belief, posterior_cov=design_cov)
        t_base_est = 2.90
        slope_cold = max(q2_4p5 - bg_pos, 0.5) / max(4.5 - t_base_est, 0.5)

        t_cur = float(t2_start_k)
        dt = 2.0
        max_steps = int((ramp_duration_s + 240.0) / dt)
        span_4p5 = 0.0
        span_4p2 = 0.0
        max_rev_excess = 0.0
        t_settle_est = ramp_duration_s + 240.0

        # Blend initial non-isothermal C_path smoothly into local cold capacity
        c_local_init = self._local_updated_capacity_j_per_k(t_cur, design_belief)
        tail_extra = max(0.0, c_path_init - c_local_init)
        p_ceiling = float(p_start_w)

        for step_i in range(max_steps):
            t_el = step_i * dt
            p_herm = _hermite_ramp_power_w(p_start_w, t_el, ramp_duration_s)
            if t_cur >= 4.5:
                q2_t, _ = _interp_q2_and_sd(t_cur, design_belief, posterior_cov=design_cov)
                n_t = max(0.0, q2_t - bg_pos)
            else:
                n_t = max(0.0, slope_cold * (t_cur - t_base_est))

            # Closed-loop monotone ceiling + no-reversal cap matches real TERMINAL_RAMP_DOWN
            p_cap = min(p_ceiling, 0.96 * n_t) if t_cur > t_base_est + 0.05 else 0.0
            p_now = min(p_herm, p_cap)
            p_ceiling = min(p_ceiling, p_now)
            if p_herm > 0.98 * n_t + 0.15:
                max_rev_excess = max(max_rev_excess, p_herm - 0.98 * n_t)

            # Non-isothermal tail decays with ~25 s time constant during ramp
            c_t = self._local_updated_capacity_j_per_k(t_cur, design_belief) + tail_extra * math.exp(-t_el / 25.0)
            c_t = max(c_t, 0.35)
            net_cool = max(0.0, n_t - p_now)
            rate = net_cool / c_t
            t_next = max(t_base_est, min(t_cur - rate * dt, t2_start_k + 0.5))

            if t_next <= 4.5 <= t_cur or abs(0.5 * (t_cur + t_next) - 4.5) <= 0.15:
                span_4p5 = max(span_4p5, abs(rate) * 10.0)
            if t_next <= 4.2 <= t_cur or abs(0.5 * (t_cur + t_next) - 4.2) <= 0.15:
                span_4p2 = max(span_4p2, abs(rate) * 10.0)

            t_cur = t_next
            if t_el >= ramp_duration_s and t_cur <= t_base_est + 0.08:
                t_settle_est = t_el + 180.0
                break

        _ = t_screen_k
        # Strongly favor achieving <= 0.15 K / 10 s resolution near 4.5 K and 4.2 K
        res_pen = 3.5 * max(0.0, span_4p5 - 0.15) + 3.5 * max(0.0, span_4p2 - 0.15)
        rev_pen = 0.25 * max_rev_excess
        time_pen = self._planner_cfg.lambda_time_w_per_hr * (t_settle_est / 3600.0)
        return float(time_pen + res_pen + rev_pen), float(span_4p5), float(span_4p2)

    def _evaluate_terminal_ramp_onset(
        self,
        *,
        state: PlantState,
        design_belief: BeliefSnapshot,
        design_cov: np.ndarray | None,
        obs_cool_rate: float,
    ) -> tuple[bool, float]:
        """Causal onset check: start `TERMINAL_RAMP_DOWN` now with optimal `R` vs wait one step.

        Uses ONLY `design_belief` / `design_cov` (zero posterior leakage in `B3FrozenPlanner`!).
        """
        # Fix #2 (Astra #15 #1): require at least one emitted ACTIVE_CONTINUOUS_HEATING tick
        # AND real positive applied A/B power (NO arbitrary 0.045 W floor — works at 0.02 W!).
        if not self._emitted_active_tick:
            return False, float(self._planner_cfg.terminal_ramp_durations_s[1])
        if not (
            float(state.last_applied_power_w) > 0.0
            and float(state.power_a_w) > 0.0
            and float(state.power_b_w) > 0.0
        ):
            return False, float(self._planner_cfg.terminal_ramp_durations_s[1])

        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        warm_mid_visited = all(
            vis for tk, vis in zip(design_belief.t_grid_k, design_belief.visited_mask) if tk >= 10.0
        )
        eligible = (t2_cur <= self._planner_cfg.terminal_ramp_entry_t2_k) or (
            warm_mid_visited and t2_cur <= 14.0
        )
        if not eligible:
            return False, float(self._planner_cfg.terminal_ramp_durations_s[1])

        # Fix #3 (Astra #15 #2): strictly use actual applied power (NO 0.05 W floor in forecast!)
        p_avail = max(0.0, float(state.last_applied_power_w))
        p_start = p_avail
        c_path = self._local_path_capacity_j_per_k(state, design_belief)
        t_scr = (
            float(state.t_screen_latest_k)
            if state.t_screen_latest_k is not None and math.isfinite(state.t_screen_latest_k)
            else 80.0
        )

        # Evaluate starting Hermite ramp NOW over candidate durations R in (120, 240, 320) s
        best_r = float(self._planner_cfg.terminal_ramp_durations_s[0])
        best_now_score = math.inf
        for r_dur in self._planner_cfg.terminal_ramp_durations_s:
            sc_now, _, _ = self._simulate_terminal_ramp_score(
                t2_start_k=t2_cur,
                p_start_w=p_start,
                ramp_duration_s=r_dur,
                design_belief=design_belief,
                design_cov=design_cov,
                c_path_init=c_path,
                t_screen_k=t_scr,
            )
            if sc_now < best_now_score:
                best_now_score = sc_now
                best_r = float(r_dur)

        # Fix #1: Power-aware braking veto BEFORE all affirmative onset returns
        # Fail-closed when observed cooling rate is non-finite (never let NaN > v_guard evaluate False!)
        bg_pos = max(float(design_belief.background_mean_w), 0.0)
        t_guard = float(self._planner_cfg.terminal_ramp_veto_t_guard_k)
        v_guard = float(self._planner_cfg.terminal_ramp_veto_v_guard_k_per_s)
        p_frac = float(self._planner_cfg.terminal_ramp_veto_power_frac)
        h_margin = float(self._planner_cfg.terminal_ramp_veto_horizon_margin_s)
        q2_guard, _ = _interp_q2_and_sd(t_guard, design_belief, posterior_cov=design_cov)
        n_guard = max(0.0, q2_guard - bg_pos)
        rem_h = max(0.0, float(self._config.max_horizon_s) - float(state.now_s))
        reserve_needed = best_r + h_margin + float(self._planner_cfg.planning_settle_reserve_s)
        rate_triggers_veto = (not math.isfinite(obs_cool_rate)) or (obs_cool_rate > v_guard)
        veto_enabled = self._planner_cfg.terminal_ramp_veto_mode == "current_planner"
        if (
            (veto_enabled or not math.isfinite(obs_cool_rate))
            and t2_cur > t_guard and rate_triggers_veto and p_avail < p_frac * n_guard
        ):
            if rem_h > reserve_needed:
                self._ramp_veto_count += 1
                return False, best_r
            self._ramp_horizon_release_count += 1

        # Predict state after delaying one replan step (dt_wait = decision_period_s)
        wait_dt = max(self._planner_cfg.decision_period_s, 2.0)
        q2_cur, _ = _interp_q2_and_sd(t2_cur, design_belief, posterior_cov=design_cov)
        n_cur = max(0.0, q2_cur - bg_pos)
        obs_rate_safe = obs_cool_rate if math.isfinite(obs_cool_rate) else 0.0
        rate_pred = max(obs_rate_safe, (n_cur - p_start) / max(c_path, 0.2))
        t2_next = max(2.90, t2_cur - max(rate_pred, 0.0) * wait_dt)

        # If delaying one step would drop past 4.6 K, commit immediately;
        # otherwise wait until cold braking has matched local load (or T2 <= 6.2 K) so the
        # Hermite ramp starts with sufficient braking power to achieve ~0.10-0.18 K / 10 s at 4.2-4.5 K!
        if t2_next <= 4.75 or t2_cur <= 6.2:
            return True, best_r
        if t2_cur > 7.5 and p_start < 0.72 * n_cur:
            return False, best_r

        best_wait_score = math.inf
        for r_dur in self._planner_cfg.terminal_ramp_durations_s:
            sc_w, _, _ = self._simulate_terminal_ramp_score(
                t2_start_k=t2_next,
                p_start_w=p_start,
                ramp_duration_s=r_dur,
                design_belief=design_belief,
                design_cov=design_cov,
                c_path_init=c_path,
                t_screen_k=t_scr,
            )
            sc_w += self._planner_cfg.lambda_time_w_per_hr * (wait_dt / 3600.0)
            best_wait_score = min(best_wait_score, sc_w)

        return bool(best_now_score <= best_wait_score + 1e-4), best_r

    def _build_admissible_menu(
        self,
        state: PlantState,
        belief: BeliefSnapshot,
        posterior_cov: np.ndarray | None,
        vb_power_w: float,
        obs_cool_rate: float,
    ) -> list[tuple[str, ActionMode, GuardResult]]:
        """Construct finite menu of smooth continuous horizon targets (`ignore_slew=True`)."""
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        q2_est, _ = _interp_q2_and_sd(t2_cur, belief, posterior_cov=posterior_cov)
        bg_pos = max(float(belief.background_mean_w), 0.0)
        n_est = max(0.0, q2_est - bg_pos)

        if not self._engaged:
            guard_free = apply_physical_guards(
                raw_power_w=0.0,
                state=state,
                belief=belief,
                config=self._config,
                mode="free",
                dt_s=self._config.dt_control_s,
                observed_cooling_rate_k_per_s=obs_cool_rate,
                no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
                no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
                cold_no_reversal_max_factor=self._planner_cfg.cold_no_reversal_max_factor,
                posterior_cov=posterior_cov,
                ignore_slew=True,
                latched_trip=self._tripped,
            )
            return [("pre_engage_free", "free", guard_free)]

        p_min = self._p_min_active_w(n_est, t2_cur)
        raw_specs: list[tuple[str, ActionMode, float]] = []

        if self._planner_cfg.use_continuous_alpha:
            for alpha in self._planner_cfg.continuous_alpha_grid:
                p_a = max(p_min, float(alpha) * n_est)
                mode_a: ActionMode = "hold_pace" if alpha <= 0.35 else "slow_brake"
                raw_specs.append((f"alpha_{round(alpha * 100):02d}", mode_a, p_a))
        else:
            p_fast = max(p_min, self._planner_cfg.fast_smooth_fraction * n_est)
            p_nominal = max(p_min, vb_power_w)
            p_slow = max(p_min, self._planner_cfg.slow_smooth_fraction * n_est)
            raw_specs.extend(
                [
                    ("fast_smooth", "hold_pace", p_fast),
                    ("nominal_smooth", "virtual_body", p_nominal),
                    ("slow_smooth", "slow_brake", p_slow),
                ]
            )

        need_cold_brake = any(
            (tk <= 14.0) and ((not vis) or (sd > self._config.target_sd_w))
            for tk, vis, sd in zip(belief.t_grid_k, belief.visited_mask, belief.q2_sd_w)
        )
        if t2_cur <= self._planner_cfg.cold_brake_entry_k and need_cold_brake:
            p_brake = self._cold_brake_power(state, belief, posterior_cov, obs_cool_rate)
            raw_specs.append(("cold_brake_smooth", "slow_brake", p_brake))

        admissible: list[tuple[str, ActionMode, GuardResult]] = []
        for menu_id, mode, p_raw in raw_specs:
            guard = apply_physical_guards(
                raw_power_w=p_raw,
                state=state,
                belief=belief,
                config=self._config,
                mode=mode,
                dt_s=self._planner_cfg.plan_horizon_s,
                observed_cooling_rate_k_per_s=obs_cool_rate,
                no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
                no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
                cold_no_reversal_max_factor=self._planner_cfg.cold_no_reversal_max_factor,
                posterior_cov=posterior_cov,
                ignore_slew=True,
                latched_trip=self._tripped,
            )
            admissible.append((menu_id, mode, guard))
        return admissible

    def _horizon_mean_power(self, p_prev: float, p_target: float, horizon_s: float) -> float:
        """Exact time-averaged power over `horizon_s` accounting for physical continuous slew ramp."""
        h = max(float(horizon_s), 1e-3)
        dp = p_target - p_prev
        if abs(dp) <= 1e-12:
            return float(p_target)
        slew_hw = self._config.slew_up_w_per_s if dp > 0.0 else self._config.slew_down_w_per_s
        slew_eff = max(min(float(slew_hw), float(self._planner_cfg.planner_max_slew_w_per_s)), 0.05)
        t_ramp = min(h, abs(dp) / slew_eff)
        p_end_ramp = p_prev + math.copysign(slew_eff * t_ramp, dp)
        e_ramp = 0.5 * (p_prev + p_end_ramp) * t_ramp
        e_hold = p_target * max(0.0, h - t_ramp)
        return float((e_ramp + e_hold) / h)

    def _evaluate_menu(
        self,
        state: PlantState,
        live_belief: BeliefSnapshot,
        admissible: list[tuple[str, ActionMode, GuardResult]],
    ) -> list[_MenuCandidateEval]:
        """Score finite admissible menu using design belief/posterior (`Oed2Planner` vs `B3Frozen`)."""
        design_belief, post_mean, post_cov = self._design_belief_and_posterior(live_belief)

        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        rem_h = max(self._config.max_horizon_s - state.now_s, self._config.dt_control_s)
        horizon_s = min(self._planner_cfg.plan_horizon_s, rem_h)
        c_local = self._local_path_capacity_j_per_k(state, design_belief)
        q2_est, _ = _interp_q2_and_sd(t2_cur, design_belief, posterior_cov=post_cov)
        bg_pos = max(float(design_belief.background_mean_w), 0.0)
        p_prev = max(0.0, float(state.last_applied_power_w))

        dim = self._estimator.prior.dim
        c_fac = cho_factor(post_cov + 1e-10 * np.eye(dim, dtype=np.float64), lower=True)
        h_mat_pre = cho_solve(c_fac, np.eye(dim, dtype=np.float64))
        h_mat_pre = 0.5 * (h_mat_pre + h_mat_pre.T)

        n_knots = self._estimator.prior.n_knots
        cp_sd = float(math.sqrt(max(post_cov[n_knots + IDX_CP_SCALE, n_knots + IDX_CP_SCALE], 1e-10)))
        s2_sd_rel = float(
            math.sqrt(max(post_cov[n_knots + IDX_STAGE2_MASS, n_knots + IDX_STAGE2_MASS], 1e-10))
            / max(post_mean[n_knots + IDX_STAGE2_MASS], 0.05)
        )
        has_fix = state.tf_bot_latest_k is not None
        ramp = self._engagement_ramp_factor(state.now_s + 0.5 * min(horizon_s, 30.0))
        active_ids = {m_id for m_id, _, _ in admissible}

        evals: list[_MenuCandidateEval] = []
        for menu_id, mode, guard in admissible:
            p_target = guard.power_w * (ramp if self._engaged else 0.0)
            if self._engaged:
                p_min = self._p_min_active_w(max(0.0, q2_est - bg_pos), t2_cur)
                p_target = max(p_min, p_target) if guard.power_w >= p_min else guard.power_w
            p_eff_mean = self._horizon_mean_power(p_prev, p_target, horizon_s)
            pred_rate = max(0.0, (q2_est - bg_pos - p_eff_mean) / c_local)
            win_dec = select_window(
                now_s=state.now_s,
                temp_k=t2_cur,
                cooling_rate_k_per_s=pred_rate,
                belief=design_belief,
                config=self._config,
                physics=self._win_phys,
                remaining_horizon_s=rem_h,
                applied_power_w=p_eff_mean,
                cp_rel_unc_override=max(math.hypot(cp_sd, 0.4 * s2_sd_rel), 0.004),
            )
            win_dur_use = (
                win_dec.duration_s
                if win_dec.status == "within_model_budget" and win_dec.duration_s > 0.0
                else max(self._estimator.noise.min_window_s * 2.0, min(horizon_s, 12.0))
            )
            gain = predict_information_gain(
                belief=design_belief,
                candidate_power_w=p_eff_mean,
                horizon_s=horizon_s,
                local_state=state,
                config=self._config,
                posterior_cov=post_cov,
                posterior_mean=post_mean,
                prior=self._estimator.prior,
                window_duration_s=win_dur_use,
                noise_params=self._estimator.noise,
                has_fixture_sensor=has_fix,
                precomputed_h_mat=h_mat_pre,
            )

            risk_after_w = gain.predicted_rms_sd_w + 0.35 * gain.predicted_max_sd_w
            if win_dec.status == "span_unreachable":
                risk_after_w += 0.35
            elif win_dec.status == "budget_unreachable":
                risk_after_w += 0.05

            skipped_cold = sum(
                1
                for i, tk in enumerate(design_belief.t_grid_k)
                if tk <= 14.0
                and not design_belief.visited_mask[i]
                and not gain.predicted_visited_mask[i]
                and gain.predicted_t2_end_k < tk - 0.35
            )
            if skipped_cold > 0:
                risk_after_w += 0.45 * skipped_cold

            if (
                not design_belief.visited_mask[0]
                and not gain.predicted_visited_mask[0]
                and gain.predicted_t2_end_k < 4.40
            ):
                risk_after_w += 0.60

            rem_cooldown_hr = self._estimate_remaining_cooldown_hr(
                gain.predicted_t2_end_k,
                gain.predicted_visited_mask,
                design_belief,
                posterior_cov=post_cov,
            )
            dt_cost_hr = (horizon_s / 3600.0) + rem_cooldown_hr
            hyst = (
                self._planner_cfg.switch_penalty_w
                if (
                    self._engaged
                    and self._active_menu_id in active_ids
                    and menu_id != self._active_menu_id
                )
                else 0.0
            )
            obj_j = risk_after_w + self._planner_cfg.lambda_time_w_per_hr * dt_cost_hr + hyst
            marg_gain = gain.sd_reduction_rms_w / max(horizon_s / 3600.0, 1e-6)

            evals.append(
                _MenuCandidateEval(
                    menu_id=menu_id,
                    mode=mode,
                    target_power_w=float(guard.power_w),
                    horizon_mean_power_w=float(p_eff_mean),
                    guard=guard,
                    window_decision=win_dec,
                    gain=gain,
                    objective_j=float(obj_j),
                    marginal_gain_w_per_hr=float(marg_gain),
                )
            )

        # Warm dwell hysteresis (above 22 K; released immediately for cold braking or safety).
        # Folded directly into candidate `objective_j` so `argmin(evals)` is ALWAYS the exact
        # mathematical minimizer of recorded `evaluated_candidates` (Lean `checkMenu` parity!).
        if (
            evals
            and self._engaged
            and t2_cur > 22.0
            and (state.now_s - self._last_mode_switch_s) < self._planner_cfg.min_warm_dwell_s
            and self._active_menu_id in active_ids
        ):
            active_eval = next((e for e in evals if e.menu_id == self._active_menu_id), None)
            if (
                active_eval is not None
                and not active_eval.guard.heater_guard_capped
                and not active_eval.guard.no_reversal_capped
            ):
                raw_min_j = min(e.objective_j for e in evals)
                if active_eval.objective_j > raw_min_j:
                    dwell_pen = (active_eval.objective_j - raw_min_j) + 0.01
                    evals = [
                        (
                            e
                            if e.menu_id == self._active_menu_id
                            else replace(e, objective_j=float(e.objective_j + dwell_pen))
                        )
                        for e in evals
                    ]
        return evals

    def _applied_power_rate_w_per_s(self, power_w: float) -> float:
        if self._prev_applied_power_w is None or self._prev_applied_dt_s is None:
            return self._cmd_rate_w_per_s
        return (power_w - self._prev_applied_power_w) / self._prev_applied_dt_s

    def _power_accel_limit(self, t2_k: float) -> float:
        limit = self._planner_cfg.max_power_accel_w_per_s2
        return max(3.0 * limit, 0.15) if t2_k <= 22.0 else max(limit, 1e-3)

    def _compute_smooth_command(
        self,
        *,
        target_power_w: float,
        state: PlantState,
        live_belief: BeliefSnapshot,
        mode: ActionMode,
        dt_s: float,
        obs_cool_rate: float,
        mutate: bool = True,
    ) -> GuardResult:
        """Apply engagement ramp, curvature-limited power tracker, and unconditional hard guards."""
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        design_belief, _, design_cov = self._design_belief_and_posterior(live_belief)
        q2_est, _ = _interp_q2_and_sd(t2_cur, design_belief, posterior_cov=design_cov)
        bg_pos = max(float(design_belief.background_mean_w), 0.0)
        n_est = max(0.0, q2_est - bg_pos)
        p_prev = max(0.0, float(state.last_applied_power_w)) if math.isfinite(state.last_applied_power_w) else 0.0
        dt_eff = max(float(dt_s), 1e-3)
        v_applied_prev = self._applied_power_rate_w_per_s(p_prev)
        next_cmd_power = self._cmd_power_w
        next_cmd_rate = v_applied_prev
        curvature_infeasible_at_zero = False

        in_cold = t2_cur <= 22.0
        a_max = self._power_accel_limit(t2_cur)
        v_max = max(self._planner_cfg.planner_max_slew_w_per_s, 0.05)

        if (
            self._tripped
            or self._external_status_inhibited
            or self._lifecycle_phase in ("PRE_ENGAGE", "ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED", "RUN_COMPLETE")
            or mode in ("stop", "zero_load_settle")
        ):
            p_cmd = 0.0
            next_cmd_rate = 0.0
            next_cmd_power = 0.0
        elif self._lifecycle_phase == "TERMINAL_RAMP_DOWN":
            # Strictly monotonically nonincreasing, curvature-limited Hermite ramp to confirmed 0 W.
            # Smoothly joins incoming active slope `v_applied_prev <= 0` and uses a braking envelope
            # to `0.0 W` so neither the ACTIVE->TERMINAL_RAMP_DOWN nor TERMINAL_RAMP_DOWN->0 W join
            # produces a curvature spike (while hard safety guards retain unconditional override).
            p_target_ramp = min(max(0.0, float(target_power_w)), self._ramp_power_ceiling_w, p_prev)
            delta_v_r = a_max * dt_eff
            v_prev_r = min(0.0, v_applied_prev)
            curvature_infeasible_at_zero = p_prev + (v_prev_r + delta_v_r) * dt_eff < -1e-12
            v_des_r = min(0.0, (p_target_ramp - p_prev) / dt_eff)
            v_brake_zero = -(-delta_v_r + math.sqrt(delta_v_r * delta_v_r + 2.0 * a_max * max(p_prev, 0.0)))
            v_des_r = max(v_des_r, v_brake_zero)
            v_new_r = min(0.0, max(v_des_r, v_prev_r - delta_v_r), v_prev_r + delta_v_r)
            v_new_r = max(v_new_r, -max(float(self._config.slew_down_w_per_s), 0.05))
            p_cmd = max(0.0, min(self._ramp_power_ceiling_w, p_prev, p_prev + v_new_r * dt_eff))
            if p_cmd < ALLOCATE_AB_CUTOFF_W:
                p_cmd = 0.0
            next_cmd_rate = (p_cmd - p_prev) / dt_eff
            next_cmd_power = p_cmd
        else:
            ramp = self._engagement_ramp_factor(state.now_s)
            p_min = self._p_min_active_w(n_est, t2_cur)
            p_engage0 = min(0.02, p_min, a_max * dt_eff**2)
            p_target_active = max(p_min, float(target_power_w))
            floor_blend = min(1.0, max(0.0, ramp / 0.15))
            p_floor_now = p_engage0 + floor_blend * max(0.0, p_min - p_engage0)
            if p_min > p_engage0 + 1e-6:
                p_ramped = max(p_floor_now, ramp * float(target_power_w))
            else:
                p_ramped = max(
                    p_floor_now,
                    p_engage0 + ramp * max(0.0, p_target_active - p_engage0),
                )

            tau_track = 2.0 if in_cold else 4.0
            delta_v = a_max * dt_eff

            if p_prev < max(0.9 * p_engage0, 1e-4):
                # First engaged tick from 0 W: curvature-feasible positive turn-on with exact applied slope
                p_cmd = p_engage0
                next_cmd_rate = (p_cmd - p_prev) / dt_eff
                next_cmd_power = p_cmd
            else:
                p_cur = p_prev
                v_prev = v_applied_prev
                v_des = min(max((p_ramped - p_cur) / tau_track, -v_max), v_max)
                # Discrete curvature-feasible braking envelope above `p_floor_now` so approaching
                # the active floor never hits a hard post-curvature floor discontinuity (+0.87 W/s^2).
                dist_to_floor = max(p_cur - p_floor_now, 0.0)
                v_brake_floor = -(
                    -delta_v + math.sqrt(delta_v * delta_v + 2.0 * a_max * dist_to_floor)
                )
                v_des = max(v_des, v_brake_floor)
                v_new = min(max(v_des, v_prev - delta_v), v_prev + delta_v)
                v_new = min(max(v_new, -v_max), v_max)
                p_cmd = max(min(p_engage0, 1.05e-3), p_cur + v_new * dt_eff)
                next_cmd_rate = (p_cmd - p_cur) / dt_eff
                next_cmd_power = p_cmd

        guard = apply_physical_guards(
            raw_power_w=p_cmd,
            state=state,
            belief=design_belief,
            config=self._config,
            mode=mode,
            dt_s=dt_eff,
            observed_cooling_rate_k_per_s=obs_cool_rate,
            no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
            no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
            cold_no_reversal_max_factor=self._planner_cfg.cold_no_reversal_max_factor,
            posterior_cov=design_cov,
            ignore_slew=(mode == "stop" and self._planner_cfg.max_slew_bypass_on_stop),
            latched_trip=self._tripped,
        )
        if curvature_infeasible_at_zero:
            guard = replace(guard, reason=f"{guard.reason}+curvature_infeasible_at_zero")
        if (
            (guard.no_reversal_capped or guard.heater_guard_capped or guard.envelope_capped)
            and guard.power_w < p_cmd - 1e-12
        ):
            guard = replace(guard, reason=f"{guard.reason}+safety_cap_nominal_w={p_cmd:.17g}")
        if mutate:
            self._cmd_power_w = next_cmd_power
            self._cmd_rate_w_per_s = next_cmd_rate
            if guard.actuator_mode == "TRIP":
                self._latch_trip(
                    state=state,
                    belief=live_belief,
                    reason=f"guard_trip:{guard.reason}",
                )
            if self._lifecycle_phase == "TERMINAL_RAMP_DOWN":
                self._ramp_power_ceiling_w = min(self._ramp_power_ceiling_w, guard.power_w)
            # Prevent tracker windup whenever hardware/thermal/no-reversal caps clamp output
            if abs(guard.power_w - self._cmd_power_w) > 1e-6:
                rate_clamped = (guard.power_w - p_prev) / dt_eff
                a_lim = max(self._planner_cfg.max_power_accel_w_per_s2, 1e-3) * dt_eff
                self._cmd_rate_w_per_s = min(
                    max(rate_clamped, self._cmd_rate_w_per_s - a_lim),
                    self._cmd_rate_w_per_s + a_lim,
                )
                self._cmd_power_w = guard.power_w
        return guard

    def _evaluate_zero_load_settlement(
        self,
        state: PlantState,
        live_belief: BeliefSnapshot,
        ledger: ObservationLedger | None = None,
    ) -> SettlementWitness:
        """Evaluate disjoint cycle-averaged `T2` block drift + environmental displacement bounds.

        Always returns a `SettlementWitness` (never silently treating missing channels,
        missing dual-branch `P_a`/`P_b` OFF measurements, non-cold domain, external status
        inhibit/TRIP, or telemetry gaps as settled or `0.0 mK` environmental displacement).
        """
        zero_load_dur = max(0.0, float(state.now_s) - self._zero_load_start_s)
        branch_a_off = branch_b_off = False
        t_raw_min = float(self._t2_raw_min_k) if math.isfinite(self._t2_raw_min_k) else None
        t_now = float(state.now_s)
        t1_sorted = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_t1
                if ts <= t_now + 1e-9 and math.isfinite(ts) and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        tscr_sorted = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_tscr
                if ts <= t_now + 1e-9 and math.isfinite(ts) and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        t1_val = (
            float(np.mean([v for _, v in t1_sorted[-30:]]))
            if t1_sorted
            else (float(state.t1_latest_k) if state.t1_latest_k is not None else None)
        )
        tscr_val = (
            float(np.mean([v for _, v in tscr_sorted[-30:]]))
            if tscr_sorted
            else (float(state.t_screen_latest_k) if state.t_screen_latest_k is not None else None)
        )

        min_block_s = max(float(self._planner_cfg.settle_block_s), 60.0)
        max_gap_s = max(2.0, 4.0 * float(self._config.ls218_poll_interval_s))
        max_p_gap_s = max(2.0, 4.0 * float(self._config.keithley_poll_interval_s))
        env_stale_limit_s = 60.0

        def _unresolved(
            reason: str,
            *,
            status: Literal["not_reached", "unresolved_settlement"] = "unresolved_settlement",
            t_min_init_val: float | None = None,
            t_min_sd_val: float | None = None,
            block_drift_val: float | None = None,
            drift_u95_val: float | None = None,
            env_u_val: float | None = None,
        ) -> SettlementWitness:
            return SettlementWitness(
                settled=False,
                status=status,
                t_min_initial_k=t_min_init_val,
                t_min_initial_sd_k=t_min_sd_val,
                t_raw_min_k=float(t_raw_min) if t_raw_min is not None else None,
                block_drift_k=block_drift_val,
                block_drift_upper_95_k=drift_u95_val,
                env_displacement_upper_k=env_u_val,
                zero_load_duration_s=zero_load_dur,
                branch_a_off_confirmed=branch_a_off,
                branch_b_off_confirmed=branch_b_off,
                t1_at_settle_k=t1_val,
                t_screen_at_settle_k=tscr_val,
                reason=reason,
            )

        ext_perm = validate_external_actuator_permission(state)
        if self._tripped or self._external_status_inhibited or not ext_perm.nominal_completion_allowed:
            return _unresolved("external_actuator_inhibit_or_trip")

        if not _simulator_power_is_off(state):
            return _unresolved("branches_not_confirmed_off")

        b_eff = min(0.5 * zero_load_dur, 300.0)
        if ledger is None:
            return _unresolved("dual_branch_off_unconfirmed:missing_ledger")

        enough_time = b_eff >= min_block_s - 1e-6
        off_w = verify_dual_branch_off(
            ledger,
            t_off_s=self._zero_load_start_s,
            t_end_s=t_now,
            max_gap_s=max_p_gap_s,
            block_s=b_eff if enough_time else None,
        )
        branch_a_off = off_w.branch_a_confirmed
        branch_b_off = off_w.branch_b_confirmed
        if not enough_time:
            return _unresolved(
                f"insufficient_zero_load_duration:dur={zero_load_dur:.1f}s", status="not_reached",
            )
        if not off_w.confirmed:
            return _unresolved(f"dual_branch_off_unconfirmed:{off_w.reason}")

        # Require qualified prior descent/terminal-ramp lifecycle before claiming BASE_SETTLED
        if not (self._emitted_active_tick or math.isfinite(self._ramp_start_s)):
            return _unresolved("unqualified_prior_descent_for_settlement")

        # Pin trailing disjoint blocks strictly to [t_now - 2L, t_now - L) and [t_now - L, t_now]
        b1_start = t_now - 2.0 * b_eff
        b1_end = t_now - b_eff
        b2_start = b1_end
        b2_end = t_now

        b1_raw = [
            (ts, v)
            for ts, v in self._zl_t2
            if (b1_start - 1e-9) <= ts < (b1_end - 1e-9)
        ]
        b2_raw = [
            (ts, v)
            for ts, v in self._zl_t2
            if (b2_start - 1e-9) <= ts <= (b2_end + 1e-9)
        ]
        b1_ok, b1_gap, b1_s = _check_block_density_and_gaps(
            b1_raw,
            start_s=b1_start,
            end_s=b1_end,
            max_gap_s=max_gap_s,
            min_samples=10,
        )
        b2_ok, b2_gap, b2_s = _check_block_density_and_gaps(
            b2_raw,
            start_s=b2_start,
            end_s=b2_end,
            max_gap_s=max_gap_s,
            min_samples=10,
        )
        fresh_t2 = bool(b2_s) and ((t_now - b2_s[-1][0]) <= max_gap_s + 1e-9)

        if not (b1_ok and b2_ok and fresh_t2):
            return _unresolved(
                f"t2_block_gap_or_sparsity_violation:"
                f"n1={len(b1_s)}_gap1={b1_gap:.2f}s_n2={len(b2_s)}_gap2={b2_gap:.2f}s_"
                f"max_gap={max_gap_s:.2f}s"
            )

        m1 = float(np.mean([v for _, v in b1_s]))
        m2 = float(np.mean([v for _, v in b2_s]))
        block_drift = abs(m2 - m1)
        se_diff, se_2b = _ou_block_diff_se_k(
            block_dur_s=b_eff,
            b1_samples=b1_s,
            b2_samples=b2_s,
            ou_k=self._estimator.noise.ou_k,
            ou_tau_s=self._estimator.noise.ou_tau_s,
            white_k=self._estimator.noise.white_k,
        )
        drift_u95 = block_drift + 1.6448536269514722 * se_diff
        t_min_init = 0.5 * (m1 + m2)
        t_min_sd = se_2b

        # Cold-domain guard: flat warm plateaus (e.g. 90 K) MUST NEVER certify BASE_SETTLED
        cold_max_k = max(float(self._config.t_domain_min_k) + 15.5, DEFAULT_SETTLE_COLD_MAX_K)
        if not (T_MIN_K <= t_min_init <= cold_max_k):
            return _unresolved(
                f"settlement_t_min_outside_cold_domain:t_min={t_min_init:.3f}K>{cold_max_k:.1f}K",
                t_min_init_val=t_min_init,
                t_min_sd_val=t_min_sd,
                block_drift_val=block_drift,
                drift_u95_val=drift_u95,
                env_u_val=None,
            )

        # Strict environmental settlement evidence: NEVER treat missing/stale T_screen or T1 as 0 mK!
        scr_recent = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_tscr
                if (t_now - env_stale_limit_s - 1e-9) <= ts <= (t_now + 1e-9)
                and math.isfinite(ts)
                and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        has_valid_tscr = (
            len(scr_recent) >= 4
            and (scr_recent[-1][0] - scr_recent[0][0]) >= 5.0
            and (t_now - scr_recent[-1][0]) <= env_stale_limit_s + 1e-9
        )

        t1_recent = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_t1
                if (t_now - env_stale_limit_s - 1e-9) <= ts <= (t_now + 1e-9)
                and math.isfinite(ts)
                and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        has_valid_t1 = (
            len(t1_recent) >= 4
            and (t1_recent[-1][0] - t1_recent[0][0]) >= 5.0
            and (t_now - t1_recent[-1][0]) <= env_stale_limit_s + 1e-9
        )

        if not has_valid_tscr or not has_valid_t1:
            return _unresolved(
                "missing_environmental_settlement_evidence",
                t_min_init_val=t_min_init,
                t_min_sd_val=t_min_sd,
                block_drift_val=block_drift,
                drift_u95_val=drift_u95,
                env_u_val=None,
            )

        # Remaining TRANSIENT environmental & fixture thermal tail (never counting static B_obj gradient!)
        eps_a = (
            math.exp(float(np.clip(live_belief.param_post_mean[IDX_LN_RAD], -14.0, 0.0)))
            if len(live_belief.param_post_mean) == N_ASSEMBLY_PARAMS
            else float(self._config.assembly_prior.rad_eps_a_m2_mean)
        )
        dt_scr_s = scr_recent[-1][0] - scr_recent[0][0]
        scr_cool_rate = max(0.0, (scr_recent[0][1] - scr_recent[-1][1]) / dt_scr_s)
        t_scr_mean = float(np.mean([v for _, v in scr_recent]))
        dt_scr_rem = min(25.0, scr_cool_rate * 180.0)
        dq_rad_rem = eps_a * SIGMA_SB * 4.0 * (max(t_scr_mean, 20.0) ** 3) * dt_scr_rem

        dq_t1_rem = 0.0
        if has_valid_t1:
            dt_t1_s = t1_recent[-1][0] - t1_recent[0][0]
            t1_cool_rate = max(0.0, (t1_recent[0][1] - t1_recent[-1][1]) / dt_t1_s)
            dq_t1_rem = 0.002 * min(10.0, t1_cool_rate * 120.0)

        # Remaining transient fixture enthalpy discharge C_fix(T) * max(0, -dTf_top/dt)
        # Fail closed on missing or stale Tf_top (matches evaluator.py:3745 identically!)
        tf_recent = sorted(
            (
                (float(ts), float(v))
                for ts, v in self._zl_tf_top
                if (t_now - env_stale_limit_s - 1e-9) <= ts <= (t_now + 1e-9)
                and math.isfinite(ts)
                and math.isfinite(v)
            ),
            key=lambda p: p[0],
        )
        if (
            len(tf_recent) < 6
            or (tf_recent[-1][0] - tf_recent[0][0]) < 10.0
            or (t_now - tf_recent[-1][0]) > env_stale_limit_s + 1e-9
        ):
            return _unresolved(
                "missing_or_stale_tf_top_for_settlement",
                t_min_init_val=t_min_init,
                t_min_sd_val=t_min_sd,
                block_drift_val=block_drift,
                drift_u95_val=drift_u95,
                env_u_val=None,
            )
        tf_head = float(np.mean([v for _, v in tf_recent[: len(tf_recent) // 2]]))
        tf_tail = float(np.mean([v for _, v in tf_recent[len(tf_recent) // 2 :]]))
        dt_tf_s = max(0.5 * (tf_recent[-1][0] - tf_recent[0][0]), 5.0)
        tf_cool_rate = max(0.0, (tf_head - tf_tail) / dt_tf_s)
        c_fix_cold = self._local_updated_capacity_j_per_k(max(t_min_init, 2.5), live_belief)
        dq_tail_rem = c_fix_cold * tf_cool_rate

        q2_4p5, _ = _interp_q2_and_sd(4.5, live_belief)
        s_cold = max(
            0.5,
            max(q2_4p5 - max(live_belief.background_mean_w, 0.0), 0.5)
            / max(4.5 - t_min_init, 0.5),
        )
        env_u_k = (dq_rad_rem + dq_t1_rem + dq_tail_rem) / s_cold

        if (
            block_drift <= self._planner_cfg.settle_drift_tol_k
            and drift_u95 <= self._planner_cfg.settle_drift_tol_k
            and env_u_k <= self._planner_cfg.settle_env_tol_k
        ):
            return SettlementWitness(
                settled=True,
                status="settled",
                t_min_initial_k=t_min_init,
                t_min_initial_sd_k=t_min_sd,
                t_raw_min_k=float(t_raw_min) if t_raw_min is not None else None,
                block_drift_k=block_drift,
                block_drift_upper_95_k=drift_u95,
                env_displacement_upper_k=env_u_k,
                zero_load_duration_s=zero_load_dur,
                branch_a_off_confirmed=True,
                branch_b_off_confirmed=True,
                t1_at_settle_k=t1_val,
                t_screen_at_settle_k=tscr_val,
                reason=(
                    f"settled_within_bounds:drift={block_drift * 1e3:.2f}mK_"
                    f"drift_u95={drift_u95 * 1e3:.2f}mK_"
                    f"env_u={env_u_k * 1e3:.2f}mK_dur={zero_load_dur:.0f}s"
                ),
            )

        return _unresolved(
            f"bounds_exceed_tolerance:drift={block_drift * 1e3:.2f}mK_"
            f"drift_u95={drift_u95 * 1e3:.2f}mK_env_u={env_u_k * 1e3:.2f}mK",
            t_min_init_val=t_min_init,
            t_min_sd_val=t_min_sd,
            block_drift_val=block_drift,
            drift_u95_val=drift_u95,
            env_u_val=env_u_k,
        )

    def _certifiable_active_window(
        self,
        *,
        state: PlantState,
        belief: BeliefSnapshot,
        cooling_rate_k_per_s: float,
    ) -> WindowDecision:
        """Compute `WindowDecision` at `state.last_applied_power_w` for exact Lean parity."""
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        rem_h = max(self._config.max_horizon_s - state.now_s, self._config.dt_control_s)
        return select_window(
            now_s=state.now_s,
            temp_k=t2_cur,
            cooling_rate_k_per_s=cooling_rate_k_per_s,
            belief=belief,
            config=self._config,
            physics=self._win_phys,
            remaining_horizon_s=rem_h,
            applied_power_w=state.last_applied_power_w,
        )

    def _serialize_evaluated_candidates(
        self,
        evals: Sequence[_MenuCandidateEval],
        *,
        state: PlantState,
        live_belief: BeliefSnapshot,
        dt_s: float,
        obs_cool_rate: float,
    ) -> list[dict[str, Any]]:
        """Serialize every evaluated menu candidate AT exact decision time for M5 certification."""
        out: list[dict[str, Any]] = []
        for e in evals:
            preview_guard = self._compute_smooth_command(
                target_power_w=e.target_power_w,
                state=state,
                live_belief=live_belief,
                mode=e.mode,
                dt_s=dt_s,
                obs_cool_rate=obs_cool_rate,
                mutate=False,
            )
            obj = float(e.objective_j)
            half_w = max(1e-5, 1e-4 * abs(obj))
            cost_lo = max(0.0, obj - half_w)
            cost_hi = obj + half_w
            out.append(
                {
                    "menu_id": str(e.menu_id),
                    "mode": str(e.mode),
                    "target_power_w": float(e.target_power_w),
                    "executed_power_w": float(preview_guard.power_w),
                    "objective_j": obj,
                    "cost_lo": float(cost_lo),
                    "cost_hi": float(cost_hi),
                    "window_duration_s": float(e.window_decision.duration_s),
                    "window_status": str(e.window_decision.status),
                    "guard_reason": str(preview_guard.reason),
                }
            )
        return out

    def _record_trace(
        self,
        state: PlantState,
        action: ControlAction,
        belief: BeliefSnapshot,
        elapsed_ms: float | None = None,
        *,
        replanned: bool,
        actual_replan_dt_s: float | None,
        decision_kind: DecisionKind,
        applied_interval_s: tuple[float, float],
        evaluated_candidates: Sequence[dict[str, Any]] = (),
    ) -> None:
        clock_witness_dict: dict[str, Any] | None = None
        deadline_fb_triggered = bool(action.fallback_used)
        deferred_for_budget = False
        if self._active_clock_ctx is not None:
            t_end = self._read_clock_stage("t_end")
            if isinstance(self._clock, RecordedClock):
                self._clock.end_tick()
            ctx = self._active_clock_ctx
            self._active_clock_ctx = None
            t_start = float(ctx["t_start"])
            elapsed_ms = (t_end - t_start) * 1000.0
            witness = build_tick_clock_witness(
                tick_index=int(ctx["tick_index"]),
                now_s=float(ctx["now_s"]),
                config_digest=str(ctx["config_digest"]),
                publication_digest=str(ctx["publication_digest"]),
                t_start_monotonic_s=t_start,
                t_post_infer_s=ctx["t_post_infer"],
                t_budget_check_s=ctx["t_budget_check"],
                t_post_plan_s=ctx["t_post_plan"],
                t_end_monotonic_s=t_end,
                stage_labels=ctx["stages"],
                deadline_budget_ms=float(self._planner_cfg.deadline_ms),
                defer_budget_frac=DEFAULT_DEFER_BUDGET_FRAC,
                had_prior_decision=bool(ctx["had_prior_decision"]),
            )
            clock_witness_dict = witness.to_dict()
            deadline_fb_triggered = witness.deadline_fallback_triggered
            deferred_for_budget = witness.deferred_for_budget
        elif elapsed_ms is None:
            elapsed_ms = 0.0
        limiting_group = ""
        limiting_gain_mw = 0.0
        if belief.q2_conditional_sd_gain_by_group_mw:
            limiting_group, limiting_gain_mw = max(
                belief.q2_conditional_sd_gain_by_group_mw.items(),
                key=lambda kv: kv[1],
            )
        stop_status = (
            action.stopping_decision.status if action.stopping_decision is not None else "continue"
        )
        refinement_status = (
            self._refinement_diagnostic.status
            if self._refinement_diagnostic is not None
            else "continue"
        )
        record: dict[str, Any] = {
            "now_s": float(state.now_s),
            "applied_interval_s": [float(applied_interval_s[0]), float(applied_interval_s[1])],
            "dt_control_s": float(self._config.dt_control_s),
            "decision_period_s": float(self._planner_cfg.decision_period_s),
            "decision_kind": decision_kind,
            "replanned": bool(replanned),
            "actual_replan_dt_s": (
                float(actual_replan_dt_s) if actual_replan_dt_s is not None else None
            ),
            "lifecycle_phase": action.lifecycle_phase,
            "menu_id": action.menu_id,
            "mode": action.mode,
            "actuator_mode": action.actuator_mode,
            "engaged": bool(self._engaged),
            "power_w": float(action.power_w),
            "last_applied_power_w": float(state.last_applied_power_w),
            "power_a_w": float(state.power_a_w),
            "power_b_w": float(state.power_b_w),
            "evaluated_candidates": tuple(evaluated_candidates),
            "window_choice": (
                {
                    "duration_s": float(action.window_decision.duration_s),
                    "status": str(action.window_decision.status),
                }
                if action.window_decision is not None
                else None
            ),
            "window_duration_s": (
                float(action.window_decision.duration_s)
                if action.window_decision is not None
                else None
            ),
            "window_status": (
                action.window_decision.status if action.window_decision is not None else None
            ),
            "stopping_status": stop_status,
            "refinement_status": refinement_status,
            "q2_certified": bool(stop_status == "target_reached"),
            "limiting_group": limiting_group,
            "limiting_gain_mw": float(limiting_gain_mw),
            "cold_margin_w": float(self._last_cold_margin_w),
            "cold_resolution_feasible": bool(self._last_cold_feasible),
            "evidence_event_count": int(action.evidence_event_count),
            "no_reversal_capped": bool(action.no_reversal_capped),
            "fallback_used": bool(action.fallback_used),
            "deadline_fallback_triggered": bool(deadline_fb_triggered),
            "deferred_for_budget": bool(deferred_for_budget),
            "clock_witness": clock_witness_dict,
            "tick_ms": float(elapsed_ms),
        }
        self._last_decision_record = record
        self.trace.append(record)
        if math.isfinite(state.last_applied_power_w):
            self._prev_applied_power_w = max(0.0, float(state.last_applied_power_w))
            self._prev_applied_dt_s = max(
                float(applied_interval_s[1]) - float(applied_interval_s[0]),
                float(self._config.dt_control_s),
            )

    def _interrupt_external_status(
        self,
        state: PlantState,
        belief: BeliefSnapshot,
        ledger: ObservationLedger,
        *,
        reason: str,
        latch_trip: bool,
        applied_interval_s: tuple[float, float] | None,
        fallback_used: bool,
    ) -> ControlAction:
        """End the interrupted pass and clear any nominal completion evidence."""
        if latch_trip:
            menu_id = "trip"
            stopping = self._latch_trip(state=state, belief=belief, reason=reason)
        else:
            menu_id = "external_status_inhibit"
            self._external_status_inhibited = True
            self._external_inhibit_reason = reason
            if applied_interval_s is not None:
                self._record_lifecycle_event(state.now_s, "EXTERNAL_STATUS_INHIBIT")
            stopping = self._build_incomplete_stopping(belief, reason)
            self._active_stopping = stopping
            if self._settlement_witness is not None:
                self._settlement_witness = replace(
                    self._settlement_witness, settled=False, status="unresolved_settlement", reason=reason,
                )
        self._active_reason = reason
        self._stopped = True
        self._lifecycle_phase = "RUN_COMPLETE"
        self._last_safe_power_w = self._cmd_power_w = self._cmd_rate_w_per_s = 0.0
        action = ControlAction(
            power_w=0.0,
            mode="stop",
            reason=reason,
            menu_id=menu_id,
            no_reversal_capped=False,
            fallback_used=fallback_used,
            window_decision=self._active_window,
            stopping_decision=stopping,
            evidence_event_count=ledger.unique_count,
            actuator_mode="TRIP",
            lifecycle_phase="RUN_COMPLETE",
            settlement_witness=self._settlement_witness,
        )
        if applied_interval_s is not None:
            self._record_trace(
                state, action, belief, replanned=False, actual_replan_dt_s=None,
                decision_kind="trip", applied_interval_s=applied_interval_s,
            )
        return action

    def _deadline_fallback(
        self,
        state: PlantState,
        belief: BeliefSnapshot,
        dt_s: float,
        obs_cool_rate: float,
        ledger: ObservationLedger,
        t0: float,
        applied_interval_s: tuple[float, float],
    ) -> ControlAction:
        """Verified safe fallback when wall-clock tick approaches/exceeds deadline_ms.

        Matches `ClosedLoop.lean::safeFallbackPowerRat`:
        - Computes `target_fallback = max(0.0, last_applied - slew_down * dt)` strictly from
          previous applied power `state.last_applied_power_w` (and `0.0 W` in zero-load /
          settled / complete phases).
        - Applies hard physical guards on top; empty admissible corridor or thermal violation
          latches `ActuatorMode = "TRIP"` (`0.0 W`).
        - If fallback drives power to `0.0 W` during `ACTIVE_CONTINUOUS_HEATING`, records an
          explicit protective interruption (`deadline_fallback_protective_zero`) without
          inventing a retrospective terminal ramp so continuity auditing catches it honestly.
        """
        dt_eff = max(float(dt_s), 1e-3)
        permission = validate_external_actuator_permission(state)
        if permission.latch_trip or permission.inhibit or self._external_status_inhibited:
            reason = (
                f"external_actuator_trip:{permission.reason}" if permission.latch_trip
                else self._external_inhibit_reason or f"external_status_inhibit:{permission.reason}"
            )
            return self._interrupt_external_status(
                state, belief, ledger, reason=reason, latch_trip=permission.latch_trip,
                applied_interval_s=applied_interval_s, fallback_used=True,
            )

        last_applied = (
            max(0.0, float(state.last_applied_power_w))
            if math.isfinite(state.last_applied_power_w)
            else 0.0
        )
        zero_load_phase = self._lifecycle_phase in (
            "ZERO_LOAD_COOLDOWN_SETTLE",
            "BASE_SETTLED",
            "RUN_COMPLETE",
        )
        target_fallback = (
            0.0
            if (zero_load_phase or not permission.heat_allowed or self._tripped)
            else max(0.0, last_applied - self._config.slew_down_w_per_s * dt_eff)
        )
        design_belief, _, design_cov = self._design_belief_and_posterior(belief)
        guard = apply_physical_guards(
            raw_power_w=target_fallback,
            state=state,
            belief=design_belief,
            config=self._config,
            mode="stop" if self._tripped else self._active_mode,
            dt_s=dt_eff,
            observed_cooling_rate_k_per_s=obs_cool_rate,
            no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
            no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
            cold_no_reversal_max_factor=self._planner_cfg.cold_no_reversal_max_factor,
            posterior_cov=design_cov,
            ignore_slew=zero_load_phase and last_applied <= 1e-12,
            latched_trip=self._tripped,
        )
        if guard.actuator_mode == "TRIP":
            self._latch_trip(
                state=state,
                belief=belief,
                reason=f"deadline_fallback_trip:{guard.reason}",
            )

        # Fix #4 (Astra #15 #3): sync _cmd_power_w to guarded fallback and zero tracker velocity
        # without altering the emitted fallback command (preserves Lean safeFallbackPowerRat!).
        self._last_safe_power_w = guard.power_w
        self._cmd_power_w = guard.power_w
        self._cmd_rate_w_per_s = 0.0
        if self._lifecycle_phase == "TERMINAL_RAMP_DOWN":
            self._ramp_power_ceiling_w = min(self._ramp_power_ceiling_w, guard.power_w)

        protective_zero = (
            not self._tripped
            and self._lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING"
            and guard.power_w <= 1e-12
        )
        if protective_zero:
            self._record_lifecycle_event(state.now_s, "DEADLINE_FALLBACK_PROTECTIVE_ZERO")
            reason = "deadline_fallback_protective_zero"
        else:
            reason = f"deadline_guard_fallback:{guard.reason}"

        action = ControlAction(
            power_w=guard.power_w,
            mode="stop" if self._tripped else self._active_mode,
            reason=reason,
            menu_id="trip" if self._tripped else "deadline_fallback",
            no_reversal_capped=guard.no_reversal_capped,
            fallback_used=True,
            window_decision=None,
            stopping_decision=self._active_stopping if self._tripped else None,
            evidence_event_count=ledger.unique_count,
            actuator_mode=guard.actuator_mode,
            lifecycle_phase=self._lifecycle_phase,
            settlement_witness=self._settlement_witness,
        )
        self._record_trace(
            state,
            action,
            belief,
            replanned=False,
            actual_replan_dt_s=None,
            decision_kind="trip" if self._tripped else "fallback",
            applied_interval_s=applied_interval_s,
            evaluated_candidates=(),
        )
        return action

    def _live_best_marginal_gain(
        self,
        state: PlantState,
        live_belief: BeliefSnapshot,
        evals: list[_MenuCandidateEval],
    ) -> float:
        """Standardized live refinement diagnostic identical between `Oed2Planner` and `B3Frozen`."""
        if not evals:
            return 0.0
        if type(self) is Oed2Planner:
            return max((e.marginal_gain_w_per_hr for e in evals), default=0.0)
        chosen = min(evals, key=lambda e: e.objective_j)
        rem_h = max(self._config.max_horizon_s - state.now_s, self._config.dt_control_s)
        horizon_s = min(self._planner_cfg.plan_horizon_s, rem_h)
        gain_live = predict_information_gain(
            belief=live_belief,
            candidate_power_w=chosen.horizon_mean_power_w,
            horizon_s=horizon_s,
            local_state=state,
            config=self._config,
            posterior_cov=self._estimator.posterior_cov,
            posterior_mean=self._estimator.posterior_mean,
            prior=self._estimator.prior,
            noise_params=self._estimator.noise,
            has_fixture_sensor=state.tf_bot_latest_k is not None,
        )
        return float(gain_live.sd_reduction_rms_w / max(horizon_s / 3600.0, 1e-6))

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        permission = validate_external_actuator_permission(state)
        now_raw = getattr(state, "now_s", None)
        if (
            not isinstance(now_raw, (int, float, np.floating, np.integer))
            or isinstance(now_raw, (bool, np.bool_))
            or not math.isfinite(now_raw)
        ):
            return self._interrupt_external_status(
                state, self._estimator.snapshot(), ledger,
                reason="external_status_inhibit:invalid_state_clock",
                latch_trip=False, applied_interval_s=None, fallback_used=False,
            )

        tick_idx = self._tick_counter
        self._tick_counter += 1
        cfg_digest = compute_clock_config_digest(
            self._config,
            self._planner_cfg,
            defer_budget_frac=DEFAULT_DEFER_BUDGET_FRAC,
        )
        pub_digest = compute_tick_publication_digest(
            tick_index=tick_idx,
            state=state,
            new_events=new_events,
            ledger_unique_count=ledger.unique_count,
        )
        if isinstance(self._clock, RecordedClock):
            self._clock.begin_tick(
                tick_index=tick_idx,
                now_s=float(state.now_s),
                config_digest=cfg_digest,
                publication_digest=pub_digest,
            )
        self._active_clock_ctx = {
            "tick_index": tick_idx,
            "now_s": float(state.now_s),
            "config_digest": cfg_digest,
            "publication_digest": pub_digest,
            "t_start": None,
            "t_post_infer": None,
            "t_budget_check": None,
            "t_post_plan": None,
            "t_end": None,
            "stages": [],
            "had_prior_decision": self._last_decision_t2_k is not None,
        }
        t0 = self._read_clock_stage("t_start")
        if self._last_tick_s is None:
            t_prev_s = (
                max(0.0, float(state.now_s) - self._config.dt_control_s)
                if state.now_s > 0.0
                else 0.0
            )
            dt_s = self._config.dt_control_s
        else:
            t_prev_s = float(self._last_tick_s)
            dt_s = max(state.now_s - t_prev_s, self._config.dt_control_s)
        applied_interval = (t_prev_s, float(state.now_s))
        self._last_tick_s = float(state.now_s)

        if permission.latch_trip or permission.inhibit or self._external_status_inhibited:
            reason = (
                f"external_actuator_trip:{permission.reason}" if permission.latch_trip
                else self._external_inhibit_reason or f"external_status_inhibit:{permission.reason}"
            )
            return self._interrupt_external_status(
                state, self._estimator.snapshot(), ledger, reason=reason, latch_trip=permission.latch_trip,
                applied_interval_s=applied_interval, fallback_used=False,
            )

        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )

        # 1. Track fresh deduplicated T2 conversions and settlement channel buffers
        fresh_t2_conv = self._ingest_lifecycle_samples(state, new_events)

        # 2. Sequential Bayesian belief update (strict causality & dedup)
        target_win_s: float | None = None
        if self._lifecycle_phase in ("ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED"):
            target_win_s = 30.0
        elif (
            self._active_window is not None
            and self._active_window.status == "within_model_budget"
        ):
            target_win_s = (
                max(self._active_window.duration_s, 15.0)
                if t2_cur > self._planner_cfg.cold_brake_entry_k
                else self._active_window.duration_s
            )
        self._confirmation_window_target_s = target_win_s
        belief = self._estimator.update(
            state,
            new_events,
            ledger,
            target_window_s=target_win_s,
        )
        obs_cool_rate = self._estimator.latest_cooling_rate_k_per_s

        _, thermal_trip = _warm_heater_safe_cap_w(state, self._config)
        if thermal_trip and not self._tripped:
            self._latch_trip(
                state=state,
                belief=belief,
                reason="emergency_heater_thermal_trip",
            )

        if self._tripped or self._stopped:
            if self._tripped:
                self._latch_trip(
                    state=state,
                    belief=belief,
                    reason="heater_thermal_trip_latched",
                )
            design_belief, _, design_cov = self._design_belief_and_posterior(belief)
            stop_guard = apply_physical_guards(
                raw_power_w=0.0,
                state=state,
                belief=design_belief,
                config=self._config,
                mode="stop",
                dt_s=dt_s,
                observed_cooling_rate_k_per_s=obs_cool_rate,
                posterior_cov=design_cov,
                ignore_slew=self._planner_cfg.max_slew_bypass_on_stop,
                latched_trip=self._tripped,
            )
            self._last_safe_power_w = stop_guard.power_w
            action = ControlAction(
                power_w=stop_guard.power_w,
                mode="stop",
                reason="heater_thermal_trip_latched" if self._tripped else self._active_reason,
                menu_id="trip" if self._tripped else "run_complete",
                no_reversal_capped=stop_guard.no_reversal_capped,
                fallback_used=False,
                window_decision=self._active_window,
                stopping_decision=self._active_stopping,
                evidence_event_count=ledger.unique_count,
                actuator_mode=stop_guard.actuator_mode,
                lifecycle_phase="RUN_COMPLETE",
                settlement_witness=self._settlement_witness,
            )
            self._record_trace(
                state,
                action,
                belief,
                replanned=False,
                actual_replan_dt_s=None,
                decision_kind="trip" if self._tripped else "zero_load_settle",
                applied_interval_s=applied_interval,
            )
            return action

        self._last_cold_margin_w, self._last_cold_feasible = self._compute_cold_feasibility(
            state, belief, self._estimator.posterior_cov
        )

        # 4. Bind the frozen settlement to continuous OFF through the completion tick.
        #    This check precedes the deadline fallback, preserving E = t_B + dt.
        if self._lifecycle_phase == "BASE_SETTLED":
            witness = self._settlement_witness
            off_failure = None
            if witness is None or not witness.settled:
                off_failure = "missing_settlement_witness_at_completion"
            elif not _simulator_power_is_off(state):
                off_failure = "applied_power_not_off_at_completion"
            else:
                off = verify_dual_branch_off(
                    ledger,
                    t_off_s=self._zero_load_start_s,
                    t_end_s=float(state.now_s),
                    max_gap_s=max(2.0, 4.0 * float(self._config.keithley_poll_interval_s)),
                )
                if not off.confirmed:
                    off_failure = f"dual_branch_off_unconfirmed_at_completion:{off.reason}"

            self._lifecycle_phase = "RUN_COMPLETE"
            self._stopped = True
            self._active_mode = "stop"
            self._active_menu_id = "run_complete"
            self._record_lifecycle_event(state.now_s, "RUN_COMPLETE")
            if off_failure is not None:
                self._frozen_descent_belief = None
                if witness is not None:
                    self._settlement_witness = replace(
                        witness,
                        settled=False,
                        status="unresolved_settlement",
                        branch_a_off_confirmed=False,
                        branch_b_off_confirmed=False,
                        reason=off_failure,
                    )
                stop_dec = self._build_incomplete_stopping(belief, off_failure)
            else:
                stop_dec = evaluate_stopping_rule(
                    state=state,
                    belief=belief,
                    config=self._config,
                    planner_cfg=self._planner_cfg,
                    best_marginal_gain_w_per_hr=0.0,
                    has_improving_action=False,
                    observed_cooling_rate_k_per_s=obs_cool_rate,
                )
            self._active_stopping = stop_dec
            self._active_reason = (
                f"run_complete:{off_failure or 'settled'}:"
                f"{stop_dec.status}"
            )
            action = ControlAction(
                power_w=0.0,
                mode="stop",
                reason=self._active_reason,
                menu_id="run_complete",
                no_reversal_capped=False,
                fallback_used=False,
                window_decision=self._active_window,
                stopping_decision=stop_dec,
                evidence_event_count=ledger.unique_count,
                actuator_mode="TRACK",
                lifecycle_phase="RUN_COMPLETE",
                settlement_witness=self._settlement_witness,
            )
            self._record_trace(
                state,
                action,
                belief,
                replanned=False,
                actual_replan_dt_s=None,
                decision_kind="zero_load_settle",
                applied_interval_s=applied_interval,
            )
            return action

        t_post_infer = self._read_clock_stage("t_post_infer")
        if (t_post_infer - t0) * 1000.0 > self._planner_cfg.deadline_ms:
            return self._deadline_fallback(
                state, belief, dt_s, obs_cool_rate, ledger, t0, applied_interval
            )

        # 5. Phase: ZERO_LOAD_COOLDOWN_SETTLE -> record zero-load descent until BASE_SETTLED
        if self._lifecycle_phase == "ZERO_LOAD_COOLDOWN_SETTLE":
            witness = self._evaluate_zero_load_settlement(state, belief, ledger)
            zero_load_dur = max(0.0, float(state.now_s) - self._zero_load_start_s)
            hit_cap = (
                zero_load_dur >= self._planner_cfg.max_settle_s
                or state.done
                or state.now_s >= self._config.max_horizon_s - self._config.dt_control_s
            )
            if witness.settled:
                self._settlement_witness = witness
                self._frozen_descent_belief = belief
                self._lifecycle_phase = "BASE_SETTLED"
                self._record_lifecycle_event(state.now_s, "BASE_SETTLED")
                action = ControlAction(
                    power_w=0.0,
                    mode="zero_load_settle",
                    reason=f"base_settled:{witness.reason}",
                    menu_id="base_settled",
                    no_reversal_capped=False,
                    fallback_used=False,
                    window_decision=self._active_window,
                    stopping_decision=self._active_stopping,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode="TRACK",
                    lifecycle_phase="BASE_SETTLED",
                    settlement_witness=witness,
                )
                self._record_trace(
                    state,
                    action,
                    belief,
                    replanned=False,
                    actual_replan_dt_s=None,
                    decision_kind="zero_load_settle",
                    applied_interval_s=applied_interval,
                )
                return action

            if hit_cap:
                # Unresolved settlement at max_settle_s / horizon -> emit RUN_COMPLETE immediately
                cap_witness = replace(
                    witness,
                    settled=False,
                    status="unresolved_settlement",
                    reason=f"settle_cap_or_horizon_reached:{witness.reason}",
                )
                self._settlement_witness = cap_witness
                self._frozen_descent_belief = belief
                self._lifecycle_phase = "RUN_COMPLETE"
                self._stopped = True
                self._active_mode = "stop"
                self._active_menu_id = "run_complete"
                self._record_lifecycle_event(state.now_s, "RUN_COMPLETE")
                # Unresolved settlement at max_settle_s / horizon -> NEVER emit target_reached or
                # diminishing_returns (would contradict ClosedLoop.lean runCompleteGateOk = False!).
                stop_dec = self._build_incomplete_stopping(belief, cap_witness.reason)
                self._active_stopping = stop_dec
                self._active_reason = f"run_complete:unresolved_settlement:{cap_witness.reason}"
                action = ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=self._active_reason,
                    menu_id="run_complete",
                    no_reversal_capped=False,
                    fallback_used=False,
                    window_decision=self._active_window,
                    stopping_decision=stop_dec,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode="TRACK",
                    lifecycle_phase="RUN_COMPLETE",
                    settlement_witness=cap_witness,
                )
                self._record_trace(
                    state,
                    action,
                    belief,
                    replanned=False,
                    actual_replan_dt_s=None,
                    decision_kind="zero_load_settle",
                    applied_interval_s=applied_interval,
                )
                return action

            self._last_safe_power_w = 0.0
            action = ControlAction(
                power_w=0.0,
                mode="zero_load_settle",
                reason=f"zero_load_settle:dur={state.now_s - self._zero_load_start_s:.1f}s",
                menu_id="zero_load_settle",
                no_reversal_capped=False,
                fallback_used=False,
                window_decision=self._active_window,
                stopping_decision=self._active_stopping,
                evidence_event_count=ledger.unique_count,
                actuator_mode="TRACK",
                lifecycle_phase="ZERO_LOAD_COOLDOWN_SETTLE",
                settlement_witness=witness,
            )
            self._record_trace(
                state,
                action,
                belief,
                replanned=False,
                actual_replan_dt_s=None,
                decision_kind="zero_load_settle",
                applied_interval_s=applied_interval,
            )
            return action

        # 6. Phase: TERMINAL_RAMP_DOWN -> strictly nonincreasing Hermite ramp to confirmed A/B OFF
        if self._lifecycle_phase == "TERMINAL_RAMP_DOWN":
            elapsed_ramp = max(0.0, float(state.now_s) - self._ramp_start_s)
            p_hermite = _hermite_ramp_power_w(
                self._ramp_start_power_w,
                elapsed_ramp,
                self._ramp_duration_s,
            )
            # Check if ramp finished AND both branches confirmed OFF (simulator arrays AND fresh
            # causal P_a / P_b readback events with aperture strictly inside the OFF interval)!
            branch_a_off = math.isfinite(state.power_a_w) and abs(state.power_a_w) <= DEFAULT_SIM_ZERO_POWER_TOL_W
            branch_b_off = math.isfinite(state.power_b_w) and abs(state.power_b_w) <= DEFAULT_SIM_ZERO_POWER_TOL_W
            p_app_off = math.isfinite(state.last_applied_power_w) and abs(state.last_applied_power_w) <= DEFAULT_SIM_ZERO_POWER_TOL_W
            if branch_a_off and branch_b_off and p_app_off:
                self._zero_cmd_since_s = min(
                    self._zero_cmd_since_s,
                    max(0.0, float(state.now_s) - dt_s),
                )
            else:
                self._zero_cmd_since_s = math.inf
            off_entry_ok = False
            if p_hermite == 0.0 and branch_a_off and branch_b_off and p_app_off and math.isfinite(self._zero_cmd_since_s):
                off_entry_ok = verify_dual_branch_off(
                    ledger,
                    t_off_s=self._zero_cmd_since_s,
                    t_end_s=float(state.now_s),
                    max_gap_s=max(2.0, 4.0 * float(self._config.keithley_poll_interval_s)),
                    require_continuous=False,
                ).confirmed
            if p_hermite == 0.0 and branch_a_off and branch_b_off and p_app_off and off_entry_ok:
                self._lifecycle_phase = "ZERO_LOAD_COOLDOWN_SETTLE"
                t0_zl = float(state.now_s)
                self._zero_load_start_s = t0_zl
                # Retain entry-tick causal conversions at sample_time_s >= zero_load_start_s
                # (matching validate_settlement_witness causal boundary inclusion!).
                self._zl_t2 = [(ts, v) for ts, v in self._zl_t2 if ts >= t0_zl - 1e-9]
                self._zl_t1 = [(ts, v) for ts, v in self._zl_t1 if ts >= t0_zl - 1e-9]
                self._zl_tscr = [(ts, v) for ts, v in self._zl_tscr if ts >= t0_zl - 1e-9]
                self._zl_tf_top = [(ts, v) for ts, v in self._zl_tf_top if ts >= t0_zl - 1e-9]
                self._record_lifecycle_event(state.now_s, "ZERO_LOAD_COOLDOWN_SETTLE")
                self._last_safe_power_w = 0.0
                entry_witness = replace(
                    self._evaluate_zero_load_settlement(state, belief, ledger),
                    branch_a_off_confirmed=True,
                    branch_b_off_confirmed=True,
                )
                action = ControlAction(
                    power_w=0.0,
                    mode="zero_load_settle",
                    reason="confirmed_ab_off_enter_zero_load_settle",
                    menu_id="zero_load_settle",
                    no_reversal_capped=False,
                    fallback_used=False,
                    window_decision=self._active_window,
                    stopping_decision=self._active_stopping,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode="TRACK",
                    lifecycle_phase="ZERO_LOAD_COOLDOWN_SETTLE",
                    settlement_witness=entry_witness,
                )
                self._record_trace(
                    state,
                    action,
                    belief,
                    replanned=False,
                    actual_replan_dt_s=None,
                    decision_kind="zero_load_settle",
                    applied_interval_s=applied_interval,
                )
                return action

            if state.done or state.now_s >= self._config.max_horizon_s - self._config.dt_control_s:
                self._lifecycle_phase = "RUN_COMPLETE"
                self._stopped = True
                self._record_lifecycle_event(state.now_s, "RUN_COMPLETE")
                witness = SettlementWitness(
                    settled=False,
                    status="unresolved_settlement",
                    t_min_initial_k=None,
                    t_min_initial_sd_k=None,
                    t_raw_min_k=float(self._t2_raw_min_k) if math.isfinite(self._t2_raw_min_k) else None,
                    block_drift_k=None,
                    block_drift_upper_95_k=None,
                    env_displacement_upper_k=None,
                    zero_load_duration_s=0.0,
                    branch_a_off_confirmed=branch_a_off,
                    branch_b_off_confirmed=branch_b_off,
                    reason="horizon_reached_during_terminal_ramp",
                )
                self._settlement_witness = witness
                # Unresolved settlement at max_settle_s / horizon -> NEVER emit target_reached or
                # diminishing_returns (would contradict ClosedLoop.lean runCompleteGateOk = False!).
                stop_dec = self._build_incomplete_stopping(belief, witness.reason)
                self._active_stopping = stop_dec
                action = ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason="run_complete:horizon_during_terminal_ramp",
                    menu_id="run_complete",
                    no_reversal_capped=False,
                    fallback_used=False,
                    window_decision=self._active_window,
                    stopping_decision=stop_dec,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode="TRACK",
                    lifecycle_phase="RUN_COMPLETE",
                    settlement_witness=witness,
                )
                self._record_trace(
                    state,
                    action,
                    belief,
                    replanned=False,
                    actual_replan_dt_s=None,
                    decision_kind="terminal_ramp",
                    applied_interval_s=applied_interval,
                )
                return action

            ramp_guard = self._compute_smooth_command(
                target_power_w=p_hermite,
                state=state,
                live_belief=belief,
                mode="terminal_ramp",
                dt_s=dt_s,
                obs_cool_rate=obs_cool_rate,
            )
            self._last_safe_power_w = ramp_guard.power_w
            action = ControlAction(
                power_w=ramp_guard.power_w,
                mode="stop" if self._tripped else "terminal_ramp",
                reason=f"terminal_ramp:u={min(elapsed_ramp / max(self._ramp_duration_s, 1.0), 1.0):.3f}:{ramp_guard.reason}",
                menu_id="trip" if self._tripped else f"terminal_ramp_R{int(self._ramp_duration_s)}",
                no_reversal_capped=ramp_guard.no_reversal_capped,
                fallback_used=False,
                window_decision=self._active_window,
                stopping_decision=self._active_stopping,
                evidence_event_count=ledger.unique_count,
                actuator_mode=ramp_guard.actuator_mode,
                lifecycle_phase="RUN_COMPLETE" if self._tripped else "TERMINAL_RAMP_DOWN",
                settlement_witness=self._settlement_witness,
            )
            self._record_trace(
                state,
                action,
                belief,
                replanned=False,
                actual_replan_dt_s=None,
                decision_kind="trip" if self._tripped else "terminal_ramp",
                applied_interval_s=applied_interval,
            )
            return action

        # 7. Phases PRE_ENGAGE & ACTIVE_CONTINUOUS_HEATING
        was_engaged = self._engaged
        self._update_engagement_state(state, t2_cur, obs_cool_rate)
        vb_power = self._step_virtual_body(t2_cur, dt_s)

        # Horizon reached before terminal ramp -> stop explicitly with unresolved settlement
        if state.done or state.now_s >= self._config.max_horizon_s - self._config.dt_control_s:
            self._lifecycle_phase = "RUN_COMPLETE"
            self._stopped = True
            self._record_lifecycle_event(state.now_s, "RUN_COMPLETE")
            witness = SettlementWitness(
                settled=False,
                status="not_reached",
                t_min_initial_k=None,
                t_min_initial_sd_k=None,
                t_raw_min_k=float(self._t2_raw_min_k) if math.isfinite(self._t2_raw_min_k) else None,
                block_drift_k=None,
                block_drift_upper_95_k=None,
                env_displacement_upper_k=None,
                zero_load_duration_s=0.0,
                branch_a_off_confirmed=abs(state.power_a_w) <= 1e-6,
                branch_b_off_confirmed=abs(state.power_b_w) <= 1e-6,
                reason="horizon_reached_before_terminal_ramp",
            )
            self._settlement_witness = witness
            if self._external_status_inhibited:
                stop_dec = self._build_incomplete_stopping(
                    belief,
                    f"external_status_inhibit:{self._external_inhibit_reason}",
                )
            else:
                stop_dec = evaluate_stopping_rule(
                    state=state,
                    belief=belief,
                    config=self._config,
                    planner_cfg=self._planner_cfg,
                    best_marginal_gain_w_per_hr=0.0,
                    has_improving_action=False,
                    observed_cooling_rate_k_per_s=obs_cool_rate,
                )
            self._active_stopping = stop_dec
            action = ControlAction(
                power_w=0.0,
                mode="stop",
                reason=f"stop:incomplete:{stop_dec.reason}",
                menu_id="run_complete",
                no_reversal_capped=False,
                fallback_used=False,
                window_decision=self._active_window,
                stopping_decision=stop_dec,
                evidence_event_count=ledger.unique_count,
                actuator_mode="TRACK",
                lifecycle_phase="RUN_COMPLETE",
                settlement_witness=witness,
            )
            self._record_trace(
                state,
                action,
                belief,
                replanned=False,
                actual_replan_dt_s=None,
                decision_kind="hold",
                applied_interval_s=applied_interval,
            )
            return action

        # Check causal terminal ramp-down onset during ACTIVE_CONTINUOUS_HEATING
        if self._lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING":
            design_belief, _, design_cov = self._design_belief_and_posterior(belief)
            should_ramp, r_opt = self._evaluate_terminal_ramp_onset(
                state=state,
                design_belief=design_belief,
                design_cov=design_cov,
                obs_cool_rate=obs_cool_rate,
            )
            p_avail = max(0.0, float(state.last_applied_power_w))
            join_feasible = self._applied_power_rate_w_per_s(p_avail) <= self._power_accel_limit(t2_cur) * dt_s + 1e-12
            if should_ramp and join_feasible:
                # Fix #3 (Astra #15 #2): strictly anchor ramp start & ceiling to actual applied power
                # (NO 0.05 W floor — preserves power_w <= p_prev even when p_prev < 0.05 W!).
                p_avail = max(0.0, float(state.last_applied_power_w))
                self._lifecycle_phase = "TERMINAL_RAMP_DOWN"
                self._ramp_start_s = float(state.now_s)
                self._ramp_start_power_w = p_avail
                self._ramp_duration_s = float(r_opt)
                self._ramp_power_ceiling_w = self._ramp_start_power_w
                self._cmd_power_w = min(self._cmd_power_w, p_avail)
                self._cmd_rate_w_per_s = min(self._cmd_rate_w_per_s, 0.0)
                self._active_mode = "terminal_ramp"
                self._active_menu_id = f"terminal_ramp_R{int(r_opt)}"
                self._record_lifecycle_event(state.now_s, "TERMINAL_RAMP_DOWN")
                ramp_guard = self._compute_smooth_command(
                    target_power_w=self._ramp_start_power_w,
                    state=state,
                    live_belief=belief,
                    mode="terminal_ramp",
                    dt_s=dt_s,
                    obs_cool_rate=obs_cool_rate,
                )
                self._last_safe_power_w = ramp_guard.power_w
                action = ControlAction(
                    power_w=ramp_guard.power_w,
                    mode="stop" if self._tripped else "terminal_ramp",
                    reason=f"commit_terminal_ramp:R={r_opt:.0f}s:P0={self._ramp_start_power_w:.2f}W:{ramp_guard.reason}",
                    menu_id="trip" if self._tripped else self._active_menu_id,
                    no_reversal_capped=ramp_guard.no_reversal_capped,
                    fallback_used=False,
                    window_decision=self._active_window,
                    stopping_decision=self._active_stopping,
                    evidence_event_count=ledger.unique_count,
                    actuator_mode=ramp_guard.actuator_mode,
                    lifecycle_phase="RUN_COMPLETE" if self._tripped else "TERMINAL_RAMP_DOWN",
                    settlement_witness=self._settlement_witness,
                )
                self._record_trace(
                    state,
                    action,
                    belief,
                    replanned=False,
                    actual_replan_dt_s=(
                        state.now_s - self._last_decision_s
                        if math.isfinite(self._last_decision_s)
                        else None
                    ),
                    decision_kind="trip" if self._tripped else "terminal_ramp",
                    applied_interval_s=applied_interval,
                )
                return action

        # Check whether to re-evaluate the finite continuous menu on this tick
        n_windows = len(self._estimator.windows)
        since_last_replan = (
            state.now_s - self._last_decision_s if math.isfinite(self._last_decision_s) else None
        )
        had_prior = self._last_decision_t2_k is not None
        if self._active_clock_ctx is not None:
            self._active_clock_ctx["had_prior_decision"] = had_prior
        t_budget_check = self._read_clock_stage("t_budget_check")
        elapsed_after_est_ms = (t_budget_check - t0) * 1000.0
        defer_for_budget = (
            had_prior
            and elapsed_after_est_ms > DEFAULT_DEFER_BUDGET_FRAC * self._planner_cfg.deadline_ms
        )
        need_replan = (not defer_for_budget) and (
            self._last_decision_t2_k is None
            or (self._engaged and not was_engaged)
            or (t2_cur <= self._planner_cfg.cold_replan_t2_k and fresh_t2_conv)
            or (
                since_last_replan is not None
                and since_last_replan >= self._planner_cfg.decision_period_s - 1e-9
            )
            or abs(t2_cur - self._last_decision_t2_k) >= 2.0
            or (
                t2_cur <= self._planner_cfg.cold_brake_entry_k
                and abs(t2_cur - self._last_decision_t2_k) >= 0.6
            )
        )

        if need_replan:
            design_belief, _, design_cov = self._design_belief_and_posterior(belief)
            admissible = self._build_admissible_menu(
                state=state,
                belief=design_belief,
                posterior_cov=design_cov,
                vb_power_w=vb_power,
                obs_cool_rate=obs_cool_rate,
            )
            evals = self._evaluate_menu(state=state, live_belief=belief, admissible=admissible)

            t_post_plan = self._read_clock_stage("t_post_plan")
            if (t_post_plan - t0) * 1000.0 > self._planner_cfg.deadline_ms:
                return self._deadline_fallback(
                    state, belief, dt_s, obs_cool_rate, ledger, t0, applied_interval
                )

            best_marg = self._live_best_marginal_gain(state, belief, evals)
            has_improving = any(
                e.gain.sd_reduction_rms_w > 1e-7 or e.gain.predicted_span_k > 1e-4
                for e in evals
            )
            # Refinement diagnostic ONLY — stored strictly outside `action.stopping_decision`
            # so neither `Oed2Planner` nor `B3FrozenPlanner` terminates `run_closed_loop` before
            # `TERMINAL_RAMP_DOWN -> ZERO_LOAD_COOLDOWN_SETTLE -> BASE_SETTLED -> RUN_COMPLETE`!
            refinement_dec = evaluate_stopping_rule(
                state=state,
                belief=belief,
                config=self._config,
                planner_cfg=self._planner_cfg,
                best_marginal_gain_w_per_hr=best_marg,
                has_improving_action=has_improving,
                observed_cooling_rate_k_per_s=obs_cool_rate,
            )
            self._refinement_diagnostic = refinement_dec
            self._last_decision_s = float(state.now_s)
            self._last_decision_t2_k = t2_cur
            self._last_window_count = n_windows
            self._replan_count += 1

            # Capture exact decision-time candidates BEFORE mutating tracker state
            eval_cand_records = self._serialize_evaluated_candidates(
                evals,
                state=state,
                live_belief=belief,
                dt_s=dt_s,
                obs_cool_rate=obs_cool_rate,
            )
            chosen = min(evals, key=lambda e: e.objective_j)

            if chosen.menu_id != self._active_menu_id:
                self._last_mode_switch_s = float(state.now_s)
            self._active_menu_id = chosen.menu_id
            self._active_mode = chosen.mode
            self._active_target_power_w = chosen.target_power_w
            self._active_window = self._certifiable_active_window(
                state=state,
                belief=belief,
                cooling_rate_k_per_s=chosen.window_decision.cooling_rate_k_per_s,
            )

            exec_guard = self._compute_smooth_command(
                target_power_w=chosen.target_power_w,
                state=state,
                live_belief=belief,
                mode=chosen.mode,
                dt_s=dt_s,
                obs_cool_rate=obs_cool_rate,
            )
            self._last_safe_power_w = exec_guard.power_w
            self._active_reason = (
                f"argmin:{chosen.menu_id}:J={chosen.objective_j:.4f}:"
                f"target={chosen.target_power_w:.2f}W:gain={chosen.marginal_gain_w_per_hr:.4f}W/hr:"
                f"refinement={refinement_dec.status}:{exec_guard.reason}"
            )
            action = ControlAction(
                power_w=exec_guard.power_w,
                mode="stop" if self._tripped else chosen.mode,
                reason=self._active_reason,
                menu_id="trip" if self._tripped else chosen.menu_id,
                no_reversal_capped=exec_guard.no_reversal_capped,
                fallback_used=False,
                window_decision=self._active_window,
                stopping_decision=self._active_stopping if self._tripped else None,
                evidence_event_count=ledger.unique_count,
                actuator_mode=exec_guard.actuator_mode,
                lifecycle_phase="RUN_COMPLETE" if self._tripped else self._lifecycle_phase,
                settlement_witness=self._settlement_witness,
            )
            self._record_trace(
                state,
                action,
                belief,
                replanned=True,
                actual_replan_dt_s=since_last_replan,
                decision_kind="trip" if self._tripped else "replan",
                applied_interval_s=applied_interval,
                evaluated_candidates=eval_cand_records,
            )
            if action.lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING":
                self._emitted_active_tick = True
            return action

        # Fast inner tick between menu re-evaluations: smoothly track active continuous mode
        if self._active_menu_id == "nominal_smooth":
            raw_target = vb_power
        elif self._active_menu_id == "cold_brake_smooth" and self._engaged:
            # Strictly use design belief/cov so B3FrozenPlanner has ZERO inner-tick posterior leakage!
            design_belief, _, design_cov = self._design_belief_and_posterior(belief)
            raw_target = self._cold_brake_power(state, design_belief, design_cov, obs_cool_rate)
        else:
            raw_target = self._active_target_power_w

        guard = self._compute_smooth_command(
            target_power_w=raw_target,
            state=state,
            live_belief=belief,
            mode=self._active_mode,
            dt_s=dt_s,
            obs_cool_rate=obs_cool_rate,
        )
        self._last_safe_power_w = guard.power_w
        action = ControlAction(
            power_w=guard.power_w,
            mode="stop" if self._tripped else self._active_mode,
            reason=f"track:{self._active_menu_id}:{guard.reason}",
            menu_id="trip" if self._tripped else self._active_menu_id,
            no_reversal_capped=guard.no_reversal_capped,
            fallback_used=False,
            window_decision=self._active_window,
            stopping_decision=self._active_stopping if self._tripped else None,
            evidence_event_count=ledger.unique_count,
            actuator_mode=guard.actuator_mode,
            lifecycle_phase="RUN_COMPLETE" if self._tripped else self._lifecycle_phase,
            settlement_witness=self._settlement_witness,
        )
        self._record_trace(
            state,
            action,
            belief,
            replanned=False,
            actual_replan_dt_s=None,
            decision_kind="trip" if self._tripped else "hold",
            applied_interval_s=applied_interval,
        )
        if action.lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING":
            self._emitted_active_tick = True
        return action


class B3FrozenPlanner(Oed2Planner):
    """Zero-leakage posterior-frozen ablation of `Oed2Planner` (`B3_frozen`).

    Freezes design belief/posterior across ALL heating decisions — menu scoring, inner
    cold braking (`_cold_brake_power`), AND terminal ramp onset/duration selection — while
    sharing identical live state feedback, live M2 estimator, adaptive window selection,
    hard safety guards, refinement diagnostics, and terminal settlement contract.
    """

    name: str = "B3_frozen"

    def _design_belief_and_posterior(
        self,
        live_belief: BeliefSnapshot,
    ) -> tuple[BeliefSnapshot, np.ndarray, np.ndarray]:
        frozen_belief = replace(
            self._frozen_prior_snapshot,
            now_s=live_belief.now_s,
            unique_conversions=live_belief.unique_conversions,
            visited_mask=live_belief.visited_mask,
        )
        return frozen_belief, self._estimator.prior.mean, self._estimator.prior.cov


__all__ = [
    "ALLOCATE_AB_CUTOFF_W",
    "HEATER_THERMAL_MARGIN_K",
    "HEATER_TRIP_MARGIN_K",
    "WARM_HEATER_GUARD_THRESHOLD_K",
    "WORST_HEATER_CONTACT_W_PER_K",
    "B3FrozenPlanner",
    "DecisionKind",
    "GuardResult",
    "Oed2Planner",
    "PlannerConfig",
    "apply_physical_guards",
    "continuous_domain_coverage_frac",
    "evaluate_stopping_rule",
    "transfer_belief_for_repeat",
]
