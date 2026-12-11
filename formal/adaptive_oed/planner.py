"""M4 — OED2 Planner / Controller B3 (`Oed2Planner`).

Implements `ControllerProtocol` (`name = "B3_oed2"`):
- 5 Hz closed-loop tick (`dt_control_s = 0.2 s`) with fast inner VirtualBody/slew tracking
  and logged periodic finite-menu OED2 re-planning (`decision_period_s = 2.0 s` or on new
  closed window).
- Real-time wall-clock deadline guard (`deadline_ms = 180.0 ms`) triggering a verified
  safe bounded fallback (`fallback_used = True`).
- Finite admissible action menu:
    `fast_free`, `hold_pace`, `slow_brake`, `step_down_excite`, `cold_shelf`, `stop`
- Hard physical safety guards applied to every menu candidate:
    1. Keithley 2:1 DC envelope (`0 <= P <= p_max_w`) & slew-up / slew-down limits
    2. Conservative no-reversal guard (`P <= 0.85 * Q2_lower_bound(T2)` during descent;
       immediate clamp on observed warming reversal)
    3. Warm heater cartridge thermal guard (`T2 > 220 K` / high heater temp using
       worst-case heater contact `G_h-f = 0.38 W/K` to stay safely `< t_heater_max_safe_k`)
- Posterior-informed predictive lookahead using the FULL updated `22x22` posterior over
  `Q2(T)` and assembly parameters (`cu_cp_scale`, `stage2_mass_cu_kg`, `G_c`, `cu_rrr`,
  `B_0`, `epsA`, `G_h-f`): diagnostic excitation is selected ONLY when expected reduction
  in target `Q2(T)` risk justifies the extra time (`lambda_time * dt_cost`).
- Unified verified stopping rule separating local window closure vs run termination vs
  `Q2(T2)` certification (`target_reached`), requiring mandatory extreme regions (including
  cold end `4.5 K`), continuous log-temperature domain coverage, ALL-knot `max_sd <= target`,
  and calibrated belief (`not miscalibration_flag`).
- Deterministic per-tick decision trace logging `dt_control_s`, `decision_period_s`,
  `replanned`, `actual_replan_dt_s`, limiting parameter group, and `q2_certified`.

Strict anti-leakage boundary: uses ONLY `PlantState`, `InputEvent`, and
`ObservationLedger`; never imports or accesses `TruthReference`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .contracts import (
    ActionMode,
    BeliefSnapshot,
    ControlAction,
    ControllerProtocol,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    StoppingDecision,
    WindowDecision,
)
from .inference import (
    IDX_CP_SCALE,
    IDX_STAGE2_MASS,
    N_ASSEMBLY_PARAMS,
    NoiseModelConfig,
    PredictedGain,
    PriorSpec,
    SequentialBayesianEstimator,
    build_prior_from_assembly,
    copper_cp_j_per_kg_k,
    predict_information_gain,
    q2_basis_weights,
    ss304_cp_j_per_kg_k,
)
from .windows import WindowPhysicsConfig, select_window

# Worst-case heater-to-fixture contact conductance [W/K] for warm thermal protection
WORST_HEATER_CONTACT_W_PER_K: float = 0.38
HEATER_THERMAL_MARGIN_K: float = 5.0
WARM_HEATER_GUARD_THRESHOLD_K: float = 220.0


@dataclass(frozen=True)
class PlannerConfig:
    """Tunable OED2 planner parameters (kept cleanly separate from hidden truth)."""

    decision_period_s: float = 2.0
    deadline_ms: float = 180.0
    plan_horizon_s: float = 40.0
    lambda_time_w_per_hr: float = 0.06  # time weight [W/hr] in J(a) = R(a) + lambda * T
    min_gain_w_per_hr: float = 0.025  # diminishing-returns threshold [W/hr]
    target_coverage_frac: float = 0.90
    diminishing_coverage_frac: float = 0.85
    min_unique_conversions: int = 10
    require_cold_end: bool = True
    require_warm_end: bool = True
    cold_shelf_max_t2_k: float = 14.0
    no_reversal_safety_factor: float = 0.85
    no_reversal_sigma_mult: float = 1.0
    virtual_body_mass_kg: float = 0.45
    virtual_body_c_min_j_per_k: float = 12.0
    virtual_body_bridge_w_per_k: float = 1.4
    slow_brake_fraction: float = 0.55
    step_down_fraction: float = 0.25
    cold_shelf_fraction: float = 0.72
    max_slew_bypass_on_stop: bool = False


@dataclass(frozen=True)
class GuardResult:
    """Output of hard physical safety guards on a candidate heater power."""

    power_w: float
    no_reversal_capped: bool
    heater_guard_capped: bool
    slew_capped: bool
    envelope_capped: bool
    reason: str


@dataclass(frozen=True)
class _MenuCandidateEval:
    menu_id: str
    mode: ActionMode
    power_w: float
    guard: GuardResult
    window_decision: WindowDecision
    gain: PredictedGain
    objective_j: float
    marginal_gain_w_per_hr: float


def continuous_domain_coverage_frac(
    t_grid_k: Sequence[float],
    visited_mask: Sequence[bool],
) -> float:
    """Continuous log-temperature domain coverage fraction across `[log(T_min), log(T_max)]`.

    Avoids artificial inflation from uneven knot spacing: each interval `[log(T_i), log(T_{i+1})]`
    contributes 1.0 if both endpoints are visited, 0.5 if one endpoint is visited, and 0.0
    if neither is visited.
    """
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


def _interp_q2_and_sd(temp_k: float, belief: BeliefSnapshot) -> tuple[float, float]:
    phi = q2_basis_weights(temp_k, belief.t_grid_k)
    q2_est = float(np.dot(phi, np.asarray(belief.q2_mean_w, dtype=np.float64)))
    q2_sd = float(np.dot(phi, np.asarray(belief.q2_sd_w, dtype=np.float64)))
    return q2_est, q2_sd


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
    ignore_slew: bool = False,
) -> GuardResult:
    """Enforce Keithley 2:1 envelope, slew limits, no-reversal guard, and warm heater cap.

    Every menu candidate MUST pass through this guard before evaluation or execution.
    Strictly monotone in `raw_power_w` and fail-closed whenever any hard safety cap
    falls below `p_prev - slew_down * dt`.
    """
    _ = mode
    reasons: list[str] = []
    p_req = float(raw_power_w) if math.isfinite(raw_power_w) else 0.0
    p_req = max(0.0, p_req)

    # 1. Hard actuator envelope
    p_env = max(0.0, float(config.p_max_w))

    # 2. Hard warm heater cartridge thermal cap (worst-case contact G_h-f = 0.38 W/K)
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
        if t_h_est is not None and t_h_est >= config.t_heater_max_safe_k - 3.0:
            p_heater_safe = 0.0

    # 3. Conservative no-reversal upper cap (monotone cooldown descent)
    q2_est, q2_sd = _interp_q2_and_sd(t2_cur, belief)
    bg_pos = max(float(belief.background_mean_w), 0.0)
    q2_lower_bound = max(0.0, q2_est - no_reversal_sigma_mult * q2_sd - bg_pos)
    no_rev_limit = max(0.0, no_reversal_safety_factor * q2_lower_bound)

    reversal_cap = math.inf
    if observed_cooling_rate_k_per_s < -0.002:
        reversal_cap = max(
            0.0,
            min(
                no_rev_limit * 0.5,
                state.last_applied_power_w - config.slew_down_w_per_s * max(dt_s, 0.2),
            ),
        )
    p_no_rev_eff = min(no_rev_limit, reversal_cap)

    # Hard physical safety ceiling: NEVER exceeded regardless of slew_down or raw_power_w!
    p_hard_upper = max(0.0, min(p_env, p_heater_safe, p_no_rev_eff))

    # 4. Slew corridor strictly intersected with [0, p_hard_upper] (fail-closed on empty intersection)
    dt_eff = max(float(dt_s), 1e-3)
    p_prev = max(0.0, float(state.last_applied_power_w))
    if ignore_slew:
        p_lo = 0.0
        p_hi = p_hard_upper
    else:
        p_slew_hi = p_prev + config.slew_up_w_per_s * dt_eff
        p_slew_lo = max(0.0, p_prev - config.slew_down_w_per_s * dt_eff)
        p_hi = min(p_slew_hi, p_hard_upper)
        p_lo = min(p_slew_lo, p_hard_upper)

    p = float(min(max(p_req, p_lo), p_hi))

    # Diagnostic cap flags (reflect whether each constraint actively restricted p_req or p_slew_lo)
    envelope_capped = p_req > p_env + 1e-12
    heater_capped = (p_req > p_heater_safe + 1e-12) or (
        not ignore_slew and p_heater_safe < max(0.0, p_prev - config.slew_down_w_per_s * dt_eff) - 1e-12
    )
    no_reversal_capped = (p_req > p_no_rev_eff + 1e-12) or (
        not ignore_slew and p_no_rev_eff < max(0.0, p_prev - config.slew_down_w_per_s * dt_eff) - 1e-12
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
    """Unified verified stopping rule separating `target_reached`, `diminishing_returns`, `incomplete`.

    Fixes the uneven-knot / skipped-cold-end counterexample:
    - Computes `achieved_max_sd_w` and `achieved_rms_sd_w` across ALL grid knots (so skipping
      `4.5 K` with SD = 1.0 W can NEVER be masked by low SD on the other 12 knots!).
    - Computes continuous log-temperature domain coverage fraction.
    - Requires mandatory extreme regions (`visited_mask[0]` cold end `4.5 K` and
      `visited_mask[-1]` warm end `280 K` when enabled) for `target_reached`.
    - Strictly separates local window completion, run termination, and Q2 certification.
    """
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

    # 1. Verified Q2 certification (`target_reached`):
    #    sufficient unique observations, continuous coverage >= target, mandatory extremes
    #    visited, ALL-knot max SD <= target, and belief is NOT miscalibrated.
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

    # Detect cold-end base-temperature settlement (cooldown physically completed below domain min)
    t2_cur = state.t2_latest_k
    at_cold_base = (
        t2_cur is not None
        and math.isfinite(t2_cur)
        and t2_cur <= config.t_domain_min_k + 0.5
        and abs(observed_cooling_rate_k_per_s) <= 0.0025
        and state.now_s > 180.0
    )

    # 3. `diminishing_returns` (distinct from `target_reached`!):
    #    calibrated belief, domain covered including cold end (or settled at cold base),
    #    and marginal gain below pre-declared threshold.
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

    # 5. Continue experiment
    return StoppingDecision(
        status="continue",
        reason=f"cov={coverage_frac:.2f}_max_sd={achieved_max_sd:.4f}W",
        achieved_max_sd_w=achieved_max_sd,
        achieved_rms_sd_w=achieved_rms_sd,
        target_sd_w=config.target_sd_w,
        domain_coverage_frac=coverage_frac,
        marginal_gain_w_per_hr=best_marginal_gain_w_per_hr,
    )


class Oed2Planner(ControllerProtocol):
    """M4 Closed-Loop Adaptive Bayesian OED2 Controller (`B3_oed2`)."""

    name: str = "B3_oed2"

    def __init__(
        self,
        *,
        planner_config: PlannerConfig | None = None,
        prior: PriorSpec | None = None,
        noise_config: NoiseModelConfig | None = None,
        window_physics: WindowPhysicsConfig | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._planner_cfg = planner_config if planner_config is not None else PlannerConfig()
        self._prior_init = prior
        self._noise_init = noise_config
        self._win_phys_init = window_physics
        self._clock = clock_fn if clock_fn is not None else time.perf_counter
        self._config = PlantConfig()
        self._estimator = SequentialBayesianEstimator(
            self._config,
            prior=self._prior_init,
            noise=self._noise_init,
        )
        self._win_phys = (
            self._win_phys_init
            if self._win_phys_init is not None
            else WindowPhysicsConfig(quantum_s=self._config.ls218_poll_interval_s)
        )
        self.trace: list[dict[str, Any]] = []
        self._reset_internal()

    def _reset_internal(self) -> None:
        self._vb_temp_k: float = float(self._config.t_init_k)
        self._last_tick_s: float | None = None
        self._last_decision_s: float = -math.inf
        self._last_decision_t2_k: float | None = None
        self._last_window_count: int = 0
        self._replan_count: int = 0
        self._active_menu_id: str = "fast_free"
        self._active_mode: ActionMode = "free"
        self._active_target_power_w: float = 0.0
        self._active_window: WindowDecision | None = None
        self._active_stopping: StoppingDecision | None = None
        self._active_reason: str = "init"
        self._last_safe_power_w: float = 0.0
        self._stopped: bool = False
        self.trace = []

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
                else build_prior_from_assembly(config.assembly_prior)
            ),
            noise=(
                self._noise_init
                if self._noise_init is not None
                else NoiseModelConfig(target_window_span_k=config.target_resolution_k)
            ),
        )
        self._reset_internal()

    @property
    def estimator(self) -> SequentialBayesianEstimator:
        return self._estimator

    def belief(self) -> BeliefSnapshot:
        return self._estimator.snapshot()

    def deterministic_trace(self) -> list[dict[str, Any]]:
        """Return trace without wall-clock `tick_ms` for exact replay verification."""
        return [{k: v for k, v in row.items() if k != "tick_ms"} for row in self.trace]

    def _step_virtual_body(self, t_port_k: float, dt_s: float) -> float:
        """Advance lightweight internal VirtualBody state and return nominal tracking power [W]."""
        dt = max(min(float(dt_s), 5.0), 0.0)
        t_port = min(max(float(t_port_k), 2.0), self._config.t_max_safe_k)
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
        """Compute local assembly heat capacity using UPDATED posterior `cu_cp_scale` & `stage2_mass`."""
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
        m_fix = max(float(self._config.assembly_prior.fixture_mass_cu_kg_mean), 0.05)
        cp_cu = copper_cp_j_per_kg_k(temp_k)
        cp_ss = ss304_cp_j_per_kg_k(temp_k)
        return max((s_cp * m_fix + m_s2) * cp_cu + s_cp * 0.10 * cp_ss, 0.08)

    def _estimate_remaining_cooldown_hr(
        self,
        t_end_k: float,
        visited_mask: tuple[bool, ...],
        belief: BeliefSnapshot,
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
        q2_mid, _ = _interp_q2_and_sd(t_mid, belief)
        c_mid = self._local_updated_capacity_j_per_k(t_mid, belief)
        net_cool = max(q2_mid - max(belief.background_mean_w, 0.0), 0.25)
        est_s = (t_end_k - t_target) * c_mid / net_cool
        return float(est_s / 3600.0)

    def _build_admissible_menu(
        self,
        state: PlantState,
        belief: BeliefSnapshot,
        dt_s: float,
        vb_power_w: float,
        obs_cool_rate: float,
    ) -> list[tuple[str, ActionMode, GuardResult]]:
        """Construct the finite admissible menu with hard safety guards applied to every item."""
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        q2_est, q2_sd = _interp_q2_and_sd(t2_cur, belief)
        bg_pos = max(float(belief.background_mean_w), 0.0)
        q2_lower = max(0.0, q2_est - self._planner_cfg.no_reversal_sigma_mult * q2_sd - bg_pos)

        raw_specs: list[tuple[str, ActionMode, float]] = [
            ("fast_free", "free", 0.0),
            ("hold_pace", "hold_pace", max(0.0, vb_power_w)),
            ("slow_brake", "slow_brake", self._planner_cfg.slow_brake_fraction * q2_lower),
        ]

        # step_down_excite: controlled non-reversing power excitation to separate cp_scale /
        # stage2_mass / heater_contact when their Schur gain on Q2 justifies the time
        if state.last_applied_power_w > 0.5:
            p_excite = max(
                0.0,
                min(
                    0.5 * state.last_applied_power_w,
                    self._planner_cfg.step_down_fraction * q2_lower,
                ),
            )
        else:
            p_excite = self._planner_cfg.step_down_fraction * q2_lower
        raw_specs.append(("step_down_excite", "step_down_excite", p_excite))

        # cold_shelf: admissible ONLY when T2 <= cold_shelf_max_t2_k (14 K)
        if t2_cur <= self._planner_cfg.cold_shelf_max_t2_k:
            p_shelf = min(
                self._planner_cfg.cold_shelf_fraction * q2_lower,
                max(0.0, q2_est - bg_pos),
            )
            raw_specs.append(("cold_shelf", "cold_shelf", p_shelf))

        admissible: list[tuple[str, ActionMode, GuardResult]] = []
        for menu_id, mode, p_raw in raw_specs:
            guard = apply_physical_guards(
                raw_power_w=p_raw,
                state=state,
                belief=belief,
                config=self._config,
                mode=mode,
                dt_s=dt_s,
                observed_cooling_rate_k_per_s=obs_cool_rate,
                no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
                no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
            )
            admissible.append((menu_id, mode, guard))
        return admissible

    def _evaluate_menu(
        self,
        state: PlantState,
        belief: BeliefSnapshot,
        admissible: list[tuple[str, ActionMode, GuardResult]],
    ) -> list[_MenuCandidateEval]:
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        rem_h = max(self._config.max_horizon_s - state.now_s, self._config.dt_control_s)
        horizon_s = min(self._planner_cfg.plan_horizon_s, rem_h)
        c_local = self._local_updated_capacity_j_per_k(t2_cur, belief)
        q2_est, _ = _interp_q2_and_sd(t2_cur, belief)
        bg_pos = max(float(belief.background_mean_w), 0.0)

        post_mean = self._estimator.posterior_mean
        post_cov = self._estimator.posterior_cov
        dim = self._estimator.prior.dim
        # Precompute information matrix H = post_cov^{-1} ONCE per replan (4x speedup)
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

        evals: list[_MenuCandidateEval] = []
        for menu_id, mode, guard in admissible:
            pred_rate = max(0.0, (q2_est - bg_pos - guard.power_w) / c_local)
            win_dec = select_window(
                now_s=state.now_s,
                temp_k=t2_cur,
                cooling_rate_k_per_s=pred_rate,
                belief=belief,
                config=self._config,
                physics=self._win_phys,
                remaining_horizon_s=rem_h,
                applied_power_w=guard.power_w,
                cp_rel_unc_override=max(math.hypot(cp_sd, 0.4 * s2_sd_rel), 0.004),
            )
            win_dur_use = (
                win_dec.duration_s
                if win_dec.status == "within_model_budget" and win_dec.duration_s > 0.0
                else max(self._estimator.noise.min_window_s * 2.0, min(horizon_s, 12.0))
            )
            gain = predict_information_gain(
                belief=belief,
                candidate_power_w=guard.power_w,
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

            # Target-oriented risk E[risk_after(a)] in Watts + time cost lambda_time * dt_cost
            risk_after_w = gain.predicted_rms_sd_w + 0.35 * gain.predicted_max_sd_w
            if win_dec.status == "span_unreachable":
                risk_after_w += 0.35
            elif win_dec.status == "budget_unreachable":
                risk_after_w += 0.05

            # Penalize skipping unvisited cold-end knots without resolving them
            skipped_cold = sum(
                1
                for i, tk in enumerate(belief.t_grid_k)
                if tk <= 14.0
                and not belief.visited_mask[i]
                and not gain.predicted_visited_mask[i]
                and gain.predicted_t2_end_k < tk - 0.8
            )
            if skipped_cold > 0:
                risk_after_w += 0.30 * skipped_cold

            rem_cooldown_hr = self._estimate_remaining_cooldown_hr(
                gain.predicted_t2_end_k,
                gain.predicted_visited_mask,
                belief,
            )
            dt_cost_hr = (horizon_s / 3600.0) + rem_cooldown_hr
            obj_j = risk_after_w + self._planner_cfg.lambda_time_w_per_hr * dt_cost_hr
            marg_gain = gain.sd_reduction_rms_w / max(horizon_s / 3600.0, 1e-6)

            evals.append(
                _MenuCandidateEval(
                    menu_id=menu_id,
                    mode=mode,
                    power_w=guard.power_w,
                    guard=guard,
                    window_decision=win_dec,
                    gain=gain,
                    objective_j=float(obj_j),
                    marginal_gain_w_per_hr=float(marg_gain),
                )
            )
        return evals

    def _record_trace(
        self,
        state: PlantState,
        action: ControlAction,
        belief: BeliefSnapshot,
        elapsed_ms: float,
        *,
        replanned: bool,
        actual_replan_dt_s: float | None,
    ) -> None:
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
        self.trace.append(
            {
                "now_s": float(state.now_s),
                "dt_control_s": float(self._config.dt_control_s),
                "decision_period_s": float(self._planner_cfg.decision_period_s),
                "replanned": bool(replanned),
                "actual_replan_dt_s": (
                    float(actual_replan_dt_s) if actual_replan_dt_s is not None else None
                ),
                "menu_id": action.menu_id,
                "mode": action.mode,
                "power_w": float(action.power_w),
                "window_duration_s": (
                    float(action.window_decision.duration_s)
                    if action.window_decision is not None
                    else None
                ),
                "window_status": (
                    action.window_decision.status if action.window_decision is not None else None
                ),
                "stopping_status": stop_status,
                "q2_certified": bool(stop_status == "target_reached"),
                "limiting_group": limiting_group,
                "limiting_gain_mw": float(limiting_gain_mw),
                "evidence_event_count": int(action.evidence_event_count),
                "no_reversal_capped": bool(action.no_reversal_capped),
                "fallback_used": bool(action.fallback_used),
                "tick_ms": float(elapsed_ms),
            }
        )

    def _deadline_fallback(
        self,
        state: PlantState,
        belief: BeliefSnapshot,
        dt_s: float,
        obs_cool_rate: float,
        ledger: ObservationLedger,
        t0: float,
    ) -> ControlAction:
        """Verified safe fallback when wall-clock tick approaches/exceeds deadline_ms."""
        guard = apply_physical_guards(
            raw_power_w=self._last_safe_power_w,
            state=state,
            belief=belief,
            config=self._config,
            mode=self._active_mode,
            dt_s=dt_s,
            observed_cooling_rate_k_per_s=obs_cool_rate,
            no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
            no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
        )
        self._last_safe_power_w = guard.power_w
        action = ControlAction(
            power_w=guard.power_w,
            mode=self._active_mode,
            reason=f"deadline_guard_fallback:{guard.reason}",
            menu_id="fallback_hold",
            no_reversal_capped=guard.no_reversal_capped,
            fallback_used=True,
            window_decision=self._active_window,
            stopping_decision=self._active_stopping,
            evidence_event_count=ledger.unique_count,
        )
        self._record_trace(
            state,
            action,
            belief,
            (self._clock() - t0) * 1000.0,
            replanned=False,
            actual_replan_dt_s=None,
        )
        return action

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        t0 = self._clock()
        dt_s = (
            self._config.dt_control_s
            if self._last_tick_s is None
            else max(state.now_s - self._last_tick_s, self._config.dt_control_s)
        )
        self._last_tick_s = float(state.now_s)

        # 1. Fast inner VirtualBody state update (< 0.05 ms)
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(self._config.t_init_k)
        )
        vb_power = self._step_virtual_body(t2_cur, dt_s)

        # 2. Sequential Bayesian belief update (strict causality & dedup)
        target_win_s = (
            self._active_window.duration_s
            if self._active_window is not None
            and self._active_window.status == "within_model_budget"
            else None
        )
        belief = self._estimator.update(
            state,
            new_events,
            ledger,
            target_window_s=target_win_s,
        )
        obs_cool_rate = self._estimator.latest_cooling_rate_k_per_s

        if (self._clock() - t0) * 1000.0 > self._planner_cfg.deadline_ms:
            return self._deadline_fallback(state, belief, dt_s, obs_cool_rate, ledger, t0)

        # 3. Check whether to re-evaluate the finite OED2 menu on this tick
        n_windows = len(self._estimator.windows)
        since_last_replan = (
            state.now_s - self._last_decision_s if math.isfinite(self._last_decision_s) else None
        )
        need_replan = (
            self._last_decision_t2_k is None
            or n_windows > self._last_window_count
            or (
                since_last_replan is not None
                and since_last_replan >= self._planner_cfg.decision_period_s - 1e-9
            )
            or abs(t2_cur - self._last_decision_t2_k) >= 2.0
            or state.done
            or state.now_s >= self._config.max_horizon_s - self._config.dt_control_s
        )

        if self._stopped:
            stop_guard = apply_physical_guards(
                raw_power_w=0.0,
                state=state,
                belief=belief,
                config=self._config,
                mode="stop",
                dt_s=dt_s,
                observed_cooling_rate_k_per_s=obs_cool_rate,
                ignore_slew=self._planner_cfg.max_slew_bypass_on_stop,
            )
            self._last_safe_power_w = stop_guard.power_w
            action = ControlAction(
                power_w=stop_guard.power_w,
                mode="stop",
                reason=self._active_reason,
                menu_id="stop",
                no_reversal_capped=stop_guard.no_reversal_capped,
                fallback_used=False,
                window_decision=self._active_window,
                stopping_decision=self._active_stopping,
                evidence_event_count=ledger.unique_count,
            )
            self._record_trace(
                state,
                action,
                belief,
                (self._clock() - t0) * 1000.0,
                replanned=False,
                actual_replan_dt_s=None,
            )
            return action

        if need_replan:
            admissible = self._build_admissible_menu(
                state=state,
                belief=belief,
                dt_s=dt_s,
                vb_power_w=vb_power,
                obs_cool_rate=obs_cool_rate,
            )
            evals = self._evaluate_menu(state=state, belief=belief, admissible=admissible)

            if (self._clock() - t0) * 1000.0 > self._planner_cfg.deadline_ms:
                return self._deadline_fallback(state, belief, dt_s, obs_cool_rate, ledger, t0)

            best_marg = max((e.marginal_gain_w_per_hr for e in evals), default=0.0)
            has_improving = any(
                e.gain.sd_reduction_rms_w > 1e-7 or e.gain.predicted_span_k > 1e-4
                for e in evals
            )
            stop_dec = evaluate_stopping_rule(
                state=state,
                belief=belief,
                config=self._config,
                planner_cfg=self._planner_cfg,
                best_marginal_gain_w_per_hr=best_marg,
                has_improving_action=has_improving,
                observed_cooling_rate_k_per_s=obs_cool_rate,
            )
            self._active_stopping = stop_dec
            self._last_decision_s = float(state.now_s)
            self._last_decision_t2_k = t2_cur
            self._last_window_count = n_windows
            self._replan_count += 1

            if stop_dec.status != "continue":
                self._stopped = True
                self._active_menu_id = "stop"
                self._active_mode = "stop"
                self._active_target_power_w = 0.0
                self._active_reason = f"stop:{stop_dec.status}:{stop_dec.reason}"
                stop_guard = apply_physical_guards(
                    raw_power_w=0.0,
                    state=state,
                    belief=belief,
                    config=self._config,
                    mode="stop",
                    dt_s=dt_s,
                    observed_cooling_rate_k_per_s=obs_cool_rate,
                    ignore_slew=self._planner_cfg.max_slew_bypass_on_stop,
                )
                self._last_safe_power_w = stop_guard.power_w
                action = ControlAction(
                    power_w=stop_guard.power_w,
                    mode="stop",
                    reason=self._active_reason,
                    menu_id="stop",
                    no_reversal_capped=stop_guard.no_reversal_capped,
                    fallback_used=False,
                    window_decision=self._active_window,
                    stopping_decision=stop_dec,
                    evidence_event_count=ledger.unique_count,
                )
                self._record_trace(
                    state,
                    action,
                    belief,
                    (self._clock() - t0) * 1000.0,
                    replanned=True,
                    actual_replan_dt_s=since_last_replan,
                )
                return action

            # Exact deterministic argmin over the finite admissible menu
            chosen = min(evals, key=lambda e: e.objective_j)
            self._active_menu_id = chosen.menu_id
            self._active_mode = chosen.mode
            self._active_target_power_w = chosen.power_w
            self._active_window = chosen.window_decision
            self._active_reason = (
                f"argmin:{chosen.menu_id}:J={chosen.objective_j:.4f}:"
                f"gain={chosen.marginal_gain_w_per_hr:.4f}W/hr:{chosen.guard.reason}"
            )
            self._last_safe_power_w = chosen.power_w

            action = ControlAction(
                power_w=chosen.power_w,
                mode=chosen.mode,
                reason=self._active_reason,
                menu_id=chosen.menu_id,
                no_reversal_capped=chosen.guard.no_reversal_capped,
                fallback_used=False,
                window_decision=chosen.window_decision,
                stopping_decision=stop_dec,
                evidence_event_count=ledger.unique_count,
            )
            self._record_trace(
                state,
                action,
                belief,
                (self._clock() - t0) * 1000.0,
                replanned=True,
                actual_replan_dt_s=since_last_replan,
            )
            return action

        # Fast inner tick between menu re-evaluations: hold active mode with live safety guards
        raw_hold = vb_power if self._active_mode == "hold_pace" else self._active_target_power_w
        guard = apply_physical_guards(
            raw_power_w=raw_hold,
            state=state,
            belief=belief,
            config=self._config,
            mode=self._active_mode,
            dt_s=dt_s,
            observed_cooling_rate_k_per_s=obs_cool_rate,
            no_reversal_safety_factor=self._planner_cfg.no_reversal_safety_factor,
            no_reversal_sigma_mult=self._planner_cfg.no_reversal_sigma_mult,
        )
        self._last_safe_power_w = guard.power_w
        action = ControlAction(
            power_w=guard.power_w,
            mode=self._active_mode,
            reason=f"track:{self._active_menu_id}:{guard.reason}",
            menu_id=self._active_menu_id,
            no_reversal_capped=guard.no_reversal_capped,
            fallback_used=False,
            window_decision=self._active_window,
            stopping_decision=self._active_stopping,
            evidence_event_count=ledger.unique_count,
        )
        self._record_trace(
            state,
            action,
            belief,
            (self._clock() - t0) * 1000.0,
            replanned=False,
            actual_replan_dt_s=None,
        )
        return action


__all__ = [
    "HEATER_THERMAL_MARGIN_K",
    "WARM_HEATER_GUARD_THRESHOLD_K",
    "WORST_HEATER_CONTACT_W_PER_K",
    "GuardResult",
    "Oed2Planner",
    "PlannerConfig",
    "apply_physical_guards",
    "continuous_domain_coverage_frac",
    "evaluate_stopping_rule",
]
