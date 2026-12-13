"""M6 — Independent Closed-Loop Evaluator for OED2.

Strict anti-leakage boundary:
- Never passes `BenchmarkScenario`, `TruthReference`, or `CoupledCryoPlant` to any controller.
- Calls `plant.truth_for_evaluator()` STRICTLY AFTER the closed-loop simulation terminates.
- Applies ONE identical external certification criterion across ALL methods (`B0`, `B1`,
  `B2`, `B2_preopt`, `B3`, and all ablations):
    1. Mandatory extreme regions covered (cold end `t_domain_min_k` = 4.5 K AND warm end
       `t_domain_max_k` = 280.0 K physically reached AND recovered within `target_sd_w`),
    2. Continuous domain coverage fraction (exact union-of-intervals coverage in BOTH
       linear-T and log-T coordinates, taking `min(linear, log)` — never `12/13` knots!),
    3. Posterior max SD across ALL grid knots `<= target_sd_w` and not miscalibrated,
    4. Empirical accuracy `rmse_q2_w <= 1.5 * target_sd_w` and pointwise 90% coverage `>= 0.70`.
- Separately reports how cold the simulator actually reached (`min_t2_k`) AND where
  `Q2` was actually recovered (`q2_recovered_range_k`).
- Clearly distinguishes `q_c - B_obj` (apparent fixture balance), `q_c` (true contact
  flow), `N` (net cooling = `Q_2 - B_total`), and `Q_2` (gross Stage-2 capacity), and
  tags synthetic scenario parameters `test_only`.
- Records post-hoc `error_vs_time` checkpoints (collected without truth leakage during
  the run, evaluated strictly post-hoc) so `benchmark.py` can compute paired
  `error_at_equal_time(B3) / error_at_equal_time(Bi)`.
- Censored / incomplete / diminishing-returns runs are NEVER dropped from denominators
  and NEVER certified as `succeeded = True`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
from scipy.stats import norm

from .baselines import audit_continuous_heating
from .clock_witness import (
    DEFAULT_DEFER_BUDGET_FRAC,
    EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE,
    ClockWitnessError,
    RecordedClock,
    TickClockWitness,
    compute_clock_config_digest,
    compute_tick_publication_digest,
    validate_clock_witnesses,
)
from .contracts import (
    DEFAULT_OFF_READBACK_TOL_W,
    DEFAULT_SETTLE_COLD_MAX_K,
    DEFAULT_SIM_ZERO_POWER_TOL_W,
    OFF_READBACK_CHANNELS,
    REPLAY_CONFLICT_CHANNELS,
    AssemblyPriorSpec,
    BeliefSnapshot,
    BenchmarkOutcome,
    BenchmarkScenario,
    ControlAction,
    ControllerProtocol,
    InputEvent,
    ObservationLedger,
    PlantActuatorStatus,
    PlantConfig,
    PlantState,
    QualityFlag,
    SettlementWitness,
    StoppingStatus,
    TruthReference,
    _conversion_key,
    _conversion_payload,
    _observation_channel,
    check_claim_eligibility,
    normalize_branch_power_channel,
    validate_external_actuator_permission,
    verify_dual_branch_off,
)
from .inference import (
    ASSEMBLY_PARAM_GROUPS,
    IDX_B0,
    IDX_CP_SCALE,
    IDX_LN_POWER_GAIN,
    IDX_LN_RAD,
    N_ASSEMBLY_PARAMS,
    NUISANCE_NAMES,
    MapLaplaceResult,
    NoiseModelConfig,
    PriorSpec,
    QuadratureGridProfile,
    SequentialBayesianEstimator,
    WindowSummary,
    _CausalWindowBuilder,
    _compute_visited_mask,
    _weighted_temp_noise_var,
    batch_map_laplace,
    build_default_prior,
    build_prior_from_assembly,
    copper_cp_j_per_kg_k,
    estimate_local_cold_tail,
    integrate_power_zoh,
    q2_basis_weights,
    resolve_fixture_cu_masses,
    solve_map_laplace,
    ss304_cp_j_per_kg_k,
)
from .physics import (
    DEFAULT_T_GRID_K,
    SIGMA_SB,
    T_MIN_K,
    allocate_ab_equal_current,
    specific_enthalpy_j_kg,
    true_q2_curve_w,
    validate_t_grid_k,
)
from .planner import (
    PlannerConfig,
    _check_block_density_and_gaps,
    _hermite_ramp_power_w,
    _ou_block_diff_se_k,
)
from .plant import _CHANNEL_SPECS, CoupledCryoPlant

# Standard normal z-scores for pointwise 68.27% (1-sigma) and 90% central credible intervals
Z_68: float = 1.0
Z_90: float = float(norm.ppf(0.95))  # 1.6448536269514722

# Default 5 Hz control-tick latency deadline [ms]
DEFAULT_DEADLINE_MS: float = 200.0

# Unified external certification thresholds (applied identically to EVERY method)
EXT_CERT_MIN_CONTINUOUS_COV_FRAC: float = 0.95
EXT_CERT_MAX_RMSE_MULT: float = 1.5
EXT_CERT_MIN_COV90_POINTWISE: float = 0.70
EXT_CERT_MIN_LEDGER_T2_SAMPLES: int = 4

# Checkpoint cadence [s] for post-hoc error-at-equal-time evaluation
ERROR_VS_TIME_STRIDE_S: float = 60.0

# Protocol profiles that mandate continuous positive heating on active measurement descent
CONTINUOUS_PROTOCOL_PROFILES: frozenset[str] = frozenset(
    {"continuous_oed2", "continuous_six_phase"}
)
_LEGACY_CONTINUOUS_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "B3_oed2",
        "B3_frozen",
        "B3_oed2_fixed_window",
        "joint_assembly_adaptive_oed2",
    }
)


def resolve_controller_protocol_profile(
    controller: Any | None,
    method: str,
    *,
    required_protocol_profile: str | None = None,
) -> str:
    """Resolve required protocol profile from explicit override or controller metadata.

    Never relies solely on display-name whitelists when a controller object or explicit
    override is supplied, so renaming a continuous controller in ablations (e.g.
    `Arm_A`, `Arm_D`) cannot bypass mandatory protocol adherence gating.
    """
    if required_protocol_profile is not None and str(required_protocol_profile).strip():
        return str(required_protocol_profile).strip()
    if controller is not None:
        explicit = getattr(controller, "protocol_profile", None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        if hasattr(controller, "_lifecycle_phase") and hasattr(
            controller, "_evaluate_zero_load_settlement"
        ):
            return "continuous_six_phase"
        if bool(getattr(controller, "_enable_terminal_settle", False)):
            return "comparator_with_terminal_settle"
    if method in _LEGACY_CONTINUOUS_METHOD_NAMES:
        return "continuous_oed2"
    return "legacy_or_comparator"


def _json_float(value: float | None) -> float | None:
    """Convert non-finite floats to None for strict RFC 8259 JSON serialization."""
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _coerce_plant_actuator_status(
    raw_mode: Any,
    raw_tripped: Any,
) -> tuple[PlantActuatorStatus, bool | None]:
    """Coerce serialized plant actuator fields fail-closed (`UNKNOWN` / `None` on missing/invalid)."""
    mode: PlantActuatorStatus = (
        raw_mode
        if type(raw_mode) is str and raw_mode in ("TRACK", "TRIP", "UNKNOWN")
        else "UNKNOWN"  # type: ignore[assignment]
    )
    tripped: bool | None = raw_tripped if isinstance(raw_tripped, bool) else None
    return mode, tripped


def _validate_live_actuator_state_for_control(state: Any) -> tuple[bool, str | None]:
    """Strictly fail-closed validator over public `PlantState` actuator status only.

    Delegates to the canonical `contracts.validate_external_actuator_permission` validator.
    Never inspects private attributes (`_tripped`) or wrapper class/field names.
    Authorizes control ONLY when `done is False`, `actuator_mode == "TRACK"` (exact `str`),
    `tripped is False`, and `now_s` is a strict finite number. Any `TRIP`, `done`,
    `UNKNOWN`, raw `"HOLD"`, missing, non-finite clock, or non-canonical value fails closed immediately.
    """
    perm = validate_external_actuator_permission(state)
    if perm.heat_allowed:
        return True, None
    if perm.latch_trip or perm.reason == "live_plant_done":
        return False, "live_plant_tripped_or_done"
    return False, "live_plant_actuator_status_unknown"


def serialize_plant_state(state: PlantState) -> dict[str, Any]:
    """Serialize `PlantState` into a JSON-safe dict for deterministic trace replay."""
    mode, tripped = _coerce_plant_actuator_status(
        getattr(state, "actuator_mode", "UNKNOWN"),
        getattr(state, "tripped", None),
    )
    return {
        "now_s": float(state.now_s),
        "last_applied_power_w": float(state.last_applied_power_w),
        "power_a_w": float(state.power_a_w),
        "power_b_w": float(state.power_b_w),
        "t2_latest_k": _json_float(state.t2_latest_k),
        "t1_latest_k": _json_float(state.t1_latest_k),
        "tf_top_latest_k": _json_float(state.tf_top_latest_k),
        "tf_mid_latest_k": _json_float(state.tf_mid_latest_k),
        "tf_bot_latest_k": _json_float(state.tf_bot_latest_k),
        "t_screen_latest_k": _json_float(state.t_screen_latest_k),
        "heater_temp_est_k": _json_float(state.heater_temp_est_k),
        "virtual_body_t_k": _json_float(state.virtual_body_t_k),
        "energy_delivered_j": float(state.energy_delivered_j),
        "done": bool(state.done),
        "actuator_mode": mode,
        "tripped": tripped,
    }


def serialize_input_event(ev: InputEvent) -> dict[str, Any]:
    """Serialize an input event with its original nonfinite value preserved."""
    value = _json_float(ev.value)
    return {
        "channel": str(ev.channel),
        "conversion_id": int(ev.conversion_id),
        "sample_time_s": float(ev.sample_time_s),
        "available_time_s": float(ev.available_time_s),
        "aperture_s": float(ev.aperture_s),
        "value": value,
        **({"value_hex": float(ev.value).hex()} if value is None else {}),
        "unit": str(ev.unit),
        "quality": str(ev.quality),
        "calibration_id": str(ev.calibration_id),
        "source_id": str(ev.source_id),
    }


def serialize_control_action(action: ControlAction) -> dict[str, Any]:
    """Serialize key `ControlAction` fields for audit and bit-for-bit replay verification."""
    stop_status: StoppingStatus = (
        action.stopping_decision.status
        if action.stopping_decision is not None
        else "continue"
    )
    win_dur = (
        float(action.window_decision.duration_s)
        if action.window_decision is not None
        else None
    )
    win_status = (
        str(action.window_decision.status)
        if action.window_decision is not None
        else None
    )
    sw = getattr(action, "settlement_witness", None)
    return {
        "power_w": float(action.power_w),
        "mode": str(action.mode),
        "actuator_mode": str(getattr(action, "actuator_mode", "TRACK")),
        "lifecycle_phase": str(getattr(action, "lifecycle_phase", "PRE_ENGAGE")),
        "settlement_status": str(sw.status) if sw is not None else None,
        "branch_a_off_confirmed": bool(sw.branch_a_off_confirmed) if sw is not None else None,
        "branch_b_off_confirmed": bool(sw.branch_b_off_confirmed) if sw is not None else None,
        "settled": bool(sw.settled) if sw is not None else None,
        "menu_id": str(action.menu_id),
        "reason": str(action.reason),
        "no_reversal_capped": bool(action.no_reversal_capped),
        "fallback_used": bool(action.fallback_used),
        "stopping_status": str(stop_status),
        "window_duration_s": win_dur,
        "window_status": win_status,
        "evidence_event_count": int(action.evidence_event_count),
    }


def _align_belief_to_grid(
    belief: BeliefSnapshot,
    target_grid_k: tuple[float, ...],
    *,
    grid_tol_k: float = 1e-9,
    allow_diagnostic_interpolation: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[bool, ...]]:
    """Extract belief Q2 mean, SD, and visited mask on `target_grid_k`.

    Fail-closed by default (`allow_diagnostic_interpolation=False`): any grid mismatch
    returns `(NaN, NaN, (False, ...))` rather than silently interpolating certified scores.
    Use `project_belief_to_diagnostic_grid` when an explicit opt-in diagnostic projection
    onto a common comparison grid is intended.
    """
    t_grid = tuple(float(t) for t in target_grid_k)
    n_tgt = len(t_grid)
    b_grid_arr = _strict_float_array(belief.t_grid_k)
    mean_arr = _strict_float_array(belief.q2_mean_w)
    sd_arr = _strict_float_array(belief.q2_sd_w)
    if (
        b_grid_arr is None
        or mean_arr is None
        or sd_arr is None
        or b_grid_arr.size < 2
        or mean_arr.size != b_grid_arr.size
        or sd_arr.size != b_grid_arr.size
        or not (
            np.all(np.isfinite(b_grid_arr))
            and np.all(b_grid_arr > 0.0)
            and np.all(np.diff(b_grid_arr) > 0.0)
        )
    ):
        return (
            np.full(n_tgt, float("nan"), dtype=np.float64),
            np.full(n_tgt, float("nan"), dtype=np.float64),
            tuple(False for _ in t_grid),
        )

    b_grid = tuple(float(t) for t in b_grid_arr)
    if len(b_grid) == n_tgt and all(abs(a - b) <= float(grid_tol_k) for a, b in zip(b_grid, t_grid)):
        vis = tuple(bool(v) for v in belief.visited_mask)
        if len(vis) != n_tgt:
            vis = tuple(False for _ in t_grid)
        return mean_arr.copy(), np.maximum(sd_arr, 1e-12), vis

    if not allow_diagnostic_interpolation:
        return (
            np.full(n_tgt, float("nan"), dtype=np.float64),
            np.full(n_tgt, float("nan"), dtype=np.float64),
            tuple(False for _ in t_grid),
        )

    log_src = np.log(b_grid_arr)
    log_dst = np.log(np.asarray(t_grid, dtype=np.float64))
    mean_aligned = np.interp(log_dst, log_src, mean_arr)
    sd_aligned = np.maximum(np.interp(log_dst, log_src, sd_arr), 1e-12)

    vis_aligned: list[bool] = []
    b_vis = belief.visited_mask
    for lt in log_dst:
        idx = int(np.argmin(np.abs(log_src - lt)))
        vis_aligned.append(bool(b_vis[idx]) if idx < len(b_vis) else False)
    return mean_aligned, sd_aligned, tuple(vis_aligned)


def project_belief_to_diagnostic_grid(
    belief: BeliefSnapshot,
    target_grid_k: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, tuple[bool, ...]]:
    """Opt-in diagnostic-only log-T projection onto a common comparison grid (never for certification)."""
    grid = validate_t_grid_k(target_grid_k)
    return _align_belief_to_grid(belief, grid, allow_diagnostic_interpolation=True)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping closed intervals `[lo, hi]` into sorted disjoint spans."""
    valid = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1e-12:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def compute_continuous_domain_coverage(
    samples_t2_k: list[float],
    config: PlantConfig,
) -> dict[str, Any]:
    """Compute continuous domain coverage as union-of-intervals length in linear-T AND log-T.

    ZERO exterior dilation:
    - Every sample `T` covers `[T - r(T), T + r(T)]` clipped strictly inside
      `[max(t_domain_min_k, min_t2), min(t_domain_max_k, max_t2)]` so coverage never pads
      beyond the actually observed extrema `[min_t2, max_t2]`.
    - `cold_end_physically_reached` requires exact traversal `min_t2 <= t_domain_min_k`
      (zero exterior tolerance; e.g. `5.0 K` NEVER certifies reaching `4.5 K`).
    - `warm_end_physically_reached` requires exact traversal `max_t2 >= t_domain_max_k`.
    """
    t_lo = float(config.t_domain_min_k)
    t_hi = float(config.t_domain_max_k)
    res_k = max(float(config.target_resolution_k), 0.5)

    valid = [float(t) for t in samples_t2_k if math.isfinite(t)]
    if not valid or t_hi <= t_lo:
        return {
            "linear_cov_frac": 0.0,
            "log_cov_frac": 0.0,
            "continuous_cov_frac": 0.0,
            "min_t2_k": None,
            "max_t2_k": None,
            "cold_end_physically_reached": False,
            "warm_end_physically_reached": False,
            "covered_intervals_k": [],
        }

    min_t2 = min(valid)
    max_t2 = max(valid)
    clip_lo = max(t_lo, min_t2)
    clip_hi = min(t_hi, max_t2)

    intervals: list[tuple[float, float]] = []
    if clip_hi > clip_lo:
        for t in valid:
            half_r = min(0.5 * res_k, max(0.5, 0.15 * max(t, t_lo)))
            a = max(clip_lo, t - half_r)
            b = min(clip_hi, t + half_r)
            if b > a:
                intervals.append((a, b))

    merged = _merge_intervals(intervals)
    lin_len = sum(hi - lo for lo, hi in merged)
    log_len = sum(math.log(hi) - math.log(lo) for lo, hi in merged if lo > 0.0 and hi > lo)

    lin_frac = min(1.0, max(0.0, lin_len / max(t_hi - t_lo, 1e-12)))
    log_denom = math.log(t_hi) - math.log(max(t_lo, 1e-6))
    log_frac = min(1.0, max(0.0, log_len / max(log_denom, 1e-12)))

    # Exact physical extreme traversal — ZERO exterior tolerance!
    cold_reached = bool(min_t2 <= t_lo + 1e-12)
    warm_reached = bool(max_t2 >= t_hi - 1e-12)

    return {
        "linear_cov_frac": float(lin_frac),
        "log_cov_frac": float(log_frac),
        "continuous_cov_frac": float(min(lin_frac, log_frac)),
        "min_t2_k": float(min_t2),
        "max_t2_k": float(max_t2),
        "cold_end_physically_reached": cold_reached,
        "warm_end_physically_reached": warm_reached,
        "covered_intervals_k": [[float(lo), float(hi)] for lo, hi in merged],
    }


def compute_knot_mask_continuous_coverage(
    t_grid_k: tuple[float, ...],
    mask: tuple[bool, ...],
    *,
    t_domain_min_k: float,
    t_domain_max_k: float,
) -> dict[str, Any]:
    """Compute continuous linear-T and log-T Voronoi coverage and max interior gap for a knot mask.

    Each active knot `i` covers its midpoint/Voronoi support cell `[a_i, b_i]` clipped to
    `[t_domain_min_k, t_domain_max_k]` (arithmetic midpoints for linear-T, geometric midpoints
    for log-T). Prevents gaming non-uniform grids by only visiting endpoints or leaving
    unrecovered interior regions.
    """
    t_lo = float(t_domain_min_k)
    t_hi = float(t_domain_max_k)
    n = min(len(t_grid_k), len(mask))
    if n == 0 or t_hi <= t_lo:
        return {
            "linear_cov_frac": 0.0,
            "log_cov_frac": 0.0,
            "continuous_cov_frac": 0.0,
            "max_interior_gap_k": max(t_hi - t_lo, 0.0),
            "has_interior_gap": False,
        }

    grid = [float(t_grid_k[i]) for i in range(n)]
    lin_intervals: list[tuple[float, float]] = []
    log_intervals: list[tuple[float, float]] = []
    log_lo = math.log(max(t_lo, 1e-6))
    log_hi = math.log(max(t_hi, 1e-6))
    log_grid = [math.log(max(t, 1e-6)) for t in grid]

    for i in range(n):
        if not mask[i]:
            continue
        a_lin = t_lo if i == 0 else 0.5 * (grid[i - 1] + grid[i])
        b_lin = t_hi if i == n - 1 else 0.5 * (grid[i] + grid[i + 1])
        a_lin = max(t_lo, min(t_hi, a_lin))
        b_lin = max(t_lo, min(t_hi, b_lin))
        if b_lin > a_lin:
            lin_intervals.append((a_lin, b_lin))

        a_log = log_lo if i == 0 else 0.5 * (log_grid[i - 1] + log_grid[i])
        b_log = log_hi if i == n - 1 else 0.5 * (log_grid[i] + log_grid[i + 1])
        a_log = max(log_lo, min(log_hi, a_log))
        b_log = max(log_lo, min(log_hi, b_log))
        if b_log > a_log:
            log_intervals.append((a_log, b_log))

    merged_lin = _merge_intervals(lin_intervals)
    merged_log = _merge_intervals(log_intervals)

    lin_len = sum(hi - lo for lo, hi in merged_lin)
    log_len = sum(hi - lo for lo, hi in merged_log)
    lin_frac = min(1.0, max(0.0, lin_len / max(t_hi - t_lo, 1e-12)))
    log_frac = min(1.0, max(0.0, log_len / max(log_hi - log_lo, 1e-12)))

    # Interior gaps strictly between disjoint covered linear-T spans
    interior_gaps = [
        merged_lin[k + 1][0] - merged_lin[k][1]
        for k in range(len(merged_lin) - 1)
        if merged_lin[k + 1][0] > merged_lin[k][1] + 1e-9
    ]
    max_interior_gap_k = float(max(interior_gaps)) if interior_gaps else 0.0

    return {
        "linear_cov_frac": float(lin_frac),
        "log_cov_frac": float(log_frac),
        "continuous_cov_frac": float(min(lin_frac, log_frac)),
        "max_interior_gap_k": max_interior_gap_k,
        "has_interior_gap": bool(interior_gaps),
    }


def _compute_knot_visits(
    samples_t2_k: list[float],
    t_grid_k: tuple[float, ...],
    config: PlantConfig,
) -> tuple[bool, ...]:
    """Check which `t_grid_k` knots had physical/observed `T2` support."""
    valid = [float(t) for t in samples_t2_k if math.isfinite(t)]
    if not valid:
        return tuple(False for _ in t_grid_k)
    t2_arr = np.asarray(valid, dtype=np.float64)
    res_k = max(float(config.target_resolution_k), 0.5)
    visited: list[bool] = []
    for tg in t_grid_k:
        t_val = float(tg)
        tol = min(max(0.12 * t_val, 0.5), 0.5 * res_k) if t_val <= 15.0 else max(0.12 * t_val, 0.5 * res_k)
        visited.append(bool(float(np.min(np.abs(t2_arr - t_val))) <= tol))
    return tuple(visited)


def _compute_temp_resolution_k(
    obs_t2_k: list[float],
    config: PlantConfig,
) -> float:
    """Compute achieved worst-case temperature gap [K] strictly from observed ledger `T2` samples.

    NEVER falls back to hidden `truth.history_t2_k` when `ledger` is empty or sparse!
    """
    t_lo = float(config.t_domain_min_k)
    t_hi = float(config.t_domain_max_k)
    if t_hi <= t_lo:
        return 0.0

    valid = [float(t) for t in obs_t2_k if math.isfinite(t)]
    if not valid:
        return t_hi - t_lo

    in_domain = sorted(t for t in valid if t_lo <= t <= t_hi)
    if not in_domain:
        return t_hi - t_lo

    pts = [t_lo, *in_domain, t_hi]
    diffs = np.diff(np.asarray(pts, dtype=np.float64))
    return float(np.max(diffs)) if diffs.size > 0 else 0.0


def _infer_controller_replan_period_s(controller: ControllerProtocol) -> float | None:
    """Inspect controller's declared replanning period [s] (distinct from 5 Hz `dt_control_s`)."""
    planner_cfg = getattr(controller, "_planner_cfg", None)
    if planner_cfg is not None and hasattr(planner_cfg, "decision_period_s"):
        return float(planner_cfg.decision_period_s)
    direct = getattr(controller, "decision_period_s", None)
    if direct is not None:
        return float(direct)
    return None


def compute_schur_conditional_sd_gain_mw(
    posterior_cov: np.ndarray,
    n_q2: int,
    group_indices: dict[str, list[int]],
) -> dict[str, float]:
    """Compute Schur conditional Q2 SD gain [mW] per parameter group (non-additive!).

    Uses rank-checked pseudoinverse:
        D_g = Sigma_Qg @ pinv(Sigma_gg) @ Sigma_gQ
        gain_g [mW] = 1000 * mean_T(sqrt(diag(Sigma_QQ)) - sqrt(max(diag(Sigma_QQ - D_g), 0)))
    """
    cov = 0.5 * (np.asarray(posterior_cov, dtype=np.float64) + np.asarray(posterior_cov, dtype=np.float64).T)
    dim = int(cov.shape[0])
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or n_q2 <= 0 or n_q2 > dim:
        return {}
    sigma_qq = cov[:n_q2, :n_q2]
    sd_before = np.sqrt(np.maximum(np.diag(sigma_qq), 0.0))
    gains_mw: dict[str, float] = {}
    for gname, idxs in group_indices.items():
        valid = [int(i) for i in idxs if n_q2 <= int(i) < dim]
        if not valid:
            continue
        sigma_qg = cov[:n_q2, valid]
        sigma_gg = cov[np.ix_(valid, valid)]
        sigma_gg_pinv = np.linalg.pinv(sigma_gg, rcond=1e-10)
        d_g = sigma_qg @ sigma_gg_pinv @ sigma_qg.T
        var_after = np.maximum(np.diag(sigma_qq) - np.diag(d_g), 0.0)
        sd_after = np.sqrt(var_after)
        gain_mw = float(1000.0 * np.mean(np.maximum(sd_before - sd_after, 0.0)))
        gains_mw[str(gname)] = gain_mw
    return gains_mw


def extract_assembly_parameter_summary(
    belief: BeliefSnapshot,
    *,
    posterior_cov: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract Prior vs Posterior assembly parameter diagnostics with graceful fallback."""
    names = tuple(getattr(belief, "param_names", ()) or ())
    p_mean = tuple(getattr(belief, "param_prior_mean", ()) or ())
    p_sd = tuple(getattr(belief, "param_prior_sd", ()) or ())
    post_mean = tuple(getattr(belief, "param_post_mean", ()) or ())
    post_sd = tuple(getattr(belief, "param_post_sd", ()) or ())
    sd_ratio = tuple(getattr(belief, "param_sd_ratio", ()) or ())
    sens_map = dict(getattr(belief, "q2_sensitivity_by_param", {}) or {})
    schur_gain_map = dict(getattr(belief, "q2_conditional_sd_gain_by_group_mw", {}) or {})
    corr_top = tuple(getattr(belief, "param_corr_top", ()) or ())
    unident = tuple(getattr(belief, "unidentifiable_params", ()) or ())
    prior_dom = tuple(getattr(belief, "prior_dominated_params", ()) or ())

    n_q2 = len(belief.t_grid_k)
    if not schur_gain_map and posterior_cov is not None and posterior_cov.shape[0] > n_q2:
        dim = int(posterior_cov.shape[0])
        if dim == n_q2 + len(NUISANCE_NAMES):
            groups = {
                gname: [n_q2 + int(off) for off in offs]
                for gname, offs in ASSEMBLY_PARAM_GROUPS.items()
            }
            groups["all_assembly_nuisance"] = list(range(n_q2, dim))
        else:
            groups = {
                "all_assembly_nuisance": list(range(n_q2, dim)),
            }
        schur_gain_map = compute_schur_conditional_sd_gain_mw(posterior_cov, n_q2, groups)

    n_params = min(len(names), len(p_mean), len(p_sd), len(post_mean), len(post_sd))
    rows: list[dict[str, Any]] = []
    if n_params > 0:
        for i in range(n_params):
            pname = str(names[i])
            pr_m = float(p_mean[i])
            pr_s = float(p_sd[i])
            po_m = float(post_mean[i])
            po_s = float(post_sd[i])
            ratio = (
                float(sd_ratio[i])
                if i < len(sd_ratio) and math.isfinite(float(sd_ratio[i]))
                else (po_s / pr_s if pr_s > 0.0 else None)
            )
            rows.append(
                {
                    "name": pname,
                    "prior_mean": _json_float(pr_m),
                    "prior_sd": _json_float(pr_s),
                    "post_mean": _json_float(po_m),
                    "post_sd": _json_float(po_s),
                    "sd_ratio": _json_float(ratio),
                    "q2_sensitivity_w_per_sd": _json_float(sens_map.get(pname)),
                    "unidentifiable": pname in unident or pname in prior_dom,
                }
            )
    else:
        # Graceful fallback for lightweight native estimators without full assembly parameterization
        rows.append(
            {
                "name": "background_b0_w",
                "prior_mean": None,
                "prior_sd": None,
                "post_mean": _json_float(belief.background_mean_w),
                "post_sd": _json_float(belief.background_sd_w),
                "sd_ratio": None,
                "q2_sensitivity_w_per_sd": _json_float(sens_map.get("background_b0_w")),
                "unidentifiable": "background_b0_w" in unident or "background_b0_w" in prior_dom,
            }
        )

    top_corrs = [
        {
            "param_a": str(a),
            "param_b": str(b),
            "corr": _json_float(float(r)),
        }
        for a, b, r in corr_top
    ]
    unident_combined = list(dict.fromkeys([*(str(x) for x in unident), *(str(x) for x in prior_dom)]))

    return {
        "has_full_assembly_params": n_params > 0,
        "parameters": rows,
        "q2_sensitivity_by_param": {
            str(k): _json_float(float(v)) for k, v in sens_map.items()
        },
        "q2_conditional_sd_gain_by_group_mw": {
            str(k): _json_float(float(v)) for k, v in schur_gain_map.items()
        },
        "schur_gain_non_additive_note": (
            "Schur conditional SD gains overlap across correlated parameter groups "
            "and MUST NOT be summed as an additive error budget."
        ),
        "param_corr_top": top_corrs,
        "unidentifiable_params": unident_combined,
        "prior_dominated_params": [str(x) for x in prior_dom],
        "contact_g20_post_mean_w_per_k": _json_float(
            getattr(belief, "contact_g20_post_mean_w_per_k", None)
        ),
        "contact_g20_post_sd_w_per_k": _json_float(
            getattr(belief, "contact_g20_post_sd_w_per_k", None)
        ),
        "cu_rrr_post_mean": _json_float(getattr(belief, "cu_rrr_post_mean", None)),
        "cu_rrr_post_sd": _json_float(getattr(belief, "cu_rrr_post_sd", None)),
        "stage2_mass_post_mean_kg": _json_float(
            getattr(belief, "stage2_mass_post_mean_kg", None)
        ),
        "stage2_mass_post_sd_kg": _json_float(
            getattr(belief, "stage2_mass_post_sd_kg", None)
        ),
    }


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


DEFAULT_BASIS_KIND: str = "cubic_spline_log_t"
_VALID_QUADRATURE_GRID_PROFILES: frozenset[str] = frozenset(
    {"stock_e0", "online", "freeze", "ref_1501", "ref_3001"}
)


def _is_strict_number(value: Any) -> bool:
    """Return True iff `value` is a real int/float/np.number and NOT a bool/np.bool_."""
    return isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))


def _is_strict_int(value: Any) -> bool:
    """Return True iff `value` is an int/np.integer and NOT a bool/np.bool_."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _strict_float_array(seq: Any) -> np.ndarray | None:
    """Convert a 1D sequence of strict non-bool numbers to float64 ndarray, or return None."""
    if isinstance(seq, (str, bytes)):
        return None
    try:
        items = list(seq)
    except TypeError:
        return None
    if not all(_is_strict_number(x) for x in items):
        return None
    arr = np.asarray([float(x) for x in items], dtype=np.float64)
    return arr if arr.ndim == 1 else None


def _digest_float(value: Any) -> float | None:
    """Strict numeric float coercion for canonical digest payloads (rejects bool/str/NaN -> None)."""
    return _json_float(float(value)) if _is_strict_number(value) else None


def _digest_int(value: Any) -> int | None:
    """Strict integer coercion for canonical digest payloads (rejects bool/float/str -> None)."""
    return int(value) if _is_strict_int(value) else None


def _validate_expected_t_grid_k(grid: Sequence[float]) -> tuple[float, ...]:
    """Validate frozen replay temperature grid is >=2 finite positive strictly increasing knots."""
    arr = _strict_float_array(grid)
    if arr is None or arr.size < 2:
        raise ValueError(
            "invalid_expected_t_grid_k: expected >= 2 strict non-bool numeric knots"
        )
    if not (np.all(np.isfinite(arr)) and np.all(arr > 0.0) and np.all(np.diff(arr) > 0.0)):
        raise ValueError(
            "invalid_expected_t_grid_k: knots must be finite, strictly positive, and strictly increasing"
        )
    return tuple(float(x) for x in arr)


def _resolve_release_mode(
    *,
    terminal_relinearize: bool,
    retrospective_grid_profile: QuadratureGridProfile | None,
) -> str:
    """Validate and format the replay release mode fail-closed."""
    if terminal_relinearize and retrospective_grid_profile is not None:
        raise ValueError(
            "terminal_relinearize and retrospective_grid_profile are mutually exclusive"
        )
    if retrospective_grid_profile is not None:
        if str(retrospective_grid_profile) not in _VALID_QUADRATURE_GRID_PROFILES:
            raise ValueError(
                f"invalid_retrospective_grid_profile:{retrospective_grid_profile!r}; "
                f"expected one of {sorted(_VALID_QUADRATURE_GRID_PROFILES)}"
            )
        return f"retrospective_map:{retrospective_grid_profile}"
    if terminal_relinearize:
        return "terminal_relinearize"
    return "online_snapshot"


def _sanitized_dataclass_dict(obj: Any) -> dict[str, Any]:
    """Convert dataclass fields to RFC-8259 JSON-safe primitives."""
    raw = asdict(obj)
    return {k: (_json_float(v) if isinstance(v, float) else v) for k, v in raw.items()}


def compute_prior_spec_digest(prior: PriorSpec) -> str:
    """Compute canonical SHA-256 digest binding a `PriorSpec`'s `(t_grid_k, mean, cov, assembly_prior)`."""
    ap = getattr(prior, "assembly_prior", None)
    ap_payload = (
        _sanitized_dataclass_dict(ap)
        if isinstance(ap, AssemblyPriorSpec)
        else None
    )
    payload = {
        "t_grid_k": [float(x) for x in prior.t_grid_k],
        "mean": [float(x) for x in np.asarray(prior.mean, dtype=np.float64).ravel()],
        "cov": [
            [float(v) for v in row]
            for row in np.asarray(prior.cov, dtype=np.float64)
        ],
        "assembly_prior": ap_payload,
    }
    return _sha256_json(payload)


def _journal_prefix_binding(ledger: ObservationLedger, freeze_s: float) -> dict[str, Any]:
    digest, accepted, bad, conflicts = ledger.canonical_prefix_digest(freeze_s)
    return {
        "ledger_digest": digest,
        "journal_prefix_schema_version": 2,
        "journal_prefix_count": accepted,
        "journal_prefix_bad_count": bad,
        "journal_prefix_conflict_count": conflicts,
    }


def compute_provenance_digests(
    *,
    ledger: ObservationLedger,
    applied_powers: list[tuple[float, float]] | None,
    config: PlantConfig,
    belief: BeliefSnapshot,
    basis_kind: str = DEFAULT_BASIS_KIND,
    noise_config: NoiseModelConfig | None = None,
    release_mode: str = "online_snapshot",
    online_grid_profile: QuadratureGridProfile | None = None,
    reorder_hold_s: float = 0.0,
    edge_period_s: float = 1.0,
    symmetric_tf_edge: bool = True,
) -> dict[str, Any]:
    """Bind the belief to its causal journal prefix, replay configuration and powers."""
    freeze_s = float(belief.now_s)
    journal_binding = _journal_prefix_binding(ledger, freeze_s)
    powers_payload = [
        (round(float(t), 9), _json_float(p))
        for t, p in (applied_powers or [])
        if float(t) <= freeze_s
    ]
    powers_digest = _sha256_json(powers_payload)
    config_digest = _sha256_json(asdict(config))
    eff_noise = (
        noise_config
        if noise_config is not None
        else NoiseModelConfig(target_window_span_k=config.target_resolution_k)
    )
    noise_digest = _sha256_json(_sanitized_dataclass_dict(eff_noise))
    raw_grid = belief.t_grid_k if isinstance(belief.t_grid_k, Sequence) and not isinstance(belief.t_grid_k, (str, bytes)) else ()
    raw_mean = belief.q2_mean_w if isinstance(belief.q2_mean_w, Sequence) and not isinstance(belief.q2_mean_w, (str, bytes)) else ()
    raw_sd = belief.q2_sd_w if isinstance(belief.q2_sd_w, Sequence) and not isinstance(belief.q2_sd_w, (str, bytes)) else ()
    raw_vis = belief.visited_mask if isinstance(belief.visited_mask, Sequence) and not isinstance(belief.visited_mask, (str, bytes)) else ()
    belief_payload = {
        "t_grid_k": [_digest_float(x) for x in raw_grid],
        "basis_kind": str(basis_kind),
        "q2_mean_w": [_digest_float(x) for x in raw_mean],
        "q2_sd_w": [_digest_float(x) for x in raw_sd],
        "visited_mask": [bool(v) for v in raw_vis],
        "unique_conversions": _digest_int(belief.unique_conversions),
        "background_mean_w": _digest_float(belief.background_mean_w),
        "background_sd_w": _digest_float(belief.background_sd_w),
    }
    window_options = {
        "online_grid_profile": (
            str(online_grid_profile) if online_grid_profile is not None else "online"
        ),
        "reorder_hold_s": _digest_float(reorder_hold_s),
        "edge_period_s": _digest_float(edge_period_s),
        "symmetric_tf_edge": bool(symmetric_tf_edge),
    }
    provenance_digest = _sha256_json(
        {
            **journal_binding,
            "applied_powers_digest": powers_digest,
            "config_digest": config_digest,
            "noise_digest": noise_digest,
            "release_mode": str(release_mode),
            "window_options": window_options,
            "belief": belief_payload,
        }
    )
    return {
        **journal_binding,
        "applied_powers_digest": powers_digest,
        "config_digest": config_digest,
        "noise_digest": noise_digest,
        "provenance_digest": provenance_digest,
    }


def verify_release_by_replay(
    ledger: ObservationLedger,
    applied_powers: list[tuple[float, float]] | None,
    config: PlantConfig,
    claimed_belief: BeliefSnapshot,
    *,
    target_window_schedule: Sequence[tuple[float, float | None]] | None = None,
    relin_every_windows: int | None = None,
    expected_t_grid_k: Sequence[float] | None = None,
    expected_basis_kind: str = DEFAULT_BASIS_KIND,
    claimed_basis_kind: str | None = None,
    noise_config: NoiseModelConfig | None = None,
    terminal_relinearize: bool = False,
    retrospective_grid_profile: QuadratureGridProfile | None = None,
    online_grid_profile: QuadratureGridProfile | None = None,
    reorder_hold_s: float = 0.0,
    edge_period_s: float = 1.0,
    symmetric_tf_edge: bool = True,
    tol_w: float = 1e-4,
    sd_rel_tol: float = 1e-3,
    grid_tol_k: float = 1e-9,
    review_s: float | None = None,
) -> dict[str, Any]:
    """Independently replay `SequentialBayesianEstimator` from immutable `(ledger, applied_powers)`
    BEFORE exposing hidden truth, and verify strict numerical and grid/basis parity of `claimed_belief`.

    Fail-closed provenance binding:
    - Replay prior is ALWAYS constructed from frozen `expected_t_grid_k` (default `DEFAULT_T_GRID_K`),
      NEVER from `claimed_belief.t_grid_k`.
    - Verifies finiteness, positivity, strict monotonicity, and exact coordinate agreement of
      `claimed_belief.t_grid_k`, plus `basis_kind`, `q2_mean_w`, `q2_sd_w`, `visited_mask`,
      `unique_conversions`, `background_mean_w`, and `background_sd_w`.
    - Supports online `snapshot()` (default), `terminal_relinearize=True`, and
      `retrospective_grid_profile=...` (mutually exclusive).
    """
    if str(expected_basis_kind) != DEFAULT_BASIS_KIND:
        raise ValueError(
            f"unsupported_expected_basis_kind:{expected_basis_kind!r}; "
            f"supported={(DEFAULT_BASIS_KIND,)}"
        )
    for tol_name, tol_val in (
        ("tol_w", tol_w),
        ("sd_rel_tol", sd_rel_tol),
        ("grid_tol_k", grid_tol_k),
    ):
        if isinstance(tol_val, bool) or not math.isfinite(float(tol_val)) or float(tol_val) < 0.0:
            raise ValueError(f"invalid_{tol_name}: expected finite non-negative float, got {tol_val!r}")
    freeze_s = float(claimed_belief.now_s)
    if not math.isfinite(freeze_s) or freeze_s < 0.0:
        raise ValueError("invalid belief freeze time")
    review_time_s = max(freeze_s, ledger.latest_ingest_s) if review_s is None else review_s
    if not _is_strict_finite_number(review_time_s) or review_time_s < freeze_s:
        raise ValueError("review_s must be finite and at least the belief freeze time")
    release_mode = _resolve_release_mode(
        terminal_relinearize=bool(terminal_relinearize),
        retrospective_grid_profile=retrospective_grid_profile,
    )
    if (
        online_grid_profile is not None
        and str(online_grid_profile) not in _VALID_QUADRATURE_GRID_PROFILES
    ):
        raise ValueError(
            f"invalid_online_grid_profile:{online_grid_profile!r}; "
            f"expected one of {sorted(_VALID_QUADRATURE_GRID_PROFILES)}"
        )
    replay_grid = (
        _validate_expected_t_grid_k(expected_t_grid_k)
        if expected_t_grid_k is not None
        else DEFAULT_T_GRID_K
    )
    eff_noise = (
        noise_config
        if noise_config is not None
        else NoiseModelConfig(target_window_span_k=config.target_resolution_k)
    )
    est_kwargs: dict[str, Any] = {
        "prior": build_prior_from_assembly(config.assembly_prior, t_grid_k=replay_grid),
        "noise": eff_noise,
        "reorder_hold_s": float(reorder_hold_s),
        "edge_period_s": float(edge_period_s),
        "symmetric_tf_edge": bool(symmetric_tf_edge),
    }
    if relin_every_windows is not None:
        est_kwargs["relin_every_windows"] = int(relin_every_windows)
    if online_grid_profile is not None:
        est_kwargs["online_grid_profile"] = online_grid_profile
    est = SequentialBayesianEstimator(config, **est_kwargs)
    replay_ledger = ObservationLedger()
    records = sorted(ledger._scientific_prefix_records(freeze_s), key=lambda record: record[0])
    powers = {float(t): float(p) for t, p in (applied_powers or []) if float(t) <= freeze_s}
    tick_times = sorted(powers.keys() | {arrival_s for arrival_s, _ in records})
    cur_p = 0.0 if powers else None

    win_sched = sorted(
        (
            (float(t), None if w is None else float(w))
            for t, w in (target_window_schedule or ())
        ),
        key=lambda x: x[0],
    )
    w_idx = 0
    cur_win_s: float | None = None

    latest_vals: dict[str, float] = {}
    idx = 0
    n_ev = len(records)
    last_step_t: float | None = None

    def _step_at(t_now: float, p_val: float | None) -> None:
        nonlocal idx, w_idx, cur_win_s, last_step_t
        last_step_t = float(t_now)
        batch: list[InputEvent] = []
        while idx < n_ev and records[idx][0] <= t_now:
            _, ev = records[idx]
            batch.append(ev)
            if ev.quality == "good" and math.isfinite(ev.value):
                latest_vals[_observation_channel(ev.channel)] = float(ev.value)
            idx += 1
        while w_idx < len(win_sched) and win_sched[w_idx][0] <= t_now + 1e-12:
            cur_win_s = win_sched[w_idx][1]
            w_idx += 1
        p_a = latest_vals.get("P_a", p_val if p_val is not None else 0.0)
        p_b = latest_vals.get("P_b", 0.0)
        p_app = p_val if p_val is not None else (p_a + p_b)
        st = PlantState(
            now_s=t_now,
            last_applied_power_w=p_app,
            power_a_w=p_a,
            power_b_w=p_b,
            t2_latest_k=latest_vals.get("T2"),
            t1_latest_k=latest_vals.get("T1"),
            tf_top_latest_k=latest_vals.get("Tf_top"),
            tf_mid_latest_k=latest_vals.get("Tf_mid"),
            tf_bot_latest_k=latest_vals.get("Tf_bot"),
            t_screen_latest_k=latest_vals.get("T_screen"),
            heater_temp_est_k=None,
            done=False,
        )
        accepted = replay_ledger.ingest(batch, t_now)
        est.update(st, accepted, replay_ledger, target_window_s=cur_win_s)

    for t_tick in tick_times:
        cur_p = powers.get(t_tick, cur_p)
        _step_at(t_tick, cur_p)

    if retrospective_grid_profile is not None:
        replayed = est.retrospective_map(
            now_s=last_step_t,
            grid_profile=retrospective_grid_profile,
        ).snapshot
    elif terminal_relinearize:
        replayed = est.relinearize(now_s=last_step_t)
    else:
        replayed = est.snapshot()

    reasons: list[str] = []
    r_grid = np.asarray(replayed.t_grid_k, dtype=np.float64)
    t_grid_k_match = False
    max_t_grid_diff_k: float | None = None
    c_grid = _strict_float_array(claimed_belief.t_grid_k)
    if (
        c_grid is None
        or c_grid.size < 2
        or not (
            np.all(np.isfinite(c_grid))
            and np.all(c_grid > 0.0)
            and np.all(np.diff(c_grid) > 0.0)
        )
    ):
        reasons.append("nonfinite_or_nonmonotonic_t_grid_k")
    elif c_grid.shape != r_grid.shape:
        reasons.append("t_grid_k_shape_mismatch")
    else:
        max_t_grid_diff_k = float(np.max(np.abs(c_grid - r_grid)))
        t_grid_k_match = bool(max_t_grid_diff_k <= float(grid_tol_k))
        if not t_grid_k_match:
            reasons.append(
                f"t_grid_k_mismatch_vs_replay:{max_t_grid_diff_k:.9f}K>{float(grid_tol_k):.9f}K"
            )

    basis_kind_match = (claimed_basis_kind is None) or (
        str(claimed_basis_kind) == str(expected_basis_kind)
    )
    if not basis_kind_match:
        reasons.append(
            f"basis_kind_mismatch_vs_replay:{claimed_basis_kind}!={expected_basis_kind}"
        )

    c_mean = _strict_float_array(claimed_belief.q2_mean_w)
    c_sd = _strict_float_array(claimed_belief.q2_sd_w)
    r_mean = np.asarray(replayed.q2_mean_w, dtype=np.float64)
    r_sd = np.asarray(replayed.q2_sd_w, dtype=np.float64)

    invalid_reason = None
    if c_mean is None or c_sd is None:
        invalid_reason = "nonfinite_or_nonpositive_claimed_belief"
    elif c_mean.shape != r_mean.shape or c_sd.shape != r_sd.shape:
        invalid_reason = "shape_mismatch"
    elif not (np.all(np.isfinite(c_mean)) and np.all(np.isfinite(c_sd)) and np.all(c_sd > 0.0)):
        invalid_reason = "nonfinite_or_nonpositive_claimed_belief"
    if invalid_reason is not None:
        return {
            "passed": False,
            "reasons": [invalid_reason, *reasons],
            "numeric_match": False,
            "verified_at_freeze": False,
            "claim_eligibility": "UNVERIFIED",
            "freeze_s": freeze_s,
            "review_s": review_time_s,
            **_journal_prefix_binding(ledger, freeze_s),
            "max_mean_diff_w": None,
            "min_sd_ratio": None,
            "max_sd_ratio": None,
            "min_sd_ratio_vs_replay": None,
            "max_sd_ratio_vs_replay": None,
            "visited_mask_match": False,
            "t_grid_k_match": t_grid_k_match,
            "max_t_grid_diff_k": max_t_grid_diff_k,
            "basis_kind": str(expected_basis_kind),
            "basis_kind_match": basis_kind_match,
            "unique_conversions_match": False,
            "background_match": False,
            "net_match": False,
            "contact_flux_match": False,
            "assembly_params_match": False,
            "release_mode": release_mode,
            "replayed_windows": len(est.windows),
        }

    max_mean_diff = float(np.max(np.abs(c_mean - r_mean)))
    sd_ratios = c_sd / np.maximum(r_sd, 1e-12)
    min_sd_ratio = float(np.min(sd_ratios))
    max_sd_ratio = float(np.max(sd_ratios))
    if max_mean_diff > float(tol_w):
        reasons.append(f"q2_mean_diverges_from_replay:{max_mean_diff:.6f}W>{tol_w:.6f}W")
    if min_sd_ratio < 1.0 - float(sd_rel_tol):
        reasons.append(
            f"q2_sd_understated_vs_replay:min_ratio={min_sd_ratio:.6f}<{1.0 - float(sd_rel_tol):.6f}"
        )
    if max_sd_ratio > 1.0 + float(sd_rel_tol):
        reasons.append(
            f"q2_sd_inflated_vs_replay:max_ratio={max_sd_ratio:.6f}>{1.0 + float(sd_rel_tol):.6f}"
        )
    visited_mask_match = tuple(bool(v) for v in claimed_belief.visited_mask) == tuple(
        bool(v) for v in replayed.visited_mask
    )
    if not visited_mask_match:
        diff_idxs = [
            i
            for i in range(max(len(claimed_belief.visited_mask), len(replayed.visited_mask)))
            if (
                i >= len(claimed_belief.visited_mask)
                or i >= len(replayed.visited_mask)
                or bool(claimed_belief.visited_mask[i]) != bool(replayed.visited_mask[i])
            )
        ]
        reasons.append(f"visited_mask_mismatch_vs_replay:{diff_idxs}")

    raw_uc = claimed_belief.unique_conversions
    if not _is_strict_int(raw_uc):
        unique_conversions_match = False
        reasons.append(f"invalid_unique_conversions_type:{type(raw_uc).__name__}")
    else:
        unique_conversions_match = int(raw_uc) == int(replayed.unique_conversions)
        if not unique_conversions_match:
            reasons.append(
                f"unique_conversions_mismatch_vs_replay:"
                f"{int(raw_uc)}!={int(replayed.unique_conversions)}"
            )

    raw_bg_mean = claimed_belief.background_mean_w
    raw_bg_sd = claimed_belief.background_sd_w
    r_bg_mean = float(replayed.background_mean_w)
    r_bg_sd = float(replayed.background_sd_w)
    background_match = True
    if not (_is_strict_number(raw_bg_mean) and _is_strict_number(raw_bg_sd)):
        background_match = False
        reasons.append("nonfinite_or_nonpositive_claimed_background")
    else:
        c_bg_mean = float(raw_bg_mean)
        c_bg_sd = float(raw_bg_sd)
        if not (math.isfinite(c_bg_mean) and math.isfinite(c_bg_sd) and c_bg_sd > 0.0):
            background_match = False
            reasons.append("nonfinite_or_nonpositive_claimed_background")
        else:
            bg_mean_diff = abs(c_bg_mean - r_bg_mean)
            bg_sd_ratio = c_bg_sd / max(r_bg_sd, 1e-12)
            if bg_mean_diff > float(tol_w):
                background_match = False
                reasons.append(
                    f"background_mean_diverges_from_replay:{bg_mean_diff:.6f}W>{float(tol_w):.6f}W"
                )
            if bg_sd_ratio < 1.0 - float(sd_rel_tol):
                background_match = False
                reasons.append(
                    f"background_sd_understated_vs_replay:"
                    f"ratio={bg_sd_ratio:.6f}<{1.0 - float(sd_rel_tol):.6f}"
                )
            if bg_sd_ratio > 1.0 + float(sd_rel_tol):
                background_match = False
                reasons.append(
                    f"background_sd_inflated_vs_replay:"
                    f"ratio={bg_sd_ratio:.6f}>{1.0 + float(sd_rel_tol):.6f}"
                )

    def _check_scalar_pair(
        label: str,
        c_m_raw: Any,
        c_s_raw: Any,
        r_m_val: float,
        r_s_val: float,
        *,
        abs_tol: float,
    ) -> bool:
        if not (_is_strict_number(c_m_raw) and _is_strict_number(c_s_raw)):
            reasons.append(f"nonfinite_or_nonpositive_claimed_{label}")
            return False
        cm = float(c_m_raw)
        cs = float(c_s_raw)
        if not (math.isfinite(cm) and math.isfinite(cs) and cs > 0.0):
            reasons.append(f"nonfinite_or_nonpositive_claimed_{label}")
            return False
        ok_pair = True
        diff_m = abs(cm - r_m_val)
        if diff_m > abs_tol:
            ok_pair = False
            reasons.append(f"{label}_mean_diverges_from_replay:{diff_m:.6f}>{abs_tol:.6f}")
        s_ratio = cs / max(r_s_val, 1e-12)
        if s_ratio < 1.0 - float(sd_rel_tol):
            ok_pair = False
            reasons.append(
                f"{label}_sd_understated_vs_replay:ratio={s_ratio:.6f}<{1.0 - float(sd_rel_tol):.6f}"
            )
        if s_ratio > 1.0 + float(sd_rel_tol):
            ok_pair = False
            reasons.append(
                f"{label}_sd_inflated_vs_replay:ratio={s_ratio:.6f}>{1.0 + float(sd_rel_tol):.6f}"
            )
        return ok_pair

    # Verify net cooling power N (`net_latest_mean_w` / `net_latest_sd_w`)
    net_match = _check_scalar_pair(
        "net_latest",
        claimed_belief.net_latest_mean_w,
        claimed_belief.net_latest_sd_w,
        float(replayed.net_latest_mean_w),
        float(replayed.net_latest_sd_w),
        abs_tol=float(tol_w),
    )

    # Verify contact flux q_c (`qc_latest_mean_w` / `qc_latest_sd_w`)
    contact_flux_match = _check_scalar_pair(
        "qc_latest",
        claimed_belief.qc_latest_mean_w,
        claimed_belief.qc_latest_sd_w,
        float(replayed.qc_latest_mean_w),
        float(replayed.qc_latest_sd_w),
        abs_tol=float(tol_w),
    )

    # Verify all released assembly posterior means/SDs and derived physical scalars
    assembly_params_match = True
    c_pnames = tuple(str(x) for x in claimed_belief.param_names)
    r_pnames = tuple(str(x) for x in replayed.param_names)
    if c_pnames != r_pnames:
        assembly_params_match = False
        reasons.append("param_names_mismatch_vs_replay")
    else:
        c_pmean = _strict_float_array(claimed_belief.param_post_mean)
        c_psd = _strict_float_array(claimed_belief.param_post_sd)
        r_pmean = np.asarray(replayed.param_post_mean, dtype=np.float64)
        r_psd = np.asarray(replayed.param_post_sd, dtype=np.float64)
        if (
            c_pmean is None
            or c_psd is None
            or c_pmean.shape != r_pmean.shape
            or c_psd.shape != r_psd.shape
            or not (
                np.all(np.isfinite(c_pmean))
                and np.all(np.isfinite(c_psd))
                and (c_psd.size == 0 or np.all(c_psd > 0.0))
            )
        ):
            assembly_params_match = False
            reasons.append("invalid_claimed_assembly_params")
        elif r_pmean.size > 0:
            pmean_diff = float(np.max(np.abs(c_pmean - r_pmean)))
            if pmean_diff > float(tol_w):
                assembly_params_match = False
                reasons.append(
                    f"param_post_mean_diverges_from_replay:{pmean_diff:.6f}>{float(tol_w):.6f}"
                )
            p_ratios = c_psd / np.maximum(r_psd, 1e-12)
            p_min_r = float(np.min(p_ratios))
            p_max_r = float(np.max(p_ratios))
            if p_min_r < 1.0 - float(sd_rel_tol):
                assembly_params_match = False
                reasons.append(
                    f"param_post_sd_understated_vs_replay:min_ratio={p_min_r:.6f}<{1.0 - float(sd_rel_tol):.6f}"
                )
            if p_max_r > 1.0 + float(sd_rel_tol):
                assembly_params_match = False
                reasons.append(
                    f"param_post_sd_inflated_vs_replay:max_ratio={p_max_r:.6f}>{1.0 + float(sd_rel_tol):.6f}"
                )

    for scalar_lbl, m_attr, s_attr in (
        ("contact_g20", "contact_g20_post_mean_w_per_k", "contact_g20_post_sd_w_per_k"),
        ("cu_rrr", "cu_rrr_post_mean", "cu_rrr_post_sd"),
        ("stage2_mass", "stage2_mass_post_mean_kg", "stage2_mass_post_sd_kg"),
    ):
        cm_opt = getattr(claimed_belief, m_attr, None)
        cs_opt = getattr(claimed_belief, s_attr, None)
        rm_opt = getattr(replayed, m_attr, None)
        rs_opt = getattr(replayed, s_attr, None)
        if rm_opt is None and rs_opt is None:
            if cm_opt is not None or cs_opt is not None:
                assembly_params_match = False
                reasons.append(f"{scalar_lbl}_unexpected_nonnull_vs_replay")
        else:
            if cm_opt is None or cs_opt is None or rm_opt is None or rs_opt is None:
                assembly_params_match = False
                reasons.append(f"{scalar_lbl}_missing_vs_replay")
            else:
                ok_sc = _check_scalar_pair(
                    scalar_lbl,
                    cm_opt,
                    cs_opt,
                    float(rm_opt),
                    float(rs_opt),
                    abs_tol=max(float(tol_w), float(sd_rel_tol) * max(1.0, abs(float(rm_opt)))),
                )
                if not ok_sc:
                    assembly_params_match = False

    numeric_match = not reasons
    support = {"channels": REPLAY_CONFLICT_CHANNELS, "intervals": ((0.0, freeze_s),)}
    freeze_status = check_claim_eligibility(True, support, freeze_s, freeze_s, ledger)
    review_status = check_claim_eligibility(True, support, freeze_s, review_time_s, ledger)
    if review_status == "ELIGIBLE" and not numeric_match:
        review_status = "UNVERIFIED"
    if review_status != "ELIGIBLE" and (numeric_match or review_status != "UNVERIFIED"):
        reasons.append(review_status)
    return {
        "passed": review_status == "ELIGIBLE",
        "reasons": reasons,
        "numeric_match": numeric_match,
        "verified_at_freeze": numeric_match and freeze_status == "ELIGIBLE",
        "claim_eligibility": review_status,
        "freeze_s": freeze_s,
        "review_s": review_time_s,
        **_journal_prefix_binding(ledger, freeze_s),
        "max_mean_diff_w": max_mean_diff,
        "min_sd_ratio": min_sd_ratio,
        "max_sd_ratio": max_sd_ratio,
        "min_sd_ratio_vs_replay": min_sd_ratio,
        "max_sd_ratio_vs_replay": max_sd_ratio,
        "visited_mask_match": visited_mask_match,
        "t_grid_k_match": t_grid_k_match,
        "max_t_grid_diff_k": max_t_grid_diff_k,
        "basis_kind": str(expected_basis_kind),
        "basis_kind_match": basis_kind_match,
        "unique_conversions_match": unique_conversions_match,
        "background_match": background_match,
        "net_match": net_match,
        "contact_flux_match": contact_flux_match,
        "assembly_params_match": assembly_params_match,
        "release_mode": release_mode,
        "replayed_windows": len(est.windows),
    }


def verify_belief_provenance(
    belief: BeliefSnapshot,
    ledger: ObservationLedger,
    config: PlantConfig,
    *,
    applied_powers: list[tuple[float, float]] | None = None,
    target_window_schedule: Sequence[tuple[float, float | None]] | None = None,
    relin_every_windows: int | None = None,
    expected_t_grid_k: Sequence[float] | None = None,
    expected_basis_kind: str = DEFAULT_BASIS_KIND,
    claimed_basis_kind: str | None = None,
    noise_config: NoiseModelConfig | None = None,
    terminal_relinearize: bool = False,
    retrospective_grid_profile: QuadratureGridProfile | None = None,
    online_grid_profile: QuadratureGridProfile | None = None,
    reorder_hold_s: float = 0.0,
    edge_period_s: float = 1.0,
    symmetric_tf_edge: bool = True,
    tol_w: float = 1e-4,
    sd_rel_tol: float = 1e-3,
    grid_tol_k: float = 1e-9,
    review_s: float | None = None,
) -> dict[str, Any]:
    """Alias wrapper verifying strict numerical belief parity against immutable ledger via replay."""
    return verify_release_by_replay(
        ledger=ledger,
        applied_powers=applied_powers,
        config=config,
        claimed_belief=belief,
        target_window_schedule=target_window_schedule,
        relin_every_windows=relin_every_windows,
        expected_t_grid_k=expected_t_grid_k,
        expected_basis_kind=expected_basis_kind,
        claimed_basis_kind=claimed_basis_kind,
        noise_config=noise_config,
        terminal_relinearize=terminal_relinearize,
        retrospective_grid_profile=retrospective_grid_profile,
        online_grid_profile=online_grid_profile,
        reorder_hold_s=reorder_hold_s,
        edge_period_s=edge_period_s,
        symmetric_tf_edge=symmetric_tf_edge,
        tol_w=tol_w,
        sd_rel_tol=sd_rel_tol,
        grid_tol_k=grid_tol_k,
        review_s=review_s,
    )


def _validate_trace_tick_index(tick_index: Any, expected_index: int) -> None:
    if type(tick_index) is not int or tick_index != expected_index:
        raise ValueError(f"non_sequential_tick_index: expected {expected_index}, got {tick_index!r}")


def _trace_tick_time(row: dict[str, Any], previous: float | None) -> float:
    raw_state = row["state"]
    now = raw_state.now_s if isinstance(raw_state, PlantState) else raw_state["now_s"]
    if not _is_strict_finite_number(now) or float(now) < 0.0:
        raise ValueError("invalid_state_now_s")
    if previous is not None and float(now) <= previous:
        raise ValueError("nonmonotonic_state_now_s")
    if "now_s" in row and (
        not _is_strict_finite_number(row["now_s"]) or float(row["now_s"]) != float(now)
    ):
        raise ValueError("trace_clock_disagrees_with_state")
    return float(now)


def _coerce_plant_state_for_replay(raw: PlantState | dict[str, Any]) -> PlantState:
    if isinstance(raw, PlantState):
        return raw
    mode, tripped = _coerce_plant_actuator_status(
        raw.get("actuator_mode", "UNKNOWN"),
        raw.get("tripped", None),
    )
    raw_done = raw.get("done")
    if type(raw_done) is not bool and mode != "TRIP" and tripped is not True:
        mode = "UNKNOWN"
    return PlantState(
        now_s=float(raw["now_s"]),
        last_applied_power_w=float(raw["last_applied_power_w"]),
        power_a_w=float(raw["power_a_w"]),
        power_b_w=float(raw["power_b_w"]),
        t2_latest_k=None if raw.get("t2_latest_k") is None else float(raw["t2_latest_k"]),
        t1_latest_k=None if raw.get("t1_latest_k") is None else float(raw["t1_latest_k"]),
        tf_top_latest_k=None if raw.get("tf_top_latest_k") is None else float(raw["tf_top_latest_k"]),
        tf_mid_latest_k=None if raw.get("tf_mid_latest_k") is None else float(raw["tf_mid_latest_k"]),
        tf_bot_latest_k=None if raw.get("tf_bot_latest_k") is None else float(raw["tf_bot_latest_k"]),
        t_screen_latest_k=None if raw.get("t_screen_latest_k") is None else float(raw["t_screen_latest_k"]),
        heater_temp_est_k=None if raw.get("heater_temp_est_k") is None else float(raw["heater_temp_est_k"]),
        virtual_body_t_k=None if raw.get("virtual_body_t_k") is None else float(raw["virtual_body_t_k"]),
        energy_delivered_j=float(raw.get("energy_delivered_j", 0.0)),
        done=raw_done is True,
        actuator_mode=mode,
        tripped=tripped,
    )


def _coerce_input_event_for_replay(raw: InputEvent | dict[str, Any]) -> InputEvent:
    if isinstance(raw, InputEvent):
        return raw
    val_raw = raw.get("value")
    if "value_hex" in raw:
        value_hex = raw["value_hex"]
        if val_raw is not None or value_hex not in ("nan", "inf", "-inf"):
            raise ValueError("invalid input event value_hex")
        val = float.fromhex(value_hex)
    else:
        val = float("nan") if val_raw is None else float(val_raw)
    q_raw = str(raw.get("quality", "good"))
    quality: QualityFlag = (
        q_raw if q_raw in ("good", "suspect", "bad") else "bad"  # type: ignore[assignment]
    )
    return InputEvent(
        channel=str(raw["channel"]),
        conversion_id=int(raw["conversion_id"]),
        sample_time_s=float(raw["sample_time_s"]),
        available_time_s=float(raw["available_time_s"]),
        aperture_s=float(raw["aperture_s"]),
        value=val,
        unit=str(raw["unit"]),
        quality=quality,
        calibration_id=str(raw.get("calibration_id", "nominal_dt670")),
        source_id=str(raw.get("source_id", "sim_plant")),
    )


def _opt_float_close(a: Any, b: Any, tol: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None or isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return False
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError, OverflowError):
        return False
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False
    return abs(fa - fb) <= float(tol)


def _deterministic_values_match(a: Any, b: Any, *, tol: float = 1e-6) -> bool:
    """Strict type- and finiteness-aware deterministic equality for replay verification."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(b, bool):
        return isinstance(a, bool) and a is b
    if isinstance(b, int):
        return isinstance(a, int) and not isinstance(a, bool) and a == b
    if isinstance(b, float):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            return False
        return _opt_float_close(a, b, tol)
    if isinstance(b, str):
        return isinstance(a, str) and a == b
    if isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or len(a) != len(b):
            return False
        return all(_deterministic_values_match(x, y, tol=tol) for x, y in zip(a, b))
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
            return False
        return all(_deterministic_values_match(a[k], b[k], tol=tol) for k in b)
    return bool(a == b)


def verify_closed_loop_decisions_by_replay(
    trace: Sequence[dict[str, Any]],
    config: PlantConfig,
    controller_factory: Callable[[PlantConfig], ControllerProtocol],
    *,
    decision_records: Sequence[dict[str, Any]] | None = None,
    clock_witnesses: Sequence[TickClockWitness | dict[str, Any]] | None = None,
    use_recorded_clock: bool = True,
    require_clock_witness: bool = False,
    max_fallback_rate: float = 0.01,
    max_consecutive_fallbacks: int = 3,
    max_defer_rate: float = 0.02,
    enforce_policy_diagnostics: bool = False,
    expected_external_deadline_ms: float | None = None,
    power_tol_w: float = 1e-6,
    cost_tol: float = 1e-6,
    window_tol_s: float = 1e-6,
    freeze_s: float | None = None,
    review_s: float | None = None,
) -> dict[str, Any]:
    """Independently replay EVERY SINGLE TICK of a closed-loop trace from raw `(state, raw_events)`.

    Architecture (Astra Consultations #5 & #17, hardened per `next63` §5B):
    - Rebuilds a fresh `ObservationLedger` and fresh controller via `controller_factory(config)`
      from scratch (NEVER initializes from claimed posterior or controller internals).
    - When `clock_witness` records are present (or explicitly provided), audits structural
      integrity, tick/time/config/publication digest binding, stage-label ordering, and branch
      predicate parity, then injects `RecordedClock` when `use_recorded_clock=True` to verify
      exact staged consumption with zero overruns, underconsumes, or trailing witnesses.
    - Explicitly separates `external_wall_clock_authenticity = "unverified_offline"` from
      deterministic decision consequence and operational rate diagnostics.
    """
    mismatches: list[dict[str, Any]] = []
    previous_now = None
    tick_times: list[float] = []
    if not trace:
        mismatches.append({"tick_index": None, "field": "trace", "reason": "empty_trace"})
    if review_s is not None and not _is_strict_finite_number(review_s):
        raise ValueError("invalid review time for decision replay")
    if freeze_s is not None and not _is_strict_finite_number(freeze_s):
        raise ValueError("invalid freeze time for decision replay")
    for index, row in enumerate(trace):
        try:
            previous_now = _trace_tick_time(row, previous_now)
            tick_times.append(previous_now)
            if review_s is not None and previous_now > review_s:
                continue
            _validate_trace_tick_index(row.get("tick_index", None if require_clock_witness else index), index)
            if freeze_s is not None and previous_now > freeze_s:
                # The review suffix is not stepped through the controller, but retained
                # clock witnesses must still agree with its observed tick and time.
                decision = (
                    decision_records[index] if decision_records is not None and index < len(decision_records) else {}
                )
                if isinstance(decision, dict) and "now_s" in decision and not _opt_float_close(
                    decision["now_s"], previous_now, 1e-9,
                ):
                    raise ValueError("review_decision_now_s_mismatch")
                for raw_witness in (
                    row.get("clock_witness"),
                    clock_witnesses[index] if clock_witnesses is not None and index < len(clock_witnesses) else None,
                    decision.get("clock_witness") if isinstance(decision, dict) else None,
                ):
                    if raw_witness is None:
                        continue
                    witness = (
                        raw_witness if isinstance(raw_witness, TickClockWitness) else TickClockWitness.from_dict(raw_witness)
                    )
                    _validate_trace_tick_index(witness.tick_index, index)
                    if not _opt_float_close(witness.now_s, previous_now, 1e-9):
                        raise ValueError("review_witness_now_s_mismatch")
            if require_clock_witness and index and previous_now - tick_times[-2] > config.dt_control_s + 1e-9:
                raise ValueError("missing_control_tick")
            raw_events = row.get("raw_events")
            if not isinstance(raw_events, list):
                mismatches.append(
                    {"tick_index": index, "field": "trace.raw_events", "reason": "missing_or_invalid_raw_events"}
                )
                break
            if any(
                not (float(ev.available_time_s if isinstance(ev, InputEvent) else ev["available_time_s"]) <= previous_now)
                for ev in raw_events
            ):
                mismatches.append(
                    {"tick_index": index, "field": "trace.raw_events", "reason": "future_input_event"}
                )
                break
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            mismatches.append({"tick_index": index, "field": "trace.clock", "reason": str(exc)})
            break
    if mismatches:
        return {
            "decision_provenance_status": "mismatch",
            "passed": False,
            "actions_matched": False,
            "decision_records_verified": False,
            "verified_at_freeze": False,
            "claim_eligibility": "UNVERIFIED",
            "ticks_replayed": 0,
            "mismatches": mismatches,
            "clock_replay_used": False,
            "clock_witness_audit": None,
            "external_wall_clock_authenticity": EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE,
        }

    last_trace_s = tick_times[-1]
    freeze_time_s = last_trace_s if freeze_s is None else freeze_s
    review_time_s = last_trace_s if review_s is None else review_s
    if not (
        _is_strict_finite_number(freeze_time_s)
        and _is_strict_finite_number(review_time_s)
        and tick_times[0] <= freeze_time_s <= last_trace_s
        and review_time_s >= freeze_time_s
    ):
        raise ValueError("invalid freeze or review time for decision replay")
    prefix_count = bisect_right(tick_times, freeze_time_s)
    review_count = bisect_right(tick_times, review_time_s)
    review_rows = trace[prefix_count:review_count]
    if decision_records is not None and len(decision_records) == len(trace):
        decision_records = decision_records[:prefix_count]
    if clock_witnesses is not None and len(clock_witnesses) == len(trace):
        clock_witnesses = clock_witnesses[:prefix_count]
    trace = trace[:prefix_count]

    if decision_records is not None and len(decision_records) != len(trace):
        mismatches.append(
            {
                "tick_index": None,
                "field": "decision_records",
                "recorded": len(decision_records),
                "replayed": len(trace),
                "reason": "decision_records_length_mismatch",
            }
        )

    controller = controller_factory(config)
    controller.reset(config)

    # Resolve structured clock witnesses (explicit arg > trace[i] > decision_records[i])
    raw_witnesses: list[Any] | None = None
    if clock_witnesses is not None:
        raw_witnesses = list(clock_witnesses)
    elif any(isinstance(row, dict) and row.get("clock_witness") is not None for row in trace):
        raw_witnesses = [
            row.get("clock_witness") if isinstance(row, dict) else None for row in trace
        ]
    elif decision_records is not None and any(
        isinstance(dr, dict) and dr.get("clock_witness") is not None for dr in decision_records
    ):
        raw_witnesses = [
            dr.get("clock_witness") if isinstance(dr, dict) else None for dr in decision_records
        ]

    clock_replay_used = False
    clock_witness_audit: dict[str, Any] | None = None
    recorded_clock: RecordedClock | None = None
    clock_replay_aborted = False
    ctrl_pcfg = getattr(controller, "_planner_cfg", getattr(controller, "planner_cfg", None))
    exp_deadline_ms = float(getattr(ctrl_pcfg, "deadline_ms", DEFAULT_DEADLINE_MS))
    if expected_external_deadline_ms is not None:
        if (
            isinstance(expected_external_deadline_ms, bool)
            or not isinstance(expected_external_deadline_ms, (int, float))
            or not math.isfinite(float(expected_external_deadline_ms))
            or float(expected_external_deadline_ms) <= 0.0
        ):
            raise ValueError(
                f"invalid_expected_external_deadline_ms:{expected_external_deadline_ms!r}"
            )
        exp_ext_deadline_ms = float(expected_external_deadline_ms)
    else:
        exp_ext_deadline_ms = exp_deadline_ms
    seen_ext_deadline_ms: float | None = None
    validated_witness_dicts: list[dict[str, Any] | None] | None = None

    if require_clock_witness and raw_witnesses is None:
        mismatches.append(
            {
                "tick_index": None,
                "field": "clock_witness",
                "reason": "missing_required_clock_witnesses",
            }
        )

    if raw_witnesses is not None:
        exp_cfg_digest = compute_clock_config_digest(
            config,
            ctrl_pcfg,
            defer_budget_frac=DEFAULT_DEFER_BUDGET_FRAC,
        )
        # Precompute expected per-tick `now_s` and publication digests from immutable trace inputs
        pre_ledger = ObservationLedger()
        exp_now_seq: list[float] = []
        exp_pub_digests: list[str] = []
        for pre_idx, pre_row in enumerate(trace):
            pre_state = _coerce_plant_state_for_replay(pre_row["state"])
            pre_evs = [
                _coerce_input_event_for_replay(ev) for ev in pre_row["raw_events"]
            ]
            pre_new = pre_ledger.ingest(pre_evs, pre_state.now_s)
            exp_now_seq.append(float(pre_state.now_s))
            exp_pub_digests.append(
                compute_tick_publication_digest(
                    tick_index=pre_idx,
                    state=pre_state,
                    new_events=pre_new,
                    ledger_unique_count=pre_ledger.unique_count,
                )
            )

        clock_witness_audit = validate_clock_witnesses(
            raw_witnesses,
            expected_deadline_budget_ms=exp_deadline_ms,
            expected_defer_budget_frac=DEFAULT_DEFER_BUDGET_FRAC,
            expected_tick_count=len(trace),
            expected_now_s_seq=exp_now_seq,
            expected_config_digest=exp_cfg_digest,
            expected_publication_digests=exp_pub_digests,
            decision_records=decision_records,
            max_fallback_rate=max_fallback_rate,
            max_consecutive_fallbacks=max_consecutive_fallbacks,
            max_defer_rate=max_defer_rate,
        )
        for sf in clock_witness_audit["structural_failures"]:
            mismatches.append(
                {
                    "tick_index": sf.get("tick_index"),
                    "field": "clock_witness",
                    "reason": str(sf.get("reason", "clock_witness_structural_failure")),
                    "detail": sf,
                }
            )
        if enforce_policy_diagnostics and not clock_witness_audit["policy_diagnostics_ok"]:
            for pw in clock_witness_audit["policy_diagnostic_warnings"]:
                mismatches.append(
                    {
                        "tick_index": None,
                        "field": "clock_witness.policy_diagnostic",
                        "reason": str(pw.get("reason", "clock_witness_policy_diagnostic")),
                        "detail": pw,
                    }
                )

        parsed_witnesses: list[TickClockWitness] = []
        validated_witness_dicts = []
        parse_ok = True
        for raw_w in raw_witnesses:
            if isinstance(raw_w, TickClockWitness):
                parsed_witnesses.append(raw_w)
                validated_witness_dicts.append(raw_w.to_dict())
            else:
                try:
                    pw_obj = TickClockWitness.from_dict(raw_w)
                    parsed_witnesses.append(pw_obj)
                    validated_witness_dicts.append(pw_obj.to_dict())
                except ClockWitnessError:
                    parse_ok = False
                    validated_witness_dicts.append(None)

        if use_recorded_clock and hasattr(controller, "set_clock_fn") and parse_ok:
            recorded_clock = RecordedClock(
                parsed_witnesses,
                expected_config_digest=exp_cfg_digest,
            )
            controller.set_clock_fn(recorded_clock)
            clock_replay_used = True

    ledger = ObservationLedger()
    ticks_replayed = 0
    _action_float_tols: dict[str, float] = {
        "power_w": power_tol_w,
        "window_duration_s": window_tol_s,
    }
    _dr_float_tols: dict[str, float] = {
        "now_s": window_tol_s,
        "dt_control_s": window_tol_s,
        "decision_period_s": window_tol_s,
        "actual_replan_dt_s": window_tol_s,
        "power_w": power_tol_w,
        "last_applied_power_w": power_tol_w,
        "power_a_w": power_tol_w,
        "power_b_w": power_tol_w,
        "window_duration_s": window_tol_s,
        "limiting_gain_mw": max(cost_tol, 1e-6),
        "cold_margin_w": power_tol_w,
    }
    _cand_float_tols: dict[str, float] = {
        "executed_power_w": power_tol_w,
        "power_w": power_tol_w,
        "target_power_w": power_tol_w,
        "cost_lo": cost_tol,
        "cost_hi": cost_tol,
        "objective_j": cost_tol,
        "window_duration_s": window_tol_s,
    }

    for idx, row in enumerate(trace):
        state = _coerce_plant_state_for_replay(row["state"])
        raw_events = [_coerce_input_event_for_replay(ev) for ev in row["raw_events"]]
        new_events = ledger.ingest(raw_events, state.now_s)
        tick_idx = int(row.get("tick_index", idx))
        now_s = float(state.now_s)
        try:
            action = controller.step(state, new_events, ledger)
        except ClockWitnessError as exc:
            clock_replay_aborted = True
            mismatches.append(
                {
                    "tick_index": tick_idx,
                    "now_s": now_s,
                    "field": "clock_witness.replay",
                    "reason": str(exc),
                }
            )
            break
        ticks_replayed += 1

        rec_act = row.get("action")
        rep_act = serialize_control_action(action)

        # 1. Mandatory exact key-set and value parity on EVERY serialized `trace[i]["action"]` field
        if not isinstance(rec_act, dict):
            mismatches.append(
                {
                    "tick_index": tick_idx,
                    "now_s": now_s,
                    "field": "action",
                    "reason": "invalid_recorded_action",
                }
            )
        else:
            missing_act = sorted(set(rep_act.keys()) - set(rec_act.keys()))
            if missing_act:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "action",
                        "reason": f"missing_action_keys:{','.join(missing_act)}",
                        "missing_keys": missing_act,
                    }
                )
            extra_act = sorted(set(rec_act.keys()) - set(rep_act.keys()))
            if extra_act:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "action",
                        "reason": f"unexpected_action_keys:{','.join(extra_act)}",
                        "unexpected_keys": extra_act,
                    }
                )
            for k, rep_val in rep_act.items():
                if k not in rec_act:
                    continue
                rec_val = rec_act[k]
                tol = _action_float_tols.get(k)
                if tol is not None:
                    ok = _opt_float_close(rec_val, rep_val, tol)
                else:
                    ok = _deterministic_values_match(rec_val, rep_val, tol=1e-9)
                if not ok:
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": k,
                            "recorded": rec_val,
                            "replayed": rep_val,
                        }
                    )

        # 1b. Strict parity on trace-level timing / clock / fallback metadata when present (P1-1)
        rep_dr_live = getattr(controller, "last_decision_record", None)
        rep_cw_live = (
            rep_dr_live.get("clock_witness") if isinstance(rep_dr_live, dict) else None
        )
        val_cw_i = (
            validated_witness_dicts[idx]
            if (validated_witness_dicts is not None and idx < len(validated_witness_dicts))
            else None
        )
        row_tick_ms_valid = False
        row_tick_ms_val: float | None = None
        if "tick_ms" in row:
            raw_t_ms = row["tick_ms"]
            if (
                isinstance(raw_t_ms, bool)
                or not isinstance(raw_t_ms, (int, float))
                or not math.isfinite(float(raw_t_ms))
            ):
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "trace.tick_ms",
                        "reason": "nonfinite_or_invalid_trace_tick_ms",
                        "recorded": raw_t_ms,
                    }
                )
            else:
                row_tick_ms_valid = True
                row_tick_ms_val = float(raw_t_ms)

        row_deadline_ms = exp_ext_deadline_ms
        if "external_deadline_ms" in row:
            raw_ext_dl = row["external_deadline_ms"]
            if (
                isinstance(raw_ext_dl, bool)
                or not isinstance(raw_ext_dl, (int, float))
                or not math.isfinite(float(raw_ext_dl))
                or float(raw_ext_dl) <= 0.0
            ):
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "trace.external_deadline_ms",
                        "reason": "invalid_external_deadline_ms",
                        "recorded": raw_ext_dl,
                    }
                )
            else:
                ext_dl_val = float(raw_ext_dl)
                if seen_ext_deadline_ms is None:
                    seen_ext_deadline_ms = ext_dl_val
                elif abs(ext_dl_val - seen_ext_deadline_ms) > 1e-9:
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": "trace.external_deadline_ms",
                            "reason": "non_constant_external_deadline_ms",
                            "recorded": ext_dl_val,
                            "replayed": seen_ext_deadline_ms,
                        }
                    )
                if abs(ext_dl_val - exp_ext_deadline_ms) > 1e-9:
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": "trace.external_deadline_ms",
                            "reason": "external_deadline_ms_mismatch",
                            "recorded": ext_dl_val,
                            "replayed": exp_ext_deadline_ms,
                        }
                    )

        if "controller_wall_deadline_exceeded" in row:
            raw_wall_exc = row["controller_wall_deadline_exceeded"]
            if not isinstance(raw_wall_exc, bool) or not row_tick_ms_valid:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "trace.controller_wall_deadline_exceeded",
                        "reason": "invalid_wall_deadline_flag_or_missing_tick_ms",
                        "recorded": raw_wall_exc,
                    }
                )
            else:
                exp_wall_exc = bool(float(row_tick_ms_val) > row_deadline_ms)  # type: ignore[arg-type]
                if raw_wall_exc != exp_wall_exc:
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": "trace.controller_wall_deadline_exceeded",
                            "recorded": raw_wall_exc,
                            "replayed": exp_wall_exc,
                        }
                    )

        if "deadline_fallback_triggered" in row:
            raw_tr_fb = row["deadline_fallback_triggered"]
            exp_tr_fb = (
                bool(rep_cw_live["deadline_fallback_triggered"])
                if isinstance(rep_cw_live, dict) and "deadline_fallback_triggered" in rep_cw_live
                else (
                    bool(val_cw_i["deadline_fallback_triggered"])
                    if val_cw_i is not None
                    else bool(action.fallback_used)
                )
            )
            if (
                not isinstance(raw_tr_fb, bool)
                or raw_tr_fb != exp_tr_fb
                or raw_tr_fb != bool(action.fallback_used)
            ):
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "trace.deadline_fallback_triggered",
                        "recorded": raw_tr_fb,
                        "replayed": exp_tr_fb,
                    }
                )

        if "deferred_for_budget" in row:
            raw_tr_def = row["deferred_for_budget"]
            exp_tr_def = (
                bool(rep_cw_live["deferred_for_budget"])
                if isinstance(rep_cw_live, dict) and "deferred_for_budget" in rep_cw_live
                else (
                    bool(val_cw_i["deferred_for_budget"])
                    if val_cw_i is not None
                    else False
                )
            )
            if not isinstance(raw_tr_def, bool) or raw_tr_def != exp_tr_def:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "trace.deferred_for_budget",
                        "recorded": raw_tr_def,
                        "replayed": exp_tr_def,
                    }
                )

        if "clock_witness" in row:
            raw_tr_cw = row["clock_witness"]
            if clock_replay_used:
                ok_tr_cw = _deterministic_values_match(raw_tr_cw, rep_cw_live, tol=1e-9)
                exp_tr_cw = rep_cw_live
            elif raw_witnesses is not None:
                ok_tr_cw = val_cw_i is not None and _deterministic_values_match(
                    raw_tr_cw, val_cw_i, tol=1e-9
                )
                exp_tr_cw = val_cw_i
            else:
                ok_tr_cw = raw_tr_cw is None
                exp_tr_cw = None
            if not ok_tr_cw:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "trace.clock_witness",
                        "recorded": raw_tr_cw,
                        "replayed": exp_tr_cw,
                    }
                )

        # 2. Strict exact key-set and value parity on `decision_record` & every candidate dict
        if decision_records is not None and idx < len(decision_records):
            rec_dr = decision_records[idx]
            rep_dr = getattr(controller, "last_decision_record", None)
            if not isinstance(rep_dr, dict) or not rep_dr:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "decision_record",
                        "reason": "controller_missing_last_decision_record",
                    }
                )
                continue
            if not isinstance(rec_dr, dict):
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "decision_record",
                        "reason": "invalid_recorded_decision_record",
                    }
                )
                continue

            missing_dr = sorted(set(rep_dr.keys()) - set(rec_dr.keys()))
            if missing_dr:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "decision_record",
                        "reason": f"missing_decision_record_keys:{','.join(missing_dr)}",
                        "missing_keys": missing_dr,
                    }
                )
            extra_dr = sorted(set(rec_dr.keys()) - set(rep_dr.keys()))
            if extra_dr:
                mismatches.append(
                    {
                        "tick_index": tick_idx,
                        "now_s": now_s,
                        "field": "decision_record",
                        "reason": f"unexpected_decision_record_keys:{','.join(extra_dr)}",
                        "unexpected_keys": extra_dr,
                    }
                )

            # Explicit cross-check: decision_record["menu_id"] == action["menu_id"] == live action.menu_id
            if "menu_id" in rec_dr:
                rec_dr_menu = rec_dr["menu_id"]
                rec_act_menu = rec_act.get("menu_id") if isinstance(rec_act, dict) else None
                live_menu = str(action.menu_id)
                if (
                    not isinstance(rec_dr_menu, str)
                    or rec_dr_menu != live_menu
                    or (rec_act_menu is not None and rec_dr_menu != rec_act_menu)
                ):
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": "decision_record.menu_id",
                            "recorded": rec_dr_menu,
                            "replayed": live_menu,
                        }
                    )

            for k, rep_val in rep_dr.items():
                if k not in rec_dr or k in ("evaluated_candidates", "menu_id"):
                    continue
                rec_val = rec_dr[k]

                # Clock witness & tick_ms parity (P1-2):
                # - Always bind decision_record["clock_witness"] to validated raw_witnesses[idx]
                #   even when use_recorded_clock=False; under RecordedClock, also require exact
                #   replayed parity on both clock_witness and tick_ms!
                if k == "clock_witness":
                    if clock_replay_used:
                        ok_cw = _deterministic_values_match(rec_val, rep_val, tol=1e-9) and (
                            val_cw_i is None
                            or _deterministic_values_match(rec_val, val_cw_i, tol=1e-9)
                        )
                    elif raw_witnesses is not None:
                        ok_cw = val_cw_i is not None and _deterministic_values_match(
                            rec_val, val_cw_i, tol=1e-9
                        )
                    elif rep_val is None:
                        ok_cw = rec_val is None
                    else:
                        try:
                            TickClockWitness.from_dict(rec_val)
                            ok_cw = True
                        except ClockWitnessError:
                            ok_cw = False
                    if not ok_cw:
                        mismatches.append(
                            {
                                "tick_index": tick_idx,
                                "now_s": now_s,
                                "field": "decision_record.clock_witness",
                                "recorded": rec_val,
                                "replayed": rep_val if clock_replay_used else val_cw_i,
                            }
                        )
                    continue

                if k == "tick_ms":
                    if (
                        isinstance(rec_val, bool)
                        or not isinstance(rec_val, (int, float))
                        or not math.isfinite(float(rec_val))
                    ):
                        mismatches.append(
                            {
                                "tick_index": tick_idx,
                                "now_s": now_s,
                                "field": "decision_record.tick_ms",
                                "reason": "nonfinite_or_invalid_tick_ms",
                                "recorded": rec_val,
                                "replayed": rep_val,
                            }
                        )
                    elif clock_replay_used and not _opt_float_close(rec_val, rep_val, 1e-6):
                        mismatches.append(
                            {
                                "tick_index": tick_idx,
                                "now_s": now_s,
                                "field": "decision_record.tick_ms",
                                "reason": "recorded_clock_tick_ms_mismatch",
                                "recorded": rec_val,
                                "replayed": rep_val,
                            }
                        )
                    continue

                if k == "decision_kind":
                    if (
                        not isinstance(rec_val, str)
                        or rec_val.strip().lower() != str(rep_val).strip().lower()
                    ):
                        mismatches.append(
                            {
                                "tick_index": tick_idx,
                                "now_s": now_s,
                                "field": "decision_kind",
                                "recorded": rec_val,
                                "replayed": rep_val,
                            }
                        )
                    continue

                if k == "applied_interval_s":
                    ok_iv = (
                        isinstance(rec_val, (list, tuple))
                        and isinstance(rep_val, (list, tuple))
                        and len(rec_val) == 2
                        and len(rep_val) == 2
                        and _opt_float_close(rec_val[0], rep_val[0], window_tol_s)
                        and _opt_float_close(rec_val[1], rep_val[1], window_tol_s)
                    )
                    if not ok_iv:
                        mismatches.append(
                            {
                                "tick_index": tick_idx,
                                "now_s": now_s,
                                "field": "decision_record.applied_interval_s",
                                "recorded": rec_val,
                                "replayed": rep_val,
                            }
                        )
                    continue

                if k == "window_choice":
                    if rep_val is None:
                        ok_wc = rec_val is None
                    else:
                        ok_wc = (
                            isinstance(rec_val, dict)
                            and isinstance(rep_val, dict)
                            and set(rec_val.keys()) == set(rep_val.keys())
                            and _opt_float_close(
                                rec_val.get("duration_s"), rep_val.get("duration_s"), window_tol_s
                            )
                            and _deterministic_values_match(
                                rec_val.get("status"), rep_val.get("status")
                            )
                        )
                    if not ok_wc:
                        mismatches.append(
                            {
                                "tick_index": tick_idx,
                                "now_s": now_s,
                                "field": "decision_record.window_choice",
                                "recorded": rec_val,
                                "replayed": rep_val,
                            }
                        )
                    continue

                tol = _dr_float_tols.get(k)
                if tol is not None:
                    ok = _opt_float_close(rec_val, rep_val, tol)
                else:
                    ok = _deterministic_values_match(rec_val, rep_val, tol=1e-6)
                if not ok:
                    field_name = "replanned" if k == "replanned" else f"decision_record.{k}"
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": field_name,
                            "recorded": rec_val,
                            "replayed": rep_val,
                        }
                    )

            # 3. Exact key-set and value parity on EVERY evaluated candidate dict
            if "evaluated_candidates" in rec_dr and "evaluated_candidates" in rep_dr:
                rec_raw_cands = rec_dr["evaluated_candidates"]
                rep_raw_cands = rep_dr["evaluated_candidates"]
                if not isinstance(rec_raw_cands, (list, tuple)):
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": "evaluated_candidates",
                            "reason": "invalid_evaluated_candidates_container",
                        }
                    )
                    continue
                rec_cands = list(rec_raw_cands)
                rep_cands = list(rep_raw_cands or ())
                if len(rec_cands) != len(rep_cands):
                    mismatches.append(
                        {
                            "tick_index": tick_idx,
                            "now_s": now_s,
                            "field": "evaluated_candidates.count",
                            "recorded": len(rec_cands),
                            "replayed": len(rep_cands),
                        }
                    )
                else:
                    for c_idx, (rc, pc) in enumerate(zip(rec_cands, rep_cands)):
                        if not isinstance(rc, dict) or not isinstance(pc, dict):
                            mismatches.append(
                                {
                                    "tick_index": tick_idx,
                                    "now_s": now_s,
                                    "field": f"evaluated_candidates[{c_idx}]",
                                    "reason": "invalid_candidate_entry",
                                }
                            )
                            continue

                        for mk in sorted(set(pc.keys()) - set(rc.keys())):
                            mismatches.append(
                                {
                                    "tick_index": tick_idx,
                                    "now_s": now_s,
                                    "field": f"evaluated_candidates[{c_idx}].{mk}",
                                    "reason": f"missing_candidate_field:{mk}",
                                    "recorded": None,
                                    "replayed": pc.get(mk),
                                }
                            )
                        for ek in sorted(set(rc.keys()) - set(pc.keys())):
                            mismatches.append(
                                {
                                    "tick_index": tick_idx,
                                    "now_s": now_s,
                                    "field": f"evaluated_candidates[{c_idx}].{ek}",
                                    "reason": f"unexpected_candidate_field:{ek}",
                                    "recorded": rc.get(ek),
                                    "replayed": None,
                                }
                            )
                        for ck, pc_val in pc.items():
                            if ck not in rc:
                                continue
                            rc_val = rc[ck]
                            tol = _cand_float_tols.get(ck)
                            if tol is not None:
                                ok = _opt_float_close(rc_val, pc_val, tol)
                            else:
                                ok = _deterministic_values_match(rc_val, pc_val, tol=1e-6)
                            if not ok:
                                mismatches.append(
                                    {
                                        "tick_index": tick_idx,
                                        "now_s": now_s,
                                        "field": f"evaluated_candidates[{c_idx}].{ck}",
                                        "recorded": rc_val,
                                        "replayed": pc_val,
                                    }
                                )

    if recorded_clock is not None and not clock_replay_aborted:
        try:
            recorded_clock.assert_fully_consumed(expected_tick_count=len(trace))
        except ClockWitnessError as exc:
            mismatches.append(
                {
                    "tick_index": None,
                    "field": "clock_witness.consumption",
                    "reason": str(exc),
                }
            )

    journal_binding = _journal_prefix_binding(ledger, freeze_time_s)
    if journal_binding["journal_prefix_count"] != ledger.unique_count:
        mismatches.append(
            {"tick_index": None, "field": "trace.raw_events", "reason": "causal_journal_prefix_mismatch"},
        )
    no_mismatches = not mismatches
    support = {"channels": REPLAY_CONFLICT_CHANNELS, "intervals": ((0.0, freeze_time_s),)}
    freeze_status = check_claim_eligibility(True, support, freeze_time_s, freeze_time_s, ledger)
    for row in review_rows:
        state = _coerce_plant_state_for_replay(row["state"])
        ledger.ingest(
            [_coerce_input_event_for_replay(ev) for ev in row["raw_events"]],
            state.now_s,
        )

    review_status = check_claim_eligibility(True, support, freeze_time_s, review_time_s, ledger)
    if review_status in ("CONFLICTING_CONVERSION", "POST_FREEZE_CONFLICT"):
        mismatches.append({"tick_index": None, "field": "journal.correspondence", "reason": review_status})
    if review_status == "ELIGIBLE" and (
        freeze_status != "ELIGIBLE" or not no_mismatches or decision_records is None
    ):
        review_status = "UNVERIFIED"

    if mismatches:
        status = "mismatch"
    elif decision_records is None:
        status = "actions_only_unverified"
    elif review_status != "ELIGIBLE":
        status = "unverified"
    else:
        status = "verified"
    decision_records_verified = review_status == "ELIGIBLE"
    return {
        "decision_provenance_status": status,
        "passed": decision_records_verified,
        "actions_matched": no_mismatches,
        "decision_records_verified": decision_records_verified,
        "verified_at_freeze": bool(no_mismatches and freeze_status == "ELIGIBLE" and decision_records is not None),
        "claim_eligibility": review_status,
        "freeze_s": freeze_time_s,
        "review_s": review_time_s,
        **journal_binding,
        "ticks_replayed": ticks_replayed,
        "mismatches": mismatches,
        "clock_replay_used": clock_replay_used,
        "clock_witness_audit": clock_witness_audit,
        "external_wall_clock_authenticity": EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE,
    }


def _compute_regime_split(
    *,
    q2_mean: np.ndarray,
    truth: TruthReference,
    scenario: BenchmarkScenario,
    config: PlantConfig,
    obs_t2_k: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute Astra's exact pointwise 3-metric split (zero temperature-averaging artifact!).

    1. Physical regime departure: evaluates exact stationary reference
       `Q2_ref(t2_i) = max(true_q2_curve_w(t2_i, scenario), 0.0)` at EVERY recorded
       `(t2_i, q2_eff_i)` in `(truth.history_t2_k, truth.history_q2_w)` so static runs
       (`memory_strength_w == 0` and `t1_coupling_w_per_k == 0`) yield exact `0.0 W`!
    2. Reconstruction error vs path-conditioned `Q2_eff`: interpolates `q2_mean` in log-T
       onto exact visited-domain `t2_i` points and compares against `q2_eff_i` on matched support.
    3. Total error vs stationary reference `truth.q2_true_w` on `truth.t_grid_k`.
    """
    t_grid = np.asarray(truth.t_grid_k, dtype=np.float64)
    t_grid_tuple = tuple(float(x) for x in truth.t_grid_k)
    q2_ref_grid = np.asarray(truth.q2_true_w, dtype=np.float64)
    n_knots = len(truth.t_grid_k)

    n_hist = min(len(truth.history_t2_k), len(truth.history_q2_w))
    pairs = [
        (float(truth.history_t2_k[i]), float(truth.history_q2_w[i]))
        for i in range(n_hist)
        if math.isfinite(float(truth.history_t2_k[i]))
        and float(truth.history_t2_k[i]) > 0.0
        and math.isfinite(float(truth.history_q2_w[i]))
    ]

    t_lo = float(config.t_domain_min_k)
    t_hi = float(config.t_domain_max_k)
    obs_valid = [float(t) for t in (obs_t2_k or ()) if math.isfinite(float(t))]
    if obs_valid:
        vis_lo = max(t_lo, min(obs_valid))
        vis_hi = min(t_hi, max(obs_valid))
    else:
        vis_lo = t_lo
        vis_hi = t_hi

    if pairs:
        t_arr = np.asarray([p[0] for p in pairs], dtype=np.float64)
        q_eff_arr = np.asarray([p[1] for p in pairs], dtype=np.float64)
        q_ref_arr = np.maximum(
            np.asarray(true_q2_curve_w(t_arr, scenario), dtype=np.float64),
            0.0,
        )
        deltas = q_eff_arr - q_ref_arr
        dep_rms = float(np.sqrt(np.mean(deltas * deltas)))
        dep_max = float(np.max(np.abs(deltas)))

        # Matched-support path reconstruction error inside visited core domain
        in_vis = (t_arr >= vis_lo - 1e-9) & (t_arr <= vis_hi + 1e-9)
        if not bool(np.any(in_vis)):
            in_vis = (t_arr >= float(t_grid[0]) - 1e-9) & (t_arr <= float(t_grid[-1]) + 1e-9)
        if not bool(np.any(in_vis)):
            # Short startup-only run (e.g. T2 in 280..297 K before crossing 280 K)
            in_vis = np.ones_like(t_arr, dtype=bool)
        if bool(np.any(in_vis)) and np.all(np.isfinite(q2_mean)):
            t_sel = t_arr[in_vis]
            q_eff_sel = q_eff_arr[in_vis]
            # Exact natural log-T cubic spline basis matching `inference.py::q2_basis_weights`
            q_est_sel = np.asarray(
                [float(q2_basis_weights(float(t_val), t_grid_tuple) @ q2_mean) for t_val in t_sel],
                dtype=np.float64,
            )
            err_vs_path = q_est_sel - q_eff_sel
            rmse_vs_path = float(np.sqrt(np.mean(err_vs_path * err_vs_path)))
            bias_vs_path = float(np.mean(err_vs_path))
            n_path_points = int(t_sel.size)
        else:
            rmse_vs_path = None
            bias_vs_path = None
            n_path_points = 0

        # Per-knot matched path diagnostic: exact Q2_ref(T_k) + local mean departure (zero on static!)
        t_min_h = float(np.min(t_arr))
        t_max_h = float(np.max(t_arr))
        res_k = max(float(config.target_resolution_k), 0.5)
        q2_eff_path: list[float | None] = []
        order = np.argsort(t_arr)
        t_sorted = t_arr[order]
        d_sorted = deltas[order]
        for idx_k, tg in enumerate(truth.t_grid_k):
            t_val = float(tg)
            tol = (
                min(max(0.12 * t_val, 0.5), 0.5 * res_k)
                if t_val <= 15.0
                else max(0.12 * t_val, 0.5 * res_k)
            )
            near = np.abs(t_arr - t_val) <= tol
            if bool(np.any(near)):
                q2_eff_path.append(float(q2_ref_grid[idx_k] + float(np.mean(deltas[near]))))
            elif t_min_h <= t_val <= t_max_h and t_sorted.size >= 2:
                q2_eff_path.append(
                    float(q2_ref_grid[idx_k] + float(np.interp(t_val, t_sorted, d_sorted)))
                )
            else:
                q2_eff_path.append(None)
        n_path_knots = sum(1 for v in q2_eff_path if v is not None)
    else:
        q2_eff_path = [None] * n_knots
        rmse_vs_path = None
        bias_vs_path = None
        dep_rms = None
        dep_max = None
        n_path_points = 0
        n_path_knots = 0

    err_vs_ref = q2_mean - q2_ref_grid
    return {
        "interpolation_basis": "natural_log_t_cubic_spline",
        "n_path_points": int(n_path_points),
        "n_path_knots": int(n_path_knots),
        "q2_eff_path_w": q2_eff_path,
        "rmse_vs_path_q2_w": rmse_vs_path,
        "bias_vs_path_q2_w": bias_vs_path,
        "physical_regime_departure_rms_w": dep_rms,
        "physical_regime_departure_max_w": dep_max,
        "rmse_vs_ref_q2_w": _json_float(float(np.sqrt(np.mean(err_vs_ref * err_vs_ref)))),
        "bias_vs_ref_q2_w": _json_float(float(np.mean(err_vs_ref))),
    }


def _lifecycle_events_to_tuples(
    lifecycle_events: dict[str, Any] | Sequence[tuple[float, str]] | None,
) -> list[tuple[float, str]]:
    """Normalize evaluator lifecycle event dict or sequence into `(time_s, LABEL)` tuples."""
    if lifecycle_events is None:
        return []
    if not isinstance(lifecycle_events, dict):
        return [(float(t), str(lbl)) for t, lbl in lifecycle_events]

    out: list[tuple[float, str]] = []
    key_map = (
        ("engage_time_s", "ACTIVE_CONTINUOUS_HEATING"),
        ("ramp_begin_s", "TERMINAL_RAMP_DOWN"),
        ("zero_confirmed_s", "ZERO_LOAD_COOLDOWN_SETTLE"),
        ("base_settled_s", "BASE_SETTLED"),
        ("trip_time_s", "TRIP"),
        ("stop_time_s", "STOP"),
    )
    for key, label in key_map:
        val = lifecycle_events.get(key)
        if val is not None and math.isfinite(float(val)):
            out.append((float(val), label))
    out.sort(key=lambda x: x[0])
    return out


def _invoke_audit_continuous_heating(
    applied_powers: list[tuple[float, float]],
    *,
    branch_powers: list[tuple[float, float, float]] | None = None,
    lifecycle_events: dict[str, Any] | Sequence[tuple[float, str]] | None = None,
    require_branch_powers: bool = False,
    enforce_no_flat_plateau: bool = False,
) -> dict[str, Any]:
    """Check the applied trace for isolated jumps using the cold-end curvature ceiling."""
    return audit_continuous_heating(
        applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=_lifecycle_events_to_tuples(lifecycle_events),
        require_branch_powers=require_branch_powers,
        enforce_no_flat_plateau=enforce_no_flat_plateau,
        max_step_curvature_w_per_s2=0.15,
    )


ACHIEVABILITY_BANDS_K: tuple[tuple[str, float, float, bool], ...] = (
    ("280-300 K", 280.0, 300.0, True),
    ("20-280 K", 20.0, 280.0, False),
    ("6-20 K", 6.0, 20.0, False),
    ("3-6 K", 3.0, 6.0, False),
)


def compute_achievability_map(
    belief: BeliefSnapshot,
    truth: TruthReference,
    config: PlantConfig,
    *,
    windows: Sequence[Any] | None = None,
    obs_t2_k: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute achievability breakdown across Astra's 4 physical temperature bands + cold tail.

    Reports per-band mean/max posterior SD [mW], relative SD [%], empirical RMSE [mW],
    visited knot fraction, local temperature resolution [K], and theoretical Watt-reference
    gain SD lower bounds at 0.25%, 0.50%, and 1.00% gain SD.
    """
    t_grid = truth.t_grid_k
    q2_ref = np.asarray(truth.q2_true_w, dtype=np.float64)
    q2_mean, q2_sd, belief_visited = _align_belief_to_grid(belief, t_grid)

    t2_samples = [
        float(t)
        for t in (obs_t2_k if obs_t2_k is not None else truth.history_t2_k)
        if math.isfinite(float(t))
    ]
    bands_out: list[dict[str, Any]] = []
    for label, lo_k, hi_k, hi_inclusive in ACHIEVABILITY_BANDS_K:
        idxs = [
            i
            for i, tg in enumerate(t_grid)
            if (lo_k <= float(tg) <= hi_k if hi_inclusive else lo_k <= float(tg) < hi_k)
        ]
        in_band_samples = sorted(
            t for t in t2_samples if lo_k <= t <= hi_k
        )
        if in_band_samples:
            pts = [lo_k, *in_band_samples, hi_k]
            local_res_k = float(np.max(np.diff(np.asarray(pts, dtype=np.float64))))
        else:
            local_res_k = float(hi_k - lo_k)

        if idxs:
            sd_sub = q2_sd[idxs]
            mean_sub = q2_mean[idxs]
            ref_sub = q2_ref[idxs]
            err_sub = mean_sub - ref_sub
            vis_frac = float(sum(1 for i in idxs if belief_visited[i])) / float(len(idxs))
            mean_sd_mw = _json_float(float(1000.0 * np.mean(sd_sub)))
            max_sd_mw = _json_float(float(1000.0 * np.max(sd_sub)))
            rel_sd_pct = _json_float(
                float(100.0 * np.mean(sd_sub / np.maximum(np.abs(ref_sub), 1e-6)))
            )
            rmse_mw = _json_float(float(1000.0 * np.sqrt(np.mean(err_sub * err_sub))))
            ref_rms_w = float(np.sqrt(np.mean(ref_sub * ref_sub)))
            gain_bounds = {
                "gain_0.25pct_mw": float(1000.0 * 0.0025 * ref_rms_w),
                "gain_0.50pct_mw": float(1000.0 * 0.0050 * ref_rms_w),
                "gain_1.00pct_mw": float(1000.0 * 0.0100 * ref_rms_w),
            }
        else:
            vis_frac = 0.0
            mean_sd_mw = None
            max_sd_mw = None
            rel_sd_pct = None
            rmse_mw = None
            gain_bounds = {
                "gain_0.25pct_mw": None,
                "gain_0.50pct_mw": None,
                "gain_1.00pct_mw": None,
            }

        bands_out.append(
            {
                "band": label,
                "t_min_k": float(lo_k),
                "t_max_k": float(hi_k),
                "knots_k": [float(t_grid[i]) for i in idxs],
                "n_knots": len(idxs),
                "mean_sd_mw": mean_sd_mw,
                "max_sd_mw": max_sd_mw,
                "rel_sd_pct": rel_sd_pct,
                "rmse_mw": rmse_mw,
                "visited_knot_frac": vis_frac,
                "local_temp_resolution_k": local_res_k,
                "watt_ref_gain_sd_bounds_mw": gain_bounds,
            }
        )

    cold_tail_dict: dict[str, Any] | None = None
    if windows is not None:
        ct = estimate_local_cold_tail(windows, belief, config=config)
        cold_tail_dict = asdict(ct)

    return {
        "target_sd_mw": float(1000.0 * config.target_sd_w),
        "bands": bands_out,
        "cold_tail": cold_tail_dict,
    }


def _frozen_descent_supports_temp(
    belief: BeliefSnapshot,
    temp_k: float,
) -> bool:
    """Return True iff `temp_k` lies inside `belief.t_grid_k` and its bracketing knots were visited."""
    if not math.isfinite(float(temp_k)):
        return False
    grid = np.asarray(belief.t_grid_k, dtype=np.float64)
    if grid.size < 2 or len(belief.visited_mask) != grid.size:
        return False
    t = float(temp_k)
    if t < float(grid[0]) - 1e-9 or t > float(grid[-1]) + 1e-9:
        return False
    if abs(t - float(grid[0])) <= 1e-9:
        return bool(belief.visited_mask[0])
    if abs(t - float(grid[-1])) <= 1e-9:
        return bool(belief.visited_mask[-1])
    hi = int(np.searchsorted(grid, t, side="right"))
    lo = max(0, hi - 1)
    hi = min(int(grid.size) - 1, hi)
    if abs(t - float(grid[lo])) <= 1e-9:
        return bool(belief.visited_mask[lo])
    return bool(belief.visited_mask[lo]) and bool(belief.visited_mask[hi])


_UNSET_FROZEN_COV: Any = object()


def _signed_three_zone_rad_drive(
    t_screen_k: float,
    t2_k: float,
    *,
    tf_top_k: float | None = None,
    tf_mid_k: float | None = None,
    tf_bot_k: float | None = None,
) -> float:
    """Signed 3-zone radiative drive matching `inference.py:2798` (NO positive clamp!)."""
    ts4 = max(float(t_screen_k), 2.0) ** 4
    if (
        tf_top_k is not None
        and tf_mid_k is not None
        and tf_bot_k is not None
        and math.isfinite(tf_top_k)
        and math.isfinite(tf_mid_k)
        and math.isfinite(tf_bot_k)
    ):
        r_top = SIGMA_SB * (ts4 - max(float(tf_top_k), 2.0) ** 4)
        r_mid = SIGMA_SB * (ts4 - max(float(tf_mid_k), 2.0) ** 4)
        r_bot = SIGMA_SB * (ts4 - max(float(tf_bot_k), 2.0) ** 4)
        return float(0.25 * r_top + 0.50 * r_mid + 0.25 * r_bot)
    return float(SIGMA_SB * (ts4 - max(float(t2_k), 2.0) ** 4))


def _resolve_frozen_param_indices(belief: BeliefSnapshot) -> tuple[int, int, int | None]:
    """Resolve `(b0_idx, rad_idx, power_gain_idx)` inside the assembly parameter block."""
    names = tuple(getattr(belief, "param_names", ()) or ())
    n_p = len(tuple(getattr(belief, "param_post_mean", ()) or ()))
    if names:
        b0_idx = names.index("background_b0_w") if "background_b0_w" in names else IDX_B0
        rad_idx = names.index("ln_rad_eps_a") if "ln_rad_eps_a" in names else IDX_LN_RAD
        pg_idx: int | None = (
            names.index("ln_power_gain")
            if "ln_power_gain" in names
            else (IDX_LN_POWER_GAIN if n_p > IDX_LN_POWER_GAIN else None)
        )
        return b0_idx, rad_idx, pg_idx
    return (
        IDX_B0,
        IDX_LN_RAD,
        IDX_LN_POWER_GAIN if n_p > IDX_LN_POWER_GAIN else None,
    )


def _validate_frozen_joint_cov(
    belief: BeliefSnapshot,
    frozen_cov: np.ndarray | None,
    *,
    strict_snapshot_consistency: bool = True,
) -> np.ndarray | None:
    """Validate frozen joint covariance (dimensions, finiteness, symmetry, PSD, snapshot consistency)."""
    if frozen_cov is None:
        return None
    cov = np.asarray(frozen_cov, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"frozen_cov_not_square:shape={cov.shape}")
    n = len(belief.t_grid_k)
    n_asm = len(belief.param_post_mean) if belief.param_post_mean else N_ASSEMBLY_PARAMS
    expected_dim = n + n_asm
    if cov.shape[0] != expected_dim:
        raise ValueError(
            f"frozen_cov_dimension_mismatch:got={cov.shape[0]},expected={expected_dim}"
        )
    if not np.all(np.isfinite(cov)):
        raise ValueError("frozen_cov_nonfinite")
    scale = max(1.0, float(np.max(np.abs(cov))))
    if float(np.max(np.abs(cov - cov.T))) > 1e-8 * scale:
        raise ValueError("frozen_cov_not_symmetric")
    cov_sym = 0.5 * (cov + cov.T)
    min_eig = float(np.min(np.linalg.eigvalsh(cov_sym)))
    diag_scale = max(1.0, float(np.max(np.diag(cov_sym))))
    if min_eig < -1e-9 * diag_scale:
        raise ValueError(f"frozen_cov_not_psd:min_eig={min_eig:.3e}")

    if strict_snapshot_consistency:
        diag_sd = np.sqrt(np.maximum(np.diag(cov_sym), 0.0))
        snap_q2_sd = np.asarray(belief.q2_sd_w, dtype=np.float64)
        vis = tuple(bool(v) for v in belief.visited_mask)
        for i in range(n):
            tol = max(1e-4, 0.02 * max(float(diag_sd[i]), float(snap_q2_sd[i])))
            if i < len(vis) and vis[i]:
                if abs(float(diag_sd[i]) - float(snap_q2_sd[i])) > tol:
                    raise ValueError(
                        f"frozen_cov_inconsistent_with_snapshot:q2_knot_{i}:"
                        f"cov_sd={diag_sd[i]:.6f},snap_sd={snap_q2_sd[i]:.6f}"
                    )
            elif float(diag_sd[i]) > float(snap_q2_sd[i]) + tol:
                raise ValueError(
                    f"frozen_cov_inconsistent_with_snapshot:unvisited_q2_knot_{i}:"
                    f"cov_sd={diag_sd[i]:.6f},snap_sd={snap_q2_sd[i]:.6f}"
                )
        b0_idx, _, _ = _resolve_frozen_param_indices(belief)
        if n + b0_idx < expected_dim:
            b0_sd_cov = float(diag_sd[n + b0_idx])
            b0_sd_snap = float(belief.background_sd_w)
            tol_b0 = max(1e-4, 0.02 * max(b0_sd_cov, b0_sd_snap))
            if abs(b0_sd_cov - b0_sd_snap) > tol_b0:
                raise ValueError(
                    f"frozen_cov_inconsistent_with_snapshot:background_b0_w:"
                    f"cov_sd={b0_sd_cov:.6f},snap_sd={b0_sd_snap:.6f}"
                )
        if belief.param_post_sd and len(belief.param_post_sd) == n_asm:
            for j in range(n_asm):
                pj_cov = float(diag_sd[n + j])
                pj_snap = float(belief.param_post_sd[j])
                tol_p = max(1e-4, 0.02 * max(pj_cov, pj_snap))
                if abs(pj_cov - pj_snap) > tol_p:
                    raise ValueError(
                        f"frozen_cov_inconsistent_with_snapshot:param_{j}:"
                        f"cov_sd={pj_cov:.6f},snap_sd={pj_snap:.6f}"
                    )
    return cov_sym


def _interp_frozen_q2_and_sd(
    belief: BeliefSnapshot,
    temp_k: float,
    *,
    frozen_cov: np.ndarray | None = None,
) -> tuple[float, float]:
    """Evaluate natural log-T cubic spline `Q2(T)` and exact spline SD (full cov or diagonal)."""
    t = float(temp_k)
    phi = np.asarray(q2_basis_weights(t, belief.t_grid_k), dtype=np.float64)
    q2_mean = np.asarray(belief.q2_mean_w, dtype=np.float64)
    q2_sd = np.asarray(belief.q2_sd_w, dtype=np.float64)
    n = int(q2_mean.size)
    q2_m = float(phi @ q2_mean)
    if (
        frozen_cov is not None
        and frozen_cov.ndim == 2
        and frozen_cov.shape[0] >= n
        and frozen_cov.shape[1] >= n
    ):
        cov_q2 = np.asarray(frozen_cov[:n, :n], dtype=np.float64)
        var_q2 = float(phi @ cov_q2 @ phi)
    else:
        var_q2 = float(np.sum((phi * q2_sd) ** 2))
    q2_s = float(math.sqrt(max(var_q2, 0.0)))
    return q2_m, q2_s


def _frozen_rad_eps_a_and_log_sd(
    belief: BeliefSnapshot,
    config: PlantConfig,
) -> tuple[float, float, int]:
    """Extract frozen `(eps_a_m2, ln_rad_sd, assembly_idx)` from `BeliefSnapshot` or prior."""
    _, rad_idx, _ = _resolve_frozen_param_indices(belief)
    p_mean = tuple(getattr(belief, "param_post_mean", ()) or ())
    p_sd = tuple(getattr(belief, "param_post_sd", ()) or ())
    if len(p_mean) > rad_idx and len(p_sd) > rad_idx:
        ln_rad = float(np.clip(float(p_mean[rad_idx]), -14.0, 0.0))
        return float(math.exp(ln_rad)), max(float(p_sd[rad_idx]), 0.0), rad_idx
    return (
        max(float(config.assembly_prior.rad_eps_a_m2_mean), 0.0),
        max(float(config.assembly_prior.rad_eps_a_log_sd), 0.0),
        IDX_LN_RAD,
    )


def _frozen_power_gain_and_log_sd(
    belief: BeliefSnapshot,
    config: PlantConfig,
) -> tuple[float, float, int | None]:
    """Extract frozen `(g_p, ln_pg_sd, assembly_idx)` from `BeliefSnapshot` or prior."""
    _, _, pg_idx = _resolve_frozen_param_indices(belief)
    p_mean = tuple(getattr(belief, "param_post_mean", ()) or ())
    p_sd = tuple(getattr(belief, "param_post_sd", ()) or ())
    if pg_idx is not None and len(p_mean) > pg_idx and len(p_sd) > pg_idx:
        ln_pg = float(np.clip(float(p_mean[pg_idx]), -0.10, 0.10))
        return float(math.exp(ln_pg)), max(float(p_sd[pg_idx]), 0.0), pg_idx
    return (
        max(float(config.assembly_prior.power_gain_mean), 0.5),
        max(float(config.assembly_prior.power_gain_sd), 0.0),
        None,
    )


def _predict_frozen_net_cooling_and_sd(
    belief: BeliefSnapshot,
    temp_k: float,
    t_screen_k: float | None,
    config: PlantConfig,
    *,
    frozen_cov: np.ndarray | None = None,
    tf_top_k: float | None = None,
    tf_mid_k: float | None = None,
    tf_bot_k: float | None = None,
) -> tuple[float, float, float]:
    """Predict frozen descent net cooling `N = Q2(T) - B0 - Q_rad(T_scr, T)` and propagated SD.

    Uses signed 3-zone radiative drive matching `inference.py:2798` (NO positive clamp) and
    exact first-order linearized Gaussian propagation through `frozen_cov` (`g^T Sigma g`),
    preserving exact rank-one `(Q2 + c, B0 + c)` gauge invariance everywhere including between
    knots. Note: first-order log-radiation linearization `d(-Q_rad)/d(ln_rad) = -Q_rad`.
    """
    t = float(temp_k)
    phi = np.asarray(q2_basis_weights(t, belief.t_grid_k), dtype=np.float64)
    q2_mean = np.asarray(belief.q2_mean_w, dtype=np.float64)
    q2_sd = np.asarray(belief.q2_sd_w, dtype=np.float64)
    n = int(q2_mean.size)
    q2_pred = float(phi @ q2_mean)

    eps_a, ln_rad_sd, rad_idx = _frozen_rad_eps_a_and_log_sd(belief, config)
    if t_screen_k is not None and math.isfinite(float(t_screen_k)):
        rad_drive = _signed_three_zone_rad_drive(
            float(t_screen_k),
            t,
            tf_top_k=tf_top_k,
            tf_mid_k=tf_mid_k,
            tf_bot_k=tf_bot_k,
        )
        q_rad_w = float(eps_a * rad_drive)
    else:
        q_rad_w = 0.0

    b0_mean = float(belief.background_mean_w)
    b0_sd = max(float(belief.background_sd_w), 0.0)
    n_pred_w = float(q2_pred - b0_mean - q_rad_w)

    b0_idx, _, _ = _resolve_frozen_param_indices(belief)
    min_full_dim = n + max(b0_idx, rad_idx) + 1

    if (
        frozen_cov is not None
        and frozen_cov.ndim == 2
        and frozen_cov.shape[0] >= min_full_dim
        and frozen_cov.shape[1] >= min_full_dim
    ):
        grad = np.zeros(min_full_dim, dtype=np.float64)
        grad[:n] = phi
        grad[n + b0_idx] = -1.0
        grad[n + rad_idx] = -q_rad_w
        var_n = float(grad @ frozen_cov[:min_full_dim, :min_full_dim] @ grad)
    elif (
        frozen_cov is not None
        and frozen_cov.ndim == 2
        and frozen_cov.shape[0] >= n
        and frozen_cov.shape[1] >= n
    ):
        var_q2 = float(phi @ frozen_cov[:n, :n] @ phi)
        var_n = var_q2 + b0_sd**2 + (q_rad_w * ln_rad_sd) ** 2
    else:
        var_q2 = float(np.sum((phi * q2_sd) ** 2))
        var_n = var_q2 + b0_sd**2 + (q_rad_w * ln_rad_sd) ** 2

    return n_pred_w, float(math.sqrt(max(var_n, 0.0))), q_rad_w


def _predict_frozen_contrast_and_sd(
    belief: BeliefSnapshot,
    temp_k: float,
    t_screen_k: float,
    p_mean_w: float,
    dh_dt_w: float,
    config: PlantConfig,
    *,
    frozen_cov: np.ndarray,
    tf_top_k: float | None = None,
    tf_mid_k: float | None = None,
    tf_bot_k: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute joint-covariance contrast `D = N_pred - g_P * P_bar + dH/dt` and its SD.

    Propagates `[Q2 (phi), B0 (-1), ln_rad_eps_a (-Q_rad), ln_power_gain (-g_P * P_bar)]`
    simultaneously through `frozen_cov` (`g_D^T Sigma g_D`) using first-order linearization
    for `ln_rad_eps_a` and `ln_power_gain`. Preserves exact rank-one `(Q2 + c, B0 + c)`
    gauge invariance everywhere including between spline knots.
    Returns `(n_pred_w, n_pred_sd_w, q_rad_w, contrast_d_w, contrast_pred_sd_w)`.
    """
    t = float(temp_k)
    phi = np.asarray(q2_basis_weights(t, belief.t_grid_k), dtype=np.float64)
    q2_mean = np.asarray(belief.q2_mean_w, dtype=np.float64)
    n = int(q2_mean.size)
    q2_pred = float(phi @ q2_mean)

    b0_idx, rad_idx, pg_idx = _resolve_frozen_param_indices(belief)
    eps_a, _, _ = _frozen_rad_eps_a_and_log_sd(belief, config)
    g_p, _, _ = _frozen_power_gain_and_log_sd(belief, config)

    rad_drive = _signed_three_zone_rad_drive(
        float(t_screen_k),
        t,
        tf_top_k=tf_top_k,
        tf_mid_k=tf_mid_k,
        tf_bot_k=tf_bot_k,
    )
    q_rad_w = float(eps_a * rad_drive)
    n_pred_w = float(q2_pred - float(belief.background_mean_w) - q_rad_w)
    contrast_d_w = float(n_pred_w - g_p * float(p_mean_w) + float(dh_dt_w))

    dim = int(frozen_cov.shape[0])
    g_n = np.zeros(dim, dtype=np.float64)
    g_n[:n] = phi
    g_n[n + b0_idx] = -1.0
    g_n[n + rad_idx] = -q_rad_w
    var_n = float(g_n @ frozen_cov @ g_n)

    g_d = g_n.copy()
    if pg_idx is not None and (n + pg_idx) < dim:
        g_d[n + pg_idx] = -g_p * float(p_mean_w)
    var_d = float(g_d @ frozen_cov @ g_d)

    return (
        n_pred_w,
        float(math.sqrt(max(var_n, 0.0))),
        q_rad_w,
        contrast_d_w,
        float(math.sqrt(max(var_d, 0.0))),
    )


def _check_fresh_dwell_window[Sample: tuple[float, ...]](
    samples: Sequence[Sample],
    *,
    now_s: float,
    dwell_req_s: float,
    max_gap_s: float,
    min_samples: int = 6,
) -> tuple[bool, list[Sample]]:
    """Validate full dwell window `[now_s - dwell_req_s, now_s]` for freshness & gap-freedom."""
    if not samples:
        return False, []
    win_start = float(now_s) - float(dwell_req_s)
    win = [r for r in samples if r[0] >= win_start - 1e-9]
    if len(win) < min_samples:
        return False, win
    # Trailing staleness check (rejects stale last sample even if earlier samples were flat!)
    if (float(now_s) - win[-1][0]) > max_gap_s + 1e-9:
        return False, win
    # Leading boundary coverage check (must cover the full dwell duration)
    if (win[0][0] - win_start) > max_gap_s + 1e-9:
        return False, win
    # Interior gap check (no missing telemetry gaps > max_gap_s inside settle window)
    for k in range(len(win) - 1):
        if (win[k + 1][0] - win[k][0]) > max_gap_s + 1e-9:
            return False, win
    return True, win


def _is_strict_finite_number(value: Any) -> bool:
    """Return True iff `value` is a finite non-boolean real scalar."""
    if value is None or isinstance(value, bool):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def _is_valid_numeric_seq(seq: Any, *, min_len: int = 0) -> bool:
    """Return True iff `seq` is a 1D non-string sequence of strict finite non-bool scalars."""
    if isinstance(seq, (str, bytes, bytearray)):
        return False
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1:
            return False
        items: Any = seq.tolist()
    elif isinstance(seq, Sequence):
        items = seq
    else:
        return False
    if len(items) < min_len:
        return False
    return all(_is_strict_finite_number(v) for v in items)


def _validate_settlement_belief_structure(belief: Any) -> bool:
    """Fail-closed structural & strict numeric validation of a `BeliefSnapshot`."""
    if not isinstance(belief, BeliefSnapshot):
        return False
    if not _is_strict_finite_number(belief.now_s):
        return False
    if not _is_strict_finite_number(belief.background_mean_w):
        return False
    if not (_is_strict_finite_number(belief.background_sd_w) and float(belief.background_sd_w) >= 0.0):
        return False
    if belief.stage2_mass_post_mean_kg is not None and not (
        _is_strict_finite_number(belief.stage2_mass_post_mean_kg)
        and float(belief.stage2_mass_post_mean_kg) > 0.0
    ):
        return False
    if type(belief.unique_conversions) is not int or belief.unique_conversions < 0:
        return False
    if type(belief.relin_count) is not int or belief.relin_count < 0:
        return False
    if not _is_valid_numeric_seq(belief.t_grid_k, min_len=2):
        return False
    t_grid = [float(v) for v in belief.t_grid_k]
    if any(t_grid[i] <= t_grid[i - 1] for i in range(1, len(t_grid))):
        return False
    if not _is_valid_numeric_seq(belief.q2_mean_w, min_len=2):
        return False
    if not _is_valid_numeric_seq(belief.q2_sd_w, min_len=2):
        return False
    if len(belief.q2_mean_w) != len(t_grid) or len(belief.q2_sd_w) != len(t_grid):
        return False
    if any(float(v) < 0.0 for v in belief.q2_sd_w):
        return False
    if not _is_valid_numeric_seq(belief.param_post_mean, min_len=0):
        return False
    if len(belief.param_post_mean) not in (0, N_ASSEMBLY_PARAMS):
        return False
    if not _is_valid_numeric_seq(belief.param_post_sd, min_len=0):
        return False
    if len(belief.param_post_sd) not in (0, len(belief.param_post_mean)) or any(
        float(v) < 0.0 for v in belief.param_post_sd
    ):
        return False
    if belief.stage2_mass_post_sd_kg is not None and not (
        _is_strict_finite_number(belief.stage2_mass_post_sd_kg)
        and float(belief.stage2_mass_post_sd_kg) >= 0.0
    ):
        return False
    for diag_map in (belief.q2_sensitivity_by_param, belief.q2_conditional_sd_gain_by_group_mw):
        if not isinstance(diag_map, dict) or not all(
            isinstance(k, str) and _is_strict_finite_number(v) for k, v in diag_map.items()
        ):
            return False
    return True


def _recompute_env_displacement_upper_k(
    belief: BeliefSnapshot,
    config: PlantConfig,
    *,
    scr_recent: Sequence[tuple[float, float]],
    t1_recent: Sequence[tuple[float, float]],
    tf_recent: Sequence[tuple[float, float]],
    recomp_t_min: float,
    noise_config: NoiseModelConfig | None = None,
) -> float:
    """Recompute environmental displacement upper bound [K] from settlement-time belief & tail."""
    eps_a = (
        math.exp(float(np.clip(belief.param_post_mean[IDX_LN_RAD], -14.0, 0.0)))
        if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS
        else float(config.assembly_prior.rad_eps_a_m2_mean)
    )
    dt_scr_s = scr_recent[-1][0] - scr_recent[0][0]
    scr_cool_rate = max(0.0, (scr_recent[0][1] - scr_recent[-1][1]) / dt_scr_s)
    t_scr_mean = float(np.mean([v for _, v in scr_recent]))
    dt_scr_rem = min(25.0, scr_cool_rate * 180.0)
    dq_rad_rem = eps_a * SIGMA_SB * 4.0 * (max(t_scr_mean, 20.0) ** 3) * dt_scr_rem

    dt_t1_s = t1_recent[-1][0] - t1_recent[0][0]
    t1_cool_rate = max(0.0, (t1_recent[0][1] - t1_recent[-1][1]) / dt_t1_s)
    dq_t1_rem = 0.002 * min(10.0, t1_cool_rate * 120.0)

    tf_head = float(np.mean([v for _, v in tf_recent[: len(tf_recent) // 2]]))
    tf_tail = float(np.mean([v for _, v in tf_recent[len(tf_recent) // 2 :]]))
    dt_tf_s = max(0.5 * (tf_recent[-1][0] - tf_recent[0][0]), 5.0)
    tf_cool_rate = max(0.0, (tf_head - tf_tail) / dt_tf_s)
    c_fix_cold = _local_updated_capacity_for_settlement(
        max(recomp_t_min, 2.5),
        belief,
        config,
        noise_config=noise_config,
    )
    dq_tail_rem = c_fix_cold * tf_cool_rate

    phi_4p5 = np.asarray(q2_basis_weights(4.5, belief.t_grid_k), dtype=np.float64)
    q2_4p5 = float(phi_4p5 @ np.asarray(belief.q2_mean_w, dtype=np.float64))
    s_cold = max(
        0.5,
        max(q2_4p5 - max(float(belief.background_mean_w), 0.0), 0.5)
        / max(4.5 - recomp_t_min, 0.5),
    )
    return float((dq_rad_rem + dq_t1_rem + dq_tail_rem) / s_cold)


def _validate_settlement_belief_params_against_frozen(
    settlement_belief: BeliefSnapshot,
    frozen_descent: BeliefSnapshot,
    *,
    max_conversion_lag: int = 32,
) -> tuple[bool, bool]:
    """Check external `settlement_belief` numeric consistency against live `frozen_descent`.

    Returns `(consistent, same_relin)`.
    """
    if len(settlement_belief.param_post_mean) != len(frozen_descent.param_post_mean):
        return False, False
    if (settlement_belief.stage2_mass_post_mean_kg is None) != (
        frozen_descent.stage2_mass_post_mean_kg is None
    ):
        return False, False

    if settlement_belief.unique_conversions == frozen_descent.unique_conversions:
        if settlement_belief.relin_count != frozen_descent.relin_count:
            return False, True
        if not (
            math.isclose(
                float(settlement_belief.background_mean_w),
                float(frozen_descent.background_mean_w),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            and math.isclose(
                float(settlement_belief.background_sd_w),
                float(frozen_descent.background_sd_w),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            return False, True
        if settlement_belief.stage2_mass_post_mean_kg is not None and not math.isclose(
            float(settlement_belief.stage2_mass_post_mean_kg),
            float(frozen_descent.stage2_mass_post_mean_kg),  # type: ignore[arg-type]
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            return False, True
        for a, b in zip(settlement_belief.q2_mean_w, frozen_descent.q2_mean_w):
            if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12):
                return False, True
        for a, b in zip(settlement_belief.q2_sd_w, frozen_descent.q2_sd_w):
            if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12):
                return False, True
        for a, b in zip(settlement_belief.param_post_mean, frozen_descent.param_post_mean):
            if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12):
                return False, True
        return True, True

    # Genuine 1-tick seam (`unique_conversions < frozen_descent.unique_conversions`)
    conv_lag = frozen_descent.unique_conversions - settlement_belief.unique_conversions
    if conv_lag <= 0 or conv_lag > max(int(max_conversion_lag), 0):
        return False, False
    sb_relin = settlement_belief.relin_count
    fd_relin = frozen_descent.relin_count
    if type(sb_relin) is not int or sb_relin < 0 or type(fd_relin) is not int:
        return False, False
    if sb_relin == fd_relin:
        same_relin = True
    elif (
        (fd_relin - sb_relin) == 1
        and _is_strict_finite_number(frozen_descent.last_map_relin_s)
        and float(frozen_descent.last_map_relin_s) > float(settlement_belief.now_s) + 1e-9
    ):
        same_relin = False
    else:
        return False, False
    sigma_mult = 0.5 if same_relin else 2.0
    abs_floor_q2 = 0.05 if same_relin else 0.25
    abs_floor_bg = 0.02 if same_relin else 0.10
    abs_floor_param = 0.05 if same_relin else 0.25

    for a, b, sd in zip(
        settlement_belief.q2_mean_w, frozen_descent.q2_mean_w, frozen_descent.q2_sd_w
    ):
        if abs(float(a) - float(b)) > max(sigma_mult * float(sd), abs_floor_q2):
            return False, same_relin
    for a, b in zip(settlement_belief.q2_sd_w, frozen_descent.q2_sd_w):
        sd_f = float(b)
        if sd_f > 0.0 and not (0.5 * sd_f - 1e-9 <= float(a) <= 2.0 * sd_f + 1e-9):
            return False, same_relin
    if abs(float(settlement_belief.background_mean_w) - float(frozen_descent.background_mean_w)) > max(
        sigma_mult * float(frozen_descent.background_sd_w), abs_floor_bg
    ):
        return False, same_relin
    fd_p_sds = (
        frozen_descent.param_post_sd
        if len(frozen_descent.param_post_sd) == len(frozen_descent.param_post_mean)
        else (0.1,) * len(frozen_descent.param_post_mean)
    )
    for a, b, psd in zip(
        settlement_belief.param_post_mean, frozen_descent.param_post_mean, fd_p_sds
    ):
        psd_f = float(psd) if _is_strict_finite_number(psd) and float(psd) >= 0.0 else 0.1
        if abs(float(a) - float(b)) > max(sigma_mult * psd_f, abs_floor_param):
            return False, same_relin
    if settlement_belief.stage2_mass_post_mean_kg is not None:
        m_sd = (
            float(frozen_descent.stage2_mass_post_sd_kg)
            if _is_strict_finite_number(frozen_descent.stage2_mass_post_sd_kg)
            and float(frozen_descent.stage2_mass_post_sd_kg) >= 0.0  # type: ignore[arg-type]
            else 0.15
        )
        if abs(
            float(settlement_belief.stage2_mass_post_mean_kg)
            - float(frozen_descent.stage2_mass_post_mean_kg)  # type: ignore[arg-type]
        ) > max(sigma_mult * m_sd, 0.05):
            return False, same_relin
    return True, same_relin


def _local_updated_capacity_for_settlement(
    temp_k: float,
    belief: BeliefSnapshot,
    config: PlantConfig,
    *,
    noise_config: NoiseModelConfig | None = None,
) -> float:
    """Match `Oed2Planner._local_updated_capacity_j_per_k` identically for settlement validation."""
    s_cp = (
        max(float(belief.param_post_mean[IDX_CP_SCALE]), 0.25)
        if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS
        else max(float(config.assembly_prior.cu_cp_scale_mean), 0.25)
    )
    m_s2 = (
        max(float(belief.stage2_mass_post_mean_kg), 0.02)
        if belief.stage2_mass_post_mean_kg is not None
        else max(float(config.assembly_prior.stage2_mass_cu_kg_mean), 0.02)
    )
    nm = noise_config if isinstance(noise_config, NoiseModelConfig) else NoiseModelConfig()
    m_cu_n0, m_cu_top, m_cu_mid, m_cu_bot = resolve_fixture_cu_masses(
        config.assembly_prior.fixture_mass_cu_kg_mean,
        nm,
    )
    m_fix = max(m_cu_n0 + m_cu_top + m_cu_mid + m_cu_bot, 0.05)
    m_ss_tot = float(nm.ss304_fixture_kg + nm.ss304_fixture_body_kg + nm.ss304_stage2_kg)
    cp_cu = copper_cp_j_per_kg_k(temp_k)
    cp_ss = ss304_cp_j_per_kg_k(temp_k)
    return max((s_cp * m_fix + m_s2) * cp_cu + s_cp * m_ss_tot * cp_ss, 0.08)


def _extract_causal_channel_samples(
    ledger: ObservationLedger,
    channel: str,
    *,
    t_end: float | None = None,
    t_start: float | None = None,
    enforce_available_cutoff: bool = False,
) -> list[tuple[float, float]]:
    """Extract unique good finite `(sample_time_s, value)` pairs sorted by sample time."""
    seen: set[tuple[str, int]] = set()
    pts: list[tuple[float, float]] = []
    channel = _observation_channel(channel)
    events = (
        (ev for _, ev in ledger._scientific_prefix_records(t_end) if _observation_channel(ev.channel) == channel)
        if enforce_available_cutoff and t_end is not None
        else ledger.channel_series(channel)
    )
    for ev in events:
        if ev.quality != "good":
            continue
        if not (_is_strict_finite_number(ev.sample_time_s) and _is_strict_finite_number(ev.value)):
            continue
        cid = (ev.source_id, int(ev.conversion_id))
        if cid in seen:
            continue
        t_samp = float(ev.sample_time_s)
        if t_end is not None and t_samp > t_end + 1e-9:
            continue
        if t_start is not None and t_samp < t_start - 1e-9:
            continue
        seen.add(cid)
        pts.append((t_samp, float(ev.value)))
    pts.sort(key=lambda p: p[0])
    return pts


def validate_settlement_witness(
    settlement_witness: SettlementWitness | None,
    *,
    config: PlantConfig,
    planner_config: Any | None = None,
    noise_config: NoiseModelConfig | None = None,
    ledger: ObservationLedger | None = None,
    applied_powers: Sequence[tuple[float, float]] | None = None,
    branch_powers: Sequence[tuple[float, float, float]] | None = None,
    lifecycle_events: dict[str, Any] | None = None,
    belief: BeliefSnapshot | None = None,
    total_time_s: float | None = None,
    require_tail_binding: bool = False,
) -> tuple[bool, str | None, SettlementWitness | None]:
    """Unified fail-closed settlement witness validator shared by certification & post-freeze shelves.

    Enforces GPT-6.3 Astra Consultation #10:
      1. Mandatory field & physical invariants (strict non-bool finite numerics, `settled is True`,
         `status == "settled"`, both A/B OFF confirmed, `T_MIN_K <= t_min_initial_k <= t_max_safe_k`,
         `0 < t_min_initial_sd_k`, consistent `t_raw_min_k`, finite positive `t1_at_settle_k` &
         `t_screen_at_settle_k`, `0 <= block_drift <= block_drift_upper_95 <= settle_drift_tol_k`,
         `0 <= env_displacement_upper <= settle_env_tol_k`, valid `zero_load_duration_s`).
      2. Zero-load tail binding whenever `applied_powers`, `branch_powers`, `lifecycle_events`,
         or `ledger` are provided (or when `require_tail_binding=True`): no `TRIP`, uninterrupted
         trailing zero-load `applied_powers` & `branch_powers` (`<= 1e-6 W`, no reheating or gaps),
         ledger `T2` consistency, and full two-block + fresh `T1`/`T_screen`/`Tf_top` numerical
         recomputation whenever the ledger spans `>= 2 * min_block_s` (or `require_tail_binding`).
    """
    if settlement_witness is None:
        return False, "missing_initial_settlement_witness", None
    if settlement_witness.settled is not True or str(settlement_witness.status) != "settled":
        return False, "witness_not_settled_or_bad_status", None
    if (
        settlement_witness.branch_a_off_confirmed is not True
        or settlement_witness.branch_b_off_confirmed is not True
    ):
        return False, "witness_branches_not_confirmed_off", None

    p_cfg = planner_config if planner_config is not None else PlannerConfig()
    min_block_s = max(float(getattr(p_cfg, "settle_block_s", 60.0)), 60.0)
    min_zero_load_dur_s = 2.0 * min_block_s
    drift_tol_k = float(getattr(p_cfg, "settle_drift_tol_k", 0.005))
    env_tol_k = float(getattr(p_cfg, "settle_env_tol_k", 0.005))
    max_settle_s = float(getattr(p_cfg, "max_settle_s", 1200.0))
    n_cfg = (
        noise_config
        if isinstance(noise_config, NoiseModelConfig)
        else NoiseModelConfig(target_window_span_k=config.target_resolution_k)
    )
    max_t2_gap_s = max(2.0, 4.0 * float(config.ls218_poll_interval_s))
    power_gap_limit_s = float(config.dt_control_s) + 1e-3
    env_stale_limit_s = 60.0
    t_max_safe = float(config.t_max_safe_k)

    # 1. Mandatory field & physical invariants
    if not _is_strict_finite_number(settlement_witness.t_min_initial_k):
        return False, "invalid_t_min_initial_k", None
    t_min = float(settlement_witness.t_min_initial_k)  # type: ignore[arg-type]
    if not (T_MIN_K <= t_min <= t_max_safe):
        return False, "invalid_t_min_initial_k", None
    cold_max_k = max(float(config.t_domain_min_k) + 15.5, DEFAULT_SETTLE_COLD_MAX_K)
    if t_min > cold_max_k + 1e-9:
        return False, "settlement_t_min_outside_cold_domain", None

    if not _is_strict_finite_number(settlement_witness.t_min_initial_sd_k):
        return False, "invalid_t_min_initial_sd_k", None
    t_sd = float(settlement_witness.t_min_initial_sd_k)  # type: ignore[arg-type]
    if not (0.0 < t_sd <= t_max_safe):
        return False, "invalid_t_min_initial_sd_k", None

    if not _is_strict_finite_number(settlement_witness.t_raw_min_k):
        return False, "invalid_t_raw_min_k", None
    t_raw_min = float(settlement_witness.t_raw_min_k)  # type: ignore[arg-type]
    if not (T_MIN_K <= t_raw_min <= t_min + 1e-9):
        return False, "invalid_t_raw_min_k", None

    if not _is_strict_finite_number(settlement_witness.t1_at_settle_k):
        return False, "invalid_t1_at_settle_k", None
    t1_val = float(settlement_witness.t1_at_settle_k)  # type: ignore[arg-type]
    if not (T_MIN_K <= t1_val <= t_max_safe + 50.0):
        return False, "invalid_t1_at_settle_k", None

    if not _is_strict_finite_number(settlement_witness.t_screen_at_settle_k):
        return False, "invalid_t_screen_at_settle_k", None
    tscr_val = float(settlement_witness.t_screen_at_settle_k)  # type: ignore[arg-type]
    if not (T_MIN_K <= tscr_val <= t_max_safe + 50.0):
        return False, "invalid_t_screen_at_settle_k", None

    if not (
        _is_strict_finite_number(settlement_witness.block_drift_k)
        and _is_strict_finite_number(settlement_witness.block_drift_upper_95_k)
    ):
        return False, "invalid_or_excessive_block_drift", None
    block_drift = float(settlement_witness.block_drift_k)  # type: ignore[arg-type]
    block_drift_u95 = float(settlement_witness.block_drift_upper_95_k)  # type: ignore[arg-type]
    if not (0.0 <= block_drift <= block_drift_u95 + 1e-12 and block_drift_u95 <= drift_tol_k + 1e-12):
        return False, "invalid_or_excessive_block_drift", None

    if not _is_strict_finite_number(settlement_witness.env_displacement_upper_k):
        return False, "invalid_or_excessive_env_displacement", None
    env_u = float(settlement_witness.env_displacement_upper_k)  # type: ignore[arg-type]
    if not (0.0 <= env_u <= env_tol_k + 1e-12):
        return False, "invalid_or_excessive_env_displacement", None

    if not _is_strict_finite_number(settlement_witness.zero_load_duration_s):
        return False, "invalid_zero_load_duration_s", None
    zl_dur = float(settlement_witness.zero_load_duration_s)  # type: ignore[arg-type]
    max_allowed_dur = max(max_settle_s + 5.0, float(config.max_horizon_s))
    if zl_dur < min_zero_load_dur_s - 1e-6 or zl_dur > max_allowed_dur + 1e-6:
        return False, "invalid_zero_load_duration_s", None
    if total_time_s is not None:
        if not _is_strict_finite_number(total_time_s):
            return False, "invalid_total_time_s", None
        if zl_dur > float(total_time_s) + 1e-6:
            return False, "invalid_zero_load_duration_s", None

    # 2. Lifecycle TRIP and anchor consistency
    lc_t0: float | None = None
    lc_tb: float | None = None
    if isinstance(lifecycle_events, dict):
        phases_seen = lifecycle_events.get("phases_seen") or ()
        trip_recorded = bool(
            int(lifecycle_events.get("trip_count", 0)) > 0
            or lifecycle_events.get("trip_time_s") is not None
            or any(str(p).upper() == "TRIP" for p in phases_seen)
        )
        if trip_recorded:
            return False, "trip_invalidates_settlement", None
        inhibit_recorded = bool(
            int(lifecycle_events.get("external_inhibit_count", 0)) > 0
            or any(str(p).upper() == "EXTERNAL_STATUS_INHIBIT" for p in phases_seen)
        )
        if inhibit_recorded:
            return False, "external_status_inhibit_invalidates_settlement", None
        if require_tail_binding and lifecycle_events.get("uses_6phase_lifecycle"):
            phases_upper = {str(p).upper() for p in phases_seen}
            if (
                "ZERO_LOAD_COOLDOWN_SETTLE" not in phases_upper
                or "BASE_SETTLED" not in phases_upper
            ):
                return False, "unqualified_lifecycle_for_settlement", None

        raw_t0 = lifecycle_events.get("zero_confirmed_s")
        raw_tb = lifecycle_events.get("base_settled_s")
        raw_stop = lifecycle_events.get("stop_time_s")
        if raw_t0 is not None:
            if not _is_strict_finite_number(raw_t0):
                return False, "invalid_lifecycle_zero_confirmed_s", None
            lc_t0 = float(raw_t0)
        if raw_tb is not None:
            if not _is_strict_finite_number(raw_tb):
                return False, "invalid_lifecycle_base_settled_s", None
            lc_tb = float(raw_tb)
        if lc_t0 is not None and lc_tb is not None:
            canonical_zl_dur = lc_tb - lc_t0
            if canonical_zl_dur < min_zero_load_dur_s - 1e-6 or abs(zl_dur - canonical_zl_dur) > 1e-6:
                return False, "settlement_duration_mismatch_with_lifecycle", None
        if raw_stop is not None:
            if not _is_strict_finite_number(raw_stop):
                return False, "settlement_clock_gap_to_completion", None
            if total_time_s is not None and abs(float(raw_stop) - float(total_time_s)) > 1e-6:
                return False, "settlement_clock_gap_to_completion", None

    # 3. Require complete tail evidence & two-sided completion clock seam
    if require_tail_binding:
        if total_time_s is None or not _is_strict_finite_number(total_time_s):
            return False, "insufficient_evidence:missing_total_time_s", None
        if applied_powers is None or len(applied_powers) == 0:
            return False, "insufficient_evidence:missing_applied_powers", None
        if branch_powers is None or len(branch_powers) == 0:
            return False, "insufficient_evidence:missing_branch_powers", None
        if ledger is None:
            return False, "insufficient_evidence:missing_ledger", None
        if lc_t0 is None or lc_tb is None:
            return False, "insufficient_evidence:missing_lifecycle_anchors", None
        if belief is None:
            return False, "insufficient_evidence:missing_settlement_belief", None

    dt_ctrl = float(config.dt_control_s)
    clock_eps = 1e-6
    t_run_end: float | None = float(total_time_s) if total_time_s is not None else None
    # Must either be frozen at BASE_SETTLED (E == t_B) or nominal +1 tick RUN_COMPLETE (E == t_B + dt)
    if (
        t_run_end is not None
        and lc_tb is not None
        and (
            t_run_end < lc_tb - clock_eps
            or not (
                abs(t_run_end - lc_tb) <= clock_eps
                or abs(t_run_end - lc_tb - dt_ctrl) <= clock_eps
            )
        )
    ):
        return False, "settlement_clock_gap_to_completion", None

    if belief is not None and not _validate_settlement_belief_structure(belief):
        return False, "invalid_settlement_belief_structure", None

    if lc_tb is not None and belief is not None:
        belief_now_s = float(belief.now_s)
        if not (
            abs(belief_now_s - lc_tb) <= clock_eps
            or abs(belief_now_s - (lc_tb + dt_ctrl)) <= clock_eps
        ):
            return False, "settlement_belief_clock_mismatch", None

    effective_zl_dur = (
        float(lc_tb - lc_t0) if (lc_t0 is not None and lc_tb is not None) else zl_dur
    )

    # Pre-extract ledger T2 clock anchor so power tails are bound to the SAME settlement clock
    # as lifecycle_events, ledger, and total_time_s (prevents forward/backward-shifted tails).
    all_t2: list[tuple[float, float]] | None = None
    if ledger is not None:
        all_t2 = _extract_causal_channel_samples(ledger, "T2")
        if not all_t2:
            return False, "missing_ledger_t2_for_settlement", None

    t_settle_end: float | None = None
    end_clock_tol = power_gap_limit_s
    in_win_end_tol = 1e-3
    if lc_tb is not None:
        t_settle_end = lc_tb
    elif all_t2 is not None:
        t_settle_end = all_t2[-1][0]
        end_clock_tol = max(power_gap_limit_s, max_t2_gap_s)
        in_win_end_tol = end_clock_tol
    elif t_run_end is not None:
        t_settle_end = t_run_end
        in_win_end_tol = end_clock_tol

    t_settle_start: float | None = None
    in_win_start_tol = 1e-3
    if lc_t0 is not None:
        t_settle_start = lc_t0
    elif t_settle_end is not None:
        t_settle_start = max(0.0, t_settle_end - effective_zl_dur)
        in_win_start_tol = end_clock_tol

    # Power traces must remain uninterrupted OFF through the full completion horizon [t_settle_start, t_power_end]
    if t_settle_end is not None and t_run_end is not None:
        t_power_end: float | None = max(t_settle_end, t_run_end)
    elif t_run_end is not None:
        t_power_end = t_run_end
    else:
        t_power_end = t_settle_end

    # 4. Applied-power trailing zero-load binding (strict monotonicity, cadence, two-sided clock seam)
    parsed_applied: list[tuple[float, float]] | None = None
    in_win_applied: list[tuple[float, float]] | None = None
    start_idx = 0
    if applied_powers is not None and len(applied_powers) > 0:
        parsed_applied = []
        prev_t = -math.inf
        for entry in applied_powers:
            if len(entry) != 2:
                return False, "nonfinite_or_nonmonotonic_applied_powers", None
            t_raw, p_raw = entry
            if not (_is_strict_finite_number(t_raw) and _is_strict_finite_number(p_raw)):
                return False, "nonfinite_or_nonmonotonic_applied_powers", None
            t_f = float(t_raw)
            p_f = float(p_raw)
            if t_f <= prev_t + 1e-12:
                return False, "nonfinite_or_nonmonotonic_applied_powers", None
            prev_t = t_f
            parsed_applied.append((t_f, p_f))

        # Two-sided endpoint equality against run completion clock E (closes forward/backward gaps!)
        if t_run_end is not None and abs(parsed_applied[-1][0] - t_run_end) > clock_eps:
            return False, "zero_load_applied_power_clock_mismatch", None
        if t_power_end is not None and parsed_applied[-1][0] > t_power_end + end_clock_tol + 1e-9:
            return False, "zero_load_applied_power_clock_mismatch", None

        # Check uninterrupted zero-load from lc_t0 onward if lc_t0 is recorded
        if lc_t0 is not None:
            after_t0 = [(t, p) for t, p in parsed_applied if t >= lc_t0 - 1e-9]
            if len(after_t0) < 2 or after_t0[0][0] > lc_t0 + 1e-3 + 1e-9:
                return False, "insufficient_zero_load_applied_power_tail", None
            for idx, (t_f, p_f) in enumerate(after_t0):
                if abs(p_f) > 1e-6:
                    return False, "reheating_or_gap_in_zero_load_applied_powers", None
                if idx > 0 and (t_f - after_t0[idx - 1][0]) > power_gap_limit_s + 1e-9:
                    return False, "reheating_or_gap_in_zero_load_applied_powers", None

        # Walk backward from end to measure contiguous trailing zero-load span
        if abs(parsed_applied[-1][1]) > 1e-6:
            return False, "insufficient_zero_load_applied_power_tail", None
        start_idx = len(parsed_applied) - 1
        while start_idx > 0:
            t_prev, p_prev = parsed_applied[start_idx - 1]
            t_cur = parsed_applied[start_idx][0]
            if abs(p_prev) <= 1e-6 and (t_cur - t_prev) <= power_gap_limit_s + 1e-9:
                start_idx -= 1
            else:
                break
        trailing_zero_dur = parsed_applied[-1][0] - parsed_applied[start_idx][0]
        if (
            trailing_zero_dur < min_zero_load_dur_s - 1e-6
            or effective_zl_dur > trailing_zero_dur + power_gap_limit_s
        ):
            return False, "insufficient_zero_load_applied_power_tail", None

        # Require uninterrupted zero-load coverage across the ENTIRE zero-load interval [t_settle_start, t_power_end]
        if t_settle_start is not None and t_power_end is not None:
            in_win_applied = [
                (t, p)
                for t, p in parsed_applied
                if (t_settle_start - 1e-9) <= t <= (t_power_end + 1e-9)
            ]
            if (
                len(in_win_applied) < 2
                or in_win_applied[0][0] > t_settle_start + in_win_start_tol + 1e-9
                or in_win_applied[-1][0] < t_power_end - in_win_end_tol - 1e-9
            ):
                return False, "zero_load_applied_power_clock_mismatch", None
            for idx, (t_f, p_f) in enumerate(in_win_applied):
                if abs(p_f) > 1e-6:
                    return False, "reheating_or_gap_in_zero_load_applied_powers", None
                if idx > 0 and (t_f - in_win_applied[idx - 1][0]) > power_gap_limit_s + 1e-9:
                    return False, "reheating_or_gap_in_zero_load_applied_powers", None

    # 5. Branch-power trailing zero-load binding (actual commanded/applied A & B, NEVER noisy ledger!)
    parsed_branch: list[tuple[float, float, float]] | None = None
    in_win_branch: list[tuple[float, float, float]] | None = None
    if branch_powers is not None and len(branch_powers) > 0:
        parsed_branch = []
        prev_t = -math.inf
        for entry in branch_powers:
            if len(entry) != 3:
                return False, "nonfinite_or_nonmonotonic_branch_powers", None
            t_raw, pa_raw, pb_raw = entry
            if not (
                _is_strict_finite_number(t_raw)
                and _is_strict_finite_number(pa_raw)
                and _is_strict_finite_number(pb_raw)
            ):
                return False, "nonfinite_or_nonmonotonic_branch_powers", None
            t_f = float(t_raw)
            pa_f = float(pa_raw)
            pb_f = float(pb_raw)
            if t_f <= prev_t + 1e-12:
                return False, "nonfinite_or_nonmonotonic_branch_powers", None
            prev_t = t_f
            parsed_branch.append((t_f, pa_f, pb_f))

        # Two-sided endpoint equality against run completion clock E
        if t_run_end is not None and abs(parsed_branch[-1][0] - t_run_end) > clock_eps:
            return False, "zero_load_branch_power_clock_mismatch", None
        if t_power_end is not None and parsed_branch[-1][0] > t_power_end + end_clock_tol + 1e-9:
            return False, "zero_load_branch_power_clock_mismatch", None

        if lc_t0 is not None:
            after_t0_b = [(t, pa, pb) for t, pa, pb in parsed_branch if t >= lc_t0 - 1e-9]
            if len(after_t0_b) < 2 or after_t0_b[0][0] > lc_t0 + 1e-3 + 1e-9:
                return False, "insufficient_zero_load_branch_power_tail", None
            for idx, (t_f, pa_f, pb_f) in enumerate(after_t0_b):
                if abs(pa_f) > 1e-6 or abs(pb_f) > 1e-6:
                    return False, "reheating_or_gap_in_zero_load_branch_powers", None
                if idx > 0 and (t_f - after_t0_b[idx - 1][0]) > power_gap_limit_s + 1e-9:
                    return False, "reheating_or_gap_in_zero_load_branch_powers", None

        if abs(parsed_branch[-1][1]) > 1e-6 or abs(parsed_branch[-1][2]) > 1e-6:
            return False, "insufficient_zero_load_branch_power_tail", None
        b_start_idx = len(parsed_branch) - 1
        while b_start_idx > 0:
            t_prev, pa_prev, pb_prev = parsed_branch[b_start_idx - 1]
            t_cur = parsed_branch[b_start_idx][0]
            if (
                abs(pa_prev) <= 1e-6
                and abs(pb_prev) <= 1e-6
                and (t_cur - t_prev) <= power_gap_limit_s + 1e-9
            ):
                b_start_idx -= 1
            else:
                break
        trailing_b_zero_dur = parsed_branch[-1][0] - parsed_branch[b_start_idx][0]
        if (
            trailing_b_zero_dur < min_zero_load_dur_s - 1e-6
            or effective_zl_dur > trailing_b_zero_dur + power_gap_limit_s
        ):
            return False, "insufficient_zero_load_branch_power_tail", None

        # Require uninterrupted zero-load A/B coverage across [t_settle_start, t_power_end]
        if t_settle_start is not None and t_power_end is not None:
            in_win_branch = [
                (t, pa, pb)
                for t, pa, pb in parsed_branch
                if (t_settle_start - 1e-9) <= t <= (t_power_end + 1e-9)
            ]
            if (
                len(in_win_branch) < 2
                or in_win_branch[0][0] > t_settle_start + in_win_start_tol + 1e-9
                or in_win_branch[-1][0] < t_power_end - in_win_end_tol - 1e-9
            ):
                return False, "zero_load_branch_power_clock_mismatch", None
            for idx, (t_f, pa_f, pb_f) in enumerate(in_win_branch):
                if abs(pa_f) > 1e-6 or abs(pb_f) > 1e-6:
                    return False, "reheating_or_gap_in_zero_load_branch_powers", None
                if idx > 0 and (t_f - in_win_branch[idx - 1][0]) > power_gap_limit_s + 1e-9:
                    return False, "reheating_or_gap_in_zero_load_branch_powers", None

        if parsed_applied is not None:
            if abs(parsed_applied[-1][0] - parsed_branch[-1][0]) > clock_eps:
                return False, "zero_load_branch_power_clock_mismatch", None
            # Exact 1-to-1 timestamp & power sum alignment over [t_settle_start, t_power_end]
            if in_win_applied is not None and in_win_branch is not None:
                if len(in_win_applied) != len(in_win_branch):
                    return False, "branch_vs_applied_power_mismatch", None
                for (t_a, p_tot), (t_b, pa, pb) in zip(in_win_applied, in_win_branch):
                    if abs(t_a - t_b) > clock_eps or abs((pa + pb) - p_tot) > 1e-6:
                        return False, "branch_vs_applied_power_mismatch", None
            else:
                app_tail = parsed_applied[start_idx:]
                br_tail = parsed_branch[b_start_idx:]
                if len(app_tail) != len(br_tail):
                    return False, "branch_vs_applied_power_mismatch", None
                for (t_a, p_tot), (t_b, pa, pb) in zip(app_tail, br_tail):
                    if abs(t_a - t_b) > clock_eps or abs((pa + pb) - p_tot) > 1e-6:
                        return False, "branch_vs_applied_power_mismatch", None

    # 6. Ledger tail binding & pure-reducer canonical reconstruction
    canonical_witness: SettlementWitness | None = None
    if ledger is not None:
        assert all_t2 is not None

        if lc_tb is not None:
            t_end = lc_tb
            use_avail_cutoff = True
        else:
            t_end = all_t2[-1][0]
            use_avail_cutoff = False

        t2_thru_end = _extract_causal_channel_samples(
            ledger,
            "T2",
            t_end=t_end,
            enforce_available_cutoff=use_avail_cutoff,
        )
        if not t2_thru_end:
            return False, "missing_ledger_t2_for_settlement", None

        review_s = max(t_end, ledger.latest_ingest_s)
        t2_eligibility = check_claim_eligibility(
            True, {"channels": ("T2",), "intervals": ((t2_thru_end[0][0], t_end),)},
            t_end, review_s, ledger,
        )
        if t2_eligibility != "ELIGIBLE":
            return False, t2_eligibility, None
        min_ledger_t2 = min(v for _, v in t2_thru_end)
        ledger_t2_span = t2_thru_end[-1][0] - t2_thru_end[0][0]
        if t_end < effective_zl_dur - 1.0:
            return False, "invalid_zero_load_duration_s", None
        if t_min < min_ledger_t2 - 1e-9:
            return False, "witness_t_min_below_ledger_min", None
        if abs(t_raw_min - min_ledger_t2) > 1e-9:
            return False, "witness_t_raw_min_mismatch_ledger_min", None

        b_eff = min(0.5 * effective_zl_dur, 300.0)
        if require_tail_binding or ledger_t2_span >= (2.0 * min_block_s - max_t2_gap_s):
            if ledger_t2_span < (2.0 * b_eff - max_t2_gap_s):
                return False, "insufficient_ledger_span_for_settlement", None

            b1_start = t_end - 2.0 * b_eff
            b1_end = t_end - b_eff
            b2_start = b1_end
            b2_end = t_end

            b1_raw = [(ts, v) for ts, v in t2_thru_end if (b1_start - 1e-9) <= ts < (b1_end - 1e-9)]
            b2_raw = [(ts, v) for ts, v in t2_thru_end if (b2_start - 1e-9) <= ts <= (b2_end + 1e-9)]
            b1_ok, _, b1_s = _check_block_density_and_gaps(
                b1_raw,
                start_s=b1_start,
                end_s=b1_end,
                max_gap_s=max_t2_gap_s,
                min_samples=10,
            )
            b2_ok, _, b2_s = _check_block_density_and_gaps(
                b2_raw,
                start_s=b2_start,
                end_s=b2_end,
                max_gap_s=max_t2_gap_s,
                min_samples=10,
            )
            fresh_t2 = bool(b2_s) and ((t_end - b2_s[-1][0]) <= max_t2_gap_s + 1e-9)
            if not (b1_ok and b2_ok and fresh_t2):
                return False, "settlement_t2_block_gap_or_sparsity", None

            # Fresh, causal, independent dual-branch P_a & P_b OFF readbacks across
            # the entire zero-load settlement interval [t_off_check, t_end] (closes empty P_a/P_b!)
            t_off_check = (
                t_settle_start
                if t_settle_start is not None
                else max(0.0, t_end - effective_zl_dur)
            )
            max_p_gap_s = max(2.0, 4.0 * float(config.keithley_poll_interval_s))
            off_end_s = t_run_end if t_run_end is not None else t_end
            off_w = verify_dual_branch_off(
                ledger,
                t_off_s=t_off_check,
                t_end_s=off_end_s,
                max_gap_s=max_p_gap_s,
                block_s=b_eff,
                block_end_s=t_end,
            )
            if not off_w.confirmed:
                return False, f"dual_branch_off_unconfirmed:{off_w.reason}", None
            off_intervals = ((t_off_check, off_end_s),)
            off_eligibility = check_claim_eligibility(
                True, {"channels": OFF_READBACK_CHANNELS, "intervals": off_intervals},
                off_end_s, max(off_end_s, ledger.latest_ingest_s), ledger,
                off_intervals=off_intervals,
            )
            if off_eligibility != "ELIGIBLE":
                return False, off_eligibility, None

            m1 = float(np.mean([v for _, v in b1_s]))
            m2 = float(np.mean([v for _, v in b2_s]))
            recomp_drift = abs(m2 - m1)
            recomp_se_diff, recomp_se_2b = _ou_block_diff_se_k(
                block_dur_s=b_eff,
                b1_samples=b1_s,
                b2_samples=b2_s,
                ou_k=n_cfg.ou_k,
                ou_tau_s=n_cfg.ou_tau_s,
                white_k=n_cfg.white_k,
            )
            recomp_drift_u95 = recomp_drift + 1.6448536269514722 * recomp_se_diff
            recomp_t_min = 0.5 * (m1 + m2)

            if recomp_drift > drift_tol_k + 1e-12 or recomp_drift_u95 > drift_tol_k + 1e-12:
                return False, "recomputed_block_drift_exceeds_tol", None

            if (
                abs(t_min - recomp_t_min) > 1e-9
                or not math.isclose(t_sd, recomp_se_2b, rel_tol=1e-9, abs_tol=1e-12)
                or not math.isclose(block_drift, recomp_drift, rel_tol=1e-9, abs_tol=1e-12)
                or not math.isclose(block_drift_u95, recomp_drift_u95, rel_tol=1e-9, abs_tol=1e-12)
            ):
                return False, "witness_t2_stats_mismatch_ledger_recomputation", None

            # Temperature environment is rechecked at review on its own support.
            env_start = min(t_end - env_stale_limit_s, lc_t0) if lc_t0 is not None else t2_thru_end[0][0]
            env_eligibility = check_claim_eligibility(
                True,
                {"channels": ("T1", "T_screen", "Tf_top"), "intervals": ((env_start, t_end),)},
                t_end, review_s, ledger,
            )
            if env_eligibility != "ELIGIBLE":
                return False, env_eligibility, None
            # Fresh T1 & T_screen evidence in trailing 60 s window
            scr_recent = _extract_causal_channel_samples(
                ledger,
                "T_screen",
                t_start=t_end - env_stale_limit_s,
                t_end=t_end,
                enforce_available_cutoff=use_avail_cutoff,
            )
            has_valid_tscr = (
                len(scr_recent) >= 4
                and (scr_recent[-1][0] - scr_recent[0][0]) >= 5.0
                and (t_end - scr_recent[-1][0]) <= env_stale_limit_s + 1e-9
            )
            t1_recent = _extract_causal_channel_samples(
                ledger,
                "T1",
                t_start=t_end - env_stale_limit_s,
                t_end=t_end,
                enforce_available_cutoff=use_avail_cutoff,
            )
            has_valid_t1 = (
                len(t1_recent) >= 4
                and (t1_recent[-1][0] - t1_recent[0][0]) >= 5.0
                and (t_end - t1_recent[-1][0]) <= env_stale_limit_s + 1e-9
            )
            if not has_valid_tscr or not has_valid_t1:
                return False, "missing_or_stale_environmental_settlement_evidence", None

            # Verify t1_at_settle_k and t_screen_at_settle_k match last-30 causal readings to 1e-9 K
            t1_tail = _extract_causal_channel_samples(
                ledger,
                "T1",
                t_start=lc_t0,
                t_end=t_end,
                enforce_available_cutoff=use_avail_cutoff,
            )
            tscr_tail = _extract_causal_channel_samples(
                ledger,
                "T_screen",
                t_start=lc_t0,
                t_end=t_end,
                enforce_available_cutoff=use_avail_cutoff,
            )
            if len(t1_tail) < 4 or len(tscr_tail) < 4:
                return False, "missing_or_stale_environmental_settlement_evidence", None
            mean_t1_30 = float(np.mean([v for _, v in t1_tail[-30:]]))
            if abs(t1_val - mean_t1_30) > 1e-9:
                return False, "witness_t1_mismatch_ledger", None
            mean_tscr_30 = float(np.mean([v for _, v in tscr_tail[-30:]]))
            if abs(tscr_val - mean_tscr_30) > 1e-9:
                return False, "witness_t_screen_mismatch_ledger", None

            # Recompute environmental displacement bound using settlement-time belief & Tf_top
            recomp_env_u: float | None = None
            if belief is not None:
                tf_recent = _extract_causal_channel_samples(
                    ledger,
                    "Tf_top",
                    t_start=t_end - env_stale_limit_s,
                    t_end=t_end,
                    enforce_available_cutoff=use_avail_cutoff,
                )
                if len(tf_recent) < 6 or (tf_recent[-1][0] - tf_recent[0][0]) < 10.0:
                    return False, "missing_or_stale_tf_top_for_settlement", None

                recomp_env_u = _recompute_env_displacement_upper_k(
                    belief,
                    config,
                    scr_recent=scr_recent,
                    t1_recent=t1_recent,
                    tf_recent=tf_recent,
                    recomp_t_min=recomp_t_min,
                    noise_config=n_cfg,
                )
                if recomp_env_u > env_tol_k + 1e-12:
                    return False, "recomputed_env_displacement_exceeds_tol", None
                if not math.isclose(env_u, recomp_env_u, rel_tol=1e-9, abs_tol=1e-12):
                    return False, "witness_env_displacement_mismatch_recomputation", None

            # Construct NEW canonical SettlementWitness from reducer-recomputed evidence
            canonical_witness = SettlementWitness(
                settled=True,
                status="settled",
                t_min_initial_k=float(recomp_t_min),
                t_min_initial_sd_k=float(recomp_se_2b),
                t_raw_min_k=float(min_ledger_t2),
                block_drift_k=float(recomp_drift),
                block_drift_upper_95_k=float(recomp_drift_u95),
                env_displacement_upper_k=(
                    float(recomp_env_u) if recomp_env_u is not None else float(env_u)
                ),
                zero_load_duration_s=float(effective_zl_dur),
                branch_a_off_confirmed=True,
                branch_b_off_confirmed=True,
                t1_at_settle_k=float(mean_t1_30),
                t_screen_at_settle_k=float(mean_tscr_30),
                reason=str(settlement_witness.reason),
            )

    return True, None, (canonical_witness if canonical_witness is not None else settlement_witness)


def _heated_branch_power_evidence_failure(
    ledger: ObservationLedger, *, start_s: float, end_s: float, max_gap_s: float,
) -> str | None:
    """Require causal, continuous readback on both branches of a heated shelf."""
    eps = 1e-9
    branches: dict[str, list[tuple[float, float]]] = {"P_a": [], "P_b": []}
    for _, ev in ledger._scientific_prefix_records(end_s):
        ts, ta = ev.sample_time_s, ev.available_time_s
        if ts - 0.5 * ev.aperture_s < start_s - eps:
            continue
        branch = normalize_branch_power_channel(ev.channel)
        if branch is None:
            continue
        if (
            ts + 0.5 * ev.aperture_s > ta + eps
            or ev.quality != "good"
            or ev.unit != "W"
            or not ev.source_id.strip()
            or not ev.calibration_id.strip()
            or not _is_strict_finite_number(ev.value)
        ):
            return f"invalid_heated_branch_power_measurement:{branch}"
        branches[branch].append((ts, ev.value))

    for branch, samples in branches.items():
        samples.sort()
        fresh, _ = _check_fresh_dwell_window(
            samples, now_s=end_s, dwell_req_s=end_s - start_s,
            max_gap_s=max_gap_s, min_samples=1,
        )
        if not fresh:
            return f"missing_continuous_heated_branch_power_evidence:{branch}"
        if len(samples) < 2 or any(power <= DEFAULT_OFF_READBACK_TOL_W for _, power in samples):
            return f"heated_branch_power_not_sustained:{branch}"
    return None


def _blocked_aba_return_checks(
    blocked_reason: str,
    *,
    temp_equivalence_margin_k: float,
    environment_budget_k: float,
    pre_off_confirmed: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build consistent fail-closed unresolved return-check dicts when control heating is blocked."""
    power_check = {
        "pre_label": "0_pre",
        "post_label": "0_post",
        "pre_settled": False,
        "post_settled": False,
        "both_settled": False,
        "pre_off_confirmed": bool(pre_off_confirmed),
        "post_off_confirmed": False,
        "heated_power_confirmed": False,
        "intervening_heating_occurred": False,
        "delta_n_stationary_w": None,
        "power_return_ok": False,
        "status": "unresolved",
        "reason": blocked_reason,
    }
    temp_check = {
        "pre_label": "0_pre",
        "post_label": "0_post",
        "pre_settled": False,
        "post_settled": False,
        "both_settled": False,
        "delta_t2_k": None,
        "sigma_delta_t2_k": None,
        "temp_equivalence_margin_k": float(temp_equivalence_margin_k),
        "delta_t1_k": None,
        "delta_t_screen_k": None,
        "b_env_k": None,
        "environment_budget_k": float(environment_budget_k),
        "env_comparable": False,
        "u_total_k": None,
        "raw_shift_detected": False,
        "status": "unresolved",
        "reason": blocked_reason,
    }
    aba_check = {
        "pre_label": "0_pre",
        "post_label": "0_post",
        "pre_settled": False,
        "post_settled": False,
        "both_settled": False,
        "delta_t2_k": None,
        "delta_n_stationary_w": None,
        "env_comparable": False,
        "b_env_k": None,
        "temp_status": "unresolved",
        "power_status": "unresolved",
        "raw_shift_detected": False,
        "return_consistent": None,
        "status": "unresolved",
        "reason": blocked_reason,
    }
    return power_check, temp_check, aba_check


def run_terminal_stationary_shelves_post_freeze(
    plant: CoupledCryoPlant,
    ledger: ObservationLedger,
    estimator: SequentialBayesianEstimator,
    config: PlantConfig,
    *,
    shelf_powers_w: tuple[float, ...] = (1.2, 0.4, 0.0),
    aba_return_check: bool = True,
    shelf_dwell_s: float = 60.0,
    max_shelf_s: float = 180.0,
    slope_limit_k_per_min: float = 0.04,
    tol_w: float = 0.05,
    settlement_witness: SettlementWitness | None = None,
    settlement_belief: BeliefSnapshot | None = None,
    require_initial_settlement: bool = True,
    planner_config: Any | None = None,
    applied_powers: Sequence[tuple[float, float]] | None = None,
    branch_powers: Sequence[tuple[float, float, float]] | None = None,
    lifecycle_events: dict[str, Any] | None = None,
    frozen_cov: np.ndarray | None = _UNSET_FROZEN_COV,
    temp_equivalence_margin_k: float = 0.020,
    environment_budget_k: float = 0.005,
    env_k1_max_w_per_k: float = 0.020,
    env_s_cold_min_w_per_k: float = 1.0,
    env_eps_a_max_m2: float | None = None,
    temp_drift_budget_k: float = 0.0,
) -> dict[str, Any]:
    """Execute post-freeze terminal stationary control shelves WITHOUT contaminating the descent estimate.

    Strictly separates products (Astra Consultation #3 & #9):
      1. `frozen_descent`: pre-shelf `BeliefSnapshot` + frozen posterior mean & covariance captured
         strictly BEFORE any shelf motion executes (zero contamination).
      2. Strictly separated minima:
         - `t_min_initial_k`: ONLY from a valid settled `settlement_witness` (else `None`).
         - `t_min_post_heat_observed_k`: raw minimum of good `T2` strictly AFTER the last
           positive-power heating shelf ends (else `None`).
         - `t_min_post_heat_k` / `t_min_post_heat_settled_k`: settled fresh `0_post` temperature
           after intervening heating (else `None`).
         - `delta_t_min_hysteresis_k`: `t_min_post_heat_k - t_min_initial_k` ONLY when BOTH
           settled minima exist (else `None`).
      3. `terminal_stationary_controls`:
         - `shelves`: matched-temperature contrasts using full joint frozen covariance
           (`Q2` spline + `B0` + signed 3-zone `ln_rad_eps_a` + shared `ln_power_gain`).
         - `power_return_check`: confirmed A/B OFF at endpoints, continuous readbacks during heating, and power balance.
         - `temp_return_check`: correlated unique-timestamp paired `T2` difference + co-temporal
           `T1`/`T_screen` environmental comparability bound + 3-way verdict (`equivalent` |
           `shift_detected` | `unresolved`).
         - `aba_return_check`: inherits `temp_return_check` verdict ONLY when `both_settled`,
           `power_return_ok`, and `env_comparable` all hold (otherwise `unresolved`).
      4. `post_shelf_refined_posterior`: post-shelf `BeliefSnapshot` after assimilating shelf data.
    """
    budgets = {
        "shelf_dwell_s": shelf_dwell_s,
        "max_shelf_s": max_shelf_s,
        "slope_limit_k_per_min": slope_limit_k_per_min,
        "tol_w": tol_w,
        "temp_equivalence_margin_k": temp_equivalence_margin_k,
        "environment_budget_k": environment_budget_k,
        "env_k1_max_w_per_k": env_k1_max_w_per_k,
        "env_s_cold_min_w_per_k": env_s_cold_min_w_per_k,
        "temp_drift_budget_k": temp_drift_budget_k,
    }
    if env_eps_a_max_m2 is not None:
        budgets["env_eps_a_max_m2"] = env_eps_a_max_m2
    for name, value in budgets.items():
        if not _is_strict_finite_number(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if env_s_cold_min_w_per_k == 0:
        raise ValueError("env_s_cold_min_w_per_k must be positive")

    # 1. STRICT FREEZE BEFORE ANY SHELF MOTION (snapshot, posterior_mean, posterior_cov, initial witness)
    frozen_descent = estimator.snapshot()
    raw_est_mean = getattr(estimator, "posterior_mean", None)
    frozen_mean_copy = (
        np.asarray(raw_est_mean, dtype=np.float64).copy()
        if isinstance(raw_est_mean, np.ndarray)
        else None
    )
    if frozen_cov is _UNSET_FROZEN_COV:
        est_cov = getattr(estimator, "posterior_cov", None)
        raw_cov = (
            np.asarray(est_cov, dtype=np.float64).copy()
            if isinstance(est_cov, np.ndarray)
            else None
        )
    elif frozen_cov is None:
        raw_cov = None
    else:
        raw_cov = np.asarray(frozen_cov, dtype=np.float64).copy()

    cov_frozen = _validate_frozen_joint_cov(
        frozen_descent,
        raw_cov,
        strict_snapshot_consistency=True,
    )
    # Suppress unused-variable warning while retaining frozen mean snapshot for immutability check
    _ = frozen_mean_copy

    # 2. MANDATORY LIVE CONTROL-ENTRY PUBLIC ACTUATOR & OFF GATE (BEFORE any plant.advance!)
    entry_state = plant.state()
    entry_clock_ok = _is_strict_finite_number(getattr(entry_state, "now_s", None))
    entry_actuator_ok, entry_actuator_reason = _validate_live_actuator_state_for_control(
        entry_state
    )
    entry_off_ok = bool(
        entry_clock_ok
        and _is_strict_finite_number(getattr(entry_state, "last_applied_power_w", None))
        and abs(float(entry_state.last_applied_power_w)) <= 1e-6
        and _is_strict_finite_number(getattr(entry_state, "power_a_w", None))
        and abs(float(entry_state.power_a_w)) <= 1e-6
        and _is_strict_finite_number(getattr(entry_state, "power_b_w", None))
        and abs(float(entry_state.power_b_w)) <= 1e-6
    )

    # 3. UNCONDITIONAL STRICT INITIAL-WITNESS CERTIFICATION (require_tail_binding=True ALWAYS!)
    est_noise = getattr(estimator, "noise", None)
    precheck_block_reason: str | None = None
    same_relin_seam = True
    if settlement_belief is not None:
        if not _validate_settlement_belief_structure(settlement_belief):
            precheck_block_reason = "invalid_settlement_belief_structure"
        elif not (
            _is_strict_finite_number(frozen_descent.now_s)
            and float(settlement_belief.now_s) <= float(frozen_descent.now_s) + 1e-9
            and settlement_belief.unique_conversions <= frozen_descent.unique_conversions
            and tuple(float(v) for v in settlement_belief.t_grid_k)
            == tuple(float(v) for v in frozen_descent.t_grid_k)
        ):
            precheck_block_reason = "settlement_belief_clock_mismatch"
        elif isinstance(lifecycle_events, dict) and lifecycle_events.get("base_settled_s") is not None:
            raw_lc_tb = lifecycle_events.get("base_settled_s")
            if (
                _is_strict_finite_number(raw_lc_tb)
                and abs(float(settlement_belief.now_s) - float(raw_lc_tb)) > 1e-6
            ):
                precheck_block_reason = "settlement_belief_clock_mismatch"
        if precheck_block_reason is None:
            seam_new_convs = sum(
                1
                for ev in ledger.events
                if _is_strict_finite_number(ev.available_time_s)
                and float(settlement_belief.now_s) - 1e-9
                < float(ev.available_time_s)
                <= float(frozen_descent.now_s) + 1e-9
            )
            params_ok, same_relin_seam = _validate_settlement_belief_params_against_frozen(
                settlement_belief,
                frozen_descent,
                max_conversion_lag=min(32, max(seam_new_convs, 0)),
            )
            if not params_ok:
                precheck_block_reason = "settlement_belief_inconsistent_with_frozen_descent"

    witness_belief = settlement_belief if settlement_belief is not None else frozen_descent
    entry_time_s = float(entry_state.now_s) if entry_clock_ok else None

    def _review_initial_witness() -> tuple[bool, str | None, SettlementWitness | None]:
        return validate_settlement_witness(
            settlement_witness,
            config=config,
            planner_config=planner_config,
            noise_config=est_noise if isinstance(est_noise, NoiseModelConfig) else None,
            ledger=ledger,
            applied_powers=applied_powers,
            branch_powers=branch_powers,
            lifecycle_events=lifecycle_events,
            belief=witness_belief,
            total_time_s=entry_time_s,
            require_tail_binding=True,
        )

    if precheck_block_reason is not None:
        initial_witness_valid = False
        initial_witness_block_reason: str | None = precheck_block_reason
        validated_initial_witness: SettlementWitness | None = None
    else:
        initial_witness_valid, initial_witness_block_reason, validated_initial_witness = _review_initial_witness()
        # Re-bind env_u against trusted live `frozen_descent` on a 1-tick seam so external
        # `settlement_belief` can never shrink env_u past `env_tol_k` or diverge from live estimator.
        if (
            initial_witness_valid
            and settlement_belief is not None
            and validated_initial_witness is not None
            and validated_initial_witness.t_min_initial_k is not None
            and validated_initial_witness.env_displacement_upper_k is not None
            and settlement_belief.unique_conversions < frozen_descent.unique_conversions
            and isinstance(lifecycle_events, dict)
            and _is_strict_finite_number(lifecycle_events.get("base_settled_s"))
        ):
            p_cfg_seam = planner_config if planner_config is not None else PlannerConfig()
            env_tol_seam = float(getattr(p_cfg_seam, "settle_env_tol_k", 0.005))
            t_end_seam = float(lifecycle_events["base_settled_s"])
            scr_seam = _extract_causal_channel_samples(
                ledger, "T_screen", t_start=t_end_seam - 60.0, t_end=t_end_seam, enforce_available_cutoff=True
            )
            t1_seam = _extract_causal_channel_samples(
                ledger, "T1", t_start=t_end_seam - 60.0, t_end=t_end_seam, enforce_available_cutoff=True
            )
            tf_seam = _extract_causal_channel_samples(
                ledger, "Tf_top", t_start=t_end_seam - 60.0, t_end=t_end_seam, enforce_available_cutoff=True
            )
            if (
                not _validate_settlement_belief_structure(frozen_descent)
                or len(scr_seam) < 4
                or len(t1_seam) < 4
                or len(tf_seam) < 6
            ):
                initial_witness_valid = False
                initial_witness_block_reason = "settlement_belief_inconsistent_with_frozen_descent"
                validated_initial_witness = None
            else:
                env_u_frozen = _recompute_env_displacement_upper_k(
                    frozen_descent,
                    config,
                    scr_recent=scr_seam,
                    t1_recent=t1_seam,
                    tf_recent=tf_seam,
                    recomp_t_min=float(validated_initial_witness.t_min_initial_k),
                    noise_config=est_noise if isinstance(est_noise, NoiseModelConfig) else None,
                )
                env_u_sb = float(validated_initial_witness.env_displacement_upper_k)
                rel_env_tol = 0.05 if same_relin_seam else 0.20
                abs_env_tol = 1e-5 if same_relin_seam else 5e-5
                if env_u_frozen > env_tol_seam + 1e-12 or abs(env_u_sb - env_u_frozen) > max(
                    rel_env_tol * env_u_frozen, abs_env_tol
                ):
                    initial_witness_valid = False
                    initial_witness_block_reason = "settlement_belief_inconsistent_with_frozen_descent"
                    validated_initial_witness = None

    def _fail_closed_entry(blocked_reason: str, *, witness_reason: str | None) -> dict[str, Any]:
        if aba_return_check:
            pwr_blk, tmp_blk, aba_blk = _blocked_aba_return_checks(
                blocked_reason,
                temp_equivalence_margin_k=temp_equivalence_margin_k,
                environment_budget_k=environment_budget_k,
            )
        else:
            pwr_blk, tmp_blk, aba_blk = None, None, None
        return {
            "frozen_descent": frozen_descent,
            "initial_settlement_certified": False,
            "t_min_initial_k": None,
            "t_min_initial_sd_k": None,
            "t_min_post_heat_k": None,
            "t_min_post_heat_settled_k": None,
            "t_min_post_heat_observed_k": None,
            "delta_t_min_hysteresis_k": None,
            "terminal_stationary_controls": {
                "tolerance_w": float(tol_w),
                "temp_equivalence_margin_k": float(temp_equivalence_margin_k),
                "environment_budget_k": float(environment_budget_k),
                "initial_settlement_certified": False,
                "initial_settlement_failure_reason": witness_reason,
                "control_heating_allowed": False,
                "control_heating_blocked_reason": blocked_reason,
                "t_min_initial_k": None,
                "t_min_initial_sd_k": None,
                "t_min_post_heat_k": None,
                "t_min_post_heat_settled_k": None,
                "t_min_post_heat_observed_k": None,
                "delta_t_min_hysteresis_k": None,
                "shelves": [],
                "power_return_check": pwr_blk,
                "temp_return_check": tmp_blk,
                "aba_return_check": aba_blk,
            },
            "post_shelf_refined_posterior": frozen_descent,
        }

    # Live entry public actuator/OFF failures ALWAYS fail closed regardless of flags!
    if not entry_actuator_ok:
        entry_block_reason = f"{entry_actuator_reason or 'live_plant_actuator_status_unknown'}_at_control_entry"
        return _fail_closed_entry(
            entry_block_reason,
            witness_reason=initial_witness_block_reason or entry_block_reason,
        )
    if not entry_off_ok:
        return _fail_closed_entry(
            "live_plant_not_confirmed_off_at_control_entry",
            witness_reason=initial_witness_block_reason or "live_plant_not_confirmed_off_at_control_entry",
        )
    if require_initial_settlement and not initial_witness_valid:
        blocked_reason = str(
            initial_witness_block_reason or "unsettled_or_incomplete_initial_settlement_witness"
        )
        return _fail_closed_entry(blocked_reason, witness_reason=blocked_reason)

    t_min_initial_k: float | None = (
        float(validated_initial_witness.t_min_initial_k)
        if initial_witness_valid
        and validated_initial_witness is not None
        and validated_initial_witness.t_min_initial_k is not None
        else None
    )
    t_min_initial_sd_k: float | None = (
        float(validated_initial_witness.t_min_initial_sd_k)
        if initial_witness_valid
        and validated_initial_witness is not None
        and validated_initial_witness.t_min_initial_sd_k is not None
        else None
    )

    # Build shelf schedule with optional A-B-A return check (0_pre -> ... -> 0_post)
    schedule: list[tuple[str, float]] = []
    if aba_return_check:
        schedule.append(("0_pre", 0.0))
        for p in shelf_powers_w:
            if abs(float(p)) > 1e-9:
                schedule.append((f"shelf_{float(p):g}W", float(p)))
        schedule.append(("0_post", 0.0))
    else:
        for p in shelf_powers_w:
            schedule.append((f"shelf_{float(p):g}W", float(p)))

    m_fix = float(config.nominal_fixture_mass_cu_kg)
    m_s2 = float(config.nominal_stage2_mass_cu_kg)
    dt_s = float(config.dt_control_s)
    dwell_req = max(float(shelf_dwell_s), 5.0)
    max_s = max(float(max_shelf_s), dwell_req)
    max_t2_gap_s = max(2.0, 4.0 * float(config.ls218_poll_interval_s))
    max_power_gap_s = max(2.0, 4.0 * float(config.keithley_poll_interval_s))
    env_fresh_limit_s = max(10.0, 4.0 * float(config.ls218_poll_interval_s))
    min_dwell_samples = max(4, min(6, int(dwell_req / max(float(config.ls218_poll_interval_s), 0.2) * 0.5)))

    shelf_records: list[dict[str, Any]] = []
    shelf_meta: list[dict[str, Any]] = []
    intervening_heating_occurred = False
    heated_power_reason: str | None = None
    last_heat_end_s: float | None = None
    control_heating_allowed = True
    control_heating_blocked_reason: str | None = None

    for label, p_cmd in schedule:
        st = plant.state()
        shelf_entry_ok, shelf_entry_reason = _validate_live_actuator_state_for_control(st)
        if shelf_entry_ok and not _is_strict_finite_number(getattr(st, "now_s", None)):
            shelf_entry_ok = False
            shelf_entry_reason = "live_plant_actuator_status_unknown"
        if not shelf_entry_ok:
            control_heating_allowed = False
            control_heating_blocked_reason = (
                f"{shelf_entry_reason or 'live_plant_actuator_status_unknown'}_during_shelves"
            )
            break

        t_enter = float(st.now_s)
        t2_ring: list[tuple[float, float, float, float]] = []  # (sample_t, t2, h_tot_j, p_app)
        t1_ring: list[tuple[float, float]] = []
        tscr_ring: list[tuple[float, float]] = []
        tf_top_ring: list[tuple[float, float]] = []
        tf_mid_ring: list[tuple[float, float]] = []
        tf_bot_ring: list[tuple[float, float]] = []
        seen_conv_ids: set[tuple[str, str, int]] = set()

        power_arrived = False
        stable_accum = 0.0
        settled = False
        aborted_mid_shelf = False
        last_good_t2_s: float | None = None
        max_p_applied_on_shelf = 0.0

        while (st.now_s - t_enter) < max_s - 1e-9:
            step_pre_ok, step_pre_reason = _validate_live_actuator_state_for_control(plant.state())
            if not step_pre_ok:
                settled = False
                aborted_mid_shelf = True
                control_heating_allowed = False
                control_heating_blocked_reason = (
                    f"{step_pre_reason or 'live_plant_actuator_status_unknown'}_during_shelves"
                )
                break

            st = plant.advance(p_cmd, dt_s=dt_s, actuator_mode="TRACK")
            st_clock_ok = _is_strict_finite_number(getattr(st, "now_s", None))
            if st_clock_ok:
                raw_ev = plant.observe()
                new_ev = ledger.ingest(raw_ev, st.now_s)
                estimator.update(st, new_ev, ledger)
            else:
                new_ev = []

            step_post_ok, step_post_reason = _validate_live_actuator_state_for_control(st)
            if step_post_ok and not st_clock_ok:
                step_post_ok = False
                step_post_reason = "live_plant_actuator_status_unknown"
            if step_post_ok:
                step_post_ok, step_post_reason = _validate_live_actuator_state_for_control(
                    plant.state()
                )
            if not step_post_ok:
                settled = False
                aborted_mid_shelf = True
                control_heating_allowed = False
                control_heating_blocked_reason = (
                    f"{step_post_reason or 'live_plant_actuator_status_unknown'}_during_shelves"
                )
                break

            p_app_now = float(st.last_applied_power_w)
            if math.isfinite(p_app_now) and p_app_now > max_p_applied_on_shelf:
                max_p_applied_on_shelf = p_app_now

            # Confirm power arrival before accumulating dwell
            if not power_arrived:
                if abs(p_cmd) <= 1e-6:
                    a_off = math.isfinite(st.power_a_w) and abs(float(st.power_a_w)) <= 1e-6
                    b_off = math.isfinite(st.power_b_w) and abs(float(st.power_b_w)) <= 1e-6
                    if a_off and b_off and abs(p_app_now) <= 1e-6:
                        power_arrived = True
                elif abs(p_app_now - p_cmd) <= max(1e-3, 0.02 * abs(p_cmd)):
                    power_arrived = True

            # Record unique good auxiliary channel events after power arrival
            if power_arrived:
                for ev in new_ev:
                    if ev.quality != "good" or not math.isfinite(ev.value) or not math.isfinite(ev.sample_time_s):
                        continue
                    key = _conversion_key(ev)
                    if key in seen_conv_ids:
                        continue
                    if ev.channel == "T1":
                        seen_conv_ids.add(key)
                        t1_ring.append((float(ev.sample_time_s), float(ev.value)))
                    elif ev.channel == "T_screen":
                        seen_conv_ids.add(key)
                        tscr_ring.append((float(ev.sample_time_s), float(ev.value)))
                    elif ev.channel == "Tf_top":
                        seen_conv_ids.add(key)
                        tf_top_ring.append((float(ev.sample_time_s), float(ev.value)))
                    elif ev.channel == "Tf_mid":
                        seen_conv_ids.add(key)
                        tf_mid_ring.append((float(ev.sample_time_s), float(ev.value)))
                    elif ev.channel == "Tf_bot":
                        seen_conv_ids.add(key)
                        tf_bot_ring.append((float(ev.sample_time_s), float(ev.value)))

            # Check bad T2 events -> reset stability accumulator
            if any(ev.channel == "T2" and (ev.quality != "good" or not math.isfinite(ev.value)) for ev in new_ev):
                stable_accum = 0.0

            # Extract NEW unique good finite T2 conversions
            new_t2_evs = sorted(
                (
                    ev
                    for ev in new_ev
                    if ev.channel == "T2"
                    and ev.quality == "good"
                    and math.isfinite(ev.value)
                    and math.isfinite(ev.sample_time_s)
                    and _conversion_key(ev) not in seen_conv_ids
                ),
                key=lambda e: float(e.sample_time_s),
            )

            if new_t2_evs:
                for ev in new_t2_evs:
                    seen_conv_ids.add(_conversion_key(ev))
                    t_samp = float(ev.sample_time_s)
                    t2_val = float(ev.value)
                    if not power_arrived:
                        last_good_t2_s = t_samp
                        continue

                    tf_val = float(st.tf_mid_latest_k) if st.tf_mid_latest_k is not None else t2_val
                    h_tot = (
                        m_fix * specific_enthalpy_j_kg("copper_ofhc", tf_val)
                        + m_s2 * specific_enthalpy_j_kg("copper_ofhc", t2_val)
                        + 0.10 * specific_enthalpy_j_kg("ss304", t2_val)
                    )
                    t2_ring.append((t_samp, t2_val, h_tot, p_app_now))

                    if last_good_t2_s is None:
                        dt_samp = 0.0
                    else:
                        dt_samp = t_samp - last_good_t2_s
                    last_good_t2_s = t_samp

                    if dt_samp > max_t2_gap_s + 1e-9 or dt_samp < -1e-9:
                        stable_accum = 0.0
                        continue

                    # Advance stable_accum ONLY on fresh unique T2 conversions using elapsed sample time!
                    ols_span_req = max(25.0, min(dwell_req, 30.0))
                    if len(t2_ring) >= 8 and (t2_ring[-1][0] - t2_ring[0][0]) >= ols_span_req:
                        t_cut = t2_ring[-1][0] - max(30.0, dwell_req)
                        win = [r for r in t2_ring if r[0] >= t_cut - 1e-9]
                        if len(win) >= 6 and (win[-1][0] - win[0][0]) >= 15.0:
                            ts = np.asarray([r[0] - win[0][0] for r in win], dtype=np.float64)
                            ys = np.asarray([r[1] for r in win], dtype=np.float64)
                            t_bar = float(np.mean(ts))
                            y_bar = float(np.mean(ys))
                            denom = float(np.sum((ts - t_bar) ** 2))
                            slope_k_min = (
                                60.0 * float(np.sum((ts - t_bar) * (ys - y_bar))) / denom
                                if denom > 1e-12
                                else math.inf
                            )
                            if abs(slope_k_min) <= slope_limit_k_per_min:
                                stable_accum += dt_samp
                            else:
                                stable_accum = 0.0
            else:
                # No fresh T2 sample on this tick -> NEVER advance stable_accum; reset on staleness!
                if last_good_t2_s is not None and (float(st.now_s) - last_good_t2_s) > max_t2_gap_s + 1e-9:
                    stable_accum = 0.0

            if power_arrived and stable_accum >= dwell_req:
                fresh_ok, _ = _check_fresh_dwell_window(
                    t2_ring,
                    now_s=float(st.now_s),
                    dwell_req_s=dwell_req,
                    max_gap_s=max_t2_gap_s,
                    min_samples=min_dwell_samples,
                )
                if fresh_ok:
                    settled = True
                    break

        now_end_s = (
            float(st.now_s)
            if _is_strict_finite_number(getattr(st, "now_s", None))
            else t_enter
        )
        if p_cmd > 1e-6:
            if max_p_applied_on_shelf > 1e-6:
                intervening_heating_occurred = True
                last_heat_end_s = now_end_s
            if aba_return_check and heated_power_reason is None:
                heated_power_reason = _heated_branch_power_evidence_failure(
                    ledger, start_s=t_enter, end_s=now_end_s, max_gap_s=max_power_gap_s,
                )

        # Final freshness + gap re-verification over the FULL dwell window (NO min(dwell_req, 45.0)!)
        fresh_final, full_tail = _check_fresh_dwell_window(
            t2_ring,
            now_s=now_end_s,
            dwell_req_s=dwell_req,
            max_gap_s=max_t2_gap_s,
            min_samples=min_dwell_samples,
        )
        settled = bool(settled and fresh_final and power_arrived)
        tail_cut = now_end_s - dwell_req if settled else (
            (t2_ring[-1][0] - dwell_req) if t2_ring else t_enter
        )
        tail = full_tail if settled else [r for r in t2_ring if r[0] >= tail_cut - 1e-9]

        # Extract co-temporal auxiliary readings over the exact dwell window
        t1_win = [(ts, v) for ts, v in t1_ring if ts >= tail_cut - 1e-9]
        tscr_win = [(ts, v) for ts, v in tscr_ring if ts >= tail_cut - 1e-9]
        tf_top_win = [v for ts, v in tf_top_ring if ts >= tail_cut - 1e-9]
        tf_mid_win = [v for ts, v in tf_mid_ring if ts >= tail_cut - 1e-9]
        tf_bot_win = [v for ts, v in tf_bot_ring if ts >= tail_cut - 1e-9]

        t1_fresh = bool(t1_win) and (now_end_s - t1_win[-1][0]) <= env_fresh_limit_s + 1e-9
        tscr_fresh = bool(tscr_win) and (now_end_s - tscr_win[-1][0]) <= env_fresh_limit_s + 1e-9
        t_screen_settled: float | None = float(np.mean([v for _, v in tscr_win])) if tscr_fresh else None
        t1_settled: float | None = float(np.mean([v for _, v in t1_win])) if t1_fresh else None
        tf_top_settled: float | None = float(np.mean(tf_top_win)) if tf_top_win else None
        tf_mid_settled: float | None = float(np.mean(tf_mid_win)) if tf_mid_win else None
        tf_bot_settled: float | None = float(np.mean(tf_bot_win)) if tf_bot_win else None

        if len(tail) >= 2 and (tail[-1][0] - tail[0][0]) > 1.0:
            dur = tail[-1][0] - tail[0][0]
            dh_dt = (tail[-1][2] - tail[0][2]) / dur
            p_mean = float(np.mean([r[3] for r in tail]))
            n_stat_w = float(p_mean - dh_dt)
            t2_settled = float(np.mean([r[1] for r in tail]))
            t2_sd = float(np.std([r[1] for r in tail], ddof=1)) if len(tail) > 2 else 0.01
            # Independent shelf readout + storage-slope uncertainty (does not double-count Watt gain)
            n_stat_sd_w = float(math.hypot(0.015, abs(dh_dt) * 0.25 + 0.002 * p_mean))
        else:
            dur = 0.0
            dh_dt = 0.0
            p_mean = (
                float(st.last_applied_power_w)
                if _is_strict_finite_number(getattr(st, "last_applied_power_w", None))
                else 0.0
            )
            t2_settled = float(t2_ring[-1][1]) if t2_ring else float("nan")
            t2_sd = float("nan")
            n_stat_w = float(p_mean)
            n_stat_sd_w = 0.10

        both_branches_off = (
            _is_strict_finite_number(getattr(st, "power_a_w", None))
            and abs(float(st.power_a_w)) <= 1e-6
            and _is_strict_finite_number(getattr(st, "power_b_w", None))
            and abs(float(st.power_b_w)) <= 1e-6
            and abs(p_mean) <= 1e-4
        )
        off_evidence = None
        if aba_return_check and label in ("0_pre", "0_post"):
            off_evidence = verify_dual_branch_off(
                ledger,
                t_off_s=max(t_enter, now_end_s - dwell_req),
                t_end_s=now_end_s,
                max_gap_s=max_power_gap_s,
            )
            both_branches_off = both_branches_off and off_evidence.confirmed
        t2_sample_age_s: float | None = (
            float(now_end_s - last_good_t2_s) if last_good_t2_s is not None else None
        )

        # Matched-temperature contrast D = N_pred - g_P * P_bar + dH/dt
        # Uses signed 3-zone radiation and frozen joint covariance (NEVER clamps out-of-support T2!)
        eps_a_diag, _, _ = _frozen_rad_eps_a_and_log_sd(frozen_descent, config)
        q_rad_pred_w: float | None = (
            float(
                eps_a_diag
                * _signed_three_zone_rad_drive(
                    t_screen_settled,
                    t2_settled,
                    tf_top_k=tf_top_settled,
                    tf_mid_k=tf_mid_settled,
                    tf_bot_k=tf_bot_settled,
                )
            )
            if t_screen_settled is not None
            and math.isfinite(t_screen_settled)
            and math.isfinite(t2_settled)
            else None
        )
        in_support = _frozen_descent_supports_temp(frozen_descent, t2_settled)
        n_desc_w: float | None
        n_desc_sd_w: float | None
        contrast_d: float | None
        sigma_d: float | None
        u95_d: float | None
        contrast_z: float | None
        unresolved_reason: str | None

        if not in_support:
            n_desc_w = None
            n_desc_sd_w = None
            contrast_d = None
            sigma_d = None
            u95_d = None
            contrast_z = None
            verdict = "unresolved"
            unresolved_reason = "shelf_temp_outside_descent_support"
        elif t_screen_settled is None or not math.isfinite(t_screen_settled):
            n_desc_w = None
            n_desc_sd_w = None
            contrast_d = None
            sigma_d = None
            u95_d = None
            contrast_z = None
            verdict = "unresolved"
            unresolved_reason = "missing_screen_temperature"
        elif cov_frozen is None:
            # Diagnostic point estimate only when joint covariance is unavailable
            q2_m_diag, _ = _interp_frozen_q2_and_sd(frozen_descent, t2_settled, frozen_cov=None)
            g_p_diag, _, _ = _frozen_power_gain_and_log_sd(frozen_descent, config)
            n_desc_w = float(q2_m_diag - float(frozen_descent.background_mean_w) - float(q_rad_pred_w or 0.0))
            n_desc_sd_w = None
            contrast_d = float(n_desc_w - g_p_diag * p_mean + dh_dt)
            sigma_d = None
            u95_d = None
            contrast_z = None
            verdict = "unresolved"
            unresolved_reason = "missing_joint_covariance"
        else:
            n_desc_w, n_desc_sd_w, q_rad_used, contrast_d, contrast_pred_sd = (
                _predict_frozen_contrast_and_sd(
                    frozen_descent,
                    t2_settled,
                    t_screen_settled,
                    p_mean,
                    dh_dt,
                    config,
                    frozen_cov=cov_frozen,
                    tf_top_k=tf_top_settled,
                    tf_mid_k=tf_mid_settled,
                    tf_bot_k=tf_bot_settled,
                )
            )
            q_rad_pred_w = q_rad_used
            sigma_d = float(math.hypot(contrast_pred_sd, n_stat_sd_w))
            u95_d = 1.96 * sigma_d
            contrast_z = float(contrast_d / sigma_d) if sigma_d > 1e-12 else None

            if not settled:
                verdict = "unresolved"
                unresolved_reason = "shelf_not_settled"
            elif abs(contrast_d) + u95_d <= tol_w:
                verdict = "equivalent"
                unresolved_reason = None
            elif abs(contrast_d) - u95_d > tol_w:
                verdict = "excluded"
                unresolved_reason = None
            else:
                verdict = "unresolved"
                unresolved_reason = "contrast_ci_straddles_tolerance"

        if aborted_mid_shelf:
            settled = False
            verdict = "unresolved"
            unresolved_reason = control_heating_blocked_reason

        shelf_records.append(
            {
                "label": label,
                "commanded_power_w": float(p_cmd),
                "duration_s": float(now_end_s - t_enter),
                "settled": bool(settled),
                "t2_sample_age_s": _json_float(t2_sample_age_s),
                "t2_settled_k": _json_float(t2_settled),
                "t2_sd_k": _json_float(t2_sd),
                "t1_settled_k": _json_float(t1_settled),
                "t_screen_settled_k": _json_float(t_screen_settled),
                "q_rad_pred_w": _json_float(q_rad_pred_w),
                "n_stationary_w": n_stat_w,
                "n_stationary_sd_w": n_stat_sd_w,
                "n_descent_frozen_w": n_desc_w,
                "n_descent_frozen_sd_w": n_desc_sd_w,
                "descent_n_pred_w": n_desc_w,
                "descent_n_sd_w": n_desc_sd_w,
                "contrast_d_w": contrast_d,
                "contrast_sd_w": sigma_d,
                "contrast_u95_w": u95_d,
                "contrast_z": contrast_z,
                "in_descent_support": bool(in_support),
                "unresolved_reason": unresolved_reason,
                "tolerance_w": float(tol_w),
                "verdict": verdict,
            }
        )
        shelf_meta.append(
            {
                "label": label,
                "commanded_power_w": float(p_cmd),
                "start_s": t_enter,
                "end_s": now_end_s,
                "both_branches_off": bool(both_branches_off),
                "off_reason": off_evidence.reason if off_evidence is not None and not off_evidence.confirmed else None,
                "t2_window_pts": [(r[0], r[1]) for r in tail],
                "t1_window_pts": t1_win if t1_fresh else [],
                "tscr_window_pts": tscr_win if tscr_fresh else [],
            }
        )

        if aborted_mid_shelf:
            break

        # Astra #10 §3 bypass #2 closure: abort before ANY positive-power heating whenever a
        # scheduled `0_pre` shelf fails to settle OR fails to reconfirm uninterrupted A/B OFF!
        if aba_return_check and label == "0_pre":
            st_pre_end = plant.state()
            pre_off_now = (
                both_branches_off
                and _is_strict_finite_number(st_pre_end.power_a_w)
                and abs(float(st_pre_end.power_a_w)) <= 1e-6
                and _is_strict_finite_number(st_pre_end.power_b_w)
                and abs(float(st_pre_end.power_b_w)) <= 1e-6
                and _is_strict_finite_number(st_pre_end.last_applied_power_w)
                and abs(float(st_pre_end.last_applied_power_w)) <= 1e-6
            )
            if not settled or not pre_off_now:
                control_heating_allowed = False
                control_heating_blocked_reason = (
                    "pre_shelf_unsettled_blocks_control_heating"
                    if not settled
                    else "pre_shelf_branches_not_off_blocks_control_heating"
                )
                break

    initial_settlement_revoked = False
    if initial_witness_valid:
        initial_witness_valid, initial_witness_block_reason, _ = _review_initial_witness()
        if not initial_witness_valid:
            initial_settlement_revoked = True
            t_min_initial_k = t_min_initial_sd_k = None

    # 2. Separate `power_return_check`, `temp_return_check`, and `aba_return_check` (Consultation #9 §1)
    power_return_check: dict[str, Any] | None = None
    temp_return_check: dict[str, Any] | None = None
    aba_summary: dict[str, Any] | None = None

    if control_heating_blocked_reason is not None:
        if aba_return_check:
            pre_off_flag = bool(shelf_meta[0]["both_branches_off"]) if shelf_meta else False
            power_return_check, temp_return_check, aba_summary = _blocked_aba_return_checks(
                control_heating_blocked_reason,
                temp_equivalence_margin_k=temp_equivalence_margin_k,
                environment_budget_k=environment_budget_k,
                pre_off_confirmed=pre_off_flag,
            )
    elif aba_return_check and len(shelf_records) >= 2:
        pre = shelf_records[0]
        post = shelf_records[-1]
        pre_m = shelf_meta[0]
        post_m = shelf_meta[-1]

        pre_settled = bool(pre["settled"])
        post_settled = bool(post["settled"])
        both_settled = pre_settled and post_settled
        pre_off = bool(pre_m["both_branches_off"])
        post_off = bool(post_m["both_branches_off"])
        delta_n = float(post["n_stationary_w"] - pre["n_stationary_w"])
        heated_power_confirmed = intervening_heating_occurred and heated_power_reason is None
        review_s = max(post_m["end_s"], ledger.latest_ingest_s)
        intervals = tuple((shelf["start_s"], shelf["end_s"]) for shelf in shelf_meta)
        power_support = {
            "channels": OFF_READBACK_CHANNELS,
            "intervals": tuple(
                (max(start, end - dwell_req) if meta["label"] in ("0_pre", "0_post") else start, end)
                for meta, (start, end) in zip(shelf_meta, intervals)
            ),
        }
        thermal_support = {
            "channels": ("T2", "T1", "T_screen", "Tf_top", "Tf_mid", "Tf_bot"),
            "intervals": intervals,
        }
        power_eligibility = check_claim_eligibility(
            True, power_support, post_m["end_s"], review_s, ledger,
        )
        thermal_eligibility = check_claim_eligibility(
            True, thermal_support, post_m["end_s"], review_s, ledger,
        )
        # A first-seen bad readback can arrive after its shelf closed but
        # before the combined A–B–A assessment freezes.
        for meta, power_interval, thermal_interval in zip(shelf_meta, power_support["intervals"], intervals):
            end = meta["end_s"]
            if power_eligibility == "ELIGIBLE":
                power_window = (power_interval,)
                power_eligibility = check_claim_eligibility(
                    True, {"channels": OFF_READBACK_CHANNELS, "intervals": power_window},
                    end, review_s, ledger,
                    off_intervals=power_window if meta["label"] in ("0_pre", "0_post") else (),
                )
            if thermal_eligibility == "ELIGIBLE":
                thermal_eligibility = check_claim_eligibility(
                    True, {"channels": thermal_support["channels"], "intervals": (thermal_interval,)},
                    end, review_s, ledger,
                )
        power_valid = (
            both_settled and pre_off and post_off and heated_power_confirmed
            and power_eligibility == "ELIGIBLE"
            and not initial_settlement_revoked
        )
        power_ok = bool(power_valid and abs(delta_n) <= tol_w)
        power_status = (
            "unresolved"
            if not power_valid
            else ("consistent" if abs(delta_n) <= tol_w else "inconsistent")
        )
        power_return_check = {
            "pre_label": pre["label"],
            "post_label": post["label"],
            "pre_settled": pre_settled,
            "post_settled": post_settled,
            "both_settled": both_settled,
            "pre_off_confirmed": pre_off,
            "post_off_confirmed": post_off,
            "pre_off_reason": pre_m["off_reason"],
            "post_off_reason": post_m["off_reason"],
            "heated_power_confirmed": heated_power_confirmed,
            "heated_power_reason": heated_power_reason,
            "claim_eligibility": power_eligibility,
            "intervening_heating_occurred": bool(intervening_heating_occurred),
            "delta_n_stationary_w": delta_n,
            "power_return_ok": power_ok,
            "status": power_status,
        }

        noise_cfg = getattr(estimator, "noise", None)
        if not isinstance(noise_cfg, NoiseModelConfig):
            noise_cfg = NoiseModelConfig(target_window_span_k=config.target_resolution_k)

        pre_t2_pts: list[tuple[float, float]] = list(pre_m["t2_window_pts"])
        post_t2_pts: list[tuple[float, float]] = list(post_m["t2_window_pts"])
        delta_t2_k: float | None = (
            float(post["t2_settled_k"] - pre["t2_settled_k"])
            if pre["t2_settled_k"] is not None and post["t2_settled_k"] is not None
            else None
        )
        sigma_delta_t2_k: float | None
        if len(pre_t2_pts) >= 2 and len(post_t2_pts) >= 2:
            t_all = np.asarray(
                [p[0] for p in pre_t2_pts] + [p[0] for p in post_t2_pts],
                dtype=np.float64,
            )
            w_all = np.concatenate(
                [
                    np.full(len(pre_t2_pts), -1.0 / float(len(pre_t2_pts)), dtype=np.float64),
                    np.full(len(post_t2_pts), 1.0 / float(len(post_t2_pts)), dtype=np.float64),
                ]
            )
            sigma_delta_t2_k = float(
                math.sqrt(_weighted_temp_noise_var(t_all, w_all, noise_cfg, ripple_weight=1.0))
            )
        else:
            sigma_delta_t2_k = None

        # Co-temporal environmental comparability bound (T1 + T_screen)
        pre_t1_pts: list[tuple[float, float]] = list(pre_m["t1_window_pts"])
        post_t1_pts: list[tuple[float, float]] = list(post_m["t1_window_pts"])
        pre_tscr_pts: list[tuple[float, float]] = list(pre_m["tscr_window_pts"])
        post_tscr_pts: list[tuple[float, float]] = list(post_m["tscr_window_pts"])

        delta_t1_k: float | None = (
            float(np.mean([v for _, v in post_t1_pts]) - np.mean([v for _, v in pre_t1_pts]))
            if pre_t1_pts and post_t1_pts
            else None
        )
        delta_t_screen_k: float | None = (
            float(np.mean([v for _, v in post_tscr_pts]) - np.mean([v for _, v in pre_tscr_pts]))
            if pre_tscr_pts and post_tscr_pts
            else None
        )

        b_env_k: float | None
        if (
            len(pre_t1_pts) >= 2
            and len(post_t1_pts) >= 2
            and len(pre_tscr_pts) >= 2
            and len(post_tscr_pts) >= 2
        ):
            t1_pre_v = np.asarray([v for _, v in pre_t1_pts], dtype=np.float64)
            t1_post_v = np.asarray([v for _, v in post_t1_pts], dtype=np.float64)
            t1_all_t = np.asarray(
                [t for t, _ in pre_t1_pts] + [t for t, _ in post_t1_pts], dtype=np.float64
            )
            w_t1 = np.concatenate(
                [
                    np.full(t1_pre_v.size, -1.0 / float(t1_pre_v.size)),
                    np.full(t1_post_v.size, 1.0 / float(t1_post_v.size)),
                ]
            )
            se_t1_emp = float(
                math.sqrt(
                    float(np.var(t1_pre_v, ddof=1)) / float(t1_pre_v.size)
                    + float(np.var(t1_post_v, ddof=1)) / float(t1_post_v.size)
                )
            )
            se_t1_corr = float(
                math.sqrt(_weighted_temp_noise_var(t1_all_t, w_t1, noise_cfg, ripple_weight=0.0))
            )
            se_dt1 = max(se_t1_emp, se_t1_corr)
            u_dt1 = abs(float(np.mean(t1_post_v) - np.mean(t1_pre_v))) + 1.96 * se_dt1

            ts_pre_v = np.asarray([v for _, v in pre_tscr_pts], dtype=np.float64)
            ts_post_v = np.asarray([v for _, v in post_tscr_pts], dtype=np.float64)
            ts_all_t = np.asarray(
                [t for t, _ in pre_tscr_pts] + [t for t, _ in post_tscr_pts], dtype=np.float64
            )
            w_ts = np.concatenate(
                [
                    np.full(ts_pre_v.size, -1.0 / float(ts_pre_v.size)),
                    np.full(ts_post_v.size, 1.0 / float(ts_post_v.size)),
                ]
            )
            se_ts_emp = float(
                math.sqrt(
                    float(np.var(ts_pre_v, ddof=1)) / float(ts_pre_v.size)
                    + float(np.var(ts_post_v, ddof=1)) / float(ts_post_v.size)
                )
            )
            se_ts_corr = float(
                math.sqrt(_weighted_temp_noise_var(ts_all_t, w_ts, noise_cfg, ripple_weight=0.0))
            )
            se_dts = max(se_ts_emp, se_ts_corr)
            tscr_pre_m = float(np.mean(ts_pre_v))
            tscr_post_m = float(np.mean(ts_post_v))
            ts4_pre = np.maximum(ts_pre_v, 2.0) ** 4
            ts4_post = np.maximum(ts_post_v, 2.0) ** 4
            se_dtscr4_emp = float(
                math.sqrt(
                    float(np.var(ts4_pre, ddof=1)) / float(ts4_pre.size)
                    + float(np.var(ts4_post, ddof=1)) / float(ts4_post.size)
                )
            )
            se_dtscr4 = max(
                se_dtscr4_emp,
                4.0 * (max(tscr_pre_m, tscr_post_m, 2.0) ** 3) * se_dts,
            )
            u_dtscr4 = abs(tscr_post_m**4 - tscr_pre_m**4) + 1.96 * se_dtscr4

            eps_a_max = (
                float(env_eps_a_max_m2)
                if env_eps_a_max_m2 is not None
                else 2.0 * float(config.assembly_prior.rad_eps_a_m2_mean)
            )
            b_env_k = float(
                (float(env_k1_max_w_per_k) * u_dt1 + eps_a_max * SIGMA_SB * u_dtscr4)
                / max(float(env_s_cold_min_w_per_k), 1e-6)
            )
        else:
            b_env_k = None

        env_comparable = bool(
            b_env_k is not None
            and math.isfinite(b_env_k)
            and b_env_k <= float(environment_budget_k)
        )
        u_total_k: float | None = (
            float(
                1.96 * sigma_delta_t2_k
                + (b_env_k if b_env_k is not None else 0.0)
                + float(temp_drift_budget_k)
            )
            if sigma_delta_t2_k is not None
            else None
        )
        raw_shift_detected = bool(
            both_settled
            and delta_t2_k is not None
            and sigma_delta_t2_k is not None
            and (abs(delta_t2_k) - 1.96 * sigma_delta_t2_k) > float(temp_equivalence_margin_k)
        )

        if initial_settlement_revoked:
            temp_status = "unresolved"
            temp_reason = initial_witness_block_reason or "initial_settlement_revoked"
        elif power_eligibility != "ELIGIBLE" or thermal_eligibility != "ELIGIBLE":
            temp_status = "unresolved"
            temp_reason = power_eligibility if power_eligibility != "ELIGIBLE" else thermal_eligibility
        elif not both_settled or delta_t2_k is None or sigma_delta_t2_k is None:
            temp_status = "unresolved"
            temp_reason = "endpoint_not_settled_or_missing_t2"
        elif not env_comparable:
            temp_status = "unresolved"
            temp_reason = (
                "missing_environmental_evidence"
                if b_env_k is None
                else "environment_not_comparable"
            )
        elif not (pre_off and post_off):
            temp_status = "unresolved"
            temp_reason = "missing_continuous_branch_off_evidence"
        elif not heated_power_confirmed:
            temp_status = "unresolved"
            temp_reason = heated_power_reason or "no_intervening_heating"
        elif not raw_shift_detected and u_total_k is not None and (
            abs(delta_t2_k) + u_total_k <= float(temp_equivalence_margin_k)
        ):
            temp_status = "equivalent"
            temp_reason = "within_temperature_equivalence_margin"
        elif u_total_k is not None and (abs(delta_t2_k) - u_total_k) > float(
            temp_equivalence_margin_k
        ):
            temp_status = "shift_detected"
            temp_reason = "temperature_shift_exceeds_margin"
        else:
            temp_status = "unresolved"
            temp_reason = "temperature_ci_straddles_margin"

        temp_return_check = {
            "pre_label": pre["label"],
            "post_label": post["label"],
            "pre_settled": pre_settled,
            "post_settled": post_settled,
            "both_settled": both_settled,
            "delta_t2_k": _json_float(delta_t2_k),
            "sigma_delta_t2_k": _json_float(sigma_delta_t2_k),
            "temp_equivalence_margin_k": float(temp_equivalence_margin_k),
            "delta_t1_k": _json_float(delta_t1_k),
            "delta_t_screen_k": _json_float(delta_t_screen_k),
            "b_env_k": _json_float(b_env_k),
            "environment_budget_k": float(environment_budget_k),
            "env_comparable": env_comparable,
            "u_total_k": _json_float(u_total_k),
            "raw_shift_detected": raw_shift_detected,
            "claim_eligibility": thermal_eligibility,
            "status": temp_status,
            "reason": temp_reason,
        }

        if both_settled and power_ok and env_comparable:
            aba_status = temp_status
            ret_consistent: bool | None = (
                True
                if temp_status == "equivalent"
                else (False if temp_status == "shift_detected" else None)
            )
        else:
            aba_status = "unresolved"
            ret_consistent = None

        aba_summary = {
            "pre_label": pre["label"],
            "post_label": post["label"],
            "pre_settled": pre_settled,
            "post_settled": post_settled,
            "both_settled": both_settled,
            "delta_t2_k": _json_float(delta_t2_k),
            "delta_n_stationary_w": delta_n,
            "env_comparable": env_comparable,
            "b_env_k": _json_float(b_env_k),
            "temp_status": temp_status,
            "power_status": power_status,
            "raw_shift_detected": raw_shift_detected,
            "return_consistent": ret_consistent,
            "status": aba_status,
        }

    # 3. STRICTLY SEPARATED POST-HEAT MINIMA (NEVER mix 0_pre / active heat / unsettled data!)
    t_min_post_heat_observed_k: float | None = None
    if last_heat_end_s is not None:
        post_obs_t2 = [
            float(ev.value)
            for ev in ledger.channel_series("T2")
            if ev.quality == "good"
            and math.isfinite(ev.value)
            and float(ev.sample_time_s) > last_heat_end_s + 1e-9
        ]
        if post_obs_t2:
            t_min_post_heat_observed_k = float(min(post_obs_t2))

    t_min_post_heat_k: float | None = None
    if intervening_heating_occurred and last_heat_end_s is not None:
        for rec, meta in zip(reversed(shelf_records), reversed(shelf_meta)):
            if (
                meta["commanded_power_w"] <= 1e-6
                and meta["end_s"] > last_heat_end_s + 1e-9
                and bool(rec["settled"])
                and rec["t2_settled_k"] is not None
                and math.isfinite(float(rec["t2_settled_k"]))
            ):
                t_min_post_heat_k = float(rec["t2_settled_k"])
                break

    delta_t_min_hysteresis_k = (
        float(t_min_post_heat_k - t_min_initial_k)
        if t_min_post_heat_k is not None and t_min_initial_k is not None
        else None
    )

    # 4. POST-SHELF REFINED POSTERIOR (strictly separate from frozen_descent)
    post_shelf_refined = estimator.snapshot()

    return {
        "frozen_descent": frozen_descent,
        "initial_settlement_certified": bool(initial_witness_valid),
        "t_min_initial_k": t_min_initial_k,
        "t_min_initial_sd_k": t_min_initial_sd_k,
        "t_min_post_heat_k": t_min_post_heat_k,
        "t_min_post_heat_settled_k": t_min_post_heat_k,
        "t_min_post_heat_observed_k": t_min_post_heat_observed_k,
        "delta_t_min_hysteresis_k": delta_t_min_hysteresis_k,
        "terminal_stationary_controls": {
            "tolerance_w": float(tol_w),
            "temp_equivalence_margin_k": float(temp_equivalence_margin_k),
            "environment_budget_k": float(environment_budget_k),
            "initial_settlement_certified": bool(initial_witness_valid),
            "initial_settlement_failure_reason": initial_witness_block_reason,
            "control_heating_allowed": bool(control_heating_allowed),
            "control_heating_blocked_reason": control_heating_blocked_reason,
            "t_min_initial_k": t_min_initial_k,
            "t_min_initial_sd_k": t_min_initial_sd_k,
            "t_min_post_heat_k": t_min_post_heat_k,
            "t_min_post_heat_settled_k": t_min_post_heat_k,
            "t_min_post_heat_observed_k": t_min_post_heat_observed_k,
            "delta_t_min_hysteresis_k": delta_t_min_hysteresis_k,
            "shelves": shelf_records,
            "power_return_check": power_return_check,
            "temp_return_check": temp_return_check,
            "aba_return_check": aba_summary,
        },
        "post_shelf_refined_posterior": post_shelf_refined,
    }


def evaluate_belief_against_truth(
    *,
    scenario: BenchmarkScenario,
    config: PlantConfig,
    method: str,
    stopping_status: StoppingStatus,
    stopping_reason: str,
    total_time_s: float,
    belief: BeliefSnapshot,
    truth: TruthReference,
    ledger: ObservationLedger,
    latencies_ms: list[float],
    deadline_miss_count: int,
    fallback_count: int,
    wall_time_s: float,
    decision_period_s: float | None = None,
    belief_checkpoints: list[tuple[float, BeliefSnapshot]] | None = None,
    posterior_cov: np.ndarray | None = None,
    require_provenance_replay: bool = False,
    provenance_verified: bool | None = None,
    applied_powers: list[tuple[float, float]] | None = None,
    windows: Sequence[Any] | None = None,
    branch_powers: list[tuple[float, float, float]] | None = None,
    lifecycle_events: dict[str, Any] | None = None,
    settlement_witness: SettlementWitness | None = None,
    required_protocol_profile: str | None = None,
    planner_config: Any | None = None,
    noise_config: NoiseModelConfig | None = None,
    settlement_belief: BeliefSnapshot | None = None,
    target_window_schedule: Sequence[tuple[float, float | None]] | None = None,
    relin_every_windows: int | None = None,
    expected_t_grid_k: Sequence[float] | None = None,
    expected_basis_kind: str = DEFAULT_BASIS_KIND,
    claimed_basis_kind: str | None = None,
    terminal_relinearize: bool = False,
    retrospective_grid_profile: QuadratureGridProfile | None = None,
    online_grid_profile: QuadratureGridProfile | None = None,
    reorder_hold_s: float = 0.0,
    edge_period_s: float = 1.0,
    symmetric_tf_edge: bool = True,
    tol_w: float = 1e-4,
    sd_rel_tol: float = 1e-3,
    grid_tol_k: float = 1e-9,
    review_s: float | None = None,
    enforce_no_flat_plateau: bool = False,
) -> BenchmarkOutcome:
    """Compute standardized `BenchmarkOutcome` with ONE identical external certification rule.

    Every method (`B0`, `B1`, `B2`, `B2_preopt`, `B3`, ablations) is certified by the exact
    same external evaluator gates:
      1. `cold_end_covered` (simulator reached cold end `4.5 K` AND cold-end knot recovered `<= target_sd_w`),
      2. `warm_end_covered` (simulator covered warm end `280 K` AND warm-end knot recovered `<= target_sd_w`),
      3. `domain_coverage_frac >= 0.95` (continuous union-of-intervals coverage in BOTH linear-T and log-T),
      4. `max_sd_q2_w <= config.target_sd_w` across ALL grid knots (no skipping `4.5 K`!),
      5. `not belief.miscalibration_flag`,
      6. `rmse_q2_w <= 1.5 * config.target_sd_w` and `coverage_90_pointwise >= 0.70`.
    """
    t_grid = truth.t_grid_k
    q2_true = np.asarray(truth.q2_true_w, dtype=np.float64)

    # Strict raw belief grid, shape, finiteness, and positive-SD validation BEFORE any alignment!
    raw_t_grid_arr = _strict_float_array(belief.t_grid_k)
    raw_mean = _strict_float_array(belief.q2_mean_w)
    raw_sd = _strict_float_array(belief.q2_sd_w)
    raw_grid_ok = bool(
        raw_t_grid_arr is not None
        and raw_t_grid_arr.size >= 2
        and np.all(np.isfinite(raw_t_grid_arr))
        and np.all(raw_t_grid_arr > 0.0)
        and np.all(np.diff(raw_t_grid_arr) > 0.0)
    )
    raw_shape_ok = bool(
        raw_grid_ok
        and raw_t_grid_arr is not None
        and raw_mean is not None
        and raw_sd is not None
        and raw_mean.size == raw_t_grid_arr.size
        and raw_sd.size == raw_t_grid_arr.size
        and len(belief.visited_mask) == raw_t_grid_arr.size
    )
    raw_finite_and_pos_sd = bool(
        raw_shape_ok
        and raw_mean is not None
        and raw_sd is not None
        and np.all(np.isfinite(raw_mean))
        and np.all(np.isfinite(raw_sd))
        and np.all(raw_sd > 0.0)
    )

    raw_grid_matches_truth = bool(
        raw_grid_ok
        and raw_t_grid_arr is not None
        and raw_t_grid_arr.size == len(t_grid)
        and all(
            abs(float(a) - float(b)) <= float(grid_tol_k)
            for a, b in zip(raw_t_grid_arr, t_grid)
        )
    )
    if raw_shape_ok and raw_grid_matches_truth:
        q2_mean, q2_sd, belief_visited = _align_belief_to_grid(
            belief,
            t_grid,
            grid_tol_k=float(grid_tol_k),
            allow_diagnostic_interpolation=False,
        )
    else:
        n_tgt = len(t_grid)
        q2_mean = np.full(n_tgt, float("nan"), dtype=np.float64)
        q2_sd = np.full(n_tgt, float("nan"), dtype=np.float64)
        belief_visited = (False,) * n_tgt

    err = q2_mean - q2_true
    abs_err = np.abs(err)

    mae_q2_w = float(np.mean(abs_err))
    rmse_q2_w = float(np.sqrt(np.mean(err * err)))
    max_err_q2_w = float(np.max(abs_err))
    p95_abs_err_q2_w = float(np.percentile(abs_err, 95))
    mean_bias_q2_w = float(np.mean(err))
    mean_sd_q2_w = float(np.mean(q2_sd))
    max_sd_q2_w = float(np.max(q2_sd))

    cov68_mask = abs_err <= (Z_68 * q2_sd)
    cov90_mask = abs_err <= (Z_90 * q2_sd)
    coverage_68_pointwise = float(np.mean(cov68_mask))
    coverage_90_pointwise = float(np.mean(cov90_mask))

    metrics_finite = bool(
        raw_finite_and_pos_sd
        and np.all(np.isfinite(q2_mean))
        and np.all(np.isfinite(q2_sd))
        and np.all(q2_sd > 0.0)
        and all(
            math.isfinite(v)
            for v in (
                mae_q2_w,
                rmse_q2_w,
                max_err_q2_w,
                mean_bias_q2_w,
                mean_sd_q2_w,
                max_sd_q2_w,
                coverage_68_pointwise,
                coverage_90_pointwise,
            )
        )
    )

    # Bonferroni simultaneous 90% band across all M knots on DEFAULT_T_GRID_K
    n_knots = max(len(t_grid), 1)
    z_sim_90 = float(norm.ppf(1.0 - 0.10 / (2.0 * float(n_knots))))
    coverage_90_simultaneous = bool(np.all(abs_err <= (z_sim_90 * q2_sd)))
    coverage_90_simultaneous_unadjusted = bool(np.all(cov90_mask))

    # Strictly separate simulator reach (truth) vs observed ledger reach (measurements)
    truth_t2_list = [float(t) for t in truth.history_t2_k if math.isfinite(t)]
    obs_t2_list = [
        float(ev.value)
        for ev in ledger.channel_series("T2")
        if ev.quality == "good" and math.isfinite(ev.value)
    ]
    sim_cont_cov = compute_continuous_domain_coverage(truth_t2_list, config)
    obs_cont_cov = compute_continuous_domain_coverage(obs_t2_list, config)

    # 4 strictly separated domain coverage layers:
    #   (1) Simulator physical reach (`sim_cont_cov`)
    #   (2) Raw ledger observation coverage (`obs_cont_cov`)
    #   (3) Visited / window-supported belief coverage (`obs_visited & belief.visited_mask`)
    #   (4) Recovered Q2 domain coverage (`obs_visited & belief.visited_mask & (q2_sd <= target_sd)`)
    domain_coverage_frac = float(obs_cont_cov["continuous_cov_frac"])

    truth_visited = _compute_knot_visits(truth_t2_list, t_grid, config)
    obs_visited = _compute_knot_visits(obs_t2_list, t_grid, config)
    truth_knot_visited_frac = float(sum(1 for v in truth_visited if v)) / float(n_knots)
    obs_knot_visited_frac = float(sum(1 for v in obs_visited if v)) / float(n_knots)
    belief_visited_frac = (
        float(sum(1 for v in belief_visited if v)) / float(n_knots)
        if belief_visited
        else 0.0
    )

    supported_belief_mask = tuple(
        bool(obs_visited[i] and belief_visited[i]) for i in range(n_knots)
    )
    belief_visited_cov = compute_knot_mask_continuous_coverage(
        t_grid,
        supported_belief_mask,
        t_domain_min_k=config.t_domain_min_k,
        t_domain_max_k=config.t_domain_max_k,
    )

    # Separate reporting: simulator cold reach vs ledger obs reach vs where Q2 was recovered
    target_sd = float(config.target_sd_w)
    q2_recovered_mask = tuple(
        bool(
            obs_visited[i]
            and belief_visited[i]
            and q2_sd[i] <= target_sd + 1e-12
        )
        for i in range(n_knots)
    )
    q2_recovered_cov = compute_knot_mask_continuous_coverage(
        t_grid,
        q2_recovered_mask,
        t_domain_min_k=config.t_domain_min_k,
        t_domain_max_k=config.t_domain_max_k,
    )
    recovered_knots_k = [float(t_grid[i]) for i in range(n_knots) if q2_recovered_mask[i]]
    q2_recovered_range_k = (
        [min(recovered_knots_k), max(recovered_knots_k)] if recovered_knots_k else None
    )
    q2_recovered_frac = float(len(recovered_knots_k)) / float(n_knots)

    # Mandatory extreme regions (cold end 4.5 K and warm end 280 K)
    sim_cold_end_reached = bool(sim_cont_cov["cold_end_physically_reached"])
    sim_warm_end_reached = bool(sim_cont_cov["warm_end_physically_reached"])
    obs_cold_end_reached = bool(obs_cont_cov["cold_end_physically_reached"])
    obs_warm_end_reached = bool(obs_cont_cov["warm_end_physically_reached"])
    cold_end_physically_reached = bool(sim_cold_end_reached and obs_cold_end_reached)
    warm_end_physically_reached = bool(sim_warm_end_reached and obs_warm_end_reached)

    belief_cold_visited = bool(belief_visited[0]) if belief_visited else False
    belief_warm_visited = bool(belief_visited[-1]) if belief_visited else False
    belief_extremes_visited = bool(belief_cold_visited and belief_warm_visited)

    cold_end_q2_recovered = bool(q2_recovered_mask[0]) if n_knots > 0 else False
    warm_end_q2_recovered = bool(q2_recovered_mask[-1]) if n_knots > 0 else False
    cold_end_covered = bool(cold_end_physically_reached and cold_end_q2_recovered)
    warm_end_covered = bool(warm_end_physically_reached and warm_end_q2_recovered)

    temp_resolution_k = _compute_temp_resolution_k(obs_t2_list, config)
    min_dom_cov = float(getattr(config, "min_domain_coverage", EXT_CERT_MIN_CONTINUOUS_COV_FRAC))

    # Single unified external certification rule across ALL methods
    cert_failures: list[str] = []
    if raw_shape_ok and not raw_grid_matches_truth:
        cert_failures.append("t_grid_k_mismatch_vs_truth")
    if not metrics_finite:
        cert_failures.append("nonfinite_or_invalid_belief")
    if int(belief.unique_conversions) > ledger.unique_count:
        cert_failures.append("belief_conversions_exceed_ledger")
    if (
        ledger.unique_count < EXT_CERT_MIN_LEDGER_T2_SAMPLES
        or len(obs_t2_list) < EXT_CERT_MIN_LEDGER_T2_SAMPLES
        or int(belief.unique_conversions) <= 0
    ):
        cert_failures.append("empty_ledger_observations")
    if not belief_extremes_visited:
        cert_failures.append("belief_extremes_unvisited")
    if temp_resolution_k > float(config.target_resolution_k) + 1e-9:
        cert_failures.append("temp_resolution_exceeds_target")
    if not cold_end_physically_reached:
        cert_failures.append("cold_end_not_reached")
    if not cold_end_q2_recovered:
        cert_failures.append("cold_end_q2_not_recovered")
    if not warm_end_physically_reached:
        cert_failures.append("warm_end_not_reached")
    if not warm_end_q2_recovered:
        cert_failures.append("warm_end_q2_not_recovered")
    if domain_coverage_frac < min_dom_cov:
        cert_failures.append("continuous_domain_coverage_below_0.95")
    if float(belief_visited_cov["continuous_cov_frac"]) < min_dom_cov:
        cert_failures.append("belief_visited_coverage_below_threshold")
    if float(q2_recovered_cov["continuous_cov_frac"]) < min_dom_cov:
        cert_failures.append("q2_recovered_coverage_below_threshold")
    if bool(q2_recovered_cov["has_interior_gap"]):
        cert_failures.append("q2_interior_unrecovered_gap")
    if (not math.isfinite(max_sd_q2_w)) or max_sd_q2_w > target_sd + 1e-12:
        cert_failures.append("max_sd_exceeds_target")
    if belief.miscalibration_flag:
        cert_failures.append("miscalibration_flag_active")
    if (not math.isfinite(rmse_q2_w)) or rmse_q2_w > EXT_CERT_MAX_RMSE_MULT * target_sd:
        cert_failures.append("rmse_exceeds_1.5x_target")
    if (not math.isfinite(coverage_90_pointwise)) or coverage_90_pointwise < EXT_CERT_MIN_COV90_POINTWISE:
        cert_failures.append("coverage_90_below_0.70")

    # Internal consistency / non-fabrication diagnostic (rejects untouched prior snapshots OR
    # copied-M2-diagnostics snapshots whose q2_mean/q2_sd contradict the posterior/background SD)
    if method != "oracle_known_assembly" and ledger.unique_count > 0:
        prior_ref = build_default_prior(t_grid, assembly_prior=config.assembly_prior)
        prior_q2_mean = np.asarray(prior_ref.mean[: len(t_grid)], dtype=np.float64)
        sd_claimed_tight = bool(
            np.all(np.isfinite(q2_sd))
            and float(np.mean(q2_sd)) < 0.5 * float(np.mean(prior_ref.q2_prior_sd))
        )
        no_innovations = (not math.isfinite(float(belief.nis_chi2))) or float(belief.nis_chi2) <= 0.0
        has_param_vecs = (
            len(belief.param_post_sd) > 0
            and len(belief.param_post_sd) == len(belief.param_prior_sd)
        )
        params_untouched = bool(
            has_param_vecs
            and all(
                abs(float(a) - float(b)) <= 1e-9 * max(abs(float(b)), 1.0)
                for a, b in zip(belief.param_post_sd, belief.param_prior_sd)
            )
        )
        zero_balance_untouched = bool(
            belief.qc_latest_mean_w == 0.0
            and belief.net_latest_mean_w == 0.0
            and abs(float(belief.nis_chi2) - 1.0) < 1e-12
            and int(belief.relin_count) == 0
        )
        q2_mean_is_untouched_prior = bool(
            np.all(np.isfinite(q2_mean))
            and q2_mean.shape == prior_q2_mean.shape
            and float(np.max(np.abs(q2_mean - prior_q2_mean))) <= 1e-9
        )
        bg_sd_val = float(belief.background_sd_w)
        sd_below_bg_floor = bool(
            has_param_vecs
            and math.isfinite(bg_sd_val)
            and bg_sd_val > 0.0
            and np.all(np.isfinite(q2_sd))
            and float(np.max(q2_sd)) < 0.80 * bg_sd_val
        )
        if sd_claimed_tight and (
            no_innovations
            or (params_untouched and int(belief.relin_count) == 0)
            or zero_balance_untouched
            or q2_mean_is_untouched_prior
            or sd_below_bg_floor
        ):
            cert_failures.append("unbacked_fabricated_belief")

    # Optional independent provenance replay verification
    provenance_replay_res: dict[str, Any] | None = None
    if require_provenance_replay:
        provenance_replay_res = verify_release_by_replay(
            ledger=ledger,
            applied_powers=applied_powers,
            config=config,
            claimed_belief=belief,
            target_window_schedule=target_window_schedule,
            relin_every_windows=relin_every_windows,
            expected_t_grid_k=expected_t_grid_k,
            expected_basis_kind=expected_basis_kind,
            claimed_basis_kind=claimed_basis_kind,
            noise_config=noise_config,
            terminal_relinearize=terminal_relinearize,
            retrospective_grid_profile=retrospective_grid_profile,
            online_grid_profile=online_grid_profile,
            reorder_hold_s=reorder_hold_s,
            edge_period_s=edge_period_s,
            symmetric_tf_edge=symmetric_tf_edge,
            tol_w=tol_w,
            sd_rel_tol=sd_rel_tol,
            grid_tol_k=grid_tol_k,
            review_s=review_s,
        )
        provenance_eligibility = provenance_replay_res["claim_eligibility"]
        if not provenance_replay_res["passed"]:
            cert_failures.append("provenance_replay_mismatch")
    else:
        freeze_s = float(belief.now_s)
        review_time_s = max(freeze_s, ledger.latest_ingest_s) if review_s is None else review_s
        provenance_eligibility = check_claim_eligibility(
            True, {"channels": REPLAY_CONFLICT_CHANNELS, "intervals": ((0.0, freeze_s),)},
            freeze_s, review_time_s, ledger,
        )
        if provenance_eligibility == "ELIGIBLE" and provenance_verified is not True:
            provenance_eligibility = "UNVERIFIED"
        if provenance_verified is False or (provenance_verified is True and provenance_eligibility == "UNVERIFIED"):
            cert_failures.append("provenance_replay_mismatch")
    if provenance_eligibility in ("CONFLICTING_CONVERSION", "POST_FREEZE_CONFLICT"):
        cert_failures.append(provenance_eligibility)

    # Continuity audit & profile-bound protocol adherence (evaluated BEFORE external_certified!)
    resolved_profile = resolve_controller_protocol_profile(
        None,
        method,
        required_protocol_profile=required_protocol_profile,
    )
    continuous_required = resolved_profile in CONTINUOUS_PROTOCOL_PROFILES
    lc_ev = dict(lifecycle_events) if isinstance(lifecycle_events, dict) else {}
    uses_6phase = (
        resolved_profile == "continuous_six_phase"
        or bool(lc_ev.get("uses_6phase_lifecycle", False))
        or (settlement_witness is not None)
    )
    continuity_audit = (
        _invoke_audit_continuous_heating(
            applied_powers,
            branch_powers=branch_powers,
            lifecycle_events=lifecycle_events,
            require_branch_powers=continuous_required,
            enforce_no_flat_plateau=bool(enforce_no_flat_plateau and continuous_required),
        )
        if applied_powers is not None
        else None
    )
    continuity_passed: bool | None = (
        bool(continuity_audit.get("strictly_continuous_positive", False))
        if continuity_audit is not None
        else None
    )
    settle_gate_required = (
        resolved_profile == "continuous_six_phase"
        or (
            (continuous_required or resolved_profile == "comparator_with_terminal_settle")
            and uses_6phase
        )
    )
    (
        settlement_verified,
        settlement_failure_reason,
        validated_witness,
    ) = validate_settlement_witness(
        settlement_witness,
        config=config,
        planner_config=planner_config,
        noise_config=noise_config,
        ledger=ledger,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lc_ev if lc_ev else None,
        belief=settlement_belief if settlement_belief is not None else belief,
        total_time_s=total_time_s,
        require_tail_binding=bool(settle_gate_required),
    )
    protocol_violations: list[str] = []

    # Check safety TRIP independently of whether `applied_powers` was supplied!
    phases_seen_raw = lc_ev.get("phases_seen") or ()
    trip_recorded = bool(
        int(lc_ev.get("trip_count", 0)) > 0
        or lc_ev.get("trip_time_s") is not None
        or any(str(p).upper() == "TRIP" for p in phases_seen_raw)
    )
    if trip_recorded:
        protocol_violations.append("trip_occurred")
        protocol_violations.append("safety_trip_blocks_nominal_certification")

    # Continuous-protocol runs MUST supply non-empty applied_powers AND complete branch_powers!
    if continuous_required:
        if applied_powers is None or len(applied_powers) == 0:
            continuity_passed = False
            protocol_violations.append("missing_applied_powers_evidence")
        if branch_powers is None or len(branch_powers) == 0:
            continuity_passed = False
            protocol_violations.append("missing_branch_powers_evidence")
        if (
            applied_powers is not None
            and len(applied_powers) > 0
            and (
                continuity_audit is None
                or not bool(continuity_audit.get("strictly_continuous_positive", False))
            )
        ):
            continuity_passed = False
            has_branch_gap = continuity_audit is not None and not bool(
                continuity_audit.get("branch_evidence_complete", True)
            )
            has_power_violation = continuity_audit is None or (
                int(continuity_audit.get("zero_drop_count", 0)) > 0
                or int(continuity_audit.get("branch_zero_count", 0)) > 0
                or int(continuity_audit.get("abrupt_step_count", 0)) > 0
                or str(continuity_audit.get("verdict", ""))
                in ("premature_zero_violation", "abrupt_step_violation", "emergency_trip")
            )
            if has_branch_gap and "missing_branch_powers_evidence" not in protocol_violations:
                protocol_violations.append("missing_branch_powers_evidence")
            if has_power_violation or not has_branch_gap:
                protocol_violations.append("premature_zero_or_step_violation")
        if ledger.unique_count < EXT_CERT_MIN_LEDGER_T2_SAMPLES:
            protocol_violations.append("missing_ledger_evidence")
        # Track 8 F2 + Astra #23 guard: enforce strict active phase ordering, finite engage < ramp,
        # and at least one real positive A/B applied interval in `(engage, ramp]`!
        if uses_6phase:
            phases_norm = [str(p).strip().upper() for p in phases_seen_raw if str(p).strip()]
            post_active_indices = [
                i
                for i, p in enumerate(phases_norm)
                if p in ("TERMINAL_RAMP_DOWN", "ZERO_LOAD_COOLDOWN_SETTLE")
            ]
            phase_skip_violation = False
            if post_active_indices:
                if "ACTIVE_CONTINUOUS_HEATING" not in phases_norm:
                    phase_skip_violation = True
                else:
                    idx_active = phases_norm.index("ACTIVE_CONTINUOUS_HEATING")
                    if idx_active >= min(post_active_indices):
                        phase_skip_violation = True
                    if not trip_recorded and "ZERO_LOAD_COOLDOWN_SETTLE" in phases_norm:
                        idx_zero = phases_norm.index("ZERO_LOAD_COOLDOWN_SETTLE")
                        if (
                            "TERMINAL_RAMP_DOWN" not in phases_norm
                            or not (idx_active < phases_norm.index("TERMINAL_RAMP_DOWN") < idx_zero)
                        ):
                            phase_skip_violation = True

            t_eng_raw = (
                lc_ev.get("engage_time_s")
                if lc_ev.get("engage_time_s") is not None
                else lc_ev.get("engage_s")
            )
            t_ramp_raw = lc_ev.get("ramp_begin_s")
            t_zero_raw = lc_ev.get("zero_confirmed_s")
            has_terminal_anchor = bool(
                post_active_indices
                or t_ramp_raw is not None
                or t_zero_raw is not None
            )
            if has_terminal_anchor and not trip_recorded:
                if not _is_strict_finite_number(t_eng_raw):
                    phase_skip_violation = True
                else:
                    t_eng_f = float(t_eng_raw)
                    t_end_active: float | None = None
                    if t_ramp_raw is not None:
                        if not _is_strict_finite_number(t_ramp_raw) or not (
                            t_eng_f < float(t_ramp_raw) - 1e-12
                        ):
                            phase_skip_violation = True
                        else:
                            t_end_active = float(t_ramp_raw)
                    if t_zero_raw is not None:
                        if (
                            not _is_strict_finite_number(t_zero_raw)
                            or not (t_eng_f < float(t_zero_raw) - 1e-12)
                            or (
                                t_end_active is not None
                                and float(t_zero_raw) < t_end_active - 1e-12
                            )
                        ):
                            phase_skip_violation = True
                        elif t_end_active is None:
                            t_end_active = float(t_zero_raw)
                    if not phase_skip_violation and t_end_active is not None:
                        has_pos_applied = bool(
                            applied_powers
                            and any(
                                _is_strict_finite_number(t_s)
                                and _is_strict_finite_number(p_w)
                                and (t_eng_f + 1e-12 < float(t_s) <= t_end_active + 1e-12)
                                and float(p_w) >= 1e-3
                                for t_s, p_w in applied_powers
                            )
                        )
                        has_pos_branches = bool(
                            branch_powers
                            and any(
                                _is_strict_finite_number(t_s)
                                and _is_strict_finite_number(pa_w)
                                and _is_strict_finite_number(pb_w)
                                and (t_eng_f + 1e-12 < float(t_s) <= t_end_active + 1e-12)
                                and float(pa_w) > 1e-9
                                and float(pb_w) > 1e-9
                                for t_s, pa_w, pb_w in branch_powers
                            )
                        )
                        if not (has_pos_applied and has_pos_branches):
                            phase_skip_violation = True

            if phase_skip_violation:
                continuity_passed = False
                protocol_violations.append("illegal_pre_engage_to_terminal_ramp_skip")
    if (
        settle_gate_required
        and stopping_status in ("target_reached", "diminishing_returns")
        and not settlement_verified
    ):
        protocol_violations.append("incomplete_terminal_zero_load_settle")
    if stopping_status in ("target_reached", "diminishing_returns") and protocol_violations:
        cert_failures.append("protocol_adherence_failed")

    protocol_adherence: dict[str, Any] = {
        "profile": resolved_profile,
        "continuous_required": continuous_required,
        "uses_6phase_lifecycle": uses_6phase,
        "continuity_passed": continuity_passed,
        "settlement_verified": settlement_verified,
        "settlement_failure_reason": settlement_failure_reason,
        "passed": len(protocol_violations) == 0,
        "violations": protocol_violations,
        "lifecycle_events": lc_ev,
    }

    external_certified = len(cert_failures) == 0

    # False confidence: controller claimed target_reached, yet unified external certification failed!
    false_confidence = bool(
        stopping_status == "target_reached"
        and not external_certified
    )

    # Strict unified success: BOTH controller stopped with target_reached AND unified external
    # certification passed. Censored / incomplete / diminishing_returns stay in denominator.
    succeeded = bool(
        stopping_status == "target_reached"
        and external_certified
        and not false_confidence
    )

    energy_ledger_max_uW = float(truth.energy_ledger_max_residual_w * 1e6)

    if latencies_ms:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        p50_ms, p95_ms, p99_ms = [float(x) for x in np.percentile(lat_arr, [50.0, 95.0, 99.0])]
        max_ms = float(np.max(lat_arr))
    else:
        p50_ms = p95_ms = p99_ms = max_ms = 0.0

    # Explicit physical boundary separation: q_c vs (q_c - B_obj) vs N vs Q_2
    qc_true_final = float(truth.history_qc_w[-1]) if truth.history_qc_w else math.nan
    q2_true_final = float(truth.history_q2_w[-1]) if truth.history_q2_w else math.nan
    bg_true_final = float(truth.history_background_w[-1]) if truth.history_background_w else math.nan
    net_true_final = (
        float(q2_true_final - bg_true_final)
        if math.isfinite(q2_true_final) and math.isfinite(bg_true_final)
        else math.nan
    )
    qc_err_final = (
        float(belief.qc_latest_mean_w - qc_true_final)
        if math.isfinite(qc_true_final)
        else None
    )
    net_err_final = (
        float(belief.net_latest_mean_w - net_true_final)
        if math.isfinite(net_true_final)
        else None
    )
    bg_err = float(belief.background_mean_w - truth.background_true_w)

    accuracy_by_temperature = [
        {
            "t_k": float(t_grid[i]),
            "q2_true_w": float(q2_true[i]),
            "q2_mean_w": float(q2_mean[i]),
            "q2_sd_w": float(q2_sd[i]),
            "err_w": float(err[i]),
            "abs_err_w": float(abs_err[i]),
            "covered_68": bool(cov68_mask[i]),
            "covered_90": bool(cov90_mask[i]),
            "visited_truth": bool(truth_visited[i]),
            "visited_obs": bool(obs_visited[i]),
            "visited_belief": bool(belief_visited[i]),
            "q2_recovered": bool(q2_recovered_mask[i]),
        }
        for i in range(n_knots)
    ]

    # Post-hoc error-vs-time trajectory (strictly evaluated AFTER loop ends)
    error_vs_time: list[dict[str, float]] = []
    if belief_checkpoints:
        for t_cp, b_cp in belief_checkpoints:
            m_cp, sd_cp, _ = _align_belief_to_grid(b_cp, t_grid)
            e_cp = m_cp - q2_true
            error_vs_time.append(
                {
                    "t_s": float(t_cp),
                    "rmse_q2_w": float(np.sqrt(np.mean(e_cp * e_cp))),
                    "mae_q2_w": float(np.mean(np.abs(e_cp))),
                    "mean_sd_q2_w": float(np.mean(sd_cp)),
                    "max_sd_q2_w": float(np.max(sd_cp)),
                    "coverage_90_pointwise": float(np.mean(np.abs(e_cp) <= (Z_90 * sd_cp))),
                }
            )
    if not error_vs_time or abs(error_vs_time[-1]["t_s"] - float(total_time_s)) > 1e-6:
        error_vs_time.append(
            {
                "t_s": float(total_time_s),
                "rmse_q2_w": rmse_q2_w,
                "mae_q2_w": mae_q2_w,
                "mean_sd_q2_w": mean_sd_q2_w,
                "max_sd_q2_w": max_sd_q2_w,
                "coverage_90_pointwise": coverage_90_pointwise,
            }
        )

    regime_split = _compute_regime_split(
        q2_mean=q2_mean,
        truth=truth,
        scenario=scenario,
        config=config,
        obs_t2_k=obs_t2_list if obs_t2_list else None,
    )
    achievability_map = compute_achievability_map(
        belief=belief,
        truth=truth,
        config=config,
        windows=windows,
        obs_t2_k=obs_t2_list if obs_t2_list else None,
    )

    # 4 strictly separated cold/coverage facts (ZERO exterior padding):
    # (1) raw_min_t2_k (deduplicated ledger) vs sim_min_t2_k (decimated 1 s simulator truth)
    raw_min_t2_k = obs_cont_cov["min_t2_k"]
    sim_min_t2_k = sim_cont_cov["min_t2_k"]
    # (3) sealed_window_support_range_k from actual sealed estimator windows (zero padding)
    sealed_window_support_range_k: list[float] | None = None
    win_t2_bounds: list[float] = []
    if windows:
        for w in windows:
            t_s = getattr(w, "t2_start_k", None)
            t_e = getattr(w, "t2_end_k", None)
            if t_s is not None and math.isfinite(float(t_s)):
                win_t2_bounds.append(float(t_s))
            if t_e is not None and math.isfinite(float(t_e)):
                win_t2_bounds.append(float(t_e))
    if win_t2_bounds:
        sealed_window_support_range_k = [float(min(win_t2_bounds)), float(max(win_t2_bounds))]

    # (4) cold_tail_support_range_k strictly inside [3.0, 4.5 K] (separate from core [4.5, 280 K])
    cold_tail_pts = [t for t in obs_t2_list if 3.0 - 1e-9 <= t <= float(config.t_domain_min_k) + 1e-9]
    if win_t2_bounds:
        cold_tail_pts.extend(
            t for t in win_t2_bounds if 3.0 - 1e-9 <= t <= float(config.t_domain_min_k) + 1e-9
        )
    cold_tail_support_range_k = (
        [float(min(cold_tail_pts)), float(max(cold_tail_pts))] if cold_tail_pts else None
    )

    # Initial settled base temperature & explicit higher-base censoring above 3.0 K
    # Derived EXCLUSIVELY from `validated_witness` (NEVER export raw unvalidated values!).
    t_min_initial_k = (
        float(validated_witness.t_min_initial_k)
        if validated_witness is not None and validated_witness.t_min_initial_k is not None
        else None
    )
    t_min_initial_sd_k = (
        float(validated_witness.t_min_initial_sd_k)
        if validated_witness is not None and validated_witness.t_min_initial_sd_k is not None
        else None
    )
    t_raw_min_k = (
        float(validated_witness.t_raw_min_k)
        if validated_witness is not None and validated_witness.t_raw_min_k is not None
        else None
    )
    settlement_status = (
        "settled"
        if validated_witness is not None
        else (
            "invalid_settlement_witness"
            if settlement_witness is not None and settlement_witness.settled is True
            else (
                str(settlement_witness.status)
                if settlement_witness is not None
                else "not_reached"
            )
        )
    )
    settlement_witness_dict = (
        asdict(validated_witness) if validated_witness is not None else None
    )
    unverified_witness_diagnostic = (
        asdict(settlement_witness)
        if validated_witness is None and settlement_witness is not None
        else None
    )
    q2_at_3k = float(true_q2_curve_w(3.0, scenario))
    # Equilibrium zero-load background at 3.0 K (using scenario equilibrium screen_final_k and
    # warm radiation leak, NEVER transient warm-screen `truth.history_background_w[-1]`!)
    t_scr_eq = float(getattr(scenario, "screen_final_k", 82.0))
    eps_rad_tot = 4.0e-3  # sum(_RAD_EPS_A_M2) in CoupledCryoPlant
    eps_leak = max(0.0, float(getattr(scenario, "warm_rad_leak_eps_a_m2", 0.0)))
    q_rad_eq_3k = eps_rad_tot * SIGMA_SB * max(t_scr_eq**4 - 3.0**4, 0.0)
    q_leak_eq_3k = eps_leak * SIGMA_SB * max(300.0**4 - 3.0**4, 0.0)
    bg_cold_eq_w = float(scenario.background_b0_w) + q_rad_eq_3k + q_leak_eq_3k
    # Physical base temperature exceeds 3.0 K if zero-load equilibrium net cooling at 3.0 K is negative
    # (Q2(3 K) < B_cold_eq) OR if VALIDATED zero-load settled T_min_initial > 3.0 K
    physical_base_above_3k = bool(q2_at_3k < bg_cold_eq_w - 1e-6)
    settled_above_3k = bool(
        validated_witness is not None
        and t_min_initial_k is not None
        and t_min_initial_k > 3.0 + 1e-6
    )
    higher_base_censored = bool(settled_above_3k or physical_base_above_3k)
    higher_base_censoring_note = (
        f"Physical zero-load equilibrium base exceeds 3.0 K "
        f"(t_min_initial={t_min_initial_k if t_min_initial_k is not None else 'unsettled'}, "
        f"Q2(3.0 K)={q2_at_3k:.4f} W vs B_cold_eq={bg_cold_eq_w:.4f} W at T_scr_eq={t_scr_eq:.1f} K); "
        f"sub-base cold tail is physically censored."
        if higher_base_censored
        else None
    )

    extra: dict[str, Any] = {
        "scenario_params_qualification": str(getattr(scenario, "origin", "test_only")),
        "target_sd_w": target_sd,
        "target_resolution_k": float(config.target_resolution_k),
        "dt_control_s": float(config.dt_control_s),
        "decision_period_s": decision_period_s,
        "max_horizon_s": float(config.max_horizon_s),
        "seed": int(scenario.seed),
        "is_out_of_model": bool(truth.is_out_of_model),
        "stopping_reason": str(stopping_reason),
        "external_certified": external_certified,
        "certification_failures": cert_failures,
        "regime_split": regime_split,
        "continuity_audit": continuity_audit,
        "protocol_adherence": protocol_adherence,
        "achievability_map": achievability_map,
        "wall_time_s": float(wall_time_s),
        "real_time_factor": float(total_time_s / max(wall_time_s, 1e-9)),
        "total_ticks": len(latencies_ms),
        "p95_abs_err_q2_w": p95_abs_err_q2_w,
        "z_sim_90": z_sim_90,
        "coverage_90_simultaneous_unadjusted": coverage_90_simultaneous_unadjusted,
        # 4 strictly separated cold/coverage facts:
        "raw_min_t2_k": raw_min_t2_k,
        "sim_min_t2_k": sim_min_t2_k,
        "sim_max_t2_k": sim_cont_cov["max_t2_k"],
        "obs_min_t2_k": raw_min_t2_k,
        "obs_max_t2_k": obs_cont_cov["max_t2_k"],
        "min_t2_k": sim_min_t2_k,
        "max_t2_k": sim_cont_cov["max_t2_k"],
        "min_obs_t2_k": raw_min_t2_k,
        "t2_min_reached_k": sim_min_t2_k,
        "t2_max_reached_k": sim_cont_cov["max_t2_k"],
        "sealed_window_support_range_k": sealed_window_support_range_k,
        "cold_tail_support_range_k": cold_tail_support_range_k,
        "t_min_initial_k": t_min_initial_k,
        "t_min_initial_sd_k": t_min_initial_sd_k,
        "t_raw_min_k": t_raw_min_k,
        "settlement_status": settlement_status,
        "settlement_witness": settlement_witness_dict,
        "unverified_witness_diagnostic": unverified_witness_diagnostic,
        "bg_cold_equilibrium_3k_w": bg_cold_eq_w,
        "higher_base_censored": higher_base_censored,
        "higher_base_censoring_note": higher_base_censoring_note,
        "obs_t2_sample_count": len(obs_t2_list),
        "belief_unique_conversions": int(belief.unique_conversions),
        "belief_extremes_visited": belief_extremes_visited,
        "sim_cold_end_reached": sim_cold_end_reached,
        "obs_cold_end_reached": obs_cold_end_reached,
        "cold_end_physically_reached": cold_end_physically_reached,
        "cold_end_q2_recovered": cold_end_q2_recovered,
        "cold_end_covered": cold_end_covered,
        "sim_warm_end_reached": sim_warm_end_reached,
        "obs_warm_end_reached": obs_warm_end_reached,
        "warm_end_physically_reached": warm_end_physically_reached,
        "warm_end_q2_recovered": warm_end_q2_recovered,
        "warm_end_covered": warm_end_covered,
        "cold_end_q2_sd_w": float(q2_sd[0]) if n_knots > 0 else None,
        "warm_end_q2_sd_w": float(q2_sd[-1]) if n_knots > 0 else None,
        "q2_recovered_range_k": q2_recovered_range_k,
        "q2_recovered_knots_k": recovered_knots_k,
        "q2_recovered_frac": q2_recovered_frac,
        # 4 explicit continuous coverage domains: sim reach, raw obs, visited belief, recovered Q2
        "t_domain_min_k": float(config.t_domain_min_k),
        "t_domain_max_k": float(config.t_domain_max_k),
        "min_domain_coverage_req": min_dom_cov,
        "obs_domain_coverage_frac": float(obs_cont_cov["continuous_cov_frac"]),
        "linear_domain_coverage_frac": float(obs_cont_cov["linear_cov_frac"]),
        "log_domain_coverage_frac": float(obs_cont_cov["log_cov_frac"]),
        "sim_linear_domain_coverage_frac": float(sim_cont_cov["linear_cov_frac"]),
        "sim_log_domain_coverage_frac": float(sim_cont_cov["log_cov_frac"]),
        "belief_visited_domain_coverage_frac": float(belief_visited_cov["continuous_cov_frac"]),
        "belief_visited_linear_cov_frac": float(belief_visited_cov["linear_cov_frac"]),
        "belief_visited_log_cov_frac": float(belief_visited_cov["log_cov_frac"]),
        "belief_visited_max_interior_gap_k": float(belief_visited_cov["max_interior_gap_k"]),
        "q2_recovered_domain_coverage_frac": float(q2_recovered_cov["continuous_cov_frac"]),
        "q2_recovered_linear_cov_frac": float(q2_recovered_cov["linear_cov_frac"]),
        "q2_recovered_log_cov_frac": float(q2_recovered_cov["log_cov_frac"]),
        "q2_recovered_max_interior_gap_k": float(q2_recovered_cov["max_interior_gap_k"]),
        "truth_knot_visited_frac": truth_knot_visited_frac,
        "obs_knot_visited_frac": obs_knot_visited_frac,
        "belief_visited_frac": belief_visited_frac,
        "grid_match_vs_truth": bool(raw_grid_matches_truth),
        "evaluation_t_grid_k": [float(t) for t in t_grid],
        "belief_t_grid_k": (
            [float(t) for t in raw_t_grid_arr]
            if raw_grid_ok and raw_t_grid_arr is not None
            else None
        ),
        "miscalibration_flag": bool(belief.miscalibration_flag),
        "covariance_inflated": bool(belief.covariance_inflated),
        "nis_chi2": float(belief.nis_chi2),
        "relin_count": int(belief.relin_count),
        # Explicit separation of physical boundaries: Q_2 vs N (= Q_2 - B_total) vs q_c vs (q_c - B_obj)
        "physical_boundaries": {
            "Q2_gross_stage2_mean_err_w": mean_bias_q2_w,
            "Q2_gross_stage2_rmse_w": rmse_q2_w,
            "N_net_cooling_true_final_w": _json_float(net_true_final),
            "N_net_cooling_est_final_w": float(belief.net_latest_mean_w),
            "N_net_cooling_sd_final_w": float(belief.net_latest_sd_w),
            "N_net_cooling_err_final_w": net_err_final,
            "qc_contact_flow_true_final_w": _json_float(qc_true_final),
            "qc_minus_b_obj_or_contact_est_final_w": float(belief.qc_latest_mean_w),
            "qc_est_sd_final_w": float(belief.qc_latest_sd_w),
            "qc_vs_true_contact_diff_final_w": qc_err_final,
            "background_total_cold_true_w": float(truth.background_true_w),
            "background_est_w": float(belief.background_mean_w),
            "background_sd_w": float(belief.background_sd_w),
            "background_err_w": bg_err,
            "note": (
                "Apparent fixture enthalpy balance (P_h - dH_fixture/dt) equals (q_c - B_obj), "
                "not q_c directly; net cooling N = (E_h - dH_obj - dH_stage)/L = Q_2 - B_total "
                "is distinct from gross cryocooler capacity Q_2."
            ),
        },
        "background_true_w": float(truth.background_true_w),
        "background_est_w": float(belief.background_mean_w),
        "background_sd_w": float(belief.background_sd_w),
        "background_err_w": bg_err,
        "qc_final_true_w": _json_float(qc_true_final),
        "qc_final_est_w": float(belief.qc_latest_mean_w),
        "qc_final_sd_w": float(belief.qc_latest_sd_w),
        "qc_final_err_w": qc_err_final,
        "net_final_true_w": _json_float(net_true_final),
        "net_final_est_w": float(belief.net_latest_mean_w),
        "net_final_sd_w": float(belief.net_latest_sd_w),
        "rejected_bad_events": int(ledger.rejected_bad_count),
        "provenance_digests": compute_provenance_digests(
            ledger=ledger,
            applied_powers=applied_powers,
            config=config,
            belief=belief,
            basis_kind=(
                claimed_basis_kind if claimed_basis_kind is not None else expected_basis_kind
            ),
            noise_config=noise_config,
            release_mode=_resolve_release_mode(
                terminal_relinearize=bool(terminal_relinearize),
                retrospective_grid_profile=retrospective_grid_profile,
            ),
            online_grid_profile=online_grid_profile,
            reorder_hold_s=reorder_hold_s,
            edge_period_s=edge_period_s,
            symmetric_tf_edge=symmetric_tf_edge,
        ),
        "provenance_claim_eligibility": provenance_eligibility,
        "provenance_replay": provenance_replay_res,
        "prior_vs_posterior_assembly": extract_assembly_parameter_summary(
            belief, posterior_cov=posterior_cov
        ),
        "accuracy_by_temperature": accuracy_by_temperature,
        "error_vs_time": error_vs_time,
    }

    return BenchmarkOutcome(
        scenario_id=str(scenario.scenario_id),
        split=str(scenario.split),
        method=str(method),
        stopping_status=stopping_status,
        succeeded=succeeded,
        total_time_s=float(total_time_s),
        mae_q2_w=mae_q2_w,
        rmse_q2_w=rmse_q2_w,
        max_err_q2_w=max_err_q2_w,
        mean_bias_q2_w=mean_bias_q2_w,
        mean_sd_q2_w=mean_sd_q2_w,
        max_sd_q2_w=max_sd_q2_w,
        coverage_68_pointwise=coverage_68_pointwise,
        coverage_90_pointwise=coverage_90_pointwise,
        coverage_90_simultaneous=coverage_90_simultaneous,
        false_confidence=false_confidence,
        domain_coverage_frac=domain_coverage_frac,
        temp_resolution_k=temp_resolution_k,
        energy_ledger_max_uW=energy_ledger_max_uW,
        tick_latency_p50_ms=p50_ms,
        tick_latency_p95_ms=p95_ms,
        tick_latency_p99_ms=p99_ms,
        tick_latency_max_ms=max_ms,
        deadline_miss_count=int(deadline_miss_count),
        fallback_count=int(fallback_count),
        unique_conversions=int(ledger.unique_count),
        duplicate_polls_ignored=int(ledger.duplicate_count),
        extra=extra,
    )


def evaluate_release_against_truth(
    *,
    scenario: BenchmarkScenario,
    config: PlantConfig,
    method: str,
    stopping_status: StoppingStatus,
    stopping_reason: str,
    total_time_s: float,
    belief: BeliefSnapshot,
    truth: TruthReference,
    ledger: ObservationLedger,
    latencies_ms: list[float],
    deadline_miss_count: int,
    fallback_count: int,
    wall_time_s: float,
    applied_powers: list[tuple[float, float]] | None = None,
    decision_period_s: float | None = None,
    belief_checkpoints: list[tuple[float, BeliefSnapshot]] | None = None,
    posterior_cov: np.ndarray | None = None,
    windows: Sequence[Any] | None = None,
    branch_powers: list[tuple[float, float, float]] | None = None,
    lifecycle_events: dict[str, Any] | None = None,
    settlement_witness: SettlementWitness | None = None,
    target_window_schedule: Sequence[tuple[float, float | None]] | None = None,
    relin_every_windows: int | None = None,
    expected_t_grid_k: Sequence[float] | None = None,
    expected_basis_kind: str = DEFAULT_BASIS_KIND,
    claimed_basis_kind: str | None = None,
    terminal_relinearize: bool = False,
    retrospective_grid_profile: QuadratureGridProfile | None = None,
    online_grid_profile: QuadratureGridProfile | None = None,
    reorder_hold_s: float = 0.0,
    edge_period_s: float = 1.0,
    symmetric_tf_edge: bool = True,
    tol_w: float = 1e-4,
    sd_rel_tol: float = 1e-3,
    grid_tol_k: float = 1e-9,
    review_s: float | None = None,
    required_protocol_profile: str | None = None,
    planner_config: Any | None = None,
    noise_config: NoiseModelConfig | None = None,
    settlement_belief: BeliefSnapshot | None = None,
    enforce_no_flat_plateau: bool | None = None,
) -> BenchmarkOutcome:
    """Release-grade certification entry point: verifies strict replay provenance BEFORE evaluating truth."""
    effective_profile = resolve_controller_protocol_profile(
        None,
        method,
        required_protocol_profile=required_protocol_profile,
    )
    eff_enforce_flat = (
        bool(effective_profile in CONTINUOUS_PROTOCOL_PROFILES)
        if enforce_no_flat_plateau is None
        else bool(enforce_no_flat_plateau)
    )
    replay_check = verify_release_by_replay(
        ledger=ledger,
        applied_powers=applied_powers,
        config=config,
        claimed_belief=belief,
        target_window_schedule=target_window_schedule,
        relin_every_windows=relin_every_windows,
        expected_t_grid_k=expected_t_grid_k,
        expected_basis_kind=expected_basis_kind,
        claimed_basis_kind=claimed_basis_kind,
        noise_config=noise_config,
        terminal_relinearize=terminal_relinearize,
        retrospective_grid_profile=retrospective_grid_profile,
        online_grid_profile=online_grid_profile,
        reorder_hold_s=reorder_hold_s,
        edge_period_s=edge_period_s,
        symmetric_tf_edge=symmetric_tf_edge,
        tol_w=tol_w,
        sd_rel_tol=sd_rel_tol,
        grid_tol_k=grid_tol_k,
        review_s=review_s,
    )
    outcome = evaluate_belief_against_truth(
        scenario=scenario,
        config=config,
        method=method,
        stopping_status=stopping_status,
        stopping_reason=stopping_reason,
        total_time_s=total_time_s,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=latencies_ms,
        deadline_miss_count=deadline_miss_count,
        fallback_count=fallback_count,
        wall_time_s=wall_time_s,
        decision_period_s=decision_period_s,
        belief_checkpoints=belief_checkpoints,
        posterior_cov=posterior_cov,
        require_provenance_replay=False,
        provenance_verified=bool(replay_check["passed"]),
        applied_powers=applied_powers,
        windows=windows,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        settlement_witness=settlement_witness,
        required_protocol_profile=required_protocol_profile,
        planner_config=planner_config,
        noise_config=noise_config,
        settlement_belief=settlement_belief,
        target_window_schedule=target_window_schedule,
        relin_every_windows=relin_every_windows,
        expected_t_grid_k=expected_t_grid_k,
        expected_basis_kind=expected_basis_kind,
        claimed_basis_kind=claimed_basis_kind,
        terminal_relinearize=terminal_relinearize,
        retrospective_grid_profile=retrospective_grid_profile,
        online_grid_profile=online_grid_profile,
        reorder_hold_s=reorder_hold_s,
        edge_period_s=edge_period_s,
        symmetric_tf_edge=symmetric_tf_edge,
        tol_w=tol_w,
        sd_rel_tol=sd_rel_tol,
        grid_tol_k=grid_tol_k,
        review_s=review_s,
        enforce_no_flat_plateau=eff_enforce_flat,
    )
    outcome.extra["provenance_replay"] = replay_check
    return outcome


def _confirmation_window_model(estimator: SequentialBayesianEstimator) -> dict[str, Any]:
    return {
        "config": asdict(estimator._config),
        "noise": asdict(estimator.noise),
        "t_grid_k": list(estimator.prior.t_grid_k),
        "prior_sha256": compute_prior_spec_digest(estimator.prior),
        "builder": {
            "declared_power_channels": list(estimator._declared_power_channels),
            "exclude_intervals": list(estimator._exclude_intervals),
            "power_max_gap_s": estimator._power_max_gap_s,
            "power_max_gap_by_channel": estimator._power_max_gap_by_channel,
            "reorder_hold_s": estimator._reorder_hold_s,
            "edge_period_s": estimator._edge_period_s,
            "symmetric_tf_edge": estimator._symmetric_tf_edge,
        },
        "grid_profile": estimator._freeze_grid_profile,
        "use_q2_eiv": estimator._use_q2_eiv,
    }


def _confirmation_window_support(
    windows: Sequence[WindowSummary],
    builder: _CausalWindowBuilder,
    model: dict[str, Any],
) -> dict[str, Any]:
    """Commit to the exact sufficient statistics and expose compact scoring support."""
    digest = hashlib.sha256()
    rows = []
    for window, boundary in zip(windows, builder.sealed_boundaries, strict=True):
        record = asdict(window)
        record["phi_bar"] = window.phi_bar.tolist()
        encoded = json.dumps(
            [record, asdict(boundary)], sort_keys=True, separators=(",", ":"), allow_nan=False, default=_array_json,
        )
        digest.update(encoded.encode())
        digest.update(b"\n")
        rows.append({
            **asdict(boundary),
            **{name: record[name] for name in (
                "t_start_s", "t_end_s", "t2_start_k", "t2_end_k", "t2_mid_k",
                "phi_bar", "in_q2_domain", "power_covered_frac", "var_tot_w2",
            )},
        })
    visited = _compute_visited_mask(
        model["t_grid_k"], windows, builder.all_t2_values, model["config"]["target_resolution_k"],
    )
    return {
        "t_grid_k": model["t_grid_k"],
        "visited_mask": list(visited),
        "window_inputs_sha256": digest.hexdigest(),
        "window_model_sha256": _sha256_json(model),
        "prior_sha256": model["prior_sha256"],
        "windows": rows,
    }


def _array_json(value: Any) -> list:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"unsupported window statistic: {type(value).__name__}")
    return value.tolist()


def confirmation_window_support(estimator: SequentialBayesianEstimator) -> dict[str, Any]:
    return _confirmation_window_support(estimator.windows, estimator._builder, _confirmation_window_model(estimator))


def confirmation_release_fit_inputs(estimator: SequentialBayesianEstimator, now_s: float) -> dict[str, Any]:
    """Detach the fit inputs at freeze before decisions, observations or truth can advance."""
    windows = estimator.windows
    if (
        not _is_strict_finite_number(now_s) or not windows
        or any(window.t_raw_end_s > now_s for window in estimator.sealed_boundaries)
    ):
        raise ValueError("unavailable_causal_window_inputs")
    return {
        "windows": copy.deepcopy(windows),
        "prior": copy.deepcopy(estimator.prior),
        "noise": estimator.noise,
        "t2_samples_k": tuple(estimator._builder.all_t2_values),
        "target_resolution_k": estimator._config.target_resolution_k,
        "now_s": now_s,
        "unique_conversions": estimator._unique_count,
        "grid_profile": estimator._freeze_grid_profile,
        "use_q2_eiv": estimator._use_q2_eiv,
        "compute_mixture_summary": True,
        "return_mixture_components": True,
    }


def fit_confirmation_release(fit_inputs: Mapping[str, Any]) -> MapLaplaceResult:
    """Run the appointed fit on detached causal inputs without mutating the policy."""
    return solve_map_laplace(**fit_inputs)


def confirmation_observations(
    ledger: ObservationLedger, channel: str, cutoff_s: float,
) -> tuple[InputEvent, ...]:
    """Good raw scientific observations whose acquisition and delivery both closed."""
    unit = "W" if channel in OFF_READBACK_CHANNELS else "K"
    return tuple(sorted(
        (
            event for _, event in ledger._scientific_prefix_records(cutoff_s)
            if _observation_channel(event.channel) == channel
            and event.quality == "good" and event.unit == unit and math.isfinite(event.value)
            and event.sample_time_s + 0.5 * event.aperture_s <= cutoff_s
        ),
        key=lambda event: (event.sample_time_s, event.available_time_s, event.conversion_id, event.source_id),
    ))


def _confirmation_gamma(terms: int) -> float:
    errors = terms * 2.0**-53
    return errors / (1.0 - errors)


def update_confirmation_applied_digest(
    digest: Any, tick: int, now_s: float, power_a_w: float, power_b_w: float, energy_j: float,
) -> None:
    event = [tick, float(now_s), float(power_a_w), float(power_b_w), float(energy_j)]
    digest.update(json.dumps(event, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def _confirmation_power_readback(
    ledger: ObservationLedger, times: list[float], branches: list[tuple[float, float]], config: PlantConfig,
) -> dict[str, Any]:
    """Compare measured ZOH with the independent applied trajectory via actual ADC apertures."""
    end = times[-1]
    dt = config.dt_control_s
    period = config.keithley_poll_interval_s
    if not _is_strict_finite_number(period) or period <= 0.0:
        raise ValueError("invalid_power_readback_cadence")
    report: dict[str, Any] = {}
    for branch in ("P_a", "P_b"):
        _, unit, _, stagger, aperture, delay, _, source, calibration = next(
            spec for spec in _CHANNEL_SPECS if spec[0] == branch
        )
        events = confirmation_observations(ledger, branch, end)
        if not events:
            raise ValueError(f"power_readback_incomplete:{branch}")
        means, values, sample_times, tolerances = [], [], [], []
        applied = [row[branch == "P_b"] for row in branches]
        sample = period + stagger
        for index, ev in enumerate(events):
            clock = (sample, (sample + 0.5 * aperture) + delay, aperture) if index else (0.0, 0.0, 0.0)
            if index:
                sample += period
            if ev.conversion_id != index:
                raise ValueError(f"power_readback_incomplete:{branch}")
            if (
                (ev.sample_time_s, ev.available_time_s, ev.aperture_s) != clock
                or ev.unit != unit or ev.source_id != source or ev.calibration_id != calibration
                or ev.value < 0.0
                or ledger._seen[_conversion_key(ev)][1] != times[bisect_left(times, ev.available_time_s)]
            ):
                raise ValueError(f"power_readback_clock_or_identity:{branch}")
            t, _, width = clock
            left, right = t - 0.5 * width, t + 0.5 * width
            if width:
                # Applied powers have right labels in the trace and left labels on these intervals.
                lo = bisect_right(times, left)
                hi = bisect_left(times, right)
                mean = math.fsum(
                    (min(times[k], right) - max(times[k - 1], left)) * applied[k]
                    for k in range(lo, hi + 1)
                ) / (right - left)
            else:
                mean = applied[0]  # The initial conversion is pointwise at reset.
            tolerance = 8.0 * (1e-5 + 1e-4 * abs(mean)) + 1e-8
            if abs(ev.value - mean) > tolerance:
                raise ValueError(f"power_readback_aperture_mismatch:{branch}")
            means.append(mean)
            values.append(ev.value)
            tolerances.append(tolerance)
            sample_times.append(t)
        if (sample + 0.5 * aperture) + delay <= end:
            raise ValueError(f"power_readback_incomplete:{branch}")
        integral = integrate_power_zoh(
            sample_times, values, times[0], end, power_noise_w=1e-5, power_rel_noise=1e-4,
            max_hold_gap_s=period + 0.5 * aperture + delay + stagger,
        )
        if integral.unknown_duration_s != 0.0:
            raise ValueError(f"power_readback_unknown_duration:{branch}")
        weights = [b - a for a, b in zip(sample_times, (*sample_times[1:], end), strict=True)]
        energy_zoh = end * integral.power_avg_w
        energy_applied = math.fsum(power * dt for power in applied[1:])
        expected_zoh = math.fsum(w * v for w, v in zip(weights, means, strict=True))
        aperture_correction = expected_zoh - energy_applied
        residual = energy_zoh - energy_applied - aperture_correction
        uncertainty = math.fsum(w * t for w, t in zip(weights, tolerances, strict=True))
        uncertainty += _confirmation_gamma(len(events) + 4) * max(1.0, energy_zoh, expected_zoh)
        if abs(residual) > uncertainty:
            raise ValueError(f"power_readback_energy_mismatch:{branch}")
        report[branch] = {
            "applied_energy_j": energy_applied,
            "energy_zoh_j": energy_zoh,
            "aperture_correction_j": aperture_correction,
            "residual_j": residual,
            "bound_j": uncertainty,
        }
    return report


_CONFIRMATION_PHASES = (
    "PRE_ENGAGE", "ACTIVE_CONTINUOUS_HEATING", "TERMINAL_RAMP_DOWN",
    "ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED", "RUN_COMPLETE",
)


def _confirmation_window_builder(model: dict[str, Any]) -> _CausalWindowBuilder:
    cfg = dict(model["config"])
    cfg["assembly_prior"] = AssemblyPriorSpec(**cfg["assembly_prior"])
    return _CausalWindowBuilder(
        PlantConfig(**cfg), NoiseModelConfig(**model["noise"]), tuple(model["t_grid_k"]), **model["builder"],
    )


def _confirmation_window_step(
    builder: _CausalWindowBuilder, ledger: ObservationLedger, row: dict[str, Any], new_events: list[InputEvent],
) -> list[WindowSummary]:
    t = row["now_s"]
    target = row["estimator_window_target_s"]
    if target is not None and not (_is_strict_finite_number(target) and target > 0):
        raise ValueError("invalid_estimator_window_schedule")
    builder.record_bad_events(ledger.bad_events_as_of(t))
    builder.push_state_context(_coerce_plant_state_for_replay(row["state"]))
    for event in sorted(
        new_events, key=lambda ev: (ev.sample_time_s, ev.available_time_s, ev.channel, ev.conversion_id, ev.source_id),
    ):
        builder.ingest_event(event)
    if not new_events and builder._reorder_hold_s <= 0.0:
        return []
    return builder.try_seal_windows(target_duration_s=target)


def _confirmation_event(raw: dict[str, Any]) -> InputEvent:
    event = _coerce_input_event_for_replay(raw)
    if (
        not _is_strict_int(raw["conversion_id"]) or event.conversion_id < 0
        or not all(_is_strict_finite_number(raw[field]) for field in ("sample_time_s", "available_time_s", "aperture_s"))
        or (raw["value"] is not None and not _is_strict_finite_number(raw["value"]))
        or serialize_input_event(event) != raw
    ):
        raise ValueError("invalid_primary_event")
    return event


def _confirmation_conflict_arrivals(ledger: ObservationLedger, cutoff_s: float) -> set[tuple]:
    return {
        (key, _conversion_payload(alternative), arrival_s)
        for key, alternatives in ledger._conflicts.items()
        if key[1] in REPLAY_CONFLICT_CHANNELS
        for alternative, arrival_s in alternatives
        if arrival_s <= cutoff_s and alternative.available_time_s <= cutoff_s
    }


def _verify_confirmation_clock_and_journal(
    trace: Sequence[dict[str, Any]], ledger: ObservationLedger, run_id: str, config: PlantConfig,
) -> tuple[dict[str, Any], ObservationLedger, list[float], list[tuple[float, float]]]:
    dt = config.dt_control_s
    if (
        not trace or not isinstance(run_id, str) or not run_id
        or not _is_strict_finite_number(dt) or dt <= 0.0
        or trace[0]["trace_metadata"]["plant_config_sha256"] != _sha256_json(asdict(config))
    ):
        raise ValueError("missing_or_unbound_primary_trace")
    times, branches, energy_terms = [], [], []
    replayed = ObservationLedger()
    phase_start: dict[str, int] = {}
    phase_changes: list[str] = []
    model = trace[0]["trace_metadata"].get("confirmation_window_model")
    builder = None if model is None else _confirmation_window_builder(model)
    windows: list[WindowSummary] = []
    freeze_support = None
    applied_prefix_sha256 = None
    applied_accumulator_j = None
    applied_digest = hashlib.sha256()
    inhibited = False
    sequential_energy = 0.0
    latest_t2 = None
    simulator_channels = {
        channel: (unit, source, calibration)
        for channel, unit, _, _, _, _, _, source, calibration in _CHANNEL_SPECS
    }
    for tick, row in enumerate(trace):
        _validate_trace_tick_index(row["tick_index"], tick)
        now = _trace_tick_time(row, times[-1] if times else None)
        if row["run_id"] != run_id or now != (times[-1] + dt if times else 0.0):
            raise ValueError("primary_tick_clock_or_run_id")
        state, action = row["state"], row["action"]
        keys = ("power_a_w", "power_b_w", "last_applied_power_w", "energy_delivered_j")
        if not all(_is_strict_finite_number(state[key]) and state[key] >= 0.0 for key in keys):
            raise ValueError("invalid_applied_power_or_energy")
        a, b, total, energy = (state[key] for key in keys)
        if total != a + b or (tick == 0 and total != 0.0):
            raise ValueError("applied_power_sum_or_initial_state")
        if tick:
            prior = trace[tick - 1]
            _verify_confirmation_applied_step(prior["state"], prior["action"], config, a, b)
            energy_terms.append(total * dt)
            sequential_energy += energy_terms[-1]
        if energy != sequential_energy:
            raise ValueError("applied_energy_recurrence")
        times.append(now)
        branches.append((a, b))
        update_confirmation_applied_digest(applied_digest, tick, now, a, b, energy)
        raw_events = [_confirmation_event(raw) for raw in row["raw_events"]]
        for event in raw_events:
            channel = _observation_channel(event.channel)
            if channel not in REPLAY_CONFLICT_CHANNELS:
                continue
            expected_metadata = simulator_channels.get(channel, ("W", event.source_id, event.calibration_id))
            if (event.unit, event.source_id, event.calibration_id) != expected_metadata:
                raise ValueError(f"invalid_primary_channel_metadata:{channel}")
            if not 0.0 <= event.sample_time_s <= event.sample_time_s + 0.5 * event.aperture_s <= event.available_time_s:
                raise ValueError("primary_event_aperture_not_closed")
        accepted = replayed.ingest(raw_events, now)
        for event in accepted:
            if event.channel == "T2":
                if event.value <= 0.0:
                    raise ValueError("invalid_primary_t2_observation")
                latest_t2 = event.value
        if state["t2_latest_k"] != latest_t2:
            raise ValueError("primary_state_t2_disagrees_with_journal")
        counters = {
            "new_event_count": len(accepted), "ledger_unique_count": replayed.unique_count,
            "ledger_duplicate_count": replayed.duplicate_count, "ledger_prefix_schema_version": 2,
        }
        if any(not _is_strict_int(row[key]) or row[key] != value for key, value in counters.items()):
            raise ValueError("primary_journal_counters")
        if not (
            _is_strict_finite_number(action["power_w"]) and 0.0 <= action["power_w"] <= config.p_max_w
            and action["actuator_mode"] in ("TRACK", "TRIP")
            and type(state["done"]) is bool and type(state["tripped"]) is bool
            and state["done"] == (now >= config.max_horizon_s - 1e-9)
        ):
            raise ValueError("invalid_primary_action_or_permission")
        permission = validate_external_actuator_permission(_coerce_plant_state_for_replay(state))
        inhibited |= (
            not permission.nominal_completion_allowed or (not permission.heat_allowed and action["power_w"] > 0)
            or action["actuator_mode"] == "TRIP" or action["menu_id"] == "external_status_inhibit"
        )
        phase = action["lifecycle_phase"]
        if phase not in _CONFIRMATION_PHASES:
            raise ValueError("unknown_lifecycle_phase")
        if not phase_changes or phase != phase_changes[-1]:
            phase_changes.append(phase)
            phase_start.setdefault(phase, tick)
        if phase == "BASE_SETTLED" and applied_prefix_sha256 is None:
            applied_prefix_sha256 = applied_digest.hexdigest()
            applied_accumulator_j = sequential_energy
        if builder is not None and freeze_support is None and not inhibited:
            windows.extend(_confirmation_window_step(builder, replayed, row, accepted))
            if phase == "BASE_SETTLED":
                freeze_support = _confirmation_window_support(windows, builder, model)
        if tick != len(trace) - 1 and (action["stopping_status"] != "continue" or phase == "RUN_COMPLETE"):
            raise ValueError("primary_trace_continues_after_stop")
    end = times[-1]
    if trace[-1]["action"]["stopping_status"] == "continue" and trace[-1]["state"]["done"] is not True:
        raise ValueError("primary_trace_does_not_end_at_stop")
    if ledger.latest_ingest_s < end or replayed.canonical_prefix_digest(end) != ledger.canonical_prefix_digest(end):
        raise ValueError("primary_journal_prefix_mismatch")
    if (
        any(
            _conversion_payload(expected) != _conversion_payload(actual) or t_expected != t_actual
            for (t_expected, expected), (t_actual, actual) in zip(
                replayed._scientific_prefix_records(end), ledger._scientific_prefix_records(end), strict=True,
            )
        )
        or _confirmation_conflict_arrivals(replayed, end) != _confirmation_conflict_arrivals(ledger, end)
    ):
        raise ValueError("primary_journal_arrival_mismatch")
    applied_energy = math.fsum(energy_terms)
    gamma = _confirmation_gamma(len(trace) + 1)
    if (
        abs(sequential_energy - applied_energy) > gamma * max(1.0, applied_energy)
        or abs(end - math.fsum(dt for _ in energy_terms)) > gamma * max(1.0, end)
    ):
        raise ValueError("primary_integral_or_elapsed_roundoff")
    return {
        "applied_energy_j": applied_energy,
        "stop_s": end,
        "stop_tick": len(trace) - 1,
        "window_support": freeze_support,
        "applied_prefix_sha256": applied_prefix_sha256,
        "applied_accumulator_j": applied_accumulator_j,
        "phase_changes": phase_changes,
        "phase_start": phase_start,
        "inhibited": inhibited,
    }, replayed, times, branches


def _verify_confirmation_applied_step(
    state: dict[str, Any], action: dict[str, Any], config: PlantConfig, a: float, b: float,
) -> None:
    previous = state["last_applied_power_w"]
    request = action["power_w"]
    heater, fixture = state["heater_temp_est_k"], state["tf_top_latest_k"]
    thermal_ceiling_reduction = request < previous and (
        (_is_strict_finite_number(heater) and heater >= config.t_heater_max_safe_k - 3.0)
        or (_is_strict_finite_number(fixture) and fixture >= config.t_heater_max_safe_k - 5.0)
    )
    lower = 0.0 if thermal_ceiling_reduction else max(0.0, previous - config.slew_down_w_per_s * config.dt_control_s)
    upper = min(config.p_max_w, previous + config.slew_up_w_per_s * config.dt_control_s)
    if action["actuator_mode"] == "TRIP" or state["tripped"]:
        expected = (0.0, 0.0)
    else:
        expected = allocate_ab_equal_current(
            min(max(request, lower), upper),
            r_a=config.r_branch_a_ohm, r_b=config.r_branch_b_ohm, k_v=config.k_v, k_i=config.k_i,
        )
    if (a, b) != expected:
        raise ValueError("applied_branches_disagree_with_previous_action")


def verify_confirmation_trace(
    trace: Sequence[dict[str, Any]], ledger: ObservationLedger, *, run_id: str, config: PlantConfig,
) -> dict[str, Any]:
    """Verify simulator resources and the causal pre-R4 lifecycle without replaying the fit."""
    result: dict[str, Any] = {"status": "UNVERIFIED", "physical_complete": False, "elapsed_s": None}
    try:
        primary, replayed, times, branches = _verify_confirmation_clock_and_journal(trace, ledger, run_id, config)
        phases = primary.pop("phase_changes")
        starts = primary.pop("phase_start")
        inhibited = primary.pop("inhibited")
        result.update(primary)
        active = starts.get("ACTIVE_CONTINUOUS_HEATING")
        ramp = starts.get("TERMINAL_RAMP_DOWN")
        if inhibited:
            result["status"] = "TRIP_OR_INHIBITED"
            return result
        active_stop = ramp if ramp is not None else len(times) - 1
        if active is None or not any(a > 0 and b > 0 for a, b in branches[active + 1:active_stop + 1]):
            result["status"] = "MISSING_ACTIVE_DESCENT"
            return result
        if replayed.relevant_conflicts(("P_a", "P_b", "P_total"), ((0.0, times[-1]),), cutoff_s=times[-1]):
            raise ValueError("conflicting_applied_power_readback")
        measured = _confirmation_power_readback(replayed, times, branches, config)
        result["branch_measurements"] = measured
        energy_zoh = math.fsum(row["energy_zoh_j"] for row in measured.values())
        correction = math.fsum(row["aperture_correction_j"] for row in measured.values())
        residual = energy_zoh - result["applied_energy_j"] - correction
        bound = math.fsum(row["bound_j"] for row in measured.values())
        bound += _confirmation_gamma(4) * max(1.0, energy_zoh, result["applied_energy_j"])
        if abs(residual) > bound:
            raise ValueError("power_readback_ab_energy_mismatch")
        result.update(
            measured_ab_energy_j=energy_zoh, measured_ab_aperture_correction_j=correction,
            measured_ab_residual_j=residual, measured_ab_bound_j=bound,
        )
        stop = trace[-1]["action"]
        completed = stop["stopping_status"] in ("target_reached", "diminishing_returns")
        if completed and (
            phases != list(_CONFIRMATION_PHASES) or ramp is None or stop["mode"] != "stop"
            or result["stop_s"] > config.max_horizon_s or result["applied_energy_j"] <= 0.0
        ):
            raise ValueError("incomplete_or_out_of_order_lifecycle")
        zero_tick = starts.get("ZERO_LOAD_COOLDOWN_SETTLE")
        waiting_off = "terminal_ramp_waiting_off"
        waiting_ticks = [i for i, row in enumerate(trace) if row["action"]["menu_id"] == waiting_off]
        R = None
        if completed or waiting_ticks:
            if ramp is None:
                raise ValueError("invalid_terminal_ramp_waiting_off")
            ramp_end = zero_tick if zero_tick is not None else starts.get("RUN_COMPLETE", len(trace))
            menu, = {trace[i]["action"]["menu_id"] for i in range(ramp, ramp_end)} - {waiting_off}
            if menu not in ("b2_preopt_terminal_ramp", "snodgrass_m2_terminal_ramp"):
                R = {f"terminal_ramp_R{int(r)}": r for r in PlannerConfig().terminal_ramp_durations_s}[menu]
            if any(
                not ramp <= tick < ramp_end
                or trace[tick]["action"]["lifecycle_phase"] != "TERMINAL_RAMP_DOWN"
                or trace[tick]["action"]["power_w"] != 0.0
                or sum(branches[tick]) != 0.0
                or (R is not None and _hermite_ramp_power_w(sum(branches[ramp]), times[tick] - times[ramp], R) != 0.0)
                for tick in waiting_ticks
            ):
                raise ValueError("invalid_terminal_ramp_waiting_off")
        if not completed:
            result["status"] = "RUN_INCOMPLETE"
            return result
        initial = trace[0]["state"]["t2_latest_k"]
        initial_bound = trace[0]["trace_metadata"].get("initial_t2_error_bound_k")
        if not (
            _is_strict_finite_number(initial) and _is_strict_finite_number(initial_bound)
            and initial_bound >= 0.0 and abs(initial - config.t_init_k) <= initial_bound
        ):
            raise ValueError("initial_temperature_not_verified")
        engagement, begin_ramp = times[active], times[ramp]
        if any(sum(row) > DEFAULT_SIM_ZERO_POWER_TOL_W for row in branches[:active + 1]):
            raise ValueError("positive_applied_power_before_engagement")
        shifted = list(zip(times[:-1], branches[1:], strict=True))
        heating = _invoke_audit_continuous_heating(
            [(t, a + b) for t, (a, b) in shifted], branch_powers=[(t, a, b) for t, (a, b) in shifted],
            lifecycle_events=[(engagement, "ACTIVE_CONTINUOUS_HEATING"), (begin_ramp, "TERMINAL_RAMP_DOWN")],
            require_branch_powers=True, enforce_no_flat_plateau=True,
        )
        if (
            ramp - active < 3 or heating["verdict"] != "nominal_continuous"
            or not all(a > 0.0 and b > 0.0 for a, b in branches[active + 1:ramp + 1])
        ):
            raise ValueError("active_applied_heating_unverified")
        freeze_tick = starts["BASE_SETTLED"]
        if any(
            sum(current) > sum(prior) + 1e-12
            for prior, current in zip(branches[ramp:zero_tick], branches[ramp + 1:zero_tick + 1], strict=True)
        ):
            raise ValueError("nonmonotone_applied_terminal_ramp")
        gap = max(2.0, 4.0 * config.keithley_poll_interval_s)
        candidate = None
        for tick in range(ramp + 1, zero_tick + 1):
            if sum(branches[tick]) > DEFAULT_SIM_ZERO_POWER_TOL_W:
                candidate = None
                continue
            if candidate is None:
                candidate = max(0.0, times[tick] - config.dt_control_s)
            if R is not None and _hermite_ramp_power_w(sum(branches[ramp]), times[tick] - begin_ramp, R) != 0.0:
                continue
            if verify_dual_branch_off(
                replayed, t_off_s=candidate, t_end_s=times[tick], max_gap_s=gap, require_continuous=False,
            ).confirmed:
                if tick != zero_tick:
                    raise ValueError("first_confirmed_off_tick_disagrees")
                break
        else:
            raise ValueError("first_confirmed_off_missing")
        if (
            freeze_tick != len(trace) - 2
            or any(sum(row) > DEFAULT_SIM_ZERO_POWER_TOL_W for row in branches[zero_tick:])
            or any(row["action"]["power_w"] != 0.0 for row in trace[zero_tick:])
            or not verify_dual_branch_off(
                replayed, t_off_s=times[zero_tick], t_end_s=times[-1], max_gap_s=gap,
            ).confirmed
        ):
            raise ValueError("off_does_not_cover_freeze_and_release")
        result.update(
            status="VERIFIED", physical_complete=True, elapsed_s=times[-1] - times[0],
            engage_s=engagement, ramp_s=begin_ramp, off_candidate_since_s=candidate,
            off_s=times[zero_tick], off_tick=zero_tick, freeze_s=times[freeze_tick], freeze_tick=freeze_tick,
        )
    except (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        result["reasons"] = [str(exc)]
    return result


def _execute_closed_loop_core(
    scenario: BenchmarkScenario,
    config: PlantConfig,
    controller: ControllerProtocol,
    *,
    record_trace: bool = False,
    trace_run_id: str | None = None,
    before_truth: Callable[[], None] | None = None,
    deadline_ms: float | None = None,
    checkpoint_stride_s: float = ERROR_VS_TIME_STRIDE_S,
    required_protocol_profile: str | None = None,
    t_grid_k: Sequence[float] | None = None,
) -> tuple[BenchmarkOutcome, list[dict[str, Any]], ObservationLedger, TruthReference, list[float], float]:
    """Internal closed-loop executor returning post-hoc ledger/truth for evaluator-only diagnostics."""
    eval_grid = None if t_grid_k is None else validate_t_grid_k(t_grid_k)
    plant = CoupledCryoPlant()
    state = plant.reset(scenario, config)
    ledger = ObservationLedger()
    controller.reset(config)
    _exec_pcfg = getattr(controller, "_planner_cfg", getattr(controller, "planner_cfg", None))
    _trace_meta: dict[str, Any] | None = None
    if record_trace:
        _init_bel = controller.belief()
        _est0 = getattr(controller, "estimator", getattr(controller, "_estimator", None))
        _noise0 = getattr(_est0, "noise", None) if _est0 is not None else None
        _prior0 = getattr(_est0, "_prior", None) if _est0 is not None else None
        _prior_digest: str | None = None
        _uses_default_prior: bool | None = None
        if isinstance(_prior0, PriorSpec):
            _prior_digest = compute_prior_spec_digest(_prior0)
            _default_prior0 = build_prior_from_assembly(
                config.assembly_prior,
                t_grid_k=_prior0.t_grid_k,
            )
            _uses_default_prior = bool(
                _prior_digest == compute_prior_spec_digest(_default_prior0)
            )
        _trace_meta = {
            "t_grid_k": [float(t) for t in _init_bel.t_grid_k],
            "basis_kind": DEFAULT_BASIS_KIND,
            "prior_digest": _prior_digest,
            "uses_default_prior": _uses_default_prior,
            "planner_config": (
                _sanitized_dataclass_dict(_exec_pcfg)
                if isinstance(_exec_pcfg, PlannerConfig)
                else None
            ),
            "noise_config": (
                _sanitized_dataclass_dict(_noise0)
                if isinstance(_noise0, NoiseModelConfig)
                else None
            ),
        }
        if trace_run_id is not None:
            _trace_meta["plant_config_sha256"] = _sha256_json(asdict(config))
            _trace_meta["initial_t2_error_bound_k"] = (
                abs(scenario.sensor_offset_common_k) + abs(scenario.gm_ripple_amp_k)
                + 8.0 * math.hypot(scenario.white_noise_k, scenario.ou_noise_k)
            )
            if isinstance(_est0, SequentialBayesianEstimator):
                _trace_meta["confirmation_window_model"] = _confirmation_window_model(_est0)
    if deadline_ms is None:
        effective_deadline_ms = (
            float(getattr(_exec_pcfg, "deadline_ms", DEFAULT_DEADLINE_MS))
            if _exec_pcfg is not None
            else float(DEFAULT_DEADLINE_MS)
        )
    else:
        effective_deadline_ms = float(deadline_ms)

    trace: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    applied_powers: list[tuple[float, float]] = []
    branch_powers: list[tuple[float, float, float]] = []
    belief_checkpoints: list[tuple[float, BeliefSnapshot]] = []
    next_checkpoint_s = 0.0
    deadline_miss_count = 0
    fallback_count = 0

    phases_seen: list[str] = []
    lifecycle_events: dict[str, Any] = {
        "phases_seen": phases_seen,
        "engage_time_s": None,
        "ramp_begin_s": None,
        "zero_confirmed_s": None,
        "base_settled_s": None,
        "trip_time_s": None,
        "stop_time_s": None,
        "trip_count": 0,
        "uses_6phase_lifecycle": False,
    }
    final_settlement_witness: SettlementWitness | None = None
    settlement_belief: BeliefSnapshot | None = None

    final_stop_status: StoppingStatus = "incomplete"
    final_stop_reason = "loop_not_started"
    tick_index = 0
    wall_t0 = time.perf_counter()

    while True:
        raw_events = plant.observe()
        new_events = ledger.ingest(raw_events, state.now_s)

        t0 = time.perf_counter()
        action = controller.step(state, new_events, ledger)
        tick_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(tick_ms)
        now_t = float(state.now_s)
        applied_powers.append((now_t, float(state.last_applied_power_w)))
        branch_powers.append((now_t, float(state.power_a_w), float(state.power_b_w)))

        phase = str(getattr(action, "lifecycle_phase", "PRE_ENGAGE"))
        if not phases_seen or phases_seen[-1] != phase:
            phases_seen.append(phase)
        if phase == "ACTIVE_CONTINUOUS_HEATING" and lifecycle_events["engage_time_s"] is None:
            lifecycle_events["engage_time_s"] = now_t
        elif phase == "TERMINAL_RAMP_DOWN":
            lifecycle_events["uses_6phase_lifecycle"] = True
            if lifecycle_events["ramp_begin_s"] is None:
                lifecycle_events["ramp_begin_s"] = now_t
        elif phase == "ZERO_LOAD_COOLDOWN_SETTLE":
            lifecycle_events["uses_6phase_lifecycle"] = True
            if lifecycle_events["zero_confirmed_s"] is None:
                lifecycle_events["zero_confirmed_s"] = now_t
        elif phase in ("BASE_SETTLED", "RUN_COMPLETE"):
            lifecycle_events["uses_6phase_lifecycle"] = True
            if phase == "BASE_SETTLED" and lifecycle_events["base_settled_s"] is None:
                lifecycle_events["base_settled_s"] = now_t
                settlement_belief = controller.belief()
        if str(getattr(action, "actuator_mode", "TRACK")) == "TRIP":
            lifecycle_events["trip_count"] = int(lifecycle_events["trip_count"]) + 1
            if lifecycle_events["trip_time_s"] is None:
                lifecycle_events["trip_time_s"] = now_t
        if (
            str(getattr(action, "menu_id", "")) == "external_status_inhibit"
            or "external_status_inhibit" in str(getattr(action, "reason", ""))
        ):
            lifecycle_events["external_inhibit_count"] = (
                int(lifecycle_events.get("external_inhibit_count", 0)) + 1
            )
            if "EXTERNAL_STATUS_INHIBIT" not in lifecycle_events["phases_seen"]:
                lifecycle_events["phases_seen"].append("EXTERNAL_STATUS_INHIBIT")
        sw = getattr(action, "settlement_witness", None)
        if sw is not None:
            final_settlement_witness = sw
            lifecycle_events["uses_6phase_lifecycle"] = True

        controller_wall_deadline_exceeded = bool(tick_ms > effective_deadline_ms)
        if controller_wall_deadline_exceeded:
            deadline_miss_count += 1
        if action.fallback_used:
            fallback_count += 1

        if checkpoint_stride_s > 0.0 and state.now_s >= next_checkpoint_s - 1e-9:
            belief_checkpoints.append((float(state.now_s), controller.belief()))
            next_checkpoint_s = state.now_s + checkpoint_stride_s

        stop_dec = action.stopping_decision
        stop_status: StoppingStatus = stop_dec.status if stop_dec is not None else "continue"
        stop_reason = stop_dec.reason if stop_dec is not None else action.reason

        if record_trace:
            last_dr = getattr(controller, "last_decision_record", None)
            raw_cw = (
                copy.deepcopy(last_dr.get("clock_witness"))
                if isinstance(last_dr, dict) and isinstance(last_dr.get("clock_witness"), dict)
                else None
            )
            trace_entry: dict[str, Any] = {
                "tick_index": tick_index,
                "now_s": float(state.now_s),
                "state": serialize_plant_state(state),
                "raw_events": [serialize_input_event(ev) for ev in raw_events],
                "new_event_count": len(new_events),
                "ledger_unique_count": ledger.unique_count,
                "ledger_duplicate_count": ledger.duplicate_count,
                "ledger_prefix_schema_version": 2,
                "action": serialize_control_action(action),
                "tick_ms": float(tick_ms),
                "external_deadline_ms": float(effective_deadline_ms),
                "controller_wall_deadline_exceeded": controller_wall_deadline_exceeded,
                "deadline_fallback_triggered": (
                    bool(raw_cw["deadline_fallback_triggered"])
                    if raw_cw is not None
                    else bool(action.fallback_used)
                ),
                "deferred_for_budget": (
                    bool(raw_cw["deferred_for_budget"]) if raw_cw is not None else False
                ),
            }
            if trace_run_id is not None:
                trace_entry["run_id"] = trace_run_id
                trace_entry["ramp_veto_count"] = getattr(controller, "_ramp_veto_count", 0)
                if isinstance(_est0, SequentialBayesianEstimator):
                    target = getattr(controller, "_confirmation_window_target_s", None)
                    trace_entry["estimator_window_target_s"] = _est0._target_window_s if target is None else target
            if raw_cw is not None:
                trace_entry["clock_witness"] = raw_cw
            if tick_index == 0 and _trace_meta is not None:
                trace_entry["trace_metadata"] = copy.deepcopy(_trace_meta)
            trace.append(trace_entry)

        tick_index += 1

        if stop_status != "continue":
            final_stop_status = stop_status
            final_stop_reason = stop_reason
            lifecycle_events["stop_time_s"] = float(state.now_s)
            break

        if state.done or state.now_s >= config.max_horizon_s - 1e-9:
            final_stop_status = "incomplete"
            final_stop_reason = f"horizon_reached:{stop_reason}"
            lifecycle_events["stop_time_s"] = float(state.now_s)
            break

        state = plant.advance(
            action.power_w,
            dt_s=config.dt_control_s,
            actuator_mode=action.actuator_mode,
        )

    wall_time_s = time.perf_counter() - wall_t0

    # STRICT ANTI-LEAKAGE BOUNDARY:
    # Truth is requested ONLY AFTER the closed-loop simulation has completely terminated.
    if before_truth is not None:
        before_truth()
    truth = (
        plant.truth_for_evaluator()
        if t_grid_k is None
        else plant.truth_for_evaluator(t_grid_k=eval_grid)
    )
    final_belief = controller.belief()
    est_obj = getattr(controller, "estimator", getattr(controller, "_estimator", None))
    post_cov = getattr(est_obj, "posterior_cov", None) if est_obj is not None else None
    est_windows = getattr(est_obj, "windows", None) if est_obj is not None else None
    est_noise = getattr(est_obj, "noise", None) if est_obj is not None else None
    ctrl_planner_cfg = getattr(controller, "_planner_cfg", getattr(controller, "planner_cfg", None))

    method_name = str(getattr(controller, "name", controller.__class__.__name__))
    effective_profile = resolve_controller_protocol_profile(
        controller,
        method_name,
        required_protocol_profile=required_protocol_profile,
    )
    outcome = evaluate_belief_against_truth(
        scenario=scenario,
        config=config,
        method=method_name,
        stopping_status=final_stop_status,
        stopping_reason=final_stop_reason,
        total_time_s=float(state.now_s),
        belief=final_belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=latencies_ms,
        deadline_miss_count=deadline_miss_count,
        fallback_count=fallback_count,
        wall_time_s=wall_time_s,
        decision_period_s=_infer_controller_replan_period_s(controller),
        belief_checkpoints=belief_checkpoints,
        posterior_cov=post_cov if isinstance(post_cov, np.ndarray) else None,
        applied_powers=applied_powers,
        windows=est_windows,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        settlement_witness=final_settlement_witness,
        required_protocol_profile=effective_profile,
        planner_config=ctrl_planner_cfg,
        noise_config=est_noise if isinstance(est_noise, NoiseModelConfig) else None,
        settlement_belief=settlement_belief,
        enforce_no_flat_plateau=bool(effective_profile in CONTINUOUS_PROTOCOL_PROFILES),
    )
    return outcome, trace, ledger, truth, latencies_ms, wall_time_s


def run_closed_loop(
    scenario: BenchmarkScenario,
    config: PlantConfig,
    controller: ControllerProtocol,
    *,
    record_trace: bool = False,
    deadline_ms: float | None = None,
    checkpoint_stride_s: float = ERROR_VS_TIME_STRIDE_S,
    required_protocol_profile: str | None = None,
    t_grid_k: Sequence[float] | None = None,
) -> tuple[BenchmarkOutcome, list[dict[str, Any]]]:
    """Run a strict anti-leakage 5 Hz closed-loop simulation and evaluate against hidden truth."""
    outcome, trace, _, _, _, _ = _execute_closed_loop_core(
        scenario,
        config,
        controller,
        record_trace=record_trace,
        deadline_ms=deadline_ms,
        checkpoint_stride_s=checkpoint_stride_s,
        required_protocol_profile=required_protocol_profile,
        t_grid_k=t_grid_k,
    )
    return outcome, trace


def run_closed_loop_with_oracle_bound(
    scenario: BenchmarkScenario,
    config: PlantConfig,
    controller: ControllerProtocol,
    *,
    record_trace: bool = False,
    deadline_ms: float | None = None,
    checkpoint_stride_s: float = ERROR_VS_TIME_STRIDE_S,
    required_protocol_profile: str | None = None,
    t_grid_k: Sequence[float] | None = None,
) -> tuple[BenchmarkOutcome, BenchmarkOutcome, list[dict[str, Any]]]:
    """Run closed-loop simulation AND compute post-hoc evaluator-only `oracle_known_assembly` bound."""
    outcome, trace, ledger, truth, latencies_ms, wall_time_s = _execute_closed_loop_core(
        scenario,
        config,
        controller,
        record_trace=record_trace,
        deadline_ms=deadline_ms,
        checkpoint_stride_s=checkpoint_stride_s,
        required_protocol_profile=required_protocol_profile,
        t_grid_k=t_grid_k,
    )
    oracle_outcome = evaluate_oracle_known_assembly(
        scenario=scenario,
        config=config,
        ledger=ledger,
        truth=truth,
        total_time_s=outcome.total_time_s,
        wall_time_s=wall_time_s,
        latencies_ms=latencies_ms,
    )
    return outcome, oracle_outcome, trace


def evaluate_oracle_known_assembly(
    *,
    scenario: BenchmarkScenario,
    config: PlantConfig,
    ledger: ObservationLedger,
    truth: TruthReference,
    total_time_s: float,
    wall_time_s: float = 0.0,
    latencies_ms: list[float] | None = None,
) -> BenchmarkOutcome:
    """Evaluator-only diagnostic upper bound (`oracle_known_assembly`).

    Strictly confined to the independent evaluator AFTER a closed-loop run completes.
    Pins assembly nuisance parameters (`background_b0_w`, `rad_eps_a`, `cp_scale_delta`,
    `contact_lag_tau_s`) to exact hidden truth (`sd = 1e-6`) and runs offline
    `batch_map_laplace` on the exact same recorded `ObservationLedger` to quantify the
    maximum theoretical gain if assembly properties were known perfectly.
    NEVER exposed to any working planner or controller!
    """
    t0 = time.perf_counter()
    rad_eps_a_true = 4.0e-3  # sum(_RAD_EPS_A_M2) in CoupledCryoPlant
    cp_scale_true = max(float(truth.cp_scale_true), 0.2)
    base_ap = config.assembly_prior
    s2_mass_true = (
        float(scenario.stage2_mass_cu_kg_override)
        if scenario.stage2_mass_cu_kg_override is not None
        else float(config.nominal_stage2_mass_cu_kg) * cp_scale_true
    )

    oracle_spec = AssemblyPriorSpec(
        origin="evaluator_only_oracle_diagnostic",
        cu_cp_scale_mean=cp_scale_true,
        cu_cp_scale_sd=1e-4,
        cu_k_scale_mean=1.0,
        cu_k_scale_sd=1e-4,
        cu_rrr_mean=100.0,
        cu_rrr_sd=1e-2,
        contact_g20_w_per_k_mean=max(float(truth.contact_g20_w_per_k), 0.05),
        contact_g20_log_sd=1e-4,
        contact_exp_mean=0.35,
        contact_exp_sd=1e-4,
        heater_contact_w_per_k_mean=max(float(truth.heater_contact_w_per_k), 0.05),
        heater_contact_log_sd=1e-4,
        fixture_mass_cu_kg_mean=float(config.nominal_fixture_mass_cu_kg),
        fixture_weighing_sd_kg=1e-5,
        stage2_mass_cu_kg_mean=s2_mass_true,
        stage2_mass_cu_kg_sd=1e-5,
        background_b0_w_mean=float(scenario.background_b0_w),
        background_b0_w_sd=1e-5,
        bg_fix_frac_mean=float(getattr(scenario, "background_fix_frac", 0.45)),
        bg_fix_frac_sd=1e-4,
        rad_eps_a_m2_mean=rad_eps_a_true,
        rad_eps_a_log_sd=1e-4,
        power_gain_mean=float(getattr(scenario, "power_gain_true", 1.0)),
        power_gain_sd=1e-5,
        initial_heater_temp_sd_k=1e-3,
        q2_prior_rel_sd=base_ap.q2_prior_rel_sd,
        q2_prior_floor_w=base_ap.q2_prior_floor_w,
        q2_corr_length_log_t=base_ap.q2_corr_length_log_t,
    )
    oracle_prior = build_prior_from_assembly(
        oracle_spec,
        t_grid_k=truth.t_grid_k,
    )
    noise = NoiseModelConfig(target_window_span_k=config.target_resolution_k)
    map_res = batch_map_laplace(
        ledger,
        config,
        prior=oracle_prior,
        noise=noise,
        now_s=total_time_s,
    )
    oracle_wall = wall_time_s + (time.perf_counter() - t0)
    snap = map_res.snapshot
    max_sd = max(snap.q2_sd_w) if snap.q2_sd_w else math.inf
    vis_frac = (
        sum(1 for v in snap.visited_mask if v) / max(len(snap.visited_mask), 1)
        if snap.visited_mask
        else 0.0
    )
    stop_st: StoppingStatus = (
        "target_reached"
        if (vis_frac >= 0.90 and max_sd <= config.target_sd_w and not snap.miscalibration_flag)
        else "incomplete"
    )
    outcome = evaluate_belief_against_truth(
        scenario=scenario,
        config=config,
        method="oracle_known_assembly",
        stopping_status=stop_st,
        stopping_reason="evaluator_only_oracle_known_assembly_diagnostic",
        total_time_s=total_time_s,
        belief=snap,
        truth=truth,
        ledger=ledger,
        latencies_ms=latencies_ms or [0.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=oracle_wall,
        decision_period_s=None,
        posterior_cov=map_res.cov,
    )
    outcome.extra["evaluator_only_diagnostic"] = True
    outcome.extra["oracle_note"] = (
        "Diagnostic upper bound only: assembly parameters pinned to hidden truth post-hoc "
        "inside the independent evaluator; NEVER accessible to any online controller."
    )
    return outcome


def run_gauge_shift_counterexample(
    config: PlantConfig | None = None,
    *,
    shift_w: float = 0.50,
    short_horizon_s: float = 120.0,
    long_horizon_s: float = 360.0,
) -> dict[str, Any]:
    """Demonstrate Q2 + Delta / B0 + Delta gauge invariance: extra waiting cannot certify absolute Q2.

    Constructs a paired synthetic twin where both true Q2(T) and parasitic background B0 are
    shifted by the exact same constant `shift_w` [W] so net cooling `N(T) = Q2(T) - B_total`
    is identical. Shows quantitatively that:
      - Observed calorimeter stream `y = P_h - dH/dt = N(T)` is indistinguishable across twins,
      - Extending waiting time (`long_horizon_s` vs `short_horizon_s`) shrinks `N` uncertainty
        but CANNOT eliminate the `shift_w` bias in absolute `Q2` without an independent anchor!
    """
    cfg_base = config if config is not None else PlantConfig()
    # Analytical + exact M2 linear-Gaussian batch-MAP verification on paired gauge-shifted observations
    prior = build_default_prior()
    n_q2 = prior.n_knots
    q2_base = np.asarray(prior.mean[:n_q2], dtype=np.float64)
    b0_base = float(prior.mean[n_q2])

    # Pair A (unshifted) vs Pair B (common gauge shift +shift_w on BOTH Q2 and B0)
    q2_true_a = q2_base.copy()
    b0_true_a = b0_base
    q2_true_b = q2_base + float(shift_w)
    b0_true_b = b0_base + float(shift_w)

    # Identical net cooling N(T) = Q2(T) - B0 for both A and B!
    n_true_a = q2_true_a - b0_true_a
    n_true_b = q2_true_b - b0_true_b
    max_net_diff_w = float(np.max(np.abs(n_true_b - n_true_a)))

    # Posterior under short vs long observation durations (e.g. 20 vs 60 identical-cadence windows)
    # Measurement equation y_k = phi(T_k)^T Q2 - 1 * B0 + eps_k (sigma = 0.05 W)
    # Wait longer -> 3x more observations across the same domain -> N variance shrinks by ~3x,
    # yet the gauge direction v = [1,...,1, 1]^T lies in the exact nullspace of H = [phi, -1]!
    sigma_y = 0.05
    prior_cov_sub = prior.cov[: n_q2 + 1, : n_q2 + 1]
    prior_prec_sub = np.linalg.inv(prior_cov_sub)
    prior_mu_sub = prior.mean[: n_q2 + 1]

    def _solve_duration(horizon_s: float) -> dict[str, float]:
        n_windows = max(n_q2, round(horizon_s / 10.0))
        h_rows: list[np.ndarray] = []
        y_vals: list[float] = []
        for idx in range(n_windows):
            k = idx % n_q2
            row = np.zeros(n_q2 + 1, dtype=np.float64)
            row[k] = 1.0
            row[n_q2] = -1.0
            h_rows.append(row)
            # Observed net cooling N is IDENTICAL for Twin A and Twin B!
            y_vals.append(float(n_true_a[k]))
        h_mat = np.vstack(h_rows)
        y_vec = np.asarray(y_vals, dtype=np.float64)
        inv_r = 1.0 / (sigma_y * sigma_y)
        post_prec = prior_prec_sub + inv_r * (h_mat.T @ h_mat)
        post_cov = np.linalg.inv(post_prec)
        rhs = prior_prec_sub @ prior_mu_sub + inv_r * (h_mat.T @ y_vec)
        post_mean = post_cov @ rhs

        q2_est = post_mean[:n_q2]
        b0_est = float(post_mean[n_q2])
        n_est = q2_est - b0_est
        # Posterior SD of N(T) vs Q2(T)
        g_net = np.hstack([np.eye(n_q2), -np.ones((n_q2, 1))])
        cov_net = g_net @ post_cov @ g_net.T
        sd_net = np.sqrt(np.maximum(np.diag(cov_net), 0.0))
        sd_q2 = np.sqrt(np.maximum(np.diag(post_cov[:n_q2, :n_q2]), 0.0))
        return {
            "horizon_s": float(horizon_s),
            "n_windows": int(n_windows),
            "net_rmse_twin_a_w": float(np.sqrt(np.mean((n_est - n_true_a) ** 2))),
            "net_rmse_twin_b_w": float(np.sqrt(np.mean((n_est - n_true_b) ** 2))),
            "net_mean_sd_w": float(np.mean(sd_net)),
            "q2_rmse_twin_a_w": float(np.sqrt(np.mean((q2_est - q2_true_a) ** 2))),
            "q2_rmse_twin_b_w": float(np.sqrt(np.mean((q2_est - q2_true_b) ** 2))),
            "q2_mean_bias_twin_b_w": float(np.mean(q2_est - q2_true_b)),
            "q2_mean_sd_w": float(np.mean(sd_q2)),
            "b0_prior_sd_w": float(math.sqrt(prior_cov_sub[n_q2, n_q2])),
            "b0_post_sd_w": float(math.sqrt(post_cov[n_q2, n_q2])),
            "q2_certified_twin_b_at_target": bool(
                float(np.max(sd_q2)) <= cfg_base.target_sd_w
                and float(np.sqrt(np.mean((q2_est - q2_true_b) ** 2))) <= 1.5 * cfg_base.target_sd_w
            ),
        }

    short_res = _solve_duration(short_horizon_s)
    long_res = _solve_duration(long_horizon_s)
    return {
        "shift_w": float(shift_w),
        "max_observable_net_diff_w": max_net_diff_w,
        "short_wait": short_res,
        "long_wait": long_res,
        "extra_wait_resolves_q2_bias": bool(
            abs(long_res["q2_mean_bias_twin_b_w"]) < 0.5 * abs(short_res["q2_mean_bias_twin_b_w"])
        ),
        "conclusion": (
            f"Common gauge shift Delta={shift_w:.2f} W on (Q2, B0) leaves observable net cooling N "
            f"strictly invariant (max |N_B - N_A| = {max_net_diff_w:.2e} W). Tripling wait time "
            f"({short_horizon_s:.0f} s -> {long_horizon_s:.0f} s) shrinks N SD "
            f"({short_res['net_mean_sd_w']:.4f} -> {long_res['net_mean_sd_w']:.4f} W), yet Q2 error "
            f"on the shifted twin remains {long_res['q2_rmse_twin_b_w']:.3f} W (prior-limited SD "
            f"{long_res['q2_mean_sd_w']:.3f} W >= B0 prior SD {long_res['b0_prior_sd_w']:.3f} W). "
            "Extra waiting CANNOT certify absolute Q2 without an independent background/zero-load anchor."
        ),
    }


def outcome_to_flat_dict(outcome: BenchmarkOutcome) -> dict[str, Any]:
    """Flatten `BenchmarkOutcome` scalar fields (without nested lists) for CSV/table export."""
    row = asdict(outcome)
    extra = row.pop("extra", {}) or {}
    row["target_sd_w"] = extra.get("target_sd_w")
    row["seed"] = extra.get("seed")
    row["is_out_of_model"] = extra.get("is_out_of_model")
    row["scenario_params_qualification"] = extra.get("scenario_params_qualification", "test_only")
    row["external_certified"] = extra.get("external_certified")
    row["dt_control_s"] = extra.get("dt_control_s")
    row["decision_period_s"] = extra.get("decision_period_s")
    row["p95_abs_err_q2_w"] = extra.get("p95_abs_err_q2_w")
    row["wall_time_s"] = extra.get("wall_time_s")
    row["real_time_factor"] = extra.get("real_time_factor")
    row["total_ticks"] = extra.get("total_ticks")
    row["raw_min_t2_k"] = extra.get("raw_min_t2_k")
    row["sim_min_t2_k"] = extra.get("sim_min_t2_k")
    row["obs_min_t2_k"] = extra.get("obs_min_t2_k")
    row["min_t2_k"] = extra.get("min_t2_k")
    row["max_t2_k"] = extra.get("max_t2_k")
    row["t_min_initial_k"] = extra.get("t_min_initial_k")
    row["t_min_initial_sd_k"] = extra.get("t_min_initial_sd_k")
    row["settlement_status"] = extra.get("settlement_status")
    row["higher_base_censored"] = extra.get("higher_base_censored")
    sw_rng = extra.get("sealed_window_support_range_k")
    row["sealed_window_min_k"] = sw_rng[0] if isinstance(sw_rng, list) and len(sw_rng) == 2 else None
    row["sealed_window_max_k"] = sw_rng[1] if isinstance(sw_rng, list) and len(sw_rng) == 2 else None
    ct_rng = extra.get("cold_tail_support_range_k")
    row["cold_tail_min_k"] = ct_rng[0] if isinstance(ct_rng, list) and len(ct_rng) == 2 else None
    row["cold_tail_max_k"] = ct_rng[1] if isinstance(ct_rng, list) and len(ct_rng) == 2 else None
    pa = extra.get("protocol_adherence") or {}
    row["protocol_adherence_passed"] = pa.get("passed")
    row["cold_end_physically_reached"] = extra.get("cold_end_physically_reached")
    row["cold_end_q2_recovered"] = extra.get("cold_end_q2_recovered")
    row["cold_end_covered"] = extra.get("cold_end_covered")
    row["warm_end_covered"] = extra.get("warm_end_covered")
    row["q2_recovered_frac"] = extra.get("q2_recovered_frac")
    row["obs_domain_coverage_frac"] = extra.get("obs_domain_coverage_frac")
    row["belief_visited_domain_coverage_frac"] = extra.get("belief_visited_domain_coverage_frac")
    row["belief_visited_max_interior_gap_k"] = extra.get("belief_visited_max_interior_gap_k")
    row["q2_recovered_domain_coverage_frac"] = extra.get("q2_recovered_domain_coverage_frac")
    row["q2_recovered_linear_cov_frac"] = extra.get("q2_recovered_linear_cov_frac")
    row["q2_recovered_log_cov_frac"] = extra.get("q2_recovered_log_cov_frac")
    row["q2_recovered_max_interior_gap_k"] = extra.get("q2_recovered_max_interior_gap_k")
    q2_rng = extra.get("q2_recovered_range_k")
    row["q2_recovered_min_k"] = q2_rng[0] if isinstance(q2_rng, list) and len(q2_rng) == 2 else None
    row["q2_recovered_max_k"] = q2_rng[1] if isinstance(q2_rng, list) and len(q2_rng) == 2 else None
    row["linear_domain_coverage_frac"] = extra.get("linear_domain_coverage_frac")
    row["log_domain_coverage_frac"] = extra.get("log_domain_coverage_frac")
    row["miscalibration_flag"] = extra.get("miscalibration_flag")
    row["covariance_inflated"] = extra.get("covariance_inflated")
    row["nis_chi2"] = extra.get("nis_chi2")
    row["background_err_w"] = extra.get("background_err_w")
    row["qc_final_err_w"] = extra.get("qc_final_err_w")
    reg = extra.get("regime_split") or {}
    row["rmse_vs_path_q2_w"] = reg.get("rmse_vs_path_q2_w")
    row["bias_vs_path_q2_w"] = reg.get("bias_vs_path_q2_w")
    row["physical_regime_departure_rms_w"] = reg.get("physical_regime_departure_rms_w")
    row["physical_regime_departure_max_w"] = reg.get("physical_regime_departure_max_w")
    cont = extra.get("continuity_audit") or {}
    row["strictly_continuous_positive"] = cont.get("strictly_continuous_positive")
    row["zero_drop_count"] = cont.get("zero_drop_count")
    row["abrupt_step_count"] = cont.get("abrupt_step_count")
    row["max_abs_slew_w_per_s"] = cont.get("max_abs_slew_w_per_s")
    row["stopping_reason"] = extra.get("stopping_reason")
    cert_fail = extra.get("certification_failures", [])
    row["certification_failures"] = ";".join(cert_fail) if isinstance(cert_fail, list) else str(cert_fail)
    return row


__all__ = [
    "ACHIEVABILITY_BANDS_K",
    "CONTINUOUS_PROTOCOL_PROFILES",
    "DEFAULT_BASIS_KIND",
    "DEFAULT_DEADLINE_MS",
    "ERROR_VS_TIME_STRIDE_S",
    "EXT_CERT_MAX_RMSE_MULT",
    "EXT_CERT_MIN_CONTINUOUS_COV_FRAC",
    "EXT_CERT_MIN_COV90_POINTWISE",
    "EXT_CERT_MIN_LEDGER_T2_SAMPLES",
    "Z_68",
    "Z_90",
    "compute_achievability_map",
    "compute_continuous_domain_coverage",
    "compute_knot_mask_continuous_coverage",
    "compute_prior_spec_digest",
    "compute_provenance_digests",
    "compute_schur_conditional_sd_gain_mw",
    "evaluate_belief_against_truth",
    "evaluate_oracle_known_assembly",
    "evaluate_release_against_truth",
    "extract_assembly_parameter_summary",
    "outcome_to_flat_dict",
    "project_belief_to_diagnostic_grid",
    "resolve_controller_protocol_profile",
    "run_closed_loop",
    "run_closed_loop_with_oracle_bound",
    "run_gauge_shift_counterexample",
    "run_terminal_stationary_shelves_post_freeze",
    "serialize_control_action",
    "serialize_input_event",
    "serialize_plant_state",
    "validate_settlement_witness",
    "verify_belief_provenance",
    "verify_closed_loop_decisions_by_replay",
    "verify_release_by_replay",
]
