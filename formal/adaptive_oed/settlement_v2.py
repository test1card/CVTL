"""Offline R4 sequential settlement v2.6.

The three post-OFF looks use causal conversion times, an OU/white noise passport,
a harmonic GM bound, and a late-warming shape guard. Drift, conditional
equilibrium proximity, and absolute initial-minimum uncertainty are reported
separately. Bound B uses the discrete two-pole response on the actual timestamps.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import numpy as np

from formal.adaptive_oed.contracts import (
    DEFAULT_OFF_READBACK_TOL_W,
    DEFAULT_SIM_ZERO_POWER_TOL_W,
    BeliefSnapshot,
    ControlAction,
    ControllerProtocol,
    DualBranchOffWitness,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
    StoppingDecision,
    _observation_channel,
    check_claim_eligibility,
    validate_external_actuator_permission,
    verify_dual_branch_off,
)
from formal.adaptive_oed.rmax_blackman import DEFAULT_PROTOCOL, rmax_protocol_manifest

SIGMA_SB = 5.670374419e-8
R4_SAMPLE_INTERVAL_S = 0.125
R4_HORIZON_S = 7200.0
_R4_LOOK_TIME_TOL_S = 1e-5
# Keep exact clock replay bounded even for a supplied, nonstandard simulator step.
_R4_MAX_REPLAY_TICKS = 1_000_000
_R4_SAMPLE_GRID_TOL_S = 1e-8
_R4_TEMPERATURE_MAX_GAP_S = 2.0
_R4_TEMPERATURE_MIN_COVERAGE = 0.80
_R4_ENV_AVERAGE_WINDOW_S = 60.0

# Phi^{-1}(1 - 0.049 / 3) = 2.1361563963... (reserves alpha_init = 0.001, splits 0.049 over 3 looks)
Z_SEQ_R4_3LOOKS = 2.1361563963421863

# Causal event sample: either (sample_time_s, value) for synthetic tests with zero delay,
# or (sample_time_s, available_time_s, value[, conversion_id[, aperture_s]]) for exact causal replay.
CausalSample = tuple[float | None, ...]
TailEnvelopeClass = Literal["single_exp", "cascade_monotone", "cascade_cone"]
TAIL_ENVELOPE_CLASSES = ("single_exp", "cascade_monotone", "cascade_cone")
DEFAULT_TAIL_ENVELOPE_CLASS: TailEnvelopeClass = "cascade_cone"
R4_TAIL_ENVELOPE_RULE_ID = "positive_free_tail_v2"
R4_TAIL_ORIGIN_RULE = "first_confirmed_dual_off"


@dataclass(frozen=True)
class SequentialSettlementConfig:
    """Conservative R4 v2.6 passport for open qualification."""

    # Sequential look schedule after first causally confirmed dual-branch OFF (t_off)
    look_times_s: tuple[float, ...] = (3200.0, 3400.0, 3600.0)
    ols_window_s: float = 2400.0
    drift_unit_s: float = 300.0
    drift_tol_k: float = 0.005

    # Conservative synthetic noise & GM ripple passport (Astra #34/#38/#42; ZERO oracle leakage)
    sigma_ou_k: float = 0.007
    ou_tau_s: float = 20.0
    sigma_white_k: float = 0.003
    gm_a_sum_k: float = 0.035
    gm_band_hz: tuple[float, float] = (0.95, 1.25)
    gm_harmonics: tuple[int, ...] = (1, 2, 3)

    # Alpha spending: 0.001 reserved for initial OU transient b_init, 0.049 across K looks
    alpha_total: float = 0.05
    alpha_init_reserve: float = 0.001
    z_seq: float = Z_SEQ_R4_3LOOKS
    b_init_sigma_mult: float = 6.0
    b_init_floor_k: float = 1e-8  # 1e-5 mK safety floor (Astra #42 §2.2)

    # Shape applicability / late-disturbance guard on the trailing half-window.
    shape_sub_window_s: float = 1200.0
    shape_warm_se_mult: float = 0.5
    shape_accel_se_mult: float = 1.0
    shape_sign_gate_se_mult: float = 1.0

    # Mandatory trailing 300 s two-block compatibility check (Lean FastClosedLoop.lean)
    two_block_s: float = 300.0
    two_block_tol_k: float = 0.005
    min_samples_per_block: int = 10
    env_stale_limit_s: float = 60.0

    # Cold-base domain limits (rejects flat 90 K or uncooled fixture states fail-closed)
    cold_base_min_k: float = 2.0
    cold_base_max_k: float = 10.0
    cold_fixture_max_k: float = 15.0

    # Causal equilibrium-proximity passport bounds (pure prior/passport, ZERO truth leakage)
    tau_min_t1_s: float = 300.0
    tau_max_t1_s: float = 900.0
    tau_min_scr_s: float = 600.0
    tau_max_scr_s: float = 1200.0
    tau_max_t2_s: float = 1200.0
    tau_max_t2_strict_s: float = 1500.0
    # For the stated class, supply independent bounds on the residual drift,
    # point value and trailing mean. A missing budget leaves proximity unresolved.
    tail_envelope_class: TailEnvelopeClass = DEFAULT_TAIL_ENVELOPE_CLASS
    tail_remainder_bounds_k: tuple[float, float, float] | None = None
    # Per-witness origin, excluded from the protocol passport.
    tail_origin_s: float | None = None
    k_t1_upper_w_per_k: float = 0.025  # covers stress_07 (0.018 W/K) with margin
    rad_eps_a_fallback_upper_m2: float = 0.016
    cold_slope_curvature_factor: float = 0.75
    cold_slope_floor_w_per_k: float = 0.50

    eq_tol_primary_k: float = 0.005
    # Absolute T_min_initial metrological uncertainty (includes sensor calibration/offset)
    sensor_offset_u95_k: float = 0.025
    abs_t_min_tol_k: float = 0.005


def r4_drift_budget_k(
    cfg: SequentialSettlementConfig, *, d_hat_full_k: float, se_full_k: float,
    b_gm_k: float, b_init_k: float, b_shape_k: float,
) -> tuple[float, float]:
    """Return the base and shape-guarded drift budgets for the R4 look."""
    base = abs(d_hat_full_k) + cfg.z_seq * se_full_k + b_gm_k + b_init_k
    return base, base + b_shape_k


def r4_bound_k(rho: float, drift: float, b_d: float, b_i: float) -> float:
    """Apply the independent remainder budgets to one tail functional."""
    if not (math.isfinite(rho) and rho > 0 and all(map(_valid_tail_origin, (drift, b_d, b_i)))):
        return math.inf
    return rho * (drift + b_d) + b_i


def r4_proximity_verified(bound_k: float, tol_k: float) -> bool:
    return math.isfinite(bound_k) and 0 <= bound_k <= tol_k


@dataclass(frozen=True)
class GmBandBoundResult:
    """Certified frequency-robust upper bound on GM ripple leakage into an OLS functional."""

    b_gm_total_k: float
    b_gm_fixed_1p2_k: float
    per_harmonic_ub_k: dict[int, float]
    per_harmonic_peak_hz: dict[int, float]
    per_harmonic_fixed_1p2_k: dict[int, float]
    b_gm_h12_only_k: float
    method: str


@dataclass(frozen=True)
class EquilibriumBoundResult:
    """Causal upper bounds on remaining distance to stationary equilibrium (exact discrete timestamp weights)."""

    channels_complete: bool
    missing_channels: tuple[str, ...]
    tail_envelope_class: TailEnvelopeClass
    tail_origin_s: float | None
    off_tick_idx: int | None
    tail_remainder_bounds_k: tuple[float, float, float] | None
    rho_disc_t2_1200: float
    rho_disc_t2_1500: float
    rho_mean600_t2_1200: float
    r_eq_upper_t2_1200_k: float
    r_eq_upper_t2_1500_k: float
    r_eq_upper_t2_mean600_1200_k: float
    r_eq_upper_phys_total_k: float | None
    r_eq_upper_phys_rad_k: float | None
    r_eq_upper_phys_t1_k: float | None
    r_eq_upper_phys_fix_k: float | None
    r_eq_upper_combined_k: float | None
    cascade_coeff_max: float | None
    cascade_worst_tau_pair_s: tuple[float, float] | None
    s_cold_lower_w_per_k: float
    eps_a_upper_m2: float
    scr_slope_upper_k_per_s: float | None
    t1_slope_upper_k_per_s: float | None
    tf_top_tail_k: float | None
    dt_scr_rem_upper_k: float | None
    dt_t1_rem_upper_k: float | None
    eq_verified_by_tol: dict[str, dict[str, bool]]
    reason: str


@dataclass(frozen=True)
class SequentialLookResult:
    """Full auditable record for one scheduled sequential look s_k."""

    look_index: int
    scheduled_s_k: float
    actual_elapsed_s: float
    eval_time_s: float
    eval_tick_idx: int | None
    status: Literal[
        "passed", "failed", "insufficient_data", "unresolved_missing_channels", "unresolved_tail_envelope", "skipped",
    ]
    schedule_ok: bool
    cold_domain_ok: bool
    channels_complete: bool
    n_samples_ols: int
    ols_span_s: float
    max_gap_ols_s: float

    # Statistical drift components (all in K per 300 s)
    d_hat_full_k: float | None
    se_full_k: float | None
    b_gm_k: float | None
    b_gm_fixed_1p2_k: float | None
    b_gm_h12_only_k: float | None
    b_init_k: float | None
    d_hat_sub_k: float | None
    se_sub_k: float | None
    se_diff_sub_full_k: float | None
    b_shape_k: float | None
    shape_sign_ok: bool
    u_seq_base_k: float | None
    u_seq_guarded_k: float | None

    # Mandatory trailing 300 s two-block compatibility check
    two_block_diff_k: float | None
    two_block_abs_k: float | None
    two_block_ok: bool
    t_min_est_k: float | None
    t_min_stat_sd_k: float | None
    t_min_abs_u95_k: float | None

    # Explicitly separated verdicts (Astra #42 §4 + Astra #44 §C + Phase2.md:78-99)
    drift_verified_5mK: bool
    equilibrium_proximity_verified_5mK: bool
    equilibrium_proximity_verified_10mK: bool
    equilibrium_proximity_verified_15mK: bool
    combined_max_ab_verified_10mK: bool
    combined_max_ab_verified_15mK: bool
    t_min_initial_uncertainty_verified: bool
    settled_accepted: bool
    eq_bounds: EquilibriumBoundResult | None
    reason: str
    t2_post_off_sample_times_s: tuple[float, ...] = ()
    off_time_s: float | None = None
    off_tick_idx: int | None = None
    proximity_verified: bool = False


class _ConflictingConversion(ValueError):
    """Two causally visible versions of a relevant conversion disagree."""


def _extract_causal_dedup_sorted(
    samples: Sequence[CausalSample],
    *,
    t_now_s: float,
    t_min_sample_s: float = -math.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter strictly by causal availability (`available_time_s <= t_now_s`), deduplicate, and sort by `sample_time_s`.

    Supports both:
      - 2-tuples `(sample_time_s, value)` (treated as `available_time_s = sample_time_s`), and
      - 3/4/5-tuples `(sample_time_s, available_time_s, value[, conversion_id[, aperture_s]])`.
    """
    seen_ids: dict[int, tuple[bool, tuple[str, ...] | None]] = {}
    rows: list[tuple[float, float, tuple[str, str, str] | None]] = []
    t_lim = float(t_now_s)
    t_lo = float(t_min_sample_s) - 1e-9
    for rec in samples:
        n_el = len(rec)
        if n_el < 2:
            continue
        try:
            ta = float(rec[0 if n_el == 2 else 1])
            cid = int(rec[3]) if n_el >= 4 and rec[3] is not None else None
        except (TypeError, ValueError, OverflowError):
            continue
        # A future version cannot invalidate the historical look.
        if not math.isfinite(ta) or ta > t_lim:
            continue
        try:
            ts = ta if n_el == 2 else float(rec[0])
        except (TypeError, ValueError, OverflowError):
            ts = math.nan  # A visible record still participates in the ID check.
        in_window = t_lo <= ts <= t_lim and math.isfinite(ts)
        try:
            v = float(rec[1 if n_el == 2 else 2])
            aperture = float(rec[4]) if n_el >= 5 else 0.0
            payload = (ta.hex(), v.hex(), aperture.hex())
        except (TypeError, ValueError, OverflowError):
            # Keep the malformed version in the identity check, but not as a sample.
            v, payload = math.nan, None
        if cid is not None:
            current = (in_window, (ts.hex(), *payload) if payload is not None else None)
            previous = seen_ids.get(cid)
            if previous is not None and (in_window or previous[0]) and (
                previous != current or payload is None
            ):
                raise _ConflictingConversion("CONFLICTING_CONVERSION")
            seen_ids.setdefault(cid, current)
        if in_window:
            rows.append((ts, v, payload))

    # An ambiguous physical sample time also blocks qualification when legacy
    # callers provide no conversion ID. Exact repetitions stay idempotent.
    rows.sort(key=lambda row: row[0])
    ts_out: list[float] = []
    vs_out: list[float] = []
    previous_time = -math.inf
    previous_payload = None
    for ts, v, payload in rows:
        if ts <= previous_time + 1e-12:
            if payload is None or payload != previous_payload:
                raise _ConflictingConversion("CONFLICTING_CONVERSION")
            continue
        previous_time, previous_payload = ts, payload
        if math.isfinite(v):
            ts_out.append(ts)
            vs_out.append(v)
    return np.asarray(ts_out, dtype=np.float64), np.asarray(vs_out, dtype=np.float64)


def _r4_measured_cadence_hz(times: Sequence[float] | np.ndarray) -> float | None:
    """Qualify a temperature channel's observed 8 Hz clock, permitting missing ticks."""
    ordered = np.unique(times)
    if ordered.size < 3 or not np.all(np.isfinite(ordered)):
        return None
    offsets = ordered - ordered[0]
    ticks = np.rint(offsets / R4_SAMPLE_INTERVAL_S)
    tick_steps = np.diff(ticks)
    # Ten nanoseconds accommodates binary64 clock arithmetic over 7200 s.
    # Require the typical observed interval to be one tick. A single adjacent
    # pair does not qualify a stream that otherwise samples on alternate ticks.
    if (
        np.any(np.abs(offsets - ticks * R4_SAMPLE_INTERVAL_S) > _R4_SAMPLE_GRID_TOL_S)
        or np.any(tick_steps < 1)
        or np.median(tick_steps) != 1
    ):
        return None
    return 1.0 / R4_SAMPLE_INTERVAL_S


def compute_ols_drift_weights(t: np.ndarray, drift_unit_s: float = 300.0) -> np.ndarray:
    """Compute OLS linear drift weights (positive = cooling) in K per `drift_unit_s`."""
    u = t - float(np.mean(t))
    denom = float(np.dot(u, u))
    if denom <= 1e-12:
        return np.zeros_like(t, dtype=np.float64)
    return (-float(drift_unit_s)) * u / denom


def compute_ou_white_variance(
    t: np.ndarray,
    w: np.ndarray,
    *,
    sigma_ou_k: float = 0.007,
    ou_tau_s: float = 20.0,
    sigma_white_k: float = 0.003,
) -> float:
    """Exact O(n) variance w^T C w for irregular timestamps under OU + white noise."""
    n = len(t)
    if n == 0:
        return math.inf
    if n == 1:
        return float((sigma_ou_k**2 + sigma_white_k**2) * (w[0] ** 2))
    dt = np.diff(t)
    tau = max(float(ou_tau_s), 1e-6)
    e = np.exp(-np.maximum(dt, 0.0) / tau)
    f = np.empty(n, dtype=np.float64)
    f[0] = w[0]
    for i in range(1, n):
        f[i] = w[i] + e[i - 1] * f[i - 1]
    b = np.zeros(n, dtype=np.float64)
    for i in range(n - 2, -1, -1):
        b[i] = e[i] * (w[i + 1] + b[i + 1])
    kw = f + b
    var_ou = (float(sigma_ou_k) ** 2) * float(np.dot(w, kw))
    var_w = (float(sigma_white_k) ** 2) * float(np.dot(w, w))
    return max(0.0, var_ou + var_w)


def compute_b_init_k(
    t: np.ndarray,
    w: np.ndarray,
    t_off_s: float,
    *,
    sigma_ou_k: float = 0.007,
    ou_tau_s: float = 20.0,
    sigma_mult: float = 6.0,
    floor_k: float = 1e-8,
) -> float:
    """Conservative upper bound on initial OU transient contribution at t_off (Astra #42 §2.2)."""
    if len(t) == 0:
        return math.inf
    dt_off = np.maximum(0.0, t - float(t_off_s))
    val = float(sigma_mult) * float(sigma_ou_k) * float(
        np.sum(np.abs(w) * np.exp(-dt_off / max(float(ou_tau_s), 1e-6)))
    )
    return max(val, float(floor_k))


def _valid_tail_origin(value: float | None) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return math.isfinite(float(value)) and value >= 0
    except (TypeError, ValueError, OverflowError):
        return False


def _r4_tail_origin(cfg: SequentialSettlementConfig, off_s: float) -> float | None:
    if _valid_tail_origin(off_s) and (
        cfg.tail_origin_s is None or (_valid_tail_origin(cfg.tail_origin_s) and cfg.tail_origin_s == off_s)
    ):
        return off_s
    return None


def _valid_remainder_bounds(bounds: tuple[float, float, float] | None) -> bool:
    return isinstance(bounds, tuple) and len(bounds) == 3 and all(map(_valid_tail_origin, bounds))


def _tail_ratios(
    t: np.ndarray, w: np.ndarray, tau_s: float, *,
    t_end_s: float | None, tail_envelope_class: TailEnvelopeClass, tail_origin_s: float | None,
    mean_window_s: float,
) -> tuple[float, float]:
    unresolved = (math.inf, math.inf)
    if (
        t.ndim != 1 or t.size < 2 or t.shape != w.shape
        or not np.all(np.isfinite(t) & np.isfinite(w)) or np.any(np.diff(t) <= 0)
        or not math.isfinite(tau_s) or tau_s <= 0
        or tail_envelope_class not in TAIL_ENVELOPE_CLASSES
        or not _valid_tail_origin(tail_origin_s) or tail_origin_s >= t[0]
    ):
        return unresolved
    te = float(t[-1]) if t_end_s is None else float(t_end_s)
    if not math.isfinite(te) or te < t[-1]:
        return unresolved

    # Normalize at the earliest sample. The slow exponential never overflows,
    # and expm1 preserves the difference near the start of the cascade.
    times = np.r_[t, te]
    response = np.exp(-(times - t[0]) / tau_s)
    if tail_envelope_class != "single_exp":
        fast_tau = SequentialSettlementConfig().tau_max_t1_s
        if tau_s <= fast_tau:
            return unresolved
        a = fast_tau / tau_s if tail_envelope_class == "cascade_monotone" else 1.0
        response *= (1 - a) - a * np.expm1(-(1 / fast_tau - 1 / tau_s) * (times - tail_origin_s))
    weighted = w * response[:-1]
    den = float(np.sum(weighted))
    if not math.isfinite(den) or den <= max(1e-18, 1e-12 * float(np.sum(np.abs(weighted)))):
        return unresolved
    point = float(response[-1] / den)
    if not math.isfinite(mean_window_s) or mean_window_s <= 0:
        return point, math.inf
    tail = t >= te - mean_window_s - 1e-9
    if not np.any(tail) or float(np.mean(t)) > float(t[tail][0]):
        return point, math.inf
    return point, float(np.mean(response[:-1][tail]) / den)


def rho_discrete_ols(
    t: np.ndarray, w: np.ndarray, tau_s: float, *,
    t_end_s: float | None = None,
    tail_envelope_class: TailEnvelopeClass = DEFAULT_TAIL_ENVELOPE_CLASS,
    tail_origin_s: float | None = None,
) -> float:
    """Convert discrete OLS drift to pointwise excess for the declared envelope."""
    point, _ = _tail_ratios(
        t, w, tau_s, t_end_s=t_end_s, tail_envelope_class=tail_envelope_class,
        tail_origin_s=tail_origin_s, mean_window_s=0.0,
    )
    return point


def rho_mean600_discrete_ols(
    t: np.ndarray, w: np.ndarray, tau_s: float, *,
    t_end_s: float | None = None, mean_window_s: float = 600.0,
    tail_envelope_class: TailEnvelopeClass = DEFAULT_TAIL_ENVELOPE_CLASS,
    tail_origin_s: float | None = None,
) -> float:
    """Convert drift to the actual trailing sample mean for the same envelope."""
    _, mean = _tail_ratios(
        t, w, tau_s, t_end_s=t_end_s, tail_envelope_class=tail_envelope_class,
        tail_origin_s=tail_origin_s, mean_window_s=mean_window_s,
    )
    return mean


def _homogeneous_response(
    t: np.ndarray,
    w: np.ndarray,
    tau_s: float,
    *,
    t_end_s: float | None = None,
) -> float:
    """Homogeneous basis term in Bound B, for which the time origin cancels."""
    if len(t) < 2:
        return math.inf
    te = float(t[-1]) if t_end_s is None else float(t_end_s)
    tau = max(float(tau_s), 1e-3)
    dt = np.maximum(0.0, te - t)
    if float(np.max(dt)) / tau > 500.0:
        return 0.0
    g = float(np.dot(w, np.exp(dt / tau)))
    if g <= 1e-18:
        return math.inf
    return 1.0 / g


def cascade_coupling_coeff_discrete(
    t_y: np.ndarray,
    w_y: np.ndarray,
    tau_1_s: float,
    tau_s_s: float,
    *,
    t_end_s: float | None = None,
) -> float:
    """Exact discrete 2-pole cascade coefficient c(tau_1, tau_s) on actual timestamps t_y, w_y.

    For coupled ODEs `tau_1 x' = -x`, `tau_s y' = x - y`, linearity of the discrete OLS
    functional D_y gives:
        y(t_end) = rho_y(tau_s) * D_y(y) + c(tau_1, tau_s) * x(t_end)
    where:
        c(tau_1, tau_s) = [tau_1 / (tau_s - tau_1)] * (rho_y(tau_s) / rho_y(tau_1) - 1)
    and in the smooth removable-singularity limit tau_1 -> tau_s:
        lim_{tau_1 -> tau_s} c = [sum_j w_j * ((t_end - t_j)/tau_s) * exp((t_end - t_j)/tau_s)]
                               / [sum_j w_j * exp((t_end - t_j)/tau_s)].
    """
    if len(t_y) < 2:
        return math.inf
    te = float(t_y[-1]) if t_end_s is None else float(t_end_s)
    t1 = max(float(tau_1_s), 1e-3)
    ts = max(float(tau_s_s), 1e-3)
    dt = np.maximum(0.0, te - t_y)
    if abs(ts - t1) <= 1e-6 * max(ts, 1.0):
        u_scaled = dt / ts
        exps = np.exp(u_scaled)
        den = float(np.dot(w_y, exps))
        if den <= 1e-18:
            return math.inf
        return float(np.dot(w_y, u_scaled * exps) / den)
    rho_1 = _homogeneous_response(t_y, w_y, t1, t_end_s=te)
    rho_s = _homogeneous_response(t_y, w_y, ts, t_end_s=te)
    if not (math.isfinite(rho_1) and math.isfinite(rho_s)) or rho_1 <= 1e-18:
        return math.inf
    return (t1 / (ts - t1)) * (rho_s / rho_1 - 1.0)


def bound_2pole_screen_cascade_discrete(
    *,
    t_scr: np.ndarray,
    w_scr: np.ndarray,
    d_scr_upper_k: float,
    t_t1: np.ndarray,
    w_t1: np.ndarray,
    d_t1_upper_k: float,
    t_end_s: float,
    tau_1_range_s: tuple[float, float] = (300.0, 900.0),
    tau_s_range_s: tuple[float, float] = (600.0, 1200.0),
    n_grid: int = 9,
) -> tuple[float, float, float, tuple[float, float]]:
    """Compute exact joint upper bound on (dt_scr_rem, dt_t1_rem) over the (tau_1, tau_s) envelope.

    Returns `(dt_scr_rem_upper_k, dt_t1_rem_upper_k, c_at_sup, (tau_1_sup, tau_s_sup))`.
    Evaluates the exact discrete coupled identity on actual timestamps on the
    passport grid, including its boundary and the removable diagonal singularity.
    """
    dy = max(0.0, float(d_scr_upper_k))
    dx = max(0.0, float(d_t1_upper_k))
    t1_lo, t1_hi = float(tau_1_range_s[0]), float(tau_1_range_s[1])
    ts_lo, ts_hi = float(tau_s_range_s[0]), float(tau_s_range_s[1])

    # Max x(t_end) = sup_{tau_1} rho_x(tau_1) * dx (monotone in tau_1, check grid too)
    t1_grid = np.unique(np.concatenate([np.linspace(t1_lo, t1_hi, max(n_grid, 3)), [t1_hi]]))
    ts_grid = np.unique(np.concatenate([np.linspace(ts_lo, ts_hi, max(n_grid, 3)), [ts_hi]]))

    rho_x_vals = [_homogeneous_response(t_t1, w_t1, float(t1), t_end_s=t_end_s) for t1 in t1_grid]
    rho_ys_vals = [_homogeneous_response(t_scr, w_scr, float(ts), t_end_s=t_end_s) for ts in ts_grid]

    dt_t1_sup = max(rx * dx for rx in rho_x_vals)
    dt_scr_sup = -1.0
    c_sup = 0.0
    best_pair = (t1_hi, ts_hi)

    for idx1, t1 in enumerate(t1_grid):
        x0_val = rho_x_vals[idx1] * dx
        for idxs, ts in enumerate(ts_grid):
            rs_val = rho_ys_vals[idxs]
            c_val = cascade_coupling_coeff_discrete(
                t_scr, w_scr, float(t1), float(ts), t_end_s=t_end_s
            )
            y0_val = rs_val * dy + max(0.0, c_val) * x0_val
            if y0_val > dt_scr_sup:
                dt_scr_sup = y0_val
                c_sup = c_val
                best_pair = (float(t1), float(ts))

    return float(max(0.0, dt_scr_sup)), float(max(0.0, dt_t1_sup)), float(c_sup), best_pair


def compute_certified_gm_band_bound(
    t: np.ndarray,
    w: np.ndarray,
    *,
    a_sum_k: float = 0.035,
    f_band_hz: tuple[float, float] = (0.95, 1.25),
    harmonics: tuple[int, ...] = (1, 2, 3),
    fixed_ref_hz: float = 1.2,
) -> GmBandBoundResult:
    """Compute a mathematically certified upper bound on sup_{f in [f_lo, f_hi]} |H(h*f)| * A_sum."""
    n = len(t)
    if n < 2:
        return GmBandBoundResult(
            b_gm_total_k=math.inf,
            b_gm_fixed_1p2_k=math.inf,
            per_harmonic_ub_k={h: math.inf for h in harmonics},
            per_harmonic_peak_hz={h: f_band_hz[0] for h in harmonics},
            per_harmonic_fixed_1p2_k={h: math.inf for h in harmonics},
            b_gm_h12_only_k=math.inf,
            method="empty",
        )

    t_mean = float(np.mean(t))
    u = t - t_mean
    abs_w = np.abs(w)
    sum_abs_w = float(np.sum(abs_w))
    sum_abs_w_u2 = float(np.sum(abs_w * (u * u)))

    dts = np.diff(t)
    pos_dts = dts[dts > 1e-9]
    dt_med = float(np.median(pos_dts)) if len(pos_dts) > 0 else 0.125
    if abs(dt_med - 0.125) / 0.125 < 0.02 or abs(dt_med - 0.6) / 0.6 < 0.02:
        dt_grid = 0.125
    else:
        dt_grid = min(0.10, max(0.01, dt_med))

    t0 = float(t[0])
    rel_t = t - t0
    k_idx = np.rint(rel_t / dt_grid).astype(np.int64)
    delta = rel_t - k_idx * dt_grid
    max_delta = float(np.max(np.abs(delta)))

    if max_delta > 0.015:
        dt_grid = min(dt_grid, 0.025)
        k_idx = np.rint(rel_t / dt_grid).astype(np.int64)
        delta = rel_t - k_idx * dt_grid
        max_delta = float(np.max(np.abs(delta)))

    n_span = int(np.max(k_idx)) + 1
    fs_grid = 1.0 / dt_grid
    min_nfft = max(n_span * 4, math.ceil(fs_grid / 4.0e-6))
    n_fft = 1 << math.ceil(math.log2(max(min_nfft, 1024)))
    n_fft = min(n_fft, 1 << 22)
    df = fs_grid / float(n_fft)

    order = 0 if max_delta <= 1e-11 else 4
    freqs_fft = np.fft.rfftfreq(n_fft, d=dt_grid)
    ffts: list[np.ndarray] = []
    for p in range(order + 1):
        arr = np.zeros(n_span, dtype=np.float64)
        weights_p = w * (delta**p) / float(math.factorial(p))
        np.add.at(arr, k_idx, weights_p)
        ffts.append(np.fft.rfft(arr, n=n_fft))

    per_h_ub: dict[int, float] = {}
    per_h_peak: dict[int, float] = {}
    per_h_1p2: dict[int, float] = {}

    for h in harmonics:
        val_1p2 = float(abs(np.sum(w * np.exp((2j * math.pi * h * fixed_ref_hz) * u))))
        per_h_1p2[h] = val_1p2 * float(a_sum_k)

        f_lo_h = float(h) * float(f_band_hz[0])
        f_hi_h = float(h) * float(f_band_hz[1])
        i_lo = max(0, math.floor(f_lo_h / df))
        i_hi = min(len(freqs_fft) - 1, math.ceil(f_hi_h / df))
        f_sl = freqs_fft[i_lo : i_hi + 1]

        g_sl = ffts[0][i_lo : i_hi + 1].astype(np.complex128, copy=True)
        if order > 0:
            neg_iw = (-2j * math.pi) * f_sl
            pow_iw = np.ones_like(g_sl)
            for p in range(1, order + 1):
                pow_iw = pow_iw * neg_iw
                g_sl += pow_iw * ffts[p][i_lo : i_hi + 1]

        mags = np.abs(g_sl)
        idx_max = int(np.argmax(mags))
        max_mag_grid = float(mags[idx_max])
        f_peak_h = float(f_sl[idx_max])
        f_peak_base = min(max(f_peak_h / float(h), f_band_hz[0]), f_band_hz[1])

        if order > 0:
            eps_taylor = (
                ((2.0 * math.pi * f_hi_h * max_delta) ** (order + 1))
                / float(math.factorial(order + 1))
            ) * sum_abs_w
        else:
            eps_taylor = 0.0

        eps_curv = (((2.0 * math.pi * df) ** 2) / 8.0) * sum_abs_w_u2
        exact_peak = float(abs(np.sum(w * np.exp((2j * math.pi * h * f_peak_base) * u))))
        cert_ub = max(exact_peak, max_mag_grid + eps_taylor) + eps_curv
        per_h_ub[h] = cert_ub * float(a_sum_k)
        per_h_peak[h] = f_peak_base

    b_total = max(per_h_ub.values()) if per_h_ub else 0.0
    b_1p2 = max(per_h_1p2.values()) if per_h_1p2 else 0.0
    h12_vals = [v for h, v in per_h_ub.items() if h in (1, 2)]
    b_h12 = max(h12_vals) if h12_vals else b_total

    return GmBandBoundResult(
        b_gm_total_k=float(b_total),
        b_gm_fixed_1p2_k=float(b_1p2),
        per_harmonic_ub_k=per_h_ub,
        per_harmonic_peak_hz=per_h_peak,
        per_harmonic_fixed_1p2_k=per_h_1p2,
        b_gm_h12_only_k=float(b_h12),
        method=f"taylor_nufft_o{order}_nfft{n_fft}",
    )


def _check_window_gaps(
    t: np.ndarray,
    *,
    start_s: float,
    end_s: float,
    max_gap_s: float,
    min_samples: int,
) -> tuple[bool, float]:
    """Check leading endpoint, all interior gaps, and trailing endpoint against max_gap_s."""
    if len(t) < min_samples:
        return False, float(max(end_s - start_s, 0.0))
    max_obs = max(float(t[0] - start_s), float(end_s - t[-1]))
    if len(t) > 1:
        max_obs = max(max_obs, float(np.max(np.diff(t))))
    return bool(max_obs <= max_gap_s + 1e-9), float(max_obs)


def _r4_temperature_coverage_failure(
    times: np.ndarray, *, start_s: float, end_s: float,
) -> str | None:
    """Audit the occupied slots and continuity across a causal temperature window."""
    first = np.searchsorted(times, start_s - 1e-9)
    last = np.searchsorted(times, end_s + 1e-9, side="right")
    window = times[first:last]
    gap_ok, max_gap_s = _check_window_gaps(
        window, start_s=start_s, end_s=end_s, max_gap_s=_R4_TEMPERATURE_MAX_GAP_S, min_samples=1,
    )
    nominal_slots = math.floor((end_s - start_s + _R4_SAMPLE_GRID_TOL_S) / R4_SAMPLE_INTERVAL_S)
    min_samples = math.ceil(_R4_TEMPERATURE_MIN_COVERAGE * nominal_slots)
    if not gap_ok:
        return f"max_gap={max_gap_s:.3f}s>{_R4_TEMPERATURE_MAX_GAP_S:g}s"
    if window.size < min_samples:
        return f"n={window.size}<{min_samples}"
    return None


def _r4_temperature_windows(
    off_s: float, look_s: float, scheduled_s: float, cfg: SequentialSettlementConfig,
) -> tuple[tuple[str, float, float], ...]:
    late_block_start_s = look_s - cfg.two_block_s
    return (
        ("ols_window_gap_or_short", look_s - cfg.ols_window_s, look_s),
        ("post_off", off_s, look_s),
        ("shape", look_s - cfg.shape_sub_window_s, look_s),
        ("base_mean_first", look_s - 2.0 * cfg.two_block_s, late_block_start_s),
        ("base_mean_last", late_block_start_s, look_s),
        *(
            (f"post_off_block_{i + 1}", off_s + i * cfg.two_block_s, min(look_s, off_s + (i + 1) * cfg.two_block_s))
            for i in range(math.ceil(scheduled_s / cfg.two_block_s))
        ),
    )


def _r4_environment_tail_failure(times: np.ndarray) -> str | None:
    tail_end_s = float(times[-1])
    return _r4_temperature_coverage_failure(
        times, start_s=tail_end_s - _R4_ENV_AVERAGE_WINDOW_S, end_s=tail_end_s,
    )


def replay_r4_ols_tail_ratios(
    times: np.ndarray, *, off_s: float, look_s: float, scheduled_s: float, cfg: SequentialSettlementConfig,
    n_samples_ols: int | None = None,
) -> tuple[float, float]:
    """Validate the full post-OFF T2 grid and recompute both ratios over its OLS suffix."""
    if (
        not all(map(math.isfinite, (off_s, look_s, scheduled_s))) or scheduled_s not in cfg.look_times_s
        or abs(look_s - off_s - scheduled_s) > _R4_LOOK_TIME_TOL_S
        or times.ndim != 1 or not 3 <= times.size <= round(scheduled_s / R4_SAMPLE_INTERVAL_S) + 1
        or not np.all(np.isfinite(times))
        or times[0] < off_s - 1e-9 or times[-1] > look_s or np.any(np.diff(times) <= 0)
        or _r4_measured_cadence_hz(times) is None
        or any(
            _r4_temperature_coverage_failure(times, start_s=lo, end_s=hi) is not None
            for _, lo, hi in _r4_temperature_windows(off_s, look_s, scheduled_s, cfg)
        )
        or _r4_environment_tail_failure(times) is not None
    ):
        return math.inf, math.inf
    ols_times = times[times >= look_s - cfg.ols_window_s - 1e-9]
    if _r4_measured_cadence_hz(ols_times) is None or (
        n_samples_ols is not None and ols_times.size != n_samples_ols
    ):
        return math.inf, math.inf
    return _tail_ratios(
        ols_times, compute_ols_drift_weights(ols_times, drift_unit_s=cfg.drift_unit_s), cfg.tau_max_t2_s,
        t_end_s=look_s, tail_envelope_class=cfg.tail_envelope_class, tail_origin_s=_r4_tail_origin(cfg, off_s),
        mean_window_s=2.0 * cfg.two_block_s,
    )


def evaluate_equilibrium_proximity(
    *,
    t_now_s: float,
    t_off_s: float,
    t2_ols_times: np.ndarray,
    w2_ols: np.ndarray,
    u_seq_guarded_k: float,
    t2_mean_k: float,
    t_scr_samples: Sequence[CausalSample],
    t1_samples: Sequence[CausalSample],
    tf_top_samples: Sequence[CausalSample],
    q2_4p5_mean_w: float,
    q2_4p5_sd_w: float,
    bg_mean_w: float,
    bg_sd_w: float,
    ln_rad_mean: float | None,
    ln_rad_sd: float | None,
    c_fix_cold_upper_j_per_k: float,
    cfg: SequentialSettlementConfig,
    off_tick_idx: int | None = None,
) -> EquilibriumBoundResult:
    """Compute exact discrete causal upper bounds on remaining drop to stationary equilibrium.

    - Bound A assumes the declared positive free-tail class since an independently
      justified origin. It excludes later forcing, slower modes and modal cancellation.
      The point and trailing-mean bounds use the same measured OLS timestamps.
    - Bound B (Exact discrete 2-pole coupled T_screen + T1 + Tf_top energy-balance bound):
      uses exact discrete `y(0) = rho_s * D_y + c(tau_1, tau_s) * rho_1 * D_x` maximized jointly
      over the `(tau_1, tau_s)` envelope, and FAILS CLOSED (`UNRESOLVED_MISSING_CHANNELS`,
      NEVER substituting 0.0) if ANY of `T_screen`, `T1`, or `Tf_top` is missing or stale.
    """
    origin = _r4_tail_origin(cfg, t_off_s)
    tail = {
        "t_end_s": t_now_s, "tail_envelope_class": cfg.tail_envelope_class,
        "tail_origin_s": origin,
    }
    rho_1200, rho_m600_1200 = _tail_ratios(
        t2_ols_times, w2_ols, cfg.tau_max_t2_s, mean_window_s=2.0 * cfg.two_block_s, **tail
    )
    rho_1500 = rho_discrete_ols(t2_ols_times, w2_ols, cfg.tau_max_t2_strict_s, **tail)
    budgets = cfg.tail_remainder_bounds_k
    r_t2_1200 = r_t2_1500 = r_t2_m600_1200 = math.inf
    if _valid_remainder_bounds(budgets) and math.isfinite(rho_m600_1200):
        b_d, b_end, b_600 = budgets
        r_t2_1200 = r4_bound_k(rho_1200, u_seq_guarded_k, b_d, b_end)
        r_t2_1500 = r4_bound_k(rho_1500, u_seq_guarded_k, b_d, b_end)
        r_t2_m600_1200 = r4_bound_k(rho_m600_1200, u_seq_guarded_k, b_d, b_600)
    tail_resolved = math.isfinite(r_t2_1200) and math.isfinite(r_t2_m600_1200)

    # Conservative lower bound on cold cooling slope dQ2/dT2 near T2_eq ~ 2.9 K
    q2_lo = max(0.4, float(q2_4p5_mean_w) - 2.0 * max(0.0, float(q2_4p5_sd_w)))
    bg_hi = max(0.0, float(bg_mean_w) + 2.0 * max(0.0, float(bg_sd_w)))
    chord_lo = max(0.0, (q2_lo - bg_hi)) / max(4.5 - float(t2_mean_k), 0.5)
    s_cold_lower = max(cfg.cold_slope_floor_w_per_k, cfg.cold_slope_curvature_factor * chord_lo)

    if (
        ln_rad_mean is not None
        and ln_rad_sd is not None
        and math.isfinite(ln_rad_mean)
        and math.isfinite(ln_rad_sd)
    ):
        eps_a_upper = min(
            0.05,
            max(1e-4, math.exp(float(ln_rad_mean) + 2.0 * max(0.0, float(ln_rad_sd)))),
        )
    else:
        eps_a_upper = float(cfg.rad_eps_a_fallback_upper_m2)

    win_start = max(float(t_off_s), float(t_now_s) - float(cfg.ols_window_s))
    conflicting_conversion = False

    def _causal_channel_ols(
        samples: Sequence[CausalSample],
    ) -> tuple[bool, np.ndarray, np.ndarray, float | None, float | None, float | None]:
        nonlocal conflicting_conversion
        try:
            ts, vs = _extract_causal_dedup_sorted(samples, t_now_s=float(t_now_s), t_min_sample_s=win_start)
        except _ConflictingConversion:
            conflicting_conversion = True
            return False, np.empty(0), np.empty(0), None, None, None
        if (
            len(ts) < 20
            or (float(ts[-1]) - float(ts[0])) < 0.5 * cfg.ols_window_s
            or (float(t_now_s) - float(ts[-1])) > cfg.env_stale_limit_s + 1e-9
        ):
            return False, np.empty(0), np.empty(0), None, None, None
        w_300 = compute_ols_drift_weights(ts, drift_unit_s=cfg.drift_unit_s)
        d_hat_300 = float(np.dot(w_300, vs))
        se_300 = math.sqrt(
            compute_ou_white_variance(
                ts,
                w_300,
                sigma_ou_k=cfg.sigma_ou_k,
                ou_tau_s=cfg.ou_tau_s,
                sigma_white_k=cfg.sigma_white_k,
            )
        )
        d_upper_300 = max(0.0, d_hat_300 + cfg.z_seq * se_300)
        rate_upper_k_s = d_upper_300 / float(cfg.drift_unit_s)
        m_tail = ts >= float(ts[-1]) - _R4_ENV_AVERAGE_WINDOW_S - 1e-9
        t_tail = float(np.mean(vs[m_tail])) if np.any(m_tail) else float(vs[-1])
        return True, ts, w_300, d_upper_300, rate_upper_k_s, t_tail

    ok_scr, ts_scr, w_scr, d_scr_up, r_scr_up, t_scr_end = _causal_channel_ols(t_scr_samples)
    ok_t1, ts_t1, w_t1, d_t1_up, r_t1_up, _ = _causal_channel_ols(t1_samples)
    ok_tf, _, _, _, r_tf_up, tf_tail = _causal_channel_ols(tf_top_samples)

    missing_ch: list[str] = []
    if not ok_scr:
        missing_ch.append("T_screen")
    if not ok_t1:
        missing_ch.append("T1")
    if not ok_tf:
        missing_ch.append("Tf_top")
    channels_complete = len(missing_ch) == 0

    if (
        channels_complete
        and d_scr_up is not None
        and d_t1_up is not None
        and r_tf_up is not None
        and t_scr_end is not None
    ):
        dt_scr_rem_up, dt_t1_rem_up, c_sup, worst_pair = bound_2pole_screen_cascade_discrete(
            t_scr=ts_scr,
            w_scr=w_scr,
            d_scr_upper_k=d_scr_up,
            t_t1=ts_t1,
            w_t1=w_t1,
            d_t1_upper_k=d_t1_up,
            t_end_s=float(t_now_s),
            tau_1_range_s=(cfg.tau_min_t1_s, cfg.tau_max_t1_s),
            tau_s_range_s=(cfg.tau_min_scr_s, cfg.tau_max_scr_s),
        )
        t_scr_eq_lo = max(2.0, t_scr_end - dt_scr_rem_up)
        dq_rad_up = eps_a_upper * SIGMA_SB * max(0.0, (t_scr_end**4) - (t_scr_eq_lo**4))
        dq_t1_up = float(cfg.k_t1_upper_w_per_k) * dt_t1_rem_up
        dq_fix_up = float(c_fix_cold_upper_j_per_k) * r_tf_up
        r_phys_rad = dq_rad_up / s_cold_lower
        r_phys_t1 = dq_t1_up / s_cold_lower
        r_phys_fix = dq_fix_up / s_cold_lower
        r_phys_tot = r_phys_rad + r_phys_t1 + r_phys_fix
        r_comb = max(r_t2_1200, r_phys_tot)
        reason = "ok" if tail_resolved else "UNRESOLVED_TAIL_ENVELOPE"
    else:
        dt_scr_rem_up = None
        dt_t1_rem_up = None
        c_sup = None
        worst_pair = None
        r_phys_rad = None
        r_phys_t1 = None
        r_phys_fix = None
        r_phys_tot = None
        r_comb = None
        reason = (
            "CONFLICTING_CONVERSION" if conflicting_conversion else
            f"UNRESOLVED_MISSING_CHANNELS:{','.join(missing_ch)}"
        )

    # Fail-closed across ALL tolerances whenever ANY required channel (T_screen, T1, Tf_top) is missing!
    eq_verified_by_tol: dict[str, dict[str, bool]] = {}
    for label, tol in (("5mK", 0.005), ("10mK", 0.010), ("15mK", 0.015)):
        eq_verified_by_tol[label] = {
            "t2_1200": channels_complete and r4_proximity_verified(r_t2_1200, tol),
            "t2_1500": channels_complete and r4_proximity_verified(r_t2_1500, tol),
            "t2_mean600_1200": channels_complete and r4_proximity_verified(r_t2_m600_1200, tol),
            "phys_total": bool(
                channels_complete and r_phys_tot is not None and math.isfinite(r_phys_tot) and r_phys_tot <= tol
            ),
            "phys_rad_only": bool(
                channels_complete and r_phys_rad is not None and math.isfinite(r_phys_rad) and r_phys_rad <= tol
            ),
            "combined": bool(
                channels_complete and r_comb is not None and math.isfinite(r_comb) and r_comb <= tol
            ),
        }

    return EquilibriumBoundResult(
        channels_complete=channels_complete,
        missing_channels=tuple(missing_ch),
        tail_envelope_class=cfg.tail_envelope_class,
        tail_origin_s=origin,
        off_tick_idx=off_tick_idx,
        tail_remainder_bounds_k=budgets if _valid_remainder_bounds(budgets) else None,
        rho_disc_t2_1200=float(rho_1200),
        rho_disc_t2_1500=float(rho_1500),
        rho_mean600_t2_1200=float(rho_m600_1200),
        r_eq_upper_t2_1200_k=r_t2_1200,
        r_eq_upper_t2_1500_k=r_t2_1500,
        r_eq_upper_t2_mean600_1200_k=r_t2_m600_1200,
        r_eq_upper_phys_total_k=r_phys_tot,
        r_eq_upper_phys_rad_k=r_phys_rad,
        r_eq_upper_phys_t1_k=r_phys_t1,
        r_eq_upper_phys_fix_k=r_phys_fix,
        r_eq_upper_combined_k=r_comb,
        cascade_coeff_max=c_sup,
        cascade_worst_tau_pair_s=worst_pair,
        s_cold_lower_w_per_k=s_cold_lower,
        eps_a_upper_m2=eps_a_upper,
        scr_slope_upper_k_per_s=r_scr_up,
        t1_slope_upper_k_per_s=r_t1_up,
        tf_top_tail_k=tf_tail,
        dt_scr_rem_upper_k=dt_scr_rem_up,
        dt_t1_rem_upper_k=dt_t1_rem_up,
        eq_verified_by_tol=eq_verified_by_tol,
        reason=reason,
    )


def evaluate_r4_seq1500_look(
    *,
    look_index: int,
    scheduled_s_k: float,
    t_off_s: float,
    t_now_s: float,
    t2_samples: Sequence[CausalSample],
    t_scr_samples: Sequence[CausalSample],
    t1_samples: Sequence[CausalSample],
    tf_top_samples: Sequence[CausalSample],
    branch_a_off_confirmed: bool,
    branch_b_off_confirmed: bool,
    ls218_poll_interval_s: float = R4_SAMPLE_INTERVAL_S,
    eval_tick_idx: int | None = None,
    off_tick_idx: int | None = None,
    descent_qualified: bool = True,
    q2_4p5_mean_w: float = 2.0,
    q2_4p5_sd_w: float = 0.10,
    bg_mean_w: float = 0.08,
    bg_sd_w: float = 0.05,
    ln_rad_mean: float | None = None,
    ln_rad_sd: float | None = None,
    c_fix_cold_upper_j_per_k: float = 0.5,
    cfg: SequentialSettlementConfig | None = None,
) -> SequentialLookResult:
    """Evaluate one R4 v2.6 look on strictly causal post-OFF telemetry."""
    c = cfg if cfg is not None else SequentialSettlementConfig()
    elapsed = float(t_now_s) - float(t_off_s)

    def _fail(
        status: Literal["failed", "insufficient_data", "unresolved_missing_channels"],
        reason: str,
        *,
        schedule_ok: bool = True,
        cold_domain_ok: bool = False,
        channels_complete: bool = False,
    ) -> SequentialLookResult:
        return SequentialLookResult(
            look_index=look_index,
            scheduled_s_k=float(scheduled_s_k),
            actual_elapsed_s=elapsed,
            eval_time_s=float(t_now_s),
            eval_tick_idx=eval_tick_idx,
            status=status,
            schedule_ok=schedule_ok,
            cold_domain_ok=cold_domain_ok,
            channels_complete=channels_complete,
            n_samples_ols=0,
            ols_span_s=0.0,
            max_gap_ols_s=math.inf,
            d_hat_full_k=None,
            se_full_k=None,
            b_gm_k=None,
            b_gm_fixed_1p2_k=None,
            b_gm_h12_only_k=None,
            b_init_k=None,
            d_hat_sub_k=None,
            se_sub_k=None,
            se_diff_sub_full_k=None,
            b_shape_k=None,
            shape_sign_ok=False,
            u_seq_base_k=None,
            u_seq_guarded_k=None,
            two_block_diff_k=None,
            two_block_abs_k=None,
            two_block_ok=False,
            t_min_est_k=None,
            t_min_stat_sd_k=None,
            t_min_abs_u95_k=None,
            drift_verified_5mK=False,
            equilibrium_proximity_verified_5mK=False,
            equilibrium_proximity_verified_10mK=False,
            equilibrium_proximity_verified_15mK=False,
            combined_max_ab_verified_10mK=False,
            combined_max_ab_verified_15mK=False,
            t_min_initial_uncertainty_verified=False,
            settled_accepted=False,
            eq_bounds=None,
            reason=reason,
            off_time_s=t_off_s,
            off_tick_idx=off_tick_idx,
        )

    if not _r4_passport_windows(c, allow_historical=True):
        return _fail("failed", "settlement_parameters_outside_r4_passport")

    # Allow binary64 clock accumulation within a scheduled tick. A different
    # tick would change the predeclared sequence of statistical looks.
    in_schedule = (
        0 <= look_index < len(c.look_times_s)
        and abs(float(scheduled_s_k) - c.look_times_s[look_index]) <= 1e-6
    )
    schedule_ok = bool(in_schedule and abs(elapsed - float(scheduled_s_k)) <= _R4_LOOK_TIME_TOL_S)
    if not schedule_ok:
        return _fail(
            "failed",
            f"schedule_violation:elapsed={elapsed:.3f}s,scheduled={scheduled_s_k:.1f}s,index={look_index}",
            schedule_ok=False,
        )
    if descent_qualified is not True:
        return _fail("failed", "unqualified_descent_lifecycle")
    if branch_a_off_confirmed is not True or branch_b_off_confirmed is not True:
        return _fail("failed", "branches_not_confirmed_off")
    if ls218_poll_interval_s != R4_SAMPLE_INTERVAL_S:
        return _fail("failed", "unqualified_t2_cadence_for_r4")

    max_gap_s = _R4_TEMPERATURE_MAX_GAP_S
    w_start = float(t_now_s) - float(c.ols_window_s)
    if w_start < float(t_off_s) - 1e-6:
        return _fail("insufficient_data", "ols_window_precedes_t_off")

    try:
        channel_series = {
            channel: _extract_causal_dedup_sorted(samples, t_now_s=float(t_now_s), t_min_sample_s=float(t_off_s))
            for channel, samples in (
                ("T2", t2_samples), ("T1", t1_samples), ("T_screen", t_scr_samples), ("Tf_top", tf_top_samples),
            )
        }
    except _ConflictingConversion as exc:
        return _fail("failed", str(exc))

    t_post_off, y_post_off = channel_series["T2"]
    in_ols = t_post_off >= w_start - 1e-9
    t_ols, y_ols = t_post_off[in_ols], y_post_off[in_ols]
    if t_ols.size >= 3 and (
        _r4_measured_cadence_hz(t_post_off) is None or _r4_measured_cadence_hz(t_ols) is None
    ):
        return _fail("failed", "unqualified_t2_cadence_for_r4")

    channel_times = {channel: times for channel, (times, _) in channel_series.items()}
    missing_channels = []
    degraded_channels = []
    for channel in ("T1", "T_screen", "Tf_top"):
        times = channel_times[channel]
        ols_times = times[times >= w_start - 1e-9]
        if ols_times.size < 3:
            missing_channels.append(channel)
        elif _r4_measured_cadence_hz(times) is None or _r4_measured_cadence_hz(ols_times) is None:
            degraded_channels.append(channel)
    if missing_channels:
        return _fail("unresolved_missing_channels", f"UNRESOLVED_MISSING_CHANNELS:{','.join(missing_channels)}")
    if degraded_channels:
        return _fail("failed", f"unqualified_r4_cadence:{','.join(degraded_channels)}")

    # Check the whole availability interval and each statistical window independently.
    # A typical 8 Hz step over the full record can hide a sparse tail.
    look_s = float(t_now_s)
    off_s = float(t_off_s)
    windows = _r4_temperature_windows(off_s, look_s, c.look_times_s[look_index], c)
    for channel, times in channel_times.items():
        for label, start_s, end_s in windows:
            failure = _r4_temperature_coverage_failure(times, start_s=start_s, end_s=end_s)
            if failure is not None:
                return _fail("insufficient_data", f"r4_temperature_coverage:{channel}:{label}:{failure}")
        # Match the environment average's trailing window on each staggered clock.
        failure = _r4_environment_tail_failure(times)
        if failure is not None:
            return _fail("insufficient_data", f"r4_temperature_coverage:{channel}:environment_tail:{failure}")
    _, max_obs_gap = _check_window_gaps(
        t_ols, start_s=w_start, end_s=look_s, max_gap_s=max_gap_s, min_samples=1,
    )

    # 1. Full OLS drift + exact O(n) OU+white SE + b_init + certified frequency-robust b_GM
    w_full = compute_ols_drift_weights(t_ols, drift_unit_s=c.drift_unit_s)
    d_hat_full = float(np.dot(w_full, y_ols))
    se_full = math.sqrt(
        compute_ou_white_variance(
            t_ols,
            w_full,
            sigma_ou_k=c.sigma_ou_k,
            ou_tau_s=c.ou_tau_s,
            sigma_white_k=c.sigma_white_k,
        )
    )
    b_init = compute_b_init_k(
        t_ols,
        w_full,
        t_off_s=float(t_off_s),
        sigma_ou_k=c.sigma_ou_k,
        ou_tau_s=c.ou_tau_s,
        sigma_mult=c.b_init_sigma_mult,
        floor_k=c.b_init_floor_k,
    )
    gm_res = compute_certified_gm_band_bound(
        t_ols,
        w_full,
        a_sum_k=c.gm_a_sum_k,
        f_band_hz=c.gm_band_hz,
        harmonics=c.gm_harmonics,
    )
    b_gm = gm_res.b_gm_total_k

    # 2. Shape applicability / late-disturbance guard on the trailing half
    sub_start = float(t_now_s) - float(c.shape_sub_window_s)
    m_sub = t_ols >= sub_start - 1e-9
    w_sub_full = np.zeros_like(w_full)
    w_sub_full[m_sub] = compute_ols_drift_weights(t_ols[m_sub], drift_unit_s=c.drift_unit_s)
    d_hat_sub = float(np.dot(w_sub_full, y_ols))
    se_sub = math.sqrt(
        compute_ou_white_variance(
            t_ols[m_sub],
            w_sub_full[m_sub],
            sigma_ou_k=c.sigma_ou_k,
            ou_tau_s=c.ou_tau_s,
            sigma_white_k=c.sigma_white_k,
        )
    )
    se_diff = math.sqrt(
        compute_ou_white_variance(
            t_ols,
            w_sub_full - w_full,
            sigma_ou_k=c.sigma_ou_k,
            ou_tau_s=c.ou_tau_s,
            sigma_white_k=c.sigma_white_k,
        )
    )
    b_shape = max(
        0.0,
        (-d_hat_sub) - c.shape_warm_se_mult * se_sub,
        (d_hat_sub - d_hat_full) - c.shape_accel_se_mult * se_diff,
    )
    shape_sign_ok = bool(d_hat_sub >= -c.shape_sign_gate_se_mult * se_sub)

    u_seq_base, u_seq_guarded = r4_drift_budget_k(
        c, d_hat_full_k=d_hat_full, se_full_k=se_full, b_gm_k=b_gm, b_init_k=b_init, b_shape_k=b_shape,
    )

    # 3. Mandatory trailing 300 s disjoint two-block check (Lean FastClosedLoop.lean compatibility)
    b2_start = float(t_now_s) - float(c.two_block_s)
    b1_start = float(t_now_s) - 2.0 * float(c.two_block_s)
    m_b1 = (t_ols >= b1_start - 1e-9) & (t_ols < b2_start - 1e-9)
    m_b2 = (t_ols >= b2_start - 1e-9) & (t_ols <= float(t_now_s) + 1e-9)
    ok_b1, _ = _check_window_gaps(
        t_ols[m_b1], start_s=b1_start, end_s=b2_start, max_gap_s=max_gap_s, min_samples=c.min_samples_per_block
    )
    ok_b2, _ = _check_window_gaps(
        t_ols[m_b2], start_s=b2_start, end_s=float(t_now_s), max_gap_s=max_gap_s, min_samples=c.min_samples_per_block
    )
    if ok_b1 and ok_b2:
        m1 = float(np.mean(y_ols[m_b1]))
        m2 = float(np.mean(y_ols[m_b2]))
        two_blk_diff = m1 - m2
        two_blk_abs = abs(two_blk_diff)
        two_blk_ok = bool(two_blk_abs <= c.two_block_tol_k)
        m_600 = m_b1 | m_b2
        tail = y_ols[m_600]
        t_min_est = float(np.mean(tail))
        w_mean = np.full(tail.size, 1.0 / tail.size, dtype=np.float64)
        t_min_stat_sd = math.sqrt(
            compute_ou_white_variance(
                t_ols[m_600],
                w_mean,
                sigma_ou_k=c.sigma_ou_k,
                ou_tau_s=c.ou_tau_s,
                sigma_white_k=c.sigma_white_k,
            )
        )
    else:
        two_blk_diff = None
        two_blk_abs = None
        two_blk_ok = False
        t_min_est = float(np.mean(y_ols[-min(len(y_ols), 100) :]))
        t_min_stat_sd = math.inf

    # 4. Exact discrete equilibrium-proximity bounds + mandatory channel presence check (T_screen, T1, Tf_top)
    eq_bounds = evaluate_equilibrium_proximity(
        t_now_s=float(t_now_s),
        t_off_s=float(t_off_s),
        t2_ols_times=t_ols,
        w2_ols=w_full,
        u_seq_guarded_k=u_seq_guarded,
        t2_mean_k=t_min_est,
        t_scr_samples=t_scr_samples,
        t1_samples=t1_samples,
        tf_top_samples=tf_top_samples,
        q2_4p5_mean_w=q2_4p5_mean_w,
        q2_4p5_sd_w=q2_4p5_sd_w,
        bg_mean_w=bg_mean_w,
        bg_sd_w=bg_sd_w,
        ln_rad_mean=ln_rad_mean,
        ln_rad_sd=ln_rad_sd,
        c_fix_cold_upper_j_per_k=c_fix_cold_upper_j_per_k,
        cfg=c,
        off_tick_idx=off_tick_idx,
    )

    # 5. Cold-base domain check (rejects flat 90 K or warm/missing fixture fail-closed!)
    t2_cold_ok = bool(c.cold_base_min_k <= t_min_est <= c.cold_base_max_k)
    tf_cold_ok = bool(
        eq_bounds.tf_top_tail_k is not None
        and c.cold_base_min_k <= eq_bounds.tf_top_tail_k <= c.cold_fixture_max_k
    )
    cold_domain_ok = bool(t2_cold_ok and tf_cold_ok)

    # 6. Explicitly separated verdicts (all require schedule_ok, cold_domain_ok, and channels_complete!)
    drift_verified_5mK = bool(
        schedule_ok
        and cold_domain_ok
        and eq_bounds.channels_complete
        and u_seq_guarded <= c.drift_tol_k
        and shape_sign_ok
        and two_blk_ok
    )
    eq_5mK = bool(
        schedule_ok
        and cold_domain_ok
        and eq_bounds.channels_complete
        and eq_bounds.eq_verified_by_tol["5mK"]["t2_1200"]
    )
    eq_10mK = bool(
        schedule_ok
        and cold_domain_ok
        and eq_bounds.channels_complete
        and eq_bounds.eq_verified_by_tol["10mK"]["t2_1200"]
    )
    eq_15mK = bool(
        schedule_ok
        and cold_domain_ok
        and eq_bounds.channels_complete
        and eq_bounds.eq_verified_by_tol["15mK"]["t2_1200"]
    )
    comb_10mK = bool(
        schedule_ok
        and cold_domain_ok
        and eq_bounds.channels_complete
        and eq_bounds.eq_verified_by_tol["10mK"]["combined"]
    )
    comb_15mK = bool(
        schedule_ok
        and cold_domain_ok
        and eq_bounds.channels_complete
        and eq_bounds.eq_verified_by_tol["15mK"]["combined"]
    )

    proximity_verified = (
        schedule_ok and cold_domain_ok and eq_bounds.channels_complete
        and r4_proximity_verified(eq_bounds.r_eq_upper_t2_1200_k, c.eq_tol_primary_k)
    )
    settled_accepted = drift_verified_5mK and proximity_verified

    # 7. Absolute T_min_initial uncertainty (includes trailing-600s-mean bias + sensor calibration offset)
    if eq_bounds.channels_complete and math.isfinite(t_min_stat_sd):
        t_min_abs_u95 = (
            math.hypot(1.959963984540054 * t_min_stat_sd, c.sensor_offset_u95_k)
            + eq_bounds.r_eq_upper_t2_mean600_1200_k
        )
        t_min_unc_verified = bool(cold_domain_ok and t_min_abs_u95 <= c.abs_t_min_tol_k)
    else:
        t_min_abs_u95 = None
        t_min_unc_verified = False

    reasons: list[str] = []
    if not eq_bounds.channels_complete:
        reasons.append(eq_bounds.reason)
    if not t2_cold_ok:
        reasons.append(f"cold_domain_violation:t2={t_min_est:.2f}K_outside_[{c.cold_base_min_k},{c.cold_base_max_k}]")
    if eq_bounds.channels_complete and not tf_cold_ok:
        reasons.append(f"cold_fixture_violation:tf_top={eq_bounds.tf_top_tail_k:.2f}K>{c.cold_fixture_max_k}")
    if not (u_seq_guarded <= c.drift_tol_k):
        reasons.append(f"u_seq={u_seq_guarded*1e3:.3f}mK>{c.drift_tol_k*1e3:.1f}mK")
    if not shape_sign_ok:
        reasons.append(f"late_warming_shape_veto:d_sub={d_hat_sub*1e3:.2f}mK")
    if not two_blk_ok:
        reasons.append(
            f"two_block_300s_fail:{'missing' if two_blk_abs is None else f'{two_blk_abs*1e3:.2f}mK'}"
        )
    if eq_bounds.channels_complete and not math.isfinite(eq_bounds.r_eq_upper_t2_1200_k):
        reasons.append(eq_bounds.reason)
    elif eq_bounds.channels_complete and cold_domain_ok and not proximity_verified:
        reasons.append(f"eq_proximity_fail:{eq_bounds.r_eq_upper_t2_1200_k:.6g}K>{c.eq_tol_primary_k:g}K")

    if not eq_bounds.channels_complete:
        status_out: Literal[
            "passed", "failed", "unresolved_missing_channels", "unresolved_tail_envelope",
        ] = "unresolved_missing_channels"
    elif not math.isfinite(eq_bounds.r_eq_upper_t2_1200_k):
        status_out = "unresolved_tail_envelope"
    elif settled_accepted:
        status_out = "passed"
    else:
        status_out = "failed"

    return SequentialLookResult(
        look_index=look_index,
        scheduled_s_k=float(scheduled_s_k),
        actual_elapsed_s=elapsed,
        eval_time_s=float(t_now_s),
        eval_tick_idx=eval_tick_idx,
        status=status_out,
        schedule_ok=schedule_ok,
        cold_domain_ok=cold_domain_ok,
        channels_complete=eq_bounds.channels_complete,
        n_samples_ols=len(t_ols),
        ols_span_s=float(t_ols[-1] - t_ols[0]),
        max_gap_ols_s=float(max_obs_gap),
        d_hat_full_k=d_hat_full,
        se_full_k=se_full,
        b_gm_k=b_gm,
        b_gm_fixed_1p2_k=gm_res.b_gm_fixed_1p2_k,
        b_gm_h12_only_k=gm_res.b_gm_h12_only_k,
        b_init_k=b_init,
        d_hat_sub_k=d_hat_sub,
        se_sub_k=se_sub,
        se_diff_sub_full_k=se_diff,
        b_shape_k=b_shape,
        shape_sign_ok=shape_sign_ok,
        u_seq_base_k=u_seq_base,
        u_seq_guarded_k=u_seq_guarded,
        two_block_diff_k=two_blk_diff,
        two_block_abs_k=two_blk_abs,
        two_block_ok=two_blk_ok,
        t_min_est_k=t_min_est,
        t_min_stat_sd_k=t_min_stat_sd,
        t_min_abs_u95_k=t_min_abs_u95,
        drift_verified_5mK=drift_verified_5mK,
        equilibrium_proximity_verified_5mK=eq_5mK,
        equilibrium_proximity_verified_10mK=eq_10mK,
        equilibrium_proximity_verified_15mK=eq_15mK,
        combined_max_ab_verified_10mK=comb_10mK,
        combined_max_ab_verified_15mK=comb_15mK,
        t_min_initial_uncertainty_verified=t_min_unc_verified,
        settled_accepted=settled_accepted,
        eq_bounds=eq_bounds,
        reason="ok" if not reasons else ";".join(reasons),
        t2_post_off_sample_times_s=tuple(t_post_off.tolist()) if settled_accepted else (),
        off_time_s=t_off_s,
        off_tick_idx=off_tick_idx,
        proximity_verified=proximity_verified,
    )


R4_STOPPING_RULE_ID = "R4_seq2400_v26"
_R4_CHANNELS = ("T2", "T_screen", "T1", "Tf_top")
_R4_SUPPORT_CHANNELS = (*_R4_CHANNELS, "P_a", "P_b")


def evaluate_r4_ledger_look(
    ledger: ObservationLedger, *, cfg: SequentialSettlementConfig,
    off_s: float, off_tick_idx: int, look_index: int, look_s: float, eval_tick_idx: int,
    max_off_gap_s: float, **diagnostic_options: Any,
) -> tuple[SequentialLookResult, DualBranchOffWitness]:
    """Evaluate the same causal journal prefix for live and historical looks."""
    off = verify_dual_branch_off(ledger, t_off_s=off_s, t_end_s=look_s, max_gap_s=max_off_gap_s)
    samples: dict[str, list[CausalSample]] = {channel: [] for channel in _R4_CHANNELS}
    for _, event in ledger._scientific_prefix_records(look_s):
        channel = _observation_channel(event.channel)
        if (
            channel in samples and event.unit == "K" and event.quality == "good"
            and math.isfinite(event.value) and off_s <= event.sample_time_s <= event.available_time_s
        ):
            # The ledger has already resolved conversion identity, including source.
            samples[channel].append((event.sample_time_s, event.available_time_s, event.value, None, event.aperture_s))
    look = evaluate_r4_seq1500_look(
        look_index=look_index, scheduled_s_k=cfg.look_times_s[look_index], t_off_s=off_s, t_now_s=look_s,
        t2_samples=samples["T2"], t_scr_samples=samples["T_screen"],
        t1_samples=samples["T1"], tf_top_samples=samples["Tf_top"],
        branch_a_off_confirmed=off.branch_a_confirmed, branch_b_off_confirmed=off.branch_b_confirmed,
        eval_tick_idx=eval_tick_idx, off_tick_idx=off_tick_idx, cfg=cfg, **diagnostic_options,
    )
    if not off.confirmed:
        look = replace(look, reason="dual_branch_off_unconfirmed:" + off.reason)
    return look, off


def _r4_replay_matches(look: SequentialLookResult, reported: dict[str, Any]) -> bool:
    def matches(actual: Any, claimed: Any) -> bool:
        if type(actual) is float:
            if not math.isfinite(actual):
                return claimed is None or claimed == actual
            try:
                return type(claimed) in (float, int) and math.isclose(actual, claimed, rel_tol=1e-12, abs_tol=1e-15)
            except OverflowError:
                return False
        return type(actual) is type(claimed) and actual == claimed

    values = asdict(look)
    bounds = values.pop("eq_bounds")
    times = values.pop("t2_post_off_sample_times_s")
    reported_times = reported.get("t2_post_off_sample_times_s")
    if not isinstance(reported_times, (list, tuple)) or tuple(reported_times) != times:
        return False
    # Bound B's combined flags depend on the fit at each look, not on the
    # observations alone. They do not enter the R4 stopping decision.
    for field in ("combined_max_ab_verified_10mK", "combined_max_ab_verified_15mK"):
        del values[field]
    if not all(key in reported and matches(value, reported[key]) for key, value in values.items()):
        return False
    reported_bounds = reported.get("eq_bounds")
    if bounds is None:
        return "eq_bounds" in reported and reported_bounds is None
    if not isinstance(reported_bounds, dict):
        return False
    if not all(
        key in reported_bounds and matches(bounds[key], reported_bounds[key]) for key in (
            "channels_complete", "tail_envelope_class", "tail_origin_s", "off_tick_idx",
            "rho_disc_t2_1200", "rho_disc_t2_1500", "rho_mean600_t2_1200",
            "r_eq_upper_t2_1200_k", "r_eq_upper_t2_1500_k", "r_eq_upper_t2_mean600_1200_k",
            "scr_slope_upper_k_per_s", "t1_slope_upper_k_per_s", "tf_top_tail_k",
            "dt_scr_rem_upper_k", "dt_t1_rem_upper_k",
        )
    ):
        return False
    return all(
        isinstance(reported_bounds.get(key), (tuple, list)) and tuple(reported_bounds[key]) == bounds[key]
        for key in ("missing_channels", "tail_remainder_bounds_k")
    )


def verify_r4_ledger_claim(
    ledger: ObservationLedger, *, cfg: SequentialSettlementConfig,
    dt_control_s: float, horizon_s: float, max_off_gap_s: float,
    off_s: float, off_tick_idx: int, off_candidate_since_s: float, release_s: float, looks: list[dict[str, Any]],
) -> bool:
    """Verify OFF readbacks and the first admissible look on the frozen simulator clock."""
    look_ticks = _r4_look_ticks(cfg, dt_control_s)
    if (
        look_ticks is None or not _valid_tail_origin(off_candidate_since_s) or off_candidate_since_s > off_s
        or not 1 <= len(looks) <= len(cfg.look_times_s)
        or ledger.latest_ingest_s < release_s or release_s > horizon_s
        or not verify_dual_branch_off(
            ledger, t_off_s=off_candidate_since_s, t_end_s=off_s,
            max_gap_s=max_off_gap_s, require_continuous=False,
        ).confirmed
        or not verify_dual_branch_off(ledger, t_off_s=off_s, t_end_s=release_s, max_gap_s=max_off_gap_s).confirmed
    ):
        return False
    look_s, tick = off_s, off_tick_idx
    for index, reported in enumerate(looks):
        scheduled_tick = off_tick_idx + look_ticks[index]
        while tick < scheduled_tick:
            look_s += dt_control_s
            tick += 1
        if (
            not isinstance(reported, dict) or reported.get("eval_time_s") != look_s
            or look_s >= release_s
            or ledger.relevant_conflicts(_R4_SUPPORT_CHANNELS, ((0.0, look_s),), cutoff_s=look_s)
        ):
            return False
        try:
            look, _ = evaluate_r4_ledger_look(
                ledger, cfg=cfg, off_s=off_s, off_tick_idx=off_tick_idx, look_index=index,
                look_s=look_s, eval_tick_idx=tick, max_off_gap_s=max_off_gap_s,
            )
        except (ArithmeticError, ValueError):
            return False
        if not _r4_replay_matches(look, reported):
            return False
        if look.settled_accepted:
            return index == len(looks) - 1 and look_s + dt_control_s == release_s
    return False


def _r4_passport_windows(cfg: SequentialSettlementConfig, *, allow_historical: bool = False) -> bool:
    defaults = SequentialSettlementConfig()
    if allow_historical and cfg.look_times_s == (2000.0, 2200.0, 2400.0):
        # Retain exact v2.2 windows for direct numerical and routing diagnostics.
        defaults = replace(defaults, look_times_s=cfg.look_times_s, ols_window_s=1500.0, shape_sub_window_s=750.0)
    return cfg.eq_tol_primary_k in (defaults.eq_tol_primary_k, 0.010) and replace(
        cfg, tail_envelope_class=defaults.tail_envelope_class, tail_remainder_bounds_k=None,
        tail_origin_s=None, eq_tol_primary_k=defaults.eq_tol_primary_k,
    ) == defaults


def _r4_look_ticks(cfg: SequentialSettlementConfig, dt_control_s: float) -> tuple[int, ...] | None:
    if not _valid_tail_origin(dt_control_s) or dt_control_s <= 0.0:
        return None
    ticks = tuple(look / dt_control_s for look in cfg.look_times_s)
    if any(
        not 1 <= count <= _R4_MAX_REPLAY_TICKS or not math.isclose(count, round(count), rel_tol=0.0, abs_tol=1e-8)
        for count in ticks
    ):
        return None
    return tuple(map(round, ticks))


def r4_protocol_manifest(
    config: PlantConfig, *, rmax_mode: Literal["E1", "E2"] = DEFAULT_PROTOCOL,
    settlement_cfg: SequentialSettlementConfig | None = None,
) -> dict[str, Any]:
    """Record the arm-independent protocol used for the resource comparison."""
    passport = settlement_cfg if settlement_cfg is not None else SequentialSettlementConfig()
    if (
        not _r4_passport_windows(passport) or passport.tail_envelope_class not in TAIL_ENVELOPE_CLASSES
        or passport.tail_origin_s is not None or (
            passport.tail_remainder_bounds_k is not None and not _valid_remainder_bounds(passport.tail_remainder_bounds_k)
        )
    ):
        raise ValueError("invalid R4 v2.6 passport")
    if (
        config.ls218_poll_interval_s != R4_SAMPLE_INTERVAL_S
        or _r4_look_ticks(passport, config.dt_control_s) is None
        or not _valid_tail_origin(config.max_horizon_s) or not 0.0 < config.max_horizon_s <= R4_HORIZON_S
    ):
        raise ValueError("R4 requires an 8 Hz tract, exact replayable look ticks, and a horizon no greater than 7200 s")
    settlement = asdict(passport)
    del settlement["tail_origin_s"]
    settlement.update(
        tail_origin_rule=R4_TAIL_ORIGIN_RULE,
        tail_remainder_policy="independent_nonnegative_bounds_required",
    )
    rmax = rmax_protocol_manifest(rmax_mode)
    return {
        "stopping_rule_id": R4_STOPPING_RULE_ID,
        "rmax_rule_id": rmax["rmax_rule_id"],
        "rmax": rmax,
        "decision": {
            "drift_max_k": passport.drift_tol_k,
            "equilibrium_bound": "A",
            "equilibrium_object": "end",
            "tail_envelope_rule_id": R4_TAIL_ENVELOPE_RULE_ID,
            "equilibrium_max_k": passport.eq_tol_primary_k,
            "conditional_tau_max_s": passport.tau_max_t2_s,
            "diagnostics_only": ["bound_b", "equilibrium_15_mk", "t_min_initial_uncertainty"],
        },
        "settlement": settlement,
        "simulator": asdict(config),
        "temperature_clock": {
            "channels": _R4_CHANNELS,
            "interval_s": R4_SAMPLE_INTERVAL_S, "grid_tolerance_s": _R4_SAMPLE_GRID_TOL_S,
            "median_interval_ticks": 1,
            "max_gap_s": _R4_TEMPERATURE_MAX_GAP_S,
            "min_sample_coverage": _R4_TEMPERATURE_MIN_COVERAGE,
            "environment_tail_s": _R4_ENV_AVERAGE_WINDOW_S,
            "post_off_block_s": passport.two_block_s,
        },
        "dual_branch_off": {
            "readback_tol_w": DEFAULT_OFF_READBACK_TOL_W,
            "applied_tol_w": DEFAULT_SIM_ZERO_POWER_TOL_W,
            "max_gap_s": max(2.0, 4.0 * config.keithley_poll_interval_s),
        },
    }


class R4SettlementController:
    """Attach the same observed-OFF stopping rule to supported native lifecycles."""

    stopping_rule_id = R4_STOPPING_RULE_ID

    def __init__(
        self, controller: ControllerProtocol, config: PlantConfig, *,
        rmax_mode: Literal["E1", "E2"] = DEFAULT_PROTOCOL,
        settlement_cfg: SequentialSettlementConfig | None = None,
    ) -> None:
        self._controller = controller
        self._rmax_mode = rmax_mode
        self._settlement = settlement_cfg if settlement_cfg is not None else SequentialSettlementConfig()
        self._prepare_run(config)

    def __getattr__(self, field: str) -> Any:
        return getattr(self._controller, field)

    def _prepare_run(self, config: PlantConfig) -> None:
        from formal.adaptive_oed.benchmark import _TerminalZeroLoadSettleFSM
        from formal.adaptive_oed.planner import Oed2Planner

        self.protocol = r4_protocol_manifest(config, rmax_mode=self._rmax_mode, settlement_cfg=self._settlement)
        self._look_times = self._settlement.look_times_s
        self.config = config
        look_ticks = _r4_look_ticks(self._settlement, config.dt_control_s)
        assert look_ticks is not None  # The manifest validated the same clock.
        self._look_ticks = look_ticks
        self._off_max_gap_s = self.protocol["dual_branch_off"]["max_gap_s"]
        encoded = json.dumps(self.protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.protocol_digest = hashlib.sha256(encoded.encode()).hexdigest()
        self.tick_index = -1
        self.off_tick_idx: int | None = None
        self.off_time_s: float | None = None
        self.r4_completed = False
        self._looks: list[SequentialLookResult] = []
        self._abort_action: ControlAction | None = None
        self._temperature_times: dict[str, list[float]] = {channel: [] for channel in _R4_CHANNELS}
        self._t_raw_min_k: float | None = None
        self._zero_candidate_since_s: float | None = None
        self._terminal_started = False
        self._active_seen = False
        self._witness: SettlementWitness | None = None
        self._current_ledger: ObservationLedger | None = None
        self._comparator = getattr(self._controller, "_settle_fsm", None)
        if isinstance(self._controller, Oed2Planner):
            self._controller._planner_cfg = replace(
                self._controller._planner_cfg, max_settle_s=self._look_times[-1],
            )
            self._controller._evaluate_zero_load_settlement = self._planner_witness  # type: ignore[method-assign]
        elif isinstance(self._comparator, _TerminalZeroLoadSettleFSM) and self._controller._enable_terminal_settle:
            self._controller._planner_cfg = replace(
                self._controller._planner_cfg, max_settle_s=self._look_times[-1],
            )
            self._comparator._evaluate_zero_load_settlement = self._comparator_witness
        else:
            raise ValueError("controller does not have a supported terminal settlement lifecycle")

    def reset(self, config: PlantConfig) -> None:
        self._controller.reset(config)
        self._prepare_run(config)

    def belief(self) -> BeliefSnapshot:
        return self._controller.belief()

    @property
    def sequential_looks(self) -> list[SequentialLookResult]:
        return list(self._looks)

    @property
    def settlement_witness(self) -> SettlementWitness | None:
        return self._witness

    @property
    def cadence_hz(self) -> float | None:
        """Report 8 Hz only when all required acquisition channels support it."""
        if all(_r4_measured_cadence_hz(times) is not None for times in self._temperature_times.values()):
            return 1.0 / R4_SAMPLE_INTERVAL_S
        return None

    def _observe(self, state: PlantState, new_events: list[InputEvent]) -> None:
        for event in new_events:
            if (
                event.channel in self._temperature_times and event.unit == "K" and event.quality == "good"
                and math.isfinite(event.sample_time_s) and math.isfinite(event.value)
                and event.sample_time_s <= event.available_time_s <= state.now_s
            ):
                # The simulator publishes a simultaneous, off-grid startup point
                # before the channel-staggered conversion clocks begin.
                if event.sample_time_s > 0.0:
                    self._temperature_times[event.channel].append(event.sample_time_s)
                if event.channel == "T2":
                    self._t_raw_min_k = (
                        float(event.value)
                        if self._t_raw_min_k is None else min(self._t_raw_min_k, event.value)
                    )

    @staticmethod
    def _applied_off(state: PlantState) -> bool:
        return all(
            math.isfinite(power) and abs(power) <= DEFAULT_SIM_ZERO_POWER_TOL_W
            for power in (state.power_a_w, state.power_b_w, state.last_applied_power_w)
        )

    def _off_measurement(
        self, ledger: ObservationLedger, start_s: float, end_s: float, *, continuous: bool,
    ) -> DualBranchOffWitness:
        return verify_dual_branch_off(
            ledger, t_off_s=start_s, t_end_s=end_s,
            max_gap_s=self._off_max_gap_s, require_continuous=continuous,
        )

    def _confirm_off(self, state: PlantState, ledger: ObservationLedger) -> bool:
        if self.off_time_s is not None:
            return True
        if not self._applied_off(state):
            self._zero_candidate_since_s = None
            return False
        if self._zero_candidate_since_s is None:
            return False
        if not self._off_measurement(
            ledger, self._zero_candidate_since_s, state.now_s, continuous=False,
        ).confirmed:
            return False
        self.off_time_s = float(state.now_s)
        self.off_tick_idx = self.tick_index
        if self._comparator is not None:
            self._comparator.zero_confirmed_at_s = self.off_time_s
        else:
            self._controller._zero_load_start_s = self.off_time_s
        return True

    def _settlement_result(
        self, state: PlantState, reason: str, *, look: SequentialLookResult | None = None,
        branch_a: bool = False, branch_b: bool = False, waiting: bool = False,
    ) -> SettlementWitness:
        accepted = look is not None and look.settled_accepted
        return SettlementWitness(
            settled=accepted,
            status="settled" if accepted else ("not_reached" if waiting else "unresolved_settlement"),
            t_min_initial_k=look.t_min_est_k if look else None,
            t_min_initial_sd_k=look.t_min_stat_sd_k if look else None,
            t_raw_min_k=self._t_raw_min_k,
            block_drift_k=look.two_block_abs_k if look else None,
            block_drift_upper_95_k=look.u_seq_guarded_k if look else None,
            # The legacy field describes its independent environmental transient
            # model. R4 reports Bound A in look.eq_bounds.
            env_displacement_upper_k=None,
            zero_load_duration_s=(
                round(float(state.now_s) - self.off_time_s, 6) if self.off_time_s is not None else 0.0
            ),
            branch_a_off_confirmed=branch_a,
            branch_b_off_confirmed=branch_b,
            t1_at_settle_k=state.t1_latest_k,
            t_screen_at_settle_k=state.t_screen_latest_k,
            reason=reason,
        )

    def _planner_witness(
        self, state: PlantState, live_belief: BeliefSnapshot, ledger: ObservationLedger | None = None,
    ) -> SettlementWitness:
        return self._evaluate_look(state, live_belief, ledger if ledger is not None else self._current_ledger)

    def _comparator_witness(
        self, *, state: PlantState, live_belief: BeliefSnapshot, **_: Any,
    ) -> SettlementWitness:
        return self._evaluate_look(state, live_belief, self._current_ledger)

    def _evaluate_look(
        self, state: PlantState, belief: BeliefSnapshot, ledger: ObservationLedger | None,
    ) -> SettlementWitness:
        from formal.adaptive_oed.benchmark import _TerminalZeroLoadSettleFSM
        from formal.adaptive_oed.inference import IDX_LN_RAD, N_ASSEMBLY_PARAMS
        from formal.adaptive_oed.planner import _interp_q2_and_sd

        if ledger is None or ledger.latest_ingest_s != state.now_s:
            return self._settlement_result(state, "UNVERIFIED")
        if not self._confirm_off(state, ledger):
            return self._settlement_result(state, "awaiting_causal_off_a_b", waiting=True)

        assert self.off_tick_idx is not None and self.off_time_s is not None
        elapsed_ticks = self.tick_index - self.off_tick_idx
        if elapsed_ticks not in self._look_ticks:
            return self._settlement_result(state, "awaiting_r4_look", waiting=True)
        if state.now_s + self.config.dt_control_s > self.config.max_horizon_s + _R4_LOOK_TIME_TOL_S:
            return self._settlement_result(state, "no_completion_tick_after_r4_look")
        if ledger.relevant_conflicts(_R4_SUPPORT_CHANNELS, ((0.0, state.now_s),), cutoff_s=state.now_s):
            return self._settlement_result(state, "CONFLICTING_CONVERSION")
        index = self._look_ticks.index(elapsed_ticks)
        mean, sd = _interp_q2_and_sd(4.5, belief)
        look, off = evaluate_r4_ledger_look(
            ledger, cfg=self._settlement, off_s=self.off_time_s, off_tick_idx=self.off_tick_idx,
            look_index=index, look_s=float(state.now_s), max_off_gap_s=self._off_max_gap_s,
            eval_tick_idx=self.tick_index,
            descent_qualified=self._active_seen and self._terminal_started,
            q2_4p5_mean_w=mean, q2_4p5_sd_w=sd,
            bg_mean_w=belief.background_mean_w, bg_sd_w=belief.background_sd_w,
            ln_rad_mean=(
                belief.param_post_mean[IDX_LN_RAD] if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS else None
            ),
            ln_rad_sd=(
                belief.param_post_sd[IDX_LN_RAD] if len(belief.param_post_sd) == N_ASSEMBLY_PARAMS else None
            ),
            c_fix_cold_upper_j_per_k=1.5 * _TerminalZeroLoadSettleFSM._local_updated_capacity_j_per_k(
                3.0, belief, self.config,
            ),
        )
        self._looks.append(look)
        return self._settlement_result(
            state, f"{R4_STOPPING_RULE_ID}_{R4_TAIL_ENVELOPE_RULE_ID}_look{index}:{look.reason}",
            look=look, branch_a=off.branch_a_confirmed, branch_b=off.branch_b_confirmed,
        )

    def _abort(
        self, state: PlantState, ledger: ObservationLedger, reason: str, *, trip: bool = False, inhibit: bool = False,
    ) -> ControlAction:
        self.r4_completed = False
        self._witness = self._settlement_result(state, reason)
        belief = self.belief()
        sds = belief.q2_sd_w
        self._abort_action = ControlAction(
            power_w=0.0, mode="stop", reason=reason,
            menu_id="external_status_inhibit" if inhibit else ("trip" if trip else "r4_unresolved"),
            actuator_mode="TRIP" if trip or inhibit else "TRACK", lifecycle_phase="RUN_COMPLETE",
            evidence_event_count=ledger.unique_count, settlement_witness=self._witness,
            stopping_decision=StoppingDecision(
                status="incomplete", reason=reason,
                achieved_max_sd_w=max(sds, default=math.inf),
                achieved_rms_sd_w=math.sqrt(sum(sd**2 for sd in sds) / len(sds)) if sds else math.inf,
                target_sd_w=self.config.target_sd_w,
                domain_coverage_frac=sum(belief.visited_mask) / len(belief.visited_mask) if belief.visited_mask else 0.0,
                marginal_gain_w_per_hr=None,
            ),
        )
        return self._abort_action

    def step(
        self, state: PlantState, new_events: list[InputEvent], ledger: ObservationLedger,
    ) -> ControlAction:
        self.tick_index += 1
        permission = validate_external_actuator_permission(state)
        if self._abort_action is not None and not permission.latch_trip:
            return self._abort_action
        if not permission.nominal_completion_allowed:
            return self._abort(
                state, ledger, permission.reason or "unsafe_external_status",
                trip=permission.latch_trip, inhibit=permission.inhibit,
            )
        self._observe(state, new_events)
        if self._terminal_started:
            if self._applied_off(state):
                if self._zero_candidate_since_s is None:
                    self._zero_candidate_since_s = max(0.0, state.now_s - self.config.dt_control_s)
            else:
                self._zero_candidate_since_s = None
                if self.off_time_s is not None:
                    return self._abort(state, ledger, "applied_power_resumed_after_confirmed_off", trip=True)

        self._current_ledger = ledger
        try:
            action = self._controller.step(state, new_events, ledger)
        finally:
            self._current_ledger = None
        if not permission.heat_allowed and action.power_w != 0.0:
            return self._abort(state, ledger, "nonzero_command_after_plant_done")
        phase = action.lifecycle_phase
        if phase == "ACTIVE_CONTINUOUS_HEATING" and action.power_w > 0.0:
            self._active_seen = True
        if phase in ("TERMINAL_RAMP_DOWN", "ZERO_LOAD_COOLDOWN_SETTLE"):
            self._terminal_started = True

        if action.actuator_mode == "TRIP" or action.menu_id == "external_status_inhibit":
            self.r4_completed = False
        elif phase == "ZERO_LOAD_COOLDOWN_SETTLE":
            if action.power_w != 0.0:
                return self._abort(state, ledger, "nonzero_command_during_zero_load", trip=True)
            if not self._confirm_off(state, ledger):
                action = replace(
                    action, mode="terminal_ramp", menu_id="terminal_ramp_waiting_off",
                    reason="awaiting_causal_off_a_b", lifecycle_phase="TERMINAL_RAMP_DOWN", settlement_witness=None,
                )
        elif phase == "BASE_SETTLED" and (
            action.power_w != 0.0 or not self._applied_off(state)
            or self.off_time_s is None or not self._looks or not self._looks[-1].settled_accepted
            or self._looks[-1].eval_tick_idx != self.tick_index
        ):
            return self._abort(state, ledger, "base_settled_without_r4_witness")
        elif phase == "RUN_COMPLETE" and not self.r4_completed:
            witness = action.settlement_witness
            if witness is None or not witness.settled:
                reason = "unresolved_settlement" if witness is None else witness.reason
                return self._abort(state, ledger, reason)
            if (
                self.off_time_s is None or action.power_w != 0.0 or not self._applied_off(state)
                or not self._looks or not self._looks[-1].settled_accepted
            ):
                return self._abort(state, ledger, "dual_branch_off_unconfirmed_at_completion")
            if state.now_s > self.config.max_horizon_s:
                return self._abort(state, ledger, "completion_after_r4_horizon")
            look = self._looks[-1]
            if look.eval_tick_idx != self.tick_index - 1:
                return self._abort(state, ledger, "missing_r4_completion_tick")
            eligibility = check_claim_eligibility(
                True, {"channels": _R4_SUPPORT_CHANNELS, "intervals": ((0.0, look.eval_time_s),)},
                look.eval_time_s, state.now_s, ledger, off_intervals=((self.off_time_s, state.now_s),),
            )
            if eligibility != "ELIGIBLE":
                return self._abort(state, ledger, eligibility)
            if not self._off_measurement(ledger, self.off_time_s, state.now_s, continuous=True).confirmed:
                return self._abort(state, ledger, "dual_branch_off_unconfirmed_at_completion")
            self.r4_completed = True

        if action.settlement_witness is not None:
            self._witness = action.settlement_witness
        return action


def wrap_r4_controller(
    controller: ControllerProtocol, config: PlantConfig, *, rmax_mode: Literal["E1", "E2"] = DEFAULT_PROTOCOL,
    settlement_cfg: SequentialSettlementConfig | None = None,
) -> R4SettlementController:
    """Use one R4 confirmation protocol with the controller's existing active policy."""
    return R4SettlementController(controller, config, rmax_mode=rmax_mode, settlement_cfg=settlement_cfg)


def build_sequential_r4_planner_class() -> type[Any]:
    """Compatibility factory using the shared R4 protocol and native cooling-rate estimator."""
    from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig

    class SequentialR4Oed2Planner(R4SettlementController):
        name = f"B3_oed2_{R4_STOPPING_RULE_ID}"

        def __init__(
            self,
            *,
            planning_settle_reserve_s: float = 1200.0,
            settlement_cap_s: float = 3600.0,
            seq_cfg: SequentialSettlementConfig | None = None,
            require_eq_proximity_for_settle: bool = True,
            cool_rate_min_span_s: float | None = 4.2,
            planner_config: PlannerConfig | None = None,
            **kwargs: Any,
        ) -> None:
            if (
                settlement_cap_s != SequentialSettlementConfig().look_times_s[-1] or not require_eq_proximity_for_settle
                or cool_rate_min_span_s not in (None, 4.2)
            ):
                raise ValueError("cannot change the frozen R4 stopping rule")
            p_cfg = replace(
                planner_config or PlannerConfig(),
                planning_settle_reserve_s=planning_settle_reserve_s,
            )
            super().__init__(
                Oed2Planner(planner_config=p_cfg, **kwargs),
                PlantConfig(ls218_poll_interval_s=R4_SAMPLE_INTERVAL_S, max_horizon_s=R4_HORIZON_S),
                settlement_cfg=seq_cfg,
            )

    return SequentialR4Oed2Planner
