"""Fair classical and CVTL baseline controllers (B0, B1, B2) and online enthalpy-balance estimator.

Implements `ControllerProtocol` for:
- `B0StationaryController` (`name = "B0_stationary"`): classical descending stationary shelves
  across `[240, 140, 70, 30, 14, 6, 4.5]` K with strict `|dT2/dt|` and `|dH/dt|` stability dwell
  and honest saturation detection for warm shelves exceeding the Keithley 2604B envelope.
- `B1FreeCooldownController` (`name = "B1_free"`): zero heater power pure non-stationary cooldown
  until cold-end base settlement (`T2 <= 6.5 K` & `|dT2/dt| <= 0.02 K/min` for 180 s).
- `B2CvtlController` (`name = "B2_cvtl"`): existing CVTL `VirtualBody` (`copper_ofhc`, configurable
  `body_mass_kg=1.8`, `bridge_g_w_per_k=1.8`, `min_heat_capacity_j_per_k=120.0`, `p_max_w=26.0`,
  `t_engage_k=210.0`) plus optional strictly descending `ColdConfirm` shelves `(2.5, 0.0)` W with
  strict no-reversal guarantee.

Every baseline tracks a lightweight causal `BeliefSnapshot` by default (`OnlineEnthalpyQ2Estimator`)
AND accepts an optional external `estimator` implementing `.update(state, new_events, ledger) -> BeliefSnapshot`
(and optionally `.reset(config)`) so M6 can run apples-to-apples ablations with the M2 estimator.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import numpy as np

from .contracts import (
    ActionMode,
    ActuatorMode,
    BeliefSnapshot,
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    StoppingDecision,
    StoppingStatus,
)
from .physics import (
    DEFAULT_T_GRID_K,
    BridgeModel,
    C1FixtureMasses,
    VirtualBody,
    prior_q2_curve_w,
    specific_enthalpy_j_kg,
    specific_heat_j_kg_k,
)

# Public nominal heater contact for conservative safety margin calculation (no truth leakage)
_CONSERVATIVE_HEATER_G_W_PER_K: float = 0.65


class BeliefEstimatorProtocol(Protocol):
    """Minimal structural interface for pluggable M2 or fallback belief estimators."""

    def update(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> BeliefSnapshot: ...


class _CausalStabilityTracker:
    """Causal rolling-window tracker for OLS dT2/dt (K/min) and edge-averaged dH_fix/dt (W)."""

    def __init__(
        self,
        config: PlantConfig,
        window_s: float = 60.0,
        max_span_s: float = 200.0,
        edge_avg_s: float = 3.0,
    ) -> None:
        self._config = config
        self._window_s = max(float(window_s), 10.0)
        self._max_span_s = max(float(max_span_s), self._window_s)
        self._edge_avg_s = max(float(edge_avg_s), 0.5)
        self._fixture = C1FixtureMasses.scaled_to_cu_mass(config.nominal_fixture_mass_cu_kg)
        # Entries: (t_s, t2_k, h_fix_j, h_s2_j, p_total_w)
        self._ring: deque[tuple[float, float, float, float, float]] = deque()
        self._last_t2_sample_s: float = -math.inf

    def update(self, state: PlantState, new_events: list[InputEvent]) -> bool:
        """Append all new unique good T2 conversions in chronological order."""
        t2_events = [
            ev
            for ev in new_events
            if ev.channel == "T2" and ev.quality == "good" and math.isfinite(ev.value)
        ]
        if not t2_events:
            return False
        t2_events.sort(key=lambda e: (e.sample_time_s, e.conversion_id))

        added = False
        for t2_ev in t2_events:
            if t2_ev.sample_time_s <= self._last_t2_sample_s + 1e-12:
                continue
            self._last_t2_sample_s = t2_ev.sample_time_s
            t_s = t2_ev.sample_time_s
            t2 = t2_ev.value
            tf_mid = state.tf_mid_latest_k if state.tf_mid_latest_k is not None else t2
            h_fix = self._fixture.enthalpy_j(state.tf_top_latest_k, tf_mid, state.tf_bot_latest_k)
            h_s2 = (
                self._config.nominal_stage2_mass_cu_kg * specific_enthalpy_j_kg("copper_ofhc", t2)
                + 0.080 * specific_enthalpy_j_kg("ss304", t2)
            )
            p_tot = state.last_applied_power_w
            self._ring.append((t_s, t2, h_fix, h_s2, p_tot))
            added = True

        if added:
            cutoff = self._ring[-1][0] - (self._max_span_s + 2.0 * self._edge_avg_s + 10.0)
            while len(self._ring) > 4 and self._ring[0][0] < cutoff:
                self._ring.popleft()
        return added

    def ready(self, min_span_s: float | None = None) -> bool:
        if len(self._ring) < 6:
            return False
        need = (0.8 * self._window_s) if min_span_s is None else min_span_s
        return (self._ring[-1][0] - self._ring[0][0]) >= need

    def ols_t2_slope_k_per_min(self, span_s: float | None = None) -> float | None:
        """OLS slope dT2/dt in K/min over the trailing `span_s` window."""
        if len(self._ring) < 5:
            return None
        w = self._window_s if span_s is None else span_s
        t_end = self._ring[-1][0]
        t_start = t_end - w
        pts = [(r[0], r[1]) for r in self._ring if r[0] >= t_start - 1e-9]
        if len(pts) < 5 or (pts[-1][0] - pts[0][0]) < 0.5 * w:
            return None
        t0 = pts[0][0]
        n = float(len(pts))
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        sxy = 0.0
        for t, y in pts:
            x = t - t0
            sx += x
            sy += y
            sxx += x * x
            sxy += x * y
        denom = n * sxx - sx * sx
        if denom <= 1e-12:
            return None
        slope_k_per_s = (n * sxy - sx * sy) / denom
        return 60.0 * slope_k_per_s

    def window_balance(self, span_s: float | None = None) -> dict[str, float] | None:
        """Edge-averaged enthalpy balance over trailing window: returns qc, N, dH_fix/dt, mean_t2, dt."""
        w = self._window_s if span_s is None else span_s
        if len(self._ring) < 8:
            return None
        t_end = self._ring[-1][0]
        t_start = t_end - w
        if self._ring[0][0] > t_start + self._edge_avg_s:
            return None

        # Collect samples in [t_start, t_end]
        sub = [r for r in self._ring if r[0] >= t_start - 1e-9]
        if len(sub) < 6:
            return None

        # Edge averages over edge_avg_s at both ends to suppress 1.2 Hz GM thermal ripple
        left = [r for r in sub if r[0] <= sub[0][0] + self._edge_avg_s + 1e-9]
        right = [r for r in sub if r[0] >= sub[-1][0] - self._edge_avg_s - 1e-9]
        if not left or not right:
            return None

        t_lo = sum(r[0] for r in left) / len(left)
        t_hi = sum(r[0] for r in right) / len(right)
        dt_eff = t_hi - t_lo
        if dt_eff < 0.5 * w:
            return None

        h_fix_lo = sum(r[2] for r in left) / len(left)
        h_fix_hi = sum(r[2] for r in right) / len(right)
        h_s2_lo = sum(r[3] for r in left) / len(left)
        h_s2_hi = sum(r[3] for r in right) / len(right)

        # Trapezoidal heater energy integral over [t_lo, t_hi]
        e_h = 0.0
        for i in range(len(sub) - 1):
            a_t, _, _, _, a_p = sub[i]
            b_t, _, _, _, b_p = sub[i + 1]
            ov_lo = max(a_t, t_lo)
            ov_hi = min(b_t, t_hi)
            if ov_hi > ov_lo:
                e_h += 0.5 * (a_p + b_p) * (ov_hi - ov_lo)

        dh_fix_dt = (h_fix_hi - h_fix_lo) / dt_eff
        dh_s2_dt = (h_s2_hi - h_s2_lo) / dt_eff
        p_mean = e_h / dt_eff
        qc_w = p_mean - dh_fix_dt
        net_w = p_mean - dh_fix_dt - dh_s2_dt

        t2_vals = [r[1] for r in sub if t_lo <= r[0] <= t_hi]
        mean_t2 = sum(t2_vals) / len(t2_vals) if t2_vals else sub[-1][1]
        span_t2 = (max(t2_vals) - min(t2_vals)) if t2_vals else 0.0
        return {
            "dt_s": dt_eff,
            "mean_t2_k": mean_t2,
            "span_t2_k": span_t2,
            "p_mean_w": p_mean,
            "dh_fix_dt_w": dh_fix_dt,
            "dh_s2_dt_w": dh_s2_dt,
            "qc_w": qc_w,
            "net_w": net_w,
        }


class OnlineEnthalpyQ2Estimator:
    """Lightweight causal enthalpy-balance + regularized log-T Gaussian Q2(T) estimator.

    Used as the default fair belief tracker for B0, B1, and B2 when no external M2 estimator is
    injected. Never double-counts duplicate conversions or overlapping 60 s balance windows.
    """

    def __init__(
        self,
        t_grid_k: tuple[float, ...] = DEFAULT_T_GRID_K,
        window_s: float = 60.0,
        prior_background_w: float = 0.075,
        prior_background_sd_w: float = 0.06,
    ) -> None:
        self._t_grid = tuple(float(t) for t in t_grid_k)
        self._log_grid = np.log(np.asarray(self._t_grid, dtype=np.float64))
        self._window_s = float(window_s)
        self._prior_bg_w = float(prior_background_w)
        self._prior_bg_sd_w = float(prior_background_sd_w)

        self._config: PlantConfig = PlantConfig()
        self._tracker: _CausalStabilityTracker = _CausalStabilityTracker(self._config, window_s=self._window_s)
        self._mu_prior = np.asarray([prior_q2_curve_w(t) for t in self._t_grid], dtype=np.float64)
        self._precision_prior = np.eye(len(self._t_grid), dtype=np.float64)
        self._precision = np.eye(len(self._t_grid), dtype=np.float64)
        self._eta = np.zeros(len(self._t_grid), dtype=np.float64)
        self._visited: list[bool] = [False] * len(self._t_grid)
        self._last_fusion_s: float = -math.inf
        self._nis_sum: float = 0.0
        self._nis_count: int = 0
        self._cov_inflation: float = 1.0
        self._latest_qc_w: float = 0.0
        self._latest_qc_sd_w: float = 2.0
        self._latest_net_w: float = 0.0
        self._latest_net_sd_w: float = 2.0
        self._snapshot: BeliefSnapshot = self._build_snapshot(now_s=0.0, unique_conversions=0)

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._tracker = _CausalStabilityTracker(config, window_s=self._window_s)
        n = len(self._t_grid)
        self._mu_prior = np.asarray([prior_q2_curve_w(t) for t in self._t_grid], dtype=np.float64)

        # Smooth log-T squared-exponential prior covariance matching realistic cryocooler spread
        sd_prior = 0.22 * self._mu_prior + 0.35
        length_scale = 0.70
        diff = self._log_grid[:, None] - self._log_grid[None, :]
        corr = np.exp(-0.5 * (diff / length_scale) ** 2) + 1e-4 * np.eye(n)
        cov_prior = np.outer(sd_prior, sd_prior) * corr
        self._precision_prior = np.linalg.inv(cov_prior)
        self._precision = self._precision_prior.copy()
        self._eta = self._precision_prior @ self._mu_prior

        self._visited = [False] * n
        self._last_fusion_s = -math.inf
        self._nis_sum = 0.0
        self._nis_count = 0
        self._cov_inflation = 1.0
        self._latest_qc_w = 0.0
        self._latest_qc_sd_w = 2.0
        self._latest_net_w = 0.0
        self._latest_net_sd_w = 2.0
        self._snapshot = self._build_snapshot(now_s=0.0, unique_conversions=0)

    def _interp_weights(self, t2_k: float) -> np.ndarray:
        n = len(self._t_grid)
        w = np.zeros(n, dtype=np.float64)
        lt = math.log(min(max(float(t2_k), self._t_grid[0]), self._t_grid[-1]))
        if lt <= self._log_grid[0]:
            w[0] = 1.0
            return w
        if lt >= self._log_grid[-1]:
            w[-1] = 1.0
            return w
        idx = int(np.searchsorted(self._log_grid, lt, side="right") - 1)
        idx = min(max(idx, 0), n - 2)
        frac = (lt - self._log_grid[idx]) / max(self._log_grid[idx + 1] - self._log_grid[idx], 1e-12)
        w[idx] = 1.0 - frac
        w[idx + 1] = frac
        return w

    def _mark_visited(self, t2_k: float) -> None:
        res_k = max(self._config.target_resolution_k, 1.5)
        for i, tg in enumerate(self._t_grid):
            tol = max(0.12 * tg, 0.5 * res_k)
            if abs(t2_k - tg) <= tol:
                self._visited[i] = True

    def _fuse_observation(self, mean_t2_k: float, q2_obs_w: float, sigma_w: float) -> None:
        h_vec = self._interp_weights(mean_t2_k)
        cov_cur = np.linalg.inv(self._precision)
        mu_cur = cov_cur @ self._eta
        pred = float(h_vec @ mu_cur)
        pred_var = float(h_vec @ cov_cur @ h_vec) + sigma_w * sigma_w
        innov = q2_obs_w - pred
        nis = (innov * innov) / max(pred_var, 1e-9)
        self._nis_sum += nis
        self._nis_count += 1

        # Guard against overconfidence under out-of-model discrepancy
        avg_nis = self._nis_sum / max(self._nis_count, 1)
        if self._nis_count >= 5 and avg_nis > 2.5:
            self._cov_inflation = min(4.0, max(self._cov_inflation, math.sqrt(avg_nis / 1.5)))

        inv_var = 1.0 / (sigma_w * sigma_w)
        self._precision = self._precision + inv_var * np.outer(h_vec, h_vec)
        self._eta = self._eta + inv_var * q2_obs_w * h_vec
        self._mark_visited(mean_t2_k)

    def _build_snapshot(self, now_s: float, unique_conversions: int) -> BeliefSnapshot:
        cov = np.linalg.inv(self._precision)
        mean = cov @ self._eta
        mean = np.maximum(0.0, mean)
        sd_raw = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        sd_eff = sd_raw * self._cov_inflation
        avg_nis = self._nis_sum / max(self._nis_count, 1) if self._nis_count > 0 else 1.0
        miscal = self._nis_count >= 5 and avg_nis > 2.5
        prior_dom = tuple(
            f"Q2({self._t_grid[i]:g}K)" for i, v in enumerate(self._visited) if not v
        )
        return BeliefSnapshot(
            now_s=now_s,
            unique_conversions=unique_conversions,
            t_grid_k=self._t_grid,
            q2_mean_w=tuple(float(x) for x in mean),
            q2_sd_w=tuple(float(x) for x in sd_eff),
            qc_latest_mean_w=self._latest_qc_w,
            qc_latest_sd_w=self._latest_qc_sd_w,
            net_latest_mean_w=self._latest_net_w,
            net_latest_sd_w=self._latest_net_sd_w,
            background_mean_w=self._prior_bg_w,
            background_sd_w=self._prior_bg_sd_w,
            visited_mask=tuple(self._visited),
            nis_chi2=float(avg_nis),
            miscalibration_flag=miscal,
            covariance_inflated=self._cov_inflation > 1.0 + 1e-9,
            relin_count=0,
            last_map_relin_s=0.0,
            prior_dominated_params=prior_dom,
        )

    def update(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> BeliefSnapshot:
        got_t2 = self._tracker.update(state, new_events)
        if got_t2 and state.t2_latest_k is not None:
            self._mark_visited(state.t2_latest_k)

        # Non-overlapping enthalpy-balance fusion: fuse at most once per window_s (or adaptive shorter
        # window at cold end where T2 moves quickly through small heat capacity)
        t2_now = state.t2_latest_k
        w_use = 25.0 if (t2_now is not None and t2_now < 20.0) else self._window_s
        if got_t2 and (state.now_s - self._last_fusion_s) >= w_use - 1e-9:
            bal = self._tracker.window_balance(span_s=w_use)
            if bal is not None:
                mean_t2 = bal["mean_t2_k"]
                # Honest noise model: thermometry dH/dt propagation + background uncertainty + curvature
                c_tot = (
                    (self._config.nominal_fixture_mass_cu_kg + self._config.nominal_stage2_mass_cu_kg)
                    * specific_heat_j_kg_k("copper_ofhc", mean_t2)
                    + 0.10 * specific_heat_j_kg_k("ss304", mean_t2)
                )
                sigma_temp_w = math.sqrt(2.0) * 0.015 * c_tot / max(bal["dt_s"], 1.0)
                sigma_span_w = 0.015 * abs(bal["span_t2_k"])
                sigma_model_w = 0.08 + 0.012 * abs(bal["net_w"])
                sigma_net_w = math.hypot(sigma_temp_w, math.hypot(sigma_span_w, sigma_model_w))
                sigma_q2_w = math.hypot(sigma_net_w, self._prior_bg_sd_w)

                self._latest_qc_w = bal["qc_w"]
                self._latest_qc_sd_w = sigma_net_w
                self._latest_net_w = bal["net_w"]
                self._latest_net_sd_w = sigma_net_w

                q2_obs = max(0.0, bal["net_w"] + self._prior_bg_w)
                self._fuse_observation(mean_t2, q2_obs, sigma_q2_w)
                self._last_fusion_s = state.now_s

        self._snapshot = self._build_snapshot(
            now_s=state.now_s,
            unique_conversions=ledger.unique_count,
        )
        return self._snapshot

    def snapshot(self) -> BeliefSnapshot:
        return self._snapshot


def _make_stopping_decision(
    belief: BeliefSnapshot,
    config: PlantConfig,
    finished: bool,
    finish_reason: str,
) -> StoppingDecision:
    sds = belief.q2_sd_w
    max_sd = max(sds) if sds else math.inf
    rms_sd = math.sqrt(sum(s * s for s in sds) / len(sds)) if sds else math.inf
    cov_frac = (sum(1 for v in belief.visited_mask if v) / len(belief.visited_mask)) if belief.visited_mask else 0.0
    if not finished:
        return StoppingDecision(
            status="continue",
            reason=finish_reason,
            achieved_max_sd_w=max_sd,
            achieved_rms_sd_w=rms_sd,
            target_sd_w=config.target_sd_w,
            domain_coverage_frac=cov_frac,
        )
    status: StoppingStatus = (
        "target_reached"
        if (cov_frac >= 0.85 and max_sd <= config.target_sd_w and not belief.miscalibration_flag)
        else "incomplete"
    )
    return StoppingDecision(
        status=status,
        reason=finish_reason,
        achieved_max_sd_w=max_sd,
        achieved_rms_sd_w=rms_sd,
        target_sd_w=config.target_sd_w,
        domain_coverage_frac=cov_frac,
    )


def _safe_heater_power_cap(state: PlantState, config: PlantConfig, user_p_max_w: float) -> float:
    """Causal upper power bound keeping estimated heater temperature safely below t_heater_max_safe_k."""
    p_cap = min(float(user_p_max_w), config.p_max_w)
    if state.tf_top_latest_k is not None:
        headroom_k = (config.t_heater_max_safe_k - 8.0) - state.tf_top_latest_k
        p_thermal = max(0.0, headroom_k * _CONSERVATIVE_HEATER_G_W_PER_K)
        p_cap = min(p_cap, p_thermal)
    if state.heater_temp_est_k is not None and state.heater_temp_est_k >= config.t_heater_max_safe_k - 6.0:
        scale = max(0.0, (config.t_heater_max_safe_k - state.heater_temp_est_k) / 6.0)
        p_cap *= scale
    return max(0.0, p_cap)


def _is_heater_trip(state: PlantState, config: PlantConfig) -> bool:
    """True when causal heater temperature estimate reaches the hard trip ceiling."""
    return (
        state.heater_temp_est_k is not None
        and math.isfinite(state.heater_temp_est_k)
        and state.heater_temp_est_k >= config.t_heater_max_safe_k - 3.0
    )


def _with_actuator_mode(
    action: ControlAction,
    state: PlantState,
    config: PlantConfig,
) -> ControlAction:
    """Attach explicit `TRACK` / `TRIP` actuator mode to any baseline control action."""
    if _is_heater_trip(state, config):
        mode_act: ActuatorMode = "TRIP"
        return ControlAction(
            power_w=0.0,
            mode=action.mode,
            reason=f"heater_thermal_trip ({action.reason})",
            menu_id=action.menu_id,
            no_reversal_capped=action.no_reversal_capped,
            fallback_used=action.fallback_used,
            window_decision=action.window_decision,
            stopping_decision=action.stopping_decision,
            evidence_event_count=action.evidence_event_count,
            actuator_mode=mode_act,
        )
    if action.actuator_mode == "TRACK":
        return action
    return ControlAction(
        power_w=action.power_w,
        mode=action.mode,
        reason=action.reason,
        menu_id=action.menu_id,
        no_reversal_capped=action.no_reversal_capped,
        fallback_used=action.fallback_used,
        window_decision=action.window_decision,
        stopping_decision=action.stopping_decision,
        evidence_event_count=action.evidence_event_count,
        actuator_mode="TRACK",
    )


ContinuityVerdict = Literal[
    "nominal_continuous",
    "premature_zero_violation",
    "branch_power_sum_mismatch",
    "abrupt_step_violation",
    "flat_plateau_violation",
    "oscillatory_alternation_violation",
    "curvature_violation",
    "emergency_trip",
    "insufficient_evidence",
    "not_engaged",
]


def audit_continuous_heating(
    applied_powers: Sequence[tuple[float, float]],
    *,
    engage_threshold_w: float = 0.05,
    max_step_w: float = 1.5,
    lifecycle_events: Sequence[tuple[float, str]] | None = None,
    branch_powers: Sequence[tuple[float, float, float]] | None = None,
    stop_tail_s: float | None = None,
    require_branch_powers: bool = False,
    branch_sum_tol_w: float = 1e-6,
    enforce_no_flat_plateau: bool = True,
    max_flat_ticks: int | None = None,
    max_flat_duration_s: float | None = None,
    flat_plateau_tol_w: float = 1e-6,
    enforce_no_alternation: bool = True,
    osc_deadband_w: float = 0.01,
    max_consecutive_sign_flips: int = 8,
    max_sign_flip_density: float = 0.25,
    max_curvature_w_per_s2: float | None = None,
    max_step_curvature_w_per_s2: float | None = None,
) -> dict[str, Any]:
    """Audit a closed-loop `(time_s, power_w)` trace for smooth strictly-positive heating.

    Hardened Stage 2C contract (`review-05/audit_probe.py`):
    - Any non-finite timestamp or power sample (`NaN`/`inf`) in `applied_powers`,
      `branch_powers`, or `lifecycle_events` immediately returns
      `evidence_status = "insufficient_evidence"`, `verdict = "insufficient_evidence"`,
      and `strictly_continuous_positive = False`.
    - No blind `stop_tail_s = 5.0` truncation: when `lifecycle_events` does not declare
      `TERMINAL_RAMP_DOWN` / `STOP` / `TRIP` (and caller does not explicitly opt in via
      `stop_tail_s > 0`), the active interval extends all the way to the VERY LAST sample.
    - When `branch_powers` (`(t, p_a, p_b)`) is supplied, BOTH `p_a > 0` and `p_b > 0`
      must hold throughout `ACTIVE_CONTINUOUS_HEATING`. Matched totals must agree
      with A+B within `branch_sum_tol_w` (absolute tolerance in W).
    - When `require_branch_powers=True`, complete active-interval A/B branch evidence
      (`branch_evidence_complete == True`) is mandatory; missing, empty, single-sample,
      or truncated branch telemetry fails closed with `verdict = "insufficient_evidence"`.
    - The waveform checks include repeated short shelves and sustained, near-equal
      alternation above trace resolution even when each jump is below `osc_deadband_w`.
    - `max_step_curvature_w_per_s2` checks isolated one-tick jumps. Both adjacent
      changes in secant slope must exceed the curvature limit in opposite directions,
      and the outer slopes must be consistent with the limit over their midpoint span.
      `max_curvature_w_per_s2` independently bounds every change in slope.
    """
    branch_sum_tol = float(branch_sum_tol_w)
    if isinstance(branch_sum_tol_w, (bool, np.bool_)) or not math.isfinite(branch_sum_tol) or branch_sum_tol < 0:
        raise ValueError("branch_sum_tol_w must be finite and nonnegative")
    if max_step_curvature_w_per_s2 is not None and (
        isinstance(max_step_curvature_w_per_s2, (bool, np.bool_))
        or not math.isfinite(max_step_curvature_w_per_s2)
        or max_step_curvature_w_per_s2 < 0
    ):
        raise ValueError("max_step_curvature_w_per_s2 must be finite and nonnegative")

    nonfinite_power_count = 0
    pts: list[tuple[float, float]] = []
    for t_raw, p_raw in applied_powers:
        t_f = float(t_raw)
        p_f = float(p_raw)
        if not (math.isfinite(t_f) and math.isfinite(p_f)):
            nonfinite_power_count += 1
        else:
            pts.append((t_f, p_f))

    branch_pts: list[tuple[float, float, float]] | None = None
    if branch_powers is not None:
        branch_pts = []
        for t_raw, pa_raw, pb_raw in branch_powers:
            t_f = float(t_raw)
            pa_f = float(pa_raw)
            pb_f = float(pb_raw)
            if not (math.isfinite(t_f) and math.isfinite(pa_f) and math.isfinite(pb_f)):
                nonfinite_power_count += 1
            else:
                branch_pts.append((t_f, pa_f, pb_f))

    lc_events: list[tuple[float, str]] = []
    if lifecycle_events is not None:
        for t_raw, label in lifecycle_events:
            t_f = float(t_raw)
            if not math.isfinite(t_f):
                nonfinite_power_count += 1
            else:
                lc_events.append((t_f, str(label).strip().upper()))

    if nonfinite_power_count > 0 or not pts:
        return {
            "engaged": False,
            "engage_time_s": None,
            "active_end_time_s": None,
            "active_duration_s": 0.0,
            "min_active_power_w": 0.0,
            "max_active_power_w": 0.0,
            "zero_drop_count": 0,
            "abrupt_step_count": 0,
            "branch_zero_count": 0,
            "branch_sum_mismatch_count": 0,
            "branch_evidence_complete": False,
            "active_branch_sample_count": 0,
            "nonfinite_power_count": nonfinite_power_count,
            "max_abs_slew_w_per_s": 0.0,
            "max_abs_curvature_w_per_s2": 0.0,
            "total_variation_w": 0.0,
            "sign_flip_count": 0,
            "max_consecutive_sign_flips": 0,
            "sign_flip_density": 0.0,
            "max_subdeadband_sign_flips": 0,
            "alternation_violation": False,
            "curvature_violation": False,
            "max_flat_run_ticks": 0,
            "max_flat_run_s": 0.0,
            "engagement_flat_run_ticks": 0,
            "flat_plateau_count": 0,
            "flat_violation_count": 0,
            "flat_plateau_enforced": bool(
                enforce_no_flat_plateau
                or max_flat_ticks is not None
                or max_flat_duration_s is not None
            ),
            "evidence_status": "insufficient_evidence",
            "verdict": "insufficient_evidence",
            "strictly_continuous_positive": False,
        }

    # Parse explicit lifecycle boundaries
    engage_labels = {"ENGAGE", "ACTIVE_CONTINUOUS_HEATING"}
    end_labels = {
        "TERMINAL_RAMP_DOWN",
        "ZERO_LOAD_COOLDOWN_SETTLE",
        "BASE_SETTLED",
        "RUN_COMPLETE",
        "STOP",
    }
    trip_labels = {"TRIP", "EMERGENCY_TRIP"}

    t_lc_engage: float | None = None
    t_lc_end: float | None = None
    t_lc_trip: float | None = None
    for t_ev, lbl in sorted(lc_events, key=lambda x: x[0]):
        if lbl in engage_labels and t_lc_engage is None:
            t_lc_engage = t_ev
        if lbl in trip_labels and t_lc_trip is None:
            t_lc_trip = t_ev
        if (
            lbl in end_labels
            and t_lc_end is None
            and (t_lc_engage is None or t_ev >= t_lc_engage - 1e-12)
        ):
            t_lc_end = t_ev

    had_trip = t_lc_trip is not None and (t_lc_end is None or t_lc_trip <= t_lc_end + 1e-12)
    thresh = max(0.0, float(engage_threshold_w))

    # Reject zero-length / inverted active intervals when explicit engage & end boundaries are given
    if (
        not had_trip
        and t_lc_engage is not None
        and t_lc_end is not None
        and not (t_lc_end > t_lc_engage + 1e-12)
    ):
        return {
            "engaged": False,
            "engage_time_s": None,
            "active_end_time_s": t_lc_end,
            "active_duration_s": 0.0,
            "min_active_power_w": 0.0,
            "max_active_power_w": 0.0,
            "zero_drop_count": 0,
            "abrupt_step_count": 0,
            "branch_zero_count": 0,
            "branch_sum_mismatch_count": 0,
            "branch_evidence_complete": False,
            "active_branch_sample_count": 0,
            "nonfinite_power_count": 0,
            "max_abs_slew_w_per_s": 0.0,
            "max_abs_curvature_w_per_s2": 0.0,
            "total_variation_w": 0.0,
            "sign_flip_count": 0,
            "max_consecutive_sign_flips": 0,
            "sign_flip_density": 0.0,
            "max_subdeadband_sign_flips": 0,
            "alternation_violation": False,
            "curvature_violation": False,
            "max_flat_run_ticks": 0,
            "max_flat_run_s": 0.0,
            "engagement_flat_run_ticks": 0,
            "flat_plateau_count": 0,
            "flat_violation_count": 0,
            "flat_plateau_enforced": bool(
                enforce_no_flat_plateau
                or max_flat_ticks is not None
                or max_flat_duration_s is not None
            ),
            "evidence_status": "insufficient_evidence",
            "verdict": "insufficient_evidence",
            "strictly_continuous_positive": False,
        }

    upper_eng_search = (
        t_lc_trip if (had_trip and t_lc_trip is not None) else t_lc_end
    )
    i_eng: int | None = None
    if t_lc_engage is not None:
        # When explicit lifecycle engagement (`ACTIVE_CONTINUOUS_HEATING`) is provided, bind
        # directly to the first active sample at `t_lc_engage` (if already >= 1e-3 W, covering
        # smooth 0.02 W starts below `engagement_threshold_w = 0.05 W`), or to the first sample
        # strictly after `t_lc_engage` under the start-of-step acquisition convention (where
        # `t == t_lc_engage` still records pre-advance `0.0 W`). Never skip sub-0.05 W active ticks!
        for idx, (t_s, p_w) in enumerate(pts):
            if upper_eng_search is not None and t_s > upper_eng_search + 1e-12:
                break
            if (t_s >= t_lc_engage - 1e-12 and p_w >= 1e-3) or (t_s > t_lc_engage + 1e-12):
                i_eng = idx
                break
    else:
        for idx, (t_s, p_w) in enumerate(pts):
            if upper_eng_search is not None and t_s > upper_eng_search + 1e-12:
                break
            if p_w >= thresh - 1e-9:
                i_eng = idx
                break

    if i_eng is None:
        verdict_ne: ContinuityVerdict = (
            "emergency_trip"
            if had_trip
            else ("insufficient_evidence" if (t_lc_engage is not None or t_lc_end is not None) else "not_engaged")
        )
        return {
            "engaged": False,
            "engage_time_s": None,
            "active_end_time_s": t_lc_trip if had_trip else t_lc_end,
            "active_duration_s": 0.0,
            "min_active_power_w": 0.0,
            "max_active_power_w": 0.0,
            "zero_drop_count": 0,
            "abrupt_step_count": 0,
            "branch_zero_count": 0,
            "branch_sum_mismatch_count": 0,
            "branch_evidence_complete": False,
            "active_branch_sample_count": 0,
            "nonfinite_power_count": 0,
            "max_abs_slew_w_per_s": 0.0,
            "max_abs_curvature_w_per_s2": 0.0,
            "total_variation_w": 0.0,
            "sign_flip_count": 0,
            "max_consecutive_sign_flips": 0,
            "sign_flip_density": 0.0,
            "max_subdeadband_sign_flips": 0,
            "alternation_violation": False,
            "curvature_violation": False,
            "max_flat_run_ticks": 0,
            "max_flat_run_s": 0.0,
            "engagement_flat_run_ticks": 0,
            "flat_plateau_count": 0,
            "flat_violation_count": 0,
            "flat_plateau_enforced": bool(
                enforce_no_flat_plateau
                or max_flat_ticks is not None
                or max_flat_duration_s is not None
            ),
            "evidence_status": "insufficient_evidence" if verdict_ne == "insufficient_evidence" else "sufficient",
            "verdict": verdict_ne,
            "strictly_continuous_positive": False,
        }

    t_engage = pts[i_eng][0]
    t_final = pts[-1][0]

    # Active interval ends ONLY at explicit lifecycle boundary (or explicit caller stop_tail_s)
    if had_trip and t_lc_trip is not None:
        active = [pt for pt in pts[i_eng:] if pt[0] < t_lc_trip - 1e-12]
        t_end_bound = t_lc_trip
    elif t_lc_end is not None:
        active = [pt for pt in pts[i_eng:] if pt[0] < t_lc_end - 1e-12]
        # Preserve legitimate 1-tick active interval: applied power of `(t_lc_engage, t_lc_end]`
        # is reported at timestamp `t == t_lc_end` under the start-of-step acquisition convention.
        if (
            not active
            and t_lc_engage is not None
            and (t_lc_engage + 1e-12 < pts[i_eng][0] <= t_lc_end + 1e-12)
        ):
            active = [pts[i_eng]]
        t_end_bound = t_lc_end
    elif stop_tail_s is not None and float(stop_tail_s) > 0.0:
        t_cut = max(t_engage, t_final - float(stop_tail_s))
        active = [pt for pt in pts[i_eng:] if pt[0] <= t_cut + 1e-12]
        t_end_bound = t_cut
    else:
        # Zero blind tail truncation: check every single sample to the end!
        active = pts[i_eng:]
        t_end_bound = t_final

    # Fail closed on empty active evidence (NEVER manufacture a synthetic singleton!)
    if not active:
        verdict_empty: ContinuityVerdict = "emergency_trip" if had_trip else "insufficient_evidence"
        return {
            "engaged": False,
            "engage_time_s": None,
            "active_end_time_s": t_end_bound,
            "active_duration_s": 0.0,
            "min_active_power_w": 0.0,
            "max_active_power_w": 0.0,
            "zero_drop_count": 0,
            "abrupt_step_count": 0,
            "branch_zero_count": 0,
            "branch_sum_mismatch_count": 0,
            "branch_evidence_complete": False,
            "active_branch_sample_count": 0,
            "nonfinite_power_count": 0,
            "max_abs_slew_w_per_s": 0.0,
            "max_abs_curvature_w_per_s2": 0.0,
            "total_variation_w": 0.0,
            "sign_flip_count": 0,
            "max_consecutive_sign_flips": 0,
            "sign_flip_density": 0.0,
            "max_subdeadband_sign_flips": 0,
            "alternation_violation": False,
            "curvature_violation": False,
            "max_flat_run_ticks": 0,
            "max_flat_run_s": 0.0,
            "engagement_flat_run_ticks": 0,
            "flat_plateau_count": 0,
            "flat_violation_count": 0,
            "flat_plateau_enforced": bool(
                enforce_no_flat_plateau
                or max_flat_ticks is not None
                or max_flat_duration_s is not None
            ),
            "evidence_status": "insufficient_evidence",
            "verdict": verdict_empty,
            "strictly_continuous_positive": False,
        }

    active_powers = [p for _t, p in active]
    zero_drop_count = 1 if active[0][1] < 1e-3 else 0
    abrupt_step_count = 0
    max_abs_slew = 0.0
    max_abs_curvature = 0.0
    step_curvature_violation = False
    total_variation_w = 0.0
    step_limit = max(0.0, float(max_step_w))
    deadband = max(0.0, float(osc_deadband_w))
    flat_tol = max(0.0, float(flat_plateau_tol_w))
    previous_small_step = 0.0
    small_flip_run = 0
    max_small_flips = 0

    nontrivial_signs: list[int] = []
    slopes: list[tuple[float, float]] = []  # (dt_s, dp/dt)
    for k in range(1, len(active)):
        t_prev, p_prev = active[k - 1]
        t_cur, p_cur = active[k]
        if p_prev >= 1e-3 and p_cur < 1e-3:
            zero_drop_count += 1
        dp_signed = p_cur - p_prev
        dp = abs(dp_signed)
        total_variation_w += dp
        if dp > step_limit + 1e-12:
            abrupt_step_count += 1
        dt = t_cur - t_prev
        if dt > 1e-12:
            slope = dp_signed / dt
            max_abs_slew = max(max_abs_slew, abs(slope))
            if slopes:
                prev_dt, prev_slope = slopes[-1]
                dt_mid = 0.5 * (prev_dt + dt)
                curvature = (slope - prev_slope) / dt_mid
                max_abs_curvature = max(max_abs_curvature, abs(curvature))
                if (
                    max_step_curvature_w_per_s2 is not None
                    and not step_curvature_violation
                    and len(slopes) >= 2
                ):
                    left_dt, left_slope = slopes[-2]
                    left_span = 0.5 * (left_dt + prev_dt)
                    left_curvature = (prev_slope - left_slope) / left_span
                    outer_curvature = (slope - left_slope) / (left_span + dt_mid)
                    limit = max_step_curvature_w_per_s2 + 1e-12
                    step_curvature_violation = bool(
                        left_curvature * curvature < 0.0
                        and min(abs(left_curvature), abs(curvature)) > limit
                        and abs(outer_curvature) <= limit
                    )
            slopes.append((dt, slope))
        if dp > deadband + 1e-15:
            nontrivial_signs.append(1 if dp_signed > 0.0 else -1)

        # The coarse deadband still rejects isolated small fluctuations. A sustained
        # two-level oscillation requires consecutive, opposite, near-equal steps.
        small_step = dp_signed if dt > 1e-12 and flat_tol < dp <= deadband else 0.0
        if (
            small_step * previous_small_step < 0.0
            and abs(small_step + previous_small_step) <= max(flat_tol, 0.05 * dp)
        ):
            small_flip_run += 1
            max_small_flips = max(max_small_flips, small_flip_run)
        else:
            small_flip_run = 0
        previous_small_step = small_step

    sign_flip_count = 0
    cur_consec_flips = 0
    max_consec_flips = 0
    for k in range(1, len(nontrivial_signs)):
        if nontrivial_signs[k] != nontrivial_signs[k - 1]:
            sign_flip_count += 1
            cur_consec_flips += 1
            max_consec_flips = max(max_consec_flips, cur_consec_flips)
        else:
            cur_consec_flips = 0
    n_sign_pairs = max(len(nontrivial_signs) - 1, 0)
    sign_flip_density = (
        float(sign_flip_count) / float(n_sign_pairs) if n_sign_pairs > 0 else 0.0
    )
    consec_flip_limit = max(1, int(max_consecutive_sign_flips))
    density_limit = max(0.0, float(max_sign_flip_density))
    alternation_violation = bool(
        enforce_no_alternation
        and (
            max_consec_flips > consec_flip_limit
            or max_small_flips > consec_flip_limit
            or (n_sign_pairs >= 8 and sign_flip_count >= 6 and sign_flip_density > density_limit + 1e-12)
        )
    )
    curvature_violation = step_curvature_violation or bool(
        max_curvature_w_per_s2 is not None
        and max_abs_curvature > float(max_curvature_w_per_s2) + 1e-12
    )

    # Active flat-plateau diagnostics (catches multi-tick constant-power shelves such as 21-tick 0.05 W)
    eff_flat_tick_limit: int | None = (
        int(max_flat_ticks)
        if max_flat_ticks is not None
        else (10 if enforce_no_flat_plateau else None)
    )
    eff_flat_dur_limit: float | None = (
        float(max_flat_duration_s)
        if max_flat_duration_s is not None
        else (2.0 if enforce_no_flat_plateau else None)
    )
    plateau_enforced = bool(
        enforce_no_flat_plateau
        or max_flat_ticks is not None
        or max_flat_duration_s is not None
    )
    diag_tick_limit = eff_flat_tick_limit if eff_flat_tick_limit is not None else 10
    diag_dur_limit = eff_flat_dur_limit if eff_flat_dur_limit is not None else 2.0
    max_flat_run_ticks = 1 if active else 0
    max_flat_run_s = 0.0
    engagement_flat_run_ticks = 1 if active else 0
    flat_plateau_count = 0
    flat_violation_count = 0
    previous_short_level: float | None = None
    previous_short_jump = 0.0
    repeated_short_jumps = 0
    run_start_idx = 0
    while run_start_idx < len(active):
        run_end_idx = run_start_idx + 1
        p_anchor = active[run_start_idx][1]
        while (
            run_end_idx < len(active)
            and abs(active[run_end_idx][1] - p_anchor) <= flat_tol + 1e-15
            and abs(active[run_end_idx][1] - active[run_end_idx - 1][1]) <= flat_tol + 1e-15
        ):
            run_end_idx += 1
        run_ticks = run_end_idx - run_start_idx
        run_dur = max(0.0, active[run_end_idx - 1][0] - active[run_start_idx][0])
        if run_start_idx == 0:
            engagement_flat_run_ticks = run_ticks
        max_flat_run_ticks = max(max_flat_run_ticks, run_ticks)
        max_flat_run_s = max(max_flat_run_s, run_dur)
        if run_ticks > diag_tick_limit or run_dur > diag_dur_limit + 1e-12:
            flat_plateau_count += 1
        if plateau_enforced:
            exceeds_ticks = (
                eff_flat_tick_limit is not None and run_ticks > eff_flat_tick_limit
            )
            exceeds_dur = (
                eff_flat_dur_limit is not None and run_dur > eff_flat_dur_limit + 1e-12
            )
            if exceeds_ticks or exceeds_dur:
                flat_violation_count += 1
        short_shelf = 3 <= run_ticks <= diag_tick_limit and run_dur <= diag_dur_limit + 1e-12
        if short_shelf and previous_short_level is not None:
            jump = p_anchor - previous_short_level
            if abs(jump) > flat_tol:
                if abs(jump - previous_short_jump) <= max(flat_tol, 0.05 * abs(jump)):
                    repeated_short_jumps += 1
                else:
                    repeated_short_jumps = 1
                # Four adjacent short shelves with repeatably equal signed jumps.
                if repeated_short_jumps == 3:
                    flat_plateau_count += 1
                    if plateau_enforced:
                        flat_violation_count += 1
            else:
                repeated_short_jumps = 0
            previous_short_jump = jump
        else:
            previous_short_jump = 0.0
            repeated_short_jumps = 0
        previous_short_level = p_anchor if short_shelf else None
        run_start_idx = run_end_idx

    t_hi_active = active[-1][0]
    active_branches: list[tuple[float, float, float]] = []
    branch_zero_count = 0
    branch_sum_mismatches: set[float] = set()
    branch_evidence_complete = False
    if branch_pts is not None:
        active_branches = sorted(
            (
                pt
                for pt in branch_pts
                if (t_engage - 1e-12) <= pt[0] <= (t_hi_active + 1e-12)
            ),
            key=lambda x: x[0],
        )
        branches_at_time: dict[float, tuple[float, float]] = {}
        for t_b, pa_b, pb_b in active_branches:
            if pa_b <= 1e-9 or pb_b <= 1e-9:
                branch_zero_count += 1
            if branches_at_time.setdefault(t_b, (pa_b, pb_b)) != (pa_b, pb_b):
                branch_sum_mismatches.add(t_b)

        if active_branches:
            active_dts = sorted(
                active[k][0] - active[k - 1][0]
                for k in range(1, len(active))
                if active[k][0] - active[k - 1][0] > 1e-12
            )
            if active_dts:
                mid_i = len(active_dts) // 2
                active_median_dt = (
                    active_dts[mid_i]
                    if len(active_dts) % 2 == 1
                    else 0.5 * (active_dts[mid_i - 1] + active_dts[mid_i])
                )
                match_tol = max(1e-6, 0.45 * active_median_dt)
            else:
                match_tol = 1e-6

            branch_ts = list(branches_at_time)
            n_b = len(branch_ts)
            j_b = 0
            all_matched = True
            for t_total, p_total in active:
                while j_b + 1 < n_b and abs(branch_ts[j_b + 1] - t_total) <= abs(branch_ts[j_b] - t_total):
                    j_b += 1
                t_branches = branch_ts[j_b]
                p_a, p_b = branches_at_time[t_branches]
                if abs(t_branches - t_total) > match_tol:
                    all_matched = False
                    continue
                if abs(p_total - (p_a + p_b)) > branch_sum_tol:
                    branch_sum_mismatches.add(t_branches)
            branch_evidence_complete = (
                all_matched and n_b >= len(active)
                and abs(branch_ts[0] - t_engage) <= 1e-6
                and abs(branch_ts[-1] - t_hi_active) <= 1e-6
            )

    evidence_status = "sufficient"
    if had_trip:
        verdict: ContinuityVerdict = "emergency_trip"
    elif zero_drop_count > 0 or branch_zero_count > 0:
        verdict = "premature_zero_violation"
    elif require_branch_powers and not branch_evidence_complete:
        evidence_status = "insufficient_evidence"
        verdict = "insufficient_evidence"
    elif branch_sum_mismatches:
        evidence_status = "insufficient_evidence"
        verdict = "branch_power_sum_mismatch"
    elif abrupt_step_count > 0:
        verdict = "abrupt_step_violation"
    elif plateau_enforced and flat_violation_count > 0:
        verdict = "flat_plateau_violation"
    elif alternation_violation:
        verdict = "oscillatory_alternation_violation"
    elif curvature_violation:
        verdict = "curvature_violation"
    else:
        verdict = "nominal_continuous"

    return {
        "engaged": True,
        "engage_time_s": t_engage,
        "active_end_time_s": float(min(active[-1][0], t_end_bound)),
        "active_duration_s": max(0.0, active[-1][0] - t_engage),
        "min_active_power_w": min(active_powers),
        "max_active_power_w": max(active_powers),
        "zero_drop_count": zero_drop_count,
        "abrupt_step_count": abrupt_step_count,
        "branch_zero_count": branch_zero_count,
        "branch_sum_mismatch_count": len(branch_sum_mismatches),
        "branch_evidence_complete": bool(branch_evidence_complete),
        "active_branch_sample_count": len(active_branches),
        "nonfinite_power_count": 0,
        "max_abs_slew_w_per_s": max_abs_slew,
        "max_abs_curvature_w_per_s2": float(max_abs_curvature),
        "total_variation_w": float(total_variation_w),
        "sign_flip_count": int(sign_flip_count),
        "max_consecutive_sign_flips": int(max_consec_flips),
        "sign_flip_density": float(sign_flip_density),
        "max_subdeadband_sign_flips": int(max_small_flips),
        "alternation_violation": bool(alternation_violation),
        "curvature_violation": bool(curvature_violation),
        "max_flat_run_ticks": int(max_flat_run_ticks),
        "max_flat_run_s": float(max_flat_run_s),
        "engagement_flat_run_ticks": int(engagement_flat_run_ticks),
        "flat_plateau_count": int(flat_plateau_count),
        "flat_violation_count": int(flat_violation_count),
        "flat_plateau_enforced": bool(plateau_enforced),
        "evidence_status": evidence_status,
        "verdict": verdict,
        "strictly_continuous_positive": (verdict == "nominal_continuous"),
    }


class B0StationaryController:
    """Classical descending stationary-shelf baseline (`B0_stationary`).

    Visits `[240, 140, 70, 30, 14, 6, 4.5]` K in strictly descending order:
    - Holds constant shelf power matching nominal cooler capacity (within safe hardware limits).
    - Detects physically unreachable warm shelves when saturated at max safe power and T2 keeps
      dropping below the target shelf (so warm shelves above 38.88 W never hang the campaign).
    - Requires strict `|dT2/dt|` and `|dH_fix/dt|` stability dwell before recording each reachable
      shelf and stepping downward.
    """

    name: str = "B0_stationary"

    def __init__(
        self,
        shelves_k: tuple[float, ...] = (240.0, 140.0, 70.0, 30.0, 14.0, 6.0, 4.5),
        dwell_s: float = 120.0,
        slope_limit_k_per_min: float = 0.04,
        dh_dt_limit_w: float = 0.10,
        max_shelf_s: float = 2400.0,
        estimator: BeliefEstimatorProtocol | None = None,
    ) -> None:
        self._shelves_k = tuple(sorted((float(t) for t in shelves_k), reverse=True))
        self._dwell_s = max(float(dwell_s), 5.0)
        self._slope_limit = max(float(slope_limit_k_per_min), 1e-4)
        self._dh_dt_limit = max(float(dh_dt_limit_w), 1e-4)
        self._max_shelf_s = max(float(max_shelf_s), self._dwell_s)
        self._external_estimator = estimator

        self._config: PlantConfig = PlantConfig()
        self._estimator: Any = estimator if estimator is not None else OnlineEnthalpyQ2Estimator()
        self._stability: _CausalStabilityTracker = _CausalStabilityTracker(self._config)
        self._belief: BeliefSnapshot = OnlineEnthalpyQ2Estimator().snapshot()

        self._shelf_idx: int = 0
        self._phase: str = "approach"  # "approach" | "hold" | "done"
        self._shelf_enter_s: float = 0.0
        self._stable_accum_s: float = 0.0
        self._last_step_s: float = 0.0
        self._completed_shelves: list[dict[str, float]] = []
        self._unreachable_shelves_k: list[float] = []

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = (
            self._external_estimator if self._external_estimator is not None else OnlineEnthalpyQ2Estimator()
        )
        if hasattr(self._estimator, "reset"):
            self._estimator.reset(config)
        self._stability = _CausalStabilityTracker(config, window_s=60.0)
        if hasattr(self._estimator, "snapshot"):
            self._belief = self._estimator.snapshot()
        elif hasattr(self._estimator, "belief"):
            self._belief = self._estimator.belief()
        else:
            self._belief = OnlineEnthalpyQ2Estimator().snapshot()

        self._shelf_idx = 0
        self._phase = "approach" if self._shelves_k else "done"
        self._shelf_enter_s = 0.0
        self._stable_accum_s = 0.0
        self._last_step_s = 0.0
        self._completed_shelves = []
        self._unreachable_shelves_k = []

    @property
    def completed_shelves(self) -> tuple[dict[str, float], ...]:
        return tuple(self._completed_shelves)

    @property
    def unreachable_shelves_k(self) -> tuple[float, ...]:
        return tuple(self._unreachable_shelves_k)

    def _advance_shelf(self, now_s: float) -> None:
        self._shelf_idx += 1
        self._stable_accum_s = 0.0
        self._shelf_enter_s = now_s
        if self._shelf_idx >= len(self._shelves_k):
            self._phase = "done"
        else:
            # Stay in "hold" directly when stepping down between reachable shelves (strictly descending power!)
            target_next = self._shelves_k[self._shelf_idx]
            if prior_q2_curve_w(target_next) <= self._config.p_max_w:
                self._phase = "hold"
            else:
                self._phase = "approach"

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        return _with_actuator_mode(self._step_inner(state, new_events, ledger), state, self._config)

    def _step_inner(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        self._stability.update(state, new_events)
        self._belief = self._estimator.update(state, new_events, ledger)

        dt_s = max(0.0, state.now_s - self._last_step_s)
        self._last_step_s = state.now_s
        t2 = state.t2_latest_k

        if self._phase == "done" or t2 is None:
            stop = _make_stopping_decision(
                self._belief,
                self._config,
                finished=(self._phase == "done"),
                finish_reason=(
                    f"B0 completed {len(self._completed_shelves)} shelves "
                    f"({len(self._unreachable_shelves_k)} power-limited warm shelves skipped)"
                    if self._phase == "done"
                    else "waiting_for_initial_T2"
                ),
            )
            return ControlAction(
                power_w=0.0,
                mode="stop" if self._phase == "done" else "free",
                reason=stop.reason,
                menu_id="b0_stop" if self._phase == "done" else "b0_wait",
                stopping_decision=stop,
                evidence_event_count=ledger.unique_count,
            )

        target_t = self._shelves_k[self._shelf_idx]
        p_nom = prior_q2_curve_w(target_t)
        p_safe_cap = _safe_heater_power_cap(state, self._config, self._config.p_max_w)
        p_shelf = min(p_nom, p_safe_cap)

        if self._phase == "approach":
            margin_k = max(2.0, min(6.0, 0.05 * target_t))
            if t2 <= target_t + margin_k:
                self._phase = "hold"
                self._shelf_enter_s = state.now_s
                self._stable_accum_s = 0.0
            else:
                stop = _make_stopping_decision(
                    self._belief, self._config, finished=False, finish_reason=f"approach_{target_t:g}K"
                )
                return ControlAction(
                    power_w=0.0,
                    mode="free",
                    reason=f"B0 free approach toward {target_t:g} K (T2={t2:.2f} K)",
                    menu_id=f"b0_approach_{target_t:g}K",
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                )

        # Hold phase at constant shelf power p_shelf
        elapsed_shelf = state.now_s - self._shelf_enter_s
        slope_span = 120.0 if elapsed_shelf >= 120.0 else 60.0
        slope = self._stability.ols_t2_slope_k_per_min(span_s=slope_span)
        bal = self._stability.window_balance(span_s=60.0)

        # Honest saturation check: if shelf power is capped below cooler capacity and T2 falls well below target
        saturated = p_nom > p_safe_cap + 0.25
        if (
            saturated
            and elapsed_shelf >= 60.0
            and t2 < target_t - max(6.0, 0.05 * target_t)
            and slope is not None
            and slope < -0.12
        ):
            self._unreachable_shelves_k.append(target_t)
            self._advance_shelf(state.now_s)
            if self._phase == "done":
                stop = _make_stopping_decision(
                    self._belief, self._config, finished=True, finish_reason="B0_all_shelves_done"
                )
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=stop.reason,
                    menu_id="b0_stop",
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                )
            next_t = self._shelves_k[self._shelf_idx]
            # Approach the next shelf freely if still well above it
            if t2 > next_t + max(4.0, 0.06 * next_t):
                self._phase = "approach"
            stop = _make_stopping_decision(
                self._belief, self._config, finished=False, finish_reason=f"skip_saturated_{target_t:g}K"
            )
            return ControlAction(
                power_w=0.0 if self._phase == "approach" else min(prior_q2_curve_w(next_t), p_safe_cap),
                mode="free" if self._phase == "approach" else "stationary_shelf",
                reason=f"B0 shelf {target_t:g} K exceeds hardware power envelope; advancing to {next_t:g} K",
                menu_id=f"b0_skip_{target_t:g}K",
                stopping_decision=stop,
                evidence_event_count=ledger.unique_count,
            )

        # Strict stability dwell check (|dT2/dt| and |dH_fix/dt|)
        is_stable = (
            elapsed_shelf >= 60.0
            and slope is not None
            and abs(slope) <= self._slope_limit
            and bal is not None
            and abs(bal["dh_fix_dt_w"]) <= self._dh_dt_limit
        )
        if is_stable:
            self._stable_accum_s += dt_s
        else:
            self._stable_accum_s = 0.0

        if self._stable_accum_s >= self._dwell_s or elapsed_shelf >= self._max_shelf_s:
            self._completed_shelves.append(
                {
                    "target_k": target_t,
                    "settled_t2_k": t2,
                    "power_w": p_shelf,
                    "time_s": state.now_s,
                    "timed_out": float(self._stable_accum_s < self._dwell_s),
                }
            )
            self._advance_shelf(state.now_s)
            if self._phase == "done":
                stop = _make_stopping_decision(
                    self._belief,
                    self._config,
                    finished=True,
                    finish_reason=f"B0 completed {len(self._completed_shelves)} stationary shelves",
                )
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason=stop.reason,
                    menu_id="b0_stop",
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                )

        cur_target = self._shelves_k[self._shelf_idx]
        cur_p = min(prior_q2_curve_w(cur_target), _safe_heater_power_cap(state, self._config, self._config.p_max_w))
        stop = _make_stopping_decision(
            self._belief, self._config, finished=False, finish_reason=f"shelf_{cur_target:g}K"
        )
        return ControlAction(
            power_w=cur_p,
            mode="stationary_shelf",
            reason=f"B0 stationary shelf {cur_target:g} K (P={cur_p:.2f} W, dwell={self._stable_accum_s:.0f}/{self._dwell_s:.0f} s)",
            menu_id=f"b0_shelf_{cur_target:g}K",
            stopping_decision=stop,
            evidence_event_count=ledger.unique_count,
        )

    def belief(self) -> BeliefSnapshot:
        return self._belief


class B1FreeCooldownController:
    """Zero-heater pure non-stationary free cooldown baseline (`B1_free`).

    Maintains `0 W` heater power until cold-end base settlement (`T2 <= 6.5 K` and
    `|dT2/dt| <= 0.02 K/min` continuously for 180 s).
    """

    name: str = "B1_free"

    def __init__(
        self,
        t_cold_k: float = 6.5,
        slope_limit_k_per_min: float = 0.02,
        settle_dwell_s: float = 180.0,
        estimator: BeliefEstimatorProtocol | None = None,
    ) -> None:
        self._t_cold_k = float(t_cold_k)
        self._slope_limit = max(float(slope_limit_k_per_min), 1e-4)
        self._settle_dwell_s = max(float(settle_dwell_s), 5.0)
        self._external_estimator = estimator

        self._config: PlantConfig = PlantConfig()
        self._estimator: Any = estimator if estimator is not None else OnlineEnthalpyQ2Estimator()
        self._stability: _CausalStabilityTracker = _CausalStabilityTracker(self._config)
        self._belief: BeliefSnapshot = OnlineEnthalpyQ2Estimator().snapshot()
        self._settle_accum_s: float = 0.0
        self._last_step_s: float = 0.0
        self._done: bool = False

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = (
            self._external_estimator if self._external_estimator is not None else OnlineEnthalpyQ2Estimator()
        )
        if hasattr(self._estimator, "reset"):
            self._estimator.reset(config)
        self._stability = _CausalStabilityTracker(config, window_s=60.0)
        if hasattr(self._estimator, "snapshot"):
            self._belief = self._estimator.snapshot()
        elif hasattr(self._estimator, "belief"):
            self._belief = self._estimator.belief()
        else:
            self._belief = OnlineEnthalpyQ2Estimator().snapshot()
        self._settle_accum_s = 0.0
        self._last_step_s = 0.0
        self._done = False

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        self._stability.update(state, new_events)
        self._belief = self._estimator.update(state, new_events, ledger)

        dt_s = max(0.0, state.now_s - self._last_step_s)
        self._last_step_s = state.now_s
        t2 = state.t2_latest_k

        if not self._done and t2 is not None and state.now_s >= 180.0:
            slope = self._stability.ols_t2_slope_k_per_min(span_s=180.0)
            if t2 <= self._t_cold_k and slope is not None and abs(slope) <= self._slope_limit:
                self._settle_accum_s += dt_s
            else:
                self._settle_accum_s = 0.0
            if self._settle_accum_s >= self._settle_dwell_s:
                self._done = True

        stop = _make_stopping_decision(
            self._belief,
            self._config,
            finished=self._done,
            finish_reason=(
                f"B1 cold-end base settled (T2={t2:.2f} K for {self._settle_dwell_s:.0f} s)"
                if self._done and t2 is not None
                else "B1 free cooldown in progress"
            ),
        )
        mode: ActionMode = "stop" if self._done else "free"
        return _with_actuator_mode(
            ControlAction(
                power_w=0.0,
                mode=mode,
                reason=stop.reason,
                menu_id="b1_stop" if self._done else "b1_free",
                stopping_decision=stop,
                evidence_event_count=ledger.unique_count,
            ),
            state,
            self._config,
        )

    def belief(self) -> BeliefSnapshot:
        return self._belief


class B2CvtlController:
    """Existing CVTL `VirtualBody` controller (`B2_cvtl`) with optional descending `ColdConfirm`.

    Engages an implicit backward-Euler OFHC Cu `VirtualBody` with cold-end capacity floor `C_min`
    once `T2 <= t_engage_k` (default 210 K so heater stays < 300 K even at weak contact), then
    optionally executes strictly descending `ColdConfirm` shelves `(2.5, 0.0)` W with zero upward
    power reversal.
    """

    name: str = "B2_cvtl"

    def __init__(
        self,
        body_material: str = "copper_ofhc",
        body_mass_kg: float = 1.8,
        bridge_g_w_per_k: float = 1.8,
        min_heat_capacity_j_per_k: float = 120.0,
        p_max_w: float = 26.0,
        t_engage_k: float = 210.0,
        cold_entry_k: float = 6.5,
        cold_q_finish_w: float = 3.0,
        cold_confirm_points_w: tuple[float, ...] = (2.5, 0.0),
        confirm_dwell_s: float = 120.0,
        confirm_slope_limit_k_per_min: float = 0.03,
        confirm_dh_dt_limit_w: float = 0.08,
        max_confirm_shelf_s: float = 900.0,
        estimator: BeliefEstimatorProtocol | None = None,
    ) -> None:
        self._body_material = body_material
        self._body_mass_kg = float(body_mass_kg)
        self._bridge_g = float(bridge_g_w_per_k)
        self._min_c = float(min_heat_capacity_j_per_k)
        self._p_max_w = float(p_max_w)
        self._t_engage_k = float(t_engage_k)
        self._cold_entry_k = float(cold_entry_k)
        self._cold_q_finish_w = float(cold_q_finish_w)
        # Ensure configured ColdConfirm shelves are strictly non-increasing
        self._cold_confirm_points_w = tuple(sorted((max(0.0, float(p)) for p in cold_confirm_points_w), reverse=True))
        self._confirm_dwell_s = max(float(confirm_dwell_s), 5.0)
        self._confirm_slope_limit = max(float(confirm_slope_limit_k_per_min), 1e-4)
        self._confirm_dh_limit = max(float(confirm_dh_dt_limit_w), 1e-4)
        self._max_confirm_shelf_s = max(float(max_confirm_shelf_s), self._confirm_dwell_s)
        self._external_estimator = estimator

        self._config: PlantConfig = PlantConfig()
        self._estimator: Any = estimator if estimator is not None else OnlineEnthalpyQ2Estimator()
        self._stability: _CausalStabilityTracker = _CausalStabilityTracker(self._config)
        self._belief: BeliefSnapshot = OnlineEnthalpyQ2Estimator().snapshot()

        self._phase: str = "armed"  # "armed" | "running" | "cold_confirm" | "done"
        self._vb: VirtualBody | None = None
        self._engage_time_s: float = 0.0
        self._last_step_s: float = 0.0
        self._confirm_idx: int = 0
        self._confirm_enter_s: float = 0.0
        self._confirm_stable_s: float = 0.0
        self._confirm_ceiling_w: float = math.inf

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = (
            self._external_estimator if self._external_estimator is not None else OnlineEnthalpyQ2Estimator()
        )
        if hasattr(self._estimator, "reset"):
            self._estimator.reset(config)
        self._stability = _CausalStabilityTracker(config, window_s=60.0)
        if hasattr(self._estimator, "snapshot"):
            self._belief = self._estimator.snapshot()
        elif hasattr(self._estimator, "belief"):
            self._belief = self._estimator.belief()
        else:
            self._belief = OnlineEnthalpyQ2Estimator().snapshot()

        self._phase = "armed"
        self._vb = None
        self._engage_time_s = 0.0
        self._last_step_s = 0.0
        self._confirm_idx = 0
        self._confirm_enter_s = 0.0
        self._confirm_stable_s = 0.0
        self._confirm_ceiling_w = math.inf

    @property
    def virtual_body(self) -> VirtualBody | None:
        return self._vb

    @property
    def phase(self) -> str:
        return self._phase

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        return _with_actuator_mode(self._step_inner(state, new_events, ledger), state, self._config)

    def _step_inner(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        self._stability.update(state, new_events)
        self._belief = self._estimator.update(state, new_events, ledger)

        dt_s = max(0.0, state.now_s - self._last_step_s)
        self._last_step_s = state.now_s
        t2 = state.t2_latest_k

        if t2 is None:
            stop = _make_stopping_decision(
                self._belief, self._config, finished=False, finish_reason="B2 waiting for initial T2"
            )
            return ControlAction(
                power_w=0.0,
                mode="free",
                reason=stop.reason,
                menu_id="b2_wait",
                stopping_decision=stop,
                evidence_event_count=ledger.unique_count,
            )

        if self._phase == "armed":
            if t2 <= self._t_engage_k:
                self._vb = VirtualBody(
                    material=self._body_material,
                    mass_kg=self._body_mass_kg,
                    body_heat_w=0.0,
                    bridge=BridgeModel.constant(self._bridge_g),
                    initial_temp_k=t2,
                    min_heat_capacity_j_per_k=self._min_c,
                )
                self._phase = "running"
                self._engage_time_s = state.now_s
            else:
                stop = _make_stopping_decision(
                    self._belief,
                    self._config,
                    finished=False,
                    finish_reason=f"B2 armed waiting for T2 <= {self._t_engage_k:g} K",
                )
                return ControlAction(
                    power_w=0.0,
                    mode="free",
                    reason=stop.reason,
                    menu_id="b2_armed",
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                )

        if self._phase == "running":
            assert self._vb is not None
            p_safe_cap = _safe_heater_power_cap(state, self._config, self._p_max_w)
            q_hi = min(p_safe_cap, state.last_applied_power_w + self._config.slew_up_w_per_s * max(dt_s, 1e-6))
            q_lo = max(0.0, state.last_applied_power_w - self._config.slew_down_w_per_s * max(dt_s, 1e-6))
            q_lo = min(q_lo, q_hi)
            q_vb = self._vb.step_bounded(t2, dt_s, q_min_w=q_lo, q_max_w=q_hi)
            q_cmd = min(max(0.0, q_vb), q_hi)

            # Cold-end transition check
            if (
                state.now_s - self._engage_time_s >= 120.0
                and t2 <= self._cold_entry_k
                and q_cmd <= self._cold_q_finish_w
            ):
                if self._cold_confirm_points_w:
                    self._phase = "cold_confirm"
                    self._confirm_idx = 0
                    self._confirm_enter_s = state.now_s
                    self._confirm_stable_s = 0.0
                    # Strict no-reversal ceiling anchored to current power at ColdConfirm entry
                    self._confirm_ceiling_w = min(q_cmd, state.last_applied_power_w)
                else:
                    self._phase = "done"

            if self._phase == "running":
                stop = _make_stopping_decision(
                    self._belief,
                    self._config,
                    finished=False,
                    finish_reason=f"B2 VirtualBody running (T_vb={self._vb.temperature_k:.2f} K)",
                )
                return ControlAction(
                    power_w=q_cmd,
                    mode="virtual_body",
                    reason=f"B2 VirtualBody discharge (T_vb={self._vb.temperature_k:.2f} K, q={q_cmd:.2f} W)",
                    menu_id="b2_virtual_body",
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                )

        if self._phase == "cold_confirm":
            raw_shelf_p = self._cold_confirm_points_w[self._confirm_idx]
            p_safe_cap = _safe_heater_power_cap(state, self._config, self._p_max_w)
            capped_p = min(raw_shelf_p, self._confirm_ceiling_w, p_safe_cap)
            no_rev_capped = raw_shelf_p > self._confirm_ceiling_w + 1e-9
            # Tighten monotone ceiling so power can NEVER increase during ColdConfirm
            self._confirm_ceiling_w = min(self._confirm_ceiling_w, capped_p)

            elapsed = state.now_s - self._confirm_enter_s
            slope_span = 120.0 if elapsed >= 120.0 else 60.0
            slope = self._stability.ols_t2_slope_k_per_min(span_s=slope_span)
            bal = self._stability.window_balance(span_s=60.0)
            is_stable = (
                elapsed >= 60.0
                and slope is not None
                and abs(slope) <= self._confirm_slope_limit
                and bal is not None
                and abs(bal["dh_fix_dt_w"]) <= self._confirm_dh_limit
            )
            if is_stable:
                self._confirm_stable_s += dt_s
            else:
                self._confirm_stable_s = 0.0

            if self._confirm_stable_s >= self._confirm_dwell_s or elapsed >= self._max_confirm_shelf_s:
                self._confirm_idx += 1
                self._confirm_enter_s = state.now_s
                self._confirm_stable_s = 0.0
                if self._confirm_idx >= len(self._cold_confirm_points_w):
                    self._phase = "done"

            if self._phase == "cold_confirm":
                stop = _make_stopping_decision(
                    self._belief,
                    self._config,
                    finished=False,
                    finish_reason=f"B2 ColdConfirm shelf {self._confirm_idx + 1}/{len(self._cold_confirm_points_w)}",
                )
                return ControlAction(
                    power_w=capped_p,
                    mode="cold_shelf",
                    reason=(
                        f"B2 ColdConfirm shelf P={capped_p:.2f} W "
                        f"(dwell={self._confirm_stable_s:.0f}/{self._confirm_dwell_s:.0f} s)"
                    ),
                    menu_id=f"b2_cold_confirm_{self._confirm_idx}",
                    no_reversal_capped=no_rev_capped,
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                )

        # Done phase
        stop = _make_stopping_decision(
            self._belief,
            self._config,
            finished=True,
            finish_reason="B2 VirtualBody + ColdConfirm completed",
        )
        return ControlAction(
            power_w=0.0,
            mode="stop",
            reason=stop.reason,
            menu_id="b2_stop",
            stopping_decision=stop,
            evidence_event_count=ledger.unique_count,
        )

    def belief(self) -> BeliefSnapshot:
        return self._belief


class SnodgrassDerivController:
    """Published smooth continuous derivative virtual-mass comparator (`Snodgrass_deriv`).

    Implements Snodgrass et al. (2024) Eq. S14 with zero VirtualBody memory:
    - Computes causal trailing OLS cooling rate ``r = max(0, -dT2/dt)`` [K/s], refreshed every
      ``update_period_s``.
    - Once ``T2 <= t_engage_k``, smoothly ramps engagement factor ``alpha`` over ``smooth_engage_s``
      using a C^1 cosine ramp and commands ``P = max(min_active_power_w, alpha * C_virt(T2) * r)``,
      where ``C_virt(T2) = max(m_virt * c_p,Cu(T2), min_heat_capacity_j_per_k)``.
    - Maintains strictly positive smooth heating after engagement (no deliberate drops to 0 W,
      no pulses, no mid-descent shelves), clipped by hardware thermal cap and plant slew limits.
    - Terminates cleanly once ``T2 <= t_cold_done_k`` and ``|dT2/dt| <= 0.03 K/min`` continuously
      for ``cold_settle_s``, or when the run horizon is reached.
    """

    name: str = "Snodgrass_deriv"

    def __init__(
        self,
        body_mass_kg: float = 0.55,
        min_heat_capacity_j_per_k: float = 18.0,
        p_max_w: float = 24.0,
        t_engage_k: float = 160.0,
        slope_window_s: float = 20.0,
        update_period_s: float = 2.0,
        smooth_engage_s: float = 30.0,
        min_active_power_w: float = 0.05,
        t_cold_done_k: float = 3.6,
        cold_settle_s: float = 90.0,
        estimator: BeliefEstimatorProtocol | None = None,
    ) -> None:
        self._body_mass_kg = max(float(body_mass_kg), 1e-6)
        self._min_c = max(float(min_heat_capacity_j_per_k), 0.0)
        self._p_max_w = max(float(p_max_w), 0.0)
        self._t_engage_k = float(t_engage_k)
        self._slope_window_s = max(float(slope_window_s), 5.0)
        self._update_period_s = max(float(update_period_s), 0.1)
        self._smooth_engage_s = max(float(smooth_engage_s), 1e-3)
        self._min_active_power_w = max(float(min_active_power_w), 0.0)
        self._t_cold_done_k = float(t_cold_done_k)
        self._cold_settle_s = max(float(cold_settle_s), 5.0)
        self._external_estimator = estimator

        self._config: PlantConfig = PlantConfig()
        self._estimator: Any = estimator if estimator is not None else OnlineEnthalpyQ2Estimator()
        self._stability: _CausalStabilityTracker = _CausalStabilityTracker(self._config)
        self._belief: BeliefSnapshot = OnlineEnthalpyQ2Estimator().snapshot()

        self._phase: str = "armed"  # "armed" | "running" | "done"
        self._engage_time_s: float = 0.0
        self._last_step_s: float = 0.0
        self._last_rate_update_s: float = -math.inf
        self._cached_rate_k_per_s: float = 0.0
        self._cold_settle_accum_s: float = 0.0

    def reset(self, config: PlantConfig) -> None:
        self._config = config
        self._estimator = (
            self._external_estimator if self._external_estimator is not None else OnlineEnthalpyQ2Estimator()
        )
        if hasattr(self._estimator, "reset"):
            self._estimator.reset(config)
        self._stability = _CausalStabilityTracker(
            config,
            window_s=max(self._slope_window_s, 20.0),
            max_span_s=max(180.0, self._slope_window_s, self._cold_settle_s),
        )
        if hasattr(self._estimator, "snapshot"):
            self._belief = self._estimator.snapshot()
        elif hasattr(self._estimator, "belief"):
            self._belief = self._estimator.belief()
        else:
            self._belief = OnlineEnthalpyQ2Estimator().snapshot()

        self._phase = "armed"
        self._engage_time_s = 0.0
        self._last_step_s = 0.0
        self._last_rate_update_s = -math.inf
        self._cached_rate_k_per_s = 0.0
        self._cold_settle_accum_s = 0.0

    @property
    def phase(self) -> str:
        return self._phase

    def step(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        return _with_actuator_mode(self._step_inner(state, new_events, ledger), state, self._config)

    def _step_inner(
        self,
        state: PlantState,
        new_events: list[InputEvent],
        ledger: ObservationLedger,
    ) -> ControlAction:
        self._stability.update(state, new_events)
        self._belief = self._estimator.update(state, new_events, ledger)

        dt_s = max(0.0, state.now_s - self._last_step_s)
        self._last_step_s = state.now_s
        t2 = state.t2_latest_k

        if state.done or state.now_s >= self._config.max_horizon_s - 1e-9:
            self._phase = "done"

        if self._phase == "done" or t2 is None:
            stop = _make_stopping_decision(
                self._belief,
                self._config,
                finished=(self._phase == "done"),
                finish_reason=(
                    f"Snodgrass_deriv completed (T2={t2:.2f} K)"
                    if self._phase == "done" and t2 is not None
                    else "Snodgrass_deriv waiting for initial T2"
                ),
            )
            return ControlAction(
                power_w=0.0,
                mode="stop" if self._phase == "done" else "free",
                reason=stop.reason,
                menu_id="snodgrass_stop" if self._phase == "done" else "snodgrass_wait",
                stopping_decision=stop,
                evidence_event_count=ledger.unique_count,
            )

        if self._phase == "armed":
            if t2 <= self._t_engage_k:
                self._phase = "running"
                self._engage_time_s = state.now_s
                self._last_rate_update_s = -math.inf
                self._cold_settle_accum_s = 0.0
            else:
                stop = _make_stopping_decision(
                    self._belief,
                    self._config,
                    finished=False,
                    finish_reason=f"Snodgrass_deriv armed waiting for T2 <= {self._t_engage_k:g} K",
                )
                return ControlAction(
                    power_w=0.0,
                    mode="free",
                    reason=stop.reason,
                    menu_id="snodgrass_armed",
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                )

        # Refresh causal trailing OLS cooling rate r = max(0, -dT2/dt) [K/s] every update_period_s
        if (state.now_s - self._last_rate_update_s) >= self._update_period_s - 1e-9:
            slope_k_per_min = self._stability.ols_t2_slope_k_per_min(span_s=self._slope_window_s)
            if slope_k_per_min is not None:
                self._cached_rate_k_per_s = max(0.0, -slope_k_per_min / 60.0)
            self._last_rate_update_s = state.now_s

        # Check cold-end settlement termination
        settle_span = min(60.0, self._cold_settle_s)
        settle_slope = self._stability.ols_t2_slope_k_per_min(span_s=settle_span)
        if t2 <= self._t_cold_done_k and settle_slope is not None and abs(settle_slope) <= 0.03:
            self._cold_settle_accum_s += dt_s
        else:
            self._cold_settle_accum_s = 0.0

        if self._cold_settle_accum_s >= self._cold_settle_s:
            self._phase = "done"
            stop = _make_stopping_decision(
                self._belief,
                self._config,
                finished=True,
                finish_reason=(
                    f"Snodgrass_deriv cold settled (T2={t2:.2f} K for {self._cold_settle_s:.0f} s)"
                ),
            )
            return ControlAction(
                power_w=0.0,
                mode="stop",
                reason=stop.reason,
                menu_id="snodgrass_stop",
                stopping_decision=stop,
                evidence_event_count=ledger.unique_count,
            )

        # Smooth cosine engagement ramp alpha in [0, 1] over smooth_engage_s
        u = min(max((state.now_s - self._engage_time_s) / self._smooth_engage_s, 0.0), 1.0)
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        c_virt = max(self._body_mass_kg * specific_heat_j_kg_k("copper_ofhc", t2), self._min_c)
        p_raw = max(self._min_active_power_w, alpha * c_virt * self._cached_rate_k_per_s)

        # Clip by safe heater thermal cap and plant slew limits
        p_safe_cap = _safe_heater_power_cap(state, self._config, self._p_max_w)
        dt_eff = max(dt_s, 1e-6)
        p_prev = max(0.0, state.last_applied_power_w)
        p_hi = min(p_safe_cap, p_prev + self._config.slew_up_w_per_s * dt_eff)
        p_lo = max(0.0, p_prev - self._config.slew_down_w_per_s * dt_eff)
        p_lo = min(p_lo, p_hi)
        p_cmd = min(max(p_raw, p_lo), p_hi)

        stop = _make_stopping_decision(
            self._belief,
            self._config,
            finished=False,
            finish_reason=(
                f"Snodgrass_deriv active (T2={t2:.2f} K, r={self._cached_rate_k_per_s * 60.0:.2f} K/min, "
                f"P={p_cmd:.2f} W)"
            ),
        )
        return ControlAction(
            power_w=p_cmd,
            mode="virtual_body",
            reason=stop.reason,
            menu_id="snodgrass_deriv",
            stopping_decision=stop,
            evidence_event_count=ledger.unique_count,
        )

    def belief(self) -> BeliefSnapshot:
        return self._belief


__all__ = [
    "B0StationaryController",
    "B1FreeCooldownController",
    "B2CvtlController",
    "BeliefEstimatorProtocol",
    "OnlineEnthalpyQ2Estimator",
    "SnodgrassDerivController",
    "audit_continuous_heating",
]
