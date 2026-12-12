"""M3 — Continuous Adaptive Window Selector for OED2.

Generalizes the rate-dependent window budget model from `formal/holdout/cooldown_adaptive.py`:
    U(L, r) = (A + a * r) / L + p + b * r + (D + K * r / 2) * L

with strictly continuous physical coefficients derived from the UPDATED posterior
assembly state in `BeliefSnapshot` (`C_fixture(T)`, `C_stage2(T)`, `|dC/dT|(T)`,
physical contact conductance `G_c(T) = G_20 * (T/20)^gamma`, copper thermal
conductivity `k(T, RRR)`, thermometry noise, aperture/timing uncertainty, power floor,
drift, and C^1-smooth local `|dQ2/dT|`).

Physical boundary conservation (PLAN_JOINT_ASSEMBLY_ADDENDUM.md §M5):
- In the total balance `N = (E_h - dH_obj - dH_2) / L`, internal contact flux `q_c` cancels;
  contact uncertainty is NEVER double-counted as an independent flux error on `N`, entering
  only through smooth temperature-reconstruction / internal-diffusion sensitivity.
- Zero hardcoded temperature band tables (no 4-10 / 10-30 / 30-100 / 100-300 K steps).
- Exact shortest-sufficient / argmin selection on the discrete feasible window grid
  `L_k = L_min + k * quantum_s` backed by `WindowOptimality.lean`.

Strict anti-leakage boundary: never imports or accesses `TruthReference`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .contracts import BeliefSnapshot, PlantConfig, WindowDecision
from .inference import (
    DEFAULT_Q2_PRIOR_MEAN_W,
    DEFAULT_T_GRID_K,
    IDX_CONTACT_EXP,
    IDX_CP_SCALE,
    IDX_LN_K_SCALE,
    N_ASSEMBLY_PARAMS,
    copper_cp_j_per_kg_k,
    copper_dcp_dt_j_per_kg_k2,
    eval_q2_smooth_and_slope,
    ss304_cp_j_per_kg_k,
)
from .physics import copper_conductivity_w_m_k


@dataclass(frozen=True)
class WindowPhysicsConfig:
    """Physical sensor, timing, contact, and grid parameters for M3 window selection."""

    white_k: float = 0.002
    ou_k: float = 0.005
    ou_tau_s: float = 20.0
    gm_ripple_k: float = 0.025
    aperture_s: float = 0.06
    clock_skew_s: float = 0.02
    power_floor_w: float = 0.008
    power_rel_unc: float = 0.0015
    cp_rel_unc: float = 0.012
    temp_cal_unc_k: float = 0.015
    contact_g20_w_per_k: float = 1.15
    contact_exponent: float = 0.35
    base_drift_w_per_s: float = 5e-5
    ss304_total_kg: float = 0.100
    min_unique_conversions: int = 4
    quantum_s: float = 0.6
    max_window_s: float = 300.0
    rate_margin_k_per_s: float = 0.0
    provisional: bool = True


@dataclass(frozen=True)
class ContinuousBudget:
    """Continuous physical coefficients for U(L, r) = (A + a*r)/L + p + b*r + (D + K*r/2)*L."""

    temp_k: float
    endpoint_error_j: float  # A [J]
    timing_coeff_j_s_per_k: float  # a [J*s/K]
    power_floor_w: float  # p [W]
    capacity_error_j_per_k: float  # b [J/K]
    drift_w_per_s: float  # D [W/s]
    curve_slope_w_per_k: float  # K [W/K]
    local_c_j_per_k: float
    local_dc_dt_j_per_k2: float
    local_contact_g_w_per_k: float
    local_dq2_dt_w_per_k: float
    local_cu_k_w_per_m_k: float = 400.0
    provisional: bool = True

    def error_at(self, length_s: float, rate_k_per_s: float) -> float:
        """Evaluate convex deterministic surrogate U(L, r) [W]."""
        L = float(length_s)
        r = max(0.0, float(rate_k_per_s))
        if L <= 0.0 or not math.isfinite(L) or not math.isfinite(r):
            return math.inf
        return (
            (self.endpoint_error_j + self.timing_coeff_j_s_per_k * r) / L
            + self.power_floor_w
            + self.capacity_error_j_per_k * r
            + (self.drift_w_per_s + 0.5 * self.curve_slope_w_per_k * r) * L
        )

    def continuous_optimum_s(self, rate_k_per_s: float) -> float:
        """Closed-form continuous minimizer L_opt = sqrt((A + a*r) / (D + K*r/2))."""
        r = max(0.0, float(rate_k_per_s))
        num = self.endpoint_error_j + self.timing_coeff_j_s_per_k * r
        den = self.drift_w_per_s + 0.5 * self.curve_slope_w_per_k * r
        if den <= 1e-18:
            return math.inf
        if num <= 0.0:
            return 0.0
        return math.sqrt(num / den)


def _extract_assembly_state(
    belief: BeliefSnapshot | None,
    config: PlantConfig,
    physics: WindowPhysicsConfig,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Read updated posterior assembly parameters (or fall back to config.assembly_prior)."""
    ap = config.assembly_prior
    s_cp = max(float(ap.cu_cp_scale_mean), 0.25)
    s_cp_sd = max(float(ap.cu_cp_scale_sd), 0.0)
    m_s2 = max(float(ap.stage2_mass_cu_kg_mean), 0.02)
    m_s2_sd = max(float(ap.stage2_mass_cu_kg_sd), 0.0)
    g20 = max(float(ap.contact_g20_w_per_k_mean), 0.02)
    c_exp = float(ap.contact_exp_mean)
    k_scale = max(float(ap.cu_k_scale_mean), 0.05)
    cu_rrr = max(float(ap.cu_rrr_mean), 10.0)

    if belief is not None:
        if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS:
            s_cp = max(float(belief.param_post_mean[IDX_CP_SCALE]), 0.25)
            c_exp = float(belief.param_post_mean[IDX_CONTACT_EXP])
            k_scale = math.exp(min(max(float(belief.param_post_mean[IDX_LN_K_SCALE]), -2.5), 2.5))
        if len(belief.param_post_sd) == N_ASSEMBLY_PARAMS:
            s_cp_sd = max(float(belief.param_post_sd[IDX_CP_SCALE]), 0.0)
        if belief.contact_g20_post_mean_w_per_k is not None:
            g20 = max(float(belief.contact_g20_post_mean_w_per_k), 0.02)
        if belief.cu_rrr_post_mean is not None:
            cu_rrr = max(float(belief.cu_rrr_post_mean), 10.0)
        if belief.stage2_mass_post_mean_kg is not None:
            m_s2 = max(float(belief.stage2_mass_post_mean_kg), 0.02)
        if belief.stage2_mass_post_sd_kg is not None:
            m_s2_sd = max(float(belief.stage2_mass_post_sd_kg), 0.0)
    elif config is None:
        g20 = max(float(physics.contact_g20_w_per_k), 0.02)
        c_exp = float(physics.contact_exponent)

    return s_cp, s_cp_sd, m_s2, m_s2_sd, g20, c_exp, k_scale, cu_rrr


def continuous_budget_coefficients(
    temp_k: float,
    belief: BeliefSnapshot | None = None,
    config: PlantConfig | None = None,
    *,
    physics: WindowPhysicsConfig | None = None,
    applied_power_w: float = 0.0,
    cp_rel_unc_override: float | None = None,
) -> ContinuousBudget:
    """Compute strictly continuous physical U(L, r) coefficients at temperature `temp_k`.

    Uses the UPDATED posterior assembly parameters (never silently reverting to fixed
    pre-run constants once `belief` has updated) and preserves strict C^0/C^1 continuity
    across all temperatures [2, 320] K with zero discrete band switches.
    """
    cfg = config if config is not None else PlantConfig()
    phys = physics if physics is not None else WindowPhysicsConfig(quantum_s=cfg.ls218_poll_interval_s)

    t = min(max(float(temp_k), 2.0), 320.0)
    s_cp, s_cp_sd, m_s2, m_s2_sd, g20, c_exp, k_scale, cu_rrr = _extract_assembly_state(
        belief, cfg, phys
    )

    m_fix = max(float(cfg.assembly_prior.fixture_mass_cu_kg_mean), 0.05)
    cp_cu = copper_cp_j_per_kg_k(t)
    abs_dcp_cu = abs(copper_dcp_dt_j_per_kg_k2(t))
    cp_ss = ss304_cp_j_per_kg_k(t)

    c_fix = s_cp * (m_fix * cp_cu + 0.020 * cp_ss)
    c_s2 = m_s2 * cp_cu + s_cp * max(phys.ss304_total_kg - 0.020, 0.0) * cp_ss
    c_real = max(c_fix + c_s2, 1e-6)
    abs_dc_dt = (s_cp * m_fix + m_s2) * abs_dcp_cu

    # Updated smooth physical contact conductance G_c(T) = G_20 * (T / 20)^exp
    g_contact = max(g20 * ((t / 20.0) ** c_exp), 0.02)
    # Updated smooth OFHC copper thermal conductivity k(T, RRR)
    cu_k = max(k_scale * float(copper_conductivity_w_m_k(t, rrr=cu_rrr)), 1.0)

    # C^1-smooth Q2(T) and |dQ2/dT| from current belief (or canonical nominal prior)
    if belief is not None and len(belief.t_grid_k) >= 2:
        _, dq2_dt = eval_q2_smooth_and_slope(t, belief.t_grid_k, belief.q2_mean_w)
    else:
        _, dq2_dt = eval_q2_smooth_and_slope(t, DEFAULT_T_GRID_K, DEFAULT_Q2_PRIOR_MEAN_W)
    abs_dq2_dt = abs(dq2_dt)

    # 1. Endpoint enthalpy error A [J] from edge-averaged white + OU + cold-weighted GM ripple noise
    ripple_weight = 1.0 / (1.0 + (t / 25.0) ** 2)
    sigma_t_end = math.sqrt(
        (1.0 / 3.0) * (phys.white_k**2)
        + 0.06 * (phys.ou_k**2)
        + 0.004 * ripple_weight * (phys.gm_ripple_k**2)
    )
    A_j = c_real * sigma_t_end

    # 2. Timing, aperture & contact-lag coefficient a [J*s/K]
    # Single-clock skew largely cancels in t_end - t_start; differential jitter remains.
    # Contact conductance G_c(T) enters with exact time units [s] via C_fix / G_c(T)
    # without double-counting internal contact flux q_c as an error on total balance N!
    delta_t_s = 0.15 * phys.aperture_s + 0.25 * phys.clock_skew_s
    contact_lag_s = 0.00020 * (c_fix / g_contact)
    a_j_s_k = c_real * (delta_t_s + contact_lag_s)

    # 3. Stationary power / instrument floor p [W]
    p_w = phys.power_floor_w + phys.power_rel_unc * abs(float(applied_power_w))

    # 4. Local per-window capacity & thermal-diffusion reconstruction error b [J/K]
    # Shared global (cu_cp_scale, stage2_mass, weighing) are jointly inferred across windows in M2,
    # so only the local per-window residual + internal/contact diffusion gradient sensitivity
    # enter the irreducible single-window floor b*r.
    weigh_sd_j_k = 0.25 * max(cfg.assembly_prior.fixture_weighing_sd_kg, 0.0) * cp_cu
    if cp_rel_unc_override is not None:
        local_cp_rel = min(max(0.0, float(cp_rel_unc_override)), 0.08)
        cap_unc_j_k = math.hypot(0.006 * local_cp_rel * c_real, weigh_sd_j_k)
    else:
        cp_sd_eff = s_cp_sd if belief is not None else phys.cp_rel_unc
        s2_rel_eff = (m_s2_sd / max(m_s2, 0.05)) if belief is not None else phys.cp_rel_unc
        local_cp_rel = min(max(math.hypot(cp_sd_eff, 0.4 * s2_rel_eff), 0.004), 0.08)
        cap_unc_j_k = math.hypot(0.006 * local_cp_rel * c_real, weigh_sd_j_k)

    # Smooth dimensionless internal Cu & contact diffusion sensitivity (exact [J/K] units)
    g_internal = max(0.015 * cu_k, 0.2)
    tau_internal_s = c_fix / g_internal
    tau_contact_s = c_fix / g_contact
    diff_frac = (
        0.00025 * (tau_internal_s / (tau_internal_s + 20.0))
        + 0.00050 * (tau_contact_s / (tau_contact_s + 20.0))
    )
    b_j_k = cap_unc_j_k + abs_dc_dt * phys.temp_cal_unc_k + diff_frac * c_fix

    # 5. Slow thermal / OU drift rate D [W/s]
    ou_drift = 0.010 * c_real * phys.ou_k / max(phys.ou_tau_s * phys.ou_tau_s, 1.0)
    D_w_s = phys.base_drift_w_per_s + ou_drift

    # 6. Local spline/quadrature curvature slope K [W/K] + contact-lag & gradient sensitivity
    grad_slope = 0.004 * abs(applied_power_w) * abs(c_exp) / max(t, 2.0)
    contact_slope = 0.015 * (tau_contact_s / (tau_contact_s + 20.0)) * abs_dq2_dt
    K_w_k = 0.05 * abs_dq2_dt + grad_slope + contact_slope

    return ContinuousBudget(
        temp_k=t,
        endpoint_error_j=float(max(A_j, 0.0)),
        timing_coeff_j_s_per_k=float(max(a_j_s_k, 0.0)),
        power_floor_w=float(max(p_w, 0.0)),
        capacity_error_j_per_k=float(max(b_j_k, 0.0)),
        drift_w_per_s=float(max(D_w_s, 0.0)),
        curve_slope_w_per_k=float(max(K_w_k, 0.0)),
        local_c_j_per_k=float(c_real),
        local_dc_dt_j_per_k2=float(abs_dc_dt),
        local_contact_g_w_per_k=float(g_contact),
        local_dq2_dt_w_per_k=float(abs_dq2_dt),
        local_cu_k_w_per_m_k=float(cu_k),
        provisional=phys.provisional,
    )


def compute_dynamic_bounds(
    budget: ContinuousBudget,
    rate_k_per_s: float,
    config: PlantConfig,
    physics: WindowPhysicsConfig,
    *,
    target_error_w: float,
    target_span_k: float,
    remaining_horizon_s: float,
) -> tuple[float, float]:
    """Compute continuous dynamic (L_min, L_max) without hardcoded temperature-band constants."""
    cadence_s = max(config.ls218_poll_interval_s, 0.05)
    min_conv = max(physics.min_unique_conversions, 4)

    l_cadence = float(min_conv - 1) * cadence_s
    l_aperture = 4.0 * physics.aperture_s + 2.0 * physics.clock_skew_s
    snr_denom = max(3.0 * target_error_w, 0.5)
    l_snr = min(budget.endpoint_error_j / snr_denom, 4.0 * cadence_s)
    l_min_raw = max(l_cadence, l_aperture, l_snr, 1.0)
    l_min = float(math.ceil(l_min_raw / cadence_s - 1e-12)) * cadence_s

    r_eff = max(float(rate_k_per_s), 0.0)
    l_span = target_span_k / max(r_eff, 1e-6)
    l_drift = max(2.0 * target_error_w, 0.5) / max(budget.drift_w_per_s, 1e-9)
    l_max = min(l_span, l_drift, float(remaining_horizon_s), physics.max_window_s)
    return float(l_min), float(l_max)


def _first_true(lo: int, hi: int, predicate) -> int:
    """Binary search for first index in [lo, hi] where monotone predicate is True."""
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def select_window(
    *,
    now_s: float,
    temp_k: float,
    cooling_rate_k_per_s: float,
    belief: BeliefSnapshot | None = None,
    config: PlantConfig | None = None,
    physics: WindowPhysicsConfig | None = None,
    target_error_w: float | None = None,
    target_span_k: float | None = None,
    remaining_horizon_s: float | None = None,
    applied_power_w: float = 0.0,
    cp_rel_unc_override: float | None = None,
) -> WindowDecision:
    """Select exact shortest-sufficient or diagnostic-argmin window on `L_k = L_min + k * quantum_s`.

    Statuses:
    - `unresolved`: invalid/non-finite inputs or temperature outside physical domain.
    - `span_unreachable`: L_max < L_min (cooling too fast for target temperature resolution).
    - `budget_unreachable`: even the exact convex minimizer L* exceeds `target_error_w`.
    - `within_model_budget`: shortest feasible L_k satisfying `U(L_k, r) <= target_error_w`.
    """
    cfg = config if config is not None else PlantConfig()
    phys = physics if physics is not None else WindowPhysicsConfig(quantum_s=cfg.ls218_poll_interval_s)
    t_err = float(cfg.target_sd_w if target_error_w is None else target_error_w)
    t_span = float(cfg.target_resolution_k if target_span_k is None else target_span_k)
    rem_h = float(
        max(cfg.max_horizon_s - now_s, 0.0)
        if remaining_horizon_s is None
        else remaining_horizon_s
    )

    if (
        not math.isfinite(temp_k)
        or not math.isfinite(cooling_rate_k_per_s)
        or not math.isfinite(t_err)
        or not math.isfinite(t_span)
        or temp_k < 2.0
        or temp_k > cfg.t_max_safe_k
        or t_err <= 0.0
        or t_span <= 0.0
        or rem_h <= 0.0
    ):
        return WindowDecision(
            start_s=float(now_s),
            duration_s=0.0,
            cooling_rate_k_per_s=(
                0.0 if not math.isfinite(cooling_rate_k_per_s) else float(cooling_rate_k_per_s)
            ),
            predicted_error_w=math.inf,
            predicted_span_k=math.inf,
            status="unresolved",
            reason="invalid_or_out_of_domain_state",
            local_c_j_per_k=0.0,
        )

    rate = abs(float(cooling_rate_k_per_s)) + phys.rate_margin_k_per_s
    budget = continuous_budget_coefficients(
        temp_k=temp_k,
        belief=belief,
        config=cfg,
        physics=phys,
        applied_power_w=applied_power_w,
        cp_rel_unc_override=cp_rel_unc_override,
    )
    l_min, l_max = compute_dynamic_bounds(
        budget=budget,
        rate_k_per_s=rate,
        config=cfg,
        physics=phys,
        target_error_w=t_err,
        target_span_k=t_span,
        remaining_horizon_s=rem_h,
    )

    if l_max < l_min:
        err_min = budget.error_at(l_min, rate)
        return WindowDecision(
            start_s=float(now_s),
            duration_s=float(l_min),
            cooling_rate_k_per_s=float(rate),
            predicted_error_w=float(err_min),
            predicted_span_k=float(rate * l_min),
            status="span_unreachable",
            reason=f"l_max({l_max:.2f}s)<l_min({l_min:.2f}s)_at_rate_{rate:.4f}K/s",
            local_c_j_per_k=budget.local_c_j_per_k,
        )

    quantum = max(float(phys.quantum_s), 0.05)
    last_idx = math.floor((l_max - l_min) / quantum + 1e-12)

    def dur(idx: int) -> float:
        return l_min + float(idx) * quantum

    def err(idx: int) -> float:
        return budget.error_at(dur(idx), rate)

    best_idx = _first_true(0, last_idx, lambda i: err(i) <= err(i + 1))
    best_err = err(best_idx)
    best_dur = dur(best_idx)

    if best_err > t_err:
        return WindowDecision(
            start_s=float(now_s),
            duration_s=float(best_dur),
            cooling_rate_k_per_s=float(rate),
            predicted_error_w=float(best_err),
            predicted_span_k=float(rate * best_dur),
            status="budget_unreachable",
            reason=f"min_error({best_err:.4f}W)>target({t_err:.4f}W)",
            local_c_j_per_k=budget.local_c_j_per_k,
        )

    first_idx = _first_true(0, best_idx, lambda i: err(i) <= t_err)
    chosen_dur = dur(first_idx)
    chosen_err = err(first_idx)
    return WindowDecision(
        start_s=float(now_s),
        duration_s=float(chosen_dur),
        cooling_rate_k_per_s=float(rate),
        predicted_error_w=float(chosen_err),
        predicted_span_k=float(rate * chosen_dur),
        status="within_model_budget",
        reason=f"shortest_sufficient_k={first_idx}_of_{last_idx}",
        local_c_j_per_k=budget.local_c_j_per_k,
    )


__all__ = [
    "ContinuousBudget",
    "WindowPhysicsConfig",
    "compute_dynamic_bounds",
    "continuous_budget_coefficients",
    "select_window",
]
