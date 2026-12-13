"""M2 — Joint Sequential Bayesian Estimator for OED2 (Q2(T) + Physical Assembly).

Implements:
- Single-source-of-truth cryogenic physics delegated directly to `.physics`
  (NIST OFHC copper & SS304 cp/enthalpy, `C1FixtureMasses`, `copper_conductivity_w_m_k`,
  and canonical `prior_q2_curve_w`).
- Joint fixed-dimension parameter vector `theta` (dim = len(t_grid_k) + 9 = 22) built from
  `config.assembly_prior: AssemblyPriorSpec` with FULL posterior covariance:
    * `q2_knots[0:n]` on `DEFAULT_T_GRID_K` (4.5 .. 280.0 K) with Matérn-3/2 GP prior
    * `background_b0_w`    (theta[n+0]): constant parasitic background B0 [W]
    * `ln_rad_eps_a`       (theta[n+1]): log radiative coupling ln(eps*A / m^2)
    * `cu_cp_scale`        (theta[n+2]): smooth OFHC Cu specific-heat scale (fixed passport
                                         fixture mass; weighing SD tracked separately)
    * `stage2_mass_cu_kg`  (theta[n+3]): Stage-2 copper thermal mass H2(T) [kg]
    * `ln_contact_g20`     (theta[n+4]): log physical contact conductance ln(G_c,20 / [W/K])
    * `contact_exp`        (theta[n+5]): contact conductance exponent gamma in (T/20)^gamma
    * `ln_cu_k_scale`      (theta[n+6]): log bulk copper conductivity scale
    * `cu_rrr`             (theta[n+7]): OFHC copper RRR entering copper_conductivity_w_m_k
    * `ln_heater_contact`  (theta[n+8]): log heater-to-fixture contact ln(G_h-f / [W/K])
- Zero errors-in-variables (EIV) multi-channel observation likelihood:
    * Pure enthalpy-rate observations on LHS (`y_fix = -dH_fix_nom`, `y_s2 = -dH_s2_nom`
      when 3-zone fixture sensors are present; `y_tot = -dH_tot_nom` for single-node T2),
      plus internal copper conduction drop `y_grad = mean(Tf_top - Tf_bot)`.
    * Exact physical boundary conservation: internal contact flux q_c cancels identically
      in the joint fixture + Stage-2 sum; contact uncertainty is NEVER double-counted as an
      independent flux error on net cooling N.
- Strict causality (`available_time_s <= state.now_s`) and strict `(source_id, channel, conversion_id)`
  deduplication: duplicate polls leave posterior mean & covariance bit-for-bit unchanged.
- Honest ZOH power integration (`integrate_power_zoh`) with ZERO backward extrapolation
  before the first sample, separate A/B channels, and exact `w^T Sigma w` variance.
- Common-boundary `[t_a, t_b]` alignment of 3-zone fixture sensors (`Tf_top`, `Tf_mid`,
  `Tf_bot`) with explicit desync variance on dropouts.
- Square-root QR information filter (SRIF) + vectorized damped Gauss-Newton MAP
  re-linearization (adding `R_prior` ONCE and every observation ONCE) + retrospective
  `batch_map_laplace` / `retrospective_map()`.
- Exact Schur conditional variance reduction `D_g(T) = Sigma_Qg pinv(Sigma_gg) Sigma_gQ`
  with numerical rank checking, populating `q2_conditional_sd_gain_by_group_mw` [mW],
  `q2_sensitivity_by_param`, `param_corr_top`, and `unidentifiable_params`.
- NIS chi-square miscalibration detection with SPD likelihood tempering + excess RMS
  discrepancy variance floor.
- Non-mutating `predict_information_gain` using full updated posterior `theta` & `cov`.

Strict anti-leakage boundary: never imports or accesses `TruthReference`.
"""

from __future__ import annotations

import copy
import math
import weakref
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import brentq
from scipy.special import ndtr

from .contracts import (
    SCIENTIFIC_CHANNELS,
    AssemblyPriorSpec,
    BeliefSnapshot,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    _conversion_key,
    _observation_channel,
)
from .physics import (
    _GL8_W,
    _GL8_X,
    B2A_NAT17_MID_T_GRID_K,
    DEFAULT_T_GRID_K,
    SIGMA_SB,
    T_MAX_K,
    T_MIN_K,
    C1FixtureMasses,
    copper_conductivity_and_drrr,
    prior_q2_curve_w,
    specific_enthalpy_j_kg,
    specific_heat_j_kg_k,
    validate_t_grid_k,
)

# Canonical nominal prior mean on DEFAULT_T_GRID_K (single source of truth from physics.py)
DEFAULT_Q2_PRIOR_MEAN_W: tuple[float, ...] = tuple(
    float(prior_q2_curve_w(t)) for t in DEFAULT_T_GRID_K
)

# 11 physical assembly & background parameters after the n_knots Q2 entries
ASSEMBLY_PARAM_NAMES: tuple[str, ...] = (
    "background_b0_w",
    "ln_rad_eps_a",
    "cu_cp_scale",
    "stage2_mass_cu_kg",
    "ln_contact_g20",
    "contact_exp",
    "ln_cu_k_scale",
    "cu_rrr",
    "ln_heater_contact",
    "bg_fix_frac",
    "ln_power_gain",
)
# Alias for backwards compatibility
NUISANCE_NAMES: tuple[str, ...] = ASSEMBLY_PARAM_NAMES

# Physical index offsets inside theta[n_knots:]
IDX_B0: int = 0
IDX_LN_RAD: int = 1
IDX_CP_SCALE: int = 2
IDX_STAGE2_MASS: int = 3
IDX_LN_G20: int = 4
IDX_CONTACT_EXP: int = 5
IDX_LN_K_SCALE: int = 6
IDX_CU_RRR: int = 7
IDX_LN_HEATER_G: int = 8
IDX_BG_FIX_FRAC: int = 9
IDX_LN_POWER_GAIN: int = 10
N_ASSEMBLY_PARAMS: int = len(ASSEMBLY_PARAM_NAMES)

# Physical parameter groups for Schur conditional variance reduction D_g (non-additive!)
ASSEMBLY_PARAM_GROUPS: dict[str, tuple[int, ...]] = {
    "background_radiation": (IDX_B0, IDX_LN_RAD, IDX_BG_FIX_FRAC),
    "heat_capacity_cu": (IDX_CP_SCALE,),
    "stage2_inertia": (IDX_STAGE2_MASS,),
    "contact_conductance": (IDX_LN_G20, IDX_CONTACT_EXP),
    "copper_conductivity": (IDX_LN_K_SCALE, IDX_CU_RRR),
    "heater_contact": (IDX_LN_HEATER_G,),
    "watt_reference_gain": (IDX_LN_POWER_GAIN,),
}

# Physical fixture internal geometry factors matching C1 copper bar (plant.py)
_G12_GEOM_M: float = 0.014
_G23_GEOM_M: float = 0.016
# Nominal heater cartridge mass (Node 0: unmeasured heater block + sheath/fasteners)
_HEATER_CU_KG: float = 0.052
_HEATER_SS_KG: float = 0.020
_STAGE2_SS_KG: float = 0.080
# Relative node-1 and node-3 shares of fixture parasitic background f_bg * B0 (0.15/0.45 and 0.10/0.45)
_BG1_REL: float = 0.15 / 0.45
_BG3_REL: float = 0.10 / 0.45


# ---------------------------------------------------------------------------
# Fast cached cryogenic property & basis helpers
# ---------------------------------------------------------------------------


def copper_cp_j_per_kg_k(temp_k: float) -> float:
    """Smooth NIST OFHC copper specific heat cp(T) [J/(kg*K)] via `.physics`."""
    return float(specific_heat_j_kg_k("copper_ofhc", float(temp_k)))


def copper_dcp_dt_j_per_kg_k2(temp_k: float) -> float:
    """Smooth central-difference derivative d(cp)/dT [J/(kg*K^2)] of NIST copper."""
    t = min(max(float(temp_k), 2.05), 319.95)
    h = max(1e-3, 1e-4 * t)
    t_lo = max(2.0, t - h)
    t_hi = min(320.0, t + h)
    return (copper_cp_j_per_kg_k(t_hi) - copper_cp_j_per_kg_k(t_lo)) / (t_hi - t_lo)


def copper_enthalpy_j_per_kg(temp_k: float) -> float:
    """Specific enthalpy h(T) - h(2 K) [J/kg] of OFHC copper via `.physics`."""
    return float(specific_enthalpy_j_kg("copper_ofhc", float(temp_k)))


def ss304_cp_j_per_kg_k(temp_k: float) -> float:
    """Smooth NIST SS304 specific heat cp(T) [J/(kg*K)] via `.physics`."""
    return float(specific_heat_j_kg_k("ss304", float(temp_k)))


def ss304_enthalpy_j_per_kg(temp_k: float) -> float:
    """Specific enthalpy h(T) - h(2 K) [J/kg] of SS304 via `.physics`."""
    return float(specific_enthalpy_j_kg("ss304", float(temp_k)))


def q2_prior_curve_w(temp_k: float, t_grid_k: Sequence[float] = DEFAULT_T_GRID_K) -> float:
    """Evaluate smooth canonical KDE420SA nominal Q2 prior at arbitrary temperature [K]."""
    _ = t_grid_k
    return float(prior_q2_curve_w(float(temp_k)))


@lru_cache(maxsize=32)
def _cached_log_grid(
    t_grid_tuple: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, CubicSpline]:
    grid = np.asarray(t_grid_tuple, dtype=np.float64)
    log_grid = np.log(grid)
    # Cardinal natural cubic spline basis in log(T): exact interpolation at knots,
    # C^2-smooth between knots, strictly linear in q2_knots, rows sum to 1.0 identically.
    cs_basis = CubicSpline(log_grid, np.eye(grid.size, dtype=np.float64), bc_type="natural")
    return grid, log_grid, cs_basis


@lru_cache(maxsize=32)
def _cached_log_grid_horner(
    t_grid_tuple: tuple[float, ...],
) -> tuple[
    float,
    float,
    int,
    tuple[float, ...],
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Precomputed contiguous PPoly coefficients for fast exact scalar Horner evaluation."""
    grid, log_grid, cs_basis = _cached_log_grid(t_grid_tuple)
    n = int(grid.size)
    c = np.ascontiguousarray(cs_basis.c, dtype=np.float64)
    c0 = np.ascontiguousarray(c[0])
    c1 = np.ascontiguousarray(c[1])
    c2 = np.ascontiguousarray(c[2])
    c3 = np.ascontiguousarray(c[3])
    lg_last = float(log_grid[-1])
    span = max(lg_last - float(log_grid[-2]), 1e-9) if n >= 2 else 1e-9
    return (
        float(grid[0]),
        float(grid[-1]),
        n,
        tuple(float(x) for x in log_grid),
        lg_last,
        span,
        c0,
        c1,
        c2,
        c3,
    )


@lru_cache(maxsize=32)
def _cached_log_grid_deriv(
    t_grid_tuple: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, CubicSpline, CubicSpline]:
    grid, log_grid, cs_basis = _cached_log_grid(t_grid_tuple)
    return grid, log_grid, cs_basis, cs_basis.derivative(1)


_WINDOW_DPHI_BAR_CACHE: dict[
    int, tuple[weakref.ref[Any], dict[tuple[float, ...], tuple[bytes, bytes, np.ndarray]]]
] = {}


def q2_basis_weights(temp_k: float, t_grid_k: Sequence[float]) -> np.ndarray:
    """C^2 natural cubic spline basis phi(T) in log(T) with linear extrapolation above T_max."""
    t_key = t_grid_k if type(t_grid_k) is tuple else tuple(float(x) for x in t_grid_k)
    g0, g_last, n, lg_tuple, lg_last, span, c0, c1, c2, c3 = _cached_log_grid_horner(t_key)
    t = float(temp_k)
    if t <= g0:
        phi = np.zeros(n, dtype=np.float64)
        phi[0] = 1.0
        return phi
    if t >= g_last:
        # Gentle linear-in-log(T) continuation above T_max (preserves sum(phi) == 1.0)
        lt = math.log(min(t, 320.0))
        dlt = lt - lg_last
        frac = min(dlt / span, 0.5)
        phi = np.zeros(n, dtype=np.float64)
        phi[-1] = 1.0 + frac
        phi[-2] = -frac
        return phi
    lt = math.log(t)
    idx = bisect_right(lg_tuple, lt) - 1
    if idx < 0:
        idx = 0
    elif idx > n - 2:
        idx = n - 2
    dx = lt - lg_tuple[idx]
    dx2 = dx * dx
    dx3 = dx2 * dx
    return c3[idx] + dx * c2[idx] + dx2 * c1[idx] + dx3 * c0[idx]


def q2_basis_deriv_weights(temp_k: float, t_grid_k: Sequence[float]) -> np.ndarray:
    """Exact analytical d(phi)/dT [1/K] of `q2_basis_weights`, preserving W0 continuation above T_max."""
    t_key = t_grid_k if type(t_grid_k) is tuple else tuple(float(x) for x in t_grid_k)
    grid, log_grid, _, cs_deriv = _cached_log_grid_deriv(t_key)
    n = grid.size
    dphi = np.zeros(n, dtype=np.float64)
    if n < 2:
        return dphi
    t = float(temp_k)
    if t < grid[0]:
        return dphi
    if t > grid[-1]:
        span = max(float(log_grid[-1] - log_grid[-2]), 1e-9)
        t_cap = min(320.0, math.exp(float(log_grid[-1]) + 0.5 * span))
        if t < t_cap:
            slope = 1.0 / (t * span)
            dphi[-1] = slope
            dphi[-2] = -slope
        return dphi
    return np.asarray(cs_deriv(math.log(t)), dtype=np.float64) / t


def window_mean_q2_slope(
    w: WindowSummary,
    q2_knots: np.ndarray,
    t_grid_k: Sequence[float],
) -> float:
    """Exact trapezoidal window-averaged Q_2'(T_2) [W/K] for coherent T_2 shift EIV.

    Preserves W0 linear-in-log(T) continuation above `t_grid_k[-1]` and uses the window's
    actual trapezoidal contact weights `(contact_t2_tw, contact_t2_temps)` when available,
    falling back cleanly to analytical `q2_basis_deriv_weights(w.t2_mid_k)` on legacy summaries.
    """
    q2_v = np.asarray(q2_knots, dtype=np.float64)
    t_key = t_grid_k if type(t_grid_k) is tuple else tuple(float(x) for x in t_grid_k)
    if len(t_key) < 2:
        return 0.0
    if (
        w.contact_t2_temps is not None
        and w.contact_t2_tw is not None
        and w.contact_t2_temps.size > 0
        and w.contact_t2_temps.size == w.contact_t2_tw[1].size
    ):
        t_arr = np.asarray(w.contact_t2_temps, dtype=np.float64)
        w_arr = np.asarray(w.contact_t2_tw[1], dtype=np.float64)
        t_bytes = t_arr.tobytes()
        w_bytes = w_arr.tobytes()
        wid = id(w)
        entry = _WINDOW_DPHI_BAR_CACHE.get(wid)
        per_win = entry[1] if entry is not None and entry[0]() is w else None
        if per_win is not None:
            cached = per_win.get(t_key)
            if cached is not None and cached[0] == t_bytes and cached[1] == w_bytes:
                return float(np.dot(cached[2], q2_v))
        grid, log_grid, _, cs_deriv = _cached_log_grid_deriv(t_key)
        n = grid.size
        dphi_pts = np.zeros((t_arr.size, n), dtype=np.float64)
        inside = (t_arr >= grid[0]) & (t_arr <= grid[-1])
        if np.any(inside):
            t_in = t_arr[inside]
            dphi_pts[inside, :] = np.asarray(cs_deriv(np.log(t_in)), dtype=np.float64) / t_in[:, None]
        above = t_arr > grid[-1]
        if np.any(above):
            span = max(float(log_grid[-1] - log_grid[-2]), 1e-9)
            t_cap = min(320.0, math.exp(float(log_grid[-1]) + 0.5 * span))
            in_w0 = above & (t_arr < t_cap)
            if np.any(in_w0):
                slopes = 1.0 / (t_arr[in_w0] * span)
                dphi_pts[in_w0, -1] = slopes
                dphi_pts[in_w0, -2] = -slopes
        dphi_bar = w_arr @ dphi_pts
        if per_win is None:
            per_win = {}
            w_ref = weakref.ref(w)
            _WINDOW_DPHI_BAR_CACHE[wid] = (w_ref, per_win)

            def _evict_dphi_entry(
                key: int = wid,
                ref_obj: weakref.ref[Any] = w_ref,
            ) -> None:
                cur = _WINDOW_DPHI_BAR_CACHE.get(key)
                if cur is not None and cur[0] is ref_obj:
                    _WINDOW_DPHI_BAR_CACHE.pop(key, None)

            weakref.finalize(w, _evict_dphi_entry)
        per_win[t_key] = (t_bytes, w_bytes, dphi_bar)
        return float(np.dot(dphi_bar, q2_v))
    return float(np.dot(q2_basis_deriv_weights(float(w.t2_mid_k), t_key), q2_v))


def _trapezoidal_basis_weights(
    times: np.ndarray,
    temps: np.ndarray,
    t_grid_k: tuple[float, ...],
) -> np.ndarray:
    """Exact trapezoidal time-average (1/L) * integral phi(T(t)) dt over window samples."""
    grid, log_grid, cs_basis = _cached_log_grid(t_grid_k)
    n = grid.size
    m = temps.size
    if m == 0:
        return np.zeros(n, dtype=np.float64)
    if m == 1 or times[-1] <= times[0] + 1e-12:
        return q2_basis_weights(float(np.mean(temps)), t_grid_k)

    # Evaluate cardinal spline basis vectorized for interior points, handle endpoints cleanly
    t_arr = np.asarray(temps, dtype=np.float64)
    t_clip = np.clip(t_arr, grid[0], grid[-1])
    phi_pts = np.asarray(cs_basis(np.log(t_clip)), dtype=np.float64)
    # Apply linear-in-log(T) continuation for any samples above grid[-1] (e.g., 280..297 K)
    above = t_arr > grid[-1]
    if np.any(above):
        span = max(log_grid[-1] - log_grid[-2], 1e-9)
        frac = np.minimum((np.log(np.minimum(t_arr[above], 320.0)) - log_grid[-1]) / span, 0.5)
        phi_pts[above, :] = 0.0
        phi_pts[above, -1] = 1.0 + frac
        phi_pts[above, -2] = -frac
    below = t_arr < grid[0]
    if np.any(below):
        phi_pts[below, :] = 0.0
        phi_pts[below, 0] = 1.0

    dt = np.diff(times)
    dur = float(times[-1] - times[0])
    tw = np.zeros(m, dtype=np.float64)
    tw[:-1] += 0.5 * dt / dur
    tw[1:] += 0.5 * dt / dur
    return tw @ phi_pts


@lru_cache(maxsize=64)
def _cached_pchip(
    t_grid_tuple: tuple[float, ...],
    q2_vals_tuple: tuple[float, ...],
) -> tuple[PchipInterpolator, PchipInterpolator, float, float]:
    grid = np.asarray(t_grid_tuple, dtype=np.float64)
    vals = np.asarray(q2_vals_tuple, dtype=np.float64)
    log_grid = np.log(grid)
    pchip = PchipInterpolator(log_grid, vals, extrapolate=True)
    return pchip, pchip.derivative(), float(grid[0]), float(grid[-1])


def eval_q2_smooth_and_slope(
    temp_k: float,
    t_grid_k: Sequence[float],
    q2_values_w: Sequence[float],
) -> tuple[float, float]:
    """C^1-smooth PCHIP evaluation of (Q2(T), dQ2/dT(T)) in log(T) coordinates."""
    t_tup = tuple(float(x) for x in t_grid_k)
    q_tup = tuple(float(x) for x in q2_values_w)
    pchip, dpchip, t_lo, t_hi = _cached_pchip(t_tup, q_tup)
    t_clamped = min(max(float(temp_k), t_lo), t_hi)
    lt = math.log(t_clamped)
    q2_val = float(pchip(lt))
    dq2_dlogt = float(dpchip(lt))
    return q2_val, dq2_dlogt / t_clamped


def _lag_transfer_and_deriv(lag_tau_s: float, window_duration_s: float) -> tuple[float, float]:
    """Smooth bounded lag transfer helper (kept exported for compatibility)."""
    _ = window_duration_s
    tau_cap = 120.0
    x = float(np.clip(lag_tau_s / tau_cap, -10.0, 10.0))
    th = math.tanh(x)
    return tau_cap * th, 1.0 - th * th


# ---------------------------------------------------------------------------
# Unified L-Stable Backward-Euler Node-0 (Heater Cartridge) Propagator + Exact IFT
# ---------------------------------------------------------------------------


class FastNode0EnthalpyTable:
    """High-accuracy piecewise-cubic Hermite table for Node-0 H_0_nom(T) with exact C_0 = dH/dT.

    Guarantees dH/dT == C identically to machine precision for exact IFT differentiation,
    < 1e-7 J enthalpy accuracy across [2, 320] K, and O(1) lookup speed for MAP relin.
    """

    def __init__(self, m_cu_kg: float = _HEATER_CU_KG, m_ss_kg: float = _HEATER_SS_KG) -> None:
        self.m_cu_kg = float(m_cu_kg)
        self.m_ss_kg = float(m_ss_kg)
        raw = np.unique(np.r_[np.geomspace(T_MIN_K, T_MAX_K, 512), 4.0, 300.0])
        self._t = raw
        n = raw.size
        gl_x = np.asarray(_GL8_X, dtype=np.float64)
        gl_w = np.asarray(_GL8_W, dtype=np.float64)
        h_vals = np.zeros(n, dtype=np.float64)
        c_vals = np.empty(n, dtype=np.float64)
        for i, tk in enumerate(raw):
            tf = float(tk)
            c_vals[i] = self.m_cu_kg * specific_heat_j_kg_k("copper_ofhc", tf) + (
                self.m_ss_kg * specific_heat_j_kg_k("ss304", tf) if self.m_ss_kg > 0.0 else 0.0
            )
            if i > 0:
                a = float(raw[i - 1])
                span = tf - a
                seg = 0.0
                for x, w in zip(gl_x, gl_w):
                    tm = a + span * float(x)
                    cm = self.m_cu_kg * specific_heat_j_kg_k("copper_ofhc", tm) + (
                        self.m_ss_kg * specific_heat_j_kg_k("ss304", tm)
                        if self.m_ss_kg > 0.0
                        else 0.0
                    )
                    seg += float(w) * cm
                h_vals[i] = h_vals[i - 1] + span * seg

        dt = np.diff(raw)
        dh = np.diff(h_vals)
        a0 = h_vals[:-1]
        a1 = c_vals[:-1]
        a2 = (3.0 * dh / dt - 2.0 * c_vals[:-1] - c_vals[1:]) / dt
        a3 = (c_vals[:-1] + c_vals[1:] - 2.0 * dh / dt) / (dt * dt)

        self._t_list: tuple[float, ...] = tuple(float(x) for x in raw)
        self._a0: tuple[float, ...] = tuple(float(x) for x in a0)
        self._a1: tuple[float, ...] = tuple(float(x) for x in a1)
        self._a2: tuple[float, ...] = tuple(float(x) for x in a2)
        self._a3: tuple[float, ...] = tuple(float(x) for x in a3)
        self._n_int: int = n - 1
        self._h_max: float = float(h_vals[-1])
        self._c_lo: float = float(c_vals[0])
        self._c_hi: float = float(c_vals[-1])
        self._log_min: float = math.log(T_MIN_K)
        self._inv_dlog: float = 511.0 / (math.log(T_MAX_K) - self._log_min)

    def eval_h_and_c(self, temp_k: float) -> tuple[float, float]:
        """Return (H_0_nom(T) [J], C_0_nom(T) [J/K]) with exact C^1 consistency dH/dT == C."""
        t = float(temp_k)
        if t <= T_MIN_K:
            return self._c_lo * (t - T_MIN_K), self._c_lo
        if t >= T_MAX_K:
            return self._h_max + self._c_hi * (t - T_MAX_K), self._c_hi

        idx = int((math.log(t) - self._log_min) * self._inv_dlog)
        n_last = self._n_int - 1
        if idx < 0:
            idx = 0
        elif idx > n_last:
            idx = n_last
        t_list = self._t_list
        while idx < n_last and t >= t_list[idx + 1]:
            idx += 1
        while idx > 0 and t < t_list[idx]:
            idx -= 1

        dx = t - t_list[idx]
        a3 = self._a3[idx]
        a2 = self._a2[idx]
        a1 = self._a1[idx]
        a0 = self._a0[idx]
        h_val = ((a3 * dx + a2) * dx + a1) * dx + a0
        c_val = (3.0 * a3 * dx + 2.0 * a2) * dx + a1
        return h_val, c_val


@lru_cache(maxsize=8)
def _get_node0_table(m_cu_kg: float = _HEATER_CU_KG, m_ss_kg: float = _HEATER_SS_KG) -> FastNode0EnthalpyTable:
    return FastNode0EnthalpyTable(m_cu_kg=round(float(m_cu_kg), 8), m_ss_kg=round(float(m_ss_kg), 8))


_DEFAULT_NODE0_TABLE: FastNode0EnthalpyTable = _get_node0_table(_HEATER_CU_KG, _HEATER_SS_KG)

_SDIRK2_GAMMA: float = 1.0 - math.sqrt(0.5)
_SDIRK2_A: float = (1.0 - _SDIRK2_GAMMA) / _SDIRK2_GAMMA
_SDIRK2_1MG: float = 1.0 - _SDIRK2_GAMMA
_SDIRK2_1MA: float = 1.0 - _SDIRK2_A
_PHI_MIN: float = 0.70 + 0.30 * ((T_MIN_K * 0.005) ** 0.25)
_PHI_MAX: float = 0.70 + 0.30 * ((T_MAX_K * 0.005) ** 0.25)
# (dt_s, p_stage1_w, p_stage2_w, tf_top_stage1_k, tf_top_stage2_k)
CartridgeSubstep = tuple[float, float, float, float, float]


@dataclass(frozen=True)
class CartridgeWindowInput:
    """Compact per-window inputs required by the unified Node-0 cartridge propagator."""

    t_start_s: float
    t_end_s: float
    tf_top_start_k: float
    tf_top_end_k: float
    power_avg_w: float
    gap_power_w: float | None = None
    power_first_half_w: float | None = None
    power_second_half_w: float | None = None
    var_grad_corr_k2: float = 0.0
    var_contact_ou_w2: float = 0.0
    dh_top_rate_w: float | None = None
    dh_bot_rate_w: float | None = None
    substep_profile: tuple[CartridgeSubstep, ...] | None = None
    gap_profile: tuple[CartridgeSubstep, ...] | None = None
    segment_id: int = 0


@dataclass(frozen=True)
class CartridgeWindowOutput:
    """Exact Node-0 window-average flux q01_bar and exact IFT sensitivities."""

    q01_bar_w: float
    dq01_ds_cp: float
    dq01_dln_gh: float
    dq01_dln_pg: float
    dq01_dth0: float
    q01_integral_w: float
    t_h_start_k: float
    t_h_end_k: float
    du_end_ds_cp: float
    dv_end_dln_gh: float
    dz_end_dln_pg: float
    dw_end_dth0: float
    max_newton_resid_j: float


@dataclass
class UnifiedCartridgeState:
    """Sequential causal Node-0 state (T_h, dT_h/ds_cp, dT_h/dln_gh, dT_h/dln_pg, dT_h/dT_h0)."""

    t_s: float = 0.0
    t_h_k: float = 297.0
    tf_top_k: float = 297.0
    u_ds_cp: float = 0.0
    v_dln_gh: float = 0.0
    z_dln_pg: float = 0.0
    w_dth0: float = 1.0
    initialized: bool = False


def _g01_and_deriv(t_h: float, tf_top: float, gh: float) -> tuple[float, float, float]:
    """Exact plant.py G_01(T_h, Tf_top; G_h), flux q_01, and exact dq_01/dT_h."""
    t01_raw = 0.5 * (t_h + tf_top)
    if t01_raw <= T_MIN_K:
        t01 = T_MIN_K
        p25 = (T_MIN_K / 200.0) ** 0.25
        phi = 0.70 + 0.30 * p25
        dphi_dth = 0.0
    elif t01_raw >= T_MAX_K:
        t01 = T_MAX_K
        p25 = (T_MAX_K / 200.0) ** 0.25
        phi = 0.70 + 0.30 * p25
        dphi_dth = 0.0
    else:
        t01 = t01_raw
        p25 = (t01 * 0.005) ** 0.25
        phi = 0.70 + 0.30 * p25
        dphi_dth = 0.0375 * p25 / t01

    g01 = gh * phi
    dt = t_h - tf_top
    q01 = g01 * dt
    dq01_dth = g01 + gh * dphi_dth * dt
    return g01, q01, dq01_dth


def _backward_euler_substep(
    t_old: float,
    h_old: float,
    c_old: float,
    u_old: float,
    v_old: float,
    z_old: float,
    w_old: float,
    tf_top_end: float,
    p_in_w: float,
    dt_s: float,
    s_cp: float,
    gh: float,
    table: FastNode0EnthalpyTable,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """One exact L-stable Backward Euler substep + exact IFT sensitivities (u, v, z, w)."""
    g_guess, q_guess, dq_guess = _g01_and_deriv(t_old, tf_top_end, gh)
    denom0 = s_cp * c_old + dt_s * max(dq_guess, g_guess * 0.5)
    t_new = t_old + dt_s * (p_in_w - q_guess) / max(denom0, 1e-12)
    if t_new < 1.5:
        t_new = max(1.5, min(t_old, tf_top_end))
    elif t_new > 380.0:
        t_new = 380.0

    h_new = h_old
    c_new = c_old
    q01_new = q_guess
    dq01_dth = dq_guess
    resid = 0.0

    for _ in range(12):
        h_new, c_new = table.eval_h_and_c(t_new)
        _, q01_new, dq01_dth = _g01_and_deriv(t_new, tf_top_end, gh)
        resid = s_cp * (h_new - h_old) + dt_s * (q01_new - p_in_w)
        if abs(resid) <= 1e-14 * max(1.0, abs(h_new - h_old), dt_s * abs(p_in_w), dt_s * abs(q01_new)):
            break
        jac = s_cp * c_new + dt_s * dq01_dth
        if jac <= 1e-14:
            jac = max(s_cp * c_new + dt_s * 1e-6, 1e-12)
        step = resid / jac
        if step > 40.0:
            step = 40.0
        elif step < -40.0:
            step = -40.0
        t_cand = t_new - step
        if t_cand < 1.0:
            t_cand = 0.5 * (t_new + 1.0)
        t_new = t_cand
        if abs(step) <= 1e-14 * max(1.0, abs(t_new)):
            h_new, c_new = table.eval_h_and_c(t_new)
            _, q01_new, dq01_dth = _g01_and_deriv(t_new, tf_top_end, gh)
            resid = s_cp * (h_new - h_old) + dt_s * (q01_new - p_in_w)
            break

    jac_final = max(s_cp * c_new + dt_s * dq01_dth, 1e-14)
    sc_old = s_cp * c_old
    dh_nom = h_new - h_old
    u_new = (sc_old * u_old - dh_nom) / jac_final
    v_new = (sc_old * v_old - dt_s * q01_new) / jac_final
    z_new = (sc_old * z_old + dt_s * p_in_w) / jac_final
    w_new = (sc_old * w_old) / jac_final
    return t_new, h_new, c_new, u_new, v_new, z_new, w_new, q01_new, abs(resid)


def _sdirk2_substep(
    t_old: float,
    h_old: float,
    c_old: float,
    u_old: float,
    v_old: float,
    z_old: float,
    w_old: float,
    entry: CartridgeSubstep,
    gp_eff: float,
    s_cp: float,
    gh: float,
    table: FastNode0EnthalpyTable,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """One 2nd-order L-stable SDIRK2 substep + exact IFT sensitivities (u, v, z, w).

    Reuses `_backward_euler_substep` twice with `gamma = 1 - 1/sqrt(2)` and
    `a = (1 - gamma) / gamma = sqrt(2)`:
      Stage 1: s_cp*(H1 - H0) + gamma*h*(q1 - gp*p1) = 0
      Stage 2: s_cp*(H2 - ((1-a)*H0 + a*H1)) + gamma*h*(q2 - gp*p2) = 0
    guaranteeing exact discrete energy closure:
      h*((1-gamma)*q1 + gamma*q2) == gp*h*((1-gamma)*p1 + gamma*p2) - s_cp*(H2 - H0).
    """
    dt_s, p1_w, p2_w, tf1_k, tf2_k = entry
    dt_stage = _SDIRK2_GAMMA * dt_s
    t1, h1, c1, u1, v1, z1, w1, q1, e1 = _backward_euler_substep(
        t_old,
        h_old,
        c_old,
        u_old,
        v_old,
        z_old,
        w_old,
        tf1_k,
        gp_eff * p1_w,
        dt_stage,
        s_cp,
        gh,
        table,
    )
    a0 = (1.0 - _SDIRK2_A) * c_old
    a1 = _SDIRK2_A * c1
    h_base = (1.0 - _SDIRK2_A) * h_old + _SDIRK2_A * h1
    t2, h2, c2, u2, v2, z2, w2, q2, e2 = _backward_euler_substep(
        t1,
        h_base,
        1.0,
        a0 * u_old + a1 * u1,
        a0 * v_old + a1 * v1,
        a0 * z_old + a1 * z1,
        a0 * w_old + a1 * w1,
        tf2_k,
        gp_eff * p2_w,
        dt_stage,
        s_cp,
        gh,
        table,
    )
    q01_step = (1.0 - _SDIRK2_GAMMA) * q1 + _SDIRK2_GAMMA * q2
    return t2, h2, c2, u2, v2, z2, w2, q01_step, max(e1, e2)


def _run_sdirk2_profile(
    t_cur: float,
    h_cur: float,
    c_cur: float,
    u_cur: float,
    v_cur: float,
    z_cur: float,
    w_cur: float,
    profile: tuple[CartridgeSubstep, ...],
    gp_eff: float,
    s_cp: float,
    gh: float,
    table: FastNode0EnthalpyTable,
) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    """Fast inlined 2nd-order L-stable SDIRK2 sweep over a substep profile with exact IFT."""
    t_list = table._t_list
    a0_t = table._a0
    a1_t = table._a1
    a2_t = table._a2
    a3_t = table._a3
    n_last = table._n_int - 1
    h_max = table._h_max
    c_lo = table._c_lo
    c_hi = table._c_hi
    log_min = table._log_min
    inv_dlog = table._inv_dlog
    _log = math.log
    gamma = _SDIRK2_GAMMA
    one_mg = _SDIRK2_1MG
    a_coef = _SDIRK2_A
    one_ma = _SDIRK2_1MA
    t_min_k = T_MIN_K
    t_max_k = T_MAX_K
    phi_min = _PHI_MIN
    phi_max = _PHI_MAX

    e_q01_j = 0.0
    e_in_j = 0.0
    max_resid = 0.0
    if t_min_k < t_cur < t_max_k:
        idx = int((_log(t_cur) - log_min) * inv_dlog)
        if idx < 0:
            idx = 0
        elif idx > n_last:
            idx = n_last
        while idx < n_last and t_cur >= t_list[idx + 1]:
            idx += 1
        while idx > 0 and t_cur < t_list[idx]:
            idx -= 1
    else:
        idx = 0

    for dt_s, p1_w, p2_w, tf1_k, tf2_k in profile:
        dt_st = gamma * dt_s
        p1_in = gp_eff * p1_w
        p2_in = gp_eff * p2_w

        # --- Stage 1: s_cp*(H1 - h_cur) + dt_st*(q1 - p1_in) = 0 ---
        # Iteration 0 starts at (t_cur, h_cur, c_cur) already evaluated!
        t1 = t_cur
        h1 = h_cur
        c1 = c_cur
        q1 = 0.0
        dq1 = 0.0
        ares1 = 0.0
        for it in range(12):
            if it > 0:
                if t1 <= t_min_k:
                    h1 = c_lo * (t1 - t_min_k)
                    c1 = c_lo
                elif t1 >= t_max_k:
                    h1 = h_max + c_hi * (t1 - t_max_k)
                    c1 = c_hi
                else:
                    if not (t_list[idx] <= t1 < t_list[idx + 1]):
                        idx = int((_log(t1) - log_min) * inv_dlog)
                        if idx < 0:
                            idx = 0
                        elif idx > n_last:
                            idx = n_last
                        while idx < n_last and t1 >= t_list[idx + 1]:
                            idx += 1
                        while idx > 0 and t1 < t_list[idx]:
                            idx -= 1
                    dx = t1 - t_list[idx]
                    a3 = a3_t[idx]
                    a2 = a2_t[idx]
                    a1 = a1_t[idx]
                    h1 = ((a3 * dx + a2) * dx + a1) * dx + a0_t[idx]
                    c1 = (3.0 * a3 * dx + 2.0 * a2) * dx + a1

            t01 = 0.5 * (t1 + tf1_k)
            if t01 <= t_min_k:
                g01 = gh * phi_min
                dt_v = t1 - tf1_k
                q1 = g01 * dt_v
                dq1 = g01
            elif t01 >= t_max_k:
                g01 = gh * phi_max
                dt_v = t1 - tf1_k
                q1 = g01 * dt_v
                dq1 = g01
            else:
                p25 = (t01 * 0.005) ** 0.25
                g01 = gh * (0.70 + 0.30 * p25)
                dt_v = t1 - tf1_k
                q1 = g01 * dt_v
                dq1 = g01 + gh * (0.0375 * p25 / t01) * dt_v

            dh1 = h1 - h_cur
            resid = s_cp * dh1 + dt_st * (q1 - p1_in)
            ares1 = resid if resid >= 0.0 else -resid
            adh = dh1 if dh1 >= 0.0 else -dh1
            ap = dt_st * (p1_in if p1_in >= 0.0 else -p1_in)
            aq = dt_st * (q1 if q1 >= 0.0 else -q1)
            if ares1 <= 1e-14 * (1.0 + adh + ap + aq):
                break

            jac = s_cp * c1 + dt_st * dq1
            if jac <= 1e-14:
                jac = max(s_cp * c1 + dt_st * 1e-6, 1e-12)
            step = resid / jac
            if step > 40.0:
                step = 40.0
            elif step < -40.0:
                step = -40.0
            t_cand = t1 - step
            if t_cand < 1.0:
                t1 = 0.5 * (t1 + 1.0)
            elif t_cand > 380.0:
                t1 = 380.0
            else:
                t1 = t_cand
            astep = step if step >= 0.0 else -step
            at1 = t1 if t1 >= 0.0 else -t1
            if astep <= 1e-14 * (1.0 + at1):
                if t1 <= t_min_k:
                    h1 = c_lo * (t1 - t_min_k)
                    c1 = c_lo
                elif t1 >= t_max_k:
                    h1 = h_max + c_hi * (t1 - t_max_k)
                    c1 = c_hi
                else:
                    if not (t_list[idx] <= t1 < t_list[idx + 1]):
                        idx = int((_log(t1) - log_min) * inv_dlog)
                        if idx < 0:
                            idx = 0
                        elif idx > n_last:
                            idx = n_last
                        while idx < n_last and t1 >= t_list[idx + 1]:
                            idx += 1
                        while idx > 0 and t1 < t_list[idx]:
                            idx -= 1
                    dx = t1 - t_list[idx]
                    a3 = a3_t[idx]
                    a2 = a2_t[idx]
                    a1 = a1_t[idx]
                    h1 = ((a3 * dx + a2) * dx + a1) * dx + a0_t[idx]
                    c1 = (3.0 * a3 * dx + 2.0 * a2) * dx + a1
                t01 = 0.5 * (t1 + tf1_k)
                if t01 <= t_min_k:
                    g01 = gh * phi_min
                    q1 = g01 * (t1 - tf1_k)
                    dq1 = g01
                elif t01 >= t_max_k:
                    g01 = gh * phi_max
                    q1 = g01 * (t1 - tf1_k)
                    dq1 = g01
                else:
                    p25 = (t01 * 0.005) ** 0.25
                    g01 = gh * (0.70 + 0.30 * p25)
                    dt_v = t1 - tf1_k
                    q1 = g01 * dt_v
                    dq1 = g01 + gh * (0.0375 * p25 / t01) * dt_v
                resid = s_cp * (h1 - h_cur) + dt_st * (q1 - p1_in)
                ares1 = resid if resid >= 0.0 else -resid
                break

        jac1 = s_cp * c1 + dt_st * dq1
        if jac1 < 1e-14:  # noqa: PLR1730
            jac1 = 1e-14
        inv_j1 = 1.0 / jac1
        sc0 = s_cp * c_cur
        u1 = (sc0 * u_cur - (h1 - h_cur)) * inv_j1
        v1 = (sc0 * v_cur - dt_st * q1) * inv_j1
        z1 = (sc0 * z_cur + dt_st * p1_in) * inv_j1
        w1 = (sc0 * w_cur) * inv_j1

        # --- Stage 2: s_cp*(H2 - h_base) + dt_st*(q2 - p2_in) = 0 ---
        h_base = one_ma * h_cur + a_coef * h1
        t2 = t1
        h2 = h1
        c2 = c1
        q2 = 0.0
        dq2 = 0.0
        ares2 = 0.0
        for it in range(12):
            if it > 0:
                if t2 <= t_min_k:
                    h2 = c_lo * (t2 - t_min_k)
                    c2 = c_lo
                elif t2 >= t_max_k:
                    h2 = h_max + c_hi * (t2 - t_max_k)
                    c2 = c_hi
                else:
                    if not (t_list[idx] <= t2 < t_list[idx + 1]):
                        idx = int((_log(t2) - log_min) * inv_dlog)
                        if idx < 0:
                            idx = 0
                        elif idx > n_last:
                            idx = n_last
                        while idx < n_last and t2 >= t_list[idx + 1]:
                            idx += 1
                        while idx > 0 and t2 < t_list[idx]:
                            idx -= 1
                    dx = t2 - t_list[idx]
                    a3 = a3_t[idx]
                    a2 = a2_t[idx]
                    a1 = a1_t[idx]
                    h2 = ((a3 * dx + a2) * dx + a1) * dx + a0_t[idx]
                    c2 = (3.0 * a3 * dx + 2.0 * a2) * dx + a1

            t01 = 0.5 * (t2 + tf2_k)
            if t01 <= t_min_k:
                g01 = gh * phi_min
                dt_v = t2 - tf2_k
                q2 = g01 * dt_v
                dq2 = g01
            elif t01 >= t_max_k:
                g01 = gh * phi_max
                dt_v = t2 - tf2_k
                q2 = g01 * dt_v
                dq2 = g01
            else:
                p25 = (t01 * 0.005) ** 0.25
                g01 = gh * (0.70 + 0.30 * p25)
                dt_v = t2 - tf2_k
                q2 = g01 * dt_v
                dq2 = g01 + gh * (0.0375 * p25 / t01) * dt_v

            dh2 = h2 - h_base
            resid = s_cp * dh2 + dt_st * (q2 - p2_in)
            ares2 = resid if resid >= 0.0 else -resid
            adh = dh2 if dh2 >= 0.0 else -dh2
            ap = dt_st * (p2_in if p2_in >= 0.0 else -p2_in)
            aq = dt_st * (q2 if q2 >= 0.0 else -q2)
            if ares2 <= 1e-14 * (1.0 + adh + ap + aq):
                break

            jac = s_cp * c2 + dt_st * dq2
            if jac <= 1e-14:
                jac = max(s_cp * c2 + dt_st * 1e-6, 1e-12)
            step = resid / jac
            if step > 40.0:
                step = 40.0
            elif step < -40.0:
                step = -40.0
            t_cand = t2 - step
            if t_cand < 1.0:
                t2 = 0.5 * (t2 + 1.0)
            elif t_cand > 380.0:
                t2 = 380.0
            else:
                t2 = t_cand
            astep = step if step >= 0.0 else -step
            at2 = t2 if t2 >= 0.0 else -t2
            if astep <= 1e-14 * (1.0 + at2):
                if t2 <= t_min_k:
                    h2 = c_lo * (t2 - t_min_k)
                    c2 = c_lo
                elif t2 >= t_max_k:
                    h2 = h_max + c_hi * (t2 - t_max_k)
                    c2 = c_hi
                else:
                    if not (t_list[idx] <= t2 < t_list[idx + 1]):
                        idx = int((_log(t2) - log_min) * inv_dlog)
                        if idx < 0:
                            idx = 0
                        elif idx > n_last:
                            idx = n_last
                        while idx < n_last and t2 >= t_list[idx + 1]:
                            idx += 1
                        while idx > 0 and t2 < t_list[idx]:
                            idx -= 1
                    dx = t2 - t_list[idx]
                    a3 = a3_t[idx]
                    a2 = a2_t[idx]
                    a1 = a1_t[idx]
                    h2 = ((a3 * dx + a2) * dx + a1) * dx + a0_t[idx]
                    c2 = (3.0 * a3 * dx + 2.0 * a2) * dx + a1
                t01 = 0.5 * (t2 + tf2_k)
                if t01 <= t_min_k:
                    g01 = gh * phi_min
                    q2 = g01 * (t2 - tf2_k)
                    dq2 = g01
                elif t01 >= t_max_k:
                    g01 = gh * phi_max
                    q2 = g01 * (t2 - tf2_k)
                    dq2 = g01
                else:
                    p25 = (t01 * 0.005) ** 0.25
                    g01 = gh * (0.70 + 0.30 * p25)
                    dt_v = t2 - tf2_k
                    q2 = g01 * dt_v
                    dq2 = g01 + gh * (0.0375 * p25 / t01) * dt_v
                resid = s_cp * (h2 - h_base) + dt_st * (q2 - p2_in)
                ares2 = resid if resid >= 0.0 else -resid
                break

        jac2 = s_cp * c2 + dt_st * dq2
        if jac2 < 1e-14:  # noqa: PLR1730
            jac2 = 1e-14
        inv_j2 = 1.0 / jac2
        a0 = one_ma * c_cur
        a1 = a_coef * c1
        u_cur = (s_cp * (a0 * u_cur + a1 * u1) - (h2 - h_base)) * inv_j2
        v_cur = (s_cp * (a0 * v_cur + a1 * v1) - dt_st * q2) * inv_j2
        z_cur = (s_cp * (a0 * z_cur + a1 * z1) + dt_st * p2_in) * inv_j2
        w_cur = (s_cp * (a0 * w_cur + a1 * w1)) * inv_j2
        t_cur = t2
        h_cur = h2
        c_cur = c2

        e_q01_j += dt_s * (one_mg * q1 + gamma * q2)
        e_in_j += dt_s * (one_mg * p1_in + gamma * p2_in)
        if ares1 > max_resid:  # noqa: PLR1730
            max_resid = ares1
        if ares2 > max_resid:  # noqa: PLR1730
            max_resid = ares2

    return t_cur, h_cur, c_cur, u_cur, v_cur, z_cur, w_cur, e_q01_j, e_in_j, max_resid


def propagate_cartridge_window(
    state: UnifiedCartridgeState,
    win: CartridgeWindowInput,
    s_cp: float,
    ln_gh: float,
    ln_pg: float = 0.0,
    *,
    max_substep_s: float = 2.5,
    min_substeps: int = 2,
    table: FastNode0EnthalpyTable = _DEFAULT_NODE0_TABLE,
) -> CartridgeWindowOutput:
    """Advance Node-0 cartridge across one window (including any inter-window gap) in place."""
    s_cp_eff = max(float(s_cp), 0.1)
    gh_eff = math.exp(min(max(float(ln_gh), -4.0), 4.0))
    gp_eff = math.exp(min(max(float(ln_pg), -0.10), 0.10))

    if not state.initialized:
        state.t_s = float(win.t_start_s)
        state.t_h_k = float(win.tf_top_start_k)
        state.tf_top_k = float(win.tf_top_start_k)
        state.u_ds_cp = 0.0
        state.v_dln_gh = 0.0
        state.z_dln_pg = 0.0
        state.w_dth0 = 1.0
        state.initialized = True

    t_cur = state.t_h_k
    h_cur, c_cur = table.eval_h_and_c(t_cur)
    u_cur = state.u_ds_cp
    v_cur = state.v_dln_gh
    z_cur = state.z_dln_pg
    w_cur = state.w_dth0
    max_resid = 0.0

    # 1. Bridge any inter-window gap [state.t_s, win.t_start_s] continuously
    gap_s = float(win.t_start_s) - state.t_s
    if gap_s > 1e-9:
        gap_prof = win.gap_profile
        use_gap_prof = False
        if gap_prof is not None and len(gap_prof) > 0:
            gap_dt_sum = 0.0
            for e in gap_prof:
                gap_dt_sum += e[0]
            use_gap_prof = abs(gap_dt_sum - gap_s) <= 1e-4 * max(gap_s, 1.0)
        if use_gap_prof:
            assert gap_prof is not None
            t_cur, h_cur, c_cur, u_cur, v_cur, z_cur, w_cur, _, _, res_g = _run_sdirk2_profile(
                t_cur,
                h_cur,
                c_cur,
                u_cur,
                v_cur,
                z_cur,
                w_cur,
                gap_prof,
                gp_eff,
                s_cp_eff,
                gh_eff,
                table,
            )
            max_resid = max(max_resid, res_g)
        else:
            p_gap_in = gp_eff * (
                win.power_avg_w if win.gap_power_w is None else float(win.gap_power_w)
            )
            n_gap = max(1, math.ceil(gap_s / max_substep_s))
            dt_g = gap_s / float(n_gap)
            tf0 = state.tf_top_k
            tf1 = float(win.tf_top_start_k)
            for k in range(1, n_gap + 1):
                frac = k / float(n_gap)
                tf_k = tf0 + frac * (tf1 - tf0)
                t_cur, h_cur, c_cur, u_cur, v_cur, z_cur, w_cur, _, res = _backward_euler_substep(
                    t_cur,
                    h_cur,
                    c_cur,
                    u_cur,
                    v_cur,
                    z_cur,
                    w_cur,
                    tf_k,
                    p_gap_in,
                    dt_g,
                    s_cp_eff,
                    gh_eff,
                    table,
                )
                max_resid = max(max_resid, res)

    t_h_a = t_cur
    h_a = h_cur
    c_a = c_cur
    u_a = u_cur
    v_a = v_cur
    z_a = z_cur
    w_a = w_cur

    # 2. Substep across window [win.t_start_s, win.t_end_s] with L-stable SDIRK2 (when
    # fine causal sub-window profile is attached) or Backward Euler fallback.
    dur_s = float(win.t_end_s) - float(win.t_start_s)
    has_halves = win.power_first_half_w is not None and win.power_second_half_w is not None
    p_first = float(win.power_first_half_w) if has_halves else float(win.power_avg_w)
    p_second = float(win.power_second_half_w) if has_halves else float(win.power_avg_w)
    p_bar_in = gp_eff * (0.5 * (p_first + p_second))
    if dur_s <= 1e-12:
        state.t_s = float(win.t_end_s)
        state.tf_top_k = float(win.tf_top_end_k)
        return CartridgeWindowOutput(
            q01_bar_w=p_bar_in,
            dq01_ds_cp=0.0,
            dq01_dln_gh=0.0,
            dq01_dln_pg=p_bar_in,
            dq01_dth0=0.0,
            q01_integral_w=p_bar_in,
            t_h_start_k=t_h_a,
            t_h_end_k=t_h_a,
            du_end_ds_cp=u_a,
            dv_end_dln_gh=v_a,
            dz_end_dln_pg=z_a,
            dw_end_dth0=w_a,
            max_newton_resid_j=max_resid,
        )

    sub_prof = win.substep_profile
    use_sub_prof = False
    if sub_prof is not None and len(sub_prof) > 0:
        sub_dt_sum = 0.0
        for e in sub_prof:
            sub_dt_sum += e[0]
        use_sub_prof = abs(sub_dt_sum - dur_s) <= 1e-4 * max(dur_s, 1.0)
    tf_a = float(win.tf_top_start_k)
    tf_b = float(win.tf_top_end_k)
    e_q01_j = 0.0

    if use_sub_prof:
        assert sub_prof is not None
        t_cur, h_cur, c_cur, u_cur, v_cur, z_cur, w_cur, e_q01_j, e_in_j, res_w = (
            _run_sdirk2_profile(
                t_cur,
                h_cur,
                c_cur,
                u_cur,
                v_cur,
                z_cur,
                w_cur,
                sub_prof,
                gp_eff,
                s_cp_eff,
                gh_eff,
                table,
            )
        )
        max_resid = max(max_resid, res_w)
        p_bar_in = e_in_j / dur_s
    else:
        n_sub = max(min_substeps, math.ceil(dur_s / max_substep_s))
        if has_halves and (n_sub % 2 != 0):
            n_sub += 1
        half_sub = n_sub // 2
        dt_sub = dur_s / float(n_sub)

        for k in range(1, n_sub + 1):
            frac = k / float(n_sub)
            tf_k = tf_a + frac * (tf_b - tf_a)
            p_in_k = gp_eff * (p_first if (not has_halves or k <= half_sub) else p_second)
            t_cur, h_cur, c_cur, u_cur, v_cur, z_cur, w_cur, q01_k, res = _backward_euler_substep(
                t_cur,
                h_cur,
                c_cur,
                u_cur,
                v_cur,
                z_cur,
                w_cur,
                tf_k,
                p_in_k,
                dt_sub,
                s_cp_eff,
                gh_eff,
                table,
            )
            e_q01_j += dt_sub * q01_k
            max_resid = max(max_resid, res)

    t_h_b = t_cur
    h_b = h_cur
    c_b = c_cur
    u_b = u_cur
    v_b = v_cur
    z_b = z_cur
    w_b = w_cur

    state.t_s = float(win.t_end_s)
    state.t_h_k = t_h_b
    state.tf_top_k = tf_b
    state.u_ds_cp = u_b
    state.v_dln_gh = v_b
    state.z_dln_pg = z_b
    state.w_dth0 = w_b

    dh_nom = h_b - h_a
    q01_bar = p_bar_in - (s_cp_eff * dh_nom) / dur_s
    q01_int = e_q01_j / dur_s
    dq01_ds_cp = -(dh_nom + s_cp_eff * (c_b * u_b - c_a * u_a)) / dur_s
    dq01_dln_gh = -(s_cp_eff * (c_b * v_b - c_a * v_a)) / dur_s
    dq01_dln_pg = p_bar_in - (s_cp_eff * (c_b * z_b - c_a * z_a)) / dur_s
    dq01_dth0 = -(s_cp_eff * (c_b * w_b - c_a * w_a)) / dur_s

    return CartridgeWindowOutput(
        q01_bar_w=q01_bar,
        dq01_ds_cp=dq01_ds_cp,
        dq01_dln_gh=dq01_dln_gh,
        dq01_dln_pg=dq01_dln_pg,
        dq01_dth0=dq01_dth0,
        q01_integral_w=q01_int,
        t_h_start_k=t_h_a,
        t_h_end_k=t_h_b,
        du_end_ds_cp=u_b,
        dv_end_dln_gh=v_b,
        dz_end_dln_pg=z_b,
        dw_end_dth0=w_b,
        max_newton_resid_j=max_resid,
    )


def _cartridge_window_input(window: WindowSummary, *, clear_gap: bool = False) -> CartridgeWindowInput:
    return CartridgeWindowInput(
        t_start_s=window.t_start_s,
        t_end_s=window.t_end_s,
        tf_top_start_k=window.tf_top_start_k,
        tf_top_end_k=window.tf_top_end_k,
        power_avg_w=window.power_avg_w,
        gap_power_w=None if clear_gap else window.gap_power_w,
        power_first_half_w=window.power_first_half_w,
        power_second_half_w=window.power_second_half_w,
        substep_profile=window.substep_profile,
        gap_profile=None if clear_gap else window.gap_profile,
        segment_id=window.segment_id,
    )


def propagate_cartridge_trajectory(
    windows: Sequence[CartridgeWindowInput],
    s_cp: float,
    ln_gh: float,
    ln_pg: float = 0.0,
    *,
    segment_ids: Sequence[int] | None = None,
    t_h_init_k: float | None = None,
    t_init_s: float | None = None,
    max_substep_s: float = 2.5,
    min_substeps: int = 2,
    table: FastNode0EnthalpyTable = _DEFAULT_NODE0_TABLE,
) -> list[CartridgeWindowOutput]:
    """Recompute exact cartridge trajectory & sensitivities cleanly, resetting across segments."""
    if not windows:
        return []
    segs = (
        [int(s) for s in segment_ids]
        if segment_ids is not None
        else [int(getattr(w, "segment_id", 0)) for w in windows]
    )
    t0_k = windows[0].tf_top_start_k if t_h_init_k is None else float(t_h_init_k)
    t0_s = windows[0].t_start_s if t_init_s is None else float(t_init_s)
    st = UnifiedCartridgeState(t_s=t0_s, t_h_k=t0_k, tf_top_k=t0_k, w_dth0=1.0, initialized=True)
    out: list[CartridgeWindowOutput] = []
    prev_seg: int | None = None
    for idx, w in enumerate(windows):
        cur_seg = segs[idx]
        w_in = w
        if prev_seg is not None and cur_seg != prev_seg:
            # Hard reset across unknown/excluded segment boundary (never inherit stale T_h!)
            st = UnifiedCartridgeState()
            if w.gap_profile is not None or w.gap_power_w is not None:
                w_in = replace(w, gap_profile=None, gap_power_w=None)
        out.append(
            propagate_cartridge_window(
                st,
                w_in,
                s_cp,
                ln_gh,
                ln_pg,
                max_substep_s=max_substep_s,
                min_substeps=min_substeps,
                table=table,
            )
        )
        prev_seg = cur_seg
    return out


# ---------------------------------------------------------------------------
# Configuration and Prior dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseModelConfig:
    """Observation noise, OU correlation, and thermal-inventory parameters."""

    white_k: float = 0.002
    ou_k: float = 0.005
    ou_tau_s: float = 20.0
    gm_ripple_k: float = 0.025
    gm_ripple_hz: float = 1.2
    power_noise_w: float = 0.008
    power_rel_noise: float = 0.002
    corr_residual_w: float = 0.015
    corr_residual_tau_s: float = 25.0
    grad_model_floor_k: float = 0.001
    grad_rel_floor: float = 0.0
    ss304_fixture_kg: float = _HEATER_SS_KG
    ss304_tf_top_kg: float = 0.0
    ss304_tf_mid_kg: float = 0.0
    ss304_tf_bot_kg: float = 0.0
    ss304_stage2_kg: float = _STAGE2_SS_KG
    cu_node0_kg: float | None = None
    cu_tf_top_kg: float | None = None
    cu_tf_mid_kg: float | None = None
    cu_tf_bot_kg: float | None = None
    min_window_samples: int = 4
    min_window_s: float = 3.0
    max_window_s: float = 45.0
    target_window_span_k: float = 5.0
    max_gap_s: float = 15.0
    power_reconstruction: Literal["trapezoidal", "zoh"] = "trapezoidal"

    def __post_init__(self) -> None:
        if self.power_reconstruction not in ("trapezoidal", "zoh"):
            raise ValueError(
                f"Unsupported power_reconstruction={self.power_reconstruction!r}; "
                "expected 'trapezoidal' or 'zoh'"
            )
        for fname in (
            "ss304_fixture_kg",
            "ss304_tf_top_kg",
            "ss304_tf_mid_kg",
            "ss304_tf_bot_kg",
            "ss304_stage2_kg",
        ):
            val = getattr(self, fname)
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(f"{fname} must be a non-negative finite number, got {val!r}")
            object.__setattr__(self, fname, float(val))
        cu_zone_names = ("cu_node0_kg", "cu_tf_top_kg", "cu_tf_mid_kg", "cu_tf_bot_kg")
        cu_vals: dict[str, float | None] = {}
        for fname in cu_zone_names:
            val = getattr(self, fname)
            if val is None:
                cu_vals[fname] = None
                continue
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(f"{fname} must be a non-negative finite number or None, got {val!r}")
            fval = float(val)
            object.__setattr__(self, fname, fval)
            cu_vals[fname] = fval
        body_vals = (cu_vals["cu_tf_top_kg"], cu_vals["cu_tf_mid_kg"], cu_vals["cu_tf_bot_kg"])
        any_cu_set = any(v is not None for v in cu_vals.values())
        all_body_set = all(v is not None for v in body_vals)
        if any_cu_set and not all_body_set:
            raise ValueError(
                "Explicit per-zone copper masses require cu_tf_top_kg, cu_tf_mid_kg, and "
                "cu_tf_bot_kg together (cu_node0_kg is optional and defaults to 0.0 when body zones are set)"
            )
        if all_body_set:
            tot_cu = (0.0 if cu_vals["cu_node0_kg"] is None else float(cu_vals["cu_node0_kg"])) + sum(
                float(v) for v in body_vals if v is not None
            )
            if tot_cu <= 0.0:
                raise ValueError(
                    "Explicit per-zone copper masses must sum to a strictly positive total mass"
                )

    @property
    def ss304_fixture_body_kg(self) -> float:
        """Total SS304 mass attached to fixture body zones (Tf_top + Tf_mid + Tf_bot)."""
        return float(self.ss304_tf_top_kg + self.ss304_tf_mid_kg + self.ss304_tf_bot_kg)

    @property
    def has_explicit_cu_zones(self) -> bool:
        """True iff explicit as-built per-zone copper masses were supplied."""
        return (
            self.cu_tf_top_kg is not None
            and self.cu_tf_mid_kg is not None
            and self.cu_tf_bot_kg is not None
        )

    @property
    def cu_fixture_total_kg(self) -> float | None:
        """Total explicit as-built copper fixture mass [kg], or None when using scaled defaults."""
        if not self.has_explicit_cu_zones:
            return None
        m_n0 = 0.0 if self.cu_node0_kg is None else float(self.cu_node0_kg)
        assert (
            self.cu_tf_top_kg is not None
            and self.cu_tf_mid_kg is not None
            and self.cu_tf_bot_kg is not None
        )
        return float(m_n0 + float(self.cu_tf_top_kg) + float(self.cu_tf_mid_kg) + float(self.cu_tf_bot_kg))


def resolve_fixture_cu_masses(
    total_cu_kg: float,
    noise: NoiseModelConfig | None = None,
) -> tuple[float, float, float, float]:
    """Resolve `(m_cu_node0, m_cu_tf_top, m_cu_tf_mid, m_cu_tf_bot)` [kg] consistently across OED2.

    When `noise` carries explicit per-zone Cu masses (`has_explicit_cu_zones=True`), returns the
    exact as-built Node-0 and 3-zone masses without re-splitting by nominal C1 fractions.
    Otherwise preserves the legacy C1 scaled fractions (`0.052 / 0.120 / 0.620 / 0.180` of `0.972 kg`)
    bit-for-bit.
    """
    if noise is not None and noise.has_explicit_cu_zones:
        m_n0 = 0.0 if noise.cu_node0_kg is None else float(noise.cu_node0_kg)
        assert (
            noise.cu_tf_top_kg is not None
            and noise.cu_tf_mid_kg is not None
            and noise.cu_tf_bot_kg is not None
        )
        return (
            m_n0,
            float(noise.cu_tf_top_kg),
            float(noise.cu_tf_mid_kg),
            float(noise.cu_tf_bot_kg),
        )
    fixture = C1FixtureMasses.scaled_to_cu_mass(total_cu_kg)
    fix_scale = max(float(total_cu_kg), 1e-6) / 0.972
    m_n0 = _HEATER_CU_KG * fix_scale
    m_top = max(fixture.cu_hot_kg - m_n0, 1e-6)
    return (m_n0, m_top, float(fixture.cu_mid_kg), float(fixture.cu_tail_kg))


@dataclass(frozen=True)
class PriorSpec:
    """Fixed-dimension Gaussian prior over theta = [q2_knots, 9 assembly parameters]."""

    t_grid_k: tuple[float, ...]
    mean: np.ndarray
    cov: np.ndarray
    R_prior: np.ndarray  # Upper triangular so R_prior.T @ R_prior == cov^{-1}
    q2_prior_sd: np.ndarray
    gp_lengthscale_log_t: float = 0.85
    assembly_prior: AssemblyPriorSpec = field(default_factory=AssemblyPriorSpec)

    @property
    def dim(self) -> int:
        return int(self.mean.size)

    @property
    def n_knots(self) -> int:
        return len(self.t_grid_k)

    @property
    def param_names(self) -> tuple[str, ...]:
        return ASSEMBLY_PARAM_NAMES


def build_prior_from_assembly(
    assembly_prior: AssemblyPriorSpec,
    t_grid_k: Sequence[float] | None = None,
) -> PriorSpec:
    """Construct joint Gaussian prior directly from researcher's `AssemblyPriorSpec`."""
    grid = DEFAULT_T_GRID_K if t_grid_k is None else validate_t_grid_k(t_grid_k)
    n = len(grid)
    q2_mean = np.array([float(prior_q2_curve_w(t)) for t in grid], dtype=np.float64)
    q2_sd = np.maximum(
        float(assembly_prior.q2_prior_floor_w),
        float(assembly_prior.q2_prior_rel_sd) * np.abs(q2_mean),
    )

    lengthscale = max(float(assembly_prior.q2_corr_length_log_t), 1e-3)
    log_t = np.log(np.asarray(grid, dtype=np.float64))
    dist = np.abs(log_t[:, None] - log_t[None, :])
    scaled = math.sqrt(3.0) * dist / lengthscale
    k_corr = (1.0 + scaled) * np.exp(-scaled)
    k_corr[np.diag_indices(n)] += 1e-6
    cov_q2 = (q2_sd[:, None] * k_corr) * q2_sd[None, :]

    k_scale_mean = max(float(assembly_prior.cu_k_scale_mean), 0.05)
    k_scale_log_sd = max(float(assembly_prior.cu_k_scale_sd) / k_scale_mean, 1e-4)
    pg_mean = max(float(assembly_prior.power_gain_mean), 0.1)
    pg_log_sd = max(float(assembly_prior.power_gain_sd) / pg_mean, 1e-5)

    assembly_mean = np.array(
        [
            float(assembly_prior.background_b0_w_mean),
            math.log(max(float(assembly_prior.rad_eps_a_m2_mean), 1e-6)),
            max(float(assembly_prior.cu_cp_scale_mean), 0.2),
            max(float(assembly_prior.stage2_mass_cu_kg_mean), 0.02),
            math.log(max(float(assembly_prior.contact_g20_w_per_k_mean), 1e-3)),
            float(assembly_prior.contact_exp_mean),
            math.log(k_scale_mean),
            max(float(assembly_prior.cu_rrr_mean), 10.0),
            math.log(max(float(assembly_prior.heater_contact_w_per_k_mean), 1e-3)),
            float(np.clip(assembly_prior.bg_fix_frac_mean, 0.05, 0.95)),
            math.log(pg_mean),
        ],
        dtype=np.float64,
    )
    assembly_sd = np.array(
        [
            max(float(assembly_prior.background_b0_w_sd), 1e-4),
            max(float(assembly_prior.rad_eps_a_log_sd), 1e-4),
            max(float(assembly_prior.cu_cp_scale_sd), 1e-4),
            max(float(assembly_prior.stage2_mass_cu_kg_sd), 1e-4),
            max(float(assembly_prior.contact_g20_log_sd), 1e-4),
            max(float(assembly_prior.contact_exp_sd), 1e-4),
            k_scale_log_sd,
            max(float(assembly_prior.cu_rrr_sd), 1e-2),
            max(float(assembly_prior.heater_contact_log_sd), 1e-4),
            max(float(assembly_prior.bg_fix_frac_sd), 1e-4),
            pg_log_sd,
        ],
        dtype=np.float64,
    )

    dim = n + N_ASSEMBLY_PARAMS
    mean = np.concatenate([q2_mean, assembly_mean])
    cov = np.zeros((dim, dim), dtype=np.float64)
    cov[:n, :n] = cov_q2
    cov[n:, n:] = np.diag(assembly_sd**2)

    chol_lower = np.linalg.cholesky(cov)
    inv_l = solve_triangular(chol_lower, np.eye(dim, dtype=np.float64), lower=True)
    _, r_prior = np.linalg.qr(inv_l, mode="reduced")
    signs = np.where(np.diag(r_prior) >= 0.0, 1.0, -1.0)
    r_prior = signs[:, None] * r_prior

    return PriorSpec(
        t_grid_k=grid,
        mean=mean,
        cov=cov,
        R_prior=r_prior,
        q2_prior_sd=q2_sd,
        gp_lengthscale_log_t=lengthscale,
        assembly_prior=assembly_prior,
    )


def build_default_prior(
    t_grid_k: Sequence[float] | None = None,
    *,
    assembly_prior: AssemblyPriorSpec | None = None,
    q2_min_sd_w: float | None = None,
    q2_rel_sd: float | None = None,
    gp_lengthscale_log_t: float | None = None,
    b0_mean_w: float | None = None,
    b0_sd_w: float | None = None,
    rad_eps_a_mean_m2: float | None = None,
    rad_eps_a_log_sd: float | None = None,
    cp_scale_mean: float | None = None,
    cp_scale_sd: float | None = None,
    stage2_mass_mean_kg: float | None = None,
    stage2_mass_sd_kg: float | None = None,
) -> PriorSpec:
    """Build joint PriorSpec from `AssemblyPriorSpec` with optional keyword overrides."""
    base = assembly_prior if assembly_prior is not None else AssemblyPriorSpec()
    spec = AssemblyPriorSpec(
        origin=base.origin,
        cu_cp_scale_mean=base.cu_cp_scale_mean if cp_scale_mean is None else float(cp_scale_mean),
        cu_cp_scale_sd=base.cu_cp_scale_sd if cp_scale_sd is None else float(cp_scale_sd),
        cu_k_scale_mean=base.cu_k_scale_mean,
        cu_k_scale_sd=base.cu_k_scale_sd,
        cu_rrr_mean=base.cu_rrr_mean,
        cu_rrr_sd=base.cu_rrr_sd,
        contact_g20_w_per_k_mean=base.contact_g20_w_per_k_mean,
        contact_g20_log_sd=base.contact_g20_log_sd,
        contact_exp_mean=base.contact_exp_mean,
        contact_exp_sd=base.contact_exp_sd,
        heater_contact_w_per_k_mean=base.heater_contact_w_per_k_mean,
        heater_contact_log_sd=base.heater_contact_log_sd,
        fixture_mass_cu_kg_mean=base.fixture_mass_cu_kg_mean,
        fixture_weighing_sd_kg=base.fixture_weighing_sd_kg,
        stage2_mass_cu_kg_mean=(
            base.stage2_mass_cu_kg_mean
            if stage2_mass_mean_kg is None
            else float(stage2_mass_mean_kg)
        ),
        stage2_mass_cu_kg_sd=(
            base.stage2_mass_cu_kg_sd if stage2_mass_sd_kg is None else float(stage2_mass_sd_kg)
        ),
        background_b0_w_mean=base.background_b0_w_mean if b0_mean_w is None else float(b0_mean_w),
        background_b0_w_sd=base.background_b0_w_sd if b0_sd_w is None else float(b0_sd_w),
        bg_fix_frac_mean=base.bg_fix_frac_mean,
        bg_fix_frac_sd=base.bg_fix_frac_sd,
        rad_eps_a_m2_mean=(
            base.rad_eps_a_m2_mean if rad_eps_a_mean_m2 is None else float(rad_eps_a_mean_m2)
        ),
        rad_eps_a_log_sd=(
            base.rad_eps_a_log_sd if rad_eps_a_log_sd is None else float(rad_eps_a_log_sd)
        ),
        power_gain_mean=base.power_gain_mean,
        power_gain_sd=base.power_gain_sd,
        initial_heater_temp_sd_k=base.initial_heater_temp_sd_k,
        q2_prior_rel_sd=base.q2_prior_rel_sd if q2_rel_sd is None else float(q2_rel_sd),
        q2_prior_floor_w=base.q2_prior_floor_w if q2_min_sd_w is None else float(q2_min_sd_w),
        q2_corr_length_log_t=(
            base.q2_corr_length_log_t
            if gp_lengthscale_log_t is None
            else float(gp_lengthscale_log_t)
        ),
    )
    return build_prior_from_assembly(spec, t_grid_k=t_grid_k)


# ---------------------------------------------------------------------------
# Sufficient statistics and result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerIntegralResult:
    """Honest causal zero-order-hold power integral over [t_start, t_end]."""

    power_avg_w: float
    var_w2: float
    covered_frac: float
    unknown_duration_s: float
    n_segments: int


@dataclass(frozen=True)
class WindowSummary:
    """Compact sufficient statistics of one strictly non-overlapping enthalpy window."""

    window_idx: int
    t_start_s: float
    t_end_s: float
    t_mid_s: float
    duration_s: float
    n_t2: int
    t2_start_k: float
    t2_end_k: float
    t2_mid_k: float
    tf_top_mid_k: float
    tf_mid_k: float
    tf_bot_mid_k: float
    t_screen_mid_k: float
    power_avg_w: float
    power_var_w2: float
    power_covered_frac: float
    dh_fixture_rate_w: float
    dh_stage2_rate_w: float
    dh_nom_rate_w: float  # (dH_fixture + dH_stage2) / L [W], negative during cooldown
    y_obs_w: float  # -dh_nom_rate_w [W], positive during cooldown (pure LHS observation)
    y_fix_w: float  # -dh_fixture_rate_w [W]
    y_s2_w: float  # -dh_stage2_rate_w [W]
    y_grad_k: float  # mean(Tf_top - Tf_bot) [K]
    var_fix_w2: float
    var_s2_w2: float
    var_tot_w2: float
    var_grad_k2: float
    var_corr_w2: float
    phi_bar: np.ndarray  # exact trapezoidal time-average of hat basis phi(T2(t))
    rad_drive_w_per_m2: float  # trapezoidal mean SIGMA * (T_screen^4 - Tf^4)
    rad_frac_top: float
    rad_frac_bot: float
    dt_contact_k: float  # mean(Tf_bot - T2) [K]
    t34_mid_k: float  # mean(0.5 * (Tf_bot + T2)) [K]
    t12_mid_k: float  # mean(0.5 * (Tf_top + Tf_mid)) [K]
    t23_mid_k: float  # mean(0.5 * (Tf_mid + Tf_bot)) [K]
    c_fix_nom_j_per_k: float
    c_s2_cu_per_kg_j_per_k: float
    c_s2_ss_nom_j_per_k: float
    c_heater_nom_j_per_k: float
    local_c_j_per_k: float
    w_top_cap: float
    w_bot_cap: float
    has_fixture_sensor: bool
    has_internal_grad: bool
    in_q2_domain: bool
    nominal_stage2_mass_cu_kg: float
    tf_top_start_k: float = 0.0
    tf_top_end_k: float = 0.0
    gap_power_w: float | None = None
    t1_mid_k: float | None = None
    power_first_half_w: float | None = None
    power_second_half_w: float | None = None
    var_grad_corr_k2: float = 0.0
    var_contact_ou_w2: float = 0.0
    dh_top_rate_w: float | None = None
    dh_bot_rate_w: float | None = None
    substep_profile: tuple[CartridgeSubstep, ...] | None = None
    gap_profile: tuple[CartridgeSubstep, ...] | None = None
    segment_id: int = 0
    var_contact_ind_k2: float | None = None
    var_contact_ou_k2: float | None = None
    var_t2_ind_k2: float | None = None
    var_tfb_ind_k2: float | None = None
    var_t2_ou_k2: float | None = None
    var_tfb_ou_k2: float | None = None
    var_qc_quad_unit_k2: float | None = None
    var_fix_base_w2: float | None = None
    var_s2_base_w2: float | None = None
    contact_t2_tw: tuple[np.ndarray, np.ndarray] | None = None
    contact_tfb_tw: tuple[np.ndarray, np.ndarray] | None = None
    contact_t2_temps: np.ndarray | None = None


@dataclass(frozen=True)
class ColdTailEstimate:
    """Local cold-tail operating summary restricted to narrow band near observed minimum T2."""

    t2_min_measured_k: float | None
    t_min_loaded_k: float | None
    t_min_loaded_sd_k: float | None
    slope_cold_w_per_k: float | None
    slope_cold_sd_w_per_k: float | None
    n_fit_windows: int
    fit_band_k: float
    net_4p2k_w: float | None
    net_4p2k_sd_w: float | None
    q2_4p2k_w: float | None
    q2_4p2k_sd_w: float | None
    has_4p2k_support: bool
    t1_mean_k: float | None
    t_screen_mean_k: float | None
    note: str = ""
    t_min_loaded_is_projected: bool = True


QuadratureGridProfile = Literal["stock_e0", "online", "freeze", "ref_1501", "ref_3001"]


@dataclass(frozen=True)
class ScalarMixtureMoments:
    """Exact moments and asymmetric quantiles `[q05, q50, q95]` of a 1D posterior marginal."""

    mean: float
    sd: float
    q05: float
    q50: float
    q95: float
    third_central_moment: float
    skewness: float


@dataclass(frozen=True)
class QuadratureMixtureComponents:
    """Exact 1D conditional-Gaussian quadrature mixture arrays for exact mixture PIT/Rosenblatt SBC."""

    grid_profile: str
    f_nodes: np.ndarray
    w_norm: np.ndarray
    log_dens_arr: np.ndarray
    mu_mat: np.ndarray
    cov_eta_batch: np.ndarray
    eta_idx: np.ndarray
    f_idx: int
    b0_idx: int
    b0_loc: int
    ess_q: float
    includes_clip_knots: bool
    _cond_eval_fn: Callable[[float], tuple[np.ndarray, np.ndarray]] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        for attr in (
            "f_nodes",
            "w_norm",
            "log_dens_arr",
            "mu_mat",
            "cov_eta_batch",
            "eta_idx",
        ):
            arr = np.array(getattr(self, attr), copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, attr, arr)

    def conditional_eta(self, f_val: float) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate exact conditional Gaussian `(mu_eta(f_val), cov_eta(f_val))` at `f_val`."""
        if self._cond_eval_fn is None:
            raise RuntimeError("conditional_eta evaluator is unavailable on this mixture instance")
        return self._cond_eval_fn(float(f_val))


@dataclass(frozen=True)
class QuadratureMixtureSummary:
    """Asymmetric posterior summary from the exact 1D conditional-Gaussian quadrature mixture.

    Preserves `(theta_map, cov, R_factor)` separately on `MapLaplaceResult` for full
    backward compatibility while exposing exact `[q05, q50, q95]` and skewness at freeze.
    """

    grid_profile: str
    n_quad_nodes: int
    ess_q: float
    includes_clip_knots: bool
    b0: ScalarMixtureMoments
    bg_fix_frac: ScalarMixtureMoments
    q2_knots: tuple[ScalarMixtureMoments, ...]
    n_ref_knots: tuple[ScalarMixtureMoments, ...] | None
    t_screen_ref_k: float | None
    components: QuadratureMixtureComponents | None = None


@dataclass
class _BilinearQuadStats:
    """Fixed-size O(dim^2) sufficient statistics of `(A, rhs_0, g_nl)` around `theta_lin`."""

    H_full: np.ndarray
    b_full: np.ndarray
    v_ag_full: np.ndarray
    r0_r0: float
    g2: float
    g_r0: float

    def copy(self) -> _BilinearQuadStats:
        return _BilinearQuadStats(
            self.H_full.copy(),
            self.b_full.copy(),
            self.v_ag_full.copy(),
            float(self.r0_r0),
            float(self.g2),
            float(self.g_r0),
        )

    def add_rows(self, G_w: np.ndarray, z_rel_w: np.ndarray, g_nl_w: np.ndarray) -> None:
        self.H_full += G_w.T @ G_w
        self.b_full += G_w.T @ z_rel_w
        self.v_ag_full += G_w.T @ g_nl_w
        self.r0_r0 += float(np.dot(z_rel_w, z_rel_w))
        self.g2 += float(np.dot(g_nl_w, g_nl_w))
        self.g_r0 += float(np.dot(g_nl_w, z_rel_w))


@dataclass(frozen=True)
class MapLaplaceResult:
    """Full MAP + Laplace posterior result for both online relin and retrospective batch."""

    theta_map: np.ndarray
    cov: np.ndarray
    R_factor: np.ndarray
    nis_chi2: float
    miscalibration_flag: bool
    covariance_inflated: bool
    inflation_factor: float
    discrepancy_sd_w: float
    relin_iters: int
    n_windows: int
    visited_mask: tuple[bool, ...]
    snapshot: BeliefSnapshot
    theta_mode: np.ndarray | None = None
    R_lin_factor: np.ndarray | None = None
    mixture_summary: QuadratureMixtureSummary | None = None
    mixture_components: QuadratureMixtureComponents | None = None
    monotone_descent: bool = True
    _quad_stats: _BilinearQuadStats | None = field(default=None, repr=False)
    nis_fix: float = 0.0
    nis_s2_given_fix: float = 0.0
    nis_s2_marginal: float = 0.0
    nis_grad: float = 0.0
    nis_r_channels: tuple[str, ...] = ()
    outer_var_passes: int = 1
    min_eig_sigma_fs: float | None = None
    min_chol_diag_sq_sigma_fs: float = 0.0
    _relin_sync: dict[str, Any] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class PredictedGain:
    """Non-mutating lookahead forecast for a candidate power action over a horizon."""

    predicted_q2_sd_w: tuple[float, ...]
    predicted_rms_sd_w: float
    predicted_max_sd_w: float
    sd_reduction_rms_w: float
    sd_reduction_max_w: float
    predicted_cooling_rate_k_per_s: float
    predicted_t2_end_k: float
    predicted_span_k: float
    predicted_visited_mask: tuple[bool, ...]
    predicted_window_s: float


# ---------------------------------------------------------------------------
# Causal channel normalization, ZOH power integration, and noise covariance
# ---------------------------------------------------------------------------


def _normalize_channel(channel: str) -> str:
    c = _observation_channel(channel)
    if c in ("P_a", "P_b", "P_total"):
        return "power_" + c[2:]
    return c.lower()


def integrate_power_zoh(
    times: Sequence[float],
    vals: Sequence[float],
    t_start: float,
    t_end: float,
    *,
    power_noise_w: float = 0.008,
    power_rel_noise: float = 0.002,
    max_hold_gap_s: float = 5.0,
    unknown_power_scale_w: float | None = None,
) -> PowerIntegralResult:
    """Honest causal zero-order-hold power integral over `[t_start, t_end]`.

    Rules:
    - NEVER extrapolates a later sample backwards to `t_start` before the first sample.
    - Tracks uncovered leading intervals and dropout gaps exceeding `max_hold_gap_s`.
    - Computes exact weighted variance `sum_i (dt_i / L)^2 * sigma_i^2` (`w^T Sigma w`)
      for independent conversions plus explicit uncertainty for any uncovered segments.
    """
    duration = float(t_end - t_start)
    if duration <= 1e-12:
        return PowerIntegralResult(0.0, 0.0, 0.0, 0.0, 0)

    n = len(times)
    if n == 0:
        scale = 1.0 if unknown_power_scale_w is None else max(float(unknown_power_scale_w), 0.1)
        return PowerIntegralResult(0.0, scale * scale, 0.0, duration, 0)

    # Collect indices up to t_end using linear backward scan (fast at tail)
    last_before = -1
    for i in range(n - 1, -1, -1):
        if times[i] <= t_start + 1e-9:
            last_before = i
            break

    energy = 0.0
    var_w2 = 0.0
    covered = 0.0
    unknown = 0.0
    n_seg = 0
    max_p_seen = 0.0

    # Handle leading segment before first available sample
    if last_before >= 0:
        cur_t = float(t_start)
        cur_p = float(vals[last_before])
        cur_sample_t = float(times[last_before])
        idx = last_before + 1
        max_p_seen = max(max_p_seen, abs(cur_p))
    else:
        # First sample arrives strictly AFTER t_start -> leading segment is UNKNOWN!
        first_t = float(times[0])
        if first_t >= t_end - 1e-9:
            scale = (
                max(abs(float(vals[0])), 1.0)
                if unknown_power_scale_w is None
                else max(float(unknown_power_scale_w), 0.1)
            )
            return PowerIntegralResult(0.0, scale * scale, 0.0, duration, 0)
        unknown += first_t - float(t_start)
        cur_t = first_t
        cur_p = float(vals[0])
        cur_sample_t = first_t
        idx = 1
        max_p_seen = max(max_p_seen, abs(cur_p))

    def _accumulate(seg_lo: float, seg_hi: float, p_val: float, sample_age_s: float) -> None:
        nonlocal energy, var_w2, covered, unknown, n_seg, max_p_seen
        dt = seg_hi - seg_lo
        if dt <= 1e-12:
            return
        max_p_seen = max(max_p_seen, abs(p_val))
        # Check if this hold extends past max_hold_gap_s (dropout gap)
        hold_limit = cur_sample_t + max_hold_gap_s
        if max_hold_gap_s > 0.0 and seg_hi > hold_limit + 1e-9:
            cov_hi = max(seg_lo, min(seg_hi, hold_limit))
            dt_cov = cov_hi - seg_lo
            dt_unk = seg_hi - cov_hi
            if dt_cov > 1e-12:
                energy += p_val * dt_cov
                w = dt_cov / duration
                sig = power_noise_w + power_rel_noise * abs(p_val)
                var_w2 += (w * sig) ** 2
                covered += dt_cov
                n_seg += 1
            if dt_unk > 1e-12:
                # Hold last known value as point estimate during dropout, but inflate variance
                energy += p_val * dt_unk
                unknown += dt_unk
        else:
            energy += p_val * dt
            w = dt / duration
            sig = power_noise_w + power_rel_noise * abs(p_val)
            var_w2 += (w * sig) ** 2
            covered += dt
            n_seg += 1
        _ = sample_age_s

    while idx < n and times[idx] < t_end - 1e-9:
        nxt_t = float(times[idx])
        if nxt_t > cur_t:
            _accumulate(cur_t, nxt_t, cur_p, cur_t - cur_sample_t)
            cur_t = nxt_t
        cur_p = float(vals[idx])
        cur_sample_t = nxt_t
        idx += 1

    if t_end > cur_t:
        _accumulate(cur_t, float(t_end), cur_p, cur_t - cur_sample_t)

    if unknown > 1e-12:
        scale = (
            max(max_p_seen, 1.0)
            if unknown_power_scale_w is None
            else max(float(unknown_power_scale_w), 0.1)
        )
        var_w2 += ((unknown / duration) * scale) ** 2

    return PowerIntegralResult(
        power_avg_w=float(energy / duration),
        var_w2=float(max(var_w2, 1e-12)),
        covered_frac=float(min(max(covered / duration, 0.0), 1.0)),
        unknown_duration_s=float(unknown),
        n_segments=int(n_seg),
    )


def integrate_power_trapezoidal(
    times: Sequence[float],
    vals: Sequence[float],
    t_start: float,
    t_end: float,
    *,
    power_noise_w: float = 0.008,
    power_rel_noise: float = 0.002,
    max_hold_gap_s: float = 5.0,
    unknown_power_scale_w: float | None = None,
) -> PowerIntegralResult:
    """Honest causal piecewise-linear trapezoidal power integral over `[t_start, t_end]`.

    Rules:
    - ZERO backward extrapolation before `times[0]` (strictly `0.0 W` & unknown before first sample).
    - Piecewise-linear interpolation between consecutive samples when `t_{i+1} - t_i <= max_hold_gap_s`.
    - Right-holds `v_i` across dropout gaps (`t_{i+1} - t_i > max_hold_gap_s`) and past `times[-1]`,
      recording `unknown_duration_s` and inflating variance past `max_hold_gap_s` identically to
      `integrate_power_zoh`.
    - Propagates exact per-sample quadrature weight variance `sum_i (w_i / L)^2 * sigma_i^2`.
    """
    duration = float(t_end - t_start)
    if duration <= 1e-12:
        return PowerIntegralResult(0.0, 0.0, 0.0, 0.0, 0)

    n = len(times)
    if n == 0:
        scale = 1.0 if unknown_power_scale_w is None else max(float(unknown_power_scale_w), 0.1)
        return PowerIntegralResult(0.0, scale * scale, 0.0, duration, 0)

    # Locate starting sample via exact binary search (`times[i] <= t_start`)
    i_after_start = bisect_right(times, float(t_start))
    last_before = i_after_start - 1

    energy = 0.0
    covered = 0.0
    unknown = 0.0
    n_seg = 0
    max_p_seen = 0.0
    sample_weights: dict[int, float] = {}

    if last_before < 0:
        first_t = float(times[0])
        if first_t >= float(t_end) - 1e-12:
            scale = (
                max(abs(float(vals[0])), 1.0)
                if unknown_power_scale_w is None
                else max(float(unknown_power_scale_w), 0.1)
            )
            return PowerIntegralResult(0.0, scale * scale, 0.0, duration, 0)
        unknown += first_t - float(t_start)
        cur_t = first_t
        idx = 0
    else:
        cur_t = float(t_start)
        idx = last_before

    def _add_hold_segment(seg_lo: float, seg_hi: float, sample_idx: int) -> None:
        nonlocal energy, covered, unknown, n_seg, max_p_seen
        dt = seg_hi - seg_lo
        if dt <= 1e-12:
            return
        p_val = float(vals[sample_idx])
        t_samp = float(times[sample_idx])
        max_p_seen = max(max_p_seen, abs(p_val))
        hold_limit = t_samp + max_hold_gap_s
        if max_hold_gap_s > 0.0 and seg_hi > hold_limit + 1e-9:
            cov_hi = max(seg_lo, min(seg_hi, hold_limit))
            dt_cov = cov_hi - seg_lo
            dt_unk = seg_hi - cov_hi
            if dt_cov > 1e-12:
                energy += p_val * dt_cov
                sample_weights[sample_idx] = sample_weights.get(sample_idx, 0.0) + dt_cov
                covered += dt_cov
                n_seg += 1
            if dt_unk > 1e-12:
                energy += p_val * dt_unk
                unknown += dt_unk
        else:
            energy += p_val * dt
            sample_weights[sample_idx] = sample_weights.get(sample_idx, 0.0) + dt
            covered += dt
            n_seg += 1

    t_end_f = float(t_end)
    while idx < n - 1 and cur_t < t_end_f - 1e-12:
        t0 = float(times[idx])
        t1 = float(times[idx + 1])
        seg_lo = max(cur_t, t0)
        seg_hi = min(t_end_f, t1)
        dt = seg_hi - seg_lo
        if dt > 1e-12:
            dt_pair = t1 - t0
            if max_hold_gap_s > 0.0 and dt_pair > max_hold_gap_s + 1e-9:
                _add_hold_segment(seg_lo, seg_hi, idx)
            else:
                v0 = float(vals[idx])
                v1 = float(vals[idx + 1])
                max_p_seen = max(max_p_seen, abs(v0), abs(v1))
                inv_pair = 1.0 / max(dt_pair, 1e-15)
                s0 = (seg_lo - t0) * inv_pair
                s1 = (seg_hi - t0) * inv_pair
                w1 = 0.5 * dt * (s0 + s1)
                w0 = dt - w1
                energy += w0 * v0 + w1 * v1
                sample_weights[idx] = sample_weights.get(idx, 0.0) + w0
                sample_weights[idx + 1] = sample_weights.get(idx + 1, 0.0) + w1
                covered += dt
                n_seg += 1
            cur_t = seg_hi
        if t1 >= t_end_f - 1e-12:
            break
        idx += 1

    # Trailing right-hold past times[-1]
    if t_end_f > cur_t + 1e-12:
        _add_hold_segment(cur_t, t_end_f, n - 1)

    var_w2 = 0.0
    inv_dur = 1.0 / duration
    for s_idx, w_s in sample_weights.items():
        sig = power_noise_w + power_rel_noise * abs(float(vals[s_idx]))
        var_w2 += (w_s * inv_dur * sig) ** 2

    if unknown > 1e-12:
        scale = (
            max(max_p_seen, 1.0)
            if unknown_power_scale_w is None
            else max(float(unknown_power_scale_w), 0.1)
        )
        var_w2 += ((unknown * inv_dur) * scale) ** 2

    return PowerIntegralResult(
        power_avg_w=float(energy * inv_dur),
        var_w2=float(max(var_w2, 1e-12)),
        covered_frac=float(min(max(covered * inv_dur, 0.0), 1.0)),
        unknown_duration_s=float(unknown),
        n_segments=int(n_seg),
    )


def exact_trapezoidal_weights(
    ts_all: np.ndarray,
    t_a: float,
    t_b: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact linear weights w on ts_all so sum(w * val) == _window_mean_in_interval(t_a, t_b)."""
    ts = np.asarray(ts_all, dtype=np.float64)
    dur = float(t_b) - float(t_a)
    if ts.size == 0 or dur <= 1e-12:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    ia = int(np.searchsorted(ts, t_a))
    ib = int(np.searchsorted(ts, t_b))

    def _interp_spec(tq: float) -> list[tuple[int, float]]:
        pos = int(np.searchsorted(ts, tq))
        if pos <= 0:
            return [(0, 1.0)]
        if pos >= ts.size:
            return [(int(ts.size - 1), 1.0)]
        t0, t1 = float(ts[pos - 1]), float(ts[pos])
        if abs(t1 - t0) <= 1e-12:
            return [(pos, 1.0)]
        frac = (tq - t0) / (t1 - t0)
        return [(pos - 1, 1.0 - frac), (pos, frac)]

    pts: list[tuple[float, list[tuple[int, float]]]] = [(float(t_a), _interp_spec(float(t_a)))]
    for idx in range(max(ia, 0), min(ib, ts.size)):
        if t_a + 1e-12 < float(ts[idx]) < t_b - 1e-12:
            pts.append((float(ts[idx]), [(idx, 1.0)]))
    pts.append((float(t_b), _interp_spec(float(t_b))))

    w_map: dict[int, float] = {}
    for m in range(len(pts) - 1):
        dt = pts[m + 1][0] - pts[m][0]
        fac = 0.5 * dt / dur
        for idx, coeff in pts[m][1]:
            w_map[idx] = w_map.get(idx, 0.0) + fac * coeff
        for idx, coeff in pts[m + 1][1]:
            w_map[idx] = w_map.get(idx, 0.0) + fac * coeff
    idxs = sorted(w_map.keys())
    return ts[idxs], np.array([w_map[i] for i in idxs], dtype=np.float64)


@dataclass
class _ExactWindowNoiseAux:
    """Conductance-free separated T2 / Tf_bot contact & base noise statistics for M3_joint_2x2 + Q2'(T2) EIV."""

    var_contact_ind_k2: np.ndarray
    var_contact_ou_k2: np.ndarray
    cov_contact_ou_k2: np.ndarray
    var_t2_ind_k2: np.ndarray
    var_tfb_ind_k2: np.ndarray
    var_t2_ou_k2: np.ndarray
    var_tfb_ou_k2: np.ndarray
    cov_t2_ou_k2: np.ndarray
    cov_tfb_ou_k2: np.ndarray
    var_fix_base_w2: np.ndarray
    var_s2_base_w2: np.ndarray
    var_qc_quad_unit_k2: np.ndarray
    t2_tw_list: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    fb_tw_list: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    unit_ou_t2: tuple[float | None, ...] = ()
    unit_ou_tfb: tuple[float | None, ...] = ()


class _IncrementalWindowNoiseAuxCache:
    """Append-only exact cache for `_build_exact_window_noise_aux` with fail-closed validation.

    Rebuilds from scratch if noise/prior signatures change, the window sequence shrinks,
    or any prefix window identity or segment ID differs from the cached prefix.
    """

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._sig: tuple[Any, ...] | None = None
        self._windows_ref: list[WindowSummary] = []
        self._seg_prefix: list[int] = []
        self._aux: _ExactWindowNoiseAux | None = None
        self._t2_tw: list[tuple[np.ndarray, np.ndarray]] = []
        self._fb_tw: list[tuple[np.ndarray, np.ndarray]] = []
        self._has_tw: list[bool] = []
        self._t2_lo: list[float] = []
        self._t2_hi: list[float] = []
        self._c2_l: list[float] = []
        self._c2_r: list[float] = []
        self._fb_lo: list[float] = []
        self._fb_hi: list[float] = []
        self._cb_l: list[float] = []
        self._cb_r: list[float] = []
        self._unit_ou_t2: list[float | None] = []
        self._unit_ou_tfb: list[float | None] = []

    @staticmethod
    def _signature(prior: PriorSpec, noise: NoiseModelConfig) -> tuple[Any, ...]:
        return (
            prior.t_grid_k,
            prior.assembly_prior,
            noise,
        )

    def get_or_update(
        self,
        windows: Sequence[WindowSummary],
        prior: PriorSpec,
        noise: NoiseModelConfig,
        seg_arr: np.ndarray,
    ) -> _ExactWindowNoiseAux:
        m = len(windows)
        sig = self._signature(prior, noise)
        seg_list = [int(x) for x in seg_arr.tolist()]
        old_m = len(self._windows_ref)

        prefix_valid = (
            self._aux is not None
            and self._sig == sig
            and m >= old_m
            and all(
                windows[k] is self._windows_ref[k] and seg_list[k] == self._seg_prefix[k]
                for k in range(old_m)
            )
        )
        if not prefix_valid:
            self.clear()
            old_m = 0

        if old_m == m and self._aux is not None:
            return self._aux

        var_c_ind = np.zeros(m, dtype=np.float64)
        var_c_ou = np.zeros(m, dtype=np.float64)
        var_t2_ind = np.zeros(m, dtype=np.float64)
        var_tfb_ind = np.zeros(m, dtype=np.float64)
        var_t2_ou = np.zeros(m, dtype=np.float64)
        var_tfb_ou = np.zeros(m, dtype=np.float64)
        var_fix_base = np.zeros(m, dtype=np.float64)
        var_s2_base = np.zeros(m, dtype=np.float64)
        var_qc_unit = np.zeros(m, dtype=np.float64)
        cov_ou_t2 = np.zeros((m, m), dtype=np.float64)
        cov_ou_tfb = np.zeros((m, m), dtype=np.float64)

        if old_m > 0 and self._aux is not None:
            prev = self._aux
            var_c_ind[:old_m] = prev.var_contact_ind_k2
            var_c_ou[:old_m] = prev.var_contact_ou_k2
            var_t2_ind[:old_m] = prev.var_t2_ind_k2
            var_tfb_ind[:old_m] = prev.var_tfb_ind_k2
            var_t2_ou[:old_m] = prev.var_t2_ou_k2
            var_tfb_ou[:old_m] = prev.var_tfb_ou_k2
            var_fix_base[:old_m] = prev.var_fix_base_w2
            var_s2_base[:old_m] = prev.var_s2_base_w2
            var_qc_unit[:old_m] = prev.var_qc_quad_unit_k2
            cov_ou_t2[:old_m, :old_m] = prev.cov_t2_ou_k2
            cov_ou_tfb[:old_m, :old_m] = prev.cov_tfb_ou_k2

        tau_ou = max(float(noise.ou_tau_s), 0.0)
        ou2 = float(noise.ou_k) ** 2
        has_ou = ou2 > 0.0 and tau_ou > 0.0
        inv_tau = (1.0 / tau_ou) if has_ou else 0.0

        for k in range(old_m, m):
            w = windows[k]
            v_ci, v_co, vt2i, vfbi, vt2o, vfbo, v_fb, v_sb, qcu, tw2, twb = (
                _resolve_single_window_contact_aux(w, prior, noise)
            )
            var_c_ind[k] = v_ci
            var_c_ou[k] = v_co
            var_t2_ind[k] = vt2i
            var_tfb_ind[k] = vfbi
            var_t2_ou[k] = vt2o
            var_tfb_ou[k] = vfbo
            var_fix_base[k] = v_fb
            var_s2_base[k] = v_sb
            var_qc_unit[k] = qcu
            self._t2_tw.append(tw2)
            self._fb_tw.append(twb)
            self._windows_ref.append(w)
            self._seg_prefix.append(seg_list[k])

            if has_ou:
                cov_ou_t2[k, k] = vt2o
                cov_ou_tfb[k, k] = vfbo
                if w.has_fixture_sensor and v_co > 0.0:
                    t2_tk, t2_wk = tw2
                    fb_tk, fb_wk = twb
                    m2 = np.abs(t2_wk) > 1e-15
                    mb = np.abs(fb_wk) > 1e-15
                    t2_tk, t2_wk = t2_tk[m2], t2_wk[m2]
                    fb_tk, fb_wk = fb_tk[mb], fb_wk[mb]
                    if t2_tk.size > 0 and fb_tk.size > 0:
                        lo2 = float(np.min(t2_tk))
                        hi2 = float(np.max(t2_tk))
                        lob = float(np.min(fb_tk))
                        hib = float(np.max(fb_tk))
                        self._has_tw.append(True)
                        self._t2_lo.append(lo2)
                        self._t2_hi.append(hi2)
                        self._c2_l.append(float(np.dot(t2_wk, np.exp(-(t2_tk - lo2) * inv_tau))))
                        self._c2_r.append(float(np.dot(t2_wk, np.exp(-(hi2 - t2_tk) * inv_tau))))
                        self._fb_lo.append(lob)
                        self._fb_hi.append(hib)
                        self._cb_l.append(float(np.dot(fb_wk, np.exp(-(fb_tk - lob) * inv_tau))))
                        self._cb_r.append(float(np.dot(fb_wk, np.exp(-(hib - fb_tk) * inv_tau))))
                        self._unit_ou_t2.append(
                            _Joint2x2OuWhitenerState._unit_ou_var(t2_tk, t2_wk, tau_ou)
                        )
                        self._unit_ou_tfb.append(
                            _Joint2x2OuWhitenerState._unit_ou_var(fb_tk, fb_wk, tau_ou)
                        )
                    else:
                        self._has_tw.append(False)
                        self._t2_lo.append(0.0)
                        self._t2_hi.append(0.0)
                        self._c2_l.append(0.0)
                        self._c2_r.append(0.0)
                        self._fb_lo.append(0.0)
                        self._fb_hi.append(0.0)
                        self._cb_l.append(0.0)
                        self._cb_r.append(0.0)
                        self._unit_ou_t2.append(None)
                        self._unit_ou_tfb.append(None)
                else:
                    self._has_tw.append(False)
                    self._t2_lo.append(0.0)
                    self._t2_hi.append(0.0)
                    self._c2_l.append(0.0)
                    self._c2_r.append(0.0)
                    self._fb_lo.append(0.0)
                    self._fb_hi.append(0.0)
                    self._cb_l.append(0.0)
                    self._cb_r.append(0.0)
                    self._unit_ou_t2.append(None)
                    self._unit_ou_tfb.append(None)
            else:
                self._unit_ou_t2.append(None)
                self._unit_ou_tfb.append(None)

        if has_ou:
            max_gap = 40.0 * tau_ou
            for k in range(m):
                if not self._has_tw[k]:
                    continue
                seg_k = seg_list[k]
                t_end_k = float(windows[k].t_end_s)
                j_start = max(k + 1, old_m)
                for j in range(j_start, m):
                    if seg_list[j] != seg_k:
                        continue
                    if not self._has_tw[j]:
                        continue
                    if float(windows[j].t_start_s) - t_end_k > max_gap:
                        break
                    if self._t2_lo[j] >= self._t2_hi[k]:
                        c2 = (
                            self._c2_r[k]
                            * math.exp(-(self._t2_lo[j] - self._t2_hi[k]) * inv_tau)
                            * self._c2_l[j]
                        )
                    else:
                        t2_tk, t2_wk = self._t2_tw[k]
                        t2_tj, t2_wj = self._t2_tw[j]
                        c2 = float(
                            t2_wk
                            @ (np.exp(-np.abs(t2_tk[:, None] - t2_tj[None, :]) * inv_tau) @ t2_wj)
                        )
                    if self._fb_lo[j] >= self._fb_hi[k]:
                        cb = (
                            self._cb_r[k]
                            * math.exp(-(self._fb_lo[j] - self._fb_hi[k]) * inv_tau)
                            * self._cb_l[j]
                        )
                    else:
                        fb_tk, fb_wk = self._fb_tw[k]
                        fb_tj, fb_wj = self._fb_tw[j]
                        cb = float(
                            fb_wk
                            @ (np.exp(-np.abs(fb_tk[:, None] - fb_tj[None, :]) * inv_tau) @ fb_wj)
                        )
                    v2 = ou2 * c2
                    vb = ou2 * cb
                    cov_ou_t2[k, j] = v2
                    cov_ou_t2[j, k] = v2
                    cov_ou_tfb[k, j] = vb
                    cov_ou_tfb[j, k] = vb

        self._sig = sig
        self._aux = _ExactWindowNoiseAux(
            var_contact_ind_k2=var_c_ind,
            var_contact_ou_k2=var_c_ou,
            cov_contact_ou_k2=cov_ou_t2 + cov_ou_tfb,
            var_t2_ind_k2=var_t2_ind,
            var_tfb_ind_k2=var_tfb_ind,
            var_t2_ou_k2=var_t2_ou,
            var_tfb_ou_k2=var_tfb_ou,
            cov_t2_ou_k2=cov_ou_t2,
            cov_tfb_ou_k2=cov_ou_tfb,
            var_fix_base_w2=var_fix_base,
            var_s2_base_w2=var_s2_base,
            var_qc_quad_unit_k2=var_qc_unit,
            t2_tw_list=tuple(self._t2_tw),
            fb_tw_list=tuple(self._fb_tw),
            unit_ou_t2=tuple(self._unit_ou_t2),
            unit_ou_tfb=tuple(self._unit_ou_tfb),
        )
        return self._aux


def _resolve_single_window_contact_aux(
    w: WindowSummary,
    prior: PriorSpec,
    noise: NoiseModelConfig,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Return exact conductance-free contact, separated T2/Tf_bot, & base variances for one window.

    Returns `(v_c_ind, v_c_ou, v_t2_ind, v_tfb_ind, v_t2_ou, v_tfb_ou, v_fix_base, v_s2_base,
    var_qc_quad_unit_k2, (t2_t, t2_w), (fb_t, fb_w))`.
    """
    if (
        w.var_contact_ind_k2 is not None
        and w.var_contact_ou_k2 is not None
        and w.var_qc_quad_unit_k2 is not None
        and w.var_fix_base_w2 is not None
        and w.var_s2_base_w2 is not None
    ):
        if w.contact_t2_tw is not None and w.contact_tfb_tw is not None:
            tw2 = w.contact_t2_tw
            twb = w.contact_tfb_tw
        else:
            sl_t = np.linspace(float(w.t_start_s), float(w.t_end_s), max(int(w.n_t2), 2), dtype=np.float64)
            tw2 = exact_trapezoidal_weights(sl_t, float(w.t_start_s), float(w.t_end_s))
            twb = tw2
        v_ci = float(w.var_contact_ind_k2)
        v_co = float(w.var_contact_ou_k2)
        if (
            w.var_t2_ind_k2 is not None
            and w.var_tfb_ind_k2 is not None
            and w.var_t2_ou_k2 is not None
            and w.var_tfb_ou_k2 is not None
        ):
            v_t2_i = float(w.var_t2_ind_k2)
            v_fb_i = float(w.var_tfb_ind_k2)
            v_t2_o = float(w.var_t2_ou_k2)
            v_fb_o = float(w.var_tfb_ou_k2)
        else:
            v_t2_i = 0.5 * v_ci
            v_fb_i = 0.5 * v_ci
            v_t2_o = 0.5 * v_co
            v_fb_o = 0.5 * v_co
        v_fb = float(w.var_fix_base_w2)
        v_sb = float(w.var_s2_base_w2)
        qcu = float(w.var_qc_quad_unit_k2)
        # Honor explicit synthetic variance overrides via dataclasses.replace(w, var_fix_w2=..., ...)
        if (
            v_fb > float(w.var_fix_w2) + 1e-9
            or v_sb > float(w.var_s2_w2) + 1e-9
            or (float(w.var_contact_ou_w2) <= 0.0 and v_co > 0.0)
        ):
            v_fb = min(v_fb, float(w.var_fix_w2))
            v_sb = min(v_sb, float(w.var_s2_w2))
            if float(w.var_contact_ou_w2) <= 0.0:
                v_co = 0.0
                v_t2_o = 0.0
                v_fb_o = 0.0
            if float(w.var_fix_w2) < float(w.var_fix_base_w2) - 1e-9:
                v_ci = 0.0
                v_t2_i = 0.0
                v_fb_i = 0.0
                qcu = 0.0
        return (
            v_ci,
            v_co,
            v_t2_i,
            v_fb_i,
            v_t2_o,
            v_fb_o,
            max(v_fb, 1e-10),
            max(v_sb, 1e-10),
            qcu,
            tw2,
            twb,
        )

    # Fallback for legacy / hand-constructed WindowSummary without stored conductance-free fields
    t_a, t_b = float(w.t_start_s), float(w.t_end_s)
    t34 = max(float(w.t34_mid_k), 2.0)
    g20_p = max(float(prior.assembly_prior.contact_g20_w_per_k_mean), 0.1)
    cexp_p = float(prior.assembly_prior.contact_exp_mean)
    g_prior = g20_p * ((t34 / 20.0) ** cexp_p)
    n_t2 = max(int(w.n_t2), 2)
    sl_t = np.linspace(t_a, t_b, n_t2, dtype=np.float64)
    w_unif = np.full(sl_t.size, 1.0 / max(sl_t.size, 1), dtype=np.float64)
    vi_b_u, _ = _weighted_temp_noise_components(sl_t, w_unif, noise, ripple_weight=0.60)
    vi_2_u, _ = _weighted_temp_noise_components(sl_t, w_unif, noise, ripple_weight=1.00)
    stored_ind = (g_prior**2) * (vi_b_u + vi_2_u) if w.has_fixture_sensor else 0.0
    t_span_fit = abs(float(w.t2_end_k) - float(w.t2_start_k))
    qc_unit = (
        (0.015 * float(w.dt_contact_k) * min(t_span_fit / max(t34, 4.0), 1.0)) ** 2
        if w.has_fixture_sensor
        else 0.0
    )
    stored_qc_quad = (g_prior**2) * qc_unit
    v_fix_base = max(float(w.var_fix_w2) - stored_ind - stored_qc_quad, 1e-10)
    v_s2_base = max(float(w.var_s2_w2) - stored_ind - stored_qc_quad, 1e-10)
    t2_t, t2_w = exact_trapezoidal_weights(sl_t, t_a, t_b)
    vi_2, vo_2 = _weighted_temp_noise_components(t2_t, t2_w, noise, ripple_weight=1.00)
    vi_b, vo_b = _weighted_temp_noise_components(t2_t, t2_w, noise, ripple_weight=0.60)
    v_t2_i = float(vi_2) if w.has_fixture_sensor else 0.0
    v_fb_i = float(vi_b) if w.has_fixture_sensor else 0.0
    v_t2_o = float(vo_2) if w.has_fixture_sensor else 0.0
    v_fb_o = float(vo_b) if w.has_fixture_sensor else 0.0
    v_c_ind = v_t2_i + v_fb_i
    v_c_ou = v_t2_o + v_fb_o
    return (
        v_c_ind,
        v_c_ou,
        v_t2_i,
        v_fb_i,
        v_t2_o,
        v_fb_o,
        v_fix_base,
        v_s2_base,
        qc_unit,
        (t2_t, t2_w),
        (t2_t, t2_w),
    )


def _build_exact_window_noise_aux(
    windows: Sequence[WindowSummary],
    prior: PriorSpec,
    noise: NoiseModelConfig,
    seg_arr: np.ndarray,
) -> _ExactWindowNoiseAux:
    """Build exact conductance-free separated T2/Tf_bot contact variances & within-segment OU cov."""
    m = len(windows)
    var_c_ind = np.zeros(m, dtype=np.float64)
    var_c_ou = np.zeros(m, dtype=np.float64)
    var_t2_ind = np.zeros(m, dtype=np.float64)
    var_tfb_ind = np.zeros(m, dtype=np.float64)
    var_t2_ou = np.zeros(m, dtype=np.float64)
    var_tfb_ou = np.zeros(m, dtype=np.float64)
    var_fix_base = np.zeros(m, dtype=np.float64)
    var_s2_base = np.zeros(m, dtype=np.float64)
    var_qc_unit = np.zeros(m, dtype=np.float64)
    t2_tw: list[tuple[np.ndarray, np.ndarray]] = []
    fb_tw: list[tuple[np.ndarray, np.ndarray]] = []

    for k, w in enumerate(windows):
        v_ci, v_co, vt2i, vfbi, vt2o, vfbo, v_fb, v_sb, qcu, tw2, twb = (
            _resolve_single_window_contact_aux(w, prior, noise)
        )
        var_c_ind[k] = v_ci
        var_c_ou[k] = v_co
        var_t2_ind[k] = vt2i
        var_tfb_ind[k] = vfbi
        var_t2_ou[k] = vt2o
        var_tfb_ou[k] = vfbo
        var_fix_base[k] = v_fb
        var_s2_base[k] = v_sb
        var_qc_unit[k] = qcu
        t2_tw.append(tw2)
        fb_tw.append(twb)

    cov_ou_t2 = np.zeros((m, m), dtype=np.float64)
    cov_ou_tfb = np.zeros((m, m), dtype=np.float64)
    tau_ou = max(float(noise.ou_tau_s), 0.0)
    ou2 = float(noise.ou_k) ** 2
    if ou2 > 0.0 and tau_ou > 0.0:
        inv_tau = 1.0 / tau_ou
        t2_lo = np.zeros(m, dtype=np.float64)
        t2_hi = np.zeros(m, dtype=np.float64)
        c2_l = np.zeros(m, dtype=np.float64)
        c2_r = np.zeros(m, dtype=np.float64)
        fb_lo = np.zeros(m, dtype=np.float64)
        fb_hi = np.zeros(m, dtype=np.float64)
        cb_l = np.zeros(m, dtype=np.float64)
        cb_r = np.zeros(m, dtype=np.float64)
        has_tw = np.zeros(m, dtype=bool)
        for k in range(m):
            cov_ou_t2[k, k] = var_t2_ou[k]
            cov_ou_tfb[k, k] = var_tfb_ou[k]
            if not windows[k].has_fixture_sensor or var_c_ou[k] <= 0.0:
                continue
            t2_tk, t2_wk = t2_tw[k]
            fb_tk, fb_wk = fb_tw[k]
            m2 = np.abs(t2_wk) > 1e-15
            mb = np.abs(fb_wk) > 1e-15
            t2_tk, t2_wk = t2_tk[m2], t2_wk[m2]
            fb_tk, fb_wk = fb_tk[mb], fb_wk[mb]
            if t2_tk.size == 0 or fb_tk.size == 0:
                continue
            has_tw[k] = True
            t2_lo[k] = float(np.min(t2_tk))
            t2_hi[k] = float(np.max(t2_tk))
            c2_l[k] = float(np.dot(t2_wk, np.exp(-(t2_tk - t2_lo[k]) * inv_tau)))
            c2_r[k] = float(np.dot(t2_wk, np.exp(-(t2_hi[k] - t2_tk) * inv_tau)))
            fb_lo[k] = float(np.min(fb_tk))
            fb_hi[k] = float(np.max(fb_tk))
            cb_l[k] = float(np.dot(fb_wk, np.exp(-(fb_tk - fb_lo[k]) * inv_tau)))
            cb_r[k] = float(np.dot(fb_wk, np.exp(-(fb_hi[k] - fb_tk) * inv_tau)))

        max_gap = 40.0 * tau_ou
        for k in range(m):
            if not has_tw[k]:
                continue
            seg_k = int(seg_arr[k])
            t_end_k = float(windows[k].t_end_s)
            for j in range(k + 1, m):
                if int(seg_arr[j]) != seg_k:
                    continue
                if not has_tw[j]:
                    continue
                if float(windows[j].t_start_s) - t_end_k > max_gap:
                    break
                if t2_lo[j] >= t2_hi[k]:
                    c2 = c2_r[k] * math.exp(-(t2_lo[j] - t2_hi[k]) * inv_tau) * c2_l[j]
                else:
                    t2_tk, t2_wk = t2_tw[k]
                    t2_tj, t2_wj = t2_tw[j]
                    c2 = float(
                        t2_wk @ (np.exp(-np.abs(t2_tk[:, None] - t2_tj[None, :]) * inv_tau) @ t2_wj)
                    )
                if fb_lo[j] >= fb_hi[k]:
                    cb = cb_r[k] * math.exp(-(fb_lo[j] - fb_hi[k]) * inv_tau) * cb_l[j]
                else:
                    fb_tk, fb_wk = fb_tw[k]
                    fb_tj, fb_wj = fb_tw[j]
                    cb = float(
                        fb_wk @ (np.exp(-np.abs(fb_tk[:, None] - fb_tj[None, :]) * inv_tau) @ fb_wj)
                    )
                v2 = ou2 * c2
                vb = ou2 * cb
                cov_ou_t2[k, j] = v2
                cov_ou_t2[j, k] = v2
                cov_ou_tfb[k, j] = vb
                cov_ou_tfb[j, k] = vb

    return _ExactWindowNoiseAux(
        var_contact_ind_k2=var_c_ind,
        var_contact_ou_k2=var_c_ou,
        cov_contact_ou_k2=cov_ou_t2 + cov_ou_tfb,
        var_t2_ind_k2=var_t2_ind,
        var_tfb_ind_k2=var_tfb_ind,
        var_t2_ou_k2=var_t2_ou,
        var_tfb_ou_k2=var_tfb_ou,
        cov_t2_ou_k2=cov_ou_t2,
        cov_tfb_ou_k2=cov_ou_tfb,
        var_fix_base_w2=var_fix_base,
        var_s2_base_w2=var_s2_base,
        var_qc_quad_unit_k2=var_qc_unit,
        t2_tw_list=tuple(t2_tw),
        fb_tw_list=tuple(fb_tw),
    )


def _weighted_temp_noise_components(
    times: np.ndarray,
    weights: np.ndarray,
    noise: NoiseModelConfig,
    *,
    ripple_weight: float = 1.0,
) -> tuple[float, float]:
    """Split linear temperature noise variance w^T K w into (var_ind_white_gm, var_ou_corr)."""
    if times.size == 0 or float(np.dot(weights, weights)) <= 0.0:
        return 0.0, 0.0
    var_w = (noise.white_k**2) * float(np.dot(weights, weights))
    if noise.ou_k > 0.0 and noise.ou_tau_s > 0.0:
        diff = np.abs(times[:, None] - times[None, :])
        k_ou = np.exp(-diff / noise.ou_tau_s)
        var_ou = (noise.ou_k**2) * float(weights @ (k_ou @ weights))
    else:
        var_ou = 0.0
    gm_amp = noise.gm_ripple_k * ripple_weight
    if gm_amp > 0.0 and noise.gm_ripple_hz > 0.0:
        omega = 2.0 * math.pi * noise.gm_ripple_hz
        c_proj = float(np.dot(weights, np.cos(omega * times)))
        s_proj = float(np.dot(weights, np.sin(omega * times)))
        var_gm = 0.5 * (gm_amp**2) * (c_proj * c_proj + s_proj * s_proj)
    else:
        var_gm = 0.0
    return max(var_w + var_gm, 0.0), max(var_ou, 0.0)


def _weighted_temp_noise_var(
    times: np.ndarray,
    weights: np.ndarray,
    noise: NoiseModelConfig,
    *,
    ripple_weight: float = 1.0,
) -> float:
    """Exact quadratic form w^T (K_white + K_ou + K_gm) w for any linear combination of T(t)."""
    var_ind, var_ou = _weighted_temp_noise_components(
        times, weights, noise, ripple_weight=ripple_weight
    )
    return max(var_ind + var_ou, 1e-14)


def _ols_trend_and_weights(
    times: np.ndarray,
    values: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Return (t_mid, v_mid, slope, slope_weights) via OLS over window samples."""
    t_bar = float(np.mean(times))
    dt = times - t_bar
    s_tt = float(np.dot(dt, dt))
    v_bar = float(np.mean(values))
    if s_tt <= 1e-18:
        return t_bar, v_bar, 0.0, np.zeros_like(times)
    w = dt / s_tt
    slope = float(np.dot(w, values - v_bar))
    return t_bar, v_bar, slope, w


# ---------------------------------------------------------------------------
# Causal Window Builder with common-boundary alignment & honest power ZOH
# ---------------------------------------------------------------------------


def _interp_to_boundary(
    times: list[float],
    vals: list[float],
    t_target: float,
) -> tuple[float, list[tuple[float, float]], float]:
    """Linearly interpolate a chronological channel to `t_target`.

    Returns `(value, [(t_i, weight_i), ...], desync_s)` where `desync_s == 0.0` when
    strictly bracketed by `[t_lo, t_hi]`, or `|t_target - t_nearest|` if unbracketed.
    """
    n = len(times)
    if n == 0:
        return float("nan"), [], math.inf
    # Binary search for first index with times[hi] >= t_target
    lo_b = 0
    hi_b = n
    while lo_b < hi_b:
        mid = (lo_b + hi_b) // 2
        if times[mid] < t_target:
            lo_b = mid + 1
        else:
            hi_b = mid
    if lo_b == 0:
        dt_err = abs(times[0] - t_target)
        return float(vals[0]), [(float(times[0]), 1.0)], dt_err
    if lo_b >= n:
        dt_err = abs(t_target - times[-1])
        return float(vals[-1]), [(float(times[-1]), 1.0)], dt_err
    t1 = float(times[lo_b])
    v1 = float(vals[lo_b])
    if abs(t1 - t_target) <= 1e-12:
        return v1, [(t1, 1.0)], 0.0
    t0 = float(times[lo_b - 1])
    v0 = float(vals[lo_b - 1])
    span = t1 - t0
    if span <= 1e-12:
        return 0.5 * (v0 + v1), [(t0, 0.5), (t1, 0.5)], 0.0
    alpha = (t_target - t0) / span
    val = (1.0 - alpha) * v0 + alpha * v1
    return val, [(t0, 1.0 - alpha), (t1, alpha)], 0.0


def _validate_exclude_intervals(
    exclusions: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Validate finiteness and `lo <= hi` on explicit exclusion intervals."""
    cleaned: list[tuple[float, float]] = []
    for item in exclusions:
        lo = float(item[0])
        hi = float(item[1])
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"exclude_interval_nonfinite:({lo!r},{hi!r})")
        if lo > hi:
            raise ValueError(f"exclude_interval_inverted:lo={lo}>hi={hi}")
        cleaned.append((lo, hi))
    cleaned.sort()
    return cleaned


def _interval_overlaps_exclusion(
    a: float,
    b: float,
    exclusions: Sequence[tuple[float, float]],
    tol: float = 1e-9,
) -> bool:
    """Return True if `[min(a, b), max(a, b)]` overlaps any exclusion interval.

    Uses open-boundary overlap (`ex_lo < hi - tol and ex_hi > lo + tol`) for positive-width
    exclusions (`ex_hi > ex_lo + tol`) so intervals touching only at an exact boundary agree
    with segment subtraction, and closed point membership for zero-width point exclusions.
    """
    lo = min(float(a), float(b))
    hi = max(float(a), float(b))
    for ex_lo, ex_hi in exclusions:
        if ex_hi > ex_lo + tol:
            if ex_lo < hi - tol and ex_hi > lo + tol:
                return True
        elif lo - tol <= ex_lo <= hi + tol:
            return True
    return False


@dataclass(frozen=True)
class SealedBoundaryRecord:
    """Immutable sample-time boundary record for each sealed enthalpy window."""

    window_idx: int
    t_raw_start_s: float
    t_raw_end_s: float
    t_eff_start_s: float
    t_eff_end_s: float
    n_t2: int
    k_edge: int


def _require_positive_finite(name: str, val: float) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(float(val))
        or float(val) <= 0.0
    ):
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return float(val)


def _require_non_negative_finite(name: str, val: float) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(float(val))
        or float(val) < 0.0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return float(val)


def compute_period_matched_k_edge(
    sl_t: np.ndarray,
    *,
    edge_period_s: float = 1.0,
) -> int:
    """Compute period-matched edge sample count `k_edge` (fail-closed on invalid inputs).

    Preserves exact legacy `min(3, n // 4)` at 1.0 / 1.67 / 2.0 Hz (zero regression on
    existing benchmarks), while scaling smoothly to `round(edge_period_s * f_s)` at >= 4 Hz
    (`k_edge = 4` at 4 Hz, `k_edge = 8` at 8 Hz for 1.0 s GM cycle cancellation), capped at
    `n // 4` so start and end edge blocks never overlap and preserve >= 50% interior span.
    """
    ep = _require_non_negative_finite("edge_period_s", edge_period_s)
    n = int(sl_t.size)
    if n < 10:
        return 1
    k_cap = n // 4
    k_legacy = min(3, k_cap)
    if ep == 0.0:
        return k_legacy
    dts = np.diff(sl_t)
    pos_dts = dts[np.isfinite(dts) & (dts > 1e-9)]
    if pos_dts.size == 0:
        return k_legacy
    dt_med = float(np.median(pos_dts))
    if not math.isfinite(dt_med) or dt_med <= 1e-9:
        return k_legacy
    ratio = ep / dt_med
    if not math.isfinite(ratio) or ratio >= float(k_cap):
        return k_cap
    k_period = round(ratio)
    return min(max(k_period, k_legacy), k_cap)


class _CausalWindowBuilder:
    """Partitions unique causal events into strictly non-overlapping enthalpy windows."""

    def __init__(
        self,
        config: PlantConfig,
        noise: NoiseModelConfig,
        t_grid_k: tuple[float, ...] = DEFAULT_T_GRID_K,
        *,
        declared_power_channels: Sequence[str] = (),
        exclude_intervals: Sequence[tuple[float, float]] = (),
        power_max_gap_s: float | None = None,
        power_max_gap_by_channel: Mapping[str, float] | None = None,
        reorder_hold_s: float = 0.0,
        edge_period_s: float = 1.0,
        symmetric_tf_edge: bool = True,
    ) -> None:
        self._config = config
        self._noise = noise
        self._t_grid_k = t_grid_k
        if noise.has_explicit_cu_zones:
            m_cu_n0, m_cu_top, m_cu_mid, m_cu_bot = resolve_fixture_cu_masses(
                config.assembly_prior.fixture_mass_cu_kg_mean,
                noise,
            )
            self._fixture = C1FixtureMasses.from_zone_masses(
                cu_hot_kg=m_cu_n0 + m_cu_top,
                cu_mid_kg=m_cu_mid,
                cu_tail_kg=m_cu_bot,
                ss304_kg=noise.ss304_fixture_kg,
                ss304_mid_kg=noise.ss304_fixture_body_kg,
            )
            self._m_cu_htr: float = m_cu_n0
            self._m_cu_top_node: float = m_cu_top
        else:
            self._fixture = C1FixtureMasses.scaled_to_cu_mass(
                config.assembly_prior.fixture_mass_cu_kg_mean,
                ss304_kg=noise.ss304_fixture_kg,
                ss304_mid_kg=noise.ss304_fixture_body_kg,
            )
            fix_scale = max(config.assembly_prior.fixture_mass_cu_kg_mean, 1e-6) / 0.972
            self._m_cu_htr = _HEATER_CU_KG * fix_scale
            self._m_cu_top_node = max(self._fixture.cu_hot_kg - self._m_cu_htr, 1e-6)
        self._m_ss_htr: float = self._fixture.ss304_fasteners_kg
        self._m_ss_top: float = float(noise.ss304_tf_top_kg)
        self._m_ss_mid: float = float(noise.ss304_tf_mid_kg)
        self._m_ss_bot: float = float(noise.ss304_tf_bot_kg)
        self._t2_times: list[float] = []
        self._t2_vals: list[float] = []
        self._t1_times: list[float] = []
        self._t1_vals: list[float] = []
        self._tf_series: dict[str, tuple[list[float], list[float]]] = {
            "tf_top": ([], []),
            "tf_mid": ([], []),
            "tf_bot": ([], []),
        }
        self._screen_times: list[float] = []
        self._screen_vals: list[float] = []
        # Separate independent power channels (never merge A and B!)
        self._p_tot_times: list[float] = []
        self._p_tot_vals: list[float] = []
        self._p_a_times: list[float] = []
        self._p_a_vals: list[float] = []
        self._p_b_times: list[float] = []
        self._p_b_vals: list[float] = []
        self._declared_power_channels: set[str] = {
            _normalize_channel(ch) for ch in declared_power_channels
        }
        self._exclude_intervals: list[tuple[float, float]] = _validate_exclude_intervals(
            exclude_intervals
        )
        self._power_max_gap_s: float | None = (
            None if power_max_gap_s is None else float(power_max_gap_s)
        )
        self._power_max_gap_by_channel: dict[str, float] = {
            _normalize_channel(ch): float(gap_s)
            for ch, gap_s in (power_max_gap_by_channel or {}).items()
        }
        self._reorder_hold_s: float = _require_non_negative_finite("reorder_hold_s", reorder_hold_s)
        self._edge_period_s: float = _require_non_negative_finite("edge_period_s", edge_period_s)
        self._symmetric_tf_edge: bool = bool(symmetric_tf_edge)
        self._state_power_times: list[float] = []
        self._state_power_vals: list[float] = []
        self._state_screen_last: float | None = None
        self._bad_events: list[tuple[str, float]] = []
        self._bad_seen: set[tuple[str, int]] = set()
        self._last_sealed_t_end: float | None = None
        self._sealed_raw_t_end: float | None = None
        self._segment_id: int = 0
        self._sealed_boundaries: list[SealedBoundaryRecord] = []
        self._late_after_seal_t2_count: int = 0
        self._late_after_seal_aux_count: int = 0
        self._late_after_seal_events: list[tuple[str, float, float]] = []
        self._latest_sample_time_by_channel: dict[str, float] = {}
        self._late_sample_order_count: int = 0
        self._latest_clock_s: float = -math.inf
        self._cursor: int = 0
        self._window_count: int = 0

    @property
    def all_t2_values(self) -> list[float]:
        return self._t2_vals

    @property
    def sealed_raw_t_end(self) -> float | None:
        return self._sealed_raw_t_end

    @property
    def sealed_boundaries(self) -> tuple[SealedBoundaryRecord, ...]:
        return tuple(self._sealed_boundaries)

    @property
    def late_after_seal_t2_count(self) -> int:
        return self._late_after_seal_t2_count

    @property
    def late_after_seal_aux_count(self) -> int:
        return self._late_after_seal_aux_count

    @property
    def late_after_seal_count(self) -> int:
        return self._late_after_seal_t2_count + self._late_after_seal_aux_count

    @property
    def late_after_seal_events(self) -> tuple[tuple[str, float, float], ...]:
        return tuple(self._late_after_seal_events)

    @property
    def late_sample_order_count(self) -> int:
        return self._late_sample_order_count

    def advance_clock_s(self, now_s: float) -> None:
        t = float(now_s)
        if math.isfinite(t):
            self._latest_clock_s = max(self._latest_clock_s, t)

    def max_ingested_time_s(self) -> float:
        """Return maximum finite timestamp across all ingested channel buffers & clocks."""
        tmax = -math.inf
        for seq in (
            self._t2_times,
            self._t1_times,
            self._screen_times,
            self._p_tot_times,
            self._p_a_times,
            self._p_b_times,
            self._state_power_times,
        ):
            if seq:
                v = float(seq[-1])
                if math.isfinite(v):
                    tmax = max(tmax, v)
        for tf_times, _ in self._tf_series.values():
            if tf_times:
                v = float(tf_times[-1])
                if math.isfinite(v):
                    tmax = max(tmax, v)
        for v in self._latest_sample_time_by_channel.values():
            fv = float(v)
            if math.isfinite(fv):
                tmax = max(tmax, fv)
        for opt_t in (self._latest_clock_s, self._last_sealed_t_end, self._sealed_raw_t_end):
            if opt_t is not None:
                fv = float(opt_t)
                if math.isfinite(fv):
                    tmax = max(tmax, fv)
        return tmax

    def _reorder_clock_s(self) -> float:
        t_t2 = float(self._t2_times[-1]) if self._t2_times else -math.inf
        return max(t_t2, self._latest_clock_s)

    def _reorder_hold_satisfied(self, t_target: float) -> bool:
        if self._reorder_hold_s <= 0.0:
            return True
        t_clk = self._reorder_clock_s()
        if not math.isfinite(t_clk):
            return False
        return t_clk >= float(t_target) + self._reorder_hold_s - 1e-12

    def latest_cooling_rate_k_per_s(self) -> float:
        """Estimate local cooling rate -dT2/dt [K/s] (positive during cooldown).

        Uses a causal trailing elapsed time span `>= 4.2 s` across strictly unique
        timestamps (matching the 8-sample / 4.2 s window at 0.6 s cadence bit-for-bit
        while spanning ~35 samples at 8 Hz so 1.2 Hz GM ripple does not alias into
        false warming spikes). Fails closed (`NaN`) when the latest `T2` conversion is
        stale relative to `_latest_clock_s`.
        """
        n_raw = len(self._t2_times)
        if n_raw == 0:
            return 0.0

        t_latest = float(self._t2_times[-1])
        if not math.isfinite(t_latest):
            return float("nan")

        stale_limit_s = max(6.0, 10.0 * float(self._config.ls218_poll_interval_s))
        if math.isfinite(self._latest_clock_s) and (self._latest_clock_s - t_latest) > stale_limit_s + 1e-9:
            return float("nan")
        if n_raw < 2:
            return 0.0

        min_span_s = 4.2
        rev_ts: list[float] = []
        rev_vs: list[float] = []
        last_kept_t = math.inf
        for i in range(n_raw - 1, -1, -1):
            ti = float(self._t2_times[i])
            vi = float(self._t2_vals[i])
            if not (math.isfinite(ti) and math.isfinite(vi)):
                continue
            if ti < last_kept_t - 1e-12:
                rev_ts.append(ti)
                rev_vs.append(vi)
                last_kept_t = ti
                if len(rev_ts) >= 2 and (rev_ts[0] - ti) >= min_span_s - 1e-9:
                    break

        if len(rev_ts) < 2 or (rev_ts[0] - rev_ts[-1]) < min_span_s - 1e-9:
            return 0.0

        rev_ts.reverse()
        rev_vs.reverse()
        ts = np.asarray(rev_ts, dtype=np.float64)
        vs = np.asarray(rev_vs, dtype=np.float64)
        _, _, slope, _ = _ols_trend_and_weights(ts, vs)
        return float(-slope)

    def push_state_context(self, state: PlantState) -> None:
        self.advance_clock_s(float(state.now_s))
        if math.isfinite(state.last_applied_power_w):
            if not self._state_power_times or state.now_s > self._state_power_times[-1] + 1e-12:
                self._state_power_times.append(float(state.now_s))
                self._state_power_vals.append(float(state.last_applied_power_w))
            else:
                self._state_power_vals[-1] = float(state.last_applied_power_w)
        if state.t_screen_latest_k is not None and math.isfinite(state.t_screen_latest_k):
            self._state_screen_last = float(state.t_screen_latest_k)

    def _insert_chronological(self, times: list[float], vals: list[float], t: float, v: float) -> int:
        if not times or t >= times[-1]:
            times.append(t)
            vals.append(v)
            return len(times) - 1
        # Handle rare late-arriving out-of-order causal sample cleanly
        idx = len(times)
        while idx > 0 and times[idx - 1] > t:
            idx -= 1
        times.insert(idx, t)
        vals.insert(idx, v)
        return idx

    def record_bad_events(self, bad_events: Sequence[tuple[str, float]]) -> None:
        """Record bad-quality sample timestamps (normalized channels) for strict window gating."""
        for ch_raw, t_bad in bad_events:
            if not math.isfinite(t_bad):
                continue
            ch = _normalize_channel(ch_raw)
            if ch in ("power_total", "power_a", "power_b"):
                self._declared_power_channels.add(ch)
            key = (ch, round(float(t_bad) * 1e6))
            if key not in self._bad_seen:
                self._bad_seen.add(key)
                self._bad_events.append((ch, float(t_bad)))

    def ingest_event(self, ev: InputEvent) -> None:
        ch = _normalize_channel(ev.channel)
        t = float(ev.sample_time_s)
        v = float(ev.value)
        prev_sample = self._latest_sample_time_by_channel.get(ch, -math.inf)
        if t + 1e-12 < prev_sample:
            self._late_sample_order_count += 1
        else:
            self._latest_sample_time_by_channel[ch] = t
        # Strict immutable boundary guard:
        # - T2 and Tf_* edges extend to `_sealed_raw_t_end` (t_raw_end);
        # - power_* / t1 / t_screen are integrated strictly over `[t_a_eff, t_b_eff]`,
        #   so their sealed barrier is `_last_sealed_t_end` (t_eff_end), avoiding false
        #   power gaps from staggered samples arriving in `(t_eff_end, t_raw_end]`.
        barrier = (
            self._sealed_raw_t_end
            if ch in ("t2", "tf_top", "tf_mid", "tf_bot")
            else self._last_sealed_t_end
        )
        if barrier is not None and t <= barrier + 1e-12:
            if ch == "t2":
                self._late_after_seal_t2_count += 1
            else:
                self._late_after_seal_aux_count += 1
            self._late_after_seal_events.append((ch, t, float(ev.available_time_s)))
            return
        if ch == "t2":
            idx = self._insert_chronological(self._t2_times, self._t2_vals, t, v)
            if idx < self._cursor or (
                self._last_sealed_t_end is not None and t <= self._last_sealed_t_end + 1e-12
            ):
                self._cursor = max(self._cursor + (1 if idx < self._cursor else 0), idx + 1)
        elif ch == "t1":
            self._insert_chronological(self._t1_times, self._t1_vals, t, v)
        elif ch in self._tf_series:
            ts, vs = self._tf_series[ch]
            self._insert_chronological(ts, vs, t, v)
        elif ch == "t_screen":
            self._insert_chronological(self._screen_times, self._screen_vals, t, v)
        elif ch == "power_total":
            self._declared_power_channels.add("power_total")
            self._insert_chronological(self._p_tot_times, self._p_tot_vals, t, v)
        elif ch == "power_a":
            self._declared_power_channels.add("power_a")
            self._insert_chronological(self._p_a_times, self._p_a_vals, t, v)
        elif ch == "power_b":
            self._declared_power_channels.add("power_b")
            self._insert_chronological(self._p_b_times, self._p_b_vals, t, v)

    def _channel_power_max_gap_s(self, canon_ch: str) -> float:
        key = _normalize_channel(canon_ch)
        if key in self._power_max_gap_by_channel:
            return float(self._power_max_gap_by_channel[key])
        if self._power_max_gap_s is not None:
            return float(self._power_max_gap_s)
        return max(5.0 * self._config.keithley_poll_interval_s, 3.0)

    def _exclusion_cutoff_before(self, t_start: float) -> tuple[float, bool] | None:
        if not self._exclude_intervals:
            return None
        cut_hi: float | None = None
        cut_is_point = False
        for lo, hi in self._exclude_intervals:
            is_point = hi <= lo + 1e-9
            if hi < t_start + 1e-9 and (
                cut_hi is None or hi > cut_hi + 1e-12 or (abs(hi - cut_hi) <= 1e-12 and is_point)
            ):
                cut_hi = hi
                cut_is_point = is_point
        if cut_hi is None:
            return None
        return cut_hi, cut_is_point

    def _slice_after_exclusion(
        self, times: list[float], vals: list[float], t_start: float
    ) -> tuple[list[float], list[float]]:
        cut_info = self._exclusion_cutoff_before(t_start)
        if cut_info is None or not times:
            return times, vals
        cut_hi, cut_is_point = cut_info
        i0 = (
            bisect_right(times, cut_hi + 1e-9)
            if cut_is_point
            else bisect_left(times, cut_hi - 1e-9)
        )
        if i0 <= 0:
            return times, vals
        return times[i0:], vals[i0:]

    def _exclusion_cutoff_after(self, t_end: float) -> tuple[float, bool] | None:
        if not self._exclude_intervals:
            return None
        cut_lo: float | None = None
        cut_is_point = False
        for lo, hi in self._exclude_intervals:
            is_point = hi <= lo + 1e-9
            if lo > t_end - 1e-9 and (
                cut_lo is None or lo < cut_lo - 1e-12 or (abs(lo - cut_lo) <= 1e-12 and is_point)
            ):
                cut_lo = lo
                cut_is_point = is_point
        if cut_lo is None:
            return None
        return cut_lo, cut_is_point

    def _slice_admissible_segment(
        self,
        times: list[float],
        vals: list[float],
        t_raw_start: float,
        t_raw_end: float,
    ) -> tuple[list[float], list[float]]:
        if not self._exclude_intervals or not times:
            return times, vals
        ts_s, vs_s = self._slice_after_exclusion(times, vals, t_raw_start)
        if not ts_s:
            return ts_s, vs_s
        cut_after = self._exclusion_cutoff_after(t_raw_end)
        if cut_after is not None:
            cut_lo, cut_is_point = cut_after
            i1 = (
                bisect_left(ts_s, cut_lo - 1e-9)
                if cut_is_point
                else bisect_right(ts_s, cut_lo + 1e-9)
            )
            if i1 < len(ts_s):
                ts_s, vs_s = ts_s[:i1], vs_s[:i1]
        return ts_s, vs_s

    def _window_power(self, t_start: float, t_end: float) -> PowerIntegralResult:
        span = max(float(t_end) - float(t_start), 0.0)
        mode = self._noise.power_reconstruction
        if mode == "trapezoidal":
            integrator = integrate_power_trapezoidal
        elif mode == "zoh":
            integrator = integrate_power_zoh
        else:
            raise ValueError(
                f"Unsupported power_reconstruction={mode!r}; expected 'trapezoidal' or 'zoh'"
            )
        has_tot = bool(self._p_tot_times) or ("power_total" in self._declared_power_channels)
        has_a = bool(self._p_a_times) or ("power_a" in self._declared_power_channels)
        has_b = bool(self._p_b_times) or ("power_b" in self._declared_power_channels)
        if has_tot:
            p_tot_t, p_tot_v = self._slice_admissible_segment(
                self._p_tot_times, self._p_tot_vals, float(t_start), float(t_end)
            )
            if p_tot_t:
                return integrator(
                    p_tot_t,
                    p_tot_v,
                    t_start,
                    t_end,
                    power_noise_w=self._noise.power_noise_w,
                    power_rel_noise=self._noise.power_rel_noise,
                    max_hold_gap_s=self._channel_power_max_gap_s("power_total"),
                )
            return PowerIntegralResult(0.0, self._noise.power_noise_w**2, 0.0, span, 0)
        if has_a or has_b:
            p_a_t, p_a_v = self._slice_admissible_segment(
                self._p_a_times, self._p_a_vals, float(t_start), float(t_end)
            )
            if p_a_t:
                res_a = integrator(
                    p_a_t,
                    p_a_v,
                    t_start,
                    t_end,
                    power_noise_w=self._noise.power_noise_w * 0.7071,
                    power_rel_noise=self._noise.power_rel_noise,
                    max_hold_gap_s=self._channel_power_max_gap_s("power_a"),
                )
            elif has_a:
                res_a = PowerIntegralResult(0.0, self._noise.power_noise_w**2, 0.0, span, 0)
            else:
                res_a = PowerIntegralResult(0.0, 0.0, 1.0, 0.0, 0)

            p_b_t, p_b_v = self._slice_admissible_segment(
                self._p_b_times, self._p_b_vals, float(t_start), float(t_end)
            )
            if p_b_t:
                res_b = integrator(
                    p_b_t,
                    p_b_v,
                    t_start,
                    t_end,
                    power_noise_w=self._noise.power_noise_w * 0.7071,
                    power_rel_noise=self._noise.power_rel_noise,
                    max_hold_gap_s=self._channel_power_max_gap_s("power_b"),
                )
            elif has_b:
                res_b = PowerIntegralResult(0.0, self._noise.power_noise_w**2, 0.0, span, 0)
            else:
                res_b = PowerIntegralResult(0.0, 0.0, 1.0, 0.0, 0)

            return PowerIntegralResult(
                power_avg_w=res_a.power_avg_w + res_b.power_avg_w,
                var_w2=res_a.var_w2 + res_b.var_w2,
                covered_frac=min(res_a.covered_frac, res_b.covered_frac),
                unknown_duration_s=max(res_a.unknown_duration_s, res_b.unknown_duration_s),
                n_segments=res_a.n_segments + res_b.n_segments,
            )
        if self._state_power_times:
            st_t, st_v = self._slice_admissible_segment(
                self._state_power_times, self._state_power_vals, float(t_start), float(t_end)
            )
            if st_t:
                return integrator(
                    st_t,
                    st_v,
                    t_start,
                    t_end,
                    power_noise_w=self._noise.power_noise_w,
                    power_rel_noise=self._noise.power_rel_noise,
                    max_hold_gap_s=self._channel_power_max_gap_s("power_total"),
                )
        return PowerIntegralResult(0.0, self._noise.power_noise_w**2, 1.0, 0.0, 1)

    @staticmethod
    def _integrate_power_channel_zoh_affine(
        times: list[float],
        vals: list[float],
        knots: np.ndarray,
        max_hold_gap_s: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact right-held ZOH bin averages (matching `integrate_power_zoh`) + endpoint diffs."""
        _ = max_hold_gap_s
        n_bins = knots.size - 1
        if not times:
            z = np.zeros(n_bins, dtype=np.float64)
            return z, z, np.zeros(knots.size, dtype=np.float64)
        t_first = float(times[0])
        i0 = max(0, bisect_left(times, float(knots[0]) - 1e-9) - 1)
        i1 = min(len(times), bisect_right(times, float(knots[-1]) + 1e-9) + 1)
        t_loc = np.asarray(times[i0:i1], dtype=np.float64)
        v_loc = np.asarray(vals[i0:i1], dtype=np.float64)
        if t_loc.size == 0:
            z = np.zeros(n_bins, dtype=np.float64)
            return z, z, np.zeros(knots.size, dtype=np.float64)
        if t_loc.size == 1:
            c0 = float(v_loc[0])
            f_vals = np.where(
                knots <= t_first,
                0.0,
                c0 * np.maximum(knots - t_first, 0.0),
            )
            dt = np.diff(knots)
            y = np.where(knots < t_first, 0.0, c0)
            return np.diff(f_vals) / dt, np.diff(y), y

        cum = np.empty(t_loc.size, dtype=np.float64)
        cum[0] = 0.0
        cum[1:] = np.cumsum(v_loc[:-1] * np.diff(t_loc))
        idx = np.searchsorted(t_loc, knots, side="right") - 1
        idx_safe = np.clip(idx, 0, t_loc.size - 1)
        f_vals = np.where(
            idx < 0,
            0.0,
            cum[idx_safe] + v_loc[idx_safe] * np.maximum(knots - t_loc[idx_safe], 0.0),
        )
        dt = np.diff(knots)
        y = np.interp(knots, t_loc, v_loc)
        if i0 == 0:
            y = np.where(knots < t_first, 0.0, y)
        return np.diff(f_vals) / dt, np.diff(y), y

    @staticmethod
    def _integrate_power_channel_trap_affine(
        times: list[float],
        vals: list[float],
        knots: np.ndarray,
        max_hold_gap_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact causal piecewise-linear trapezoidal bin averages (matching `integrate_power_trapezoidal`)."""
        n_bins = knots.size - 1
        if not times:
            z = np.zeros(n_bins, dtype=np.float64)
            return z, z, np.zeros(knots.size, dtype=np.float64)
        t_first = float(times[0])
        i0 = max(0, bisect_left(times, float(knots[0]) - 1e-9) - 1)
        i1 = min(len(times), bisect_right(times, float(knots[-1]) + 1e-9) + 1)
        t_loc = np.asarray(times[i0:i1], dtype=np.float64)
        v_loc = np.asarray(vals[i0:i1], dtype=np.float64)
        if t_loc.size == 0:
            z = np.zeros(n_bins, dtype=np.float64)
            return z, z, np.zeros(knots.size, dtype=np.float64)
        if t_loc.size == 1:
            c0 = float(v_loc[0])
            f_vals = np.where(
                knots <= t_first + 1e-9,
                0.0,
                c0 * np.maximum(knots - t_first, 0.0),
            )
            dt = np.diff(knots)
            y = np.where(knots < t_first - 1e-9, 0.0, c0)
            return np.diff(f_vals) / dt, np.diff(y), y

        dt_loc = np.diff(t_loc)
        is_gap = (
            dt_loc > max_hold_gap_s + 1e-9
            if max_hold_gap_s > 0.0
            else np.zeros(dt_loc.size, dtype=bool)
        )
        seg_e = np.where(
            is_gap,
            v_loc[:-1] * dt_loc,
            0.5 * (v_loc[:-1] + v_loc[1:]) * dt_loc,
        )
        cum = np.empty(t_loc.size, dtype=np.float64)
        cum[0] = 0.0
        cum[1:] = np.cumsum(seg_e)

        idx = np.searchsorted(t_loc, knots, side="right") - 1
        n_loc = t_loc.size
        f_vals = np.empty(knots.size, dtype=np.float64)
        y = np.empty(knots.size, dtype=np.float64)
        for k in range(knots.size):
            ik = int(idx[k])
            uk = float(knots[k])
            if ik < 0:
                f_vals[k] = 0.0
                y[k] = 0.0
            elif ik >= n_loc - 1:
                du = max(uk - float(t_loc[-1]), 0.0)
                v_end = float(v_loc[-1])
                f_vals[k] = float(cum[-1]) + v_end * du
                y[k] = v_end
            else:
                du = max(uk - float(t_loc[ik]), 0.0)
                v0 = float(v_loc[ik])
                if bool(is_gap[ik]):
                    f_vals[k] = float(cum[ik]) + v0 * du
                    y[k] = v0
                else:
                    v1 = float(v_loc[ik + 1])
                    frac = du / max(float(dt_loc[ik]), 1e-15)
                    yk = v0 + (v1 - v0) * frac
                    f_vals[k] = float(cum[ik]) + 0.5 * (v0 + yk) * du
                    y[k] = yk

        dt = np.diff(knots)
        return np.diff(f_vals) / dt, np.diff(y), y

    def _build_cartridge_profile(
        self,
        t_start: float,
        t_end: float,
        max_step_s: float,
        tf_start_fallback: float,
        tf_end_fallback: float,
    ) -> tuple[tuple[CartridgeSubstep, ...], float, float]:
        """Build causal energy-preserving limited affine SDIRK2 profile on `[t_start, t_end]`.

        Each substep bin preserves the EXACT causal piecewise-linear trapezoidal electrical
        integral matching `_window_power` (`sum(dt_k * ((1-gamma)*p1_k + gamma*p2_k)) / span
        == power_avg_w` to machine precision, zero ZOH phase lag).
        Returns `(profile, p_excursion_w, max_slew_w_per_s)`.
        """
        span = float(t_end) - float(t_start)
        if span <= 1e-12:
            return (), 0.0, 0.0
        n_steps = max(1, math.ceil(span / max(float(max_step_s), 1e-3) - 1e-7))
        knots = np.linspace(float(t_start), float(t_end), n_steps + 1, dtype=np.float64)
        dt = np.diff(knots)
        mode = self._noise.power_reconstruction
        if mode == "trapezoidal":
            chan_fn = self._integrate_power_channel_trap_affine
        elif mode == "zoh":
            chan_fn = self._integrate_power_channel_zoh_affine
        else:
            raise ValueError(
                f"Unsupported power_reconstruction={mode!r}; expected 'trapezoidal' or 'zoh'"
            )

        if self._p_tot_times:
            p_tot_t, p_tot_v = self._slice_admissible_segment(
                self._p_tot_times, self._p_tot_vals, float(t_start), float(t_end)
            )
            p_avg, dp, y_sum = chan_fn(
                p_tot_t, p_tot_v, knots, self._channel_power_max_gap_s("power_total")
            )
        elif self._p_a_times or self._p_b_times:
            p_a_t, p_a_v = self._slice_admissible_segment(
                self._p_a_times, self._p_a_vals, float(t_start), float(t_end)
            )
            p_b_t, p_b_v = self._slice_admissible_segment(
                self._p_b_times, self._p_b_vals, float(t_start), float(t_end)
            )
            pa, da, ya = chan_fn(p_a_t, p_a_v, knots, self._channel_power_max_gap_s("power_a"))
            pb, db, yb = chan_fn(p_b_t, p_b_v, knots, self._channel_power_max_gap_s("power_b"))
            p_avg = pa + pb
            dp = da + db
            y_sum = ya + yb
        elif self._state_power_times:
            st_t, st_v = self._slice_admissible_segment(
                self._state_power_times, self._state_power_vals, float(t_start), float(t_end)
            )
            p_avg, dp, y_sum = chan_fn(
                st_t, st_v, knots, self._channel_power_max_gap_s("power_total")
            )
        else:
            p_avg = np.zeros(n_steps, dtype=np.float64)
            dp = np.zeros(n_steps, dtype=np.float64)
            y_sum = np.zeros(n_steps + 1, dtype=np.float64)

        p_pos = np.maximum(p_avg, 0.0)
        dp = np.clip(dp, -2.0 * p_pos, 2.0 * p_pos)
        p1 = p_avg + (_SDIRK2_GAMMA - 0.5) * dp
        p2 = p_avg + 0.5 * dp

        # Causally bracketed Tf_top interpolation at SDIRK2 stage times (c1 = gamma, c2 = 1),
        # strictly sliced to the current admissible segment so excluded intervals cannot leak.
        t_s1 = knots[:-1] + _SDIRK2_GAMMA * dt
        t_s2 = knots[1:]
        raw_top_t, raw_top_v = self._tf_series["tf_top"]
        tf_ts, tf_vs = self._slice_admissible_segment(
            raw_top_t, raw_top_v, float(t_start), float(t_end)
        )
        if not self._zone_covers_window(tf_ts, float(t_start), float(t_end)):
            raw_mid_t, raw_mid_v = self._tf_series["tf_mid"]
            ref_ts, ref_vs = self._slice_admissible_segment(
                raw_mid_t, raw_mid_v, float(t_start), float(t_end)
            )
            if self._zone_covers_window(ref_ts, float(t_start), float(t_end)):
                tf_ts, tf_vs = ref_ts, ref_vs
            else:
                tf_ts, tf_vs = self._slice_admissible_segment(
                    self._t2_times, self._t2_vals, float(t_start), float(t_end)
                )
        if len(tf_ts) >= 2:
            i0 = max(0, bisect_left(tf_ts, float(t_start)) - 1)
            i1 = min(len(tf_ts), bisect_right(tf_ts, float(t_end)) + 1)
            t_tf = np.asarray(tf_ts[i0:i1], dtype=np.float64)
            v_tf = np.asarray(tf_vs[i0:i1], dtype=np.float64)
            if t_tf.size >= 2:
                tf1 = np.interp(t_s1, t_tf, v_tf)
                tf2 = np.interp(t_s2, t_tf, v_tf)
            else:
                frac1 = (t_s1 - float(t_start)) / span
                frac2 = (t_s2 - float(t_start)) / span
                tf1 = tf_start_fallback + frac1 * (tf_end_fallback - tf_start_fallback)
                tf2 = tf_start_fallback + frac2 * (tf_end_fallback - tf_start_fallback)
        else:
            frac1 = (t_s1 - float(t_start)) / span
            frac2 = (t_s2 - float(t_start)) / span
            tf1 = tf_start_fallback + frac1 * (tf_end_fallback - tf_start_fallback)
            tf2 = tf_start_fallback + frac2 * (tf_end_fallback - tf_start_fallback)

        p_exc = max(
            float(np.max(p_avg) - np.min(p_avg)),
            float(np.max(y_sum) - np.min(y_sum)),
        )
        max_slew = float(np.max(np.abs(dp) / np.maximum(dt, 1e-6)))
        profile = tuple(
            zip(
                dt.tolist(),
                p1.tolist(),
                p2.tolist(),
                tf1.tolist(),
                tf2.tolist(),
            )
        )
        return profile, p_exc, max_slew

    def _window_mean_in_interval(
        self,
        times: list[float],
        vals: list[float],
        t_start: float,
        t_end: float,
        fallback: float,
    ) -> float:
        """Exact trapezoidal time-average on `[t_start, t_end]` with interpolated boundaries.

        Guarantees exact time-centroid `0.5 * (t_start + t_end)` across staggered channels
        (`T2`, `Tf_top`, `Tf_mid`, `Tf_bot`, `T_screen`, `T1`), eliminating timestamp-stagger bias.
        """
        if not times:
            return fallback
        va, _, _ = _interp_to_boundary(times, vals, t_start)
        if not math.isfinite(va):
            return fallback
        span = t_end - t_start
        if span <= 1e-12:
            return va
        vb, _, _ = _interp_to_boundary(times, vals, t_end)
        if not math.isfinite(vb):
            return va

        i_lo = bisect_right(times, t_start + 1e-12)
        i_hi = bisect_left(times, t_end - 1e-12)
        area = 0.0
        prev_t = t_start
        prev_v = va
        for idx in range(i_lo, i_hi):
            ti = float(times[idx])
            vi = float(vals[idx])
            area += 0.5 * (prev_v + vi) * (ti - prev_t)
            prev_t = ti
            prev_v = vi
        area += 0.5 * (prev_v + vb) * (t_end - prev_t)
        return float(area / span)

    def _required_channels(self) -> set[str]:
        req = {"t2"}
        for zname, (ts, _) in self._tf_series.items():
            if len(ts) >= 2:
                req.add(zname)
        if self._p_tot_times or "power_total" in self._declared_power_channels:
            req.add("power_total")
        if self._p_a_times or "power_a" in self._declared_power_channels:
            req.add("power_a")
        if self._p_b_times or "power_b" in self._declared_power_channels:
            req.add("power_b")
        return req

    def _earliest_bad_or_gap(
        self, start_idx: int, end_idx: int
    ) -> tuple[float | None, int | None, float | None]:
        """Return `(t_break_start, next_valid_cursor, t_break_hold_edge)` if [start_idx..end_idx] spans a bad/gap."""
        max_gap = float(self._noise.max_gap_s)
        t_a = self._t2_times[start_idx]
        t_b = self._t2_times[end_idx]
        earliest_t: float | None = None
        next_cursor: int | None = None
        break_hold_t: float | None = None

        def _consider(t_cut: float, nxt: int, t_hold: float) -> None:
            nonlocal earliest_t, next_cursor, break_hold_t
            if earliest_t is None or t_cut < earliest_t - 1e-12:
                earliest_t = t_cut
                next_cursor = nxt
                break_hold_t = t_hold
            elif abs(t_cut - earliest_t) <= 1e-12 and (
                break_hold_t is None or t_hold > break_hold_t
            ):
                break_hold_t = t_hold

        # 1. Inter-sample T2 gaps > max_gap_s
        if max_gap > 0.0:
            for k in range(start_idx, end_idx):
                if self._t2_times[k + 1] - self._t2_times[k] > max_gap + 1e-9:
                    _consider(self._t2_times[k], k + 1, float(self._t2_times[k + 1]))
                    break

        # 2. Bad records on required channels inside [t_a, t_b]
        if self._bad_events:
            req = self._required_channels()
            for ch, t_bad in self._bad_events:
                if ch in req and (t_a - 1e-9) <= t_bad <= (t_b + 1e-9):
                    _consider(t_bad, bisect_right(self._t2_times, t_bad + 1e-9), float(t_bad))

        # 3. Active fixture channel gaps > max_gap_s overlapping [t_a, t_b]
        if max_gap > 0.0:
            for ts, _ in self._tf_series.values():
                if len(ts) < 2:
                    continue
                i0 = max(0, bisect_left(ts, t_a - 1e-9) - 1)
                i1 = min(len(ts) - 1, bisect_right(ts, t_b + 1e-9))
                for k in range(i0, i1):
                    if ts[k + 1] - ts[k] > max_gap + 1e-9 and ts[k + 1] >= t_a - 1e-9 and ts[k] <= t_b + 1e-9:
                        t_cut = max(t_a, ts[k])
                        _consider(t_cut, bisect_left(self._t2_times, ts[k + 1] - 1e-9), float(ts[k + 1]))
                        break

        # 4. Explicit excluded intervals MUST break sealing even when narrower than max_gap_s
        for ex_lo, ex_hi in self._exclude_intervals:
            if _interval_overlaps_exclusion(t_a, t_b, ((ex_lo, ex_hi),)):
                t_cut = max(t_a, ex_lo)
                nxt = (
                    bisect_left(self._t2_times, ex_hi - 1e-9)
                    if ex_hi > ex_lo + 1e-9
                    else bisect_right(self._t2_times, ex_hi + 1e-9)
                )
                if nxt <= start_idx:
                    nxt = start_idx + 1
                # Exclusions are immutable (delayed packets cannot heal them), so hold only to t_cut.
                _consider(t_cut, nxt, float(t_cut))

        # 5. Missing/late leading coverage or power gaps on declared electrical branches
        if self._declared_power_channels:
            p_res = self._window_power(t_a, t_b)
            if p_res.covered_frac < 1.0 - 1e-9 or p_res.unknown_duration_s > 1e-9:
                req_series: list[tuple[str, list[float]]] = []
                if "power_total" in self._declared_power_channels:
                    ts_tot, _ = self._slice_admissible_segment(
                        self._p_tot_times, self._p_tot_vals, float(t_a), float(t_b)
                    )
                    req_series.append(("power_total", ts_tot))
                else:
                    if "power_a" in self._declared_power_channels:
                        ts_a, _ = self._slice_admissible_segment(
                            self._p_a_times, self._p_a_vals, float(t_a), float(t_b)
                        )
                        req_series.append(("power_a", ts_a))
                    if "power_b" in self._declared_power_channels:
                        ts_b, _ = self._slice_admissible_segment(
                            self._p_b_times, self._p_b_vals, float(t_a), float(t_b)
                        )
                        req_series.append(("power_b", ts_b))
                if any(not ts for _p_ch, ts in req_series):
                    _consider(t_a, end_idx + 1, float(t_b))
                else:
                    latest_first = max(float(ts[0]) for _p_ch, ts in req_series)
                    if latest_first > t_a + 1e-9:
                        nxt = max(bisect_left(self._t2_times, latest_first - 1e-9), start_idx + 1)
                        _consider(t_a, nxt, float(latest_first))
                    else:
                        found_break = False
                        for p_ch, ts in req_series:
                            gap_p = self._channel_power_max_gap_s(p_ch)
                            i0 = max(0, bisect_left(ts, t_a - 1e-9) - 1)
                            i1 = min(len(ts) - 1, bisect_right(ts, t_b + 1e-9))
                            for k in range(i0, i1):
                                if (
                                    ts[k + 1] - ts[k] > gap_p + 1e-9
                                    and ts[k + 1] >= t_a - 1e-9
                                    and ts[k] <= t_b + 1e-9
                                ):
                                    t_cut = max(t_a, ts[k])
                                    nxt = bisect_left(self._t2_times, ts[k + 1] - 1e-9)
                                    _consider(t_cut, nxt, float(ts[k + 1]))
                                    found_break = True
                                    break
                            if not found_break and ts[-1] + gap_p < t_b - 1e-9:
                                t_cut = max(t_a, ts[-1] + gap_p)
                                _consider(t_cut, end_idx + 1, float(t_b))
                                found_break = True
                        if not found_break:
                            _consider(t_a, end_idx + 1, float(t_b))

        return earliest_t, next_cursor, break_hold_t

    def _zone_covers_window(self, ts: list[float], t_a: float, t_b: float) -> bool:
        """Verify that a temperature zone series actually covers BOTH edges of `[t_a, t_b]`
        and has no internal gap exceeding `max_gap_s` (rejecting stale/dropped sensors).
        """
        if len(ts) < 2:
            return False
        max_gap = float(self._noise.max_gap_s)
        max_gap_eff = max_gap if max_gap > 0.0 else math.inf
        # Estimate zone's native cadence from interior positive steps so healthy 2 s channels pass
        # while stale/dropped sensors (e.g. stopped 7.8 s earlier) fail closed.
        dts = [ts[k + 1] - ts[k] for k in range(len(ts) - 1) if ts[k + 1] - ts[k] > 1e-9]
        dt_zone = float(np.median(dts)) if dts else float(self._config.ls218_poll_interval_s)
        edge_tol = max(2.5 * float(self._config.ls218_poll_interval_s), 1.5 * dt_zone, 1.5)
        if math.isfinite(max_gap_eff):
            edge_tol = min(edge_tol, max_gap_eff)

        if ts[0] > t_a + edge_tol + 1e-9 or ts[-1] < t_b - edge_tol - 1e-9:
            return False
        if ts[-1] < t_a - 1e-9 or ts[0] > t_b + 1e-9:
            return False

        def _nearest_dist(tq: float) -> float:
            pos = bisect_left(ts, tq)
            best = math.inf
            if pos < len(ts):
                best = min(best, abs(ts[pos] - tq))
            if pos > 0:
                best = min(best, abs(tq - ts[pos - 1]))
            return best

        if _nearest_dist(t_a) > edge_tol + 1e-9 or _nearest_dist(t_b) > edge_tol + 1e-9:
            return False

        if math.isfinite(max_gap_eff):
            i0 = max(0, bisect_left(ts, t_a - 1e-9) - 1)
            i1 = min(len(ts) - 1, bisect_right(ts, t_b + 1e-9))
            for k in range(i0, i1):
                if (
                    ts[k + 1] - ts[k] > max_gap_eff + 1e-9
                    and ts[k + 1] >= t_a - 1e-9
                    and ts[k] <= t_b + 1e-9
                ):
                    return False
        return True

    def _gap_breaks_continuity(self, t_prev_end: float, t_next_start: float) -> bool:
        """Return True if `[t_prev_end, t_next_start]` crosses an exclusion, bad event, or unknown power."""
        if t_next_start <= t_prev_end + 1e-9:
            return False
        if self._exclude_intervals and _interval_overlaps_exclusion(
            t_prev_end, t_next_start, self._exclude_intervals
        ):
            return True
        if self._bad_events:
            req = self._required_channels()
            for ch, t_bad in self._bad_events:
                if ch in req and (t_prev_end - 1e-9) <= t_bad <= (t_next_start + 1e-9):
                    return True
        if self._declared_power_channels:
            gap_p = self._window_power(t_prev_end, t_next_start)
            if gap_p.covered_frac < 1.0 - 1e-9 or gap_p.unknown_duration_s > 1e-9:
                return True
        return False

    def _fixture_aligned_enthalpy(
        self,
        t_a: float,
        t_b: float,
        duration: float,
        sl_t: np.ndarray,
        sl_t2: np.ndarray,
        k_edge: int,
    ) -> tuple[float, float, float, float, float, float, float, float, float, bool, bool, float | None, float | None, float, float]:
        """Compute common-boundary `[t_a, t_b]` aligned measured 3-zone copper body enthalpy rate.

        Strictly excludes unmeasured Node 0 (heater cartridge) when 3-zone fixture sensors are
        present so Channel 1 `y_fix = -dH_123 / L` has ZERO prior-T_h contamination.

        Returns:
            (dh_fix_rate, var_fix_dh, tf_top_start, tf_top_end, tf_top_mid, tf_mid_mid,
             tf_bot_mid, dt_contact_k, dt_internal_k, has_fix, has_grad,
             dh_top_rate, dh_bot_rate, var_dh_top, var_dh_bot)
        """
        t_raw_start = float(sl_t[0])
        t_raw_end = float(sl_t[-1])
        seg_tf: dict[str, tuple[list[float], list[float]]] = {}
        zone_covered: dict[str, bool] = {}
        for zname in ("tf_top", "tf_mid", "tf_bot"):
            raw_ts, raw_vs = self._tf_series[zname]
            ts_seg, vs_seg = self._slice_admissible_segment(raw_ts, raw_vs, t_raw_start, t_raw_end)
            seg_tf[zname] = (ts_seg, vs_seg)
            zone_covered[zname] = self._zone_covers_window(ts_seg, t_a, t_b)

        # Require actual fixture coverage without substituting T2 to claim `has_fixture_sensor=True`:
        # either all 3 zones are covered, or `tf_mid` itself covers the window (single-Tf passport).
        has_any_fix = any(zone_covered.values()) and (
            zone_covered["tf_mid"] or all(zone_covered.values())
        )
        if not has_any_fix:
            # Single-node fallback: fixture shares T2 temperature using identical k_edge endpoints!
            h_a = float(
                np.mean(
                    [self._fixture.enthalpy_j(float(v), float(v), float(v)) for v in sl_t2[:k_edge]]
                )
            )
            h_b = float(
                np.mean(
                    [self._fixture.enthalpy_j(float(v), float(v), float(v)) for v in sl_t2[-k_edge:]]
                )
            )
            dh_fix_rate = (h_b - h_a) / duration
            t2_a = float(np.mean(sl_t2[:k_edge]))
            t2_b = float(np.mean(sl_t2[-k_edge:]))
            t2_mid = float(np.mean(sl_t2))
            w_h = np.zeros(sl_t.size, dtype=np.float64)
            for i in range(k_edge):
                w_h[i] = -self._fixture.heat_capacity_j_per_k(float(sl_t2[i])) / (k_edge * duration)
            for i in range(sl_t.size - k_edge, sl_t.size):
                w_h[i] = self._fixture.heat_capacity_j_per_k(float(sl_t2[i])) / (k_edge * duration)
            var_dh = _weighted_temp_noise_var(sl_t, w_h, self._noise, ripple_weight=1.0)
            return dh_fix_rate, var_dh, t2_a, t2_b, t2_mid, t2_mid, t2_mid, 0.0, 0.0, False, False, None, None, 0.0, 0.0

        # Symmetric period-matched 3-zone Tf edge averaging at >= 4 Hz (k_edge > 3);
        # preserves legacy single-boundary interpolation bit-for-bit when k_edge <= 3.
        if self._symmetric_tf_edge and k_edge > 3:
            zone_specs = (
                ("tf_top", self._m_cu_top_node, self._m_ss_top, 0.20),
                ("tf_mid", self._fixture.cu_mid_kg, self._m_ss_mid, 0.35),
                ("tf_bot", self._fixture.cu_tail_kg, self._m_ss_bot, 0.60),
            )
            zone_mids = {}
            zone_bounds = {}
            zone_dh_rates = {}
            zone_dh_vars = {}
            dh_fix_total = 0.0
            var_fix_total = 0.0
            fallback_mid = float(np.mean(sl_t2))
            edge_a_times = sl_t[:k_edge]
            edge_b_times = sl_t[-k_edge:]
            inv_k = 1.0 / float(k_edge)

            t2_seg_t, t2_seg_v = self._slice_admissible_segment(
                self._t2_times, self._t2_vals, t_raw_start, t_raw_end
            )
            if len(t2_seg_t) < 2:
                t2_seg_t, t2_seg_v = self._t2_times, self._t2_vals
            mid_seg_t, mid_seg_v = seg_tf["tf_mid"]

            for zname, m_cu, m_ss, rip_w in zone_specs:
                if zone_covered[zname]:
                    ts, vs = seg_tf[zname]
                else:
                    ts, vs = mid_seg_t, mid_seg_v

                va_vals: list[float] = []
                ha_vals: list[float] = []
                desync_a = 0.0
                weight_by_t: dict[float, float] = {}

                for tj in edge_a_times:
                    vj, w_pts, dj = _interp_to_boundary(ts, vs, float(tj))
                    va_vals.append(vj)
                    desync_a = max(desync_a, dj)
                    hj = m_cu * copper_enthalpy_j_per_kg(vj) + (
                        m_ss * ss304_enthalpy_j_per_kg(vj) if m_ss > 0.0 else 0.0
                    )
                    ha_vals.append(hj)
                    cj = m_cu * copper_cp_j_per_kg_k(vj) + (
                        m_ss * ss304_cp_j_per_kg_k(vj) if m_ss > 0.0 else 0.0
                    )
                    scale = -(cj * inv_k) / duration
                    for ti, wi in w_pts:
                        weight_by_t[ti] = weight_by_t.get(ti, 0.0) + scale * wi

                vb_vals: list[float] = []
                hb_vals: list[float] = []
                desync_b = 0.0
                for tj in edge_b_times:
                    vj, w_pts, dj = _interp_to_boundary(ts, vs, float(tj))
                    vb_vals.append(vj)
                    desync_b = max(desync_b, dj)
                    hj = m_cu * copper_enthalpy_j_per_kg(vj) + (
                        m_ss * ss304_enthalpy_j_per_kg(vj) if m_ss > 0.0 else 0.0
                    )
                    hb_vals.append(hj)
                    cj = m_cu * copper_cp_j_per_kg_k(vj) + (
                        m_ss * ss304_cp_j_per_kg_k(vj) if m_ss > 0.0 else 0.0
                    )
                    scale = (cj * inv_k) / duration
                    for ti, wi in w_pts:
                        weight_by_t[ti] = weight_by_t.get(ti, 0.0) + scale * wi

                va = float(np.mean(va_vals))
                vb = float(np.mean(vb_vals))
                ha = float(np.mean(ha_vals))
                hb = float(np.mean(hb_vals))
                zone_bounds[zname] = (va, vb)
                dh_zone = (hb - ha) / duration
                zone_dh_rates[zname] = dh_zone
                dh_fix_total += dh_zone

                sorted_items = sorted(weight_by_t.items())
                pts_t_arr = np.asarray([t_k for t_k, _ in sorted_items], dtype=np.float64)
                pts_w_arr = np.asarray([w_k for _, w_k in sorted_items], dtype=np.float64)
                var_z = _weighted_temp_noise_var(pts_t_arr, pts_w_arr, self._noise, ripple_weight=rip_w)
                if desync_a > 1e-6 or desync_b > 1e-6:
                    ca = m_cu * copper_cp_j_per_kg_k(va) + (
                        m_ss * ss304_cp_j_per_kg_k(va) if m_ss > 0.0 else 0.0
                    )
                    cb = m_cu * copper_cp_j_per_kg_k(vb) + (
                        m_ss * ss304_cp_j_per_kg_k(vb) if m_ss > 0.0 else 0.0
                    )
                    rate_est = abs(vb - va) / max(duration, 1e-3)
                    c_mid = 0.5 * (ca + cb)
                    dt_des = math.hypot(desync_a, desync_b)
                    var_z += (c_mid * rate_est * dt_des / duration) ** 2
                zone_dh_vars[zname] = var_z
                var_fix_total += var_z
                zone_mids[zname] = self._window_mean_in_interval(ts, vs, t_a, t_b, 0.5 * (va + vb))

            # Weighing uncertainty on passport fixture copper mass (separate from cp_scale!)
            m_fix_nom = max(
                float(self._noise.cu_fixture_total_kg)
                if self._noise.cu_fixture_total_kg is not None
                else float(self._config.assembly_prior.fixture_mass_cu_kg_mean),
                1e-3,
            )
            weigh_rel = max(self._config.assembly_prior.fixture_weighing_sd_kg, 0.0) / m_fix_nom
            var_fix_total += (weigh_rel * dh_fix_total) ** 2

            t2_mid_val = self._window_mean_in_interval(
                t2_seg_t, t2_seg_v, t_a, t_b, fallback_mid
            )
            tf_top_m = zone_mids["tf_top"]
            tf_mid_m = zone_mids["tf_mid"]
            tf_bot_m = zone_mids["tf_bot"]
            dt_contact = tf_bot_m - t2_mid_val
            # Strictly require native admissible coverage of BOTH top and bottom zones
            has_grad = zone_covered["tf_top"] and zone_covered["tf_bot"]
            dt_internal = (tf_top_m - tf_bot_m) if has_grad else 0.0
            tf_top_start, tf_top_end = zone_bounds["tf_top"]
            return (
                dh_fix_total,
                var_fix_total,
                tf_top_start,
                tf_top_end,
                tf_top_m,
                tf_mid_m,
                tf_bot_m,
                dt_contact,
                dt_internal,
                True,
                has_grad,
                zone_dh_rates["tf_top"] if has_grad else None,
                zone_dh_rates["tf_bot"] if has_grad else None,
                zone_dh_vars["tf_top"] if has_grad else 0.0,
                zone_dh_vars["tf_bot"] if has_grad else 0.0,
            )

        # Strictly measured 3-zone fixture body nodes (Cu + channel-attached body SS304).
        # Unmeasured Node 0 (heater Cu + Node-0 SS304 sheath) is propagated in the forward model!
        zone_specs = (
            ("tf_top", self._m_cu_top_node, self._m_ss_top, 0.20),
            ("tf_mid", self._fixture.cu_mid_kg, self._m_ss_mid, 0.35),
            ("tf_bot", self._fixture.cu_tail_kg, self._m_ss_bot, 0.60),
        )
        zone_mids: dict[str, float] = {}
        zone_bounds: dict[str, tuple[float, float]] = {}
        zone_dh_rates: dict[str, float] = {}
        zone_dh_vars: dict[str, float] = {}
        dh_fix_total = 0.0
        var_fix_total = 0.0
        fallback_mid = float(np.mean(sl_t2))
        mid_seg_t, mid_seg_v = seg_tf["tf_mid"]

        for zname, m_cu, m_ss, rip_w in zone_specs:
            if zone_covered[zname]:
                ts, vs = seg_tf[zname]
            else:
                ts, vs = mid_seg_t, mid_seg_v
            va, wa_pts, desync_a = _interp_to_boundary(ts, vs, t_a)
            vb, wb_pts, desync_b = _interp_to_boundary(ts, vs, t_b)
            zone_bounds[zname] = (va, vb)
            ha = m_cu * copper_enthalpy_j_per_kg(va) + (
                m_ss * ss304_enthalpy_j_per_kg(va) if m_ss > 0.0 else 0.0
            )
            hb = m_cu * copper_enthalpy_j_per_kg(vb) + (
                m_ss * ss304_enthalpy_j_per_kg(vb) if m_ss > 0.0 else 0.0
            )
            dh_zone = (hb - ha) / duration
            zone_dh_rates[zname] = dh_zone
            dh_fix_total += dh_zone

            ca = m_cu * copper_cp_j_per_kg_k(va) + (
                m_ss * ss304_cp_j_per_kg_k(va) if m_ss > 0.0 else 0.0
            )
            cb = m_cu * copper_cp_j_per_kg_k(vb) + (
                m_ss * ss304_cp_j_per_kg_k(vb) if m_ss > 0.0 else 0.0
            )

            pts_t: list[float] = []
            pts_w: list[float] = []
            for ti, wi in wa_pts:
                pts_t.append(ti)
                pts_w.append(-ca * wi / duration)
            for ti, wi in wb_pts:
                pts_t.append(ti)
                pts_w.append(cb * wi / duration)
            var_z = _weighted_temp_noise_var(
                np.asarray(pts_t, dtype=np.float64),
                np.asarray(pts_w, dtype=np.float64),
                self._noise,
                ripple_weight=rip_w,
            )
            if desync_a > 1e-6 or desync_b > 1e-6:
                rate_est = abs(vb - va) / max(duration, 1e-3)
                c_mid = 0.5 * (ca + cb)
                dt_des = math.hypot(desync_a, desync_b)
                var_z += (c_mid * rate_est * dt_des / duration) ** 2
            zone_dh_vars[zname] = var_z
            var_fix_total += var_z
            zone_mids[zname] = self._window_mean_in_interval(ts, vs, t_a, t_b, 0.5 * (va + vb))

        tf_top_m = zone_mids.get("tf_top", fallback_mid)
        tf_mid_m = zone_mids.get("tf_mid", fallback_mid)
        tf_bot_m = zone_mids.get("tf_bot", fallback_mid)
        tf_top_start, tf_top_end = zone_bounds.get("tf_top", (tf_top_m, tf_top_m))

        # Weighing uncertainty on passport fixture copper mass (separate from cp_scale!)
        m_fix_nom = max(
            float(self._noise.cu_fixture_total_kg)
            if self._noise.cu_fixture_total_kg is not None
            else float(self._config.assembly_prior.fixture_mass_cu_kg_mean),
            1e-3,
        )
        weigh_rel = max(self._config.assembly_prior.fixture_weighing_sd_kg, 0.0) / m_fix_nom
        var_fix_total += (weigh_rel * dh_fix_total) ** 2

        t2_seg_t, t2_seg_v = self._slice_admissible_segment(
            self._t2_times, self._t2_vals, t_raw_start, t_raw_end
        )
        if len(t2_seg_t) < 2:
            t2_seg_t, t2_seg_v = self._t2_times, self._t2_vals
        t2_trap_mid = self._window_mean_in_interval(
            t2_seg_t, t2_seg_v, t_a, t_b, fallback_mid
        )
        dt_contact = tf_bot_m - t2_trap_mid
        has_grad = zone_covered["tf_top"] and zone_covered["tf_bot"]
        dt_internal = (tf_top_m - tf_bot_m) if has_grad else 0.0
        return (
            dh_fix_total,
            var_fix_total,
            tf_top_start,
            tf_top_end,
            tf_top_m,
            tf_mid_m,
            tf_bot_m,
            dt_contact,
            dt_internal,
            True,
            has_grad,
            zone_dh_rates.get("tf_top") if has_grad else None,
            zone_dh_rates.get("tf_bot") if has_grad else None,
            zone_dh_vars.get("tf_top", 0.0) if has_grad else 0.0,
            zone_dh_vars.get("tf_bot", 0.0) if has_grad else 0.0,
        )

    def _fixture_brackets_end(self, t_b: float) -> bool:
        """Check whether active fixture channels causally bracket `t_b` (or dropout timeout passed)."""
        max_wait = 2.0 * max(self._config.ls218_poll_interval_s, 0.5)
        latest_t2 = self._t2_times[-1] if self._t2_times else t_b
        if latest_t2 - t_b >= max_wait:
            return True
        for ts, _ in self._tf_series.values():
            if len(ts) >= 2 and ts[-1] < t_b - 1e-9:
                return False
        return True

    def try_seal_windows(
        self,
        target_duration_s: float | None = None,
        *,
        flush_final: bool = False,
    ) -> list[WindowSummary]:
        """Seal any complete non-overlapping windows from buffered unique T2 events."""
        if self._declared_power_channels:
            missing_any = (
                ("power_total" in self._declared_power_channels and not self._p_tot_times)
                or ("power_a" in self._declared_power_channels and not self._p_a_times)
                or ("power_b" in self._declared_power_channels and not self._p_b_times)
            )
            if missing_any:
                return []
        sealed: list[WindowSummary] = []
        min_n = max(self._noise.min_window_samples, 4)
        span_limit = min(self._noise.target_window_span_k, self._config.target_resolution_k)
        l_target = (
            float(target_duration_s)
            if target_duration_s is not None and math.isfinite(target_duration_s)
            else max(self._noise.min_window_s * 3.0, 10.0)
        )
        l_target = min(max(l_target, self._noise.min_window_s), self._noise.max_window_s)

        m_s2_nom = max(self._config.assembly_prior.stage2_mass_cu_kg_mean, 0.02)
        m_s2_ss = max(self._noise.ss304_stage2_kg, 0.0)

        while len(self._t2_times) - self._cursor >= min_n:
            t_start = self._t2_times[self._cursor]
            seal_end_idx: int | None = None
            for idx in range(self._cursor + min_n - 1, len(self._t2_times)):
                dur = self._t2_times[idx] - t_start
                t_span = abs(self._t2_vals[idx] - self._t2_vals[self._cursor])
                if dur >= l_target or (dur >= self._noise.min_window_s and t_span >= span_limit):
                    seal_end_idx = idx
                    break
            if seal_end_idx is None:
                # Wait for reorder_hold_s past the RIGHT edge of any trailing gap before
                # advancing `_cursor`, so delayed bursts within reorder_hold_s heal the gap.
                t_brk, nxt_cur, t_brk_hold = self._earliest_bad_or_gap(
                    self._cursor, len(self._t2_times) - 1
                )
                if t_brk is None:
                    break
                t_gap_end = (
                    float(t_brk_hold)
                    if t_brk_hold is not None
                    else (
                        float(self._t2_times[int(nxt_cur)])
                        if nxt_cur is not None and int(nxt_cur) < len(self._t2_times)
                        else float(self._t2_times[-1])
                    )
                )
                if not flush_final and not self._reorder_hold_satisfied(
                    max(float(t_brk), t_gap_end)
                ):
                    break
                pre_end = bisect_left(self._t2_times, t_brk - 1e-9) - 1
                if (
                    pre_end >= self._cursor + min_n - 1
                    and (self._t2_times[pre_end] - t_start) >= self._noise.min_window_s
                ):
                    seal_end_idx = pre_end
                    advance_to = max(int(nxt_cur or (pre_end + 1)), pre_end + 1)
                else:
                    self._cursor = max(int(nxt_cur or (self._cursor + 1)), self._cursor + 1)
                    continue
            else:
                t_b_cand = float(self._t2_times[seal_end_idx])
                if not flush_final and not self._reorder_hold_satisfied(t_b_cand):
                    break
                t_brk, nxt_cur, t_brk_hold = self._earliest_bad_or_gap(self._cursor, seal_end_idx)
                if t_brk is not None:
                    # Wait for reorder_hold_s past the RIGHT edge of any auxiliary/primary gap
                    # (e.g. a Tf gap ending later than t_b_cand) before sealing short or skipping.
                    t_gap_end = max(
                        t_b_cand,
                        float(t_brk),
                        float(t_brk_hold) if t_brk_hold is not None else float(t_brk),
                    )
                    if not flush_final and not self._reorder_hold_satisfied(t_gap_end):
                        break
                    pre_end = bisect_left(self._t2_times, t_brk - 1e-9) - 1
                    if (
                        pre_end >= self._cursor + min_n - 1
                        and (self._t2_times[pre_end] - t_start) >= self._noise.min_window_s
                    ):
                        seal_end_idx = pre_end
                        advance_to = max(int(nxt_cur or (pre_end + 1)), pre_end + 1)
                    else:
                        self._cursor = max(int(nxt_cur or (self._cursor + 1)), self._cursor + 1)
                        continue
                else:
                    advance_to = seal_end_idx + 1

            t_b = float(self._t2_times[seal_end_idx])
            if not flush_final and not self._reorder_hold_satisfied(t_b):
                break
            # Wait 1 conversion cadence so 3-zone fixture channels causally bracket t_b cleanly
            if not flush_final and not self._fixture_brackets_end(t_b):
                break
            if flush_final and not self._fixture_brackets_end(t_b):
                # Trim end back to the last causally bracketed T2 sample to avoid edge extrapolation
                while (
                    seal_end_idx > self._cursor + min_n - 1
                    and not self._fixture_brackets_end(float(self._t2_times[seal_end_idx]))
                ):
                    seal_end_idx -= 1
                advance_to = seal_end_idx + 1
                t_b = float(self._t2_times[seal_end_idx])

            sl_t = np.asarray(self._t2_times[self._cursor : seal_end_idx + 1], dtype=np.float64)
            sl_v = np.asarray(self._t2_vals[self._cursor : seal_end_idx + 1], dtype=np.float64)
            t_a = float(sl_t[0])
            duration = float(sl_t[-1] - sl_t[0])
            if duration <= 1e-6:
                self._cursor = advance_to
                continue

            # Period-matched edge averaging (`min(3, n//4)` at <= 2 Hz, `round(edge_period_s * f_s)` at >= 4 Hz)
            k_edge = compute_period_matched_k_edge(sl_t, edge_period_s=self._edge_period_s)
            if k_edge > 1:
                t_a_eff = float(np.mean(sl_t[:k_edge]))
                t_b_eff = float(np.mean(sl_t[-k_edge:]))
                dur_eff = t_b_eff - t_a_eff
                if dur_eff <= 1e-6:
                    k_edge = 1
                    t_a_eff, t_b_eff, dur_eff = t_a, t_b, duration
            else:
                t_a_eff, t_b_eff, dur_eff = t_a, t_b, duration

            t_mid = 0.5 * (t_a_eff + t_b_eff)
            t2_mid = self._window_mean_in_interval(
                self._t2_times, self._t2_vals, t_a_eff, t_b_eff, float(np.mean(sl_v))
            )
            t2_start_k = float(np.mean(sl_v[:k_edge]))
            t2_end_k = float(np.mean(sl_v[-k_edge:]))
            if k_edge > 1:
                va_t2, _, _ = _interp_to_boundary(self._t2_times, self._t2_vals, t_a_eff)
                vb_t2, _, _ = _interp_to_boundary(self._t2_times, self._t2_vals, t_b_eff)
                inner_mask = (sl_t > t_a_eff + 1e-12) & (sl_t < t_b_eff - 1e-12)
                sl_t_eff = np.concatenate(([t_a_eff], sl_t[inner_mask], [t_b_eff]))
                sl_v_eff = np.concatenate(([va_t2], sl_v[inner_mask], [vb_t2]))
            else:
                sl_t_eff = sl_t
                sl_v_eff = sl_v
            t2_min_win = float(min(t2_start_k, t2_end_k, float(np.min(sl_v_eff))))
            t2_max_win = float(max(t2_start_k, t2_end_k, float(np.max(sl_v_eff))))

            # Exact Stage-2 enthalpy change over [t_a_eff, t_b_eff] with exact noise weights
            h_s2_start = float(
                np.mean(
                    [
                        m_s2_nom * copper_enthalpy_j_per_kg(float(v))
                        + (m_s2_ss * ss304_enthalpy_j_per_kg(float(v)) if m_s2_ss > 0.0 else 0.0)
                        for v in sl_v[:k_edge]
                    ]
                )
            )
            h_s2_end = float(
                np.mean(
                    [
                        m_s2_nom * copper_enthalpy_j_per_kg(float(v))
                        + (m_s2_ss * ss304_enthalpy_j_per_kg(float(v)) if m_s2_ss > 0.0 else 0.0)
                        for v in sl_v[-k_edge:]
                    ]
                )
            )
            dh_s2_rate = (h_s2_end - h_s2_start) / dur_eff

            w_s2 = np.zeros(sl_t.size, dtype=np.float64)
            for i in range(k_edge):
                c_i = m_s2_nom * copper_cp_j_per_kg_k(float(sl_v[i])) + (
                    m_s2_ss * ss304_cp_j_per_kg_k(float(sl_v[i])) if m_s2_ss > 0.0 else 0.0
                )
                w_s2[i] = -c_i / (k_edge * dur_eff)
            for i in range(sl_t.size - k_edge, sl_t.size):
                c_i = m_s2_nom * copper_cp_j_per_kg_k(float(sl_v[i])) + (
                    m_s2_ss * ss304_cp_j_per_kg_k(float(sl_v[i])) if m_s2_ss > 0.0 else 0.0
                )
                w_s2[i] = c_i / (k_edge * dur_eff)
            var_s2_dh = _weighted_temp_noise_var(sl_t, w_s2, self._noise, ripple_weight=1.0)

            (
                dh_fix_rate,
                var_fix_dh,
                tf_top_start_k,
                tf_top_end_k,
                tf_top_m,
                tf_mid_m,
                tf_bot_m,
                dt_contact_k,
                dt_internal_k,
                has_fix,
                has_grad,
                dh_top_rate,
                dh_bot_rate,
                var_dh_top,
                var_dh_bot,
            ) = self._fixture_aligned_enthalpy(t_a_eff, t_b_eff, dur_eff, sl_t, sl_v, k_edge)

            dh_nom_rate = dh_fix_rate + dh_s2_rate

            # Honest causal ZOH power integration over [t_a_eff, t_b_eff], sub-halves, and gap
            p_res = self._window_power(t_a_eff, t_b_eff)
            if self._declared_power_channels and (
                p_res.covered_frac < 1.0 - 1e-9 or p_res.unknown_duration_s > 1e-9
            ):
                self._cursor = advance_to
                continue
            if self._exclude_intervals and _interval_overlaps_exclusion(
                t_a_eff, t_b_eff, self._exclude_intervals
            ):
                self._cursor = advance_to
                continue
            p_h1 = float(self._window_power(t_a_eff, t_mid).power_avg_w) if dur_eff > 1e-6 else p_res.power_avg_w
            p_h2 = float(self._window_power(t_mid, t_b_eff).power_avg_w) if dur_eff > 1e-6 else p_res.power_avg_w
            gap_power_w: float | None = None
            gap_profile: tuple[CartridgeSubstep, ...] | None = None
            substep_profile: tuple[CartridgeSubstep, ...] | None = None
            p_excursion_w = abs(p_h2 - p_h1)
            gap_broken = False
            if self._last_sealed_t_end is not None and t_a_eff > self._last_sealed_t_end + 1e-9:
                gap_broken = self._gap_breaks_continuity(self._last_sealed_t_end, t_a_eff)
                if gap_broken:
                    self._segment_id += 1
                else:
                    gap_power_w = float(
                        self._window_power(self._last_sealed_t_end, t_a_eff).power_avg_w
                    )
            elif (
                self._window_count == 0
                and self._exclude_intervals
                and any(ex_lo < t_a_eff - 1e-9 for ex_lo, _ in self._exclude_intervals)
            ):
                self._segment_id = max(self._segment_id, 1)
            if has_fix:
                is_cold_win = t2_min_win < 40.0 or tf_top_end_k < 40.0
                is_warm_win = t2_min_win >= 80.0 and tf_top_end_k >= 80.0
                h_init = 0.5 if is_cold_win else (2.0 if is_warm_win else 1.0)
                substep_profile, p_excursion_w, max_slew = self._build_cartridge_profile(
                    t_a_eff, t_b_eff, h_init, tf_top_start_k, tf_top_end_k
                )
                h_used = h_init
                if not is_cold_win and max_slew > 0.25:
                    h_used = 0.5
                    substep_profile, p_excursion_w, max_slew = self._build_cartridge_profile(
                        t_a_eff, t_b_eff, h_used, tf_top_start_k, tf_top_end_k
                    )
                elif is_warm_win and p_excursion_w > 0.5:
                    h_used = 1.0
                    substep_profile, p_excursion_w, max_slew = self._build_cartridge_profile(
                        t_a_eff, t_b_eff, h_used, tf_top_start_k, tf_top_end_k
                    )
                if (
                    not gap_broken
                    and self._last_sealed_t_end is not None
                    and t_a_eff > self._last_sealed_t_end + 1e-9
                ):
                    gap_profile, _, _ = self._build_cartridge_profile(
                        self._last_sealed_t_end, t_a_eff, h_used, tf_top_start_k, tf_top_start_k
                    )

            # Screen & Stage-1 temperatures and trapezoidal radiation drive
            screen_fallback = (
                self._state_screen_last
                if self._state_screen_last is not None
                else max(t2_mid, 80.0)
            )
            t_screen_mid = self._window_mean_in_interval(
                self._screen_times, self._screen_vals, t_a_eff, t_b_eff, screen_fallback
            )
            t1_mid: float | None = (
                self._window_mean_in_interval(
                    self._t1_times, self._t1_vals, t_a_eff, t_b_eff, float("nan")
                )
                if self._t1_times
                else None
            )
            if t1_mid is not None and not math.isfinite(t1_mid):
                t1_mid = None

            ts4 = max(t_screen_mid, 2.0) ** 4
            if has_fix:
                r_top = SIGMA_SB * (ts4 - max(tf_top_m, 2.0) ** 4)
                r_mid = SIGMA_SB * (ts4 - max(tf_mid_m, 2.0) ** 4)
                r_bot = SIGMA_SB * (ts4 - max(tf_bot_m, 2.0) ** 4)
                rad_drive = 0.25 * r_top + 0.50 * r_mid + 0.25 * r_bot
                rad_frac_top = 0.25 * r_top / rad_drive if abs(rad_drive) > 1e-12 else 0.25
                rad_frac_bot = 0.25 * r_bot / rad_drive if abs(rad_drive) > 1e-12 else 0.25
            else:
                dt_seg = np.diff(sl_t_eff)
                r_pts = SIGMA_SB * (ts4 - np.maximum(sl_v_eff, 2.0) ** 4)
                rad_drive = float(np.sum(0.5 * (r_pts[:-1] + r_pts[1:]) * dt_seg) / dur_eff)
                rad_frac_top = 0.25
                rad_frac_bot = 0.25

            phi_bar = _trapezoidal_basis_weights(sl_t_eff, sl_v_eff, self._t_grid_k)

            # Local deterministic heat capacities
            if has_fix:
                c_top_123 = self._m_cu_top_node * copper_cp_j_per_kg_k(tf_top_m) + (
                    self._m_ss_top * ss304_cp_j_per_kg_k(tf_top_m) if self._m_ss_top > 0.0 else 0.0
                )
                c_mid_123 = self._fixture.cu_mid_kg * copper_cp_j_per_kg_k(tf_mid_m) + (
                    self._m_ss_mid * ss304_cp_j_per_kg_k(tf_mid_m) if self._m_ss_mid > 0.0 else 0.0
                )
                c_bot_123 = self._fixture.cu_tail_kg * copper_cp_j_per_kg_k(tf_bot_m) + (
                    self._m_ss_bot * ss304_cp_j_per_kg_k(tf_bot_m) if self._m_ss_bot > 0.0 else 0.0
                )
                c_123 = max(c_top_123 + c_mid_123 + c_bot_123, 1e-6)
                c_heater_nom = (
                    self._m_cu_htr * copper_cp_j_per_kg_k(tf_top_m)
                    + self._m_ss_htr * ss304_cp_j_per_kg_k(tf_top_m)
                )
                c_fix_nom = max(c_123 + c_heater_nom, 1e-6)
                w_top_cap = c_top_123 / c_123
                w_bot_cap = c_bot_123 / c_123
            else:
                c_top_nom = (
                    self._fixture.cu_hot_kg * copper_cp_j_per_kg_k(tf_top_m)
                    + (self._fixture.ss304_fasteners_kg + self._m_ss_top)
                    * ss304_cp_j_per_kg_k(tf_top_m)
                )
                c_mid_nom = self._fixture.cu_mid_kg * copper_cp_j_per_kg_k(tf_mid_m) + (
                    self._m_ss_mid * ss304_cp_j_per_kg_k(tf_mid_m) if self._m_ss_mid > 0.0 else 0.0
                )
                c_bot_nom = self._fixture.cu_tail_kg * copper_cp_j_per_kg_k(tf_bot_m) + (
                    self._m_ss_bot * ss304_cp_j_per_kg_k(tf_bot_m) if self._m_ss_bot > 0.0 else 0.0
                )
                c_fix_nom = max(c_top_nom + c_mid_nom + c_bot_nom, 1e-6)
                w_top_cap = c_top_nom / c_fix_nom
                w_bot_cap = c_bot_nom / c_fix_nom
                c_heater_nom = (
                    self._m_cu_htr * copper_cp_j_per_kg_k(tf_top_m)
                    + self._m_ss_htr * ss304_cp_j_per_kg_k(tf_top_m)
                )

            c_s2_cu_per_kg = copper_cp_j_per_kg_k(t2_mid)
            c_s2_ss_nom = m_s2_ss * ss304_cp_j_per_kg_k(t2_mid) if m_s2_ss > 0.0 else 0.0
            c_s2_nom = m_s2_nom * c_s2_cu_per_kg + c_s2_ss_nom
            c_local = c_fix_nom + c_s2_nom

            # Small second-order discretization curvature & contact-averaging variance over T span
            t_span_fit = abs(t2_end_k - t2_start_k)
            dc_dt_s2 = abs(copper_dcp_dt_j_per_kg_k2(t2_mid)) * m_s2_nom
            dc_dt_fix = abs(copper_dcp_dt_j_per_kg_k2(tf_mid_m)) * (
                self._m_cu_top_node + self._fixture.cu_mid_kg + self._fixture.cu_tail_kg
            )
            var_curv_s2 = (0.03 * dc_dt_s2 * (t_span_fit**2) / max(dur_eff, 1.0)) ** 2
            var_curv_fix = (0.03 * dc_dt_fix * (t_span_fit**2) / max(dur_eff, 1.0)) ** 2

            # Contact delta-T window-mean noise split into independent (white+GM) vs OU-correlated
            # Store exact conductance-free trapezoidal weights & base variances directly for M3_joint_2x2.
            t34_m = max(0.5 * (tf_bot_m + t2_mid), 2.0)
            g_prior = max(self._config.assembly_prior.contact_g20_w_per_k_mean, 0.1) * (
                (t34_m / 20.0) ** self._config.assembly_prior.contact_exp_mean
            )
            q_c_approx = abs(g_prior * dt_contact_k)
            w_mean = np.full(sl_t.size, 1.0 / sl_t.size, dtype=np.float64)
            var_ind_top, var_ou_top = _weighted_temp_noise_components(
                sl_t, w_mean, self._noise, ripple_weight=0.20
            )
            var_ind_bot, var_ou_bot = _weighted_temp_noise_components(
                sl_t, w_mean, self._noise, ripple_weight=0.60
            )
            t2_seg_t, t2_seg_v = self._slice_admissible_segment(
                self._t2_times, self._t2_vals, t_a, t_b
            )
            if len(t2_seg_t) < 2:
                t2_seg_t, t2_seg_v = sl_t.tolist(), sl_v.tolist()
            t2_all_arr = np.asarray(t2_seg_t, dtype=np.float64)
            t2_val_arr = np.asarray(t2_seg_v, dtype=np.float64)
            fb_seg_t, _ = self._slice_admissible_segment(
                self._tf_series["tf_bot"][0], self._tf_series["tf_bot"][1], t_a, t_b
            )
            if not self._zone_covers_window(fb_seg_t, t_a_eff, t_b_eff):
                fb_seg_t, _ = self._slice_admissible_segment(
                    self._tf_series["tf_mid"][0], self._tf_series["tf_mid"][1], t_a, t_b
                )
            tfb_all_arr = np.asarray(fb_seg_t, dtype=np.float64)
            if has_fix and t2_all_arr.size >= 2 and tfb_all_arr.size >= 2:
                t2_trap_t, t2_trap_w = exact_trapezoidal_weights(t2_all_arr, t_a_eff, t_b_eff)
                fb_trap_t, fb_trap_w = exact_trapezoidal_weights(tfb_all_arr, t_a_eff, t_b_eff)
                t2_trap_temps = np.interp(t2_trap_t, t2_all_arr, t2_val_arr)
            else:
                t2_trap_t, t2_trap_w = exact_trapezoidal_weights(sl_t, t_a_eff, t_b_eff)
                fb_trap_t, fb_trap_w = t2_trap_t, t2_trap_w
                t2_trap_temps = np.interp(t2_trap_t, sl_t, sl_v)
            vi_c_t2, vo_c_t2 = _weighted_temp_noise_components(
                t2_trap_t, t2_trap_w, self._noise, ripple_weight=1.00
            )
            vi_c_bot, vo_c_bot = _weighted_temp_noise_components(
                fb_trap_t, fb_trap_w, self._noise, ripple_weight=0.60
            )
            var_t2_ind_k2 = float(vi_c_t2) if has_fix else 0.0
            var_tfb_ind_k2 = float(vi_c_bot) if has_fix else 0.0
            var_t2_ou_k2 = float(vo_c_t2) if has_fix else 0.0
            var_tfb_ou_k2 = float(vo_c_bot) if has_fix else 0.0
            var_contact_ind_k2 = var_t2_ind_k2 + var_tfb_ind_k2
            var_contact_ou_k2 = var_t2_ou_k2 + var_tfb_ou_k2
            var_qc_quad_unit_k2 = (
                (0.015 * float(dt_contact_k) * min(t_span_fit / max(t34_m, 4.0), 1.0)) ** 2
                if has_fix
                else 0.0
            )
            var_contact_ind_w2 = (g_prior**2) * var_contact_ind_k2 if has_fix else 0.0
            var_contact_ou_w2 = (g_prior**2) * var_contact_ou_k2 if has_fix else 0.0
            var_qc_quad = (
                (0.015 * q_c_approx * min(t_span_fit / max(t34_m, 4.0), 1.0)) ** 2
                if has_fix
                else 0.0
            )

            # Note: bg_fix_frac is a shared latent parameter and Node 0 is propagated via
            # 2nd-order SDIRK2 with initial T_h0 variance added dynamically; keep intra-window
            # variance sensitive to full power excursion (incl. symmetric equal-half-mean swings).
            var_p_intra = (0.03 * max(abs(p_h2 - p_h1), p_excursion_w)) ** 2 if has_fix else 0.0
            var_fix_base_w2 = max(var_fix_dh + p_res.var_w2 + var_p_intra + var_curv_fix, 1e-10)
            var_s2_base_w2 = max(var_s2_dh + var_curv_s2, 1e-10)
            var_fix = max(
                var_fix_base_w2 + var_contact_ind_w2 + var_qc_quad,
                1e-8,
            )
            var_s2 = max(
                var_s2_base_w2 + var_contact_ind_w2 + var_qc_quad,
                1e-8,
            )
            if has_fix:
                var_tot = max(
                    var_fix_dh + var_s2_dh + p_res.var_w2 + var_curv_fix + var_curv_s2,
                    1e-8,
                )
            else:
                w_tot = np.zeros(sl_t.size, dtype=np.float64)
                for i in range(k_edge):
                    c_i = (
                        self._fixture.heat_capacity_j_per_k(float(sl_v[i]))
                        + m_s2_nom * copper_cp_j_per_kg_k(float(sl_v[i]))
                        + (m_s2_ss * ss304_cp_j_per_kg_k(float(sl_v[i])) if m_s2_ss > 0.0 else 0.0)
                    )
                    w_tot[i] = -c_i / (k_edge * dur_eff)
                for i in range(sl_t.size - k_edge, sl_t.size):
                    c_i = (
                        self._fixture.heat_capacity_j_per_k(float(sl_v[i]))
                        + m_s2_nom * copper_cp_j_per_kg_k(float(sl_v[i]))
                        + (m_s2_ss * ss304_cp_j_per_kg_k(float(sl_v[i])) if m_s2_ss > 0.0 else 0.0)
                    )
                    w_tot[i] = c_i / (k_edge * dur_eff)
                var_dh_tot = _weighted_temp_noise_var(sl_t, w_tot, self._noise, ripple_weight=1.0)
                var_tot = max(var_dh_tot + p_res.var_w2 + var_curv_s2 + var_curv_fix, 1e-8)

            # Propagate Node-1/Node-3 dH/L and contact noise cleanly into grad variance
            k12_nom, _ = copper_conductivity_and_drrr(
                max(0.5 * (tf_top_m + tf_mid_m), 2.0), self._config.assembly_prior.cu_rrr_mean
            )
            k23_nom, _ = copper_conductivity_and_drrr(
                max(0.5 * (tf_mid_m + tf_bot_m), 2.0), self._config.assembly_prior.cu_rrr_mean
            )
            g12_nom = max(_G12_GEOM_M * self._config.assembly_prior.cu_k_scale_mean * k12_nom, 1e-4)
            g23_nom = max(_G23_GEOM_M * self._config.assembly_prior.cu_k_scale_mean * k23_nom, 1e-4)
            var_grad_dh_k2 = (
                var_dh_top / (g12_nom * g12_nom)
                + var_dh_bot / (g23_nom * g23_nom)
                + var_contact_ind_w2 / (g23_nom * g23_nom)
                if has_grad
                else 0.0
            )
            var_grad = max(
                var_ind_top
                + var_ind_bot
                + var_grad_dh_k2
                + (self._noise.grad_model_floor_k + self._noise.grad_rel_floor * abs(dt_internal_k))
                ** 2,
                1e-7,
            )
            var_grad_corr = (
                max(
                    var_ou_top
                    + var_ou_bot
                    + var_contact_ou_w2 / (g23_nom * g23_nom),
                    0.0,
                )
                if has_grad
                else 0.0
            )

            # Strict full-interval [t_a_eff, t_b_eff] domain check: exclude flat-clamped < 4.5 K & cold cliffs!
            in_q2_domain = bool(
                t2_min_win >= self._t_grid_k[0]
                and t2_max_win <= self._t_grid_k[-1] + 20.0
            )

            summary = WindowSummary(
                window_idx=self._window_count,
                t_start_s=t_a_eff,
                t_end_s=t_b_eff,
                t_mid_s=t_mid,
                duration_s=dur_eff,
                n_t2=int(sl_t.size),
                t2_start_k=t2_start_k,
                t2_end_k=t2_end_k,
                t2_mid_k=t2_mid,
                tf_top_mid_k=tf_top_m,
                tf_mid_k=tf_mid_m,
                tf_bot_mid_k=tf_bot_m,
                t_screen_mid_k=t_screen_mid,
                power_avg_w=p_res.power_avg_w,
                power_var_w2=p_res.var_w2,
                power_covered_frac=p_res.covered_frac,
                dh_fixture_rate_w=dh_fix_rate,
                dh_stage2_rate_w=dh_s2_rate,
                dh_nom_rate_w=dh_nom_rate,
                y_obs_w=-dh_nom_rate,
                y_fix_w=-dh_fix_rate,
                y_s2_w=-dh_s2_rate,
                y_grad_k=dt_internal_k,
                var_fix_w2=var_fix,
                var_s2_w2=var_s2,
                var_tot_w2=var_tot,
                var_grad_k2=var_grad,
                var_corr_w2=self._noise.corr_residual_w**2,
                phi_bar=phi_bar,
                rad_drive_w_per_m2=rad_drive,
                rad_frac_top=rad_frac_top,
                rad_frac_bot=rad_frac_bot,
                dt_contact_k=dt_contact_k,
                t34_mid_k=max(0.5 * (tf_bot_m + t2_mid), 2.0),
                t12_mid_k=max(0.5 * (tf_top_m + tf_mid_m), 2.0),
                t23_mid_k=max(0.5 * (tf_mid_m + tf_bot_m), 2.0),
                c_fix_nom_j_per_k=max(c_fix_nom, 1e-6),
                c_s2_cu_per_kg_j_per_k=max(c_s2_cu_per_kg, 1e-6),
                c_s2_ss_nom_j_per_k=c_s2_ss_nom,
                c_heater_nom_j_per_k=max(c_heater_nom, 1e-6),
                local_c_j_per_k=max(c_local, 1e-6),
                w_top_cap=float(w_top_cap),
                w_bot_cap=float(w_bot_cap),
                has_fixture_sensor=has_fix,
                has_internal_grad=has_grad,
                in_q2_domain=in_q2_domain,
                nominal_stage2_mass_cu_kg=m_s2_nom,
                tf_top_start_k=float(tf_top_start_k),
                tf_top_end_k=float(tf_top_end_k),
                gap_power_w=gap_power_w,
                t1_mid_k=t1_mid,
                power_first_half_w=p_h1,
                power_second_half_w=p_h2,
                var_grad_corr_k2=var_grad_corr,
                var_contact_ou_w2=var_contact_ou_w2,
                dh_top_rate_w=dh_top_rate,
                dh_bot_rate_w=dh_bot_rate,
                substep_profile=substep_profile,
                gap_profile=gap_profile,
                segment_id=self._segment_id,
                var_contact_ind_k2=var_contact_ind_k2,
                var_contact_ou_k2=var_contact_ou_k2,
                var_t2_ind_k2=var_t2_ind_k2,
                var_tfb_ind_k2=var_tfb_ind_k2,
                var_t2_ou_k2=var_t2_ou_k2,
                var_tfb_ou_k2=var_tfb_ou_k2,
                var_qc_quad_unit_k2=var_qc_quad_unit_k2,
                var_fix_base_w2=var_fix_base_w2,
                var_s2_base_w2=var_s2_base_w2,
                contact_t2_tw=(t2_trap_t, t2_trap_w),
                contact_tfb_tw=(fb_trap_t, fb_trap_w),
                contact_t2_temps=t2_trap_temps,
            )
            self._sealed_boundaries.append(
                SealedBoundaryRecord(
                    window_idx=self._window_count,
                    t_raw_start_s=t_a,
                    t_raw_end_s=t_b,
                    t_eff_start_s=t_a_eff,
                    t_eff_end_s=t_b_eff,
                    n_t2=int(sl_t.size),
                    k_edge=int(k_edge),
                )
            )
            self._sealed_raw_t_end = (
                t_b if self._sealed_raw_t_end is None else max(self._sealed_raw_t_end, t_b)
            )
            sealed.append(summary)
            self._last_sealed_t_end = t_b_eff
            self._window_count += 1
            self._cursor = advance_to

        return sealed


# ---------------------------------------------------------------------------
# Multi-channel zero-EIV forward model & exact analytical Jacobians
# ---------------------------------------------------------------------------


def _forward_window_channels(
    theta: np.ndarray,
    window: WindowSummary,
    n_knots: int,
    cart_state: UnifiedCartridgeState,
    *,
    sigma_th0_k: float = 0.5,
    table: FastNode0EnthalpyTable = _DEFAULT_NODE0_TABLE,
    q01_out: list[float] | None = None,
    is_restart_seg: bool = False,
    clear_gap: bool = False,
    gnl_out: list[float] | None = None,
    precomputed_cart: tuple[float, float, float, float, float] | None = None,
) -> list[tuple[str, float, float, np.ndarray, float, float]]:
    """Evaluate all independent zero-EIV observation channels for one window.

    Returns list of `(channel_tag, y_obs, y_pred, jac, var_ind, var_corr)`.
    - Multi-node (`has_fixture_sensor == True`):
        * `fix`: measured copper body Nodes 1+2+3 (`y_fix = -dH_123 / L`) with Unified
          L-stable Backward-Euler Node-0 cartridge flux `q01_bar(s_cp, ln_gh, ln_pg)` and
          exact `sigma_th0_k` startup variance propagation.
        * `s2`: Stage-2 enthalpy balance (`y_s2 = -dH_s2 / L`), strictly gated by `in_q2_domain`.
        * `grad`: internal copper conduction drop `Tf_top - Tf_bot` via `.physics.copper_conductivity_and_drrr`.
    - Single-node (`has_fixture_sensor == False`):
        * `tot`: total balance (`y_obs = -dH_tot / L`) with Watt-reference gain `exp(ln_pg)`.
    """
    dim = int(theta.size)
    q2 = theta[:n_knots]
    b0 = float(theta[n_knots + IDX_B0])
    ln_rad = float(np.clip(theta[n_knots + IDX_LN_RAD], -14.0, 0.0))
    eps_a = math.exp(ln_rad)
    s_cp = max(float(theta[n_knots + IDX_CP_SCALE]), 0.25)
    m_s2 = max(float(theta[n_knots + IDX_STAGE2_MASS]), 0.02)
    ln_g20 = float(np.clip(theta[n_knots + IDX_LN_G20], -4.0, 4.0))
    g20 = math.exp(ln_g20)
    c_exp = float(np.clip(theta[n_knots + IDX_CONTACT_EXP], -0.5, 2.5))
    ln_k_scale = float(np.clip(theta[n_knots + IDX_LN_K_SCALE], -3.0, 3.0))
    k_scale = math.exp(ln_k_scale)
    raw_rrr = float(theta[n_knots + IDX_CU_RRR])
    cu_rrr = float(np.clip(raw_rrr, 10.0, 500.0))
    dcu_rrr = 1.0 if 10.0 < raw_rrr < 500.0 else 0.0
    ln_gh = float(np.clip(theta[n_knots + IDX_LN_HEATER_G], -4.0, 4.0))
    raw_fbg = float(theta[n_knots + IDX_BG_FIX_FRAC])
    f_bg = float(np.clip(raw_fbg, 0.05, 0.95))
    df_bg = 1.0 if 0.05 < raw_fbg < 0.95 else 0.0
    ln_pg = float(np.clip(theta[n_knots + IDX_LN_POWER_GAIN], -0.10, 0.10))
    g_p = math.exp(ln_pg)

    phi = window.phi_bar
    q2_val = float(np.dot(phi, q2))
    q_rad = eps_a * window.rad_drive_w_per_m2
    c_s2_nom = (
        window.nominal_stage2_mass_cu_kg * window.c_s2_cu_per_kg_j_per_k
        + window.c_s2_ss_nom_j_per_k
    )
    c_s2_true = m_s2 * window.c_s2_cu_per_kg_j_per_k + s_cp * window.c_s2_ss_nom_j_per_k
    kappa_s2 = max(c_s2_true / max(c_s2_nom, 1e-6), 0.1)
    dk_s2_dms2 = window.c_s2_cu_per_kg_j_per_k / max(c_s2_nom, 1e-6)
    dk_s2_dcp = window.c_s2_ss_nom_j_per_k / max(c_s2_nom, 1e-6)

    if not window.has_fixture_sensor:
        if not window.in_q2_domain:
            return []
        p_in = g_p * float(window.power_avg_w)
        c_tot_nom = window.c_fix_nom_j_per_k + c_s2_nom
        c_tot_true = s_cp * window.c_fix_nom_j_per_k + c_s2_true
        kappa_tot = max(c_tot_true / max(c_tot_nom, 1e-6), 0.1)
        dk_tot_dcp = (window.c_fix_nom_j_per_k + window.c_s2_ss_nom_j_per_k) / max(c_tot_nom, 1e-6)
        dk_tot_dms2 = window.c_s2_cu_per_kg_j_per_k / max(c_tot_nom, 1e-6)

        num = q2_val - b0 - q_rad - p_in
        pred = num / kappa_tot
        jac = np.zeros(dim, dtype=np.float64)
        inv_k = 1.0 / kappa_tot
        jac[:n_knots] = phi * inv_k
        jac[n_knots + IDX_B0] = -inv_k
        jac[n_knots + IDX_LN_RAD] = -q_rad * inv_k
        jac[n_knots + IDX_LN_POWER_GAIN] = -p_in * inv_k
        jac[n_knots + IDX_CP_SCALE] -= pred * dk_tot_dcp * inv_k
        jac[n_knots + IDX_STAGE2_MASS] -= pred * dk_tot_dms2 * inv_k
        if gnl_out is not None:
            gnl_out.append(0.0)
        return [("tot", window.y_obs_w, float(pred), jac, window.var_tot_w2, window.var_corr_w2)]

    # Multi-node: propagate Node-0 heater cartridge with exact L-stable SDIRK2/BE + IFT
    if precomputed_cart is not None:
        q01_bar, dq01_ds_cp, dq01_dln_gh, dq01_dln_pg, dq01_dth0 = precomputed_cart
    else:
        cart_out = propagate_cartridge_window(
            cart_state,
            CartridgeWindowInput(
                t_start_s=window.t_start_s,
                t_end_s=window.t_end_s,
                tf_top_start_k=window.tf_top_start_k,
                tf_top_end_k=window.tf_top_end_k,
                power_avg_w=window.power_avg_w,
                gap_power_w=None if clear_gap else window.gap_power_w,
                power_first_half_w=window.power_first_half_w,
                power_second_half_w=window.power_second_half_w,
                substep_profile=window.substep_profile,
                gap_profile=None if clear_gap else window.gap_profile,
            ),
            s_cp,
            ln_gh,
            ln_pg,
            table=table,
        )
        q01_bar = cart_out.q01_bar_w
        dq01_ds_cp = cart_out.dq01_ds_cp
        dq01_dln_gh = cart_out.dq01_dln_gh
        dq01_dln_pg = cart_out.dq01_dln_pg
        dq01_dth0 = cart_out.dq01_dth0
    if q01_out is not None:
        q01_out.append(float(q01_bar))

    t34_ratio = max(window.t34_mid_k / 20.0, 0.05)
    ln_t34 = math.log(t34_ratio)
    g_contact = g20 * (t34_ratio**c_exp)
    q_c = g_contact * window.dt_contact_k
    dqc_dlng20 = q_c
    dqc_dexp = q_c * ln_t34

    # Channel 1: Measured copper body Nodes 1+2+3 balance:
    # y_fix = -dH_123/L = (q_c - f_bg*B0 - q_rad - q01_bar) / s_cp
    inv_scp = 1.0 / s_cp
    num_fix = q_c - f_bg * b0 - q_rad - q01_bar
    pred_fix = num_fix * inv_scp
    jac_fix = np.zeros(dim, dtype=np.float64)
    jac_fix[n_knots + IDX_B0] = -f_bg * inv_scp
    jac_fix[n_knots + IDX_BG_FIX_FRAC] = -b0 * df_bg * inv_scp
    jac_fix[n_knots + IDX_LN_RAD] = -q_rad * inv_scp
    jac_fix[n_knots + IDX_LN_G20] = dqc_dlng20 * inv_scp
    jac_fix[n_knots + IDX_CONTACT_EXP] = dqc_dexp * inv_scp
    jac_fix[n_knots + IDX_LN_HEATER_G] = -dq01_dln_gh * inv_scp
    jac_fix[n_knots + IDX_LN_POWER_GAIN] = -dq01_dln_pg * inv_scp
    jac_fix[n_knots + IDX_CP_SCALE] = (-dq01_ds_cp - pred_fix) * inv_scp

    # Startup initial heater temperature uncertainty propagation via w = dT_h / dT_h0
    var_th0_w2 = ((dq01_dth0 * inv_scp) * max(float(sigma_th0_k), 0.0)) ** 2
    var_fix_eff = window.var_fix_w2 + var_th0_w2

    out: list[tuple[str, float, float, np.ndarray, float, float]] = [
        (
            "fix",
            window.y_fix_w,
            float(pred_fix),
            jac_fix,
            var_fix_eff,
            0.25 * window.var_corr_w2 + window.var_contact_ou_w2,
        ),
    ]
    if gnl_out is not None:
        gnl_out.append(-inv_scp)

    # Channel 2: Stage-2 enthalpy balance ONLY when full [t_a, t_b] is inside declared Q2 domain
    if window.in_q2_domain:
        f_s2 = 1.0 - f_bg
        num_s2 = q2_val - f_s2 * b0 - q_c
        pred_s2 = num_s2 / kappa_s2
        inv_ks2 = 1.0 / kappa_s2
        jac_s2 = np.zeros(dim, dtype=np.float64)
        jac_s2[:n_knots] = phi * inv_ks2
        jac_s2[n_knots + IDX_B0] = -f_s2 * inv_ks2
        jac_s2[n_knots + IDX_BG_FIX_FRAC] = b0 * df_bg * inv_ks2
        jac_s2[n_knots + IDX_LN_G20] = -dqc_dlng20 * inv_ks2
        jac_s2[n_knots + IDX_CONTACT_EXP] = -dqc_dexp * inv_ks2
        jac_s2[n_knots + IDX_STAGE2_MASS] = -pred_s2 * dk_s2_dms2 * inv_ks2
        jac_s2[n_knots + IDX_CP_SCALE] = -pred_s2 * dk_s2_dcp * inv_ks2
        out.append(
            (
                "s2",
                window.y_s2_w,
                float(pred_s2),
                jac_s2,
                window.var_s2_w2,
                window.var_corr_w2 + window.var_contact_ou_w2,
            )
        )
        if gnl_out is not None:
            gnl_out.append(inv_ks2)

    # Channel 3: Internal copper bar conduction drop y_grad = mean(Tf_top - Tf_bot)
    if window.has_internal_grad:
        k12_base, dk12_drrr = copper_conductivity_and_drrr(window.t12_mid_k, cu_rrr)
        k23_base, dk23_drrr = copper_conductivity_and_drrr(window.t23_mid_k, cu_rrr)
        g12 = _G12_GEOM_M * k_scale * k12_base
        g23 = _G23_GEOM_M * k_scale * k23_base
        inv_g12 = 1.0 / max(g12, 1e-6)
        inv_g23 = 1.0 / max(g23, 1e-6)

        if window.dh_top_rate_w is not None and window.dh_bot_rate_w is not None:
            # Exact Node-1 & Node-3 energy conservation (unbiased during non-stationary thermal waves)
            dh_top = float(window.dh_top_rate_w)
            dh_bot = float(window.dh_bot_rate_w)
            q12 = q01_bar + (_BG1_REL * f_bg) * b0 + window.rad_frac_top * q_rad - s_cp * dh_top
            q23 = q_c - (_BG3_REL * f_bg) * b0 - window.rad_frac_bot * q_rad + s_cp * dh_bot
            dt12 = q12 * inv_g12
            dt23 = q23 * inv_g23
            pred_grad = dt12 + dt23

            c_q01 = inv_g12
            c_bg = _BG1_REL * inv_g12 - _BG3_REL * inv_g23
            jac_grad = np.zeros(dim, dtype=np.float64)
            jac_grad[n_knots + IDX_B0] = c_bg * f_bg
            jac_grad[n_knots + IDX_BG_FIX_FRAC] = c_bg * b0 * df_bg
            jac_grad[n_knots + IDX_LN_RAD] = (
                window.rad_frac_top * inv_g12 - window.rad_frac_bot * inv_g23
            ) * q_rad
            jac_grad[n_knots + IDX_LN_G20] = inv_g23 * dqc_dlng20
            jac_grad[n_knots + IDX_CONTACT_EXP] = inv_g23 * dqc_dexp
            jac_grad[n_knots + IDX_CP_SCALE] = (
                (dq01_ds_cp - dh_top) * inv_g12 + dh_bot * inv_g23
            )
            jac_grad[n_knots + IDX_LN_HEATER_G] = dq01_dln_gh * inv_g12
            jac_grad[n_knots + IDX_LN_POWER_GAIN] = dq01_dln_pg * inv_g12
            jac_grad[n_knots + IDX_LN_K_SCALE] = -pred_grad
            jac_grad[n_knots + IDX_CU_RRR] = (
                -(
                    dt12 * (dk12_drrr / max(k12_base, 1e-9))
                    + dt23 * (dk23_drrr / max(k23_base, 1e-9))
                )
                * dcu_rrr
            )
        else:
            w_top = window.w_top_cap
            w_bot = window.w_bot_cap
            q_net_123 = q_c - f_bg * b0 - q_rad - q01_bar
            q12 = q01_bar + (_BG1_REL * f_bg) * b0 + window.rad_frac_top * q_rad + w_top * q_net_123
            q23 = q_c - (_BG3_REL * f_bg) * b0 - window.rad_frac_bot * q_rad - w_bot * q_net_123
            dt12 = q12 * inv_g12
            dt23 = q23 * inv_g23
            pred_grad = dt12 + dt23

            c_net = w_top * inv_g12 - w_bot * inv_g23
            c_q01 = inv_g12 - c_net
            c_bg = _BG1_REL * inv_g12 - _BG3_REL * inv_g23 - c_net

            jac_grad = np.zeros(dim, dtype=np.float64)
            jac_grad[n_knots + IDX_B0] = c_bg * f_bg
            jac_grad[n_knots + IDX_BG_FIX_FRAC] = c_bg * b0 * df_bg
            jac_grad[n_knots + IDX_LN_RAD] = (
                window.rad_frac_top * inv_g12 - window.rad_frac_bot * inv_g23 - c_net
            ) * q_rad
            jac_grad[n_knots + IDX_LN_G20] = (inv_g23 + c_net) * dqc_dlng20
            jac_grad[n_knots + IDX_CONTACT_EXP] = (inv_g23 + c_net) * dqc_dexp
            jac_grad[n_knots + IDX_CP_SCALE] = c_q01 * dq01_ds_cp
            jac_grad[n_knots + IDX_LN_HEATER_G] = c_q01 * dq01_dln_gh
            jac_grad[n_knots + IDX_LN_POWER_GAIN] = c_q01 * dq01_dln_pg
            jac_grad[n_knots + IDX_LN_K_SCALE] = -pred_grad
            jac_grad[n_knots + IDX_CU_RRR] = (
                -(
                    dt12 * (dk12_drrr / max(k12_base, 1e-9))
                    + dt23 * (dk23_drrr / max(k23_base, 1e-9))
                )
                * dcu_rrr
            )
        var_grad_eff = (
            window.var_grad_k2
            + (c_q01 * dq01_dth0 * max(float(sigma_th0_k), 0.0)) ** 2
            if is_restart_seg
            else window.var_grad_k2
        )
        out.append(
            (
                "grad",
                window.y_grad_k,
                float(pred_grad),
                jac_grad,
                var_grad_eff,
                window.var_grad_corr_k2,
            )
        )
        if gnl_out is not None:
            gnl_out.append(float(c_bg))

    return out


def forward_window_model_and_jac(
    theta: np.ndarray,
    window: WindowSummary,
    t_grid_k: Sequence[float],
) -> tuple[float, np.ndarray]:
    """Evaluate total-balance forward readout [W] and exact Jacobian for a single window."""
    _ = t_grid_k
    n_knots = window.phi_bar.size
    cart = UnifiedCartridgeState()
    if not window.has_fixture_sensor:
        _, _, pred, jac, _, _ = _forward_window_channels(theta, window, n_knots, cart)[0]
        return pred, jac
    chans = _forward_window_channels(theta, window, n_knots, cart)
    for tag, _, pred, jac, _, _ in chans:
        if tag == "s2":
            return pred, jac
    return chans[0][2], chans[0][3]


# ---------------------------------------------------------------------------
# Causal OU whitener & Square-Root QR Information Filter (SRIF)
# ---------------------------------------------------------------------------


@dataclass
class _OuWhitenerState:
    """Causal scalar AR(1)/OU innovations whitener across non-overlapping windows."""

    initialized: bool = False
    filt_var: float = 0.0
    filt_r: float = 0.0
    filt_j: np.ndarray | None = None
    prev_var_corr: float = 0.0
    last_t_s: float = 0.0

    def step(
        self,
        t_mid_s: float,
        raw_resid: float,
        jac: np.ndarray,
        var_ind: float,
        var_corr: float,
        tau_s: float,
    ) -> tuple[float, np.ndarray, float]:
        """Return (whitened_z, whitened_g, innovation_var_S)."""
        v_ind = max(float(var_ind), 1e-10)
        v_corr = max(float(var_corr), 0.0)
        if v_corr <= 1e-16 or tau_s <= 0.0:
            s_var = v_ind
            inv_s = 1.0 / math.sqrt(s_var)
            return raw_resid * inv_s, jac * inv_s, s_var

        if not self.initialized:
            pred_var = v_corr
            pred_r = 0.0
            pred_j = np.zeros_like(jac)
        else:
            dt = max(float(t_mid_s) - self.last_t_s, 1e-6)
            rho = math.exp(-dt / tau_s)
            scale = math.sqrt(v_corr / max(self.prev_var_corr, 1e-18))
            a = rho * scale
            pred_var = (a * a) * self.filt_var + v_corr * (1.0 - rho * rho)
            pred_r = a * self.filt_r
            pred_j = a * (self.filt_j if self.filt_j is not None else np.zeros_like(jac))

        s_var = pred_var + v_ind
        inv_s = 1.0 / math.sqrt(s_var)
        z_white = (raw_resid - pred_r) * inv_s
        g_white = (jac - pred_j) * inv_s

        gain = pred_var / s_var
        w_frac = v_ind / s_var
        self.initialized = True
        self.filt_var = pred_var * w_frac
        self.filt_r = w_frac * pred_r + gain * raw_resid
        self.filt_j = w_frac * pred_j + gain * jac
        self.prev_var_corr = v_corr
        self.last_t_s = float(t_mid_s)
        return z_white, g_white, s_var


@dataclass(frozen=True)
class _JointStepRecord:
    """Compact per-window covariance record enabling exact Cholesky fallback on support overlap."""

    m_obs: int
    t_mid_s: float
    load_t2: np.ndarray
    load_tfb: np.ndarray
    ou_sig: float
    t2_t: np.ndarray
    t2_w: np.ndarray
    fb_t: np.ndarray
    fb_w: np.ndarray
    sq_corr: float
    sig_diag: np.ndarray
    z_w: np.ndarray
    G_w: np.ndarray
    g_w: np.ndarray


class _Joint2x2OuWhitenerState:
    """Exact O(1) per-window 4-state boundary-anchored trapezoidal OU Kalman whitener for (fix, s2).

    Latent unit-variance Markov state x_k in R^4 anchored at per-channel rightmost nonzero-weight
    timestamps `t_anchor_t2`, `t_anchor_tfb` (for temperature OU processes) and `t_mid_k` (for
    correlated model residuals):
      x[0]: T2 contact OU process at t_anchor_t2 (timescale tau_ou)
      x[1]: Tf_bot contact OU process at t_anchor_tfb (timescale tau_ou)
      x[2]: fixture correlated model residual at t_mid_k (timescale tau_corr)
      x[3]: stage-2 correlated model residual at t_mid_k (timescale tau_corr)

    Uses exact trapezoidal quadrature weights `(t2_t, t2_w)` and `(fb_t, fb_w)` with exact
    process-observation cross-covariance `M_uv = Cov(u_k, v_k)` so non-overlapping windows
    reproduce dense batch Cholesky to machine precision (~5e-16) in O(1) per window.
    If sparse/dropped conversions ever cause genuinely overlapping sample supports (`t_min < prev_anchor`),
    automatically switches to exact incremental block-Cholesky whitening over the exact pairwise
    OU kernel `w_i^T K w_j` so online output STILL matches dense batch Cholesky to < 1e-12.

    Guarantees:
      - Strictly SPD innovation covariance with fail-closed Schur pivot check (`schur < -1e-12`).
      - SPD-preserving Joseph-congruence covariance update for correlated (u_k, v_k).
      - Jointly whitens residuals r_k, Jacobians J_k, AND bilinear g_nl_k = [-1/s_cp; +1/kappa_s2].
      - Handles seamless 1D <-> 2D transitions when windows enter/leave `in_q2_domain`.
    """

    def __init__(self) -> None:
        self.initialized: bool = False
        self.P: np.ndarray = np.eye(4, dtype=np.float64)
        self.x_r: np.ndarray = np.zeros(4, dtype=np.float64)
        self.x_J: np.ndarray | None = None
        self.x_g: np.ndarray = np.zeros(4, dtype=np.float64)
        self.last_t_anchor_t2: float = 0.0
        self.last_t_anchor_tfb: float = 0.0
        self.last_t_mid_s: float = 0.0
        self.had_support_overlap: bool = False
        self._exact_dense_mode: bool = False
        self._step_history: list[_JointStepRecord] = []
        self._L_dense: np.ndarray | None = None
        self._z_dense: np.ndarray | None = None
        self._G_dense: np.ndarray | None = None
        self._g_dense: np.ndarray | None = None

    @staticmethod
    def _unit_ou_var(ts: np.ndarray, ws: np.ndarray, tau_ou: float) -> float:
        if ts.size == 0 or tau_ou <= 1e-9:
            return 0.0
        k_mat = np.exp(-np.abs(ts[:, None] - ts[None, :]) / tau_ou)
        return max(float(ws @ (k_mat @ ws)), 0.0)

    @staticmethod
    def _unit_ou_cross(
        ta: np.ndarray,
        wa: np.ndarray,
        tb: np.ndarray,
        wb: np.ndarray,
        tau_ou: float,
    ) -> float:
        if ta.size == 0 or tb.size == 0 or tau_ou <= 1e-9:
            return 0.0
        k_mat = np.exp(-np.abs(ta[:, None] - tb[None, :]) / tau_ou)
        return float(wa @ (k_mat @ wb))

    @classmethod
    def _pair_cov_block(
        cls,
        a: _JointStepRecord,
        b: _JointStepRecord,
        tau_ou: float,
        tau_corr: float,
    ) -> np.ndarray:
        blk = np.zeros((a.m_obs, b.m_obs), dtype=np.float64)
        ou_prod = a.ou_sig * b.ou_sig
        if ou_prod > 0.0 and tau_ou > 1e-9:
            c2 = cls._unit_ou_cross(a.t2_t, a.t2_w, b.t2_t, b.t2_w, tau_ou)
            cb = cls._unit_ou_cross(a.fb_t, a.fb_w, b.fb_t, b.fb_w, tau_ou)
            if c2 != 0.0:
                blk += np.outer(a.load_t2, b.load_t2) * (ou_prod * c2)
            if cb != 0.0:
                blk += np.outer(a.load_tfb, b.load_tfb) * (ou_prod * cb)
        corr_prod = a.sq_corr * b.sq_corr
        if corr_prod > 0.0 and tau_corr > 1e-9:
            rho_c = math.exp(-abs(a.t_mid_s - b.t_mid_s) / tau_corr)
            blk[0, 0] += 0.25 * corr_prod * rho_c
            if a.m_obs == 2 and b.m_obs == 2:
                blk[1, 1] += corr_prod * rho_c
        return blk

    @staticmethod
    def _chol_and_solve_12(
        S: np.ndarray,
        r_vec: np.ndarray,
        J_mat: np.ndarray,
        g_vec: np.ndarray,
        G_xy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact closed-form Cholesky and triangular solves for 1x1 or 2x2 SPD matrix S.

        Fails closed with `np.linalg.LinAlgError` on non-finite or non-SPD pivots
        (`s00 <= 0` or `schur < -1e-12`); only tiny roundoff in `[-1e-12, 0]` is clamped.
        """
        if S.shape[0] == 1:
            s00 = float(S[0, 0])
            if not math.isfinite(s00) or s00 <= 0.0:
                raise np.linalg.LinAlgError(
                    f"Non-SPD 1x1 innovation covariance in _Joint2x2OuWhitenerState: s00={s00!r}"
                )
            l00 = math.sqrt(s00)
            inv00 = 1.0 / l00
            L = np.array([[l00]], dtype=np.float64)
            z_w = r_vec * inv00
            G_w = J_mat * inv00
            g_w = g_vec * inv00
            K = G_xy * (inv00 * inv00)
            return L, z_w, G_w, g_w, K
        s00 = float(S[0, 0])
        s10 = float(S[1, 0])
        s11 = float(S[1, 1])
        if not math.isfinite(s00) or s00 <= 0.0:
            raise np.linalg.LinAlgError(
                f"Non-SPD 2x2 innovation covariance leading pivot: s00={s00!r}"
            )
        l00 = math.sqrt(s00)
        inv00 = 1.0 / l00
        l10 = s10 * inv00
        schur = s11 - l10 * l10
        if not math.isfinite(schur) or schur < -1e-12:
            raise np.linalg.LinAlgError(
                f"Non-SPD 2x2 innovation covariance negative Schur pivot: schur={schur!r}"
            )
        l11 = math.sqrt(max(schur, 1e-18))
        inv11 = 1.0 / l11
        L = np.array([[l00, 0.0], [l10, l11]], dtype=np.float64)
        # Forward solve L y = b
        z0 = float(r_vec[0]) * inv00
        z1 = (float(r_vec[1]) - l10 * z0) * inv11
        z_w = np.array([z0, z1], dtype=np.float64)

        G0 = J_mat[0] * inv00
        G1 = (J_mat[1] - l10 * G0) * inv11
        G_w = np.vstack([G0, G1])

        g0 = float(g_vec[0]) * inv00
        g1 = (float(g_vec[1]) - l10 * g0) * inv11
        g_w = np.array([g0, g1], dtype=np.float64)

        # K = G_xy S^{-1} via exact 2x2 inverse of S = L L^T
        # Solve L^T (L^{-1} G_xy^T) -> K = (S^{-1} G_xy^T)^T
        t0 = G_xy[:, 0] * inv00
        t1 = (G_xy[:, 1] - l10 * t0) * inv11
        k1 = t1 * inv11
        k0 = (t0 - l10 * k1) * inv00
        K = np.column_stack([k0, k1])
        return L, z_w, G_w, g_w, K

    def step(
        self,
        *,
        t_end_s: float,
        t_mid_s: float,
        r_vec: np.ndarray,
        J_mat: np.ndarray,
        g_nl_vec: np.ndarray,
        a_f: float,
        a_s: float | None,
        v_f_base: float,
        v_s_base: float | None,
        v_c_ind: float,
        v_qc_quad: float,
        t2_tw: tuple[np.ndarray, np.ndarray],
        fb_tw: tuple[np.ndarray, np.ndarray],
        sigma_ou_k: float,
        v_corr: float,
        tau_ou: float,
        tau_corr: float,
        b_s: float | None = None,
        v_t2_ind: float | None = None,
        v_tfb_ind: float | None = None,
        precomputed_v_ou2: float | None = None,
        precomputed_v_oub: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (z_white, G_white, g_nl_white, S_innov, L_innov).

        Separates independent temperature error channels:
        - `Tf_bot` (state 1) & quadrature error carry loading `load_tfb = [+a_f, -a_s]`.
        - `T2` (state 0) carries exact EIV loading `load_t2 = [+a_f, -b_s]` where
          `b_s = (G_c + Q_2'(T_2)) / kappa_s2` (defaults to `a_s` if `b_s is None`).
        """
        has_s2 = a_s is not None and v_s_base is not None
        m_obs = 2 if has_s2 else 1

        t2_t_raw, t2_w_raw = t2_tw
        fb_t_raw, fb_w_raw = fb_tw
        m2_nz = np.abs(t2_w_raw) > 1e-15
        mb_nz = np.abs(fb_w_raw) > 1e-15
        t2_t = t2_t_raw[m2_nz]
        t2_w = t2_w_raw[m2_nz]
        fb_t = fb_t_raw[mb_nz]
        fb_w = fb_w_raw[mb_nz]
        t_ref_k = float(t_end_s)
        t_anc_2 = float(np.max(t2_t)) if t2_t.size > 0 else t_ref_k
        t_anc_b = float(np.max(fb_t)) if fb_t.size > 0 else t_ref_k
        ou_sig = max(float(sigma_ou_k), 0.0)
        ou2 = ou_sig * ou_sig
        sq_corr = math.sqrt(max(float(v_corr), 0.0))
        v_corr_pos = max(float(v_corr), 0.0)
        has_ou = ou_sig > 0.0 and tau_ou > 1e-9
        if self.initialized:
            ov_t2 = has_ou and t2_t.size > 0 and float(np.min(t2_t)) < self.last_t_anchor_t2 - 1e-12
            ov_fb = has_ou and fb_t.size > 0 and float(np.min(fb_t)) < self.last_t_anchor_tfb - 1e-12
            ov_mid = (
                v_corr_pos > 0.0
                and tau_corr > 1e-9
                and float(t_mid_s) < self.last_t_mid_s - 1e-12
            )
            if ov_t2 or ov_fb or ov_mid:
                self.had_support_overlap = True
                self._exact_dense_mode = True
            t_anc_2 = max(t_anc_2, self.last_t_anchor_t2)
            t_anc_b = max(t_anc_b, self.last_t_anchor_tfb)

        if v_t2_ind is not None and v_tfb_ind is not None:
            vt2_i = max(float(v_t2_ind), 0.0)
            vfb_i = max(float(v_tfb_ind), 0.0)
        else:
            vt2_i = 0.5 * max(float(v_c_ind), 0.0)
            vfb_i = 0.5 * max(float(v_c_ind), 0.0)
        v_fb_quad = vfb_i + max(float(v_qc_quad), 0.0)
        vf_b = max(float(v_f_base), 1e-10)
        af = float(a_f)

        if has_s2:
            vs_b = max(float(v_s_base), 1e-10)
            as_ = float(a_s)
            bs_ = float(b_s) if b_s is not None else as_
            load_tfb = np.array([af, -as_], dtype=np.float64)
            load_t2 = np.array([af, -bs_], dtype=np.float64)
            af2 = af * af
            r00 = vf_b + af2 * v_fb_quad + af2 * vt2_i
            r01 = (-af * as_) * v_fb_quad + (-af * bs_) * vt2_i
            r11 = vs_b + (as_ * as_) * v_fb_quad + (bs_ * bs_) * vt2_i
            R_ind = np.array([[r00, r01], [r01, r11]], dtype=np.float64)
        else:
            as_ = 0.0
            bs_ = 0.0
            af2 = af * af
            load_tfb = np.array([af], dtype=np.float64)
            load_t2 = np.array([af], dtype=np.float64)
            R_ind = np.array([[vf_b + af2 * (v_fb_quad + vt2_i)]], dtype=np.float64)

        if has_ou:
            inv_tau = 1.0 / tau_ou
            v_ou2 = (
                precomputed_v_ou2
                if precomputed_v_ou2 is not None
                else self._unit_ou_var(t2_t, t2_w, tau_ou)
            )
            v_oub = (
                precomputed_v_oub
                if precomputed_v_oub is not None
                else self._unit_ou_var(fb_t, fb_w, tau_ou)
            )
            c_2 = float(np.dot(t2_w, np.exp(-np.abs(t_anc_2 - t2_t) * inv_tau))) if t2_t.size else 0.0
            c_b = float(np.dot(fb_w, np.exp(-np.abs(t_anc_b - fb_t) * inv_tau))) if fb_t.size else 0.0
        else:
            inv_tau = 0.0
            v_ou2 = 0.0
            v_oub = 0.0
            c_2 = 0.0
            c_b = 0.0

        ou2_v2 = ou2 * v_ou2
        ou2_vb = ou2 * v_oub
        if has_s2:
            sd00 = R_ind[0, 0] + af2 * ou2_v2 + af2 * ou2_vb + 0.25 * v_corr_pos + 1e-10
            sd01 = R_ind[0, 1] + (-af * bs_) * ou2_v2 + (-af * as_) * ou2_vb
            sd11 = R_ind[1, 1] + (bs_ * bs_) * ou2_v2 + (as_ * as_) * ou2_vb + v_corr_pos + 1e-10
            sig_diag = np.array([[sd00, sd01], [sd01, sd11]], dtype=np.float64)
        else:
            sig_diag = np.array(
                [[R_ind[0, 0] + af2 * ou2_v2 + af2 * ou2_vb + 0.25 * v_corr_pos + 1e-10]],
                dtype=np.float64,
            )

        if not self.initialized or self.x_J is None:
            S = sig_diag
            G_xy = np.zeros((4, m_obs), dtype=np.float64)
            if has_ou:
                G_xy[0, :] = ou_sig * c_2 * load_t2
                G_xy[1, :] = ou_sig * c_b * load_tfb
            G_xy[2, 0] = 0.5 * sq_corr
            if has_s2:
                G_xy[3, 1] = sq_corr

            L, z_w, G_w, g_w, K = self._chol_and_solve_12(S, r_vec, J_mat, g_nl_vec, G_xy)
            self.x_r = K @ r_vec
            self.x_J = K @ J_mat
            self.x_g = K @ g_nl_vec
            P_upd = np.eye(4, dtype=np.float64) - G_xy @ K.T
            self.P = 0.5 * (P_upd + P_upd.T)
            self.last_t_anchor_t2 = t_anc_2
            self.last_t_anchor_tfb = t_anc_b
            self.last_t_mid_s = float(t_mid_s)
            self.initialized = True
            self._step_history.append(
                _JointStepRecord(
                    m_obs=m_obs,
                    t_mid_s=float(t_mid_s),
                    load_t2=load_t2,
                    load_tfb=load_tfb,
                    ou_sig=ou_sig,
                    t2_t=t2_t,
                    t2_w=t2_w,
                    fb_t=fb_t,
                    fb_w=fb_w,
                    sq_corr=sq_corr,
                    sig_diag=sig_diag,
                    z_w=z_w,
                    G_w=G_w,
                    g_w=g_w,
                )
            )
            return z_w, G_w, g_w, S, L

        if self._exact_dense_mode:
            if self._L_dense is None:
                recs = self._step_history
                n_prev = sum(rec.m_obs for rec in recs)
                S_prev = np.zeros((n_prev, n_prev), dtype=np.float64)
                offs: list[int] = []
                cur_o = 0
                for rec in recs:
                    offs.append(cur_o)
                    S_prev[cur_o : cur_o + rec.m_obs, cur_o : cur_o + rec.m_obs] = rec.sig_diag
                    cur_o += rec.m_obs
                for i_rec, ra in enumerate(recs):
                    oi = offs[i_rec]
                    for j_rec in range(i_rec + 1, len(recs)):
                        rb = recs[j_rec]
                        oj = offs[j_rec]
                        blk = self._pair_cov_block(ra, rb, tau_ou, tau_corr)
                        S_prev[oi : oi + ra.m_obs, oj : oj + rb.m_obs] = blk
                        S_prev[oj : oj + rb.m_obs, oi : oi + ra.m_obs] = blk.T
                S_prev = 0.5 * (S_prev + S_prev.T)
                self._L_dense = np.linalg.cholesky(S_prev)
                self._z_dense = np.concatenate([rec.z_w for rec in recs])
                self._G_dense = np.vstack([rec.G_w for rec in recs])
                self._g_dense = np.concatenate([rec.g_w for rec in recs])

            cur_stub = _JointStepRecord(
                m_obs=m_obs,
                t_mid_s=float(t_mid_s),
                load_t2=load_t2,
                load_tfb=load_tfb,
                ou_sig=ou_sig,
                t2_t=t2_t,
                t2_w=t2_w,
                fb_t=fb_t,
                fb_w=fb_w,
                sq_corr=sq_corr,
                sig_diag=sig_diag,
                z_w=np.zeros(0, dtype=np.float64),
                G_w=np.zeros((0, 0), dtype=np.float64),
                g_w=np.zeros(0, dtype=np.float64),
            )
            c_blocks = [
                self._pair_cov_block(rec, cur_stub, tau_ou, tau_corr) for rec in self._step_history
            ]
            C_col = np.vstack(c_blocks)
            V = solve_triangular(self._L_dense, C_col, lower=True)
            S = sig_diag - V.T @ V
            S = 0.5 * (S + S.T)
            innov_r = r_vec - V.T @ self._z_dense
            innov_J = J_mat - V.T @ self._G_dense
            innov_g = g_nl_vec - V.T @ self._g_dense
            L, z_w, G_w, g_w, _ = self._chol_and_solve_12(
                S, innov_r, innov_J, innov_g, np.zeros((4, m_obs), dtype=np.float64)
            )
            n_prev = self._L_dense.shape[0]
            L_new = np.zeros((n_prev + m_obs, n_prev + m_obs), dtype=np.float64)
            L_new[:n_prev, :n_prev] = self._L_dense
            L_new[n_prev:, :n_prev] = V.T
            L_new[n_prev:, n_prev:] = L
            self._L_dense = L_new
            self._z_dense = np.concatenate([self._z_dense, z_w])
            self._G_dense = np.vstack([self._G_dense, G_w])
            self._g_dense = np.concatenate([self._g_dense, g_w])
            self._step_history.append(
                _JointStepRecord(
                    m_obs=m_obs,
                    t_mid_s=float(t_mid_s),
                    load_t2=load_t2,
                    load_tfb=load_tfb,
                    ou_sig=ou_sig,
                    t2_t=t2_t,
                    t2_w=t2_w,
                    fb_t=fb_t,
                    fb_w=fb_w,
                    sq_corr=sq_corr,
                    sig_diag=sig_diag,
                    z_w=z_w,
                    G_w=G_w,
                    g_w=g_w,
                )
            )
            self.last_t_anchor_t2 = t_anc_2
            self.last_t_anchor_tfb = t_anc_b
            self.last_t_mid_s = max(float(t_mid_s), self.last_t_mid_s)
            return z_w, G_w, g_w, S, L

        dt_t2 = max(t_anc_2 - self.last_t_anchor_t2, 0.0)
        dt_tfb = max(t_anc_b - self.last_t_anchor_tfb, 0.0)
        dt_mid = max(float(t_mid_s) - self.last_t_mid_s, 1e-6)
        phi_t2 = math.exp(-dt_t2 * inv_tau) if has_ou else 0.0
        phi_tfb = math.exp(-dt_tfb * inv_tau) if has_ou else 0.0
        phi_c = math.exp(-dt_mid / tau_corr) if tau_corr > 1e-9 else 0.0
        phi_vec = np.array([phi_t2, phi_tfb, phi_c, phi_c], dtype=np.float64)
        q_vec = np.maximum(1.0 - phi_vec * phi_vec, 0.0)

        if has_ou:
            h_2 = (
                float(np.dot(t2_w, np.exp(-np.abs(t2_t - self.last_t_anchor_t2) * inv_tau)))
                if t2_t.size
                else 0.0
            )
            h_b = (
                float(np.dot(fb_w, np.exp(-np.abs(fb_t - self.last_t_anchor_tfb) * inv_tau)))
                if fb_t.size
                else 0.0
            )
            v_ou2_c = max(v_ou2 - h_2 * h_2, 0.0)
            v_oub_c = max(v_oub - h_b * h_b, 0.0)
        else:
            h_2 = 0.0
            h_b = 0.0
            v_ou2_c = 0.0
            v_oub_c = 0.0

        H_prev = np.zeros((m_obs, 4), dtype=np.float64)
        if has_ou:
            H_prev[:, 0] = ou_sig * h_2 * load_t2
            H_prev[:, 1] = ou_sig * h_b * load_tfb
        H_prev[0, 2] = 0.5 * sq_corr * phi_c
        if has_s2:
            H_prev[1, 3] = sq_corr * phi_c

        q_c = max(1.0 - phi_c * phi_c, 0.0)
        ou2_v2_c = ou2 * v_ou2_c
        ou2_vb_c = ou2 * v_oub_c
        if has_s2:
            rc00 = R_ind[0, 0] + af2 * ou2_v2_c + af2 * ou2_vb_c + 0.25 * v_corr_pos * q_c + 1e-10
            rc01 = R_ind[0, 1] + (-af * bs_) * ou2_v2_c + (-af * as_) * ou2_vb_c
            rc11 = R_ind[1, 1] + (bs_ * bs_) * ou2_v2_c + (as_ * as_) * ou2_vb_c + v_corr_pos * q_c + 1e-10
            R_cond = np.array([[rc00, rc01], [rc01, rc11]], dtype=np.float64)
        else:
            R_cond = np.array(
                [[R_ind[0, 0] + af2 * ou2_v2_c + af2 * ou2_vb_c + 0.25 * v_corr_pos * q_c + 1e-10]],
                dtype=np.float64,
            )

        M_uv = np.zeros((4, m_obs), dtype=np.float64)
        if has_ou:
            M_uv[0, :] = ou_sig * (c_2 - phi_t2 * h_2) * load_t2
            M_uv[1, :] = ou_sig * (c_b - phi_tfb * h_b) * load_tfb
        M_uv[2, 0] = 0.5 * sq_corr * q_c
        if has_s2:
            M_uv[3, 1] = sq_corr * q_c

        S = H_prev @ self.P @ H_prev.T + R_cond
        S = 0.5 * (S + S.T)

        innov_r = r_vec - H_prev @ self.x_r
        innov_J = J_mat - H_prev @ self.x_J
        innov_g = g_nl_vec - H_prev @ self.x_g
        G_xy = (phi_vec[:, None] * self.P) @ H_prev.T + M_uv

        L, z_w, G_w, g_w, K = self._chol_and_solve_12(S, innov_r, innov_J, innov_g, G_xy)
        self.x_r = phi_vec * self.x_r + K @ innov_r
        self.x_J = phi_vec[:, None] * self.x_J + K @ innov_J
        self.x_g = phi_vec * self.x_g + K @ innov_g
        F_cl = np.diag(phi_vec) - K @ H_prev
        P_upd = (
            F_cl @ self.P @ F_cl.T
            + np.diag(q_vec)
            - M_uv @ K.T
            - K @ M_uv.T
            + K @ R_cond @ K.T
        )
        self.P = 0.5 * (P_upd + P_upd.T)
        self.last_t_anchor_t2 = t_anc_2
        self.last_t_anchor_tfb = t_anc_b
        self.last_t_mid_s = float(t_mid_s)
        self._step_history.append(
            _JointStepRecord(
                m_obs=m_obs,
                t_mid_s=float(t_mid_s),
                load_t2=load_t2,
                load_tfb=load_tfb,
                ou_sig=ou_sig,
                t2_t=t2_t,
                t2_w=t2_w,
                fb_t=fb_t,
                fb_w=fb_w,
                sq_corr=sq_corr,
                sig_diag=sig_diag,
                z_w=z_w,
                G_w=G_w,
                g_w=g_w,
            )
        )
        return z_w, G_w, g_w, S, L


def _srif_qr_update(
    R_prev: np.ndarray,
    rhs_prev: np.ndarray,
    g_row: np.ndarray,
    d_scalar: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact square-root QR information update preserving upper-triangular R and PSD."""
    dim = R_prev.shape[0]
    aug = np.zeros((dim + 1, dim + 1), dtype=np.float64)
    aug[:dim, :dim] = R_prev
    aug[:dim, dim] = rhs_prev
    aug[dim, :dim] = g_row
    aug[dim, dim] = d_scalar
    _, r_aug = np.linalg.qr(aug, mode="reduced")
    r_new = r_aug[:dim, :dim]
    rhs_new = r_aug[:dim, dim]
    signs = np.where(np.diag(r_new) >= 0.0, 1.0, -1.0)
    r_new = signs[:, None] * r_new
    rhs_new = signs * rhs_new
    return r_new, rhs_new


def _srif_qr_update_batch(
    R_prev: np.ndarray,
    rhs_prev: np.ndarray,
    g_mat: np.ndarray,
    d_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched square-root QR information update preserving positive diagonal of R."""
    aug_a = np.vstack([R_prev, g_mat])
    aug_b = np.concatenate([rhs_prev, d_vec])
    q_m, r_new = np.linalg.qr(aug_a, mode="reduced")
    rhs_new = q_m.T @ aug_b
    signs = np.where(np.diag(r_new) >= 0.0, 1.0, -1.0)
    return signs[:, None] * r_new, signs * rhs_new


def _cartridge_segment_initial_power(window: WindowSummary | CartridgeWindowInput) -> float:
    """Use power at the first drive's start when deciding if segment zero starts cold."""
    if window.segment_id == 0:
        if window.substep_profile:
            _, p1, p2, _, _ = window.substep_profile[0]
            return p1 - _SDIRK2_GAMMA * (p2 - p1) / _SDIRK2_1MG
        if window.power_first_half_w is not None and window.power_second_half_w is not None:
            return float(window.power_first_half_w)
    return float(window.power_avg_w)


def _restart_sigma_th0(sigma_th0_k: float, first_power_w: float, gh_prior: float) -> float:
    """Initial cartridge uncertainty after a gap or at an already powered start."""
    return math.hypot(
        sigma_th0_k,
        max(2.0, abs(float(first_power_w)) / max(gh_prior, 0.1) + 2.0),
    )


def _build_quadrature_nodes(
    *,
    f_pr_mu: float,
    f_pr_sd: float,
    f_hat_raw: float,
    f_lap_sd: float,
    grid_profile: QuadratureGridProfile,
) -> tuple[np.ndarray, bool]:
    """Build sorted 1D quadrature nodes over `bg_fix_frac` with explicit `{0.05, 0.95}` knots."""
    if grid_profile == "stock_e0":
        f_lo = min(f_pr_mu - 4.0 * f_pr_sd, f_hat_raw - 3.0 * f_pr_sd, f_hat_raw - 5.0 * f_lap_sd)
        f_hi = max(f_pr_mu + 4.0 * f_pr_sd, f_hat_raw + 3.0 * f_pr_sd, f_hat_raw + 5.0 * f_lap_sd)
        grid_prior = np.linspace(f_lo, f_hi, 35, dtype=np.float64)
        loc_lo = max(f_lo, f_hat_raw - 5.0 * f_lap_sd)
        loc_hi = min(f_hi, f_hat_raw + 5.0 * f_lap_sd)
        grid_local = (
            np.linspace(loc_lo, loc_hi, 25, dtype=np.float64)
            if loc_hi > loc_lo + 1e-15
            else np.array([min(max(f_hat_raw, f_lo), f_hi)], dtype=np.float64)
        )
        raw_nodes = np.sort(np.concatenate([grid_prior, grid_local]))
        tol_dedup = max(1e-12, 1e-4 * min(f_lap_sd, f_pr_sd))
        dedup = [float(raw_nodes[0])]
        for xn in raw_nodes[1:]:
            if float(xn) - dedup[-1] > tol_dedup:
                dedup.append(float(xn))
        if float(raw_nodes[-1]) - dedup[-1] > 1e-15:
            dedup.append(float(raw_nodes[-1]))
        return np.asarray(dedup, dtype=np.float64), False

    sigma_mult = 5.5 if grid_profile in ("ref_1501", "ref_3001") else 5.0
    f_lo = min(
        f_pr_mu - sigma_mult * f_pr_sd,
        f_hat_raw - 3.5 * f_pr_sd,
        f_hat_raw - 5.5 * f_lap_sd,
    )
    f_hi = max(
        f_pr_mu + sigma_mult * f_pr_sd,
        f_hat_raw + 3.5 * f_pr_sd,
        f_hat_raw + 5.5 * f_lap_sd,
    )

    clip_pts = [c for c in (0.05, 0.95) if f_lo < c < f_hi]
    if grid_profile == "ref_1501":
        parts = [np.linspace(f_lo, f_hi, 1501, dtype=np.float64)]
    elif grid_profile == "ref_3001":
        parts = [np.linspace(f_lo, f_hi, 3001, dtype=np.float64)]
    elif grid_profile == "freeze":
        loc_lo = max(f_lo, f_hat_raw - 5.5 * f_lap_sd)
        loc_hi = min(f_hi, f_hat_raw + 5.5 * f_lap_sd)
        lowf_lo = max(f_lo, 0.05)
        lowf_hi = min(f_hi, 0.35)
        parts = [
            np.linspace(f_lo, f_hi, 81, dtype=np.float64),
            np.linspace(loc_lo, loc_hi, 41, dtype=np.float64)
            if loc_hi > loc_lo + 1e-15
            else np.array([f_hat_raw], dtype=np.float64),
        ]
        if lowf_hi > lowf_lo + 1e-9:
            parts.append(np.linspace(lowf_lo, lowf_hi, 41, dtype=np.float64))
    else:  # "online"
        loc_lo = max(f_lo, f_hat_raw - 5.0 * f_lap_sd)
        loc_hi = min(f_hi, f_hat_raw + 5.0 * f_lap_sd)
        lowf_lo = max(f_lo, 0.05)
        lowf_hi = min(f_hi, 0.35)
        parts = [
            np.linspace(f_lo, f_hi, 49, dtype=np.float64),
            np.linspace(loc_lo, loc_hi, 25, dtype=np.float64)
            if loc_hi > loc_lo + 1e-15
            else np.array([f_hat_raw], dtype=np.float64),
        ]
        if lowf_hi > lowf_lo + 1e-9:
            parts.append(np.linspace(lowf_lo, lowf_hi, 21, dtype=np.float64))

    if clip_pts:
        parts.append(np.asarray(clip_pts, dtype=np.float64))

    raw_nodes = np.sort(np.concatenate(parts))
    tol_dedup = (
        1e-10
        if grid_profile in ("ref_1501", "ref_3001")
        else max(1e-12, 1e-5 * min(f_lap_sd, f_pr_sd))
    )
    dedup = [float(raw_nodes[0])]
    for xn in raw_nodes[1:]:
        fx = float(xn)
        if any(abs(fx - c) <= 1e-14 for c in clip_pts):
            if abs(fx - dedup[-1]) <= tol_dedup:
                dedup[-1] = fx
            else:
                dedup.append(fx)
        elif fx - dedup[-1] > tol_dedup:
            dedup.append(fx)
    if float(raw_nodes[-1]) - dedup[-1] > 1e-15:
        dedup.append(float(raw_nodes[-1]))
    f_nodes = np.asarray(dedup, dtype=np.float64)
    has_clips = all(bool(np.any(np.abs(f_nodes - c) <= 1e-12)) for c in clip_pts)
    return f_nodes, has_clips


def _gaussian_mixture_scalar_moments(
    weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> ScalarMixtureMoments:
    """Exact mean, SD, 3rd central moment, skewness, and `[q05, q50, q95]` via CDF brentq."""
    w = np.asarray(weights, dtype=np.float64)
    m = np.asarray(means, dtype=np.float64)
    v = np.maximum(np.asarray(variances, dtype=np.float64), 1e-18)
    s = np.sqrt(v)

    mask = w > 1e-15
    if not np.any(mask):
        mask = np.ones_like(w, dtype=bool)
    w = w[mask]
    w = w / float(np.sum(w))
    m = m[mask]
    v = v[mask]
    s = s[mask]

    mu_bar = float(np.dot(w, m))
    dm = m - mu_bar
    var_bar = max(float(np.dot(w, dm * dm + v)), 1e-18)
    sd_bar = math.sqrt(var_bar)
    m3 = float(np.dot(w, dm * dm * dm + 3.0 * dm * v))
    skew = m3 / (sd_bar**3) if sd_bar > 1e-12 else 0.0

    def _cdf(x: float) -> float:
        return float(np.dot(w, ndtr((x - m) / s)))

    qs: list[float] = []
    lo_base = float(np.min(m - 7.5 * s))
    hi_base = float(np.max(m + 7.5 * s))
    for p in (0.05, 0.50, 0.95):
        lo = lo_base
        hi = hi_base
        span = max(hi - lo, sd_bar, 1e-6)
        for _ in range(12):
            if _cdf(lo) <= p:
                break
            lo -= span
            span *= 2.0
        span = max(hi - lo, sd_bar, 1e-6)
        for _ in range(12):
            if _cdf(hi) >= p:
                break
            hi += span
            span *= 2.0
        if _cdf(lo) >= p:
            qs.append(lo)
        elif _cdf(hi) <= p:
            qs.append(hi)
        else:
            qs.append(
                float(brentq(lambda x, p_tgt=p: _cdf(x) - p_tgt, lo, hi, xtol=1e-11, rtol=1e-11))
            )
    return ScalarMixtureMoments(
        mean=mu_bar,
        sd=sd_bar,
        q05=qs[0],
        q50=qs[1],
        q95=qs[2],
        third_central_moment=m3,
        skewness=skew,
    )


def _make_std_normal_grid(n_pts: int, half_span: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    u = np.linspace(-half_span, half_span, n_pts, dtype=np.float64)
    w = np.exp(-0.5 * u * u)
    w = w / float(np.sum(w))
    return u, w


_NORM_GRIDS: tuple[tuple[np.ndarray, np.ndarray], ...] = tuple(
    _make_std_normal_grid(n_pts, 8.0) for n_pts in (65, 129, 257, 513, 1025)
)


def _exact_1d_concave_lognormal_cdf(
    y: float,
    a: float,
    b: float,
    r: float,
    mz: float,
    sz: float,
) -> float:
    """Exact CDF `P(a + b * U - r * exp(mz + sz * U) <= y)` for `U ~ N(0, 1)` (`|rho| = 1`)."""
    c = r * math.exp(min(mz, 50.0))

    def _f(u: float) -> float:
        return a + b * u - r * math.exp(min(mz + sz * u, 50.0))

    if b * c * sz <= 0.0:
        # Strictly monotone in U
        lo, hi = -20.0, 20.0
        while (_f(lo) - y) * (_f(hi) - y) > 0.0 and hi < 1e4:
            lo *= 2.0
            hi *= 2.0
        if (_f(lo) - y) * (_f(hi) - y) > 0.0:
            return 1.0 if _f(0.0) <= y else 0.0
        u0 = float(brentq(lambda u: _f(u) - y, lo, hi, xtol=1e-12, rtol=1e-12))
        return float(ndtr(-u0)) if c > 0.0 else float(ndtr(u0))

    u_star = math.log(b / (c * sz)) / sz
    y_ext = _f(u_star)
    if c > 0.0:
        if y >= y_ext:
            return 1.0
        lo = u_star - 1.0
        while _f(lo) > y and lo > -1e4:
            lo = u_star - 2.0 * (u_star - lo)
        hi = u_star + 1.0
        while _f(hi) > y and hi < 1e4:
            hi = u_star + 2.0 * (hi - u_star)
        u_lo = (
            float(brentq(lambda u: _f(u) - y, lo, u_star, xtol=1e-12, rtol=1e-12))
            if _f(lo) <= y
            else -math.inf
        )
        u_hi = (
            float(brentq(lambda u: _f(u) - y, u_star, hi, xtol=1e-12, rtol=1e-12))
            if _f(hi) <= y
            else math.inf
        )
        return float(ndtr(u_lo) + ndtr(-u_hi))

    if y <= y_ext:
        return 0.0
    lo = u_star - 1.0
    while _f(lo) < y and lo > -1e4:
        lo = u_star - 2.0 * (u_star - lo)
    hi = u_star + 1.0
    while _f(hi) < y and hi < 1e4:
        hi = u_star + 2.0 * (hi - u_star)
    u_lo = (
        float(brentq(lambda u: _f(u) - y, lo, u_star, xtol=1e-12, rtol=1e-12))
        if _f(lo) >= y
        else -math.inf
    )
    u_hi = (
        float(brentq(lambda u: _f(u) - y, u_star, hi, xtol=1e-12, rtol=1e-12))
        if _f(hi) >= y
        else math.inf
    )
    return float(ndtr(u_hi) - ndtr(u_lo))


def _bivariate_lognormal_nref_moments(
    weights: np.ndarray,
    mu_x: np.ndarray,
    var_x: np.ndarray,
    mu_z: np.ndarray,
    var_z: np.ndarray,
    cov_xz: np.ndarray,
    rad_coeff: float,
) -> ScalarMixtureMoments:
    """Exact moments and CDF quantiles for `N_ref = X - rad_coeff * exp(Z)` under a bivariate-Gaussian mixture.

    For each mixture component `m` with weight `w_m`, `(X, Z) | f_m` is bivariate Gaussian with
    `X = Q2_k - B0` and `Z = ln_rad`. Mean, variance, and third central moment are computed in
    exact closed form (Stein's lemma + law of total variance, using `expm1` for zero cancellation);
    quantiles `[q05, q50, q95]` use dual conditioning (`X | Z` for wide conditional `X` variance,
    `Z | X` for narrow conditional `X` variance, exact 1D formulas for `sd_x = 0` and `|rho| = 1`)
    with adaptive grid refinement until the CDF at `(q05, q50, q95)` converges to `<= 1e-7`.
    """
    w = np.asarray(weights, dtype=np.float64)
    mx = np.asarray(mu_x, dtype=np.float64)
    vx = np.maximum(np.asarray(var_x, dtype=np.float64), 0.0)
    mz = np.asarray(mu_z, dtype=np.float64)
    vz = np.maximum(np.asarray(var_z, dtype=np.float64), 0.0)
    cxz = np.asarray(cov_xz, dtype=np.float64)

    mask = w > 1e-15
    if not np.any(mask):
        mask = np.ones_like(w, dtype=bool)
    w = w[mask]
    w = w / float(np.sum(w))
    mx = mx[mask]
    vx = vx[mask]
    mz = mz[mask]
    vz = vz[mask]
    cxz = cxz[mask]

    r = float(rad_coeff)
    # Guard against numerical overflow if an extreme unconstrained variance is passed
    vz_safe = np.minimum(vz, 25.0)
    sz = np.sqrt(vz_safe)
    sx = np.sqrt(vx)

    if abs(r) <= 1e-18 or float(np.max(sz)) <= 1e-9:
        q_rad = r * np.exp(np.minimum(mz, 50.0))
        return _gaussian_mixture_scalar_moments(w, mx - q_rad, np.maximum(vx, 1e-18))

    # Clamp cov_xz to Cauchy-Schwarz envelope for numerical safety
    max_cov = sx * sz
    cxz_safe = np.clip(cxz, -max_cov, max_cov)

    # Conditional decomposition X | Z and dual Z | X
    valid_z = vz_safe > 1e-18
    beta = np.where(valid_z, cxz_safe / np.where(valid_z, vz_safe, 1.0), 0.0)
    v_xz = np.maximum(vx - cxz_safe * beta, 0.0)
    s_xz = np.sqrt(v_xz)
    b = beta * sz

    valid_x = vx > 1e-18
    gamma = np.where(valid_x, cxz_safe / np.where(valid_x, vx, 1.0), 0.0)
    v_zx = np.maximum(vz_safe - cxz_safe * gamma, 0.0)
    s_zx = np.sqrt(v_zx)

    # Exact closed-form moments via Stein's lemma (using expm1 to avoid cancellation as sz -> 0)
    ce1 = r * np.exp(np.minimum(mz + 0.5 * vz_safe, 50.0))
    em1 = np.expm1(vz_safe)
    exp_s2 = np.exp(vz_safe)
    mu_m = mx - ce1
    var_y = (b * b) - 2.0 * b * ce1 * sz + (ce1 * ce1) * em1
    var_m = np.maximum(var_y + v_xz, 0.0)
    m3_m = (
        -3.0 * (b * b) * ce1 * vz_safe
        + 6.0 * b * (ce1 * ce1) * sz * em1
        - (ce1**3) * (em1 * em1) * (exp_s2 + 2.0)
    )

    mu_bar = float(np.dot(w, mu_m))
    dm = mu_m - mu_bar
    var_bar = max(float(np.dot(w, dm * dm + var_m)), 1e-18)
    sd_bar = math.sqrt(var_bar)
    m3_bar = float(np.dot(w, dm * dm * dm + 3.0 * dm * var_m + m3_m))
    skew = m3_bar / (sd_bar**3) if sd_bar > 1e-12 else 0.0

    # Partition components into exact analytical vs Path B (cond on X) vs Path A (cond on Z)
    rad_scale = np.abs(ce1) * np.maximum(sz, 1e-6)
    is_zero_z = sz <= 1e-9
    is_zero_z_pt = is_zero_z & (sx <= 1e-12)
    is_zero_z_gauss = is_zero_z & (sx > 1e-12)
    is_zero_x = (~is_zero_z) & (sx <= 1e-12)
    is_collinear = (~is_zero_z) & (~is_zero_x) & (s_xz <= 1e-7 * sx) & (s_zx <= 1e-7 * sz)
    is_cond_x = (
        (~is_zero_z)
        & (~is_zero_x)
        & (~is_collinear)
        & (s_zx > 1e-7 * sz)
        & (s_xz < 0.5 * rad_scale)
    )
    is_cond_z = (~is_zero_z) & (~is_zero_x) & (~is_collinear) & (~is_cond_x)

    idx_zz_pt = np.flatnonzero(is_zero_z_pt)
    idx_zz_g = np.flatnonzero(is_zero_z_gauss)
    idx_zx = np.flatnonzero(is_zero_x)
    idx_col = np.flatnonzero(is_collinear)
    idx_cx = np.flatnonzero(is_cond_x)
    idx_cz = np.flatnonzero(is_cond_z)
    r_pos = r > 0.0
    r_abs = abs(r)

    def _cdf_exact_part(y: float) -> float:
        acc = 0.0
        if idx_zz_pt.size > 0:
            q_pt = mx[idx_zz_pt] - r * np.exp(np.minimum(mz[idx_zz_pt], 50.0))
            acc += float(np.dot(w[idx_zz_pt], (y >= q_pt).astype(np.float64)))
        if idx_zz_g.size > 0:
            q_g = mx[idx_zz_g] - r * np.exp(np.minimum(mz[idx_zz_g], 50.0))
            acc += float(np.dot(w[idx_zz_g], ndtr((y - q_g) / sx[idx_zz_g])))
        if idx_zx.size > 0:
            mx_0 = mx[idx_zx]
            mz_0 = mz[idx_zx]
            sz_0 = sz[idx_zx]
            if r_pos:
                pos = mx_0 > y
                out = np.ones(idx_zx.size, dtype=np.float64)
                if np.any(pos):
                    out[pos] = ndtr((mz_0[pos] - np.log((mx_0[pos] - y) / r_abs)) / sz_0[pos])
            else:
                pos = mx_0 < y
                out = np.zeros(idx_zx.size, dtype=np.float64)
                if np.any(pos):
                    out[pos] = ndtr((np.log((y - mx_0[pos]) / r_abs) - mz_0[pos]) / sz_0[pos])
            acc += float(np.dot(w[idx_zx], out))
        for m_i in idx_col.tolist():
            sgn = 1.0 if float(cxz_safe[m_i]) >= 0.0 else -1.0
            acc += float(w[m_i]) * _exact_1d_concave_lognormal_cdf(
                y,
                float(mx[m_i]),
                sgn * float(sx[m_i]),
                r,
                float(mz[m_i]),
                float(sz[m_i]),
            )
        return acc

    has_grid_comps = idx_cx.size > 0 or idx_cz.size > 0

    def _make_cdf_fn(g_idx: int):
        u_g, w_u = _NORM_GRIDS[g_idx]
        if idx_cx.size > 0:
            w_cx = (w[idx_cx, None] * w_u[None, :]).ravel()
            x_cx = (mx[idx_cx, None] + sx[idx_cx, None] * u_g[None, :]).ravel()
            mu_zx_cx = (mz[idx_cx, None] + (gamma[idx_cx] * sx[idx_cx])[:, None] * u_g[None, :]).ravel()
            s_zx_cx = np.broadcast_to(s_zx[idx_cx, None], (idx_cx.size, u_g.size)).ravel()
            keep_x = w_cx > 1e-15
            if np.any(keep_x):
                w_cx = w_cx[keep_x]
                x_cx = x_cx[keep_x]
                mu_zx_cx = mu_zx_cx[keep_x]
                s_zx_cx = s_zx_cx[keep_x]
        else:
            w_cx = x_cx = mu_zx_cx = s_zx_cx = np.empty(0, dtype=np.float64)

        if idx_cz.size > 0:
            w_cz = (w[idx_cz, None] * w_u[None, :]).ravel()
            z_cz = mz[idx_cz, None] + sz[idx_cz, None] * u_g[None, :]
            m_cz = (
                mx[idx_cz, None]
                + b[idx_cz, None] * u_g[None, :]
                - r * np.exp(np.minimum(z_cz, 50.0))
            ).ravel()
            s_cz = np.broadcast_to(
                np.maximum(s_xz[idx_cz], 1e-12)[:, None], z_cz.shape
            ).ravel()
            keep_z = w_cz > 1e-15
            if np.any(keep_z):
                w_cz = w_cz[keep_z]
                m_cz = m_cz[keep_z]
                s_cz = s_cz[keep_z]
        else:
            w_cz = m_cz = s_cz = np.empty(0, dtype=np.float64)

        def _cdf(y: float) -> float:
            acc = _cdf_exact_part(y)
            if w_cx.size > 0:
                if r_pos:
                    pos = x_cx > y
                    out = np.ones(w_cx.size, dtype=np.float64)
                    if np.any(pos):
                        out[pos] = ndtr((mu_zx_cx[pos] - np.log((x_cx[pos] - y) / r_abs)) / s_zx_cx[pos])
                else:
                    pos = x_cx < y
                    out = np.zeros(w_cx.size, dtype=np.float64)
                    if np.any(pos):
                        out[pos] = ndtr((np.log((y - x_cx[pos]) / r_abs) - mu_zx_cx[pos]) / s_zx_cx[pos])
                acc += float(np.dot(w_cx, out))
            if w_cz.size > 0:
                acc += float(np.dot(w_cz, ndtr((y - m_cz) / s_cz)))
            return acc

        return _cdf

    probs = (0.05, 0.50, 0.95)
    lo_init = mu_bar - 8.0 * sd_bar
    hi_init = mu_bar + 8.0 * sd_bar
    qs: list[float] = [mu_bar, mu_bar, mu_bar]

    for g_idx in range(len(_NORM_GRIDS)):
        cdf_cur = _make_cdf_fn(g_idx) if has_grid_comps else _cdf_exact_part
        solved: list[float] = []
        for p in probs:
            lo = lo_init
            hi = hi_init
            span = max(hi - lo, sd_bar, 1e-6)
            for _ in range(16):
                if cdf_cur(lo) <= p:
                    break
                lo -= span
                span *= 2.0
            span = max(hi - lo, sd_bar, 1e-6)
            for _ in range(16):
                if cdf_cur(hi) >= p:
                    break
                hi += span
                span *= 2.0
            if cdf_cur(lo) >= p:
                solved.append(lo)
            elif cdf_cur(hi) <= p:
                solved.append(hi)
            else:
                solved.append(
                    float(
                        brentq(
                            lambda x, p_tgt=p, _cdf=cdf_cur: _cdf(x) - p_tgt,
                            lo,
                            hi,
                            xtol=1e-11,
                            rtol=1e-11,
                        )
                    )
                )
        qs = solved
        if not has_grid_comps or g_idx == len(_NORM_GRIDS) - 1:
            break
        cdf_next = _make_cdf_fn(g_idx + 1)
        if max(abs(cdf_next(q_val) - p) for q_val, p in zip(qs, probs)) <= 1e-7:
            break

    return ScalarMixtureMoments(
        mean=mu_bar,
        sd=sd_bar,
        q05=qs[0],
        q50=qs[1],
        q95=qs[2],
        third_central_moment=m3_bar,
        skewness=skew,
    )


def _discrete_trapezoidal_scalar_moments(
    nodes: np.ndarray,
    weights: np.ndarray,
    log_density_unnorm: np.ndarray,
) -> ScalarMixtureMoments:
    """Exact moments and piecewise-linear trapezoidal CDF quantiles for `bg_fix_frac`."""
    f = np.asarray(nodes, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(np.sum(w))
    mu_bar = float(np.dot(w, f))
    df = f - mu_bar
    var_bar = max(float(np.dot(w, df * df)), 1e-18)
    sd_bar = math.sqrt(var_bar)
    m3 = float(np.dot(w, df * df * df))
    skew = m3 / (sd_bar**3) if sd_bar > 1e-12 else 0.0

    finite = np.isfinite(log_density_unnorm)
    if np.count_nonzero(finite) >= 2:
        ml = float(np.max(log_density_unnorm[finite]))
        p_raw = np.where(finite, np.exp(np.clip(log_density_unnorm - ml, -700.0, 0.0)), 0.0)
        seg_dx = np.diff(f)
        seg_area = 0.5 * (p_raw[:-1] + p_raw[1:]) * seg_dx
        tot_area = float(np.sum(seg_area))
    else:
        tot_area = 0.0

    qs: list[float] = []
    if tot_area > 1e-30:
        cum = np.concatenate([[0.0], np.cumsum(seg_area) / tot_area])
        for p in (0.05, 0.50, 0.95):
            idx = int(np.searchsorted(cum, p, side="right")) - 1
            idx = max(0, min(idx, f.size - 2))
            c0 = float(cum[idx])
            c1 = float(cum[idx + 1])
            if c1 <= c0 + 1e-18:
                qs.append(float(f[idx]))
            else:
                frac = (p - c0) / (c1 - c0)
                qs.append(float(f[idx] + frac * (f[idx + 1] - f[idx])))
    else:
        cum = np.cumsum(w)
        for p in (0.05, 0.50, 0.95):
            idx = int(np.searchsorted(cum, p, side="left"))
            idx = max(0, min(idx, f.size - 1))
            qs.append(float(f[idx]))

    return ScalarMixtureMoments(
        mean=mu_bar,
        sd=sd_bar,
        q05=qs[0],
        q50=qs[1],
        q95=qs[2],
        third_central_moment=m3,
        skewness=skew,
    )


def _run_1d_quadrature_from_stats(
    *,
    stats: _BilinearQuadStats,
    theta_lin: np.ndarray,
    cov_laplace: np.ndarray,
    prior: PriorSpec,
    grid_profile: QuadratureGridProfile = "online",
    compute_mixture_summary: bool = False,
    t_screen_ref_k: float | None = None,
    return_mixture_components: bool = False,
    _components_out: list[QuadratureMixtureComponents] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, QuadratureMixtureSummary | None]:
    """Compute exact 1D-quadrature marginalized `(theta_marg, cov_marg, R_marg, applied, summary)`."""
    dim = prior.dim
    n_knots = prior.n_knots
    b0_idx = n_knots + IDX_B0
    f_idx = n_knots + IDX_BG_FIX_FRAC
    rad_idx = n_knots + IDX_LN_RAD
    if (
        not (math.isfinite(float(stats.g2)) and float(stats.g2) > 1e-12)
        or not (math.isfinite(float(stats.g_r0)) and math.isfinite(float(stats.r0_r0)))
        or not (
            np.all(np.isfinite(stats.H_full))
            and np.all(np.isfinite(stats.v_ag_full))
            and np.all(np.isfinite(stats.b_full))
        )
        or not (np.all(np.isfinite(theta_lin)) and np.all(np.isfinite(cov_laplace)))
    ):
        return theta_lin.copy(), cov_laplace.copy(), np.zeros((dim, dim)), False, None

    eta_idx = np.array([k for k in range(dim) if k != f_idx], dtype=int)
    b0_loc = int(np.nonzero(eta_idx == b0_idx)[0][0])
    rad_loc = int(np.nonzero(eta_idx == rad_idx)[0][0])
    n_eta = int(eta_idx.size)
    eye_eta = np.eye(n_eta, dtype=np.float64)

    P0 = 0.5 * (stats.H_full[np.ix_(eta_idx, eta_idx)] + stats.H_full[np.ix_(eta_idx, eta_idx)].T)
    v_ag = stats.v_ag_full[eta_idx]
    at_r0 = stats.b_full[eta_idx]
    at_af = stats.H_full[eta_idx, f_idx]
    g_af = float(stats.v_ag_full[f_idx])
    r0_af = float(stats.b_full[f_idx])
    af_af = float(stats.H_full[f_idx, f_idx])
    g2 = float(stats.g2)
    g_r0 = float(stats.g_r0)
    r0_r0 = float(stats.r0_r0)

    b0_hat = float(theta_lin[b0_idx])
    f_hat_raw = float(theta_lin[f_idx])
    f_hat_eff = float(np.clip(f_hat_raw, 0.05, 0.95))
    df_hat = 1.0 if 0.05 < f_hat_raw < 0.95 else 0.0

    f_pr_mu = float(prior.mean[f_idx])
    f_pr_sd = math.sqrt(max(float(prior.cov[f_idx, f_idx]), 1e-12))
    raw_f_lap_var = float(cov_laplace[f_idx, f_idx])
    if not (math.isfinite(raw_f_lap_var) and raw_f_lap_var > 0.0):
        return theta_lin.copy(), cov_laplace.copy(), np.zeros((dim, dim)), False, None
    f_lap_var = max(raw_f_lap_var, 1e-18)
    f_lap_sd = math.sqrt(f_lap_var)

    f_nodes, has_clips = _build_quadrature_nodes(
        f_pr_mu=f_pr_mu,
        f_pr_sd=f_pr_sd,
        f_hat_raw=f_hat_raw,
        f_lap_sd=f_lap_sd,
        grid_profile=grid_profile,
    )
    n_q = f_nodes.size
    trapz_w = np.empty(n_q, dtype=np.float64)
    if n_q >= 3:
        trapz_w[0] = 0.5 * (f_nodes[1] - f_nodes[0])
        trapz_w[1:-1] = 0.5 * (f_nodes[2:] - f_nodes[:-2])
        trapz_w[-1] = 0.5 * (f_nodes[-1] - f_nodes[-2])
    else:
        trapz_w[:] = 1.0

    log_dens_arr = np.full(n_q, -np.inf, dtype=np.float64)
    log_w_arr = np.full(n_q, -np.inf, dtype=np.float64)
    mu_mat = np.zeros((dim, n_q), dtype=np.float64)
    cov_eta_batch: np.ndarray | None = None
    cov_eta_list: list[np.ndarray | None] = [None] * n_q

    df_arr = f_nodes - f_hat_raw
    fe_arr = np.clip(f_nodes, 0.05, 0.95)
    dfe_arr = fe_arr - f_hat_eff
    c_off_arr = b0_hat * (dfe_arr - df_hat * df_arr)

    P_batch = np.broadcast_to(P0, (n_q, n_eta, n_eta)).copy()
    P_batch[:, :, b0_loc] += dfe_arr[:, None] * v_ag[None, :]
    P_batch[:, b0_loc, :] += dfe_arr[:, None] * v_ag[None, :]
    P_batch[:, b0_loc, b0_loc] += (dfe_arr * dfe_arr) * g2
    P_batch = 0.5 * (P_batch + np.swapaxes(P_batch, 1, 2))
    P_batch += 1e-12 * eye_eta[None, :, :]

    b_batch = at_r0[None, :] - df_arr[:, None] * at_af[None, :] - c_off_arr[:, None] * v_ag[None, :]
    b_batch[:, b0_loc] += dfe_arr * (g_r0 - df_arr * g_af - c_off_arr * g2)
    r_norm2_arr = (
        r0_r0
        + (df_arr * df_arr) * af_af
        + (c_off_arr * c_off_arr) * g2
        - 2.0 * df_arr * r0_af
        - 2.0 * c_off_arr * g_r0
        + 2.0 * df_arr * c_off_arr * g_af
    )

    batched_ok = False
    try:
        L_batch = np.linalg.cholesky(P_batch)
        eye_b = np.broadcast_to(eye_eta, (n_q, n_eta, n_eta))
        L_inv = np.linalg.solve(L_batch, eye_b)
        cov_eta_batch = np.matmul(np.swapaxes(L_inv, 1, 2), L_inv)
        cov_eta_batch = 0.5 * (cov_eta_batch + np.swapaxes(cov_eta_batch, 1, 2))
        y_tmp = np.linalg.solve(L_batch, b_batch[:, :, None])[:, :, 0]
        d_eta_batch = np.linalg.solve(np.swapaxes(L_batch, 1, 2), y_tmp[:, :, None])[:, :, 0]
        quad_arr = np.maximum(r_norm2_arr - np.einsum("qi,qi->q", b_batch, d_eta_batch), 0.0)
        logdet_arr = 2.0 * np.sum(
            np.log(np.maximum(np.diagonal(L_batch, axis1=1, axis2=2), 1e-30)), axis=1
        )
        log_dens_arr = -0.5 * quad_arr - 0.5 * logdet_arr
        log_w_arr = log_dens_arr + np.log(np.maximum(trapz_w, 1e-300))
        mu_mat[eta_idx, :] = theta_lin[eta_idx, None] + d_eta_batch.T
        mu_mat[f_idx, :] = f_nodes
        batched_ok = True
    except np.linalg.LinAlgError:
        batched_ok = False

    if not batched_ok:
        for q_i in range(n_q):
            try:
                c_k = cho_factor(P_batch[q_i], lower=True)
                d_eta_k = cho_solve(c_k, b_batch[q_i])
                cov_eta_k = cho_solve(c_k, eye_eta)
                cov_eta_k = 0.5 * (cov_eta_k + cov_eta_k.T)
            except np.linalg.LinAlgError:
                continue
            quad_k = max(float(r_norm2_arr[q_i]) - float(np.dot(b_batch[q_i], d_eta_k)), 0.0)
            logdet_k = 2.0 * float(np.sum(np.log(np.maximum(np.diag(c_k[0]), 1e-30))))
            ld = -0.5 * quad_k - 0.5 * logdet_k
            log_dens_arr[q_i] = ld
            log_w_arr[q_i] = ld + math.log(max(float(trapz_w[q_i]), 1e-300))
            mu_mat[eta_idx, q_i] = theta_lin[eta_idx] + d_eta_k
            mu_mat[f_idx, q_i] = float(f_nodes[q_i])
            cov_eta_list[q_i] = cov_eta_k

    max_lw = float(np.max(log_w_arr))
    if not math.isfinite(max_lw):
        return theta_lin.copy(), cov_laplace.copy(), np.zeros((dim, dim)), False, None
    w_norm = np.exp(log_w_arr - max_lw)
    w_sum = float(np.sum(w_norm))
    if not math.isfinite(w_sum) or w_sum <= 1e-30:
        return theta_lin.copy(), cov_laplace.copy(), np.zeros((dim, dim)), False, None
    w_norm /= w_sum
    ess_q = 1.0 / max(float(np.dot(w_norm, w_norm)), 1e-30)
    f_marg_mean = float(np.dot(w_norm, f_nodes))
    f_marg_var = float(np.dot(w_norm, (f_nodes - f_marg_mean) ** 2))
    if (
        not math.isfinite(ess_q)
        or not math.isfinite(f_marg_var)
        or ess_q < 3.0
        or f_marg_var < 0.25 * f_lap_var
    ):
        return theta_lin.copy(), cov_laplace.copy(), np.zeros((dim, dim)), False, None

    theta_marg = mu_mat @ w_norm
    diff_m = mu_mat - theta_marg[:, None]
    cov_between = (diff_m * w_norm[None, :]) @ diff_m.T
    if batched_ok and cov_eta_batch is not None:
        cov_within = np.tensordot(w_norm, cov_eta_batch, axes=(0, 0))
    else:
        cov_within = np.zeros((n_eta, n_eta), dtype=np.float64)
        for q_i in range(n_q):
            wk = float(w_norm[q_i])
            ck = cov_eta_list[q_i]
            if wk > 1e-15 and ck is not None:
                cov_within += wk * ck
    cov_marg = cov_between.copy()
    cov_marg[np.ix_(eta_idx, eta_idx)] += cov_within
    cov_marg = 0.5 * (cov_marg + cov_marg.T)
    if not (np.all(np.isfinite(theta_marg)) and np.all(np.isfinite(cov_marg))):
        return theta_lin.copy(), cov_laplace.copy(), np.zeros((dim, dim)), False, None
    try:
        c_m = cho_factor(cov_marg + 1e-12 * np.eye(dim), lower=True)
        inv_l_m = solve_triangular(c_m[0], np.eye(dim), lower=True)
        _, r_m = np.linalg.qr(inv_l_m, mode="reduced")
        r_m = np.where(np.diag(r_m) >= 0.0, 1.0, -1.0)[:, None] * r_m
    except np.linalg.LinAlgError:
        return theta_lin.copy(), cov_laplace.copy(), np.zeros((dim, dim)), False, None

    _clip_physical_theta(theta_marg, n_knots)

    components: QuadratureMixtureComponents | None = None
    if return_mixture_components:
        if batched_ok and cov_eta_batch is not None:
            cov_eta_packed = cov_eta_batch.copy()
        else:
            fallback_cov = cov_laplace[np.ix_(eta_idx, eta_idx)].copy()
            cov_eta_packed = np.stack(
                [
                    (ck.copy() if ck is not None else fallback_cov.copy())
                    for ck in cov_eta_list
                ],
                axis=0,
            )
        p0_snap = P0.copy()
        v_ag_snap = v_ag.copy()
        at_r0_snap = at_r0.copy()
        at_af_snap = at_af.copy()
        theta_lin_eta_snap = theta_lin[eta_idx].copy()
        eye_eta_snap = eye_eta.copy()

        def _cond_eta_eval(f_val: float) -> tuple[np.ndarray, np.ndarray]:
            df_v = float(f_val) - f_hat_raw
            fe_v = float(np.clip(f_val, 0.05, 0.95))
            dfe_v = fe_v - f_hat_eff
            c_off_v = b0_hat * (dfe_v - df_hat * df_v)
            p_f = p0_snap.copy()
            p_f[:, b0_loc] += dfe_v * v_ag_snap
            p_f[b0_loc, :] += dfe_v * v_ag_snap
            p_f[b0_loc, b0_loc] += (dfe_v * dfe_v) * g2
            p_f = 0.5 * (p_f + p_f.T) + 1e-12 * eye_eta_snap
            b_f = at_r0_snap - df_v * at_af_snap - c_off_v * v_ag_snap
            b_f[b0_loc] += dfe_v * (g_r0 - df_v * g_af - c_off_v * g2)
            cf_f = cho_factor(p_f, lower=True)
            d_eta_f = cho_solve(cf_f, b_f)
            cov_eta_f = cho_solve(cf_f, eye_eta_snap)
            cov_eta_f = 0.5 * (cov_eta_f + cov_eta_f.T)
            return theta_lin_eta_snap + d_eta_f, cov_eta_f

        components = QuadratureMixtureComponents(
            grid_profile=str(grid_profile),
            f_nodes=f_nodes.copy(),
            w_norm=w_norm.copy(),
            log_dens_arr=log_dens_arr.copy(),
            mu_mat=mu_mat.copy(),
            cov_eta_batch=cov_eta_packed,
            eta_idx=eta_idx.copy(),
            f_idx=int(f_idx),
            b0_idx=int(b0_idx),
            b0_loc=int(b0_loc),
            ess_q=float(ess_q),
            includes_clip_knots=bool(has_clips),
            _cond_eval_fn=_cond_eta_eval,
        )
        if _components_out is not None:
            _components_out.append(components)

    summary: QuadratureMixtureSummary | None = None
    if compute_mixture_summary:
        def _get_cov_eta(qi: int) -> np.ndarray | None:
            return cov_eta_batch[qi] if (batched_ok and cov_eta_batch is not None) else cov_eta_list[qi]

        if batched_ok and cov_eta_batch is not None:
            b0_vars = cov_eta_batch[:, b0_loc, b0_loc]
        else:
            b0_vars = np.array(
                [
                    float(cov_eta_list[i][b0_loc, b0_loc]) if cov_eta_list[i] is not None else 1e-12
                    for i in range(n_q)
                ],
                dtype=np.float64,
            )
        b0_mom = _gaussian_mixture_scalar_moments(w_norm, mu_mat[b0_idx, :], b0_vars)
        f_mom = _discrete_trapezoidal_scalar_moments(f_nodes, w_norm, log_dens_arr)

        q2_moms: list[ScalarMixtureMoments] = []
        for k in range(n_knots):
            if batched_ok and cov_eta_batch is not None:
                qk_vars = cov_eta_batch[:, k, k]
            else:
                qk_vars = np.array(
                    [
                        float(cov_eta_list[i][k, k]) if cov_eta_list[i] is not None else 1e-12
                        for i in range(n_q)
                    ],
                    dtype=np.float64,
                )
            q2_moms.append(_gaussian_mixture_scalar_moments(w_norm, mu_mat[k, :], qk_vars))

        nref_moms: tuple[ScalarMixtureMoments, ...] | None = None
        if t_screen_ref_k is not None and math.isfinite(t_screen_ref_k):
            t_scr = float(t_screen_ref_k)
            mu_z_arr = mu_mat[rad_idx, :]
            if batched_ok and cov_eta_batch is not None:
                var_z_arr = np.maximum(cov_eta_batch[:, rad_loc, rad_loc], 0.0)
                var_b0_arr = np.maximum(cov_eta_batch[:, b0_loc, b0_loc], 0.0)
                cov_b0_z_arr = cov_eta_batch[:, b0_loc, rad_loc]
            else:
                var_z_arr = np.array(
                    [
                        max(float(ck[rad_loc, rad_loc]), 0.0)
                        if (ck := _get_cov_eta(i)) is not None
                        else 0.0
                        for i in range(n_q)
                    ],
                    dtype=np.float64,
                )
                var_b0_arr = np.array(
                    [
                        max(float(ck[b0_loc, b0_loc]), 0.0)
                        if (ck := _get_cov_eta(i)) is not None
                        else 1e-12
                        for i in range(n_q)
                    ],
                    dtype=np.float64,
                )
                cov_b0_z_arr = np.array(
                    [
                        float(ck[b0_loc, rad_loc])
                        if (ck := _get_cov_eta(i)) is not None
                        else 0.0
                        for i in range(n_q)
                    ],
                    dtype=np.float64,
                )
            nref_list: list[ScalarMixtureMoments] = []
            for k in range(n_knots):
                tk = float(prior.t_grid_k[k])
                rad_coeff = SIGMA_SB * (t_scr**4 - tk**4)
                mu_x_arr = mu_mat[k, :] - mu_mat[b0_idx, :]
                if batched_ok and cov_eta_batch is not None:
                    var_x_arr = np.maximum(
                        cov_eta_batch[:, k, k] + var_b0_arr - 2.0 * cov_eta_batch[:, k, b0_loc],
                        0.0,
                    )
                    cov_xz_arr = cov_eta_batch[:, k, rad_loc] - cov_b0_z_arr
                else:
                    var_x_arr = np.empty(n_q, dtype=np.float64)
                    cov_xz_arr = np.empty(n_q, dtype=np.float64)
                    for q_i in range(n_q):
                        ck = _get_cov_eta(q_i)
                        if ck is not None:
                            var_x_arr[q_i] = max(
                                float(ck[k, k] + var_b0_arr[q_i] - 2.0 * ck[k, b0_loc]),
                                0.0,
                            )
                            cov_xz_arr[q_i] = float(ck[k, rad_loc] - cov_b0_z_arr[q_i])
                        else:
                            var_x_arr[q_i] = 1e-12
                            cov_xz_arr[q_i] = 0.0
                nref_list.append(
                    _bivariate_lognormal_nref_moments(
                        w_norm,
                        mu_x_arr,
                        var_x_arr,
                        mu_z_arr,
                        var_z_arr,
                        cov_xz_arr,
                        rad_coeff,
                    )
                )
            nref_moms = tuple(nref_list)

        summary = QuadratureMixtureSummary(
            grid_profile=grid_profile,
            n_quad_nodes=int(n_q),
            ess_q=float(ess_q),
            includes_clip_knots=bool(has_clips),
            b0=b0_mom,
            bg_fix_frac=f_mom,
            q2_knots=tuple(q2_moms),
            n_ref_knots=nref_moms,
            t_screen_ref_k=float(t_screen_ref_k) if t_screen_ref_k is not None else None,
            components=components,
        )

    return theta_marg, cov_marg, r_m, True, summary


def _cov_from_r(R_mat: np.ndarray) -> np.ndarray:
    """Compute strictly symmetric positive-definite covariance (R^T R)^{-1} from upper R."""
    dim = R_mat.shape[0]
    inv_r = solve_triangular(R_mat, np.eye(dim, dtype=np.float64), lower=False)
    cov = inv_r @ inv_r.T
    return 0.5 * (cov + cov.T)


def _inflated_spd_cov(
    raw_cov: np.ndarray,
    prior: PriorSpec,
    visited_mask: tuple[bool, ...],
    inflation_factor: float,
    discrepancy_sd_w: float,
) -> np.ndarray:
    """Compute strictly symmetric positive-definite inflated covariance via likelihood tempering."""
    if inflation_factor <= 1.0 + 1e-12 and discrepancy_sd_w <= 0.0:
        return 0.5 * (raw_cov + raw_cov.T)

    dim = prior.dim
    infl = max(float(inflation_factor), 1.0)
    if infl > 1.0 + 1e-12:
        h_prior = prior.R_prior.T @ prior.R_prior
        h_prior = 0.5 * (h_prior + h_prior.T)
        c_raw = cho_factor(0.5 * (raw_cov + raw_cov.T) + 1e-12 * np.eye(dim), lower=True)
        h_raw = cho_solve(c_raw, np.eye(dim, dtype=np.float64))
        h_data = 0.5 * ((h_raw - h_prior) + (h_raw - h_prior).T)
        eigvals, eigvecs = np.linalg.eigh(h_data)
        h_data_psd = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
        h_eff = h_prior + (1.0 / infl) * h_data_psd
        h_eff = 0.5 * (h_eff + h_eff.T)
        c_eff = cho_factor(h_eff, lower=True)
        cov_eff = cho_solve(c_eff, np.eye(dim, dtype=np.float64))
        cov_eff = 0.5 * (cov_eff + cov_eff.T)
    else:
        cov_eff = 0.5 * (raw_cov + raw_cov.T).copy()

    if discrepancy_sd_w > 0.0:
        cov_eff = cov_eff.copy()
        disc_var = float(discrepancy_sd_w) ** 2
        for i in range(prior.n_knots):
            if visited_mask[i]:
                add_var = min(disc_var, float(prior.cov[i, i]))
                cov_eff[i, i] += add_var
    return 0.5 * (cov_eff + cov_eff.T)


def _compute_visited_mask(
    t_grid_k: Sequence[float],
    windows: Sequence[WindowSummary],
    t2_samples_k: Sequence[float],
    target_resolution_k: float,
) -> tuple[bool, ...]:
    """Strict non-extrapolated physical & local `in_q2_domain`-window support mask.

    Enforces:
      1. Zero exterior cold/warm extrapolation: `t_obs_min <= tk + 1e-9` and
         `t_obs_max >= tk - 1e-9`.
      2. Strictly local `in_q2_domain` basis support: sums `max(w.phi_bar[i], 0)` ONLY over
         `in_q2_domain` windows overlapping the knot's adjacent interval `[left_bound, right_bound]`.
      3. Requires a local `in_q2_domain` window within `tol = max(0.05, min(0.5*res, 0.75*local_half_gap))`
         of `tk` (with bounded span `<= max(2.5*res, 10.0, 0.5*min(left_gap, right_gap))`).
    """
    n = len(t_grid_k)
    if not windows or not t2_samples_k:
        return tuple(False for _ in range(n))

    t_arr = np.asarray(t2_samples_k, dtype=np.float64)
    finite_t = t_arr[np.isfinite(t_arr)]
    if finite_t.size == 0:
        return tuple(False for _ in range(n))
    t_obs_min = float(np.min(finite_t))
    t_obs_max = float(np.max(finite_t))

    grid = np.asarray(t_grid_k, dtype=np.float64)
    dom_wins = [w for w in windows if w.in_q2_domain]
    if not dom_wins:
        return tuple(False for _ in range(n))

    visited = [False] * n
    max_span = max(2.5 * float(target_resolution_k), 10.0)

    for i, tk_val in enumerate(grid):
        tk = float(tk_val)
        if t_obs_min > tk + 1e-9 or t_obs_max < tk - 1e-9:
            continue

        if n == 1:
            left_gap = max(float(target_resolution_k), 1.0)
            right_gap = left_gap
            left_bound = tk - left_gap
            right_bound = tk + right_gap
        else:
            left_gap = float(tk - grid[i - 1]) if i > 0 else float(grid[1] - grid[0])
            right_gap = float(grid[i + 1] - tk) if i + 1 < n else float(grid[-1] - grid[-2])
            left_bound = float(grid[i - 1]) if i > 0 else tk
            right_bound = float(grid[i + 1]) if i + 1 < n else tk
        local_half_gap = 0.5 * min(left_gap, right_gap)
        knot_max_span = max(max_span, 0.5 * min(left_gap, right_gap))
        tol = max(0.05, min(0.5 * float(target_resolution_k), 0.75 * local_half_gap))

        local_basis_support = 0.0
        has_local_window_near = False
        for w in dom_wins:
            t_start = float(w.t2_start_k)
            t_end = float(w.t2_end_k)
            t_mid = float(getattr(w, "t2_mid_k", 0.5 * (t_start + t_end)))
            w_lo = min(t_start, t_end, t_mid)
            w_hi = max(t_start, t_end, t_mid)
            if w_hi < left_bound - 1e-9 or w_lo > right_bound + 1e-9:
                continue
            local_basis_support += max(float(w.phi_bar[i]), 0.0)
            if (w_hi - w_lo) <= knot_max_span:
                if (w_lo - tol) <= tk <= (w_hi + tol):
                    has_local_window_near = True
            elif w_lo <= tk <= w_hi and abs(t_mid - tk) <= tol:
                has_local_window_near = True

        if has_local_window_near and local_basis_support >= 0.15:
            visited[i] = True
    return tuple(visited)


def _evaluate_miscalibration(
    whitened_resids: np.ndarray,
    raw_resids_w: np.ndarray,
    var_totals_w2: np.ndarray,
    n_obs: int,
    rolling_nis: float,
) -> tuple[float, bool, bool, float, float]:
    """Compute NIS chi-square, miscalibration flag, covariance inflation & discrepancy SD."""
    if n_obs < 3 or whitened_resids.size == 0:
        return max(rolling_nis, 0.0), False, False, 1.0, 0.0

    reduced_chi2 = float(np.mean(whitened_resids**2))
    nis_chi2 = max(reduced_chi2, rolling_nis) if n_obs >= 4 else reduced_chi2

    threshold = max(2.2, 1.0 + 3.0 * math.sqrt(2.0 / max(float(n_obs), 4.0)))
    if nis_chi2 <= threshold:
        return nis_chi2, False, False, 1.0, 0.0

    inflation = max(1.0, nis_chi2)
    rms_resid_sq = float(np.mean(raw_resids_w**2)) if raw_resids_w.size > 0 else 0.0
    mean_noise_var = float(np.mean(var_totals_w2)) if var_totals_w2.size > 0 else 0.0
    excess_var = max(0.0, rms_resid_sq - mean_noise_var)
    discrepancy_sd = math.sqrt(excess_var)
    return nis_chi2, True, True, inflation, discrepancy_sd


def _schur_conditional_sd_gain_mw(
    cov_eff: np.ndarray,
    n_knots: int,
    group_indices: Sequence[int],
    visited_mask: tuple[bool, ...],
) -> float:
    """Exact Schur conditional SD reduction [mW]: sqrt(Sigma_QQ) - sqrt(Sigma_QQ - D_g).

    Uses eigendecomposition with explicit numerical rank check for `pinv(Sigma_gg)`.
    NOTE: Conditional SD gains across correlated groups overlap and are NOT additive!
    """
    if not group_indices:
        return 0.0
    g_idx = [n_knots + j for j in group_indices]
    sigma_gg = cov_eff[np.ix_(g_idx, g_idx)]
    sigma_gg = 0.5 * (sigma_gg + sigma_gg.T)
    eigvals, eigvecs = np.linalg.eigh(sigma_gg)
    max_ev = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if max_ev <= 1e-18:
        return 0.0
    rank_tol = 1e-12 * max_ev
    inv_eigs = np.where(eigvals > rank_tol, 1.0 / np.maximum(eigvals, rank_tol), 0.0)
    pinv_gg = (eigvecs * inv_eigs) @ eigvecs.T

    sigma_qg = cov_eff[:n_knots, g_idx]
    # Diagonal of D_g = Sigma_Qg @ pinv(Sigma_gg) @ Sigma_gQ
    d_diag = np.einsum("ij,jk,ik->i", sigma_qg, pinv_gg, sigma_qg)
    q_var = np.maximum(np.diag(cov_eff[:n_knots, :n_knots]), 1e-16)
    d_diag = np.clip(d_diag, 0.0, q_var)
    sd_before = np.sqrt(q_var)
    sd_after = np.sqrt(np.maximum(q_var - d_diag, 0.0))
    gains_w = sd_before - sd_after

    vis_idx = [i for i, v in enumerate(visited_mask) if v]
    if vis_idx:
        return float(1000.0 * np.mean(gains_w[vis_idx]))
    return float(1000.0 * np.mean(gains_w))


def _top_posterior_correlations(
    cov_eff: np.ndarray,
    prior: PriorSpec,
    max_pairs: int = 8,
) -> tuple[tuple[str, str, float], ...]:
    """Extract top |corr| pairs across assembly-assembly and Q2-assembly blocks."""
    n = prior.n_knots
    dim = prior.dim
    sd = np.sqrt(np.maximum(np.diag(cov_eff), 1e-16))
    corr = cov_eff / np.outer(sd, sd)
    labels = [f"Q2({tk:g}K)" for tk in prior.t_grid_k] + list(ASSEMBLY_PARAM_NAMES)

    pairs: list[tuple[str, str, float]] = []
    # Assembly-assembly pairs and strongest Q2-assembly cross-correlations
    for i in range(dim):
        for j in range(max(i + 1, n), dim):
            c_ij = float(np.clip(corr[i, j], -1.0, 1.0))
            if abs(c_ij) >= 0.05:
                pairs.append((labels[i], labels[j], c_ij))
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    return tuple(pairs[:max_pairs])


def _make_belief_snapshot(
    now_s: float,
    unique_conversions: int,
    prior: PriorSpec,
    theta: np.ndarray,
    raw_cov: np.ndarray,
    visited_mask: tuple[bool, ...],
    nis_chi2: float,
    miscalibration_flag: bool,
    covariance_inflated: bool,
    inflation_factor: float,
    discrepancy_sd_w: float,
    relin_count: int,
    last_map_relin_s: float,
    latest_window: WindowSummary | None,
    *,
    latest_q01_bar_w: float | None = None,
) -> BeliefSnapshot:
    """Build immutable BeliefSnapshot with full prior-vs-posterior assembly & Schur summary."""
    n = prior.n_knots
    cov_eff = _inflated_spd_cov(
        raw_cov=raw_cov,
        prior=prior,
        visited_mask=visited_mask,
        inflation_factor=inflation_factor,
        discrepancy_sd_w=discrepancy_sd_w,
    )

    q2_mean = tuple(float(x) for x in theta[:n])
    raw_q2_sd = np.sqrt(np.maximum(np.diag(cov_eff[:n, :n]), 1e-16))
    # Strict unvisited rule: unvisited knots keep at least full prior SD
    q2_sd = tuple(
        float(raw_q2_sd[i]) if visited_mask[i] else float(max(raw_q2_sd[i], prior.q2_prior_sd[i]))
        for i in range(n)
    )

    bg_mean = float(theta[n + IDX_B0])
    bg_sd = float(math.sqrt(max(cov_eff[n + IDX_B0, n + IDX_B0], 1e-16)))

    # Distinct physical targets: N = Q2 - B0 - epsA*R (gauge-invariant) vs q_c (contact flow)
    if latest_window is not None:
        phi = latest_window.phi_bar
        ln_rad = float(np.clip(theta[n + IDX_LN_RAD], -14.0, 0.0))
        eps_a = math.exp(ln_rad)
        q_rad = eps_a * latest_window.rad_drive_w_per_m2
        raw_fbg = float(theta[n + IDX_BG_FIX_FRAC])
        f_bg = float(np.clip(raw_fbg, 0.05, 0.95))
        df_bg = 1.0 if 0.05 < raw_fbg < 0.95 else 0.0
        g_p = math.exp(float(np.clip(theta[n + IDX_LN_POWER_GAIN], -0.10, 0.10)))
        m_s2 = max(float(theta[n + IDX_STAGE2_MASS]), 0.02)
        s_cp = max(float(theta[n + IDX_CP_SCALE]), 0.25)
        c_s2_nom = (
            latest_window.nominal_stage2_mass_cu_kg * latest_window.c_s2_cu_per_kg_j_per_k
            + latest_window.c_s2_ss_nom_j_per_k
        )
        kappa_s2 = (
            m_s2 * latest_window.c_s2_cu_per_kg_j_per_k
            + s_cp * latest_window.c_s2_ss_nom_j_per_k
        ) / max(c_s2_nom, 1e-6)

        if latest_window.in_q2_domain:
            g_net = np.zeros(prior.dim, dtype=np.float64)
            g_net[:n] = phi
            g_net[n + IDX_B0] = -1.0
            g_net[n + IDX_LN_RAD] = -q_rad
            net_mean = float(np.dot(phi, theta[:n]) - bg_mean - q_rad)
            net_var = float(g_net @ (cov_eff @ g_net)) + discrepancy_sd_w**2
            net_sd = math.sqrt(max(net_var, 1e-16))
        else:
            # Below Q2 spline domain (e.g. settled ~2.9 K): compute empirical window enthalpy
            # balance directly instead of clamping onto Q2(4.5 K) - B0!
            p_in_eff = (
                float(latest_q01_bar_w)
                if (latest_window.has_fixture_sensor and latest_q01_bar_w is not None)
                else g_p * float(latest_window.power_avg_w)
            )
            net_mean = float(
                p_in_eff
                - s_cp * latest_window.dh_fixture_rate_w
                - kappa_s2 * latest_window.dh_stage2_rate_w
            )
            g_net = np.zeros(prior.dim, dtype=np.float64)
            g_net[n + IDX_LN_POWER_GAIN] = g_p * float(latest_window.power_avg_w)
            g_net[n + IDX_CP_SCALE] = (
                -latest_window.dh_fixture_rate_w
                - latest_window.dh_stage2_rate_w
                * latest_window.c_s2_ss_nom_j_per_k
                / max(c_s2_nom, 1e-6)
            )
            g_net[n + IDX_STAGE2_MASS] = (
                -latest_window.dh_stage2_rate_w
                * latest_window.c_s2_cu_per_kg_j_per_k
                / max(c_s2_nom, 1e-6)
            )
            net_var = (
                float(g_net @ (cov_eff @ g_net))
                + latest_window.var_tot_w2
                + discrepancy_sd_w**2
            )
            net_sd = math.sqrt(max(net_var, 1e-16))

        if latest_window.has_fixture_sensor:
            ln_g20 = float(np.clip(theta[n + IDX_LN_G20], -4.0, 4.0))
            c_exp = float(np.clip(theta[n + IDX_CONTACT_EXP], -0.5, 2.5))
            t34_mid = max(float(latest_window.t34_mid_k), 1.0)
            t34_ratio = max(t34_mid / 20.0, 0.05)
            g_c_eff = math.exp(ln_g20) * (t34_ratio**c_exp)
            q_c_val = g_c_eff * latest_window.dt_contact_k
            g_qc = np.zeros(prior.dim, dtype=np.float64)
            g_qc[n + IDX_LN_G20] = q_c_val
            g_qc[n + IDX_CONTACT_EXP] = q_c_val * math.log(t34_ratio)
            qc_mean = float(q_c_val)
            # Propagate measured (Tf_bot - T2) and T34 sensor variance (independent + OU + quadrature)
            # alongside parameter posterior covariance so qc_latest_sd_w never understates delta-T noise.
            if (
                latest_window.var_t2_ind_k2 is not None
                and latest_window.var_tfb_ind_k2 is not None
                and latest_window.var_t2_ou_k2 is not None
                and latest_window.var_tfb_ou_k2 is not None
            ):
                var_t2_k2 = max(
                    float(latest_window.var_t2_ind_k2) + float(latest_window.var_t2_ou_k2),
                    0.0,
                )
                var_tfb_k2 = max(
                    float(latest_window.var_tfb_ind_k2) + float(latest_window.var_tfb_ou_k2),
                    0.0,
                )
                dq_dt34_half = 0.5 * (c_exp / t34_mid) * q_c_val
                dq_dtfb = g_c_eff + dq_dt34_half
                dq_dt2 = -g_c_eff + dq_dt34_half
                var_quad_k2 = max(float(latest_window.var_qc_quad_unit_k2 or 0.0), 0.0)
                qc_meas_var = (
                    (dq_dtfb * dq_dtfb) * var_tfb_k2
                    + (dq_dt2 * dq_dt2) * var_t2_k2
                    + (g_c_eff * g_c_eff) * var_quad_k2
                )
            elif (
                latest_window.var_contact_ind_k2 is not None
                and latest_window.var_contact_ou_k2 is not None
            ):
                var_dt_k2 = max(
                    float(latest_window.var_contact_ind_k2)
                    + float(latest_window.var_contact_ou_k2)
                    + float(latest_window.var_qc_quad_unit_k2 or 0.0),
                    0.0,
                )
                qc_meas_var = (g_c_eff * g_c_eff) * var_dt_k2
            else:
                qc_meas_var = max(float(latest_window.var_contact_ou_w2), 0.0)
            qc_var = float(g_qc @ (cov_eff @ g_qc)) + qc_meas_var + discrepancy_sd_w**2
            qc_sd = math.sqrt(max(qc_var, 1e-16))
        else:
            # Single-node: q_c = N + f_bg * B0 + Q_rad + C_s2 * dT2/dt
            qc_mean = float(
                net_mean + f_bg * bg_mean + q_rad + kappa_s2 * latest_window.dh_stage2_rate_w
            )
            g_qc = g_net.copy()
            g_qc[n + IDX_B0] += f_bg
            g_qc[n + IDX_BG_FIX_FRAC] += bg_mean * df_bg
            g_qc[n + IDX_LN_RAD] += q_rad
            g_qc[n + IDX_STAGE2_MASS] += (
                latest_window.dh_stage2_rate_w
                * latest_window.c_s2_cu_per_kg_j_per_k
                / max(c_s2_nom, 1e-6)
            )
            g_qc[n + IDX_CP_SCALE] += (
                latest_window.dh_stage2_rate_w
                * latest_window.c_s2_ss_nom_j_per_k
                / max(c_s2_nom, 1e-6)
            )
            qc_var = float(g_qc @ (cov_eff @ g_qc)) + discrepancy_sd_w**2
            if not latest_window.in_q2_domain:
                qc_var += latest_window.var_tot_w2
            qc_sd = math.sqrt(max(qc_var, 1e-16))
    else:
        net_mean = float(theta[n - 1] - bg_mean)
        net_sd = float(max(q2_sd[-1], bg_sd))
        qc_mean = net_mean
        qc_sd = net_sd

    # Assembly prior-vs-posterior summary
    prior_diag_sd = np.sqrt(np.maximum(np.diag(prior.cov), 1e-16))
    post_diag_sd = np.sqrt(np.maximum(np.diag(cov_eff), 1e-16))

    p_prior_mean = tuple(float(prior.mean[n + j]) for j in range(N_ASSEMBLY_PARAMS))
    p_prior_sd = tuple(float(prior_diag_sd[n + j]) for j in range(N_ASSEMBLY_PARAMS))
    p_post_mean = tuple(float(theta[n + j]) for j in range(N_ASSEMBLY_PARAMS))
    p_post_sd = tuple(float(post_diag_sd[n + j]) for j in range(N_ASSEMBLY_PARAMS))
    p_sd_ratio = tuple(
        float(p_post_sd[j] / max(p_prior_sd[j], 1e-12)) for j in range(N_ASSEMBLY_PARAMS)
    )

    prior_dominated = tuple(
        ASSEMBLY_PARAM_NAMES[j] for j in range(N_ASSEMBLY_PARAMS) if p_sd_ratio[j] >= 0.85
    )

    # Identifiability check: sd_ratio >= 0.85 OR normalized data Fisher diagonal < 1.0
    unidentifiable: list[str] = []
    for j, pname in enumerate(ASSEMBLY_PARAM_NAMES):
        # Normalized precision gain: (prior_var / post_var) - 1; < 0.35 means prior-dominated
        prec_ratio = (p_prior_sd[j] / max(p_post_sd[j], 1e-12)) ** 2 - 1.0
        if p_sd_ratio[j] >= 0.85 or prec_ratio < 0.35:
            unidentifiable.append(pname)

    # Exact Schur conditional SD gain [mW] per single parameter and per physical group
    q2_sens_by_param = {
        pname: _schur_conditional_sd_gain_mw(cov_eff, n, (j,), visited_mask)
        for j, pname in enumerate(ASSEMBLY_PARAM_NAMES)
    }
    q2_gain_by_group_mw = {
        gname: _schur_conditional_sd_gain_mw(cov_eff, n, idxs, visited_mask)
        for gname, idxs in ASSEMBLY_PARAM_GROUPS.items()
    }
    corr_top = _top_posterior_correlations(cov_eff, prior, max_pairs=8)

    # Physical scalar posteriors (log-normal exact moments for G_c,20)
    mu_lg20 = float(np.clip(theta[n + IDX_LN_G20], -4.0, 4.0))
    var_lg20 = float(min(cov_eff[n + IDX_LN_G20, n + IDX_LN_G20], 4.0))
    g20_mean = math.exp(mu_lg20 + 0.5 * var_lg20)
    g20_sd = g20_mean * math.sqrt(max(math.expm1(var_lg20), 0.0))

    rrr_mean = float(np.clip(theta[n + IDX_CU_RRR], 10.0, 500.0))
    rrr_sd = float(post_diag_sd[n + IDX_CU_RRR])
    s2_mass_mean = float(max(theta[n + IDX_STAGE2_MASS], 0.02))
    s2_mass_sd = float(post_diag_sd[n + IDX_STAGE2_MASS])

    return BeliefSnapshot(
        now_s=float(now_s),
        unique_conversions=int(unique_conversions),
        t_grid_k=prior.t_grid_k,
        q2_mean_w=q2_mean,
        q2_sd_w=q2_sd,
        qc_latest_mean_w=float(qc_mean),
        qc_latest_sd_w=float(qc_sd),
        net_latest_mean_w=float(net_mean),
        net_latest_sd_w=float(net_sd),
        background_mean_w=bg_mean,
        background_sd_w=bg_sd,
        visited_mask=visited_mask,
        nis_chi2=float(nis_chi2),
        miscalibration_flag=bool(miscalibration_flag),
        covariance_inflated=bool(covariance_inflated),
        relin_count=int(relin_count),
        last_map_relin_s=float(last_map_relin_s),
        prior_dominated_params=prior_dominated,
        param_names=ASSEMBLY_PARAM_NAMES,
        param_prior_mean=p_prior_mean,
        param_prior_sd=p_prior_sd,
        param_post_mean=p_post_mean,
        param_post_sd=p_post_sd,
        param_sd_ratio=p_sd_ratio,
        param_corr_top=corr_top,
        q2_sensitivity_by_param=q2_sens_by_param,
        q2_conditional_sd_gain_by_group_mw=q2_gain_by_group_mw,
        unidentifiable_params=tuple(unidentifiable),
        contact_g20_post_mean_w_per_k=float(g20_mean),
        contact_g20_post_sd_w_per_k=float(g20_sd),
        cu_rrr_post_mean=rrr_mean,
        cu_rrr_post_sd=rrr_sd,
        stage2_mass_post_mean_kg=s2_mass_mean,
        stage2_mass_post_sd_kg=s2_mass_sd,
    )


# ---------------------------------------------------------------------------
# Fast exact damped Gauss-Newton MAP + Laplace solver (adds prior ONCE)
# ---------------------------------------------------------------------------


def _clip_physical_theta(cand: np.ndarray, n_knots: int) -> None:
    cand[n_knots + IDX_LN_RAD] = float(np.clip(cand[n_knots + IDX_LN_RAD], -14.0, 0.0))
    cand[n_knots + IDX_CP_SCALE] = float(np.clip(cand[n_knots + IDX_CP_SCALE], 0.35, 2.0))
    cand[n_knots + IDX_STAGE2_MASS] = float(np.clip(cand[n_knots + IDX_STAGE2_MASS], 0.05, 3.0))
    cand[n_knots + IDX_LN_G20] = float(np.clip(cand[n_knots + IDX_LN_G20], -3.5, 3.5))
    cand[n_knots + IDX_CONTACT_EXP] = float(np.clip(cand[n_knots + IDX_CONTACT_EXP], -0.4, 2.2))
    cand[n_knots + IDX_LN_K_SCALE] = float(np.clip(cand[n_knots + IDX_LN_K_SCALE], -2.5, 2.5))
    cand[n_knots + IDX_CU_RRR] = float(np.clip(cand[n_knots + IDX_CU_RRR], 10.0, 500.0))
    cand[n_knots + IDX_LN_HEATER_G] = float(np.clip(cand[n_knots + IDX_LN_HEATER_G], -3.5, 3.5))
    cand[n_knots + IDX_BG_FIX_FRAC] = float(np.clip(cand[n_knots + IDX_BG_FIX_FRAC], 0.05, 0.95))
    cand[n_knots + IDX_LN_POWER_GAIN] = float(np.clip(cand[n_knots + IDX_LN_POWER_GAIN], -0.10, 0.10))


def solve_map_laplace(
    windows: Sequence[WindowSummary],
    prior: PriorSpec,
    noise: NoiseModelConfig,
    *,
    state_history_windows: Sequence[CartridgeWindowInput] | None = None,
    t2_samples_k: Sequence[float] = (),
    target_resolution_k: float = 5.0,
    now_s: float = 0.0,
    unique_conversions: int = 0,
    theta_init: np.ndarray | None = None,
    max_iters: int = 16,
    tol: float = 1e-6,
    relin_count: int = 1,
    grid_profile: QuadratureGridProfile = "freeze",
    compute_mixture_summary: bool = False,
    t_screen_ref_k: float | None = None,
    return_mixture_components: bool = False,
    n_outer_var_iters: int = 4,
    channel_order: Literal["fix_then_s2", "s2_then_fix"] = "fix_then_s2",
    use_joint_gnl_whitening: bool = True,
    use_q2_eiv: bool = True,
    _aux_cache: _IncrementalWindowNoiseAuxCache | None = None,
    _return_relin_sync: bool = False,
) -> MapLaplaceResult:
    """Exact M3_joint_2x2 + E1a prior-whitened Nielsen LM MAP + Laplace + 1D quadrature.

    Implements:
    - Conductance-free exact trapezoidal contact noise with dynamic `G_c(theta_lin)^2`,
      `1/s_cp^2`, `1/kappa_s2^2` via frozen outer covariance passes (`<= n_outer_var_iters`).
    - Exact joint `2x2` `(fix, s2)` Cholesky covariance `L_fs` with opposite-sign contact-flux
      cancellation (`[s_cp, kappa_s2] Sigma_contact [s_cp; kappa_s2] = 0`) and strict segment isolation.
    - Joint whitening `L_fs^-1 g_nl_comb` (`g_nl_comb = [-1/s_cp; +1/kappa_s2]`) into
      `_BilinearQuadStats` -> `_run_1d_quadrature_from_stats` (full `{0.05, 0.95}` clip knots).
    - Full multi-channel `NIS_full` including `fix`, Watts-only `nis_r_blocks` (`tot`/`fix`/`s2`),
      and separate `R_lin_factor` (pure Laplace) vs marginalized `R_factor`.
    """
    # windows defines the likelihood. Optional cartridge drives include both the
    # fixture fit windows and state-only intervals of the same causal prefix.
    n_knots = prior.n_knots
    theta = (
        prior.mean.copy()
        if theta_init is None
        else np.asarray(theta_init, dtype=np.float64).copy()
    )
    _clip_physical_theta(theta, n_knots)
    visited = _compute_visited_mask(prior.t_grid_k, windows, t2_samples_k, target_resolution_k)

    if not windows:
        cov = _cov_from_r(prior.R_prior)
        snap = _make_belief_snapshot(
            now_s=now_s,
            unique_conversions=unique_conversions,
            prior=prior,
            theta=theta,
            raw_cov=cov,
            visited_mask=visited,
            nis_chi2=0.0,
            miscalibration_flag=False,
            covariance_inflated=False,
            inflation_factor=1.0,
            discrepancy_sd_w=0.0,
            relin_count=0,
            last_map_relin_s=now_s,
            latest_window=None,
        )
        return MapLaplaceResult(
            theta_map=theta,
            cov=cov,
            R_factor=prior.R_prior.copy(),
            nis_chi2=0.0,
            miscalibration_flag=False,
            covariance_inflated=False,
            inflation_factor=1.0,
            discrepancy_sd_w=0.0,
            relin_iters=0,
            n_windows=0,
            visited_mask=visited,
            snapshot=snap,
            theta_mode=theta.copy(),
            R_lin_factor=prior.R_prior.copy(),
            mixture_summary=None,
            monotone_descent=True,
            _quad_stats=None,
            nis_fix=0.0,
            nis_s2_given_fix=0.0,
            nis_s2_marginal=0.0,
            nis_grad=0.0,
            nis_r_channels=(),
            outer_var_passes=0,
            min_eig_sigma_fs=None,
            min_chol_diag_sq_sigma_fs=0.0,
        )

    # Pre-stack window arrays ONCE before optimization for fast vectorized evaluation
    m_win = len(windows)
    dim = prior.dim
    t_mid_arr = np.array([w.t_mid_s for w in windows], dtype=np.float64)
    p_avg_arr = np.array([w.power_avg_w for w in windows], dtype=np.float64)
    phi_mat = np.vstack([w.phi_bar for w in windows])
    rad_arr = np.array([w.rad_drive_w_per_m2 for w in windows], dtype=np.float64)
    rad_ft_arr = np.array([w.rad_frac_top for w in windows], dtype=np.float64)
    rad_fb_arr = np.array([w.rad_frac_bot for w in windows], dtype=np.float64)
    dt_c_arr = np.array([w.dt_contact_k for w in windows], dtype=np.float64)
    t34_ratio_arr = np.maximum(np.array([w.t34_mid_k for w in windows], dtype=np.float64) / 20.0, 0.05)
    ln_t34_arr = np.log(t34_ratio_arr)
    t12_arr = np.clip(np.array([w.t12_mid_k for w in windows], dtype=np.float64), 2.0, 320.0)
    t23_arr = np.clip(np.array([w.t23_mid_k for w in windows], dtype=np.float64), 2.0, 320.0)
    c_fix_arr = np.array([w.c_fix_nom_j_per_k for w in windows], dtype=np.float64)
    c_s2_cu_arr = np.array([w.c_s2_cu_per_kg_j_per_k for w in windows], dtype=np.float64)
    c_s2_ss_arr = np.array([w.c_s2_ss_nom_j_per_k for w in windows], dtype=np.float64)
    m_s2_nom_arr = np.array([w.nominal_stage2_mass_cu_kg for w in windows], dtype=np.float64)
    c_s2_nom_arr = np.maximum(m_s2_nom_arr * c_s2_cu_arr + c_s2_ss_arr, 1e-6)
    w_top_arr = np.array([w.w_top_cap for w in windows], dtype=np.float64)
    w_bot_arr = np.array([w.w_bot_cap for w in windows], dtype=np.float64)
    has_zone_dh_arr = np.array(
        [w.dh_top_rate_w is not None and w.dh_bot_rate_w is not None for w in windows],
        dtype=bool,
    )
    dh_top_arr = np.array(
        [0.0 if w.dh_top_rate_w is None else float(w.dh_top_rate_w) for w in windows],
        dtype=np.float64,
    )
    dh_bot_arr = np.array(
        [0.0 if w.dh_bot_rate_w is None else float(w.dh_bot_rate_w) for w in windows],
        dtype=np.float64,
    )
    y_obs_arr = np.array([w.y_obs_w for w in windows], dtype=np.float64)
    y_fix_arr = np.array([w.y_fix_w for w in windows], dtype=np.float64)
    y_s2_arr = np.array([w.y_s2_w for w in windows], dtype=np.float64)
    y_grad_arr = np.array([w.y_grad_k for w in windows], dtype=np.float64)
    var_tot_arr = np.array([w.var_tot_w2 for w in windows], dtype=np.float64)
    var_grad_arr = np.array([w.var_grad_k2 for w in windows], dtype=np.float64)
    var_grad_corr_arr = np.array([w.var_grad_corr_k2 for w in windows], dtype=np.float64)
    var_corr_val = max(float(noise.corr_residual_w), 0.0) ** 2
    var_corr_arr = np.array(
        [0.0 if (var_corr_val == 0.0 or float(w.var_corr_w2) <= 0.0) else var_corr_val for w in windows],
        dtype=np.float64,
    )
    has_fix_arr = np.array([w.has_fixture_sensor for w in windows], dtype=bool)
    has_grad_arr = np.array([w.has_internal_grad for w in windows], dtype=bool)
    in_dom_arr = np.array([w.in_q2_domain for w in windows], dtype=bool)

    idx_tot = np.flatnonzero((~has_fix_arr) & in_dom_arr)
    idx_fix = np.flatnonzero(has_fix_arr)
    idx_s2 = np.flatnonzero(has_fix_arr & in_dom_arr)
    idx_grad = np.flatnonzero(has_fix_arr & has_grad_arr)
    nf = int(idx_fix.size)
    ns = int(idx_s2.size)

    m_cu_node0_map, *_ = resolve_fixture_cu_masses(
        prior.assembly_prior.fixture_mass_cu_kg_mean,
        noise,
    )
    node0_table = _get_node0_table(m_cu_node0_map, noise.ss304_fixture_kg)
    sigma_th0_k = max(float(prior.assembly_prior.initial_heater_temp_sd_k), 0.0)
    gh_prior = max(float(prior.assembly_prior.heater_contact_w_per_k_mean), 0.1)
    seg_arr = np.array([int(w.segment_id) for w in windows], dtype=np.int64)
    cart_seg_arr = seg_arr.copy()
    cart_inputs: list[tuple[int | None, CartridgeWindowInput]] = []
    if state_history_windows is None:
        # Keep the existing online/relinearization path for unfiltered windows.
        for i in idx_fix.tolist():
            window = windows[i]
            clear_gap = i > 0 and seg_arr[i] != seg_arr[i - 1]
            cart_inputs.append((i, _cartridge_window_input(window, clear_gap=clear_gap)))
    else:
        fit_indices = {(windows[i].t_start_s, windows[i].t_end_s): i for i in idx_fix.tolist()}
        if len(fit_indices) != len(idx_fix):
            raise ValueError("duplicate cartridge fit window")
        previous = None
        for drive in state_history_windows:
            if (
                not math.isfinite(drive.t_start_s) or not math.isfinite(drive.t_end_s)
                or not math.isfinite(drive.power_avg_w) or drive.power_avg_w < 0.0
                or not all(math.isfinite(temp) and temp > 0.0 for temp in (drive.tf_top_start_k, drive.tf_top_end_k))
                or drive.t_end_s <= drive.t_start_s or drive.t_end_s > windows[-1].t_end_s
                or (previous is not None and (
                    drive.t_start_s < previous.t_end_s - 1e-9 or drive.segment_id < previous.segment_id
                ))
            ):
                raise ValueError("invalid cartridge state history order or bounds")
            if previous is not None and drive.segment_id == previous.segment_id:
                gap = drive.t_start_s - previous.t_end_s
                if gap > 1e-9 and (
                    not drive.gap_profile or abs(sum(row[0] for row in drive.gap_profile) - gap) > 1e-4 * max(gap, 1.0)
                ):
                    raise ValueError("unbridged cartridge state history gap")
            index = fit_indices.pop((drive.t_start_s, drive.t_end_s), None)
            if index is not None:
                fitted = _cartridge_window_input(windows[index], clear_gap=True)
                if replace(
                    drive, segment_id=fitted.segment_id, gap_profile=None, gap_power_w=None,
                ) != fitted:
                    raise ValueError("cartridge state input disagrees with fixture fit window")
                cart_seg_arr[index] = drive.segment_id
            cart_inputs.append((index, drive))
            previous = drive
        if fit_indices:
            raise ValueError("cartridge state history missing a fixture fit window")

    # Thermal history can be continuous across a likelihood segment break. Whitening
    # still uses seg_arr; only cartridge initialization and its uncertainty use this map.
    seg_first_power: dict[int, float] = {}
    if state_history_windows is None:
        for w in windows:
            if w.segment_id not in seg_first_power:
                seg_first_power[w.segment_id] = _cartridge_segment_initial_power(w)
    else:
        for _, drive in cart_inputs:
            if drive.segment_id not in seg_first_power:
                seg_first_power[drive.segment_id] = _cartridge_segment_initial_power(drive)
    is_restart_seg_arr = (cart_seg_arr != 0) | (seg_first_power.get(0, 0.0) > noise.power_noise_w)
    sigma_th0_arr = np.array(
        [
            _restart_sigma_th0(sigma_th0_k, seg_first_power.get(sid, 0.0), gh_prior) if restart else sigma_th0_k
            for sid, restart in zip(cart_seg_arr, is_restart_seg_arr, strict=True)
        ],
        dtype=np.float64,
    )

    aux = (
        _aux_cache.get_or_update(windows, prior, noise, seg_arr)
        if _aux_cache is not None
        else _build_exact_window_noise_aux(windows, prior, noise, seg_arr)
    )
    tau_ou_eff = max(float(noise.ou_tau_s), 0.0)
    tau_corr = max(float(noise.corr_residual_tau_s), 0.0)
    same_seg_mat = seg_arr[:, None] == seg_arr[None, :]
    if tau_corr > 0.0:
        k_corr_mat = np.where(
            same_seg_mat, np.exp(-np.abs(t_mid_arr[:, None] - t_mid_arr[None, :]) / tau_corr), 0.0
        )
    else:
        k_corr_mat = np.eye(m_win, dtype=np.float64)
    cov_ou_seg = np.where(same_seg_mat, aux.cov_contact_ou_k2, 0.0)

    fix_pos = {int(w_i): pos for pos, w_i in enumerate(idx_fix)}
    c_fs_quad = np.zeros((nf, ns), dtype=np.float64)
    for pos_s, w_i in enumerate(idx_s2):
        c_fs_quad[fix_pos[int(w_i)], pos_s] = aux.var_qc_quad_unit_k2[int(w_i)]

    def _whiten_channel(
        idxs: np.ndarray,
        raw_r: np.ndarray,
        jac_m: np.ndarray,
        v_ind_a: np.ndarray,
        v_corr_a: np.ndarray,
        *,
        tau_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k_n = idxs.size
        tau_c = float(noise.corr_residual_tau_s) if tau_s is None else float(tau_s)
        if k_n == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros((0, jac_m.shape[1]), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        if tau_c <= 0.0 or float(np.max(v_corr_a)) <= 1e-16:
            s_a = np.maximum(v_ind_a, 1e-10)
            inv_s = 1.0 / np.sqrt(s_a)
            return raw_r * inv_s, jac_m * inv_s[:, None], s_a

        z_out = np.empty(k_n, dtype=np.float64)
        g_out = np.empty((k_n, jac_m.shape[1]), dtype=np.float64)
        s_out = np.empty(k_n, dtype=np.float64)
        filt_var = 0.0
        filt_r = 0.0
        filt_j = np.zeros(jac_m.shape[1], dtype=np.float64)
        prev_vc = 0.0
        last_t = 0.0
        t_ch = t_mid_arr[idxs]
        seg_ch = seg_arr[idxs]
        for i in range(k_n):
            vi = max(float(v_ind_a[i]), 1e-10)
            vc = max(float(v_corr_a[i]), 0.0)
            if i == 0 or int(seg_ch[i]) != int(seg_ch[i - 1]):
                p_var = vc
                p_r = 0.0
                p_j = np.zeros(jac_m.shape[1], dtype=np.float64)
            else:
                dt = max(float(t_ch[i] - last_t), 1e-6)
                rho = math.exp(-dt / tau_c)
                a = rho * math.sqrt(vc / max(prev_vc, 1e-18))
                p_var = (a * a) * filt_var + vc * (1.0 - rho * rho)
                p_r = a * filt_r
                p_j = a * filt_j
            sv = p_var + vi
            inv_s = 1.0 / math.sqrt(sv)
            z_out[i] = (raw_r[i] - p_r) * inv_s
            g_out[i] = (jac_m[i] - p_j) * inv_s
            s_out[i] = sv
            gain = p_var / sv
            wf = vi / sv
            filt_var = p_var * wf
            filt_r = wf * p_r + gain * raw_r[i]
            filt_j = wf * p_j + gain * jac_m[i]
            prev_vc = vc
            last_t = float(t_ch[i])
        return z_out, g_out, s_out

    _cart_cache: dict[
        tuple[float, float, float],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, UnifiedCartridgeState],
    ] = {}

    def _propagate_cart(
        theta_cur: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, UnifiedCartridgeState]:
        s_cp = max(float(theta_cur[n_knots + IDX_CP_SCALE]), 0.25)
        ln_gh = float(np.clip(theta_cur[n_knots + IDX_LN_HEATER_G], -4.0, 4.0))
        ln_pg = float(np.clip(theta_cur[n_knots + IDX_LN_POWER_GAIN], -0.10, 0.10))
        cache_key = (s_cp, ln_gh, ln_pg)
        cached = _cart_cache.get(cache_key)
        if cached is not None:
            return cached
        q01_all = np.zeros(m_win, dtype=np.float64)
        dq01_dcp_all = np.zeros(m_win, dtype=np.float64)
        dq01_dgh_all = np.zeros(m_win, dtype=np.float64)
        dq01_dpg_all = np.zeros(m_win, dtype=np.float64)
        dq01_dth0_all = np.zeros(m_win, dtype=np.float64)
        cart_st = UnifiedCartridgeState()
        prev_fix_seg: int | None = None
        for index, drive in cart_inputs:
            if prev_fix_seg is not None and drive.segment_id != prev_fix_seg:
                cart_st = UnifiedCartridgeState()
            co = propagate_cartridge_window(cart_st, drive, s_cp, ln_gh, ln_pg, table=node0_table)
            if index is not None:
                q01_all[index] = co.q01_bar_w
                dq01_dcp_all[index] = co.dq01_ds_cp
                dq01_dgh_all[index] = co.dq01_dln_gh
                dq01_dpg_all[index] = co.dq01_dln_pg
                dq01_dth0_all[index] = co.dq01_dth0
            prev_fix_seg = drive.segment_id
        out_tuple = (
            q01_all,
            dq01_dcp_all,
            dq01_dgh_all,
            dq01_dpg_all,
            dq01_dth0_all,
            copy.copy(cart_st),
        )
        if len(_cart_cache) >= 8:
            _cart_cache.clear()
        _cart_cache[cache_key] = out_tuple
        return out_tuple

    def _build_cov_pack(
        theta_var: np.ndarray,
        dq01_dth0_ref: np.ndarray,
        *,
        compute_exact_min_eig: bool = False,
    ) -> dict[str, Any]:
        if nf == 0:
            return {
                "L_joint": np.zeros((0, 0), dtype=np.float64),
                "L_ff": np.zeros((0, 0), dtype=np.float64),
                "L_ss": np.zeros((0, 0), dtype=np.float64),
                "diag_ff": np.zeros(0, dtype=np.float64),
                "diag_ss": np.zeros(0, dtype=np.float64),
                "min_eig": None,
                "min_chol_diag_sq": 0.0,
                "sig_joint": np.zeros((0, 0), dtype=np.float64),
                "order": channel_order,
            }
        g20_v = math.exp(float(np.clip(theta_var[n_knots + IDX_LN_G20], -4.0, 4.0)))
        cexp_v = float(np.clip(theta_var[n_knots + IDX_CONTACT_EXP], -0.5, 2.5))
        scp_v = max(float(theta_var[n_knots + IDX_CP_SCALE]), 0.25)
        ms2_v = max(float(theta_var[n_knots + IDX_STAGE2_MASS]), 0.02)
        c_s2_v = ms2_v * c_s2_cu_arr + scp_v * c_s2_ss_arr
        ks2_v = np.maximum(c_s2_v / c_s2_nom_arr, 0.1)

        g_c_v = g20_v * (t34_ratio_arr**cexp_v)
        a_f = g_c_v[idx_fix] / scp_v
        a_s = g_c_v[idx_s2] / ks2_v[idx_s2]

        c_temp_mat = np.diag(aux.var_contact_ind_k2) + cov_ou_seg
        c_quad_diag = aux.var_qc_quad_unit_k2
        var_th0_f = ((dq01_dth0_ref[idx_fix] / scp_v) * sigma_th0_arr[idx_fix]) ** 2
        v_f_base = aux.var_fix_base_w2[idx_fix] + var_th0_f
        v_s_base = aux.var_s2_base_w2[idx_s2]

        sig_corr_f = (
            0.25
            * np.sqrt(var_corr_arr[idx_fix][:, None] * var_corr_arr[idx_fix][None, :])
            * k_corr_mat[np.ix_(idx_fix, idx_fix)]
        )
        sig_corr_s = (
            np.sqrt(var_corr_arr[idx_s2][:, None] * var_corr_arr[idx_s2][None, :])
            * k_corr_mat[np.ix_(idx_s2, idx_s2)]
        )
        sig_ff = (
            np.diag(v_f_base)
            + sig_corr_f
            + (a_f[:, None] * a_f[None, :])
            * (c_temp_mat[np.ix_(idx_fix, idx_fix)] + np.diag(c_quad_diag[idx_fix]))
        )
        if use_q2_eiv and ns > 0:
            t_grid = prior.t_grid_k
            q2_v = theta_var[:n_knots]
            dq2_dt_s = np.array(
                [window_mean_q2_slope(windows[wi], q2_v, t_grid) for wi in idx_s2.tolist()],
                dtype=np.float64,
            )
            b_s = (g_c_v[idx_s2] + dq2_dt_s) / ks2_v[idx_s2]
            c_t2_mat = np.diag(aux.var_t2_ind_k2) + np.where(same_seg_mat, aux.cov_t2_ou_k2, 0.0)
            c_fb_mat = np.diag(aux.var_tfb_ind_k2) + np.where(same_seg_mat, aux.cov_tfb_ou_k2, 0.0)
            sig_ss = (
                np.diag(v_s_base)
                + sig_corr_s
                + (a_s[:, None] * a_s[None, :])
                * (c_fb_mat[np.ix_(idx_s2, idx_s2)] + np.diag(c_quad_diag[idx_s2]))
                + (b_s[:, None] * b_s[None, :]) * c_t2_mat[np.ix_(idx_s2, idx_s2)]
            )
            sig_fs = (
                -(a_f[:, None] * a_s[None, :]) * (c_fb_mat[np.ix_(idx_fix, idx_s2)] + c_fs_quad)
                - (a_f[:, None] * b_s[None, :]) * c_t2_mat[np.ix_(idx_fix, idx_s2)]
            )
        else:
            sig_ss = (
                np.diag(v_s_base)
                + sig_corr_s
                + (a_s[:, None] * a_s[None, :])
                * (c_temp_mat[np.ix_(idx_s2, idx_s2)] + np.diag(c_quad_diag[idx_s2]))
            )
            sig_fs = -(a_f[:, None] * a_s[None, :]) * (c_temp_mat[np.ix_(idx_fix, idx_s2)] + c_fs_quad)

        sig_ff = 0.5 * (sig_ff + sig_ff.T)
        sig_ff[np.diag_indices(nf)] += 1e-10
        sig_ss = 0.5 * (sig_ss + sig_ss.T)
        if ns > 0:
            sig_ss[np.diag_indices(ns)] += 1e-10

        L_ff = np.linalg.cholesky(sig_ff)
        L_ss = np.linalg.cholesky(sig_ss) if ns > 0 else np.zeros((0, 0), dtype=np.float64)

        n_tot = nf + ns
        sig_joint = np.empty((n_tot, n_tot), dtype=np.float64)
        if channel_order == "fix_then_s2":
            sig_joint[:nf, :nf] = sig_ff
            if ns > 0:
                sig_joint[nf:, nf:] = sig_ss
                sig_joint[:nf, nf:] = sig_fs
                sig_joint[nf:, :nf] = sig_fs.T
        elif channel_order == "s2_then_fix":
            if ns > 0:
                sig_joint[:ns, :ns] = sig_ss
                sig_joint[:ns, ns:] = sig_fs.T
                sig_joint[ns:, :ns] = sig_fs
            sig_joint[ns:, ns:] = sig_ff
        else:
            raise ValueError(f"Unsupported channel_order: {channel_order!r}")
        sig_joint = 0.5 * (sig_joint + sig_joint.T)
        L_joint = np.linalg.cholesky(sig_joint)
        min_chol_diag_sq = float(np.min(np.diag(L_joint)) ** 2)
        min_e = float(np.linalg.eigvalsh(sig_joint)[0]) if compute_exact_min_eig else None
        return {
            "L_joint": L_joint,
            "L_ff": L_ff,
            "L_ss": L_ss,
            "diag_ff": np.diag(sig_ff).copy(),
            "diag_ss": np.diag(sig_ss).copy(),
            "min_eig": min_e,
            "min_chol_diag_sq": min_chol_diag_sq,
            "sig_joint": sig_joint,
            "order": channel_order,
        }

    def _eval_whitened(
        theta_cur: np.ndarray,
        cov_pack: dict[str, Any],
    ) -> dict[str, Any]:
        q2 = theta_cur[:n_knots]
        b0 = float(theta_cur[n_knots + IDX_B0])
        eps_a = math.exp(float(np.clip(theta_cur[n_knots + IDX_LN_RAD], -14.0, 0.0)))
        s_cp = max(float(theta_cur[n_knots + IDX_CP_SCALE]), 0.25)
        m_s2 = max(float(theta_cur[n_knots + IDX_STAGE2_MASS]), 0.02)
        g20 = math.exp(float(np.clip(theta_cur[n_knots + IDX_LN_G20], -4.0, 4.0)))
        c_exp = float(np.clip(theta_cur[n_knots + IDX_CONTACT_EXP], -0.5, 2.5))
        k_scale = math.exp(float(np.clip(theta_cur[n_knots + IDX_LN_K_SCALE], -3.0, 3.0)))
        raw_rrr = float(theta_cur[n_knots + IDX_CU_RRR])
        cu_rrr = float(np.clip(raw_rrr, 10.0, 500.0))
        dcu_rrr = 1.0 if 10.0 < raw_rrr < 500.0 else 0.0
        raw_fbg = float(theta_cur[n_knots + IDX_BG_FIX_FRAC])
        f_bg = float(np.clip(raw_fbg, 0.05, 0.95))
        df_bg = 1.0 if 0.05 < raw_fbg < 0.95 else 0.0
        ln_pg = float(np.clip(theta_cur[n_knots + IDX_LN_POWER_GAIN], -0.10, 0.10))
        g_p = math.exp(ln_pg)

        q2_vals = phi_mat @ q2
        q_rad_arr = eps_a * rad_arr
        c_s2_true = m_s2 * c_s2_cu_arr + s_cp * c_s2_ss_arr
        kappa_s2 = np.maximum(c_s2_true / c_s2_nom_arr, 0.1)
        dk_s2_dms2 = c_s2_cu_arr / c_s2_nom_arr
        dk_s2_dcp = c_s2_ss_arr / c_s2_nom_arr

        g_blocks: list[np.ndarray] = []
        z_blocks: list[np.ndarray] = []
        nis_z_blocks: list[np.ndarray] = []
        nis_r_blocks: list[np.ndarray] = []
        nis_s_blocks: list[np.ndarray] = []
        nis_r_channels: list[str] = []

        zf = np.zeros(0, dtype=np.float64)
        zs_cond = np.zeros(0, dtype=np.float64)
        zs_marg = np.zeros(0, dtype=np.float64)
        zg = np.zeros(0, dtype=np.float64)
        q01_all = np.zeros(m_win, dtype=np.float64)
        dq01_dcp_all = np.zeros(m_win, dtype=np.float64)
        dq01_dgh_all = np.zeros(m_win, dtype=np.float64)
        dq01_dpg_all = np.zeros(m_win, dtype=np.float64)
        dq01_dth0_all = np.zeros(m_win, dtype=np.float64)
        cart_state_end = UnifiedCartridgeState()

        if idx_tot.size > 0:
            i = idx_tot
            p_in_i = g_p * p_avg_arr[i]
            c_tot_nom = c_fix_arr[i] + c_s2_nom_arr[i]
            c_tot_true = s_cp * c_fix_arr[i] + c_s2_true[i]
            kappa_tot = np.maximum(c_tot_true / np.maximum(c_tot_nom, 1e-6), 0.1)
            inv_k = 1.0 / kappa_tot
            pred_tot = (q2_vals[i] - b0 - q_rad_arr[i] - p_in_i) * inv_k
            jac_tot = np.zeros((i.size, dim), dtype=np.float64)
            jac_tot[:, :n_knots] = phi_mat[i] * inv_k[:, None]
            jac_tot[:, n_knots + IDX_B0] = -inv_k
            jac_tot[:, n_knots + IDX_LN_RAD] = -q_rad_arr[i] * inv_k
            jac_tot[:, n_knots + IDX_LN_POWER_GAIN] = -p_in_i * inv_k
            jac_tot[:, n_knots + IDX_CP_SCALE] = (
                -pred_tot * ((c_fix_arr[i] + c_s2_ss_arr[i]) / np.maximum(c_tot_nom, 1e-6)) * inv_k
            )
            jac_tot[:, n_knots + IDX_STAGE2_MASS] = (
                -pred_tot * (c_s2_cu_arr[i] / np.maximum(c_tot_nom, 1e-6)) * inv_k
            )
            r_tot = y_obs_arr[i] - pred_tot
            zt, gt, st = _whiten_channel(i, r_tot, jac_tot, var_tot_arr[i], var_corr_arr[i], tau_s=tau_corr)
            g_blocks.append(gt)
            z_blocks.append(zt)
            nis_z_blocks.append(zt)
            nis_r_blocks.append(r_tot)
            nis_s_blocks.append(st)
            nis_r_channels.append("tot")

        if nf > 0:
            q01_all, dq01_dcp_all, dq01_dgh_all, dq01_dpg_all, dq01_dth0_all, cart_state_end = (
                _propagate_cart(theta_cur)
            )
            q_c_all = g20 * (t34_ratio_arr**c_exp) * dt_c_arr
            dqc_dexp_all = q_c_all * ln_t34_arr

            i = idx_fix
            inv_scp = 1.0 / s_cp
            pred_fix = (q_c_all[i] - f_bg * b0 - q_rad_arr[i] - q01_all[i]) * inv_scp
            jac_fix = np.zeros((nf, dim), dtype=np.float64)
            jac_fix[:, n_knots + IDX_B0] = -f_bg * inv_scp
            jac_fix[:, n_knots + IDX_BG_FIX_FRAC] = -b0 * df_bg * inv_scp
            jac_fix[:, n_knots + IDX_LN_RAD] = -q_rad_arr[i] * inv_scp
            jac_fix[:, n_knots + IDX_LN_G20] = q_c_all[i] * inv_scp
            jac_fix[:, n_knots + IDX_CONTACT_EXP] = dqc_dexp_all[i] * inv_scp
            jac_fix[:, n_knots + IDX_LN_HEATER_G] = -dq01_dgh_all[i] * inv_scp
            jac_fix[:, n_knots + IDX_LN_POWER_GAIN] = -dq01_dpg_all[i] * inv_scp
            jac_fix[:, n_knots + IDX_CP_SCALE] = (-dq01_dcp_all[i] - pred_fix) * inv_scp
            r_fix = y_fix_arr[i] - pred_fix

            r_s2 = np.zeros(0, dtype=np.float64)
            jac_s2 = np.zeros((0, dim), dtype=np.float64)
            if ns > 0:
                j = idx_s2
                f_s2 = 1.0 - f_bg
                inv_ks2 = 1.0 / kappa_s2[j]
                pred_s2 = (q2_vals[j] - f_s2 * b0 - q_c_all[j]) * inv_ks2
                jac_s2 = np.zeros((ns, dim), dtype=np.float64)
                jac_s2[:, :n_knots] = phi_mat[j] * inv_ks2[:, None]
                jac_s2[:, n_knots + IDX_B0] = -f_s2 * inv_ks2
                jac_s2[:, n_knots + IDX_BG_FIX_FRAC] = b0 * df_bg * inv_ks2
                jac_s2[:, n_knots + IDX_LN_G20] = -q_c_all[j] * inv_ks2
                jac_s2[:, n_knots + IDX_CONTACT_EXP] = -dqc_dexp_all[j] * inv_ks2
                jac_s2[:, n_knots + IDX_STAGE2_MASS] = -pred_s2 * dk_s2_dms2[j] * inv_ks2
                jac_s2[:, n_knots + IDX_CP_SCALE] = -pred_s2 * dk_s2_dcp[j] * inv_ks2
                r_s2 = y_s2_arr[j] - pred_s2

            L_j = cov_pack["L_joint"]
            if cov_pack["order"] == "fix_then_s2":
                r_comb = np.concatenate([r_fix, r_s2]) if ns > 0 else r_fix
                J_comb = np.vstack([jac_fix, jac_s2]) if ns > 0 else jac_fix
                z_fs = solve_triangular(L_j, r_comb, lower=True)
                G_fs = solve_triangular(L_j, J_comb, lower=True)
                zf = z_fs[:nf]
                zs_cond = z_fs[nf:]
            else:
                r_comb = np.concatenate([r_s2, r_fix]) if ns > 0 else r_fix
                J_comb = np.vstack([jac_s2, jac_fix]) if ns > 0 else jac_fix
                z_fs = solve_triangular(L_j, r_comb, lower=True)
                G_fs = solve_triangular(L_j, J_comb, lower=True)
                zs_cond = z_fs[:ns]
                zf = z_fs[ns:]
            zs_marg = solve_triangular(cov_pack["L_ss"], r_s2, lower=True) if ns > 0 else np.zeros(0, dtype=np.float64)

            g_blocks.append(G_fs)
            z_blocks.append(z_fs)
            # Full multi-channel NIS includes BOTH fix and s2|fix; Watts-only raw residuals!
            nis_z_blocks.append(z_fs)
            nis_r_blocks.append(r_fix)
            nis_s_blocks.append(cov_pack["diag_ff"])
            nis_r_channels.append("fix")
            if ns > 0:
                nis_r_blocks.append(r_s2)
                nis_s_blocks.append(cov_pack["diag_ss"])
                nis_r_channels.append("s2")

            if idx_grad.size > 0:
                g = idx_grad
                q01_g = q01_all[g]
                k12_b, dk12 = copper_conductivity_and_drrr(t12_arr[g], cu_rrr)
                k23_b, dk23 = copper_conductivity_and_drrr(t23_arr[g], cu_rrr)
                inv_g12 = 1.0 / np.maximum(_G12_GEOM_M * k_scale * k12_b, 1e-6)
                inv_g23 = 1.0 / np.maximum(_G23_GEOM_M * k_scale * k23_b, 1e-6)

                use_z = has_zone_dh_arr[g]
                q_net = q_c_all[g] - f_bg * b0 - q_rad_arr[g] - q01_g
                q12_exact = q01_g + (_BG1_REL * f_bg) * b0 + rad_ft_arr[g] * q_rad_arr[g] - s_cp * dh_top_arr[g]
                q23_exact = q_c_all[g] - (_BG3_REL * f_bg) * b0 - rad_fb_arr[g] * q_rad_arr[g] + s_cp * dh_bot_arr[g]
                q12_qs = q01_g + (_BG1_REL * f_bg) * b0 + rad_ft_arr[g] * q_rad_arr[g] + w_top_arr[g] * q_net
                q23_qs = q_c_all[g] - (_BG3_REL * f_bg) * b0 - rad_fb_arr[g] * q_rad_arr[g] - w_bot_arr[g] * q_net
                q12 = np.where(use_z, q12_exact, q12_qs)
                q23 = np.where(use_z, q23_exact, q23_qs)

                dt12 = q12 * inv_g12
                dt23 = q23 * inv_g23
                pred_g = dt12 + dt23

                c_net = np.where(use_z, 0.0, w_top_arr[g] * inv_g12 - w_bot_arr[g] * inv_g23)
                c_q01 = inv_g12 - c_net
                c_bg = _BG1_REL * inv_g12 - _BG3_REL * inv_g23 - c_net

                jac_g = np.zeros((g.size, dim), dtype=np.float64)
                jac_g[:, n_knots + IDX_B0] = c_bg * f_bg
                jac_g[:, n_knots + IDX_BG_FIX_FRAC] = c_bg * b0 * df_bg
                jac_g[:, n_knots + IDX_LN_RAD] = (
                    rad_ft_arr[g] * inv_g12 - rad_fb_arr[g] * inv_g23 - c_net
                ) * q_rad_arr[g]
                jac_g[:, n_knots + IDX_LN_G20] = (inv_g23 + c_net) * q_c_all[g]
                jac_g[:, n_knots + IDX_CONTACT_EXP] = (inv_g23 + c_net) * dqc_dexp_all[g]
                jac_g[:, n_knots + IDX_CP_SCALE] = np.where(
                    use_z,
                    (dq01_dcp_all[g] - dh_top_arr[g]) * inv_g12 + dh_bot_arr[g] * inv_g23,
                    c_q01 * dq01_dcp_all[g],
                )
                jac_g[:, n_knots + IDX_LN_HEATER_G] = c_q01 * dq01_dgh_all[g]
                jac_g[:, n_knots + IDX_LN_POWER_GAIN] = c_q01 * dq01_dpg_all[g]
                jac_g[:, n_knots + IDX_LN_K_SCALE] = -pred_g
                jac_g[:, n_knots + IDX_CU_RRR] = (
                    -(
                        dt12 * (dk12 / np.maximum(k12_b, 1e-9))
                        + dt23 * (dk23 / np.maximum(k23_b, 1e-9))
                    )
                    * dcu_rrr
                )
                r_grad = y_grad_arr[g] - pred_g
                var_grad_eff = np.where(
                    is_restart_seg_arr[g],
                    var_grad_arr[g] + (c_q01 * dq01_dth0_all[g] * sigma_th0_arr[g]) ** 2,
                    var_grad_arr[g],
                )
                zg, gg, _ = _whiten_channel(
                    g,
                    r_grad,
                    jac_g,
                    var_grad_eff,
                    var_grad_corr_arr[g],
                    tau_s=tau_ou_eff,
                )
                z_blocks.append(zg)
                g_blocks.append(gg)
                # grad [K] enters dimensionless whitened nis_z ONLY (never Watts nis_r_blocks!)
                nis_z_blocks.append(zg)

        return {
            "G": np.vstack(g_blocks) if g_blocks else np.zeros((0, dim), dtype=np.float64),
            "z": np.concatenate(z_blocks) if z_blocks else np.zeros(0, dtype=np.float64),
            "nis_z": np.concatenate(nis_z_blocks) if nis_z_blocks else np.zeros(0, dtype=np.float64),
            "nis_r": np.concatenate(nis_r_blocks) if nis_r_blocks else np.zeros(0, dtype=np.float64),
            "nis_s": np.concatenate(nis_s_blocks) if nis_s_blocks else np.zeros(0, dtype=np.float64),
            "nis_r_channels": tuple(nis_r_channels),
            "zf": zf,
            "zs_cond": zs_cond,
            "zs_marg": zs_marg,
            "zg": zg,
            "q01_last": float(q01_all[idx_fix[-1]]) if nf > 0 else None,
            "q01_all": q01_all,
            "dq01_dcp": dq01_dcp_all,
            "dq01_dgh": dq01_dgh_all,
            "dq01_dpg": dq01_dpg_all,
            "dq01_dth0": dq01_dth0_all,
            "cart_state": cart_state_end,
        }

    def _objective(theta_cur: np.ndarray, z_vec: np.ndarray) -> float:
        p_diff = prior.R_prior @ (theta_cur - prior.mean)
        return 0.5 * (float(np.dot(p_diff, p_diff)) + float(np.dot(z_vec, z_vec)))

    # Box bounds matching _clip_physical_theta for active-set projection
    _box_bounds = (
        (n_knots + IDX_CP_SCALE, 0.25, 4.0),
        (n_knots + IDX_STAGE2_MASS, 0.02, 5.0),
        (n_knots + IDX_LN_G20, -4.0, 4.0),
        (n_knots + IDX_CONTACT_EXP, -0.5, 2.5),
        (n_knots + IDX_LN_HEATER_G, -4.0, 4.0),
        (n_knots + IDX_BG_FIX_FRAC, 0.05, 0.95),
        (n_knots + IDX_LN_RAD, -14.0, 0.0),
        (n_knots + IDX_CU_RRR, 10.0, 500.0),
        (n_knots + IDX_LN_K_SCALE, -3.0, 3.0),
        (n_knots + IDX_LN_POWER_GAIN, -0.10, 0.10),
    )

    n_outer = max(int(n_outer_var_iters), 1)
    total_iters = 0
    monotone_ok = True
    outer_used = 0
    cov_pack: dict[str, Any] = {}
    ev_cur: dict[str, Any] = {}

    for _outer in range(n_outer):
        outer_used += 1
        theta_outer_start = theta.copy()
        if nf > 0:
            _, _, _, _, dq01_dth0_ref, _ = _propagate_cart(theta)
        else:
            dq01_dth0_ref = np.zeros(m_win, dtype=np.float64)
        cov_pack = _build_cov_pack(theta, dq01_dth0_ref, compute_exact_min_eig=False)
        ev_cur = _eval_whitened(theta, cov_pack)
        obj_cur = _objective(theta, ev_cur["z"])
        obj_hist: list[float] = [obj_cur]
        lam = 1e-1 if obj_cur > 2.0 * dim else 1e-6

        for _it in range(max_iters):
            total_iters += 1
            accepted = False
            step_norm = 0.0
            A_base = np.vstack([prior.R_prior, ev_cur["G"]])
            rhs_base = np.concatenate([-prior.R_prior @ (theta - prior.mean), ev_cur["z"]])

            active_locked: set[int] = set()
            for col_idx, lo_b, hi_b in _box_bounds:
                val_c = float(theta[col_idx])
                eps_probe = max(1e-7 * max(abs(val_c), 1.0), 1e-8)
                if val_c <= lo_b + 1e-12:
                    probe = theta.copy()
                    probe[col_idx] = lo_b + eps_probe
                    if _objective(probe, _eval_whitened(probe, cov_pack)["z"]) >= obj_cur:
                        active_locked.add(col_idx)
                elif val_c >= hi_b - 1e-12:
                    probe = theta.copy()
                    probe[col_idx] = hi_b - eps_probe
                    if _objective(probe, _eval_whitened(probe, cov_pack)["z"]) >= obj_cur:
                        active_locked.add(col_idx)

            free_cols = [c for c in range(dim) if c not in active_locked]
            if not free_cols:
                break

            nu = 2.0
            step_tol_stop = min(tol * 0.1, 1e-10)
            pred_red_stop = 1e-11 * max(obj_cur, 1.0)
            for _ in range(10):
                A_lm = np.vstack([A_base, math.sqrt(lam) * prior.R_prior])
                rhs_lm = np.concatenate([rhs_base, np.zeros(dim, dtype=np.float64)])
                if len(free_cols) == dim:
                    q_mat, r_mat = np.linalg.qr(A_lm, mode="reduced")
                    step = solve_triangular(r_mat, q_mat.T @ rhs_lm, lower=False)
                else:
                    A_sub = A_lm[:, free_cols]
                    q_mat, r_mat = np.linalg.qr(A_sub, mode="reduced")
                    step_sub = solve_triangular(r_mat, q_mat.T @ rhs_lm, lower=False)
                    step = np.zeros(dim, dtype=np.float64)
                    step[free_cols] = step_sub

                cand_raw = theta + step
                cand = cand_raw.copy()
                _clip_physical_theta(cand, n_knots)
                was_clipped = not np.array_equal(cand, cand_raw)
                d_eff = cand - theta
                step_norm_cand = float(np.linalg.norm(prior.R_prior @ d_eff))
                if step_norm_cand <= step_tol_stop:
                    break
                ad = A_base @ d_eff
                pred_red = float(np.dot(rhs_base, ad) - 0.5 * np.dot(ad, ad))
                if (not was_clipped) and pred_red <= pred_red_stop:
                    break

                ev_new = _eval_whitened(cand, cov_pack)
                obj_new = _objective(cand, ev_new["z"])
                if obj_new < obj_cur:
                    actual_red = obj_cur - obj_new
                    rho = actual_red / max(pred_red, 1e-18) if pred_red > 0.0 else 0.0
                    step_norm = step_norm_cand
                    theta = cand
                    ev_cur = ev_new
                    obj_cur = obj_new
                    obj_hist.append(obj_cur)
                    if rho > 0.90:
                        lam = max(lam * 0.05, 1e-12)
                    elif rho > 0.75:
                        lam = max(lam * 0.10, 1e-12)
                    else:
                        nielsen_scale = max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                        lam = min(max(lam * nielsen_scale, 1e-12), 1e12)
                    accepted = True
                    break
                if lam >= 1e12:
                    break
                lam = min(max(lam * nu, 1e-9), 1e12)
                nu = min(nu * 2.0, 64.0)

            if not accepted:
                break
            if step_norm < tol and lam <= 1.0:
                break

        if not all(obj_hist[i + 1] <= obj_hist[i] for i in range(len(obj_hist) - 1)):
            monotone_ok = False
        outer_shift = float(np.linalg.norm(prior.R_prior @ (theta - theta_outer_start)))
        if (_outer >= 1 and outer_shift < 1e-4) or (
            _outer == 0 and theta_init is not None and outer_shift < 1e-5
        ):
            break

    if nf > 0 and (compute_mixture_summary or (nf + ns) <= 200):
        cov_pack["min_eig"] = float(np.linalg.eigvalsh(cov_pack["sig_joint"])[0])

    G_mat = ev_cur["G"]
    z_vec = ev_cur["z"]
    A_final = np.vstack([prior.R_prior, G_mat])
    _, R_laplace = np.linalg.qr(A_final, mode="reduced")
    signs = np.where(np.diag(R_laplace) >= 0.0, 1.0, -1.0)
    R_laplace = signs[:, None] * R_laplace
    cov_laplace = _cov_from_r(R_laplace)
    theta_mode_saved = theta.copy()
    R_final = R_laplace.copy()
    cov_raw = cov_laplace.copy()

    # Build exact O(dim^2) bilinear sufficient statistics with JOINT L_fs^-1 g_nl_comb whitening!
    g_nl_blocks: list[np.ndarray] = []
    if idx_tot.size > 0:
        g_nl_blocks.append(np.zeros(idx_tot.size, dtype=np.float64))
    if nf > 0:
        s_cp_m = max(float(theta_mode_saved[n_knots + IDX_CP_SCALE]), 0.25)
        m_s2_m = max(float(theta_mode_saved[n_knots + IDX_STAGE2_MASS]), 0.02)
        k_scale_m = math.exp(float(np.clip(theta_mode_saved[n_knots + IDX_LN_K_SCALE], -3.0, 3.0)))
        cu_rrr_m = float(np.clip(theta_mode_saved[n_knots + IDX_CU_RRR], 10.0, 500.0))
        c_s2_true_m = m_s2_m * c_s2_cu_arr + s_cp_m * c_s2_ss_arr
        kappa_s2_m = np.maximum(c_s2_true_m / c_s2_nom_arr, 0.1)

        g_nl_f_raw = np.full(nf, -1.0 / s_cp_m, dtype=np.float64)
        g_nl_s_raw = (1.0 / kappa_s2_m[idx_s2]) if ns > 0 else np.zeros(0, dtype=np.float64)

        if use_joint_gnl_whitening:
            if cov_pack["order"] == "fix_then_s2":
                g_nl_comb = np.concatenate([g_nl_f_raw, g_nl_s_raw]) if ns > 0 else g_nl_f_raw
            else:
                g_nl_comb = np.concatenate([g_nl_s_raw, g_nl_f_raw]) if ns > 0 else g_nl_f_raw
            g_nl_blocks.append(solve_triangular(cov_pack["L_joint"], g_nl_comb, lower=True))
        else:
            # Uncoupled 1D whitening retained ONLY for negative-control ablation tests
            gf_1d = solve_triangular(cov_pack["L_ff"], g_nl_f_raw, lower=True)
            gs_1d = solve_triangular(cov_pack["L_ss"], g_nl_s_raw, lower=True) if ns > 0 else np.zeros(0, dtype=np.float64)
            if cov_pack["order"] == "fix_then_s2":
                g_nl_blocks.append(np.concatenate([gf_1d, gs_1d]))
            else:
                g_nl_blocks.append(np.concatenate([gs_1d, gf_1d]))

        if idx_grad.size > 0:
            g_i = idx_grad
            k12_m, _ = copper_conductivity_and_drrr(t12_arr[g_i], cu_rrr_m)
            k23_m, _ = copper_conductivity_and_drrr(t23_arr[g_i], cu_rrr_m)
            inv_g12_m = 1.0 / np.maximum(_G12_GEOM_M * k_scale_m * k12_m, 1e-6)
            inv_g23_m = 1.0 / np.maximum(_G23_GEOM_M * k_scale_m * k23_m, 1e-6)
            use_z_m = has_zone_dh_arr[g_i]
            c_net_m = np.where(
                use_z_m, 0.0, w_top_arr[g_i] * inv_g12_m - w_bot_arr[g_i] * inv_g23_m
            )
            c_q01_m = inv_g12_m - c_net_m
            c_bg_m = _BG1_REL * inv_g12_m - _BG3_REL * inv_g23_m - c_net_m
            var_grad_eff_m = np.where(
                is_restart_seg_arr[g_i],
                var_grad_arr[g_i] + (c_q01_m * ev_cur["dq01_dth0"][g_i] * sigma_th0_arr[g_i]) ** 2,
                var_grad_arr[g_i],
            )
            _, g_nl_grad, _ = _whiten_channel(
                g_i,
                np.zeros(g_i.size, dtype=np.float64),
                c_bg_m[:, None],
                var_grad_eff_m,
                var_grad_corr_arr[g_i],
                tau_s=tau_ou_eff,
            )
            g_nl_blocks.append(g_nl_grad[:, 0])

    g_nl_vec = np.concatenate(g_nl_blocks) if g_nl_blocks else np.zeros(0, dtype=np.float64)
    g_nl_full = np.concatenate([np.zeros(dim, dtype=np.float64), g_nl_vec])
    rhs_0 = np.concatenate([-prior.R_prior @ (theta_mode_saved - prior.mean), z_vec])
    h_raw = A_final.T @ A_final
    quad_stats = _BilinearQuadStats(
        H_full=0.5 * (h_raw + h_raw.T),
        b_full=A_final.T @ rhs_0,
        v_ag_full=A_final.T @ g_nl_full,
        r0_r0=float(np.dot(rhs_0, rhs_0)),
        g2=float(np.dot(g_nl_full, g_nl_full)),
        g_r0=float(np.dot(g_nl_full, rhs_0)),
    )

    mixture_summary: QuadratureMixtureSummary | None = None
    mixture_components: QuadratureMixtureComponents | None = None
    if nf > 0:
        comp_holder: list[QuadratureMixtureComponents] = []
        th_q, cov_q, r_q, applied, mixture_summary = _run_1d_quadrature_from_stats(
            stats=quad_stats,
            theta_lin=theta_mode_saved,
            cov_laplace=cov_laplace,
            prior=prior,
            grid_profile=grid_profile,
            compute_mixture_summary=compute_mixture_summary,
            t_screen_ref_k=t_screen_ref_k,
            return_mixture_components=return_mixture_components,
            _components_out=comp_holder if return_mixture_components else None,
        )
        if applied:
            theta, cov_raw, R_final = th_q, cov_q, r_q
            if comp_holder:
                mixture_components = comp_holder[0]

    nis_z = ev_cur["nis_z"]
    nis_raw = ev_cur["nis_r"]
    nis_vars = ev_cur["nis_s"]
    nis_full_val = float(np.mean(nis_z**2)) if nis_z.size > 0 else 0.0
    nis_fix_val = float(np.mean(ev_cur["zf"] ** 2)) if ev_cur["zf"].size > 0 else 0.0
    nis_s2_cond_val = float(np.mean(ev_cur["zs_cond"] ** 2)) if ev_cur["zs_cond"].size > 0 else 0.0
    nis_s2_marg_val = float(np.mean(ev_cur["zs_marg"] ** 2)) if ev_cur["zs_marg"].size > 0 else 0.0
    nis_grad_val = float(np.mean(ev_cur["zg"] ** 2)) if ev_cur["zg"].size > 0 else 0.0

    nis_chi2, miscal, inflated, infl_factor, disc_sd = _evaluate_miscalibration(
        nis_z,
        nis_raw,
        nis_vars,
        int(nis_z.size),
        nis_full_val,
    )

    snap = _make_belief_snapshot(
        now_s=now_s,
        unique_conversions=unique_conversions,
        prior=prior,
        theta=theta,
        raw_cov=cov_raw,
        visited_mask=visited,
        nis_chi2=nis_chi2,
        miscalibration_flag=miscal,
        covariance_inflated=inflated,
        inflation_factor=infl_factor,
        discrepancy_sd_w=disc_sd,
        relin_count=relin_count,
        last_map_relin_s=now_s,
        latest_window=windows[-1],
        latest_q01_bar_w=ev_cur["q01_last"],
    )
    relin_sync_pack: dict[str, Any] | None = None
    if _return_relin_sync:
        relin_sync_pack = {
            "aux": aux,
            "cart_state": copy.copy(ev_cur["cart_state"]),
            "q01_all": ev_cur["q01_all"],
            "dq01_dcp": ev_cur["dq01_dcp"],
            "dq01_dgh": ev_cur["dq01_dgh"],
            "dq01_dpg": ev_cur["dq01_dpg"],
            "dq01_dth0": ev_cur["dq01_dth0"],
        }

    return MapLaplaceResult(
        theta_map=theta,
        cov=cov_raw,
        R_factor=R_final,
        nis_chi2=nis_chi2,
        miscalibration_flag=miscal,
        covariance_inflated=inflated,
        inflation_factor=infl_factor,
        discrepancy_sd_w=disc_sd,
        relin_iters=total_iters,
        n_windows=len(windows),
        visited_mask=visited,
        snapshot=snap,
        theta_mode=theta_mode_saved,
        R_lin_factor=R_laplace,
        mixture_summary=mixture_summary,
        mixture_components=mixture_components,
        monotone_descent=monotone_ok,
        _quad_stats=quad_stats,
        nis_fix=nis_fix_val,
        nis_s2_given_fix=nis_s2_cond_val,
        nis_s2_marginal=nis_s2_marg_val,
        nis_grad=nis_grad_val,
        nis_r_channels=ev_cur["nis_r_channels"],
        outer_var_passes=outer_used,
        min_eig_sigma_fs=(None if cov_pack["min_eig"] is None else float(cov_pack["min_eig"])),
        min_chol_diag_sq_sigma_fs=float(cov_pack["min_chol_diag_sq"]),
        _relin_sync=relin_sync_pack,
    )


def batch_map_laplace(
    ledger: ObservationLedger,
    config: PlantConfig,
    *,
    prior: PriorSpec | None = None,
    noise: NoiseModelConfig | None = None,
    target_window_s: float | None = None,
    now_s: float | None = None,
    reorder_hold_s: float = 0.0,
    edge_period_s: float = 1.0,
    clock_ticks_s: Sequence[float] | None = None,
    flush_final: bool = True,
) -> MapLaplaceResult:
    """Offline retrospective exact batch MAP + Laplace on a recorded ObservationLedger.

    Uses `prior` ONCE and every causal observation ONCE (never double-counts prior).
    When `now_s` is provided, strictly filters `ledger.events` and `ledger.bad_events`
    to `available_time_s <= now_s` (causality prefix).
    When `clock_ticks_s` is provided, performs exact causal tick-by-tick replay (advancing
    the reorder-hold clock and ingesting good/bad events causally at each tick, including
    idle ticks) rather than event-driven final retrospective aggregation.
    """
    pr = prior if prior is not None else build_prior_from_assembly(config.assembly_prior)
    nm = noise if noise is not None else NoiseModelConfig(
        target_window_span_k=config.target_resolution_k
    )
    builder = _CausalWindowBuilder(
        config,
        nm,
        t_grid_k=pr.t_grid_k,
        reorder_hold_s=reorder_hold_s,
        edge_period_s=edge_period_s,
    )
    if now_s is not None:
        if not math.isfinite(now_s):
            raise ValueError(f"now_s must be finite, got {now_s}")
        cutoff = float(now_s)
        events = tuple(ev for ev in ledger.events if ev.available_time_s <= cutoff + 1e-12)
        bad_records = tuple(
            rec for rec in ledger.bad_event_records if rec[2] <= cutoff + 1e-12
        )
        t_now = cutoff
        n_unique = len(events)
    else:
        events = ledger.events
        bad_records = ledger.bad_event_records
        t_now = float(events[-1].available_time_s) if events else 0.0
        n_unique = ledger.unique_count

    windows: list[WindowSummary] = []
    if clock_ticks_s is not None:
        ticks = sorted(
            float(t)
            for t in clock_ticks_s
            if math.isfinite(float(t)) and (now_s is None or float(t) <= t_now + 1e-12)
        )
        if ticks:
            t_now = max(t_now, ticks[-1]) if now_s is None else t_now
        ev_sorted = sorted(
            events,
            key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id, e.source_id),
        )
        bad_sorted = sorted(bad_records, key=lambda rec: (rec[2], rec[1], rec[0]))
        ev_idx = 0
        bad_idx = 0
        for t_tick in ticks:
            builder.advance_clock_s(t_tick)
            tick_bad: list[tuple[str, float]] = []
            while bad_idx < len(bad_sorted) and bad_sorted[bad_idx][2] <= t_tick + 1e-12:
                tick_bad.append((bad_sorted[bad_idx][0], bad_sorted[bad_idx][1]))
                bad_idx += 1
            if tick_bad:
                builder.record_bad_events(tick_bad)
            tick_ev: list[InputEvent] = []
            while ev_idx < len(ev_sorted) and ev_sorted[ev_idx].available_time_s <= t_tick + 1e-12:
                tick_ev.append(ev_sorted[ev_idx])
                ev_idx += 1
            if tick_ev:
                tick_ev.sort(
                    key=lambda e: (e.sample_time_s, e.available_time_s, e.channel, e.conversion_id, e.source_id)
                )
                for ev in tick_ev:
                    builder.ingest_event(ev)
            windows.extend(builder.try_seal_windows(target_duration_s=target_window_s))
        if flush_final:
            builder.advance_clock_s(t_now)
            windows.extend(
                builder.try_seal_windows(target_duration_s=target_window_s, flush_final=True)
            )
    else:
        bad_ev = tuple((ch, t_s) for ch, t_s, _ in bad_records)
        if bad_ev:
            builder.record_bad_events(bad_ev)
        idx = 0
        n_ev = len(events)
        while idx < n_ev:
            t_avail = events[idx].available_time_s
            builder.advance_clock_s(t_avail)
            while idx < n_ev and abs(events[idx].available_time_s - t_avail) <= 1e-12:
                builder.ingest_event(events[idx])
                idx += 1
            windows.extend(builder.try_seal_windows(target_duration_s=target_window_s))
        if flush_final:
            builder.advance_clock_s(t_now)
            # Flush any final bracket-waiting window at ledger end
            windows.extend(
                builder.try_seal_windows(target_duration_s=target_window_s, flush_final=True)
            )

    return solve_map_laplace(
        windows=windows,
        prior=pr,
        noise=nm,
        t2_samples_k=builder.all_t2_values,
        target_resolution_k=config.target_resolution_k,
        now_s=t_now,
        unique_conversions=n_unique,
        relin_count=1 if windows else 0,
    )


# ---------------------------------------------------------------------------
# Online Sequential Bayesian Estimator (implements BeliefEstimatorProtocol)
# ---------------------------------------------------------------------------


class SequentialBayesianEstimator:
    """Fast online joint sequential Bayesian estimator (SRIF + periodic MAP relin).

    Implements `BeliefEstimatorProtocol`:
    - `reset(config: PlantConfig | None = None) -> None`
    - `update(state, new_events, ledger=None, *, target_window_s=None) -> BeliefSnapshot`
    - `snapshot() -> BeliefSnapshot`
    - `retrospective_map(now_s=None) -> MapLaplaceResult`

    Guarantees:
    - Reads `config.assembly_prior` on `reset(config)` unless an explicit `prior` was injected.
    - Fixed joint dimension `len(t_grid_k) + 9 = 22` with full cross-covariance.
    - Strict causality check (`ev.available_time_s <= state.now_s`) & exact deduplication.
    - Symmetric strictly positive-definite covariance via square-root QR updates.
    - Honest NIS miscalibration detection with SPD covariance inflation & discrepancy floor.
    """

    def __init__(
        self,
        config: PlantConfig | None = None,
        *,
        prior: PriorSpec | None = None,
        t_grid_k: Sequence[float] | None = None,
        noise: NoiseModelConfig | None = None,
        relin_every_windows: int = 24,
        relin_step_tol: float = 0.85,
        target_window_s: float | None = None,
        declared_power_channels: Sequence[str] = (),
        exclude_intervals: Sequence[tuple[float, float]] = (),
        power_max_gap_s: float | None = None,
        power_max_gap_by_channel: Mapping[str, float] | None = None,
        reorder_hold_s: float = 0.0,
        edge_period_s: float = 1.0,
        symmetric_tf_edge: bool = True,
        online_grid_profile: QuadratureGridProfile = "online",
        freeze_grid_profile: QuadratureGridProfile = "freeze",
        use_q2_eiv: bool = True,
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
        self._explicit_prior = prior
        self._t_grid_k: tuple[float, ...] | None = validated_grid
        self._explicit_noise = noise
        self._config = config if config is not None else PlantConfig()
        self._relin_every = max(int(relin_every_windows), 1)
        self._relin_step_tol = float(relin_step_tol)
        self._target_window_s = target_window_s
        self._declared_power_channels: tuple[str, ...] = tuple(declared_power_channels)
        self._exclude_intervals: tuple[tuple[float, float], ...] = tuple(
            _validate_exclude_intervals(exclude_intervals)
        )
        self._power_max_gap_s: float | None = (
            None if power_max_gap_s is None else float(power_max_gap_s)
        )
        self._power_max_gap_by_channel: dict[str, float] = {
            _normalize_channel(ch): float(gap_s)
            for ch, gap_s in (power_max_gap_by_channel or {}).items()
        }
        self._reorder_hold_s: float = _require_non_negative_finite("reorder_hold_s", reorder_hold_s)
        self._edge_period_s: float = _require_non_negative_finite("edge_period_s", edge_period_s)
        self._symmetric_tf_edge: bool = bool(symmetric_tf_edge)
        self._online_grid_profile: QuadratureGridProfile = online_grid_profile
        self._freeze_grid_profile: QuadratureGridProfile = freeze_grid_profile
        self._use_q2_eiv: bool = bool(use_q2_eiv)
        self._latest_mixture_summary: QuadratureMixtureSummary | None = None
        self._latest_mixture_components: QuadratureMixtureComponents | None = None
        self.reset(self._config)

    def reset(self, config: PlantConfig | None = None) -> None:
        if config is not None:
            self._config = config
        self._prior = (
            self._explicit_prior
            if self._explicit_prior is not None
            else build_prior_from_assembly(
                self._config.assembly_prior,
                t_grid_k=self._t_grid_k,
            )
        )
        self._noise = (
            self._explicit_noise
            if self._explicit_noise is not None
            else NoiseModelConfig(target_window_span_k=self._config.target_resolution_k)
        )
        dim = self._prior.dim
        self._seen_keys: set[tuple[str, str, int]] = set()
        self._unique_count: int = 0
        self._builder = _CausalWindowBuilder(
            self._config,
            self._noise,
            t_grid_k=self._prior.t_grid_k,
            declared_power_channels=self._declared_power_channels,
            exclude_intervals=self._exclude_intervals,
            power_max_gap_s=self._power_max_gap_s,
            power_max_gap_by_channel=self._power_max_gap_by_channel,
            reorder_hold_s=self._reorder_hold_s,
            edge_period_s=self._edge_period_s,
            symmetric_tf_edge=self._symmetric_tf_edge,
        )
        self._windows: list[WindowSummary] = []
        self._aux_cache: _IncrementalWindowNoiseAuxCache = _IncrementalWindowNoiseAuxCache()
        self._joint_whitener: _Joint2x2OuWhitenerState = _Joint2x2OuWhitenerState()
        self._whiteners: dict[str, _OuWhitenerState] = {
            "tot": _OuWhitenerState(),
            "grad": _OuWhitenerState(),
        }
        self._g_nl_whiteners: dict[str, _OuWhitenerState] = {
            "tot": _OuWhitenerState(),
            "grad": _OuWhitenerState(),
        }
        self._last_seg_id: int | None = None
        self._last_fix_seg_id: int | None = None
        self._last_chan_seg_id: dict[str, int] = {}
        self._seg_first_power: dict[int, float] = {}
        m_cu_node0_est, *_ = resolve_fixture_cu_masses(
            self._prior.assembly_prior.fixture_mass_cu_kg_mean,
            self._noise,
        )
        self._node0_table: FastNode0EnthalpyTable = _get_node0_table(
            m_cu_node0_est, self._noise.ss304_fixture_kg
        )
        self._sigma_th0_k: float = max(float(self._prior.assembly_prior.initial_heater_temp_sd_k), 0.0)
        self._cart_state: UnifiedCartridgeState = UnifiedCartridgeState()
        self._latest_q01_bar_w: float | None = None

        # Strictly separated internal linearized SRIF vs published marginalized posterior
        self._R_lin: np.ndarray = self._prior.R_prior.copy()
        self._rhs_lin: np.ndarray = np.zeros(dim, dtype=np.float64)
        self._cov_lin: np.ndarray = _cov_from_r(self._R_lin)
        self._theta_lin: np.ndarray = self._prior.mean.copy()
        self._theta_lin_post: np.ndarray = self._prior.mean.copy()
        self._theta_lin_post_at_relin: np.ndarray = self._prior.mean.copy()
        h0 = self._prior.R_prior.T @ self._prior.R_prior
        self._quad_stats: _BilinearQuadStats = _BilinearQuadStats(
            H_full=0.5 * (h0 + h0.T),
            b_full=np.zeros(dim, dtype=np.float64),
            v_ag_full=np.zeros(dim, dtype=np.float64),
            r0_r0=0.0,
            g2=0.0,
            g_r0=0.0,
        )

        self._R: np.ndarray = self._prior.R_prior.copy()
        self._rhs: np.ndarray = np.zeros(dim, dtype=np.float64)
        self._theta_mean: np.ndarray = self._prior.mean.copy()
        self._cov_raw: np.ndarray = _cov_from_r(self._R)
        self._latest_mixture_summary = None
        self._latest_map_result: MapLaplaceResult | None = None

        # Strictly separated immutable predictive online NIS vs post-fit batch NIS histories
        self._pred_nis_history: list[float] = []
        self._pred_raw_resids: list[float] = []
        self._pred_var_totals: list[float] = []
        self._postfit_nis_history: list[float] = []
        # Legacy aliases kept strictly bound to immutable predictive history (never overwritten by post-fit)
        self._nis_history: list[float] = self._pred_nis_history
        self._raw_resids: list[float] = self._pred_raw_resids
        self._var_totals: list[float] = self._pred_var_totals
        self._miscalibration_ever_triggered: bool = False
        self._max_rolling_predictive_nis: float = 0.0
        self._max_rolling_predictive_nis_window_idx: int | None = None
        self._postfit_map_nis_chi2: float = 0.0
        self._postfit_miscalibration_flag: bool = False
        self._nis_chi2: float = 0.0
        self._miscalibration_flag: bool = False
        self._covariance_inflated: bool = False
        self._inflation_factor: float = 1.0
        self._discrepancy_sd_w: float = 0.0
        self._relin_count: int = 0
        self._last_relin_s: float = 0.0
        self._t2_at_last_relin_k: float = float(self._config.t_init_k)
        self._windows_since_relin: int = 0
        self._now_s: float = 0.0
        self._visited_mask: tuple[bool, ...] = tuple(False for _ in self._prior.t_grid_k)
        self._latest_mixture_components = None
        self._cached_snapshot: BeliefSnapshot = self._build_snapshot()

    @property
    def latest_mixture_summary(self) -> QuadratureMixtureSummary | None:
        return self._latest_mixture_summary

    @property
    def latest_mixture_components(self) -> QuadratureMixtureComponents | None:
        return self._latest_mixture_components

    @property
    def latest_map_result(self) -> MapLaplaceResult | None:
        return self._latest_map_result

    @property
    def online_predictive_nis_chi2(self) -> float:
        """Mean online predictive NIS (full joint I + G P G^T), immutable across relinearize."""
        if not self._pred_nis_history:
            return 0.0
        return float(np.mean(self._pred_nis_history))

    @property
    def postfit_nis_chi2(self) -> float:
        """Mean post-fit NIS from the latest MAP relinearization, separated from predictive NIS."""
        if not self._postfit_nis_history:
            return 0.0
        return float(np.mean(self._postfit_nis_history))

    @property
    def postfit_map_nis_chi2(self) -> float:
        """Latest batch MAP post-fit NIS statistic, strictly separated from predictive alarm."""
        return float(self._postfit_map_nis_chi2)

    @property
    def postfit_miscalibration_flag(self) -> bool:
        """Latest batch MAP post-fit miscalibration flag, strictly separated from predictive alarm."""
        return bool(self._postfit_miscalibration_flag)

    def _evaluate_predictive_miscalibration(
        self,
    ) -> tuple[float, bool, bool, float, float]:
        """Evaluate live miscalibration/inflation strictly from immutable predictive history."""
        if not self._pred_nis_history:
            return 0.0, False, False, 1.0, 0.0
        recent_n = min(len(self._pred_nis_history), 16)
        rolling_nis = float(np.mean(self._pred_nis_history[-recent_n:]))
        nis_all = np.sqrt(np.asarray(self._pred_nis_history, dtype=np.float64))
        raw_arr = np.asarray(self._pred_raw_resids, dtype=np.float64)
        var_arr = np.asarray(self._pred_var_totals, dtype=np.float64)
        return _evaluate_miscalibration(
            nis_all,
            raw_arr,
            var_arr,
            len(self._pred_nis_history),
            rolling_nis,
        )

    @property
    def miscalibration_ever_triggered(self) -> bool:
        """Latched indicator: True if predictive or MAP miscalibration alarm ever fired during run."""
        return bool(self._miscalibration_ever_triggered)

    @property
    def max_rolling_predictive_nis(self) -> float:
        """Peak rolling (<=16-component) predictive NIS observed across all sealed windows."""
        return float(self._max_rolling_predictive_nis)

    @property
    def max_rolling_predictive_nis_window_idx(self) -> int | None:
        """Window index where `max_rolling_predictive_nis` was observed (None if no windows)."""
        return self._max_rolling_predictive_nis_window_idx

    def _dyn_contact_scales(
        self, theta_ref: np.ndarray, w: WindowSummary
    ) -> tuple[float, float, float]:
        """Dynamic (a_f = G_c/s_cp, a_s = G_c/kappa_s2, b_s = (G_c + Q_2'(T_2))/kappa_s2)."""
        n_k = self._prior.n_knots
        g20 = math.exp(float(np.clip(theta_ref[n_k + IDX_LN_G20], -4.0, 4.0)))
        cexp = float(np.clip(theta_ref[n_k + IDX_CONTACT_EXP], -0.5, 2.5))
        s_cp = max(float(theta_ref[n_k + IDX_CP_SCALE]), 0.25)
        m_s2 = max(float(theta_ref[n_k + IDX_STAGE2_MASS]), 0.02)
        t34_ratio = max(float(w.t34_mid_k) / 20.0, 0.05)
        g_c = g20 * (t34_ratio**cexp)
        c_s2_nom = max(
            float(w.nominal_stage2_mass_cu_kg) * float(w.c_s2_cu_per_kg_j_per_k)
            + float(w.c_s2_ss_nom_j_per_k),
            1e-6,
        )
        c_s2_true = m_s2 * float(w.c_s2_cu_per_kg_j_per_k) + s_cp * float(w.c_s2_ss_nom_j_per_k)
        kappa_s2 = max(c_s2_true / c_s2_nom, 0.1)
        dq2_dt = (
            window_mean_q2_slope(w, theta_ref[:n_k], self._prior.t_grid_k)
            if (self._use_q2_eiv and w.in_q2_domain)
            else 0.0
        )
        return float(g_c / s_cp), float(g_c / kappa_s2), float((g_c + dq2_dt) / kappa_s2)

    def _min_valid_now_s(self, *, extra_windows: Sequence[WindowSummary] = ()) -> float:
        """Causal lower bound on valid `now_s`: max of live clock, windows, and builder buffers."""
        lb = float(self._now_s)
        if self._windows:
            w_end = max(float(w.t_end_s) for w in self._windows)
            if math.isfinite(w_end):
                lb = max(lb, w_end)
        if extra_windows:
            ex_end = max(float(w.t_end_s) for w in extra_windows)
            if math.isfinite(ex_end):
                lb = max(lb, ex_end)
        b_max = self._builder.max_ingested_time_s()
        if math.isfinite(b_max):
            lb = max(lb, b_max)
        return lb

    def _validate_causal_now_s(
        self,
        now_s: float | None,
        *,
        caller: str,
        extra_windows: Sequence[WindowSummary] = (),
    ) -> float:
        """Validate `now_s` against bool/non-finite inputs and causal backdating."""
        min_valid = self._min_valid_now_s(extra_windows=extra_windows)
        if now_s is None:
            return max(float(self._now_s), min_valid)
        if (
            isinstance(now_s, bool)
            or not isinstance(now_s, (int, float))
            or not math.isfinite(float(now_s))
        ):
            raise ValueError(f"{caller}_nonfinite_or_invalid_now_s: got {now_s!r}")
        t_now = float(now_s)
        if t_now < min_valid - 1e-9:
            raise ValueError(
                f"{caller}_backdated_now_s: {t_now:.9f} < causal floor {min_valid:.9f}"
            )
        return t_now

    def freeze_summary(
        self,
        *,
        now_s: float | None = None,
        t_screen_ref_k: float | None = None,
        grid_profile: QuadratureGridProfile | None = None,
        relinearize_first: bool = False,
        return_mixture_components: bool = False,
    ) -> QuadratureMixtureSummary | None:
        """Compute exact freeze-time asymmetric quantiles `[q05, q50, q95]` & 3rd moments."""
        t_now = self._validate_causal_now_s(now_s, caller="freeze_summary")
        prof = grid_profile if grid_profile is not None else self._freeze_grid_profile
        if relinearize_first and self._windows:
            saved_freeze = self._freeze_grid_profile
            self._freeze_grid_profile = prof
            try:
                self.relinearize(
                    now_s=t_now,
                    compute_mixture_summary=True,
                    t_screen_ref_k=t_screen_ref_k,
                    return_mixture_components=return_mixture_components,
                )
            finally:
                self._freeze_grid_profile = saved_freeze
            return self._latest_mixture_summary
        cov_lap = _cov_from_r(self._R_lin)
        comp_holder: list[QuadratureMixtureComponents] = []
        _, _, _, applied, summary = _run_1d_quadrature_from_stats(
            stats=self._quad_stats,
            theta_lin=self._theta_lin,
            cov_laplace=cov_lap,
            prior=self._prior,
            grid_profile=prof,
            compute_mixture_summary=True,
            t_screen_ref_k=t_screen_ref_k,
            return_mixture_components=return_mixture_components,
            _components_out=comp_holder if return_mixture_components else None,
        )
        if applied:
            self._latest_mixture_summary = summary
            if return_mixture_components:
                self._latest_mixture_components = comp_holder[0] if comp_holder else None
        return summary if applied else None

    @property
    def prior(self) -> PriorSpec:
        return self._prior

    @property
    def noise(self) -> NoiseModelConfig:
        return self._noise

    @property
    def posterior_mean(self) -> np.ndarray:
        return self._theta_mean.copy()

    @property
    def posterior_cov(self) -> np.ndarray:
        return _inflated_spd_cov(
            raw_cov=self._cov_raw,
            prior=self._prior,
            visited_mask=self._visited_mask,
            inflation_factor=self._inflation_factor,
            discrepancy_sd_w=self._discrepancy_sd_w,
        )

    @property
    def raw_posterior_cov(self) -> np.ndarray:
        return self._cov_raw.copy()

    @property
    def windows(self) -> tuple[WindowSummary, ...]:
        return tuple(self._windows)

    @property
    def sealed_raw_t_end(self) -> float | None:
        return self._builder.sealed_raw_t_end

    @property
    def sealed_boundaries(self) -> tuple[SealedBoundaryRecord, ...]:
        return self._builder.sealed_boundaries

    @property
    def late_after_seal_t2_count(self) -> int:
        return self._builder.late_after_seal_t2_count

    @property
    def late_after_seal_aux_count(self) -> int:
        return self._builder.late_after_seal_aux_count

    @property
    def late_after_seal_count(self) -> int:
        return self._builder.late_after_seal_count

    @property
    def late_sample_order_count(self) -> int:
        return self._builder.late_sample_order_count

    @property
    def latest_cooling_rate_k_per_s(self) -> float:
        return self._builder.latest_cooling_rate_k_per_s()

    def _build_snapshot(self) -> BeliefSnapshot:
        return _make_belief_snapshot(
            now_s=self._now_s,
            unique_conversions=self._unique_count,
            prior=self._prior,
            theta=self._theta_mean,
            raw_cov=self._cov_raw,
            visited_mask=self._visited_mask,
            nis_chi2=self._nis_chi2,
            miscalibration_flag=self._miscalibration_flag,
            covariance_inflated=self._covariance_inflated,
            inflation_factor=self._inflation_factor,
            discrepancy_sd_w=self._discrepancy_sd_w,
            relin_count=self._relin_count,
            last_map_relin_s=self._last_relin_s,
            latest_window=self._windows[-1] if self._windows else None,
            latest_q01_bar_w=self._latest_q01_bar_w,
        )

    def snapshot(self) -> BeliefSnapshot:
        return self._cached_snapshot

    def retrospective_map(
        self,
        now_s: float | None = None,
        *,
        t_screen_ref_k: float | None = None,
        grid_profile: QuadratureGridProfile | None = None,
        compute_mixture_summary: bool = True,
        return_mixture_components: bool = False,
    ) -> MapLaplaceResult:
        """Compute exact retrospective full-record MAP + Laplace + 1D quadrature (uses prior ONCE).

        Operates strictly on a deep copy of `_builder` so final-window flushing NEVER mutates
        the live online builder, cursor, sealed boundaries, or `_windows` state.
        """
        t_now = self._validate_causal_now_s(now_s, caller="retrospective_map")
        builder_copy = copy.deepcopy(self._builder)
        builder_copy.advance_clock_s(t_now)
        extra = builder_copy.try_seal_windows(
            target_duration_s=self._target_window_s, flush_final=True
        )
        t_now = self._validate_causal_now_s(
            now_s, caller="retrospective_map", extra_windows=extra
        )
        all_windows = list(self._windows) + extra
        prof = grid_profile if grid_profile is not None else self._freeze_grid_profile
        res = solve_map_laplace(
            windows=all_windows,
            prior=self._prior,
            noise=self._noise,
            t2_samples_k=builder_copy.all_t2_values,
            target_resolution_k=self._config.target_resolution_k,
            now_s=t_now,
            unique_conversions=self._unique_count,
            theta_init=self._theta_lin_post,
            relin_count=max(self._relin_count, 1) if all_windows else 0,
            grid_profile=prof,
            compute_mixture_summary=compute_mixture_summary,
            t_screen_ref_k=t_screen_ref_k,
            return_mixture_components=return_mixture_components,
            use_q2_eiv=self._use_q2_eiv,
        )
        self._latest_map_result = res
        if compute_mixture_summary and res.mixture_summary is not None:
            self._latest_mixture_summary = res.mixture_summary
        if return_mixture_components:
            self._latest_mixture_components = res.mixture_components
        return res

    def relinearize(
        self,
        now_s: float | None = None,
        *,
        max_iters: int | None = None,
        tol: float | None = None,
        n_outer_var_iters: int | None = None,
        compute_mixture_summary: bool = False,
        t_screen_ref_k: float | None = None,
        return_mixture_components: bool = False,
        _from_online_update: bool = False,
    ) -> BeliefSnapshot:
        """Run exact prior-whitened LM MAP re-linearization without polluting `_R_lin`."""
        t_now = self._validate_causal_now_s(now_s, caller="relinearize")
        if not self._windows:
            return self._cached_snapshot
        prof = (
            self._freeze_grid_profile
            if (compute_mixture_summary or return_mixture_components)
            else self._online_grid_profile
        )
        max_iters_eff = (
            int(max_iters) if max_iters is not None else (12 if compute_mixture_summary else 6)
        )
        tol_eff = float(tol) if tol is not None else (1e-6 if compute_mixture_summary else 1e-4)
        n_outer_eff = (
            int(n_outer_var_iters)
            if n_outer_var_iters is not None
            else (4 if compute_mixture_summary else 2)
        )
        res = solve_map_laplace(
            windows=self._windows,
            prior=self._prior,
            noise=self._noise,
            t2_samples_k=self._builder.all_t2_values,
            target_resolution_k=self._config.target_resolution_k,
            now_s=t_now,
            unique_conversions=self._unique_count,
            theta_init=self._theta_lin_post,
            max_iters=max_iters_eff,
            tol=tol_eff,
            relin_count=self._relin_count + 1,
            grid_profile=prof,
            compute_mixture_summary=compute_mixture_summary,
            t_screen_ref_k=t_screen_ref_k,
            return_mixture_components=return_mixture_components,
            n_outer_var_iters=n_outer_eff,
            use_q2_eiv=self._use_q2_eiv,
            _aux_cache=self._aux_cache,
            _return_relin_sync=True,
        )
        self._latest_map_result = res
        self._theta_mean = res.theta_map.copy()
        self._theta_lin = (
            res.theta_mode.copy() if res.theta_mode is not None else res.theta_map.copy()
        )
        self._R = res.R_factor.copy()
        self._rhs = self._R @ (self._theta_mean - self._prior.mean)
        self._cov_raw = res.cov.copy()

        # Strictly initialize linearized SRIF state from pure Laplace factor + residual gradient
        self._R_lin = (
            res.R_lin_factor.copy() if res.R_lin_factor is not None else res.R_factor.copy()
        )
        if res._quad_stats is not None:
            self._rhs_lin = self._R_lin @ (self._theta_lin - self._prior.mean) + solve_triangular(
                self._R_lin.T, res._quad_stats.b_full, lower=True
            )
            self._quad_stats = res._quad_stats.copy()
        else:
            self._rhs_lin = self._R_lin @ (self._theta_lin - self._prior.mean)
            h_pr = self._prior.R_prior.T @ self._prior.R_prior
            pd0 = -self._prior.R_prior @ (self._theta_lin - self._prior.mean)
            self._quad_stats = _BilinearQuadStats(
                H_full=0.5 * (h_pr + h_pr.T),
                b_full=self._prior.R_prior.T @ pd0,
                v_ag_full=np.zeros(self._prior.dim, dtype=np.float64),
                r0_r0=float(np.dot(pd0, pd0)),
                g2=0.0,
                g_r0=0.0,
            )
        self._cov_lin = _cov_from_r(self._R_lin)
        self._theta_lin_post = self._prior.mean + solve_triangular(
            self._R_lin, self._rhs_lin, lower=False
        )
        _clip_physical_theta(self._theta_lin_post, self._prior.n_knots)
        self._theta_lin_post_at_relin = self._theta_lin_post.copy()
        if compute_mixture_summary:
            self._latest_mixture_summary = res.mixture_summary
        if return_mixture_components:
            self._latest_mixture_components = res.mixture_components

        self._visited_mask = res.visited_mask
        self._now_s = max(self._now_s, t_now)
        self._postfit_map_nis_chi2 = float(res.nis_chi2)
        self._postfit_miscalibration_flag = bool(res.miscalibration_flag)
        pred_nis, pred_miscal, pred_inflated, pred_infl_factor, pred_disc_sd = (
            self._evaluate_predictive_miscalibration()
        )
        use_live_predictive_snapshot = bool(
            self._pred_nis_history and (pred_miscal or _from_online_update)
        )
        if use_live_predictive_snapshot:
            self._nis_chi2 = (
                float(pred_nis)
                if (_from_online_update and not res.miscalibration_flag)
                else max(float(res.nis_chi2), float(pred_nis))
            )
            self._miscalibration_flag = bool(pred_miscal or res.miscalibration_flag)
            self._covariance_inflated = bool(pred_inflated or res.covariance_inflated)
            self._inflation_factor = max(float(pred_infl_factor), float(res.inflation_factor))
            self._discrepancy_sd_w = max(float(pred_disc_sd), float(res.discrepancy_sd_w))
        else:
            self._nis_chi2 = res.nis_chi2
            self._miscalibration_flag = res.miscalibration_flag
            self._covariance_inflated = res.covariance_inflated
            self._inflation_factor = res.inflation_factor
            self._discrepancy_sd_w = res.discrepancy_sd_w
        if self._miscalibration_flag:
            self._miscalibration_ever_triggered = True
        self._relin_count += 1
        self._last_relin_s = t_now
        self._t2_at_last_relin_k = float(self._windows[-1].t2_end_k)
        self._windows_since_relin = 0

        # Synchronize exact 4-state joint (fix, s2) whitener, tot/grad whiteners & cartridge state
        joint_whitener = _Joint2x2OuWhitenerState()
        whiteners: dict[str, _OuWhitenerState] = {
            "tot": _OuWhitenerState(),
            "grad": _OuWhitenerState(),
        }
        gnl_whiteners: dict[str, _OuWhitenerState] = {
            "tot": _OuWhitenerState(),
            "grad": _OuWhitenerState(),
        }
        cart_state = UnifiedCartridgeState()
        # Only reset post-fit diagnostics; predictive NIS history remains strictly immutable!
        self._postfit_nis_history.clear()
        n_knots = self._prior.n_knots
        tau_ou_eff = max(float(self._noise.ou_tau_s), 0.0)
        tau_corr = max(float(self._noise.corr_residual_tau_s), 0.0)
        var_corr_val = max(float(self._noise.corr_residual_w), 0.0) ** 2
        gh_prior = max(float(self._prior.assembly_prior.heater_contact_w_per_k_mean), 0.1)
        seg_first_power: dict[int, float] = {}
        last_seg: int | None = None
        last_fix_seg: int | None = None
        last_chan_seg: dict[str, int] = {}

        sync = res._relin_sync
        aux_s: _ExactWindowNoiseAux | None = sync["aux"] if sync is not None else None
        q01_sync = sync["q01_all"] if sync is not None else None
        dq01_dcp_sync = sync["dq01_dcp"] if sync is not None else None
        dq01_dgh_sync = sync["dq01_dgh"] if sync is not None else None
        dq01_dpg_sync = sync["dq01_dpg"] if sync is not None else None
        dq01_dth0_sync = sync["dq01_dth0"] if sync is not None else None
        for k, w in enumerate(self._windows):
            cur_seg = int(w.segment_id)
            if cur_seg not in seg_first_power:
                seg_first_power[cur_seg] = _cartridge_segment_initial_power(w)
            is_restart_seg = cur_seg != 0 or seg_first_power[cur_seg] > self._noise.power_noise_w
            is_break = last_seg is not None and cur_seg != last_seg
            if w.has_fixture_sensor and last_fix_seg is not None and cur_seg != last_fix_seg:
                cart_state = UnifiedCartridgeState()
                joint_whitener = _Joint2x2OuWhitenerState()
            sigma_th0_eff = (
                self._sigma_th0_k
                if not is_restart_seg
                else _restart_sigma_th0(self._sigma_th0_k, seg_first_power[cur_seg], gh_prior)
            )
            pre_cart = (
                (
                    float(q01_sync[k]),
                    float(dq01_dcp_sync[k]),
                    float(dq01_dgh_sync[k]),
                    float(dq01_dpg_sync[k]),
                    float(dq01_dth0_sync[k]),
                )
                if (sync is not None and w.has_fixture_sensor)
                else None
            )
            q01_box: list[float] = []
            gnl_raw_list: list[float] = []
            chans = _forward_window_channels(
                self._theta_lin,
                w,
                n_knots,
                cart_state,
                sigma_th0_k=sigma_th0_eff,
                table=self._node0_table,
                q01_out=q01_box,
                is_restart_seg=is_restart_seg,
                clear_gap=is_break,
                gnl_out=gnl_raw_list,
                precomputed_cart=pre_cart,
            )
            if w.has_fixture_sensor:
                last_fix_seg = cur_seg
            last_seg = cur_seg
            if q01_box:
                self._latest_q01_bar_w = q01_box[-1]

            chan_map = {c[0]: (c, g_raw) for c, g_raw in zip(chans, gnl_raw_list)}
            if "tot" in chan_map:
                (_, y_obs, y_pred, jac, v_ind, _), _ = chan_map["tot"]
                if "tot" in last_chan_seg and last_chan_seg["tot"] != cur_seg:
                    whiteners["tot"] = _OuWhitenerState()
                last_chan_seg["tot"] = cur_seg
                r_raw = y_obs - y_pred
                z_k, _, _ = whiteners["tot"].step(
                    w.t_mid_s, r_raw, jac, v_ind, var_corr_val, tau_corr
                )
                self._postfit_nis_history.append(z_k * z_k)

            if "fix" in chan_map:
                (_, yo_f, yp_f, jac_f, vf_eff, _), gnl_f = chan_map["fix"]
                if aux_s is not None:
                    v_ci = float(aux_s.var_contact_ind_k2[k])
                    v_co = float(aux_s.var_contact_ou_k2[k])
                    vt2i = float(aux_s.var_t2_ind_k2[k])
                    vfbi = float(aux_s.var_tfb_ind_k2[k])
                    v_fb = float(aux_s.var_fix_base_w2[k])
                    v_sb = float(aux_s.var_s2_base_w2[k])
                    qcu = float(aux_s.var_qc_quad_unit_k2[k])
                    tw2 = aux_s.t2_tw_list[k]
                    twb = aux_s.fb_tw_list[k]
                    pre_ou2 = aux_s.unit_ou_t2[k] if k < len(aux_s.unit_ou_t2) else None
                    pre_oub = aux_s.unit_ou_tfb[k] if k < len(aux_s.unit_ou_tfb) else None
                else:
                    (
                        v_ci,
                        v_co,
                        vt2i,
                        vfbi,
                        _,
                        _,
                        v_fb,
                        v_sb,
                        qcu,
                        tw2,
                        twb,
                    ) = _resolve_single_window_contact_aux(w, self._prior, self._noise)
                    pre_ou2 = None
                    pre_oub = None
                a_f, a_s, b_s = self._dyn_contact_scales(self._theta_lin, w)
                v_th0_extra = max(float(vf_eff) - float(w.var_fix_w2), 0.0)
                v_f_base = v_fb + v_th0_extra
                sig_ou_eff = self._noise.ou_k if v_co > 0.0 else 0.0
                if "s2" in chan_map:
                    (_, yo_s, yp_s, jac_s, _, _), gnl_s = chan_map["s2"]
                    r_vec = np.array([yo_f - yp_f, yo_s - yp_s], dtype=np.float64)
                    J_mat = np.vstack([jac_f, jac_s])
                    g_vec = np.array([gnl_f, gnl_s], dtype=np.float64)
                    z_fs, _, _, _, _ = joint_whitener.step(
                        t_end_s=w.t_end_s,
                        t_mid_s=w.t_mid_s,
                        r_vec=r_vec,
                        J_mat=J_mat,
                        g_nl_vec=g_vec,
                        a_f=a_f,
                        a_s=a_s,
                        b_s=b_s,
                        v_f_base=v_f_base,
                        v_s_base=v_sb,
                        v_c_ind=v_ci,
                        v_t2_ind=vt2i,
                        v_tfb_ind=vfbi,
                        v_qc_quad=qcu,
                        t2_tw=tw2,
                        fb_tw=twb,
                        sigma_ou_k=sig_ou_eff,
                        v_corr=var_corr_val,
                        tau_ou=tau_ou_eff,
                        tau_corr=tau_corr,
                        precomputed_v_ou2=pre_ou2,
                        precomputed_v_oub=pre_oub,
                    )
                    for j_idx in range(2):
                        self._postfit_nis_history.append(float(z_fs[j_idx] ** 2))
                else:
                    r_vec = np.array([yo_f - yp_f], dtype=np.float64)
                    J_mat = jac_f[None, :]
                    g_vec = np.array([gnl_f], dtype=np.float64)
                    z_fs, _, _, _, _ = joint_whitener.step(
                        t_end_s=w.t_end_s,
                        t_mid_s=w.t_mid_s,
                        r_vec=r_vec,
                        J_mat=J_mat,
                        g_nl_vec=g_vec,
                        a_f=a_f,
                        a_s=None,
                        v_f_base=v_f_base,
                        v_s_base=None,
                        v_c_ind=v_ci,
                        v_t2_ind=vt2i,
                        v_tfb_ind=vfbi,
                        v_qc_quad=qcu,
                        t2_tw=tw2,
                        fb_tw=twb,
                        sigma_ou_k=sig_ou_eff,
                        v_corr=var_corr_val,
                        tau_ou=tau_ou_eff,
                        tau_corr=tau_corr,
                        precomputed_v_ou2=pre_ou2,
                        precomputed_v_oub=pre_oub,
                    )
                    self._postfit_nis_history.append(float(z_fs[0] ** 2))

            if "grad" in chan_map:
                (_, yo_g, yp_g, jac_g, vg_eff, vg_cor), gnl_g = chan_map["grad"]
                if "grad" in last_chan_seg and last_chan_seg["grad"] != cur_seg:
                    whiteners["grad"] = _OuWhitenerState()
                    gnl_whiteners["grad"] = _OuWhitenerState()
                last_chan_seg["grad"] = cur_seg
                z_k, _, _ = whiteners["grad"].step(
                    w.t_mid_s, yo_g - yp_g, jac_g, vg_eff, vg_cor, tau_ou_eff
                )
                gnl_whiteners["grad"].step(
                    w.t_mid_s,
                    0.0,
                    np.array([gnl_g], dtype=np.float64),
                    vg_eff,
                    vg_cor,
                    tau_ou_eff,
                )
                self._postfit_nis_history.append(z_k * z_k)

        if sync is not None:
            cart_state = sync["cart_state"]

        self._joint_whitener = joint_whitener
        self._whiteners = whiteners
        self._g_nl_whiteners = gnl_whiteners
        self._cart_state = cart_state
        self._last_seg_id = last_seg
        self._last_fix_seg_id = last_fix_seg
        self._last_chan_seg_id = last_chan_seg
        self._seg_first_power = seg_first_power
        self._cached_snapshot = (
            self._build_snapshot() if use_live_predictive_snapshot else res.snapshot
        )
        return self._cached_snapshot

    def _apply_window_online(self, w: WindowSummary) -> None:
        """Apply one sealed window in O(1) using exact 4-state boundary OU Kalman + E1a quad stats."""
        prior_mu = self._prior.mean
        n_knots = self._prior.n_knots
        tau_ou_eff = max(float(self._noise.ou_tau_s), 0.0)
        tau_corr = max(float(self._noise.corr_residual_tau_s), 0.0)
        var_corr_val = max(float(self._noise.corr_residual_w), 0.0) ** 2
        gh_prior = max(float(self._prior.assembly_prior.heater_contact_w_per_k_mean), 0.1)

        cur_seg = int(w.segment_id)
        is_break = self._last_seg_id is not None and cur_seg != self._last_seg_id
        if cur_seg not in self._seg_first_power:
            self._seg_first_power[cur_seg] = _cartridge_segment_initial_power(w)
        is_restart_seg = cur_seg != 0 or self._seg_first_power[cur_seg] > self._noise.power_noise_w
        if w.has_fixture_sensor and self._last_fix_seg_id is not None and cur_seg != self._last_fix_seg_id:
            self._cart_state = UnifiedCartridgeState()
            self._joint_whitener = _Joint2x2OuWhitenerState()
        sigma_th0_eff = (
            self._sigma_th0_k
            if not is_restart_seg
            else _restart_sigma_th0(self._sigma_th0_k, self._seg_first_power[cur_seg], gh_prior)
        )

        self._windows.append(w)
        q01_box: list[float] = []
        gnl_raw_list: list[float] = []
        chans = _forward_window_channels(
            self._theta_lin,
            w,
            n_knots,
            self._cart_state,
            sigma_th0_k=sigma_th0_eff,
            table=self._node0_table,
            q01_out=q01_box,
            is_restart_seg=is_restart_seg,
            clear_gap=is_break,
            gnl_out=gnl_raw_list,
        )
        if w.has_fixture_sensor:
            self._last_fix_seg_id = cur_seg
        self._last_seg_id = cur_seg
        if q01_box:
            self._latest_q01_bar_w = q01_box[-1]
        if not chans:
            return

        # Pre-update linearized predictive state for exact online predictive NIS (I + G P G^T)
        delta_cur = self._theta_lin_post - self._theta_lin
        cov_prev = self._cov_lin
        chan_map = {c[0]: (c, g_raw) for c, g_raw in zip(chans, gnl_raw_list)}

        g_rows: list[np.ndarray] = []
        z_srif_rows: list[float] = []
        z_rel_rows: list[float] = []
        gnl_rows: list[float] = []
        watts_raw_pred: list[float] = []
        watts_var_totals: list[float] = []

        if "tot" in chan_map:
            (_, y_obs, pred_lin, jac, v_ind, _), _ = chan_map["tot"]
            if "tot" in self._last_chan_seg_id and self._last_chan_seg_id["tot"] != cur_seg:
                self._whiteners["tot"] = _OuWhitenerState()
            self._last_chan_seg_id["tot"] = cur_seg
            r_lin = y_obs - pred_lin
            z_k, g_k, s_k = self._whiteners["tot"].step(
                w.t_mid_s, r_lin, jac, v_ind, var_corr_val, tau_corr
            )
            watts_raw_pred.append(float(r_lin - np.dot(jac, delta_cur)))
            watts_var_totals.append(float(s_k))
            g_rows.append(g_k)
            z_rel_rows.append(z_k)
            z_srif_rows.append(z_k + float(np.dot(g_k, self._theta_lin - prior_mu)))
            gnl_rows.append(0.0)

        if "fix" in chan_map:
            (_, yo_f, yp_f, jac_f, vf_eff, _), gnl_f = chan_map["fix"]
            (
                v_ci,
                v_co,
                vt2i,
                vfbi,
                _,
                _,
                v_fb,
                v_sb,
                qcu,
                tw2,
                twb,
            ) = _resolve_single_window_contact_aux(w, self._prior, self._noise)
            a_f, a_s, b_s = self._dyn_contact_scales(self._theta_lin, w)
            v_th0_extra = max(float(vf_eff) - float(w.var_fix_w2), 0.0)
            v_f_base = v_fb + v_th0_extra
            sig_ou_eff = self._noise.ou_k if v_co > 0.0 else 0.0
            if "s2" in chan_map:
                (_, yo_s, yp_s, jac_s, _, _), gnl_s = chan_map["s2"]
                r_vec = np.array([yo_f - yp_f, yo_s - yp_s], dtype=np.float64)
                J_mat = np.vstack([jac_f, jac_s])
                g_vec = np.array([gnl_f, gnl_s], dtype=np.float64)
                z_fs, G_fs, g_fs, S_fs, _ = self._joint_whitener.step(
                    t_end_s=w.t_end_s,
                    t_mid_s=w.t_mid_s,
                    r_vec=r_vec,
                    J_mat=J_mat,
                    g_nl_vec=g_vec,
                    a_f=a_f,
                    a_s=a_s,
                    b_s=b_s,
                    v_f_base=v_f_base,
                    v_s_base=v_sb,
                    v_c_ind=v_ci,
                    v_t2_ind=vt2i,
                    v_tfb_ind=vfbi,
                    v_qc_quad=qcu,
                    t2_tw=tw2,
                    fb_tw=twb,
                    sigma_ou_k=sig_ou_eff,
                    v_corr=var_corr_val,
                    tau_ou=tau_ou_eff,
                    tau_corr=tau_corr,
                )
            else:
                r_vec = np.array([yo_f - yp_f], dtype=np.float64)
                J_mat = jac_f[None, :]
                g_vec = np.array([gnl_f], dtype=np.float64)
                z_fs, G_fs, g_fs, S_fs, _ = self._joint_whitener.step(
                    t_end_s=w.t_end_s,
                    t_mid_s=w.t_mid_s,
                    r_vec=r_vec,
                    J_mat=J_mat,
                    g_nl_vec=g_vec,
                    a_f=a_f,
                    a_s=None,
                    v_f_base=v_f_base,
                    v_s_base=None,
                    v_c_ind=v_ci,
                    v_t2_ind=vt2i,
                    v_tfb_ind=vfbi,
                    v_qc_quad=qcu,
                    t2_tw=tw2,
                    fb_tw=twb,
                    sigma_ou_k=sig_ou_eff,
                    v_corr=var_corr_val,
                    tau_ou=tau_ou_eff,
                    tau_corr=tau_corr,
                )

            m_fs = z_fs.size
            for j_idx in range(m_fs):
                gj = G_fs[j_idx]
                watts_raw_pred.append(float(r_vec[j_idx] - np.dot(J_mat[j_idx], delta_cur)))
                watts_var_totals.append(float(S_fs[j_idx, j_idx]))
                g_rows.append(gj)
                z_rel_rows.append(float(z_fs[j_idx]))
                z_srif_rows.append(
                    float(z_fs[j_idx]) + float(np.dot(gj, self._theta_lin - prior_mu))
                )
                gnl_rows.append(float(g_fs[j_idx]))

        if "grad" in chan_map:
            (_, yo_g, yp_g, jac_g, vg_eff, vg_cor), gnl_g = chan_map["grad"]
            if "grad" in self._last_chan_seg_id and self._last_chan_seg_id["grad"] != cur_seg:
                self._whiteners["grad"] = _OuWhitenerState()
                self._g_nl_whiteners["grad"] = _OuWhitenerState()
            self._last_chan_seg_id["grad"] = cur_seg
            z_k, g_k, _ = self._whiteners["grad"].step(
                w.t_mid_s, yo_g - yp_g, jac_g, vg_eff, vg_cor, tau_ou_eff
            )
            _, gnl_k, _ = self._g_nl_whiteners["grad"].step(
                w.t_mid_s,
                0.0,
                np.array([gnl_g], dtype=np.float64),
                vg_eff,
                vg_cor,
                tau_ou_eff,
            )
            g_rows.append(g_k)
            z_rel_rows.append(z_k)
            z_srif_rows.append(z_k + float(np.dot(g_k, self._theta_lin - prior_mu)))
            gnl_rows.append(float(gnl_k[0]))

        G_win = np.vstack(g_rows)
        z_srif = np.asarray(z_srif_rows, dtype=np.float64)
        z_rel = np.asarray(z_rel_rows, dtype=np.float64)
        gnl_vec = np.asarray(gnl_rows, dtype=np.float64)

        # Full-window joint predictive NIS across ALL active channels (incl. G_fs P G_grad^T!)
        m_win_ch = z_rel.size
        innov_pred_all = z_rel - G_win @ delta_cur
        S_pred_all = np.eye(m_win_ch, dtype=np.float64) + G_win @ (cov_prev @ G_win.T)
        S_pred_all = 0.5 * (S_pred_all + S_pred_all.T)
        L_pred_all = np.linalg.cholesky(S_pred_all)
        z_pred_all = solve_triangular(L_pred_all, innov_pred_all, lower=True)
        for v_p in z_pred_all:
            self._pred_nis_history.append(float(v_p * v_p))
        self._pred_raw_resids.extend(watts_raw_pred)
        self._pred_var_totals.extend(watts_var_totals)

        recent_n_p = min(len(self._pred_nis_history), 16)
        if recent_n_p > 0:
            rolling_nis_p = float(np.mean(self._pred_nis_history[-recent_n_p:]))
            if rolling_nis_p > self._max_rolling_predictive_nis:
                self._max_rolling_predictive_nis = rolling_nis_p
                self._max_rolling_predictive_nis_window_idx = int(w.window_idx)
            nis_all_p = np.sqrt(np.asarray(self._pred_nis_history, dtype=np.float64))
            raw_arr_p = np.asarray(self._pred_raw_resids, dtype=np.float64)
            var_arr_p = np.asarray(self._pred_var_totals, dtype=np.float64)
            _, miscal_p, _, _, _ = _evaluate_miscalibration(
                nis_all_p,
                raw_arr_p,
                var_arr_p,
                len(self._pred_nis_history),
                rolling_nis_p,
            )
            if miscal_p:
                self._miscalibration_ever_triggered = True

        # 1. Pure linearized SRIF update (zero double-linearization!)
        self._R_lin, self._rhs_lin = _srif_qr_update_batch(self._R_lin, self._rhs_lin, G_win, z_srif)
        delta_lin = solve_triangular(self._R_lin, self._rhs_lin, lower=False)
        self._theta_lin_post = prior_mu + delta_lin
        _clip_physical_theta(self._theta_lin_post, n_knots)
        cov_lap = _cov_from_r(self._R_lin)
        self._cov_lin = cov_lap

        # 2. Exact O(dim^2) incremental 1D quadrature with jointly whitened g_nl
        self._quad_stats.add_rows(G_win, z_rel, gnl_vec)
        th_q, cov_q, r_q, applied, _ = _run_1d_quadrature_from_stats(
            stats=self._quad_stats,
            theta_lin=self._theta_lin,
            cov_laplace=cov_lap,
            prior=self._prior,
            grid_profile=self._online_grid_profile,
            compute_mixture_summary=False,
        )
        if applied:
            self._theta_mean = th_q
            self._cov_raw = cov_q
            self._R = r_q
            self._rhs = self._R @ (self._theta_mean - prior_mu)
        else:
            self._theta_mean = self._theta_lin_post.copy()
            self._cov_raw = cov_lap
            self._R = self._R_lin.copy()
            self._rhs = self._rhs_lin.copy()

        self._windows_since_relin += 1

    def update(
        self,
        state: PlantState,
        new_events: Sequence[InputEvent],
        ledger: ObservationLedger | None = None,
        *,
        target_window_s: float | None = None,
    ) -> BeliefSnapshot:
        """Process strictly causal, unseen good InputEvents; duplicates leave posterior unchanged."""
        if not math.isfinite(state.now_s):
            raise ValueError(f"state.now_s must be finite, got {state.now_s}")

        # Phase 1: atomic causality validation BEFORE any state mutation
        for ev in new_events:
            if not (math.isfinite(ev.available_time_s) and math.isfinite(ev.sample_time_s)):
                raise ValueError(f"non-finite timestamp in event {ev.channel}#{ev.conversion_id}")
            if ev.available_time_s > state.now_s + 1e-12:
                raise ValueError(
                    f"future leakage detected: event {ev.channel}#{ev.conversion_id} "
                    f"available at {ev.available_time_s} > now {state.now_s}"
                )

        # Phase 2: strict deduplication & quality filtering (recording bad timestamps!)
        fresh: list[InputEvent] = []
        inline_bad: list[tuple[str, float]] = []
        for ev in new_events:
            key = _conversion_key(ev)
            if key[1] not in SCIENTIFIC_CHANNELS or key in self._seen_keys:
                continue
            if ev.quality != "good" or not math.isfinite(ev.value):
                self._seen_keys.add(key)
                inline_bad.append((key[1], float(ev.sample_time_s)))
                continue
            self._seen_keys.add(key)
            fresh.append(ev if ev.channel == key[1] else replace(ev, channel=key[1]))

        if ledger is not None:
            bad_now = ledger.bad_events_as_of(state.now_s)
            if bad_now:
                self._builder.record_bad_events(bad_now)
        if inline_bad:
            self._builder.record_bad_events(inline_bad)

        self._now_s = float(state.now_s)
        self._builder.push_state_context(state)
        if fresh:
            fresh.sort(key=lambda e: (e.sample_time_s, e.available_time_s, e.channel, e.conversion_id, e.source_id))
            for ev in fresh:
                self._builder.ingest_event(ev)
            self._unique_count += len(fresh)
        elif self._reorder_hold_s <= 0.0:
            return self._cached_snapshot

        w_dur = target_window_s if target_window_s is not None else self._target_window_s
        new_windows = self._builder.try_seal_windows(target_duration_s=w_dur)
        if not new_windows:
            if fresh:
                self._cached_snapshot = replace(
                    self._cached_snapshot,
                    now_s=self._now_s,
                    unique_conversions=self._unique_count,
                )
            return self._cached_snapshot

        n_knots = self._prior.n_knots
        need_relin = False
        auto_adaptive_relin = self._relin_every < 500

        for w in new_windows:
            self._apply_window_online(w)

            # Check drift on linearized nonlinear assembly parameters since last relinearization
            nl_diff = self._theta_lin_post[n_knots:] - self._theta_lin_post_at_relin[n_knots:]
            nl_sd = np.sqrt(np.maximum(np.diag(self._prior.cov[n_knots:, n_knots:]), 1e-12))
            nonlin_drift = float(np.linalg.norm(nl_diff / nl_sd))
            if (
                nonlin_drift >= self._relin_step_tol
                or self._windows_since_relin >= self._relin_every
            ):
                need_relin = True
            elif auto_adaptive_relin and w.has_fixture_sensor:
                # Tighter cold-regime & posterior-normalized linearization guard (Astra #31 P1.1)
                dln_t2 = abs(
                    math.log(
                        max(float(w.t2_end_k), 2.0) / max(self._t2_at_last_relin_k, 2.0)
                    )
                )
                post_nl_sd = np.sqrt(
                    np.maximum(np.diag(self._cov_lin[n_knots:, n_knots:]), 1e-12)
                )
                post_nl_drift = float(
                    np.linalg.norm(
                        (self._theta_lin_post[n_knots:] - self._theta_lin[n_knots:]) / post_nl_sd
                    )
                )
                q2_lin_step_w = float(
                    np.max(np.abs(self._theta_lin_post[:n_knots] - self._theta_lin[:n_knots]))
                )
                if (
                    float(w.t2_end_k) <= 55.0
                    and (
                        self._windows_since_relin >= min(self._relin_every, 8)
                        or nonlin_drift >= 0.25
                        or dln_t2 >= 0.35
                    )
                ) or (
                    float(w.t2_end_k) <= 20.0
                    and (
                        self._windows_since_relin >= min(self._relin_every, 2)
                        or dln_t2 >= 0.12
                        or post_nl_drift >= 0.45
                        or q2_lin_step_w >= 0.25
                    )
                ) or (self._windows_since_relin >= 4 and post_nl_drift >= 1.50):
                    need_relin = True

        self._visited_mask = _compute_visited_mask(
            self._prior.t_grid_k,
            self._windows,
            self._builder.all_t2_values,
            self._config.target_resolution_k,
        )

        # Online alarm strictly uses the immutable predictive NIS history (never post-fit residuals!)
        (
            self._nis_chi2,
            self._miscalibration_flag,
            self._covariance_inflated,
            self._inflation_factor,
            self._discrepancy_sd_w,
        ) = self._evaluate_predictive_miscalibration()
        if self._miscalibration_flag:
            self._miscalibration_ever_triggered = True

        if need_relin or (self._miscalibration_flag and self._windows_since_relin >= 12):
            return self.relinearize(now_s=self._now_s, _from_online_update=True)

        self._cached_snapshot = self._build_snapshot()
        return self._cached_snapshot


# ---------------------------------------------------------------------------
# Fast non-mutating predictive lookahead for M4 OED2 planner
# ---------------------------------------------------------------------------


def predict_information_gain(
    belief: BeliefSnapshot,
    candidate_power_w: float,
    horizon_s: float,
    local_state: PlantState,
    *,
    config: PlantConfig | None = None,
    posterior_cov: np.ndarray | None = None,
    posterior_mean: np.ndarray | None = None,
    prior: PriorSpec | None = None,
    window_duration_s: float | None = None,
    noise_params: NoiseModelConfig | None = None,
    prev_dh_rate_w: float | None = None,
    has_fixture_sensor: bool = True,
    precomputed_h_mat: np.ndarray | None = None,
    power_profile_fn: Callable[[float], float] | None = None,
) -> PredictedGain:
    """Fast non-mutating predictive posterior gain over `horizon_s` for a candidate power/ramp.

    Uses L-stable enthalpy-form implicit Backward-Euler substeps (`dt_sub <= 0.5 s` cold,
    `<= 2.0 s` warm) so stiff cold-end states never blow up (zero explicit-Euler oscillation),
    propagates Node-0 heater cartridge storage alongside `T2` for time-varying ramps
    (`power_profile_fn`), and includes local cold-tail Fisher information below `t_grid[0]`.
    """
    _ = prev_dh_rate_w
    cfg = config if config is not None else PlantConfig()
    pr = prior if prior is not None else build_prior_from_assembly(cfg.assembly_prior, belief.t_grid_k)
    nm = noise_params if noise_params is not None else NoiseModelConfig(
        target_window_span_k=cfg.target_resolution_k
    )
    n = pr.n_knots
    dim = pr.dim

    # Current full parameter mean vector (uses updated posterior assembly parameters!)
    if posterior_mean is not None and posterior_mean.shape == (dim,):
        theta_cur = posterior_mean.copy()
    else:
        theta_cur = pr.mean.copy()
        theta_cur[:n] = np.asarray(belief.q2_mean_w, dtype=np.float64)
        if len(belief.param_post_mean) == N_ASSEMBLY_PARAMS:
            theta_cur[n:] = np.asarray(belief.param_post_mean, dtype=np.float64)
        else:
            theta_cur[n + IDX_B0] = float(belief.background_mean_w)

    # Current information matrix H = cov_curr^{-1}
    if precomputed_h_mat is not None and precomputed_h_mat.shape == (dim, dim):
        h_mat = precomputed_h_mat.copy()
    else:
        if posterior_cov is not None and posterior_cov.shape == (dim, dim):
            cov_curr = 0.5 * (posterior_cov + posterior_cov.T)
        else:
            cov_curr = pr.cov.copy()
            q2_sd_arr = np.asarray(belief.q2_sd_w, dtype=np.float64)
            scale_q2 = np.clip(q2_sd_arr / np.maximum(pr.q2_prior_sd, 1e-6), 0.02, 2.0)
            cov_curr[:n, :n] = (scale_q2[:, None] * pr.cov[:n, :n]) * scale_q2[None, :]
            if len(belief.param_post_sd) == N_ASSEMBLY_PARAMS:
                for j in range(N_ASSEMBLY_PARAMS):
                    cov_curr[n + j, n + j] = max(belief.param_post_sd[j] ** 2, 1e-12)
            else:
                cov_curr[n + IDX_B0, n + IDX_B0] = max(belief.background_sd_w**2, 1e-12)
        c_fac = cho_factor(cov_curr + 1e-10 * np.eye(dim, dtype=np.float64), lower=True)
        h_mat = cho_solve(c_fac, np.eye(dim, dtype=np.float64))
        h_mat = 0.5 * (h_mat + h_mat.T)

    # Extract updated assembly parameters from posterior
    q2_vals = theta_cur[:n]
    b0_est = float(theta_cur[n + IDX_B0])
    eps_a_est = math.exp(float(np.clip(theta_cur[n + IDX_LN_RAD], -14.0, 0.0)))
    s_cp = max(float(theta_cur[n + IDX_CP_SCALE]), 0.25)
    m_s2 = max(float(theta_cur[n + IDX_STAGE2_MASS]), 0.02)
    g20_est = math.exp(float(np.clip(theta_cur[n + IDX_LN_G20], -4.0, 4.0)))
    c_exp_est = float(np.clip(theta_cur[n + IDX_CONTACT_EXP], -0.5, 2.5))
    k_scale_est = math.exp(float(np.clip(theta_cur[n + IDX_LN_K_SCALE], -3.0, 3.0)))
    raw_rrr_est = float(theta_cur[n + IDX_CU_RRR])
    rrr_est = float(np.clip(raw_rrr_est, 10.0, 500.0))
    drrr_est = 1.0 if 10.0 < raw_rrr_est < 500.0 else 0.0
    ln_gh_est = float(np.clip(theta_cur[n + IDX_LN_HEATER_G], -4.0, 4.0))
    gh_est = math.exp(ln_gh_est)
    f_bg_est = float(np.clip(theta_cur[n + IDX_BG_FIX_FRAC], 0.05, 0.95))
    f_s2_est = 1.0 - f_bg_est
    ln_pg_est = float(np.clip(theta_cur[n + IDX_LN_POWER_GAIN], -0.10, 0.10))
    gp_est = math.exp(ln_pg_est)

    m_cu_n0_pred, m_cu_top_pred, m_cu_mid_pred, m_cu_bot_pred = resolve_fixture_cu_masses(
        cfg.assembly_prior.fixture_mass_cu_kg_mean,
        nm,
    )
    if nm.has_explicit_cu_zones:
        fixture = C1FixtureMasses.from_zone_masses(
            cu_hot_kg=m_cu_n0_pred + m_cu_top_pred,
            cu_mid_kg=m_cu_mid_pred,
            cu_tail_kg=m_cu_bot_pred,
            ss304_kg=nm.ss304_fixture_kg,
            ss304_mid_kg=nm.ss304_fixture_body_kg,
        )
    else:
        fixture = C1FixtureMasses.scaled_to_cu_mass(
            cfg.assembly_prior.fixture_mass_cu_kg_mean,
            ss304_kg=nm.ss304_fixture_kg,
            ss304_mid_kg=nm.ss304_fixture_body_kg,
        )
    node0_table = _get_node0_table(m_cu_n0_pred, nm.ss304_fixture_kg)
    m_s2_nom = max(cfg.assembly_prior.stage2_mass_cu_kg_mean, 0.02)
    m_cu_body_tot = max(
        m_cu_top_pred + m_cu_mid_pred + m_cu_bot_pred,
        0.05,
    )
    m_cu_all_tot = m_cu_n0_pred + m_cu_top_pred + m_cu_mid_pred + m_cu_bot_pred

    t_cur = (
        float(local_state.t2_latest_k)
        if local_state.t2_latest_k is not None and math.isfinite(local_state.t2_latest_k)
        else float(cfg.t_init_k)
    )
    t_screen = (
        float(local_state.t_screen_latest_k)
        if local_state.t_screen_latest_k is not None
        and math.isfinite(local_state.t_screen_latest_k)
        else max(t_cur * 0.5, 80.0)
    )
    p_cand = max(0.0, float(candidate_power_w))
    h_rem = max(float(horizon_s), 1.0)

    win_s = (
        float(window_duration_s)
        if window_duration_s is not None and window_duration_s >= nm.min_window_s
        else min(max(nm.min_window_s * 3.0, 9.0), h_rem)
    )
    n_steps = max(1, min(24 if power_profile_fn is not None else 12, math.ceil(h_rem / max(win_s, 1.0))))
    dt_step = h_rem / float(n_steps)

    t_start = t_cur
    rates: list[float] = []
    pred_visited = list(belief.visited_mask)
    grid, _, _ = _cached_log_grid(pr.t_grid_k)
    t_grid_lo = float(pr.t_grid_k[0])
    q2_prior_lo = max(float(q2_prior_curve_w(t_grid_lo)), 1e-6)
    max_span_res = max(2.5 * cfg.target_resolution_k, 10.0)

    rho_step = math.exp(-dt_step / max(nm.corr_residual_tau_s, 1.0))
    ou_eff_factor = 1.0 - 0.5 * rho_step if n_steps > 1 else 1.0

    use_fix = bool(has_fixture_sensor and local_state.tf_bot_latest_k is not None)
    tf_top_init = (
        float(local_state.tf_top_latest_k)
        if local_state.tf_top_latest_k is not None and math.isfinite(local_state.tf_top_latest_k)
        else t_cur
    )
    t_h_init = (
        float(local_state.heater_temp_est_k)
        if local_state.heater_temp_est_k is not None and math.isfinite(local_state.heater_temp_est_k)
        else tf_top_init + float(local_state.last_applied_power_w) / max(gh_est, 0.1)
    )
    cart_pred = UnifiedCartridgeState(
        t_s=float(local_state.now_s),
        t_h_k=t_h_init,
        tf_top_k=tf_top_init,
        w_dth0=0.0,
        initialized=True,
    )
    t_h_sub = float(t_h_init)
    t_clock_0 = float(local_state.now_s)
    t_clock = t_clock_0
    ts4_scr = max(t_screen, 2.0) ** 4

    def _q2_and_slope(temp_k: float) -> tuple[float, float]:
        t = min(max(float(temp_k), 2.0), cfg.t_max_safe_k)
        if t >= t_grid_lo:
            phi_s = q2_basis_weights(t, pr.t_grid_k)
            val = float(np.dot(phi_s, q2_vals))
            eps = 1e-4 * max(1.0, t)
            t_p = min(t + eps, cfg.t_max_safe_k)
            t_m = max(t - eps, t_grid_lo)
            vp = float(np.dot(q2_basis_weights(t_p, pr.t_grid_k), q2_vals))
            vm = float(np.dot(q2_basis_weights(t_m, pr.t_grid_k), q2_vals))
            return val, (vp - vm) / max(t_p - t_m, 1e-9)
        # Smooth monotone scaled-prior cold-tail continuation down to 2.8 K (no flat 4.5 K clamp)
        scale_lo = max(float(q2_vals[0]), 0.0) / q2_prior_lo
        val = scale_lo * float(q2_prior_curve_w(t))
        eps = 1e-4
        vp = scale_lo * float(q2_prior_curve_w(min(t + eps, t_grid_lo)))
        vm = scale_lo * float(q2_prior_curve_w(max(t - eps, 2.0)))
        return val, (vp - vm) / max(min(t + eps, t_grid_lo) - max(t - eps, 2.0), 1e-9)

    def _total_h_and_c(temp_k: float, *, exclude_node0: bool) -> tuple[float, float]:
        t = min(max(float(temp_k), 2.0), cfg.t_max_safe_k)
        m_cu_fix = m_cu_body_tot if exclude_node0 else m_cu_all_tot
        m_ss_body = nm.ss304_fixture_body_kg
        m_ss_fix = m_ss_body if exclude_node0 else (nm.ss304_fixture_kg + m_ss_body)
        h_cu = copper_enthalpy_j_per_kg(t)
        c_cu = copper_cp_j_per_kg_k(t)
        h_ss = ss304_enthalpy_j_per_kg(t)
        c_ss = ss304_cp_j_per_kg_k(t)
        h_tot = (s_cp * m_cu_fix + m_s2) * h_cu + s_cp * (m_ss_fix + nm.ss304_stage2_kg) * h_ss
        c_tot = max(
            (s_cp * m_cu_fix + m_s2) * c_cu + s_cp * (m_ss_fix + nm.ss304_stage2_kg) * c_ss,
            0.08,
        )
        return h_tot, c_tot

    def _implicit_be_substep(t_old: float, dt_sub: float, p_eff_w: float, *, exclude_node0: bool) -> float:
        """L-stable safeguarded Newton solve for H(T) - H(T_old) + dt * (N(T) - P_eff) = 0."""
        h_old, _ = _total_h_and_c(t_old, exclude_node0=exclude_node0)
        t_val = t_old
        lo_b = 2.0
        hi_b = float(cfg.t_max_safe_k)
        for _ in range(10):
            h_val, c_val = _total_h_and_c(t_val, exclude_node0=exclude_node0)
            q2_v, dq2_dt = _q2_and_slope(t_val)
            rad_v = SIGMA_SB * (ts4_scr - max(t_val, 2.0) ** 4)
            net_v = q2_v - b0_est - eps_a_est * rad_v - p_eff_w
            res = (h_val - h_old) + dt_sub * net_v
            if abs(res) <= 1e-11 * max(1.0, abs(h_val), dt_sub * (abs(q2_v) + abs(p_eff_w))):
                break
            if res < 0.0:
                lo_b = max(lo_b, t_val)
            else:
                hi_b = min(hi_b, t_val)
            dnet_dt = max(dq2_dt, 0.0) + 4.0 * eps_a_est * SIGMA_SB * (max(t_val, 2.0) ** 3)
            jac = max(c_val + dt_sub * dnet_dt, 1e-6)
            t_next = t_val - res / jac
            if not (lo_b <= t_next <= hi_b):
                t_next = 0.5 * (lo_b + hi_b)
            if abs(t_next - t_val) <= 1e-9 * max(1.0, t_val):
                t_val = t_next
                break
            t_val = t_next
        return min(max(t_val, 2.0), float(cfg.t_max_safe_k))

    for step_idx in range(n_steps):
        t_step_start = t_cur
        t_rel_start = t_clock - t_clock_0
        dt_sub_max = 0.5 if t_cur <= 20.0 else 2.0
        n_sub = max(2, math.ceil(dt_step / dt_sub_max))
        dt_sub = dt_step / float(n_sub)
        p_win_accum = 0.0
        for sub_i in range(n_sub):
            tau_mid = t_rel_start + (sub_i + 0.5) * dt_sub
            p_sub = (
                max(0.0, float(power_profile_fn(tau_mid)))
                if power_profile_fn is not None
                else p_cand
            )
            p_win_accum += p_sub
            if power_profile_fn is not None and use_fix:
                # Propagate 1-node cartridge implicitly alongside T2 during time-varying ramps
                g_c_sub = max(g20_est * (max(t_cur / 20.0, 0.05) ** c_exp_est), 0.02)
                dt_c_sub = min(max(gp_est * p_sub / g_c_sub, 0.0), 40.0)
                tf_top_sub = min(t_cur + dt_c_sub, float(cfg.t_max_safe_k))
                h0_old, c0_old = node0_table.eval_h_and_c(t_h_sub)
                t_h_sub, _, _, _, _, _, _, q01_sub, _ = _backward_euler_substep(
                    t_h_sub,
                    h0_old,
                    c0_old,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    tf_top_sub,
                    gp_est * p_sub,
                    dt_sub,
                    s_cp,
                    gh_est,
                    node0_table,
                )
                t_cur = _implicit_be_substep(t_cur, dt_sub, q01_sub, exclude_node0=True)
            else:
                t_cur = _implicit_be_substep(t_cur, dt_sub, gp_est * p_sub, exclude_node0=False)

        p_step_avg = p_win_accum / float(n_sub)
        t_step_end = t_cur
        t_mid = 0.5 * (t_step_start + t_step_end)
        step_span = abs(t_step_start - t_step_end)
        rates.append((t_step_start - t_step_end) / dt_step)
        t_step_clock_end = t_clock + dt_step

        in_core_domain = min(t_step_start, t_step_end) >= t_grid_lo - 0.10
        in_cold_tail = (not in_core_domain) and t_mid >= 2.85
        if not (in_core_domain or in_cold_tail):
            t_clock = t_step_clock_end
            continue

        if in_core_domain:
            phi_mid = q2_basis_weights(t_mid, pr.t_grid_k)
            q2_mid = float(np.dot(phi_mid, q2_vals))
            cold_tail_model_var = 0.0
        else:
            # Local cold-tail scaled-prior Fisher sensitivity onto knot 0 + assembly params
            phi_mid = np.zeros(n, dtype=np.float64)
            scale_c = max(float(q2_prior_curve_w(t_mid)) / q2_prior_lo, 0.0)
            phi_mid[0] = scale_c
            q2_mid = max(float(q2_vals[0]) * scale_c, 0.0)
            cold_tail_model_var = (0.05 * max(q2_mid, 0.2)) ** 2

        rad_drive = SIGMA_SB * (ts4_scr - max(t_mid, 2.0) ** 4)
        q_rad = eps_a_est * rad_drive
        c_fix_nom = fixture.heat_capacity_j_per_k(t_mid)
        c_s2_cu = copper_cp_j_per_kg_k(t_mid)
        c_s2_ss = nm.ss304_stage2_kg * ss304_cp_j_per_kg_k(t_mid)
        c_s2_nom = m_s2_nom * c_s2_cu + c_s2_ss

        # Predict realistic endpoint enthalpy noise variance for this step
        ls_poll_s = _require_positive_finite("ls218_poll_interval_s", cfg.ls218_poll_interval_s)
        ke_poll_s = _require_positive_finite("keithley_poll_interval_s", cfg.keithley_poll_interval_s)
        n_samp = max(
            nm.min_window_samples,
            round(dt_step / max(ls_poll_s, 0.02)) + 1,
        )
        ts_syn = np.linspace(0.0, dt_step, n_samp, dtype=np.float64)
        k_edge = compute_period_matched_k_edge(ts_syn, edge_period_s=1.0)
        dur_eff = (
            float(np.mean(ts_syn[-k_edge:]) - np.mean(ts_syn[:k_edge]))
            if k_edge > 1
            else dt_step
        )
        denom_s = dur_eff if (k_edge > 3 and dur_eff > 1e-6) else dt_step
        w_unit = np.zeros(n_samp, dtype=np.float64)
        w_unit[:k_edge] = -1.0 / (k_edge * denom_s)
        w_unit[-k_edge:] = 1.0 / (k_edge * denom_s)
        var_slope = _weighted_temp_noise_var(ts_syn, w_unit, nm, ripple_weight=1.0)
        sigma_p = nm.power_noise_w + nm.power_rel_noise * abs(p_step_avg)
        var_p = (sigma_p**2) / max(1.0, dt_step / max(ke_poll_s, 0.02))

        weight = ou_eff_factor if step_idx > 0 else 1.0

        if use_fix:
            t34_ratio = max(t_mid / 20.0, 0.05)
            g_c = g20_est * (t34_ratio**c_exp_est)
            net_tot = q2_mid - b0_est - q_rad - gp_est * p_step_avg
            c_tot_true = s_cp * c_fix_nom + m_s2 * c_s2_cu + s_cp * c_s2_ss
            frac_fix = (s_cp * c_fix_nom) / max(c_tot_true, 1e-6)
            q_c_pred = gp_est * p_step_avg + f_bg_est * b0_est + q_rad + frac_fix * net_tot
            dt_c = q_c_pred / max(g_c, 0.02)
            ln_t34 = math.log(t34_ratio)

            co = propagate_cartridge_window(
                cart_pred,
                CartridgeWindowInput(
                    t_start_s=t_clock,
                    t_end_s=t_step_clock_end,
                    tf_top_start_k=t_step_start + dt_c,
                    tf_top_end_k=t_step_end + dt_c,
                    power_avg_w=p_step_avg,
                ),
                s_cp,
                ln_gh_est,
                ln_pg_est,
                table=node0_table,
            )
            q01_bar = co.q01_bar_w

            # Channel 1: measured copper body fixture
            inv_scp = 1.0 / s_cp
            pred_fix = (q_c_pred - f_bg_est * b0_est - q_rad - q01_bar) * inv_scp
            jac_fix = np.zeros(dim, dtype=np.float64)
            jac_fix[n + IDX_B0] = -f_bg_est * inv_scp
            jac_fix[n + IDX_BG_FIX_FRAC] = -b0_est * inv_scp
            jac_fix[n + IDX_LN_RAD] = -q_rad * inv_scp
            jac_fix[n + IDX_LN_G20] = q_c_pred * inv_scp
            jac_fix[n + IDX_CONTACT_EXP] = q_c_pred * ln_t34 * inv_scp
            jac_fix[n + IDX_LN_HEATER_G] = -co.dq01_dln_gh * inv_scp
            jac_fix[n + IDX_LN_POWER_GAIN] = -co.dq01_dln_pg * inv_scp
            jac_fix[n + IDX_CP_SCALE] = (-co.dq01_ds_cp - pred_fix) * inv_scp
            var_fix = max((c_fix_nom**2) * var_slope * 0.4 + var_p + 0.25 * nm.corr_residual_w**2, 1e-6)
            h_mat += (weight / var_fix) * np.outer(jac_fix, jac_fix)

            # Channel 2: Stage-2 (core spline or scaled cold-tail Fisher contribution)
            c_s2_true = m_s2 * c_s2_cu + s_cp * c_s2_ss
            kappa_s2 = max(c_s2_true / max(c_s2_nom, 1e-6), 0.1)
            inv_ks2 = 1.0 / kappa_s2
            pred_s2 = (q2_mid - f_s2_est * b0_est - q_c_pred) * inv_ks2
            jac_s2 = np.zeros(dim, dtype=np.float64)
            jac_s2[:n] = phi_mid * inv_ks2
            jac_s2[n + IDX_B0] = -f_s2_est * inv_ks2
            jac_s2[n + IDX_BG_FIX_FRAC] = b0_est * inv_ks2
            jac_s2[n + IDX_LN_G20] = -q_c_pred * inv_ks2
            jac_s2[n + IDX_CONTACT_EXP] = -q_c_pred * ln_t34 * inv_ks2
            jac_s2[n + IDX_STAGE2_MASS] = -pred_s2 * (c_s2_cu / max(c_s2_nom, 1e-6)) * inv_ks2
            jac_s2[n + IDX_CP_SCALE] = -pred_s2 * (c_s2_ss / max(c_s2_nom, 1e-6)) * inv_ks2
            var_s2 = max(
                (c_s2_nom**2) * var_slope + nm.corr_residual_w**2 + cold_tail_model_var,
                1e-6,
            )
            h_mat += (weight / var_s2) * np.outer(jac_s2, jac_s2)

            # Channel 3: internal gradient (informs k_scale & RRR via .physics)
            k_base, dk_drrr = copper_conductivity_and_drrr(t_mid, rrr_est)
            g_int = 0.015 * k_scale_est * k_base
            q_int = 0.5 * (q01_bar + q_c_pred)
            dt_int = q_int / max(g_int, 1e-4)
            jac_grad = np.zeros(dim, dtype=np.float64)
            jac_grad[n + IDX_LN_K_SCALE] = -dt_int
            jac_grad[n + IDX_CU_RRR] = -dt_int * (dk_drrr / max(k_base, 1e-9)) * drrr_est
            var_grad = max(
                2.0 * (nm.ou_k**2)
                + (nm.grad_model_floor_k + nm.grad_rel_floor * abs(dt_int)) ** 2,
                1e-5,
            )
            h_mat += (weight / var_grad) * np.outer(jac_grad, jac_grad)
        else:
            p_in = gp_est * p_step_avg
            c_tot_nom = c_fix_nom + c_s2_nom
            c_tot_true = s_cp * c_fix_nom + m_s2 * c_s2_cu + s_cp * c_s2_ss
            kappa_tot = max(c_tot_true / max(c_tot_nom, 1e-6), 0.1)
            inv_k = 1.0 / kappa_tot
            pred_tot = (q2_mid - b0_est - q_rad - p_in) * inv_k
            jac = np.zeros(dim, dtype=np.float64)
            jac[:n] = phi_mid * inv_k
            jac[n + IDX_B0] = -inv_k
            jac[n + IDX_LN_RAD] = -q_rad * inv_k
            jac[n + IDX_LN_POWER_GAIN] = -p_in * inv_k
            jac[n + IDX_CP_SCALE] -= pred_tot * ((c_fix_nom + c_s2_ss) / max(c_tot_nom, 1e-6)) * inv_k
            jac[n + IDX_STAGE2_MASS] -= pred_tot * (c_s2_cu / max(c_tot_nom, 1e-6)) * inv_k
            var_tot = max(
                (c_tot_nom**2) * var_slope + var_p + nm.corr_residual_w**2 + cold_tail_model_var,
                1e-6,
            )
            h_mat += (weight / var_tot) * np.outer(jac, jac)

        t_clock = t_step_clock_end

        # Only mark a core knot visited if the step actually traverses near it within span bound
        if in_core_domain and step_span <= max_span_res:
            lo_t, hi_t = min(t_step_start, t_step_end), max(t_step_start, t_step_end)
            for i, tk in enumerate(grid):
                if not pred_visited[i] and (lo_t - 0.65) <= tk <= (hi_t + 0.65):
                    pred_visited[i] = True

    h_mat = 0.5 * (h_mat + h_mat.T)
    h_fac = cho_factor(h_mat, lower=True)
    cov_pred = cho_solve(h_fac, np.eye(dim, dtype=np.float64))
    cov_pred = 0.5 * (cov_pred + cov_pred.T)

    curr_sd = np.asarray(belief.q2_sd_w, dtype=np.float64)
    raw_pred_sd = np.sqrt(np.maximum(np.diag(cov_pred[:n, :n]), 1e-16))
    pred_sd = np.array(
        [
            float(raw_pred_sd[i]) if pred_visited[i] else float(max(raw_pred_sd[i], pr.q2_prior_sd[i]))
            for i in range(n)
        ],
        dtype=np.float64,
    )

    curr_rms = float(np.sqrt(np.mean(curr_sd**2)))
    pred_rms = float(np.sqrt(np.mean(pred_sd**2)))
    curr_max = float(np.max(curr_sd))
    pred_max = float(np.max(pred_sd))

    return PredictedGain(
        predicted_q2_sd_w=tuple(float(x) for x in pred_sd),
        predicted_rms_sd_w=pred_rms,
        predicted_max_sd_w=pred_max,
        sd_reduction_rms_w=max(0.0, curr_rms - pred_rms),
        sd_reduction_max_w=max(0.0, curr_max - pred_max),
        predicted_cooling_rate_k_per_s=float(np.mean(rates)),
        predicted_t2_end_k=float(t_cur),
        predicted_span_k=abs(t_cur - t_start),
        predicted_visited_mask=tuple(pred_visited),
        predicted_window_s=float(dt_step),
    )


def estimate_local_cold_tail(
    windows: Sequence[WindowSummary],
    belief: BeliefSnapshot,
    *,
    band_k: float = 0.35,
    t_ref_k: float = 4.2,
    support_half_width_k: float = 0.45,
    theta_map: np.ndarray | None = None,
    cartridge_q01_bars: Sequence[float] | None = None,
    config: PlantConfig | None = None,
    noise: NoiseModelConfig | None = None,
) -> ColdTailEstimate:
    """Estimate local cold-tail operating summary strictly from narrow-band empirical support.

    Fixes:
    - Includes exact 5-node Node-0 cartridge storage `Delta H_0 / L` via `q01_bar = g*P - dH_0/L`
      for all 3-zone fixture windows (eliminating `-5.1 to -27.0 mW` ramp bias).
    - Requires genuine bracketing around `t_ref_k` (`4.2 K`) before setting `has_4p2k_support=True`
      (rejects unbracketed warm-side intervals such as `4.63 -> 4.57 K` or `4.776 -> 4.416 K`).
    - Caps root extrapolation strictly to `<= 0.35 K` below observed minimum and explicitly flags
      `t_min_loaded_is_projected` so projected roots are never conflated with settled bases.
    """
    if not windows:
        return ColdTailEstimate(
            t2_min_measured_k=None,
            t_min_loaded_k=None,
            t_min_loaded_sd_k=None,
            slope_cold_w_per_k=None,
            slope_cold_sd_w_per_k=None,
            n_fit_windows=0,
            fit_band_k=float(band_k),
            net_4p2k_w=None,
            net_4p2k_sd_w=None,
            q2_4p2k_w=None,
            q2_4p2k_sd_w=None,
            has_4p2k_support=False,
            t1_mean_k=None,
            t_screen_mean_k=None,
            note="no_windows_available",
            t_min_loaded_is_projected=True,
        )

    n_k = len(belief.t_grid_k)
    if theta_map is not None and theta_map.size >= n_k + N_ASSEMBLY_PARAMS:
        asm_vec = theta_map[n_k : n_k + N_ASSEMBLY_PARAMS]
        s_cp = max(float(asm_vec[IDX_CP_SCALE]), 0.25)
        m_s2 = max(float(asm_vec[IDX_STAGE2_MASS]), 0.02)
        ln_gh = float(np.clip(asm_vec[IDX_LN_HEATER_G], -4.0, 4.0))
        ln_pg = float(np.clip(asm_vec[IDX_LN_POWER_GAIN], -0.10, 0.10))
        eps_a = math.exp(float(np.clip(asm_vec[IDX_LN_RAD], -14.0, 0.0)))
    else:
        s_cp = (
            max(float(belief.param_post_mean[IDX_CP_SCALE]), 0.25)
            if len(belief.param_post_mean) > IDX_CP_SCALE
            else 1.0
        )
        m_s2 = (
            max(float(belief.stage2_mass_post_mean_kg), 0.02)
            if belief.stage2_mass_post_mean_kg is not None
            else float(windows[0].nominal_stage2_mass_cu_kg)
        )
        ln_gh = (
            float(np.clip(belief.param_post_mean[IDX_LN_HEATER_G], -4.0, 4.0))
            if len(belief.param_post_mean) > IDX_LN_HEATER_G
            else math.log(0.85)
        )
        ln_pg = (
            float(np.clip(belief.param_post_mean[IDX_LN_POWER_GAIN], -0.10, 0.10))
            if len(belief.param_post_mean) > IDX_LN_POWER_GAIN
            else 0.0
        )
        eps_a = (
            math.exp(float(np.clip(belief.param_post_mean[IDX_LN_RAD], -14.0, 0.0)))
            if len(belief.param_post_mean) > IDX_LN_RAD
            else 0.008
        )
    g_p = math.exp(ln_pg)

    # Recompute exact Node-0 cartridge q01_bar = g*P - s_cp*dH_0/L across all fixture windows
    q01_by_idx: dict[int, float] = {}
    if cartridge_q01_bars is not None and len(cartridge_q01_bars) == len(windows):
        for i_w, qv in enumerate(cartridge_q01_bars):
            q01_by_idx[i_w] = float(qv)
    else:
        fix_indices = [i_w for i_w, w in enumerate(windows) if w.has_fixture_sensor]
        if fix_indices:
            cfg_eff = config if config is not None else PlantConfig()
            nm_eff = noise if noise is not None else NoiseModelConfig()
            m_cu_n0_diag, *_ = resolve_fixture_cu_masses(
                cfg_eff.assembly_prior.fixture_mass_cu_kg_mean,
                nm_eff,
            )
            node0_tbl = _get_node0_table(m_cu_n0_diag, nm_eff.ss304_fixture_kg)
            cart_ins = [
                CartridgeWindowInput(
                    t_start_s=windows[i_w].t_start_s,
                    t_end_s=windows[i_w].t_end_s,
                    tf_top_start_k=(
                        windows[i_w].tf_top_start_k
                        if windows[i_w].tf_top_start_k > 0.0
                        else windows[i_w].tf_top_mid_k
                    ),
                    tf_top_end_k=(
                        windows[i_w].tf_top_end_k
                        if windows[i_w].tf_top_end_k > 0.0
                        else windows[i_w].tf_top_mid_k
                    ),
                    power_avg_w=windows[i_w].power_avg_w,
                    gap_power_w=windows[i_w].gap_power_w,
                    power_first_half_w=windows[i_w].power_first_half_w,
                    power_second_half_w=windows[i_w].power_second_half_w,
                    substep_profile=windows[i_w].substep_profile,
                    gap_profile=windows[i_w].gap_profile,
                )
                for i_w in fix_indices
            ]
            cart_outs = propagate_cartridge_trajectory(
                cart_ins, s_cp, ln_gh, ln_pg, table=node0_tbl
            )
            for i_w, co in zip(fix_indices, cart_outs):
                q01_by_idx[i_w] = float(co.q01_bar_w)

    def _window_empirical_net(idx_w: int, w: WindowSummary) -> tuple[float, float]:
        c_s2_nom = (
            w.nominal_stage2_mass_cu_kg * w.c_s2_cu_per_kg_j_per_k + w.c_s2_ss_nom_j_per_k
        )
        kappa_s2 = (
            m_s2 * w.c_s2_cu_per_kg_j_per_k + s_cp * w.c_s2_ss_nom_j_per_k
        ) / max(c_s2_nom, 1e-6)
        p_in_eff = (
            q01_by_idx[idx_w]
            if (w.has_fixture_sensor and idx_w in q01_by_idx)
            else g_p * w.power_avg_w
        )
        n_w = p_in_eff - s_cp * w.dh_fixture_rate_w - kappa_s2 * w.dh_stage2_rate_w
        v_w = max(w.var_tot_w2 + w.var_corr_w2, 1e-8)
        return float(n_w), float(v_w)

    t2_min_meas = min(
        min(float(w.t2_start_k), float(w.t2_end_k), float(w.t2_mid_k)) for w in windows
    )
    band = max(float(band_k), 0.05)
    tail_pairs = [(i_w, w) for i_w, w in enumerate(windows) if float(w.t2_mid_k) <= t2_min_meas + band]
    tail_wins = [w for _, w in tail_pairs]

    t1_vals = [float(w.t1_mid_k) for w in tail_wins if w.t1_mid_k is not None and math.isfinite(w.t1_mid_k)]
    if not t1_vals:
        t1_vals = [float(w.t1_mid_k) for w in windows if w.t1_mid_k is not None and math.isfinite(w.t1_mid_k)]
    t1_mean = float(np.mean(t1_vals)) if t1_vals else None
    t_scr_src = tail_wins if tail_wins else list(windows)
    t_scr_mean = float(np.mean([float(w.t_screen_mid_k) for w in t_scr_src]))

    # Local weighted linear fit N(T) = a + s_cold * (T - t_bar) inside [t2_min, t2_min + band_k]
    t_min_loaded: float | None = None
    t_min_loaded_sd: float | None = None
    t_min_is_projected = True
    slope_cold: float | None = None
    slope_cold_sd: float | None = None
    note = "narrow_band_linear_fit"
    max_root_extrap_k = 0.35

    if len(tail_pairs) >= 2:
        ts = np.array([float(w.t2_mid_k) for _, w in tail_pairs], dtype=np.float64)
        ns_vs = [_window_empirical_net(i_w, w) for i_w, w in tail_pairs]
        ys = np.array([x[0] for x in ns_vs], dtype=np.float64)
        ws = np.array([1.0 / x[1] for x in ns_vs], dtype=np.float64)
        t_span = float(np.max(ts) - np.min(ts))
        w_sum = float(np.sum(ws))
        t_bar = float(np.sum(ws * ts) / max(w_sum, 1e-18))
        y_bar = float(np.sum(ws * ys) / max(w_sum, 1e-18))
        if t_span >= 0.02:
            dt = ts - t_bar
            s_tt = float(np.sum(ws * dt * dt))
            if s_tt > 1e-12:
                s_hat = float(np.sum(ws * dt * (ys - y_bar)) / s_tt)
                var_a = 1.0 / max(w_sum, 1e-18)
                var_s = 1.0 / s_tt
                slope_cold = s_hat
                slope_cold_sd = math.sqrt(var_s)
                if s_hat > 1e-3:
                    t_root = float(t_bar - y_bar / s_hat)
                    extrap_k = t2_min_meas - t_root
                    if extrap_k > max_root_extrap_k + 1e-9:
                        note = "root_extrapolation_exceeds_0p35k_limit"
                        t_min_loaded = None
                        t_min_loaded_sd = None
                        t_min_is_projected = True
                    else:
                        t_min_loaded = t_root
                        var_tmin = var_a / (s_hat * s_hat) + ((y_bar / (s_hat * s_hat)) ** 2) * var_s
                        t_min_loaded_sd = math.sqrt(max(var_tmin, 1e-12))
                        root_bracketed = bool(float(np.min(ys)) <= 0.0 <= float(np.max(ys)))
                        t_min_is_projected = not (
                            root_bracketed and t_root >= t2_min_meas - 1e-9
                        )
                else:
                    note = "flat_or_nonpositive_cold_slope"
        else:
            note = "settled_narrow_span_no_slope"
            if abs(y_bar) <= 0.05:
                t_min_loaded = t_bar
                t_min_loaded_sd = max(0.02, 0.5 * t_span)
                t_min_is_projected = False
    elif len(tail_pairs) == 1:
        note = "single_cold_window"
        y0, _ = _window_empirical_net(*tail_pairs[0])
        if abs(y0) <= 0.05:
            t_min_loaded = float(tail_pairs[0][1].t2_mid_k)
            t_min_loaded_sd = 0.05
            t_min_is_projected = False

    # Genuine bracketing check around t_ref_k (4.2 K):
    # Require either (a) a single narrow crossing window (span <= 0.35 K, lo <= t_ref <= hi), or
    # (b) >= 2 local windows within support_half_width_k whose endpoints & midpoints bracket t_ref.
    near_4p2_pairs: list[tuple[int, WindowSummary]] = []
    has_narrow_crossing = False
    for i_w, w in enumerate(windows):
        w_lo = min(float(w.t2_start_k), float(w.t2_end_k))
        w_hi = max(float(w.t2_start_k), float(w.t2_end_k))
        w_span = w_hi - w_lo
        narrow_bracket = (w_lo <= t_ref_k + 1e-9) and (t_ref_k <= w_hi + 1e-9) and (w_span <= 0.35 + 1e-9)
        if narrow_bracket:
            has_narrow_crossing = True
        if abs(float(w.t2_mid_k) - t_ref_k) <= support_half_width_k or narrow_bracket:
            near_4p2_pairs.append((i_w, w))

    has_multi_bracket = False
    if len(near_4p2_pairs) >= 2:
        mids_4 = [float(w.t2_mid_k) for _, w in near_4p2_pairs]
        los_4 = [min(float(w.t2_start_k), float(w.t2_end_k)) for _, w in near_4p2_pairs]
        his_4 = [max(float(w.t2_start_k), float(w.t2_end_k)) for _, w in near_4p2_pairs]
        has_multi_bracket = (
            min(los_4) <= t_ref_k + 1e-9
            and max(his_4) >= t_ref_k - 1e-9
            and min(mids_4) <= t_ref_k + 1e-9
            and max(mids_4) >= t_ref_k - 1e-9
        )

    has_4p2 = has_narrow_crossing or has_multi_bracket
    net_4p2: float | None = None
    net_4p2_sd: float | None = None
    q2_4p2: float | None = None
    q2_4p2_sd: float | None = None

    if has_4p2:
        ts4 = np.array([float(w.t2_mid_k) for _, w in near_4p2_pairs], dtype=np.float64)
        nv4 = [_window_empirical_net(i_w, w) for i_w, w in near_4p2_pairs]
        ys4 = np.array([x[0] for x in nv4], dtype=np.float64)
        ws4 = np.array([1.0 / x[1] for x in nv4], dtype=np.float64)
        if len(near_4p2_pairs) >= 2 and float(np.max(ts4) - np.min(ts4)) >= 0.05:
            dx = ts4 - t_ref_k
            w00 = float(np.sum(ws4))
            w01 = float(np.sum(ws4 * dx))
            w11 = float(np.sum(ws4 * dx * dx))
            det = w00 * w11 - w01 * w01
            if det > 1e-18:
                b0_rhs = float(np.sum(ws4 * ys4))
                b1_rhs = float(np.sum(ws4 * dx * ys4))
                net_4p2 = float((w11 * b0_rhs - w01 * b1_rhs) / det)
                net_4p2_sd = math.sqrt(max(w11 / det, 1e-12))
            else:
                net_4p2 = float(np.sum(ws4 * ys4) / max(w00, 1e-18))
                net_4p2_sd = math.sqrt(1.0 / max(w00, 1e-18))
        else:
            w00 = float(np.sum(ws4))
            net_4p2 = float(np.sum(ws4 * ys4) / max(w00, 1e-18))
            net_4p2_sd = math.sqrt(1.0 / max(w00, 1e-18))

        rad_4p2 = float(np.mean([w.rad_drive_w_per_m2 for _, w in near_4p2_pairs])) * eps_a
        q2_4p2 = float(net_4p2 + belief.background_mean_w + rad_4p2)
        q2_4p2_sd = math.hypot(float(net_4p2_sd), float(belief.background_sd_w))

    return ColdTailEstimate(
        t2_min_measured_k=float(t2_min_meas),
        t_min_loaded_k=t_min_loaded,
        t_min_loaded_sd_k=t_min_loaded_sd,
        slope_cold_w_per_k=slope_cold,
        slope_cold_sd_w_per_k=slope_cold_sd,
        n_fit_windows=len(tail_pairs),
        fit_band_k=band,
        net_4p2k_w=net_4p2,
        net_4p2k_sd_w=net_4p2_sd,
        q2_4p2k_w=q2_4p2,
        q2_4p2k_sd_w=q2_4p2_sd,
        has_4p2k_support=has_4p2,
        t1_mean_k=t1_mean,
        t_screen_mean_k=t_scr_mean,
        note=note,
        t_min_loaded_is_projected=t_min_is_projected,
    )


__all__ = [
    "ASSEMBLY_PARAM_GROUPS",
    "ASSEMBLY_PARAM_NAMES",
    "B2A_NAT17_MID_T_GRID_K",
    "DEFAULT_Q2_PRIOR_MEAN_W",
    "DEFAULT_T_GRID_K",
    "IDX_B0",
    "IDX_BG_FIX_FRAC",
    "IDX_CONTACT_EXP",
    "IDX_CP_SCALE",
    "IDX_CU_RRR",
    "IDX_LN_G20",
    "IDX_LN_HEATER_G",
    "IDX_LN_K_SCALE",
    "IDX_LN_POWER_GAIN",
    "IDX_LN_RAD",
    "IDX_STAGE2_MASS",
    "NUISANCE_NAMES",
    "N_ASSEMBLY_PARAMS",
    "SIGMA_SB",
    "CartridgeSubstep",
    "CartridgeWindowInput",
    "CartridgeWindowOutput",
    "ColdTailEstimate",
    "FastNode0EnthalpyTable",
    "MapLaplaceResult",
    "NoiseModelConfig",
    "PowerIntegralResult",
    "PredictedGain",
    "PriorSpec",
    "QuadratureMixtureComponents",
    "QuadratureMixtureSummary",
    "ScalarMixtureMoments",
    "SequentialBayesianEstimator",
    "UnifiedCartridgeState",
    "WindowSummary",
    "_lag_transfer_and_deriv",
    "batch_map_laplace",
    "build_default_prior",
    "build_prior_from_assembly",
    "copper_cp_j_per_kg_k",
    "copper_dcp_dt_j_per_kg_k2",
    "copper_enthalpy_j_per_kg",
    "estimate_local_cold_tail",
    "eval_q2_smooth_and_slope",
    "exact_trapezoidal_weights",
    "forward_window_model_and_jac",
    "integrate_power_trapezoidal",
    "integrate_power_zoh",
    "predict_information_gain",
    "propagate_cartridge_trajectory",
    "propagate_cartridge_window",
    "q2_basis_deriv_weights",
    "q2_basis_weights",
    "q2_prior_curve_w",
    "solve_map_laplace",
    "ss304_cp_j_per_kg_k",
    "ss304_enthalpy_j_per_kg",
    "validate_t_grid_k",
    "window_mean_q2_slope",
]
