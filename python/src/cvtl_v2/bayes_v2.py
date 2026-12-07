"""Bayes v2: smooth-gradient cryogenic calorimeter inference, preconditioned NUTS, and trust diagnostics.

Key properties:
- C1-smooth PCHIP boundary interpolation for (T2, T_screen, T_intercept) evaluated at true
  stage time t (with C1 tangent extension past t1) paired with power-jump-aligned
  _JumpKvaerno5 (held clamping on power only), 4 K-scaled vectorized atol, and exact
  DirectAdjoint (AD vs ForwardMode ~1e-12..1e-16; continuous gradient convergence
  g(1e-8) vs g(1e-9) < 1e-6 on drifting ramps; AD vs FD bounded by O(rtol/eps) adaptive
  step-switching jitter on stiff steps).
- Exact NIST OFHC Cu (C1) and real NIST SS304 (C0 cp / C1 enthalpy) specific heat with
  Debye/Dulong-Petit continuation on [2, 330] K; NIST Monograph 177 k_Cu(T; RRR) with
  Matthiessen W_i0 deviation term and 4-panel composite Gauss-Legendre integration.
- Exact 8-point Gauss-Legendre contact conductance integral int_{T2}^{T_c} G_c(T) dT,
  exact right-held heater energy conservation (|E_h_ODE - E_h_exact|/L << 1 uW even on
  ramps and noisy plateaus), and selectable serial vs C1 T-branch (dead-end cu_tail stub)
  thermal topology.
- Multivariate correlated OU + white Kalman likelihood (common-mode + idiosyncratic),
  lower-bounded noise inflation eta, modified-Newton Armijo MAP, fail-closed PSIS-IS gate,
  Laplace-Cholesky whitened BlackJAX NUTS, and double-likelihood Posterior SBC
  (Sailynoja et al. 2025).
"""

from __future__ import annotations

import csv
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, rankdata

from . import _oed_thermal as oed
from .contracts import ContractError, validate_journal, validate_pair, validate_passport
from .materials import _NIST_CATALOG, _segment
from .thermal import SIGMA, _JumpKvaerno5

jax.config.update("jax_enable_x64", True)

_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
_GL8_X, _GL8_W = (_GL8_X + 1.0) * 0.5, _GL8_W * 0.5
_PANEL4_FRACS = np.linspace(0.0, 1.0, 5)
_T_EXT_MIN = 2.0
_T_EXT_MAX = 330.0
_H_GRID_N = 64
_ZERO_POWER_NOISE_TOL_W = 5e-4  # 0.5 mW ADC zero-offset floor on OFF / 0 W Keithley 2604B ranges


def _softplus_floor(x, floor: float, scale: float = 0.05):
    """Smooth C-infinity lower bound approaching max(x, floor) with transition width ``scale``."""
    return floor + scale * jax.nn.softplus((x - floor) / scale)


@lru_cache(maxsize=1)
def _nist_catalog_coeffs():
    """Load exact analytical NIST coefficients for OFHC RRR=100 Cu (cp, k) and SS304 (cp)."""
    coeffs = {}
    for row in csv.reader(Path(_NIST_CATALOG).read_text(encoding="utf-8").splitlines()):
        if not row or row[0].startswith("#"):
            continue
        if (row[0], row[1]) in {("ofhc_rrr100", "cp"), ("ofhc_rrr100", "k"), ("ss304", "cp")}:
            coeffs[(row[0], row[1])] = np.asarray(row[5:], dtype=np.float64)
    if set(coeffs) != {("ofhc_rrr100", "cp"), ("ofhc_rrr100", "k"), ("ss304", "cp")}:
        raise ValueError("NIST catalog missing required ofhc_rrr100 / ss304 coefficients")
    return coeffs


def _nist_ofhc_coeffs():
    c = _nist_catalog_coeffs()
    return c[("ofhc_rrr100", "cp")], c[("ofhc_rrr100", "k")]


@lru_cache(maxsize=4)
def _cp_continuation_params(material: str):
    """Precompute C1 log-log boundary values and physically bounded slopes at 4 K and 300 K."""
    c_cp = _nist_catalog_coeffs()[(material, "cp")]

    def _poly_and_deriv(t_k: float) -> tuple[float, float]:
        lt = math.log10(t_k)
        val = 0.0
        dval = 0.0
        for p, coeff in enumerate(c_cp):
            val += coeff * (lt**p)
            if p >= 1:
                dval += p * coeff * (lt ** (p - 1))
        # d(log10 cp) / d(log10 T) == d(ln cp) / d(ln T)
        return val, dval

    v_lo, s_lo = _poly_and_deriv(4.0)
    v_hi, s_hi = _poly_and_deriv(300.0)
    # Debye/electronic low-T slope must stay positive; high-T Dulong-Petit slope must stay >= 0
    s_lo = float(np.clip(s_lo, 0.5, 3.5))
    s_hi = float(np.clip(s_hi, 0.0, 1.0))
    return c_cp, v_lo, s_lo, v_hi, s_hi


def _cp_poly_smooth(t_val, material: str):
    """NIST specific heat cp(T) [J/(kg*K)] on [2, 330] K with physical Debye/Dulong-Petit tails.

    C1-smooth for OFHC Cu; C0-continuous cp (C1-smooth enthalpy H, with 4 K and 300 K anchored
    in the quadrature grid) for SS304 where raw NIST boundary slopes are clipped to [0.5, 0.0].
    """
    c_cp_np, v_lo, s_lo, v_hi, s_hi = _cp_continuation_params(material)
    c_cp = jnp.asarray(c_cp_np)
    tc = jnp.clip(t_val, _T_EXT_MIN, _T_EXT_MAX)
    t_in = jnp.clip(tc, 4.0, 300.0)
    lt_in = jnp.log10(t_in)
    acc = jnp.zeros_like(lt_in)
    for coeff in reversed(c_cp):
        acc = acc * lt_in + coeff
    lt = jnp.log10(tc)
    log_lo = v_lo + s_lo * (lt - math.log10(4.0))
    log_hi = v_hi + s_hi * (lt - math.log10(300.0))
    log_cp = jnp.where(tc < 4.0, log_lo, jnp.where(tc > 300.0, log_hi, acc))
    return jnp.power(10.0, log_cp)


def _cp_nist_smooth(t_val):
    """C1-smooth NIST specific heat cp(T) [J/(kg*K)] for OFHC copper on [2, 330] K."""
    return _cp_poly_smooth(t_val, "ofhc_rrr100")


def _cp_ss304_smooth(t_val):
    """NIST specific heat cp(T) [J/(kg*K)] for austenitic SS304 on [2, 330] K (C0 cp, C1 enthalpy)."""
    return _cp_poly_smooth(t_val, "ss304")


def _k_nist_smooth(t_val):
    """C-infinity NIST thermal conductivity k(T) [W/(m*K)] for OFHC RRR=100 on [2, 330] K."""
    a, b, c, d, e, f, g, h, i = _nist_ofhc_coeffs()[1]
    tc = jnp.clip(t_val, _T_EXT_MIN, _T_EXT_MAX)
    s = jnp.sqrt(tc)
    log_k = (a + c * s + e * tc + g * tc * s + i * tc * tc) / (
        1.0 + b * s + d * tc + f * tc * s + h * tc * tc
    )
    return jnp.power(10.0, log_k)


# NIST Monograph 177 (Simon, Drexler & Reed, 1992) copper thermal conductivity parameters
_MONO177_P1 = 1.754e-8
_MONO177_P2 = 2.763
_MONO177_P3 = 1102.0
_MONO177_P4 = -0.165
_MONO177_P5 = 70.0
_MONO177_P6 = 1.756
_MONO177_P7_NUM = 0.838
_MONO177_BETA_SCALE = 0.634


def _k_cu_matthiessen(t_val, rrr):
    """C-infinity 3-term Hust-Lankford / NIST Monograph 177 copper conductivity k(T; RRR) [W/(m*K)].

    Implements ``1 / (W_0 + W_i + W_i0)`` with ``RRR = rho(273 K) / rho(4 K)``. Omits the small
    residual correction ``W_c(T)`` of the full Monograph 177 table (~2-3% above tabular RRR=30 at
    4-50 K); copper conductance is additionally scaled by the inferred parameter ``k_scale``.
    """
    tc = jnp.clip(t_val, _T_EXT_MIN, _T_EXT_MAX)
    beta = _MONO177_BETA_SCALE / rrr
    w0 = beta / tc
    wi = (_MONO177_P1 * jnp.power(tc, _MONO177_P2)) / (
        1.0
        + _MONO177_P1
        * _MONO177_P3
        * jnp.power(tc, _MONO177_P2 + _MONO177_P4)
        * jnp.exp(-jnp.power(_MONO177_P5 / tc, _MONO177_P6))
    )
    p7 = _MONO177_P7_NUM / jnp.power(beta / 3.0e-4, 0.1661)
    wi0 = p7 * wi * w0 / (wi + w0)
    return 1.0 / (w0 + wi + wi0)


def _k_diff(a, b, rrr=None):
    """C-infinity composite 4-panel x 8-pt Gauss-Legendre integral int_b^a k_Cu(T; RRR) dT."""
    gl_x, gl_w = jnp.asarray(_GL8_X), jnp.asarray(_GL8_W)
    fracs = jnp.asarray(_PANEL4_FRACS)
    ac = jnp.clip(a, _T_EXT_MIN, _T_EXT_MAX)
    bc = jnp.clip(b, _T_EXT_MIN, _T_EXT_MAX)
    la, lb = jnp.log(ac), jnp.log(bc)
    # Geometric panel edges stay C-infinity across a == b and resolve the sharp 20 K peak
    edges = jnp.exp(lb[..., None] + (la - lb)[..., None] * fracs)  # (..., 5)
    lo = edges[..., :-1]
    hi = edges[..., 1:]
    pts = lo[..., None] + (hi - lo)[..., None] * gl_x  # (..., 4, 8)
    k_vals = _k_nist_smooth(pts) if rrr is None else _k_cu_matthiessen(pts, rrr)
    return jnp.sum((hi - lo) * jnp.sum(k_vals * gl_w, axis=-1), axis=-1)


@lru_cache(maxsize=16)
def _natural_cubic_basis(knots: tuple[float, ...]):
    """Precompute linear map from knot values -> C2 natural cubic spline polynomial coeffs in ln(T).

    Returns array ``basis`` of shape ``(n_int, 4, K)`` so ``coeffs = einsum('ipk,k->ip', basis, vals)``
    yields exact C2 cubic segments ``c0*dx^3 + c1*dx^2 + c2*dx + c3`` on each interval ``[ln k_i, ln k_{i+1}]``.
    """
    log_k = np.log(np.asarray(knots, dtype=float))
    k = len(log_k)
    if k == 1:
        return np.zeros((0, 4, 1), dtype=float), log_k
    n_int = k - 1
    basis = np.zeros((n_int, 4, k), dtype=float)
    for j in range(k):
        e = np.zeros(k, dtype=float)
        e[j] = 1.0
        cs = CubicSpline(log_k, e, bc_type="natural")
        basis[:, :, j] = cs.c.T  # (n_int, 4)
    return basis, log_k


@lru_cache(maxsize=16)
def _enthalpy_ops(knots: tuple[float, ...]):
    """C2-smooth log-cubic cp multiplier & NIST Cu + SS304 enthalpy/inverse on [2, 330] K."""
    basis_np, log_knots_np = _natural_cubic_basis(knots)
    basis_j = jnp.asarray(basis_np)
    log_knots_j = jnp.asarray(log_knots_np)
    n_int = len(knots) - 1

    # Include all spline knots AND NIST continuation boundaries (4 K, 300 K) in anchor grid so
    # every quadrature cell is C-infinity (eliminates cell-interior C''/C''' quadrature errors).
    t_grid_np = np.unique(
        np.r_[np.geomspace(_T_EXT_MIN, _T_EXT_MAX, _H_GRID_N + 1), np.asarray(knots, dtype=float), 4.0, 300.0]
    )
    t_grid_np = t_grid_np[(t_grid_np >= _T_EXT_MIN) & (t_grid_np <= _T_EXT_MAX)]
    t_grid_j = jnp.asarray(t_grid_np)
    gl_x = jnp.asarray(_GL8_X)
    gl_w = jnp.asarray(_GL8_W)
    a_np, b_np = t_grid_np[:-1], t_grid_np[1:]
    quad_pts = jnp.asarray(a_np[:, None] + (b_np - a_np)[:, None] * _GL8_X)  # (N, 8)
    quad_w = jnp.asarray((b_np - a_np)[:, None] * _GL8_W)
    quad_w_cp = quad_w * _cp_nist_smooth(quad_pts)
    ss_cells = jnp.sum(quad_w * _cp_ss304_smooth(quad_pts), axis=-1)
    prefix_ss = jnp.concatenate((jnp.zeros(1, dtype=jnp.float64), jnp.cumsum(ss_cells)))

    def spline(values, t):
        lt = jnp.log(jnp.maximum(t, 1.0))
        if n_int == 0:
            return jnp.broadcast_to(values[0], jnp.shape(lt))
        # Natural cubic spline inside [knots[0], knots[-1]], true C2-matched linear continuation outside
        coeffs = jnp.einsum("ipk,k->ip", basis_j, values)  # (n_int, 4)
        idx = jnp.clip(jnp.searchsorted(log_knots_j[1:-1], lt, side="right"), 0, n_int - 1)
        dx = lt - log_knots_j[idx]
        c = coeffs[idx]  # (..., 4)
        interior = ((c[..., 0] * dx + c[..., 1]) * dx + c[..., 2]) * dx + c[..., 3]
        # Left endpoint slope at log_knots[0] (dx=0): c_first[2]; right endpoint slope at log_knots[-1]
        c_first = coeffs[0]
        slope_lo = c_first[2]
        val_lo = c_first[3]
        c_last = coeffs[-1]
        dx_last = log_knots_j[-1] - log_knots_j[-2]
        slope_hi = (3.0 * c_last[0] * dx_last + 2.0 * c_last[1]) * dx_last + c_last[2]
        val_hi = ((c_last[0] * dx_last + c_last[1]) * dx_last + c_last[2]) * dx_last + c_last[3]
        left_ext = val_lo + slope_lo * (lt - log_knots_j[0])
        right_ext = val_hi + slope_hi * (lt - log_knots_j[-1])
        return jnp.where(lt < log_knots_j[0], left_ext, jnp.where(lt > log_knots_j[-1], right_ext, interior))

    def prefix_fn(alpha):
        cells = jnp.sum(quad_w_cp * jnp.exp(spline(alpha, quad_pts)), axis=-1)
        return jnp.concatenate((jnp.zeros(1, dtype=alpha.dtype), jnp.cumsum(cells)))

    def partial(alpha, lo, hi):
        pts = lo[..., None] + (hi - lo)[..., None] * gl_x
        return (hi - lo) * jnp.sum(_cp_nist_smooth(pts) * jnp.exp(spline(alpha, pts)) * gl_w, axis=-1)

    def partial_ss(lo, hi):
        pts = lo[..., None] + (hi - lo)[..., None] * gl_x
        return (hi - lo) * jnp.sum(_cp_ss304_smooth(pts) * gl_w, axis=-1)

    def enthalpy(t, alpha, prefix):
        tc = jnp.clip(t, _T_EXT_MIN, _T_EXT_MAX)
        idx = _segment(t_grid_j, tc)
        return prefix[idx] + partial(alpha, t_grid_j[idx], tc)

    def enthalpy_ss(t):
        tc = jnp.clip(t, _T_EXT_MIN, _T_EXT_MAX)
        idx = _segment(t_grid_j, tc)
        return prefix_ss[idx] + partial_ss(t_grid_j[idx], tc)

    @jax.custom_jvp
    def decode(h, alpha, prefix):
        hc = jnp.clip(h, prefix[0], prefix[-1])
        idx = _segment(prefix, hc)
        lo, hi = t_grid_j[idx], t_grid_j[idx + 1]
        frac = (hc - prefix[idx]) / (prefix[idx + 1] - prefix[idx])
        temp = lo * jnp.power(hi / lo, jnp.clip(frac, 0.0, 1.0))
        target = hc - prefix[idx]
        for _ in range(6):
            err = partial(alpha, lo, temp) - target
            cp_eff = _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp))
            temp = jnp.clip(temp - err / cp_eff, lo, hi)
        return temp

    @decode.defjvp
    def _decode_jvp(primals, tangents):
        h, alpha, prefix = primals
        dh, dalpha, dprefix = tangents
        temp = decode(h, alpha, prefix)
        in_bounds = (h >= prefix[0]) & (h <= prefix[-1])
        idx = _segment(t_grid_j, temp)
        lo = t_grid_j[idx]
        dlocal = jax.jvp(lambda x: partial(x, lo, temp), (alpha,), (dalpha,))[1]
        cp_eff = _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp))
        dtemp = jnp.where(in_bounds, (dh - dprefix[idx] - dlocal) / cp_eff, 0.0)
        return temp, dtemp

    @jax.custom_jvp
    def decode_mixed(h_node, m_cu, m_ss, alpha, prefix_cu):
        """Invert total node enthalpy H = m_cu * h_Cu(T; alpha) + m_ss * h_SS304(T) -> T [K]."""
        pref_tot = m_cu * prefix_cu + m_ss * prefix_ss
        hc = jnp.clip(h_node, pref_tot[0], pref_tot[-1])
        idx = _segment(pref_tot, hc)
        lo, hi = t_grid_j[idx], t_grid_j[idx + 1]
        frac = (hc - pref_tot[idx]) / (pref_tot[idx + 1] - pref_tot[idx])
        temp = lo * jnp.power(hi / lo, jnp.clip(frac, 0.0, 1.0))
        target = hc - pref_tot[idx]
        for _ in range(6):
            err = m_cu * partial(alpha, lo, temp) + m_ss * partial_ss(lo, temp) - target
            c_eff = m_cu * _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp)) + m_ss * _cp_ss304_smooth(temp)
            temp = jnp.clip(temp - err / c_eff, lo, hi)
        return temp

    @decode_mixed.defjvp
    def _decode_mixed_jvp(primals, tangents):
        h_node, m_cu, m_ss, alpha, prefix_cu = primals
        dh_node, dm_cu, dm_ss, dalpha, dprefix_cu = tangents
        temp = decode_mixed(h_node, m_cu, m_ss, alpha, prefix_cu)
        pref_tot = m_cu * prefix_cu + m_ss * prefix_ss
        in_bounds = (h_node >= pref_tot[0]) & (h_node <= pref_tot[-1])
        idx = _segment(t_grid_j, temp)
        lo = t_grid_j[idx]
        p_cu = partial(alpha, lo, temp)
        p_ss = partial_ss(lo, temp)
        dp_cu = jax.jvp(lambda x: partial(x, lo, temp), (alpha,), (dalpha,))[1]
        dh_params = (
            dm_cu * (prefix_cu[idx] + p_cu)
            + dm_ss * (prefix_ss[idx] + p_ss)
            + m_cu * (dprefix_cu[idx] + dp_cu)
        )
        c_eff = m_cu * _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp)) + m_ss * _cp_ss304_smooth(temp)
        dtemp = jnp.where(in_bounds, (dh_node - dh_params) / c_eff, 0.0)
        return temp, dtemp

    # Attach extra helpers on returned tuple functions for callers that need SS304 mixed nodes
    decode.mixed = decode_mixed  # type: ignore[attr-defined]
    enthalpy.ss304 = enthalpy_ss  # type: ignore[attr-defined]
    enthalpy.prefix_ss = prefix_ss  # type: ignore[attr-defined]
    return spline, prefix_fn, enthalpy, decode


def _heater_enthalpy_ops(t_k: np.ndarray, c_j_k: np.ndarray):
    """Build C1 log-log PCHIP heater heat capacity C_h(T) [J/K], enthalpy H_h(T), and exact inverse on [2, 330] K."""
    t_arr = np.asarray(t_k, dtype=float)
    c_arr = np.asarray(c_j_k, dtype=float)
    if t_arr.ndim != 1 or t_arr.size < 2 or t_arr.shape != c_arr.shape:
        raise ValueError("heater_cp_table must be matching 1D arrays (T_K, C_J_K) with >= 2 points")
    if np.any(np.diff(t_arr) <= 0) or np.any(t_arr <= 0) or np.any(c_arr <= 0) or not (
        np.isfinite(t_arr).all() and np.isfinite(c_arr).all()
    ):
        raise ValueError("heater_cp_table temperatures must be strictly increasing positive and C_J_K > 0")

    log_t = np.log(t_arr)
    log_c = np.log(c_arr)
    if t_arr[0] > _T_EXT_MIN:
        slope_lo = (log_c[1] - log_c[0]) / (log_t[1] - log_t[0])
        slope_lo = float(np.clip(slope_lo, 0.0, 4.0))
        lt_min = math.log(_T_EXT_MIN)
        log_t = np.r_[lt_min, log_t]
        log_c = np.r_[log_c[0] + slope_lo * (lt_min - log_t[1]), log_c]
    if t_arr[-1] < _T_EXT_MAX:
        slope_hi = (log_c[-1] - log_c[-2]) / (log_t[-1] - log_t[-2])
        slope_hi = float(np.clip(slope_hi, 0.0, 2.0))
        lt_max = math.log(_T_EXT_MAX)
        log_t = np.r_[log_t, lt_max]
        log_c = np.r_[log_c, log_c[-1] + slope_hi * (lt_max - log_t[-2])]

    spl = PchipInterpolator(log_t, log_c)
    coeffs_j = jnp.asarray(spl.c.T)  # (M-1, 4)
    log_t_j = jnp.asarray(log_t)
    n_int = len(log_t) - 1

    # Include all PCHIP table knots in anchor grid so every cell is C-infinity (eliminates C'' kinks),
    # and coalesce float roundoff micro-cells (e.g. exp(log(330.0)) vs 330.0) while preserving exact endpoints.
    raw_grid = np.unique(np.r_[np.geomspace(_T_EXT_MIN, _T_EXT_MAX, _H_GRID_N + 1), np.exp(log_t)])
    raw_grid = raw_grid[(raw_grid >= _T_EXT_MIN) & (raw_grid <= _T_EXT_MAX)]
    cleaned_grid = [float(_T_EXT_MIN)]
    for tv in raw_grid[1:]:
        tf = float(tv)
        if tf - cleaned_grid[-1] < 1e-9:
            if abs(tf - _T_EXT_MAX) < 1e-9:
                cleaned_grid[-1] = float(_T_EXT_MAX)
        else:
            cleaned_grid.append(tf)
    if cleaned_grid[-1] != float(_T_EXT_MAX):
        cleaned_grid[-1] = float(_T_EXT_MAX)
    t_grid_np = np.asarray(cleaned_grid, dtype=np.float64)
    t_grid_j = jnp.asarray(t_grid_np)
    gl_x = jnp.asarray(_GL8_X)
    gl_w = jnp.asarray(_GL8_W)

    def c_heater(t):
        lt = jnp.log(jnp.clip(t, _T_EXT_MIN, _T_EXT_MAX))
        idx = jnp.clip(jnp.searchsorted(log_t_j[1:-1], lt, side="right"), 0, n_int - 1)
        dx = lt - log_t_j[idx]
        c = coeffs_j[idx]
        return jnp.exp(((c[..., 0] * dx + c[..., 1]) * dx + c[..., 2]) * dx + c[..., 3])

    a_np, b_np = t_grid_np[:-1], t_grid_np[1:]
    quad_pts = jnp.asarray(a_np[:, None] + (b_np - a_np)[:, None] * _GL8_X)
    cells = jnp.sum(jnp.asarray((b_np - a_np)[:, None] * _GL8_W) * c_heater(quad_pts), axis=-1)
    prefix_h = jnp.concatenate((jnp.zeros(1, dtype=jnp.float64), jnp.cumsum(cells)))

    def partial_h(lo, hi):
        pts = lo[..., None] + (hi - lo)[..., None] * gl_x
        return (hi - lo) * jnp.sum(c_heater(pts) * gl_w, axis=-1)

    def enthalpy_h(t):
        tc = jnp.clip(t, _T_EXT_MIN, _T_EXT_MAX)
        idx = _segment(t_grid_j, tc)
        return prefix_h[idx] + partial_h(t_grid_j[idx], tc)

    @jax.custom_jvp
    def decode_h(h):
        hc = jnp.clip(h, prefix_h[0], prefix_h[-1])
        idx = _segment(prefix_h, hc)
        lo, hi = t_grid_j[idx], t_grid_j[idx + 1]
        frac = (hc - prefix_h[idx]) / (prefix_h[idx + 1] - prefix_h[idx])
        temp = lo * jnp.power(hi / lo, jnp.clip(frac, 0.0, 1.0))
        target = hc - prefix_h[idx]
        for _ in range(6):
            err = partial_h(lo, temp) - target
            temp = jnp.clip(temp - err / c_heater(temp), lo, hi)
        return temp

    @decode_h.defjvp
    def _decode_h_jvp(primals, tangents):
        (h,) = primals
        (dh,) = tangents
        temp = decode_h(h)
        in_bounds = (h >= prefix_h[0]) & (h <= prefix_h[-1])
        return temp, jnp.where(in_bounds, dh / c_heater(temp), 0.0)

    return enthalpy_h, decode_h, float(prefix_h[-1])


def _innovations(residual, times_s, white_sd, corr_sd, tau_s, mask):
    """Exact 1D Kalman filter innovations and log-determinant for white + OU AR(1) noise."""
    wvar, cvar = white_sd**2, corr_sd**2

    def step(carry, inputs):
        mean, var, last_t, seen = carry
        obs, t, present = inputs
        dt = jnp.where(seen, jnp.maximum(t - last_t, 0.0), 0.0)
        phi = jnp.where(seen, jnp.exp(-dt / tau_s), 0.0)
        p_mean = jnp.where(seen, phi * mean, 0.0)
        p_var = jnp.where(seen, phi * phi * var + cvar * (1.0 - phi * phi), cvar)
        s = p_var + wvar
        innov = obs - p_mean
        gain = p_var / s
        upd_mean = p_mean + gain * innov
        upd_var = jnp.maximum((1.0 - gain) * p_var, 0.0)
        next_carry = (
            jnp.where(present, upd_mean, mean),
            jnp.where(present, upd_var, var),
            jnp.where(present, t, last_t),
            seen | present,
        )
        std_innov = jnp.where(present, innov / jnp.sqrt(s), 0.0)
        log_s = jnp.where(present, jnp.log(s), 0.0)
        return next_carry, (std_innov, log_s)

    init = (jnp.asarray(0.0), cvar, times_s[0], jnp.asarray(False))
    _, (std_innov, log_s) = jax.lax.scan(step, init, (residual, times_s, mask))
    return std_innov, log_s


def ar1_loglik_jax(residual, times_s, white_sd, corr_sd, tau_s, mask=None):
    use = jnp.ones_like(residual, dtype=bool) if mask is None else jnp.asarray(mask, dtype=bool)
    std_innov, log_s = _innovations(residual, times_s, white_sd, corr_sd, tau_s, use)
    n_obs = jnp.sum(use)
    return -0.5 * (jnp.sum(std_innov**2) + jnp.sum(log_s) + n_obs * jnp.log(2.0 * jnp.pi))


def _multivariate_innovations(residuals, times_s, white_sd, corr_sd, tau_s, mask, channel_corr: float):
    """Exact C-channel equicorrelated OU + white Kalman filter supporting arbitrary missing masks."""
    n_ch = residuals.shape[1]
    eye_c = jnp.eye(n_ch, dtype=jnp.float64)
    ones_c = jnp.ones((n_ch, n_ch), dtype=jnp.float64)
    sigma_ch = (1.0 - channel_corr) * eye_c + channel_corr * ones_c
    q0 = (corr_sd**2) * sigma_ch
    r0 = (white_sd**2) * sigma_ch

    def step(carry, inputs):
        mean, cov, last_t, seen = carry
        obs, t, m_bool = inputs
        dt = jnp.where(seen, jnp.maximum(t - last_t, 0.0), 0.0)
        phi = jnp.where(seen, jnp.exp(-dt / tau_s), 0.0)
        p_mean = jnp.where(seen, phi * mean, jnp.zeros_like(mean))
        p_cov = jnp.where(seen, (phi * phi) * cov + (1.0 - phi * phi) * q0, q0)

        m_f = m_bool.astype(jnp.float64)
        any_obs = jnp.any(m_bool)
        # Mask unobserved channels by replacing rows/cols of S with identity and zeroing innovations
        s_full = p_cov + r0
        m_outer = m_f[:, None] * m_f[None, :]
        s_masked = m_outer * s_full + jnp.diag(1.0 - m_f)
        l_s = jnp.linalg.cholesky(s_masked)
        innov = jnp.where(m_bool, obs - p_mean, 0.0)
        white_v = jax.lax.linalg.triangular_solve(l_s, innov, lower=True, left_side=True)
        log_det_s = 2.0 * jnp.sum(jnp.log(jnp.diag(l_s)))

        # Kalman update only for observed rows: H = diag(m_f), K = P H^T S_masked^{-1}
        ph_t = p_cov * m_f[None, :]
        # Solve S_masked X = (P H^T)^T => X^T = P H^T S_masked^{-1}
        z_k = jax.lax.linalg.triangular_solve(l_s, ph_t.T, lower=True, left_side=True)
        k_t = jax.lax.linalg.triangular_solve(l_s, z_k, lower=True, left_side=True, transpose_a=True)
        k_gain = k_t.T
        upd_mean = p_mean + k_gain @ innov
        upd_cov = p_cov - k_gain @ ph_t.T
        upd_cov = 0.5 * (upd_cov + upd_cov.T)

        next_carry = (
            jnp.where(any_obs, upd_mean, mean),
            jnp.where(any_obs, upd_cov, cov),
            jnp.where(any_obs, t, last_t),
            seen | any_obs,
        )
        return next_carry, (jnp.where(any_obs, white_v, 0.0), jnp.where(any_obs, log_det_s, 0.0))

    init = (jnp.zeros(n_ch, dtype=jnp.float64), q0, times_s[0], jnp.asarray(False))
    _, (white_vs, log_dets) = jax.lax.scan(step, init, (residuals, times_s, mask))
    return white_vs, log_dets


def _build_obs_event_schedule(obs_times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a (N, C) physical observation timestamp matrix into chronological event groups.

    Channels sharing a timestamp within 1e-9 s occupy the same event row (preserving
    simultaneous white-noise cross-correlation); asynchronous timestamps occupy distinct
    chronological event rows so the OU latent process advances by exact physical dt.
    Every (i, c) slot appears in exactly one event row.
    """
    n_t, n_c = obs_times_s.shape
    entries = sorted(
        (float(obs_times_s[i, c]), c, i) for i in range(n_t) for c in range(n_c)
    )
    ev_times: list[float] = []
    ev_rows: list[list[int]] = []
    ev_valid: list[list[bool]] = []
    for t_val, c_idx, r_idx in entries:
        if ev_times and abs(t_val - ev_times[-1]) <= 1e-9 and not ev_valid[-1][c_idx]:
            ev_rows[-1][c_idx] = r_idx
            ev_valid[-1][c_idx] = True
        else:
            row_arr = [0] * n_c
            val_arr = [False] * n_c
            row_arr[c_idx] = r_idx
            val_arr[c_idx] = True
            ev_times.append(t_val)
            ev_rows.append(row_arr)
            ev_valid.append(val_arr)
    return (
        np.asarray(ev_times, dtype=float),
        np.asarray(ev_rows, dtype=np.int32),
        np.asarray(ev_valid, dtype=bool),
    )


def correlated_ar1_loglik_jax(
    residuals,
    times_s,
    white_sd,
    corr_sd,
    tau_s,
    mask,
    channel_corr: float = 0.0,
    event_schedule=None,
):
    """Exact multivariate Gaussian log-likelihood for C equicorrelated OU + white channels."""
    use = jnp.asarray(mask, dtype=bool)
    times_j = jnp.asarray(times_s, dtype=jnp.float64)
    if channel_corr <= 0.0 or residuals.shape[1] == 1:
        if times_j.ndim == 2:
            terms = jax.vmap(
                lambda r, t, m: ar1_loglik_jax(r, t, white_sd, corr_sd, tau_s, m),
                in_axes=(1, 1, 1),
            )(residuals, times_j, use)
        else:
            terms = jax.vmap(
                lambda r, m: ar1_loglik_jax(r, times_j, white_sd, corr_sd, tau_s, m),
                in_axes=(1, 1),
            )(residuals, use)
        return terms.sum()
    if event_schedule is not None:
        ev_t, ev_rows, ev_valid = event_schedule
        cols = jnp.arange(residuals.shape[1])[None, :]
        r_ev = residuals[ev_rows, cols]
        m_ev = ev_valid & use[ev_rows, cols]
        white_vs, log_dets = _multivariate_innovations(r_ev, ev_t, white_sd, corr_sd, tau_s, m_ev, channel_corr)
    else:
        white_vs, log_dets = _multivariate_innovations(residuals, times_j, white_sd, corr_sd, tau_s, use, channel_corr)
    n_obs = jnp.sum(use)
    return -0.5 * (jnp.sum(white_vs**2) + jnp.sum(log_dets) + n_obs * jnp.log(2.0 * jnp.pi))


def build_gp_prior_cholesky(
    knots_k: tuple[float, ...],
    *,
    alpha_sd: float = 0.05,
    beta_sd: float = 0.80,
    alpha_length_scale_lnt: float = 1.5,
    beta_length_scale_lnt: float = 1.5,
    kernel: str = "matern32",
    other_sds: np.ndarray | list[float],
    jitter: float = 1e-10,
) -> np.ndarray:
    """Build lower-triangular prior Cholesky factor with GP correlation across ln(T) knots.

    Parameter ordering matches ``BayesV2Model``:
    ``[alpha_1..K, beta_1..K, *other_sds]``.
    """
    if kernel not in {"matern12", "matern32", "rbf", "diagonal"}:
        raise ValueError(f"unsupported GP kernel: {kernel}")
    ln_t = np.log(np.asarray(knots_k, dtype=float))
    dist = np.abs(ln_t[:, None] - ln_t[None, :])

    def cov_block(sd: float, ell: float) -> np.ndarray:
        if kernel == "diagonal" or len(ln_t) == 1:
            return np.eye(len(ln_t)) * (sd**2)
        r = dist / max(ell, 1e-6)
        if kernel == "matern12":
            kmat = np.exp(-r)
        elif kernel == "matern32":
            s3 = math.sqrt(3.0) * r
            kmat = (1.0 + s3) * np.exp(-s3)
        else:
            kmat = np.exp(-0.5 * r * r)
        return (sd**2) * kmat + jitter * np.eye(len(ln_t))

    other = np.asarray(other_sds, dtype=float)
    if other.ndim != 1 or np.any(other <= 0) or not np.isfinite(other).all():
        raise ValueError("other_sds must be 1D finite positive values")
    k = len(ln_t)
    dim = 2 * k + other.size
    cov = np.zeros((dim, dim), dtype=float)
    cov[:k, :k] = cov_block(alpha_sd, alpha_length_scale_lnt)
    cov[k : 2 * k, k : 2 * k] = cov_block(beta_sd, beta_length_scale_lnt)
    cov[2 * k :, 2 * k :] = np.diag(other**2)
    return np.linalg.cholesky(cov)


def _pchip_coeffs(times: np.ndarray, values_3col: np.ndarray) -> np.ndarray:
    """Precompute C1-smooth cubic PCHIP polynomial coefficients shape (N-1, 4, 3) for Horner eval."""
    n = len(times)
    coeffs = np.zeros((n - 1, 4, 3), dtype=float)
    for col in range(3):
        spl = PchipInterpolator(times, values_3col[:, col])
        # scipy PPoly.c has shape (4, N-1): c[0]*dt^3 + c[1]*dt^2 + c[2]*dt + c[3]
        coeffs[:, :, col] = spl.c.T
    return coeffs


class BayesV2Model:
    """Smooth-gradient 4-node cryogenic calorimeter ODE model with correlated noise and topology support."""

    def __init__(
        self,
        times_s,
        forcing,
        assembly_si,
        initial_k,
        sensor_nodes,
        windows_s,
        theta0,
        prior_cholesky,
        white_sd: float,
        corr_sd: float,
        tau_s: float,
        *,
        rtol: float = 1e-8,
        knots_k=oed.KNOTS_K,
        fit_eta: bool = True,
        fit_rrr: bool = False,
        background_unknown: bool = False,
        adjoint: str = "direct",
        max_steps: int | None = None,
        smooth_forcing: bool = True,
        heater_cp_table: tuple[np.ndarray, np.ndarray] | None = None,
        ss304_mass_by_node: tuple[float, float, float] = (0.0, 0.0, 0.0),
        topology: str = "serial",
        rad_fractions: tuple[float, float, float] = (0.25, 0.55, 0.20),
        channel_corr: float = 0.0,
        eta_min: float = 0.0,
        obs_times_s: np.ndarray | None = None,
    ):
        self.times_s = np.asarray(times_s, dtype=float)
        self.forcing = np.asarray(forcing, dtype=float)
        self.assembly = np.asarray(assembly_si, dtype=float)
        self.initial_k = np.asarray(initial_k, dtype=float)
        self.sensor_nodes = tuple(map(int, sensor_nodes))
        self.windows_s = np.asarray(windows_s, dtype=float)
        self.theta0 = np.asarray(theta0, dtype=float)
        self.prior_cholesky = np.asarray(prior_cholesky, dtype=float)
        self.white_sd = float(white_sd)
        self.corr_sd = float(corr_sd)
        self.tau_s = float(tau_s)
        if not (math.isfinite(self.white_sd) and math.isfinite(self.corr_sd) and math.isfinite(self.tau_s)):
            raise ValueError("white_sd, corr_sd, and tau_s must be finite")
        if self.white_sd < 0.0 or self.corr_sd < 0.0 or (self.white_sd + self.corr_sd) <= 0.0:
            raise ValueError("white_sd and corr_sd must be nonnegative with white_sd + corr_sd > 0")
        if self.tau_s <= 0.0:
            raise ValueError("tau_s must be strictly positive")
        self.rtol = float(rtol)
        self.knots_k = tuple(map(float, knots_k))
        self.fit_eta = bool(fit_eta)
        self.fit_rrr = bool(fit_rrr)
        self.background_unknown = bool(background_unknown)
        self.adjoint = str(adjoint)
        self.smooth_forcing = bool(smooth_forcing)
        self.heater_cp_table = (
            (np.asarray(heater_cp_table[0], dtype=float), np.asarray(heater_cp_table[1], dtype=float))
            if heater_cp_table is not None
            else None
        )
        self.ss304_mass_by_node = np.asarray(ss304_mass_by_node, dtype=float)
        if self.ss304_mass_by_node.shape != (3,) or np.any(self.ss304_mass_by_node < 0) or not np.isfinite(self.ss304_mass_by_node).all():
            raise ValueError("ss304_mass_by_node must be 3 finite nonnegative masses [kg]")
        if topology not in {"serial", "c1_t_branch"}:
            raise ValueError(f"unsupported topology: {topology!r} (expected 'serial' or 'c1_t_branch')")
        self.topology = topology
        self.rad_fractions = np.asarray(rad_fractions, dtype=float)
        if self.rad_fractions.shape != (3,) or np.any(self.rad_fractions < 0) or not math.isclose(float(self.rad_fractions.sum()), 1.0, abs_tol=1e-6):
            raise ValueError("rad_fractions must be 3 nonnegative floats summing to 1.0")
        self.channel_corr = float(channel_corr)
        if not (0.0 <= self.channel_corr < 0.98):
            raise ValueError("channel_corr must lie in [0.0, 0.98)")
        self.eta_min = float(eta_min)
        if self.eta_min < 0.0:
            raise ValueError("eta_min must be nonnegative")
        self.obs_times_s = None if obs_times_s is None else np.asarray(obs_times_s, dtype=float)
        if self.obs_times_s is not None:
            if self.obs_times_s.shape != (len(self.times_s), len(self.sensor_nodes)):
                raise ValueError("obs_times_s must have shape (len(times_s), len(sensor_nodes))")
            if not np.all(np.isfinite(self.obs_times_s)):
                raise ValueError("obs_times_s must contain only finite timestamps")
            self._obs_event_schedule = _build_obs_event_schedule(self.obs_times_s)
            self._obs_event_schedule_j = (
                jnp.asarray(self._obs_event_schedule[0], dtype=jnp.float64),
                jnp.asarray(self._obs_event_schedule[1], dtype=jnp.int32),
                jnp.asarray(self._obs_event_schedule[2], dtype=bool),
            )
        else:
            self._obs_event_schedule = None
            self._obs_event_schedule_j = None

        k = len(self.knots_k)
        n = len(self.sensor_nodes)
        if self.times_s.ndim != 1 or len(self.times_s) < 2 or np.any(np.diff(self.times_s) <= 0):
            raise ValueError("times_s must be strictly increasing with >= 2 points")
        if self.forcing.shape != (len(self.times_s), 4) or not np.isfinite(self.forcing).all():
            raise ValueError("forcing must be finite (N, 4): [T2, T_screen, T_intercept, P_h]")
        if self.assembly.shape != (6,) or np.any(self.assembly <= 0):
            raise ValueError("assembly_si must be 6 positive floats: [m_top, m_mid, m_bot, C_heater, A/L_1, A/L_2]")
        if self.initial_k.shape != (4,) or np.any((self.initial_k < 2.2) | (self.initial_k > 325.0)):
            raise ValueError("initial_k must be 4 temperatures in [2.2, 325.0] K")
        if self.windows_s.ndim != 2 or self.windows_s.shape[1] != 2:
            raise ValueError("windows_s must have shape (M, 2)")
        idx = np.searchsorted(self.times_s, self.windows_s)
        if np.any(idx >= len(self.times_s)) or not np.array_equal(self.times_s[idx], self.windows_s):
            raise ValueError("window endpoints must lie on times_s grid")
        self._indices = idx

        p = self.theta0.size
        base = 2 * k + 9 + n + int(self.fit_rrr) + int(self.fit_eta)
        self._has_common = p == base + 1
        if p not in (base, base + 1):
            raise ValueError(f"theta0 length {p} incompatible with expected {base} (or {base + 1} with common offset)")
        if self.prior_cholesky.shape != (p, p) or not np.allclose(self.prior_cholesky, np.tril(self.prior_cholesky)):
            raise ValueError("prior_cholesky must be lower-triangular (p, p)")
        if np.any(np.diag(self.prior_cholesky) <= 0):
            raise ValueError("prior_cholesky diagonal must be strictly positive")

        self.dimension = p
        self._rrr_idx = (p - 1 - int(self.fit_eta)) if self.fit_rrr else None
        self.parameter_names = (
            *(f"alpha_{i + 1}" for i in range(k)),
            *(f"beta_{i + 1}" for i in range(k)),
            "ln_G_hf",
            "ln_k_Cu",
            "ln_eps_A",
            "ln_G_wire",
            "B0_W",
            "delta_T_screen_K",
            "delta_T_intercept_K",
            "delta_T2_K",
            "delta_P_fraction",
            *(f"delta_T_sensor_{i}_K" for i in self.sensor_nodes),
            *(("delta_T_common_K",) if self._has_common else ()),
            *(("ln_RRR",) if self.fit_rrr else ()),
            *(("ln_eta",) if self.fit_eta else ()),
        )
        self._pchip = _pchip_coeffs(self.times_s, self.forcing[:, :3])
        self._simulate = self._build(self.adjoint, max_steps)
        self._simulate_jvp = self._build("forward", max_steps)

    def theta(self, z):
        return jnp.asarray(self.theta0) + jnp.asarray(self.prior_cholesky) @ z

    def _build(self, adjoint: str, max_steps: int | None):
        kind = {
            "checkpoint": dfx.RecursiveCheckpointAdjoint,
            "direct": dfx.DirectAdjoint,
            "forward": dfx.ForwardMode,
        }
        if adjoint not in kind:
            raise ValueError(f"unsupported adjoint: {adjoint}")

        times = self.times_s
        f_arr = self.forcing
        pchip_j = jnp.asarray(self._pchip)
        grid_j = jnp.asarray(times)
        f_j = jnp.asarray(f_arr)
        assembly_j = jnp.asarray(self.assembly)
        ss_mass_np = self.ss304_mass_by_node
        ss_mass_j = jnp.asarray(ss_mass_np)
        has_ss304 = bool(np.any(ss_mass_np > 0.0))
        rad_f_j = jnp.asarray(self.rad_fractions)
        is_t_branch = self.topology == "c1_t_branch"
        init_j = jnp.asarray(self.initial_k)
        k = len(self.knots_k)
        n_sens = len(self.sensor_nodes)
        sensor_nodes_tuple = self.sensor_nodes
        has_common = self._has_common
        smooth_forcing = self.smooth_forcing
        gl8_x = jnp.asarray(_GL8_X)
        gl8_w = jnp.asarray(_GL8_W)
        qc_edges = jnp.asarray(
            np.unique(np.r_[_T_EXT_MIN, np.asarray(self.knots_k, dtype=float), _T_EXT_MAX]),
            dtype=jnp.float64,
        )

        # Place every power-change interior knot in jump_ts so _JumpKvaerno5 holds t_eff inside the
        # active interval even at Kvaerno5's c2=1.2303 stage; paired with exact right-held interval power
        # f_j[j, 3], this conserves heater energy to ~1e-8 uW across steps, ramps, and noisy plateaus!
        p_int_arr = f_arr[:-1, 3]
        dp = np.abs(np.diff(p_int_arr))
        jump = times[1:-1][dp > 0.0] if len(times) > 2 else np.empty(0, dtype=float)
        budget = max_steps or max(16384 if self.rtol <= 1e-8 else 8192, 40 * len(times))

        # Physically scaled per-state atol matched to rtol (~10 nK * C_i(4 K) at rtol=1e-8) so
        # adaptive step-switching noise stays far below FD perturbation levels (AD vs FD < 1e-5).
        cp_cu_4k = float(_cp_nist_smooth(jnp.asarray(4.0)))
        cp_ss_4k = float(_cp_ss304_smooth(jnp.asarray(4.0)))
        if self.heater_cp_table is not None:
            c_h_4k = float(np.interp(4.0, self.heater_cp_table[0], self.heater_cp_table[1]))
        else:
            c_h_4k = float(self.assembly[3])
        c_nodes_4k = np.array(
            [c_h_4k, *(self.assembly[:3] * cp_cu_4k + ss_mass_np * cp_ss_4k)],
            dtype=float,
        )
        temp_atol_k = min(max(self.rtol, 1e-8), 1e-6)  # 10 nK at rtol=1e-8, 100 nK at rtol=1e-7
        atol_nodes = np.maximum(temp_atol_k * np.maximum(c_nodes_4k, 1e-3), 1e-12)
        atol_energy = max(self.rtol * 1e-2, 1e-10)
        atol_vec = jnp.asarray([*atol_nodes, atol_energy, atol_energy, atol_energy], dtype=jnp.float64)

        controller = dfx.ClipStepSizeController(
            dfx.PIDController(rtol=self.rtol, atol=atol_vec, pcoeff=0.25, icoeff=0.8),
            jump_ts=jump if jump.size else None,
            step_ts=times,
        )
        rf_rtol = min(self.rtol * 1e-2, 1e-10)
        rf_atol = min(float(np.min(atol_nodes)) * 0.1, 1e-12)
        solver = _JumpKvaerno5(
            jumps=tuple(map(float, jump)),
            root_finder=optx.Newton(rtol=rf_rtol, atol=rf_atol),
        )
        spline, prefix_fn, enthalpy, decode_cu = _enthalpy_ops(self.knots_k)
        prefix_ss = enthalpy.prefix_ss  # type: ignore[attr-defined]
        if self.heater_cp_table is not None:
            enthalpy_h, decode_h, hi_heater = _heater_enthalpy_ops(*self.heater_cp_table)
        else:
            enthalpy_h, decode_h, hi_heater = None, None, None

        def decode(h, alpha, prefix, lo, hi):
            safe = jnp.clip(jnp.where(jnp.isfinite(h), h, lo), lo, hi)
            if decode_h is not None:
                t_heater = decode_h(safe[..., :1])
            else:
                t_heater = _T_EXT_MIN + safe[..., :1] / assembly_j[3]
            if has_ss304:
                t_cu = jax.vmap(
                    decode_cu.mixed,  # type: ignore[attr-defined]
                    in_axes=(-1, 0, 0, None, None),
                    out_axes=-1,
                )(safe[..., 1:], assembly_j[:3], ss_mass_j, alpha, prefix)
            else:
                spec = jnp.clip(safe[..., 1:] / assembly_j[:3], prefix[0], prefix[-1])
                t_cu = decode_cu(spec, alpha, prefix)
            return jnp.concatenate((t_heater, t_cu), axis=-1)

        rrr_idx = self._rrr_idx

        def rhs(t, state, args):
            (offsets_3, power_scale, alpha, beta, coef, b0, rrr, prefix, lo, hi), held = args
            # Evaluate continuous boundary signals (T2, T_screen, T_intercept) at TRUE time t
            # (with C1 tangent extension past grid_j[-1] for Kvaerno5's c2=1.2303 stage);
            # apply held clamping ONLY to right-held piecewise-constant heater power!
            j_t = _segment(grid_j, t)
            seg_dt = grid_j[j_t + 1] - grid_j[j_t]
            dt_raw = t - grid_j[j_t]
            if smooth_forcing:
                c = pchip_j[j_t]  # (4, 3)
                dt_in = jnp.clip(dt_raw, 0.0, seg_dt)
                val_in = ((c[0] * dt_in + c[1]) * dt_in + c[2]) * dt_in + c[3]
                val_end = ((c[0] * seg_dt + c[1]) * seg_dt + c[2]) * seg_dt + c[3]
                slope_end = (3.0 * c[0] * seg_dt + 2.0 * c[1]) * seg_dt + c[2]
                base_3 = jnp.where(dt_raw > seg_dt, val_end + slope_end * (dt_raw - seg_dt), val_in)
            else:
                frac = dt_raw / seg_dt
                base_3 = f_j[j_t, :3] + frac * (f_j[j_t + 1, :3] - f_j[j_t, :3])
            t2 = _softplus_floor(base_3[0] + offsets_3[0], _T_EXT_MIN, 0.05)
            screen = _softplus_floor(base_3[1] + offsets_3[1], _T_EXT_MIN, 0.05)
            intercept = _softplus_floor(base_3[2] + offsets_3[2], _T_EXT_MIN, 0.05)
            # Exact right-held interval power (clamped via held ONLY -> ~1e-8 uW conservation!)
            j_p = _segment(grid_j, jnp.minimum(t, held))
            p_base = f_j[j_p, 3]
            power = p_base * power_scale

            temp = decode(state[:4], alpha, prefix, lo, hi)
            th, top, mid, bot = temp
            ghf, k_scale, eps_a, gwire = coef
            ht = ghf * (th - top)
            tm, mb = k_scale * assembly_j[4:] * _k_diff(temp[1:3], temp[2:4], rrr)
            # Exact composite 8-point Gauss-Legendre integral int_{T2}^{T_contact} G_c(T) dT
            # split at every spline knot in self.knots_k so each panel is C-infinity (<1e-11 W error).
            t_contact = mid if is_t_branch else bot
            lo_t = jnp.minimum(t2, t_contact)
            hi_t = jnp.maximum(t2, t_contact)
            sgn_t = jnp.where(t_contact >= t2, 1.0, -1.0)
            a_p = jnp.clip(qc_edges[:-1], lo_t, hi_t)
            b_p = jnp.clip(qc_edges[1:], lo_t, hi_t)
            w_p = b_p - a_p
            qc_pts = a_p[:, None] + w_p[:, None] * gl8_x[None, :]
            qc = sgn_t * jnp.sum(w_p * jnp.sum(jnp.exp(spline(beta, qc_pts)) * gl8_w[None, :], axis=-1))
            # Distributed radiation across copper zones (top, mid, bot)
            rad_nodes = rad_f_j * eps_a * SIGMA * (screen - temp[1:]) * (screen + temp[1:]) * (
                screen**2 + temp[1:] ** 2
            )
            rad_tot = jnp.sum(rad_nodes)
            wire = gwire * (intercept - th)
            if is_t_branch:
                # Real C1 CAD T-branch topology: heater -> cu_hot -> cu_mid <-> T2, cu_tail is dead-end stub off cu_mid
                return jnp.stack(
                    (
                        power + wire - ht,
                        ht + rad_nodes[0] - tm,
                        tm + rad_nodes[1] - mb + b0 - qc,
                        mb + rad_nodes[2],
                        power,
                        rad_tot + wire + b0,
                        qc,
                    )
                )
            return jnp.stack(
                (
                    power + wire - ht,
                    ht + rad_nodes[0] - tm,
                    tm + rad_nodes[1] - mb,
                    mb + rad_nodes[2] + b0 - qc,
                    power,
                    rad_tot + wire + b0,
                    qc,
                )
            )

        def simulate(theta):
            finite = jnp.all(jnp.isfinite(theta))
            valid = finite & jnp.all(jnp.abs(theta[: 2 * k + 4]) <= 30.0)
            safe = jnp.where(valid, theta, jnp.asarray(self.theta0))
            alpha, beta = safe[:k], safe[k : 2 * k]
            phys = safe[2 * k : 2 * k + 9]
            coef = jnp.exp(phys[:4])
            b0 = phys[4]
            offsets_3 = jnp.stack((phys[7], phys[5], phys[6]))  # (dT2, dT_screen, dT_intercept)
            power_scale = _softplus_floor(1.0 + phys[8], 0.0, 0.02)
            rrr = jnp.exp(jnp.clip(safe[rrr_idx], math.log(5.0), math.log(1000.0))) if rrr_idx is not None else None

            # Subtract sensor calibration offsets from initial_k so _predict does not double-count delta_T_sensor!
            sens_base = 2 * k + 9
            common_off = safe[sens_base + n_sens] if has_common else jnp.asarray(0.0)
            init_offsets = jnp.zeros(4, dtype=jnp.float64)
            for idx_pos, node_idx in enumerate(sensor_nodes_tuple):
                init_offsets = init_offsets.at[node_idx].set(safe[sens_base + idx_pos] + common_off)
            if 0 not in sensor_nodes_tuple and 1 in sensor_nodes_tuple:
                # Heater initial_k[0] = initial_k[1] + P0/3.5 inherits sensor 1's offset
                init_offsets = init_offsets.at[0].set(init_offsets[1])
            init_phys = jnp.clip(_softplus_floor(init_j - init_offsets, _T_EXT_MIN + 0.1, 0.05), _T_EXT_MIN + 0.1, _T_EXT_MAX - 1.0)

            prefix = prefix_fn(alpha)
            lo = jnp.r_[0.0, assembly_j[:3] * prefix[0] + ss_mass_j * prefix_ss[0]]
            cu_hi = assembly_j[:3] * prefix[-1] + ss_mass_j * prefix_ss[-1]
            cu_h0 = assembly_j[:3] * enthalpy(init_phys[1:], alpha, prefix) + ss_mass_j * enthalpy.ss304(init_phys[1:])  # type: ignore[attr-defined]
            if enthalpy_h is not None:
                hi = jnp.r_[hi_heater, cu_hi]
                h0 = jnp.r_[enthalpy_h(init_phys[0]), cu_h0]
            else:
                hi = jnp.r_[(_T_EXT_MAX - _T_EXT_MIN) * assembly_j[3], cu_hi]
                h0 = jnp.r_[assembly_j[3] * (init_phys[0] - _T_EXT_MIN), cu_h0]
            result = dfx.diffeqsolve(
                dfx.ODETerm(rhs),
                solver,
                t0=times[0],
                t1=times[-1],
                dt0=min(0.01, times[1] - times[0]),
                y0=jnp.r_[h0, 0.0, 0.0, 0.0],
                args=((offsets_3, power_scale, alpha, beta, coef, b0, rrr, prefix, lo, hi), jnp.inf),
                saveat=dfx.SaveAt(ts=grid_j),
                stepsize_controller=controller,
                adjoint=kind[adjoint](),
                max_steps=budget,
                throw=False,
            )
            state = result.ys
            h = state[:, :4]
            ok = (
                valid
                & (result.result == dfx.RESULTS.successful)
                & jnp.all(jnp.isfinite(state))
                & jnp.all((h >= lo) & (h <= hi))
            )
            temp = decode(h, alpha, prefix, lo, hi).at[0].set(init_phys)
            state_rel = jnp.where(jnp.isfinite(state), state, 0.0).at[:, :4].add(-lo)
            return oed.ThermalRun(
                temp,
                state_rel,
                ok,
                result.stats["num_accepted_steps"],
                result.stats["num_rejected_steps"],
            )

        return simulate

    def forward(self, z):
        run = self._simulate(self.theta(z))
        return run._replace(
            temperatures_k=jnp.where(run.ok, run.temperatures_k, jnp.nan),
            states_j=jnp.where(run.ok, run.states_j, jnp.nan),
        )

    def _predict(self, run, theta):
        base = 2 * len(self.knots_k) + 9
        n = len(self.sensor_nodes)
        offsets = theta[base : base + n] + (theta[base + n] if self._has_common else 0.0)
        raw_t = run.temperatures_k[:, jnp.asarray(self.sensor_nodes)]
        if self.obs_times_s is not None:
            grid_j = jnp.asarray(self.times_s)
            obs_t_j = jnp.asarray(self.obs_times_s)
            raw_t = jnp.column_stack(
                [jnp.interp(obs_t_j[:, c], grid_j, raw_t[:, c]) for c in range(n)]
            )
        return raw_t + offsets

    def predict(self, z):
        return self._predict(self.forward(z), self.theta(z))

    def _eta_from_theta(self, theta):
        if not self.fit_eta:
            return jnp.asarray(1.0, dtype=jnp.float64)
        raw_eta = jnp.exp(jnp.clip(theta[-1], -5.0, 5.0))
        return _softplus_floor(raw_eta, self.eta_min, 0.05) if self.eta_min > 0.0 else raw_eta

    def noise_params(self, theta):
        eta = self._eta_from_theta(theta)
        return self.white_sd * eta, self.corr_sd * eta, jnp.asarray(self.tau_s)

    def window_energies(self, z):
        i, j = self._indices.T
        states = self.forward(z).states_j
        return (states[j] - states[i]) / np.diff(self.windows_s, axis=1)

    def targets(self, z):
        """Return (M, 2) window averages: [q_c_W, q_c_minus_B_W]."""
        _, background, contact = self.window_energies(z)[:, 4:].T
        return jnp.column_stack((contact, contact - background))

    def log_likelihood(self, z, observations, mask):
        theta = self.theta(z)
        run = self._simulate(theta)
        pred = self._predict(run, theta)
        use = jnp.asarray(mask, dtype=bool)
        valid = (
            jnp.all(jnp.isfinite(z))
            & run.ok
            & jnp.all(jnp.isfinite(pred))
            & jnp.all(jnp.where(use, jnp.isfinite(observations), True))
        )
        if self.fit_eta:
            valid &= jnp.abs(theta[-1]) < 5.0

        def eval_ll(_):
            safe_pred = jnp.where(jnp.isfinite(pred), pred, 0.0)
            residual = jnp.where(use & jnp.isfinite(observations), observations, 0.0) - safe_pred
            sw, sc, tau = self.noise_params(theta)
            ll_times = jnp.asarray(self.obs_times_s) if self.obs_times_s is not None else jnp.asarray(self.times_s)
            return correlated_ar1_loglik_jax(
                residual,
                ll_times,
                sw,
                sc,
                tau,
                use,
                self.channel_corr,
                event_schedule=self._obs_event_schedule_j,
            )

        return jax.lax.cond(valid, eval_ll, lambda _: jnp.asarray(-jnp.inf, dtype=jnp.float64), None)

    def log_posterior(self, z, observations, mask, prior_power: float = 1.0):
        ll = self.log_likelihood(z, observations, mask)
        return ll - 0.5 * prior_power * jnp.sum(z**2)

    def gn_jacobian(self, z, mask):
        """Forward-mode JVP of whitened innovations wrt z + exact analytical Fisher row for ln_eta."""
        theta = self.theta(z)
        sw, sc, tau = self.noise_params(theta)
        times_j = jnp.asarray(self.obs_times_s) if self.obs_times_s is not None else jnp.asarray(self.times_s)
        use = jnp.asarray(mask, dtype=bool)
        corr = self.channel_corr
        ev_sched_j = self._obs_event_schedule_j

        def transformed(val):
            th = self.theta(val)
            preds = self._predict(self._simulate_jvp(th), th)
            if corr > 0.0 and preds.shape[1] > 1:
                if ev_sched_j is not None:
                    ev_t, ev_rows, ev_valid = ev_sched_j
                    cols = jnp.arange(preds.shape[1])[None, :]
                    white_vs, _ = _multivariate_innovations(
                        preds[ev_rows, cols], ev_t, sw, sc, tau, ev_valid & use[ev_rows, cols], corr
                    )
                else:
                    white_vs, _ = _multivariate_innovations(preds, times_j, sw, sc, tau, use, corr)
                return white_vs.ravel()
            if times_j.ndim == 2:
                innovs = jax.vmap(
                    lambda x, t, m: _innovations(x, t, sw, sc, tau, m)[0],
                    in_axes=(1, 1, 1),
                )(preds, times_j, use)
            else:
                innovs = jax.vmap(
                    lambda x, m: _innovations(x, times_j, sw, sc, tau, m)[0],
                    in_axes=(1, 1),
                )(preds, use)
            return innovs.ravel()

        jac = jax.lax.map(
            lambda basis: jax.jvp(transformed, (z,), (basis,))[1],
            jnp.eye(self.dimension, dtype=jnp.float64),
        ).T
        if self.fit_eta:
            # Exact expected Fisher curvature for scale parameter ln_eta: I(eta) = 2 * N_obs * (d ln eta / d z)^2
            n_obs = jnp.sum(use).astype(jnp.float64)
            d_ln_eta_d_theta = jax.grad(lambda th: jnp.log(self._eta_from_theta(th)))(theta)
            d_ln_eta_d_z = jnp.asarray(self.prior_cholesky).T @ d_ln_eta_d_theta
            fisher_row = jnp.sqrt(2.0 * n_obs) * d_ln_eta_d_z[None, :]
            jac = jnp.vstack((jac, fisher_row))
        return jac


def _scale_invariant_spd_inverse(hessian_neg_logp: np.ndarray, *, prior_power: float = 1.0):
    """Compute SPD inverse covariance + QR Cholesky factor flooring ONLY defective/ill-conditioned eigenvalues."""
    h = 0.5 * (hessian_neg_logp + hessian_neg_logp.T)
    eigvals, eigvecs = np.linalg.eigh(h)
    min_eig = float(eigvals.min())
    max_eig = float(eigvals.max())
    abs_floor = max(1e-3 * float(prior_power), 1e-6)
    rel_floor = max_eig * 1e-12 if max_eig > 0.0 else 0.0
    floor = max(abs_floor, rel_floor)
    jitter_used = 0.0
    if min_eig < floor:
        eigvals = np.maximum(eigvals, floor)
        jitter_used = float(floor - min_eig)
    # Square-root QR Cholesky avoids float64 loss of SPD at extreme condition numbers (never LinAlgError!)
    sqrt_inv = (eigvecs / np.sqrt(eigvals)).T
    _, r_mat = np.linalg.qr(sqrt_inv, mode="reduced")
    signs = np.where(np.diag(r_mat) < 0.0, -1.0, 1.0)
    chol = (signs[:, None] * r_mat).T
    cov = chol @ chol.T
    cov = 0.5 * (cov + cov.T)
    cond_h = float(eigvals.max() / max(float(eigvals.min()), 1e-300))
    return cov, chol, cond_h, min_eig, jitter_used


@dataclass(frozen=True)
class MapLaplaceV2:
    position: np.ndarray
    covariance: np.ndarray
    cholesky: np.ndarray
    log_prob: float
    gradient_norm: float
    newton_decrement: float
    converged: bool
    cond_hessian: float
    min_hessian_eig: float
    jitter_used: float
    hessian_source: str
    starts_summary: list[dict]
    n_distinct_modes: int


def verify_gradient_ad_vs_fd(
    model: BayesV2Model,
    z: np.ndarray,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    eps: float = 1e-5,
) -> dict:
    """Verify reverse-mode AD gradient against both ForwardMode AD and central finite differences."""
    z_arr = np.asarray(z, dtype=float)
    obs_j = jnp.asarray(observations, dtype=jnp.float64)
    mask_j = jnp.asarray(mask, dtype=bool)
    fn = jax.jit(lambda x: model.log_posterior(x, obs_j, mask_j))
    vg = jax.jit(jax.value_and_grad(lambda x: model.log_posterior(x, obs_j, mask_j)))

    def lp_forward_mode(x):
        th = model.theta(x)
        run = model._simulate_jvp(th)
        pred = model._predict(run, th)
        sw, sc, tau = model.noise_params(th)
        resid = jnp.where(mask_j & jnp.isfinite(obs_j), obs_j - pred, 0.0)
        ll_times = jnp.asarray(model.obs_times_s) if model.obs_times_s is not None else jnp.asarray(model.times_s)
        ll = correlated_ar1_loglik_jax(
            resid,
            ll_times,
            sw,
            sc,
            tau,
            mask_j,
            model.channel_corr,
            event_schedule=model._obs_event_schedule_j,
        )
        return ll - 0.5 * jnp.sum(x**2)

    val, grad_ad = vg(jnp.asarray(z_arr))
    val = float(val)
    grad_ad = np.asarray(grad_ad, dtype=float)
    grad_fwd = np.asarray(jax.jit(jax.jacfwd(lp_forward_mode))(jnp.asarray(z_arr)), dtype=float)
    grad_fd = np.zeros_like(z_arr)
    for i in range(z_arr.size):
        step = np.zeros_like(z_arr)
        step[i] = eps
        fp = float(fn(jnp.asarray(z_arr + step)))
        fm = float(fn(jnp.asarray(z_arr - step)))
        grad_fd[i] = (fp - fm) / (2.0 * eps)

    diff_fwd = grad_ad - grad_fwd
    rel_l2_fwd = float(np.linalg.norm(diff_fwd) / max(np.linalg.norm(grad_fwd), 1e-30))
    diff_fd = grad_ad - grad_fd
    rel_l2_fd = float(np.linalg.norm(diff_fd) / max(np.linalg.norm(grad_fd), 1e-30))
    rel_coords = np.abs(diff_fd) / np.maximum(np.abs(grad_fd), 1e-8)
    worst_idx = int(np.argmax(rel_coords))
    return {
        "log_prob": val,
        "eps": eps,
        "rel_l2_rev_vs_fwd": rel_l2_fwd,
        "rel_l2_error": rel_l2_fd,
        "max_abs_error": float(np.max(np.abs(diff_fd))),
        "max_rel_coord_error": float(rel_coords[worst_idx]),
        "worst_coord": model.parameter_names[worst_idx],
        "passed_rev_vs_fwd_1e7": rel_l2_fwd < 1e-7,
        "passed_1e5": rel_l2_fd < 1e-5,
    }


def _cluster_modes(candidates: list[tuple[float, np.ndarray, float]], tol_l2: float = 0.25) -> int:
    """Count distinct MAP basins via union-find on L2 distance in whitened prior space."""
    n = len(candidates)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(candidates[i][1] - candidates[j][1]) <= tol_l2:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    return len({find(i) for i in range(n)})


def fit_map_laplace_v2(
    model: BayesV2Model,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    seed: int = 0,
    starts: int = 3,
    lbfgs_maxiter: int = 80,
    newton_steps: int = 10,
    tolerance: float = 1e-4,
    newton_dec_tol: float = 5e-3,
    prior_power: float = 1.0,
    compute_exact_hessian: bool = True,
    extra_observations: tuple[np.ndarray, np.ndarray] | None = None,
) -> MapLaplaceV2:
    """Two-phase MAP (L-BFGS-B -> modified-Newton Armijo polish) + exact Laplace covariance.

    When ``extra_observations=(obs2, mask2)`` is supplied, optimizes the joint double-likelihood
    posterior ``log p(z) + log p(obs | z) + log p(obs2 | z)`` (used by exact Posterior SBC).
    """
    obs_j = jnp.asarray(observations, dtype=jnp.float64)
    mask_j = jnp.asarray(mask, dtype=bool)
    p_pow = float(prior_power)
    if extra_observations is not None:
        obs2_j = jnp.asarray(extra_observations[0], dtype=jnp.float64)
        mask2_j = jnp.asarray(extra_observations[1], dtype=bool)

        def target_lp(x):
            return (
                model.log_likelihood(x, obs_j, mask_j)
                + model.log_likelihood(x, obs2_j, mask2_j)
                - 0.5 * p_pow * jnp.sum(x**2)
            )
    else:
        def target_lp(x):
            return model.log_posterior(x, obs_j, mask_j, p_pow)

    @jax.jit
    def neg_val(z):
        return -target_lp(z)

    @jax.jit
    def neg_vg(z):
        val, g = jax.value_and_grad(target_lp)(z)
        return -val, -g

    # Central/forward FD of machine-precision adjoint gradient with strict finiteness check on
    # perturbed log_prob: avoids DirectAdjoint's bounded while-loop blowup under jacfwd(grad) AND
    # prevents valid=False -> -inf returning finite prior-only gradient -p_pow*z into the Hessian!
    @jax.jit
    def _vg_batch(zs):
        def _one(z):
            v, g = jax.value_and_grad(target_lp)(z)
            return -v, -g

        return jax.lax.map(_one, zs)

    def exact_hess(
        z_np: np.ndarray, grad_at_z: np.ndarray | None = None, h_step: float = 1e-4, central: bool = True
    ) -> np.ndarray:
        d = z_np.size
        for hs in (h_step, h_step * 0.1, h_step * 0.01):
            eye = np.eye(d, dtype=float) * hs
            if central or grad_at_z is None:
                z_pm = jnp.asarray(np.vstack((z_np[None, :] + eye, z_np[None, :] - eye)), dtype=jnp.float64)
                v_pm, g_pm = _vg_batch(z_pm)
                v_pm_np, g_pm_np = np.asarray(v_pm, dtype=float), np.asarray(g_pm, dtype=float)
                if not (np.all(np.isfinite(v_pm_np)) and np.all(np.isfinite(g_pm_np))):
                    continue
                h_mat = (g_pm_np[:d] - g_pm_np[d:]) / (2.0 * hs)
            else:
                z_p = jnp.asarray(z_np[None, :] + eye, dtype=jnp.float64)
                v_p, g_p = _vg_batch(z_p)
                v_p_np, g_p_np = np.asarray(v_p, dtype=float), np.asarray(g_p, dtype=float)
                if not (np.all(np.isfinite(v_p_np)) and np.all(np.isfinite(g_p_np))):
                    continue
                h_mat = (g_p_np - grad_at_z[None, :]) / hs
            return 0.5 * (h_mat + h_mat.T)
        return np.full((d, d), np.nan, dtype=float)

    @jax.jit
    def gn_mat(z):
        jac = model.gn_jacobian(z, mask_j)
        if extra_observations is not None:
            jac2 = model.gn_jacobian(z, mask2_j)
            return jac.T @ jac + jac2.T @ jac2 + p_pow * jnp.eye(model.dimension, dtype=jnp.float64)
        return jac.T @ jac + p_pow * jnp.eye(model.dimension, dtype=jnp.float64)

    rng = np.random.default_rng(seed)
    candidates: list[tuple[float, np.ndarray, np.ndarray, float, np.ndarray | None]] = []
    summaries: list[dict] = []
    bounds = [(-12.0, 12.0)] * model.dimension
    eig_floor = max(1e-3 * p_pow, 1e-6)

    for s_idx in range(starts):
        z0 = np.zeros(model.dimension) if s_idx == 0 else rng.normal(0.0, 0.35, model.dimension)
        val, grad = map(np.asarray, neg_vg(jnp.asarray(z0)))
        val = float(val)
        if not np.isfinite(val) or not np.all(np.isfinite(grad)):
            summaries.append({"start": s_idx, "status": "infeasible_start"})
            continue

        # Phase 1: L-BFGS-B in whitened prior space z (ftol=1e-12 prevents ODE-noise line-search aborts)
        best = [val, z0.copy(), grad.copy(), float(np.linalg.norm(grad))]

        def obj(point, best_ref=best):
            v_c, g_c = map(np.asarray, neg_vg(jnp.asarray(point)))
            v_c = float(v_c)
            if not np.isfinite(v_c) or not np.all(np.isfinite(g_c)):
                d_vec = point - best_ref[1]
                return best_ref[0] + 1e4 * (1.0 + float(d_vec @ d_vec)), 2e4 * d_vec
            gn_c = float(np.linalg.norm(g_c))
            if v_c < best_ref[0] or (v_c == best_ref[0] and gn_c < best_ref[3]):
                best_ref[0], best_ref[1], best_ref[2], best_ref[3] = v_c, point.copy(), g_c.copy(), gn_c
            return v_c, g_c

        res = minimize(
            obj,
            z0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": lbfgs_maxiter, "gtol": tolerance * 1e-2, "ftol": 1e-12, "maxcor": 25, "maxls": 40},
        )
        val, z, grad, gnorm = best
        n_newton = 0
        last_h = None
        nd_converged_start = False

        # Phase 2: Modified-Newton polish with Armijo backtracking & scale-invariant newton_dec stopping.
        # Floors only defective eigenvalues (never destroys canyon direction via isotropic +lam*diag_scale!).
        if gnorm > tolerance and compute_exact_hessian:
            for _ in range(newton_steps):
                if gnorm <= tolerance:
                    break
                h_cur = exact_hess(z, grad, central=False)
                if not np.all(np.isfinite(h_cur)):
                    break
                h_sym = 0.5 * (h_cur + h_cur.T)
                last_h = None
                eigs, vecs = np.linalg.eigh(h_sym)
                e_pos = np.maximum(eigs, eig_floor)
                proj_g = vecs.T @ grad
                nd_cur = float(math.sqrt(max(0.0, float(np.sum((proj_g**2) / e_pos)))))
                if float(eigs.min()) > 0.0 and nd_cur <= newton_dec_tol:
                    nd_converged_start = True
                    break

                # First try pure modified-Newton with Armijo backtracking line search
                improved = False
                for damp in (0.0, 1e-3 * max(p_pow, 1.0), 1e-1 * max(p_pow, 1.0), 10.0 * max(p_pow, 1.0)):
                    e_reg = e_pos + damp
                    raw_step = -(vecs / e_reg) @ proj_g
                    step_norm = float(np.linalg.norm(raw_step))
                    if step_norm > 3.0:
                        raw_step *= 3.0 / step_norm
                    slope = float(grad @ raw_step)
                    if slope >= 0:
                        continue
                    for alpha_ls in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                        cand = np.clip(z + alpha_ls * raw_step, -12.0, 12.0)
                        # Evaluate cheap forward-only neg_val during backtracking; compute grad ONLY on accept!
                        v_trial = float(neg_val(jnp.asarray(cand)))
                        if not np.isfinite(v_trial):
                            continue
                        if v_trial <= val + 1e-4 * alpha_ls * slope or v_trial <= val + 1e-6:
                            v_new, g_new = map(np.asarray, neg_vg(jnp.asarray(cand)))
                            v_new = float(v_new)
                            if not (np.isfinite(v_new) and np.all(np.isfinite(g_new))):
                                continue
                            gn_new = float(np.linalg.norm(g_new))
                            if v_new <= val + 1e-4 * alpha_ls * slope or (
                                v_new <= val + 1e-6 and gn_new < 0.85 * gnorm
                            ):
                                z, val, grad, gnorm = cand, v_new, g_new, gn_new
                                n_newton += 1
                                improved = True
                                last_h = None
                                break
                    if improved:
                        break
                if not improved:
                    break

        candidates.append((val, z, grad, gnorm, last_h))
        summaries.append(
            {
                "start": s_idx,
                "log_prob": -val,
                "gradient_norm": gnorm,
                "lbfgs_iter": int(res.nit),
                "newton_steps": n_newton,
                "status": "converged" if (gnorm <= tolerance or nd_converged_start) else str(res.message),
            }
        )

    if not candidates:
        raise ValueError("all MAP starts were infeasible")
    val_best, z_best, grad_best, gnorm_best, cached_h = min(candidates, key=lambda c: (c[0], c[3]))
    n_modes = _cluster_modes([(c[0], c[1], c[3]) for c in candidates])

    hess_src = "exact_grad_fd"
    try:
        if not compute_exact_hessian:
            raise RuntimeError("exact Hessian disabled")
        h_mat = cached_h if cached_h is not None else exact_hess(z_best)
        if not np.all(np.isfinite(h_mat)):
            raise FloatingPointError("non-finite exact Hessian")
    except (RuntimeError, FloatingPointError, ValueError, TypeError):
        h_mat = np.asarray(gn_mat(jnp.asarray(z_best)), dtype=float)
        hess_src = "gauss_newton_fallback"

    cov, chol, cond_h, min_eig, jitter_used = _scale_invariant_spd_inverse(h_mat, prior_power=p_pow)
    newton_dec = float(math.sqrt(max(0.0, float(grad_best @ (cov @ grad_best)))))
    # Strictly require positive definite Hessian (min_eig > 0) on BOTH branches so saddle points are NEVER accepted!
    converged = bool(min_eig > 0.0 and (gnorm_best <= tolerance or newton_dec <= newton_dec_tol))
    return MapLaplaceV2(
        position=z_best,
        covariance=cov,
        cholesky=chol,
        log_prob=-val_best,
        gradient_norm=gnorm_best,
        newton_decrement=newton_dec,
        converged=converged,
        cond_hessian=cond_h,
        min_hessian_eig=min_eig,
        jitter_used=jitter_used,
        hessian_source=hess_src,
        starts_summary=summaries,
        n_distinct_modes=n_modes,
    )


def vehtari_khat_threshold(draws: int) -> float:
    """Vehtari et al. (2024) sample-size-aware Pareto-k threshold min(0.7, 1 - 1/log10(S))."""
    if draws <= 10:
        return 0.0
    return float(min(0.7, 1.0 - 1.0 / math.log10(float(draws))))


def _psis_khat(log_weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Vehtari et al. (2024) PSIS with Zhang & Stephens (2009) empirical-Bayes GPD tail fit.

    Explicitly allows ``-inf`` (zero-density infeasible draws) alongside finite log-weights,
    and fails closed on ``NaN`` or ``+inf``.
    """
    lw = np.asarray(log_weights, dtype=float)
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        raise ValueError("log_weights must not contain NaN or +inf (only finite values or -inf)")
    finite = np.isfinite(lw)
    n = int(np.sum(finite))
    if n == 0:
        return np.zeros_like(lw), float("inf")
    lw_shift = lw - float(np.max(lw[finite]))
    raw_w = np.where(finite, np.exp(np.clip(lw_shift, -700.0, 0.0)), 0.0)
    if n < 10:
        return raw_w / np.sum(raw_w), float("nan")

    finite_idx = np.flatnonzero(finite)
    order = finite_idx[np.argsort(lw_shift[finite_idx])]
    m = min(max(round(min(0.2 * n, 3.0 * math.sqrt(n))), 5), n - 1)
    tail_idx = order[-m:]
    cutoff = lw_shift[order[-m - 1]]
    delta_tail = lw_shift[tail_idx] - cutoff
    if float(np.max(delta_tail)) > 500.0:
        return raw_w / np.sum(raw_w), float("inf")
    x = np.exp(delta_tail) - 1.0
    if float(x[-1]) <= 1e-12:
        return raw_w / np.sum(raw_w), 0.0

    # Zhang-Stephens (2009) grid (0-based Python quartile index!)
    x_max = float(x[-1])
    q_idx = min(max(math.floor(0.25 * m + 0.5) - 1, 0), m - 1)
    x_q = max(float(x[q_idx]), 1e-12)
    m_grid = 30 + int(math.sqrt(m))
    j_arr = np.arange(1, m_grid + 1, dtype=float)
    b_grid = (1.0 / x_max) + (1.0 - np.sqrt(m_grid / (j_arr - 0.5))) / (3.0 * x_q)
    b_grid = b_grid[(b_grid < (1.0 - 1e-12) / x_max) & (np.abs(b_grid) > 1e-14)]

    xi_grid = np.mean(np.log1p(-b_grid[:, None] * x[None, :]), axis=1)
    sigma_grid = -xi_grid / b_grid
    ok = np.isfinite(xi_grid) & np.isfinite(sigma_grid) & (sigma_grid > 0)
    if not ok.any():
        return raw_w / np.sum(raw_w), float("nan")
    b_grid, xi_grid, sigma_grid = b_grid[ok], xi_grid[ok], sigma_grid[ok]
    ll_grid = -m * (np.log(sigma_grid) + xi_grid + 1.0)
    ll_grid -= float(np.max(ll_grid))
    post_w = np.exp(ll_grid)
    post_w /= np.sum(post_w)
    b_hat = float(np.sum(post_w * b_grid))
    k_raw = float(np.mean(np.log1p(-b_hat * x)))
    sigma_hat = -k_raw / b_hat if abs(b_hat) > 1e-14 else float(np.mean(x))
    # Small-sample Vehtari shrinkage toward 0.5 for conservative diagnostic reporting
    khat = (m * k_raw + 10.0 * 0.5) / (m + 10.0)

    lw_s = lw_shift.copy()
    # Smooth tail quantiles with consistent (k_raw, sigma_hat) pair (or exponential limit when |k_raw| < 1e-8)
    if np.isfinite(k_raw) and sigma_hat > 0:
        p = (np.arange(1, m + 1) - 0.5) / m
        if abs(k_raw) < 1e-8:
            q_gpd = -sigma_hat * np.log1p(-p)
        else:
            q_gpd = (sigma_hat / k_raw) * ((1.0 - p) ** (-k_raw) - 1.0)
        smoothed = cutoff + np.log1p(np.maximum(q_gpd, 0.0))
        lw_s[tail_idx] = np.minimum(smoothed, lw_shift[tail_idx[-1]])
    w = np.where(finite, np.exp(np.clip(lw_s - float(np.max(lw_s[finite])), -700.0, 0.0)), 0.0)
    w /= np.sum(w)
    return w, khat


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: tuple[float, ...] = (0.05, 0.50, 0.95)) -> np.ndarray:
    """Compute exact weighted quantiles along axis=0 of 1D or 2D ``values``, ignoring zero-weight entries."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if np.any(~np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    pos = w > 0.0
    if not np.any(pos):
        raise ValueError("weights must have positive finite sum")
    w_pos = w[pos]
    w_sum = float(np.sum(w_pos))
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        raise ValueError("weights must have positive finite sum")
    w_pos = w_pos / w_sum
    is_1d = v.ndim == 1
    v2 = v[pos, None] if is_1d else v[pos]
    out = np.empty((len(qs), v2.shape[1]), dtype=float)
    for col in range(v2.shape[1]):
        col_v = v2[:, col]
        if not np.all(np.isfinite(col_v)):
            raise ValueError("positive-weight entries in weighted_quantiles must be finite")
        # Aggregate identical values first for strict permutation invariance, then
        # evaluate the weighted empirical inverse CDF (Hyndman-Fan type 2, averaging
        # left/right quantiles at exact CDF jumps) so dominant point masses are never
        # smeared across gaps to adjacent values.
        uniq_v, inv = np.unique(col_v, return_inverse=True)
        uniq_w = np.bincount(inv, weights=w_pos)
        cw = np.cumsum(uniq_w)
        cw[-1] = 1.0
        n_u = len(uniq_v)
        q_arr = np.clip(np.asarray(qs, dtype=float), 0.0, 1.0)
        idx_l = np.clip(np.searchsorted(cw, q_arr - 1e-12, side="left"), 0, n_u - 1)
        idx_r = np.clip(np.searchsorted(cw, q_arr + 1e-12, side="left"), 0, n_u - 1)
        q_vals = 0.5 * (uniq_v[idx_l] + uniq_v[idx_r])
        q_vals = np.where(q_arr <= 0.0, uniq_v[0], np.where(q_arr >= 1.0, uniq_v[-1], q_vals))
        out[:, col] = q_vals
    return out[:, 0] if is_1d else out


def systematic_resample(samples: np.ndarray, weights: np.ndarray, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Low-variance systematic resampling (replaces noisy multinomial rng.choice)."""
    if n_out <= 0:
        raise ValueError("n_out must be positive")
    samp = np.asarray(samples)
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) == 0 or len(w) != len(samp):
        raise ValueError("weights must be a nonempty 1D array matching samples length")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        raise ValueError("weights must have positive finite sum")
    w = w / w_sum
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / n_out)
    u = u0 + np.arange(n_out, dtype=float) / n_out
    idx = np.searchsorted(cdf, u)
    return samp[np.clip(idx, 0, len(samp) - 1)]


def laplace_student_t_is(
    model: BayesV2Model,
    fit: MapLaplaceV2,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    draws: int = 512,
    df: float = 7.0,
    seed: int = 0,
    prior_power: float = 1.0,
    extra_observations: tuple[np.ndarray, np.ndarray] | None = None,
    khat_limit: float = 0.7,
    min_ess: float | None = None,
    fail_on_invalid: bool = False,
) -> dict:
    """Importance sampling around MAP using multivariate Student-t proposal with fail-closed validity gate."""
    rng = np.random.default_rng(seed)
    d = model.dimension
    g = rng.normal(0.0, 1.0, size=(draws, d))
    if np.isfinite(df):
        chi = rng.chisquare(df, size=draws)
        u = g / np.sqrt(chi[:, None] / df)
        quad = np.sum(u**2, axis=1)
        log_det = float(np.sum(np.log(np.diag(fit.cholesky))))
        log_q = (
            gammaln(0.5 * (df + d))
            - gammaln(0.5 * df)
            - 0.5 * d * math.log(df * math.pi)
            - log_det
            - 0.5 * (df + d) * np.log1p(quad / df)
        )
    else:
        u = g
        quad = np.sum(u**2, axis=1)
        log_det = float(np.sum(np.log(np.diag(fit.cholesky))))
        log_q = -0.5 * d * math.log(2.0 * math.pi) - log_det - 0.5 * quad

    samples = fit.position[None, :] + u @ fit.cholesky.T
    obs_j = jnp.asarray(observations, dtype=jnp.float64)
    mask_j = jnp.asarray(mask, dtype=bool)
    p_pow = float(prior_power)

    if extra_observations is not None:
        obs2_j = jnp.asarray(extra_observations[0], dtype=jnp.float64)
        mask2_j = jnp.asarray(extra_observations[1], dtype=bool)
        eval_batch = jax.jit(
            lambda zs: jax.lax.map(
                lambda z: (
                    model.log_likelihood(z, obs_j, mask_j)
                    + model.log_likelihood(z, obs2_j, mask2_j)
                    - 0.5 * p_pow * jnp.sum(z**2)
                ),
                zs,
            )
        )
    else:
        eval_batch = jax.jit(
            lambda zs: jax.lax.map(lambda z: model.log_posterior(z, obs_j, mask_j, p_pow), zs)
        )
    log_p = np.asarray(eval_batch(jnp.asarray(samples)), dtype=float)
    log_w = log_p - log_q
    weights, khat = _psis_khat(log_w)
    ess = float(1.0 / np.sum(weights**2)) if np.sum(weights) > 0 else 0.0

    # Fail-closed IS validity gate (Vehtari et al. 2024): refuse collapsed or unconverged IS!
    ess_req = float(min(200.0, 0.25 * draws)) if min_ess is None else float(min_ess)
    vehtari_lim = vehtari_khat_threshold(draws)
    invalid_reasons: list[str] = []
    if not fit.converged:
        invalid_reasons.append(f"map_not_converged(nd={fit.newton_decrement:.4g})")
    if not np.isfinite(khat) or khat > khat_limit:
        invalid_reasons.append(f"pareto_k_exceeds_{khat_limit}({khat:.3f})")
    if not np.isfinite(ess) or ess < ess_req:
        invalid_reasons.append(f"ess_below_{ess_req:.1f}({ess:.1f})")
    is_valid = len(invalid_reasons) == 0
    if fail_on_invalid and not is_valid:
        raise RuntimeError(f"Student-t IS failed validity gate (switch to NUTS): {'; '.join(invalid_reasons)}")

    return {
        "samples": samples,
        "weights": weights,
        "log_weights": log_w,
        "valid_draws": int(np.sum(np.isfinite(log_p))),
        "ess": ess,
        "pareto_k": khat,
        "khat_limit_used": khat_limit,
        "vehtari_khat_limit": round(vehtari_lim, 4),
        "passes_vehtari_sample_khat_limit": bool(np.isfinite(khat) and khat <= vehtari_lim),
        "df": df,
        "is_valid": is_valid,
        "invalid_reasons": invalid_reasons,
    }


def _split_rank_diagnostics(samples: np.ndarray):
    """Vehtari et al. (2021) rank-normalized split-Rhat, bulk-ESS, and true quantile tail-ESS.

    Returns ``NaN`` (never fake Rhat=1, ESS=M*N) for any coordinate containing non-finite
    draws or zero within-chain / total variance.
    """
    _chains, draws, dim = samples.shape
    half = draws // 2
    split = np.concatenate((samples[:, :half], samples[:, half : 2 * half]), axis=0)
    m, n = split.shape[:2]

    flat_raw = split.reshape(m * n, dim)
    coord_finite = np.all(np.isfinite(flat_raw), axis=0)
    coord_nonconst = np.zeros(dim, dtype=bool)
    for j in range(dim):
        if coord_finite[j] and float(np.ptp(flat_raw[:, j])) > 0.0:
            coord_nonconst[j] = True
    valid_coord = coord_finite & coord_nonconst

    def rhat_and_ess(arr):
        mean_c = arr.mean(axis=1)
        var_c = arr.var(axis=1, ddof=1)
        w = var_c.mean(axis=0)
        b = n * mean_c.var(axis=0, ddof=1)
        var_hat = ((n - 1) / n) * w + b / n
        rhat = np.sqrt(np.divide(var_hat, w, out=np.full(dim, np.nan), where=(w > 0.0) & np.isfinite(w)))
        # Geyer initial monotone positive sequence ESS with ddof-consistent autocovariance
        centered = arr - mean_c[:, None, :]
        fft_len = 1 << (2 * n - 1).bit_length()
        spec = np.fft.rfft(centered, n=fft_len, axis=1)
        acov = np.fft.irfft(spec * np.conj(spec), n=fft_len, axis=1)[:, :n, :] / max(n - 1, 1)
        mean_acov = acov.mean(axis=0)
        ess = np.full(dim, np.nan, dtype=float)
        for j in range(dim):
            if not (np.isfinite(w[j]) and w[j] > 0.0 and np.isfinite(var_hat[j]) and var_hat[j] > 0.0):
                continue
            rho = 1.0 - (w[j] - mean_acov[:, j]) / var_hat[j]
            rho[0] = 1.0
            tau = -1.0
            prev_pair = math.inf
            for t in range(0, n - 1, 2):
                pair = float(rho[t] + rho[t + 1])
                if pair <= 0.0:
                    break
                pair = min(pair, prev_pair)
                prev_pair = pair
                tau += 2.0 * pair
            ess[j] = min(float(m * n), float(m * n / max(tau, 1.0)))
        return rhat, ess

    safe_split = np.where(np.isfinite(split), split, 0.0)
    flat = safe_split.reshape(m * n, dim)
    ranks = rankdata(flat, method="average", axis=0)
    z_rank = norm.ppf((ranks - 0.375) / (m * n + 0.25)).reshape(m, n, dim)
    r_bulk, ess_bulk = rhat_and_ess(z_rank)

    # Folded rank-normal gives tail-Rhat (Vehtari et al. 2021)
    folded = np.abs(safe_split - np.median(flat, axis=0))
    flat_f = folded.reshape(m * n, dim)
    ranks_f = rankdata(flat_f, method="average", axis=0)
    z_fold = norm.ppf((ranks_f - 0.375) / (m * n + 0.25)).reshape(m, n, dim)
    r_tail, _ = rhat_and_ess(z_fold)

    # True tail-ESS = min(ESS(I[x <= q05]), ESS(I[x <= q95])) (Vehtari et al. 2021 Eq. 11)
    q05 = np.quantile(flat, 0.05, axis=0)
    q95 = np.quantile(flat, 0.95, axis=0)
    _, ess_q05 = rhat_and_ess((safe_split <= q05[None, None, :]).astype(float))
    _, ess_q95 = rhat_and_ess((safe_split <= q95[None, None, :]).astype(float))
    ess_tail = np.minimum(ess_q05, ess_q95)

    rhat_out = np.where(valid_coord, np.maximum(r_bulk, r_tail), np.nan)
    ess_bulk_out = np.where(valid_coord, ess_bulk, np.nan)
    ess_tail_out = np.where(valid_coord, ess_tail, np.nan)
    return rhat_out, ess_bulk_out, ess_tail_out


def sample_preconditioned_nuts(
    model: BayesV2Model,
    fit: MapLaplaceV2,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    seed: int = 0,
    chains: int = 4,
    warmup: int = 250,
    draws: int = 300,
    max_depth: int = 8,
    target_accept: float = 0.85,
    prior_power: float = 1.0,
    init_scale: float = 1.2,
) -> dict:
    """BlackJAX NUTS in Laplace-Cholesky whitened coordinates u: z = z_MAP + L u.

    Uses overdispersed chain starts (init_scale=1.2) so split-Rhat detects multimodality
    or underestimated Laplace curvature, and logs treedepth saturation.
    """
    import blackjax

    z_map = jnp.asarray(fit.position, dtype=jnp.float64)
    l_chol = jnp.asarray(fit.cholesky, dtype=jnp.float64)
    obs_j = jnp.asarray(observations, dtype=jnp.float64)
    mask_j = jnp.asarray(mask, dtype=bool)
    p_pow = float(prior_power)

    def log_density_u(u):
        return model.log_posterior(z_map + l_chol @ u, obs_j, mask_j, p_pow)

    eval_lp_u = jax.jit(log_density_u)

    @jax.jit
    def run_one_chain(key, u0):
        wkey, skey = jax.random.split(key)
        adapt = blackjax.window_adaptation(
            blackjax.nuts,
            log_density_u,
            is_mass_matrix_diagonal=True,
            initial_step_size=0.6,
            target_acceptance_rate=target_accept,
            max_num_doublings=max_depth,
            adaptation_info_fn=lambda *_: (),
        )
        (state, params), _ = adapt.run(wkey, u0, num_steps=warmup)
        step = blackjax.nuts(log_density_u, **params).step

        def body(st, k):
            st, info = step(k, st)
            return st, (
                st.position,
                info.is_divergent,
                info.energy,
                info.acceptance_rate,
                info.num_integration_steps,
            )

        _, out = jax.lax.scan(body, state, jax.random.split(skey, draws))
        return out

    key = jax.random.key(seed)
    chain_keys = jax.random.split(key, chains)
    rng = np.random.default_rng(seed + 17)
    u_samples, divs, energies, accs, steps = [], [], [], [], []
    for c in range(chains):
        # Overdispersed feasible initial state with graceful shrink if ODE hits wall
        u0_np = rng.normal(0.0, init_scale, model.dimension)
        for _ in range(8):
            if np.isfinite(float(eval_lp_u(jnp.asarray(u0_np, dtype=jnp.float64)))):
                break
            u0_np *= 0.5
        else:
            u0_np = np.zeros(model.dimension, dtype=float)
        pos, div, ene, acc, stp = map(np.asarray, run_one_chain(chain_keys[c], jnp.asarray(u0_np, dtype=jnp.float64)))
        u_samples.append(pos)
        divs.append(div)
        energies.append(ene)
        accs.append(acc)
        steps.append(stp)

    u_arr = np.stack(u_samples, axis=0)  # (chains, draws, dim)
    z_arr = fit.position[None, None, :] + np.einsum("cdj,ij->cdi", u_arr, fit.cholesky)
    div_arr = np.stack(divs, axis=0)
    ene_arr = np.stack(energies, axis=0)
    acc_arr = np.stack(accs, axis=0)
    stp_arr = np.stack(steps, axis=0)

    rhat, ess_bulk, ess_tail = _split_rank_diagnostics(z_arr)
    var_e = ene_arr.var(axis=1)
    ebfmi = np.divide(
        np.mean(np.diff(ene_arr, axis=1) ** 2, axis=1),
        var_e,
        out=np.full(chains, np.nan),
        where=var_e > 0,
    )
    max_steps_bound = (1 << max_depth) - 1
    treedepth_sat_frac = float(np.mean(stp_arr >= max_steps_bound))
    invalid_diag = [
        model.parameter_names[j]
        for j in range(model.dimension)
        if not (np.isfinite(rhat[j]) and np.isfinite(ess_bulk[j]) and np.isfinite(ess_tail[j]))
    ]
    return {
        "samples": z_arr,
        "samples_flat": z_arr.reshape(-1, model.dimension),
        "rhat": rhat,
        "max_rhat": float(np.max(rhat)),
        "min_ess_bulk": float(np.min(ess_bulk)),
        "min_ess_tail": float(np.min(ess_tail)),
        "ess_bulk": ess_bulk,
        "ess_tail": ess_tail,
        "diagnostic_invalid_coords": invalid_diag,
        "divergences": int(np.sum(div_arr)),
        "ebfmi": ebfmi,
        "min_ebfmi": float(np.min(ebfmi)),
        "mean_accept": float(np.mean(acc_arr)),
        "mean_leapfrog_steps": float(np.mean(stp_arr)),
        "treedepth_saturated_frac": treedepth_sat_frac,
    }


def evaluate_targets_batch(model: BayesV2Model, z_draws: np.ndarray) -> np.ndarray:
    """Evaluate (N, M, 2) window targets [q_c_W, q_c_minus_B_W] across posterior draws."""
    fn = jax.jit(lambda zs: jax.lax.map(model.targets, zs))
    return np.asarray(fn(jnp.asarray(z_draws, dtype=jnp.float64)), dtype=float)


def prior_predictive_check(model: BayesV2Model, *, draws: int = 128, seed: int = 0) -> dict:
    """Sample theta ~ prior BEFORE seeing data; verify physical plausibility of T(t) and q_c."""
    rng = np.random.default_rng(seed)
    zs = rng.normal(0.0, 1.0, size=(draws, model.dimension))
    fn_fwd = jax.jit(lambda batch: jax.lax.map(lambda z: (model.forward(z).ok, model.targets(z)), batch))
    ok_arr, targets_arr = map(np.asarray, fn_fwd(jnp.asarray(zs, dtype=jnp.float64)))
    valid = ok_arr.astype(bool) & np.all(np.isfinite(targets_arr), axis=(1, 2))
    qc = targets_arr[valid, :, 0]
    comb = targets_arr[valid, :, 1]
    return {
        "draws": draws,
        "valid_fraction": float(np.mean(valid)),
        "qc_quantiles_W": (
            {str(q): np.quantile(qc, q, axis=0).tolist() for q in (0.05, 0.50, 0.95)}
            if qc.size
            else {}
        ),
        "comb_quantiles_W": (
            {str(q): np.quantile(comb, q, axis=0).tolist() for q in (0.05, 0.50, 0.95)}
            if comb.size
            else {}
        ),
    }


def prior_sensitivity_audit(
    model: BayesV2Model,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    powers: tuple[float, ...] = (0.25, 1.0, 4.0),
    is_draws: int = 256,
    seed: int = 0,
) -> dict:
    """Power-scaling prior sensitivity (Kallioinen et al. 2024): p(z)^gamma for gamma in powers."""
    results = {}
    for idx, gamma in enumerate(powers):
        fit = fit_map_laplace_v2(
            model, observations, mask, seed=seed + idx, starts=2, prior_power=gamma, compute_exact_hessian=True
        )
        is_res = laplace_student_t_is(
            model, fit, observations, mask, draws=is_draws, seed=seed + 100 + idx, prior_power=gamma
        )
        targs = evaluate_targets_batch(model, is_res["samples"])
        comb = targs[:, :, 1]  # (draws, M)
        qs = weighted_quantiles(comb, is_res["weights"], (0.05, 0.50, 0.95))
        q05, med, q95 = qs[0], qs[1], qs[2]
        results[str(gamma)] = {
            "gamma": gamma,
            "map_converged": fit.converged,
            "gradient_norm": fit.gradient_norm,
            "newton_decrement": fit.newton_decrement,
            "pareto_k": is_res["pareto_k"],
            "ess": is_res["ess"],
            "is_valid": is_res["is_valid"],
            "comb_median_W": med.tolist(),
            "comb_width90_W": (q95 - q05).tolist(),
        }

    nom = results["1.0"]
    nom_med = np.asarray(nom["comb_median_W"])
    nom_w90 = np.maximum(np.asarray(nom["comb_width90_W"]), 1e-6)
    max_rel_shift = {}
    for key, val in results.items():
        if key == "1.0":
            continue
        shift = np.abs(np.asarray(val["comb_median_W"]) - nom_med)
        max_rel_shift[key] = {
            "max_abs_shift_W": float(np.max(shift)),
            "median_rel_to_width90": float(np.median(shift / nom_w90)),
            "max_rel_to_width90": float(np.max(shift / nom_w90)),
        }
    return {"by_gamma": results, "sensitivity_vs_nominal": max_rel_shift}


def _simulate_ar1_obs(
    model: BayesV2Model,
    z: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    pred: np.ndarray | None = None,
) -> np.ndarray:
    """Draw synthetic observation y ~ p(y | z) using exact continuous-time correlated OU + white noise.

    Uses the exact same physical event schedule as ``model.log_likelihood`` when
    ``model.obs_times_s`` is present so generator, likelihood, and PPC share one time convention.
    """
    theta = np.asarray(model.theta(jnp.asarray(z)), dtype=float)
    if pred is None:
        pred = np.asarray(model.predict(jnp.asarray(z)), dtype=float)
    sw, sc, tau = map(float, model.noise_params(jnp.asarray(theta)))
    n_t, n_s = pred.shape
    if model.channel_corr > 0.0 and n_s > 1:
        rho = model.channel_corr
        sigma_ch = (1.0 - rho) * np.eye(n_s) + rho * np.ones((n_s, n_s))
        l_ch = np.linalg.cholesky(sigma_ch)
    else:
        l_ch = np.eye(n_s)

    if model._obs_event_schedule is not None:
        ev_t, ev_rows, ev_valid = model._obs_event_schedule
        n_e = len(ev_t)
        dt = np.maximum(np.diff(ev_t), 0.0)
        phi = np.exp(-dt / tau)
        corr_ev = np.zeros((n_e, n_s), dtype=float)
        if sc > 0:
            corr_ev[0] = (sc * rng.normal(0.0, 1.0, n_s)) @ l_ch.T
            for i in range(1, n_e):
                sd_step = sc * math.sqrt(max(1.0 - phi[i - 1] ** 2, 0.0))
                corr_ev[i] = phi[i - 1] * corr_ev[i - 1] + (sd_step * rng.normal(0.0, 1.0, n_s)) @ l_ch.T
        white_ev = (sw * rng.normal(0.0, 1.0, size=(n_e, n_s))) @ l_ch.T if sw > 0 else np.zeros((n_e, n_s))
        noise = np.zeros((n_t, n_s), dtype=float)
        for e_idx in range(n_e):
            for c_idx in range(n_s):
                if ev_valid[e_idx, c_idx]:
                    noise[ev_rows[e_idx, c_idx], c_idx] = corr_ev[e_idx, c_idx] + white_ev[e_idx, c_idx]
        obs = pred + noise
        return np.where(mask, obs, np.nan)

    dt = np.diff(model.times_s)
    phi = np.exp(-dt / tau)
    corr = np.zeros((n_t, n_s), dtype=float)
    if sc > 0:
        corr[0] = (sc * rng.normal(0.0, 1.0, n_s)) @ l_ch.T
        for i in range(1, n_t):
            sd_step = sc * math.sqrt(max(1.0 - phi[i - 1] ** 2, 0.0))
            corr[i] = phi[i - 1] * corr[i - 1] + (sd_step * rng.normal(0.0, 1.0, n_s)) @ l_ch.T
    white = (sw * rng.normal(0.0, 1.0, size=(n_t, n_s))) @ l_ch.T if sw > 0 else 0.0
    obs = pred + corr + white
    return np.where(mask, obs, np.nan)


def residual_and_ppc_diagnostics(
    model: BayesV2Model,
    z_draws: np.ndarray,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    max_lag: int = 8,
    front_half_window_s: float = 30.0,
    ppc_draws: int = 32,
    seed: int = 0,
) -> dict:
    """Standardized residual, pairwise cross-channel correlation, eta=1 check, front/quiet RMSE, and y_rep PPC."""
    z_arr = np.asarray(z_draws, dtype=float)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        w = w / np.sum(w)
        z_med = weighted_quantiles(z_arr, w, (0.50,))[0]
    else:
        w = np.full(len(z_arr), 1.0 / len(z_arr), dtype=float)
        z_med = np.median(z_arr, axis=0)

    theta_med = np.asarray(model.theta(jnp.asarray(z_med)), dtype=float)
    pred_med = np.asarray(model.predict(jnp.asarray(z_med)), dtype=float)
    obs = np.asarray(observations, dtype=float)
    use = np.asarray(mask, dtype=bool)
    if use.any() and not np.all(np.isfinite(obs[use])):
        raise ValueError("observations must be finite at all mask=True entries")
    sw, sc, tau = map(float, model.noise_params(jnp.asarray(theta_med)))
    resid = np.where(use, obs - pred_med, 0.0)

    # Exact Kalman whitened innovations per sensor using physical obs_times_s when available
    std_innovs = []
    std_innovs_eta1 = []
    acfs = []
    for col in range(obs.shape[1]):
        t_col = model.obs_times_s[:, col] if model.obs_times_s is not None else model.times_s
        si, _ = _innovations(
            jnp.asarray(resid[:, col]),
            jnp.asarray(t_col),
            sw,
            sc,
            tau,
            jnp.asarray(use[:, col]),
        )
        si1, _ = _innovations(
            jnp.asarray(resid[:, col]),
            jnp.asarray(t_col),
            model.white_sd,
            model.corr_sd,
            model.tau_s,
            jnp.asarray(use[:, col]),
        )
        si_np = np.asarray(si, dtype=float)[use[:, col]]
        std_innovs.append(si_np)
        std_innovs_eta1.append(np.asarray(si1, dtype=float)[use[:, col]])
        c_acf = []
        if si_np.size > max_lag + 2:
            x = si_np - si_np.mean()
            denom = float(x @ x)
            for lag in range(1, max_lag + 1):
                c_acf.append(float((x[:-lag] @ x[lag:]) / denom) if denom > 0 else 0.0)
        acfs.append(c_acf)

    # Pairwise empirical cross-channel residual correlation matrix (never hides pair correlation when a 3rd channel is missing!)
    n_ch = obs.shape[1]
    corr_mat = np.full((n_ch, n_ch), np.nan, dtype=float)
    pair_counts = np.zeros((n_ch, n_ch), dtype=int)
    offdiag_abs: list[float] = []
    for a_c in range(n_ch):
        cnt_a = int(np.sum(use[:, a_c]))
        pair_counts[a_c, a_c] = cnt_a
        if cnt_a >= 2:
            corr_mat[a_c, a_c] = 1.0
        for b_c in range(a_c + 1, n_ch):
            pair_mask = use[:, a_c] & use[:, b_c]
            cnt_ab = int(np.sum(pair_mask))
            pair_counts[a_c, b_c] = pair_counts[b_c, a_c] = cnt_ab
            if cnt_ab >= 3:
                ra = resid[pair_mask, a_c] - float(np.mean(resid[pair_mask, a_c]))
                rb = resid[pair_mask, b_c] - float(np.mean(resid[pair_mask, b_c]))
                na, nb = float(np.linalg.norm(ra)), float(np.linalg.norm(rb))
                if na > 0.0 and nb > 0.0:
                    c_ab = float((ra @ rb) / (na * nb))
                    corr_mat[a_c, b_c] = corr_mat[b_c, a_c] = c_ab
                    offdiag_abs.append(abs(c_ab))
    max_offdiag_corr = float(max(offdiag_abs)) if offdiag_abs else (0.0 if n_ch <= 1 else float("nan"))

    # Separate REAL power-step fronts (> max(20 mW, 2%)) from quiet regions, excluding masked zeros!
    dp = np.abs(np.diff(model.forcing[:, 3]))
    p_scale = np.maximum(np.abs(model.forcing[:-1, 3]), np.abs(model.forcing[1:, 3]))
    jumps = model.times_s[1:][dp > np.maximum(0.02, 0.02 * p_scale)]
    near_front = np.zeros(len(model.times_s), dtype=bool)
    for jt in jumps:
        near_front |= np.abs(model.times_s - jt) <= front_half_window_s
    r_front = resid[near_front[:, None] & use]
    r_quiet = resid[(~near_front)[:, None] & use]

    eta_summary = None
    if model.fit_eta:
        thetas = np.asarray([np.asarray(model.theta(jnp.asarray(z))) for z in z_arr])
        etas = np.asarray([float(model._eta_from_theta(jnp.asarray(th))) for th in thetas])
        eq = weighted_quantiles(etas, w, (0.05, 0.50, 0.95))
        eta_summary = {"q05": float(eq[0]), "median": float(eq[1]), "q95": float(eq[2])}

    # Genuine posterior predictive check (Gelman, Meng & Stern 1996):
    # compare T(y_rep^(s), z^(s)) >= T(y_obs, z^(s)) at the SAME posterior draw z^(s) (no plug-in bias!)
    raw_rmse = float(np.sqrt(np.mean(resid[use] ** 2))) if use.any() else float("nan")
    ppc_rmse_p = float("nan")
    if ppc_draws > 0 and use.any():
        rng = np.random.default_rng(seed)
        z_rep_draws = systematic_resample(z_arr, w, min(ppc_draws, len(z_arr)), rng)
        exceeds = []
        for z_s in z_rep_draws:
            pred_s = np.asarray(model.predict(jnp.asarray(z_s)), dtype=float)
            if not np.all(np.isfinite(pred_s[use])):
                continue
            y_rep = _simulate_ar1_obs(model, z_s, use, rng, pred=pred_s)
            if not np.all(np.isfinite(y_rep[use])):
                continue
            rep_rmse_s = float(np.sqrt(np.mean((y_rep[use] - pred_s[use]) ** 2)))
            obs_rmse_s = float(np.sqrt(np.mean((obs[use] - pred_s[use]) ** 2)))
            if math.isfinite(rep_rmse_s) and math.isfinite(obs_rmse_s):
                exceeds.append(rep_rmse_s >= obs_rmse_s)
        if exceeds:
            ppc_rmse_p = float(np.mean(exceeds))

    all_si = np.concatenate(std_innovs) if std_innovs else np.empty(0)
    all_si1 = np.concatenate(std_innovs_eta1) if std_innovs_eta1 else np.empty(0)
    return {
        "raw_rmse_K": raw_rmse,
        "front_rmse_K": float(np.sqrt(np.mean(r_front**2))) if r_front.size else float("nan"),
        "quiet_rmse_K": float(np.sqrt(np.mean(r_quiet**2))) if r_quiet.size else float("nan"),
        "whitened_innov_sd": float(np.std(all_si)) if all_si.size else float("nan"),
        "whitened_innov_sd_at_eta1": float(np.std(all_si1)) if all_si1.size else float("nan"),
        "whitened_acf_by_sensor": acfs,
        "max_abs_acf_lag1": float(max((abs(a[0]) for a in acfs if a), default=0.0)),
        "residual_channel_corr": corr_mat.tolist(),
        "residual_channel_pair_counts": pair_counts.tolist(),
        "max_offdiag_channel_corr": max_offdiag_corr,
        "ppc_rmse_p_value": ppc_rmse_p,
        "eta_posterior": eta_summary,
    }


def posterior_sbc(
    model: BayesV2Model,
    posterior_z_draws: np.ndarray,
    mask: np.ndarray,
    *,
    observations_obs: np.ndarray | None = None,
    posterior_weights: np.ndarray | None = None,
    n_reps: int = 32,
    is_draws: int = 256,
    starts: int = 2,
    lbfgs_maxiter: int = 70,
    newton_steps: int = 8,
    seed: int = 0,
) -> dict:
    """Exact Local Posterior SBC (Sailynoja et al. 2025) around observed data y_obs.

    Draws z* ~ p(z | y_obs), simulates y* ~ p(y | z*), and fits the JOINT posterior
    p(z | y_obs, y*) proportional to p(z) p(y_obs | z) p(y* | z) when ``observations_obs``
    is supplied (mathematically guaranteeing uniform ranks for an exact sampler).
    """
    rng = np.random.default_rng(seed)
    z_pool = np.asarray(posterior_z_draws, dtype=float)
    if posterior_weights is not None:
        z_stars = systematic_resample(z_pool, np.asarray(posterior_weights, dtype=float), n_reps, rng)
    else:
        idx_pick = rng.choice(len(z_pool), size=n_reps, replace=len(z_pool) < n_reps)
        z_stars = z_pool[idx_pick]
    if observations_obs is None:
        warnings.warn(
            "posterior_sbc called without observations_obs; conditioning on y_obs is required for exact Sailynoja (2025) rank uniformity",
            UserWarning,
            stacklevel=2,
        )
    mask_np = np.asarray(mask, dtype=bool)
    mask_j = jnp.asarray(mask_np, dtype=bool)
    extra_obs = None if observations_obs is None else (np.asarray(observations_obs, dtype=float), mask_np)
    o2_j = None if extra_obs is None else jnp.asarray(extra_obs[0], dtype=jnp.float64)

    # Hoist JIT compilation outside the replicate loop to avoid per-rep XLA retracing
    if o2_j is not None:
        @jax.jit
        def _batch_ll(zs, o_star):
            return jax.lax.map(lambda z: model.log_likelihood(z, o_star, mask_j) + model.log_likelihood(z, o2_j, mask_j), zs)

        @jax.jit
        def _single_ll(z, o_star):
            return model.log_likelihood(z, o_star, mask_j) + model.log_likelihood(z, o2_j, mask_j)
    else:
        @jax.jit
        def _batch_ll(zs, o_star):
            return jax.lax.map(lambda z: model.log_likelihood(z, o_star, mask_j), zs)

        @jax.jit
        def _single_ll(z, o_star):
            return model.log_likelihood(z, o_star, mask_j)

    ranks_param = []
    ranks_ll = []
    cov90_comb_by_rep: list[list[bool]] = []
    widths90_comb_by_rep: list[list[float]] = []
    khats = []
    replicate_status: list[dict] = []
    valid_rep_mask: list[bool] = []
    valid_is_reps = 0
    converged = 0

    for rep in range(n_reps):
        z_star = np.asarray(z_stars[rep], dtype=float)
        y_star = _simulate_ar1_obs(model, z_star, mask_np, rng)
        fit = fit_map_laplace_v2(
            model,
            y_star,
            mask_np,
            seed=seed + rep,
            starts=starts,
            lbfgs_maxiter=lbfgs_maxiter,
            newton_steps=newton_steps,
            extra_observations=extra_obs,
        )
        if fit.converged:
            converged += 1
        is_res = laplace_student_t_is(
            model,
            fit,
            y_star,
            mask_np,
            draws=is_draws,
            seed=seed + 1000 + rep,
            extra_observations=extra_obs,
        )
        rep_valid = bool(is_res["is_valid"])
        if rep_valid:
            valid_is_reps += 1
        valid_rep_mask.append(rep_valid)
        replicate_status.append({
            "rep": rep,
            "map_converged": bool(fit.converged),
            "is_valid": rep_valid,
            "invalid_reasons": list(is_res["invalid_reasons"]),
            "pareto_k": float(is_res["pareto_k"]),
            "ess": float(is_res["ess"]),
        })
        khats.append(is_res["pareto_k"])
        w = is_res["weights"]
        r_vec = np.array([float(np.sum(w[is_res["samples"][:, d] < z_star[d]])) for d in range(model.dimension)])
        ranks_param.append(r_vec)

        t_star = np.asarray(model.targets(jnp.asarray(z_star)), dtype=float)[:, 1]
        t_post = evaluate_targets_batch(model, is_res["samples"])[:, :, 1]
        qs = weighted_quantiles(t_post, w, (0.05, 0.95))
        rep_cov = []
        rep_w90 = []
        for m in range(t_star.size):
            rep_cov.append(float(qs[0, m]) <= t_star[m] <= float(qs[1, m]))
            rep_w90.append(float(qs[1, m] - qs[0, m]))
        cov90_comb_by_rep.append(rep_cov)
        widths90_comb_by_rep.append(rep_w90)

        # Modrak et al. (2023) joint log-likelihood test quantity
        obs_j = jnp.asarray(y_star, dtype=jnp.float64)
        ll_star = float(_single_ll(jnp.asarray(z_star, dtype=jnp.float64), obs_j))
        ll_post = np.asarray(_batch_ll(jnp.asarray(is_res["samples"], dtype=jnp.float64), obs_j), dtype=float)
        ranks_ll.append(float(np.sum(w[ll_post < ll_star])))

    ranks_param_arr = np.asarray(ranks_param, dtype=float)
    ranks_ll_arr = np.asarray(ranks_ll, dtype=float)
    cov90_comb = [c for row in cov90_comb_by_rep for c in row]
    widths90_comb = [wv for row in widths90_comb_by_rep for wv in row]
    param_cov90 = np.mean((ranks_param_arr >= 0.05) & (ranks_param_arr <= 0.95), axis=0)

    # Separate valid-only aggregation (strictly IS-valid replicates, never conflated with unconditional denominator)
    valid_idx = [i for i, ok in enumerate(valid_rep_mask) if ok]
    if valid_idx:
        rp_val = ranks_param_arr[valid_idx]
        rl_val = ranks_ll_arr[valid_idx]
        cov_val = [c for i in valid_idx for c in cov90_comb_by_rep[i]]
        w90_val = [wv for i in valid_idx for wv in widths90_comb_by_rep[i]]
        pcov_val = np.mean((rp_val >= 0.05) & (rp_val <= 0.95), axis=0)
        valid_only = {
            "n_valid_reps": len(valid_idx),
            "n_total_reps": n_reps,
            "valid_fraction": float(len(valid_idx) / n_reps),
            "comb_cov90": float(np.mean(cov_val)),
            "comb_hits": int(sum(cov_val)),
            "comb_total": len(cov_val),
            "comb_mean_width90_W": float(np.mean(w90_val)),
            "param_cov90_mean": float(np.mean(pcov_val)),
            "param_cov90_by_name": {
                name: float(val) for name, val in zip(model.parameter_names, pcov_val, strict=True)
            },
            "ranks_param": rp_val.tolist(),
            "ranks_loglik": rl_val.tolist(),
            "loglik_cov90": float(np.mean((rl_val >= 0.05) & (rl_val <= 0.95))),
        }
    else:
        valid_only = {
            "n_valid_reps": 0,
            "n_total_reps": n_reps,
            "valid_fraction": 0.0,
            "comb_cov90": float("nan"),
            "comb_hits": 0,
            "comb_total": 0,
            "comb_mean_width90_W": float("nan"),
            "param_cov90_mean": float("nan"),
            "param_cov90_by_name": {name: float("nan") for name in model.parameter_names},
            "ranks_param": [],
            "ranks_loglik": [],
            "loglik_cov90": float("nan"),
        }

    return {
        "mode": "exact_posterior_sbc_sailynoja2025" if extra_obs is not None else "unconditioned_warning_missing_y_obs",
        "n_reps": n_reps,
        "map_converged_reps": converged,
        "valid_is_reps": valid_is_reps,
        "replicate_status": replicate_status,
        "median_pareto_k": float(np.nanmedian(khats)),
        "max_pareto_k": float(np.nanmax(khats)),
        "comb_cov90": float(np.mean(cov90_comb)),
        "comb_hits": int(sum(cov90_comb)),
        "comb_total": len(cov90_comb),
        "comb_mean_width90_W": float(np.mean(widths90_comb)),
        "param_cov90_mean": float(np.mean(param_cov90)),
        "param_cov90_by_name": {
            name: float(val) for name, val in zip(model.parameter_names, param_cov90, strict=True)
        },
        "ranks_param": ranks_param_arr.tolist(),
        "ranks_loglik": ranks_ll_arr.tolist(),
        "loglik_cov90": float(np.mean((ranks_ll_arr >= 0.05) & (ranks_ll_arr <= 0.95))),
        "valid_only": valid_only,
    }


def _channel_series(journal: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [r for r in journal["records"] if r["channel"] == name and r["quality"] == "good"]
    rows.sort(key=lambda r: r["t_s"])
    if not rows:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    return (
        np.asarray([r["t_s"] for r in rows], dtype=float),
        np.asarray([r["value"] for r in rows], dtype=float),
    )


def _check_channel_support(journal: dict, name: str, a_s: float, b_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Validate that a required forcing/electrical channel covers [a_s, b_s] with no gap > max_gap_s."""
    meta = journal["channels"].get(name)
    if meta is None:
        raise ContractError(f"missing_channel:{name}")
    ts, ys = _channel_series(journal, name)
    max_gap_s = float(meta["max_gap_s"])
    rec = meta["reconstruction"]
    if ts.size == 0:
        raise ContractError(f"missing_data:{name}")
    if ts[0] > a_s + 1e-9:
        raise ContractError(f"no_time_support_start:{name}")
    if rec == "previous":
        if b_s - ts[-1] > max_gap_s + 1e-9:
            raise ContractError(f"measurement_gap:{name}")
    else:
        if ts.size < 2 or ts[-1] < b_s - 1e-9:
            raise ContractError(f"no_time_support_end:{name}")
    lo = max(0, int(np.searchsorted(ts, a_s, side="right")) - 1)
    hi = min(len(ts) - 1, int(np.searchsorted(ts, b_s, side="left")))
    if rec == "previous" and a_s - ts[lo] > max_gap_s + 1e-9:
        raise ContractError(f"measurement_gap:{name}")
    if hi > lo and np.any(np.diff(ts[lo : hi + 1]) > max_gap_s + 1e-9):
        raise ContractError(f"measurement_gap:{name}")
    # Also reject bad-quality records sitting inside [a_s, b_s] when they break declared support
    return ts, ys


def _heater_effective_c_j_k(part: dict, ref_temp_k: float) -> float:
    mass = part.get("mass_kg")
    model = part.get("model")
    if mass is None or model is None:
        raise ContractError(f"unknown heater mass or enthalpy model: {part.get('id')}")
    if model["kind"] == "constant_cp":
        return float(mass) * float(model["cp_J_kg_K"])
    if model["kind"] == "cp_table":
        cp_val = float(np.interp(ref_temp_k, model["T_K"], model["cp_J_kg_K"]))
        return max(float(mass) * cp_val, 0.05)
    raise ContractError(f"unsupported heater enthalpy model kind: {model['kind']}")


def _heater_cp_table_from_part(part: dict) -> tuple[np.ndarray, np.ndarray] | None:
    mass = part.get("mass_kg")
    model = part.get("model")
    if mass is None or model is None or model.get("kind") != "cp_table":
        return None
    t_k = np.asarray(model["T_K"], dtype=float)
    c_j_k = float(mass) * np.asarray(model["cp_J_kg_K"], dtype=float)
    return t_k, c_j_k


def _branch_energy_and_steps(
    branch_series: list[tuple[np.ndarray, np.ndarray, str, np.ndarray, np.ndarray, str, float]],
    a_s: float,
    b_s: float,
    *,
    extra_knots: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate exact cumulative electrical energy E_h(t) honoring channel reconstruction (previous/linear).

    Uses exact ZOH for ``previous`` channels and exact quadratic Simpson integration for ``linear``
    V(t)*I(t) products (without distorting cross-terms), checks exact interior quadratic minima
    against ``-_ZERO_POWER_NOISE_TOL_W``, and places step edges at exact transition timestamps.
    """
    grid_parts = [np.array([a_s, b_s], dtype=float)]
    if extra_knots is not None and extra_knots.size:
        ek = np.asarray(extra_knots, dtype=float)
        ek = ek[(ek >= a_s) & (ek <= b_s)]
        if ek.size:
            grid_parts.append(ek)
    for vt, _, _, it, _, _, _ in branch_series:
        mv = (vt >= a_s) & (vt <= b_s)
        mi = (it >= a_s) & (it <= b_s)
        if np.any(mv):
            grid_parts.append(vt[mv])
        if np.any(mi):
            grid_parts.append(it[mi])
    t_u = np.unique(np.concatenate(grid_parts))
    dt = np.diff(t_u)
    t_left, t_right = t_u[:-1], t_u[1:]

    def _cell_lr(ts: np.ndarray, ys: np.ndarray, rec: str) -> tuple[np.ndarray, np.ndarray]:
        if rec == "previous":
            idx = np.clip(np.searchsorted(ts, t_left, side="right") - 1, 0, len(ts) - 1)
            val = ys[idx]
            return val, val
        return np.interp(t_left, ts, ys), np.interp(t_right, ts, ys)

    cell_energy = np.zeros_like(dt)
    for vt, vy, v_rec, it, iy, i_rec, sign in branch_series:
        v0, v1 = _cell_lr(vt, vy, v_rec)
        i0, i1 = _cell_lr(it, iy, i_rec)
        p00 = sign * v0 * i0
        p11 = sign * v1 * i1
        p01 = sign * v0 * i1
        p10 = sign * v1 * i0
        # Exact quadratic P(u) = a*u^2 + b*u + c on u in [0, 1] for linear V(t)*I(t) (reduces to p00 for ZOH)
        c_q = p00
        b_q = (p01 + p10) - 2.0 * p00
        a_q = p11 - p01 - p10 + p00
        p_min = np.minimum(p00, p11)
        has_int_min = a_q > 1e-18
        u_star = np.where(has_int_min, -b_q / np.where(has_int_min, 2.0 * a_q, 1.0), -1.0)
        in_seg = has_int_min & (u_star > 0.0) & (u_star < 1.0)
        p_vertex = a_q * (u_star**2) + b_q * u_star + c_q
        p_min = np.where(in_seg, np.minimum(p_min, p_vertex), p_min)
        if np.any(p_min < -_ZERO_POWER_NOISE_TOL_W):
            raise ContractError("negative dissipative heater power detected in journal")
        # Exact signed Simpson integral of (v0 + u*dv)*(i0 + u*di) on [0, dt] without distorting
        # cross-terms or clipping per cell (strictly additive and independent of extra_knots).
        seg_e = (dt / 6.0) * (2.0 * p00 + p01 + p10 + 2.0 * p11)
        cell_energy += seg_e

    e_cum = np.r_[0.0, np.cumsum(cell_energy)]
    p_cell = cell_energy / np.maximum(dt, 1e-12)

    # Preserve BOTH rising and falling power step edges (including short < 0.5 s pulses) in ODE grid
    step_times: list[float] = []
    if p_cell.size >= 2:
        dp = np.abs(np.diff(p_cell))
        p_ref = np.maximum(np.abs(p_cell[:-1]), np.abs(p_cell[1:]))
        edge_idx = np.where(dp > np.maximum(0.05, 0.05 * p_ref))[0] + 1
        for idx in edge_idx:
            t_edge = float(t_u[idx])
            if a_s + 1e-9 < t_edge < b_s - 1e-9 and (not step_times or (t_edge - step_times[-1]) > 1e-9):
                step_times.append(t_edge)
    return t_u, e_cum, np.asarray(step_times, dtype=float)


def from_journal_and_passport(
    journal: dict,
    passport: dict,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    grid_step_s: float = 10.0,
    window_lengths_s: tuple[float, ...] = (60.0,),
    window_step_s: float = 60.0,
    a_over_l_m: tuple[float, float] = (0.010, 0.045),
    knots_k: tuple[float, ...] = oed.KNOTS_K,
    white_sd: float = 0.015,
    corr_sd: float = 0.020,
    tau_s: float = 25.0,
    rtol: float = 1e-8,
    fit_eta: bool = True,
    fit_rrr: bool = True,
    alpha_sd: float = 0.05,
    beta_sd: float = 0.90,
    gp_kernel: str = "matern32",
    gp_length_scale_lnt: float = 1.5,
    topology: str = "auto",
    rad_fractions: tuple[float, float, float] = (0.25, 0.55, 0.20),
    channel_corr: float | None = None,
    eta_min: float = 0.95,
    adjoint: str = "direct",
    allow_default_material_models: bool = False,
    allow_boundary_fallback: bool = False,
) -> tuple[BayesV2Model, np.ndarray, np.ndarray, dict]:
    """Build a BayesV2Model directly from public journal v1 + passport v1 (C1 or 4-node schema).

    Strictly rejects any truth/private fields, validates journal/passport pair compatibility,
    unique part IDs, declared material models, and channel gap support, and blocks ``Tf_check``
    from ALL passport roles (observations, T2, T1, screens, background, branches, nuisances).
    Uses exact NIST SS304 specific heat for fasteners (no Cu mass proxy, fail-closed on unknown
    fastener mass or unrecognized passport parts), honors channel reconstruction modes, and
    preserves exact sensor timestamps without nearest-neighbor phase lag.
    """
    validate_journal(journal)
    validate_passport(passport)
    validate_pair(journal, passport)
    if passport.get("boundary") != "object_to_stage2":
        raise ContractError("BayesV2 requires boundary == object_to_stage2")
    for br in passport["branches"]:
        if br.get("physical_boundary") != "heater_sense":
            raise ContractError(
                f"branch {br.get('id')!r} requires physical_boundary == 'heater_sense', "
                f"got {br.get('physical_boundary')!r}"
            )

    tmap = passport["temperatures"]
    bg = passport["background"]
    bg_channels = [v["screen"] for v in bg.get("radiation", [])] + [
        v["warm_channel"] for v in bg.get("conduction", [])
    ]
    part_channels = [p.get("temperature_channel") for p in passport["parts"]]
    branch_channels = [
        ch for br in passport["branches"] for ch in (br.get("voltage_channel"), br.get("current_channel"))
    ]
    unc_channels: list[str] = []
    for par in passport.get("uncertainty", {}).get("parameters", []):
        for tgt in par.get("targets", [par.get("target")]):
            if isinstance(tgt, str) and ":" in tgt:
                kind_u, ident_u = tgt.split(":", 1)
                if kind_u in {"offset", "gain"}:
                    unc_channels.append(ident_u)
    if "Tf_check" in {
        tmap.get("Tf"),
        tmap.get("T2"),
        tmap.get("T1"),
        *tmap.get("screens", []),
        *part_channels,
        *bg_channels,
        *branch_channels,
        *unc_channels,
    }:
        raise ContractError("Tf_check is reserved as held-out diagnostic sensor and cannot appear in passport roles")

    parts: dict[str, dict] = {}
    for part in passport["parts"]:
        pid = part.get("id")
        if not isinstance(pid, str) or not pid or pid in parts:
            raise ContractError(f"duplicate or missing part id in passport: {pid!r}")
        parts[pid] = part

    ss_masses = [0.0, 0.0, 0.0]
    if {"cu_hot_zone", "cu_mid_zone", "cu_tail_zone"} <= parts.keys():
        allowed_c1_parts = {"cu_hot_zone", "cu_mid_zone", "cu_tail_zone", "heaters_body", "ss_fasteners"}
        extra_parts = sorted(set(parts.keys()) - allowed_c1_parts)
        if extra_parts:
            raise ContractError(f"unrecognized extra parts in C1 passport (must not be silently ignored): {extra_parts}")
        resolved_topology = "c1_t_branch" if topology == "auto" else topology
        for cu_id in ("cu_hot_zone", "cu_mid_zone", "cu_tail_zone"):
            if not allow_default_material_models and parts[cu_id].get("model") is None:
                raise ContractError(f"unknown_object_enthalpy_model:{cu_id}")
        m_top = parts["cu_hot_zone"].get("mass_kg")
        m_mid = parts["cu_mid_zone"].get("mass_kg")
        m_bot = parts["cu_tail_zone"].get("mass_kg")
        if None in (m_top, m_mid, m_bot):
            raise ContractError("unknown_object_mass in C1 copper zones")
        m_top, m_mid, m_bot = float(m_top), float(m_mid), float(m_bot)
        if "ss_fasteners" in parts:
            raw_m_ss = parts["ss_fasteners"].get("mass_kg")
            if raw_m_ss is None:
                raise ContractError("unknown_object_mass in ss_fasteners")
            # Real NIST SS304 specific heat on the matching zone (never 0.5 * m_ss * cp_Cu!)
            m_ss = float(raw_m_ss)
            if m_ss < 0.0 or not math.isfinite(m_ss):
                raise ContractError(f"invalid ss_fasteners mass_kg: {m_ss}")
            if m_ss > 0.0:
                if not allow_default_material_models and parts["ss_fasteners"].get("model") is None:
                    raise ContractError("unknown_object_enthalpy_model:ss_fasteners")
                ss_ch = parts["ss_fasteners"].get("temperature_channel")
                if ss_ch == parts["cu_hot_zone"].get("temperature_channel"):
                    ss_masses[0] += m_ss
                elif ss_ch == parts["cu_mid_zone"].get("temperature_channel"):
                    ss_masses[1] += m_ss
                elif ss_ch == parts["cu_tail_zone"].get("temperature_channel"):
                    ss_masses[2] += m_ss
                else:
                    raise ContractError(
                        f"unrecognized ss_fasteners temperature_channel {ss_ch!r}; must match cu_hot/mid/tail_zone"
                    )
        heater_part = parts.get("heaters_body")
        if heater_part is None:
            raise ContractError("C1 passport missing heaters_body")
        node_channel_candidates = [
            (1, parts["cu_hot_zone"]["temperature_channel"]),
            (2, parts["cu_mid_zone"]["temperature_channel"]),
            (3, parts["cu_tail_zone"]["temperature_channel"]),
            (0, heater_part.get("temperature_channel")),
        ]
    elif {"heater", "cu_top", "cu_mid", "cu_bot"} <= parts.keys():
        allowed_4n_parts = {"heater", "cu_top", "cu_mid", "cu_bot"}
        extra_parts = sorted(set(parts.keys()) - allowed_4n_parts)
        if extra_parts:
            raise ContractError(
                f"unrecognized extra parts in 4-node passport (must not be silently ignored): {extra_parts}"
            )
        resolved_topology = "serial" if topology == "auto" else topology
        for cu_id in ("cu_top", "cu_mid", "cu_bot"):
            if not allow_default_material_models and parts[cu_id].get("model") is None:
                raise ContractError(f"unknown_object_enthalpy_model:{cu_id}")
        m_top = parts["cu_top"].get("mass_kg")
        m_mid = parts["cu_mid"].get("mass_kg")
        m_bot = parts["cu_bot"].get("mass_kg")
        if None in (m_top, m_mid, m_bot):
            raise ContractError("unknown_object_mass in 4-node passport")
        m_top, m_mid, m_bot = float(m_top), float(m_mid), float(m_bot)
        heater_part = parts["heater"]
        node_channel_candidates = [
            (1, parts["cu_top"]["temperature_channel"]),
            (2, parts["cu_mid"]["temperature_channel"]),
            (3, parts["cu_bot"]["temperature_channel"]),
            (0, heater_part["temperature_channel"]),
        ]
    else:
        raise ContractError("passport parts must use C1 (cu_hot/mid/tail_zone) or 4-node (heater/cu_top/mid/bot) IDs")

    # Select observed thermometer channels (strictly exclude Tf_check!)
    sensor_pairs: list[tuple[int, str]] = []
    seen_ch: set[str] = set()
    for node_idx, ch_name in node_channel_candidates:
        if not ch_name or ch_name == "Tf_check" or ch_name in seen_ch:
            continue
        if ch_name in journal["channels"] and journal["channels"][ch_name]["unit"] == "K":
            t_ch, _ = _channel_series(journal, ch_name)
            if t_ch.size >= 2:
                sensor_pairs.append((node_idx, ch_name))
                seen_ch.add(ch_name)
    if not sensor_pairs:
        raise ContractError("no usable object temperature channels found in journal")
    sensor_pairs.sort(key=lambda pair: pair[0])
    sensor_nodes = [p[0] for p in sensor_pairs]
    sensor_names = [p[1] for p in sensor_pairs]

    t2_t, t2_y = _channel_series(journal, tmap["T2"])
    if t2_t.size < 2:
        raise ContractError(f"insufficient T2 data on channel {tmap['T2']}")
    t1_t, t1_y = _channel_series(journal, tmap["T1"])
    scr_list = tmap.get("screens", [])
    screen_fallback_to_t1 = not bool(scr_list)
    if scr_list:
        scr_t, scr_y = _channel_series(journal, scr_list[0])
    else:
        scr_t, scr_y = t1_t, t1_y

    # Collect electrical branches with declared reconstruction mode
    branch_series = []
    for br in passport["branches"]:
        v_ch, i_ch = br["voltage_channel"], br["current_channel"]
        vt, vy = _channel_series(journal, v_ch)
        it, iy = _channel_series(journal, i_ch)
        if vt.size < 2 or it.size < 2:
            raise ContractError(f"insufficient electrical data for branch {br['id']}")
        v_rec = journal["channels"][v_ch]["reconstruction"]
        i_rec = journal["channels"][i_ch]["reconstruction"]
        branch_series.append((vt, vy, v_rec, it, iy, i_rec, float(br["current_sign"])))

    t_lo = max(
        float(passport["start_s"]),
        float(t2_t[0]),
        *(float(s[0][0]) for s in branch_series),
        *(float(s[3][0]) for s in branch_series),
    )
    t_hi = min(
        float(passport["end_s"]),
        float(t2_t[-1]),
        *(float(s[0][-1]) for s in branch_series),
        *(float(s[3][-1]) for s in branch_series),
    )
    a_s = t_lo if start_s is None else max(t_lo, float(start_s))
    b_s = t_hi if end_s is None else min(t_hi, float(end_s))
    if b_s <= a_s + max(window_lengths_s):
        raise ContractError(f"interval [{a_s}, {b_s}] too short for requested window lengths {window_lengths_s}")

    # Enforce declared max_gap_s support across [a_s, b_s] for T2, electrical branches, T1, and screen
    _check_channel_support(journal, tmap["T2"], a_s, b_s)
    for br in passport["branches"]:
        _check_channel_support(journal, br["voltage_channel"], a_s, b_s)
        _check_channel_support(journal, br["current_channel"], a_s, b_s)
    t1_fallback_to_t2 = False
    try:
        t1_t, t1_y = _check_channel_support(journal, tmap["T1"], a_s, b_s)
    except ContractError:
        if not allow_boundary_fallback:
            raise
        t1_fallback_to_t2 = True
    if scr_list:
        try:
            scr_t, scr_y = _check_channel_support(journal, scr_list[0], a_s, b_s)
        except ContractError:
            if not allow_boundary_fallback:
                raise
            screen_fallback_to_t1 = True
            scr_t, scr_y = t1_t, t1_y
    else:
        scr_t, scr_y = t1_t, t1_y

    # Build grid + windows
    windows = []
    for length in window_lengths_s:
        n_win = math.floor((b_s - a_s - length) / window_step_s) + 1
        for i in range(max(0, n_win)):
            wa = a_s + i * window_step_s
            wb = wa + length
            if wb <= b_s + 1e-9:
                windows.append((wa, min(wb, b_s)))
    windows_arr = np.asarray(sorted(set(windows)), dtype=float)
    if windows_arr.size == 0:
        raise ContractError("no windows fit inside [a_s, b_s]")

    _, _, step_times = _branch_energy_and_steps(branch_series, a_s, b_s)

    base_grid = np.arange(a_s, b_s, grid_step_s, dtype=float)
    times = np.unique(np.r_[base_grid, b_s, windows_arr.ravel(), step_times])
    # Deduplicate near-coincident knots while NEVER dropping protected window, pulse-edge, or interval endpoints
    protected = set(windows_arr.ravel().tolist()) | set(step_times.tolist()) | {a_s, b_s}
    cleaned = [float(times[0])]
    for t_val in times[1:]:
        tf = float(t_val)
        if tf - cleaned[-1] < 1e-6:
            if tf in protected and cleaned[-1] not in protected:
                cleaned[-1] = tf
            elif tf in protected and cleaned[-1] in protected and tf > cleaned[-1]:
                cleaned.append(tf)
        else:
            cleaned.append(tf)
    times = np.asarray(cleaned, dtype=float)

    t2_g = np.interp(times, t2_t, t2_y)
    t1_g = t2_g.copy() if t1_fallback_to_t2 else np.interp(times, t1_t, t1_y)
    tscr_g = t1_g.copy() if screen_fallback_to_t1 else np.interp(times, scr_t, scr_y)

    # Exact energy-conserving right-held interval power on [times[j], times[j+1]):
    # include times as exact integration knots so cubic E_cum(t) on linear channels is NEVER linearly approximated!
    t_u_ex, e_cum_ex, _ = _branch_energy_and_steps(branch_series, a_s, b_s, extra_knots=times)
    e_idx = np.searchsorted(t_u_ex, times)
    e_at_grid = e_cum_ex[np.clip(e_idx, 0, len(e_cum_ex) - 1)]
    p_intervals = np.diff(e_at_grid) / np.diff(times)
    power_g = np.r_[p_intervals, p_intervals[-1]]
    pure_cooldown_zero_power = bool(np.max(power_g) < 0.01)

    forcing = np.column_stack((t2_g, tscr_g, t1_g, power_g))

    # Injective nearest-sample matching preserving EXACT sensor timestamps obs_times_s (zero phase lag!)
    y_obs = np.full((len(times), len(sensor_names)), np.nan, dtype=float)
    obs_times_s = np.repeat(times[:, None], len(sensor_names), axis=1)
    tol_match = max(0.5 * grid_step_s, 2.5)
    for col, name in enumerate(sensor_names):
        st, sy = _channel_series(journal, name)
        # Restrict raw samples to [a_s, b_s] so obs_times_s stays inside ODE domain
        in_dom = (st >= a_s - 1e-9) & (st <= b_s + 1e-9)
        st, sy = np.clip(st[in_dom], a_s, b_s), sy[in_dom]
        if st.size == 0:
            continue
        idx_r = np.clip(np.searchsorted(st, times), 0, len(st) - 1)
        idx_l = np.maximum(0, idx_r - 1)
        dl = np.abs(times - st[idx_l])
        dr = np.abs(st[idx_r] - times)
        nearest = np.where(dl <= dr, idx_l, idx_r)
        dist = np.minimum(dl, dr)
        # Enforce injectivity: if multiple grid knots map to the same raw index, keep ONLY the closest knot!
        best_knot_for_raw: dict[int, tuple[float, int]] = {}
        for k_idx in range(len(times)):
            if dist[k_idx] <= tol_match:
                raw_i = int(nearest[k_idx])
                prev = best_knot_for_raw.get(raw_i)
                if prev is None or dist[k_idx] < prev[0]:
                    best_knot_for_raw[raw_i] = (float(dist[k_idx]), k_idx)
        for raw_i, (_, k_idx) in best_knot_for_raw.items():
            y_obs[k_idx, col] = sy[raw_i]
            obs_times_s[k_idx, col] = st[raw_i]

    # Initial temperatures from t = a_s observations (fall back to T2(a_s)); estimate steady heater offset if P > 0
    t0_obs = [float(y_obs[0, i]) if np.isfinite(y_obs[0, i]) else float(t2_g[0]) for i in range(len(sensor_names))]
    t0_mean = float(np.mean(t0_obs))
    initial_k = np.full(4, t0_mean, dtype=float)
    for idx_pos, node_idx in enumerate(sensor_nodes):
        if np.isfinite(y_obs[0, idx_pos]):
            initial_k[node_idx] = float(y_obs[0, idx_pos])
    if 0 not in sensor_nodes:
        initial_k[0] = initial_k[1] + float(power_g[0]) / 3.5
    initial_k = np.clip(initial_k, 2.5, 320.0)

    mask = np.isfinite(y_obs)
    mask[0, :] = False  # Never reuse initial state as likelihood datum

    ref_t_heater = float(np.median(t2_g))
    c_heater = _heater_effective_c_j_k(heater_part, ref_t_heater)
    heater_cp_table = _heater_cp_table_from_part(heater_part)
    assembly = np.array([m_top, m_mid, m_bot, c_heater, float(a_over_l_m[0]), float(a_over_l_m[1])], dtype=float)

    k = len(knots_k)
    bg = passport["background"]
    bg_unknown = bg["status"] == "unknown"
    b0_prior = 0.0 if bg_unknown or bg.get("constant_W") is None else float(bg["constant_W"])
    resolved_corr = (0.5 if len(sensor_nodes) >= 2 else 0.0) if channel_corr is None else float(channel_corr)

    theta0 = np.array(
        [
            *([0.0] * k),
            *np.linspace(0.5, 2.5, k).tolist(),
            math.log(3.5),
            math.log(1.0) if fit_rrr else math.log(0.45),
            math.log(2.0e-3),
            math.log(5.0e-3),
            b0_prior,
            0.0,
            0.0,
            0.0,
            0.0,
            *([0.0] * len(sensor_nodes)),
            *([math.log(50.0)] if fit_rrr else []),
            *([0.0] if fit_eta else []),
        ],
        dtype=float,
    )
    other_sds = [
        0.55,
        0.30 if fit_rrr else 0.35,
        1.20,
        1.40,
        0.50 if bg_unknown else 0.02,
        25.0 if screen_fallback_to_t1 else 0.50,
        0.50,
        0.05,
        0.005,
        *([0.03] * len(sensor_nodes)),
        *([0.90] if fit_rrr else []),
        *([0.50] if fit_eta else []),
    ]
    chol = build_gp_prior_cholesky(
        knots_k,
        alpha_sd=alpha_sd,
        beta_sd=beta_sd,
        alpha_length_scale_lnt=gp_length_scale_lnt,
        beta_length_scale_lnt=gp_length_scale_lnt,
        kernel=gp_kernel,
        other_sds=other_sds,
    )
    model = BayesV2Model(
        times,
        forcing,
        assembly,
        initial_k,
        sensor_nodes,
        windows_arr,
        theta0,
        chol,
        white_sd=white_sd,
        corr_sd=corr_sd,
        tau_s=tau_s,
        rtol=rtol,
        knots_k=knots_k,
        fit_eta=fit_eta,
        fit_rrr=fit_rrr,
        background_unknown=bg_unknown,
        adjoint=adjoint,
        smooth_forcing=True,
        heater_cp_table=heater_cp_table,
        ss304_mass_by_node=tuple(ss_masses),
        topology=resolved_topology,
        rad_fractions=rad_fractions,
        channel_corr=resolved_corr,
        eta_min=eta_min,
        obs_times_s=obs_times_s,
    )
    has_watt_excitation = bool(np.max(power_g) >= 0.01)
    n_usable_obs = int(np.sum(mask))
    has_fixed_thermal_anchors = bool(heater_cp_table is not None or np.any(np.asarray(ss_masses) > 0.0))
    meta = {
        "run_id": journal["run_id"],
        "topology": resolved_topology,
        "sensor_nodes": sensor_nodes,
        "sensor_names": sensor_names,
        "assembly_si": assembly.tolist(),
        "ss304_mass_by_node": ss_masses,
        "rad_fractions": list(rad_fractions),
        "channel_corr": resolved_corr,
        "eta_min": eta_min,
        "screen_fallback_to_t1": screen_fallback_to_t1,
        "t1_fallback_to_t2": t1_fallback_to_t2,
        "allow_default_material_models": allow_default_material_models,
        "pure_cooldown_zero_power": pure_cooldown_zero_power,
        "has_watt_excitation": has_watt_excitation,
        "n_usable_obs": n_usable_obs,
        "has_fixed_thermal_anchors": has_fixed_thermal_anchors,
        "scale_identifiable": bool(has_watt_excitation and n_usable_obs > 0),
        "heater_nonlinear_cp": heater_cp_table is not None,
        "fit_rrr": fit_rrr,
        "interval_s": [a_s, b_s],
        "n_windows": len(windows_arr),
        "exact_energy_total_J": float(e_at_grid[-1] - e_at_grid[0]),
    }
    return model, y_obs, mask, meta
