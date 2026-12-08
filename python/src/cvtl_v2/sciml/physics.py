"""Smooth NIST cryogenic enthalpy/conductivity tables and spline/PCHIP helpers."""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from ..materials import _NIST_CATALOG, _segment

jax.config.update("jax_enable_x64", True)

_GL8_X_RAW, _GL8_W_RAW = np.polynomial.legendre.leggauss(8)
_GL8_X = (_GL8_X_RAW + 1.0) * 0.5
_GL8_W = _GL8_W_RAW * 0.5

_GL5_X_RAW, _GL5_W_RAW = np.polynomial.legendre.leggauss(5)
_GL5_X = (_GL5_X_RAW + 1.0) * 0.5
_GL5_W = _GL5_W_RAW * 0.5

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
    """C1-smooth composite 4-panel x 8-pt Gauss-Legendre integral int_b^a k_Cu(T; RRR) dT.

    Extends with exact C1-continuous linear tangent tails outside [2, 330] K so transient
    implicit RK stage guesses never encounter a zero-conductance clamped wall.
    """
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
    interior = jnp.sum((hi - lo) * jnp.sum(k_vals * gl_w, axis=-1), axis=-1)
    t_lo = jnp.asarray(_T_EXT_MIN, dtype=jnp.float64)
    t_hi = jnp.asarray(_T_EXT_MAX, dtype=jnp.float64)
    k_lo = _k_nist_smooth(t_lo) if rrr is None else _k_cu_matthiessen(t_lo, rrr)
    k_hi = _k_nist_smooth(t_hi) if rrr is None else _k_cu_matthiessen(t_hi, rrr)
    lo_tail = k_lo * (jnp.minimum(a, _T_EXT_MIN) - jnp.minimum(b, _T_EXT_MIN))
    hi_tail = k_hi * (jnp.maximum(a, _T_EXT_MAX) - jnp.maximum(b, _T_EXT_MAX))
    return interior + lo_tail + hi_tail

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
    gl5_x = jnp.asarray(_GL5_X)
    gl5_w = jnp.asarray(_GL5_W)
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
        """Invert OFHC Cu specific enthalpy h [J/kg] -> T [K].

        Uses 4 Newton iterations x 5-pt Gauss-Legendre inside [2, 330] K (10,001-point sweep
        over [3, 315] K at alpha=0: observed max roundtrip error 3.24e-12 K, conservative bound
        <= 5e-12 K) and C1-continuous linear tangent continuation outside [prefix[0], prefix[-1]]
        so implicit RK stage predictors never hit a zero-derivative wall.
        """
        hc = jnp.clip(h, prefix[0], prefix[-1])
        idx = _segment(prefix, hc)
        lo, hi = t_grid_j[idx], t_grid_j[idx + 1]
        frac = (hc - prefix[idx]) / (prefix[idx + 1] - prefix[idx])
        temp = lo * jnp.power(hi / lo, jnp.clip(frac, 0.0, 1.0))
        target = hc - prefix[idx]
        for _ in range(4):
            pts = lo[..., None] + (temp - lo)[..., None] * gl5_x
            err = (temp - lo) * jnp.sum(_cp_nist_smooth(pts) * jnp.exp(spline(alpha, pts)) * gl5_w, axis=-1) - target
            cp_eff = _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp))
            temp = jnp.clip(temp - err / cp_eff, lo, hi)
        cp_lo = _cp_nist_smooth(jnp.asarray(_T_EXT_MIN)) * jnp.exp(spline(alpha, jnp.asarray(_T_EXT_MIN)))
        cp_hi = _cp_nist_smooth(jnp.asarray(_T_EXT_MAX)) * jnp.exp(spline(alpha, jnp.asarray(_T_EXT_MAX)))
        return jnp.where(
            h < prefix[0],
            _T_EXT_MIN + (h - prefix[0]) / cp_lo,
            jnp.where(h > prefix[-1], _T_EXT_MAX + (h - prefix[-1]) / cp_hi, temp),
        )

    @decode.defjvp
    def _decode_jvp(primals, tangents):
        h, alpha, prefix = primals
        dh, dalpha, dprefix = tangents
        temp = decode(h, alpha, prefix)
        tc = jnp.clip(temp, _T_EXT_MIN, _T_EXT_MAX)
        idx = _segment(t_grid_j, tc)
        lo = t_grid_j[idx]
        dlocal = jax.jvp(lambda x: partial(x, lo, tc), (alpha,), (dalpha,))[1]
        cp_eff = _cp_nist_smooth(tc) * jnp.exp(spline(alpha, tc))
        dtemp_in = (dh - dprefix[idx] - dlocal) / cp_eff
        cp_lo, dcp_lo = jax.jvp(
            lambda a: _cp_nist_smooth(jnp.asarray(_T_EXT_MIN)) * jnp.exp(spline(a, jnp.asarray(_T_EXT_MIN))),
            (alpha,),
            (dalpha,),
        )
        cp_hi, dcp_hi = jax.jvp(
            lambda a: _cp_nist_smooth(jnp.asarray(_T_EXT_MAX)) * jnp.exp(spline(a, jnp.asarray(_T_EXT_MAX))),
            (alpha,),
            (dalpha,),
        )
        dtemp_lo = ((dh - dprefix[0]) * cp_lo - (h - prefix[0]) * dcp_lo) / (cp_lo * cp_lo)
        dtemp_hi = ((dh - dprefix[-1]) * cp_hi - (h - prefix[-1]) * dcp_hi) / (cp_hi * cp_hi)
        dtemp = jnp.where(h < prefix[0], dtemp_lo, jnp.where(h > prefix[-1], dtemp_hi, dtemp_in))
        return temp, dtemp

    @jax.custom_jvp
    def decode_mixed(h_node, m_cu, m_ss, alpha, prefix_cu):
        """Invert total node enthalpy H = m_cu * h_Cu(T; alpha) + m_ss * h_SS304(T) -> T [K].

        10,001-point sweep over [3, 315] K at alpha=0: conservative roundtrip bound <= 2e-11 K
        for C1 Cu/SS304 compositions (observed 5.34e-12 K at 0.705/0.045 kg and 1.38e-11 K at
        higher SS304 fractions); C1-continuous linear tangent continuation outside [pref_tot[0], pref_tot[-1]].
        """
        pref_tot = m_cu * prefix_cu + m_ss * prefix_ss
        hc = jnp.clip(h_node, pref_tot[0], pref_tot[-1])
        idx = _segment(pref_tot, hc)
        lo, hi = t_grid_j[idx], t_grid_j[idx + 1]
        frac = (hc - pref_tot[idx]) / (pref_tot[idx + 1] - pref_tot[idx])
        temp = lo * jnp.power(hi / lo, jnp.clip(frac, 0.0, 1.0))
        target = hc - pref_tot[idx]
        for _ in range(4):
            pts = lo[..., None] + (temp - lo)[..., None] * gl5_x
            c_pts = m_cu * _cp_nist_smooth(pts) * jnp.exp(spline(alpha, pts)) + m_ss * _cp_ss304_smooth(pts)
            err = (temp - lo) * jnp.sum(c_pts * gl5_w, axis=-1) - target
            c_eff = m_cu * _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp)) + m_ss * _cp_ss304_smooth(temp)
            temp = jnp.clip(temp - err / c_eff, lo, hi)
        t_lo = jnp.asarray(_T_EXT_MIN)
        t_hi = jnp.asarray(_T_EXT_MAX)
        c_lo = m_cu * _cp_nist_smooth(t_lo) * jnp.exp(spline(alpha, t_lo)) + m_ss * _cp_ss304_smooth(t_lo)
        c_hi = m_cu * _cp_nist_smooth(t_hi) * jnp.exp(spline(alpha, t_hi)) + m_ss * _cp_ss304_smooth(t_hi)
        return jnp.where(
            h_node < pref_tot[0],
            _T_EXT_MIN + (h_node - pref_tot[0]) / c_lo,
            jnp.where(h_node > pref_tot[-1], _T_EXT_MAX + (h_node - pref_tot[-1]) / c_hi, temp),
        )

    @decode_mixed.defjvp
    def _decode_mixed_jvp(primals, tangents):
        h_node, m_cu, m_ss, alpha, prefix_cu = primals
        dh_node, dm_cu, dm_ss, dalpha, dprefix_cu = tangents
        temp = decode_mixed(h_node, m_cu, m_ss, alpha, prefix_cu)
        pref_tot = m_cu * prefix_cu + m_ss * prefix_ss
        dpref_tot = dm_cu * prefix_cu + m_cu * dprefix_cu + dm_ss * prefix_ss
        tc = jnp.clip(temp, _T_EXT_MIN, _T_EXT_MAX)
        idx = _segment(t_grid_j, tc)
        lo = t_grid_j[idx]
        p_cu = partial(alpha, lo, tc)
        p_ss = partial_ss(lo, tc)
        dp_cu = jax.jvp(lambda x: partial(x, lo, tc), (alpha,), (dalpha,))[1]
        dh_params = (
            dm_cu * (prefix_cu[idx] + p_cu)
            + dm_ss * (prefix_ss[idx] + p_ss)
            + m_cu * (dprefix_cu[idx] + dp_cu)
        )
        c_eff = m_cu * _cp_nist_smooth(tc) * jnp.exp(spline(alpha, tc)) + m_ss * _cp_ss304_smooth(tc)
        dtemp_in = (dh_node - dh_params) / c_eff
        t_lo = jnp.asarray(_T_EXT_MIN)
        t_hi = jnp.asarray(_T_EXT_MAX)
        c_lo, dc_lo = jax.jvp(
            lambda mc, ms, a: mc * _cp_nist_smooth(t_lo) * jnp.exp(spline(a, t_lo)) + ms * _cp_ss304_smooth(t_lo),
            (m_cu, m_ss, alpha),
            (dm_cu, dm_ss, dalpha),
        )
        c_hi, dc_hi = jax.jvp(
            lambda mc, ms, a: mc * _cp_nist_smooth(t_hi) * jnp.exp(spline(a, t_hi)) + ms * _cp_ss304_smooth(t_hi),
            (m_cu, m_ss, alpha),
            (dm_cu, dm_ss, dalpha),
        )
        dtemp_lo = ((dh_node - dpref_tot[0]) * c_lo - (h_node - pref_tot[0]) * dc_lo) / (c_lo * c_lo)
        dtemp_hi = ((dh_node - dpref_tot[-1]) * c_hi - (h_node - pref_tot[-1]) * dc_hi) / (c_hi * c_hi)
        dtemp = jnp.where(h_node < pref_tot[0], dtemp_lo, jnp.where(h_node > pref_tot[-1], dtemp_hi, dtemp_in))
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
    gl5_x = jnp.asarray(_GL5_X)
    gl5_w = jnp.asarray(_GL5_W)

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
        for _ in range(4):
            pts = lo[..., None] + (temp - lo)[..., None] * gl5_x
            err = (temp - lo) * jnp.sum(c_heater(pts) * gl5_w, axis=-1) - target
            temp = jnp.clip(temp - err / c_heater(temp), lo, hi)
        c_lo = c_heater(jnp.asarray(_T_EXT_MIN))
        c_hi = c_heater(jnp.asarray(_T_EXT_MAX))
        return jnp.where(
            h < prefix_h[0],
            _T_EXT_MIN + (h - prefix_h[0]) / c_lo,
            jnp.where(h > prefix_h[-1], _T_EXT_MAX + (h - prefix_h[-1]) / c_hi, temp),
        )

    @decode_h.defjvp
    def _decode_h_jvp(primals, tangents):
        (h,) = primals
        (dh,) = tangents
        temp = decode_h(h)
        tc = jnp.clip(temp, _T_EXT_MIN, _T_EXT_MAX)
        return temp, dh / c_heater(tc)

    return enthalpy_h, decode_h, float(prefix_h[-1])

def _pchip_coeffs(times: np.ndarray, values_3col: np.ndarray) -> np.ndarray:
    """Precompute C1-smooth cubic PCHIP polynomial coefficients shape (N-1, 4, 3) for Horner eval."""
    n = len(times)
    coeffs = np.zeros((n - 1, 4, 3), dtype=float)
    for col in range(3):
        spl = PchipInterpolator(times, values_3col[:, col])
        # scipy PPoly.c has shape (4, N-1): c[0]*dt^3 + c[1]*dt^2 + c[2]*dt + c[3]
        coeffs[:, :, col] = spl.c.T
    return coeffs
