"""Bayes v2: smooth-gradient cryogenic calorimeter inference, preconditioned NUTS, and trust diagnostics.

Key upgrades over 4a prototype:
- C1-smooth PCHIP boundary interpolation for (T2, T_screen, T_intercept) paired with
  tight-tolerance Kvaerno5 root finding so AD vs FD gradient error drops below 1e-5
  across full 300 -> 4 K cooldowns.
- Smooth Debye/Wiedemann-Franz continuation on [2, 330] K and softplus guards remove
  hard -inf walls near T2 ~ 4 K.
- Correlated GP prior builder (Matern-1/2 / Matern-3/2 / RBF along ln T) + scalar noise
  inflation detector eta ~ LogNormal(0, sigma_eta^2).
- Two-phase MAP (damped Gauss-Newton + preconditioned L-BFGS-B), exact/hybrid Hessian
  with scale-invariant jitter ladder, Student-t Laplace-IS (PSIS Pareto k-hat), and
  Laplace-Cholesky whitened BlackJAX NUTS.
- Built-in trust suite: AD/FD check, Prior Predictive Check, Prior Sensitivity Audit,
  Residual/ACF/step-front PPC, and local Posterior SBC (Sailynoja et al. 2025).
"""

from __future__ import annotations

import csv
import math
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
from scipy.stats import norm

from . import _oed_thermal as oed
from .contracts import ContractError, _check_json
from .materials import _NIST_CATALOG, _segment
from .thermal import SIGMA, _JumpKvaerno5

jax.config.update("jax_enable_x64", True)

_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
_GL8_X, _GL8_W = (_GL8_X + 1.0) * 0.5, _GL8_W * 0.5
_T_EXT_MIN = 2.0
_T_EXT_MAX = 330.0
_H_GRID_N = 64


def _softplus_floor(x, floor: float, scale: float = 0.05):
    """Smooth C-infinity lower bound approaching max(x, floor) with transition width ``scale``."""
    return floor + scale * jax.nn.softplus((x - floor) / scale)


@lru_cache(maxsize=1)
def _nist_ofhc_coeffs():
    """Load exact C-infinity analytical NIST coefficients for OFHC RRR=100 copper."""
    coeffs = {}
    for row in csv.reader(Path(_NIST_CATALOG).read_text(encoding="utf-8").splitlines()):
        if row and row[0] == "ofhc_rrr100" and row[1] in {"cp", "k"}:
            coeffs[row[1]] = np.asarray(row[5:], dtype=np.float64)
    if set(coeffs) != {"cp", "k"}:
        raise ValueError("NIST catalog missing ofhc_rrr100 cp/k coefficients")
    return coeffs["cp"], coeffs["k"]


def _cp_nist_smooth(t_val):
    """C-infinity NIST specific heat cp(T) [J/(kg*K)] for OFHC copper on [2, 330] K."""
    c_cp = jnp.asarray(_nist_ofhc_coeffs()[0])
    lt = jnp.log10(jnp.clip(t_val, _T_EXT_MIN, _T_EXT_MAX))
    # Horner evaluation of polyval(lt, c_cp) where c_cp is ascending powers
    acc = jnp.zeros_like(lt)
    for coeff in reversed(c_cp):
        acc = acc * lt + coeff
    return jnp.power(10.0, acc)


def _k_nist_smooth(t_val):
    """C-infinity NIST thermal conductivity k(T) [W/(m*K)] for OFHC RRR=100 on [2, 330] K."""
    a, b, c, d, e, f, g, h, i = _nist_ofhc_coeffs()[1]
    tc = jnp.clip(t_val, _T_EXT_MIN, _T_EXT_MAX)
    s = jnp.sqrt(tc)
    log_k = (a + c * s + e * tc + g * tc * s + i * tc * tc) / (
        1.0 + b * s + d * tc + f * tc * s + h * tc * tc
    )
    return jnp.power(10.0, log_k)


_C0_CU_WF = 0.6228  # Wiedemann-Franz rho_273/L_0 anchored to NIST OFHC RRR=100 at 4 K [m*K^2/W]


def _k_cu_matthiessen(t_val, rrr):
    """C-infinity Matthiessen thermal conductivity k(T; RRR) [W/(m*K)] anchored to NIST ofhc_rrr100."""
    tc = jnp.clip(t_val, _T_EXT_MIN, _T_EXT_MAX)
    w100 = 1.0 / _k_nist_smooth(tc)
    w_i = _softplus_floor(w100 - _C0_CU_WF / (100.0 * tc), 1e-7, 1e-6)
    return 1.0 / (w_i + _C0_CU_WF / (rrr * tc))


def _k_diff(a, b, rrr=None):
    """C-infinity exact integral int_b^a k_Cu(T; RRR) dT via 8-point Gauss-Legendre (error < 1e-13)."""
    gl_x, gl_w = jnp.asarray(_GL8_X), jnp.asarray(_GL8_W)
    pts = b[..., None] + (a - b)[..., None] * gl_x
    k_vals = _k_nist_smooth(pts) if rrr is None else _k_cu_matthiessen(pts, rrr)
    return (a - b) * jnp.sum(k_vals * gl_w, axis=-1)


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
    """C2-smooth log-cubic cp multiplier & C-infinity NIST cp(T) enthalpy/inverse on [2, 330] K."""
    basis_np, log_knots_np = _natural_cubic_basis(knots)
    basis_j = jnp.asarray(basis_np)
    log_knots_j = jnp.asarray(log_knots_np)
    n_int = len(knots) - 1

    # 64 log-spaced anchor nodes on [2, 330] K (no 0.01 K piecewise-linear kinks!)
    t_grid_np = np.geomspace(_T_EXT_MIN, _T_EXT_MAX, _H_GRID_N + 1)
    t_grid_j = jnp.asarray(t_grid_np)
    gl_x = jnp.asarray(_GL8_X)
    gl_w = jnp.asarray(_GL8_W)
    a_np, b_np = t_grid_np[:-1], t_grid_np[1:]
    quad_pts = jnp.asarray(a_np[:, None] + (b_np - a_np)[:, None] * _GL8_X)  # (N, 8)
    quad_w_cp = jnp.asarray((b_np - a_np)[:, None] * _GL8_W) * _cp_nist_smooth(quad_pts)

    def spline(values, t):
        lt = jnp.log(jnp.maximum(t, 1.0))
        if n_int == 0:
            return jnp.broadcast_to(values[0], jnp.shape(lt))
        # Natural cubic spline is C2-smooth everywhere; linear continuation outside knot span
        coeffs = jnp.einsum("ipk,k->ip", basis_j, values)  # (n_int, 4)
        idx = jnp.clip(jnp.searchsorted(log_knots_j[1:-1], lt, side="right"), 0, n_int - 1)
        dx = lt - log_knots_j[idx]
        c = coeffs[idx]  # (..., 4)
        return ((c[..., 0] * dx + c[..., 1]) * dx + c[..., 2]) * dx + c[..., 3]

    def prefix_fn(alpha):
        cells = jnp.sum(quad_w_cp * jnp.exp(spline(alpha, quad_pts)), axis=-1)
        return jnp.concatenate((jnp.zeros(1, dtype=alpha.dtype), jnp.cumsum(cells)))

    def partial(alpha, lo, hi):
        pts = lo[..., None] + (hi - lo)[..., None] * gl_x
        return (hi - lo) * jnp.sum(_cp_nist_smooth(pts) * jnp.exp(spline(alpha, pts)) * gl_w, axis=-1)

    def enthalpy(t, alpha, prefix):
        tc = jnp.clip(t, _T_EXT_MIN, _T_EXT_MAX)
        idx = _segment(t_grid_j, tc)
        return prefix[idx] + partial(alpha, t_grid_j[idx], tc)

    @jax.custom_jvp
    def decode(h, alpha, prefix):
        idx = _segment(prefix, h)
        lo, hi = t_grid_j[idx], t_grid_j[idx + 1]
        frac = (h - prefix[idx]) / (prefix[idx + 1] - prefix[idx])
        # Smooth log-linear initial guess + 4 Newton steps -> machine precision (< 1e-14 K)
        temp = lo * jnp.power(hi / lo, jnp.clip(frac, 0.0, 1.0))
        target = h - prefix[idx]
        for _ in range(4):
            err = partial(alpha, lo, temp) - target
            cp_eff = _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp))
            temp = jnp.clip(temp - err / cp_eff, lo, hi)
        return temp

    @decode.defjvp
    def _decode_jvp(primals, tangents):
        h, alpha, prefix = primals
        dh, dalpha, dprefix = tangents
        temp = decode(h, alpha, prefix)
        idx = _segment(t_grid_j, temp)
        lo = t_grid_j[idx]
        dlocal = jax.jvp(lambda x: partial(x, lo, temp), (alpha,), (dalpha,))[1]
        cp_eff = _cp_nist_smooth(temp) * jnp.exp(spline(alpha, temp))
        return temp, (dh - dprefix[idx] - dlocal) / cp_eff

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
    # Power-law (log-log linear) extension down to _T_EXT_MIN and up to _T_EXT_MAX so PCHIP never bends wildly
    if t_arr[0] > _T_EXT_MIN:
        slope_lo = (log_c[1] - log_c[0]) / (log_t[1] - log_t[0])
        slope_lo = float(np.clip(slope_lo, 0.0, 4.0))
        lt_min = math.log(_T_EXT_MIN)
        log_t = np.r_[lt_min, log_t]
        log_c = np.r_[log_c[0] + slope_lo * (lt_min - log_t[1]), log_c]
    if t_arr[-1] < _T_EXT_MAX:
        slope_hi = (log_c[-1] - log_c[-2]) / (log_t[-1] - log_t[-2])
        slope_hi = float(np.clip(slope_hi, -1.0, 2.0))
        lt_max = math.log(_T_EXT_MAX)
        log_t = np.r_[log_t, lt_max]
        log_c = np.r_[log_c, log_c[-1] + slope_hi * (lt_max - log_t[-2])]

    spl = PchipInterpolator(log_t, log_c)
    coeffs_j = jnp.asarray(spl.c.T)  # (M-1, 4)
    log_t_j = jnp.asarray(log_t)
    n_int = len(log_t) - 1

    t_grid_np = np.geomspace(_T_EXT_MIN, _T_EXT_MAX, _H_GRID_N + 1)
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
        for _ in range(4):
            err = partial_h(lo, temp) - target
            temp = jnp.clip(temp - err / c_heater(temp), lo, hi)
        return temp

    @decode_h.defjvp
    def _decode_h_jvp(primals, tangents):
        (h,) = primals
        (dh,) = tangents
        temp = decode_h(h)
        return temp, dh / c_heater(temp)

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


def build_gp_prior_cholesky(
    knots_k: tuple[float, ...],
    *,
    alpha_sd: float = 0.05,
    beta_sd: float = 0.80,
    alpha_length_scale_lnt: float = 1.5,
    beta_length_scale_lnt: float = 1.5,
    kernel: str = "matern12",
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
    """Smooth-gradient 4-node cryogenic calorimeter ODE model with optional scalar noise inflation eta."""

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
        rtol: float = 1e-6,
        knots_k=oed.KNOTS_K,
        fit_eta: bool = True,
        fit_rrr: bool = False,
        background_unknown: bool = False,
        adjoint: str = "direct",
        max_steps: int | None = None,
        smooth_forcing: bool = True,
        heater_cp_table: tuple[np.ndarray, np.ndarray] | None = None,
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
        self.rtol = float(rtol)
        self.knots_k = tuple(map(float, knots_k))
        self.fit_eta = bool(fit_eta)
        self.fit_rrr = bool(fit_rrr)
        self.background_unknown = bool(background_unknown)
        self.smooth_forcing = bool(smooth_forcing)
        self.heater_cp_table = (
            (np.asarray(heater_cp_table[0], dtype=float), np.asarray(heater_cp_table[1], dtype=float))
            if heater_cp_table is not None
            else None
        )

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
        self._simulate = self._build(adjoint, max_steps)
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
        init_j = jnp.asarray(self.initial_k)
        k = len(self.knots_k)
        smooth_forcing = self.smooth_forcing

        # Real power step edges (> 20 mW and > 2% relative change); ignores mW Keithley ADC jitter on plateaus
        dp = np.abs(np.diff(f_arr[:, 3]))
        p_scale = np.maximum(np.abs(f_arr[:-1, 3]), np.abs(f_arr[1:, 3]))
        is_jump = dp > np.maximum(0.02, 0.02 * p_scale)
        is_jump_j = jnp.asarray(is_jump)
        jump = times[1:][is_jump]
        budget = max_steps or max(16384 if self.rtol <= 1e-8 else 8192, 32 * len(times))
        atol = max(self.rtol * 1e-2, 1e-12)
        controller = dfx.ClipStepSizeController(
            dfx.PIDController(rtol=self.rtol, atol=atol, pcoeff=0.25, icoeff=0.8),
            jump_ts=jump if jump.size else None,
        )
        rf_rtol = max(self.rtol * 0.1, 1e-9)
        rf_atol = max(atol, 1e-9)
        # Full 7x7 Newton (not frozen-Jacobian Chord) handles the 4000x cp(T) drop across 300 -> 4 K
        # cleanly in ~10x fewer steps and keeps checkpoint adjoint gradients accurate below 1e-5.
        solver = _JumpKvaerno5(
            jumps=tuple(map(float, jump)),
            root_finder=optx.Newton(rtol=rf_rtol, atol=rf_atol),
        )
        spline, prefix_fn, enthalpy, decode_cu = _enthalpy_ops(self.knots_k)
        if self.heater_cp_table is not None:
            enthalpy_h, decode_h, hi_heater = _heater_enthalpy_ops(*self.heater_cp_table)
        else:
            enthalpy_h, decode_h, hi_heater = None, None, None

        def decode(h, alpha, prefix, lo, hi):
            safe = jnp.clip(jnp.where(jnp.isfinite(h), h, lo), lo, hi)
            spec = safe[..., 1:] / assembly_j[:3]
            spec = jnp.clip(spec, prefix[0], prefix[-1])
            if decode_h is not None:
                t_heater = decode_h(safe[..., :1])
            else:
                t_heater = _T_EXT_MIN + safe[..., :1] / assembly_j[3]
            return jnp.concatenate((t_heater, decode_cu(spec, alpha, prefix)), axis=-1)

        rrr_idx = self._rrr_idx

        def rhs(t, state, args):
            (offsets_3, power_scale, alpha, beta, coef, b0, rrr, prefix, lo, hi), held = args
            j = _segment(grid_j, jnp.minimum(t, held))
            dt = t - grid_j[j]
            if smooth_forcing:
                c = pchip_j[j]  # (4, 3)
                base_3 = ((c[0] * dt + c[1]) * dt + c[2]) * dt + c[3]
            else:
                frac = dt / (grid_j[j + 1] - grid_j[j])
                base_3 = f_j[j, :3] + frac * (f_j[j + 1, :3] - f_j[j, :3])
            # Smooth lower floor at 2.0 K prevents any hard -inf wall near 4 K!
            t2 = _softplus_floor(base_3[0] + offsets_3[0], _T_EXT_MIN, 0.05)
            screen = _softplus_floor(base_3[1] + offsets_3[1], _T_EXT_MIN, 0.05)
            intercept = _softplus_floor(base_3[2] + offsets_3[2], _T_EXT_MIN, 0.05)
            # Continuous across plateau jitter, exact step discontinuity at real jump_ts edges
            p_frac = dt / (grid_j[j + 1] - grid_j[j])
            p_base = jnp.where(
                is_jump_j[j],
                f_j[j, 3],
                f_j[j, 3] + p_frac * (f_j[j + 1, 3] - f_j[j, 3]),
            )
            power = p_base * power_scale

            temp = decode(state[:4], alpha, prefix, lo, hi)
            th, top, _, bot = temp
            ghf, k_scale, eps_a, gwire = coef
            ht = ghf * (th - top)
            tm, mb = k_scale * assembly_j[4:] * _k_diff(temp[1:3], temp[2:4], rrr)
            qc = jnp.exp(spline(beta, 0.5 * (bot + t2))) * (bot - t2)
            rad = eps_a * SIGMA * (screen - top) * (screen + top) * (screen**2 + top**2)
            wire = gwire * (intercept - th)
            return jnp.stack(
                (
                    power + wire - ht,
                    ht + rad - tm,
                    tm - mb,
                    mb + b0 - qc,
                    power,
                    rad + wire + b0,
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

            prefix = prefix_fn(alpha)
            lo = jnp.r_[0.0, assembly_j[:3] * prefix[0]]
            if enthalpy_h is not None:
                hi = jnp.r_[hi_heater, assembly_j[:3] * prefix[-1]]
                h0 = jnp.r_[
                    enthalpy_h(init_j[0]),
                    assembly_j[:3] * enthalpy(init_j[1:], alpha, prefix),
                ]
            else:
                hi = jnp.r_[(_T_EXT_MAX - _T_EXT_MIN) * assembly_j[3], assembly_j[:3] * prefix[-1]]
                h0 = jnp.r_[
                    assembly_j[3] * (init_j[0] - _T_EXT_MIN),
                    assembly_j[:3] * enthalpy(init_j[1:], alpha, prefix),
                ]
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
            temp = decode(h, alpha, prefix, lo, hi).at[0].set(init_j)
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
        return run.temperatures_k[:, jnp.asarray(self.sensor_nodes)] + offsets

    def predict(self, z):
        return self._predict(self.forward(z), self.theta(z))

    def noise_params(self, theta):
        eta = jnp.exp(jnp.clip(theta[-1], -5.0, 5.0)) if self.fit_eta else jnp.asarray(1.0)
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
            terms = jax.vmap(
                lambda r, m: ar1_loglik_jax(r, jnp.asarray(self.times_s), sw, sc, tau, m),
                in_axes=(1, 1),
            )(residual, use)
            return terms.sum()

        return jax.lax.cond(valid, eval_ll, lambda _: jnp.asarray(-jnp.inf, dtype=jnp.float64), None)

    def log_posterior(self, z, observations, mask, prior_power: float = 1.0):
        ll = self.log_likelihood(z, observations, mask)
        return ll - 0.5 * prior_power * jnp.sum(z**2)

    def gn_jacobian(self, z, mask):
        """Forward-mode JVP of whitened innovations wrt z (for fast Gauss-Newton MAP warm start)."""
        theta = self.theta(z)
        sw, sc, tau = self.noise_params(theta)
        times_j = jnp.asarray(self.times_s)

        def transformed(val):
            th = self.theta(val)
            preds = self._predict(self._simulate_jvp(th), th)
            innovs = jax.vmap(
                lambda x, m: _innovations(x, times_j, sw, sc, tau, m)[0],
                in_axes=(1, 1),
            )(preds, mask)
            return innovs.ravel()

        return jax.lax.map(
            lambda basis: jax.jvp(transformed, (z,), (basis,))[1],
            jnp.eye(self.dimension, dtype=jnp.float64),
        ).T


def _scale_invariant_spd_inverse(hessian_neg_logp: np.ndarray):
    """Compute SPD inverse covariance + Cholesky factor with scale-invariant jitter ladder."""
    h = 0.5 * (hessian_neg_logp + hessian_neg_logp.T)
    diag_scale = max(float(np.median(np.abs(np.diag(h)))), 1.0)
    eigvals, eigvecs = np.linalg.eigh(h)
    min_eig = float(eigvals.min())
    max_eig = float(eigvals.max())
    jitter_used = 0.0
    if min_eig <= 1e-8 * diag_scale:
        for rel in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            shift = max(0.0, 1e-8 * diag_scale - min_eig) + rel * diag_scale
            cand = eigvals + shift
            if cand.min() > 0:
                eigvals = cand
                jitter_used = shift
                break
        else:
            eigvals = np.maximum(eigvals, 1e-3 * diag_scale)
            jitter_used = float(1e-3 * diag_scale)
    cov = (eigvecs / eigvals) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(cov)
    cond_h = float(max_eig / max(float(eigvals.min()), 1e-300))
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
        ll = jax.vmap(
            lambda r, m: ar1_loglik_jax(r, jnp.asarray(model.times_s), sw, sc, tau, m),
            in_axes=(1, 1),
        )(resid, mask_j).sum()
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
    lbfgs_maxiter: int = 70,
    newton_steps: int = 8,
    tolerance: float = 1e-4,
    prior_power: float = 1.0,
    compute_exact_hessian: bool = True,
) -> MapLaplaceV2:
    """Two-phase MAP (fast L-BFGS-B -> quadratic damped Newton polish) + exact Laplace covariance."""
    obs_j = jnp.asarray(observations, dtype=jnp.float64)
    mask_j = jnp.asarray(mask, dtype=bool)
    p_pow = float(prior_power)

    @jax.jit
    def neg_vg(z):
        val, g = jax.value_and_grad(lambda x: model.log_posterior(x, obs_j, mask_j, p_pow))(z)
        return -val, -g

    @jax.jit
    def exact_hess(z):
        return -jax.jacfwd(jax.grad(lambda x: model.log_posterior(x, obs_j, mask_j, p_pow)))(z)

    @jax.jit
    def gn_mat(z):
        jac = model.gn_jacobian(z, mask_j)
        return jac.T @ jac + p_pow * jnp.eye(model.dimension, dtype=jnp.float64)

    rng = np.random.default_rng(seed)
    candidates: list[tuple[float, np.ndarray, float, np.ndarray | None]] = []
    summaries: list[dict] = []
    bounds = [(-12.0, 12.0)] * model.dimension

    for s_idx in range(starts):
        z0 = np.zeros(model.dimension) if s_idx == 0 else rng.normal(0.0, 0.35, model.dimension)
        val, grad = map(np.asarray, neg_vg(jnp.asarray(z0)))
        val = float(val)
        if not np.isfinite(val) or not np.all(np.isfinite(grad)):
            summaries.append({"start": s_idx, "status": "infeasible_start"})
            continue

        # Phase 1: Fast L-BFGS-B in whitened prior space z (cheap value_and_grad only)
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
            options={"maxiter": lbfgs_maxiter, "gtol": tolerance * 1e-2, "ftol": 0.0, "maxls": 40},
        )
        val, z, grad, gnorm = best
        n_newton = 0
        last_h = None

        # Phase 2: Quadratic damped exact-Newton polish (handles cond(H) ~ 1e5 cleanly in 3-6 steps!)
        lam = 1e-4
        if gnorm > tolerance and compute_exact_hessian:
            for _ in range(newton_steps):
                if gnorm <= tolerance:
                    break
                h_cur = np.asarray(exact_hess(jnp.asarray(z)), dtype=float)
                if not np.all(np.isfinite(h_cur)):
                    break
                h_sym = 0.5 * (h_cur + h_cur.T)
                last_h = h_sym
                eigs, vecs = np.linalg.eigh(h_sym)
                diag_scale = max(float(np.median(np.abs(eigs))), 1.0)
                min_e = float(eigs.min())
                base_shift = max(0.0, 1e-6 * diag_scale - min_e)
                improved = False
                for _ in range(10):
                    e_reg = eigs + base_shift + lam * diag_scale
                    step = -(vecs / e_reg) @ (vecs.T @ grad)
                    step_norm = float(np.linalg.norm(step))
                    if step_norm > 2.5:
                        step *= 2.5 / step_norm
                    cand = np.clip(z + step, -12.0, 12.0)
                    v_new, g_new = map(np.asarray, neg_vg(jnp.asarray(cand)))
                    v_new = float(v_new)
                    if np.isfinite(v_new) and np.all(np.isfinite(g_new)) and (
                        v_new < val or (abs(v_new - val) <= 1e-9 and float(np.linalg.norm(g_new)) < gnorm)
                    ):
                        z, val, grad, gnorm = cand, v_new, g_new, float(np.linalg.norm(g_new))
                        lam = max(lam * 0.2, 1e-9)
                        n_newton += 1
                        improved = True
                        last_h = None
                        break
                    lam = min(lam * 10.0, 1e4)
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
                "status": "converged" if gnorm <= tolerance else str(res.message),
            }
        )

    if not candidates:
        raise ValueError("all MAP starts were infeasible")
    val_best, z_best, grad_best, gnorm_best, cached_h = min(candidates, key=lambda c: (c[0], c[3]))
    n_modes = _cluster_modes([(c[0], c[1], c[3]) for c in candidates])

    hess_src = "exact_jacfwd_grad"
    try:
        if not compute_exact_hessian:
            raise RuntimeError("exact Hessian disabled")
        h_mat = cached_h if cached_h is not None else np.asarray(exact_hess(jnp.asarray(z_best)), dtype=float)
        if not np.all(np.isfinite(h_mat)):
            raise FloatingPointError("non-finite exact Hessian")
    except (RuntimeError, FloatingPointError, ValueError, TypeError):
        h_mat = np.asarray(gn_mat(jnp.asarray(z_best)), dtype=float)
        hess_src = "gauss_newton_fallback"

    cov, chol, cond_h, min_eig, jitter_used = _scale_invariant_spd_inverse(h_mat)
    # Newton decrement sqrt(g^T H^{-1} g) measures gradient in posterior-SD units (scale-invariant!)
    newton_dec = float(math.sqrt(max(0.0, float(grad_best @ (cov @ grad_best)))))
    converged = bool(gnorm_best <= tolerance or newton_dec <= 5e-3)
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


def _psis_khat(log_weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Vehtari et al. (2024) PSIS with Zhang & Stephens (2009) empirical-Bayes GPD tail fit."""
    lw = np.asarray(log_weights, dtype=float)
    finite = np.isfinite(lw)
    n = int(np.sum(finite))
    if n == 0:
        return np.zeros_like(lw), float("inf")
    lw_shift = lw - float(np.max(lw[finite]))
    raw_w = np.where(finite, np.exp(np.clip(lw_shift, -700.0, 0.0)), 0.0)
    if n < 10:
        return raw_w / np.sum(raw_w), float("nan")

    # Sort finite log-weights ascending and extract top m tail exceedances
    finite_idx = np.flatnonzero(finite)
    order = finite_idx[np.argsort(lw_shift[finite_idx])]
    m = min(max(round(min(0.2 * n, 3.0 * math.sqrt(n))), 5), n - 1)
    tail_idx = order[-m:]
    cutoff = lw_shift[order[-m - 1]]
    delta_tail = lw_shift[tail_idx] - cutoff
    if float(np.max(delta_tail)) > 500.0:
        # Extreme log-weight range (> exp(500)) signals severely mismatched proposal (infinite variance)
        return raw_w / np.sum(raw_w), float("inf")
    x = np.exp(delta_tail) - 1.0
    if float(x[-1]) <= 1e-12:
        return raw_w / np.sum(raw_w), 0.0

    # Zhang-Stephens (2009) grid: b < 1/x_max strictly guarantees 1 - b*x > 0
    x_max = float(x[-1])
    x_q = max(float(x[math.floor(0.25 * m + 0.5)]), 1e-12)
    m_grid = 30 + int(math.sqrt(m))
    j_arr = np.arange(1, m_grid + 1, dtype=float)
    b_grid = (1.0 / x_max) + (1.0 - np.sqrt(m_grid / (j_arr - 0.5))) / (3.0 * x_q)
    # Exclude b==0 and keep strictly inside (-inf, 1/x_max)
    b_grid = b_grid[(b_grid < (1.0 - 1e-12) / x_max) & (np.abs(b_grid) > 1e-14)]

    # Exact profile MLE: xi(b) = +mean(log(1 - b*x)), sigma(b) = -xi(b)/b > 0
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
    khat = float(np.mean(np.log1p(-b_hat * x)))
    sigma_hat = -khat / b_hat if abs(b_hat) > 1e-14 else float(np.mean(x))
    # Small-sample Vehtari shrinkage toward 0.5
    khat = (m * khat + 10.0 * 0.5) / (m + 10.0)

    lw_s = lw_shift.copy()
    if np.isfinite(khat) and khat > 0 and sigma_hat > 0:
        p = (np.arange(1, m + 1) - 0.5) / m
        q_gpd = (sigma_hat / khat) * ((1.0 - p) ** (-khat) - 1.0)
        smoothed = cutoff + np.log1p(np.maximum(q_gpd, 0.0))
        lw_s[tail_idx] = np.minimum(smoothed, lw_shift[tail_idx[-1]])
    w = np.where(finite, np.exp(np.clip(lw_s - float(np.max(lw_s[finite])), -700.0, 0.0)), 0.0)
    w /= np.sum(w)
    return w, khat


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
) -> dict:
    """Importance sampling around MAP using multivariate Student-t proposal (df=7 stabilizes tails)."""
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

    eval_batch = jax.jit(
        lambda zs: jax.lax.map(lambda z: model.log_posterior(z, obs_j, mask_j, p_pow), zs)
    )
    log_p = np.asarray(eval_batch(jnp.asarray(samples)), dtype=float)
    log_w = log_p - log_q
    weights, khat = _psis_khat(log_w)
    ess = float(1.0 / np.sum(weights**2)) if np.sum(weights) > 0 else 0.0
    return {
        "samples": samples,
        "weights": weights,
        "log_weights": log_w,
        "valid_draws": int(np.sum(np.isfinite(log_p))),
        "ess": ess,
        "pareto_k": khat,
        "df": df,
    }


def _split_rank_diagnostics(samples: np.ndarray):
    """Vehtari et al. (2021) rank-normalized split-Rhat, bulk-ESS, and tail-ESS."""
    _chains, draws, dim = samples.shape
    half = draws // 2
    split = np.concatenate((samples[:, :half], samples[:, half : 2 * half]), axis=0)
    m, n = split.shape[:2]

    def rhat_and_ess(arr):
        mean_c = arr.mean(axis=1)
        var_c = arr.var(axis=1, ddof=1)
        w = var_c.mean(axis=0)
        b = n * mean_c.var(axis=0, ddof=1)
        var_hat = ((n - 1) / n) * w + b / n
        rhat = np.sqrt(np.divide(var_hat, w, out=np.ones(dim), where=w > 0))
        # Geyer initial positive sequence ESS
        centered = arr - mean_c[:, None, :]
        fft_len = 1 << (2 * n - 1).bit_length()
        spec = np.fft.rfft(centered, n=fft_len, axis=1)
        acov = np.fft.irfft(spec * np.conj(spec), n=fft_len, axis=1)[:, :n, :] / n
        mean_acov = acov.mean(axis=0)
        ess = np.full(dim, float(m * n))
        for j in range(dim):
            if var_hat[j] <= 0:
                continue
            rho = 1.0 - (w[j] - mean_acov[:, j]) / var_hat[j]
            tau = -1.0
            for t in range(0, n - 1, 2):
                pair = rho[t] + rho[t + 1]
                if pair <= 0:
                    break
                tau += 2.0 * pair
            ess[j] = min(float(m * n), float(m * n / max(tau, 1.0)))
        return rhat, ess

    flat = split.reshape(m * n, dim)
    order = np.argsort(flat, axis=0)
    ranks = np.empty_like(order, dtype=float)
    ranks[order, np.arange(dim)] = np.arange(1, m * n + 1)[:, None]
    z_rank = norm.ppf((ranks - 0.375) / (m * n + 0.25)).reshape(m, n, dim)
    r_bulk, ess_bulk = rhat_and_ess(z_rank)

    folded = np.abs(split - np.median(flat, axis=0))
    flat_f = folded.reshape(m * n, dim)
    order_f = np.argsort(flat_f, axis=0)
    ranks_f = np.empty_like(order_f, dtype=float)
    ranks_f[order_f, np.arange(dim)] = np.arange(1, m * n + 1)[:, None]
    z_fold = norm.ppf((ranks_f - 0.375) / (m * n + 0.25)).reshape(m, n, dim)
    r_tail, ess_tail = rhat_and_ess(z_fold)
    return np.maximum(r_bulk, r_tail), ess_bulk, ess_tail


def sample_preconditioned_nuts(
    model: BayesV2Model,
    fit: MapLaplaceV2,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    seed: int = 0,
    chains: int = 4,
    warmup: int = 150,
    draws: int = 250,
    max_depth: int = 6,
    target_accept: float = 0.85,
    prior_power: float = 1.0,
) -> dict:
    """BlackJAX NUTS in Laplace-Cholesky whitened coordinates u: z = z_MAP + L u.

    Running chains sequentially via compiled single-chain scan avoids vmap lockstep
    overhead over adaptive Diffrax while-loops.
    """
    import blackjax

    z_map = jnp.asarray(fit.position, dtype=jnp.float64)
    l_chol = jnp.asarray(fit.cholesky, dtype=jnp.float64)
    obs_j = jnp.asarray(observations, dtype=jnp.float64)
    mask_j = jnp.asarray(mask, dtype=bool)
    p_pow = float(prior_power)

    def log_density_u(u):
        return model.log_posterior(z_map + l_chol @ u, obs_j, mask_j, p_pow)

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
        u0 = jnp.asarray(rng.normal(0.0, 0.2, model.dimension), dtype=jnp.float64)
        pos, div, ene, acc, stp = map(np.asarray, run_one_chain(chain_keys[c], u0))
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
    return {
        "samples": z_arr,
        "samples_flat": z_arr.reshape(-1, model.dimension),
        "rhat": rhat,
        "max_rhat": float(np.nanmax(rhat)),
        "min_ess_bulk": float(np.nanmin(ess_bulk)),
        "min_ess_tail": float(np.nanmin(ess_tail)),
        "ess_bulk": ess_bulk,
        "ess_tail": ess_tail,
        "divergences": int(np.sum(div_arr)),
        "ebfmi": ebfmi,
        "min_ebfmi": float(np.nanmin(ebfmi)),
        "mean_accept": float(np.mean(acc_arr)),
        "mean_leapfrog_steps": float(np.mean(stp_arr)),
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
    """Power-scaling prior sensitivity (Kallioinen et al. 2024): p(z)^gamma for gamma in powers.

    gamma=0.25 doubles prior SD; gamma=4.0 halves prior SD. Measures shift in median q_c - B
    relative to nominal 90% posterior width.
    """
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
        w = is_res["weights"]
        # Weighted quantiles per window
        med = np.zeros(comb.shape[1])
        q05 = np.zeros(comb.shape[1])
        q95 = np.zeros(comb.shape[1])
        for m in range(comb.shape[1]):
            order = np.argsort(comb[:, m])
            cw = np.cumsum(w[order])
            med[m] = float(np.interp(0.50, cw, comb[order, m]))
            q05[m] = float(np.interp(0.05, cw, comb[order, m]))
            q95[m] = float(np.interp(0.95, cw, comb[order, m]))
        results[str(gamma)] = {
            "gamma": gamma,
            "map_converged": fit.converged,
            "gradient_norm": fit.gradient_norm,
            "pareto_k": is_res["pareto_k"],
            "ess": is_res["ess"],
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


def residual_and_ppc_diagnostics(
    model: BayesV2Model,
    z_draws: np.ndarray,
    observations: np.ndarray,
    mask: np.ndarray,
    *,
    max_lag: int = 8,
    front_half_window_s: float = 30.0,
) -> dict:
    """Standardized residual diagnostics: ACF(1..max_lag), step-front vs quiet RMSE, and eta posterior."""
    z_med = np.median(z_draws, axis=0)
    theta_med = np.asarray(model.theta(jnp.asarray(z_med)), dtype=float)
    pred_med = np.asarray(model.predict(jnp.asarray(z_med)), dtype=float)
    obs = np.asarray(observations, dtype=float)
    use = np.asarray(mask, dtype=bool)
    sw, sc, tau = map(float, model.noise_params(jnp.asarray(theta_med)))
    resid = np.where(use, obs - pred_med, 0.0)

    # Compute exact Kalman whitened innovations per sensor
    std_innovs = []
    acfs = []
    for col in range(obs.shape[1]):
        si, _ = _innovations(
            jnp.asarray(resid[:, col]),
            jnp.asarray(model.times_s),
            sw,
            sc,
            tau,
            jnp.asarray(use[:, col]),
        )
        si_np = np.asarray(si, dtype=float)[use[:, col]]
        std_innovs.append(si_np)
        c_acf = []
        if si_np.size > max_lag + 2:
            x = si_np - si_np.mean()
            denom = float(x @ x)
            for lag in range(1, max_lag + 1):
                c_acf.append(float((x[:-lag] @ x[lag:]) / denom) if denom > 0 else 0.0)
        acfs.append(c_acf)

    # Separate power-step fronts from quiet regions
    jumps = model.times_s[1:][np.diff(model.forcing[:, 3]) != 0]
    near_front = np.zeros(len(model.times_s), dtype=bool)
    for jt in jumps:
        near_front |= np.abs(model.times_s - jt) <= front_half_window_s
    r_front = resid[near_front & use.any(axis=1)]
    r_quiet = resid[(~near_front) & use.any(axis=1)]

    eta_summary = None
    if model.fit_eta:
        thetas = np.asarray([np.asarray(model.theta(jnp.asarray(z))) for z in z_draws])
        etas = np.exp(thetas[:, -1])
        eta_summary = {
            "median": float(np.median(etas)),
            "q05": float(np.quantile(etas, 0.05)),
            "q95": float(np.quantile(etas, 0.95)),
        }

    all_si = np.concatenate(std_innovs) if std_innovs else np.empty(0)
    return {
        "raw_rmse_K": float(np.sqrt(np.mean(resid[use] ** 2))) if use.any() else float("nan"),
        "front_rmse_K": float(np.sqrt(np.mean(r_front**2))) if r_front.size else float("nan"),
        "quiet_rmse_K": float(np.sqrt(np.mean(r_quiet**2))) if r_quiet.size else float("nan"),
        "whitened_innov_sd": float(np.std(all_si)) if all_si.size else float("nan"),
        "whitened_acf_by_sensor": acfs,
        "max_abs_acf_lag1": float(max((abs(a[0]) for a in acfs if a), default=0.0)),
        "eta_posterior": eta_summary,
    }


def _simulate_ar1_obs(model: BayesV2Model, z: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw synthetic observation y ~ p(y | z) using exact continuous-time OU + white noise."""
    theta = np.asarray(model.theta(jnp.asarray(z)), dtype=float)
    pred = np.asarray(model.predict(jnp.asarray(z)), dtype=float)
    sw, sc, tau = map(float, model.noise_params(jnp.asarray(theta)))
    n_t, n_s = pred.shape
    dt = np.diff(model.times_s)
    phi = np.exp(-dt / tau)
    y = np.full_like(pred, np.nan)
    for col in range(n_s):
        corr = np.zeros(n_t)
        if sc > 0:
            corr[0] = rng.normal(0.0, sc)
            for i in range(1, n_t):
                corr[i] = phi[i - 1] * corr[i - 1] + rng.normal(0.0, sc * math.sqrt(max(1.0 - phi[i - 1] ** 2, 0.0)))
        white = rng.normal(0.0, sw, n_t) if sw > 0 else 0.0
        obs_col = pred[:, col] + corr + white
        y[:, col] = np.where(mask[:, col], obs_col, np.nan)
    return y


def posterior_sbc(
    model: BayesV2Model,
    posterior_z_draws: np.ndarray,
    mask: np.ndarray,
    *,
    n_reps: int = 32,
    is_draws: int = 256,
    seed: int = 0,
) -> dict:
    """Local Posterior SBC (Sailynoja et al. 2025) around observed data y_obs.

    Draws z* from posterior_z_draws, simulates y* ~ p(y | z*), fits Laplace-Student-t-IS
    posterior on y*, and checks rank calibration & 90% coverage for parameters,
    window target q_c - B, and joint log-likelihood log p(y* | z*).
    """
    rng = np.random.default_rng(seed)
    idx_pick = rng.choice(len(posterior_z_draws), size=n_reps, replace=len(posterior_z_draws) < n_reps)
    ranks_param = []
    ranks_ll = []
    cov90_comb = []
    widths90_comb = []
    khats = []
    converged = 0

    for rep, pi in enumerate(idx_pick):
        z_star = np.asarray(posterior_z_draws[pi], dtype=float)
        y_star = _simulate_ar1_obs(model, z_star, mask, rng)
        fit = fit_map_laplace_v2(model, y_star, mask, seed=seed + rep, starts=1, lbfgs_maxiter=50, newton_steps=6)
        if fit.converged:
            converged += 1
        is_res = laplace_student_t_is(model, fit, y_star, mask, draws=is_draws, seed=seed + 1000 + rep)
        khats.append(is_res["pareto_k"])
        w = is_res["weights"]
        # Weighted rank of z_star in IS posterior
        r_vec = np.array([float(np.sum(w[is_res["samples"][:, d] < z_star[d]])) for d in range(model.dimension)])
        ranks_param.append(r_vec)

        # Target q_c - B coverage
        t_star = np.asarray(model.targets(jnp.asarray(z_star)), dtype=float)[:, 1]
        t_post = evaluate_targets_batch(model, is_res["samples"])[:, :, 1]
        for m in range(t_star.size):
            order = np.argsort(t_post[:, m])
            cw = np.cumsum(w[order])
            q05 = float(np.interp(0.05, cw, t_post[order, m]))
            q95 = float(np.interp(0.95, cw, t_post[order, m]))
            cov90_comb.append(q05 <= t_star[m] <= q95)
            widths90_comb.append(q95 - q05)

        # Modrak et al. (2023) joint log-likelihood test quantity
        obs_j, mask_j = jnp.asarray(y_star), jnp.asarray(mask, dtype=bool)
        ll_star = float(model.log_likelihood(jnp.asarray(z_star), obs_j, mask_j))
        ll_fn = jax.jit(
            lambda zs, o=obs_j, m=mask_j: jax.lax.map(lambda z: model.log_likelihood(z, o, m), zs)
        )
        ll_post = np.asarray(ll_fn(jnp.asarray(is_res["samples"])), dtype=float)
        ranks_ll.append(float(np.sum(w[ll_post < ll_star])))

    ranks_param_arr = np.asarray(ranks_param, dtype=float)
    ranks_ll_arr = np.asarray(ranks_ll, dtype=float)
    # 90% central interval coverage of parameters: rank in [0.05, 0.95]
    param_cov90 = np.mean((ranks_param_arr >= 0.05) & (ranks_param_arr <= 0.95), axis=0)
    return {
        "n_reps": n_reps,
        "map_converged_reps": converged,
        "median_pareto_k": float(np.nanmedian(khats)),
        "max_pareto_k": float(np.nanmax(khats)),
        "comb_cov90": float(np.mean(cov90_comb)),
        "comb_mean_width90_W": float(np.mean(widths90_comb)),
        "param_cov90_mean": float(np.mean(param_cov90)),
        "param_cov90_by_name": {
            name: float(val) for name, val in zip(model.parameter_names, param_cov90, strict=True)
        },
        "ranks_param": ranks_param_arr.tolist(),
        "ranks_loglik": ranks_ll_arr.tolist(),
        "loglik_cov90": float(np.mean((ranks_ll_arr >= 0.05) & (ranks_ll_arr <= 0.95))),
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
    branch_series: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    a_s: float,
    b_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate exact high-rate cumulative electrical energy E_h(t) and locate sharp step edges on [a_s, b_s]."""
    grid_parts = [np.array([a_s, b_s], dtype=float)]
    for vt, _, it, _, _ in branch_series:
        mv = (vt >= a_s) & (vt <= b_s)
        mi = (it >= a_s) & (it <= b_s)
        if np.any(mv):
            grid_parts.append(vt[mv])
        if np.any(mi):
            grid_parts.append(it[mi])
    t_u = np.unique(np.concatenate(grid_parts))

    p_total = np.zeros_like(t_u)
    for vt, vy, it, iy, sign in branch_series:
        v_u = np.interp(t_u, vt, vy)
        i_u = np.interp(t_u, it, iy)
        p_br = sign * v_u * i_u
        # Zero-clamp tiny OFF ADC noise (< 0.1 mW), fail closed on real negative power
        p_br = np.where((p_br < 0.0) & (p_br >= -1e-4), 0.0, p_br)
        if np.any(p_br < -1e-4):
            raise ContractError("negative dissipative heater power detected in journal")
        p_total += np.where(p_br < 1e-4, 0.0, p_br)

    dt = np.diff(t_u)
    e_cum = np.r_[0.0, np.cumsum(0.5 * (p_total[:-1] + p_total[1:]) * dt)]

    # Detect real power step transitions and coalesce staggered V/I edges within 3.0 s
    dp = np.abs(np.diff(p_total))
    p_ref = np.maximum(np.abs(p_total[:-1]), np.abs(p_total[1:]))
    edge_idx = np.where(dp > np.maximum(0.05, 0.05 * p_ref))[0]
    step_times: list[float] = []
    if edge_idx.size:
        cluster = [edge_idx[0]]
        for idx in edge_idx[1:]:
            if t_u[idx + 1] - t_u[cluster[-1] + 1] <= 3.0:
                cluster.append(idx)
            else:
                # Place step timestamp at start of jump cluster (or midpoint for staggered V/I)
                t_edge = float(0.5 * (t_u[cluster[0]] + t_u[cluster[-1] + 1]))
                if a_s + 1e-3 < t_edge < b_s - 1e-3:
                    step_times.append(t_edge)
                cluster = [idx]
        t_edge = float(0.5 * (t_u[cluster[0]] + t_u[cluster[-1] + 1]))
        if a_s + 1e-3 < t_edge < b_s - 1e-3:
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
    rtol: float = 1e-6,
    fit_eta: bool = True,
    fit_rrr: bool = True,
    alpha_sd: float = 0.04,
    beta_sd: float = 0.90,
    gp_kernel: str = "matern12",
    gp_length_scale_lnt: float = 1.5,
) -> tuple[BayesV2Model, np.ndarray, np.ndarray, dict]:
    """Build a BayesV2Model directly from public journal v1 + passport v1 (C1 or 4-node schema).

    Strictly rejects any truth/private fields and keeps ``Tf_check`` completely out of
    the likelihood observations (never leaked into inference).
    """
    _check_json(journal, public=True)
    _check_json(passport, public=True)
    if passport.get("boundary") != "object_to_stage2":
        raise ContractError("BayesV2 requires boundary == object_to_stage2")

    parts = {p["id"]: p for p in passport["parts"]}
    if {"cu_hot_zone", "cu_mid_zone", "cu_tail_zone"} <= parts.keys():
        m_top = parts["cu_hot_zone"].get("mass_kg")
        m_mid = parts["cu_mid_zone"].get("mass_kg")
        m_bot = parts["cu_tail_zone"].get("mass_kg")
        if None in (m_top, m_mid, m_bot):
            raise ContractError("unknown_object_mass in C1 copper zones")
        m_top, m_mid, m_bot = float(m_top), float(m_mid), float(m_bot)
        if "ss_fasteners" in parts and parts["ss_fasteners"].get("mass_kg") is not None:
            # Assign fastener thermal mass credit to the copper zone matching its declared temperature channel
            ss_credit = 0.5 * float(parts["ss_fasteners"]["mass_kg"])
            ss_ch = parts["ss_fasteners"].get("temperature_channel")
            if ss_ch == parts["cu_hot_zone"].get("temperature_channel"):
                m_top += ss_credit
            elif ss_ch == parts["cu_mid_zone"].get("temperature_channel"):
                m_mid += ss_credit
            else:
                m_bot += ss_credit
        heater_part = parts.get("heaters_body")
        if heater_part is None:
            raise ContractError("C1 passport missing heaters_body")
        # Copper thermometer zones take priority over heaters_body when both share Tf_hot
        node_channel_candidates = [
            (1, parts["cu_hot_zone"]["temperature_channel"]),
            (2, parts["cu_mid_zone"]["temperature_channel"]),
            (3, parts["cu_tail_zone"]["temperature_channel"]),
            (0, heater_part.get("temperature_channel")),
        ]
    elif {"heater", "cu_top", "cu_mid", "cu_bot"} <= parts.keys():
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

    tmap = passport["temperatures"]
    t2_t, t2_y = _channel_series(journal, tmap["T2"])
    if t2_t.size < 2:
        raise ContractError(f"insufficient T2 data on channel {tmap['T2']}")
    t1_t, t1_y = _channel_series(journal, tmap["T1"])
    scr_list = tmap.get("screens", [])
    scr_t, scr_y = _channel_series(journal, scr_list[0]) if scr_list else (t1_t, t1_y)

    # Collect electrical branches
    branch_series = []
    for br in passport["branches"]:
        vt, vy = _channel_series(journal, br["voltage_channel"])
        it, iy = _channel_series(journal, br["current_channel"])
        if vt.size < 2 or it.size < 2:
            raise ContractError(f"insufficient electrical data for branch {br['id']}")
        branch_series.append((vt, vy, it, iy, float(br["current_sign"])))

    t_lo = max(
        float(passport["start_s"]),
        float(t2_t[0]),
        *(float(s[0][0]) for s in branch_series),
        *(float(s[2][0]) for s in branch_series),
    )
    t_hi = min(
        float(passport["end_s"]),
        float(t2_t[-1]),
        *(float(s[0][-1]) for s in branch_series),
        *(float(s[2][-1]) for s in branch_series),
    )
    a_s = t_lo if start_s is None else max(t_lo, float(start_s))
    b_s = t_hi if end_s is None else min(t_hi, float(end_s))
    if b_s <= a_s + max(window_lengths_s):
        raise ContractError(f"interval [{a_s}, {b_s}] too short for requested window lengths {window_lengths_s}")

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

    t_u, e_cum, step_times = _branch_energy_and_steps(branch_series, a_s, b_s)

    base_grid = np.arange(a_s, b_s, grid_step_s, dtype=float)
    times = np.unique(np.r_[base_grid, b_s, windows_arr.ravel(), step_times])
    # Ensure strictly increasing with minimum separation >= 1e-3 s (preserving window endpoints)
    keep = np.r_[True, np.diff(times) >= 1e-3]
    # Never drop an exact window endpoint
    win_set = set(windows_arr.ravel().tolist())
    for i in range(1, len(times)):
        if not keep[i] and float(times[i]) in win_set:
            keep[i] = True
            keep[i - 1] = False
    times = times[keep]

    t2_g = np.interp(times, t2_t, t2_y)
    t1_g = np.interp(times, t1_t, t1_y) if t1_t.size >= 2 else t2_g.copy()
    tscr_g = np.interp(times, scr_t, scr_y) if scr_t.size >= 2 else t1_g.copy()

    # Exact energy-conserving interval-averaged heater power on [times[j], times[j+1]]
    e_at_grid = np.interp(times, t_u, e_cum)
    p_intervals = np.diff(e_at_grid) / np.diff(times)
    p_intervals = np.where(p_intervals < 1e-4, 0.0, p_intervals)
    power_g = np.r_[p_intervals, p_intervals[-1]]

    forcing = np.column_stack((t2_g, tscr_g, t1_g, power_g))

    # Sample object sensor observations onto grid (nearest good sample within grid_step_s / 2)
    y_obs = np.full((len(times), len(sensor_names)), np.nan, dtype=float)
    for col, name in enumerate(sensor_names):
        st, sy = _channel_series(journal, name)
        idx_r = np.clip(np.searchsorted(st, times), 0, len(st) - 1)
        idx_l = np.maximum(0, idx_r - 1)
        dl = np.abs(times - st[idx_l])
        dr = np.abs(st[idx_r] - times)
        nearest = np.where(dl <= dr, idx_l, idx_r)
        dist = np.minimum(dl, dr)
        ok_s = dist <= max(0.5 * grid_step_s, 2.5)
        y_obs[ok_s, col] = sy[nearest[ok_s]]

    # Initial temperatures from t = a_s observations (fall back to T2(a_s))
    t0_obs = [float(y_obs[0, i]) if np.isfinite(y_obs[0, i]) else float(t2_g[0]) for i in range(len(sensor_names))]
    t0_mean = float(np.mean(t0_obs))
    initial_k = np.full(4, t0_mean, dtype=float)
    for idx_pos, node_idx in enumerate(sensor_nodes):
        if np.isfinite(y_obs[0, idx_pos]):
            initial_k[node_idx] = float(y_obs[0, idx_pos])
    if 0 not in sensor_nodes:
        initial_k[0] = initial_k[1]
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
        0.50,
        0.50,
        0.05,
        0.005,
        *([0.03] * len(sensor_nodes)),
        *([0.90] if fit_rrr else []),
        *([0.30] if fit_eta else []),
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
        smooth_forcing=True,
        heater_cp_table=heater_cp_table,
    )
    meta = {
        "run_id": journal["run_id"],
        "sensor_nodes": sensor_nodes,
        "sensor_names": sensor_names,
        "assembly_si": assembly.tolist(),
        "heater_nonlinear_cp": heater_cp_table is not None,
        "fit_rrr": fit_rrr,
        "interval_s": [a_s, b_s],
        "n_windows": len(windows_arr),
    }
    return model, y_obs, mask, meta
