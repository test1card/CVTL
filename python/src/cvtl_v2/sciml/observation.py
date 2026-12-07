"""Continuous-time correlated OU + white Kalman observation model and synthetic noise generator."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .model import BayesV2Model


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
