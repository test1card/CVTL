"""MAP/Laplace estimation, PSIS importance sampling, weighted quantiles, and preconditioned NUTS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, rankdata

from .model import BayesV2Model
from .observation import correlated_ar1_loglik_jax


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
    lbfgs_maxiter: int = 120,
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

        # Phase 1: L-BFGS-B in whitened prior space z (tight ftol=1e-14 + clean restart if line search stalls)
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
            options={"maxiter": lbfgs_maxiter, "gtol": tolerance * 1e-2, "ftol": 1e-14, "maxcor": 30, "maxls": 40},
        )
        total_lbfgs_iter = int(res.nit)
        # If L-BFGS-B terminated early (e.g. poisoned curvature after an infeasible trial) with gradient still
        # above tolerance, restart once from the best feasible point with fresh inverse-Hessian memory.
        rem_iter = lbfgs_maxiter - total_lbfgs_iter
        if best[3] > tolerance and rem_iter >= 10:
            prev_best_val = best[0]
            res_re = minimize(
                obj,
                best[1].copy(),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": rem_iter, "gtol": tolerance * 1e-2, "ftol": 1e-14, "maxcor": 30, "maxls": 40},
            )
            total_lbfgs_iter += int(res_re.nit)
            if best[0] <= prev_best_val:
                res = res_re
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
                h_is_exact = bool(np.all(np.isfinite(h_cur)))
                if not h_is_exact:
                    h_cur = np.asarray(gn_mat(jnp.asarray(z)), dtype=float)
                    if not np.all(np.isfinite(h_cur)):
                        break
                h_sym = 0.5 * (h_cur + h_cur.T)
                last_h = None
                eigs, vecs = np.linalg.eigh(h_sym)
                e_pos = np.maximum(eigs, eig_floor)
                proj_g = vecs.T @ grad
                nd_cur = float(math.sqrt(max(0.0, float(np.sum((proj_g**2) / e_pos)))))
                if h_is_exact and float(eigs.min()) > 0.0 and nd_cur <= newton_dec_tol:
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
                "lbfgs_iter": total_lbfgs_iter,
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
    draws: int = 2048,
    df: float = 7.0,
    seed: int = 0,
    prior_power: float = 1.0,
    extra_observations: tuple[np.ndarray, np.ndarray] | None = None,
    khat_limit: float | None = None,
    min_ess: float | None = None,
    fail_on_invalid: bool = False,
) -> dict:
    """Importance sampling around MAP using multivariate Student-t proposal with fail-closed validity gate.

    Defaults to ``draws=2048`` because 22D Student-t Laplace IS typically has weight concentration
    ``CV_w^2 ~ 3`` and needs ``>= 2048`` draws to reliably pass the strict fail-closed ESS gate
    (``min(200.0, 0.25 * draws)``, i.e. ``>= 128.0`` at 512 draws and ``>= 200.0`` at 2048 draws)
    and Vehtari's (2024) finite-sample Pareto-k threshold ``min(0.7, 1 - 1/log10(draws))``.
    """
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
    if khat_limit is not None and not math.isfinite(float(khat_limit)):
        raise ValueError("khat_limit must be finite when provided")
    if min_ess is not None and not math.isfinite(float(min_ess)):
        raise ValueError("min_ess must be finite when provided")
    ess_req = float(min(200.0, 0.25 * draws)) if min_ess is None else float(min_ess)
    vehtari_lim = vehtari_khat_threshold(draws)
    eff_khat_limit = vehtari_lim if khat_limit is None else float(khat_limit)
    invalid_reasons: list[str] = []
    if not fit.converged:
        invalid_reasons.append(f"map_not_converged(nd={fit.newton_decrement:.4g})")
    if not np.isfinite(khat) or khat > eff_khat_limit:
        invalid_reasons.append(f"pareto_k_exceeds_{eff_khat_limit:.4g}({khat:.3f})")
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
        "khat_threshold": float(eff_khat_limit),
        "khat_limit_used": float(eff_khat_limit),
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

    nuts_seed = int(seed)
    init_rng_seed = nuts_seed + 17
    key = jax.random.key(nuts_seed)
    chain_keys = jax.random.split(key, chains)
    rng = np.random.default_rng(init_rng_seed)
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
        "effective_settings": {
            "chains": int(chains),
            "warmup": int(warmup),
            "samples": int(draws),
            "max_depth": int(max_depth),
            "target_accept": float(target_accept),
            "prior_power": float(p_pow),
            "init_scale": float(init_scale),
            "seed": nuts_seed,
            "init_rng_seed": init_rng_seed,
            "mass_matrix": "diagonal_laplace_preconditioned",
            "initial_step_size": 0.6,
            "adaptation": "blackjax.window_adaptation",
        },
    }
