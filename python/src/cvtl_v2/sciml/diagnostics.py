"""MCMC split-rank diagnostics, prior predictive checks, PPC, SBC, and suitability decisions."""

from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from .inference import (
    fit_map_laplace_v2,
    laplace_student_t_is,
    systematic_resample,
    vehtari_khat_threshold,
    weighted_quantiles,
)
from .model import BayesV2Model, evaluate_targets_batch
from .observation import _innovations, _simulate_ar1_obs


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
    is_draws: int = 2048,
    seed: int = 0,
) -> dict:
    """Power-scaling prior sensitivity (Kallioinen et al. 2024): p(z)^gamma for gamma in powers.

    Defaults to ``is_draws=2048`` because 22D Student-t Laplace importance sampling typically
    needs at least 2048 draws to clear the strict fail-closed ``ESS >= 128`` gate.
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
        qs = weighted_quantiles(comb, is_res["weights"], (0.05, 0.50, 0.95))
        q05, med, q95 = qs[0], qs[1], qs[2]
        results[str(gamma)] = {
            "gamma": gamma,
            "map_converged": fit.converged,
            "gradient_norm": fit.gradient_norm,
            "newton_decrement": fit.newton_decrement,
            "pareto_k": is_res["pareto_k"],
            "khat_threshold": float(
                is_res.get("khat_threshold", is_res.get("vehtari_khat_limit", vehtari_khat_threshold(is_draws)))
            ),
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
        if si_np.size >= 3:
            x = si_np - si_np.mean()
            denom = float(x @ x)
            n_lags = min(max_lag, int(si_np.size) - 2)
            for lag in range(1, n_lags + 1):
                c_acf.append(float((x[:-lag] @ x[lag:]) / denom) if denom > 0.0 else float("nan"))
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
        "max_abs_acf_lag1": (
            float("nan")
            if not any(a for a in acfs)
            or any(not math.isfinite(a[0]) for a in acfs if a)
            else float(max(abs(a[0]) for a in acfs if a))
        ),
        "residual_channel_corr": corr_mat.tolist(),
        "residual_channel_pair_counts": pair_counts.tolist(),
        "max_offdiag_channel_corr": max_offdiag_corr,
        "ppc_rmse_p_value": ppc_rmse_p,
        "eta_posterior": eta_summary,
    }

def _ecdf_and_randomized_pit(
    values: np.ndarray,
    target: float,
    weights: np.ndarray,
    pit_rng: np.random.Generator,
) -> tuple[float, float]:
    """Compute strict lower ECDF ``sum(w[v < target])`` and seeded randomized PIT under ties."""
    less = float(np.sum(weights[values < target]))
    tie_mass = float(np.sum(weights[values == target]))
    u_tie = float(pit_rng.uniform(0.0, 1.0))
    pit = less + u_tie * tie_mass if tie_mass > 0.0 else less
    return less, min(max(pit, 0.0), 1.0)


def posterior_sbc(
    model: BayesV2Model,
    posterior_z_draws: np.ndarray,
    mask: np.ndarray,
    *,
    observations_obs: np.ndarray | None = None,
    posterior_weights: np.ndarray | None = None,
    n_reps: int = 32,
    is_draws: int = 2048,
    starts: int = 2,
    lbfgs_maxiter: int = 70,
    newton_steps: int = 8,
    seed: int = 0,
) -> dict:
    """Local Posterior SBC conditioning around observed data y_obs (Sailynoja et al. 2025 target).

    Draws z* ~ p(z | y_obs), simulates y* ~ p(y | z*), and fits the JOINT target
    p(z | y_obs, y*) proportional to p(z) p(y_obs | z) p(y* | z) when ``observations_obs``
    is supplied (the exact Local Posterior SBC conditioning target; ``mode`` names this
    target rather than guaranteeing exact finite-sample rank uniformity of the IS estimator).

    Important statistical distinction:
    - ``ranks_param``, ``ranks_z``, ``ranks_loglik``, and ``weighted_ecdf_log_prior`` are
      **importance-weighted empirical CDFs** ``sum_s w_s * 1[f(z_s) < f(z*)]`` in ``[0, 1]``
      evaluated over a finite Student-t Laplace IS pool, NOT exact finite-sample Talts et al.
      (2018) discrete integer ranks on ``{0, ..., L}`` (unequal IS weights are not exchangeable
      exact posterior draws, and strict ``<`` yields the lower CDF under ties).
    - ``randomized_pit_*`` adds seeded uniform tie-breaking ``u * sum_s w_s * 1[f(z_s) = f(z*)]``
      using ``seed + 50000 + rep`` so point masses can be checked separately from strict lower CDFs.
    - ``comb_cov90`` checks closed weighted quantile interval coverage ``q05 <= target <= q95``,
      distinct from central ECDF band coverage ``0.05 <= F <= 0.95``.
    - ``weighted_ecdf_log_prior`` evaluates ``model.log_prior(z)`` as a scalar test quantity
      in the whitened Gaussian ``z`` measure (omitting normalization constants and physical
      transform Jacobians ``-log|det A|`` or ``-log x``).
    - Physical parameter ECDFs (``ranks_param``, ``param_cov90_mean``, ``param_cov90_by_name``)
      are computed in physical coordinates ``theta = model.theta(z)`` because non-diagonal GP
      prior Cholesky factors ``L`` do not preserve marginal quantiles.
    - Non-computable replicates (e.g. MAP exceptions or collapsed all-zero IS weights) are recorded
      in ``replicate_status`` with explicit denominators and are never treated as coverage misses.
    - ``valid_only`` is conditional on IS passing the PSIS/ESS validity gate; calibration claims
      must always report all replicates via ``denominators``.
    Defaults to ``is_draws=2048`` so 22D Student-t Laplace IS clears the strict ``ESS >= 128`` gate.
    """
    if n_reps < 0:
        raise ValueError(f"n_reps must be non-negative, got {n_reps}")
    rng = np.random.default_rng(seed)
    z_pool = np.asarray(posterior_z_draws, dtype=float)
    if n_reps == 0:
        z_stars = np.empty((0, z_pool.shape[1] if z_pool.ndim == 2 else model.dimension), dtype=float)
    elif posterior_weights is not None:
        z_stars = systematic_resample(z_pool, np.asarray(posterior_weights, dtype=float), n_reps, rng)
    else:
        idx_pick = rng.choice(len(z_pool), size=n_reps, replace=len(z_pool) < n_reps)
        z_stars = z_pool[idx_pick]
    if observations_obs is None:
        warnings.warn(
            "posterior_sbc called without observations_obs; conditioning on y_obs is required to target "
            "the Sailynoja (2025) joint posterior p(z | y_obs, y*), though finite-sample Student-t IS "
            "weights still do not guarantee exact discrete Talts rank uniformity",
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

    @jax.jit
    def _batch_theta(zs):
        return jax.vmap(model.theta)(zs)

    def _log_prior_fn(z):
        if hasattr(model, "log_prior"):
            return model.log_prior(z)
        return -0.5 * jnp.sum(z**2)

    @jax.jit
    def _batch_log_prior(zs):
        return jax.lax.map(_log_prior_fn, zs)

    @jax.jit
    def _single_log_prior(z):
        return _log_prior_fn(z)

    ranks_param = []
    ranks_z = []
    ranks_ll = []
    ecdf_lp = []
    pit_param = []
    pit_z = []
    pit_ll = []
    pit_lp = []
    cov90_comb_by_rep: list[list[bool]] = []
    widths90_comb_by_rep: list[list[float]] = []
    khats: list[float] = []
    replicate_status: list[dict] = []
    computable_valid_mask: list[bool] = []
    attempted_reps = 0
    computable_reps = 0
    valid_is_reps = 0
    converged = 0
    sbc_khat_threshold = float(vehtari_khat_threshold(is_draws))

    for rep in range(n_reps):
        attempted_reps += 1
        pit_rng = np.random.default_rng(seed + 50_000 + rep)
        z_star = np.asarray(z_stars[rep], dtype=float)

        try:
            y_star = _simulate_ar1_obs(model, z_star, mask_np, rng)
        except (RuntimeError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
            reason = f"simulation_exception:{type(exc).__name__}:{exc}"
            khats.append(float("nan"))
            replicate_status.append({
                "rep": rep,
                "status": "simulation_failed",
                "attempted": True,
                "computable": False,
                "failure_reason": reason,
                "map_converged": False,
                "is_valid": False,
                "invalid_reasons": [reason],
                "pareto_k": float("nan"),
                "khat_threshold": sbc_khat_threshold,
                "ess": 0.0,
                "n_positive_weights": 0,
                "weight_sum": 0.0,
            })
            continue

        try:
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
        except (RuntimeError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
            reason = f"map_exception:{type(exc).__name__}:{exc}"
            khats.append(float("nan"))
            replicate_status.append({
                "rep": rep,
                "status": "map_failed",
                "attempted": True,
                "computable": False,
                "failure_reason": reason,
                "map_converged": False,
                "is_valid": False,
                "invalid_reasons": [reason],
                "pareto_k": float("nan"),
                "khat_threshold": sbc_khat_threshold,
                "ess": 0.0,
                "n_positive_weights": 0,
                "weight_sum": 0.0,
            })
            continue

        map_conv = bool(fit.converged)
        if map_conv:
            converged += 1

        try:
            is_res = laplace_student_t_is(
                model,
                fit,
                y_star,
                mask_np,
                draws=is_draws,
                seed=seed + 1000 + rep,
                extra_observations=extra_obs,
            )
        except (RuntimeError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
            reason = f"is_exception:{type(exc).__name__}:{exc}"
            khats.append(float("nan"))
            replicate_status.append({
                "rep": rep,
                "status": "is_failed",
                "attempted": True,
                "computable": False,
                "failure_reason": reason,
                "map_converged": map_conv,
                "is_valid": False,
                "invalid_reasons": [reason],
                "pareto_k": float("nan"),
                "khat_threshold": sbc_khat_threshold,
                "ess": 0.0,
                "n_positive_weights": 0,
                "weight_sum": 0.0,
            })
            continue

        rep_valid = bool(is_res["is_valid"])
        rep_khat = float(is_res["pareto_k"])
        rep_ess = float(is_res["ess"])
        rep_khat_lim = float(is_res.get("khat_threshold", is_res.get("vehtari_khat_limit", sbc_khat_threshold)))
        rep_invalid_reasons = [str(r) for r in is_res.get("invalid_reasons", ())]
        khats.append(rep_khat)

        w_raw = np.asarray(is_res["weights"], dtype=float)
        z_samples = np.asarray(is_res["samples"], dtype=float)
        pos_mask = np.isfinite(w_raw) & (w_raw > 0.0)
        n_pos_weights = int(np.sum(pos_mask))
        w_sum = float(np.sum(w_raw[pos_mask])) if n_pos_weights > 0 else 0.0
        weights_ok = bool(
            z_samples.ndim == 2
            and z_samples.shape[0] > 0
            and w_raw.ndim == 1
            and w_raw.shape[0] == z_samples.shape[0]
            and np.all(np.isfinite(w_raw))
            and np.all(w_raw >= 0.0)
            and n_pos_weights > 0
            and math.isfinite(w_sum)
            and w_sum > 0.0
            and np.all(np.isfinite(z_samples[pos_mask]))
        )
        if not weights_ok:
            collapse_reason = "collapsed_zero_weights" if n_pos_weights == 0 or w_sum <= 0.0 else "invalid_weights"
            if collapse_reason not in rep_invalid_reasons:
                rep_invalid_reasons.append(collapse_reason)
            replicate_status.append({
                "rep": rep,
                "status": collapse_reason,
                "attempted": True,
                "computable": False,
                "failure_reason": collapse_reason,
                "map_converged": map_conv,
                "is_valid": False,
                "invalid_reasons": rep_invalid_reasons,
                "pareto_k": rep_khat,
                "khat_threshold": rep_khat_lim,
                "ess": rep_ess,
                "n_positive_weights": n_pos_weights,
                "weight_sum": w_sum,
            })
            continue

        w = w_raw / w_sum
        try:
            z_star_j = jnp.asarray(z_star, dtype=jnp.float64)
            z_samples_j = jnp.asarray(z_samples, dtype=jnp.float64)
            theta_star = np.asarray(model.theta(z_star_j), dtype=float)
            theta_samples = np.asarray(_batch_theta(z_samples_j), dtype=float)
            t_star = np.asarray(model.targets(z_star_j), dtype=float)[:, 1]
            t_post = np.asarray(evaluate_targets_batch(model, z_samples), dtype=float)[:, :, 1]
            if not (
                np.all(np.isfinite(theta_star))
                and np.all(np.isfinite(theta_samples[pos_mask]))
                and np.all(np.isfinite(t_star))
                and np.all(np.isfinite(t_post[pos_mask]))
            ):
                raise ValueError("non-finite target or parameter values on positive-weight draws")
            qs = weighted_quantiles(t_post, w, (0.05, 0.95))

            obs_j = jnp.asarray(y_star, dtype=jnp.float64)
            ll_star = float(_single_ll(z_star_j, obs_j))
            ll_post = np.asarray(_batch_ll(z_samples_j, obs_j), dtype=float)
            lp_star = float(_single_log_prior(z_star_j))
            lp_post = np.asarray(_batch_log_prior(z_samples_j), dtype=float)
            if not (
                math.isfinite(ll_star)
                and np.all(np.isfinite(ll_post[pos_mask]))
                and math.isfinite(lp_star)
                and np.all(np.isfinite(lp_post[pos_mask]))
            ):
                raise ValueError("non-finite log-likelihood or log-prior values on positive-weight draws")
        except (RuntimeError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
            reason = f"target_evaluation_failed:{type(exc).__name__}:{exc}"
            if reason not in rep_invalid_reasons:
                rep_invalid_reasons.append(reason)
            replicate_status.append({
                "rep": rep,
                "status": "target_evaluation_failed",
                "attempted": True,
                "computable": False,
                "failure_reason": reason,
                "map_converged": map_conv,
                "is_valid": False,
                "invalid_reasons": rep_invalid_reasons,
                "pareto_k": rep_khat,
                "khat_threshold": rep_khat_lim,
                "ess": rep_ess,
                "n_positive_weights": n_pos_weights,
                "weight_sum": w_sum,
            })
            continue

        r_theta_vals = []
        pit_theta_vals = []
        r_z_vals = []
        pit_z_vals = []
        for d in range(model.dimension):
            lt_t, pt_t = _ecdf_and_randomized_pit(theta_samples[:, d], float(theta_star[d]), w, pit_rng)
            r_theta_vals.append(lt_t)
            pit_theta_vals.append(pt_t)
            lt_z, pt_z = _ecdf_and_randomized_pit(z_samples[:, d], float(z_star[d]), w, pit_rng)
            r_z_vals.append(lt_z)
            pit_z_vals.append(pt_z)
        ranks_param.append(np.array(r_theta_vals, dtype=float))
        pit_param.append(np.array(pit_theta_vals, dtype=float))
        ranks_z.append(np.array(r_z_vals, dtype=float))
        pit_z.append(np.array(pit_z_vals, dtype=float))

        rep_cov = []
        rep_w90 = []
        for m in range(t_star.size):
            rep_cov.append(float(qs[0, m]) <= t_star[m] <= float(qs[1, m]))
            rep_w90.append(float(qs[1, m] - qs[0, m]))
        cov90_comb_by_rep.append(rep_cov)
        widths90_comb_by_rep.append(rep_w90)

        # Importance-weighted empirical CDFs (and seeded randomized PIT under ties) for scalar
        # test quantities (joint log-likelihood and whitened-z log-prior).
        lt_ll, pt_ll = _ecdf_and_randomized_pit(ll_post, ll_star, w, pit_rng)
        ranks_ll.append(lt_ll)
        pit_ll.append(pt_ll)
        lt_lp, pt_lp = _ecdf_and_randomized_pit(lp_post, lp_star, w, pit_rng)
        ecdf_lp.append(lt_lp)
        pit_lp.append(pt_lp)

        computable_reps += 1
        if rep_valid:
            valid_is_reps += 1
        computable_valid_mask.append(rep_valid)
        replicate_status.append({
            "rep": rep,
            "status": "valid" if rep_valid else "invalid_is",
            "attempted": True,
            "computable": True,
            "failure_reason": None if rep_valid else ("; ".join(rep_invalid_reasons) or "invalid_is"),
            "map_converged": map_conv,
            "is_valid": rep_valid,
            "invalid_reasons": rep_invalid_reasons,
            "pareto_k": rep_khat,
            "khat_threshold": rep_khat_lim,
            "ess": rep_ess,
            "n_positive_weights": n_pos_weights,
            "weight_sum": w_sum,
        })

    z_names = tuple(f"z_{idx}" for idx in range(model.dimension))
    cdf_meta_base = {
        "estimator": "importance_weighted_empirical_cdf",
        "conditional_on_valid_is": False,
        "talts_exact_finite_sample_ranks": False,
        "tie_handling": "strict_inequality_lower_cdf",
        "randomized_pit_tie_handling": "uniform_tie_break_seeded",
        "randomized_pit_seed_offset": 50_000,
        "interval_coverage_definition": "closed_weighted_quantile_interval_[q05,q95]",
        "ecdf_coverage_definition": "central_lower_ecdf_band_[0.05,0.95]",
        "log_prior_measure": "whitened_z_prior_without_physical_jacobian",
        "joint_conditioning_target": "p(z|y_obs,y_star)" if extra_obs is not None else "p(z|y_star)_unconditioned",
    }

    def _summarize_subset(indices: list[int], *, conditional_on_valid_is: bool) -> dict:
        subset_meta = {**cdf_meta_base, "conditional_on_valid_is": conditional_on_valid_is}
        if not indices:
            return {
                "cdf_diagnostic_meta": subset_meta,
                "comb_cov90": float("nan"),
                "comb_hits": 0,
                "comb_total": 0,
                "comb_mean_width90_W": float("nan"),
                "param_cov90_mean": float("nan"),
                "param_cov90_by_name": {name: float("nan") for name in model.parameter_names},
                "ranks_param": [],
                "randomized_pit_param": [],
                "param_pit_cov90_mean": float("nan"),
                "param_pit_cov90_by_name": {name: float("nan") for name in model.parameter_names},
                "z_cov90_mean": float("nan"),
                "z_cov90_by_index": {name: float("nan") for name in z_names},
                "ranks_z": [],
                "randomized_pit_z": [],
                "z_pit_cov90_mean": float("nan"),
                "z_pit_cov90_by_index": {name: float("nan") for name in z_names},
                "ranks_loglik": [],
                "randomized_pit_loglik": [],
                "loglik_cov90": float("nan"),
                "loglik_pit_cov90": float("nan"),
                "weighted_ecdf_log_prior": [],
                "randomized_pit_log_prior": [],
                "log_prior_weighted_ecdf_cov90": float("nan"),
                "log_prior_pit_cov90": float("nan"),
            }
        rp_arr = np.asarray([ranks_param[i] for i in indices], dtype=float)
        rz_arr = np.asarray([ranks_z[i] for i in indices], dtype=float)
        rl_arr = np.asarray([ranks_ll[i] for i in indices], dtype=float)
        elp_arr = np.asarray([ecdf_lp[i] for i in indices], dtype=float)
        pp_arr = np.asarray([pit_param[i] for i in indices], dtype=float)
        pz_arr = np.asarray([pit_z[i] for i in indices], dtype=float)
        pl_arr = np.asarray([pit_ll[i] for i in indices], dtype=float)
        plp_arr = np.asarray([pit_lp[i] for i in indices], dtype=float)
        cov_list = [c for i in indices for c in cov90_comb_by_rep[i]]
        w90_list = [wv for i in indices for wv in widths90_comb_by_rep[i]]
        p_cov = np.mean((rp_arr >= 0.05) & (rp_arr <= 0.95), axis=0)
        z_cov = np.mean((rz_arr >= 0.05) & (rz_arr <= 0.95), axis=0)
        pp_cov = np.mean((pp_arr >= 0.05) & (pp_arr <= 0.95), axis=0)
        pz_cov = np.mean((pz_arr >= 0.05) & (pz_arr <= 0.95), axis=0)
        return {
            "cdf_diagnostic_meta": subset_meta,
            "comb_cov90": float(np.mean(cov_list)) if cov_list else float("nan"),
            "comb_hits": int(sum(cov_list)),
            "comb_total": len(cov_list),
            "comb_mean_width90_W": float(np.mean(w90_list)) if w90_list else float("nan"),
            "param_cov90_mean": float(np.mean(p_cov)),
            "param_cov90_by_name": {
                name: float(val) for name, val in zip(model.parameter_names, p_cov, strict=True)
            },
            "ranks_param": rp_arr.tolist(),
            "randomized_pit_param": pp_arr.tolist(),
            "param_pit_cov90_mean": float(np.mean(pp_cov)),
            "param_pit_cov90_by_name": {
                name: float(val) for name, val in zip(model.parameter_names, pp_cov, strict=True)
            },
            "z_cov90_mean": float(np.mean(z_cov)),
            "z_cov90_by_index": {
                name: float(val) for name, val in zip(z_names, z_cov, strict=True)
            },
            "ranks_z": rz_arr.tolist(),
            "randomized_pit_z": pz_arr.tolist(),
            "z_pit_cov90_mean": float(np.mean(pz_cov)),
            "z_pit_cov90_by_index": {
                name: float(val) for name, val in zip(z_names, pz_cov, strict=True)
            },
            "ranks_loglik": rl_arr.tolist(),
            "randomized_pit_loglik": pl_arr.tolist(),
            "loglik_cov90": float(np.mean((rl_arr >= 0.05) & (rl_arr <= 0.95))),
            "loglik_pit_cov90": float(np.mean((pl_arr >= 0.05) & (pl_arr <= 0.95))),
            "weighted_ecdf_log_prior": elp_arr.tolist(),
            "randomized_pit_log_prior": plp_arr.tolist(),
            "log_prior_weighted_ecdf_cov90": float(np.mean((elp_arr >= 0.05) & (elp_arr <= 0.95))),
            "log_prior_pit_cov90": float(np.mean((plp_arr >= 0.05) & (plp_arr <= 0.95))),
        }

    all_computable_idx = list(range(computable_reps))
    valid_idx = [i for i, ok in enumerate(computable_valid_mask) if ok]
    all_summary = _summarize_subset(all_computable_idx, conditional_on_valid_is=False)
    valid_summary = _summarize_subset(valid_idx, conditional_on_valid_is=True)
    valid_only = {
        "conditional_on_valid_is": True,
        "n_valid_reps": len(valid_idx),
        "n_computable_reps": computable_reps,
        "n_total_reps": n_reps,
        "valid_fraction": float(len(valid_idx) / n_reps) if n_reps > 0 else float("nan"),
        "valid_fraction_of_computable": float(len(valid_idx) / computable_reps) if computable_reps > 0 else float("nan"),
        "denominators": {
            "requested": n_reps,
            "attempted": attempted_reps,
            "computable": computable_reps,
            "valid": len(valid_idx),
            "comb_total": valid_summary["comb_total"],
            "param_total": len(valid_idx),
            "z_total": len(valid_idx),
            "loglik_total": len(valid_idx),
            "log_prior_total": len(valid_idx),
        },
        **valid_summary,
    }

    khats_arr = np.asarray(khats, dtype=float)
    has_non_nan_khat = bool(khats_arr.size > 0 and np.any(~np.isnan(khats_arr)))
    median_khat = float(np.nanmedian(khats_arr)) if has_non_nan_khat else float("nan")
    max_khat = float(np.nanmax(khats_arr)) if has_non_nan_khat else float("nan")
    denominators = {
        "requested": n_reps,
        "attempted": attempted_reps,
        "map_converged": converged,
        "computable": computable_reps,
        "valid": valid_is_reps,
        "comb_total": all_summary["comb_total"],
        "param_total": computable_reps,
        "z_total": computable_reps,
        "loglik_total": computable_reps,
        "log_prior_total": computable_reps,
    }

    return {
        "mode": "exact_posterior_sbc_sailynoja2025" if extra_obs is not None else "unconditioned_warning_missing_y_obs",
        "n_reps": n_reps,
        "n_requested_reps": n_reps,
        "n_attempted_reps": attempted_reps,
        "n_computable_reps": computable_reps,
        "map_converged_reps": converged,
        "valid_is_reps": valid_is_reps,
        "denominators": denominators,
        "khat_threshold": sbc_khat_threshold,
        "replicate_status": replicate_status,
        "median_pareto_k": median_khat,
        "max_pareto_k": max_khat,
        **all_summary,
        "valid_only": valid_only,
    }


_SUITABILITY_PROFILES: dict[str, dict[str, float | int | bool | str]] = {
    "strict": {
        "rhat_max_limit": 1.01,
        "rhat_op": "<",
        "ess_min_limit": 400.0,
        "ess_op": ">",
        "divergences_max": 0,
        "ebfmi_min_limit": 0.3,
        "ebfmi_op": ">=",
        "ppc_p_min": 0.02,
        "ppc_p_max": 0.98,
        "acf_lag1_max": 0.6,
    },
    "exploratory": {
        "rhat_max_limit": 1.05,
        "rhat_op": "<=",
        "ess_min_limit": 100.0,
        "ess_op": ">=",
        "divergences_max": 0,
        "ebfmi_min_limit": 0.2,
        "ebfmi_op": ">=",
        "ppc_p_min": 0.02,
        "ppc_p_max": 0.98,
        "acf_lag1_max": 0.6,
    },
}


def _extract_finite_float(mapping: dict, key: str) -> tuple[float | None, str | None]:
    """Return (float_value, None) when key is present and finite, else (None, failure_tag)."""
    if key not in mapping or mapping[key] is None:
        return None, "missing"
    try:
        val = float(mapping[key])
    except (TypeError, ValueError):
        return None, "nonfinite"
    if not math.isfinite(val):
        return None, "nonfinite"
    return val, None


def assess_inference_suitability(
    *,
    map_res: object | None = None,
    is_res: dict | None = None,
    nuts_res: dict | None = None,
    ppc_res: dict | None = None,
    adapter_meta: dict | None = None,
    nuts_error: str | None = None,
    profile: str = "strict",
    rhat_max_limit: float | None = None,
    ess_min_limit: float | None = None,
    ebfmi_min_limit: float | None = None,
) -> dict:
    """Separate computational convergence, physical identifiability, and metrological readiness.

    Fail-closed decision layer ensuring invalid IS/NUTS runs, non-finite or missing mandatory
    diagnostics, or unidentifiable inputs are never silently reported as publishable uncertainty
    intervals. Defaults to the strict ``cae-thermal-vv`` profile (``rhat < 1.01``,
    ``ess_bulk > 400``, ``ess_tail > 400``, ``divergences == 0``, ``ebfmi >= 0.3``).
    """
    if profile not in _SUITABILITY_PROFILES:
        raise ValueError(
            f"unsupported suitability profile: {profile!r} (expected one of {sorted(_SUITABILITY_PROFILES)})"
        )
    prof = _SUITABILITY_PROFILES[profile]
    eff_rhat_limit = float(prof["rhat_max_limit"] if rhat_max_limit is None else rhat_max_limit)
    eff_ess_limit = float(prof["ess_min_limit"] if ess_min_limit is None else ess_min_limit)
    eff_ebfmi_limit = float(prof["ebfmi_min_limit"] if ebfmi_min_limit is None else ebfmi_min_limit)
    rhat_strict = prof["rhat_op"] == "<"
    ess_strict = prof["ess_op"] == ">"
    div_max = int(prof["divergences_max"])
    ppc_p_min = float(prof["ppc_p_min"])
    ppc_p_max = float(prof["ppc_p_max"])
    acf_lag1_max = float(prof["acf_lag1_max"])
    thresholds = {
        "rhat_max_limit": eff_rhat_limit,
        "rhat_op": str(prof["rhat_op"]),
        "ess_min_limit": eff_ess_limit,
        "ess_op": str(prof["ess_op"]),
        "divergences_max": div_max,
        "ebfmi_min_limit": eff_ebfmi_limit,
        "ebfmi_op": str(prof["ebfmi_op"]),
        "ppc_p_min": ppc_p_min,
        "ppc_p_max": ppc_p_max,
        "acf_lag1_max": acf_lag1_max,
    }

    comp_reasons: list[str] = []
    ident_reasons: list[str] = []
    metro_reasons: list[str] = []

    if map_res is None:
        comp_reasons.append("missing_map_result")
    else:
        if not bool(getattr(map_res, "converged", False)):
            comp_reasons.append("map_not_converged")
        raw_eig = getattr(map_res, "min_hessian_eig", None)
        try:
            min_eig = float(raw_eig) if raw_eig is not None else float("nan")
        except (TypeError, ValueError):
            min_eig = float("nan")
        if not math.isfinite(min_eig) or min_eig <= 0.0:
            comp_reasons.append("map_hessian_not_positive_definite")
        n_modes = int(getattr(map_res, "n_distinct_modes", 1))
        if n_modes > 1:
            ident_reasons.append(f"multimodal_map_basins:{n_modes}")

    if is_res is not None:
        if not bool(is_res.get("is_valid", False)):
            reasons_list = is_res.get("invalid_reasons") or ["unknown"]
            comp_reasons.append(f"psis_is_invalid:{';'.join(str(r) for r in reasons_list)}")
        for is_key in ("pareto_k", "ess"):
            if is_key in is_res:
                _val_is, err_is = _extract_finite_float(is_res, is_key)
                if err_is is not None:
                    comp_reasons.append(f"psis_is_{is_key}_{err_is}")

    if nuts_res is not None:
        bad_coords = list(nuts_res.get("diagnostic_invalid_coords", ()))
        if bad_coords:
            comp_reasons.append(f"nuts_invalid_diagnostic_coords:{bad_coords}")

        max_rhat, rhat_err = _extract_finite_float(nuts_res, "max_rhat")
        if rhat_err is not None:
            comp_reasons.append(f"nuts_rhat_{rhat_err}")
        elif (max_rhat >= eff_rhat_limit) if rhat_strict else (max_rhat > eff_rhat_limit):
            comp_reasons.append(f"nuts_rhat_exceeds_limit:{max_rhat:.4f}")

        min_ess_b, ess_b_err = _extract_finite_float(nuts_res, "min_ess_bulk")
        if ess_b_err is not None:
            comp_reasons.append(f"nuts_ess_bulk_{ess_b_err}")
        elif (min_ess_b <= eff_ess_limit) if ess_strict else (min_ess_b < eff_ess_limit):
            comp_reasons.append(f"nuts_ess_bulk_below_limit:{min_ess_b:.1f}")

        min_ess_t, ess_t_err = _extract_finite_float(nuts_res, "min_ess_tail")
        if ess_t_err is not None:
            comp_reasons.append(f"nuts_ess_tail_{ess_t_err}")
        elif (min_ess_t <= eff_ess_limit) if ess_strict else (min_ess_t < eff_ess_limit):
            comp_reasons.append(f"nuts_ess_tail_below_limit:{min_ess_t:.1f}")

        n_div_f, div_err = _extract_finite_float(nuts_res, "divergences")
        if div_err is not None:
            comp_reasons.append(f"nuts_divergences_{div_err}")
        else:
            n_div = int(n_div_f)
            if n_div < 0 or float(n_div) != n_div_f:
                comp_reasons.append(f"nuts_divergences_invalid:{n_div_f}")
            elif n_div > div_max:
                comp_reasons.append(f"nuts_divergences:{n_div}")

        min_ebfmi, ebfmi_err = _extract_finite_float(nuts_res, "min_ebfmi")
        if ebfmi_err is not None:
            comp_reasons.append(f"nuts_ebfmi_{ebfmi_err}")
        elif min_ebfmi < eff_ebfmi_limit:
            comp_reasons.append(f"nuts_ebfmi_below_limit:{min_ebfmi:.3f}")

    if nuts_error is not None:
        comp_reasons.append(f"nuts_backend_failed:{nuts_error}")

    if is_res is None and nuts_res is None and nuts_error is None:
        comp_reasons.append("no_posterior_sampler_result")

    if adapter_meta is None:
        ident_reasons.append("missing_adapter_metadata")
    else:
        if not bool(adapter_meta.get("scale_identifiable", False)):
            ident_reasons.append("scale_not_identifiable")
        n_obs_f, n_obs_err = _extract_finite_float(adapter_meta, "n_usable_obs")
        if n_obs_err is not None or n_obs_f <= 0.0:
            ident_reasons.append("zero_usable_observations")
        if bool(adapter_meta.get("pure_cooldown_zero_power", False)):
            ident_reasons.append("pure_cooldown_zero_power_no_watt_anchor")
        if bool(adapter_meta.get("screen_fallback_to_t1", False)):
            metro_reasons.append("screen_temperature_fallback_to_t1")
        if bool(adapter_meta.get("t1_fallback_to_t2", False)):
            metro_reasons.append("t1_temperature_fallback_to_t2")

    if ppc_res is None:
        metro_reasons.append("missing_ppc_diagnostics")
    else:
        ppc_p, ppc_err = _extract_finite_float(ppc_res, "ppc_rmse_p_value")
        if ppc_err is not None:
            metro_reasons.append(f"ppc_rmse_p_value_{ppc_err}")
        elif ppc_p < ppc_p_min or ppc_p > ppc_p_max:
            metro_reasons.append(f"ppc_rmse_p_value_extreme:{ppc_p:.3f}")

        max_lag1, acf_err = _extract_finite_float(ppc_res, "max_abs_acf_lag1")
        if acf_err is not None:
            metro_reasons.append(f"max_abs_acf_lag1_{acf_err}")
        elif max_lag1 > acf_lag1_max:
            metro_reasons.append(f"residual_strong_autocorrelation:{max_lag1:.3f}")

    computational_ok = len(comp_reasons) == 0
    identifiability_ok = len(ident_reasons) == 0
    metrological_ok = len(metro_reasons) == 0

    if not computational_ok:
        overall = "rejected"
    elif identifiability_ok and metrological_ok:
        overall = "suitable"
    else:
        overall = "diagnostic_only"

    return {
        "overall_status": overall,
        "profile": profile,
        "thresholds": thresholds,
        "computational_ok": computational_ok,
        "identifiability_ok": identifiability_ok,
        "metrological_ok": metrological_ok,
        "computational_reasons": comp_reasons,
        "identifiability_reasons": ident_reasons,
        "metrological_reasons": metro_reasons,
    }
