"""PSIS-LOO-PIT calibration checks (Tesso & Vehtari 2026) and cut-feedback resampling (Villejo et al. 2025)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.stats import cauchy, kstest

from .inference import _psis_khat, vehtari_khat_threshold, weighted_quantiles


def _cauchy_combination_p(p_values: np.ndarray) -> tuple[float, float]:
    """Liu & Xie (2020) Cauchy combination statistic and valid combined p-value under dependence."""
    p_clean = np.clip(np.asarray(p_values, dtype=float), 1e-15, 1.0 - 1e-15)
    t_stat = float(np.mean(np.tan((0.5 - p_clean) * math.pi)))
    return t_stat, float(cauchy.sf(t_stat))


def _safe_max_khat(khat: np.ndarray) -> float:
    """Compute max Pareto-k without triggering All-NaN RuntimeWarnings."""
    if np.any(np.isposinf(khat)):
        return float("inf")
    finite = khat[np.isfinite(khat)]
    if finite.size == 0:
        return float("nan")
    return float(np.max(finite))


def psis_loo_pit(
    y_obs: np.ndarray,
    y_rep_draws: np.ndarray,
    log_lik_draws: np.ndarray,
    *,
    khat_draws: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    seed: int = 0,
    likelihood_structure: str = "pointwise_conditional",
    require_reliable: bool = True,
) -> dict:
    """Compute finite-S calibrated PSIS-LOO-PIT values and dependent calibration checks.

    Important validity contract on ``log_lik_draws`` and ``y_rep_draws``:
    - ``log_lik_draws`` MUST contain pointwise conditionally independent log-likelihoods
      ``log p(y_i | theta_s)`` OR exact conditional leave-one-out log-likelihoods
      ``log p(y_i | y_valid\\i, theta_s) = log p(y_valid | theta_s) - log p(y_valid\\i | theta_s)``
      paired with conditional predictive draws ``y_rep_draws[..., i] ~ p(y_i | y_valid\\i, theta_s)``.
    - Unfactored joint OU log-likelihoods (e.g., broadcasting ``BayesV2Model.log_likelihood``),
      univariate marginal densities, or sequential forward-filter innovations
      ``log p(y_i | y_{<i}, theta_s)`` are NOT valid LOO inputs under correlated noise.

    Uses effective-sample-size rank smoothing ``(S_eff * lt + (S_eff * eq + 1) * V_i) / (S_eff + 1)``
    so finite-``S`` empirical ranks remain calibrated ``Uniform(0, 1)`` under the null without
    spurious ``p=0`` / ``p=1`` Cauchy combination spikes. Gates aggregate p-values to ``None``
    when Pareto-k reliability fails (unless ``require_reliable=False``) and preserves
    computed vs. external ``khat`` diagnostics separately.
    """
    if likelihood_structure not in {"pointwise_conditional", "conditional_loo"}:
        raise ValueError(
            "unfactored joint OU or unsupported likelihood_structure "
            f"{likelihood_structure!r} is invalid for pointwise PSIS-LOO-PIT; supply "
            "conditionally independent or exact conditional-LOO log_lik_draws"
        )

    y_obs_arr = np.asarray(y_obs, dtype=float)
    y_rep_arr = np.asarray(y_rep_draws, dtype=float)
    ll_arr = np.asarray(log_lik_draws, dtype=float)
    if y_obs_arr.ndim < 1:
        raise ValueError("y_obs must have at least 1 dimension")
    if y_rep_arr.shape != ll_arr.shape:
        raise ValueError(f"y_rep_draws shape {y_rep_arr.shape} must match log_lik_draws shape {ll_arr.shape}")
    if y_rep_arr.ndim != y_obs_arr.ndim + 1 or y_rep_arr.shape[1:] != y_obs_arr.shape:
        raise ValueError(
            f"y_rep_draws shape {y_rep_arr.shape} must be (n_draws, *y_obs.shape) with y_obs.shape={y_obs_arr.shape}"
        )
    n_draws = int(y_rep_arr.shape[0])
    if n_draws < 2:
        raise ValueError("at least 2 posterior draws are required for PSIS-LOO-PIT")

    if mask is None:
        mask_arr = np.ones(y_obs_arr.shape, dtype=bool)
    else:
        raw_mask = np.asarray(mask)
        if raw_mask.shape != y_obs_arr.shape:
            raise ValueError(f"mask shape {raw_mask.shape} must match y_obs shape {y_obs_arr.shape}")
        if np.issubdtype(raw_mask.dtype, np.floating) and np.any(~np.isfinite(raw_mask)):
            raise ValueError("mask must be boolean without NaN/inf entries")
        mask_arr = np.asarray(raw_mask, dtype=bool)
    if not np.any(mask_arr):
        raise ValueError("mask must select at least one observation")

    obs_flat = y_obs_arr[mask_arr]
    rep_flat = y_rep_arr[:, mask_arr]
    ll_flat = ll_arr[:, mask_arr]
    if not np.all(np.isfinite(obs_flat)):
        raise ValueError("y_obs must be finite at all unmasked entries")
    if not np.all(np.isfinite(rep_flat)):
        raise ValueError("y_rep_draws must be finite at all unmasked entries")
    if not np.all(np.isfinite(ll_flat)):
        raise ValueError("log_lik_draws must be finite at all unmasked entries")

    n_obs = obs_flat.size
    if (
        n_obs >= 2
        and float(np.ptp(ll_flat[:, 0])) > 1e-9
        and np.allclose(ll_flat, ll_flat[:, :1], atol=1e-12, rtol=1e-12)
    ):
        raise ValueError(
                "log_lik_draws appears to be a broadcasted joint/draw-level log-likelihood "
                "(identical across all unmasked observations); PSIS-LOO-PIT requires pointwise "
                "conditionally independent or conditional-LOO observation log-likelihoods"
            )

    khat_limit = vehtari_khat_threshold(n_draws)
    extra_khat_meta: dict = {}
    external_khat_full: np.ndarray | None = None
    external_khat_ok = True
    if khat_draws is not None:
        kd = np.asarray(khat_draws, dtype=float)
        if kd.shape == y_obs_arr.shape:
            ext_flat = kd[mask_arr]
            external_khat_full = np.full(y_obs_arr.shape, np.nan, dtype=float)
            external_khat_full[mask_arr] = ext_flat
            extra_khat_meta["external_pareto_k"] = external_khat_full
            extra_khat_meta["external_max_pareto_k"] = _safe_max_khat(ext_flat)
            external_khat_ok = bool(np.all(np.isfinite(ext_flat) & (ext_flat <= khat_limit)))
        elif kd.ndim == 0 or kd.size == 1:
            base_k = float(kd.reshape(()))
            extra_khat_meta["input_base_khat"] = base_k
            external_khat_ok = bool(math.isfinite(base_k) and base_k <= khat_limit)
        elif kd.ndim == 1 and kd.size == n_draws:
            extra_khat_meta["input_draw_khat_max"] = _safe_max_khat(kd)
            external_khat_ok = bool(np.all(np.isfinite(kd) & (kd <= khat_limit)))
        else:
            raise ValueError(
                f"khat_draws shape {kd.shape} incompatible with y_obs shape {y_obs_arr.shape} or n_draws={n_draws}"
            )

    rng = np.random.default_rng(seed)
    u_tie_full = rng.uniform(0.0, 1.0, size=y_obs_arr.shape)
    u_tie = u_tie_full[mask_arr]
    pit_flat = np.empty(n_obs, dtype=float)
    khat_computed = np.empty(n_obs, dtype=float)
    s_eff_flat = np.empty(n_obs, dtype=float)
    boundary_flat = np.zeros(n_obs, dtype=bool)

    for j in range(n_obs):
        w_j, khat_j = _psis_khat(-ll_flat[:, j])
        w_sq_sum = float(np.sum(w_j * w_j))
        s_eff_j = (1.0 / w_sq_sum) if w_sq_sum > 0.0 else 1.0
        lt_mass = float(np.sum(w_j[rep_flat[:, j] < obs_flat[j]]))
        eq_mass = float(np.sum(w_j[rep_flat[:, j] == obs_flat[j]]))
        pit_flat[j] = float(
            np.clip((s_eff_j * lt_mass + (s_eff_j * eq_mass + 1.0) * u_tie[j]) / (s_eff_j + 1.0), 0.0, 1.0)
        )
        khat_computed[j] = float(khat_j)
        s_eff_flat[j] = float(s_eff_j)
        boundary_flat[j] = (lt_mass <= 1e-12 and eq_mass <= 1e-12) or (lt_mass >= 1.0 - 1e-12)

    bad_computed = ~np.isfinite(khat_computed) | (khat_computed > khat_limit)
    n_high_khat = int(np.sum(bad_computed))
    n_nonfinite_khat = int(np.sum(~np.isfinite(khat_computed)))
    calibration_reliable = bool((n_high_khat == 0) and external_khat_ok)
    requires_exact_loo_refit = not calibration_reliable
    reliability_status = (
        "ok" if calibration_reliable else "unreliable_psis_weights_requires_exact_loo"
    )

    if calibration_reliable or not require_reliable:
        ks_res = kstest(pit_flat, "uniform")
        ks_stat: float | None = float(ks_res.statistic)
        ks_p: float | None = float(ks_res.pvalue)
        two_sided_p = 2.0 * np.minimum(pit_flat, 1.0 - pit_flat)
        cauchy_stat_val, cauchy_p_val = _cauchy_combination_p(two_sided_p)
        cauchy_stat: float | None = cauchy_stat_val
        cauchy_p: float | None = cauchy_p_val
    else:
        ks_stat = None
        ks_p = None
        cauchy_stat = None
        cauchy_p = None

    pit_full = np.full(y_obs_arr.shape, np.nan, dtype=float)
    pit_full[mask_arr] = pit_flat
    khat_full = np.full(y_obs_arr.shape, np.nan, dtype=float)
    khat_full[mask_arr] = khat_computed
    ess_full = np.full(y_obs_arr.shape, np.nan, dtype=float)
    ess_full[mask_arr] = s_eff_flat

    out: dict = {
        "n_draws": n_draws,
        "n_valid_obs": int(n_obs),
        "n_missing_obs": int(np.sum(~mask_arr)),
        "likelihood_structure": likelihood_structure,
        "pit_values": pit_full,
        "pit_flat": pit_flat,
        "pareto_k": khat_full,
        "max_pareto_k": _safe_max_khat(khat_computed),
        "khat_threshold": float(khat_limit),
        "n_high_khat": n_high_khat,
        "n_nonfinite_khat": n_nonfinite_khat,
        "high_khat_fraction": float(np.mean(bad_computed)),
        "calibration_reliable": calibration_reliable,
        "requires_exact_loo_refit": requires_exact_loo_refit,
        "reliability_status": reliability_status,
        "effective_sample_size": ess_full,
        "min_effective_sample_size": float(np.min(s_eff_flat)),
        "median_effective_sample_size": float(np.median(s_eff_flat)),
        "pit_mc_se_max": float(np.max(0.5 / np.sqrt(np.maximum(s_eff_flat, 1.0)))),
        "n_boundary_ranks": int(np.sum(boundary_flat)),
        "ks_statistic": ks_stat,
        "ks_p_value": ks_p,
        "cauchy_statistic": cauchy_stat,
        "cauchy_combination_p": cauchy_p,
        "pit_mean": float(np.mean(pit_flat)),
        "pit_sd": float(np.std(pit_flat, ddof=1)) if n_obs > 1 else 0.0,
        "pit_quantiles": {
            label: float(val)
            for label, val in zip(
                ("q05", "q25", "q50", "q75", "q95"),
                np.quantile(pit_flat, (0.05, 0.25, 0.50, 0.75, 0.95)),
                strict=True,
            )
        },
        **extra_khat_meta,
    }

    if y_obs_arr.ndim == 2:
        by_channel: list[dict] = []
        ch_ks_ps: list[float] = []
        all_ch_reliable = calibration_reliable
        for col in range(y_obs_arr.shape[1]):
            col_mask = mask_arr[:, col]
            if not np.any(col_mask):
                continue
            col_pit = pit_full[col_mask, col]
            col_khat = khat_full[col_mask, col]
            col_bad = ~np.isfinite(col_khat) | (col_khat > khat_limit)
            col_ext_ok = True
            if external_khat_full is not None:
                col_ext = external_khat_full[col_mask, col]
                col_ext_ok = bool(np.all(np.isfinite(col_ext) & (col_ext <= khat_limit)))
            else:
                col_ext_ok = external_khat_ok
            col_reliable = bool((not np.any(col_bad)) and col_ext_ok)
            all_ch_reliable = all_ch_reliable and col_reliable
            if col_reliable or not require_reliable:
                col_ks = kstest(col_pit, "uniform")
                col_two_sided = 2.0 * np.minimum(col_pit, 1.0 - col_pit)
                _, col_cauchy_p_val = _cauchy_combination_p(col_two_sided)
                col_ks_stat: float | None = float(col_ks.statistic)
                col_ks_p: float | None = float(col_ks.pvalue)
                col_cauchy_p: float | None = col_cauchy_p_val
                ch_ks_ps.append(float(col_ks.pvalue))
            else:
                col_ks_stat = None
                col_ks_p = None
                col_cauchy_p = None
            by_channel.append(
                {
                    "channel_index": col,
                    "n_obs": int(col_pit.size),
                    "ks_statistic": col_ks_stat,
                    "ks_p_value": col_ks_p,
                    "cauchy_combination_p": col_cauchy_p,
                    "max_pareto_k": _safe_max_khat(col_khat),
                    "n_high_khat": int(np.sum(col_bad)),
                    "calibration_reliable": col_reliable,
                    "requires_exact_loo_refit": not col_reliable,
                }
            )
        out["by_channel"] = by_channel
        if ch_ks_ps and (all_ch_reliable or not require_reliable):
            _, ch_comb_p = _cauchy_combination_p(np.asarray(ch_ks_ps, dtype=float))
            out["channel_cauchy_combination_p"] = ch_comb_p
        else:
            out["channel_cauchy_combination_p"] = None

    return out


def two_stage_cut_feedback_summary(
    stage1_draws: np.ndarray,
    eval_stage2_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 0,
    max_j: int = 30,
) -> dict:
    """Propagate Stage-1 posterior uncertainty into Stage-2 targets via equal-weight cut mixture.

    Implements Villejo et al. (2025) Algorithm 1 step 3 (``pi_hat = J^{-1} sum_j pi_j``),
    assigning equal mixture mass ``1/J`` to each selected Stage-1 draw and ``1/(J * K_j)`` to
    each conditional draw within group ``j`` (``max_j=30`` is a default compute cap from §3).
    The exact law of total variance ``V = W + B`` holds identically across balanced or unbalanced
    ``K_j``, guaranteeing ``0 <= between_var_fraction <= 1`` whenever ``cut_var > 0``.
    Returns ``None`` (not ``1e30``) for undefined variance ratios when denominator variance is zero.
    """
    if not isinstance(max_j, int) or max_j < 1 or max_j > 30:
        raise ValueError("max_j must be an integer in [1, 30] per Villejo (2025)")

    s1 = np.asarray(stage1_draws, dtype=float)
    if s1.ndim not in (1, 2) or s1.shape[0] < 1:
        raise ValueError("stage1_draws must be a nonempty 1D or 2D array")
    if not np.all(np.isfinite(s1)):
        raise ValueError("stage1_draws must contain only finite values")

    n_total = int(s1.shape[0])
    j_count = min(n_total, max_j)
    rng = np.random.default_rng(seed)
    if j_count == n_total:
        chosen_idx = np.arange(n_total)
    else:
        chosen_idx = np.sort(rng.choice(n_total, size=j_count, replace=False))

    def _normalize_stage2(raw: np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 1:
            if arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
                raise ValueError("eval_stage2_fn must return at least 2 finite draws")
            return arr[:, None], True
        if arr.ndim == 2:
            if arr.shape[0] < 2 or arr.shape[1] < 1 or not np.all(np.isfinite(arr)):
                raise ValueError("eval_stage2_fn 2D output must have shape (K >= 2, D >= 1) and be finite")
            return arr, False
        raise ValueError(f"eval_stage2_fn output must be 1D or 2D, got shape {arr.shape}")

    phi_plugin = np.mean(s1, axis=0)
    plugin_2d, is_scalar = _normalize_stage2(eval_stage2_fn(phi_plugin))
    n_targets = plugin_2d.shape[1]

    per_j_draws: list[np.ndarray] = []
    per_j_means: list[np.ndarray] = []
    per_j_vars: list[np.ndarray] = []
    per_j_weights: list[np.ndarray] = []
    for idx in chosen_idx:
        s2_j, j_scalar = _normalize_stage2(eval_stage2_fn(s1[idx]))
        if j_scalar != is_scalar or s2_j.shape[1] != n_targets:
            raise ValueError("eval_stage2_fn returned inconsistent target shape across Stage-1 draws")
        k_j = s2_j.shape[0]
        per_j_draws.append(s2_j)
        per_j_means.append(np.mean(s2_j, axis=0))
        per_j_vars.append(np.var(s2_j, axis=0, ddof=0))
        per_j_weights.append(np.full(k_j, 1.0 / (j_count * k_j), dtype=float))

    pooled = np.vstack(per_j_draws)
    weights = np.concatenate(per_j_weights)
    means_arr = np.vstack(per_j_means)
    vars_arr = np.vstack(per_j_vars)

    cut_mean = np.mean(means_arr, axis=0)
    within_var = np.mean(vars_arr, axis=0)
    between_var = np.var(means_arr, axis=0, ddof=0)
    cut_var = within_var + between_var
    cut_sd = np.sqrt(cut_var)

    plugin_mean = np.mean(plugin_2d, axis=0)
    plugin_var = np.var(plugin_2d, axis=0, ddof=0)
    plugin_sd = np.sqrt(plugin_var)

    cut_qs = weighted_quantiles(pooled, weights, (0.05, 0.50, 0.95))
    plugin_w = np.full(plugin_2d.shape[0], 1.0 / plugin_2d.shape[0], dtype=float)
    plugin_qs = weighted_quantiles(plugin_2d, plugin_w, (0.05, 0.50, 0.95))

    def _ratio_opt(num: np.ndarray, den: np.ndarray, *, clip_01: bool = False) -> float | None | list[float | None]:
        vals: list[float | None] = []
        for a_v, b_v in zip(num, den, strict=True):
            if float(b_v) <= 0.0:
                vals.append(None)
            else:
                r = float(a_v) / float(b_v)
                vals.append(max(0.0, min(1.0, r)) if clip_01 else r)
        return vals[0] if is_scalar else vals

    def _fmt(arr: np.ndarray) -> float | list[float]:
        return float(arr[0]) if is_scalar else [float(v) for v in arr]

    return {
        "n_stage1_total": n_total,
        "n_stage1_resamples": j_count,
        "stage1_uncertainty_identifiable": bool(j_count > 1),
        "total_cut_draws": int(pooled.shape[0]),
        "n_targets": int(n_targets),
        "cut_mean": _fmt(cut_mean),
        "cut_var": _fmt(cut_var),
        "cut_sd": _fmt(cut_sd),
        "cut_q05": _fmt(cut_qs[0]),
        "cut_q50": _fmt(cut_qs[1]),
        "cut_q95": _fmt(cut_qs[2]),
        "within_stage2_var": _fmt(within_var),
        "between_stage1_var": _fmt(between_var),
        "between_var_fraction": _ratio_opt(between_var, cut_var, clip_01=True),
        "plugin_mean": _fmt(plugin_mean),
        "plugin_var": _fmt(plugin_var),
        "plugin_sd": _fmt(plugin_sd),
        "plugin_q05": _fmt(plugin_qs[0]),
        "plugin_q50": _fmt(plugin_qs[1]),
        "plugin_q95": _fmt(plugin_qs[2]),
        "variance_inflation_ratio": _ratio_opt(cut_var, plugin_var),
        "sd_inflation_ratio": _ratio_opt(cut_sd, plugin_sd),
    }
