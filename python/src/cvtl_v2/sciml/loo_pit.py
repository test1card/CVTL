"""PSIS-LOO-PIT calibration checks (Tesso & Vehtari 2026) and cut-feedback resampling (Villejo 2025)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.stats import cauchy, kstest

from .inference import _psis_khat, vehtari_khat_threshold


def _cauchy_combination_p(p_values: np.ndarray) -> tuple[float, float]:
    """Liu & Xie (2020) Cauchy combination statistic and valid combined p-value under dependence."""
    p_clean = np.clip(np.asarray(p_values, dtype=float), 1e-15, 1.0 - 1e-15)
    t_stat = float(np.mean(np.tan((0.5 - p_clean) * math.pi)))
    return t_stat, float(cauchy.sf(t_stat))


def psis_loo_pit(
    y_obs: np.ndarray,
    y_rep_draws: np.ndarray,
    log_lik_draws: np.ndarray,
    *,
    khat_draws: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    seed: int = 0,
) -> dict:
    """Compute PSIS-LOO Probability Integral Transform (PIT) values and dependent calibration tests.

    Replaces double-use posterior predictive p-values with leave-one-out importance-weighted
    PIT values ``P(y_rep_i <= y_obs_i | y_{-i})``, summarizing calibration across correlated
    time/channel residuals via Kolmogorov-Smirnov and Cauchy combination (Liu & Xie 2020;
    Tesso & Vehtari 2026).
    """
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
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != y_obs_arr.shape:
            raise ValueError(f"mask shape {mask_arr.shape} must match y_obs shape {y_obs_arr.shape}")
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

    khat_override: np.ndarray | None = None
    extra_khat_meta: dict[str, float] = {}
    if khat_draws is not None:
        kd = np.asarray(khat_draws, dtype=float)
        if kd.shape == y_obs_arr.shape:
            khat_override = kd[mask_arr]
        elif kd.ndim == 0 or kd.size == 1:
            extra_khat_meta["input_base_khat"] = float(kd.reshape(()))
        elif kd.ndim == 1 and kd.size == n_draws:
            extra_khat_meta["input_draw_khat_max"] = float(np.nanmax(kd))
        else:
            raise ValueError(
                f"khat_draws shape {kd.shape} incompatible with y_obs shape {y_obs_arr.shape} or n_draws={n_draws}"
            )

    n_obs = obs_flat.size
    rng = np.random.default_rng(seed)
    u_tie = rng.uniform(0.0, 1.0, size=n_obs)
    pit_flat = np.empty(n_obs, dtype=float)
    khat_computed = np.empty(n_obs, dtype=float)

    for j in range(n_obs):
        w_j, khat_j = _psis_khat(-ll_flat[:, j])
        lt_mass = float(np.sum(w_j[rep_flat[:, j] < obs_flat[j]]))
        eq_mass = float(np.sum(w_j[rep_flat[:, j] == obs_flat[j]]))
        pit_flat[j] = float(np.clip(lt_mass + u_tie[j] * eq_mass, 0.0, 1.0))
        khat_computed[j] = float(khat_j)

    khat_eff = khat_computed if khat_override is None else khat_override
    khat_limit = vehtari_khat_threshold(n_draws)
    ks_res = kstest(pit_flat, "uniform")
    two_sided_p = 2.0 * np.minimum(pit_flat, 1.0 - pit_flat)
    cauchy_stat, cauchy_p = _cauchy_combination_p(two_sided_p)

    pit_full = np.full(y_obs_arr.shape, np.nan, dtype=float)
    pit_full[mask_arr] = pit_flat
    khat_full = np.full(y_obs_arr.shape, np.nan, dtype=float)
    khat_full[mask_arr] = khat_eff

    out: dict = {
        "n_draws": n_draws,
        "n_valid_obs": int(n_obs),
        "pit_values": pit_full,
        "pit_flat": pit_flat,
        "pareto_k": khat_full,
        "max_pareto_k": float(np.nanmax(khat_eff)),
        "khat_threshold": float(khat_limit),
        "n_high_khat": int(np.sum(~np.isfinite(khat_eff) | (khat_eff > khat_limit))),
        "high_khat_fraction": float(np.mean(~np.isfinite(khat_eff) | (khat_eff > khat_limit))),
        "ks_statistic": float(ks_res.statistic),
        "ks_p_value": float(ks_res.pvalue),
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
        for col in range(y_obs_arr.shape[1]):
            col_mask = mask_arr[:, col]
            if not np.any(col_mask):
                continue
            col_pit = pit_full[col_mask, col]
            col_khat = khat_full[col_mask, col]
            col_ks = kstest(col_pit, "uniform")
            col_two_sided = 2.0 * np.minimum(col_pit, 1.0 - col_pit)
            _, col_cauchy_p = _cauchy_combination_p(col_two_sided)
            ch_ks_ps.append(float(col_ks.pvalue))
            by_channel.append(
                {
                    "channel_index": col,
                    "n_obs": int(col_pit.size),
                    "ks_statistic": float(col_ks.statistic),
                    "ks_p_value": float(col_ks.pvalue),
                    "cauchy_combination_p": col_cauchy_p,
                    "max_pareto_k": float(np.nanmax(col_khat)),
                }
            )
        out["by_channel"] = by_channel
        if ch_ks_ps:
            _, ch_comb_p = _cauchy_combination_p(np.asarray(ch_ks_ps, dtype=float))
            out["channel_cauchy_combination_p"] = ch_comb_p

    return out


def two_stage_cut_feedback_summary(
    stage1_draws: np.ndarray,
    eval_stage2_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 0,
    max_j: int = 30,
) -> dict:
    """Propagate Stage-1 posterior uncertainty into Stage-2 targets via cut-feedback resampling.

    Implements Villejo (2025) cut-feedback posterior resampling using ``J <= 30`` draws from
    ``stage1_draws``, decomposing total variance into within-Stage-2 and between-Stage-1
    components and comparing directly against a naive Stage-1 mean plug-in.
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
    for idx in chosen_idx:
        s2_j, j_scalar = _normalize_stage2(eval_stage2_fn(s1[idx]))
        if j_scalar != is_scalar or s2_j.shape[1] != n_targets:
            raise ValueError("eval_stage2_fn returned inconsistent target shape across Stage-1 draws")
        per_j_draws.append(s2_j)
        per_j_means.append(np.mean(s2_j, axis=0))
        per_j_vars.append(np.var(s2_j, axis=0, ddof=1))

    pooled = np.vstack(per_j_draws)
    means_arr = np.vstack(per_j_means)
    vars_arr = np.vstack(per_j_vars)

    cut_mean = np.mean(pooled, axis=0)
    cut_var = np.var(pooled, axis=0, ddof=1)
    cut_sd = np.sqrt(cut_var)
    within_var = np.mean(vars_arr, axis=0)
    between_var = np.var(means_arr, axis=0, ddof=1) if j_count > 1 else np.zeros(n_targets, dtype=float)

    plugin_mean = np.mean(plugin_2d, axis=0)
    plugin_var = np.var(plugin_2d, axis=0, ddof=1)
    plugin_sd = np.sqrt(plugin_var)

    var_ratio = np.divide(cut_var, np.maximum(plugin_var, 1e-30))
    sd_ratio = np.divide(cut_sd, np.maximum(plugin_sd, 1e-30))
    between_frac = np.divide(between_var, np.maximum(cut_var, 1e-30))

    cut_qs = np.quantile(pooled, (0.05, 0.50, 0.95), axis=0)
    plugin_qs = np.quantile(plugin_2d, (0.05, 0.50, 0.95), axis=0)

    def _fmt(arr: np.ndarray) -> float | list[float]:
        return float(arr[0]) if is_scalar else [float(v) for v in arr]

    return {
        "n_stage1_total": n_total,
        "n_stage1_resamples": j_count,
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
        "between_var_fraction": _fmt(between_frac),
        "plugin_mean": _fmt(plugin_mean),
        "plugin_var": _fmt(plugin_var),
        "plugin_sd": _fmt(plugin_sd),
        "plugin_q05": _fmt(plugin_qs[0]),
        "plugin_q50": _fmt(plugin_qs[1]),
        "plugin_q95": _fmt(plugin_qs[2]),
        "variance_inflation_ratio": _fmt(var_ratio),
        "sd_inflation_ratio": _fmt(sd_ratio),
    }
