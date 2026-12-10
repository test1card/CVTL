"""Modular SciML package for CVTL v2: physics, observation, model, inference, diagnostics, adapter, CLI."""
# ruff: noqa: F401

from __future__ import annotations

from .adapter import (
    _branch_energy_and_steps,
    _channel_series,
    _check_channel_support,
    _heater_cp_table_from_part,
    _heater_effective_c_j_k,
    from_journal_and_passport,
)
from .cli import run_sciml_offline
from .diagnostics import (
    assess_inference_suitability,
    posterior_sbc,
    prior_predictive_check,
    prior_sensitivity_audit,
    residual_and_ppc_diagnostics,
)
from .inference import (
    MapLaplaceV2,
    _cluster_modes,
    _psis_khat,
    _scale_invariant_spd_inverse,
    _split_rank_diagnostics,
    fit_map_laplace_v2,
    laplace_student_t_is,
    sample_preconditioned_nuts,
    systematic_resample,
    vehtari_khat_threshold,
    verify_gradient_ad_vs_fd,
    weighted_quantiles,
)
from .loo_pit import (
    ou_conditional_loo_pit,
    psis_loo_pit,
    two_stage_cut_feedback_summary,
)
from .model import BayesV2Model, build_gp_prior_cholesky, evaluate_targets_batch
from .observation import (
    _build_obs_event_schedule,
    _innovations,
    _multivariate_innovations,
    _simulate_ar1_obs,
    ar1_loglik_jax,
    correlated_ar1_loglik_jax,
)
from .physics import (
    _GL8_W,
    _GL8_X,
    _H_GRID_N,
    _MONO177_BETA_SCALE,
    _MONO177_P1,
    _MONO177_P2,
    _MONO177_P3,
    _MONO177_P4,
    _MONO177_P5,
    _MONO177_P6,
    _MONO177_P7_NUM,
    _PANEL4_FRACS,
    _T_EXT_MAX,
    _T_EXT_MIN,
    _ZERO_POWER_NOISE_TOL_W,
    _cp_continuation_params,
    _cp_nist_smooth,
    _cp_poly_smooth,
    _cp_ss304_smooth,
    _enthalpy_ops,
    _heater_enthalpy_ops,
    _k_cu_matthiessen,
    _k_diff,
    _k_nist_smooth,
    _natural_cubic_basis,
    _nist_catalog_coeffs,
    _nist_ofhc_coeffs,
    _pchip_coeffs,
    _softplus_floor,
)

__all__ = [
    "BayesV2Model",
    "MapLaplaceV2",
    "ar1_loglik_jax",
    "assess_inference_suitability",
    "build_gp_prior_cholesky",
    "correlated_ar1_loglik_jax",
    "evaluate_targets_batch",
    "fit_map_laplace_v2",
    "from_journal_and_passport",
    "laplace_student_t_is",
    "ou_conditional_loo_pit",
    "posterior_sbc",
    "prior_predictive_check",
    "prior_sensitivity_audit",
    "psis_loo_pit",
    "residual_and_ppc_diagnostics",
    "run_sciml_offline",
    "sample_preconditioned_nuts",
    "systematic_resample",
    "two_stage_cut_feedback_summary",
    "vehtari_khat_threshold",
    "verify_gradient_ad_vs_fd",
    "weighted_quantiles",
]
