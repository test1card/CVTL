"""Unit tests for SciML solver convergence, AD-vs-FD accuracy, MAP convergence, and <= 1 uW energy balance."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from cvtl_v2.sciml import (
    BayesV2Model,
    _simulate_ar1_obs,
    build_gp_prior_cholesky,
    fit_map_laplace_v2,
    verify_gradient_ad_vs_fd,
)


def _make_multijump_fixture(
    *,
    solver: str = "kvaerno3",
    step_mode: str = "fixed",
    rtol: float = 1e-8,
    max_dt_s: float | None = None,
    n_sub_jump: int | None = None,
) -> tuple[BayesV2Model, np.ndarray]:
    """Build a compact multi-jump C1 T-branch 4-node calorimeter fixture."""
    times = np.arange(0.0, 201.0, 20.0)
    p_levels = np.array([12.0, 8.0, 4.0, 0.0, 3.0, 9.0, 14.0, 6.0, 0.0, 5.0, 5.0], dtype=float)
    t2 = 8.0 + 3.0 * np.cos(times / 60.0)
    forcing = np.column_stack((t2, np.full_like(times, 32.0), np.full_like(times, 30.0), p_levels))
    assembly = np.array([0.118, 0.705, 0.152, 1.0, 0.010, 0.045], dtype=float)
    initial_k = np.array([14.5, 11.4, 11.2, 11.3], dtype=float)
    windows = np.array([[20.0, 100.0], [100.0, 180.0]], dtype=float)
    knots = (4.0, 15.0, 60.0, 300.0)
    k = len(knots)
    theta0 = np.array(
        [
            *([0.0] * k),
            *np.linspace(0.5, 2.2, k).tolist(),
            math.log(3.5),
            math.log(1.0),
            math.log(2.0e-3),
            math.log(5.0e-3),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            math.log(50.0),
            0.0,
        ],
        dtype=float,
    )
    chol = build_gp_prior_cholesky(
        knots,
        alpha_sd=0.04,
        beta_sd=0.50,
        kernel="matern32",
        other_sds=[0.35, 0.30, 0.60, 0.60, 0.02, 0.40, 0.40, 0.05, 0.005, 0.02, 0.02, 0.02, 0.60, 0.40],
    )
    model = BayesV2Model(
        times,
        forcing,
        assembly,
        initial_k,
        (1, 2, 3),
        windows,
        theta0,
        chol,
        white_sd=0.015,
        corr_sd=0.020,
        tau_s=20.0,
        rtol=rtol,
        knots_k=knots,
        fit_eta=True,
        fit_rrr=True,
        topology="c1_t_branch",
        ss304_mass_by_node=(0.0, 0.045, 0.0),
        channel_corr=0.5,
        eta_min=0.95,
        solver=solver,
        step_mode=step_mode,
        max_dt_s=max_dt_s,
        n_sub_jump=n_sub_jump,
    )
    mask = np.ones((len(times), 3), dtype=bool)
    mask[0, :] = False
    return model, mask


def test_solver_and_step_mode_validation():
    with pytest.raises(ValueError, match="unsupported solver"):
        _make_multijump_fixture(solver="tsit5")
    with pytest.raises(ValueError, match="unsupported step_mode"):
        _make_multijump_fixture(step_mode="bogus")
    with pytest.raises(ValueError, match="max_dt_s"):
        _make_multijump_fixture(max_dt_s=-1.0)
    with pytest.raises(ValueError, match="n_sub_jump"):
        _make_multijump_fixture(n_sub_jump=-2)


@pytest.mark.parametrize("solver", ("kvaerno3", "kvaerno5"))
def test_fixed_graded_mesh_ad_vs_fd_energy_balance_and_map_convergence(solver: str):
    """Verify AD-vs-FD < 1e-5, <= 1 uW enthalpy balance, exact interval E_h, and MAP converged=True."""
    model, mask = _make_multijump_fixture(solver=solver, step_mode="fixed", rtol=1e-8)
    rng = np.random.default_rng(101)
    z_true = rng.normal(0.0, 0.25, model.dimension)
    y_obs = _simulate_ar1_obs(model, z_true, mask, rng)

    # 1. Total enthalpy balance <= 1 uW and exact right-held interval heater energy <= 0.01 uW
    run = model.forward(jnp.zeros(model.dimension))
    assert bool(run.ok)
    states = np.asarray(run.states_j, dtype=float)
    dur_s = float(model.times_s[-1] - model.times_s[0])
    h_tot = states[:, :4].sum(axis=1)
    bal_w = float(np.max(np.abs((states[:, 4] + states[:, 5] - states[:, 6]) - (h_tot - h_tot[0]))) / dur_s)
    assert bal_w <= 1e-6, f"{solver} enthalpy balance {bal_w:.3e} W > 1 uW"
    p_int = model.forcing[:-1, 3]
    int_err_uW = float(np.max(np.abs(np.diff(states[:, 4]) - p_int * np.diff(model.times_s)) / np.diff(model.times_s)) * 1e6)
    assert int_err_uW < 0.01, f"{solver} interval E_h error {int_err_uW:.3e} uW >= 0.01 uW"

    # 2. AD vs ForwardMode < 1e-7 AND AD vs central FD (eps=1e-5) < 1e-5 (zero PID step-switching noise!)
    z_check = rng.normal(0.0, 0.15, model.dimension)
    gchk = verify_gradient_ad_vs_fd(model, z_check, y_obs, mask, eps=1e-5)
    assert gchk["passed_rev_vs_fwd_1e7"], gchk
    assert gchk["passed_1e5"] and gchk["rel_l2_error"] < 1e-5, gchk

    # 3. Well-specified 4-node synthetic MAP converges cleanly with SPD Hessian
    fit = fit_map_laplace_v2(model, y_obs, mask, seed=0, starts=1, lbfgs_maxiter=120, newton_steps=8)
    assert fit.converged, fit
    assert fit.min_hessian_eig > 0.0
    assert fit.newton_decrement <= 5e-3 or fit.gradient_norm <= 1e-4


def test_adaptive_mode_preserves_balance_and_agrees_with_fixed_mesh():
    """Verify adaptive mode (roundoff-safe Newton + stiff PI) agrees closely with fixed graded mesh."""
    m_fix, _ = _make_multijump_fixture(solver="kvaerno5", step_mode="fixed", rtol=1e-8)
    m_adp, _ = _make_multijump_fixture(solver="kvaerno5", step_mode="adaptive", rtol=1e-8)

    z0 = jnp.zeros(m_fix.dimension)
    r_fix = m_fix.forward(z0)
    r_adp = m_adp.forward(z0)
    assert bool(r_fix.ok) and bool(r_adp.ok)

    # Temperatures and contact-flow targets agree tightly between fixed graded mesh and adaptive reference
    max_dt_k = float(np.max(np.abs(np.asarray(r_fix.temperatures_k) - np.asarray(r_adp.temperatures_k))))
    assert max_dt_k < 1e-4, f"fixed vs adaptive max |dT| = {max_dt_k:.3e} K"
    max_dq_w = float(np.max(np.abs(np.asarray(m_fix.targets(z0)) - np.asarray(m_adp.targets(z0)))))
    assert max_dq_w < 1e-4, f"fixed vs adaptive max |dq| = {max_dq_w:.3e} W"

    st = np.asarray(r_adp.states_j, dtype=float)
    bal_w = float(np.max(np.abs((st[:, 4] + st[:, 5] - st[:, 6]) - (st[:, :4].sum(axis=1) - st[0, :4].sum()))) / 200.0)
    assert bal_w <= 1e-6
