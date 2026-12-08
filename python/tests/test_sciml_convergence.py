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


def _make_cold_4_6k_fixture(
    *,
    p_levels: np.ndarray,
    solver: str = "kvaerno3",
    step_mode: str = "fixed",
    rtol: float = 1e-8,
    max_dt_s: float | None = 5.0,
    n_sub_jump: int | None = 6,
) -> BayesV2Model:
    """Build the Round-2 review cold 4-6 K stiff-Debye benchmark (T2: 4.2 -> 4.6 K, 200 s)."""
    times = np.arange(0.0, 201.0, 20.0)
    t2 = np.linspace(4.2, 4.6, len(times))
    forcing = np.column_stack((t2, np.full_like(times, 32.0), np.full_like(times, 30.0), p_levels))
    assembly = np.array([0.118, 0.705, 0.152, 1.0, 0.010, 0.045], dtype=float)
    initial_k = np.array([5.8, 5.7, 5.6, 5.5], dtype=float)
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
    return BayesV2Model(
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


def test_r2_p1_3b_original_multijump_fixed_15_6_and_5_6_succeed():
    """Regression: C1 tangent continuation prevents Newton wall failure on both 15/6 and default 5/6."""
    for max_dt in (15.0, 5.0):
        model, _ = _make_multijump_fixture(
            solver="kvaerno3", step_mode="fixed", rtol=1e-8, max_dt_s=max_dt, n_sub_jump=6
        )
        diag = model.diagnose_forward(jnp.zeros(model.dimension))
        assert diag["ok"], f"kvaerno3 fixed ({max_dt}/6) failed: {diag}"
        assert diag["failure_reason"] is None


def test_r2_p1_3b_cold_4_6k_step_and_ramp_accuracy_and_balance():
    """Verify default kvaerno3 fixed (5/6) achieves <0.05 mK and <0.001 mW at stiff 4-6 K."""
    p_step = np.array([0.05, 0.05, 0.10, 0.10, 0.0, 0.0, 0.08, 0.08, 0.02, 0.02, 0.02], dtype=float)
    p_ramp = np.linspace(0.0, 0.1, 11)

    for label, p_levels in (("step", p_step), ("ramp", p_ramp)):
        m_fix = _make_cold_4_6k_fixture(
            p_levels=p_levels, solver="kvaerno3", step_mode="fixed", rtol=1e-8, max_dt_s=5.0, n_sub_jump=6
        )
        m_ref = _make_cold_4_6k_fixture(
            p_levels=p_levels, solver="kvaerno5", step_mode="adaptive", rtol=1e-10, max_dt_s=None, n_sub_jump=None
        )
        z0 = jnp.zeros(m_fix.dimension)
        r_fix = m_fix.forward(z0)
        r_ref = m_ref.forward(z0)
        assert bool(r_fix.ok) and bool(r_ref.ok), f"{label} solve failed"

        max_dt_mk = float(np.max(np.abs(np.asarray(r_fix.temperatures_k) - np.asarray(r_ref.temperatures_k))) * 1e3)
        max_dq_mw = float(np.max(np.abs(np.asarray(m_fix.targets(z0)) - np.asarray(m_ref.targets(z0)))) * 1e3)
        assert max_dt_mk < 0.05, f"cold 4-6 K {label}: max |dT| = {max_dt_mk:.4f} mK >= 0.05 mK"
        assert max_dq_mw < 0.001, f"cold 4-6 K {label}: max |dq| = {max_dq_mw:.6f} mW >= 0.001 mW"

        st = np.asarray(r_fix.states_j, dtype=float)
        bal_w = float(np.max(np.abs((st[:, 4] + st[:, 5] - st[:, 6]) - (st[:, :4].sum(axis=1) - st[0, :4].sum()))) / 200.0)
        assert bal_w <= 1e-6, f"cold 4-6 K {label}: balance {bal_w:.3e} W > 1 uW"


def test_r2_p2_3_decode_roundtrip_10001_points_3_to_315k():
    """Verify conservative 10,001-point [3, 315] K roundtrip bounds: <=5e-12 K (Cu), <=2e-11 K (Cu/SS304)."""
    from cvtl_v2.sciml.physics import _enthalpy_ops

    knots = (4.0, 15.0, 60.0, 300.0)
    _, prefix_fn, enthalpy_cu, decode_cu = _enthalpy_ops(knots)
    alpha = jnp.zeros(len(knots), dtype=jnp.float64)
    pref_cu = prefix_fn(alpha)
    temps = jnp.linspace(3.0, 315.0, 10_001, dtype=jnp.float64)

    h_cu = enthalpy_cu(temps, alpha, pref_cu)
    t_cu_rt = decode_cu(h_cu, alpha, pref_cu)
    err_cu = float(jnp.max(jnp.abs(t_cu_rt - temps)))
    assert err_cu <= 5.0e-12, f"Cu roundtrip error {err_cu:.3e} K > 5e-12 K"

    for m_cu, m_ss, bound in ((0.705, 0.045, 2.0e-11), (0.300, 0.300, 5.0e-11)):
        h_mix = m_cu * enthalpy_cu(temps, alpha, pref_cu) + m_ss * enthalpy_cu.ss304(temps)
        t_mix_rt = decode_cu.mixed(h_mix, m_cu, m_ss, alpha, pref_cu)
        err_mix = float(jnp.max(jnp.abs(t_mix_rt - temps)))
        assert err_mix <= bound, f"Cu/SS304 ({m_cu}/{m_ss}) roundtrip error {err_mix:.3e} K > {bound:.1e} K"


def test_r2_sciml_fixed_5_6_contact_flow_parity():
    """Verify SciML kvaerno3 fixed (5/6) window targets match exact contact_flow balance <= 1 uW."""
    from cvtl_v2.sciml.physics import _enthalpy_ops

    model, _ = _make_multijump_fixture(solver="kvaerno3", step_mode="fixed", rtol=1e-8, max_dt_s=5.0, n_sub_jump=6)
    z0 = jnp.zeros(model.dimension)
    run = model.forward(z0)
    assert bool(run.ok)

    # Compare model.targets(z0) [q_c, q_c - B_obj] against exact discrete enthalpy + heater energy
    # balance on the exact same windows and units (identical to tools/contact_flow window balance).
    times = np.asarray(model.times_s, dtype=float)
    st = np.asarray(run.states_j, dtype=float)
    t_k = np.asarray(run.temperatures_k, dtype=float)
    targets = np.asarray(model.targets(z0), dtype=float)

    _, prefix_fn, enthalpy_cu, _ = _enthalpy_ops(model.knots_k)
    alpha = jnp.zeros(len(model.knots_k), dtype=jnp.float64)
    pref_cu = prefix_fn(alpha)
    lo_cu = (
        float(model.assembly[0]) * float(pref_cu[0])
        + float(model.assembly[1]) * float(pref_cu[0])
        + 0.045 * float(enthalpy_cu.prefix_ss[0])
        + float(model.assembly[2]) * float(pref_cu[0])
    )

    for w_idx, (t_a, t_b) in enumerate(model.windows_s):
        ia = int(np.searchsorted(times, t_a))
        ib = int(np.searchsorted(times, t_b))
        dt_w = float(times[ib] - times[ia])
        # Exact piecewise-constant heater energy over [t_a, t_b]
        e_h = float(np.sum(model.forcing[ia:ib, 3] * np.diff(times[ia : ib + 1])))
        # Exact total enthalpy change from decoded temperatures (Cu + SS304 + heater nodes)
        dh_nodes = float(st[ib, :4].sum() - st[ia, :4].sum())
        e_rad = float(st[ib, 5] - st[ia, 5])
        # Verify decoded T -> H roundtrip matches relative state enthalpy on the copper nodes
        h_cu_a = (
            float(model.assembly[0]) * float(enthalpy_cu(jnp.asarray(t_k[ia, 1]), alpha, pref_cu))
            + float(model.assembly[1]) * float(enthalpy_cu(jnp.asarray(t_k[ia, 2]), alpha, pref_cu))
            + 0.045 * float(enthalpy_cu.ss304(jnp.asarray(t_k[ia, 2])))
            + float(model.assembly[2]) * float(enthalpy_cu(jnp.asarray(t_k[ia, 3]), alpha, pref_cu))
            - lo_cu
        )
        assert abs(h_cu_a - float(st[ia, 1:4].sum())) < 1e-8

        qc_minus_b_cf = (e_h - dh_nodes) / dt_w
        qc_cf = (e_h + e_rad - dh_nodes) / dt_w
        assert abs(targets[w_idx, 0] - qc_cf) <= 1e-6, f"window {w_idx} q_c mismatch"
        assert abs(targets[w_idx, 1] - qc_minus_b_cf) <= 1e-6, f"window {w_idx} (q_c-B) mismatch"
