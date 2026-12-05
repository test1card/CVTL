"""Fast unit tests for cvtl_v2.bayes_v2: C-infinity NIST enthalpy/JVP, GP priors, PSIS, AD vs ForwardMode."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import genpareto

from cvtl_v2.bayes_v2 import (
    BayesV2Model,
    _enthalpy_ops,
    _k_diff,
    _psis_khat,
    _simulate_ar1_obs,
    build_gp_prior_cholesky,
    prior_predictive_check,
    verify_gradient_ad_vs_fd,
)


def test_smooth_nist_enthalpy_roundtrip_and_jvp():
    knots = (4.0, 15.0, 60.0, 300.0)
    _, prefix_fn, enthalpy, decode = _enthalpy_ops(knots)
    alpha = jnp.array([0.04, -0.02, 0.03, -0.01])
    prefix = prefix_fn(alpha)

    for temp_k in (2.2, 4.0, 12.5, 60.0, 295.0, 325.0):
        h = enthalpy(jnp.asarray(temp_k), alpha, prefix)
        t_back = float(decode(h, alpha, prefix))
        assert t_back == pytest.approx(temp_k, abs=1e-11)

    # Verify custom_jvp reverse/forward gradient against central finite differences
    h0 = enthalpy(jnp.asarray(14.0), alpha, prefix)
    g_h, g_a = jax.grad(lambda h, a: decode(h, a, prefix_fn(a)), argnums=(0, 1))(h0, alpha)
    eps = 1e-7
    fd_h = (float(decode(h0 + eps, alpha, prefix)) - float(decode(h0 - eps, alpha, prefix))) / (2 * eps)
    assert float(g_h) == pytest.approx(fd_h, rel=1e-7)
    for i in range(4):
        ap, am = alpha.at[i].add(eps), alpha.at[i].add(-eps)
        fd_ai = (float(decode(h0, ap, prefix_fn(ap))) - float(decode(h0, am, prefix_fn(am)))) / (2 * eps)
        assert float(g_a[i]) == pytest.approx(fd_ai, rel=1e-6)

    # Verify C-infinity k_diff JVP
    val, dk = jax.jvp(lambda x: _k_diff(x, jnp.asarray(6.0)), (jnp.asarray(12.0),), (jnp.asarray(1.0),))
    fd_k = (float(_k_diff(jnp.asarray(12.0 + eps), jnp.asarray(6.0))) - float(_k_diff(jnp.asarray(12.0 - eps), jnp.asarray(6.0)))) / (2 * eps)
    assert float(val) > 0.0
    assert float(dk) == pytest.approx(fd_k, rel=1e-7)


def test_gp_prior_cholesky_kernels_and_psis_estimator():
    knots = (4.0, 15.0, 60.0, 300.0)
    for kernel in ("matern12", "matern32", "rbf", "diagonal"):
        chol = build_gp_prior_cholesky(knots, kernel=kernel, other_sds=[0.3, 0.2, 0.1])
        assert chol.shape == (11, 11)
        assert np.allclose(chol, np.tril(chol))
        assert np.all(np.diag(chol) > 0)
        cov = chol @ chol.T
        if kernel != "diagonal":
            assert cov[0, 1] > cov[0, 2] > cov[0, 3] > 0.0
        else:
            assert cov[0, 1] == pytest.approx(0.0)

    rng = np.random.default_rng(42)
    for true_k, lo, hi in ((0.10, -0.05, 0.25), (0.35, 0.20, 0.55), (0.70, 0.50, 0.90)):
        lw = np.log(1.0 + genpareto.rvs(true_k, size=1500, random_state=rng))
        w, khat = _psis_khat(lw)
        assert np.sum(w) == pytest.approx(1.0, abs=1e-12)
        assert lo <= khat <= hi


def test_bayes_v2_balance_ad_vs_forward_and_prior_predictive():
    # Compact cold+step fixture (180 s) for fast CI check of balance <= 1 uW and AD/Fwd < 1e-7
    times = np.arange(0.0, 181.0, 10.0)
    t2 = np.where(times < 90.0, 4.2 + 8.0 * np.exp(-times / 35.0), 4.2 + 8.0 * np.exp(-90.0 / 35.0) + 3.0 * (1.0 - np.exp(-(times - 90.0) / 30.0)))
    t_scr = np.full_like(times, 32.0)
    t_int = np.full_like(times, 30.0)
    power = np.where(times < 90.0, 0.0, 4.0)
    forcing = np.column_stack((t2, t_scr, t_int, power))

    assembly = np.array([0.12, 0.70, 0.15, 10.0, 0.010, 0.045], dtype=float)
    initial_k = np.array([12.5, 12.4, 12.3, 12.2], dtype=float)
    windows = np.array([[20.0, 80.0], [110.0, 170.0]], dtype=float)
    knots = (4.0, 15.0, 60.0, 300.0)
    theta0 = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.3, 0.9, 1.4, 1.7, math.log(3.5), math.log(0.45), math.log(1.5e-3), math.log(2e-3),
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=float,
    )
    chol = build_gp_prior_cholesky(
        knots, alpha_sd=0.04, beta_sd=0.50, kernel="matern12",
        other_sds=[0.3, 0.3, 0.5, 0.5, 0.03, 0.4, 0.4, 0.05, 0.005, 0.02, 0.02, 0.02, 0.30],
    )
    model = BayesV2Model(
        times, forcing, assembly, initial_k, (1, 2, 3), windows, theta0, chol,
        white_sd=0.015, corr_sd=0.02, tau_s=20.0, rtol=1e-7, knots_k=knots, fit_eta=True,
    )
    mask = np.ones((len(times), 3), dtype=bool)
    mask[0, :] = False

    rng = np.random.default_rng(7)
    z0 = np.zeros(model.dimension)
    run = model.forward(jnp.asarray(z0))
    assert bool(run.ok)
    states = np.asarray(run.states_j)
    h_tot = states[:, :4].sum(axis=1)
    bal_w = float(np.max(np.abs((states[:, 4] + states[:, 5] - states[:, 6]) - (h_tot - h_tot[0]))) / 180.0)
    assert bal_w <= 1e-6

    y_obs = _simulate_ar1_obs(model, z0, mask, rng)
    grad_check = verify_gradient_ad_vs_fd(model, rng.normal(0.0, 0.1, model.dimension), y_obs, mask, eps=1e-5)
    assert grad_check["passed_rev_vs_fwd_1e7"], grad_check

    ppc = prior_predictive_check(model, draws=16, seed=1)
    assert ppc["valid_fraction"] == 1.0
