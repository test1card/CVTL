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
    _heater_enthalpy_ops,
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

    # Verify C-infinity k_diff JVP (both default RRR=100 and Matthiessen RRR=30)
    val, dk = jax.jvp(lambda x: _k_diff(x, jnp.asarray(6.0)), (jnp.asarray(12.0),), (jnp.asarray(1.0),))
    fd_k = (float(_k_diff(jnp.asarray(12.0 + eps), jnp.asarray(6.0))) - float(_k_diff(jnp.asarray(12.0 - eps), jnp.asarray(6.0)))) / (2 * eps)
    assert float(val) > 0.0
    assert float(dk) == pytest.approx(fd_k, rel=1e-7)
    val30, dr30 = jax.jvp(
        lambda r: _k_diff(jnp.asarray(20.0), jnp.asarray(6.0), r), (jnp.asarray(30.0),), (jnp.asarray(1.0),)
    )
    fd_r30 = (
        float(_k_diff(jnp.asarray(20.0), jnp.asarray(6.0), jnp.asarray(30.0 + eps)))
        - float(_k_diff(jnp.asarray(20.0), jnp.asarray(6.0), jnp.asarray(30.0 - eps)))
    ) / (2 * eps)
    assert float(val30) < float(_k_diff(jnp.asarray(20.0), jnp.asarray(6.0), jnp.asarray(100.0)))
    assert float(dr30) == pytest.approx(fd_r30, rel=1e-6)

    # Verify nonlinear heater cp_table enthalpy roundtrip and custom_jvp
    h_t = np.array([3.0, 5.0, 10.0, 20.0, 60.0, 150.0, 300.0])
    h_c = 0.025 * np.array([0.15, 0.45, 3.5, 28.0, 330.0, 740.0, 900.0])
    enth_h, dec_h, hi_h = _heater_enthalpy_ops(h_t, h_c)
    assert hi_h > 0.0
    for temp_k in (2.3, 4.0, 12.0, 45.0, 280.0, 325.0):
        hh = enth_h(jnp.asarray(temp_k))
        assert float(dec_h(hh)) == pytest.approx(temp_k, abs=1e-11)
    hh0 = enth_h(jnp.asarray(18.0))
    gh = float(jax.grad(dec_h)(hh0))
    fd_hh = (float(dec_h(hh0 + eps)) - float(dec_h(hh0 - eps))) / (2 * eps)
    assert gh == pytest.approx(fd_hh, rel=1e-7)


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


def test_from_journal_and_passport_c1_schema_and_no_tf_check_leak():
    from pathlib import Path

    from cvtl_v2.bayes_v2 import from_journal_and_passport
    from cvtl_v2.contracts import ContractError, load_passport

    root = Path(__file__).resolve().parents[2]
    passport = load_passport(root / "docs/bench/c1-fixture-passport.template.json")
    passport["assembly_id"] = "C1_TEST_ADAPTER"
    passport["status"] = "owner_accepted"
    passport["branches"] = [
        {"id": "A", "voltage_channel": "U_A", "current_channel": "I_A", "current_sign": 1, "physical_boundary": "heater_sense"},
    ]
    passport["temperatures"]["screens"] = ["T_screen_1"]
    passport["start_s"], passport["end_s"] = 0.0, 200.0

    ts = np.arange(0.0, 201.0, 5.0)
    recs = []
    for t in ts:
        for ch, val in (
            ("T1", 30.0),
            ("T2", 5.0 + 0.01 * t),
            ("Tf_hot", 5.3 + 0.01 * t),
            ("Tf_mid", 5.2 + 0.01 * t),
            ("Tf_tail", 5.1 + 0.01 * t),
            ("Tf_check", 99.0),
            ("T_screen_1", 32.0),
            ("U_A", 0.0 if t < 100 else 5.0),
            ("I_A", -1e-6 if t < 100 else 1.0),
        ):
            recs.append(
                {
                    "channel": ch,
                    "t_s": float(t),
                    "value": float(val),
                    "quality": "good",
                    "aperture_start_s": float(t),
                    "aperture_end_s": float(t),
                    "available_at_s": float(t),
                }
            )
    channels = {
        ch: {"unit": "K" if ch.startswith("T") else ("V" if ch == "U_A" else "A"),
             "location": ch, "reconstruction": "linear" if ch.startswith("T") else "previous",
             "aperture_model": "point", "max_gap_s": 20.0}
        for ch in ("T1", "T2", "Tf_hot", "Tf_mid", "Tf_tail", "Tf_check", "T_screen_1", "U_A", "I_A")
    }
    journal = {
        "schema_version": 1,
        "run_id": "test-c1-adapter",
        "assembly_id": "C1_TEST_ADAPTER",
        "origin": {"kind": "external"},
        "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
        "channels": channels,
        "records": recs,
        "commands": [],
    }

    # Unconfirmed null masses must fail closed
    with pytest.raises(ContractError, match="unknown_object_mass"):
        from_journal_and_passport(journal, passport)

    masses = {"cu_hot_zone": 0.118, "cu_mid_zone": 0.705, "cu_tail_zone": 0.152, "ss_fasteners": 0.045, "heaters_body": 0.025}
    for part in passport["parts"]:
        part["mass_kg"] = masses[part["id"]]

    model, y_obs, mask, meta = from_journal_and_passport(
        journal, passport, grid_step_s=10.0, window_lengths_s=(60.0,), window_step_s=60.0
    )
    assert "Tf_check" not in meta["sensor_names"]
    assert meta["sensor_names"] == ["Tf_hot", "Tf_mid", "Tf_tail"]
    assert meta["sensor_nodes"] == [1, 2, 3]
    assert meta["heater_nonlinear_cp"] is True
    assert meta["fit_rrr"] is True
    assert "ln_RRR" in model.parameter_names
    assert not np.any(np.isclose(y_obs[mask], 99.0))
    assert mask[0].sum() == 0
    run = model.forward(jnp.zeros(model.dimension))
    assert bool(run.ok)
    states = np.asarray(run.states_j)
    h_tot = states[:, :4].sum(axis=1)
    bal_w = float(np.max(np.abs((states[:, 4] + states[:, 5] - states[:, 6]) - (h_tot - h_tot[0]))) / 200.0)
    assert bal_w <= 1e-6
    gchk = verify_gradient_ad_vs_fd(model, np.zeros(model.dimension), y_obs, mask, eps=1e-5)
    assert gchk["passed_rev_vs_fwd_1e7"], gchk
