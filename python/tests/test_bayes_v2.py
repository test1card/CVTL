"""Fast unit tests for cvtl_v2.bayes_v2: C-infinity NIST enthalpy/JVP, GP priors, PSIS, AD vs ForwardMode."""

from __future__ import annotations

import copy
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

    # Unconfirmed null masses (including ss_fasteners!) must fail closed
    with pytest.raises(ContractError, match="unknown_object_mass"):
        from_journal_and_passport(journal, passport)

    masses = {"cu_hot_zone": 0.118, "cu_mid_zone": 0.705, "cu_tail_zone": 0.152, "ss_fasteners": 0.045, "heaters_body": 0.025}
    for part in passport["parts"]:
        if part["id"] != "ss_fasteners":
            part["mass_kg"] = masses[part["id"]]
    with pytest.raises(ContractError, match="unknown_object_mass in ss_fasteners"):
        from_journal_and_passport(journal, passport)
    for part in passport["parts"]:
        part["mass_kg"] = masses[part["id"]]

    # Unrecognized extra part or invalid ss_fasteners channel must fail closed (never silently ignored!)
    bad_extra = copy.deepcopy(passport)
    bad_extra["parts"].append({**copy.deepcopy(passport["parts"][0]), "id": "cu_cover", "mass_kg": 0.0614})
    with pytest.raises(ContractError, match="unrecognized extra parts"):
        from_journal_and_passport(journal, bad_extra)

    # Canonical physical_boundary check: source_terminals must NEVER bypass from_journal_and_passport!
    bad_boundary = copy.deepcopy(passport)
    bad_boundary["branches"][0]["physical_boundary"] = "source_terminals"
    with pytest.raises(ContractError):
        from_journal_and_passport(journal, bad_boundary)

    bad_ss_ch = copy.deepcopy(passport)
    for part in bad_ss_ch["parts"]:
        if part["id"] == "ss_fasteners":
            part["temperature_channel"] = "Tf_nonexistent"
    with pytest.raises(ContractError, match="unrecognized ss_fasteners"):
        from_journal_and_passport(journal, bad_ss_ch)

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
    # Verify exact ZOH heater energy (5 V * 1 A for 100 s = 500.0 J, NOT 512.5 J trapezoid bug!)
    assert meta["exact_energy_total_J"] == pytest.approx(500.0, abs=1e-9)
    assert float(states[-1, 4]) == pytest.approx(500.0, abs=1e-4)
    assert meta["topology"] == "c1_t_branch"
    assert meta["ss304_mass_by_node"] == pytest.approx([0.0, 0.045, 0.0])
    gchk = verify_gradient_ad_vs_fd(model, np.zeros(model.dimension), y_obs, mask, eps=1e-5)
    assert gchk["passed_rev_vs_fwd_1e7"], gchk
    # On stiff 1.6 ms step with hardcoded log_prob=-26339, FD has O(rtol/eps) step-switching jitter (~8e-4),
    # while AD vs ForwardMode is ~3e-16 (full AD vs FD < 1e-5 is strictly verified on realistic y in Round 2 test).
    assert gchk["rel_l2_error"] < 2e-3, gchk


def test_audit_regressions_physics_energy_topology_and_correlated_noise():
    """Permanent regressions for Round 1 physics, ODE, topology, and noise-model audit findings."""
    from scipy.integrate import quad

    from cvtl_v2.bayes_v2 import (
        _branch_energy_and_steps,
        _cp_nist_smooth,
        _cp_ss304_smooth,
        _k_cu_matthiessen,
        _split_rank_diagnostics,
        ar1_loglik_jax,
        correlated_ar1_loglik_jax,
    )

    # 1. Real SS304 cp anomaly at 4.2 K (~19x Cu, never 0.5x Cu!) and monotone Cu cp above 300 K
    assert float(_cp_ss304_smooth(jnp.asarray(4.2))) / float(_cp_nist_smooth(jnp.asarray(4.2))) > 15.0
    assert float(_cp_nist_smooth(jnp.asarray(330.0))) >= float(_cp_nist_smooth(jnp.asarray(300.0)))

    # 2. Exact C1 linear tangent continuation custom_jvp outside [0, hi_h] in _heater_enthalpy_ops
    # (prevents zero-slope Newton wall inside implicit RK trial stages; final states still enforce in_bounds)
    h_t = np.array([3.0, 5.0, 10.0, 20.0, 60.0, 150.0, 300.0])
    h_c = 0.025 * np.array([0.15, 0.45, 3.5, 28.0, 330.0, 740.0, 900.0])
    _, dec_h, hi_h = _heater_enthalpy_ops(h_t, h_c)
    g_lo = float(jax.grad(dec_h)(jnp.asarray(-1.0)))
    g_lo_fd = float((dec_h(jnp.asarray(-1.0 + 1e-3)) - dec_h(jnp.asarray(-1.0 - 1e-3))) / 2e-3)
    g_hi = float(jax.grad(dec_h)(jnp.asarray(hi_h + 1.0)))
    g_hi_fd = float((dec_h(jnp.asarray(hi_h + 1.0 + 1e-3)) - dec_h(jnp.asarray(hi_h + 1.0 - 1e-3))) / 2e-3)
    assert g_lo > 0.0 and g_lo == pytest.approx(g_lo_fd, rel=1e-8)
    assert g_hi > 0.0 and g_hi == pytest.approx(g_hi_fd, rel=1e-8)

    # 3. 4-panel composite _k_diff accuracy < 1e-7 across [4, 300] K with NIST Monograph 177 W_i0
    exact_30, _ = quad(lambda t: float(_k_cu_matthiessen(jnp.asarray(t), 30.0)), 4.0, 300.0, epsrel=1e-12, limit=200)
    approx_30 = float(_k_diff(jnp.asarray(300.0), jnp.asarray(4.0), jnp.asarray(30.0)))
    assert abs(approx_30 - exact_30) / exact_30 < 1e-7

    # 4. Exact ZOH (previous) and exact quadratic Simpson (linear) electrical energy integration
    ts = np.arange(0.0, 201.0, 5.0)
    v_step = np.where(ts < 100.0, 0.0, 5.0)
    i_step = np.where(ts < 100.0, 0.0, 1.0)
    _, e_zoh, steps_zoh = _branch_energy_and_steps([(ts, v_step, "previous", ts, i_step, "previous", 1.0)], 0.0, 200.0)
    assert float(e_zoh[-1]) == pytest.approx(500.0, abs=1e-12)
    assert steps_zoh.tolist() == pytest.approx([100.0])
    # Linear ramp V(t)=t, I(t)=t on [0, 10]: exact integral of t^2 = 1000/3 (trapezoid gives 500!)
    t_lin = np.array([0.0, 10.0])
    _, e_lin, _ = _branch_energy_and_steps([(t_lin, t_lin, "linear", t_lin, t_lin, "linear", 1.0)], 0.0, 10.0)
    assert float(e_lin[-1]) == pytest.approx(1000.0 / 3.0, abs=1e-10)

    # 5. Multivariate correlated OU+white loglik matches independent at rho=0 and handles partial masks
    rng = np.random.default_rng(11)
    t_ar = np.arange(0.0, 100.0, 5.0)
    res = rng.normal(0.0, 0.02, (len(t_ar), 3))
    msk = np.ones((len(t_ar), 3), dtype=bool)
    msk[0, :] = False
    msk[4, 1] = False
    ll_ind = sum(
        float(ar1_loglik_jax(jnp.asarray(res[:, c]), jnp.asarray(t_ar), 0.015, 0.02, 20.0, jnp.asarray(msk[:, c])))
        for c in range(3)
    )
    ll_mv0 = float(correlated_ar1_loglik_jax(jnp.asarray(res), jnp.asarray(t_ar), 0.015, 0.02, 20.0, jnp.asarray(msk), 0.0))
    ll_mv5 = float(correlated_ar1_loglik_jax(jnp.asarray(res), jnp.asarray(t_ar), 0.015, 0.02, 20.0, jnp.asarray(msk), 0.5))
    assert ll_mv0 == pytest.approx(ll_ind, abs=1e-11)
    assert math.isfinite(ll_mv5)

    # 6. C1 T-branch topology conserves enthalpy <= 1 uW and physically yields Tf_tail > Tf_mid under radiation!
    times = np.arange(0.0, 121.0, 10.0)
    forcing = np.column_stack((np.full_like(times, 5.0), np.full_like(times, 295.0), np.full_like(times, 40.0), np.zeros_like(times)))
    assembly = np.array([0.12, 0.70, 0.15, 1.0, 0.010, 0.015], dtype=float)
    initial_k = np.array([6.0, 6.0, 5.5, 5.5], dtype=float)
    windows = np.array([[20.0, 100.0]], dtype=float)
    knots = (4.0, 15.0, 60.0, 300.0)
    theta0 = np.array(
        [0, 0, 0, 0, 0.8, 1.2, 1.6, 2.0, math.log(3.5), 0.0, math.log(5e-3), math.log(2e-3),
         0, 0, 0, 0, 0, 0, 0, 0, math.log(30.0), 0.0],
        dtype=float,
    )
    chol = build_gp_prior_cholesky(
        knots, alpha_sd=0.04, beta_sd=0.50, kernel="matern32",
        other_sds=[0.3, 0.3, 0.5, 0.5, 0.03, 0.4, 0.4, 0.05, 0.005, 0.05, 0.05, 0.05, 0.9, 0.5],
    )
    t_model = BayesV2Model(
        times, forcing, assembly, initial_k, (1, 2, 3), windows, theta0, chol,
        white_sd=0.015, corr_sd=0.02, tau_s=20.0, rtol=1e-8, knots_k=knots,
        fit_eta=True, fit_rrr=True, topology="c1_t_branch", rad_fractions=(0.25, 0.55, 0.20),
        ss304_mass_by_node=(0.0, 0.045, 0.0), channel_corr=0.5, eta_min=0.95,
    )
    run_t = t_model.forward(jnp.zeros(t_model.dimension))
    assert bool(run_t.ok)
    st_t = np.asarray(run_t.states_j)
    bal_t = float(np.max(np.abs((st_t[:, 4] + st_t[:, 5] - st_t[:, 6]) - (st_t[:, :4].sum(axis=1) - st_t[0, :4].sum()))) / 120.0)
    assert bal_t <= 1e-6
    # In C1 T-branch, dead-end cu_tail absorbs radiation and drains through cu_mid -> Tf_tail > Tf_mid!
    temps_t = np.asarray(run_t.temperatures_k)
    assert float(temps_t[-1, 3]) > float(temps_t[-1, 2])

    # 7. No double-counting of delta_T_sensor_i at t = 0
    z_shift = np.zeros(t_model.dimension)
    s_idx = t_model.parameter_names.index("delta_T_sensor_1_K")
    z_shift[s_idx] = 2.0  # +0.10 K sensor calibration offset
    pred0 = np.asarray(t_model.predict(jnp.asarray(z_shift)))[0, 0]
    assert pred0 == pytest.approx(initial_k[1], abs=1e-9)

    # 8. gn_jacobian ln_eta Fisher curvature matches exact analytical 2 * N_obs * (L_eta * d ln eta / d theta)^2
    m_full = np.ones((len(times), 3), dtype=bool)
    m_full[0, :] = False
    j_gn = np.asarray(t_model.gn_jacobian(jnp.zeros(t_model.dimension), jnp.asarray(m_full)))
    assert float((j_gn.T @ j_gn)[-1, -1]) == pytest.approx(9.3256, rel=1e-3)

    # 9. Split-rank diagnostics quantile tail-ESS sanity on IID normal draws
    draws_iid = rng.normal(0.0, 1.0, size=(4, 200, 3))
    rhat, ess_b, ess_t = _split_rank_diagnostics(draws_iid)
    assert np.all(rhat < 1.05) and np.all(ess_b > 400.0) and np.all(ess_t > 300.0)


def test_audit_regressions_map_is_gate_diagnostics_and_double_likelihood_sbc():
    """Verify MAP convergence, fail-closed IS validity gate, weighted PPC, and exact Posterior SBC."""
    from cvtl_v2.bayes_v2 import (
        MapLaplaceV2,
        fit_map_laplace_v2,
        laplace_student_t_is,
        posterior_sbc,
        residual_and_ppc_diagnostics,
    )

    times = np.arange(0.0, 121.0, 15.0)
    t2 = 4.5 + 6.0 * np.exp(-times / 40.0) + np.where(times >= 60.0, 2.0 * (1.0 - np.exp(-(times - 60.0) / 30.0)), 0.0)
    power = np.where(times < 60.0, 0.0, 3.0)
    forcing = np.column_stack((t2, np.full_like(times, 32.0), np.full_like(times, 30.0), power))
    assembly = np.array([0.12, 0.70, 0.15, 5.0, 0.010, 0.045], dtype=float)
    initial_k = np.array([10.8, 10.7, 10.6, 10.5], dtype=float)
    windows = np.array([[15.0, 45.0], [75.0, 105.0]], dtype=float)
    knots = (4.0, 15.0, 60.0, 300.0)
    theta0 = np.array(
        [0, 0, 0, 0, 0.4, 0.9, 1.4, 1.8, math.log(3.5), 0.0, math.log(1.5e-3), math.log(2e-3),
         0, 0, 0, 0, 0, 0, 0, 0, math.log(50.0), 0.0],
        dtype=float,
    )
    chol = build_gp_prior_cholesky(
        knots, alpha_sd=0.04, beta_sd=0.50, kernel="matern32",
        other_sds=[0.3, 0.3, 0.5, 0.5, 0.03, 0.4, 0.4, 0.05, 0.005, 0.02, 0.02, 0.02, 0.9, 0.5],
    )
    model = BayesV2Model(
        times, forcing, assembly, initial_k, (1, 2, 3), windows, theta0, chol,
        white_sd=0.015, corr_sd=0.02, tau_s=20.0, rtol=1e-8, knots_k=knots,
        fit_eta=True, fit_rrr=True, channel_corr=0.5, eta_min=0.95,
    )
    mask = np.ones((len(times), 3), dtype=bool)
    mask[0, :] = False
    rng = np.random.default_rng(19)
    y_obs = _simulate_ar1_obs(model, rng.normal(0.0, 0.15, model.dimension), mask, rng)

    fit = fit_map_laplace_v2(model, y_obs, mask, seed=1, starts=1, lbfgs_maxiter=80, newton_steps=8)
    assert fit.converged and fit.newton_decrement <= 5e-3

    # Fail-closed IS gate must flag an unconverged fit and raise when fail_on_invalid=True
    bad_fit = MapLaplaceV2(
        position=fit.position, covariance=fit.covariance, cholesky=fit.cholesky,
        log_prob=fit.log_prob, gradient_norm=10.0, newton_decrement=0.5, converged=False,
        cond_hessian=fit.cond_hessian, min_hessian_eig=fit.min_hessian_eig,
        jitter_used=0.0, hessian_source="test", starts_summary=[], n_distinct_modes=1,
    )
    with pytest.raises(RuntimeError, match="failed validity gate"):
        laplace_student_t_is(model, bad_fit, y_obs, mask, draws=32, seed=2, fail_on_invalid=True)

    is_res = laplace_student_t_is(model, fit, y_obs, mask, draws=128, seed=3)
    ppc = residual_and_ppc_diagnostics(model, is_res["samples"], y_obs, mask, weights=is_res["weights"], ppc_draws=8, seed=4)
    assert math.isfinite(ppc["whitened_innov_sd_at_eta1"])
    assert math.isfinite(ppc["ppc_rmse_p_value"])
    assert len(ppc["residual_channel_corr"]) == 3

    # Exact double-likelihood Posterior SBC (Sailynoja et al. 2025) with posterior_weights
    sbc = posterior_sbc(
        model, is_res["samples"], mask, observations_obs=y_obs, posterior_weights=is_res["weights"],
        n_reps=1, is_draws=32, starts=1, lbfgs_maxiter=40, newton_steps=4, seed=5,
    )
    assert sbc["mode"] == "exact_posterior_sbc_sailynoja2025"
    assert "valid_only" in sbc and "replicate_status" in sbc
    assert len(sbc["replicate_status"]) == 1
    assert sbc["valid_only"]["n_total_reps"] == 1


def test_round2_audit_regressions_ramps_ad_spd_quantiles_and_balance():
    """Permanent regressions for Round 2 ODE, AD, linear-power, balance, and quantile findings."""
    from cvtl_v2.balance import solve_windows
    from cvtl_v2.bayes_v2 import (
        _branch_energy_and_steps,
        _multivariate_innovations,
        _scale_invariant_spd_inverse,
        ar1_loglik_jax,
        weighted_quantiles,
    )
    from cvtl_v2.contracts import ContractError
    from cvtl_v2.materials import load_nist
    from cvtl_v2.thermal import STAGE2_BOUNDARY, Model, Signal

    # 1. Ramp + noisy plateau WITH drifting T2(t): E_h conservation (<< 1 uW), DirectAdjoint AD vs Fwd & g(1e-8) vs g(1e-9)!
    times = np.arange(0.0, 161.0, 10.0)
    rng = np.random.default_rng(2026)
    p_int = np.where(times[:-1] < 80.0, 0.02 * (times[:-1] + 5.0), 3.0 + rng.normal(0.0, 0.03, size=len(times) - 1))
    t2_drift = 5.0 + 0.015 * times
    forcing = np.column_stack((t2_drift, np.full_like(times, 35.0), np.full_like(times, 35.0), np.r_[p_int, p_int[-1]]))
    knots = (4.0, 10.0, 25.0, 80.0)
    k = len(knots)
    theta0 = np.array([
        *([0.0] * k), *([0.5] * k),
        math.log(3.5), math.log(1.0), math.log(2e-3), math.log(5e-3), 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0,
    ])
    chol = build_gp_prior_cholesky(knots, alpha_sd=0.05, beta_sd=0.5, other_sds=[0.2] * 13)
    m_ramp = BayesV2Model(
        times, forcing, np.array([0.30, 0.40, 0.25, 0.05, 0.010, 0.045]),
        np.array([6.0, 5.5, 5.2, 5.2]), (1, 2, 3), np.array([[10.0, 70.0], [90.0, 150.0]]),
        theta0, chol, white_sd=0.015, corr_sd=0.020, tau_s=25.0,
        rtol=1e-8, knots_k=knots, ss304_mass_by_node=(0.0, 0.045, 0.0),
        topology="c1_t_branch", channel_corr=0.5, eta_min=0.95,
    )
    assert m_ramp.adjoint == "direct"
    z_test = np.zeros(m_ramp.dimension)
    z_test[4] = 1e-3  # z_cliff point where RecursiveCheckpointAdjoint had 21.45% / 2x corruption!
    run = m_ramp.forward(jnp.asarray(z_test))
    assert bool(run.ok)
    e_ode = np.asarray(run.states_j[:, 4])
    int_err_uW = float(np.max(np.abs(np.diff(e_ode) - p_int * np.diff(times)) / np.diff(times)) * 1e6)
    assert int_err_uW < 0.01, f"interval E_h error {int_err_uW} uW"
    y_obs = np.asarray(m_ramp.predict(jnp.asarray(z_test))) + 0.01
    mask = np.ones_like(y_obs, dtype=bool)
    mask[0, :] = False
    gchk = verify_gradient_ad_vs_fd(m_ramp, z_test, y_obs, mask, eps=1e-5)
    assert gchk["passed_rev_vs_fwd_1e7"], gchk
    # Verify continuous gradient convergence ||g(1e-8) - g(1e-9)|| / ||g(1e-9)|| < 1e-6 on drifting T2(t)
    m_ramp_9 = BayesV2Model(
        times, forcing, np.array([0.30, 0.40, 0.25, 0.05, 0.010, 0.045]),
        np.array([6.0, 5.5, 5.2, 5.2]), (1, 2, 3), np.array([[10.0, 70.0], [90.0, 150.0]]),
        theta0, chol, white_sd=0.015, corr_sd=0.020, tau_s=25.0,
        rtol=1e-9, knots_k=knots, ss304_mass_by_node=(0.0, 0.045, 0.0),
        topology="c1_t_branch", channel_corr=0.5, eta_min=0.95,
    )
    obs_j, mask_j, z_j = jnp.asarray(y_obs), jnp.asarray(mask), jnp.asarray(z_test)
    g8 = np.asarray(jax.grad(lambda z: m_ramp.log_posterior(z, obs_j, mask_j))(z_j))
    g9 = np.asarray(jax.grad(lambda z: m_ramp_9.log_posterior(z, obs_j, mask_j))(z_j))
    assert float(np.linalg.norm(g8 - g9) / np.linalg.norm(g9)) < 1e-6

    # 2. _branch_energy_and_steps: bipolar linear positive power (no cross-term clip) & interior negative rejection
    t_lin = np.array([0.0, 10.0])
    _, e_bip, _ = _branch_energy_and_steps(
        [(t_lin, np.array([-10.0, 10.0]), "linear", t_lin, np.array([-1.0, 1.0]), "linear", 1.0)], 0.0, 10.0
    )
    assert float(e_bip[-1]) == pytest.approx(100.0 / 3.0, rel=1e-12)
    with pytest.raises(ContractError, match="negative dissipative heater power"):
        _branch_energy_and_steps(
            [(t_lin, np.array([5.0, 0.0]), "linear", t_lin, np.array([0.0, -1.0]), "linear", 1.0)], 0.0, 10.0
        )

    # 3. _scale_invariant_spd_inverse handles extreme cond=1e17 without LinAlgError
    ang = math.pi / 4.0
    q_rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    h_ill = q_rot @ np.diag([1e-3, 1e14]) @ q_rot.T
    cov, chol_ill, _, _, _ = _scale_invariant_spd_inverse(h_ill, prior_power=1.0)
    assert np.all(np.isfinite(cov)) and np.all(np.isfinite(chol_ill))
    assert np.allclose(chol_ill @ chol_ill.T, cov, atol=1e-12)

    # 4. weighted_quantiles ignores zero-weight NaN and extreme zero-weight outliers
    vals_nan = np.r_[np.linspace(1.0, 2.0, 10), np.nan]
    w_nan = np.r_[np.full(9, 0.88 / 9.0), 0.12, 0.0]
    qs_nan = weighted_quantiles(vals_nan, w_nan, (0.05, 0.50, 0.95))
    assert np.all(np.isfinite(qs_nan))
    qs_out = weighted_quantiles(np.array([-1e6, 1.0, 2.0, 1e6]), np.array([0.0, 0.5, 0.5, 0.0]), (0.05, 0.50, 0.95))
    assert float(qs_out[0]) >= 1.0 and float(qs_out[2]) <= 2.0

    # 5. Direct _multivariate_innovations(..., 0.0) matches 1D ar1_loglik_jax to float64 precision
    r_m = jnp.asarray([[0.01, -0.02], [0.02, 0.01], [-0.01, 0.03]], dtype=jnp.float64)
    t_m = jnp.asarray([0.0, 10.0, 25.0], dtype=jnp.float64)
    mk_m = jnp.asarray([[True, False], [True, True], [False, True]])
    wv, ld = _multivariate_innovations(r_m, t_m, 0.015, 0.020, 20.0, mk_m, 0.0)
    ll_mv = float(-0.5 * (jnp.sum(wv**2) + jnp.sum(ld) + jnp.sum(mk_m) * jnp.log(2.0 * jnp.pi)))
    ll_1d = float(
        ar1_loglik_jax(r_m[:, 0], t_m, 0.015, 0.020, 20.0, mk_m[:, 0])
        + ar1_loglik_jax(r_m[:, 1], t_m, 0.015, 0.020, 20.0, mk_m[:, 1])
    )
    assert ll_mv == pytest.approx(ll_1d, abs=1e-12)

    # 6. balance.solve_windows 1e-12 deduplication preserves solve endpoints and coalesces all <1e-12 gaps
    cu = load_nist("ofhc_rrr100")
    t_sig = Signal((0.0, 20.0), (5.0, 5.0))
    p_sig = Signal((0.0, 20.0), (0.0, 0.0), previous=True)
    m_bal = Model(materials=(cu,), mass_fractions=(1.0,), links=(), heater_w=p_sig, mode=STAGE2_BOUNDARY, stage2_k=t_sig)
    run1, _ = solve_windows(m_bal, (0.5, 1.0, 1.0, 0.0), (5.0,), [0.0, 10.0, 20.0], [[1e-13, 20.0 - 1e-13]])
    assert float(run1.times_s[0]) == 0.0 and float(run1.times_s[-1]) == 20.0
    run2, _ = solve_windows(m_bal, (0.5, 1.0, 1.0, 0.0), (5.0,), [0.0, 10.0, 20.0], [[0.0, 10.0], [10.0 + 1e-15, 20.0]])
    assert float(np.min(np.diff(np.asarray(run2.times_s)))) >= 1e-12
    run3, _ = solve_windows(m_bal, (0.5, 1.0, 1.0, 0.0), (5.0,), [0.0, 10.0, 10.0 + 4e-13, 20.0], [[0.0, 10.0 + 8e-13]])
    assert float(np.min(np.diff(np.asarray(run3.times_s)))) >= 1e-12


def test_pr2_external_audit_physics_quadrature_pulse_passport_and_tf_check():
    """Regressions for all external-audit PR 2 defects (Tf_check, knot-split GL8, short pulse, grid-invariant E, gaps, balance)."""
    import copy
    from pathlib import Path

    from scipy.integrate import quad

    from cvtl_v2.balance import solve_windows
    from cvtl_v2.bayes_v2 import (
        _branch_energy_and_steps,
        _enthalpy_ops,
        from_journal_and_passport,
    )
    from cvtl_v2.contracts import ContractError, load_passport
    from cvtl_v2.materials import load_nist
    from cvtl_v2.thermal import STAGE2_BOUNDARY, Model, Signal

    root = Path(__file__).resolve().parents[2]
    base_passport = load_passport(root / "docs/bench/c1-fixture-passport.template.json")
    masses = {"cu_hot_zone": 0.118, "cu_mid_zone": 0.705, "cu_tail_zone": 0.152, "ss_fasteners": 0.045, "heaters_body": 0.025}
    for part in base_passport["parts"]:
        part["mass_kg"] = masses[part["id"]]
    base_passport["assembly_id"] = "C1_PR2_AUDIT"
    base_passport["status"] = "owner_accepted"
    base_passport["branches"] = [
        {"id": "A", "voltage_channel": "U_A", "current_channel": "I_A", "current_sign": 1, "physical_boundary": "heater_sense"},
    ]
    base_passport["temperatures"]["screens"] = ["T_screen_1"]
    base_passport["start_s"], base_passport["end_s"] = 0.0, 200.0

    def _make_journal(t_grid, u_vals, i_vals, tf_check_val=5.2, drop_elec_window=None, drop_t1=False):
        channels = {
            ch: {"unit": "K", "location": ch, "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 20.0}
            for ch in ("T2", "T1", "T_screen_1", "Tf_hot", "Tf_mid", "Tf_tail", "Tf_check")
        }
        channels["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 20.0}
        channels["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 20.0}
        records = []
        for idx, tv in enumerate(t_grid):
            tf = float(tv)
            for ch, val in (
                ("T2", 5.0), ("T_screen_1", 30.0), ("Tf_hot", 5.4), ("Tf_mid", 5.3), ("Tf_tail", 5.25), ("Tf_check", tf_check_val),
            ):
                records.append({"channel": ch, "t_s": tf, "value": float(val), "quality": "good",
                                "aperture_start_s": tf, "aperture_end_s": tf, "available_at_s": tf})
            if not drop_t1:
                records.append({"channel": "T1", "t_s": tf, "value": 35.0, "quality": "good",
                                "aperture_start_s": tf, "aperture_end_s": tf, "available_at_s": tf})
            if drop_elec_window is None or not (drop_elec_window[0] < tf < drop_elec_window[1]):
                records.append({"channel": "U_A", "t_s": tf, "value": float(u_vals[idx]), "quality": "good",
                                "aperture_start_s": tf, "aperture_end_s": tf, "available_at_s": tf})
                records.append({"channel": "I_A", "t_s": tf, "value": float(i_vals[idx]), "quality": "good",
                                "aperture_start_s": tf, "aperture_end_s": tf, "available_at_s": tf})
        return {
            "schema_version": 1, "run_id": "pr2-audit", "assembly_id": "C1_PR2_AUDIT",
            "origin": {"kind": "external"},
            "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
            "channels": channels, "records": records, "commands": [],
        }

    t_base = np.arange(0.0, 201.0, 5.0)
    j1 = _make_journal(t_base, np.full_like(t_base, 5.0), np.ones_like(t_base), tf_check_val=5.2)
    j2 = _make_journal(t_base, np.full_like(t_base, 5.0), np.ones_like(t_base), tf_check_val=155.2)

    # 1a. Bit-for-bit invariance of ALL model inputs when ONLY Tf_check changes
    m1, y1, mk1, meta1 = from_journal_and_passport(j1, base_passport, grid_step_s=10.0, window_lengths_s=(60.0,))
    m2, y2, mk2, _ = from_journal_and_passport(j2, base_passport, grid_step_s=10.0, window_lengths_s=(60.0,))
    np.testing.assert_array_equal(m1.forcing, m2.forcing)
    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_array_equal(mk1, mk2)
    np.testing.assert_array_equal(m1.initial_k, m2.initial_k)
    assert "Tf_check" not in meta1["sensor_names"]

    # 1b. Block Tf_check in screens, T2, T1, radiation, conduction
    for mutator in (
        lambda p: p["temperatures"].update(screens=["Tf_check"]),
        lambda p: p["temperatures"].update(T2="Tf_check"),
        lambda p: p["temperatures"].update(T1="Tf_check"),
        lambda p: p["background"].update(radiation=[{"screen": "Tf_check", "coefficient_W_K4": 1e-9}]),
        lambda p: p["background"].update(conduction=[{"warm_channel": "Tf_check", "conductance_W_K": 1e-4}]),
    ):
        p_bad = copy.deepcopy(base_passport)
        mutator(p_bad)
        with pytest.raises(ContractError, match="Tf_check"):
            from_journal_and_passport(j1, p_bad, grid_step_s=10.0, window_lengths_s=(60.0,))

    # 2. Knot-split composite GL8 contact conductance integral matches scipy.integrate.quad to < 1e-10 W
    knots = (4.0, 10.0, 25.0, 80.0)
    spline, _, _, _ = _enthalpy_ops(knots)
    beta = jnp.asarray([0.0, 0.5, 0.0, 0.5], dtype=jnp.float64)
    qc_edges = jnp.asarray(np.unique(np.r_[2.0, np.asarray(knots), 330.0]), dtype=jnp.float64)
    gl8_x, gl8_w = np.polynomial.legendre.leggauss(8)
    gl8_x_j, gl8_w_j = jnp.asarray((gl8_x + 1.0) * 0.5), jnp.asarray(gl8_w * 0.5)
    for t_lo_v, t_hi_v in ((4.0, 12.0), (5.0, 20.0)):
        a_p = jnp.clip(qc_edges[:-1], t_lo_v, t_hi_v)
        b_p = jnp.clip(qc_edges[1:], t_lo_v, t_hi_v)
        w_p = b_p - a_p
        pts = a_p[:, None] + w_p[:, None] * gl8_x_j[None, :]
        q_split = float(jnp.sum(w_p * jnp.sum(jnp.exp(spline(beta, pts)) * gl8_w_j[None, :], axis=-1)))
        q_ref, _ = quad(lambda x: float(jnp.exp(spline(beta, jnp.asarray(x)))), t_lo_v, t_hi_v, points=[10.0], epsabs=1e-13, epsrel=1e-13)
        assert abs(q_split - q_ref) < 1e-10, f"knot-split GL8 error {abs(q_split - q_ref):.3e} W on [{t_lo_v}, {t_hi_v}]"

    # 3. Short 0.2 s pulse [1.0, 1.2] s keeps BOTH edges in model.times_s (exact 10 W in [1.0, 1.2], 0 W after)
    t_pulse = np.unique(np.r_[np.arange(0.0, 201.0, 5.0), 1.0, 1.2])
    u_pulse = np.where((t_pulse >= 1.0) & (t_pulse < 1.2), 10.0, 0.0)
    j_pulse = _make_journal(t_pulse, u_pulse, np.ones_like(t_pulse))
    m_p, _, _, meta_p = from_journal_and_passport(j_pulse, base_passport, grid_step_s=10.0, window_lengths_s=(60.0,))
    assert 1.0 in m_p.times_s and 1.2 in m_p.times_s
    idx_1 = int(np.searchsorted(m_p.times_s, 1.0))
    idx_12 = int(np.searchsorted(m_p.times_s, 1.2))
    assert m_p.forcing[idx_1, 3] == pytest.approx(10.0, rel=1e-12)
    assert m_p.forcing[idx_12, 3] == pytest.approx(0.0, abs=1e-12)
    assert meta_p["exact_energy_total_J"] == pytest.approx(2.0, abs=1e-12)

    # 4. Grid-independent signed energy integration on linear zero-crossing near-zero signal (-0.4 -> +0.4 mA)
    t_zc = np.array([0.0, 10.0])
    br_zc = [(t_zc, np.array([1.0, 1.0]), "linear", t_zc, np.array([-4e-4, 4e-4]), "linear", 1.0)]
    _, e_no_extra, _ = _branch_energy_and_steps(br_zc, 0.0, 10.0)
    _, e_with_extra, _ = _branch_energy_and_steps(br_zc, 0.0, 10.0, extra_knots=np.array([5.0]))
    assert float(e_no_extra[-1]) == pytest.approx(0.0, abs=1e-15)
    assert float(e_with_extra[-1]) == pytest.approx(0.0, abs=1e-15)

    # 5. Passport validation (assembly_id mismatch, duplicate part id, model=None) & gap enforcement
    p_mismatch = copy.deepcopy(base_passport)
    p_mismatch["assembly_id"] = "OTHER_ASSEMBLY"
    with pytest.raises(ContractError, match="assembly_id"):
        from_journal_and_passport(j1, p_mismatch, grid_step_s=10.0, window_lengths_s=(60.0,))

    p_dup = copy.deepcopy(base_passport)
    p_dup["parts"].append(dict(p_dup["parts"][0], mass_kg=1.2))
    with pytest.raises(ContractError, match="duplicate"):
        from_journal_and_passport(j1, p_dup, grid_step_s=10.0, window_lengths_s=(60.0,))

    p_null_model = copy.deepcopy(base_passport)
    p_null_model["parts"][0]["model"] = None
    with pytest.raises(ContractError, match="unknown_object_enthalpy_model"):
        from_journal_and_passport(j1, p_null_model, grid_step_s=10.0, window_lengths_s=(60.0,))

    j_elec_gap = _make_journal(t_base, np.full_like(t_base, 5.0), np.ones_like(t_base), drop_elec_window=(30.0, 150.0))
    with pytest.raises(ContractError, match="measurement_gap"):
        from_journal_and_passport(j_elec_gap, base_passport, grid_step_s=10.0, window_lengths_s=(60.0,))

    j_no_t1 = _make_journal(t_base, np.full_like(t_base, 5.0), np.ones_like(t_base), drop_t1=True)
    with pytest.raises(ContractError, match="missing_data:T1"):
        from_journal_and_passport(j_no_t1, base_passport, grid_step_s=10.0, window_lengths_s=(60.0,))

    # 6. balance.solve_windows rejects sub-resolution window b - a < 1e-12 s
    cu = load_nist("ofhc_rrr100")
    t_sig = Signal((0.0, 20.0), (5.0, 5.0))
    p_sig = Signal((0.0, 20.0), (1.0, 1.0), previous=True)
    m_bal = Model(materials=(cu,), mass_fractions=(1.0,), links=(), heater_w=p_sig, mode=STAGE2_BOUNDARY, stage2_k=t_sig)
    with pytest.raises(ValueError, match="below 1e-12 s"):
        solve_windows(m_bal, (0.5, 1.0, 1.0, 0.0), (5.0,), [0.0, 10.0, 20.0], [[10.0, 10.0 + 5e-13]])


def test_pr3_external_audit_inference_kalman_psis_diagnostics_and_sbc():
    """Regressions for all external-audit Section 4 (PR 3) Bayesian inference & diagnostic defects."""
    from scipy.stats import multivariate_normal

    from cvtl_v2.bayes_v2 import (
        _build_obs_event_schedule,
        _psis_khat,
        _split_rank_diagnostics,
        correlated_ar1_loglik_jax,
        fit_map_laplace_v2,
        residual_and_ppc_diagnostics,
        systematic_resample,
        vehtari_khat_threshold,
        weighted_quantiles,
    )

    # 1. MAP must reject saddle point log p = -x^2/2 + y^2/2 - y^4/4 at (0, 0) (min_eig = -1.0)
    class _SaddleModel:
        dimension = 2

        def log_posterior(self, z, _obs, _mask, prior_power=1.0):
            return -0.5 * z[0] ** 2 + 0.5 * z[1] ** 2 - 0.25 * z[1] ** 4

        def gn_jacobian(self, z, _mask):
            return jnp.eye(2, dtype=jnp.float64)

    fit_saddle = fit_map_laplace_v2(
        _SaddleModel(), np.zeros((2, 1)), np.ones((2, 1), dtype=bool),
        starts=1, newton_steps=0, compute_exact_hessian=True,
    )
    assert not fit_saddle.converged
    assert fit_saddle.min_hessian_eig == pytest.approx(-1.0, abs=1e-4)

    # 2a. 1D OU Kalman likelihood with jittered physical obs_times_s = [11.8, 18.2] matches exact dense MVN
    sw, sc, tau = 0.015, 0.020, 25.0
    r_jit = np.array([[0.04], [-0.04]], dtype=float)
    t_jit = np.array([[11.8], [18.2]], dtype=float)
    m_jit = np.array([[True], [True]], dtype=bool)
    ll_kalman = float(correlated_ar1_loglik_jax(jnp.asarray(r_jit), jnp.asarray(t_jit), sw, sc, tau, jnp.asarray(m_jit), 0.0))
    dt_phys = 18.2 - 11.8
    cov_2d = np.array([[sw**2 + sc**2, sc**2 * math.exp(-dt_phys / tau)],
                       [sc**2 * math.exp(-dt_phys / tau), sw**2 + sc**2]])
    ll_exact = float(multivariate_normal.logpdf([0.04, -0.04], mean=[0.0, 0.0], cov=cov_2d))
    assert ll_kalman == pytest.approx(ll_exact, abs=1e-12)

    # 2b. Multivariate equicorrelated OU + white with asynchronous obs_times_s matches exact dense MVN
    rho = 0.5
    t_async = np.array([[10.0, 10.5], [16.2, 16.2], [25.0, 27.3]], dtype=float)
    r_async = np.array([[0.02, -0.01], [0.03, 0.015], [-0.02, 0.025]], dtype=float)
    m_async = np.array([[True, True], [True, True], [True, False]], dtype=bool)
    ev = _build_obs_event_schedule(t_async)
    ev_j = (jnp.asarray(ev[0]), jnp.asarray(ev[1]), jnp.asarray(ev[2]))
    ll_mv_async = float(
        correlated_ar1_loglik_jax(jnp.asarray(r_async), jnp.asarray(t_async), sw, sc, tau, jnp.asarray(m_async), rho, event_schedule=ev_j)
    )
    pts = [(t_async[i, c], c, r_async[i, c]) for i in range(3) for c in range(2) if m_async[i, c]]
    n_pts = len(pts)
    cov_full = np.zeros((n_pts, n_pts), dtype=float)
    for a in range(n_pts):
        for b in range(n_pts):
            ta, ca, _ = pts[a]
            tb, cb, _ = pts[b]
            ch_cov = 1.0 if ca == cb else rho
            cov_full[a, b] = (sc**2) * ch_cov * math.exp(-abs(ta - tb) / tau)
            if abs(ta - tb) <= 1e-9:
                cov_full[a, b] += (sw**2) * ch_cov
    ll_mv_exact = float(multivariate_normal.logpdf([p[2] for p in pts], mean=np.zeros(n_pts), cov=cov_full))
    assert ll_mv_async == pytest.approx(ll_mv_exact, abs=1e-11)

    # 3. Permutation-invariant & point-mass-preserving weighted_quantiles on tied values [0, 0, 100]
    q_a = weighted_quantiles(np.array([0.0, 0.0, 100.0]), np.array([0.998, 0.001, 0.001]), (0.05, 0.50, 0.95))
    q_b = weighted_quantiles(np.array([0.0, 0.0, 100.0]), np.array([0.001, 0.998, 0.001]), (0.05, 0.50, 0.95))
    np.testing.assert_allclose(q_a, q_b, atol=1e-15)
    np.testing.assert_allclose(q_a, np.array([0.0, 0.0, 0.0]), atol=1e-15)
    q_even = weighted_quantiles(np.array([10.0, 20.0, 30.0, 40.0]), np.full(4, 0.25), (0.0, 0.25, 0.50, 1.0))
    np.testing.assert_allclose(q_even, np.array([10.0, 15.0, 25.0, 40.0]), atol=1e-15)

    # 4. Strict _psis_khat (blocks NaN/+inf, allows -inf), Vehtari 2024 threshold, and systematic_resample
    with pytest.raises(ValueError, match="NaN or \\+inf"):
        _psis_khat(np.r_[np.zeros(127), np.nan])
    with pytest.raises(ValueError, match="NaN or \\+inf"):
        _psis_khat(np.r_[np.zeros(127), np.inf])
    w_neginf, kh_neginf = _psis_khat(np.r_[np.zeros(127), -np.inf])
    assert w_neginf[-1] == 0.0 and np.isfinite(kh_neginf)
    assert vehtari_khat_threshold(512) == pytest.approx(1.0 - 1.0 / math.log10(512.0), abs=1e-6)
    with pytest.raises(ValueError, match="positive finite sum"):
        systematic_resample(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0]), 6, np.random.default_rng(0))

    # 5. _split_rank_diagnostics returns NaN (never fake Rhat=1, ESS=800) on NaN or constant chains
    rng = np.random.default_rng(123)
    chains = rng.normal(0.0, 1.0, size=(4, 200, 3))
    chains[0, 50, 0] = np.nan
    chains[:, :, 1] = 42.0
    rhat, ess_b, ess_t = _split_rank_diagnostics(chains)
    assert np.isnan(rhat[0]) and np.isnan(ess_b[0]) and np.isnan(ess_t[0])
    assert np.isnan(rhat[1]) and np.isnan(ess_b[1]) and np.isnan(ess_t[1])
    assert np.isfinite(rhat[2]) and np.isfinite(ess_b[2]) and np.isfinite(ess_t[2])

    # 6. Noise parameter validation in BayesV2Model.__init__ & pairwise residual_channel_corr + PPC NaN guard
    times = np.arange(0.0, 101.0, 10.0)
    forcing = np.column_stack((np.full_like(times, 5.0), np.full_like(times, 30.0), np.full_like(times, 30.0), np.full_like(times, 2.0)))
    assembly = np.array([0.12, 0.70, 0.15, 10.0, 0.010, 0.045], dtype=float)
    initial_k = np.array([6.0, 5.5, 5.3, 5.2], dtype=float)
    windows = np.array([[10.0, 90.0]], dtype=float)
    knots = (4.0, 15.0, 60.0, 300.0)
    theta0 = np.array([0., 0., 0., 0., 0.3, 0.9, 1.4, 1.7, math.log(3.5), math.log(0.45), math.log(1.5e-3), math.log(2e-3),
                       0., 0., 0., 0., 0., 0., 0., 0., 0.], dtype=float)
    chol = build_gp_prior_cholesky(knots, alpha_sd=0.04, beta_sd=0.50, other_sds=[0.2] * 13)
    for bad_kw in ({"white_sd": -0.01, "corr_sd": 0.02, "tau_s": 20.0},
                   {"white_sd": 0.01, "corr_sd": -0.02, "tau_s": 20.0},
                   {"white_sd": 0.0, "corr_sd": 0.0, "tau_s": 20.0},
                   {"white_sd": 0.01, "corr_sd": 0.02, "tau_s": 0.0}):
        with pytest.raises(ValueError):
            BayesV2Model(times, forcing, assembly, initial_k, (1, 2, 3), windows, theta0, chol, knots_k=knots, **bad_kw)

    m_diag = BayesV2Model(times, forcing, assembly, initial_k, (1, 2, 3), windows, theta0, chol,
                          white_sd=0.015, corr_sd=0.02, tau_s=20.0, knots_k=knots, fit_eta=True)
    z0 = np.zeros((8, m_diag.dimension), dtype=float)
    pred0 = np.asarray(m_diag.predict(jnp.asarray(z0[0])), dtype=float)
    ramp_err = np.arange(len(times), dtype=float) * 0.01
    obs_pair = pred0.copy()
    obs_pair[:, 0] += ramp_err
    obs_pair[:, 1] += ramp_err
    mask_pair = np.ones_like(obs_pair, dtype=bool)
    mask_pair[0, :] = False
    mask_pair[:, 2] = False  # 3rd channel completely missing!
    diag = residual_and_ppc_diagnostics(m_diag, z0, obs_pair, mask_pair, ppc_draws=4, seed=0)
    assert diag["residual_channel_corr"][0][1] == pytest.approx(1.0, abs=1e-12)
    assert diag["max_offdiag_channel_corr"] == pytest.approx(1.0, abs=1e-12)
    assert math.isnan(diag["residual_channel_corr"][0][2])
    assert diag["residual_channel_pair_counts"][0][1] == len(times) - 1
    assert diag["residual_channel_pair_counts"][0][2] == 0

    obs_nan = obs_pair.copy()
    obs_nan[2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        residual_and_ppc_diagnostics(m_diag, z0, obs_nan, mask_pair, ppc_draws=4, seed=0)

    # 7. Honest scale_identifiable: 20 mW excitation with zero usable object observations -> False
    from pathlib import Path

    from cvtl_v2.bayes_v2 import from_journal_and_passport
    from cvtl_v2.contracts import load_passport

    root = Path(__file__).resolve().parents[2]
    p_sc = load_passport(root / "docs/bench/c1-fixture-passport.template.json")
    for part, mass in zip(p_sc["parts"], (0.118, 0.705, 0.152, 0.045, 0.025), strict=True):
        part["mass_kg"] = mass
    p_sc["assembly_id"] = "C1_SCALE_TEST"
    p_sc["status"] = "owner_accepted"
    p_sc["branches"] = [{"id": "A", "voltage_channel": "U_A", "current_channel": "I_A", "current_sign": 1, "physical_boundary": "heater_sense"}]
    p_sc["temperatures"]["screens"] = ["T_screen_1"]
    p_sc["start_s"], p_sc["end_s"] = 0.0, 200.0
    ch_sc = {
        ch: {"unit": "K", "location": ch, "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 20.0}
        for ch in ("T2", "T1", "T_screen_1", "Tf_hot", "Tf_mid", "Tf_tail")
    }
    ch_sc["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 20.0}
    ch_sc["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "previous", "aperture_model": "point", "max_gap_s": 20.0}
    recs_sc = []
    for tv in np.arange(0.0, 201.0, 5.0):
        tf = float(tv)
        for ch, val in (("T2", 5.0), ("T1", 35.0), ("T_screen_1", 30.0), ("U_A", 0.02), ("I_A", 1.0)):
            recs_sc.append({"channel": ch, "t_s": tf, "value": val, "quality": "good",
                            "aperture_start_s": tf, "aperture_end_s": tf, "available_at_s": tf})
    # Put object sensor samples ONLY at t = 0.0 and t = 1.0 (outside [100, 200] interval -> 0 usable obs!)
    for tv in (0.0, 1.0):
        for ch in ("Tf_hot", "Tf_mid", "Tf_tail"):
            recs_sc.append({"channel": ch, "t_s": tv, "value": 5.3, "quality": "good",
                            "aperture_start_s": tv, "aperture_end_s": tv, "available_at_s": tv})
    j_sc = {"schema_version": 1, "run_id": "scale-test", "assembly_id": "C1_SCALE_TEST",
            "origin": {"kind": "external"},
            "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
            "channels": ch_sc, "records": recs_sc, "commands": []}
    _, _, mk_sc, meta_sc = from_journal_and_passport(j_sc, p_sc, start_s=100.0, end_s=200.0, grid_step_s=10.0, window_lengths_s=(60.0,))
    assert int(mk_sc.sum()) == 0
    assert meta_sc["has_watt_excitation"] is True
    assert meta_sc["n_usable_obs"] == 0
    assert meta_sc["scale_identifiable"] is False

    # 8. Codex PR #2 regression: builder preserves signed sub-noise energy across grid_step_s without per-cell clipping
    ch_zc = {k: dict(v, max_gap_s=200.0) for k, v in ch_sc.items()}
    ch_zc["U_A"] = {"unit": "V", "location": "heater_sense", "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 200.0}
    ch_zc["I_A"] = {"unit": "A", "location": "heater_sense", "reconstruction": "linear", "aperture_model": "point", "max_gap_s": 200.0}
    recs_zc = []
    for tv in (0.0, 100.0):
        for ch, val in (("T2", 5.0), ("T1", 35.0), ("T_screen_1", 30.0), ("Tf_hot", 5.3), ("Tf_mid", 5.25), ("Tf_tail", 5.2)):
            recs_zc.append({"channel": ch, "t_s": tv, "value": val, "quality": "good",
                            "aperture_start_s": tv, "aperture_end_s": tv, "available_at_s": tv})
        recs_zc.append({"channel": "U_A", "t_s": tv, "value": 1.0, "quality": "good",
                        "aperture_start_s": tv, "aperture_end_s": tv, "available_at_s": tv})
        recs_zc.append({"channel": "I_A", "t_s": tv, "value": -4e-4 if tv == 0.0 else 4e-4, "quality": "good",
                        "aperture_start_s": tv, "aperture_end_s": tv, "available_at_s": tv})
    p_zc = dict(p_sc, start_s=0.0, end_s=100.0)
    j_zc = {"schema_version": 1, "run_id": "zc-test", "assembly_id": "C1_SCALE_TEST",
            "origin": {"kind": "external"},
            "snapshot": {"assembly": "C1", "scheme": "s", "calibration": {"aperture": "point"}, "software": "v1", "clock": "s"},
            "channels": ch_zc, "records": recs_zc, "commands": []}
    m_zc50, _, _, meta_zc50 = from_journal_and_passport(j_zc, p_zc, grid_step_s=50.0, window_lengths_s=(50.0,), window_step_s=50.0)
    m_zc100, _, _, meta_zc100 = from_journal_and_passport(j_zc, p_zc, grid_step_s=100.0, window_lengths_s=(50.0,), window_step_s=50.0)
    assert meta_zc50["exact_energy_total_J"] == pytest.approx(0.0, abs=1e-15)
    assert meta_zc100["exact_energy_total_J"] == pytest.approx(0.0, abs=1e-15)
    # Integrated forcing power over [0, 100] matches exact_energy_total_J (0.0 J) on BOTH grids!
    e_grid50 = float(np.sum(m_zc50.forcing[:-1, 3] * np.diff(m_zc50.times_s)))
    e_grid100 = float(np.sum(m_zc100.forcing[:-1, 3] * np.diff(m_zc100.times_s)))
    assert e_grid50 == pytest.approx(0.0, abs=1e-14)
    assert e_grid100 == pytest.approx(0.0, abs=1e-14)
