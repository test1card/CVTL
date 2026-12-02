"""Elementary algebra tests for information.py; no ODE, server or UKF."""
import io
import json
import unittest

import numpy as np

from information import (DRIFT_SD_K, N_PARAMS, WHITE_SD_K, analyze,
                         default_target_gradients, gaussian_KL,
                         posterior_covariance, time_to_target, to_jsonable,
                         whiten)


def _spd_prior():
    s = np.array([.06, .06, .4, .01, 1., .3, .02, .02, .02, .008, .008, .002])
    return np.diag(s ** 2), s


def _times(n, tmax=3600.0):
    return np.repeat(np.linspace(tmax / (n // 2), tmax, n // 2), 2)


def _dense_root(t, source_time=0.0, saturate=True):
    z = (t + source_time) / 9000.0
    if saturate:
        z = np.clip(z, 0.0, 1.0)
    Sig = WHITE_SD_K ** 2 * np.eye(t.size) + DRIFT_SD_K ** 2 * np.outer(z, z)
    w, Q = np.linalg.eigh(Sig)
    return Q @ np.diag(1.0 / np.sqrt(w)) @ Q.T, Sig


class WhiteningTests(unittest.TestCase):
    def test_whiten_matches_dense_sqrt_and_fim(self):
        rng = np.random.default_rng(1)
        n = 40
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        Sih, Sig = _dense_root(t)
        Aw = whiten(J, t)
        np.testing.assert_allclose(Aw, Sih @ J, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(Aw.T @ Aw, J.T @ np.linalg.solve(Sig, J),
                                   rtol=1e-9, atol=1e-10)

    def test_whiten_uses_absolute_source_time_and_accepts_vectors(self):
        rng = np.random.default_rng(2)
        n = 30
        t = _times(n)
        y = rng.normal(size=n)
        Sih, _ = _dense_root(t, source_time=120.0)
        np.testing.assert_allclose(whiten(y, t, source_time=120.0), Sih @ y,
                                   rtol=1e-10, atol=1e-12)
        self.assertEqual(whiten(y, t, source_time=120.0).shape, (n,))
        np.testing.assert_allclose(
            whiten(y[:, None], t, source_time=120.0)[:, 0],
            whiten(y, t, source_time=120.0), rtol=0, atol=0)
        np.testing.assert_allclose(whiten(y, t, drift_sd=0.0), y / WHITE_SD_K)

    def test_inherited_ramp_saturates_after_9000_s(self):
        rng = np.random.default_rng(15)
        n = 40
        t = _times(n)
        y = rng.normal(size=n)
        Sih, _ = _dense_root(t, source_time=21605.0)
        np.testing.assert_allclose(whiten(y, t, source_time=21605.0),
                                   Sih @ y, rtol=1e-10, atol=1e-12)
        self.assertFalse(np.allclose(whiten(y, t, source_time=21605.0),
                                     whiten(y, t, source_time=21605.0,
                                            saturate=False)))
        info, _ = analyze(np.zeros((n, N_PARAMS)), np.zeros((n, N_PARAMS)), t,
                          np.ones(N_PARAMS), np.diag(np.ones(N_PARAMS)),
                          source_time=21605.0)
        self.assertEqual(info["drift_z_max"], 1.0)
        self.assertEqual(info["drift_saturated_fraction"], 1.0)
        self.assertTrue(info["drift_saturate"])

    def test_cholesky_and_symmetric_roots_share_the_fisher(self):
        rng = np.random.default_rng(3)
        n = 40
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        Sih, Sig = _dense_root(t)
        A_L = np.linalg.solve(np.linalg.cholesky(Sig), J)
        A_S = Sih @ J
        np.testing.assert_allclose(A_L.T @ A_L, A_S.T @ A_S,
                                   rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(whiten(J, t).T @ whiten(J, t),
                                   A_L.T @ A_L, rtol=1e-9, atol=1e-10)


class ConvergenceTests(unittest.TestCase):
    def test_spectral_eta_beats_max_column_counterexample(self):
        # Reproduces review-math-checks.json: four equal columns of norm sqrt6.
        rng = np.random.default_rng(4)
        n = 13
        v = np.zeros(n); v[0], v[1], v[2] = 1.0, 1.0, 2.0
        E = np.zeros((n, N_PARAMS))
        for j in range(4):
            E[:, j] = v
        J = rng.normal(size=(n, N_PARAMS))
        t = np.linspace(0.4, 13 * 0.4, n)
        info, _ = analyze(J, J - E, t, np.ones(N_PARAMS), np.eye(N_PARAMS),
                          default_target_gradients(), white_sd=1.0, drift_sd=0.0)
        conv = info["convergence"]
        self.assertAlmostEqual(conv["max_column_error"], np.sqrt(6.0), places=12)
        self.assertAlmostEqual(conv["eta_spectral"], np.sqrt(24.0), places=12)
        self.assertAlmostEqual(conv["eta_frobenius"], np.sqrt(24.0), places=12)
        self.assertLess(conv["max_column_error"], conv["eta_spectral"])

    def test_exact_known_rank_ten_and_nine(self):
        rng = np.random.default_rng(5)
        n = 80
        t = _times(n)
        R = rng.normal(size=(n, N_PARAMS))
        K, _ = _spd_prior()
        for n_null, expected, zi in ((2, 10, False), (3, 9, True)):
            B = [np.linalg.qr(rng.normal(size=(N_PARAMS, 2)))[0]]
            if zi:
                B.append(np.eye(N_PARAMS)[[11]].T)
            B = np.linalg.qr(np.hstack(B))[0]
            J = R - (R @ B) @ B.T
            nulls = {f"n{j}": B[:, j] for j in range(B.shape[1])}
            info, _ = analyze(J, J, t, np.ones(N_PARAMS), K, zero_input=zi,
                              nulls=nulls)
            self.assertEqual(info["rank"]["resolved_rank"], expected)
            self.assertTrue(info["rank"]["consistent_with_declared_bound"])
            self.assertGreaterEqual(info["exact_null_count"], n_null)
            self.assertLess(max(v["residual_relative"]
                                for v in info["nulls"].values()), 1e-8)
        self.assertEqual(info["rank"]["declared_bound"], 9)

    def test_units_change_leaves_scaled_information_invariant(self):
        rng = np.random.default_rng(6)
        n = 50
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        D = rng.uniform(0.5, 2.0, N_PARAMS)
        S = rng.uniform(0.5, 2.0, N_PARAMS)
        K, _ = _spd_prior()
        _, a = analyze(J, J, t, D, K)
        _, b = analyze(J * S, J * S, t, D / S, K)
        np.testing.assert_allclose(b["Aw"], a["Aw"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(b["FIM"], a["FIM"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(b["singular_values"], a["singular_values"],
                                   rtol=1e-10, atol=1e-12)


class NuisanceAndPosteriorTests(unittest.TestCase):
    def test_schur_projection_matches_gaussian_marginalization(self):
        rng = np.random.default_rng(7)
        n = 60
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        K, _ = _spd_prior()
        info, arrays = analyze(J, J, t, np.ones(N_PARAMS), K)
        I = arrays["Aw"].T @ arrays["Aw"]
        Itt, Itn, Inn = I[:7, :7], I[:7, 7:], I[7:, 7:]
        expected = Itt - Itn @ np.linalg.solve(Inn, Itn.T)
        self.assertEqual(info["nuisance"]["rank"], 5)
        self.assertEqual(info["n_nuisance"], 5)
        np.testing.assert_allclose(arrays["fim_effective"], expected,
                                   rtol=1e-8, atol=1e-10)

    def test_independent_h_is_unchanged_and_uq_ge_uh(self):
        rng = np.random.default_rng(8)
        n = 120
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS)) * 1e-3
        J[:, 4] = 1.0            # n0 is informed
        J[:, 6] = 0.0            # h is a structural null
        D = np.full(N_PARAMS, .1); D[6] = .02
        K = np.diag(D ** 2)
        info, arrays = analyze(J, J, t, D, K)
        self.assertAlmostEqual(arrays["Kpost"][6, 6] / K[6, 6], 1.0, places=9)
        self.assertTrue(info["h_independent_in_prior"])
        self.assertGreater(info["posterior"]["Kpost_eigmin"], 0.0)
        self.assertGreater(arrays["Kpost"][6, 6], 0.0)  # no zero gauge variance
        self.assertTrue(info["uQ_ge_uh"])
        self.assertGreaterEqual(info["uQ"]["u_local"], info["uh_W"] - 1e-12)

    def test_correlated_h_narrows_conditionally(self):
        rng = np.random.default_rng(9)
        n = 120
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS)) * 1e-3
        J[:, 4] = 3e-4            # n0 is weakly but definitely informed
        J[:, 6] = 0.0             # h is a structural null
        D = np.full(N_PARAMS, .1); D[6] = .02
        K = np.diag(D ** 2)
        K[4, 6] = K[6, 4] = 0.8 * D[4] * D[6]
        info, arrays = analyze(J, J, t, D, K)
        self.assertLess(arrays["Kpost"][6, 6], K[6, 6] * (1.0 - 1e-4))
        self.assertGreater(arrays["Kpost"][6, 6], 0.0)
        self.assertFalse(info["h_independent_in_prior"])

    def test_posterior_psd_and_variance_factors(self):
        rng = np.random.default_rng(10)
        n = 60
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        K, _ = _spd_prior()
        info, arrays = analyze(J, J, t, np.ones(N_PARAMS), K)
        Kp = arrays["Kpost"]
        np.testing.assert_allclose(Kp, Kp.T, atol=1e-15)
        self.assertTrue(info["posterior"]["Kpost_psd"])
        lam = arrays["prior_whitened_eigenvalues"]
        vf = arrays["expected_variance_factors"]
        np.testing.assert_allclose(vf, 1.0 / (1.0 + np.clip(lam, 0, None)),
                                   rtol=1e-12)

    def test_posterior_matches_explicit_inverse(self):
        rng = np.random.default_rng(14)
        A = rng.normal(size=(40, N_PARAMS))
        I = A.T @ A
        K, _ = _spd_prior()
        Kp, info = posterior_covariance(I, K)
        expected = np.linalg.inv(np.linalg.inv(K) + I)
        np.testing.assert_allclose(Kp, expected, rtol=1e-8, atol=1e-12)
        self.assertTrue(info["Kpost_psd"])
        self.assertEqual(info["approximation"], "local_gaussian_laplace")


class KullbackLeiblerTests(unittest.TestCase):
    def test_scalar_and_identical_cases(self):
        self.assertEqual(gaussian_KL(0.0, 1.0, 0.0, 1.0), 0.0)
        self.assertAlmostEqual(gaussian_KL(0.0, 1.0, 1.0, 2.0),
                               0.5 * np.log(2.0), places=12)
        self.assertGreater(gaussian_KL(np.zeros(3), np.eye(3),
                                       np.ones(3), 2 * np.eye(3)), 0.0)
        self.assertNotAlmostEqual(gaussian_KL(0.0, 1.0, 1.0, 2.0),
                                  gaussian_KL(1.0, 2.0, 0.0, 1.0))

    def test_kl_matches_prior_whitened_spectrum(self):
        rng = np.random.default_rng(11)
        n = 80
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        K, _ = _spd_prior()
        _, arrays = analyze(J, J, t, np.ones(N_PARAMS), K)
        It = arrays["prior_whitened_info"]
        lam = np.clip(np.linalg.eigvalsh(It), 0.0, None)
        logdet = np.sum(np.log1p(lam))
        forward = gaussian_KL(np.zeros(N_PARAMS), K, np.zeros(N_PARAMS),
                              arrays["Kpost"])
        self.assertAlmostEqual(forward,
                               0.5 * (np.trace(It) - logdet), places=9)
        reverse = gaussian_KL(np.zeros(N_PARAMS), arrays["Kpost"],
                              np.zeros(N_PARAMS), K)
        self.assertAlmostEqual(reverse,
                               0.5 * (logdet - np.sum(lam / (1.0 + lam))),
                               places=9)


class InputValidationTests(unittest.TestCase):
    def test_perturbed_inputs_raise_clearly(self):
        J = np.zeros((5, N_PARAMS))
        t = np.arange(5.0)
        K, _ = _spd_prior()
        with self.assertRaises(ValueError):
            analyze(J[:, :11], J[:, :11], t, np.ones(12), K)
        with self.assertRaises(ValueError):
            analyze(J, J, t, np.zeros(12), K)
        with self.assertRaises(ValueError):
            analyze(J, J, t[:4], np.ones(12), K)
        with self.assertRaises(ValueError):
            analyze(J, J, t, np.ones(12), np.eye(11))
        bad = J.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            analyze(bad, bad, t, np.ones(12), K)
        with self.assertRaises(ValueError):
            whiten(np.zeros((2, 12)), np.array([0.0, np.nan]))


class ReportContractTests(unittest.TestCase):
    def test_run_py_contract_and_json_safety(self):
        rng = np.random.default_rng(12)
        n = 90
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        J[:, 6] = 0.0
        K, _ = _spd_prior()
        info, arrays = analyze(J, J, t, np.ones(N_PARAMS), K)
        self.assertIn("sd_after", info["targets"]["N_fixed_state_W"])
        self.assertIn("sd_before", info["targets"]["Q_fixed_state_W"])
        self.assertIsInstance(info["numerical_convergence"], bool)
        self.assertIn("eta_spectral", info)
        for key in ("Aw", "FIM", "Kpost", "spectrum", "right_vectors"):
            self.assertIn(key, arrays)
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)          # what run.py's save() does
        text = json.dumps(to_jsonable(info), allow_nan=False)
        self.assertNotIn("NaN", text)
        self.assertEqual(info["n_rows"], n)
        self.assertEqual(info["n_params"], 12)
        self.assertEqual(info["n_physical"], 7)
        self.assertEqual(info["n_nuisance"], 5)
        self.assertEqual(len(arrays["singular_values"]), 12)
        self.assertEqual(arrays["FIM"].shape, (12, 12))
        self.assertAlmostEqual(float(np.sum(arrays["spectrum"]))
                               / float(np.trace(arrays["FIM"])), 1.0, places=12)

    def test_prefix_reanalysis_is_not_summed(self):
        rng = np.random.default_rng(13)
        n = 40
        t = _times(n)
        J = rng.normal(size=(n, N_PARAMS))
        K, _ = _spd_prior()
        tg = default_target_gradients()
        mask = t <= t[9]
        manual, _ = analyze(J[mask], J[mask], t[mask], np.ones(N_PARAMS), K, tg)
        threshold = 0.5 * (manual["uQ"]["u_local"] + manual["uQ"]["u_prior"])
        rep = time_to_target(J, J, t, np.ones(N_PARAMS), K, tg,
                             deliveries=(t[9], t[19]), threshold=threshold)
        series = rep["targets"]["Q_fixed_state_W"]["series"]
        self.assertAlmostEqual(series[0]["sd_after"],
                               manual["uQ"]["sd_after"], places=12)
        self.assertEqual(series[0]["n_rows"], int(np.sum(mask)))
        self.assertEqual(rep["targets"]["Q_fixed_state_W"]["first_cross_s"],
                         float(t[9]))
        tight = time_to_target(J, J, t, np.ones(N_PARAMS), K, tg,
                               deliveries=(t[9],), threshold=1e-30)
        self.assertIsNone(
            tight["targets"]["Q_fixed_state_W"]["first_cross_s"])
        self.assertIn("not summed", rep["method"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
