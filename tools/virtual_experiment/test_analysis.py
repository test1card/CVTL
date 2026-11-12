import unittest

import numpy as np

from analyze import (
    INVARIANTS,
    NULLS,
    conditional_timing,
    covariance_for,
    fixed_x_coverage,
    fit_gaussian,
    heldout_prediction,
    held_threshold,
    intervals_for,
    measurement_features,
    mass_selection,
    parasite_sensitivities,
    wilson,
    window_intervals,
)


class VirtualExperimentAnalysis(unittest.TestCase):
    def test_left_average_energy_and_endpoint_storage(self):
        time = np.array([0.0, 1.0, 3.0])
        temperature = np.array([[40, 25, 26], [39, 24, 25], [38, 22, 24]])
        energy = np.array([[1.0, 2.0], [3.0, 5.0]])
        x, y, contact = measurement_features(
            time, temperature, energy, np.array([0.2, 0.5]), np.array([3.0, 6.0]), [(0, 2)]
        )
        np.testing.assert_allclose(
            x[0], [1, (25 + 48) / 3 - 20, (40 + 78) / 3 - 30, -1, -15, -0.4, -1, -2 / 3]
        )
        self.assertAlmostEqual(y[0], 11 / 3)
        self.assertAlmostEqual(contact[0], 5.0)

    def test_two_structural_aliases_survive_every_thermal_row(self):
        time = np.array([0.0, 1.0, 3.0])
        temp = np.array([[40.0, 25.0, 26.0], [39.0, 24.0, 25.0], [38.0, 22.0, 24.0]])
        x, _, _ = measurement_features(
            time, temp, np.zeros((2, 2)), np.zeros(2), np.zeros(2), [(0, 1), (1, 2)]
        )
        theta = np.array([4, 0.79, -0.005, 0.2, 0.05, 1, 20, 5])
        moved = theta + NULLS @ np.array([0.3, -0.021])
        np.testing.assert_allclose(x @ moved, x @ theta, atol=1e-12)
        np.testing.assert_allclose(INVARIANTS @ moved, INVARIANTS @ theta, atol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(INVARIANTS), 6)

    def test_shared_error_cancels_in_residual_and_preserves_off_diagonal(self):
        x = np.zeros((2, 1))
        y = np.zeros(2)
        draw_x = np.array([[[1.0], [2.0]], [[-1.0], [-2.0]], [[0.0], [0.0]]])
        draw_y = 2 * draw_x[..., 0] + np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]])
        np.testing.assert_allclose(
            covariance_for(x, y, draw_x, draw_y, np.array([2.0])), [[1, -1], [-1, 1]]
        )

    def test_gaussian_scalar_posterior_and_uninformed_direction(self):
        fit = fit_gaussian(np.array([[1.0, 0.0]]), np.array([2.0]), np.array([[1.0]]),
                           np.array([0.0, 4.0]), np.array([1.0, 2.0]))
        np.testing.assert_allclose(fit.mean, [1, 4])
        np.testing.assert_allclose(fit.covariance, [[0.5, 0], [0, 4]])
        self.assertEqual(fit.structural_rank, 1)
        self.assertEqual(fit.practical_rank, 0)

    def test_holdout_conditions_both_mean_and_variance(self):
        train_x = np.array([[1.0]])
        hold_x = np.array([[1.0]])
        y = np.array([2.0])
        noise = np.array([[1.0, 0.5], [0.5, 1.0]])
        fit = fit_gaussian(train_x, y, noise[:1, :1], np.zeros(1), np.ones(1))
        mean, variance = heldout_prediction(train_x, hold_x, y, noise, fit)
        np.testing.assert_allclose(mean, [1.5])
        np.testing.assert_allclose(variance, [[0.875]])

    def test_window_requires_complete_intervals_and_matching_edges(self):
        times = np.arange(356, dtype=np.int64) * 400_000_000
        self.assertEqual(intervals_for(times)[0], (5, 35))
        with self.assertRaises(ValueError):
            intervals_for(times[:20])

    def test_threshold_interpolates_and_requires_holding(self):
        times = np.arange(0.0, 13.0)
        signal = np.array([36, 34, 34, 36, 36, 34, 34, 34, 34, 34, 34, 34, 34])
        self.assertAlmostEqual(held_threshold(times, signal), 4.5)
        self.assertIsNone(held_threshold(times[:9], signal[:9]))
        self.assertEqual(held_threshold(times, np.full(13, 34)), 0.0)

    def test_timing_draws_use_local_origin_and_keep_censoring(self):
        time = np.array([100 + np.arange(7), 200 + np.arange(7), 300 + np.arange(7)])
        t2 = np.array([[36, 34, 34, 34, 34, 34, 34], [36] * 7, [36, 34, 34, 34, 34, 34, 34]])
        result = conditional_timing(time, t2, [(1, 6)], np.array([[6], [6], [4]]), np.array([0.055]))
        self.assertEqual(result["stage2_35_s"]["finite_interval"]["median"], 0.5)
        self.assertAlmostEqual(result["stage2_35_s"]["censored_fraction"], 1 / 3)
        self.assertEqual(result["accuracy_s"]["finite_interval"]["median"], 6.0)
        self.assertAlmostEqual(result["accuracy_s"]["censored_fraction"], 2 / 3)
        self.assertEqual(result["final_stage2_k"]["median"], 34.0)

    def test_parasitic_sensitivities_and_bias_residual(self):
        answer = parasite_sensitivities(5.0, 0.02, 0.12)
        self.assertEqual(answer["derivatives"], {"other": 1.0, "area": 0.12, "length": -0.12, "k": 0.12})
        self.assertAlmostEqual(answer["available_systematic_w"], 0.03)
        np.testing.assert_allclose(answer["other_shift_q2_w"], [-0.2, 0, 0.2], atol=1e-12)

    def test_refinement_and_equivalent_pareto_points(self):
        def point(mass, elapsed, width, rank=2):
            return {"mass_kg": mass, "other_w": 0.2, "id": str(mass),
                    "metrics": {"stage2_35_s": 94.0, "body_35_s": None, "accuracy_s": elapsed,
                                "accuracy_half_width_w": width, "accuracy_abs_error_w": 0.001},
                    "identifiability": {"conditional": {"practical_rank": rank},
                                        "joint": {"practical_rank": 3}}}
        nearby = mass_selection([point(1, 110, 0.02), point(2, 110.1, 0.021)])
        self.assertEqual(nearby["pending_mass_kg"], [])
        self.assertEqual(nearby["pareto_mass_kg"], [1, 2])
        refine = mass_selection([point(1, 110, 0.02), point(2, 112, 0.021)])
        self.assertAlmostEqual(refine["pending_mass_kg"][0], np.sqrt(2))
        self.assertEqual(refine["pareto_mass_kg"], [1])

    def test_wilson_bounds_cover_nominal_rate_in_calibrated_example(self):
        lower, upper = wilson(485, 512)
        self.assertLess(lower, 0.95)
        self.assertGreater(upper, 0.95)
        self.assertAlmostEqual(wilson(0, 512)[0], 0.0)
        self.assertAlmostEqual(wilson(512, 512)[1], 1.0)

    def test_contact_cancels_only_on_the_combined_boundary(self):
        class Trace:
            known = np.array([0.2, 0, 1, 20, 5])

        x = np.array([[[1.0, 0, 0, -1, 0, 0, -2, -1]]])
        y = np.array([[5.0]])
        measured, joint, contact, separate = window_intervals(
            x, y, np.array([[3.0]]), Trace(), Trace.known[None, :], np.array([3.0])
        )
        np.testing.assert_allclose([measured, joint, contact, separate], [[[50.2]], [[50.2]], [[1]], [[41.2]]])

    def test_prior_predictive_coverage_uses_independent_errors(self):
        x = np.array([[1.0], [2.0]])
        result = fixed_x_coverage(
            x, np.array([[1.0, 0.4], [0.4, 1.0]]), np.zeros(1), np.ones(1),
            np.eye(1), ("a",), x, 512, np.random.default_rng(18),
        )
        self.assertEqual(result["combinations"]["trials"], 512)
        self.assertTrue(result["combinations"]["wilson_contains_0p95"][0])


if __name__ == "__main__":
    unittest.main()
