"""Analytical and negative controls for the offline protocol comparison."""

import tempfile
import unittest
from math import hypot
from pathlib import Path

import numpy as np

import protocol_pilot as pilot
from model import radiation


CALIBRATION = {
    "profile": "test_only",
    "mass_kg": {"stage1": 2.6454, "stage2": .84355},
    "stage2_extra_capacity_j_k": 392.52,
    "cases": {"loaded": {"stage1_area_m2": .010, "stage2_area_m2": .000435}},
}


class PlateauTests(unittest.TestCase):
    def test_small_fast_oscillation_does_not_reset_thermal_plateau(self):
        seconds = np.arange(601)
        temperature = 4.0 + .002 * (-1.0) ** seconds
        result = pilot.plateau_metrics(
            temperature[:, None], np.array([3.998]), np.array([4.002]), np.zeros(1),
        )
        self.assertTrue(result["passed"][0])
        self.assertAlmostEqual(result["slope_k_min"][0], 0.0)
        self.assertAlmostEqual(result["range_k"][0], .004)
        self.assertEqual(result["mean_balance_w"][0], 0.0)

    def test_checks_drift_full_range_and_signed_energy_for_each_node(self):
        seconds = np.arange(601)
        temperature = np.full((601, 5), 4.0)
        # The sampled temperatures look constant for node 3, but the
        # trajectory extrema capture an excursion between those samples.
        temperature[:, 4] += .008 * seconds / 600.0
        result = pilot.plateau_metrics(
            temperature,
            np.array([4.0, 4.0, 4.0, 3.994, 4.0]),
            np.array([4.0, 4.0, 4.0, 4.006, 4.008]),
            np.array([0.0, 0.0, -3.06, 0.0, 0.0]),
        )
        np.testing.assert_array_equal(result["passed"], [True, True, False, False, True])
        self.assertAlmostEqual(result["mean_balance_w"][2], -.0051)
        self.assertAlmostEqual(result["slope_k_min"][4], .0008)

        # The physical nodes can pass while the active hidden node keeps
        # drifting. Its excursion is small enough to pass the range limit.
        temperature[:301, 4] = 3.995
        temperature[301:, 4] = 4.004
        result = pilot.plateau_metrics(
            temperature, np.array([4.0, 4.0, 4.0, 4.0, 3.995]),
            np.array([4.0, 4.0, 4.0, 4.0, 4.004]), np.zeros(5),
        )
        np.testing.assert_array_equal(result["passed"], [True, True, True, True, False])
        self.assertLess(result["range_k"][4], .010)
        self.assertGreater(result["slope_k_min"][4], .001)


class ControllerTests(unittest.TestCase):
    def test_profile_reads_only_delivered_temperatures_and_falls_back_when_stale(self):
        protocol = pilot.Protocol("profile-12", "profile", amplitude=12.0)
        observations = {
            "time_s": np.array([0.0, 1.8, 1.9]),
            "temperature_delivery_s": np.array([.207, 1.99, 2.1]),
            "stage2_k": np.array([40.0, 20.0, 30.0]),
            "fixture_k": np.array([40.1, 20.1, 30.1]),
        }
        self.assertAlmostEqual(pilot.command_request(2.0, observations, protocol, None, None), 6.0)
        self.assertAlmostEqual(pilot.command_request(2.2, observations, protocol, None, None), 12.0)
        self.assertEqual(pilot.command_request(4.2, observations, protocol, None, None), 0.0)

    def test_symmetric_discrete_change_bound_and_unipolar_heater(self):
        self.assertEqual(pilot.heater_command(200.0, 0.0), 4.0)
        self.assertEqual(pilot.heater_command(200.0, 28.0), 30.0)
        self.assertEqual(pilot.heater_command(-12.0, 8.0), 4.0)
        self.assertEqual(pilot.heater_command(-12.0, 2.0), 0.0)


class TrajectoryTests(unittest.TestCase):
    def test_short_forward_run_retains_isothermal_start_and_conserves_energy(self):
        scenario = pilot.Scenario("analytic", 19, fixture_area=.000109)
        protocol = pilot.Protocol("profile-24", "profile", amplitude=24.0)
        model = pilot.PilotModel(CALIBRATION, scenario, protocol)
        observed, truth, summary = pilot.simulate_trajectory(CALIBRATION, scenario, protocol, horizon_s=20)

        for node in ("stage1", "stage2", "fixture"):
            self.assertAlmostEqual(truth[f"{node}_k"][0], 300.0)
            self.assertLess(truth[f"{node}_k"][-1], 300.0)
        self.assertTrue(np.isnan(truth["vtn_k"]).all())
        self.assertEqual(summary["status"], "horizon")
        self.assertEqual(summary["stop_time_s"], 20)
        self.assertIsNone(summary["full_plateau"])
        self.assertNotIn("heater_energy_j", observed)
        self.assertNotIn("cooling_energy_j", observed)

        fixture_energy = model.masses[2] * model.copper.specific_enthalpy(truth["fixture_k"])
        stage2_energy = model.masses[1] * model.storage.specific_enthalpy(truth["stage2_k"])
        heater = truth["heater_energy_j"]
        contact = truth["contact_energy_j"]
        cooling = truth["cooling_energy_j"]
        self.assertGreater(heater[-1], 0.0)
        np.testing.assert_allclose(
            fixture_energy - fixture_energy[0], heater + truth["fixture_radiation_energy_j"] - contact,
            rtol=0, atol=1e-6,
        )
        np.testing.assert_allclose(
            stage2_energy - stage2_energy[0], contact + truth["stage2_radiation_energy_j"] - cooling,
            rtol=0, atol=1e-6,
        )


class WindowTests(unittest.TestCase):
    def test_guard_rejects_early_biased_window_and_wide_excursion(self):
        expected = 3 * hypot(.005, .009) + 4 * .002 + .005
        self.assertAlmostEqual(pilot.GUARD_K, expected)
        low = np.array([49.9812, 49.68, 49.80, 48.001])
        high = np.array([49.9992, 49.70, 50.02, 49.0])
        raw = pilot.guarded_cells(low, high, guard=0.0)
        guarded = pilot.guarded_cells(low, high)
        self.assertGreaterEqual(raw[0], 0)
        self.assertEqual(guarded[0], -1)
        self.assertEqual(guarded[1], raw[0])
        self.assertEqual(raw[2], -1)
        self.assertGreaterEqual(raw[3], 0)
        self.assertEqual(guarded[3], -1)

    def test_half_open_upper_boundary_and_global_upper_edge(self):
        low = np.array([49.0, 50.0, 299.0, 299.0, 2.79, 300.0])
        high = np.array([50.0, 50.0, 300.0, 300.01, 2.80, 300.0])
        result = pilot.guarded_cells(low, high, guard=0.0)
        self.assertEqual(result[0], -1)
        self.assertGreaterEqual(result[1], 0)
        self.assertGreaterEqual(result[2], 0)
        self.assertEqual(result[3], -1)
        self.assertEqual(result[4], -1)
        self.assertEqual(result[5], result[2])

    def test_first_window_is_causal_and_shortest_at_same_delivery(self):
        delivery = np.array([10.0, 10.0, 12.0, 8.0, 9.0, 10.0, 11.0])
        duration = np.array([12.0, 6.0, 6.0, 6.0, 6.0, 6.0, 12.0])
        cells = np.array([0, 0, 0, 1, 1, -1, 2])
        eligible = np.array([True, True, True, False, True, True, True])
        result = pilot.first_windows(delivery, duration, cells, eligible)
        # The later window in cell 0 would satisfy the exact truth check,
        # but the online choice cannot use that result to replace index 1.
        truth_ok = np.array([True, False, True, True, True, True, True])
        np.testing.assert_array_equal(result, [4, 1, 6])
        np.testing.assert_array_equal(result[truth_ok[result]], [4, 6])


class CalorimetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pilot.PilotModel(
            CALIBRATION, pilot.Scenario("analytic", 19), pilot.Protocol("free", "free"),
        )

    @staticmethod
    def observations():
        time = .4 * np.arange(46)
        return {
            "time_s": time,
            "temperature_delivery_s": time + .207,
            "iv_delivery_s": time + .021,
            "stage1_k": np.full_like(time, 299.0),
            "stage2_k": np.full_like(time, 49.0),
            "fixture_k": np.full_like(time, 49.1),
            "voltage_v": np.full_like(time, 2.0),
            "current_a": np.full_like(time, .5),
        }

    def test_known_thermal_diagnostic_preserves_delays_data_gaps_and_map(self):
        obs = self.observations()
        obs["stage2_k"][0] = np.nan
        nominal = pilot.estimate_windows(obs, self.model)
        known = pilot.estimate_windows(obs, self.model, known_thermal=True)
        self.assertFalse(nominal["quality"][0])
        self.assertTrue(nominal["quality"][1])
        np.testing.assert_array_equal(nominal["quality"], known["quality"])
        np.testing.assert_array_equal(nominal["strict"], known["strict"])
        self.assertAlmostEqual(nominal["delivery_s"][1], 6.4 + .207)
        self.assertAlmostEqual(nominal["q_c"][1], 1.0)
        self.assertAlmostEqual(nominal["Q2"][1], 1.0 + radiation(49.0, .000435))
        self.assertTrue(nominal["q_c_synthetic_eligible"][1])
        self.assertFalse(nominal["Q2_synthetic_eligible"][1])
        self.assertTrue(known["Q2_synthetic_eligible"][1])
        self.assertFalse(known["Q2_supported_eligible"].any())

    def test_missing_interior_samples_have_an_explicit_maximum_gap(self):
        obs = self.observations()
        obs["current_a"][4] = np.nan
        with_one_missing = pilot.estimate_windows(obs, self.model)
        self.assertTrue(with_one_missing["quality"][0])
        obs["current_a"][5] = np.nan
        with_two_missing = pilot.estimate_windows(obs, self.model)
        self.assertFalse(with_two_missing["quality"][0])

    def test_observed_energy_integral_and_truth_for_delivered_power_step(self):
        obs = self.observations()
        obs["current_a"][:8] = 0.0
        obs["current_a"][8:] = 1.0
        # A previous acquisition may arrive after the final temperature.
        obs["iv_delivery_s"][10] = 6.4
        estimates = pilot.estimate_windows(obs, self.model)
        self.assertAlmostEqual(estimates["delivery_s"][0], 6.4)
        # Trapezoid over U*I observations integrates the step from the
        # midpoint between the samples at 2.8 s and 3.2 s.
        self.assertAlmostEqual(estimates["heat_w"][0], 1.0)
        time = .1 * np.arange(181)
        contact = 2.0 * np.maximum(time - 3.2, 0.0)
        truth = {
            "time_s": time,
            "stage2_k": np.full_like(time, 49.0),
            "map_extended": np.ones_like(time, dtype=np.uint8),
            "contact_energy_j": contact,
            "cooling_energy_j": contact + radiation(49.0, .000435) * time,
        }
        exact = pilot.truth_windows(truth, estimates)
        self.assertAlmostEqual(exact["q_c"][0], 2.0 * (6.0 - 3.2) / 6.0)
        self.assertNotAlmostEqual(exact["q_c"][0], estimates["q_c"][0])

    def test_missed_crossing_invalidates_first_claim_without_later_replacement(self):
        obs = self.observations()
        estimates = pilot.estimate_windows(obs, self.model)
        time = .1 * np.arange(181)
        t2 = np.full_like(time, 49.0)
        t2[21] = 50.01  # The excursion at 2.1 s is invisible at 0.4 s reads.
        truth = {
            "time_s": time,
            "stage1_k": np.full_like(time, 299.0),
            "stage2_k": t2,
            "map_extended": np.ones_like(time, dtype=np.uint8),
            "contact_energy_j": time,
            "cooling_energy_j": (1.0 + radiation(49.0, .000435)) * time,
            "heater_w": np.ones_like(time),
        }
        reports, _, _ = pilot.validate_windows(estimates, truth, time[-1])
        metric = reports["end"]["q_c_synthetic"]
        self.assertEqual(metric["claims"], 1)
        self.assertEqual(metric["confirmed_cells"], 0)
        self.assertEqual(metric["false_claims"], 1)
        self.assertGreater(metric["window_claims"], metric["window_false"])


def tuning_case(zones, cells, time, peak):
    return dict(zones_reached=zones, confirmed_cells=cells, last_goal_s=time, peak_w=peak)


class FreezeTests(unittest.TestCase):
    def test_worst_case_zones_precede_total_cells_and_individual_winner(self):
        asymmetric = [tuning_case(5, 50, 60, 12), tuning_case(0, 12, None, 12)]
        balanced = [tuning_case(1, 16, 90, 18), tuning_case(1, 15, 110, 18)]
        self.assertLess(pilot.rank_candidate(balanced, 1), pilot.rank_candidate(asymmetric, 0))

    def test_rank_uses_cells_then_worst_time_then_peak_then_manifest_order(self):
        early = [tuning_case(2, 18, 9, 22), tuning_case(2, 22, 45, 9)]
        late = [tuning_case(2, 22, 11, 10), tuning_case(2, 18, 50, 11)]
        fewer = [tuning_case(2, 15, 10, 2), tuning_case(2, 16, 15, 2)]
        self.assertLess(pilot.rank_candidate(early, 1), pilot.rank_candidate(late, 0))
        self.assertLess(pilot.rank_candidate(late, 1), pilot.rank_candidate(fewer, 0))

        low_peak = [tuning_case(0, 1, None, 1), tuning_case(0, 3, None, 3)]
        high_peak = [tuning_case(0, 3, None, 2), tuning_case(0, 1, None, 4)]
        self.assertLess(pilot.rank_candidate(low_peak, 1), pilot.rank_candidate(high_peak, 0))
        self.assertLess(pilot.rank_candidate(low_peak, 0), pilot.rank_candidate(low_peak, 1))

    def test_frozen_control_manifest_rejects_tampering_and_overlap(self):
        manifest = {"tuning_ids": ["train-a", "train-b"], "control_ids": ["check-a"]}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            digest = pilot.save_freeze(output, manifest)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            self.assertEqual(pilot.load_freeze(output), manifest)
            [record] = output.glob("*.json")
            record.write_text(record.read_text().replace("check-a", "check-b"), encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.load_freeze(output)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            overlap = dict(manifest, control_ids=["train-b"])
            with self.assertRaises(ValueError):
                pilot.save_freeze(output, overlap)
                pilot.load_freeze(output)


if __name__ == "__main__":
    unittest.main()
