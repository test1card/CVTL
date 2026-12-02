import unittest

import numpy as np

from contact_estimate import estimate_absolute, estimate_paired
from contact_mass import ContactScenario, choose_mass, trajectory_diagnostics
from model import Copper
from run import CATALOG, TRUTH_COLUMNS


class ContactMassTests(unittest.TestCase):
    def test_contact_normalization_preserves_force_and_sign(self):
        base, varied = Copper(CATALOG), ContactScenario(3.75)
        force, resistance, flow = base.contact(6., 9.)
        actual_force, actual_resistance, actual_flow = varied.contact(6., 9.)
        self.assertEqual(actual_force, force)
        self.assertAlmostEqual(actual_resistance / resistance, 3.75 / 2.70)
        self.assertAlmostEqual(actual_flow / flow, 2.70 / 3.75)
        self.assertEqual(varied.contact(9., 9.)[-1], 0.)

    def test_feedback_difference_uses_only_the_two_cold_temperatures(self):
        copper = Copper(CATALOG)
        rows = np.zeros((2, len(TRUTH_COLUMNS)))
        columns = {name: i for i, name in enumerate(TRUTH_COLUMNS)}
        rows[:, columns["time_s"]] = [0., 12.]
        rows[:, columns["stage2_k"]] = 20.
        rows[:, columns["fixture_k"]] = 24.
        rows[:, columns["vtn_k"]] = [300., 280.]
        rows[:, columns["requested_heat_w"]] = [copper.bridge(t, 24.) for t in (300., 280.)]
        rows[:, columns["contact_resistance_k_w"]] = 1.2
        metrics = trajectory_diagnostics(rows, copper)
        self.assertAlmostEqual(metrics["max_feedback_difference_w"], copper.bridge(24., 20.))
        self.assertAlmostEqual(metrics["final_feedback_difference_w"], copper.bridge(24., 20.))
        self.assertAlmostEqual(metrics["max_drift_k"], 20.)
        expected = 1 - copper.bridge(280., 24.) / copper.bridge(300., 24.)
        self.assertAlmostEqual(metrics["worst_isothermal_bias_fraction"], expected)
        rows[:, columns["stage2_k"]] = 51.
        self.assertIsNone(trajectory_diagnostics(rows, copper)["worst_isothermal_bias_fraction"])

    def test_mass_selection_requires_supported_cold_result(self):
        rows = [
            {"mass_kg": 1., "worst_isothermal_bias_fraction": None},
            {"mass_kg": 2., "worst_isothermal_bias_fraction": .011},
            {"mass_kg": 5., "worst_isothermal_bias_fraction": .010},
            {"mass_kg": 10., "worst_isothermal_bias_fraction": .004},
            {"mass_kg": None, "worst_isothermal_bias_fraction": 0.},
        ]
        self.assertEqual(choose_mass(rows), 5.)
        self.assertIsNone(choose_mass([*rows[:2], rows[-1]]))

    def test_paired_energy_cancels_storage_on_common_temperature_bounds(self):
        class LinearEnthalpy:
            def specific_enthalpy(self, temperature_k):
                return 2 * temperature_k

        t2 = np.array([25., 15., 5.])
        paths = {
            "loaded": np.column_stack(([0., 10., 20.], t2+50, t2, [22.]*3,
                                       [300.]*3, [0., 30., 60.])),
            "passive": np.column_stack(([0., 5., 10.], t2+48, t2, t2+2,
                                        [300.]*3, [0.]*3)),
        }
        areas = {"loaded": 0., "passive": 0.}
        matched, missing = estimate_paired(paths, LinearEnthalpy(), 1., areas, (20., 10., 3.))
        self.assertEqual(matched["status"], "matched")
        self.assertAlmostEqual(matched["loaded"]["begin_s"], 5.)
        self.assertAlmostEqual(matched["passive"]["end_s"], 7.5)
        self.assertAlmostEqual(matched["difference_energy_j"], 30. - 20.)
        self.assertEqual(missing["status"], "not_reached")
        self.assertIsNone(missing["difference_energy_j"])

    def test_scenario_corners_enclose_nominal_for_fixed_observations(self):
        time = np.arange(31)*.4
        cold = np.linspace(30., 25., len(time))
        trace = np.column_stack((time, cold+50., cold, cold+1., np.full_like(time, 300.),
                                 2.*time))
        estimates = estimate_absolute({"loaded": trace, "passive": trace}, Copper(CATALOG),
                                      {"stage2": .8, "fixture": .3},
                                      {"loaded": .000435, "passive": .000435}, 392.)
        row, = estimates["loaded"]
        self.assertLess(row["lower_w"], row["cooling_w"])
        self.assertLess(row["cooling_w"], row["upper_w"])
