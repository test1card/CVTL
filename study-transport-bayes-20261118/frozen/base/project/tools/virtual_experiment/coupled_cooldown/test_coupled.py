from pathlib import Path
import unittest

import numpy as np

from model import Copper, cold_balance, radiation
from wirths import CoupledMap


class ThermalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.copper = Copper(Path(__file__).resolve().parents[3] / "data/materials/nist.csv")

    def test_preload_and_contact(self):
        force, resistance, flow = self.copper.contact(293, 293)
        self.assertAlmostEqual(force, 2500)
        self.assertAlmostEqual(resistance, 2.7)
        self.assertEqual(flow, 0)
        force, resistance, _ = self.copper.contact(4.2, 4.2)
        self.assertAlmostEqual(force, 2357.46, places=1)
        self.assertLess(resistance, 2.7)
        self.assertGreater(self.copper.contact(35, 36)[2], 0)
        self.assertLess(self.copper.contact(36, 35)[2], 0)

    def test_isothermal_and_bridge_signs(self):
        self.assertEqual(self.copper.bridge(300, 300), 0)
        self.assertEqual(radiation(300, .01), 0)
        self.assertGreater(radiation(50, .01), 0)
        self.assertGreater(self.copper.bridge(300, 35), 0)
        self.assertAlmostEqual(self.copper.bridge(300, 35), -self.copper.bridge(35, 300))

    def test_contact_cancels_in_cold_boundary(self):
        for flow in (-3.0, 0.0, 4.0):
            stage2, fixture = cold_balance(8.0, flow, 1.4, .2)
            self.assertAlmostEqual(stage2+fixture, -6.4)

    def test_estimator_uses_both_enthalpies(self):
        from estimate import estimate_case

        class LinearEnthalpy:
            def specific_enthalpy(self, temperature):
                return 2 * temperature

        time = np.arange(61) * .4
        # The two endpoint enthalpy changes total −4.2 J/s. Heater adds 1 W.
        observations = np.column_stack((time, 180-time, 140-time, 150-time/3,
                                        np.full_like(time, 300), time))
        masses = {"stage2": 2.0, "fixture": .3}
        result = list(estimate_case("test", observations, LinearEnthalpy(), masses, 0.0))
        self.assertEqual(len(result), 2)
        for row in result:
            self.assertAlmostEqual(row[-1], 5.2)


class LoadMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CoupledMap()

    def test_300_k_start_and_forward_residual(self):
        powers = self.model.power(300, 300)
        np.testing.assert_allclose(powers, [171.821, 39.816], atol=.1)
        np.testing.assert_allclose(self.model.forward(*powers), [300, 300], atol=.20)

    def test_fixed_stage2_changes_with_warm_state(self):
        cold_a = self.model.power(75, 100)[1]
        cold_b = self.model.power(150, 100)[1]
        self.assertGreater(cold_a-cold_b, 2)

    def test_reject_outside_support(self):
        with self.assertRaises(ValueError):
            self.model.power(27.5, 2.32)


if __name__ == "__main__":
    unittest.main()
