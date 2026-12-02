"""Analytic checks for the stationary tail and continuation of cold properties."""

import unittest

import numpy as np

from apiezon_bridge import ApiezonBridge
from model import ColdStorage, HeatDomainError
from steady_tail import TailCopper, SteadyWindow, continued_storage, make_state


class SteadyTailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = ApiezonBridge()
        cls.new = TailCopper()

    def test_restart_preserves_old_enthalpies_and_rates_inputs(self):
        old, new = self.old, self.new
        archive = ColdStorage(old, .84, 392.)
        continued = continued_storage(new, .84, 392.)
        temperatures = np.array([59.4, 4.203, 4.209, 4.210])
        counters = [16000., 20000., 401680.]
        row = np.r_[3440.8, temperatures, counters]
        np.testing.assert_allclose(make_state(row, old, archive), make_state(row, new, continued),
                                   rtol=0, atol=1e-10)
        self.assertEqual(new.contact(temperatures[1], temperatures[2]),
                         old.contact(temperatures[1], temperatures[2]))
        self.assertEqual(new.bridge(temperatures[3], temperatures[2]),
                         old.bridge(temperatures[3], temperatures[2]))

    def test_cold_models_positive_continuous_and_guarded(self):
        copper = self.new
        for t in (2.8, 3., 3.999999):
            self.assertGreater(copper.specific_heat_capacity(t), 0.)
            self.assertLess(copper.specific_enthalpy(t), 0.)
            self.assertAlmostEqual(copper.temperature(copper.specific_enthalpy(t)), t)
        for t, law in ((4., copper.specific_heat_capacity), (4., copper.conductance),
                       (4.2, lambda t: copper.contact(t, t)[1])):
            self.assertAlmostEqual(law(t - 1e-8), law(t), places=6)
        self.assertEqual(copper.contact(3., 3.)[2], 0.)
        self.assertAlmostEqual(copper.bridge(3., 3.1), -copper.bridge(3.1, 3.))
        with self.assertRaises(HeatDomainError):
            copper.specific_enthalpy(2.79)
        with self.assertRaises(HeatDomainError):
            copper.conductance(2.79)

    def test_full_600_seconds_and_reset_on_fourth_node(self):
        window = SteadyWindow()
        zero = np.zeros(4)
        temperature = np.array([51., 3., 3., 3.])
        for sec in range(600):
            self.assertIsNone(window.observe(sec, temperature, zero, zero))
        self.assertIsNotNone(window.observe(600., temperature, zero, zero))
        self.assertIsNone(window.observe(601., temperature, zero, [0., 0., 0., .01]))
        for sec in range(602, 1202):
            self.assertIsNone(window.observe(sec, temperature, zero, zero))
        self.assertIsNotNone(window.observe(1202., temperature, zero, zero))

    def test_range_is_separate_from_derivative(self):
        window = SteadyWindow()
        zero = np.zeros(4)
        for sec in range(601):
            temperature = np.array([51. + .011*sec/600., 3., 3., 3.])
            result = window.observe(sec, temperature, zero, zero)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
