"""Analytic checks for the offline virtual contact model."""

import math
import unittest

import numpy as np

from apiezon_bridge import ApiezonBridge
from model import HeatDomainError


class ApiezonBridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contact = ApiezonBridge()

    def test_published_cold_and_warm_anchors_with_area_transfer(self):
        contact = self.contact
        self.assertAlmostEqual(contact.conductance(4.2), 7.057778838430563)
        self.assertAlmostEqual(contact.conductance(6.), 12.267782940970845)
        self.assertAlmostEqual(contact.conductance(20.1), 22.05698850316616)
        self.assertAlmostEqual(contact.conductance(293.), 79.68976491466483)

    def test_exact_cold_integral_and_signed_zero(self):
        expected = (73 / 10.2)**2 * .0149 * (6.**2.55 - 4.2**2.55) / 2.55
        self.assertAlmostEqual(self.contact.bridge(6., 4.2), expected)
        self.assertEqual(self.contact.bridge(4.2, 6.), -self.contact.bridge(6., 4.2))
        self.assertEqual(self.contact.bridge(300., 300.), 0.)

    def test_interpolation_joins_and_derivative(self):
        contact = self.contact
        for t in (6., 20.1, 39.2, 58.6, 77.4, 96.6, 146.4, 196., 248.1, 293.):
            left = contact.bridge(t, t-1e-5)/1e-5
            right = contact.bridge(t+1e-5, t)/1e-5
            np.testing.assert_allclose((left, right), contact.conductance(t), rtol=2e-6)
        exponent = math.log(19040/19810)/math.log(293/248.1)
        self.assertAlmostEqual(contact.conductance(300.), contact.conductance(293.)*(300/293)**exponent)

    def test_temperature_outside_model_is_explicit(self):
        for t in (3.99, 300.01, math.nan):
            with self.assertRaises(HeatDomainError):
                self.contact.bridge(t, 100.)
            with self.assertRaises(HeatDomainError):
                self.contact.bridge(100., t)

    def test_step_limit_uses_both_virtual_bridge_nodes(self):
        mass_f, mass_v = .3, 5.
        temperatures = (100., 50., 70., 80.)
        c_f = mass_f * self.contact.specific_heat_capacity(70.)
        c_v = mass_v * self.contact.specific_heat_capacity(80.)
        expected = .5 / (self.contact.conductance(70.)/c_f
                         + self.contact.conductance(80.)/c_v)
        self.assertAlmostEqual(self.contact.step_limit(temperatures, mass_f, mass_v), expected)
        self.assertAlmostEqual(self.contact.step_limit(temperatures, mass_f, mass_v, .25), expected/2)


if __name__ == "__main__":
    unittest.main()
