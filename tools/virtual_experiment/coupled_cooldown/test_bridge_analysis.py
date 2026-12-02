import unittest

import numpy as np

from bridge_analysis import BridgeCopper, applied_power, bridge_power
from model import Copper
from run import CATALOG, HEATER_MAX_W


class BridgeAnalysisTests(unittest.TestCase):
    def test_isothermal_start_and_geometry_proportionality(self):
        copper = Copper(CATALOG)
        tv, tf = np.array([300., 297., 297.]), np.array([300., 50., 8.])
        integral, nominal = bridge_power(copper, .006, tv, tf)
        _, stronger = bridge_power(copper, .012, tv, tf)
        np.testing.assert_allclose(nominal, [copper.bridge(a, b) for a, b in zip(tv, tf)])
        np.testing.assert_allclose(stronger, 2. * nominal)
        self.assertEqual(integral[0], 0.)
        self.assertEqual(nominal[0], 0.)
        self.assertGreater(nominal[2], nominal[1])

    def test_simulated_bridge_reuses_signed_reference_law(self):
        copper, stronger = Copper(CATALOG), BridgeCopper(.009)
        for tv, tf in ((300., 300.), (296., 18.), (18., 296.)):
            _, expected = bridge_power(copper, .009, tv, tf)
            self.assertAlmostEqual(stronger.bridge(tv, tf), expected)

    def test_ideal_heater_clips_without_changing_request(self):
        request = np.array([-2., 0., 3., HEATER_MAX_W, HEATER_MAX_W+1.])
        actual = applied_power(request)
        np.testing.assert_array_equal(actual, [0., 0., 3., HEATER_MAX_W, HEATER_MAX_W])
        self.assertEqual(request[-1], HEATER_MAX_W+1.)
