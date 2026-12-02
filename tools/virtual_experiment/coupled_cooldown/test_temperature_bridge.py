import unittest

import numpy as np

from model import Copper
from run import CASES, CATALOG, HEATER_MAX_W, rates
from temperature_bridge import profile_conductance


class TemperatureBridgeTests(unittest.TestCase):
    def test_profile_has_plateaus_and_smooth_endpoints(self):
        warm, upper = .024, 40.
        self.assertEqual(profile_conductance(300., warm, upper), warm)
        self.assertEqual(profile_conductance(40., warm, upper), warm)
        self.assertAlmostEqual(profile_conductance(24., warm, upper), .015)
        self.assertEqual(profile_conductance(8., warm, upper), .006)
        self.assertEqual(profile_conductance(6., warm, upper), .006)
        for end in (8., upper):
            h = .001
            slope = (profile_conductance(end+h, warm, upper)
                     - profile_conductance(end-h, warm, upper)) / (2*h)
            self.assertLess(abs(slope), 1e-7)

    def test_rates_use_stage2_and_keep_requested_and_applied_power_separate(self):
        class Cooling:
            def power(self, *_):
                return 12., 4.

        copper = Copper(CATALOG)
        case = CASES["vtn-radiation"]
        masses = np.array([2.6, .8, .3, 5.])
        state = np.r_[copper.specific_enthalpy([60., 35., 36., 299.]), np.zeros(3)]
        old, _, diagnostics = rates(state, copper, Cooling(), masses, case)
        equal, _, equal_diagnostics = rates(state, copper, Cooling(), masses, case,
                                          bridge_multiplier=lambda _: 1.)
        np.testing.assert_array_equal(old, equal)
        self.assertEqual(diagnostics, equal_diagnostics)

        def multiplier(t2):
            self.assertAlmostEqual(t2, 35.)
            return 10.

        revised, _, limited = rates(state, copper, Cooling(), masses, case,
                                    bridge_multiplier=multiplier)
        self.assertAlmostEqual(limited[3], 10. * diagnostics[3])
        self.assertEqual(limited[4], HEATER_MAX_W)
        self.assertEqual(limited[-1], 1)
        self.assertAlmostEqual(revised[3]*masses[3], -limited[3])
        self.assertAlmostEqual((revised[2]-old[2])*masses[2], limited[4]-diagnostics[4])

        def unexpected(_):
            raise AssertionError("выключенная ВТН использовала профиль")

        passive = dict(case, vtn_enabled=False)
        _, _, off = rates(state, copper, Cooling(), masses, passive, bridge_multiplier=unexpected)
        self.assertEqual(off[3:5], (0., 0.))
