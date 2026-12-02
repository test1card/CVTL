import unittest

import numpy as np

from contact_split import effective_resistance, envelope, split_windows
from model import Copper
from run import CATALOG


class ContactSplitTests(unittest.TestCase):
    def test_envelope_contains_enthalpy_shift_and_full_radiation_span(self):
        lower, upper = envelope(21.3, -16.4, .2)
        self.assertAlmostEqual(lower, 4.7)
        self.assertAlmostEqual(upper, 21.5)
        self.assertAlmostEqual(upper - lower, 16.8)
        lower, upper = envelope(5., .2, .1)
        self.assertAlmostEqual(lower, 4.9)
        self.assertAlmostEqual(upper, 5.3)

    def test_resistance_uses_time_average_and_rejects_unresolved_flow(self):
        time = np.array([0., 1., 3.])
        gap = np.array([.02, .12, .04])
        self.assertAlmostEqual(effective_resistance(gap, time, 2.), .23/6.)
        self.assertIsNone(effective_resistance(gap, time, .4))
        self.assertIsNone(effective_resistance(np.array([0., .12, .04]), time, 2.))
        self.assertIsNone(effective_resistance(np.array([.01, .01, .01]), time, 2.))

    def test_steady_fixture_contact_is_heater_power_without_contact_law(self):
        time = np.arange(31) * .4
        observations = np.column_stack((time, np.full_like(time, 55.), np.full_like(time, 6.),
                                        np.full_like(time, 6.2), np.full_like(time, 299.),
                                        2. * time))
        window, = split_windows(observations, Copper(CATALOG),
                                {"stage2": .8, "fixture": .3}, 0., 392.)
        self.assertAlmostEqual(window["nominal_w"], 2.)
        self.assertAlmostEqual(window["contact_flux_w"], 2.)
        self.assertAlmostEqual(window["contact_resistance_k_w"], .1)
        self.assertEqual(window["contact_combined_span_w"], 0.)
        self.assertGreater(window["contact_stage2_only_span_w"], 0.)
        self.assertAlmostEqual(window["upper_w"] - window["lower_w"], 0.)
