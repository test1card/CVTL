import unittest

import numpy as np

from method_audit import pair_budget, segment_amplitude
from method_audit_windows import storage_fraction
from method_profile_audit import sampled_max_ratio


class MethodAuditTests(unittest.TestCase):
    def test_segment_uses_positive_released_energy(self):
        row = {"wirths_energy_j": 90., "ofhc_energy_loss_j": 30.}
        result = segment_amplitude(row, weight_integral_k=2., reference_amplitude=35.)
        self.assertEqual(result["amplitude_j_k"], 30.)
        self.assertEqual(result["reference_release_minus_wirths_j"], 10.)
        self.assertAlmostEqual(result["extra_energy_fraction"], 2/3)

    def test_pair_budget_applies_common_scales_to_differences(self):
        pair = {
            "loaded": {"heater_energy_j": 100., "radiation_energy_j": 30.,
                       "fixture_enthalpy_change_j": -50.},
            "passive": {"heater_energy_j": 20., "radiation_energy_j": 20.,
                        "fixture_enthalpy_change_j": -45.},
        }
        result = pair_budget(pair, boundary_mismatch_j=.7)
        self.assertEqual(result["difference_energy_j"], 95.)
        self.assertAlmostEqual(result["conservative_sum_j"], 11.4)

    def test_storage_fraction_keeps_energy_sign(self):
        self.assertAlmostEqual(storage_fraction(-20., -40., 80.), .75)
        self.assertAlmostEqual(storage_fraction(20., 10., 60.), -.5)
        self.assertIsNone(storage_fraction(-20., 10., 0.))

    def test_slope_criterion_rejects_missing_and_nonpositive_cooling_slopes(self):
        self.assertAlmostEqual(sampled_max_ratio(np.array([.1, .3]), np.array([.5, .75])), .4)
        for invalid in (0., -1., np.nan):
            self.assertIsNone(sampled_max_ratio(np.array([.1, .2]), np.array([.5, invalid])))
        self.assertIsNone(sampled_max_ratio(np.array([]), np.array([])))
