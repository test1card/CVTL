"""Analytic checks for the ideal heater and continuity of warm map seams."""
import unittest
import numpy as np
from run import applied_heater
from unlimited import WarmMap
from wirths import CoupledMap, OutsideMap

class UnlimitedTests(unittest.TestCase):
    def test_ceiling_is_opt_in_for_the_ideal_case(self):
        self.assertEqual(applied_heater(22), 6)
        self.assertEqual(applied_heater(22, None), 22)
        self.assertEqual(applied_heater(-2, None), 0)
        self.assertEqual(applied_heater(2), 2)

    def test_warm_patch_matches_three_strict_edges(self):
        strict = CoupledMap()
        wide = WarmMap(strict)
        for patch, anchors in zip(wide.patches, (
            [(p, 50.) for p in (0., 15., 70.)] + [(70., q) for q in (52., 60., 70.)],
            [(p, 50.) for p in (100., 150., 200.)] + [(100., q) for q in (52., 55., 60.)],
        ), strict=True):
            for p, q in anchors:
                np.testing.assert_allclose(patch.power(*strict.forward(p,q)), (p,q), atol=1e-8)
        with self.assertRaises(OutsideMap):
            wide.power(20., 295.)
