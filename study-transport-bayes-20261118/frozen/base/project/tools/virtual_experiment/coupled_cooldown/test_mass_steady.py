"""Analytic checks for the two equal contacts and the scenario map edge."""

import unittest

import numpy as np

from mass_steady import EqualContacts, ExtendedMap
from wirths import CoupledMap, OutsideMap


class MassSteadyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.copper = EqualContacts()
        cls.strict = CoupledMap()
        cls.extended = ExtendedMap(cls.strict)
        cls.clipped = ExtendedMap(cls.strict, clip=True)

    def test_both_links_have_the_same_signed_flux_and_secant(self):
        for hot, cold in ((300., 100.), (75., 30.), (5., 3.), (3.1, 3.)):
            preload, resistance, flux = self.copper.contact(cold, hot)
            self.assertTrue(np.isnan(preload))
            self.assertAlmostEqual(flux, self.copper.bridge(hot, cold))
            self.assertAlmostEqual(resistance*flux, hot-cold)
            self.assertAlmostEqual(self.copper.contact(hot, cold)[2], -flux)
        self.assertEqual(self.copper.contact(4., 4.)[2], 0.)
        self.assertAlmostEqual(self.copper.contact(4., 4.)[1], 1/self.copper.conductance(4.))

    def test_extension_matches_strict_edge_and_uses_the_two_rows(self):
        m = self.extended
        t2 = 29.5
        t0, q0, t1, q1 = m.edge_at(t2)
        np.testing.assert_allclose(m.power(t0, t2), (0., q0), atol=1e-10)
        state = (t0 - 2*(t1-t0), t2)
        signed = m.power(*state)
        np.testing.assert_allclose(signed, (-2., q0-2*(q1-q0)), atol=1e-10)
        np.testing.assert_allclose(self.clipped.power(*state), (0., signed[1]), atol=1e-10)
        self.assertTrue(m.outside(*state))
        self.assertEqual(m.power(100., 90.), self.strict.power(100., 90.))

    def test_other_edges_and_limit_are_rejected(self):
        t0, _, t1, _ = self.extended.edge_at(29.5)
        for state in ((t0-14*(t1-t0), 29.5), (100., 2.8), (48., 300.)):
            with self.subTest(state=state), self.assertRaises(OutsideMap):
                self.extended.power(*state)
            with self.subTest(state=state), self.assertRaises(OutsideMap):
                self.clipped.power(*state)


if __name__ == "__main__":
    unittest.main()
