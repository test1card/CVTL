import unittest

import numpy as np

from estimate import estimate_case
from model import ColdStorage, Copper, cold_storage_weight
from run import CASES, CATALOG, chao_cold_balance, fit_cold_storage, rates, stage2_power_factor


class ColdDynamicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.copper = Copper(CATALOG)

    def test_heat_storage_is_positive_and_invertible(self):
        temperatures = np.array([4.2, 10., 20., 25., 40., 60., 100., 300.])
        storage = ColdStorage(self.copper, .8, 300.)
        enthalpy = storage.specific_enthalpy(temperatures)
        self.assertTrue(np.all(np.diff(enthalpy) > 0))
        np.testing.assert_allclose(storage.temperature(enthalpy), temperatures, atol=1e-10)
        self.assertTrue(np.all(storage.specific_heat_capacity(temperatures)
                               > self.copper.specific_heat_capacity(temperatures)))
        # Independent dense quadrature of the analytical excess C(T).
        grid = np.linspace(10., 20., 1001)
        expected = 300. * np.trapezoid(cold_storage_weight(grid), grid)
        stored = .8 * (storage.specific_enthalpy(grid[-1]) - storage.specific_enthalpy(grid[0])
                       - self.copper.specific_enthalpy(grid[-1])
                       + self.copper.specific_enthalpy(grid[0]))
        self.assertAlmostEqual(stored, expected, places=8)
        for invalid in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                ColdStorage(self.copper, .8, invalid)

    def test_amplitude_balances_integral_and_excludes_holdout(self):
        class KnownCooling:
            def power(self, _, stage2):
                if not 10 <= stage2 <= 20:
                    raise AssertionError("consulted the held-out temperature")
                return 5., 4.

        masses = np.array([2.6, .8, .3, 10.])
        balance = chao_cold_balance(self.copper, KnownCooling(), masses, 20., 10.)
        self.assertAlmostEqual(balance["wirths_energy_j"], 4 * balance["elapsed_s"])
        amplitude, details = fit_cold_storage(self.copper, KnownCooling(), masses)
        self.assertEqual(balance, details)
        storage = ColdStorage(self.copper, masses[1], amplitude)
        energy = (masses[1] * (storage.specific_enthalpy(20) - storage.specific_enthalpy(10))
                  + masses[2] * (self.copper.specific_enthalpy(20)
                                 - self.copper.specific_enthalpy(10)))
        self.assertAlmostEqual(energy, balance["wirths_energy_j"], places=8)

        class InsufficientCooling:
            def power(self, *_):
                return 0., 0.

        with self.assertRaises(ValueError):
            fit_cold_storage(self.copper, InsufficientCooling(), masses)

    def test_rates_keep_same_power_and_balance_across_contact(self):
        class KnownCooling:
            def power(self, *_):
                return 12., 4.

        masses = np.array([2.6, .8, .3, 10.])
        temperature = np.array([70., 15., 16., 299.])
        state = np.r_[self.copper.specific_enthalpy(temperature), np.zeros(3)]
        case = CASES["vtn-radiation"]
        before, _, before_diagnostics = rates(state, self.copper, KnownCooling(), masses, case)
        storage = ColdStorage(self.copper, masses[1], 300.)
        state[1] = storage.specific_enthalpy(temperature[1])
        after, recovered_t, diagnostics = rates(
            state, self.copper, KnownCooling(), masses, case, cold_storage=storage,
        )
        np.testing.assert_allclose(recovered_t, temperature)
        np.testing.assert_allclose(before, after)
        np.testing.assert_allclose(before_diagnostics, diagnostics)
        self.assertAlmostEqual(after[1:3] @ masses[1:3], diagnostics[4] + diagnostics[6] - 4.)

    def test_old_estimator_understates_cooling_on_cooling_trace(self):
        masses = {"stage2": .8, "fixture": .3}
        storage = ColdStorage(self.copper, masses["stage2"], 300.)
        time = np.arange(31) * .4
        cold = np.linspace(20., 10., len(time))
        observations = np.column_stack((time, cold+50, cold, cold+1, cold+100, time))
        old = next(estimate_case("test", observations, self.copper, masses, 0.))[-1]
        new = next(estimate_case("test", observations, self.copper, masses, 0., storage))[-1]
        grid = np.linspace(10., 20., 1001)
        expected = 300. * np.trapezoid(cold_storage_weight(grid), grid) / time[-1]
        self.assertAlmostEqual(new - old, expected)
        self.assertLess(old, new)

    def test_power_control_only_acts_in_cold_band(self):
        self.assertEqual(stage2_power_factor(40.), 1.)
        self.assertEqual(stage2_power_factor(300.), 1.)
        self.assertAlmostEqual(stage2_power_factor(20.), 4/3)
        self.assertAlmostEqual(stage2_power_factor(4.2), 4/3)
        self.assertGreater(stage2_power_factor(25.), stage2_power_factor(35.))
