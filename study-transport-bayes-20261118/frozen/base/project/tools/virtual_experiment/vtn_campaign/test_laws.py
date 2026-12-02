"""N1 law invariants and causal controller replay."""

import unittest

import numpy as np

from tools.virtual_experiment.vtn_campaign import laws
from tools.virtual_experiment.vtn_v3 import dynamics
from tools.virtual_experiment.vtn_v3.test_dynamics import BASE, CALIBRATION, NOMINAL


def functional(**overrides):
    row = dict(law_id="F000", energy_300_to_4_j=1e4, fraction_warm=.04,
               fraction_mid=.36, fraction_cold=.6, tail_policy="natural",
               gain_interp="linear_logG_log_observed_T2")
    row.update(zip(laws.GAIN_FIELDS, [.05, 100., .05, .5, 10., 100., .05, 100.], strict=True))
    return dict(row, **overrides)


class N1Laws(unittest.TestCase):
    def test_controls_without_duplicate_baselines(self):
        rows = [functional(law_id=f"F{i:03d}") for i in range(256)]
        design = laws.build_laws(rows)
        self.assertEqual(design[:256], rows)
        self.assertEqual(len(set(row["law_id"] for row in design)), 288)
        self.assertEqual(len({(row["reference_mass_kg"], row["reference_G293_w_k"])
                              for row in design[256:281]}), 25)
        self.assertEqual([row["law_id"] for row in design[281:]], list(laws.CONTROL_IDS))
        self.assertEqual(next(row for row in design if row["law_id"] == "U1-base")
                         ["reference_mass_kg"], 10)

    def test_functional_energy_inverse_and_log_bridge(self):
        for refined in (False, True):
            for row in (functional(), functional(energy_300_to_4_j=1e6,
                                                 fraction_warm=.9, fraction_mid=.1, fraction_cold=0.)):
                law = laws.resolve_law(row, refined=refined)
                grid, enthalpy = law.temperature_k, law.enthalpy_j
                self.assertIsNone(law.reference_mass_kg)
                self.assertTrue((law.capacity_j_k > 0.).all())
                self.assertTrue((np.diff(enthalpy) > 0.).all())
                self.assertEqual(enthalpy[0], 0.)
                self.assertAlmostEqual((enthalpy[-1] - np.interp(4., grid, enthalpy))
                                       / row["energy_300_to_4_j"], 1., places=12)
                samples = [2.8, 4., 7.1, 28., 155., 300.]
                np.testing.assert_allclose(np.interp(np.interp(samples, grid, enthalpy), enthalpy, grid),
                                           samples, rtol=0., atol=1e-12)
                self.assertAlmostEqual(law.gain(np.sqrt(4.*6)), np.sqrt(.05*100.))
                self.assertAlmostEqual(law.gain(2.8), .05)
                np.testing.assert_allclose(law.table()["G293_w_k"], [row[key] for key in laws.GAIN_FIELDS])
                with self.assertRaises(dynamics.pilot.HeatDomainError):
                    law.gain(300.001)
        for invalid in (functional(energy_300_to_4_j=1.), functional(fraction_warm=.8),
                        functional(G293_at_T2_4K_w_k=0.)):
            with self.assertRaises(ValueError):
                laws.resolve_law(invalid)

    def test_feedback_profiles_use_only_causal_stage2(self):
        obs, *_ = dynamics.observation_frame(6201, 10.)
        obs["stage2_k"][:] = 30.
        obs["fixture_k"][:] = np.nan  # The profiles only measure stage2.
        for name, expected in (("T06", 6.), ("T24", 24.), ("P_A", 8.), ("P_B", 16.)):
            law = laws.resolve_law({"law_id": name})
            port = dynamics.select_port(obs, 0., law, -1)
            self.assertEqual(law.feedback(obs, 0., port)[0], 0.)
            port = dynamics.select_port(obs, 2., law, -1)
            self.assertFalse(law.active)
            self.assertTrue(law.needs_port)
            self.assertLess(port.sample_id, 5)
            self.assertEqual(law.feedback(obs, 2., port)[0], expected)
        obs["stage2_k"][:] = 2.8
        law = laws.resolve_law({"law_id": "P_B"})
        self.assertEqual(law.feedback(obs, 2., dynamics.select_port(obs, 2., law, -1))[0], 0.)

    def test_rate_ols_frozen_reference_and_delivery(self):
        law = laws.resolve_law({"law_id": "R24"})
        obs, *_ = dynamics.observation_frame(6201, 12.)
        t = obs["time_s"]
        obs["stage2_k"][:] = 15. + .2 * (8. - t)
        obs["stage2_k"][t < 2.] = 200.  # Outside the OLS window.
        obs["stage2_k"][t >= 8.] = 4.  # Measured but undelivered and future rows.
        port = dynamics.select_port(obs, 8., law, -1)
        request, speed, error = law.feedback(obs, 8., port)
        self.assertAlmostEqual(speed, .2, places=12)
        self.assertAlmostEqual(error, 0., places=12)
        ref = np.interp(port.stage2_k, law.table()["control_temperature_k"],
                        law.table()["reference_rate_k_s"])
        self.assertAlmostEqual(request, 24. * (.2/ref-1.))
        obs["stage2_k"][:port.sample_id-1] = np.nan
        self.assertEqual(law.feedback(obs, 8., port)[0], 0.)
        obs["stage2_k"][t >= 8.] = np.nan
        self.assertIsNone(dynamics.select_port(obs, 12., law, port.sample_id))

    def test_synthetic_control_replay_and_storage(self):
        for row in (functional(), BASE, {"law_id": "F"}, *({"law_id": name} for name in laws.CONTROL_IDS[1:])):
            with self.subTest(law_id=row["law_id"]):
                law = laws.resolve_law(row)
                obs, commands, truth, summary = laws.simulate(CALIBRATION, NOMINAL, law, 6201, horizon_s=20.)
                self.assertEqual(summary["terminal_reason"], "horizon")
                self.assertEqual(commands["request_w"][0], 0.)
                replay = dynamics.replay_controller(obs, law)
                np.testing.assert_array_equal(replay["used_sample_id"], commands["used_sample_id"])
                np.testing.assert_allclose(replay["request_w"], commands["request_w"], rtol=0., atol=1e-5)
                np.testing.assert_allclose(replay["applied_w"], commands["applied_w"], rtol=0., atol=1e-5)
                np.testing.assert_array_less(np.abs(np.diff(commands["applied_w"])), 4. + 1e-10)
                self.assertEqual(summary["energy_counters_j"]["heater_energy_j"], truth["heater_energy_j"][-1])
                if law.active:
                    np.testing.assert_allclose(truth["vtn_enthalpy_j"][0] - truth["vtn_enthalpy_j"],
                                               truth["virtual_bridge_energy_j"], rtol=0., atol=1e-6)
                else:
                    self.assertNotIn("vtn", summary["resolved_model"]["nodes"])
                if isinstance(law, laws.FunctionalLaw):
                    self.assertNotIn("vtn", summary["resolved_model"]["mass_kg"])
