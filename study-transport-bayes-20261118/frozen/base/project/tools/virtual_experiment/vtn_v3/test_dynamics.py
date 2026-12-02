"""Analytical and short synthetic regressions for the v3 trajectory."""

import unittest
from unittest.mock import patch

import numpy as np

from tools.virtual_experiment.vtn_v3 import dynamics


CALIBRATION = {
    "profile": "test_only",
    "hardware_enabled": False,
    "mass_kg": {"stage1": 2.6454, "stage2": .8435, "fixture": .3},
    "stage2_extra_capacity_j_k": 392.52,
    "cases": {"loaded": {"stage1_area_m2": .035, "stage2_area_m2": .003}},
}
NOMINAL = {"scenario_id": "N"}
BASE = {
    "law_id": "U1-base",
    "reference_mass_kg": "10",
    "reference_G293_w_k": "1",
    "modifier": "none",
    "tail_policy": "natural",
}


class DynamicsTests(unittest.TestCase):
    def test_capacity_mix_reallocates_same_energy_and_is_invertible(self):
        for refined in (False, True):
            base = dynamics.resolve_law(BASE, refined=refined)
            mixed = dynamics.resolve_law(
                dict(BASE, modifier="constant_energy_capacity_mix",
                     energy_transfer_fraction=".03", capacity_target="cold"),
                refined=refined,
            )
            i4 = np.searchsorted(base.temperature_k, 4.)
            i10 = np.searchsorted(base.temperature_k, 10.)
            self.assertGreater(mixed.enthalpy_j[i10] - mixed.enthalpy_j[i4],
                               base.enthalpy_j[i10] - base.enthalpy_j[i4])
            self.assertAlmostEqual(mixed.enthalpy_j[-1] - mixed.enthalpy_j[i4],
                                   base.enthalpy_j[-1] - base.enthalpy_j[i4], places=6)
            self.assertEqual(mixed.enthalpy_j[0], 0.)
            self.assertTrue(np.all(mixed.capacity_j_k > 0.))
            self.assertTrue(np.all(np.diff(mixed.enthalpy_j) > 0.))
            temperatures = np.array([2.8, 4., 17.53, 60.005, 300.])
            energies = np.interp(temperatures, mixed.temperature_k, mixed.enthalpy_j)
            np.testing.assert_allclose(np.interp(energies, mixed.enthalpy_j, mixed.temperature_k),
                                       temperatures, rtol=0., atol=1e-12)

    def test_gain_bump_and_bridge_sign_independent_of_physical_contact(self):
        law = dynamics.resolve_law(dict(
            BASE, modifier="local_bridge_bump", observed_T2_low_k="20",
            observed_T2_high_k="30", bridge_multiplier="2",
        ))
        np.testing.assert_allclose([law.gain(t) for t in (2.8, 20., np.sqrt(600.), 30., 300.)],
                                   [1., 1., 2., 1., 1.])
        with self.assertRaises(dynamics.pilot.HeatDomainError):
            law.gain(300.01)
        base = dynamics.ForwardModel(CALIBRATION, NOMINAL, law)
        stress = dynamics.ForwardModel(CALIBRATION, dict(NOMINAL, Gc_factor=2/3), law)
        for tv, tf in ((20., 20.), (21., 20.), (20., 21.)):
            port = dynamics.Port(0, 0., 25., tf, law.gain(25.))
            bridge = base.bridge(tv, port)
            self.assertEqual(bridge, stress.bridge(tv, port))
            self.assertEqual(np.sign(bridge), np.sign(tv - tf))

    def test_absolute_observation_prefix_and_controller_eligibility(self):
        short, short_t, short_iv, short_drop = dynamics.observation_frame(6201, 40.)
        long, long_t, long_iv, long_drop = dynamics.observation_frame(6201, 120.)
        n = len(short["time_s"])
        for key in short:
            np.testing.assert_array_equal(short[key], long[key][:n])
        for first, second in ((short_t, long_t), (short_iv, long_iv), (short_drop, long_drop)):
            np.testing.assert_array_equal(first, second[:n])
        self.assertTrue(short_drop[96])
        self.assertAlmostEqual(short["temperature_delivery_s"][19] - short["time_s"][19], .373)

        short["stage2_k"][:6] = [300.01, 299., 298., 297., 296., 290.]
        short["fixture_k"][:6] = [300.02, 299., np.nan, 297., 301., 290.]
        law = dynamics.resolve_law(BASE)
        self.assertEqual(dynamics.select_port(short, 0., law, -1).sample_id, -1)
        self.assertEqual(dynamics.select_port(short, 2., law, -1).sample_id, 3)
        self.assertIsNone(dynamics.select_port(short, 6., law, 3))

    def test_trajectory_ledgers_causality_and_controller_replay(self):
        obs, commands, truth, summary = dynamics.simulate(
            CALIBRATION, NOMINAL, BASE, 6201, horizon_s=24.,
        )
        self.assertEqual(summary["terminal_reason"], "horizon")
        self.assertEqual(summary["stop_time_s"], 24.)
        self.assertEqual(len(commands["tick_id"]), 12)
        self.assertEqual(commands["used_sample_id"][0], -1)
        self.assertEqual(commands["request_w"][0], 0.)
        self.assertEqual(commands["held_fixture_k"][0], 300.)
        np.testing.assert_array_equal(obs["time_s"], truth["time_s"])
        used = commands["used_sample_id"][1:]
        self.assertTrue(np.all(obs["temperature_delivery_s"][used] <= commands["command_time_s"][1:]))
        np.testing.assert_array_equal(obs["fixture_k"][used], commands["held_fixture_k"][1:])
        np.testing.assert_array_equal(obs["stage2_k"][used], commands["held_stage2_k"][1:])
        self.assertEqual(truth["fixture_enthalpy_j"][-1], summary["final_enthalpy_j"]["fixture"])
        np.testing.assert_allclose(truth["vtn_enthalpy_j"][0] - truth["vtn_enthalpy_j"],
                                   truth["virtual_bridge_energy_j"], rtol=0., atol=1e-6)
        np.testing.assert_allclose(summary["energy_check_j"], 0., atol=1e-6)
        np.testing.assert_allclose(
            truth["heater_energy_j"][-1], dynamics.TICK_S * commands["true_heater_w"].sum(),
        )
        np.testing.assert_array_less(truth["stage2_bin_min_k"][1:] - 1e-10, truth["stage2_k"][1:])
        np.testing.assert_array_less(truth["stage2_k"][1:], truth["stage2_bin_max_k"][1:] + 1e-10)
        averages = np.diff(truth["stage2_integral_k_s"]) / dynamics.OBS_STEP_S
        np.testing.assert_array_less(truth["stage2_bin_min_k"][1:], averages)
        np.testing.assert_array_less(averages, truth["stage2_bin_max_k"][1:])
        replay = dynamics.replay_controller(obs, BASE)
        np.testing.assert_array_equal(replay["used_sample_id"], commands["used_sample_id"])
        np.testing.assert_allclose(replay["request_w"], commands["request_w"], rtol=0., atol=1e-6)
        np.testing.assert_allclose(replay["virtual_enthalpy_j"], commands["virtual_enthalpy_j"],
                                   rtol=0., atol=1e-4)

    def test_exact_cooling_integral_and_partial_stale_prefix(self):
        fill = dynamics.pilot.fill_observations

        def drop_after_start(obs, noise_t, noise_iv, missing, solution, model, heater, indices):
            fill(obs, noise_t, noise_iv, missing, solution, model, heater, indices)
            if obs["time_s"][indices[-1]] > 2.:
                for key in dynamics.OBS_CHANNELS[:3]:
                    obs[key][indices] = np.nan

        with patch.object(dynamics.pilot, "fill_observations", side_effect=drop_after_start):
            obs, commands, truth, summary = dynamics.simulate(
                CALIBRATION, NOMINAL, BASE, 6201, horizon_s=12.,
            )
        self.assertEqual(summary["terminal_reason"], "stale_input")
        self.assertEqual(summary["stop_time_s"], 6.)
        self.assertEqual(len(commands["tick_id"]), 3)
        self.assertTrue(np.isnan(obs["fixture_k"][-1]))
        cooling_w = truth["cooling_w"]
        integral = np.trapezoid(cooling_w, truth["time_s"])
        self.assertAlmostEqual(integral, truth["cooling_energy_j"][-1], delta=1e-3)

    def test_fixed_actuation_replay_preserves_selected_power_and_ledgers(self):
        _, commands, truth, summary = dynamics.simulate(
            CALIBRATION, NOMINAL, BASE, 6201, refined=True, horizon_s=8.,
            replay=(np.array([0., 2., 4., 6.]), np.array([0., 2., 2., 0.])),
        )
        np.testing.assert_array_equal(commands["applied_w"], [0., 2., 2., 0.])
        self.assertEqual(truth["heater_energy_j"][-1], 8.)
        self.assertEqual(summary["command_reason_duration_s"]["fixed_replay"], 8.)
        self.assertEqual(summary["terminal_reason"], "horizon")
        self.assertEqual(summary["numerics"]["rtol"], 1e-8)

    def test_checkpoint_remains_exact_when_requested_horizon_changes(self):
        short = dynamics.simulate(CALIBRATION, NOMINAL, BASE, 6202, horizon_s=12.)
        long = dynamics.simulate(CALIBRATION, NOMINAL, BASE, 6202, horizon_s=24.)
        for short_arrays, long_arrays in zip(short[:3], long[:3], strict=True):
            for key, values in short_arrays.items():
                np.testing.assert_array_equal(values, long_arrays[key][:len(values)])
        _, commands, truth, summary = short
        checkpoint = summary["checkpoint"]
        idx = checkpoint["sample_id"]
        self.assertEqual(checkpoint["time_s"], truth["time_s"][idx])
        for node, enthalpy in summary["final_enthalpy_j"].items():
            self.assertEqual(enthalpy, truth[f"{node}_enthalpy_j"][idx])
        self.assertEqual(checkpoint["previous_heater_w"], commands["applied_w"][-1])
        self.assertEqual(checkpoint["last_used_sample_id"], commands["used_sample_id"][-1])
        self.assertEqual(checkpoint["ledgers_j"]["heater_energy_j"], truth["heater_energy_j"][idx])
        for key, energy in checkpoint["integrals_j"].items():
            self.assertEqual(energy, truth[key][idx])


if __name__ == "__main__":
    unittest.main()
