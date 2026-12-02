"""Analytical and short causal checks for post-N1 generators and observations."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.virtual_experiment.vtn_campaign import laws, post_models
from tools.virtual_experiment.vtn_campaign.test_laws import functional
from tools.virtual_experiment.vtn_v3 import dynamics, windows
from tools.virtual_experiment.vtn_v3.test_dynamics import CALIBRATION, NOMINAL


F = {"law_id": "F"}


def state_at(model, temperatures):
    energies = [np.interp(t, model.grid, h) for t, h in zip(temperatures, model.enthalpies, strict=True)]
    return np.r_[energies, np.zeros(len(model.flow_keys))]


class PostModels(unittest.TestCase):
    def test_post_n1_refines_actual_table_and_solver_beyond_the_legacy_profiles(self):
        law = functional()
        legacy_fine = laws.resolve_law(law, refined=True)
        post_base = post_models.resolve_law(law)
        post_fine = post_models.resolve_law(law, refined=True)
        np.testing.assert_array_equal(post_base.temperature_k, legacy_fine.temperature_k)
        np.testing.assert_array_equal(post_base.enthalpy_j, legacy_fine.enthalpy_j)
        np.testing.assert_array_equal(post_fine.temperature_k[::2], post_base.temperature_k)
        for refined, step, rtol, atol in ((False, 1., 1e-8, 1e-10), (True, .5, 1e-9, 1e-11)):
            _, _, _, summary = post_models.simulate(CALIBRATION, NOMINAL, law, 6201,
                                                      refined=refined, horizon_s=10.)
            meta = summary["numerics"]
            self.assertEqual((meta["max_step_s"], meta["rtol"], meta["atol"]), (step, rtol, atol))
            self.assertEqual(meta["enthalpy_grid_points"], len(post_models.resolve_law(law, refined=refined).temperature_k))

    def test_long_horizon_keeps_absolute_sample_prefix_and_legacy_limit(self):
        legacy_horizon = dynamics.pilot.HORIZON_S
        long_horizon = 36 * 3600
        with self.assertRaises(ValueError):
            dynamics.simulate(CALIBRATION, NOMINAL, F, 6201, horizon_s=long_horizon)
        for short, long in zip(post_models.ObservationModel("O0").frame(6201, legacy_horizon),
                               post_models.ObservationModel("O0").frame(6201, long_horizon), strict=True):
            if isinstance(short, dict):
                self.assertEqual(len(long["time_s"]), 324001)
                self.assertEqual(long["time_s"][-1], long_horizon)
                for name, values in short.items():
                    np.testing.assert_array_equal(long[name][:len(values)], values)
            else:
                np.testing.assert_array_equal(long[:len(short)], short)
        stopped = SimpleNamespace(success=False, message="intentional short probe")
        with patch.object(dynamics.pilot, "solve_interval", return_value=stopped) as solve:
            _, _, _, summary = post_models.simulate(CALIBRATION, NOMINAL, F, 6201)
        self.assertEqual(summary["terminal_reason"], "solver_failure")
        solve.assert_called_once()
        with self.assertRaises(ValueError):
            post_models.simulate(CALIBRATION, NOMINAL, F, 6201, horizon_s=long_horizon + 2)

    def test_scaled_hidden_storage_and_fixed_map_with_refined_functional_law(self):
        law = post_models.resolve_law(functional(), refined=True)
        scenario = dict(NOMINAL, H2_scale=1.08, Hf_scale=.92)
        base = post_models.PostForwardModel(CALIBRATION, scenario, law)
        hidden = post_models.PostForwardModel(CALIBRATION, dict(scenario, model="M1"), law)
        self.assertEqual(hidden.nodes, ["stage1", "stage2", "fixture", "vtn", "hidden"])
        np.testing.assert_array_equal(base.grid, hidden.grid)
        np.testing.assert_allclose(hidden.hidden_capacity, hidden.capacities[-1], rtol=0., atol=1e-12)
        np.testing.assert_allclose(hidden.enthalpies[1] + hidden.enthalpies[-1], base.enthalpies[1],
                                   rtol=0., atol=1e-8)
        np.testing.assert_allclose(hidden.capacities[1] + hidden.capacities[-1], base.capacities[1],
                                   rtol=0., atol=1e-10)
        np.testing.assert_array_equal(hidden.enthalpies[3], law.enthalpy_j)
        meta = hidden.metadata(CALIBRATION, scenario)
        self.assertNotIn("hidden", meta["mass_kg"])
        self.assertEqual(meta["hidden_time_constant_s"], 10.)
        self.assertEqual(meta["hidden_storage_fraction"], .1)
        port = dynamics.Port(0, 0., 5., 5., law.gain(5.))
        t = (52.8, 4.8, 5.1, 6.)
        base_power = base.powers(state_at(base, t), .7, port)
        for t_hidden, sign in ((4., -1.), (4.8, 0.), (6., 1.)):
            power = hidden.powers(state_at(hidden, (*t, t_hidden)), .7, port)
            np.testing.assert_allclose(power[5:-1], base_power[4:-1], atol=1e-10, rtol=0.)
            self.assertEqual(np.sign(power[-1]), sign)
            self.assertAlmostEqual(np.sum(power[[1, 2, 4]]), np.sum(base_power[[1, 2]]), places=12)

    def test_structures_are_independent_and_flow_is_conservative(self):
        law = post_models.resolve_law(F)
        baseline = post_models.PostForwardModel(CALIBRATION, NOMINAL, law)
        for label, factor in post_models.CONTACT_FACTORS.items():
            variant = post_models.PostForwardModel(CALIBRATION, dict(NOMINAL, structure=label), law)
            self.assertEqual(variant.reference_bridge, baseline.reference_bridge)
            for center, expected in ((10., factor), (20., factor), (30., (factor + 1.)/2), (40., 1.), (60., 1.)):
                t2, tf = center - .1, center + .1
                self.assertAlmostEqual(variant.copper.contact(t2, tf)[2],
                                       expected * baseline.copper.contact(t2, tf)[2], places=12)
                self.assertEqual(variant.copper.bridge(tf, t2), baseline.copper.bridge(tf, t2))
        cadd = post_models.PostForwardModel(CALIBRATION, dict(NOMINAL, structure="cadd_high"), law)
        i = np.searchsorted(baseline.grid, 6.)
        copper_capacity = baseline.copper.heat_capacity[i] * CALIBRATION["mass_kg"]["stage2"]
        self.assertAlmostEqual((cadd.capacities[1, i] - copper_capacity)
                               / (baseline.capacities[1, i] - copper_capacity), 1.2)
        warm = post_models.PostForwardModel(CALIBRATION, dict(NOMINAL, structure="warm_30"), law)
        self.assertEqual(warm.metadata(CALIBRATION, NOMINAL)["warm_secant_lower_w"], 30.)
        self.assertEqual(warm.cooling.power(52.8, 4.8), baseline.cooling.power(52.8, 4.8))
        self.assertNotEqual(warm.cooling.power(53.1, 237.9725), baseline.cooling.power(53.1, 237.9725))

        coupled = post_models.PostForwardModel(CALIBRATION, dict(NOMINAL, structure="interstage"), law)
        for temp in ((52.8, 4.8, 5.), (295., 299., 299.)):
            p = baseline.powers(state_at(baseline, temp), .7, None)
            q = coupled.powers(state_at(coupled, temp), .7, None)
            flow = post_models.STEFAN_BOLTZMANN*.010*(temp[0]**4-temp[1]**4)
            self.assertAlmostEqual(q[-1], flow)
            np.testing.assert_allclose(q[:3]-p[:3], [-flow, flow, 0.], rtol=0., atol=1e-12)
            np.testing.assert_array_equal(q[3:-1], p[3:])
            self.assertAlmostEqual(np.sum(q[:3]), np.sum(p[:3]))
        _, _, truth, result = post_models.simulate(
            CALIBRATION, dict(NOMINAL, structure="interstage"), F, 6201, horizon_s=20.,
        )
        self.assertNotEqual(truth["interstage_radiation_energy_j"][-1], 0.)
        np.testing.assert_allclose(result["energy_check_j"], 0., rtol=0., atol=1e-6)

    def test_paired_observation_changes_and_timing(self):
        base, base_t, base_iv, base_missing = dynamics.observation_frame(6601, 48.)
        for name in post_models.OBSERVATIONS:
            with self.subTest(name=name):
                layer = post_models.ObservationModel(name)
                obs, t, iv, missing = layer.frame(6601, 48.)
                if name == "ideal":
                    np.testing.assert_array_equal(obs["temperature_delivery_s"], base["time_s"])
                    np.testing.assert_array_equal(obs["iv_delivery_s"], base["time_s"])
                    np.testing.assert_array_equal(t, 0.)
                    np.testing.assert_array_equal(iv, 1.)
                    np.testing.assert_array_equal(missing, False)
                    continue
                np.testing.assert_array_equal(t, base_t/4 if name == "temperature_quarter" else base_t)
                np.testing.assert_array_equal(iv, 1+(base_iv-1)/4 if name == "electrical_quarter" else base_iv)
                np.testing.assert_array_equal(missing, base_missing)
                np.testing.assert_array_equal(obs["iv_delivery_s"], base["iv_delivery_s"])
                if name == "timing_improved":
                    delay = obs["temperature_delivery_s"] - obs["time_s"]
                    np.testing.assert_allclose(delay, np.where((base["sample_id"]+1)%20 == 0, .100, .050))
                    self.assertEqual(layer.metadata()["relative_sync_residual_s"], 0.)
                else:
                    np.testing.assert_array_equal(obs["temperature_delivery_s"], base["temperature_delivery_s"])

    def test_complete_replay_and_estimator_remain_causal(self):
        reference = dynamics.simulate(CALIBRATION, NOMINAL, F, 6601, horizon_s=26.,
                                      numerical_settings=(1., 1e-8, 1e-10))
        actual = post_models.simulate(CALIBRATION, NOMINAL, F, 6601, horizon_s=26.)
        for left, right in zip(reference[:3], actual[:3], strict=True):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])

        row = {"law_id": "T24"}
        scenario = dict(NOMINAL, model="M1", observation="ideal")
        observations, commands, truth, summary = post_models.simulate(CALIBRATION, scenario, row, 6601, horizon_s=40.)
        self.assertEqual(summary["observation_profile"]["estimator_observation_budget"], "O0")
        self.assertEqual(summary["resolved_model"]["generator_id"], "M1")
        for key in ("stage1_k", "stage2_k", "fixture_k"):
            np.testing.assert_allclose(observations[key], truth[key], rtol=0., atol=1e-10)
        np.testing.assert_allclose(observations["voltage_v"]*observations["current_a"], truth["true_heater_w"],
                                   rtol=0., atol=1e-12)
        np.testing.assert_array_equal(observations["time_s"], observations["iv_measurement_start_s"])
        reconstructed = dynamics.replay_controller(observations, post_models.resolve_law(row))
        np.testing.assert_array_equal(commands["applied_w"], reconstructed["applied_w"])
        np.testing.assert_array_equal(commands["used_sample_id"], reconstructed["used_sample_id"])
        self.assertTrue(np.all(commands["used_sample_delivery_s"] <= commands["command_time_s"]))
        estimated = windows.estimate(observations, CALIBRATION)
        comparison = windows.comparison(estimated, truth)
        self.assertTrue(np.isfinite(comparison["hidden_true_mean_k"]).all())
        self.assertNotIn("hidden_k", estimated)
        before = estimated["Q2_est_w"].copy()
        truth["hidden_k"] *= 1.1
        np.testing.assert_array_equal(windows.estimate(observations, CALIBRATION)["Q2_est_w"], before)
