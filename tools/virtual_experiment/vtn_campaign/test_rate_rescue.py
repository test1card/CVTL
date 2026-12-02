"""Causality, rate control, and pairing checks for the rate-rescue campaign."""

from collections import Counter, defaultdict
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tools.virtual_experiment.vtn_campaign import laws, rate_rescue
from tools.virtual_experiment.vtn_v3 import dynamics
from tools.virtual_experiment.vtn_v3.test_dynamics import CALIBRATION, NOMINAL


LAW_IDS = ("R06-OLS24-K32", "R24-OLS24-K64")
DEADBAND_K_S = .00012
TICK_S = 30.


def ramp(speed_k_s, final_k=3.8):
    observations, *_ = dynamics.observation_frame(6201, 34.)
    time_s = observations["time_s"]
    last_before_tick = time_s[round(TICK_S / dynamics.OBS_STEP_S) - 1]
    observations["stage2_k"][:] = final_k + speed_k_s * (last_before_tick - time_s)
    return observations


class RateFeedback(TestCase):
    def setUp(self):
        self.law = rate_rescue.RateLaw(LAW_IDS[0], amplitude_w=6., cap_w_per_k_s=32.)

    def feedback(self, observations, law=None):
        law = self.law if law is None else law
        port = dynamics.select_port(observations, TICK_S, law, -1)
        return law.feedback(observations, TICK_S, port)

    def test_rate_uses_measurement_time_and_only_delivered_samples(self):
        speed = .010
        observations = ramp(speed)
        time_s = observations["time_s"]
        # Poison rows outside the interval and rows dated at/after the command.
        observations["stage2_k"][(time_s < TICK_S - 24.) | (time_s >= TICK_S)] = 25.
        # This interior row is inside the OLS interval but still in transit.
        observations["stage2_k"][25] = 60.
        observations["temperature_delivery_s"][25] = TICK_S + 1.
        _, measured_speed, error = self.feedback(observations)
        self.assertAlmostEqual(measured_speed, speed, places=12)
        self.assertAlmostEqual(error, 0., places=12)

    def test_deadband_and_gain_cap_on_a_straight_ramp(self):
        reference = laws.PACE_REFERENCE_K_S[0]
        for name, cap in zip(LAW_IDS, (32., 64.), strict=True):
            with self.subTest(law=name):
                law = rate_rescue.resolve_law({"law_id": name})
                self.assertIsInstance(law, rate_rescue.RateLaw)
                self.assertTrue(law.needs_port)
                self.assertEqual(self.feedback(ramp(reference + DEADBAND_K_S/2.), law)[0], 0.)
                excess = .005
                request, speed, error = self.feedback(ramp(reference + DEADBAND_K_S + excess), law)
                self.assertAlmostEqual(request, cap*excess, places=12)
                self.assertAlmostEqual(speed, reference + DEADBAND_K_S + excess, places=12)
                self.assertAlmostEqual(error, 0., places=12)

    def test_uncapped_gain_uses_frozen_warm_reference(self):
        reference = np.interp(100., laws.PACE_KNOTS_K, laws.PACE_REFERENCE_K_S)
        request, _, _ = self.feedback(ramp(reference + DEADBAND_K_S + .1, final_k=100.))
        self.assertLess(6. / reference, 32.)
        self.assertAlmostEqual(request, (6. / reference) * .1, places=12)

    def test_minimum_count_and_span_before_nonzero_request(self):
        for count, begin_index, enabled in ((29, 15, False), (30, 26, False), (30, 24, True)):
            with self.subTest(count=count, begin_index=begin_index):
                observations = ramp(.01)
                end_index = round(TICK_S / dynamics.OBS_STEP_S) - 1
                kept = np.rint(np.linspace(begin_index, end_index, count)).astype(int)
                omitted = np.ones_like(observations["time_s"], dtype=bool)
                omitted[kept] = False
                observations["stage2_k"][omitted] = np.nan
                self.assertEqual(self.feedback(observations)[0] > 0., enabled)

    def test_stale_input_terminates_in_shared_engine(self):
        fill = dynamics.pilot.fill_observations

        def lose_temperature(obs, noise_t, noise_iv, missing, dense, model, heater, sample_ids):
            fill(obs, noise_t, noise_iv, missing, dense, model, heater, sample_ids)
            obs["stage2_k"][sample_ids[sample_ids > 4]] = np.nan

        with patch.object(dynamics.pilot, "fill_observations", side_effect=lose_temperature):
            _, commands, _, result = dynamics.simulate(CALIBRATION, NOMINAL, self.law, 6201, horizon_s=10.)
        self.assertEqual(result["terminal_reason"], "stale_input")
        self.assertEqual(result["stop_time_s"], 4.)
        np.testing.assert_array_equal(commands["command_time_s"], [0., 2.])
        np.testing.assert_array_equal(commands["request_w"], [0., 0.])


class RateDesign(TestCase):
    def test_preflight_has_six_exact_pairs_and_production_has_thirty_groups(self):
        scenarios = ("N", "Cminus", "Cplus", "A1minus", "A1plus", "A2minus", "A2plus",
                     *(f"J{i:02d}" for i in range(1, 9)))
        physics = {scenario: {"scenario_id": scenario} for scenario in scenarios}

        def key(job):
            return job["scenario_private"]["scenario_id"], job["seed"], job["law"]["law_id"]

        preflight = rate_rescue.make_jobs(physics, "preflight")
        self.assertEqual(len({job["run_id"] for job in preflight}), 12)
        expected_pairs = {(scenario, seed, law) for (scenario, seed), law in product(
            (("N", 6201), ("N", 6202), ("J04", 6201)), LAW_IDS)}
        self.assertEqual(Counter((key(job), job["refined"]) for job in preflight),
                         Counter(product(expected_pairs, (False, True))))

        production = rate_rescue.make_jobs(physics, "production")
        self.assertEqual(len(production), 60)
        self.assertEqual(len({job["run_id"] for job in production}), 60)
        groups = defaultdict(list)
        for job in production:
            scenario, seed, law = key(job)
            groups[scenario, seed].append(law)
            self.assertFalse(job["refined"])
        self.assertEqual(set(groups), set(product(scenarios, (6201, 6202))))
        for group in groups.values():
            self.assertCountEqual(group, LAW_IDS)
