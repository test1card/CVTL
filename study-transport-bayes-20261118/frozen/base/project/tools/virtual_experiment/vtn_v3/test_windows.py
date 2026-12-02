"""Independent integral, completeness, causality, and weighting checks for v3 windows."""

import io
import unittest

import numpy as np

from tools.virtual_experiment.vtn_v3 import windows


CALIBRATION = {
    "profile": "test_only",
    "mass_kg": {"stage1": 2.6454, "stage2": .84355},
    "stage2_extra_capacity_j_k": 392.52,
    "cases": {"loaded": {"stage1_area_m2": .010, "stage2_area_m2": .000435}},
}


def journal(count):
    time = np.arange(count) * windows.STEP_S
    return dict(time_s=time, temperature_delivery_s=time+.207, iv_delivery_s=time+.021,
                stage1_k=250.+time, stage2_k=230.-time, fixture_k=240.-time/2,
                voltage_v=time.copy(), current_a=np.ones(count))


def reference(time):
    truth = dict(time_s=time, heater_energy_j=7.*np.maximum(time-2., 0.),
                 cooling_energy_j=np.log1p(time), contact_energy_j=time**3/3,
                 stage2_radiation_energy_j=.1*time, fixture_radiation_energy_j=.2*time,
                 map_original_time_s=np.minimum(time, 6.)+np.maximum(time-12., 0.),
                 map_bin_extension_codes=np.where((time>6.) & (time<=12.), 2, 0),
                 command_transition_count=(time>2.).astype(int))
    for index, node in enumerate(windows.NODES):
        initial = 280.+index
        truth[f"{node}_k"] = initial-time
        truth[f"{node}_integral_k_s"] = initial*time-time**2/2
        truth[f"{node}_bin_min_k"] = initial-time
        truth[f"{node}_bin_max_k"] = initial-np.r_[0., time[:-1]]
    return truth


class Integrals(unittest.TestCase):
    def test_partial_linear_segment_is_integral_of_interpolated_signal(self):
        time = np.arange(0., 8., .4) + .15
        values = 30. + 11.*time
        trace = windows._Trace(time, values, time+.021)
        begin, end = np.array([.4]), np.array([6.4])
        stats, reason = trace.stats(begin, end, thermal=True)
        primitive = lambda t: 30.*t + 5.5*t**2
        self.assertEqual(reason[0], 0)
        self.assertAlmostEqual(stats["integral"][0], (primitive(end)-primitive(begin))[0])
        self.assertAlmostEqual(stats["min"][0], 30.+11.*begin[0])
        self.assertAlmostEqual(stats["max"][0], 30.+11.*end[0])
        gauss_k, gauss_w = np.polynomial.legendre.leggauss(4)
        rad = windows.STEFAN_BOLTZMANN*(300.**4-(30.+11.*(3.4+3.*gauss_k))**4)
        self.assertAlmostEqual(stats["radiation"][0], 3.*(rad@gauss_w), places=9)

    def test_observed_holes_and_future_delivery_are_retained_and_causal(self):
        obs = journal(72)
        obs["fixture_k"][[0, 15, 35, 36, 71]] = np.nan
        obs["temperature_delivery_s"][16] = 12.25
        est = windows.estimate(obs, CALIBRATION)
        self.assertEqual(len(est["end_tick"]), 3*72-15-30-60)
        select = est["duration_tick"] == 15
        np.testing.assert_array_equal(est["end_tick"][select], np.arange(15, 72))
        for end_tick in (15, 36, 71):
            row = np.flatnonzero(select & (est["end_tick"] == end_tick))[0]
            self.assertFalse(est["quality_valid"][row])
            self.assertTrue(est["quality_reason_bits"][row])
            self.assertTrue(np.isnan(est["Q2_est_w"][row]))
            self.assertTrue(np.isfinite(est["stage2_observed_mean_k"][row]))
        row = np.flatnonzero(select & (est["end_tick"] == 18))[0]
        self.assertTrue(est["quality_valid"][row])
        self.assertEqual(est["delivery_s"][row], 12.25)
        self.assertAlmostEqual(est["heater_observed_energy_j"][row],
                               (7.2**2 - 1.2**2)/2)

    def test_interpolation_at_missing_end_uses_future_sample_and_no_fake_power(self):
        obs = journal(18)
        obs["stage2_k"][15] = np.nan
        obs["voltage_v"][15] = -1.
        est = windows.estimate(obs, CALIBRATION)
        self.assertEqual(est["end_tick"][0], 15)
        self.assertTrue(est["quality_valid"][0])
        self.assertAlmostEqual(est["stage2_observed_end_k"][0], 224.)
        self.assertAlmostEqual(est["heater_observed_energy_j"][0], 18.)
        self.assertAlmostEqual(est["delivery_s"][0], 6.4+.207)

    def test_short_and_out_of_domain_prefix_are_explicit(self):
        self.assertEqual(len(windows.estimate(journal(15), CALIBRATION)["end_tick"]), 0)
        obs = journal(16)
        obs["fixture_k"][0] = 300.001
        est = windows.estimate(obs, CALIBRATION)
        self.assertEqual(len(est["end_tick"]), 1)
        self.assertFalse(est["quality_valid"][0])
        self.assertEqual(est["quality_reason_bits"][0], windows.REASON_BITS["storage_domain"])
        self.assertAlmostEqual(est["fixture_observed_begin_k"][0], 300.001)
        self.assertAlmostEqual(est["heater_observed_energy_j"][0], 18.)


class Comparison(unittest.TestCase):
    def test_full_horizon_window_ids_do_not_overflow_compact_duration(self):
        # Cover the full number of rows used in a 12 h run. NumPy 2.2 lets a
        # uint8 scalar narrow shape arithmetic inside sliding_window_view.
        count = 108001
        time = np.arange(count) * windows.STEP_S
        end_tick = np.r_[15, 30, 60, count - 1]
        width = np.array([15, 30, 60, 60], dtype=np.uint8)
        begin_tick = end_tick - width
        estimated = dict(duration_tick=width, end_tick=end_tick, begin_s=time[begin_tick],
                         end_s=time[end_tick], duration_s=time[end_tick]-time[begin_tick],
                         Q2_est_w=np.zeros(4), qc_est_w=np.zeros(4),
                         stage2_observed_mean_k=np.zeros(4))
        compared = windows.comparison(estimated, reference(time))
        self.assertEqual(compared["end_tick"][-1], 108000)
        self.assertAlmostEqual(compared["original_map_fraction"][-1], 1.)

    def test_exact_ids_and_reference_integrals_with_power_switch(self):
        obs = journal(71)
        estimated = windows.estimate(obs, CALIBRATION)
        truth = reference(obs["time_s"])
        compared = windows.comparison(estimated, truth)
        for key in ("duration_tick", "end_tick", "begin_s", "end_s", "duration_s"):
            np.testing.assert_array_equal(estimated[key], compared[key])
        self.assertAlmostEqual(compared["Q2_true_window_w"][0], np.log(7.)/6)
        self.assertAlmostEqual(compared["qc_true_window_w"][0], 12.)
        self.assertAlmostEqual(compared["true_heater_energy_j"][0], 28.)
        self.assertEqual(compared["command_transition_count"][0], 1)
        self.assertAlmostEqual(compared["stage2_true_mean_k"][0], 278.)
        self.assertAlmostEqual(estimated["stage2_observed_mean_k"][0], 227.)
        self.assertAlmostEqual(compared["stage2_true_max_k"][0], 281.)
        self.assertAlmostEqual(compared["stage2_true_min_k"][0], 275.)
        row = np.flatnonzero((estimated["duration_tick"] == 30) & (estimated["end_tick"] == 30))[0]
        self.assertEqual(compared["map_extension_codes"][row], 2)
        self.assertAlmostEqual(compared["original_map_fraction"][row], .5)
        malformed = {**truth, "time_s": truth["time_s"] + 5e-10}
        with self.assertRaisesRegex(ValueError, "boundaries differ"):
            windows.comparison(estimated, malformed)

    def test_raw_replay_is_blind_and_fixture_area_interval_is_asymmetric(self):
        obs = journal(74)
        truth = reference(obs["time_s"])
        baseline = windows.estimate(obs, CALIBRATION)
        joined = windows.comparison(baseline, truth)
        revised = windows.comparison(baseline, {**truth, "cooling_energy_j": truth["time_s"]*14})
        self.assertFalse(np.array_equal(revised["Q2_true_window_w"], joined["Q2_true_window_w"]))
        stream = io.BytesIO()
        np.savez_compressed(stream, **obs)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as saved:
            replay = windows.estimate(dict(saved), CALIBRATION)
        for key in baseline:
            np.testing.assert_array_equal(baseline[key], replay[key])
        self.assertTrue(np.all(baseline["fixture_bg_deviation_low_j"] == 0.))
        self.assertTrue(np.all(baseline["fixture_bg_deviation_high_j"] > 0.))
        self.assertTrue(np.all(baseline["qc_upper_w"] - baseline["qc_est_w"]
                               > baseline["qc_est_w"] - baseline["qc_lower_w"]))

    def test_record_low_weights_ignore_repeated_warm_samples_and_count_gaps(self):
        est = dict(duration_tick=np.full(8, 30),
                   quality_valid=np.array([True, True, True, False, True, True, True, True]))
        compared = dict(stage2_true_mean_k=np.array([280., 260., 270., 250., 240., 240., 140., 100.]),
                        temperature_coordinate_error_k=np.ones(8),
                        error_Q2_w=np.array([10., 2., 999., np.nan, 999., 999., 4., 1.]),
                        error_qc_w=np.array([10., 2., 999., np.nan, 999., 999., 4., 1.]))
        metric = windows.trajectory_metrics(est, compared)["12"]
        self.assertEqual(metric["evaluated_temperature_span_k"], 160.)
        self.assertEqual(metric["missing_temperature_span_k"], 136.)
        self.assertEqual(metric["missing_temperature_intervals_k"], [[300., 280.], [260., 240.], [100., 4.]])
        self.assertAlmostEqual(metric["Q2_mae_w"], (20*2.+100*4.+40*1.)/160.)
        self.assertEqual(metric["Q2_p95_abs_w"], 4.)


if __name__ == "__main__":
    unittest.main()
