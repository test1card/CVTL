"""Complete window replay, including invalid rows and all numeric field bytes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tools.virtual_experiment.vtn_campaign import compact
from tools.virtual_experiment.vtn_v3 import windows
from tools.virtual_experiment.vtn_v3.test_windows import CALIBRATION, journal, reference


class CompactWindows(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name)
        self.estimate_seal = self.run_dir / "derived" / "estimate-seal.json"
        self.states = self.run_dir / "truth-private" / "states.npz"
        self.states.parent.mkdir()
        compact.pilot.json_file(self.run_dir / "theta_estimator.json", {"id": "nominal"})

    def write_journals(self, obs, truth):
        compact.pilot.save_arrays(self.run_dir / "observations.npz", obs)
        compact.pilot.save_arrays(self.states, truth)

    def assert_same_table(self, expected, observed):
        self.assertEqual(expected.keys(), observed.keys())
        for name, array in expected.items():
            with self.subTest(field=name):
                self.assertEqual(array.shape, observed[name].shape)
                self.assertEqual(array.dtype, observed[name].dtype)
                self.assertEqual(array.tobytes(), observed[name].tobytes())

    def test_every_window_matches_dense_export_over_full_horizon(self):
        count = 108001  # 12 h, one observation per 0.4 s including t=0.
        obs = journal(count)
        time = obs["time_s"]
        obs.update(stage1_k=250.+time/2000., stage2_k=230.-time/250.,
                   fixture_k=240.-time/250., voltage_v=np.minimum(time/1000., 7.))
        obs["fixture_k"][15:37] = np.nan
        obs["voltage_v"][-3:] = np.nan
        truth = reference(time)
        truth["stage2_k"] = 231.-time/250.
        truth["stage2_integral_k_s"] = 231.*time-time**2/500.
        truth["stage2_bin_min_k"] = truth["stage2_k"]
        truth["stage2_bin_max_k"] = 231.-np.r_[0., time[:-1]]/250.
        self.write_journals(obs, truth)

        estimated = windows.estimate(obs, CALIBRATION)
        compared = windows.comparison(estimated, truth)
        self.assertEqual(estimated["end_tick"].size, count*3-15-30-60)
        self.assertEqual(int(estimated["end_tick"][-1]), count-1)
        self.assertEqual(set(estimated["duration_tick"]), {15, 30, 60})
        self.assertTrue(np.any(estimated["quality_valid"]))
        self.assertTrue(np.any(estimated["quality_reason_bits"]))
        self.assertTrue(np.isnan(estimated["Q2_est_w"][-1]))
        self.assertGreater(int(compared["map_extension_codes"].max()), 0)

        for action in (compact.write_windows, compact.restore_windows):
            restored_estimate, restored_comparison = action(self.run_dir, CALIBRATION)
            self.assert_same_table(estimated, restored_estimate)
            self.assert_same_table(compared, restored_comparison)
            del restored_estimate, restored_comparison
        self.assertEqual({item.name for item in self.estimate_seal.parent.iterdir()},
                         {"estimate-seal.json", "comparison-seal.json"})

    def test_invalid_estimate_seal_is_rejected_before_truth_is_read(self):
        obs = journal(72)
        self.write_journals(obs, reference(obs["time_s"]))
        load = compact.pilot.load_arrays

        def assert_sealed(path):
            if path == self.states:
                self.assertIn("Q2_est_w", json.loads(self.estimate_seal.read_text())["arrays"])
            return load(path)

        with patch.object(compact.pilot, "load_arrays", side_effect=assert_sealed):
            compact.write_windows(self.run_dir, CALIBRATION)
        self.states.unlink()
        self.assert_same_table(windows.estimate(obs, CALIBRATION),
                               compact.restore_estimate(self.run_dir, CALIBRATION))
        seal = json.loads(self.estimate_seal.read_text())
        seal["arrays"]["quality_reason_bits"]["sha256"] = "bad"
        compact.pilot.json_file(self.estimate_seal, seal)
        with patch.object(compact.pilot, "load_arrays", wraps=load) as mocked_load:
            with self.assertRaisesRegex(ValueError, "estimate-seal"):
                compact.restore_windows(self.run_dir, CALIBRATION)
            mocked_load.assert_called_once_with(self.run_dir / "observations.npz")

    def test_modified_truth_and_empty_window_prefix(self):
        obs = journal(15)
        truth = reference(obs["time_s"])
        self.write_journals(obs, truth)
        compact.write_windows(self.run_dir, CALIBRATION)
        estimated, compared = compact.restore_windows(self.run_dir, CALIBRATION)
        self.assertEqual(estimated["end_tick"].size, 0)
        self.assertEqual(compared["end_tick"].size, 0)
        truth["cooling_energy_j"][-1] *= 2.
        compact.pilot.save_arrays(self.states, truth)
        with self.assertRaisesRegex(ValueError, "comparison-seal"):
            compact.restore_windows(self.run_dir, CALIBRATION)
