import csv
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare import compare, read_sealed, window_truth
from estimate import estimate_windows, read_observations
from thermal import Enthalpy


class LinearEnthalpy:
    def energy(self, stage, temperature):
        return 200 * np.asarray(temperature)


class BlindHeatStepTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(1001) * .4
        self.base = np.column_stack((self.time, self.time * 0 + 125, 120 - .1 * self.time))

    def estimates(self, run):
        return estimate_windows(self.base, run, LinearEnthalpy())

    def test_zero_added_heat(self):
        estimates = self.estimates(self.base)
        self.assertGreater(len(estimates), 60)
        self.assertTrue(all(row.status == "ok" and abs(row.power_w) < 1e-9 for row in estimates))

    def test_hidden_pulse_average_at_both_edges(self):
        run = self.base.copy()
        # Analytic constant net removal and a step independent of the estimator.
        start, end = 84.25, 100.25
        run[:, 2] += np.clip(self.time - start, 0, end - start) / 200
        values = self.estimates(run)
        partial, plateau = 0, 0
        for row in values:
            overlap = max(0, min(row.end_s, end) - max(row.begin_s, start))
            expected = overlap / (row.end_s - row.begin_s)
            self.assertEqual(row.status, "ok")
            self.assertAlmostEqual(row.power_w, expected, places=9)
            partial += 0 < expected < .999999
            plateau += expected >= .999999
        self.assertGreater(partial, 0)
        self.assertGreater(plateau, 0)

    def test_mismatched_stage1_rejected(self):
        run = self.base.copy()
        run[:, 1] += .51
        self.assertTrue(all(row.status == "state_mismatch" and row.power_w is None
                            for row in self.estimates(run)))

    def test_no_extrapolation(self):
        truncated_base = self.base[:400]
        run = self.base.copy()
        values = estimate_windows(truncated_base, run, LinearEnthalpy())
        self.assertTrue(any(row.status == "outside_reference" and row.power_w is None
                            for row in values))

    def test_input_rejects_truth_column_and_invalid_time(self):
        with tempfile.TemporaryDirectory() as path:
            file = Path(path) / "input.csv"
            for columns, data in (
                (["time_s", "stage1_k", "stage2_k", "truth_w"], self.base[:50]),
                (["time_s", "stage1_k", "stage2_k"], self.base[:50][::-1]),
            ):
                with file.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(columns)
                    writer.writerows(data)
                with self.assertRaises(ValueError):
                    read_observations(file)

    def test_enthalpy_roundtrip_and_bounds(self):
        catalog = Path(__file__).resolve().parents[3] / "data/materials/nist.csv"
        enthalpy = Enthalpy(catalog)
        for stage in (0, 1):
            self.assertAlmostEqual(enthalpy.temperature(stage, enthalpy.energy(stage, 300)), 300)
            self.assertAlmostEqual(enthalpy.temperature(stage, enthalpy.energy(stage, 102.123)), 102.123)
            self.assertGreater(enthalpy.energy(stage, 101), enthalpy.energy(stage, 100))
            with self.assertRaises(ValueError):
                enthalpy.energy(stage, 301)

    def test_comparison_partial_window_and_seal(self):
        step = {"start_s": 2.25, "end_s": 10.25, "power_w": 1.0}
        self.assertAlmostEqual(window_truth(0, 12, step), 8 / 12)
        with tempfile.TemporaryDirectory() as path:
            file = Path(path) / "estimates.csv"
            file.write_text("power_w\n1\n")
            digest = sha256(file.read_bytes()).hexdigest()
            file.with_suffix(".sha256").write_text(digest + "\n")
            self.assertEqual(read_sealed(file), ([{"power_w": "1"}], digest))
            file.write_text("power_w\n2\n")
            with self.assertRaises(ValueError):
                read_sealed(file)

    def test_comparison_keeps_failed_gate_evidence(self):
        rows = [{"begin_s": "0", "end_s": "12", "center_s": "6", "power_w": "",
                 "max_stage1_delta_k": "", "status": "outside_reference"}]
        truth = {"step": {"start_s": 100, "end_s": 148, "power_w": 1},
                 "convergence": {"max_abs_k": 0}}
        metrics, _ = compare(rows, truth)
        self.assertEqual(metrics["status"], "criteria_not_met")
        self.assertIsNone(metrics["max_stage1_mismatch_k"])


if __name__ == "__main__":
    unittest.main()
