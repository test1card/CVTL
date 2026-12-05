"""Тесты офлайн-проверки сокращённой Фазы B для CryoDAQ."""

import csv
import tempfile
import unittest
from pathlib import Path

from tools.phase_b.cryodaq_check import REQUIRED_COLUMNS, evaluate_cryodaq_phase_b


def _write_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _nominal_rows() -> list[dict]:
    return [
        {
            "step_id": "off-1", "mode": "OFF",
            "a_voltage_v": "0.0", "a_current_a": "0.0", "b_voltage_v": "0.0", "b_current_a": "0.0",
            "a_reference_w": "0.0", "b_reference_w": "0.0", "total_reference_w": "0.0",
            "fresh_off_a": "true", "fresh_off_b": "true", "cutoff_verified": "unknown",
        },
        {
            "step_id": "a-only", "mode": "A",
            "a_voltage_v": "10.0", "a_current_a": "0.5", "b_voltage_v": "0.0", "b_current_a": "0.0",
            "a_reference_w": "5.01", "b_reference_w": "0.0", "total_reference_w": "5.01",
            "fresh_off_a": "false", "fresh_off_b": "true", "cutoff_verified": "unknown",
        },
        {
            "step_id": "b-only", "mode": "B",
            "a_voltage_v": "0.0", "a_current_a": "0.0", "b_voltage_v": "10.0", "b_current_a": "0.5",
            "a_reference_w": "0.0", "b_reference_w": "4.99", "total_reference_w": "4.99",
            "fresh_off_a": "true", "fresh_off_b": "false", "cutoff_verified": "unknown",
        },
        {
            "step_id": "ab-both", "mode": "A+B",
            "a_voltage_v": "12.0", "a_current_a": "0.6", "b_voltage_v": "12.0", "b_current_a": "0.6",
            "a_reference_w": "7.21", "b_reference_w": "7.19", "total_reference_w": "14.40",
            "fresh_off_a": "false", "fresh_off_b": "false", "cutoff_verified": "unknown",
        },
        {
            "step_id": "cutoff-1", "mode": "CUTOFF",
            "a_voltage_v": "0.0", "a_current_a": "0.0", "b_voltage_v": "0.0", "b_current_a": "0.0",
            "a_reference_w": "0.0", "b_reference_w": "0.0", "total_reference_w": "0.0",
            "fresh_off_a": "true", "fresh_off_b": "true", "cutoff_verified": "true",
        },
    ]


class CryoDaqPhaseBTests(unittest.TestCase):
    def test_nominal_pass_and_2604b_headroom(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_csv(Path(tmp) / "pb.csv", _nominal_rows())
            report = evaluate_cryodaq_phase_b(p)
            self.assertTrue(report["passed"], report["failures"])
            self.assertEqual(report["missing_modes"], [])
            # 20 Ohm per branch -> 20^2/20 = 20 W per branch -> 40 W combined >= 22 W
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["branch_a_ohm"], 20.0)
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_max_w"], 40.0)
            self.assertTrue(report["keithley_2604b_headroom"]["reaches_target_peak_w"])

    def test_catches_branch_error_cancellation(self):
        rows = _nominal_rows()
        # Branch A +0.2 W, Branch B -0.2 W -> total error 0 W, must STILL fail!
        rows[3]["a_reference_w"] = "7.00"
        rows[3]["b_reference_w"] = "7.40"
        rows[3]["total_reference_w"] = "14.40"
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "pb.csv", rows))
            self.assertFalse(report["passed"])
            self.assertTrue(any("ветви A" in f for f in report["failures"]))
            self.assertTrue(any("ветви B" in f for f in report["failures"]))

    def test_catches_unknown_off_and_unverified_cutoff(self):
        rows = _nominal_rows()
        rows[0]["fresh_off_b"] = "unknown"
        rows[4]["cutoff_verified"] = "false"
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "pb.csv", rows))
            self.assertFalse(report["passed"])
            self.assertTrue(any("fresh_off_b" in f for f in report["failures"]))
            self.assertTrue(any("независимое аппаратное отключение" in f for f in report["failures"]))

    def test_high_resistance_warns_2604b_headroom(self):
        rows = _nominal_rows()
        # 100 Ohm per branch: at 40V/1A -> 16 W per branch, wait 200 Ohm -> 8 W per branch -> 16 W < 22 W!
        rows[1]["a_voltage_v"], rows[1]["a_current_a"], rows[1]["a_reference_w"], rows[1]["total_reference_w"] = (
            "20.0", "0.1", "2.0", "2.0"
        )
        rows[2]["b_voltage_v"], rows[2]["b_current_a"], rows[2]["b_reference_w"], rows[2]["total_reference_w"] = (
            "20.0", "0.1", "2.0", "2.0"
        )
        rows[3]["a_voltage_v"], rows[3]["a_current_a"], rows[3]["a_reference_w"] = "20.0", "0.1", "2.0"
        rows[3]["b_voltage_v"], rows[3]["b_current_a"], rows[3]["b_reference_w"] = "20.0", "0.1", "2.0"
        rows[3]["total_reference_w"] = "4.0"
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "pb.csv", rows))
            self.assertFalse(report["passed"])
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["branch_a_ohm"], 200.0)
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_max_w"], 16.0)
            self.assertFalse(report["keithley_2604b_headroom"]["reaches_target_peak_w"])
            self.assertTrue(any("Запас Keithley 2604B" in f for f in report["failures"]))


if __name__ == "__main__":
    unittest.main()
