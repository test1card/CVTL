"""Тесты офлайн-проверки сокращённой Фазы B для CryoDAQ."""

import csv
import tempfile
import unittest
from pathlib import Path

from tools.phase_b.cryodaq_check import REQUIRED_COLUMNS, evaluate_cryodaq_phase_b


def _write_csv(path: Path, rows: list[dict], fieldnames=REQUIRED_COLUMNS) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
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
            # 20 Ohm per branch on real 6V/3A & 40V/1A DC envelope:
            # nominal 40V/1A -> 1^2 * 20 = 20 W/branch (40 W combined);
            # margined (k_v=k_i=0.9) -> 0.9^2 * 20 = 16.2 W/branch (32.4 W combined >= 22 W).
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["branch_a_ohm"], 20.0)
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_nominal_max_w"], 40.0)
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_max_w"], 32.4)
            self.assertTrue(report["keithley_2604b_headroom"]["reaches_target_peak_w"])
            self.assertFalse(report["keithley_2604b_headroom"]["loop_resistance_measured"])
            self.assertEqual(len(report["warnings"]), 2)

    def test_10_ohm_fails_real_2604b_dc_envelope_no_false_pass(self):
        """Regression: 10 Ohm per branch must FAIL 22 W target on real 6V/3A & 40V/1A DC envelope."""
        rows = _nominal_rows()
        rows[1]["a_voltage_v"], rows[1]["a_current_a"], rows[1]["a_reference_w"], rows[1]["total_reference_w"] = (
            "5.0", "0.5", "2.5", "2.5"
        )
        rows[2]["b_voltage_v"], rows[2]["b_current_a"], rows[2]["b_reference_w"], rows[2]["total_reference_w"] = (
            "5.0", "0.5", "2.5", "2.5"
        )
        rows[3]["a_voltage_v"], rows[3]["a_current_a"], rows[3]["a_reference_w"] = "5.0", "0.5", "2.5"
        rows[3]["b_voltage_v"], rows[3]["b_current_a"], rows[3]["b_reference_w"] = "5.0", "0.5", "2.5"
        rows[3]["total_reference_w"] = "5.0"
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "pb.csv", rows))
            self.assertFalse(report["passed"])
            # 10 Ohm: 40V/1A -> 10 W nominal (20 W combined), 8.1 W margined (16.2 W combined < 22 W)
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_nominal_max_w"], 20.0)
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_max_w"], 16.2)
            self.assertFalse(report["keithley_2604b_headroom"]["reaches_target_peak_w"])

    def test_force_sense_loop_resistance_and_lead_drop_limit(self):
        rows = _nominal_rows()
        for r in rows:
            r["a_force_voltage_v"] = r["a_voltage_v"]
            r["b_force_voltage_v"] = r["b_voltage_v"]
        # Inject 2.0 Ohm loop resistance on branch A (at 0.5 A -> 1.0 V drop = 0.5 V/lead <= 3 V)
        rows[1]["a_force_voltage_v"] = "11.0"
        rows[3]["a_force_voltage_v"] = "13.2"
        # Inject excessive Force-Sense drop on branch B (> 3 V/lead: 7 V total = 3.5 V/lead)
        rows[2]["b_force_voltage_v"] = "17.0"
        cols = (*REQUIRED_COLUMNS, "a_force_voltage_v", "b_force_voltage_v")
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "pb.csv", rows, fieldnames=cols))
            self.assertFalse(report["passed"])
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["branch_a_loop_ohm"], 2.0, places=3)
            self.assertTrue(any("падение Force–Sense ветви B" in f for f in report["failures"]))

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
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_nominal_max_w"], 16.0)
            self.assertAlmostEqual(report["keithley_2604b_headroom"]["combined_2604b_max_w"], 12.96)
            self.assertFalse(report["keithley_2604b_headroom"]["reaches_target_peak_w"])
            self.assertTrue(any("Запас Keithley 2604B" in f for f in report["failures"]))

    def test_zero_excitation_csv_fails_closed(self):
        """Regression (Critical #1a): all-zero U/I/ref with valid OFF/CUTOFF must FAIL."""
        rows = _nominal_rows()
        for r in rows:
            for col in ("a_voltage_v", "a_current_a", "b_voltage_v", "b_current_a",
                        "a_reference_w", "b_reference_w", "total_reference_w"):
                r[col] = "0.0"
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "zero.csv", rows))
            self.assertFalse(report["passed"])
            self.assertTrue(any("отсутствует измеренное возбуждение" in f for f in report["failures"]))
            self.assertTrue(any("запас Keithley 2604B не подтверждён" in f for f in report["failures"]))

    def test_over_envelope_operating_point_fails_closed(self):
        """Regression (Critical #1b): 40 V / 2 A (80 W/branch) must FAIL DC envelope check."""
        rows = _nominal_rows()
        rows[1]["a_voltage_v"], rows[1]["a_current_a"], rows[1]["a_reference_w"], rows[1]["total_reference_w"] = (
            "40.0", "2.0", "80.0", "80.0"
        )
        rows[2]["b_voltage_v"], rows[2]["b_current_a"], rows[2]["b_reference_w"], rows[2]["total_reference_w"] = (
            "40.0", "2.0", "80.0", "80.0"
        )
        rows[3]["a_voltage_v"], rows[3]["a_current_a"], rows[3]["a_reference_w"] = "40.0", "2.0", "80.0"
        rows[3]["b_voltage_v"], rows[3]["b_current_a"], rows[3]["b_reference_w"] = "40.0", "2.0", "80.0"
        rows[3]["total_reference_w"] = "160.0"
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "over.csv", rows))
            self.assertFalse(report["passed"])
            self.assertTrue(any("DC-огибающую Keithley 2604B" in f for f in report["failures"]))

    def test_asymmetric_lead_drop_and_worst_case_resistance_range(self):
        """Regression: 4.8+0.2 Ohm asymmetric leads and 30/10 Ohm mixed modes must FAIL headroom."""
        # Case 1: 20 Ohm heater, 5.0 Ohm loop (4.8 + 0.2 Ohm) -> conservative single-lead drop blocks 22 W
        rows = _nominal_rows()
        for r in rows:
            r["a_force_voltage_v"] = r["a_voltage_v"]
            r["b_force_voltage_v"] = r["b_voltage_v"]
        # At 0.5 A, 5 Ohm loop gives 2.5 V total drop (<= 3 V at test current, but at 22 W -> 0.74 A -> 3.56 V on 4.8 Ohm!)
        rows[1]["a_force_voltage_v"] = "12.5"
        rows[2]["b_force_voltage_v"] = "12.5"
        rows[3]["a_force_voltage_v"] = "15.0"  # 0.6 A * 5 Ohm = 3.0 V
        rows[3]["b_force_voltage_v"] = "15.0"
        cols = (*REQUIRED_COLUMNS, "a_force_voltage_v", "b_force_voltage_v")
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "asym.csv", rows, fieldnames=cols))
            self.assertFalse(report["passed"])
            # Conservative single-lead bound: I_lim = 3*0.9/5 = 0.54 A -> 5.832 W/branch (11.664 W combined < 22 W)
            self.assertLess(report["keithley_2604b_headroom"]["combined_2604b_max_w"], 12.0)
            self.assertFalse(report["keithley_2604b_headroom"]["reaches_target_peak_w"])

        # Case 2: 30 Ohm in single mode, 10 Ohm in joint mode -> worst-case 10 Ohm gives 16.2 W < 22 W
        rows_mix = _nominal_rows()
        rows_mix[1]["a_voltage_v"], rows_mix[1]["a_current_a"], rows_mix[1]["a_reference_w"], rows_mix[1]["total_reference_w"] = (
            "15.0", "0.5", "7.5", "7.5"
        )
        rows_mix[2]["b_voltage_v"], rows_mix[2]["b_current_a"], rows_mix[2]["b_reference_w"], rows_mix[2]["total_reference_w"] = (
            "15.0", "0.5", "7.5", "7.5"
        )
        rows_mix[3]["a_voltage_v"], rows_mix[3]["a_current_a"], rows_mix[3]["a_reference_w"] = "6.0", "0.6", "3.6"
        rows_mix[3]["b_voltage_v"], rows_mix[3]["b_current_a"], rows_mix[3]["b_reference_w"] = "6.0", "0.6", "3.6"
        rows_mix[3]["total_reference_w"] = "7.2"
        with tempfile.TemporaryDirectory() as tmp:
            report_mix = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "mix.csv", rows_mix))
            self.assertFalse(report_mix["passed"])
            self.assertAlmostEqual(report_mix["keithley_2604b_headroom"]["branch_a_ohm_min"], 10.0)
            self.assertAlmostEqual(report_mix["keithley_2604b_headroom"]["branch_a_ohm_max"], 30.0)
            self.assertAlmostEqual(report_mix["keithley_2604b_headroom"]["combined_2604b_max_w"], 16.2)
            self.assertFalse(report_mix["keithley_2604b_headroom"]["reaches_target_peak_w"])

    def test_codex_review_regressions_configured_loop_drop_force_mismatch_and_partial_force_rows(self):
        """Regressions for Codex PR #1 findings: configured R_loop drop, u_force vs per-lead, partial fallback."""
        # 1. Configured loop_resistance_ohm=4 at 0.8 A -> 3.2 V conservative single-lead drop > 3.0 V must FAIL
        rows1 = _nominal_rows()
        rows1[1]["a_voltage_v"], rows1[1]["a_current_a"], rows1[1]["a_reference_w"], rows1[1]["total_reference_w"] = (
            "24.0", "0.8", "19.2", "19.2"
        )
        rows1[2]["b_voltage_v"], rows1[2]["b_current_a"], rows1[2]["b_reference_w"], rows1[2]["total_reference_w"] = (
            "24.0", "0.8", "19.2", "19.2"
        )
        rows1[3]["a_voltage_v"], rows1[3]["a_current_a"], rows1[3]["a_reference_w"] = "24.0", "0.8", "19.2"
        rows1[3]["b_voltage_v"], rows1[3]["b_current_a"], rows1[3]["b_reference_w"] = "24.0", "0.8", "19.2"
        rows1[3]["total_reference_w"] = "38.4"
        with tempfile.TemporaryDirectory() as tmp:
            rep1 = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "c1.csv", rows1), loop_resistance_ohm=4.0)
            self.assertFalse(rep1["passed"])
            self.assertTrue(any("расчётное падение Force–Sense" in f for f in rep1["failures"]))

        # 2. Zero per-lead drops must NOT mask u_force = 45 V (exceeds nominal 40 V envelope + inconsistent)
        rows2 = _nominal_rows()
        for r in rows2:
            r["a_force_voltage_v"] = "45.0" if r["mode"] in ("A", "A+B") else "0.0"
            r["b_force_voltage_v"] = "45.0" if r["mode"] in ("B", "A+B") else "0.0"
            r["a_force_pos_drop_v"] = "0.0"
            r["a_force_neg_drop_v"] = "0.0"
            r["b_force_pos_drop_v"] = "0.0"
            r["b_force_neg_drop_v"] = "0.0"
        cols2 = (*REQUIRED_COLUMNS, "a_force_voltage_v", "b_force_voltage_v",
                 "a_force_pos_drop_v", "a_force_neg_drop_v", "b_force_pos_drop_v", "b_force_neg_drop_v")
        with tempfile.TemporaryDirectory() as tmp:
            rep2 = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "c2.csv", rows2, fieldnames=cols2))
            self.assertFalse(rep2["passed"])
            self.assertTrue(any("расхождение U_force_" in f for f in rep2["failures"]))
            self.assertTrue(any("DC-огибающую Keithley 2604B" in f for f in rep2["failures"]))

        # 3. Partial force rows: blank force on A+B row must include configured loop_resistance_ohm=5 in worst-case headroom
        rows3 = _nominal_rows()
        rows3[1]["a_voltage_v"], rows3[1]["a_current_a"], rows3[1]["a_reference_w"], rows3[1]["total_reference_w"] = (
            "4.0", "0.2", "0.8", "0.8"
        )
        rows3[2]["b_voltage_v"], rows3[2]["b_current_a"], rows3[2]["b_reference_w"], rows3[2]["total_reference_w"] = (
            "4.0", "0.2", "0.8", "0.8"
        )
        rows3[3]["a_voltage_v"], rows3[3]["a_current_a"], rows3[3]["a_reference_w"] = "6.0", "0.3", "1.8"
        rows3[3]["b_voltage_v"], rows3[3]["b_current_a"], rows3[3]["b_reference_w"] = "6.0", "0.3", "1.8"
        rows3[3]["total_reference_w"] = "3.6"
        for r in rows3:
            r["a_force_voltage_v"] = r["a_voltage_v"] if r["mode"] == "A" else ""
            r["b_force_voltage_v"] = r["b_voltage_v"] if r["mode"] == "B" else ""
        cols3 = (*REQUIRED_COLUMNS, "a_force_voltage_v", "b_force_voltage_v")
        with tempfile.TemporaryDirectory() as tmp:
            rep3 = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "c3.csv", rows3, fieldnames=cols3), loop_resistance_ohm=5.0)
            self.assertFalse(rep3["passed"])
            self.assertAlmostEqual(rep3["keithley_2604b_headroom"]["branch_a_loop_ohm"], 5.0)
            self.assertLess(rep3["keithley_2604b_headroom"]["combined_2604b_max_w"], 12.0)

        # 4. Single per-lead drop populated (other blank) must NEVER be discarded
        rows4 = _nominal_rows()
        for r in rows4:
            r["a_force_pos_drop_v"] = "4.0" if r["mode"] in ("A", "A+B") else ""
            r["a_force_neg_drop_v"] = ""
        cols4 = (*REQUIRED_COLUMNS, "a_force_pos_drop_v", "a_force_neg_drop_v")
        with tempfile.TemporaryDirectory() as tmp:
            rep4 = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "c4.csv", rows4, fieldnames=cols4))
            self.assertFalse(rep4["passed"])
            self.assertTrue(any("только на одном проводе" in f for f in rep4["failures"]))
            self.assertTrue(any("> 3.0 В" in f for f in rep4["failures"]))
            self.assertGreater(rep4["keithley_2604b_headroom"]["branch_a_loop_ohm"], 0.0)
            self.assertFalse(rep4["keithley_2604b_headroom"]["loop_resistance_measured"])

    def test_cli_assumed_loop_resistance_is_not_reported_as_measured(self):
        """Regression (Codex PR #5): positive --loop-resistance-ohm without Force-Sense is assumed, not measured."""
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_csv(Path(tmp) / "pb.csv", _nominal_rows())
            rep = evaluate_cryodaq_phase_b(p, loop_resistance_ohm=0.1)
            self.assertTrue(rep["passed"], rep["failures"])
            self.assertEqual(rep["keithley_2604b_headroom"]["branch_a_loop_ohm_source"], "cli_assumed")
            self.assertEqual(rep["keithley_2604b_headroom"]["branch_b_loop_ohm_source"], "cli_assumed")
            self.assertFalse(rep["keithley_2604b_headroom"]["loop_resistance_measured"])
            self.assertEqual(len(rep["warnings"]), 2)
            self.assertTrue(all("предположенное сопротивление проводов" in w for w in rep["warnings"]))

        # True Force-Sense measurement on both branches clears warnings and sets loop_resistance_measured=True
        rows_meas = _nominal_rows()
        for r in rows_meas:
            r["a_force_voltage_v"] = str(float(r["a_voltage_v"]) + 0.5 * float(r["a_current_a"]))
            r["b_force_voltage_v"] = str(float(r["b_voltage_v"]) + 0.5 * float(r["b_current_a"]))
        cols = (*REQUIRED_COLUMNS, "a_force_voltage_v", "b_force_voltage_v")
        with tempfile.TemporaryDirectory() as tmp:
            rep_m = evaluate_cryodaq_phase_b(_write_csv(Path(tmp) / "meas.csv", rows_meas, fieldnames=cols))
            self.assertTrue(rep_m["passed"], rep_m["failures"])
            self.assertTrue(rep_m["keithley_2604b_headroom"]["loop_resistance_measured"])
            self.assertEqual(rep_m["warnings"], [])


if __name__ == "__main__":
    unittest.main()
