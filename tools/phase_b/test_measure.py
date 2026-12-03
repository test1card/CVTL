import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from measure import measure


HERE = Path(__file__).resolve().parent
META = HERE / "example-meta.json"
TICKS = HERE / "example-ticks.csv"


class PhaseBMeasurements(unittest.TestCase):
    def setUp(self):
        self.meta = json.loads(META.read_bytes())
        reader = csv.DictReader(io.StringIO(TICKS.read_text(encoding="utf-8")))
        self.columns = reader.fieldnames
        self.rows = list(reader)

    def run_measurement(self):
        table = io.StringIO()
        writer = csv.DictWriter(table, self.columns)
        writer.writeheader()
        writer.writerows(self.rows)
        return measure(json.dumps(self.meta).encode(), table.getvalue().encode())

    def test_five_ticks_match_the_analytic_reference(self):
        report = self.run_measurement()
        self.assertEqual(report["origin"]["kind"], "test_only")
        self.assertEqual(report["passport_missing"], [])
        self.assertEqual(report["coverage"], {
            "rows": 5, "first_tick": 1, "last_tick": 5, "missing_ticks": 0,
            "incomplete_rows": 5, "steady_expected": 3, "steady_rows": 3,
        })
        timings = report["timings_ns"]
        self.assertEqual(timings["jitter"], {
            "count": 4, "median": 0, "p95": 2_000_000, "p99": 2_000_000, "max": 2_000_000,
        })
        for metric, ns in {
            "ab_read_shift": 3_000_000, "cycle_to_ack": 9_000_000,
            "read_a_to_ack": 8_000_000, "send_to_ack": 2_000_000,
        }.items():
            self.assertEqual(timings[metric], {
                "count": 5, "median": ns, "p95": ns, "p99": ns, "max": ns,
            })
        self.assertEqual(timings["sample_to_send"], {
            "count": 0, "median": None, "p95": None, "p99": None, "max": None,
        })
        power = report["power_w"]
        self.assertEqual(power["measured_total"]["count"], 3)
        self.assertAlmostEqual(power["measured_total"]["mean"], 1.0)
        self.assertEqual(power["reference_error"]["count"], 3)
        self.assertAlmostEqual(power["reference_error"]["mean_signed"], -0.01)
        self.assertAlmostEqual(power["reference_error"]["max_abs"], 0.02)
        self.assertEqual(power["target_error"]["count"], 3)
        self.assertAlmostEqual(power["target_error"]["mean_signed"], 0.0)
        self.assertAlmostEqual(power["target_error"]["max_abs"], 0.01)
        self.assertEqual(report["settling"], {
            "status": "settled", "tick": 3, "elapsed_ns": 99_000_000, "reason": None,
        })

    def test_conversion_times_only_count_in_pairs(self):
        self.rows[0].update(a_sample_ns="1000000", b_sample_ns="4000000")
        self.rows[1]["a_sample_ns"] = "100000000"
        metric = self.run_measurement()["timings_ns"]["sample_to_send"]
        self.assertEqual(metric["count"], 1)
        self.assertEqual(metric["p99"], 7_000_000)

    def test_missing_reference_and_passport_remain_visible(self):
        for row in self.rows:
            row["reference_w"] = ""
        self.meta["passport"]["power_reference"] = None
        del self.meta["passport"]["host"]
        report = self.run_measurement()
        self.assertEqual(report["passport_missing"], ["host", "power_reference"])
        self.assertEqual(report["power_w"]["reference_error"], {
            "count": 0, "mean_signed": None, "max_abs": None,
        })
        self.assertEqual(report["power_w"]["target_error"]["count"], 3)

    def test_gap_and_incomplete_horizon_are_not_filled(self):
        del self.rows[3]
        report = self.run_measurement()
        self.assertEqual(report["coverage"]["missing_ticks"], 1)
        self.assertEqual(report["coverage"]["steady_rows"], 2)
        self.assertEqual(report["timings_ns"]["jitter"]["count"], 2)
        self.assertEqual(report["settling"]["status"], "insufficient")
        del self.rows[-1]
        self.assertEqual(self.run_measurement()["settling"]["status"], "insufficient")

    def test_measured_settling_must_hold_through_the_last_tick(self):
        self.rows[3]["b_current_a"] = "0.06"
        report = self.run_measurement()
        self.assertEqual(report["settling"]["tick"], 5)
        self.assertEqual(report["settling"]["elapsed_ns"], 300_000_000)
        self.rows[-1]["b_current_a"] = "0.06"
        self.assertEqual(self.run_measurement()["settling"]["status"], "not_settled")
        self.rows[-1]["b_current_a"] = ""
        self.assertEqual(self.run_measurement()["settling"]["status"], "insufficient")

    def test_settling_band_includes_both_boundaries(self):
        for power, expected in (
            (0.98, "settled"),
            (1.02, "settled"),
            (math.nextafter(0.98, 0.0), "not_settled"),
            (math.nextafter(1.02, math.inf), "not_settled"),
        ):
            with self.subTest(power=power):
                for row in self.rows[2:]:
                    row.update(a_current_a="0", b_voltage_v="1", b_current_a=repr(power))
                result = self.run_measurement()["settling"]
                self.assertEqual(result["status"], expected)
                if expected == "settled":
                    self.assertEqual(result["tick"], 3)
                    self.assertEqual(result["elapsed_ns"], 99_000_000)

    def test_settling_needs_ack_fixed_target_and_post_step_observations(self):
        cases = (
            (1, "command_ack_ns", "", "step_ack_or_positive_target_missing"),
            (1, "target_w", "0", "step_ack_or_positive_target_missing"),
            (3, "target_w", "1.2", "target_changed_or_missing"),
            (2, "a_sample_ns", "109000000", "measurement_before_step_ack"),
        )
        for index, field, value, reason in cases:
            with self.subTest(field=field, reason=reason):
                original = self.rows[index][field]
                self.rows[index][field] = value
                self.assertEqual(self.run_measurement()["settling"], {
                    "status": "insufficient", "tick": None, "elapsed_ns": None, "reason": reason,
                })
                self.rows[index][field] = original

    def test_malformed_ticks_and_order_errors_identify_the_row(self):
        for field, invalid in {
            "tick": "1", "started_ns": "0", "b_read_started_ns": "103000000",
            "a_sample_ns": "105000000", "a_voltage_v": "NaN",
        }.items():
            with self.subTest(field=field):
                old_value = self.rows[1][field]
                self.rows[1][field] = invalid
                with self.assertRaisesRegex(ValueError, rf"CSV.*3.*{field}"):
                    self.run_measurement()
                self.rows[1][field] = old_value

    def test_cvtl_origin_requires_both_provenance_hashes(self):
        self.meta["origin"]["kind"] = "cvtl"
        with self.assertRaisesRegex(ValueError, "origin.raw_sha256"):
            self.run_measurement()
        self.meta["origin"].update(raw_sha256="a" * 64, export_sha256="b" * 64)
        report = self.run_measurement()
        self.assertEqual(report["origin"]["raw_sha256"], "a" * 64)
        self.assertEqual(report["origin"]["export_sha256"], "b" * 64)
        self.assertNotEqual(report["input_sha256"]["csv"], "b" * 64)

    def test_cli_bytes_are_repeatable_and_inputs_are_unchanged(self):
        before = [path.read_bytes() for path in (META, TICKS)]
        command = [sys.executable, str(HERE / "measure.py"), str(META), str(TICKS)]
        first = subprocess.check_output(command)
        self.assertEqual(subprocess.check_output(command), first)
        self.assertEqual([path.read_bytes() for path in (META, TICKS)], before)
        self.assertEqual(json.loads(first)["input_sha256"], {
            name: hashlib.sha256(payload).hexdigest()
            for name, payload in zip(("meta", "csv"), before)
        })


class PhaseBBranchMetrics(unittest.TestCase):
    def setUp(self):
        self.meta = json.loads(META.read_bytes())
        self.meta.update(steady_ticks=[1, 1], step=None)
        self.columns = next(csv.reader(io.StringIO(TICKS.read_text(encoding="utf-8"))))

    def payload(self, rows, extension=()):
        table = io.StringIO()
        writer = csv.DictWriter(table, self.columns + list(extension))
        writer.writeheader()
        writer.writerows(rows)
        return table.getvalue().encode()

    def report(self, rows, extension=()):
        return measure(json.dumps(self.meta).encode(), self.payload(rows, extension))

    def tick(self, i=1, **fields):
        start = (i - 1) * self.meta["period_ns"]
        row = dict(
            tick=i, scheduled_ns=start, started_ns=start, a_sample_ns=start,
            b_sample_ns=start + 3, a_read_started_ns=start + 1, a_read_finished_ns=start + 2,
            b_read_started_ns=start + 4, b_read_finished_ns=start + 5, command_sent_ns=start + 6,
            command_ack_ns=start + 6 + i, a_voltage_v=2, a_current_a=0.3,
            b_voltage_v=4, b_current_a=0.1, reference_w=1, target_w=1,
        )
        row.update(fields)
        return row

    def test_equal_and_opposite_branch_errors_do_not_cancel_in_branch_metrics(self):
        from measure import read_ticks

        extension = ("a_reference_w", "b_reference_w", "a_target_w", "b_target_w")
        row = self.tick(a_reference_w=0.5, b_reference_w=0.5, a_target_w=0.7, b_target_w=0.3)
        parsed, = read_ticks(self.payload([row], extension))
        self.assertEqual((parsed["a_measured_w"], parsed["b_measured_w"], parsed["measured_w"]), (0.6, 0.4, 1.0))
        report = self.report([row], extension)
        metrics = report["power_w"]
        self.assertEqual(report["active_branches"], "A+B")
        self.assertEqual(report["coverage"]["incomplete_rows"], 0)
        for suffix, expected in (("a", 0.6), ("b", 0.4), ("total", 1.0)):
            self.assertEqual(metrics[f"measured_{suffix}"], {"count": 1, "mean": expected})
        for kind, a_error in (("reference", 0.1), ("target", -0.1)):
            self.assertEqual(metrics[f"{kind}_error"], {"count": 1, "mean_signed": 0.0, "max_abs": 0.0})
            for suffix, expected in (("a", a_error), ("b", -a_error)):
                error = metrics[f"{kind}_error_{suffix}"]
                self.assertEqual(error["count"], 1)
                self.assertAlmostEqual(error["mean_signed"], expected)
                self.assertAlmostEqual(error["max_abs"], 0.1)
        self.assertIsNone(metrics["inactive_branch_max_abs_w"])

    def test_single_branch_fallback_precedence_and_inactive_power(self):
        self.meta["steady_ticks"] = [2, 3]
        for branch, other in (("a", "b"), ("b", "a")):
            with self.subTest(branch=branch):
                self.meta["active_branches"] = branch.upper()
                extension = (f"{branch}_reference_w", f"{branch}_target_w")
                rows = [self.tick(1, **{f"{other}_current_a": 10})]
                for i, current in ((2, -0.125), (3, "")):
                    rows.append(self.tick(i, reference_w=0.25, target_w=0.25, **{
                        f"{branch}_voltage_v": 2, f"{branch}_current_a": 0.25,
                        f"{other}_voltage_v": 2, f"{other}_current_a": current,
                        extension[0]: 0.0 if i == 2 else "", extension[1]: "" if i == 2 else 1.0,
                    }))
                result = self.report(rows, extension)
                power = result["power_w"]
                self.assertEqual(result["active_branches"], branch.upper())
                self.assertEqual(power[f"measured_{branch}"], {"count": 2, "mean": 0.5})
                self.assertEqual(power[f"measured_{other}"], {"count": 1, "mean": -0.25})
                self.assertEqual(power["measured_total"], {"count": 1, "mean": 0.25})
                self.assertEqual(power["inactive_branch_max_abs_w"], 0.25)
                self.assertEqual(result["coverage"]["incomplete_rows"], 1)
                self.assertEqual(power[f"reference_error_{branch}"], {"count": 2, "mean_signed": 0.375, "max_abs": 0.5})
                self.assertEqual(power[f"target_error_{branch}"], {"count": 2, "mean_signed": -0.125, "max_abs": 0.5})
                for kind in ("reference", "target"):
                    self.assertEqual(power[f"{kind}_error_{other}"], {"count": 0, "mean_signed": None, "max_abs": None})
                    self.assertEqual(power[f"{kind}_error"], {"count": 1, "mean_signed": 0.0, "max_abs": 0.0})

    def test_missing_inactive_power_is_neither_zero_nor_a_measured_total(self):
        row = self.tick(b_current_a="", reference_w=0.5, target_w=0.6)
        for mode, expected_pairs in (("A+B", 0), ("A", 1)):
            with self.subTest(mode=mode):
                self.meta["active_branches"] = mode
                power = self.report([row])["power_w"]
                self.assertEqual(power["measured_a"], {"count": 1, "mean": 0.6})
                self.assertEqual(power["measured_b"], {"count": 0, "mean": None})
                self.assertEqual(power["measured_total"], {"count": 0, "mean": None})
                self.assertEqual(power["reference_error"]["count"], 0)
                self.assertEqual(power["reference_error_a"]["count"], expected_pairs)
                self.assertEqual(power["target_error_a"]["count"], expected_pairs)
                self.assertIsNone(power["inactive_branch_max_abs_w"])
        row["b_current_a"] = 0
        self.assertEqual(self.report([row])["power_w"]["inactive_branch_max_abs_w"], 0.0)

    def test_version_one_extensions_are_optional_ordered_and_finite(self):
        self.assertEqual(len(self.columns), 17)
        report = self.report([self.tick(b_target_w=0.35)], ("b_target_w",))
        self.assertEqual(report["power_w"]["target_error_b"]["count"], 1)
        self.assertEqual(report["power_w"]["target_error_a"]["count"], 0)
        report = self.report([self.tick()], ("a_reference_w", "b_reference_w", "b_target_w"))
        self.assertEqual(report["coverage"]["incomplete_rows"], 0)
        for extension in (("typo_w",), ("a_target_w", "a_target_w"), ("a_target_w", "a_reference_w")):
            with self.subTest(header=extension), self.assertRaisesRegex(ValueError, "CSV строка 1"):
                self.report([], extension)
        with self.assertRaisesRegex(ValueError, "CSV строка 2.*b_target_w"):
            self.report([self.tick(b_target_w="inf")], ("b_target_w",))

    def test_p99_count_gate_is_per_metric_and_numbers_remain_descriptive(self):
        rows = [self.tick(i, a_sample_ns="" if i > 99 else (i - 1) * self.meta["period_ns"])
                for i in range(1, 102)]
        for n_rows, n_ack, p99_ack, eligible_ack, eligible_jitter in (
            (0, 0, None, False, False), (5, 5, 5, False, False),
            (99, 99, 99, False, False), (100, 100, 99, True, False), (101, 101, 100, True, True),
        ):
            with self.subTest(rows=n_rows):
                report = self.report(rows[:n_rows])
                self.assertEqual(report["p99_min_count"], 100)
                timings = report["timings_ns"]
                eligible = report["timings_p99_count_eligible"]
                self.assertEqual(eligible.keys(), timings.keys())
                self.assertEqual(timings["send_to_ack"]["count"], n_ack)
                self.assertEqual(timings["send_to_ack"]["p99"], p99_ack)
                self.assertEqual(eligible["send_to_ack"], eligible_ack)
                self.assertEqual(timings["jitter"]["count"], max(0, n_rows - 1))
                self.assertEqual(eligible["jitter"], eligible_jitter)
                self.assertEqual(timings["sample_to_send"]["count"], min(99, n_rows))
                self.assertFalse(eligible["sample_to_send"])

    def test_p99_floor_cannot_be_lowered_and_mode_must_be_explicitly_valid(self):
        for value in (4, 99, 0, -1, True, 100.0, "100", None):
            with self.subTest(p99_min_count=value), self.assertRaisesRegex(ValueError, "p99_min_count"):
                self.meta["p99_min_count"] = value
                self.report([])
        self.meta["p99_min_count"] = 101
        report = self.report([self.tick(i) for i in range(1, 102)])
        self.assertEqual(report["p99_min_count"], 101)
        self.assertTrue(report["timings_p99_count_eligible"]["send_to_ack"])
        self.assertFalse(report["timings_p99_count_eligible"]["jitter"])
        for mode in ("B+A", "a", ["A"], None):
            with self.subTest(active_branches=mode), self.assertRaisesRegex(ValueError, "active_branches"):
                self.meta["active_branches"] = mode
                self.report([])


if __name__ == "__main__":
    unittest.main()
