"""Tests for the independent evaluator; writes evaluation-tests.json on run.

Run with either ``python3 test_evaluate.py`` or ``python3 -m unittest test_evaluate -v``.
Truth-side synthetic cases are built analytically here (no simulator import, no ODE,
no network); the evaluator is checked against closed-form values, not against itself.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import evaluate as ev

OUT = Path(os.environ.get('CVTL_TEST_OUTPUT',str(Path(__file__).resolve().parent/'test-results/evaluation-tests.json')))


def synth(*, stop=3600.0, zero=1800.0, q=1.0, qhat=1.0, t_cool=900.0, drop_to=4.0,
          slope_k_min=0.0, pulse_k=0.0, pulse_at=2500.0, pulse_s=10.0,
          hidden=True, hidden_ramp_k=0.0, enthalpy=True, terminal="observed_steady",
          observer=True, estimate_last=None, energy_j=1234.5, peak_w=25.0,
          qhat_fn=None, q_true_fn=None, case_id="synthetic", stop_override=None):
    """Build one truth-side case with an analytic 300 -> drop_to cooldown."""
    t = np.arange(0.0, stop + 1e-9, ev.OBS_STEP_S)
    frac = np.clip(t / t_cool, 0.0, 1.0)
    stage2 = 300.0 - (300.0 - drop_to) * frac
    stage2 = stage2 + np.where(t > t_cool, slope_k_min * (t - t_cool) / 60.0, 0.0)
    stage1 = stage2 + 0.05
    fixture = stage2 + 0.10
    if pulse_k:
        stage1 = stage1 + pulse_k * ((t >= pulse_at) & (t < pulse_at + pulse_s))
    truth = {"time_s": t, "stage1_k": stage1, "stage2_k": stage2, "fixture_k": fixture,
             "cooling_w": (q_true_fn(t) if callable(q_true_fn)
                           else np.full(t.size, float(q))),
             "heater_energy_j": np.linspace(0.0, energy_j, t.size),
             "heater_w": np.full(t.size, float(peak_w))}
    if hidden:
        truth["hidden_k"] = stage2 + 0.20 + hidden_ramp_k * np.clip(
            (t - (stop - 1200.0)) / 1200.0, 0.0, 1.0)
    if enthalpy:
        for node in ("stage1", "stage2", "fixture", "hidden"):
            if f"{node}_k" in truth:
                truth[f"{node}_enthalpy_j"] = 1000.0 * truth[f"{node}_k"]
    te = np.arange(0.0, stop + 1e-9, ev.DECISION_S)
    if estimate_last is not None:
        te = te[te <= estimate_last + 1e-9]
    qe = (qhat_fn(te) if callable(qhat_fn) else np.full(te.size, float(qhat)))
    estimates = {"time_s": te, "q_mean_W": qe, "q_sd_W": np.full(te.size, 0.05),
                 "n_mean_W": np.full(te.size, 0.02),
                 "t1_K": np.interp(te, t, stage1), "t2_K": np.interp(te, t, stage2),
                 "tf_K": np.interp(te, t, fixture),
                 "source_code": np.r_[0.0, np.ones(te.size - 1)], "case_id": case_id}
    summary = {"stop_time_s": stop if stop_override is None else stop_override,
               "zero_time_s": zero, "terminal_reason": terminal,
               "observer_steady": {"passed": observer, "blocks": 2}}
    return estimates, truth, summary


def valid_case(**kw):
    case = ev.evaluate_case(*synth(**kw))
    return case


def agg_row(cid, t, cool, start, tail, valid=True):
    vals = [v for v in (cool, start, tail) if v is not None]
    return {"id": cid, "valid": valid, "t_median_s": t, "A_cool": cool,
            "A_start": start, "A_tail": tail, "A": max(vals) if vals else None}


class GridAndArithmetic(unittest.TestCase):
    def test_grid_definition(self):
        self.assertEqual(ev.T_GRID_K.size, 3201)
        self.assertEqual(float(ev.T_GRID_K[0]), 300.0)
        self.assertEqual(float(ev.T_GRID_K[-1]), 4.0)
        step = math.log(ev.T_GRID_K[0] / ev.T_GRID_K[-1]) / (ev.GRID_N - 1)
        self.assertTrue(np.allclose(np.diff(np.log(ev.T_GRID_K)), -step, rtol=1e-12))

    def test_exact_zero_error(self):
        case = valid_case()
        self.assertTrue(case["valid"], case["reasons"])
        self.assertAlmostEqual(case["A_cool"], 0.0, places=12)
        self.assertAlmostEqual(case["A"], 0.0, places=12)
        self.assertEqual(case["phases"]["cool"]["n"], 3201)
        self.assertEqual(case["phases"]["start"]["n"], 151)
        self.assertEqual(case["phases"]["tail"]["n"], 121)

    def test_known_constant_offset_is_exact(self):
        case = valid_case(q=1.0, qhat=1.1)
        self.assertTrue(case["valid"], case["reasons"])
        for phase in ("cool", "start", "tail"):
            self.assertAlmostEqual(case["phases"][phase]["rms_mixed"], 0.1, places=12)
            self.assertAlmostEqual(case["phases"][phase]["rmse_w"], 0.1, places=12)
            self.assertAlmostEqual(case["phases"][phase]["bias_w"], 0.1, places=12)
        self.assertAlmostEqual(case["A"], 0.1, places=12)

    def test_denominator_floor(self):
        case = valid_case(q=0.05, qhat=0.15)
        self.assertAlmostEqual(case["A_cool"], 1.0, places=12)

    def test_phase_separation(self):
        case = ev.evaluate_case(*synth(q=2.0, qhat_fn=lambda t: np.where(t >= 2400.0, 2.3, 2.0)))
        self.assertTrue(case["valid"], case["reasons"])
        self.assertAlmostEqual(case["A_cool"], 0.0, places=12)
        self.assertAlmostEqual(case["A_start"], 0.0, places=12)
        self.assertAlmostEqual(case["A_tail"], 0.15, places=12)
        self.assertAlmostEqual(case["A"], 0.15, places=12)

    def test_a_lagging_estimate_is_scored_at_the_truth_crossing(self):
        q_true = lambda t: 2.0 + 0.3 * t / 1000.0
        q_hat = lambda t: 2.0 + 0.3 * (t - 100.0) / 1000.0
        case = ev.evaluate_case(*synth(q_true_fn=q_true, qhat_fn=q_hat))
        t_exact = (300.0 - ev.T_GRID_K) * 900.0 / 296.0
        t_grid = t_exact
        expected = math.sqrt(float(np.mean(((q_hat(t_grid) - q_true(t_grid))
                                            / np.maximum(np.abs(q_true(t_grid)), 0.1)) ** 2)))
        self.assertGreater(expected, 0.013)
        self.assertAlmostEqual(case["A_cool"], expected, places=10)

    def test_first_crossing_and_time_alignment(self):
        tau, q_true, lam = 900.0, 2.0, 0.2 / 1000.0
        case = ev.evaluate_case(*synth(q=q_true, t_cool=tau,
                                       qhat_fn=lambda t: q_true + lam * t))
        t_exact = (300.0 - ev.T_GRID_K) * tau / 296.0
        e_expected = lam * t_exact / q_true
        expected = math.sqrt(float(np.mean(e_expected ** 2)))
        self.assertAlmostEqual(case["A_cool"], expected, places=10)
        self.assertTrue(np.allclose(case["curves"]["t_cross_s"], t_exact,rtol=0,atol=1e-9))
        self.assertLess(np.max(np.abs(case["curves"]["t_cross_s"] - t_exact)),1e-9)


class FailuresAndAliasing(unittest.TestCase):
    def test_missed_4k_is_not_full_range(self):
        case = ev.evaluate_case(*synth(drop_to=5.0))
        self.assertFalse(case["valid"])
        self.assertIn("not_full_range", [r["code"] for r in case["reasons"]])
        self.assertIsNone(case["A_cool"])

    def test_no_extrapolation_past_last_estimate(self):
        case = ev.evaluate_case(*synth(estimate_last=2000.0))
        self.assertFalse(case["valid"])
        self.assertIn("estimate_coverage", [r["code"] for r in case["reasons"]])
        self.assertIsNone(case["A"])

    def test_tail_requires_zero_load_window(self):
        case = ev.evaluate_case(*synth(zero=2800.0))
        self.assertFalse(case["valid"])
        self.assertIn("tail_not_zero_load", [r["code"] for r in case["reasons"]])

    def test_off_grid_stop_is_floored_not_invalid(self):
        case = ev.evaluate_case(*synth(stop_override=3600.1))
        self.assertTrue(case["valid"], case["reasons"])
        self.assertAlmostEqual(case["t_case_s"], 3600.1, places=9)
        self.assertAlmostEqual(case["flags"]["tail_end_s"], 3600.0, places=9)
        self.assertTrue(case["flags"]["end_floored"])
        self.assertTrue(case["steady"]["end_floored"])
        self.assertAlmostEqual(case["steady"]["t_end_s"], 3600.0, places=9)

    def test_terminal_failure_rejected(self):
        case = ev.evaluate_case(*synth(terminal="horizon_censored", observer=False))
        self.assertFalse(case["valid"])
        self.assertIn("terminal_not_observed_steady", [r["code"] for r in case["reasons"]])

    def test_grid_endpoint_300_uses_t0(self):
        case = valid_case()
        self.assertEqual(float(case["curves"]["t_cross_s"][0]), 0.0)
        self.assertAlmostEqual(float(case["curves"]["q_hat_W"][0]), 1.0, places=12)


class SteadyVerification(unittest.TestCase):
    def test_stationary_full_case_passes(self):
        case = valid_case()
        steady = case["steady"]
        self.assertTrue(steady["checked"])
        self.assertTrue(steady["passed"], steady)
        self.assertEqual(steady["status"], "pass")
        for got, want in zip(sum(steady["windows"], []),
                             [2400.0, 3000.0, 3000.0, 3600.0]):
            self.assertAlmostEqual(got, want, places=9)
        for got in steady["window_length_s"]:
            self.assertAlmostEqual(got, 600.0, places=9)
        self.assertTrue(steady["boundaries_exact"])
        for node in ("stage1", "stage2", "fixture", "hidden"):
            rec = steady["nodes"][node]
            self.assertAlmostEqual(rec["slope_k_min"], 0.0, places=12)
            self.assertAlmostEqual(rec["mean_delta_h_w"], 0.0, places=12)
        self.assertTrue(steady["observer_claim"])  # recorded, never scored

    def test_hidden_ramp_rejected_as_false_positive(self):
        case = ev.evaluate_case(*synth(hidden_ramp_k=0.03))
        self.assertFalse(case["valid"])
        steady = case["steady"]
        self.assertFalse(steady["passed"])
        self.assertEqual(steady["status"], "false_positive")
        self.assertFalse(steady["nodes"]["hidden"]["ok"])
        self.assertGreater(steady["nodes"]["hidden"]["slope_k_min"], ev.SLOPE_LIMIT_K_MIN)
        self.assertIn("steady_false_positive", [r["code"] for r in case["reasons"]])
        self.assertTrue(steady["marginal"])

    def test_span_only_failure(self):
        case = ev.evaluate_case(*synth(pulse_k=0.02))
        rec = case["steady"]["nodes"]["stage1"]
        self.assertFalse(rec["span_ok"])
        self.assertTrue(rec["slope_ok"], rec)
        self.assertFalse(case["valid"])

    def test_slope_failure(self):
        case = ev.evaluate_case(*synth(slope_k_min=0.0015))
        rec = case["steady"]["nodes"]["stage2"]
        self.assertFalse(rec["slope_ok"])
        self.assertFalse(case["valid"])

    def test_virtual_node_ignored_and_nan_hidden_absent(self):
        estimates, truth, summary = synth()
        truth["hidden_k"] = np.full(truth["time_s"].size, np.nan)
        truth["hidden_enthalpy_j"] = np.full(truth["time_s"].size, np.nan)
        truth["vtn_k"] = truth["stage2_k"] + 3.0
        case = ev.evaluate_case(estimates, truth, summary)
        self.assertTrue(case["valid"], case["reasons"])
        self.assertNotIn("hidden", case["steady"]["nodes"])
        self.assertNotIn("vtn", case["steady"]["nodes"])

    def test_missing_enthalpy_is_unverified_not_passed(self):
        case = ev.evaluate_case(*synth(enthalpy=False))
        self.assertFalse(case["valid"])
        self.assertEqual(case["steady"]["status"], "unverified")
        self.assertIsNone(case["steady"]["passed"])
        self.assertIn("steady_enthalpy_missing",
                      [r["code"] for r in case["steady"]["reasons"]])
        self.assertIn("steady_unverified", [r["code"] for r in case["reasons"]])


class Diagnostics(unittest.TestCase):
    def test_coverage_sensor_energy(self):
        case = valid_case()
        self.assertEqual(case["coverage"]["coverage"], 1.0)
        self.assertEqual(case["coverage"]["n"], 3201)
        for node in ("stage1", "stage2", "fixture"):
            self.assertAlmostEqual(case["sensor_coord"][node]["rmse_k"], 0.0, places=10)
        self.assertAlmostEqual(case["energy"]["heater_energy_j"], 1234.5, places=9)
        self.assertAlmostEqual(case["energy"]["peak_heater_w"], 25.0, places=12)
        self.assertLess(abs(case["time_4k_s"] - 900.0), ev.OBS_STEP_S + 1e-9)
        self.assertLess(abs(case["time_4k2_s"] - 900.0), ev.OBS_STEP_S + 1e-9)

    def test_output_is_json_friendly_without_curves(self):
        case = ev.evaluate_case(*synth(), include_curves=False)
        self.assertIsNone(case["curves"])
        json.dumps(case)
        with_curves = valid_case()
        self.assertIn("curves", with_curves)
        json.dumps({k: v for k, v in with_curves.items() if k != "curves"})

    def test_extra_keys_ignored_and_aggregate_json(self):
        estimates, truth, summary = synth()
        estimates["extra"] = np.arange(3.0)
        truth["vtn_enthalpy_j"] = np.arange(truth["time_s"].size, dtype=float)
        summary["extra"] = {"not": "used"}
        case = ev.evaluate_case(estimates, truth, summary)
        self.assertTrue(case["valid"], case["reasons"])
        self.assertEqual(case["flags"]["estimate_step_s"], 2.0)
        json.dumps(ev.aggregate_cases([dict(case, case_id=f"k{i}") for i in range(8)]))

    def test_prior_gauge_recorded(self):
        case = valid_case(q=1.0, qhat=1.4)
        self.assertAlmostEqual(case["prior_gauge_cool"], 0.4, places=12)
        self.assertEqual(case["flags"]["start_source_code"], 0)
        self.assertEqual(case["valid"], True)


class Aggregation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [valid_case(stop=3600.0 + 10 * i, qhat=1.0 + (0.1 if i % 2 == 0 else 0.3),
                                case_id=f"c{i}") for i in range(8)]
        cls.baseline = ev.aggregate_cases(cls.cases)

    def test_weights_and_median(self):
        agg = self.baseline
        self.assertTrue(agg["valid"], agg["reasons"])
        self.assertAlmostEqual(agg["t_median_s"], 3635.0, places=9)
        self.assertAlmostEqual(agg["A_cool"], math.sqrt(0.05), places=10)
        self.assertAlmostEqual(agg["A_start"], math.sqrt(0.05), places=10)
        self.assertAlmostEqual(agg["A"], math.sqrt(0.05), places=10)
        self.assertEqual(agg["role"], "baseline")
        self.assertEqual(agg["score"], 1.0)
        self.assertEqual(agg["label"], "baseline_self_reference")

    def test_pipeline_aliases(self):
        case = valid_case()
        self.assertEqual(case["status"], "complete")
        self.assertEqual(case["A_cooldown"], case["A_cool"])
        self.assertEqual(self.baseline["status"], "complete")
        self.assertEqual(self.baseline["A_cooldown"], self.baseline["A_cool"])
        self.assertEqual(self.baseline["joint_time_accuracy_ratio"], self.baseline["score"])
        bad = ev.aggregate_cases(self.cases[:7])
        self.assertEqual(bad["status"], "invalid")
        self.assertEqual(bad["joint_time_accuracy_ratio"], bad["score"])

    def test_joint_ratio_against_baseline(self):
        worse = [valid_case(stop=3600.0 + 10 * i, qhat=1.0 + (0.2 if i % 2 == 0 else 0.6),
                            case_id=f"c{i}") for i in range(8)]
        agg = ev.aggregate_cases(worse, baseline=self.baseline)
        self.assertTrue(agg["valid"], agg["reasons"])
        self.assertAlmostEqual(agg["baseline"]["t_ratio"], 1.0, places=9)
        self.assertAlmostEqual(agg["baseline"]["A_ratio"], 2.0, places=9)
        self.assertAlmostEqual(agg["score"], 2.0, places=9)
        self.assertEqual(agg["label"], "joint_time_accuracy_ratio")

    def test_seven_cases_fail_with_finite_code(self):
        agg = ev.aggregate_cases(self.cases[:7])
        self.assertFalse(agg["valid"])
        self.assertEqual(agg["n_failed"], 1)
        self.assertEqual(agg["score"], 1_001_000.0)
        self.assertEqual(agg["label"], "scheduler_failure")
        self.assertTrue(agg["not_accuracy"])
        self.assertIsNone(agg["A"])

    def test_invalid_cases_counted(self):
        broken = [dict(c) for c in self.cases]
        broken[0]["valid"] = False
        broken[3]["valid"] = False
        agg = ev.aggregate_cases(broken)
        self.assertFalse(agg["valid"])
        self.assertEqual(agg["n_failed"], 2)
        self.assertEqual(agg["score"], 1_002_000.0)

    def test_extra_cases_do_not_score(self):
        agg = ev.aggregate_cases(self.cases + [valid_case(case_id="extra")])
        self.assertFalse(agg["valid"])
        self.assertEqual(agg["n_extra"], 1)
        self.assertEqual(agg["score"], 1_001_000.0)

    def test_invalid_baseline_is_explicit(self):
        agg = ev.aggregate_cases(self.cases, baseline=self.cases[:7])
        self.assertFalse(agg["valid"])
        self.assertIsNone(agg["score"])
        self.assertEqual(agg["label"], "baseline_invalid")
        self.assertTrue(agg["not_accuracy"])

    def test_baseline_never_fabricated_when_self_invalid(self):
        agg = ev.aggregate_cases(self.cases[:7], baseline=None)
        self.assertEqual(agg["score"], 1_001_000.0)
        self.assertNotEqual(agg["score"], 1.0)

    def test_incomplete_valid_flag_is_not_scored(self):
        broken = [dict(c) for c in self.cases]
        broken[2]["A_cool"] = None
        agg = ev.aggregate_cases(broken)
        self.assertFalse(agg["valid"])
        self.assertEqual(agg["n_failed"], 1)
        self.assertEqual(agg["score"], 1_001_000.0)
        self.assertIn("case_incomplete_metrics", [r["code"] for r in agg["reasons"]])

    def test_duplicate_ids_do_not_score(self):
        agg = ev.aggregate_cases([dict(c, case_id="same") for c in self.cases])
        self.assertFalse(agg["valid"])
        self.assertEqual(agg["n_duplicate"], 7)
        self.assertEqual(agg["score"], 1_001_000.0)
        self.assertIn("case_duplicate", [r["code"] for r in agg["reasons"]])

    def test_invalid_candidate_keeps_scheduler_code(self):
        agg = ev.aggregate_cases(self.cases[:7], baseline=self.cases[:7])
        self.assertEqual(agg["label"], "scheduler_failure")
        self.assertEqual(agg["score"], 1_001_000.0)
        self.assertFalse(agg["baseline"]["valid"])
        self.assertIn("baseline_invalid", [r["code"] for r in agg["reasons"]])


class ParetoAndInference(unittest.TestCase):
    def test_dominance_strictness(self):
        a = agg_row("a", 100.0, 0.10, 0.10, 0.10)
        b = agg_row("b", 110.0, 0.10, 0.10, 0.10)
        self.assertTrue(ev.pareto_dominance(a, b))
        self.assertFalse(ev.pareto_dominance(b, a))
        self.assertFalse(ev.pareto_dominance(a, dict(a)))

    def test_front_keeps_tradeoff(self):
        rows = [agg_row("a", 100.0, 0.10, 0.10, 0.10), agg_row("b", 110.0, 0.10, 0.10, 0.10),
                agg_row("c", 90.0, 0.20, 0.20, 0.20), agg_row("bad", 1.0, None, 1.0, 1.0, False)]
        front = ev.pareto_front(rows)
        self.assertEqual(sorted(front["front"]), ["a", "c"])
        self.assertEqual(front["dominated"], {"b": ["a"]})
        self.assertEqual([e["id"] for e in front["excluded"]], ["bad"])
        self.assertEqual(front["objectives"], list(ev.PARETO_KEYS))

    def test_paired_ci(self):
        best = {"c0": 0.9, "c1": 0.8, "c2": 0.85, "c3": 0.7}
        base = {"c0": 1.0, "c1": 1.0, "c2": 1.0, "c3": 1.0}
        ci = ev.paired_ci(best, base)
        self.assertEqual(ci["n"], 4)
        self.assertLess(ci["ci_high"], 0.0)
        self.assertTrue(ci["improved"])
        flat = ev.paired_ci([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
        self.assertFalse(flat["improved"])
        with self.assertRaises(ValueError):
            ev.paired_ci([1.0], [2.0])

    def test_optimality_never_global(self):
        o = ev.optimality_assessment("smooth pace profiles", {"a": [0.0, 5.0]}, 12, "x", [],
                                     comparisons=[{"improved": False}, {"improved": False}])
        self.assertFalse(o["global_optimality_certificate"])
        self.assertTrue(o["reason"])
        self.assertTrue(o["no_improvement_in_tested_neighbourhood"])
        self.assertIsNone(ev.optimality_assessment("c", {}, 0, "n", [])[
            "no_improvement_in_tested_neighbourhood"])


class Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = {}

    def addSuccess(self, test):
        super().addSuccess(test)
        self.records[test.id()] = {"test": test.id(), "status": "pass"}

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records[test.id()] = {"test": test.id(), "status": "fail",
                                   "detail": self._exc_info_to_string(err, test)}

    def addError(self, test, err):
        super().addError(test, err)
        self.records[test.id()] = {"test": test.id(), "status": "error",
                                   "detail": self._exc_info_to_string(err, test)}

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.records[test.id()] = {"test": test.id(), "status": "skipped", "detail": reason}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2, resultclass=Recorder).run(suite)
    records = sorted(result.records.values(), key=lambda r: r["test"])
    payload = {"schema": "evaluation-tests/1",
               "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "command": "python3 test_evaluate.py",
               "python": platform.python_version(), "numpy": np.__version__,
               "files": {"evaluate.py": _sha256(Path(__file__).with_name("evaluate.py")),
                         "test_evaluate.py": _sha256(Path(__file__))},
               "summary": {"tests": result.testsRun, "failures": len(result.failures),
                           "errors": len(result.errors), "skipped": len(result.skipped),
                           "ok": result.wasSuccessful()},
               "tests": records}
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"\n{result.testsRun} tests, {len(result.failures)} failures, "
          f"{len(result.errors)} errors -> {OUT}")
    return 0 if result.wasSuccessful() else 1


def _iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


if __name__ == "__main__":
    sys.exit(main())
