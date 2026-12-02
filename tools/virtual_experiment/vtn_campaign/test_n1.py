"""N1 stage order and trajectory metrics, independent of the server."""

from pathlib import Path
from unittest import TestCase

import numpy as np

from tools.virtual_experiment.vtn_campaign import laws, n1


class N1Tests(TestCase):
    def test_full_n1_uses_complete_nominal_first_cohorts(self):
        controls = laws.build_laws({"law_id": f"F{i:03d}"} for i in range(256))
        cases = {key: {"scenario_id": key} for key in (*(f"S{i}" for i in range(14)), "N")}
        jobs = n1.make_jobs(cases, controls, "n1")
        self.assertEqual(len(jobs), 8640)
        self.assertEqual({len(value) for value in n1.run.blocks(jobs).values()}, {288})
        self.assertEqual({x["scenario_private"]["scenario_id"] for x in jobs[:576]}, {"N"})
        self.assertEqual({x["seed"] for x in jobs[:288]}, {6201})
        self.assertEqual({x["seed"] for x in jobs[288:576]}, {6202})
        self.assertEqual(len(n1.make_jobs(cases, controls, "preflight")), 2 * len(n1.CANARIES))

    def test_selection_weights_clip_and_never_bridge_missing_rows(self):
        ticks = np.array([30] * 7)
        estimated = {"duration_tick": ticks, "stage2_observed_max_k": np.arange(7.),
                     "stage2_observed_min_k": np.zeros(7)}
        compared = {"stage2_true_mean_k": np.array([295., 200., 120., 80., 50., 10., 4.]),
                    "error_Q2_w": np.array([1., 2., np.nan, 9., 4., 5., 6.])}
        summary = {"crossings_s": {"4": None}, "energy_counters_j": {"heater_energy_j": 13.}}
        row = n1.metrics_for_selection(estimated, compared, summary)
        self.assertAlmostEqual(row["missing_k"], 125.)
        self.assertAlmostEqual(row["cold_missing_k"], 0.)
        self.assertAlmostEqual(row["cold_mae_w"], (40. * 5. + 6. * 6.) / 46.)
        self.assertEqual(row["span_p95_k"], 5.)
        self.assertIsNone(row["first_4k_s"])
