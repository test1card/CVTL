"""Independent checks for the frozen training selector and N3 geometry."""

import math
import unittest

from tools.virtual_experiment.vtn_campaign import laws, post_select


def functional(name, **overrides):
    return {"law_id": name, "tail_policy": "natural", "gain_interp": "linear_logG_log_observed_T2",
            "energy_300_to_4_j": 50_000., "fraction_warm": .5, "fraction_mid": .3,
            "fraction_cold": .2, **dict.fromkeys(laws.GAIN_FIELDS, 10.), **overrides}


def record(law, physics_id="N", model="M0", seed=6201, *, missing=1., error=.1,
           reached=True, gaps=None, **overrides):
    gaps = [[300., 300.-missing]] if gaps is None else gaps
    return {"law_id": law["law_id"], "physics_id": physics_id, "model": model, "seed": seed,
            "target4_reached": reached, "metric_12s": {"missing_temperature_intervals_k": gaps},
            "selection_metrics": {"missing_k": missing, "cold_missing_k": 0., "mae_w": error,
                                  "cold_mae_w": error, "span_p95_k": .3, "first_4k_s": 1600.,
                                  "heater_energy_j": 370., **overrides}}


class Selection(unittest.TestCase):
    def test_equal_vectors_and_aliases_use_hash_then_id_not_arrival_order(self):
        a = functional("F001")
        b = functional("F002", energy_300_to_4_j=60_000.)
        c = {**a, "law_id": "F003", "energy_300_to_4_j": "50000", "parent_law_id": "prior"}
        records = [record(law) for law in (a, b, c)]
        expected = sorted([a, b], key=post_select.behavioral_hash)
        one = post_select.selection_evidence([a, b, c], records, 2)
        two = post_select.selection_evidence([c, b, a], records[::-1], 2)
        self.assertEqual(one, two)
        self.assertEqual(one["laws"], expected)
        self.assertTrue(all(r["crowding_distance"] == 0. for r in one["ranking"]))

    def test_crowding_prefers_extent_on_pareto_tradeoff(self):
        a, b, c = (functional(f"F00{i}", energy_300_to_4_j=i*40_000.) for i in (1, 2, 3))
        records = [record(a, error=.4, heater_energy_j=20.),
                   record(b, error=.3, heater_energy_j=50.),
                   record(c, error=.2, heater_energy_j=100.)]
        evidence = post_select.selection_evidence([a, b, c], records, 2)
        self.assertEqual(set(evidence["law_ids"]), {"F001", "F003"})
        self.assertTrue(all(row["front"] == 1 for row in evidence["ranking"]))
        self.assertTrue(all(row["crowding_boundary"] for row in evidence["ranking"][:2]))
        self.assertFalse(evidence["ranking"][2]["crowding_boundary"])

    def test_rank_complete_then_missing_length_no_null_reward(self):
        a, b, c, d = (functional(f"F00{i}", energy_300_to_4_j=i*40_000.) for i in (1, 2, 3, 4))
        records = [record(a, missing=8., error=.5),
                   record(b, missing=2., error=None, reached=False, gaps=[[6., 4.]]),
                   record(c, missing=2., error=.1, gaps=[[260., 258.]]),
                   record(d, missing=4., error=.01, reached=False, gaps=[[8., 4.]])]
        evidence = post_select.selection_evidence([a, b, c, d], records, 4)
        self.assertEqual(evidence["law_ids"], ["F001", "F003", "F002", "F004"])
        good, nongap, null, _ = evidence["ranking"]
        self.assertTrue(good["complete"])
        self.assertEqual(good["startup_missing_k"], 8.)
        self.assertFalse(nongap["complete"])
        self.assertIsNone(null["vector"]["mae_w"])
        self.assertIsNone(null["vector"]["first_4k_s"])

    def test_worst_physics_model_after_seed_median(self):
        a = functional("F001")
        observations = [record(a, physics, model, seed, error=error)
                        for physics, model, values in (("N", "M0", [.5, .5, 10.]),
                                                       ("N", "M1", [1., 2., 3.]),
                                                       ("J04", "M0", [4., 1., 3.]))
                        for seed, error in enumerate(values, 6201)]
        row = post_select.selection_evidence([a], observations, 1)["ranking"][0]
        self.assertEqual(row["vector"]["mae_w"], 3.)
        self.assertEqual(row["seed_maximum"]["mae_w"], 10.)
        observations[-1]["selection_metrics"]["mae_w"] = None
        row = post_select.selection_evidence([a], observations, 1)["ranking"][0]
        self.assertIsNone(row["vector"]["mae_w"])
        self.assertEqual(row["seed_maximum"]["mae_w"], 10.)
        self.assertEqual(row["defined_records"]["mae_w"], 8)

    def test_requires_complete_cohorts_and_functional_only(self):
        a, b = functional("F001"), functional("F002", energy_300_to_4_j=75_000.)
        f = {"law_id": "F"}
        expected = [("N", "M0", 6201), ("J04", "M1", 6202)]
        records = [record(a, *expected[0]), record(b, *expected[0])]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            post_select.select([a, b, f], records, 2, expected=expected)
        with self.assertRaisesRegex(ValueError, "Duplicate expected"):
            post_select.select([a, b, f], records, 2, expected=[*expected, expected[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate training cohort"):
            post_select.select([a, b], [*records, records[0]], 2)
        records.extend([record(a, *expected[1]), record(b, *expected[1])])
        records.append({"law_id": "F"})
        self.assertEqual(len(post_select.select([a, b, f], records, 3, expected=expected)), 2)


class Neighbors(unittest.TestCase):
    def test_eight_neighbors_use_one_axis_and_preserve_fraction_ratio(self):
        base = functional("F012")
        neighbors = {row["law_id"]: row for row in post_select.neighbors([base])}
        self.assertEqual(len(neighbors), 8)
        self.assertEqual({row["parent_law_id"] for row in neighbors.values()}, {"F012"})
        self.assertAlmostEqual(neighbors["F012-E-up"]["energy_300_to_4_j"], 50_000.*math.sqrt(2.))
        self.assertAlmostEqual(neighbors["F012-G20-down"]["G293_at_T2_20K_w_k"], 10./math.sqrt(2.))
        self.assertAlmostEqual(neighbors["F012-G6-up"]["G293_at_T2_6K_w_k"], 10.*math.sqrt(2.))
        cold = neighbors["F012-C-up"]
        self.assertAlmostEqual(cold["fraction_cold"] / (1.-cold["fraction_cold"]), .25*math.sqrt(2.))
        self.assertAlmostEqual(cold["fraction_warm"] / cold["fraction_mid"], .5/.3)
        self.assertAlmostEqual(sum(cold[f"fraction_{key}"] for key in ("warm", "mid", "cold")), 1.)
        self.assertTrue(all(laws.resolve_law(row).active for row in neighbors.values()))

    def test_zero_cold_step_and_clipped_noops_are_deduplicated(self):
        parent = functional("F012", energy_300_to_4_j=1e4, fraction_warm=.7, fraction_mid=.3,
                            fraction_cold=0., G293_at_T2_20K_w_k=100., G293_at_T2_6K_w_k=.05)
        alias = {**parent, "law_id": "F013"}
        first = post_select.neighbors([parent, alias])
        second = post_select.neighbors([alias, parent])
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual([row["fraction_cold"] for row in first if "-C-" in row["law_id"]], [.01])
        self.assertEqual(len({post_select.behavioral_hash(row) for row in first}), 4)
        self.assertNotIn(post_select.behavioral_hash(parent), {post_select.behavioral_hash(row) for row in first})


if __name__ == "__main__":
    unittest.main()
