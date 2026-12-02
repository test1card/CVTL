"""Cross-check campaign dimensions and freeze/holdout ordering without long simulations."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tools.virtual_experiment.vtn_campaign import post_n1 as post
from tools.virtual_experiment.vtn_v3.test_dynamics import CALIBRATION, NOMINAL


class CampaignTests(TestCase):
    def test_dispatcher_records_horizon_and_archives_actual_solver_settings(self):
        self.assertEqual(post.HORIZON_S, post.post_models.HORIZON_S)
        with TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "runs").mkdir()
            job = dict(run_id="short-qualification", law={"law_id": "F"},
                       scenario_private=NOMINAL, seed=6301, refined=True, plot=False)
            summary = post.execute(root, CALIBRATION, "calibration", job, 40., "series")
            snapshot = post.run.read_json(root / "runs" / job["run_id"] / "config.snapshot.json")
            self.assertEqual(snapshot["numerics"], summary["numerics"])
            self.assertEqual(snapshot["numerics"]["max_step_s"], .5)

    def test_exact_stage_counts_and_unambiguous_groups(self):
        for phase, width, ph, count in (("N2", 72, 64, 36864), ("N3", 136, 32, 34816),
                                        ("DOBS", 16, 4, 640), ("DSTRUCT", 16, 4, 640),
                                        ("HOLDOUT", 16, 64, 16384)):
            with self.subTest(phase=phase):
                rows = [{"scenario_id": f"p{i}"} for i in range(ph)]
                laws = [{"law_id": f"law{i}", "energy_300_to_4_j": 10000, "fraction_cold": .1}
                        for i in range(width)]
                jobs = post.jobs_for(phase, laws, rows)
                self.assertEqual(len(jobs), count)
                self.assertEqual({len(group) for group in post.run.blocks(jobs).values()}, {width})
                quals = post.qualification_jobs(jobs, phase)
                self.assertEqual(len(quals), 2 * (2 if phase in ("N2", "N3", "HOLDOUT") else 5))
                self.assertEqual(len({j["run_id"] for j in quals}), len(quals))

    def test_holdout_never_opens_when_training_is_incomplete(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            args = SimpleNamespace(output=root, m1_audit=root/"m1", screen=root/"screen",
                                   replacements=root/"rate", holdout=root/"private")
            cfg = {"identity": {}, "controls": []}
            with patch.object(post, "compatibility", return_value="m1"), \
                 patch.object(post, "wait_input"), \
                 patch.object(post, "training", side_effect=ValueError("incomplete training")), \
                 patch.object(post, "split_rows") as reader:
                with self.assertRaisesRegex(ValueError, "incomplete training"):
                    post.ready_queue(args, {}, cfg, [], "functional")
            reader.assert_not_called()
            self.assertFalse((root/"HOLDOUT-release.json").exists())
            self.assertEqual(post.run.read_json(root/"campaign-status.json")["phase"], "N1")
            self.assertEqual(len(post.run.read_json(root/"queue.json")["stages"]), 6)
            self.assertEqual(post.run.read_json(root/"queue.json")["horizon_s"], 129600)

    def test_freeze_is_immutable(self):
        with TemporaryDirectory() as raw:
            freeze = Path(raw) / "freeze.json"
            first = post.atomic_record(freeze, {"law": "first"})
            self.assertEqual(post.atomic_record(freeze, {"law": "first"}), first)
            with self.assertRaises(ValueError):
                post.atomic_record(freeze, {"law": "second"})

    def test_full_dispatch_order_freezes_before_reading_holdout(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            args = SimpleNamespace(output=root, m1_audit=root/"m1", screen=root/"screen",
                                   replacements=root/"rate", n2=root/"n2", n3=root/"n3",
                                   holdout=root/"private")
            cfg = {"identity": {}, "controls": []}
            order = []

            def freeze(path, *unused):
                return [], post.atomic_record(path, {"frozen": path.name})

            def read_shard(path, phase, digest):
                if phase == "HOLDOUT":
                    self.assertTrue((root / "HOLDOUT-release.json").is_file())
                    self.assertTrue((root / "finalists.json").is_file())
                    self.assertTrue((root / "numeric-selection.json").is_file())
                return []

            def run_phase(_, phase, *unused):
                order.append(phase)
                return root / phase

            def numeric(*unused):
                post.atomic_record(root / "numeric-selection.json", {"train": "N3"})
                return [{"run_id": "test"}]

            with patch.object(post, "compatibility", return_value="m1"), \
                 patch.object(post, "wait_input"), \
                 patch.object(post, "training", return_value=({}, [], set())), \
                 patch.object(post, "freeze_select", side_effect=freeze) as selector, \
                 patch.object(post, "split_rows", side_effect=read_shard), \
                 patch.object(post, "full_phase", side_effect=run_phase), \
                 patch.object(post, "complete_series", return_value=("data", {}, [])), \
                 patch.object(post.post_select, "neighbors", return_value=[]), \
                 patch.object(post, "numeric_design", side_effect=numeric), \
                 patch.object(post, "materialized_series", return_value="num") as final, \
                 patch.object(post, "numeric_report", return_value={"passed": True, "pairs": []}):
                # The mock phase only needs its predecessor's stable manifest receipt.
                (root/"DOBS").mkdir()
                post.atomic_record(root/"DOBS"/"series-manifest.json", {"phase": "DOBS"})
                (root/"NUMERIC").mkdir()
                post.ready_queue(args, {}, cfg, [], "functional")
            self.assertEqual(order, list(post.PHASES[:-1]))
            self.assertEqual(selector.call_count, 3)
            self.assertEqual(final.call_args.args[1], "NUMERIC")
            self.assertEqual(post.run.read_json(root/"campaign-status.json")["state"], "finished")
