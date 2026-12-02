"""Check publication and exact allocation without running the weekend matrix."""

from pathlib import Path
from collections import namedtuple
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.virtual_experiment.vtn_v3 import run


class QueueTests(TestCase):
    def test_disk_gate_allows_all_jobs_when_storage_is_available(self):
        usage = namedtuple("usage", "free")
        with patch.object(run.shutil, "disk_usage", return_value=usage(run.DISK_RESERVE + 110 * run.GIB)):
            self.assertEqual(run.resource_slots(Path("."), 0, 102, run.GIB), 102)
        with patch.object(run.shutil, "disk_usage", return_value=usage(run.DISK_RESERVE + 4 * run.GIB)):
            self.assertEqual(run.resource_slots(Path("."), 2, 102, run.GIB), 2)
        with patch.object(run.shutil, "disk_usage", return_value=usage(run.DISK_RESERVE)):
            self.assertEqual(run.resource_slots(Path("."), 0, 102, run.GIB), 0)

    def test_nominal_blocks_hold_every_law_for_each_seed(self):
        laws = [{"law_id": f"test-{i}"} for i in range(51)]
        rows = run.make_jobs(laws, {"N": {"scenario_id": "N"}}, "mechanism")
        self.assertEqual(len({r["run_id"] for r in rows}), 102)
        self.assertEqual({key: len(value) for key, value in run.blocks(rows).items()},
                         {"N-6201": 51, "N-6202": 51})
        self.assertTrue(all(row["seed"] == 6201 for row in rows[:51]))

    def test_no_partial_block_and_no_manifest_overwrite(self):
        rows = run.make_jobs([{"law_id": "U1-base"}, {"law_id": "U1-bump", "base_id": "U1"}],
                             {"N": {"scenario_id": "N"}}, "mechanism")
        with TemporaryDirectory() as folder:
            output = Path(folder)
            self.assertEqual(run.publish_blocks(output, run.blocks(rows), {}), [])
            first = rows[0]
            result = {"law_id": first["law"]["law_id"], "run_id": first["run_id"],
                      "refined": False, "seed": first["seed"], "terminal_reason": "horizon"}
            self.assertEqual(run.publish_blocks(output, run.blocks(rows), {first["run_id"]: result}), [])
            self.assertFalse(list((output / "blocks").iterdir()))
            self.assertEqual(run.lock_manifest(output, {"seed": 6201}),
                             run.lock_manifest(output, {"seed": 6201}))
            with self.assertRaises(ValueError):
                run.lock_manifest(output, {"seed": 6202})
            self.assertEqual(run.read_json(output / "series-manifest.json"), {"seed": 6201})

    def test_corrupted_result_is_rejected_instead_of_replaced(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            archived = path / "trajectory"
            archived.write_bytes(b"original")
            run.pilot.json_file(path / "summary.json", {"config_hash": "a",
                                "files_sha256": {"trajectory": run.digest(archived)}})
            self.assertIsNotNone(run.checked_result(path, "a"))
            archived.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                run.checked_result(path, "a")
            self.assertEqual(archived.read_bytes(), b"corrupted")

    def test_pair_uses_only_common_temperature_length(self):
        baseline = ([4., 8.], [6., 10.], [.2, -.3])
        variant = ([5., 7.], [7., 9.], [.1, .1])
        pair = run.paired_overlap(baseline, variant)
        self.assertEqual(pair["overlap_k"], 2.)
        self.assertAlmostEqual(pair["delta_mae_w"], -.15)
        self.assertAlmostEqual(pair["delta_bias_w"], .15)
