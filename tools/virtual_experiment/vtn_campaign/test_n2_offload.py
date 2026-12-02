import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools.virtual_experiment.vtn_campaign import n1, n2_offload as offload, post_n1, post_select
from tools.virtual_experiment.vtn_campaign.test_post_select import functional, record
from tools.virtual_experiment.vtn_v3 import run


class N2OffloadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name).resolve()
        self.root = self.parent / "N2"
        (self.root / "runs").mkdir(parents=True)
        self.laws = [functional("F001"), functional("F002", energy_300_to_4_j=60_000.)]
        self.jobs = [{"run_id": f"N-M0-6301-{law['law_id']}",
                      "scenario_private": {"scenario_id": "N-M0", "physics_id": "N", "model": "M0"},
                      "law": law, "seed": 6301} for law in self.laws]
        self.groups = run.blocks(self.jobs)
        self.block, = self.groups
        series = dict(schema=post_n1.SCHEMA, stage="N2", profile="test_only", hardware_enabled=False,
                      intended_blocks={self.block: 2}, jobs=self.jobs, qualification_sha256="canary")
        self.sha = run.lock_manifest(self.root, series)
        self.first = self.root / "runs" / self.jobs[0]["run_id"]
        results = {}
        for idx, job in enumerate(self.jobs):
            name = job["run_id"]
            path = self.root / "runs" / name
            path.mkdir()
            payload = {"observations.npz": b"signals", "commands.npz": b"commands",
                       "truth-private/states.npz": b"truth", "derived/estimate-seal.json": b"seal"}
            for filename, blob in payload.items():
                dest = path / filename
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(blob)
            checksums = {filename: run.digest(path / filename) for filename in payload}
            metrics = record(job["law"], model="M0", seed=6301, error=.2 - .05 * idx)
            summary = dict(run_id=name, series_manifest_sha256=self.sha, config_hash=self.identity(job),
                           law_id=job["law"]["law_id"], terminal_reason=("steady", "horizon")[idx],
                           target4_reached=True, stop_time_s=129600 if idx else 6000,
                           files_sha256=checksums, checkpoint={"time_s": 129600 if idx else 6000},
                           crossings_s={"4": 1600.}, metrics={"12": metrics["metric_12s"]},
                           selection_metrics=metrics["selection_metrics"])
            run.pilot.json_file(path / "summary.json", summary)
            (path / "checksums.sha256").write_text(
                "".join(f"{value}  {key}\n" for key, value in sorted(checksums.items())))
            results[name] = summary
        n1.publish(self.root, self.groups, results)
        self.write_status([self.block])

    def write_status(self, blocks):
        run.pilot.json_file(self.root / "status.json", {
            "manifest_sha256": self.sha, "published_complete_blocks": blocks,
            "total": 2, "completed": 2, "state": "finished", "failed": {},
        })

    def identity(self, job):
        return run.digest_value({"series_hash": self.sha, "job": job})

    def receipt(self, manifest):
        return {"manifest_sha256": offload.manifest_digest(manifest),
                "archive": "/Volumes/HomeData/CVTL/N2/" + self.block}

    def test_n3_and_restart_acceptance_and_exact_restoration(self):
        before = post_n1.complete_series(self.root)
        choice_before = post_select.selection_evidence(self.laws, before[2], 1)
        archive = self.parent / "backup"
        shutil.copytree(self.root, archive)
        manifest = offload.inventory(self.root, self.block)
        receipt = self.receipt(manifest)
        original = run.checked_result
        result = offload.release(self.root, manifest, receipt)
        self.assertEqual(result["files_removed"], 8)
        self.assertEqual(offload.inventory(self.root, self.block), manifest)
        self.assertEqual(offload.catalog(self.root)["released"], [self.block])
        self.assertEqual(offload.read_check(self.root, self.block), {"block": self.block, "runs": 2})
        self.assertEqual(offload.release(self.root, manifest, receipt)["files_removed"], 0)
        with self.assertRaises(FileNotFoundError):
            original(self.first, self.identity(self.jobs[0]))
        with patch.object(run, "checked_result", offload.archive_reader(self.root, original)):
            after = post_n1.complete_series(self.root)
            self.assertEqual(before, after)
            self.assertEqual(choice_before, post_select.selection_evidence(self.laws, after[2], 1))
            execute = Mock(side_effect=AssertionError("offloaded runs must not be rescheduled"))
            self.assertEqual(run.run_queue(self.root, self.jobs, {}, "synthetic", 129600, self.sha,
                                           1, 1, execute=execute, publish=n1.publish), 0)
            execute.assert_not_called()
        for name, value in manifest["files"].items():
            original_path = archive / name
            self.assertEqual(offload.file_record(original_path), value)
            if not (self.root / name).exists():
                shutil.copyfile(original_path, self.root / name)
        self.assertEqual(post_n1.complete_series(self.root), before)

    def test_complete_block_and_valid_receipt_required(self):
        manifest = offload.inventory(self.root, self.block)
        receipt = self.receipt(manifest)
        target = self.first / "observations.npz"
        self.write_status([])
        with self.assertRaisesRegex(ValueError, "не опубликован"):
            offload.release(self.root, manifest, receipt)
        self.write_status([self.block])
        with self.assertRaisesRegex(ValueError, "Хэш квитанции"):
            offload.release(self.root, manifest, {**receipt, "manifest_sha256": "bad"})
        with self.assertRaisesRegex(ValueError, "Необычный путь"):
            offload.release(self.root, manifest, {**receipt, "archive": "/tmp/" + self.block})
        self.assertTrue(target.is_file())
        self.assertFalse(offload.receipt_path(self.root, self.block).exists())

    def test_mutation_or_missing_file_cannot_be_excused_without_receipt(self):
        manifest = offload.inventory(self.root, self.block)
        target = self.first / "observations.npz"
        target.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Файл N2 изменился"):
            offload.release(self.root, manifest, self.receipt(manifest))
        self.assertTrue(target.is_file())
        target.unlink()
        reader = offload.archive_reader(self.root, run.checked_result)
        with self.assertRaises(FileNotFoundError):
            reader(self.first, self.identity(self.jobs[0]))
        shutil.rmtree(self.first)
        with self.assertRaisesRegex(ValueError, "без квитанции"):
            reader(self.first, self.identity(self.jobs[0]))

    def test_partial_cleanup_restarts_and_archive_reader_rejects_changes(self):
        manifest = offload.inventory(self.root, self.block)
        receipt = self.receipt(manifest)
        target = self.first / "observations.npz"
        unlink = Path.unlink
        def interrupt(path, *args, **kwargs):
            if path == target:
                raise OSError("interrupted after durable receipt")
            return unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                offload.release(self.root, manifest, receipt)
        self.assertTrue(offload.receipt_path(self.root, self.block).is_file())
        self.assertTrue(target.is_file())
        self.assertGreater(offload.release(self.root, manifest, receipt)["files_removed"], 0)
        reader = offload.archive_reader(self.root, run.checked_result)
        reader(self.first, self.identity(self.jobs[0]))
        target.write_bytes(b"corrupt restore")
        with self.assertRaisesRegex(ValueError, "Файл N2 изменился"):
            reader(self.first, self.identity(self.jobs[0]))
        target.unlink()
        summary = self.first / "summary.json"
        data = run.read_json(summary)
        run.pilot.json_file(summary, {**data, "checkpoint": {"time_s": -1}})
        with self.assertRaisesRegex(ValueError, "Файл N2 изменился"):
            reader(self.first, self.identity(self.jobs[0]))

    def test_block_row_or_file_inventory_cannot_be_changed(self):
        manifest = offload.inventory(self.root, self.block)
        target = self.first / "extra.npz"
        target.write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "неожиданный файл"):
            offload.release(self.root, manifest, self.receipt(manifest))
        target.unlink()
        block = self.root / "blocks" / f"{self.block}.json"
        rows = run.read_json(block)
        rows["summaries"][0]["stop_time_s"] += 1
        block.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "сводки прогона"):
            offload.release(self.root, manifest, self.receipt(manifest))

    def test_tampered_receipt_invalidates_cached_reader(self):
        manifest = offload.inventory(self.root, self.block)
        offload.release(self.root, manifest, self.receipt(manifest))
        reader = offload.archive_reader(self.root, run.checked_result)
        self.assertTrue(reader(self.first, self.identity(self.jobs[0])))
        path = offload.receipt_path(self.root, self.block)
        packet = run.read_json(path)
        packet["manifest"]["files"].pop(next(iter(packet["manifest"]["files"])))
        same_timestamp = path.stat().st_mtime_ns
        path.write_text(json.dumps(packet))
        os.utime(path, ns=(same_timestamp, same_timestamp))
        with self.assertRaisesRegex(ValueError, "Хэш квитанции"):
            reader(self.first, self.identity(self.jobs[0]))
