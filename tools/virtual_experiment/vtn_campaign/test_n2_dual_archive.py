"""Verify receipt compatibility across both Mac mini volumes."""

import shutil
from unittest import TestCase
from unittest.mock import Mock, patch

from tools.virtual_experiment.vtn_campaign import n1, n2_offload as offload, post_n1, post_select, test_n2_offload
from tools.virtual_experiment.vtn_campaign.n2_archive_paths import MAC_BASES
from tools.virtual_experiment.vtn_v3 import run


class DualReceiptTests(TestCase):
    def setUp(self):
        self.example = test_n2_offload.N2OffloadTests()
        self.addCleanup(self.example.doCleanups)
        self.example.setUp()
        self.root = self.example.root

    def test_both_volumes_preserve_restart_and_n3(self):
        example = self.example
        jobs = example.jobs.copy()
        for job in example.jobs:
            second_id = job["run_id"].replace("-6301-", "-6302-")
            shutil.copytree(self.root / "runs" / job["run_id"], self.root / "runs" / second_id)
            jobs.append(dict(job, seed=6302, run_id=second_id))
        groups = run.blocks(jobs)
        series_path = self.root / "series-manifest.json"
        series = dict(run.read_json(series_path), jobs=jobs, intended_blocks={k: len(v) for k, v in groups.items()})
        run.pilot.json_file(series_path, series)
        identity = run.digest(series_path)
        summaries = {}
        for job in jobs:
            name = job["run_id"]
            path = self.root / "runs" / name / "summary.json"
            summary = dict(run.read_json(path), run_id=name, series_manifest_sha256=identity,
                           config_hash=run.digest_value({"series_hash": identity, "job": job}))
            run.pilot.json_file(path, summary)
            summaries[name] = summary
        n1.publish(self.root, groups, summaries)
        status_path = self.root / "status.json"
        run.pilot.json_file(status_path, dict(run.read_json(status_path), manifest_sha256=identity,
                            total=len(jobs), completed=len(jobs), published_complete_blocks=list(groups)))
        before = post_n1.complete_series(self.root)
        selected = post_select.selection_evidence(example.laws, before[2], 1)
        reader = offload.archive_reader(self.root, run.checked_result)

        for block, base in zip(groups, MAC_BASES, strict=True):
            manifest = offload.inventory(self.root, block)
            spool = self.receipt(manifest, offload.SPOOL_ROOT)
            destination = self.receipt(manifest, base)
            offload.release(self.root, manifest, spool)
            self.assertTrue(offload.release(self.root, manifest, destination)["promoted"])
            self.assertEqual(offload.location(self.root, block)["receipt"], destination)
            with self.assertRaisesRegex(ValueError, "Прежняя квитанция"):
                offload.release(self.root, manifest, spool)
            other = MAC_BASES[1] if base == MAC_BASES[0] else MAC_BASES[0]
            with self.assertRaisesRegex(ValueError, "Прежняя квитанция"):
                offload.release(self.root, manifest, self.receipt(manifest, other))
        self.assertEqual(offload.catalog(self.root)["home_archived"], list(groups))
        self.assertEqual(offload.catalog(self.root)["spooled"], [])

        with patch.object(run, "checked_result", reader):
            actual = post_n1.complete_series(self.root)
            self.assertEqual(actual, before)
            self.assertEqual(post_select.selection_evidence(example.laws, actual[2], 1), selected)
            execute = Mock(side_effect=AssertionError("archived jobs must not run again"))
            self.assertEqual(run.run_queue(self.root, jobs, {}, "synthetic", 129600, identity,
                                           1, 1, execute=execute, publish=n1.publish), 0)
            execute.assert_not_called()

    def test_internal_receipt_requires_exact_pinned_path(self):
        manifest = offload.inventory(self.root, self.example.block)
        internal = MAC_BASES[1]
        receipt = self.receipt(manifest, internal)
        for path in (internal / self.example.block,
                     internal / ("0" * 64) / self.example.block,
                     internal.with_name(internal.name + "-other") / self.example.sha / self.example.block):
            with self.assertRaisesRegex(ValueError, "Необычный путь"):
                offload.release(self.root, manifest, dict(receipt, archive=str(path)))
            self.assertIsNone(offload.location(self.root, self.example.block)["receipt"])
            self.assertTrue((self.example.first / "observations.npz").is_file())
        offload.check_receipt(receipt, manifest)

    @staticmethod
    def receipt(manifest, base):
        return dict(manifest_sha256=offload.manifest_digest(manifest),
                    archive=str(base / manifest["series_sha256"] / manifest["block"]))


class MacVolumeTests(TestCase):
    def test_selection_keeps_staging_respects_reserve_and_rejects_duplicates(self):
        from tools.virtual_experiment.vtn_campaign import transfer_n2
        from tools.virtual_experiment.vtn_campaign.n2_archive_paths import RESERVE_BYTES

        a, b = map(str, MAC_BASES)
        manifest = {"block": "fixture", "files": {"science.npz": [1024, "a" * 64]}}
        states = {a: {"free": RESERVE_BYTES + 1024, "present": False},
                  b: {"free": RESERVE_BYTES + 20000, "present": False}}
        self.assertEqual(transfer_n2.choose_volume(manifest, states), b)
        states[a]["present"] = True
        self.assertEqual(transfer_n2.choose_volume(manifest, states), a)
        states[b]["present"] = True
        with self.assertRaises(ValueError):
            transfer_n2.choose_volume(manifest, states)
        states[b].update(present=False, free=RESERVE_BYTES)
        states[a].update(present=False, free=RESERVE_BYTES)
        with self.assertRaises(RuntimeError):
            transfer_n2.choose_volume(manifest, states)

    def test_receiver_refuses_replaced_volume_and_symlink(self):
        import plistlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.virtual_experiment.vtn_campaign.n2_archive_paths import VOLUME_CHECK

        scope = {}
        exec(VOLUME_CHECK, scope)
        with TemporaryDirectory() as tmp:
            anchor = Path(tmp).resolve()
            base = anchor / "archive"
            base.mkdir()
            scope["VOLUMES"] = {str(base): (str(anchor), "pinned")}
            with patch("subprocess.check_output", return_value=plistlib.dumps({"VolumeUUID": "pinned"})):
                with self.assertRaisesRegex(ValueError, "not mounted"):
                    scope["checked_volume"](base, base / "new")
            info = {"MountPoint": str(anchor), "VolumeUUID": "wrong"}
            with patch("subprocess.check_output", return_value=plistlib.dumps(info)):
                with self.assertRaisesRegex(ValueError, "UUID"):
                    scope["checked_volume"](base, base / "new")
            info["VolumeUUID"] = "pinned"
            with patch("subprocess.check_output", return_value=plistlib.dumps(info)):
                self.assertGreater(scope["checked_volume"](base, base / "new"), 0)
                (base / "link").symlink_to(anchor)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    scope["checked_volume"](base, base / "link")
