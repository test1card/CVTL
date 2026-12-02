"""Check spool receipts against the unchanged N2 restart and ranking path."""

from pathlib import Path
import hashlib
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from tools.virtual_experiment.vtn_campaign import n1, n2_offload as offload, n2_spool, post_n1, post_select
from tools.virtual_experiment.vtn_campaign import test_n2_offload
from tools.virtual_experiment.vtn_v3 import run


class SpoolWriterTests(TestCase):
    def test_publication_retry_syncs_the_directory_before_receipt_and_removes_verified_copy(self):
        payload = b"scientific payload"
        manifest = {"series_sha256": "a" * 64, "block": "N2-fixture",
                    "files": {"runs/fixture/observations.npz": [len(payload), hashlib.sha256(payload).hexdigest()]}}

        def fetch(stage, paths):
            for name in paths:
                child = stage / name
                child.parent.mkdir(parents=True)
                child.write_bytes(payload)

        with TemporaryDirectory() as tmp, patch.object(n2_spool, "RESERVE", 0):
            root = Path(tmp).resolve() / "spool"
            with patch.object(n2_spool, "SPOOL", root):
                final = n2_spool.block_directory(manifest)
                ordinary_sync = n2_spool.sync

                def interrupt(path):
                    if path == final.parent:
                        raise OSError("publication sync failed")
                    ordinary_sync(path)

                with patch.object(n2_spool, "sync", side_effect=interrupt), self.assertRaises(OSError):
                    n2_spool.verified_archive(manifest, fetch)
                self.assertTrue(final.is_dir())
                with patch.object(n2_spool, "sync", wraps=ordinary_sync) as synced:
                    receipt = n2_spool.verified_archive(manifest, Mock(side_effect=AssertionError("recopied")))
                self.assertIn(final.parent, [call.args[0] for call in synced.call_args_list])
                promoted = dict(receipt, archive=f"{n2_spool.MAC_BASES[0]}/{manifest['series_sha256']}/{manifest['block']}")
                n2_spool.remove_spool(manifest, promoted)
                n2_spool.remove_spool(manifest, promoted)
                self.assertFalse(final.exists())


class N2SpoolTests(test_n2_offload.N2OffloadTests):
    def spool_receipt(self, manifest):
        return dict(manifest_sha256=offload.manifest_digest(manifest),
                    archive=str(offload.SPOOL_ROOT / self.sha / self.block))

    def home_receipt(self, manifest):
        return dict(manifest_sha256=offload.manifest_digest(manifest),
                    archive=str(offload.N2_HOMEDATA / self.sha / self.block))

    def test_spool_and_promotion_preserve_restart_and_n3(self):
        manifest = offload.inventory(self.root, self.block)
        initial = offload.location(self.root, self.block)
        self.assertEqual(initial, dict(manifest=manifest, receipt=None))
        expected = post_n1.complete_series(self.root)
        selection = post_select.selection_evidence(self.laws, expected[2], 1)
        saved = self.parent / "verified-copy"
        shutil.copytree(self.root, saved)
        spool_receipt = self.spool_receipt(manifest)
        release = offload.release(self.root, manifest, spool_receipt)
        self.assertEqual(release["files_removed"], 8)
        self.assertEqual(release["receipt"], spool_receipt)
        self.assertFalse(release["promoted"])
        self.assertEqual(offload.catalog(self.root)["spooled"], [self.block])

        reader = offload.archive_reader(self.root, run.checked_result)
        with patch.object(run, "checked_result", reader):
            for receipt in (spool_receipt, self.home_receipt(manifest)):
                ack = offload.release(self.root, manifest, receipt)
                self.assertEqual(ack["promoted"], receipt != spool_receipt)
                self.assertEqual(offload.location(self.root, self.block)["receipt"], receipt)
                actual = post_n1.complete_series(self.root)
                self.assertEqual(expected, actual)
                self.assertEqual(selection, post_select.selection_evidence(self.laws, actual[2], 1))
                execute = Mock(side_effect=AssertionError("verified jobs must not run again"))
                self.assertEqual(run.run_queue(self.root, self.jobs, {}, "synthetic", 129600,
                                               self.sha, 1, 1, execute=execute, publish=n1.publish), 0)
                execute.assert_not_called()

        self.assertEqual(offload.catalog(self.root)["spooled"], [])
        self.assertEqual(offload.catalog(self.root)["home_archived"], [self.block])
        self.assertEqual(offload.catalog(self.root)["released"], [self.block])
        for name, sha_pair in manifest["files"].items():
            self.assertEqual(offload.file_record(saved / name), sha_pair)
            if not (self.root / name).exists():
                shutil.copyfile(saved / name, self.root / name)
        self.assertEqual(post_n1.complete_series(self.root), expected)

    def test_unsupported_location_and_reversed_promotion_fail_closed(self):
        manifest = offload.inventory(self.root, self.block)
        spool_receipt = self.spool_receipt(manifest)
        target = self.first / "observations.npz"
        invalid = (offload.SPOOL_ROOT / ("0" * 64) / self.block,
                   offload.SPOOL_ROOT / self.block,
                   Path("/home/work/.local/share/other") / self.sha / self.block)
        for archive in invalid:
            with self.assertRaisesRegex(ValueError, "Необычный путь"):
                offload.release(self.root, manifest, dict(spool_receipt, archive=str(archive)))
            self.assertTrue(target.is_file())
            self.assertIsNone(offload.location(self.root, self.block)["receipt"])
        offload.release(self.root, manifest, spool_receipt)
        with self.assertRaisesRegex(ValueError, "Прежняя квитанция"):
            offload.release(self.root, manifest, self.receipt(manifest))
        destination = self.home_receipt(manifest)
        offload.release(self.root, manifest, destination)
        with self.assertRaisesRegex(ValueError, "Прежняя квитанция"):
            offload.release(self.root, manifest, spool_receipt)
        self.assertEqual(offload.location(self.root, self.block)["receipt"], destination)

    def test_promotion_fsync_error_requires_a_durable_retry(self):
        manifest = offload.inventory(self.root, self.block)
        spool_receipt = self.spool_receipt(manifest)
        destination = self.home_receipt(manifest)
        offload.release(self.root, manifest, spool_receipt)
        release = offload.release
        sync = offload.fsync_directory
        receipt_dir = self.root / offload.OFFLOAD

        def interrupt_after_replace(path):
            if path == receipt_dir:
                raise OSError("directory sync failed")
            sync(path)

        with patch.object(offload, "fsync_directory", side_effect=interrupt_after_replace):
            with self.assertRaisesRegex(OSError, "directory sync failed"):
                release(self.root, manifest, destination)
        # The publisher has no successful reply, so both copies must be retained.
        # Retry the visible replacement and sync its directory before returning.
        with patch.object(offload, "fsync_directory", wraps=sync) as synced:
            retry = release(self.root, manifest, destination)
        synced.assert_called_once_with(receipt_dir)
        self.assertFalse(retry["promoted"])
        self.assertEqual(retry["receipt"], destination)
        self.assertEqual(retry["files_removed"], 0)
