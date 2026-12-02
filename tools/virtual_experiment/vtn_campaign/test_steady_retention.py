"""Retention checks for a complete synthetic series and its original archives."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from copy import deepcopy
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tools.virtual_experiment.vtn_campaign import steady_retention as retention
from tools.virtual_experiment.vtn_v3 import run, windows
from tools.virtual_experiment.vtn_v3.test_windows import CALIBRATION, journal, reference


WINDOW_DATA = {
    "derived/windows-estimated.npz": b"exact estimated windows",
    "derived/windows-comparison.npz": b"exact comparison windows",
}


class ConsumerGuard(TestCase):
    def test_only_root_protected_session_helpers_can_have_hidden_descriptors(self):
        with TemporaryDirectory() as directory:
            proc = Path(directory)
            entry = proc / "4242"
            (entry / "fd").mkdir(parents=True)
            (entry / "comm").write_text("sshd\n")
            (entry / "cmdline").write_bytes(b"sshd: rrandy@notty\0")
            stat = Path.stat
            iterdir = Path.iterdir

            def stat_with_root_fd(path, *args, **kwargs):
                return SimpleNamespace(st_uid=0) if path == entry / "fd" else stat(path, *args, **kwargs)

            def restricted_iterdir(path):
                if path == entry / "fd":
                    raise PermissionError("descriptor directory is hidden")
                return iterdir(path)

            with (patch.object(retention, "Path", return_value=proc),
                  patch.object(retention.os, "getppid", return_value=1),
                  patch.object(retention.os, "getpid", return_value=9999),
                  patch.object(Path, "stat", stat_with_root_fd),
                  patch.object(Path, "iterdir", restricted_iterdir),
                  patch.object(retention, "report_session_helper") as report):
                root = Path("/closed/results")
                retention.check_consumers(root)
                report.assert_called_once_with(entry.name, "sshd: rrandy@notty")
                (entry / "cmdline").write_bytes(b"sshd: rrandy@internal-sftp\0")
                with self.assertRaises(PermissionError):
                    retention.check_consumers(root)
                (entry / "comm").write_text("(sd-pam)\n")
                (entry / "cmdline").write_bytes(b"(sd-pam)\0")
                retention.check_consumers(root)
                report.assert_called_with(entry.name, "(sd-pam)")
                (entry / "comm").write_text("python3\n")
                with self.assertRaises(PermissionError):
                    retention.check_consumers(root)
                (entry / "cmdline").write_bytes(b"python3\0/closed/results\0")
                with self.assertRaisesRegex(RuntimeError, "активный потребитель"):
                    retention.check_consumers(root)
REPRODUCE = retention.reproduce


def steady_summary():
    return {
        "terminal_reason": "steady",
        "stop_time_s": 800.,
        "final_k": {"stage1": 42., "stage2": 3.9, "fixture": 4., "vtn": 4.1},
        "full_plateau": {
            "begin_s": 200., "end_s": 800., "passed": [True] * 4,
            "slope_k_min": [.001, -.001, .0007, -.0007],
            "range_k": [.010, .008, .007, .009],
            "mean_balance_w": [.005, -.005, .003, -.003],
        },
    }


class Stationarity(TestCase):
    def test_complete_plateau_accepts_inclusive_limits(self):
        self.assertTrue(retention.stationary(steady_summary()))

    def test_incomplete_or_invalid_plateau_does_not_qualify(self):
        cases = (
            {"begin_s": 201.},
            {"begin_s": 199.},
            {"begin_s": 202., "end_s": 802.},
            {"passed": [True] * 3},
            {"passed": [True, True, True, False]},
            {"slope_k_min": [0., 0., 0., -.0011]},
            {"range_k": [0., 0., 0., .0101]},
            {"range_k": [0., 0., 0., -.0001]},
            {"mean_balance_w": [0., 0., 0., -.0051]},
            {"mean_balance_w": [0., 0., 0., float("nan")]},
        )
        for mutation in cases:
            with self.subTest(mutation=mutation):
                summary = steady_summary()
                summary["full_plateau"].update(mutation)
                with self.assertRaises(ValueError):
                    retention.stationary(summary)


class SteadyRetention(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "series"
        self.root.mkdir()
        (self.root / ".lock").touch()
        (self.root / "blocks").mkdir()
        self.calibration = {"profile": "test_only"}
        inputs = self.root.parent / "inputs"
        inputs.mkdir()
        run.pilot.json_file(inputs / "calibration.json", self.calibration)
        self.source_hash = run.digest(inputs / "calibration.json")
        self.jobs = [
            {"run_id": f"N-6201-{law}-base", "law": {"law_id": law},
             "scenario_private": {"scenario_id": "N"}, "seed": 6201, "refined": False}
            for law in ("steady", "horizon")
        ]
        self.manifest = {
            "schema": "cvtl-vtn-v3-first-horizon", "stage": "mechanism",
            "profile": "test_only", "hardware_enabled": False, "horizon_s": 43200,
            "identity": {"inputs": {"calibration.json": self.source_hash}},
            "intended_blocks": {"N-6201": len(self.jobs)}, "jobs": self.jobs,
        }
        self.series_hash = run.lock_manifest(self.root, self.manifest)
        self.status = {
            "state": "finished", "manifest_sha256": self.series_hash,
            "total": len(self.jobs), "completed": len(self.jobs),
            "queued": 0, "active": 0, "failed": {}, "published_complete_blocks": ["N-6201"],
        }
        self.write_status()
        self.block = {
            "block": "N-6201", "count": len(self.jobs), "complete": True,
            "runs": [job["run_id"] for job in self.jobs], "paired": [],
        }
        self.write_block()
        self.steady_path, self.horizon_path = [self.archive(job) for job in self.jobs]
        self.receipt = self.steady_path / "steady-retention.json"
        self.start_patch(patch.dict(retention.TARGETS, {self.root: (self.series_hash, len(self.jobs))}))
        self.consumers = self.start_patch(patch.object(retention, "check_consumers"))
        self.start_patch(patch.object(retention, "validated_calibration", return_value=self.calibration))
        self.reproduce = self.start_patch(patch.object(retention, "reproduce", return_value=WINDOW_DATA))

    def start_patch(self, patcher):
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def write_status(self):
        run.pilot.json_file(self.root / "status.json", self.status)

    def write_block(self):
        run.pilot.json_file(self.root / "blocks" / "N-6201.json", self.block)

    def archive(self, job):
        run_id = job["run_id"]
        path = self.root / "runs" / run_id
        (path / "derived").mkdir(parents=True)
        (path / "truth-private").mkdir()
        for name, payload in {
            **WINDOW_DATA,
            "observations.npz": b"original observations",
            "commands.npz": b"original commands and checkpoint",
            "truth-private/states.npz": b"original states and checkpoint",
            "events.ndjson": b"original events",
            "q2.png": b"original graph",
        }.items():
            (path / name).write_bytes(payload)
        summary = steady_summary()
        summary.update(run_id=run_id, series_manifest_sha256=self.series_hash,
                       config_hash=run.digest_value({"series_hash": self.series_hash, "job": job}),
                       theta_true_id="N", seed=job["seed"], law_id=job["law"]["law_id"], refined=False)
        if job["law"]["law_id"] == "horizon":
            summary.update(terminal_reason="horizon", stop_time_s=43200., full_plateau=None)
        run.pilot.json_file(path / "theta_estimator.json", run.ESTIMATOR)
        run.pilot.json_file(path / "law.json", {"parameters": job["law"], "tail_policy": "natural"})
        run.pilot.json_file(path / "truth-private/theta_true.json", job["scenario_private"])
        run.pilot.json_file(path / "truth-private/resolved_model.json", {})
        run.pilot.json_file(path / "config.snapshot.json", {
            "run_id": run_id, "calibration_sha256": self.source_hash,
        })
        self.write_estimate_seal(path)
        run.pilot.json_file(path / "provenance.json", {
            "series_manifest_sha256": self.series_hash, "config_hash": summary["config_hash"],
            "node_names": list(summary["final_k"]),
        })
        self.write_summary(path, summary)
        return path

    def write_estimate_seal(self, path):
        run.pilot.json_file(path / "derived/estimate-seal.json", {
            "sha256": run.digest(path / "derived/windows-estimated.npz"),
            "observations_sha256": run.digest(path / "observations.npz"),
            "theta_estimator_sha256": run.digest(path / "theta_estimator.json"),
            "calibration_sha256": self.source_hash, "version": "v3-window-1",
            "uncertainty_method": run.UNCERTAINTY_METHOD,
        })

    def write_summary(self, path, summary):
        hashes = {item.relative_to(path).as_posix(): run.digest(item)
                  for item in sorted(path.rglob("*"))
                  if item.is_file() and item.name not in ("summary.json", "checksums.sha256")}
        (path / "checksums.sha256").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in hashes.items()), encoding="utf-8",
        )
        run.pilot.json_file(path / "summary.json", dict(summary, files_sha256=hashes))

    def snapshot(self, directory):
        return {path.relative_to(directory).as_posix(): path.read_bytes()
                for path in directory.rglob("*") if path.is_file()}

    def test_audit_proves_windows_without_writing_and_skips_horizon(self):
        original = self.snapshot(self.root)
        report = retention.batch(self.root, "audit")
        self.assertEqual(report["verified"], 1)
        self.assertEqual(report["skipped"], 1)
        self.assertEqual(report["reclaimed_bytes"], 0)
        self.assertEqual(self.snapshot(self.root), original)
        self.reproduce.assert_called_once()
        self.assertEqual(self.reproduce.call_args.args[0], self.steady_path)

    def test_compact_retry_and_restore_original_archive(self):
        self.compact_retry_and_restore(workers=1)

    def test_parallel_compact_retry_and_restore_original_archive(self):
        self.compact_retry_and_restore(workers=2)

    def compact_retry_and_restore(self, *, workers):
        original = self.snapshot(self.steady_path)
        horizon = self.snapshot(self.horizon_path)
        allocated = sum((self.steady_path / name).stat().st_blocks * 512 for name in WINDOW_DATA)
        report = retention.batch(self.root, "compact", workers=workers)
        self.assertEqual(report["compacted"], 1)
        self.assertEqual(report["skipped"], 1)
        self.assertEqual(report["reclaimed_bytes"], allocated)
        self.assertEqual(self.snapshot(self.horizon_path), horizon)
        compact = self.snapshot(self.steady_path)
        self.assertIn(self.receipt.name, compact)
        compact.pop(self.receipt.name)
        self.assertEqual(compact, {name: data for name, data in original.items() if name not in WINDOW_DATA})

        retry = retention.batch(self.root, "compact", workers=workers)
        self.assertEqual(retry["already_compacted"], 1)
        self.assertEqual(retry["skipped"], 1)
        self.assertEqual(retry["reclaimed_bytes"], 0)
        self.reproduce.assert_called_once()
        report = retention.batch(self.root, "restore", run_id=self.steady_path.name)
        self.assertEqual(report["restored"], 1)
        restored = self.snapshot(self.steady_path)
        restored.pop(self.receipt.name, None)
        self.assertEqual(restored, original)
        expected = run.digest_value({"series_hash": self.series_hash, "job": self.jobs[0]})
        self.assertIsNotNone(run.checked_result(self.steady_path, expected))

    def test_parallel_failure_waits_for_its_group_under_the_series_lock(self):
        jobs = [*self.jobs, {"run_id": "next-group"}]
        mate_started = Event()
        first_failed = Event()
        release_mate = Event()
        next_group_started = Event()

        def process_job(path, *_):
            if path == self.steady_path:
                self.assertTrue(mate_started.wait(timeout=5))
                first_failed.set()
                raise OSError("first archive failed")
            if path == self.horizon_path:
                mate_started.set()
                release_mate.wait(timeout=5)
            else:
                next_group_started.set()
            return "skipped", 0

        with (patch.object(retention, "series_jobs", return_value=(self.series_hash, self.manifest, jobs)),
              patch.object(retention, "process", side_effect=process_job),
              ThreadPoolExecutor(max_workers=1) as driver):
            future = driver.submit(retention.batch, self.root, "compact", workers=2)
            try:
                self.assertTrue(first_failed.wait(timeout=5))
                with self.assertRaises(TimeoutError):
                    future.result(timeout=.1)
                with (self.root / ".lock").open("rb") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                release_mate.set()
            with self.assertRaisesRegex(OSError, "first archive failed"):
                future.result(timeout=5)
        self.assertFalse(next_group_started.is_set())
        with (self.root / ".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_retries_after_interruption_between_deletions(self):
        original = self.snapshot(self.steady_path)
        windows = {self.steady_path / name for name in WINDOW_DATA}
        unlink = Path.unlink
        removed = []

        def interrupt(path, *args, **kwargs):
            if path in windows:
                self.assertTrue(self.receipt.is_file())
                if removed:
                    raise OSError("interrupted after first unlink")
                removed.append(path)
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", interrupt):
            with self.assertRaisesRegex(OSError, "interrupted after first unlink"):
                retention.batch(self.root, "compact")
        remaining, = windows - set(removed)
        self.assertFalse(removed[0].exists())
        self.assertTrue(remaining.is_file())
        allocated = remaining.stat().st_blocks * 512
        self.assertEqual(retention.batch(self.root, "compact")["reclaimed_bytes"], allocated)
        self.assertTrue(all(not path.exists() for path in windows))
        retention.batch(self.root, "restore", run_id=self.steady_path.name)
        restored = self.snapshot(self.steady_path)
        restored.pop(self.receipt.name, None)
        self.assertEqual(restored, original)

    def test_rejects_unfinished_series_and_incomplete_block(self):
        original_status = deepcopy(self.status)
        original_block = deepcopy(self.block)
        for target, update in (
            ("status", {"state": "running"}),
            ("status", {"published_complete_blocks": []}),
            ("block", {"complete": False}),
            ("block", {"runs": [self.steady_path.name]}),
        ):
            with self.subTest(target=target, update=update):
                self.status = original_status.copy()
                self.block = original_block.copy()
                getattr(self, target).update(update)
                self.write_status()
                self.write_block()
                self.assert_rejected_without_changes()
        self.reproduce.assert_not_called()

    def assert_rejected_without_changes(self):
        before = self.snapshot(self.root)
        with self.assertRaises(ValueError):
            retention.batch(self.root, "compact")
        self.assertEqual(self.snapshot(self.root), before)

    def test_rejects_corruption_in_checksums_original_windows_and_primary_files(self):
        for name in ("checksums.sha256", "derived/windows-estimated.npz", "truth-private/states.npz"):
            with self.subTest(name=name):
                path = self.steady_path / name
                original = path.read_bytes()
                path.write_bytes(original + b"corruption")
                self.assert_rejected_without_changes()
                path.write_bytes(original)
        self.reproduce.assert_not_called()

    def test_rejects_nonidentical_replay_before_any_deletion(self):
        self.reproduce.return_value = {
            **WINDOW_DATA, "derived/windows-comparison.npz": b"different reproduction",
        }
        self.assert_rejected_without_changes()

    def test_replays_original_npz_and_does_not_read_truth_before_verified_estimate(self):
        path = self.steady_path
        observations = journal(72)
        states = reference(observations["time_s"])
        estimated = windows.estimate(observations, CALIBRATION)
        compared = windows.comparison(estimated, states)
        for name, arrays in (
            ("observations.npz", observations), ("truth-private/states.npz", states),
            ("derived/windows-estimated.npz", estimated), ("derived/windows-comparison.npz", compared),
        ):
            run.pilot.save_arrays(path / name, arrays)
        self.write_estimate_seal(path)
        self.write_summary(path, run.read_json(path / "summary.json"))
        summary = run.read_json(path / "summary.json")
        expected = {name: (path / name).read_bytes() for name in WINDOW_DATA}
        self.assertEqual(REPRODUCE(path, CALIBRATION, summary), expected)

        with (patch.object(windows, "estimate", return_value={**estimated, "different": observations["time_s"]}),
              patch.object(run.pilot, "load_arrays", wraps=run.pilot.load_arrays) as load):
            with self.assertRaises(ValueError):
                REPRODUCE(path, CALIBRATION, summary)
            load.assert_called_once_with(path / "observations.npz")

    def test_busy_archive_remains_unchanged(self):
        before = self.snapshot(self.root)
        with (self.root / ".lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                retention.batch(self.root, "compact")
        self.assertEqual(self.snapshot(self.root), before)
        self.reproduce.assert_not_called()
