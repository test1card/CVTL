"""Compact and restore redundant windows in two closed legacy MECHANISM series."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np

from tools.virtual_experiment.vtn_v3 import run, windows


TARGETS = {
    Path("/home/rrandy/.local/share/cvtl-pilots/vtn-v3-mechanism.gpNqciA3/mechanism"): (
        "36e2a5367ce3f6c4a4f2a4f7a8eb772ed84b681f205868c3e57b2eb5f5358dd7", 102,
    ),
    Path("/mnt/disk3/cvtl-v3-mechanism-expanded.F8VP74wl/results"): (
        "3a1508ecf73526b8d45c658ec0e8d0d4a48ebf739ffdd1166b6c9f5b41c1c19c", 1428,
    ),
}
WINDOWS = ("derived/windows-estimated.npz", "derived/windows-comparison.npz")
RECEIPT = "steady-retention.json"
PRIMARY = {"observations.npz", "commands.npz", "truth-private/states.npz", "derived/estimate-seal.json"}


@cache
def report_session_helper(pid, title):
    print(json.dumps({"event": "root_protected_session_helper", "pid": pid, "title": title}), flush=True)


def check_consumers(root):
    """Refuse while another process of this account identifies the closed series."""
    proc = Path("/proc")
    if not proc.is_dir():
        raise RuntimeError("Проверка потребителей доступна на Linux")
    parents = {os.getpid()}
    pid = os.getppid()
    while pid > 1:
        parents.add(pid)
        pid = int((proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])
    token = os.fsencode(root)
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) in parents:
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            cmdline = (entry / "cmdline").read_bytes()
            if token in cmdline:
                raise RuntimeError(f"У серии есть активный потребитель PID {entry.name}")
            # These authentication helpers may stay root-protected after
            # changing UID. Programs launched by them are checked separately.
            title = cmdline.split(b"\0", 1)[0].decode(errors="replace")
            comm = (entry / "comm").read_text().strip()
            session_helper = ((comm, title) in {
                ("sshd", "sshd: rrandy"), ("sshd", "sshd: rrandy@notty"), ("(sd-pam)", "(sd-pam)"),
            } and (entry / "fd").stat().st_uid == 0)
            try:
                descriptors = list((entry / "fd").iterdir())
            except PermissionError:
                if not session_helper:
                    raise
                report_session_helper(entry.name, title)
                descriptors = []
            for link in [entry / "cwd", *descriptors]:
                try:
                    target = os.readlink(link)
                except FileNotFoundError:
                    continue
                except PermissionError:
                    if not session_helper:
                        raise
                    report_session_helper(entry.name, title)
                    continue
                if target == str(root) or target.startswith(f"{root}/"):
                    raise RuntimeError(f"У серии есть активный потребитель PID {entry.name}")
        except (FileNotFoundError, ProcessLookupError):
            continue


def validated_calibration(root, manifest):
    inputs = root.parent / "inputs"
    if run.software_hashes(inputs) != manifest["identity"]:
        raise ValueError("Код, версии библиотек или входы отличаются от исходного манифеста")
    calibration, _, _ = run.verify_inputs(inputs)
    return calibration


def stationary(summary):
    if summary["terminal_reason"] != "steady":
        return False
    plateau = summary["full_plateau"]
    if not isinstance(plateau, dict):
        raise ValueError("Отсутствуют доказательства стационара")
    nodes = set(summary["final_k"])
    count = len(nodes)
    metrics = [plateau[key] for key in ("slope_k_min", "range_k", "mean_balance_w", "passed")]
    slopes, spans, balances, passed = metrics
    start, end = plateau["begin_s"], plateau["end_s"]
    if (
        not {"stage1", "stage2", "fixture"} <= nodes
        or any(len(values) != count for values in metrics)
        or not start >= 0 or not math.isfinite(end) or end != summary["stop_time_s"]
        or not math.isclose(end - start, run.pilot.WINDOW_S, abs_tol=1e-8)
        or not all(value is True for value in passed)
        or not all(abs(value) <= run.pilot.RATE_LIMIT_K_MIN for value in slopes)
        or not all(0 <= value <= run.pilot.RANGE_LIMIT_K for value in spans)
        or not all(abs(value) <= run.pilot.BALANCE_LIMIT_W for value in balances)
    ):
        raise ValueError("Окно полного стационара не прошло проверку")
    return True


def reproduce(path, calibration, summary):
    def encode(arrays):
        with io.BytesIO() as buffer:
            np.savez_compressed(buffer, **arrays)
            return buffer.getvalue()

    pilot = run.pilot
    seal = run.read_json(path / "derived/estimate-seal.json")
    expected = summary["files_sha256"]
    if (seal["sha256"] != expected[WINDOWS[0]]
            or seal["observations_sha256"] != expected["observations.npz"]
            or seal["theta_estimator_sha256"] != expected["theta_estimator.json"]
            or seal["calibration_sha256"] != run.digest(path.parents[2] / "inputs/calibration.json")):
        raise ValueError(f"Исходная печать оценивателя не совпала: {path}")
    estimated = windows.estimate(pilot.load_arrays(path / "observations.npz"), calibration)
    public = encode(estimated)
    if hashlib.sha256(public).hexdigest() != expected[WINDOWS[0]]:
        raise ValueError(f"Восстановленная оценка отличается: {path}")
    compared = windows.comparison(estimated, pilot.load_arrays(path / "truth-private/states.npz"))
    return {WINDOWS[0]: public, WINDOWS[1]: encode(compared)}


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
            temporary.replace(path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def series_jobs(root):
    expected_hash, count = TARGETS[root]
    manifest_path = root / "series-manifest.json"
    manifest = run.read_json(manifest_path)
    state = run.read_json(root / "status.json")
    jobs = manifest["jobs"]
    groups = run.blocks(jobs)
    if (run.digest(manifest_path) != expected_hash or state["manifest_sha256"] != expected_hash
            or manifest["schema"] != "cvtl-vtn-v3-first-horizon"
            or manifest["stage"] not in ("mechanism", "mechanism-expansion")
            or manifest["profile"] != "test_only" or manifest["hardware_enabled"] is not False
            or not (len(jobs) == len({j["run_id"] for j in jobs}) == count == state["completed"] == state["total"])
            or state["state"] != "finished" or state["failed"] or state["queued"] or state["active"]
            or manifest["intended_blocks"] != {key: len(group) for key, group in groups.items()}
            or sorted(state["published_complete_blocks"]) != sorted(groups)):
        raise ValueError("Серия не совпадает с полным опубликованным манифестом")
    for key, group in groups.items():
        block = run.read_json(root / "blocks" / f"{key}.json")
        if (block["complete"] is not True or block["block"] != key or block["count"] != len(group)
                or block["runs"] != [job["run_id"] for job in group]):
            raise ValueError(f"Неполный блок: {key}")
    return expected_hash, manifest, jobs


def process(path, series_hash, job, calibration, mode):
    if path.is_symlink() or (path / "derived").is_symlink():
        raise ValueError(f"Архив содержит ссылку вместо каталога: {path}")
    summary_path = path / "summary.json"
    summary = run.read_json(summary_path)
    identity = run.digest_value({"series_hash": series_hash, "job": job})
    if (summary["run_id"] != job["run_id"] or summary["config_hash"] != identity
            or summary["series_manifest_sha256"] != series_hash):
        raise ValueError(f"Не совпадает идентичность прогона: {path}")
    if not stationary(summary):
        return "skipped", 0
    hashes = summary["files_sha256"]
    if not PRIMARY.union(WINDOWS) <= hashes.keys():
        raise ValueError(f"Неполный набор данных: {path}")
    checks = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
    if (path / "checksums.sha256").read_text() != checks:
        raise ValueError(f"Нарушен исходный список SHA: {path}")
    refs = {name: hashes[name] for name in WINDOWS}
    receipt_path = path / RECEIPT
    if receipt_path.is_symlink():
        raise ValueError(f"Квитанция является ссылкой: {path}")
    record = {"format": 1, "run_id": job["run_id"], "summary_sha256": run.digest(summary_path),
              "series_manifest_sha256": series_hash, "windows_sha256": refs}
    receipt = run.read_json(receipt_path) if receipt_path.exists() else None
    sizes = {} if receipt is None else receipt["allocated_bytes"]
    if receipt is not None and (
        receipt != dict(record, allocated_bytes=sizes) or set(sizes) != set(WINDOWS)
        or any(type(value) is not int or value < 0 for value in sizes.values())
    ):
        raise ValueError(f"Квитанция относится к другому архиву: {path}")
    present = {}
    for name, sha in hashes.items():
        source = path / name
        if source.is_symlink() or not source.is_file():
            if receipt is not None and name in WINDOWS and not source.exists() and not source.is_symlink():
                continue
            raise ValueError(f"Отсутствует файл архива: {source}")
        if run.digest(source) != sha:
            raise ValueError(f"Не совпадает SHA: {source}")
        if name in WINDOWS:
            stat = source.stat()
            if stat.st_nlink != 1:
                raise ValueError(f"На файл есть жёсткие ссылки: {source}")
            present[name] = stat.st_blocks * 512
    if mode == "compact" and not present:
        return "already_compacted", 0
    generated = reproduce(path, calibration, summary)
    if {name: hashlib.sha256(content).hexdigest() for name, content in generated.items()} != refs:
        raise ValueError(f"Восстановленные окна отличаются: {path}")
    if mode == "audit":
        return "verified", 0
    if mode == "restore":
        for name in WINDOWS:
            if name not in present:
                atomic(path / name, generated[name])
        run.checked_result(path, identity)
        return "restored", 0
    check_consumers(path.parents[1])
    if receipt is None:
        atomic(receipt_path, (json.dumps(dict(record, allocated_bytes=present), sort_keys=True) + "\n").encode())
    else:
        sync_directory(path)
    for name in present:
        (path / name).unlink()
    sync_directory(path / "derived")
    return "compacted", sum(present.values())


def batch(root, mode, run_id=None, *, progress=None, workers=1):
    if mode not in ("audit", "compact", "restore"):
        raise ValueError(f"Неизвестный режим: {mode}")
    if workers < 1:
        raise ValueError("Нужен хотя бы один поток")
    if workers != 1 and mode != "compact":
        raise ValueError("Параллельный режим предназначен для очистки")
    root = Path(root)
    if root not in TARGETS or root.resolve(strict=True) != root:
        raise ValueError("Путь отсутствует в списке разрешённых серий")
    counts = dict.fromkeys(("compacted", "already_compacted", "restored", "verified", "skipped", "reclaimed_bytes"), 0)
    with (root / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_consumers(root)
        sha, manifest, jobs = series_jobs(root)
        calibration = validated_calibration(root, manifest)
        if run_id is not None:
            jobs = [job for job in jobs if job["run_id"] == run_id]
            if len(jobs) != 1:
                raise ValueError("Прогон отсутствует в серии")
        def account(results):
            for outcome, released in results:
                counts[outcome] += 1
                counts["reclaimed_bytes"] += released
                if progress is not None:
                    progress(counts)

        def process_job(job):
            return process(root / "runs" / job["run_id"], sha, job, calibration, mode)

        if workers == 1:
            account(map(process_job, jobs))
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for start in range(0, len(jobs), workers):
                    group = jobs[start:start + workers]
                    account(executor.map(process_job, group))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "compact", "restore"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    last_report = 0.

    def report(counts):
        nonlocal last_report
        now = time.monotonic()
        if now - last_report >= 15:
            last_report = now
            print(json.dumps(dict(root=str(args.root), state="running", **counts)), flush=True)

    result = batch(args.root, args.mode, args.run_id, progress=report, workers=args.workers)
    print(json.dumps(dict(root=str(args.root), state="finished", **result)), flush=True)


if __name__ == "__main__":
    main()
