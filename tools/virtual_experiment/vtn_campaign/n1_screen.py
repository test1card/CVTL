"""Run the approved N1 subset using the original, unmodified qualification."""

import argparse
import fcntl
import math
import os
from pathlib import Path

from tools.virtual_experiment.vtn_campaign import n1
from tools.virtual_experiment.vtn_v3 import run

EXCLUDED = ("R06", "R24")
EXPECTED = {"F000": True, "F014": True, "F176": True, "T24": True, "R24": False}
REPORT_SHA256 = "509c0eaa49744d2efc0754301d901f2a873c17894e26f18d1c3c106c9ecbde2c"
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def screen_jobs(physics, controls):
    jobs = [job for job in n1.make_jobs(physics, controls, "n1")
            if job["law"]["law_id"] not in EXCLUDED]
    groups = run.blocks(jobs)
    if (len(jobs) != 8580 or len(groups) != 30 or any(len(group) != 286 for group in groups.values())
            or list(groups)[:2] != ["N-6201", "N-6202"]):
        raise ValueError("Неожиданный состав N1 Screen")
    return jobs, groups


def check_qualification(path, identity):
    if run.digest(path) != REPORT_SHA256:
        raise ValueError("Отчёт не совпадает с согласованным оригиналом N1")
    report = run.read_json(path)
    pairs = report["pairs"]
    if (report["identity"] != identity or report["passed"] is not False
            or report["acceptance"] != run.BUDGET or len(pairs) != len(EXPECTED)
            or {row["law"]: row["passed"] for row in pairs} != EXPECTED):
        raise ValueError("Идентичность, допуски или результаты квалификации отличаются")
    for row in pairs:
        if not row["passed"]:
            continue
        measured = {
            "max_q2_change_w": row["max_q2_change_w"],
            "max_temperature_change_k": row["max_temperature_change_k"],
            "max_crossing_change_s": max(row["max_crossing_change_s"], row["stop_change_s"]),
        }
        if (row["unmatched_crossings"] or row["usable_windows"] <= 0
                or any(not 0 <= value <= run.BUDGET[key] for key, value in measured.items())):
            raise ValueError(f"Противоречивое прохождение допуска: {row['law']}")
    size = report["observed_resource_max"]["export_bytes"]
    if type(size) is not int or size <= 0:
        raise ValueError("Нет фактического замера диска")
    return max(run.GIB // 32, math.ceil(2 * size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--functional", required=True, type=Path)
    parser.add_argument("--qualification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if any(os.environ.get(key) != "1" for key in THREAD_VARS):
        parser.error("Численным библиотекам нужен один поток на траекторию")
    calibration, physics, controls, functional_digest = n1.read_design(args.inputs, args.functional)
    identity = n1.identity(args.inputs, functional_digest)
    per_disk = check_qualification(args.qualification, identity)
    jobs, groups = screen_jobs(physics, controls)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    print(f"{len(jobs)} N1 Screen, {len(groups)} groups, {cpus} CPUs, {per_disk} B per active run", flush=True)
    if args.check:
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "runs").mkdir(exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {
            "schema": n1.SCHEMA, "profile": "test_only", "hardware_enabled": False,
            "stage": "n1-screen", "horizon_s": 43200, "identity": identity,
            "launcher_sha256": run.digest(Path(__file__)),
            "source_full_n1_qualification": {"sha256": REPORT_SHA256, "passed": False,
                                             "pairs": EXPECTED, "acceptance": run.BUDGET},
            "excluded_laws": list(EXCLUDED), "estimator_hash": run.digest_value(run.ESTIMATOR),
            "intended_blocks": {name: len(group) for name, group in groups.items()}, "jobs": jobs,
        }
        series_hash = run.lock_manifest(args.output, manifest)
        return run.run_queue(args.output, jobs, calibration, run.digest(args.inputs / "calibration.json"),
                             43200, series_hash, cpus, per_disk, execute=n1.execute, publish=n1.publish)


if __name__ == "__main__":
    raise SystemExit(main())
