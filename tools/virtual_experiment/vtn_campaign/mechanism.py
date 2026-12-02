"""Run the 14 nonnominal MECHANISM cases with an unchanged qualified v3 engine."""

import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path

from tools.virtual_experiment.vtn_v3 import run


def design(laws, physics):
    if "N" not in physics or len(physics) != 15 or len(laws) != 51:
        raise ValueError("Expected all 15 physics rows and all 51 mechanism laws")
    jobs = [
        {"run_id": f'{case}-{seed}-{law["law_id"]}-base', "law": law,
         "scenario_private": row, "seed": seed, "refined": False}
        for case, row in physics.items() if case != "N"
        for seed in run.SEEDS for law in laws
    ]
    groups = run.blocks(jobs)
    if len(groups) != 28 or {len(rows) for rows in groups.values()} != {51}:
        raise ValueError("Expected 28 complete groups of 51 paired laws")
    return jobs


def qualification_resources(qualification, identity):
    report = run.read_json(qualification)
    if (report["software_identity"] != identity or not report["passed"]
            or len(report["pairs"]) != 8 or not all(pair["passed"] for pair in report["pairs"])
            or not report["fixed_actuation_check"]["passed"]):
        raise ValueError("PREFLIGHT does not qualify this exact executor")
    export_bytes = report["observed_resource_max"]["export_bytes"]
    if not isinstance(export_bytes, int) or not 0 < export_bytes <= run.GIB:
        raise ValueError("Invalid measured disk allowance in PREFLIGHT")
    return max(run.GIB // 4, 2 * export_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Validate inputs and print design without writing")
    args = parser.parse_args()
    if any(os.environ.get(key, "1") != "1" for key in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")):
        parser.error("Each trajectory must use one numerical-library thread")
    calibration, laws, physics = run.verify_inputs(args.inputs)
    identity = run.software_hashes(args.inputs)
    per_disk = qualification_resources(args.qualification, identity)
    jobs = design(laws, physics)
    source_hash = run.digest(args.inputs / "calibration.json")
    workers = min(len(jobs), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                  else (os.cpu_count() or 1))
    counts = dict(Counter(f'{job["scenario_private"]["scenario_id"]}-{job["seed"]}' for job in jobs))
    if args.check:
        print(f"{len(jobs)} trajectories, {len(counts)} matched blocks, {workers} available CPUs")
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "runs").mkdir(exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        series_hash = run.lock_manifest(args.output, {
            "schema": "cvtl-vtn-v3-first-horizon", "stage": "mechanism-expansion",
            "profile": "test_only", "hardware_enabled": False, "horizon_s": 43200,
            "identity": identity, "launcher_sha256": run.digest(Path(__file__)),
            "qualification_sha256": run.digest(args.qualification),
            "estimator_hash": run.digest_value(run.ESTIMATOR),
            "intended_blocks": counts, "jobs": jobs,
        })
        return run.run_queue(args.output, jobs, calibration, source_hash, 43200, series_hash,
                             workers, per_disk)


if __name__ == "__main__":
    raise SystemExit(main())
