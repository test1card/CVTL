"""Execute the fixed N1 design and reproduce every exported time window."""

import argparse
from collections import Counter
import fcntl
import math
import os
from pathlib import Path

import numpy as np

from tools.virtual_experiment.vtn_campaign import compact, laws
from tools.virtual_experiment.vtn_v3 import run

# Selected without inspecting results: ordinary functional, extreme gain /
# low energy functional, and the two distinct causal control families.
CANARIES = ("F000", "F014", "F176", "T24", "R24")
SCHEMA = "cvtl-vtn-v3-N1-compact"


def read_design(inputs, functional):
    calibration, _, physics = run.verify_inputs(inputs)
    contract = run.read_json(inputs / "vtn-run-requirements-v3.json")
    digest = run.digest(functional)
    if digest != contract["generated_files_sha256"]["vtn-v3-functional-laws.csv"]:
        raise ValueError("Не совпал хэш функциональной таблицы v3")
    controls = laws.build_laws(run.csv_rows(functional))
    if len(controls) != 288 or len({law["law_id"] for law in controls}) != 288:
        raise ValueError("Требуются 288 уникальных законов N1")
    return calibration, physics, controls, digest


def make_jobs(physics, controls, stage):
    by_id = {law["law_id"]: law for law in controls}
    if stage == "smoke":
        design = ((physics["N"], run.SEEDS[0], by_id[k], False) for k in CANARIES)
    elif stage == "preflight":
        design = ((physics["N"], run.SEEDS[0], by_id[k], refined)
                  for k in CANARIES for refined in (False, True))
    else:
        cases = ("N", *(key for key in physics if key != "N"))
        design = ((physics[key], seed, law, False)
                  for key in cases for seed in run.SEEDS for law in controls)
    jobs = [
        {"run_id": f'{case["scenario_id"]}-{seed}-{law["law_id"]}-{"fine" if refined else "base"}',
         "law": law, "scenario_private": case, "seed": seed, "refined": refined,
         "plot": stage != "n1" or case["scenario_id"] == "N"}
        for case, seed, law, refined in design
    ]
    if stage == "n1" and (len(jobs) != 8640 or len({row["run_id"] for row in jobs}) != 8640
                          or len(run.blocks(jobs)) != 30):
        raise ValueError("Ожидаются 30 полных групп по 288")
    return jobs


def identity(inputs, functional_digest):
    data = run.software_hashes(inputs)
    data["functional_laws_sha256"] = functional_digest
    data["campaign"] = {Path(__file__).name: run.digest(Path(__file__)),
                        Path(laws.__file__).name: run.digest(Path(laws.__file__)),
                        Path(compact.__file__).name: run.digest(Path(compact.__file__)),
                        "archive_schema": compact.SCHEMA}
    return data


def metrics_for_selection(estimated, compared, summary):
    select = estimated["duration_tick"] == 30
    error = compared["error_Q2_w"][select]
    temp = compared["stage2_true_mean_k"][select]
    record = np.minimum.accumulate(temp)
    valid = np.isfinite(error)
    adjacent = valid & np.r_[False, valid[:-1]][:len(valid)]

    def values_in(high):
        edges = np.clip(np.r_[high, record], 4., high)
        weight = -np.diff(edges)
        weight[~adjacent] = 0.
        length = float(weight.sum())
        return (float(np.average(abs(error[weight > 0]), weights=weight[weight > 0]))
                if length > 0. else None, max(0., high - 4. - length))

    warm_error, missing = values_in(300.)
    cold_error, cold_missing = values_in(50.)
    span = (estimated["stage2_observed_max_k"][select] - estimated["stage2_observed_min_k"][select])
    widths = -np.diff(np.clip(np.r_[300., record], 4., 300.))
    keep = adjacent & (widths > 0.) & np.isfinite(span)
    span_p95 = None
    if np.any(keep):
        use, weight = span[keep], widths[keep]
        order = np.argsort(use)
        cdf = np.cumsum(weight[order])
        span_p95 = float(use[order[np.searchsorted(cdf, .95 * cdf[-1])]])
    return {"missing_k": missing, "cold_missing_k": cold_missing, "mae_w": warm_error,
            "cold_mae_w": cold_error, "span_p95_k": span_p95,
            "first_4k_s": summary["crossings_s"]["4"],
            "heater_energy_j": summary["energy_counters_j"]["heater_energy_j"]}


def execute(output, calibration, source_hash, job, horizon, series_hash):
    return run.archive_run(output, calibration, source_hash, job, horizon, series_hash,
                           resolve=laws.resolve_law, simulate_run=laws.simulate,
                           window_writer=compact.write_windows, selection_metrics=metrics_for_selection)


def publish(output, groups, results):
    directory = output / "blocks"
    directory.mkdir(exist_ok=True)
    complete = []
    for name, jobs in groups.items():
        ids = [job["run_id"] for job in jobs]
        if not all(key in results for key in ids):
            continue
        path = directory / f"{name}.json"
        if not path.exists():
            rows = [results[key] for key in ids]
            run.pilot.json_file(path, {
                "complete": True, "block": name, "runs": ids,
                "summaries": [{"run_id": row["run_id"], "law_id": row["law_id"],
                               "terminal_reason": row["terminal_reason"],
                               "target4_reached": row["target4_reached"],
                               "first_4k_s": row["crossings_s"]["4"],
                               "stop_time_s": row["stop_time_s"],
                               "metric_12s": row["metrics"]["12"],
                               "selection_metrics": row["selection_metrics"]} for row in rows],
            })
        elif run.read_json(path)["runs"] != ids:
            raise ValueError(f"Состав уже опубликованной группы изменился: {name}")
        complete.append(name)
    return complete


def qualify(output, calibration):
    manifest = run.read_json(output / "series-manifest.json")
    if manifest["stage"] != "preflight" or len(manifest["jobs"]) != 2 * len(CANARIES):
        raise ValueError("Требуется точный квалификационный блок N1")
    series_hash = run.digest(output / "series-manifest.json")
    pairs, resources = {}, []
    for job in manifest["jobs"]:
        path = output / "runs" / job["run_id"]
        result = run.checked_result(path, run.digest_value({"series_hash": series_hash, "job": job}))
        if result is None:
            raise ValueError(f"Отсутствует результат {job['run_id']}")
        row = pairs.setdefault(result["law_id"], {})
        row[result["refined"]] = (path, result)
        resources.append(result["resources"])
    evidence = []
    for law, pair in sorted(pairs.items()):
        first, second = pair[False], pair[True]
        ea, qa = compact.restore_windows(first[0], calibration)
        eb, qb = compact.restore_windows(second[0], calibration)
        ta, tb = [run.pilot.load_arrays(path / "truth-private/states.npz") for path, _ in (first, second)]
        length = min(len(ta["time_s"]), len(tb["time_s"]))
        if not np.array_equal(ta["time_s"][:length], tb["time_s"][:length]):
            raise ValueError("Разные временные сетки уточнения")
        nodes = ("stage1_k", "stage2_k", "fixture_k", "vtn_k")
        dt = max(float(np.max(np.abs(ta[k][:length] - tb[k][:length]))) for k in nodes
                 if k in ta and np.isfinite(ta[k][0]))
        qdiff, usable = 0., 0
        for tick in (15, 30, 60):
            a, b = ea["duration_tick"] == tick, eb["duration_tick"] == tick
            n = min(int(a.sum()), int(b.sum()))
            if n == 0:
                continue
            if not np.array_equal(ea["end_tick"][a][:n], eb["end_tick"][b][:n]):
                raise ValueError("Не совпали номера окон")
            y, z = ea["Q2_est_w"][a][:n], eb["Q2_est_w"][b][:n]
            matched = np.isfinite(y) & np.isfinite(z)
            usable += int(matched.sum())
            qdiff = max(qdiff, float(np.max(np.abs(qa["Q2_true_window_w"][a][:n] -
                                                   qb["Q2_true_window_w"][b][:n]))))
            if np.any(matched):
                qdiff = max(qdiff, float(np.max(np.abs(y[matched] - z[matched]))))
        sa, sb = first[1], second[1]
        differences, missing = [], []
        for key, t in sa["crossings_s"].items():
            other = sb["crossings_s"][key]
            if (t is None) != (other is None):
                missing.append(key)
            elif t is not None:
                differences.append(abs(t - other))
        dc = max(differences, default=0.)
        status = [sa["terminal_reason"], sb["terminal_reason"]]
        stop_diff = abs(sa["stop_time_s"] - sb["stop_time_s"])
        passed = (usable > 0 and not missing and status[0] == status[1]
                  and status[0] in {"steady", "horizon", "map_boundary", "thermal_domain"}
                  and dt <= run.BUDGET["max_temperature_change_k"]
                  and qdiff <= run.BUDGET["max_q2_change_w"]
                  and max(dc, stop_diff) <= run.BUDGET["max_crossing_change_s"])
        evidence.append({"law": law, "terminal_reasons": status, "max_temperature_change_k": dt,
                         "max_q2_change_w": qdiff, "max_crossing_change_s": dc,
                         "stop_change_s": stop_diff, "unmatched_crossings": missing,
                         "usable_windows": usable, "passed": passed})
    result = {"passed": len(evidence) == len(CANARIES) and all(row["passed"] for row in evidence),
              "identity": manifest["identity"], "manifest_sha256": series_hash,
              "acceptance": run.BUDGET, "pairs": evidence,
              "observed_resource_max": {key: max(row[key] for row in resources) for key in resources[0]}}
    run.pilot.json_file(output / "qualification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "preflight", "qualify", "n1", "materialize"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--functional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    calibration, physics, controls, functional_digest = read_design(args.inputs, args.functional)
    if args.stage == "materialize":
        if args.run_dir is None or args.output.exists():
            parser.error("Материализация требует --run-dir и нового --output")
        estimated, compared = compact.restore_windows(args.run_dir, calibration)
        args.output.mkdir(parents=True)
        run.pilot.save_arrays(args.output / "windows-estimated.npz", estimated)
        run.pilot.save_arrays(args.output / "windows-comparison.npz", compared)
        from tools.virtual_experiment.vtn_v3.plots import render_run
        render_run(estimated, compared, run.read_json(args.run_dir / "summary.json"), args.output / "q2.png")
        return 0
    if args.stage == "qualify":
        return 0 if qualify(args.output, calibration)["passed"] else 2
    package = identity(args.inputs, functional_digest)
    per_disk = run.GIB // 4
    qualifier_hash = None
    if args.stage == "n1":
        if args.qualification is None:
            parser.error("N1 требует --qualification после новых испытаний законов")
        report = run.read_json(args.qualification)
        if not report["passed"] or report["identity"] != package:
            parser.error("Квалификация N1 не пройдена на этом дереве")
        per_disk = max(run.GIB // 32, math.ceil(2 * report["observed_resource_max"]["export_bytes"]))
        qualifier_hash = run.digest(args.qualification)
    jobs = make_jobs(physics, controls, args.stage)
    horizon = 40 if args.stage == "smoke" else 43200
    workers = min(len(jobs), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                  else (os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "runs").mkdir(exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        series_hash = run.lock_manifest(args.output, {
            "schema": SCHEMA, "profile": "test_only", "hardware_enabled": False,
            "stage": args.stage, "horizon_s": horizon, "identity": package,
            "qualification_sha256": qualifier_hash, "estimator_hash": run.digest_value(run.ESTIMATOR),
            "intended_blocks": {name: len(group) for name, group in run.blocks(jobs).items()}, "jobs": jobs,
        })
        return run.run_queue(args.output, jobs, calibration, run.digest(args.inputs / "calibration.json"),
                             horizon, series_hash, workers, per_disk, execute=execute, publish=publish)


if __name__ == "__main__":
    raise SystemExit(main())
