"""Isolated v3 preflight and nominal mechanism batch on frozen synthetic inputs."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import uuid

import fcntl
import matplotlib
import numpy as np

from tools.virtual_experiment.vtn_v3.dynamics import RNG_SCHEME, pilot, resolve_law, simulate
from tools.virtual_experiment.vtn_v3.windows import UNCERTAINTY_METHOD, comparison, estimate, trajectory_metrics

GIB = 1024 ** 3
DISK_RESERVE = 30 * GIB
SEEDS = (6201, 6202)
PREFLIGHT_LAWS = ("F", "U1-base", "U1-G2-30-20", "U1-C-cold")
PREFLIGHT_PHYSICS = ("N", "J04")
CONTRACT_SHA = "8b1f26923347d00e4a61a248d433e9a15ec203ef46a25d84d178db6bced1ca87"
REQUIREMENTS_SHA = "61d7087dc4a70ef69b69bd8eaf12c56ebfee1a98f07e84539f3312460021a4d9"
PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]
OLD = PACKAGE.parent / "coupled_cooldown"
ESTIMATOR = {
    "theta_estimator_id": "nominal-weak-v3", "stage1_area_m2_factor": [0., 1., 2.],
    "stage2_area_m2_factor": [0., 1., 2.], "fixture_area_m2": [0., 0., 1.09e-4],
    "enthalpy_scale_stage2": [.9, 1., 1.1], "enthalpy_scale_fixture": [.9, 1., 1.1],
    "absolute_cooling": "absolute_cooling_unidentified",
}
PROFILE = {
    "test_only": True, "hardware_enabled": False, "electrical_topology": "lumped_equivalent",
    "source_application": "instantaneous_ideal_zoh_at_command_tick",
    "control_period_s": 2., "power_cap_w": 30., "step_cap_w": 4.,
    "temperature_period_s": .4, "temperature_aperture_s": .1,
    "temperature_delivery_s": [.207, .373], "temperature_long_every": 20,
    "drop_every": 97, "electrical_aperture_s": .021, "electrical_delivery_s": .021,
    "temperature_error_k": {"common_sigma": .005, "channel_sigma": .009, "sample_sigma": .002,
                            "common_drift_uniform_halfspan": .005, "drift_clip_s": 9000.},
    "electrical_error": {"channel_uniform_halfspan": .0025, "sample_sigma": .0005,
                         "heat_resistance_ohm_at_4_300_k": [8., 10.]},
    "tail_policy": "natural", "window_durations_s": [6, 12, 24], "window_stride_s": .4,
    "measurement_boundaries": "temperature and electrical timestamps mark aperture end; "
                              "read interval from aperture end to modeled delivery; command timestamps ideal",
    "temperature_filter": "none", "sensor_thermal_lag_s": 0., "electrical_quantization": 0.,
}
BUDGET = {"max_q2_change_w": .0005, "max_temperature_change_k": .0001, "max_crossing_change_s": 2.}


def digest(path):
    return pilot.file_hash(path)


def digest_value(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def verify_inputs(inputs):
    contract_file = inputs / "vtn-run-requirements-v3.json"
    if digest(contract_file) != CONTRACT_SHA:
        raise ValueError("Не совпал хэш JSON-контракта v3")
    if digest(ROOT / "docs/VTN_NEW_RUN_REQUIREMENTS.txt") != REQUIREMENTS_SHA:
        raise ValueError("Не совпал хэш требований v3")
    contract = read_json(contract_file)
    names = ("vtn-v3-local-laws.csv", "vtn-v3-local-physics.csv")
    for name in names:
        if digest(inputs / name) != contract["generated_files_sha256"][name]:
            raise ValueError(f"Не совпал хэш таблицы {name}")
    calibration_file = inputs / "calibration.json"
    sources = contract["source_sha256"]
    if digest(calibration_file) != sources[".local/GRACE-VTN-METHOD-AUDIT/public/fixed/calibration.json"]:
        raise ValueError("Не совпал хэш калибровки v3")
    for rel in ("AGENTS.md", "TZ.md", "GOAL.md", "data/materials/nist.csv",
                "tools/virtual_experiment/coupled_cooldown/protocol_pilot.py"):
        if digest(ROOT / rel) != sources[rel]:
            raise ValueError(f"Не совпал исходный хэш: {rel}")

    calibration = read_json(calibration_file)
    if calibration.get("profile") != "test_only":
        raise ValueError("Разрешена только калибровка test_only")
    laws, physics = (csv_rows(inputs / name) for name in names)
    if len(laws) != 51 or len({row["law_id"] for row in laws}) != 51:
        raise ValueError("Требуются 51 уникальный закон MECHANISM")
    if len(physics) != 15 or len({row["scenario_id"] for row in physics}) != 15:
        raise ValueError("Требуются 15 уникальных физических строк")
    return calibration, laws, {row["scenario_id"]: row for row in physics}


def make_jobs(laws, physics, stage):
    law_by_id = {row["law_id"]: row for row in laws}
    if stage == "preflight":
        design = ((law_by_id.get(name, {"law_id": name}), physics[scenario], SEEDS[0], refined)
                  for scenario in PREFLIGHT_PHYSICS for name in PREFLIGHT_LAWS for refined in (False, True))
    elif stage == "smoke":
        design = ((law_by_id.get(name, {"law_id": name}), physics["N"], SEEDS[0], False)
                  for name in ("F", "U1-G2-30-20", "U1-C-cold"))
    else:
        # Keep all the laws of one seed ahead of the next seed.
        design = ((law, physics["N"], seed, False) for seed in SEEDS for law in laws)
    return [{"run_id": f'{scenario["scenario_id"]}-{seed}-{law["law_id"]}-{"fine" if fine else "base"}',
             "law": law, "scenario_private": scenario, "seed": seed, "refined": fine}
            for law, scenario, seed, fine in design]


def software_hashes(inputs):
    # Hash a fixed, small dependency snapshot. Existing running directories are never opened for writing.
    tracked = [*sorted(PACKAGE.glob("*.py")), *sorted(OLD.glob("*.py")),
               OLD / "wirths-table-3.csv", ROOT / "data/materials/nist.csv",
               ROOT / "docs/VTN_NEW_RUN_REQUIREMENTS.txt"]
    return {
        "software": {str(path.relative_to(ROOT)): digest(path) for path in tracked},
        "inputs": {path.name: digest(path) for path in sorted(inputs.iterdir()) if path.is_file()},
        "python": ".".join(map(str, sys.version_info[:3])), "numpy": np.__version__,
        "scipy": pilot.scipy.__version__, "matplotlib": matplotlib.__version__,
    }


def lock_manifest(output, data):
    path = output / "series-manifest.json"
    if path.exists():
        if read_json(path) != data:
            raise ValueError("Действующий манифест отличается: нужен новый каталог")
    else:
        pilot.json_file(path, data)
    return digest(path)


def checked_result(path, identity):
    if not path.exists():
        return None
    result = read_json(path / "summary.json")
    if result["config_hash"] != identity:
        raise ValueError(f"Хэш прогона отличается: {path.name}")
    for name, expected in result["files_sha256"].items():
        if digest(path / name) != expected:
            raise ValueError(f"Результат повреждён: {path / name}")
    return result


def peak_memory_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def finite_range(values):
    finite = values[np.isfinite(values)]
    return [float(finite.min()), float(finite.max())] if len(finite) else None


def resolved_config(calibration, source_hash):
    applied = dict(calibration["mass_kg"], fixture=pilot.FIXTURE_KG)
    applied.pop("vtn", None)  # Ref mass is law metadata, not an additional physical node mass.
    return {
        "calibration_sha256": source_hash, "calibration_masses_kg": calibration["mass_kg"],
        "physical_mass_kg": applied,
        "overrides": {"fixture_mass_kg": pilot.FIXTURE_KG,
                      "combined_cold_mass_kg": applied["fixture"] + applied["stage2"]},
        "nominal_loaded": calibration["cases"]["loaded"],
        "nominal_stage2_extra_capacity_j_k": calibration["stage2_extra_capacity_j_k"],
        "profile": PROFILE, "model": "M0-coupled-Wirths-existing-continuations",
        "stationary": {"window_s": pilot.WINDOW_S, "drift_k_min": pilot.RATE_LIMIT_K_MIN,
                       "range_k": pilot.RANGE_LIMIT_K, "mean_balance_w": pilot.BALANCE_LIMIT_W},
    }


def archive_run(output, calibration, source_hash, job, horizon, series_hash, *,
                resolve=resolve_law, simulate_run=simulate, window_writer=None, selection_metrics=None):
    run_id = job["run_id"]
    identity = digest_value({"series_hash": series_hash, "job": job})
    runs = output / "runs"
    final = runs / run_id
    existing = checked_result(final, identity)
    if existing is not None:
        return existing

    # Incomplete attempts keep valid artifacts for inspection, and can never be counted.
    partial = runs / f".partial-{run_id}-{uuid.uuid4().hex[:8]}"
    private = partial / "truth-private"
    derived = partial / "derived"
    private.mkdir(parents=True)
    derived.mkdir()
    start_wall, start_cpu = time.monotonic(), time.process_time()
    law = resolve(job["law"], refined=job["refined"])
    tables = law.table()
    law_record = {"parameters": job["law"], "tail_policy": "natural"}
    if tables:
        pilot.save_arrays(partial / "law-table.npz", tables)
        law_record["table_sha256"] = digest(partial / "law-table.npz")
    pilot.json_file(partial / "law.json", law_record)
    pilot.json_file(partial / "theta_estimator.json", ESTIMATOR)
    pilot.json_file(private / "theta_true.json", job["scenario_private"])
    snapshot = dict(resolved_config(calibration, source_hash),
                    law_id=job["law"]["law_id"], theta_true_id=job["scenario_private"]["scenario_id"],
                    theta_estimator_id=ESTIMATOR["theta_estimator_id"], seed=job["seed"],
                    run_id=run_id, horizon_s=horizon, refined=job["refined"], rng_scheme=RNG_SCHEME)
    observations, commands, truth, trajectory = simulate_run(
        calibration, job["scenario_private"], law, job["seed"],
        horizon_s=horizon, refined=job["refined"],
    )
    realized = trajectory.pop("resolved_model")
    pilot.json_file(private / "resolved_model.json", realized)
    pilot.json_file(partial / "config.snapshot.json", dict(snapshot,
                    applied_model_hash=digest_value(realized), numerics=trajectory["numerics"]))
    pilot.save_arrays(partial / "observations.npz", observations)
    pilot.save_arrays(partial / "commands.npz", commands)
    pilot.save_arrays(private / "states.npz", truth)
    node_names = [name for name in ("stage1", "stage2", "fixture", "vtn", "hidden")
                  if f"{name}_k" in truth and np.isfinite(truth[f"{name}_k"][0])]
    # The estimator receives the written public journal and only its frozen nominal calibration.
    if window_writer is None:
        public_path = derived / "windows-estimated.npz"
        estimated = estimate(pilot.load_arrays(partial / "observations.npz"), calibration)
        pilot.save_arrays(public_path, estimated)
        estimate_sha = digest(public_path)
        pilot.json_file(derived / "estimate-seal.json", {"sha256": estimate_sha,
                        "observations_sha256": digest(partial / "observations.npz"),
                        "theta_estimator_sha256": digest(partial / "theta_estimator.json"),
                        "calibration_sha256": source_hash, "version": "v3-window-1",
                        "uncertainty_method": UNCERTAINTY_METHOD})
        if digest(public_path) != estimate_sha:
            raise ValueError("Оценка изменилась после запечатывания")
        del estimated
        estimated = pilot.load_arrays(public_path)
        joined = comparison(estimated, truth)
        pilot.save_arrays(derived / "windows-comparison.npz", joined)
    else:
        del truth
        estimated, joined = window_writer(partial, calibration)
        estimate_sha = digest(derived / "estimate-seal.json")
    metrics = trajectory_metrics(estimated, joined)
    summary = {
        **trajectory, "run_id": run_id, "config_hash": identity, "series_manifest_sha256": series_hash,
        "theta_true_id": job["scenario_private"]["scenario_id"],
        "theta_estimator_id": ESTIMATOR["theta_estimator_id"], "law_id": job["law"]["law_id"],
        "seed": job["seed"], "refined": job["refined"], "metrics": metrics,
        "observed_t2_range_k": finite_range(observations["stage2_k"]),
        "electrical_topology": PROFILE["electrical_topology"],
        "absolute_cooling_status": ESTIMATOR["absolute_cooling"],
    }
    if selection_metrics is not None:
        summary["selection_metrics"] = selection_metrics(estimated, joined, summary)
    # Report causal order and terminal status even if there are no estimable windows.
    event = dict(event="terminal", reason=summary["terminal_reason"], time_s=summary["stop_time_s"])
    events = [*trajectory.get("events", []), event]
    (partial / "events.ndjson").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in events), encoding="utf-8",
    )
    pilot.json_file(partial / "provenance.json", {"series_manifest_sha256": series_hash,
                    "config_hash": identity, "estimated_before_truth_join_sha256": estimate_sha,
                    "node_names": node_names,
                    "window_identity": ["run_id", "duration_tick", "end_tick"],
                    "truth_coordinate": "stage2_true_mean_k", "observed_coordinate": "stage2_observed_mean_k"})
    if window_writer is None or job.get("plot"):
        from tools.virtual_experiment.vtn_v3.plots import render_run
        render_run(estimated, joined, summary, partial / "q2.png")
    files = [path for path in partial.rglob("*") if path.is_file()]
    summary["resources"] = {"wall_s": time.monotonic() - start_wall,
                            "cpu_s": time.process_time() - start_cpu,
                            "peak_rss_bytes": peak_memory_bytes(),
                            "export_bytes": sum(path.stat().st_size for path in files)}
    summary["files_sha256"] = {path.relative_to(partial).as_posix(): digest(path) for path in sorted(files)}
    with (partial / "checksums.sha256").open("w", encoding="utf-8") as stream:
        for name, value in summary["files_sha256"].items():
            stream.write(f"{value}  {name}\n")
    pilot.json_file(partial / "summary.json", summary)
    partial.rename(final)
    return summary


def blocks(jobs):
    groups = {}
    for job in jobs:
        key = f'{job["scenario_private"]["scenario_id"]}-{job["seed"]}'
        groups.setdefault(key, []).append(job)
    return groups


def first_pass_intervals(path):
    with np.load(path, allow_pickle=False) as data:
        use = data["duration_tick"] == 30
        temperature = data["stage2_true_mean_k"][use]
        error = data["error_Q2_w"][use]
    record = np.clip(np.minimum.accumulate(temperature), 4., 300.)
    high = np.r_[300., record][:-1]
    valid = (record < high) & np.isfinite(error) & np.r_[False, np.isfinite(error[:-1])][:len(error)]
    return record[valid][::-1], high[valid][::-1], error[valid][::-1]


def paired_overlap(baseline, variant):
    """Compare equal temperature lengths on the two recorded first passages."""
    al, ah, ae = map(np.asarray, baseline)
    bl, bh, be = map(np.asarray, variant)
    # Ascending, disjoint intervals. Split at each actual boundary; never bridge a gap.
    edges = np.unique(np.r_[al, ah, bl, bh])
    if len(edges) < 2 or len(al) == 0 or len(bl) == 0:
        return {"overlap_k": 0., "delta_mae_w": None, "delta_bias_w": None}
    mid = (edges[:-1] + edges[1:]) / 2.
    ai = np.minimum(np.searchsorted(ah, mid), len(ah) - 1)
    bi = np.minimum(np.searchsorted(bh, mid), len(bh) - 1)
    shared = (al[ai] <= mid) & (mid <= ah[ai]) & (bl[bi] <= mid) & (mid <= bh[bi])
    weights = np.diff(edges)[shared]
    if not len(weights):
        return {"overlap_k": 0., "delta_mae_w": None, "delta_bias_w": None}
    left, right = ae[ai[shared]], be[bi[shared]]
    return {"overlap_k": float(weights.sum()),
            "delta_mae_w": float(np.average(np.abs(right) - np.abs(left), weights=weights)),
            "delta_bias_w": float(np.average(right - left, weights=weights))}


def publish_blocks(output, groups, results):
    directory = output / "blocks"
    directory.mkdir(exist_ok=True)
    published = []
    for name, jobs in groups.items():
        if not all(job["run_id"] in results for job in jobs):
            continue
        path = directory / f"{name}.json"
        matched = [results[job["run_id"]] for job in jobs]
        if path.exists():
            if read_json(path)["runs"] != [row["run_id"] for row in matched]:
                raise ValueError(f"Уже опубликованный блок отличается: {path}")
            published.append(name)
            continue
        parent = {row["law_id"]: row for row in matched if not row["refined"]}
        pairs = []
        references = {}
        for job, row in zip(jobs, matched, strict=True):
            base_id = job["law"].get("base_id")
            baseline = parent.get(f"{base_id}-base")
            if baseline and row["law_id"] != baseline["law_id"] and not row["refined"]:
                def intervals(item):
                    source = output / "runs" / item["run_id"] / "derived/windows-comparison.npz"
                    return first_pass_intervals(source)

                key = baseline["run_id"]
                if key not in references:
                    references[key] = intervals(baseline)
                pairs.append({"baseline": baseline["run_id"], "variant": row["run_id"],
                              "same_physics": name, "seed": row["seed"],
                              "status": [baseline["terminal_reason"], row["terminal_reason"]],
                              "stop_model_s": [baseline["stop_time_s"], row["stop_time_s"]],
                              "same_temperature_path_12s": paired_overlap(references[key], intervals(row)),
                              "curves": [f'../runs/{item["run_id"]}/q2.png' for item in (baseline, row)]})
        package = {"block": name, "count": len(matched), "complete": True,
                   "runs": [row["run_id"] for row in matched], "paired": pairs}
        pilot.json_file(path, package)
        published.append(name)
    return published


def memory_available():
    path = Path("/proc/meminfo")
    if not path.is_file():
        return 64 * GIB
    with path.open(encoding="ascii") as stream:
        return int(next(line.split()[1] for line in stream if line.startswith("MemAvailable:"))) * 1024


def resource_slots(output, active, workers, per_disk):
    disk_slots = (shutil.disk_usage(output).free - DISK_RESERVE) // per_disk
    return max(0, min(workers, disk_slots) - active)


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_queue(output, jobs, calibration, source_hash, horizon, series_hash, workers, per_disk, *,
              execute=archive_run, publish=publish_blocks):
    results, failed, active = {}, {}, {}
    groups = blocks(jobs)
    for job in jobs:
        key = job["run_id"]
        saved = checked_result(output / "runs" / key, digest_value({"series_hash": series_hash, "job": job}))
        if saved is not None:
            results[key] = saved
    pending = [job for job in jobs if job["run_id"] not in results]
    start = time.monotonic()
    last_report = -math.inf

    def status(state):
        pilot.json_file(output / "status.json", {
            "state": state, "updated_utc": utc(), "elapsed_wall_s": time.monotonic() - start,
            "manifest_sha256": series_hash, "total": len(jobs), "completed": len(results),
            "failed": failed, "queued": len(pending), "active": len(active),
            "published_complete_blocks": publish(output, groups, results),
            "terminal_reasons": dict(Counter(r["terminal_reason"] for r in results.values())),
            "ram_available_bytes": memory_available(), "disk_free_bytes": shutil.disk_usage(output).free,
        })

    status("starting")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        while pending or active:
            slots = resource_slots(output, len(active), workers, per_disk)
            while pending and slots > 0:
                job = pending.pop(0)
                task = pool.submit(execute, output, calibration, source_hash, job, horizon, series_hash)
                active[task] = job["run_id"]
                slots -= 1
            if not active:
                status("storage_limit")
                # Validated archives stay published while disk space is constrained.
                time.sleep(30)
                continue
            if time.monotonic() - last_report >= 5:
                status("running")
                last_report = time.monotonic()
            ready, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            for task in ready:
                key = active.pop(task)
                try:
                    results[key] = task.result()
                    print(key, results[key]["terminal_reason"], flush=True)
                except Exception as error:  # Keep failed run IDs and never publish a partial pairing.
                    failed[key] = f"{type(error).__name__}: {error}"
                    print(key, failed[key], file=sys.stderr, flush=True)
            if ready and any(all(job["run_id"] in results for job in group) and
                             not (output / "blocks" / f"{name}.json").exists()
                             for name, group in groups.items()):
                status("running")
    status("finished_with_errors" if failed else "finished")
    return 1 if failed else 0


def preflight_report(output):
    manifest = read_json(output / "series-manifest.json")
    if manifest["stage"] != "preflight" or len(manifest["jobs"]) != 16 or manifest["horizon_s"] != 43200:
        raise ValueError("Нужны 16 квалификационных прогонов с первым горизонтом 12 ч")
    series_hash = digest(output / "series-manifest.json")
    groups = {}
    all_results = []
    for job in manifest["jobs"]:
        path = output / "runs" / job["run_id"]
        if not path.exists():
            raise ValueError(f"Отсутствует квалификационный прогон: {path.name}")
        result = checked_result(path, digest_value({"series_hash": series_hash, "job": job}))
        groups.setdefault((result["theta_true_id"], result["law_id"]), {})[result["refined"]] = (path, result)
        all_results.append(result)
    pairs = []
    for (case, law), pair in sorted(groups.items()):
        a_path, a = pair[False]
        b_path, b = pair[True]
        ta, tb = [pilot.load_arrays(p / "truth-private/states.npz") for p in (a_path, b_path)]
        length = min(len(ta["time_s"]), len(tb["time_s"]))
        if not np.array_equal(ta["time_s"][:length], tb["time_s"][:length]):
            raise ValueError("Несопоставимые временные координаты численного уточнения")
        dt = max(float(np.max(np.abs(ta[k][:length] - tb[k][:length])))
                 for k in ("stage1_k", "stage2_k", "fixture_k", "vtn_k")
                 if k in ta and np.isfinite(ta[k][0]))
        # Durations are stored in contiguous groups; use explicit ID matching across horizons.
        qa, qb = [pilot.load_arrays(p / "derived/windows-comparison.npz") for p in (a_path, b_path)]
        ea, eb = [pilot.load_arrays(p / "derived/windows-estimated.npz") for p in (a_path, b_path)]
        dq, d_est, overlap, usable = 0., 0., 0, 0
        for duration in (15, 30, 60):
            one = qa["duration_tick"] == duration
            two = qb["duration_tick"] == duration
            steps = min(int(one.sum()), int(two.sum()))
            if steps:
                if not np.array_equal(qa["end_tick"][one][:steps], qb["end_tick"][two][:steps]):
                    raise ValueError("Не совпали ID окон численного уточнения")
                dq = max(dq, float(np.max(np.abs(qa["Q2_true_window_w"][one][:steps]
                                                - qb["Q2_true_window_w"][two][:steps]))))
                overlap += steps
                first, second = ea["Q2_est_w"][one][:steps], eb["Q2_est_w"][two][:steps]
                common = np.isfinite(first) & np.isfinite(second)
                usable += int(common.sum())
                if np.any(common):
                    d_est = max(d_est, float(np.max(np.abs(first[common] - second[common]))))
        cross, unmatched = [], []
        for label in sorted(a["crossings_s"]):
            x, y = a["crossings_s"][label], b["crossings_s"][label]
            if (x is None) != (y is None):
                unmatched.append(label)
            elif x is not None:
                cross.append(abs(x - y))
        dc = max(cross, default=0.)
        terminal_match = a["terminal_reason"] == b["terminal_reason"]
        acceptable = {"steady", "horizon", "map_boundary", "thermal_domain"}
        passed = (usable > 0 and not unmatched and terminal_match and a["terminal_reason"] in acceptable
                  and dt <= BUDGET["max_temperature_change_k"]
                  and max(dq, d_est) <= BUDGET["max_q2_change_w"]
                  and dc <= BUDGET["max_crossing_change_s"])
        pairs.append({"physics": case, "law": law, "status": [a["terminal_reason"], b["terminal_reason"]],
                      "max_temperature_change_k": dt, "max_true_q2_change_w": dq,
                      "max_measured_q2_change_w": d_est, "overlapping_windows": overlap,
                      "overlapping_usable_windows": usable,
                      "max_crossing_change_s": dc, "unmatched_crossings": unmatched, "passed": passed})
    limits = {k: max(r["resources"][k] for r in all_results) for k in all_results[0]["resources"]}
    report = {"passed": len(pairs) == 8 and all(pair["passed"] for pair in pairs),
              "manifest_sha256": series_hash, "software_identity": manifest["identity"],
              "acceptance": BUDGET, "pairs": pairs, "observed_resource_max": limits,
              "fixed_actuation_check": manifest.get("fixed_actuation_check")}
    pilot.json_file(output / "qualification.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "preflight", "mechanism", "qualify"))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--workers", type=int, help="Optional concurrency for a local test; default all jobs")
    parser.add_argument("--smoke-seconds", type=int, default=40)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.stage == "qualify":
        result = preflight_report(args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 2
    if args.inputs is None or (args.workers is not None and args.workers < 1):
        raise SystemExit("Нужны --inputs и положительное число процессов, если оно задано")
    if args.stage == "smoke" and (args.smoke_seconds < 26 or args.smoke_seconds > 600
                                 or args.smoke_seconds % 2):
        raise SystemExit("Локальный smoke: чётное число секунд в [26, 600]")
    if any(os.environ.get(key, "1") != "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                     "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")):
        raise SystemExit("Численные библиотеки должны работать с одним потоком на процесс")

    calibration, laws, physics = verify_inputs(args.inputs)
    source_hash = digest(args.inputs / "calibration.json")
    identity = software_hashes(args.inputs)
    jobs = make_jobs(laws, physics, args.stage)
    horizon = args.smoke_seconds if args.stage == "smoke" else 43200
    per_disk = GIB
    qualification_ref = None
    if args.stage == "mechanism":
        if args.qualification is None:
            raise SystemExit("Первые 102 требуют опубликованной квалификации")
        qualified = read_json(args.qualification)
        if not qualified["passed"] or qualified["software_identity"] != identity:
            raise SystemExit("Квалификация не пройдена или относится к другому дереву")
        if not (qualified.get("fixed_actuation_check") or {}).get("passed"):
            raise SystemExit("Отдельная проверка численной сходимости при фиксированной подаче обязательна")
        resources = qualified["observed_resource_max"]
        per_disk = max(GIB // 4, math.ceil(2 * resources["export_bytes"]))
        qualification_ref = digest(args.qualification)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "runs").mkdir(exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {
            "schema": "cvtl-vtn-v3-first-horizon", "profile": "test_only", "hardware_enabled": False,
            "stage": args.stage, "horizon_s": horizon, "identity": identity,
            "qualification_sha256": qualification_ref, "estimator_hash": digest_value(ESTIMATOR),
            "intended_blocks": {key: len(value) for key, value in blocks(jobs).items()}, "jobs": jobs,
        }
        # Fixed-power qualification is a separate bounded synthetic canary,
        # not an extra full trajectory in the 16 closed-loop trajectory matrix.
        if args.stage == "preflight":
            if (args.output / "series-manifest.json").exists():
                manifest["fixed_actuation_check"] = read_json(
                    args.output / "series-manifest.json",
                )["fixed_actuation_check"]
            else:
                manifest["fixed_actuation_check"] = fixed_actuation_canary(calibration, physics["N"])
            if not manifest["fixed_actuation_check"]["passed"]:
                raise SystemExit("Проверка фиксированной подачи не пройдена")
        series_hash = lock_manifest(args.output, manifest)
        workers = min(len(jobs), args.workers) if args.workers is not None else len(jobs)
        return run_queue(args.output, jobs, calibration, source_hash, horizon, series_hash,
                         workers, per_disk)


def fixed_actuation_canary(calibration, scenario):
    law = {"law_id": "F"}
    times = np.arange(0., 64., 2.)
    power = np.where((times >= 16.) & (times < 32.), 4., 0.)
    truth = [simulate(calibration, scenario, law, SEEDS[0], horizon_s=64,
                      refined=fine, replay=(times, power))[2] for fine in (False, True)]
    dt = max(float(np.max(np.abs(truth[0][f"{node}_k"] - truth[1][f"{node}_k"])))
             for node in ("stage1", "stage2", "fixture"))
    endpoints = np.arange(30, len(truth[0]["time_s"]))
    a, b = [t["cooling_energy_j"] for t in truth]
    dq = float(np.max(np.abs((a[endpoints] - a[endpoints - 30]) -
                             (b[endpoints] - b[endpoints - 30])) / 12))
    return {"passed": dt <= BUDGET["max_temperature_change_k"] and dq <= BUDGET["max_q2_change_w"],
            "scope": "local fixed 4 W pulse 16–32 s, 64-s paired replay",
            "max_temperature_change_k": dt, "max_q2_change_w": dq}


if __name__ == "__main__":
    raise SystemExit(main())
