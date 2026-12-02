#!/usr/bin/env python3
"""Run the frozen 1,800-trajectory extension of the offline VTN matrix."""

import argparse
import fcntl
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time

# The existing runner limits native numerical-library threads before NumPy import.
import run_weekend_matrix as weekend

pilot = weekend.pilot
np = pilot.np
PRIOR_SHA = "5a87ff6f75dcf5e13a585e882b6d1abb982337403dae7435901a5f278dc82f00"
STAGE_COUNTS = {"CORNER": 640, "WIDE_CORNER": 600, "VALIDATION": 560}
VALIDATION_CASES = (
    (.70, .75, 1.50), (1.40, 1.50, .50), (.80, 1.15, .70),
    (1.30, .65, 1.60), (.60, 1.60, 1.80), (1.60, 1.25, .20),
    (1.15, .35, 1.25),
)
GENERATORS = {"nominal": (0., 0.), "hidden": (.10, 10.)}
STOP_STATES = {"steady", "horizon", "map_boundary", "thermal_domain", "solver_failure"}


def build_matrix():
    corners = tuple(product((.5, 2.), (0., 2.), (0., 2.)))
    wide = {f"V{m}G{g}": ("vtn", "", str(m), str(g))
            for m, g in product((1, 2, 10, 30, 100), (1, 5, 20, 50, 100))}
    blocks = (
        ("CORNER", corners, weekend.S1_PROTOCOLS, range(4301, 4309), ("nominal",)),
        ("WIDE_CORNER", corners, wide, range(4401, 4404), ("nominal",)),
        ("VALIDATION", VALIDATION_CASES, weekend.S1_PROTOCOLS, range(4501, 4505),
         tuple(GENERATORS)),
    )
    rows = []
    for stage, cases, protocols, seeds, generators in blocks:
        for ordinal, ((case, (gc, a1, a2)), (name, fields), seed, generator) in enumerate(
                product(enumerate(cases, 1), protocols.items(), seeds, generators)):
            row = dict(
                stage=stage, scenario_id=f"{case:02}", protocol_id=name, seed=seed,
                run_id=f"{stage}-{case:02}-{name}-{seed}-{generator}",
                generator=generator, full_audit=ordinal < 2, observations="O0",
                Gc_factor=gc, A1_factor=a1, A2_factor=a2,
            )
            row.update(zip(weekend.PROTOCOL_FIELDS, fields, strict=True))
            rows.append(row)
    counts = {stage: sum(row["stage"] == stage for row in rows) for stage in STAGE_COUNTS}
    if counts != STAGE_COUNTS or len({row["run_id"] for row in rows}) != sum(counts.values()):
        raise ValueError("Количество или идентификаторы дополнительных траекторий неверны")
    return rows


def manifest_for(rows, calibration_file):
    return dict(
        schema=1, design="fixed_sensitivity_extension", profile="test_only", stage_counts=STAGE_COUNTS,
        prior_manifest_sha256=PRIOR_SHA, horizon_s=pilot.HORIZON_S, cut_s=pilot.CUT_S,
        initial_k=300., fixture_mass_kg=pilot.FIXTURE_KG, heater_cap_w=30., command_step_w=4.,
        command_period_s=pilot.TICK_S, observation_period_s=pilot.OBS_STEP_S,
        durations_s=pilot.DURATIONS, temperature_guard_k=pilot.GUARD_K,
        runners_sha256={name: pilot.file_hash(path) for name, path in
                        (("extension", Path(__file__).resolve()),
                         ("weekend_adapter", Path(weekend.__file__).resolve()))},
        inputs_sha256=pilot.available_files(calibration_file.parent), generators=GENERATORS,
        truth="independent_A1_A2_and_declared_generator",
        estimator="nominal_pilot", compact_trace="10-second segment extrema and map edges",
        reference="exact for all 6/12/24s candidates",
        validation_scope="ten fixed S1 protocols", runs=rows,
    )


def exact_estimates_digest(estimates):
    """Commit the full estimates before referencing the simulation truth."""
    digest = sha256()
    for name, values in sorted(estimates.items()):
        header = json.dumps([name, values.dtype.str, values.shape], separators=(",", ":")).encode()
        digest.update(header + b"\n")
        digest.update(np.ascontiguousarray(values).data)
    return digest.hexdigest()


def compact_truth(truth):
    """Keep exact solver knots selected by time bins, extrema, or map transitions."""
    timestamps = truth["time_s"]
    edges = np.searchsorted(timestamps, np.arange(0., timestamps[-1], 10.))
    bounds = np.unique(np.r_[edges, len(timestamps)])
    keep = [0, len(timestamps) - 1]
    columns = [truth[name] for name in
               ("stage1_k", "stage2_k", "fixture_k", "vtn_k", "hidden_k", "heater_w")
               if np.isfinite(truth[name][0])]
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        keep.extend((lo, hi - 1))
        for col in columns:
            keep.extend((lo + int(np.argmin(col[lo:hi])), lo + int(np.argmax(col[lo:hi]))))
    crossings = np.flatnonzero(np.diff(truth["map_extended"]) != 0)
    idx = np.unique(np.r_[keep, crossings, crossings + 1])
    return {name: values if name.startswith("command_") else values[idx]
            for name, values in truth.items()}


def compact_estimates(estimates):
    groups = [name for name in estimates if name.endswith("_first")]
    if not estimates:
        return {}
    indexes = np.unique(np.concatenate([estimates[name] for name in groups]))
    result = {name: values[indexes] for name, values in estimates.items() if name not in groups}
    result["candidate_index"] = indexes
    result.update({name: np.searchsorted(indexes, estimates[name]) for name in groups})
    return result


def execute_row(calibration, row, path, manifest_sha, horizon_s=pilot.HORIZON_S):
    path.mkdir(parents=True, exist_ok=False)
    scenario = weekend.scenario_from_row(row)
    protocol = weekend.protocol_from_row(row)
    hidden = GENERATORS[row["generator"]]
    obs, truth, meta = pilot.simulate_trajectory(calibration, scenario, protocol, hidden=hidden,
                                                 horizon_s=horizon_s)
    pilot.save_arrays(path / "observations.npz", obs)
    nominal = weekend.ScaledPilotModel(calibration, pilot.Scenario("nominal", 0),
                                       pilot.Protocol("F", "free"))
    estimates = pilot.estimate_windows(obs, nominal)
    full = row["full_audit"]
    estimates_name = "estimates.npz" if full else "representatives.npz"
    truth_name = "truth.npz" if full else "truth-compact.npz"
    commitment = exact_estimates_digest(estimates)
    pilot.write_atomic(path / "estimates-dense.sha256", (commitment + "\n").encode())
    pilot.save_arrays(path / estimates_name, estimates if full else compact_estimates(estimates))
    # Validation always sees the original dense solver output and all candidate estimates.
    coverage, cells, reference = pilot.validate_windows(estimates, truth, meta["stop_time_s"],
                                                        meta["status"])
    reference.update({name: estimates[name] for name in ("begin_s", "end_s") if name in estimates})
    pilot.save_arrays(path / "window_reference.npz", reference)
    pilot.save_arrays(path / truth_name, truth if full else compact_truth(truth))
    pilot.csv_rows(path / "cells.csv", cells)
    files = ("observations.npz", estimates_name, truth_name, "window_reference.npz", "cells.csv",
             "estimates-dense.sha256")
    meta.update(scenario=scenario.name, protocol=protocol.name, family=protocol.family,
                generator=row["generator"], heater_energy_j=float(truth["heater_energy_j"][-1]),
                truth_samples_dense=len(truth["time_s"]))
    result = dict(run_id=row["run_id"], manifest_sha256=manifest_sha, full_audit=full,
                  trajectory=meta, coverage=coverage, files_sha256=pilot.data_ids(path, files))
    pilot.json_file(path / "result.json", result)
    return row["run_id"], meta["status"]


def completed_result(path, row, digest):
    try:
        data = json.loads((path / "result.json").read_text())
        expected = {"observations.npz", "window_reference.npz", "cells.csv",
                    "estimates-dense.sha256"}
        if row["full_audit"]:
            expected.update(("estimates.npz", "truth.npz"))
        else:
            expected.update(("representatives.npz", "truth-compact.npz"))
        if (data["run_id"] != row["run_id"] or data["manifest_sha256"] != digest
                or data["full_audit"] != row["full_audit"] or set(data["files_sha256"]) != expected
                or data["trajectory"]["status"] not in STOP_STATES):
            return None
        for name, checksum in data["files_sha256"].items():
            if pilot.file_hash(path / name) != checksum:
                return None
        return data["trajectory"]["status"]
    except (OSError, ValueError, TypeError, KeyError):
        return None


def prior_complete(prior):
    """Allow the extension only after the earlier pool has drained and exited."""
    result = prior / "results"
    state = json.loads((result / "matrix-status.json").read_text())
    if (state["manifest_sha256"] != PRIOR_SHA or state["total"] != 500
            or (result / "matrix-manifest.sha256").read_text().strip() != PRIOR_SHA):
        raise ValueError("Манифест предыдущих 500 прогонов не совпадает")
    if not (prior / "exit.code").exists():
        return None
    exit_code = int((prior / "exit.code").read_text())
    failures = len(state["failed"])
    if (state["state"], exit_code) not in (("finished", 0), ("failed", 1)):
        raise ValueError("Предыдущая очередь завершилась до обработки всех задач")
    if state["completed"] + failures != 500 or state["active"] or state["queued"]:
        raise ValueError("Предыдущая очередь завершилась с необработанными задачами")
    if (state["state"] == "finished") != (failures == 0):
        raise ValueError("Статус предыдущей очереди не соответствует числу сбоев")
    pid = int((prior / "run.pid").read_text())
    if pid <= 0:
        raise ValueError("Некорректный PID предыдущей очереди")
    process_status = Path(f"/proc/{pid}/stat")
    try:
        if process_status.read_text().rsplit(")", 1)[1].split()[0] != "Z":
            return None
    except FileNotFoundError:
        pass
    if pilot.file_hash(result / "matrix-manifest.json") != PRIOR_SHA:
        raise ValueError("Повреждён манифест предыдущих 500 прогонов")
    return dict(completed=state["completed"], failed=failures, exit_code=exit_code)


def report_progress(output, state, digest, rows, completed, failed, active, pending, workers, prior):
    data = dict(
        state=state, updated_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=digest,
        total=len(rows), completed=len(completed), failed=failed, active=len(active),
        queued=len(pending), worker_limit=workers, prior=prior,
        memory_available_gib=round(weekend.memory_available() / weekend.GIB, 2),
        disk_available_gib=round(shutil.disk_usage(output).free / weekend.GIB, 2),
        stages={stage: {"completed": sum(row["stage"] == stage and row["run_id"] in completed
                                          for row in rows), "total": count}
                for stage, count in STAGE_COUNTS.items()},
        stop_counts={status: tuple(completed.values()).count(status) for status in sorted(STOP_STATES)},
    )
    pilot.json_file(output / "matrix-status.json", data)


def run_matrix(rows, calibration, output, workers, digest, previous):
    paths = {row["run_id"]: output / row["stage"] / row["run_id"] for row in rows}
    completed = {}
    pending = []
    for row in rows:
        run_id = row["run_id"]
        status = completed_result(paths[run_id], row, digest)
        if status:
            completed[run_id] = status
        else:
            pending.append(row)
    failed = {}
    active = {}

    def report(state, prior):
        report_progress(output, state, digest, rows, completed, failed, active, pending, workers, prior)

    prior = prior_complete(previous)
    while prior is None:
        report("waiting_previous", None)
        time.sleep(20)
        prior = prior_complete(previous)

    last_report = 0.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=weekend.install_adapter) as pool:
        while pending or active:
            slots = weekend.available_slots(len(active), workers, weekend.memory_available(),
                                            shutil.disk_usage(output).free)
            for _ in range(min(slots, len(pending))):
                row = pending.pop(0)
                path = paths[row["run_id"]]
                weekend.reclaim_partial(path)
                active[pool.submit(execute_row, calibration, row, path, digest)] = row
            now = time.monotonic()
            if now - last_report >= 10.:
                report("running" if active else "waiting_resources", prior)
                last_report = now
            if not active:
                time.sleep(15)
                continue
            ready, _ = wait(active, timeout=10., return_when=FIRST_COMPLETED)
            for future in ready:
                row = active.pop(future)
                run_id = row["run_id"]
                try:
                    identity, status = future.result()
                    if identity != run_id or status not in STOP_STATES:
                        raise ValueError("Не совпадает идентификатор или статус результата")
                except Exception as error:
                    failed[run_id] = f"{type(error).__name__}: {error}"
                    print(f"{run_id}: {failed[run_id]}", flush=True)
                else:
                    completed[run_id] = status
                    print(f"{run_id}: {status}", flush=True)
            if ready:
                report("running", prior)
    report("failed" if failed else "finished", prior)
    return 1 if failed else 0


def validate(rows, calibration):
    # Existing adapter verification checks actual radiative powers and nominal estimator.
    template = Path(__file__).resolve().with_name("stage1.csv")
    if pilot.file_hash(template) != weekend.S1_SHA256:
        raise ValueError("SHA-256 исходного CSV не совпадает")
    weekend.validate_adapter(weekend.build_matrix(template), calibration)
    for stage, expected in (("CORNER", 80), ("WIDE_CORNER", 200), ("VALIDATION", 140)):
        staged = [row for row in rows if row["stage"] == stage]
        models = {(r["scenario_id"], r["protocol_id"], r["generator"]) for r in staged}
        if len(models) != expected or sum(row["full_audit"] for row in staged) != 2:
            raise ValueError("Нарушена полнота факторов или число аудитов")
    sample = {
        "time_s": np.arange(22.), "stage1_k": np.ones(22), "stage2_k": np.ones(22),
        "fixture_k": np.ones(22), "vtn_k": np.full(22, np.nan), "hidden_k": np.full(22, np.nan),
        "heater_w": np.ones(22), "map_extended": np.ones(22), "command_w": np.arange(11.),
    }
    sample["stage2_k"][13] = 0.
    sample["map_extended"][15:] = 2.
    reduced = compact_truth(sample)
    if (not np.isin((0, 13, 14, 15, 21), reduced["time_s"]).all()
            or not np.array_equal(reduced["command_w"], sample["command_w"])):
        raise ValueError("Сжатие потеряло экстремум, границу карты или команды")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=weekend.CPU_LIMIT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.calibration.name != "calibration.json" or not 1 <= args.workers <= weekend.CPU_LIMIT:
        parser.error("Требуется calibration.json и от 1 до 128 процессов")
    calibration_file = args.calibration.resolve()
    calibration = json.loads(calibration_file.read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Разрешён только профиль test_only")
    rows = build_matrix()
    manifest = manifest_for(rows, calibration_file)
    if args.validate_only:
        validate(rows, calibration)
        print(json.dumps(dict(total=len(rows), stages=STAGE_COUNTS,
                              full_audits=sum(row["full_audit"] for row in rows),
                              validation_cases=VALIDATION_CASES, prior_manifest_sha256=PRIOR_SHA)))
        return 0
    workers = min(args.workers, len(os.sched_getaffinity(0)))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = weekend.freeze_manifest(output, manifest)
        print(f"Зафиксировано {len(rows)} прогонов, манифест {digest}", flush=True)
        return run_matrix(rows, calibration, output, workers, digest, args.prior.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
