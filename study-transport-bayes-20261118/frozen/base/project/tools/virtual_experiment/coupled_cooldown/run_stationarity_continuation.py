"""Continue horizon trajectories and export verified cold Q2 coverage."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import tempfile

import run_weekend_expansion as expansion
import run_weekend_matrix as weekend
import vtn_continuation_engine as engine

pilot = weekend.pilot
np = pilot.np
EXPECTED = (
    ("weekend.J7yzae46", 500, "5a87ff6f75dcf5e13a585e882b6d1abb982337403dae7435901a5f278dc82f00"),
    ("expand.uJ8dlFqJ", 1800, "9816bd845e85d290666aa54606fabd123af7189043791dc93691cff2a5a659da"),
)
COLD_ZONES = ("30–20", "20–10", "10–6", "6–4.2", "4.2–4")
STOP_STATES = expansion.STOP_STATES
FIRST_CLAIMS = ("confirmed", "false_claim")
KEY = "Q2_supported"
SEGMENT_S = 12 * 3600
RAM_PER_JOB = 4 * weekend.GIB
DISK_PER_JOB = int(.35 * weekend.GIB)
CONTEXT_S = max(pilot.DURATIONS) + 2 * pilot.OBS_STEP_S
CAUSE_ORDER = {key: index for index, key in enumerate(pilot.LOSS_NAMES)}


def load_json(path):
    return json.loads(path.read_text())


def read_cold_cells(path):
    with path.open(newline="") as source:
        cells = [row for row in csv.DictReader(source)
                 if (row["at"], row["flow"], row["scope"]) == ("end", "Q2", "supported")
                 and row["zone"] in COLD_ZONES]
    ids = [int(round(float(row["lower_k"]) * 10)) for row in cells]
    expected = {round(10 * edge) for edge in pilot.EDGES if 4 <= edge < 30}
    if len(cells) != 34 or set(ids) != expected:
        raise ValueError(f"Архив не содержит ровно 34 холодные ячейки: {path}")
    return dict(zip(ids, cells, strict=True))


def counts(cells):
    return sum(row["cause"] == "confirmed" for row in cells.values())


def merge_cold_coverage(cells, obs, truth, stop_s, seam_s, nominal, evidence=None):
    """Preserve historical first claims; score only newly delivered candidates."""
    start = np.searchsorted(obs["time_s"], max(0., seam_s - CONTEXT_S) - 1e-8)
    estimate = pilot.estimate_windows({k: v[start:] for k, v in obs.items()}, nominal)
    tail_temp = truth["stage2_k"][truth["time_s"] >= seam_s]
    updated = {key: dict(row) for key, row in cells.items()}
    if not len(tail_temp):
        raise ValueError("Отсутствует контрольная температура в стыке")
    lo, hi = tail_temp.min(), tail_temp.max()
    for row in updated.values():
        if row["visited"] in (True, "True") or (float(row["upper_k"]) > lo and float(row["lower_k"]) <= hi):
            row["visited"] = True
            if row["cause"] == "not_visited":
                row["cause"] = "window"
    if not estimate:
        return updated

    delivered = ((estimate["delivery_s"] > seam_s + 1e-8)
                 & (estimate["delivery_s"] <= stop_s + 1e-8))
    valid_cells = estimate["cell"] >= 0
    cold_ids = np.full(len(valid_cells), -1, dtype=int)
    cold_ids[valid_cells] = np.rint(10 * pilot.EDGES[estimate["cell"][valid_cells]]).astype(int)
    candidate = delivered & np.isin(cold_ids, tuple(updated))
    qualified = candidate & estimate["quality"]
    guarded = qualified & (estimate["guarded"] >= 0)
    supported = guarded & estimate["strict"]
    for mask, cause in ((candidate, "observations"), (qualified, "temperature_guard"),
                        (guarded, "map_support"), (supported, "uncertainty")):
        for key in np.unique(cold_ids[mask]):
            row = updated[key]
            if row["visited"] is True and CAUSE_ORDER[cause] > CAUSE_ORDER[row["cause"]] and row["cause"] not in FIRST_CLAIMS:
                row["cause"] = cause

    unclaimed = [key for key, row in updated.items() if row["cause"] not in FIRST_CLAIMS]
    eligible = candidate & np.isin(cold_ids, unclaimed) & estimate[KEY + "_eligible"]
    picks = pilot.first_windows(estimate["delivery_s"], estimate["duration_s"], estimate["cell"], eligible)
    if len(picks):
        intervals = {key: estimate[key][picks] for key in ("begin_s", "end_s", "duration_s")}
        if intervals["begin_s"].min() < truth["time_s"][0] - 1e-8:
            raise ValueError("Плотный эталон не покрывает окно у стыка")
        exact = pilot.truth_windows(truth, intervals)
        good = ((estimate["cell"][picks] == exact["cell"]) & exact["strict"]
                & (abs(estimate["Q2"][picks] - exact["Q2"]) <= pilot.tolerance(exact["Q2"])))
        for index, (pick, accepted) in enumerate(zip(picks, good, strict=True)):
            row = updated[cold_ids[pick]]
            row["cause"] = "confirmed" if accepted else "false_claim"
            row["confirmation_s"] = float(estimate["delivery_s"][pick]) if accepted else ""
            if evidence is not None:
                evidence.append(dict(
                    lower_k=float(row["lower_k"]), upper_k=float(row["upper_k"]),
                    begin_s=float(intervals["begin_s"][index]), end_s=float(intervals["end_s"][index]),
                    delivery_s=float(estimate["delivery_s"][pick]),
                    estimate_w=float(estimate["Q2"][pick]), radius_w=float(estimate["Q2_radius"][pick]),
                    reference_w=float(exact["Q2"][index]), strict=bool(exact["strict"][index]),
                    reference_cell=int(exact["cell"][index]), accepted=bool(accepted),
                ))
    assert counts(updated) >= counts(cells)
    return updated


def check_source(path, source, job_number, row):
    if job_number == 0:
        if not weekend.result_is_complete(path, row, verify_hashes=True):
            raise ValueError(f"Хэш или состав исходной траектории не совпадает: {path}")
    elif not expansion.completed_result(path, row, EXPECTED[job_number][2]):
        raise ValueError(f"Хэш или состав исходной траектории не совпадает: {path}")
    if source["trajectory"]["status"] != "horizon":
        raise ValueError("Продолжение разрешено только для horizon")


def load_segment(path, digest, run_id, endpoint):
    result = load_json(path / "result.json")
    expected = {"observations.npz", "truth-compact.npz", "cells.csv",
                "segment-observations.npz", "new-claims.json"}
    if (result["manifest_sha256"] != digest or result["run_id"] != run_id
            or set(result["files_sha256"]) != expected
            or result["trajectory"]["status"] not in STOP_STATES
            or result["trajectory"]["stop_time_s"] > endpoint):
        raise ValueError("Сохранённый отрезок не соответствует манифесту")
    for name, checksum in result["files_sha256"].items():
        if pilot.file_hash(path / name) != checksum:
            raise ValueError(f"Хэш отрезка не совпадает: {path / name}")
    return result


def execute(calibration, source_root, output, row, digest, endpoint):
    job_number = row["source_job"]
    run_id = row["run_id"]
    source_path = source_root / EXPECTED[job_number][0] / "results" / row["stage"] / run_id
    run_path = output / EXPECTED[job_number][0] / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    segment = run_path / str(endpoint)
    if (segment / "result.json").is_file():
        return load_segment(segment, digest, run_id, endpoint)

    previous_s = endpoint - SEGMENT_S
    if previous_s == SEGMENT_S:
        prior_path = source_path
        if pilot.file_hash(source_path / "result.json") != row["source_result_sha256"]:
            raise ValueError("Изменилась исходная сводка")
        prior = load_json(source_path / "result.json")
        check_source(source_path, prior, job_number, row)
    else:
        prior_path = run_path / str(previous_s)
        prior = load_segment(prior_path, digest, run_id, previous_s)

    if prior["trajectory"]["status"] != "horizon" or prior["trajectory"]["stop_time_s"] != previous_s:
        raise ValueError("Предыдущая контрольная точка не соответствует началу отрезка")
    truth_path = prior_path / "truth.npz"
    if not truth_path.is_file():
        truth_path = prior_path / "truth-compact.npz"
    scenario = weekend.scenario_from_row(row)
    protocol = weekend.protocol_from_row(row)
    hidden = expansion.GENERATORS[row["generator"]] if job_number else (0., 0.)
    nominal = pilot.PilotModel(calibration, pilot.Scenario("nominal", 0), pilot.Protocol("F", "free"))
    weekend.reclaim_partial(segment)
    segment.mkdir()
    obs, truth, meta = engine.continue_segment(
        calibration, scenario, protocol, hidden, truth_path,
        prior_path / "observations.npz", prior, endpoint)
    evidence = []
    cells = merge_cold_coverage(read_cold_cells(prior_path / "cells.csv"), obs, truth,
                                meta["stop_time_s"], previous_s, nominal, evidence)
    evidence_start = np.searchsorted(obs["time_s"], max(0., previous_s - CONTEXT_S) - 1e-8)
    pilot.save_arrays(segment / "segment-observations.npz", {k: v[evidence_start:] for k, v in obs.items()})
    pilot.json_file(segment / "new-claims.json", evidence)
    checkpoint = np.searchsorted(truth["time_s"], max(previous_s - pilot.WINDOW_S, meta["stop_time_s"] - 610))
    obs_checkpoint = np.searchsorted(obs["time_s"], max(0., meta["stop_time_s"] - 610) - 1e-8)
    # Keep exact samples for the next replay, plus all command ticks.
    tail = {k: v if k.startswith("command_") else v[checkpoint:] for k, v in truth.items()}
    pilot.save_arrays(segment / "observations.npz", {k: v[obs_checkpoint:] for k, v in obs.items()})
    pilot.save_arrays(segment / "truth-compact.npz", tail)
    pilot.csv_rows(segment / "cells.csv", list(cells.values()))
    result = dict(run_id=run_id, manifest_sha256=digest, trajectory=meta,
                  confirmed_cold_cells=counts(cells),
                  files_sha256=pilot.data_ids(segment, ("observations.npz", "truth-compact.npz", "cells.csv",
                                                       "segment-observations.npz", "new-claims.json")))
    pilot.json_file(segment / "result.json", result)
    return result


def latest_segment(output, row, digest):
    folder = output / EXPECTED[row["source_job"]][0] / row["run_id"]
    candidates = sorted((p for p in folder.glob("*/result.json") if p.parent.name.isdecimal()),
                        key=lambda p: int(p.parent.name))
    if not candidates:
        return None, 2 * SEGMENT_S
    latest = candidates[-1].parent
    endpoint = int(latest.name)
    return load_segment(latest, digest, row["run_id"], endpoint), endpoint + SEGMENT_S


def prune_old_checkpoint(output, row, endpoint):
    parent = output / EXPECTED[row["source_job"]][0] / row["run_id"]
    for old in parent.iterdir():
        if old.is_dir() and old.name.isdecimal() and int(old.name) < endpoint:
            for name in ("observations.npz", "truth-compact.npz"):
                (old / name).unlink(missing_ok=True)


def plot_row(row, result, original_status=None):
    trajectory = result["trajectory"]
    if "confirmed_cold_cells" in result:
        confirmed = result["confirmed_cold_cells"]
    else:
        by_zone = result["coverage"]["end"][KEY]["zones"]
        assert sum(z["total"] for z in by_zone if z["zone"] in COLD_ZONES) == 34
        confirmed = sum(z["confirmed"] for z in by_zone if z["zone"] in COLD_ZONES)
    return dict(run_id=f"{row['source_job']}:{row['run_id']}", protocol_id=row["protocol_id"],
                stage=row["stage"], family=row["family"], original_status=original_status or trajectory["status"],
                final_status=trajectory["status"], stop_time_s=trajectory["stop_time_s"],
                confirmed_cold_cells=confirmed)


def drain_status(job, expected, digest):
    status = load_json(job / "results/matrix-status.json")
    if (status["total"], status["manifest_sha256"]) != (expected, digest):
        raise ValueError("Манифест исходной очереди не совпадает")
    if not (job / "exit.code").is_file():
        return None
    failures = len(status["failed"])
    exit_code = int((job / "exit.code").read_text())
    if ((status["state"], exit_code) != (("failed", 1) if failures else ("finished", 0))
            or status["completed"] + failures != expected or status["active"] or status["queued"]):
        raise ValueError("Исходная очередь остановилась до обработки всех задач")
    pid = int((job / "run.pid").read_text())
    if pid <= 0:
        raise ValueError("Некорректный PID исходной очереди")
    proc = Path(f"/proc/{pid}/stat")
    try:
        if proc.read_text().rsplit(")", 1)[1].split()[0] != "Z":
            return None
    except FileNotFoundError:
        pass
    if pilot.file_hash(job / "results/matrix-manifest.json") != digest:
        raise ValueError("Хэш исходного манифеста не совпадает")
    return status


def original_runs(root, statuses):
    continuation, unchanged, failed = [], [], []
    for job_number, ((name, expected, _), status) in enumerate(zip(EXPECTED, statuses, strict=True)):
        root_path = root / name / "results"
        rows = load_json(root_path / "matrix-manifest.json")["runs"]
        if len(rows) != expected or len({r["run_id"] for r in rows}) != expected:
            raise ValueError("Некорректное количество сценариев в манифесте")
        for original in rows:
            row = dict(original, source_job=job_number)
            run_id = row["run_id"]
            if run_id in status["failed"]:
                failed.append(dict(run_id=f"{job_number}:{run_id}", error=status["failed"][run_id]))
                continue
            path = root_path / row["stage"] / run_id / "result.json"
            result = load_json(path)
            if result["trajectory"]["status"] == "horizon":
                if result["trajectory"]["stop_time_s"] != SEGMENT_S:
                    raise ValueError(f"Не совпадает исходная 12-часовая остановка: {run_id}")
                continuation.append(dict(row, source_result_sha256=pilot.file_hash(path)))
            else:
                unchanged.append(plot_row(row, result))
    return continuation, unchanged, failed


def current_time():
    return datetime.now(timezone.utc).isoformat()


def run_batch(root, output, calibration_file, workers):
    calibration = load_json(calibration_file)
    if calibration["profile"] != "test_only":
        raise ValueError("Разрешена только калибровка test_only")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(root, output, calibration_file, calibration, workers)


def run_locked(root, output, calibration_file, calibration, workers):
    def status(state, **details):
        pilot.json_file(output / "continuation-status.json", dict(state=state, updated_utc=current_time(), **details))

    while True:
        previous = [drain_status(root / job, expected, digest) for job, expected, digest in EXPECTED]
        if all(p is not None for p in previous):
            break
        status("waiting_previous")
        time.sleep(20)

    rows, unchanged, original_failures = original_runs(root, previous)
    manifest = dict(profile="test_only", source_manifests=EXPECTED, segment_s=SEGMENT_S,
                    calibration_sha256=pilot.file_hash(calibration_file),
                    source_sha256=pilot.available_files(calibration_file.parent), runs=rows)
    run_output = output / "results"
    run_output.mkdir(exist_ok=True)
    digest = weekend.freeze_manifest(run_output, manifest)
    pending, active = deque(), {}
    latest, failed = {}, {}
    finished = set()

    def key(row):
        return f"{row['source_job']}:{row['run_id']}"

    for row in rows:
        value, endpoint = latest_segment(run_output, row, digest)
        if value is not None:
            latest[key(row)] = plot_row(row, value, "horizon")
            prune_old_checkpoint(run_output, row, endpoint - SEGMENT_S)
        if value is None or value["trajectory"]["status"] == "horizon":
            pending.append((row, endpoint))
        else:
            finished.add(key(row))
    pending = deque(sorted(pending, key=lambda x: x[1]))

    def record(state):
        status(state, total=len(rows), completed=len(finished), active=len(active),
               queued=len(pending), failed=failed, stop_counts=dict(Counter(
                   r["final_status"] for r in latest.values())),
               checkpoints=dict(Counter(round(r["stop_time_s"] / 3600, 2) for r in latest.values()
                                        if r["final_status"] == "horizon")),
               manifest_sha256=digest)
        pilot.json_file(output / "plot-data.json", dict(captured=current_time(), rows=unchanged + list(latest.values()),
                        original_failures=original_failures, continuation_failures=failed))

    record("running")
    last_report = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=weekend.install_adapter) as pool:
        while pending or active:
            slots = min(workers, (weekend.memory_available() - weekend.RAM_RESERVE) // RAM_PER_JOB,
                        (shutil.disk_usage(output).free - weekend.DISK_RESERVE) // DISK_PER_JOB)
            # A round finishes across all trajectories before allocating the next round.
            frontier = min((n for _, n in active.values()), default=pending[0][1] if pending else 0)
            while pending and len(active) < slots and pending[0][1] == frontier:
                row, endpoint = pending.popleft()
                active[pool.submit(execute, calibration, root, run_output, row, digest, endpoint)] = (row, endpoint)
            if not active:
                record("waiting_resources")
                time.sleep(15)
                continue
            ready, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in ready:
                row, endpoint = active.pop(future)
                identity = key(row)
                outcome = None
                try:
                    value = future.result()
                    latest[identity] = plot_row(row, value, "horizon")
                    outcome = value["trajectory"]["status"]
                    if outcome == "horizon":
                        pending.append((row, endpoint + SEGMENT_S))
                    else:
                        finished.add(identity)
                    prune_old_checkpoint(run_output, row, endpoint)
                except Exception as error:
                    failed[identity] = f"{type(error).__name__}: {error}"
                    outcome = failed[identity]
                print(f"{identity} {endpoint / 3600:g} ч: {outcome}", flush=True)
            pending = deque(sorted(pending, key=lambda x: x[1]))
            now = time.monotonic()
            if ready or now - last_report >= 10:
                record("running")
                last_report = now
    record("finished" if not failed else "finished_with_errors")
    return 1 if failed else 0


def self_test(calibration):
    scenario = pilot.Scenario("replay-test", 4101, missing=True)
    protocol = pilot.Protocol("F", "free")
    obs, truth, original = pilot.simulate_trajectory(calibration, scenario, protocol, horizon_s=5900.)
    expected_obs, _, expected = pilot.simulate_trajectory(calibration, scenario, protocol, horizon_s=6200.)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        pilot.save_arrays(path / "truth.npz", expansion.compact_truth(truth))
        pilot.save_arrays(path / "observations.npz", obs)
        merged, _, resumed = engine.continue_segment(
            calibration, scenario, protocol, (0., 0.), path / "truth.npz",
            path / "observations.npz", original, 6200.)
    assert original["status"] == "horizon"
    assert resumed["status"] == expected["status"] == "steady"
    assert resumed["stop_time_s"] == expected["stop_time_s"]
    for field in ("slope_k_min", "range_k", "mean_balance_w"):
        np.testing.assert_allclose(resumed["full_plateau"][field], expected["full_plateau"][field], rtol=0., atol=1e-8)
    for key in merged:
        np.testing.assert_allclose(merged[key], expected_obs[key], rtol=0., atol=1e-7, equal_nan=True)
    test_coverage_splice(calibration)
    print("Стык проверен на непрерывном прогоне: наблюдения, стационар, первые заявки и оконное покрытие", flush=True)


def test_coverage_splice(calibration):
    nominal = pilot.PilotModel(calibration, pilot.Scenario("nominal", 0), pilot.Protocol("F", "free"))
    time_s = np.arange(0, 60.01, pilot.OBS_STEP_S)
    t2 = np.where(time_s < 32., 25., 23.)
    for first in np.linspace(48., 76., 561):
        if pilot.strict_samples(nominal.cooling, np.array([first, first]), np.array([25., 23.])).all():
            break
    else:
        raise AssertionError("Не найдена общая опора карты для проверки окон")
    obs = dict(time_s=time_s, stage1_k=np.full(len(time_s), first), stage2_k=t2, fixture_k=t2,
               temperature_delivery_s=time_s + .207, iv_delivery_s=time_s + .021,
               voltage_v=np.full(len(time_s), 12.), current_a=np.full(len(time_s), 1.))
    truth = dict(time_s=time_s, stage1_k=obs["stage1_k"], stage2_k=t2, map_extended=np.zeros(len(time_s)),
                 contact_energy_j=time_s*12., cooling_energy_j=time_s*12.1998, heater_w=obs["voltage_v"])
    seam = 32.
    head = time_s <= seam
    prior_obs = {k: v[head] for k, v in obs.items()}
    prior_truth = {k: v[head] for k, v in truth.items()}
    _, rows, _ = pilot.validate_windows(pilot.estimate_windows(prior_obs, nominal), prior_truth, seam)
    old = {round(10*r["lower_k"]): r for r in rows if (r["at"],r["flow"],r["scope"]) == ("end","Q2","supported")
           and r["zone"] in COLD_ZONES}
    assert len(old) == 34 and counts(old) > 0
    evidence = []
    fresh = merge_cold_coverage(old, obs, truth, 60., seam, nominal, evidence)
    assert evidence and all(row["delivery_s"] > seam and row["accepted"] for row in evidence)
    _, rows, _ = pilot.validate_windows(pilot.estimate_windows(obs, nominal), truth, 60.)
    full = {round(10*r["lower_k"]): r for r in rows if (r["at"],r["flow"],r["scope"]) == ("end","Q2","supported")
            and r["zone"] in COLD_ZONES}
    assert counts(fresh) == counts(full) > counts(old)
    newly_claimed = next(k for k in full if full[k]["cause"] == "confirmed" and old[k]["cause"] != "confirmed")
    old[newly_claimed] = dict(old[newly_claimed], cause="false_claim")
    assert merge_cold_coverage(old, obs, truth, 60., seam, nominal)[newly_claimed]["cause"] == "false_claim"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(load_json(args.calibration))
        return 0
    if args.root is None or args.output is None or not 1 <= args.workers <= 128:
        parser.error("Укажите root, output и до 128 процессов")
    return run_batch(args.root.resolve(), args.output.resolve(), args.calibration.resolve(),
                     min(args.workers, len(os.sched_getaffinity(0))))


if __name__ == "__main__":
    raise SystemExit(main())
