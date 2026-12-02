#!/usr/bin/env python3
"""Execute the fixed 500-trajectory VTN sensitivity matrix with the pilot scorer."""

import argparse
import csv
import fcntl
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
from math import isclose
import multiprocessing
import os
from pathlib import Path
import shutil
import time

# Set these before importing the scientific libraries, including in spawn children.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import protocol_pilot as pilot


GIB = 1 << 30
RAM_RESERVE = 48 * GIB
RAM_PER_RUN = int(2.5 * GIB)
DISK_RESERVE = 30 * GIB
DISK_PER_RUN = int(.35 * GIB)
CPU_LIMIT = 128
S1_SHA256 = "635bc3d4e0120cef399446856102b47a39905cd8de5999fdcb515ad8ba88ddfa"
STAGE_COUNTS = {"S1": 140, "S1J": 160, "WIDE": 200}
S1_CASES = {
    "N": ("1", "1", "1"),
    "Cminus": ("0.5", "1", "1"),
    "Cplus": ("2", "1", "1"),
    "A1minus": ("1", "0", "1"),
    "A1plus": ("1", "2", "1"),
    "A2minus": ("1", "1", "0"),
    "A2plus": ("1", "1", "2"),
}
PROTOCOL_FIELDS = ("family", "amplitude_w", "m_virtual_kg", "G293_w_k")
FACTOR_FIELDS = ("Gc_factor", "A1_factor", "A2_factor")
S1_PROTOCOLS = {
    "F": ("free", "0", "", ""),
    "R06": ("rate", "6", "", ""),
    "R24": ("rate", "24", "", ""),
    "T06": ("temperature", "6", "", ""),
    "T24": ("temperature", "24", "", ""),
    "V1G1": ("vtn", "", "1", "1"),
    "V1G80": ("vtn", "", "1", "80"),
    "V5G40": ("vtn", "", "5", "40"),
    "V10G1": ("vtn", "", "10", "1"),
    "V10G80": ("vtn", "", "10", "80"),
}
FIXED_FIELDS = {
    "Gc_shape": "nominal", "Af_m2": "0", "storage_variant": "nominal",
    "generator": "M0", "map_variant": "nominal", "observations": "O0",
    "repeat": "1", "power_cap_w": "30", "command_step_w": "4",
    "command_period_s": "2", "observation_period_s": "0.4",
    "horizon_s": "43200", "fixture_mass_kg": "0.972",
}


@dataclass(frozen=True)
class MatrixScenario(pilot.Scenario):
    stage1_factor: float = 1.
    stage2_factor: float = 1.


class ScaledPilotModel(pilot.PilotModel):
    """Apply independent radiative multipliers only to the forward generator."""

    def __init__(self, calibration, scenario, protocol, hidden=(0., 0.), *, cooling=None):
        super().__init__(calibration, scenario, protocol, hidden, cooling=cooling)
        if isinstance(scenario, MatrixScenario):
            self.areas[:2] *= (scenario.stage1_factor, scenario.stage2_factor)


def install_adapter():
    # Each spawn worker has its own pilot module. score_job builds the estimator
    # with the base Scenario and therefore its nominal areas remain unchanged.
    pilot.PilotModel = ScaledPilotModel


def scenario_from_row(row):
    return MatrixScenario(
        name=f"{row['stage']}-{row['scenario_id']}",
        seed=int(row["seed"]),
        contact=float(row["Gc_factor"]),
        missing=True,
        stage1_factor=float(row["A1_factor"]),
        stage2_factor=float(row["A2_factor"]),
    )


def protocol_from_row(row):
    family = "profile" if row["family"] == "temperature" else row["family"]
    return pilot.Protocol(
        row["protocol_id"], family, amplitude=float(row["amplitude_w"] or 0),
        mass=float(row["m_virtual_kg"] or 0), conductance=float(row["G293_w_k"] or 0),
    )


def build_matrix(source):
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = set(product(S1_CASES, S1_PROTOCOLS, ("4101", "4102")))
    required_fields = {
        "stage", "run_id", "scenario_id", "protocol_id", "seed", "run_order",
        "virtual_enthalpy", "bridge_profile", "bridge_cold_factor", "purpose",
        *PROTOCOL_FIELDS, *FACTOR_FIELDS, *FIXED_FIELDS,
    }
    orders = set()
    for row in rows:
        if set(row) != required_fields or any(value is None for value in row.values()):
            raise ValueError("Неверная структура CSV OpenScience S1")
        case, proto, seed = (row[k] for k in ("scenario_id", "protocol_id", "seed"))
        expected.remove((case, proto, seed))
        expected_id = f"S1-{case}-{proto}-{seed}"
        order = int(row["run_order"])
        if (row["stage"] != "S1" or row["run_id"] != expected_id or order in orders
                or tuple(row[k] for k in FACTOR_FIELDS) != S1_CASES[case]
                or tuple(row[k] for k in PROTOCOL_FIELDS) != S1_PROTOCOLS[proto]
                or any(row[k] != v for k, v in FIXED_FIELDS.items())):
            raise ValueError(f"Неподдерживаемая строка S1 {row['run_id']}")
        virtual = row["family"] == "vtn"
        if (row["virtual_enthalpy"] != ("OFHC" if virtual else "none")
                or row["bridge_profile"] != ("Apiezon_normalized" if virtual else "none")
                or row["bridge_cold_factor"] != ("1" if virtual else "")):
            raise ValueError(f"Неподдерживаемый закон ВТН в строке {expected_id}")
        orders.add(order)
    if expected or orders != set(range(1, 141)):
        raise ValueError("S1 должен содержать все 140 утверждённых строк")
    rows.sort(key=lambda row: int(row["run_order"]))
    template = dict(rows[0])

    def append(stage, case, factors, proto, fields, seed, purpose):
        virtual = fields[0] == "vtn"
        row = dict(template, stage=stage, run_id=f"{stage}-{case}-{proto}-{seed}",
                   scenario_id=case, protocol_id=proto, seed=seed, purpose=purpose,
                   virtual_enthalpy="OFHC" if virtual else "none",
                   bridge_profile="Apiezon_normalized" if virtual else "none",
                   bridge_cold_factor="1" if virtual else "",
                   run_order=str(len(rows) + 1))
        row.update(zip(FACTOR_FIELDS, factors))
        row.update(zip(PROTOCOL_FIELDS, fields))
        rows.append(row)

    for factors, (proto, fields), seed in product(
            product(("0.5", "2"), ("0", "2"), ("0", "2")),
            S1_PROTOCOLS.items(), ("4101", "4102")):
        contact, a1, a2 = factors
        case = f"C{contact.replace('.', 'p')}-A1x{a1}-A2x{a2}"
        append("S1J", case, factors, proto, fields, seed, "joint_physical_factor_screen")

    for mass, bridge, case, seed in product(
            ("1", "2", "10", "30", "100"), ("1", "5", "20", "50", "100"),
            ("N", "Cminus", "A1plus", "A2plus"), ("4201", "4202")):
        append("WIDE", case, S1_CASES[case], f"V{mass}G{bridge}",
               ("vtn", "", mass, bridge), seed, "wide_mass_bridge_screen")

    counts = {stage: sum(r["stage"] == stage for r in rows) for stage in STAGE_COUNTS}
    if counts != STAGE_COUNTS or len({r["run_id"] for r in rows}) != len(rows):
        raise ValueError("Неверное количество или повторяющиеся идентификаторы прогонов")
    return rows


def make_manifest(rows, source, calibration_file):
    return {
        "schema": 1,
        "design": "fixed_screening_matrix",
        "profile": "test_only",
        "stage_counts": STAGE_COUNTS,
        "input_sha256": pilot.file_hash(source),
        "calibration_sha256": pilot.file_hash(calibration_file),
        "runner_sha256": pilot.file_hash(Path(__file__).resolve()),
        "pilot_inputs_sha256": pilot.available_files(calibration_file.parent),
        "truth": "independent_A1_A2_multipliers",
        "estimator": "unchanged_nominal_pilot",
        "observation_model": "pilot_stress_calendar_same_seed_paired",
        "runs": rows,
    }


def freeze_manifest(output, manifest):
    path = output / "matrix-manifest.json"
    sidecar = output / "matrix-manifest.sha256"
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
               + "\n").encode()
    digest = sha256(payload).hexdigest()
    if path.exists() or sidecar.exists():
        if (not path.is_file() or not sidecar.is_file() or path.read_bytes() != payload
                or sidecar.read_text().strip() != digest):
            raise ValueError("Существующий манифест или его SHA-256 не совпадают")
    else:
        if any(child.name != ".lock" for child in output.iterdir()):
            raise ValueError("Выходной каталог уже содержит данные другого запуска")
        pilot.write_atomic(path, payload)
        pilot.write_atomic(sidecar, (digest + "\n").encode())
    return digest


def result_is_complete(path, row, *, verify_hashes=False):
    try:
        data = json.loads((path / "result.json").read_text())
        trace = data["trajectory"]
        identity_ok = (trace["scenario"] == scenario_from_row(row).name
                       and trace["protocol"] == row["protocol_id"])
        outcomes = {"steady", "horizon", "map_boundary", "thermal_domain", "solver_failure"}
        files = ("truth.npz", "observations.npz", "estimates.npz", "estimates.sha256",
                 "window_reference.npz", "cells.csv")
        complete = (identity_ok and trace["status"] in outcomes
                    and set(data["coverage"]) >= {"cut", "end"}
                    and all((path / name).stat().st_size > 0 for name in files)
                    and (path / "estimates.sha256").read_text().strip() == trace["estimates_sha256"])
        if not complete or not verify_hashes:
            return complete
        return all(pilot.file_hash(path / f"{name}.npz") == trace[f"{name}_sha256"]
                   for name in ("observations", "estimates", "truth"))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def reclaim_partial(path):
    if path.exists():
        index = 1
        target = path.with_name(f"{path.name}.partial-{index}")
        while target.exists():
            index += 1
            target = path.with_name(f"{path.name}.partial-{index}")
        path.rename(target)


def memory_available():
    with Path("/proc/meminfo").open() as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("В /proc/meminfo отсутствует MemAvailable")


def available_slots(active, maximum, memory, disk):
    # Assume that submitted work can still allocate or write up to the bound.
    ram_slots = (memory - RAM_RESERVE) // RAM_PER_RUN
    disk_slots = (disk - DISK_RESERVE) // DISK_PER_RUN
    return max(0, min(maximum, ram_slots, disk_slots) - active)


def run_matrix(rows, calibration, output, workers, digest):
    paths = {row["run_id"]: output / row["stage"] / row["run_id"] for row in rows}
    completed = {row["run_id"] for row in rows
                 if result_is_complete(paths[row["run_id"]], row, verify_hashes=True)}
    pending = [row for row in rows if row["run_id"] not in completed]
    failed = {}
    active = {}
    maximum_active = 0
    started = time.monotonic()
    last_report = 0.

    def report(state, memory, disk):
        data = {
            "state": state, "updated_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": digest, "elapsed_s": round(time.monotonic() - started, 1),
            "total": len(rows), "completed": len(completed), "failed": failed,
            "active": len(active), "queued": len(pending), "worker_limit": workers,
            "maximum_active": maximum_active,
            "memory_available_gib": round(memory / GIB, 2),
            "disk_available_gib": round(disk / GIB, 2),
            "stages": {
                stage: {
                    "completed": sum(r["stage"] == stage and r["run_id"] in completed for r in rows),
                    "total": count,
                } for stage, count in STAGE_COUNTS.items()
            },
        }
        pilot.json_file(output / "matrix-status.json", data)

    report("starting", memory_available(), shutil.disk_usage(output).free)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=install_adapter) as pool:
        while pending or active:
            memory = memory_available()
            disk = shutil.disk_usage(output).free
            slots = available_slots(len(active), workers, memory, disk)
            for _ in range(min(slots, len(pending))):
                row = pending.pop(0)
                run_id = row["run_id"]
                path = paths[run_id]
                reclaim_partial(path)
                args = (calibration, scenario_from_row(row), protocol_from_row(row),
                        (0., 0.), False, path, None)
                active[pool.submit(pilot.score_job, args)] = row
            maximum_active = max(maximum_active, len(active))
            if time.monotonic() - last_report >= 10:
                report("running" if active else "waiting_resources", memory, disk)
                last_report = time.monotonic()
            if not active:
                time.sleep(15)
                continue
            ready, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in ready:
                row = active.pop(future)
                run_id = row["run_id"]
                try:
                    future.result()
                    if not result_is_complete(paths[run_id], row):
                        raise ValueError("Неполный результат прогона")
                except Exception as error:
                    failed[run_id] = f"{type(error).__name__}: {error}"
                else:
                    completed.add(run_id)
            if ready:
                report("running", memory_available(), shutil.disk_usage(output).free)
    report("failed" if failed else "finished", memory_available(), shutil.disk_usage(output).free)
    return 1 if failed else 0


def validate_adapter(rows, calibration):
    class FixedMap:
        def power(self, t1, t2):
            return 20., 5.

    free = pilot.Protocol("F", "free")
    estimator = ScaledPilotModel(calibration, pilot.Scenario("nominal", 0), free,
                                 cooling=FixedMap())
    t1, t2, tf = 90., 30., 35.
    state = [pilot.np.interp(temp, estimator.grid, table)
             for temp, table in zip((t1, t2, tf), estimator.enthalpies)]
    expected = tuple(calibration["cases"]["loaded"][key]
                     for key in ("stage1_area_m2", "stage2_area_m2"))
    baseline = estimator.powers(state, 0., None)[6:8]
    for case, factors in (("A1minus", (0., 1.)), ("A1plus", (2., 1.)),
                          ("A2minus", (1., 0.)), ("A2plus", (1., 2.))):
        row = next(r for r in rows if r["stage"] == "S1" and r["scenario_id"] == case)
        generator = ScaledPilotModel(calibration, scenario_from_row(row), free,
                                     cooling=FixedMap())
        actual = generator.powers(state, 0., None)[6:8]
        if (not all(isclose(a, b * f, abs_tol=1e-12)
                    for a, b, f in zip(actual, baseline, factors))
                or tuple(estimator.areas[:2]) != expected):
            raise ValueError(f"Не прошла проверка независимых притоков {case}")
    nominal = next(r for r in rows if r["stage"] == "S1" and r["scenario_id"] == "N")
    perturbed = next(r for r in rows if r["stage"] == "S1" and r["scenario_id"] == "A2plus"
                     and r["seed"] == nominal["seed"])
    first = pilot.observation_grid(scenario_from_row(nominal), 400.)
    second = pilot.observation_grid(scenario_from_row(perturbed), 400.)
    if (not all(pilot.np.array_equal(a, b) for a, b in zip(first[1:], second[1:]))
            or not all(pilot.np.array_equal(first[0][k], second[0][k], equal_nan=True)
                       for k in first[0])
            or not first[3][96] or first[0]["temperature_delivery_s"][19] < 7.9):
        raise ValueError("Нарушена парность наблюдений O0")
    if (available_slots(0, 128, 286 * GIB, 188 * GIB) != 95
            or available_slots(0, 128, 48 * GIB, 188 * GIB) != 0
            or available_slots(0, 128, 286 * GIB, 30 * GIB) != 0):
        raise ValueError("Нарушены ограничения памяти или диска")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="OpenScience stage1 CSV")
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=CPU_LIMIT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.calibration.name != "calibration.json":
        parser.error("Имя калибровочного файла должно быть calibration.json")
    if not 1 <= args.workers <= CPU_LIMIT:
        parser.error(f"Число процессов должно лежать в диапазоне 1–{CPU_LIMIT}")
    calibration_file = args.calibration.resolve()
    calibration = json.loads(calibration_file.read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Разрешена только калибровка test_only")
    if pilot.file_hash(args.input) != S1_SHA256:
        raise ValueError("SHA-256 входного CSV OpenScience S1 не совпадает")
    rows = build_matrix(args.input)
    manifest = make_manifest(rows, args.input, calibration_file)
    if args.validate_only:
        validate_adapter(rows, calibration)
        print(json.dumps({"stage_counts": STAGE_COUNTS, "total": len(rows),
                          "input_sha256": manifest["input_sha256"],
                          "calibration_sha256": manifest["calibration_sha256"],
                          "checks": ["independent_A1_A2", "nominal_estimator", "paired_O0",
                                     "RAM_disk_reserves"]}))
        return 0
    if not hasattr(os, "sched_getaffinity"):
        parser.error("Расчёт матрицы поддерживается только на Linux")
    workers = min(args.workers, len(os.sched_getaffinity(0)))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = freeze_manifest(output, manifest)
        print(f"Зафиксировано {len(rows)} прогонов, манифест {digest}", flush=True)
        return run_matrix(rows, calibration, output, workers, digest)


if __name__ == "__main__":
    raise SystemExit(main())
