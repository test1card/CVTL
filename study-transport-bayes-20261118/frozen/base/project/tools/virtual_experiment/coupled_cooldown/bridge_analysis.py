"""Replay every saved VTN power and compare two offline bridge conductances."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from model import BRIDGE_REFERENCE_CONDUCTANCE_W_K, ColdStorage, Copper
from report import first_cooling_crossing, read_trace
from run import (
    CASES, CATALOG, HEATER_MAX_W, NODES, OBSERVATION_STEP_S, TRUTH_COLUMNS,
    case_summary, integrate, write_json,
)
from wirths import CoupledMap


VARIANTS = {"baseline": BRIDGE_REFERENCE_CONDUCTANCE_W_K, "stronger": .009, "double": .012}
LEVELS_K = (100, 50, 20, 10, 8, 7, 6)
REPLAY_TOLERANCE_W = 1e-9
STEP_FIELDS = (
    "time_s", "stage1_k", "stage2_k", "fixture_k", "vtn_k",
    "requested_heat_w", "heater_w", "fixture_contact_w", "stage2_cooling_w",
    "stage2_radiation_w", "heater_energy_j", "requested_heat_energy_j", "limited",
)


class BridgeCopper(Copper):
    """Keep the reference k(T) curve and change the virtual conductor geometry."""

    def __init__(self, conductance_w_k):
        super().__init__(CATALOG)
        self.geometry_ratio = conductance_w_k / BRIDGE_REFERENCE_CONDUCTANCE_W_K

    def bridge(self, vtn_k, fixture_k):
        return self.geometry_ratio * super().bridge(vtn_k, fixture_k)


def bridge_power(copper, conductance_w_k, vtn_k, fixture_k):
    temperatures = np.asarray([vtn_k, fixture_k])
    if (not np.isfinite(temperatures).all()
            or np.any(temperatures < copper.grid_k[0])
            or np.any(temperatures > copper.grid_k[-1])):
        raise ValueError("Температуры выходят за пределы кривой k(T)")
    warm, cold = np.interp(temperatures, copper.grid_k, copper.conductivity_integral)
    integral = warm - cold
    return integral, integral * (conductance_w_k / copper.conductivity[-1])


def applied_power(request):
    return np.clip(request, 0., HEATER_MAX_W)


def simulate(conductance, masses, amplitude, case):
    copper, cooling = BridgeCopper(conductance), CoupledMap()
    storage = ColdStorage(copper, masses[1], amplitude)
    coarse = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S, storage)
    refined = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S/2, storage)
    print(f"G300={conductance:.3f}: {coarse[1]}", flush=True)
    return np.rec.fromarrays(coarse[0].T, names=TRUTH_COLUMNS), case_summary(cooling, coarse, refined)


def describe_case(writer, label, conductance, trace, integration, copper):
    integral, request = bridge_power(copper, conductance, trace["vtn_k"], trace["fixture_k"])
    actual = applied_power(request)
    request_error = float(np.max(abs(trace["requested_heat_w"] - request)))
    actual_error = float(np.max(abs(trace["heater_w"] - actual)))
    if max(request_error, actual_error) > REPLAY_TOLERANCE_W:
        raise ValueError("Пересчитанная мощность не совпала с сохранённой")
    net = trace["stage2_cooling_w"] - trace["fixture_contact_w"] - trace["stage2_radiation_w"]
    writer.writerows(
        (label, conductance, i, *(row[field] for field in STEP_FIELDS), integral[i], request[i],
         actual[i], net[i]) for i, row in enumerate(trace)
    )
    peak = int(np.argmax(trace["heater_w"]))
    crossings = {
        str(level): first_cooling_crossing(trace, level, ("time_s",))
        for level in LEVELS_K
    }
    crossing_times = {level: value["time_s"] if value is not None else None
                      for level, value in crossings.items()}
    start_cold = crossing_times["50"]
    return {
        "g300_w_k": conductance,
        "area_over_length_m": conductance / float(copper.conductivity[-1]),
        "crossings_s": crossing_times,
        "since_50_k_s": {level: time-start_cold if start_cold is not None and time is not None
                         else None for level, time in crossing_times.items() if int(level) <= 50},
        "integration": integration,
        "sample_count": len(trace),
        "request_replay_max_abs_error_w": request_error,
        "applied_replay_max_abs_error_w": actual_error,
        "peak_step": {"step": peak, **{field: float(trace[field][peak]) for field in STEP_FIELDS},
                      "bridge_integral_w_per_m": float(integral[peak])},
        "last_step": {field: float(trace[field][-1]) for field in STEP_FIELDS},
    }


def run(base, output):
    calibration = json.loads((base / "calibration.json").read_text())
    case = calibration["cases"]["loaded"]
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    if calibration["profile"] != "test_only" or case != CASES["vtn-radiation"] or masses[-1] != 5:
        raise ValueError("Требуется архив test_only ВТН 5 кг с излучением")
    amplitude = calibration["stage2_extra_capacity_j_k"]
    prior = json.loads((base / "private/study.json").read_text())
    traces = {"baseline": (read_trace(base / "private/loaded.csv"),
                           prior["integration"]["loaded"])}
    variants = {label: g for label, g in VARIANTS.items() if label != "baseline"}
    with ProcessPoolExecutor(max_workers=len(variants)) as pool:
        jobs = {label: pool.submit(simulate, conductance, masses, amplitude, case)
                for label, conductance in variants.items()}
        traces.update({label: job.result() for label, job in jobs.items()})
    output.mkdir()
    copper = Copper(CATALOG)
    with (output / "bridge-steps.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "g300_w_k", "step", *STEP_FIELDS, "bridge_integral_w_per_m",
                         "replayed_request_w", "replayed_applied_w", "net_stage2_cooling_w"))
        results = {label: describe_case(writer, label, VARIANTS[label], *trace, copper)
                   for label, trace in traces.items()}
    write_json(output / "bridge-summary.json", {
        "profile": "test_only", "vtn_mass_kg": float(masses[-1]),
        "k300_w_m_k": float(copper.conductivity[-1]), "heater_limit_w": HEATER_MAX_W,
        "cases": results,
    })
    return all(item["status"] in ("horizon", "stage2_target")
               and item["status"] == item["refined_status"]
               and item["convergence"]["pass"] and item["map_forward_residual"]["pass"]
               for _, item in traces.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.base, args.output) else 1)
