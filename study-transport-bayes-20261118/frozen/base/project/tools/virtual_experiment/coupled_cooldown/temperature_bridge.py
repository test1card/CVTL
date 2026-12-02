"""Select a test-only temperature-dependent bridge and reproduce its power steps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from bridge_analysis import LEVELS_K, STEP_FIELDS, applied_power, bridge_power
from model import BRIDGE_REFERENCE_CONDUCTANCE_W_K, ColdStorage, Copper
from report import first_cooling_crossing, read_trace
from run import (
    CASES, CATALOG, HEATER_MAX_W, NODES, OBSERVATION_STEP_S, TRUTH_COLUMNS,
    case_summary, integrate, write_json,
)
from wirths import CoupledMap


COLD_CONDUCTANCE_W_K = BRIDGE_REFERENCE_CONDUCTANCE_W_K
TAPER_LOWER_K = 8.
WARM_CONDUCTANCES_W_K = (.012, .015, .018, .021, .024)
TAPER_UPPER_VALUES_K = (20., 30., 40.)
CROSSING_TOLERANCE_S = 1.
REPLAY_TOLERANCE_W = 1e-9
REQUIRED_LEVELS = ("50", "20", "6")


def profile_conductance(temperature_k, warm_conductance_w_k, taper_upper_k):
    if temperature_k <= TAPER_LOWER_K:
        return COLD_CONDUCTANCE_W_K
    if temperature_k >= taper_upper_k:
        return warm_conductance_w_k
    s = (temperature_k - TAPER_LOWER_K) / (taper_upper_k - TAPER_LOWER_K)
    return COLD_CONDUCTANCE_W_K + (warm_conductance_w_k - COLD_CONDUCTANCE_W_K)*s*s*(3 - 2*s)


def multiplier(warm_conductance_w_k, taper_upper_k):
    def evaluate(temperature_k):
        return profile_conductance(temperature_k, warm_conductance_w_k,
                                   taper_upper_k) / COLD_CONDUCTANCE_W_K
    return evaluate


def sweep_warm(warm, masses, amplitude, case):
    copper, cooling = Copper(CATALOG), CoupledMap()
    storage = ColdStorage(copper, masses[1], amplitude)
    results = []
    for upper in TAPER_UPPER_VALUES_K:
        result = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S, storage,
                           bridge_multiplier=multiplier(warm, upper))
        results.append((warm, upper, result))
        print(f"G={warm:.3f}, T_hi={upper:g}: {result[1]}", flush=True)
    return results


def structured(result):
    return np.rec.fromarrays(result[0].T, names=TRUTH_COLUMNS)


def summarize(result):
    trace = structured(result)
    crossings = {}
    for level in LEVELS_K:
        crossing = first_cooling_crossing(trace, level, ("time_s",))
        crossings[str(level)] = None if crossing is None else crossing["time_s"]
    upper, lower = crossings["50"], crossings["20"]
    return {
        "status": result[1],
        "stop_detail": result[2],
        "crossings_s": crossings,
        "warm_duration_s": None if upper is None or lower is None else lower - upper,
        "last_stage2_k": float(trace["stage2_k"][-1]),
        "last_time_s": float(trace["time_s"][-1]),
        "peak_applied_w": float(trace["heater_w"].max()),
        "peak_request_w": float(trace["requested_heat_w"].max()),
        "min_request_w": float(trace["requested_heat_w"].min()),
        "limited_intervals": int(trace["limited"].sum()),
        "heater_energy_j": float(trace["heater_energy_j"][-1]),
    }


def rejection_reasons(metrics, baseline_duration_s):
    reasons = []
    if metrics["status"] not in ("horizon", "stage2_target"):
        reasons.append("out_of_domain")
    if any(metrics["crossings_s"][level] is None for level in REQUIRED_LEVELS):
        reasons.append("missing_temperature_crossing")
    duration = metrics["warm_duration_s"]
    if duration is not None and duration <= baseline_duration_s:
        reasons.append("warm_interval_not_slower")
    if (metrics["limited_intervals"] or metrics["min_request_w"] < 0.
            or metrics["peak_request_w"] > HEATER_MAX_W):
        reasons.append("heater_limit")
    return reasons


def export_steps(writer, label, result, copper, conductance):
    trace = structured(result)
    g_ref = np.array([conductance(t) for t in trace["stage2_k"]])
    integral, request = bridge_power(copper, g_ref, trace["vtn_k"], trace["fixture_k"])
    np.testing.assert_allclose(request, trace["requested_heat_w"], rtol=0, atol=REPLAY_TOLERANCE_W)
    np.testing.assert_allclose(applied_power(request), trace["heater_w"],
                               rtol=0, atol=REPLAY_TOLERANCE_W)
    net = trace["stage2_cooling_w"] - trace["fixture_contact_w"] - trace["stage2_radiation_w"]
    writer.writerows(
        (label, i, g_ref[i], *(row[field] for field in STEP_FIELDS), integral[i], net[i])
        for i, row in enumerate(trace)
    )
    examples = {}
    for level in (50, 20):
        indices = np.flatnonzero(trace["stage2_k"] <= level)
        if not len(indices):
            continue
        i = int(indices[0])
        examples[str(level)] = {
            "step": i, "g_ref_w_k": float(g_ref[i]), "bridge_integral_w_per_m": float(integral[i]),
            **{field: float(trace[field][i]) for field in STEP_FIELDS},
        }
        if i + 1 < len(trace):
            examples[str(level)].update(
                requested_energy_next_interval_j=float(
                    trace["requested_heat_energy_j"][i+1] - trace["requested_heat_energy_j"][i]),
                applied_energy_next_interval_j=float(
                    trace["heater_energy_j"][i+1] - trace["heater_energy_j"][i]),
                vtn_next_k=float(trace["vtn_k"][i+1]),
            )
    return examples


def run(base, output):
    calibration = json.loads((base / "calibration.json").read_text())
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    case = calibration["cases"]["loaded"]
    amplitude = calibration["stage2_extra_capacity_j_k"]
    if calibration["profile"] != "test_only" or case != CASES["vtn-radiation"] or masses[-1] != 5.:
        raise ValueError("Требуется исходный архив ВТН 5 кг с прежним излучением")
    copper, cooling = Copper(CATALOG), CoupledMap()
    storage = ColdStorage(copper, masses[1], amplitude)
    baseline = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S, storage)
    saved = read_trace(base / "private/loaded.csv")
    np.testing.assert_array_equal(baseline[0], np.column_stack([saved[name] for name in TRUTH_COLUMNS]))
    cases = {"baseline": summarize(baseline)}
    baseline_duration = cases["baseline"]["warm_duration_s"]
    if baseline_duration is None:
        raise ValueError("В исходной траектории отсутствует участок 50→20 К")
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(sweep_warm, warm, masses, amplitude, case)
                for warm in WARM_CONDUCTANCES_W_K]
        trials = [entry for job in jobs for entry in job.result()]
    candidates, eligible = [], []
    for warm, upper, result in trials:
        metrics = summarize(result)
        entry = {"warm_conductance_w_k": warm, "taper_upper_k": upper, **metrics,
                 "rejections": rejection_reasons(metrics, baseline_duration)}
        candidates.append(entry)
        if not entry["rejections"]:
            eligible.append((entry, result))
    output.mkdir()
    summary = {
        "profile": "test_only",
        "vtn_mass_kg": float(masses[-1]),
        "k300_w_m_k": float(copper.conductivity[-1]),
        "heater_limit_w": HEATER_MAX_W,
        "cold_conductance_w_k": COLD_CONDUCTANCE_W_K,
        "taper_lower_k": TAPER_LOWER_K,
        "baseline_matches_archive": True,
        "cases": cases,
        "candidates": candidates,
        "chosen": None,
        "verified": False,
    }
    if not eligible:
        write_json(output / "profile-summary.json", summary)
        return False
    chosen, selected = max(eligible, key=lambda pair: (
        pair[0]["warm_duration_s"], -pair[0]["peak_applied_w"],
    ))
    warm, upper = chosen["warm_conductance_w_k"], chosen["taper_upper_k"]
    refined = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S/2, storage,
                        bridge_multiplier=multiplier(warm, upper))
    fine = summarize(refined)
    integration = case_summary(cooling, selected, refined)
    crossing_errors = {}
    for level in REQUIRED_LEVELS:
        reference, check = chosen["crossings_s"][level], fine["crossings_s"][level]
        crossing_errors[level] = None if check is None else abs(reference-check)
    fine_rejections = rejection_reasons(fine, baseline_duration)
    verified = (not fine_rejections and integration["convergence"]["pass"]
                and integration["map_forward_residual"]["pass"]
                and all(error is not None and error <= CROSSING_TOLERANCE_S
                        for error in crossing_errors.values()))
    cases["selected"] = chosen
    summary.update(chosen=chosen, integration=integration, crossing_errors_s=crossing_errors,
                   refined_rejections=fine_rejections, verified=verified)
    with (output / "profile-steps.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "step", "g_ref_w_k", *STEP_FIELDS, "bridge_integral_w_per_m",
                         "net_stage2_cooling_w"))
        summary["example_steps"] = {
            "baseline": export_steps(writer, "baseline", baseline, copper,
                                     lambda _: COLD_CONDUCTANCE_W_K),
            "selected": export_steps(writer, "selected", selected, copper,
                                     lambda t: profile_conductance(t, warm, upper)),
        }
    write_json(output / "profile-summary.json", summary)
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.base, args.output) else 1)
