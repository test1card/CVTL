"""Repeat the documented offline cooldown at 50 and 100 kg of virtual OFHC."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from contact_mass import COMPLETE, CONTACTS_K_W, LOADED, ContactScenario, summarize_mass
from model import ColdStorage
from run import NODES, OBSERVATION_STEP_S, TRUTH_COLUMNS, case_summary, integrate
from run import write_case, write_json
from wirths import CoupledMap


MASSES_KG = (50., 100.)
SAME_GRID_METRICS = ("worst_isothermal_bias_fraction", "max_drift_k",
                     "max_contact_spread_heater_w", "final_contact_spread_heater_w")


def simulate(reference, base_masses, amplitude):
    copper, cooling = ContactScenario(reference), CoupledMap()
    storage = ColdStorage(copper, base_masses[1], amplitude)
    results = {}
    for mass in MASSES_KG:
        masses = base_masses.copy()
        masses[3] = mass
        results[mass] = integrate(copper, cooling, masses, LOADED, OBSERVATION_STEP_S, storage)
        print(f"R293={reference:g}, масса={mass:g}: {results[mass][1]}", flush=True)
    return results


def write_truth(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(TRUTH_COLUMNS)
        writer.writerows(rows.tolist())


def run(base, output):
    calibration = json.loads((base / "calibration.json").read_text())
    prior = json.loads((base / "private/study.json").read_text())
    if calibration["profile"] != "test_only" or calibration["cases"]["loaded"] != LOADED:
        raise ValueError("Требуется прежняя калибровка test_only с тем же нагруженным режимом")
    base_masses = np.array([calibration["mass_kg"][node] for node in NODES])
    amplitude = calibration["stage2_extra_capacity_j_k"]
    with ProcessPoolExecutor(max_workers=len(CONTACTS_K_W)) as executor:
        jobs = [executor.submit(simulate, reference, base_masses, amplitude)
                for reference in CONTACTS_K_W]
        groups = [job.result() for job in jobs]

    output.mkdir()
    copper, cooling = ContactScenario(CONTACTS_K_W[1]), CoupledMap()
    storage = ColdStorage(copper, base_masses[1], amplitude)
    summary, integration = [], {}
    for mass in MASSES_KG:
        label = f"{mass:g}"
        runs = [group[mass] for group in groups]
        current = summarize_mass(mass, runs, copper)
        previous = next(row for row in prior["mass_summary"] if row["mass_kg"] == mass)
        np.testing.assert_allclose([current[key] for key in SAME_GRID_METRICS],
                                   [previous[key] for key in SAME_GRID_METRICS],
                                   rtol=1e-10, atol=1e-12)
        summary.append(current)
        folder = output / label
        (folder / "private").mkdir(parents=True)
        (folder / "observations").mkdir()
        masses = base_masses.copy()
        masses[3] = mass
        coarse = runs[1]
        fine = integrate(copper, cooling, masses, LOADED, OBSERVATION_STEP_S/2, storage)
        integration[label] = case_summary(cooling, coarse, fine)
        write_case(folder, "loaded", coarse[0])
        for index in (0, 2):
            write_truth(folder / "private" / f"contact-{CONTACTS_K_W[index]:g}.csv", runs[index][0])
        write_json(folder / "calibration.json", {
            **calibration, "mass_kg": {**calibration["mass_kg"], "vtn": mass},
        })
    write_json(output / "summary.json", {"mass_summary": summary, "integration": integration})
    return (all(case["status"] in COMPLETE for row in summary for case in row["contact_cases"])
            and all(result["refined_status"] == result["status"]
                    and result["convergence"]["pass"] and result["map_forward_residual"]["pass"]
                    for result in integration.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.base, args.output) else 1)
