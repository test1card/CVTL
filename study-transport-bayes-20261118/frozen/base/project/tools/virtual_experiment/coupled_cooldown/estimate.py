"""Estimate the window-average net cooling from synthetic observations alone."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from model import ColdStorage, Copper, radiation


CASES = ("reference", "vtn", "vtn-radiation")
OBSERVATION_FIELDS = ("time_s", "stage1_k", "stage2_k", "fixture_k", "vtn_k", "heater_energy_j")
WINDOW_S = 12.0
STEPS_PER_WINDOW = 30


def read_observations(path: Path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != OBSERVATION_FIELDS:
            raise ValueError("Наблюдения содержат неожиданные поля")
        observations = np.array([[float(row[key]) for key in OBSERVATION_FIELDS] for row in reader])
    if (observations.ndim != 2 or not np.isfinite(observations).all()
            or observations[0, 0] != 0 or not np.allclose(np.diff(observations[:, 0]), .4)
            or np.any(np.diff(observations[:, -1]) < 0)):
        raise ValueError("Недопустимые наблюдения")
    return observations


def estimate_case(case, observations, copper, masses, area, cold_storage=None):
    time, warm, cold, fixture, _, heat = observations.T
    stage2 = copper if cold_storage is None else cold_storage
    stored = (masses["stage2"] * stage2.specific_enthalpy(cold)
              + masses["fixture"] * copper.specific_enthalpy(fixture))
    differential_load = radiation(cold, area)
    for left in range(0, len(time)-STEPS_PER_WINDOW, STEPS_PER_WINDOW):
        right = left + STEPS_PER_WINDOW
        span = slice(left, right+1)
        elapsed = time[right] - time[left]
        parasitic = np.trapezoid(differential_load[span], time[span])
        cooling = (heat[right] - heat[left] + parasitic - (stored[right]-stored[left])) / elapsed
        yield (case, time[left], time[right],
               np.trapezoid(warm[span], time[span])/elapsed,
               np.trapezoid(cold[span], time[span])/elapsed, cooling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    calibration = json.loads((args.public / "calibration.json").read_text())
    copper = Copper(args.catalog)
    masses = calibration["mass_kg"]
    amplitude = calibration.get("stage2_extra_capacity_j_k")
    storage = None if amplitude is None else ColdStorage(copper, masses["stage2"], amplitude)
    path = args.public / "estimates.csv"
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "begin_s", "end_s", "stage1_k", "stage2_k", "cooling_w"))
        for case in CASES:
            observations = read_observations(args.public / "observations" / f"{case}.csv")
            writer.writerows(estimate_case(case, observations, copper, masses,
                                           calibration["cases"][case]["stage2_area_m2"], storage))
    digest = sha256(path.read_bytes()).hexdigest()
    with path.with_suffix(".sha256").open("x") as file:
        file.write(digest + "\n")
    print(f"SHA-256 оценки {digest}")


if __name__ == "__main__":
    main()
