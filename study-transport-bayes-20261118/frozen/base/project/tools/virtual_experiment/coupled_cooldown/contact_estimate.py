"""Estimate absolute cooling and paired energy differences from observations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from estimate import estimate_case, read_observations
from model import ColdStorage, Copper, radiation


CASES = ("loaded", "passive")
PAIR_LEVELS_K = (100.0, 50.0, 20.0, 10.0, 6.0)
ABSOLUTE_FIELDS = ("begin_s", "end_s", "stage1_k", "stage2_k", "cooling_w")


def first_downward_crossings(observations, levels=PAIR_LEVELS_K):
    """Interpolate the first arrival from strictly above each temperature."""
    cold = observations[:, 2]
    crossings = {}
    for level in levels:
        indices = np.flatnonzero((cold[:-1] > level) & (cold[1:] <= level))
        if not len(indices):
            crossings[level] = None
            continue
        i = indices[0]
        fraction = (cold[i] - level) / (cold[i] - cold[i + 1])
        row = observations[i] + fraction * (observations[i + 1] - observations[i])
        row[2] = level
        crossings[level] = row
    return crossings


def segment_balance(observations, begin, end, copper, fixture_mass_kg, area):
    """Integrate with the crossing rows inserted at the segment boundaries."""
    if begin is None or end is None or end[0] <= begin[0]:
        return None
    time = observations[:, 0]
    interior = observations[(time > begin[0]) & (time < end[0])]
    segment = np.vstack((begin, interior, end))
    elapsed = end[0] - begin[0]
    return {
        "begin_s": float(begin[0]),
        "end_s": float(end[0]),
        "average_stage1_k": float(np.trapezoid(segment[:, 1], segment[:, 0]) / elapsed),
        "heater_energy_j": float(end[5] - begin[5]),
        "radiation_energy_j": float(np.trapezoid(radiation(segment[:, 2], area), segment[:, 0])),
        "fixture_enthalpy_change_j": float(
            fixture_mass_kg * (copper.specific_enthalpy(end[3]) - copper.specific_enthalpy(begin[3]))
        ),
    }


def estimate_paired(observations, copper, fixture_mass_kg, areas, levels=PAIR_LEVELS_K):
    crossings = {
        case: first_downward_crossings(observations[case], levels) for case in CASES
    }
    paired = []
    for upper, lower in zip(levels[:-1], levels[1:], strict=True):
        segments = {
            case: segment_balance(observations[case], crossings[case][upper],
                                  crossings[case][lower], copper, fixture_mass_kg, areas[case])
            for case in CASES
        }
        loaded, passive = (segments[case] for case in CASES)
        difference = None
        if loaded is not None and passive is not None:
            # Both paths start and end at the same stage2 temperatures.
            # Their stage2 enthalpy changes cancel in the energy difference.
            difference = (
                (loaded["heater_energy_j"] - passive["heater_energy_j"])
                + (loaded["radiation_energy_j"] - passive["radiation_energy_j"])
                - (loaded["fixture_enthalpy_change_j"] - passive["fixture_enthalpy_change_j"])
            )
        paired.append({
            "upper_k": upper,
            "lower_k": lower,
            "status": "matched" if difference is not None else "not_reached",
            **segments,
            "difference_energy_j": difference,
        })
    return paired


def estimate_absolute(observations, copper, masses, areas, amplitude):
    storage = None if amplitude == 0 else ColdStorage(copper, masses["stage2"], amplitude)
    absolute = {
        case: [dict(zip(ABSOLUTE_FIELDS, map(float, row[1:]), strict=True))
               for row in estimate_case(case, observations[case], copper, masses, areas[case], storage)]
        for case in CASES
    }
    # Each corner uses the same observed trajectory and varies only the
    # enthalpy correction and the radiating area used in the balance.
    corners = [
        [float(row[-1]) for row in estimate_case("loaded", observations["loaded"],
                                               copper, masses, area, corner_storage)]
        for area in (0, 2 * areas["loaded"])
        for corner_storage in (None, storage)
    ]
    for row, values in zip(absolute["loaded"], zip(*corners, strict=True), strict=True):
        row["lower_w"] = min(values)
        row["upper_w"] = max(values)
    return absolute


def estimate(public, catalog):
    calibration = json.loads((public / "calibration.json").read_text())
    masses = calibration["mass_kg"]
    areas = {case: calibration["cases"][case]["stage2_area_m2"] for case in CASES}
    observations = {
        case: read_observations(public / "observations" / f"{case}.csv") for case in CASES
    }
    copper = Copper(catalog)
    payload = {
        "absolute": estimate_absolute(observations, copper, masses, areas,
                                      calibration["stage2_extra_capacity_j_k"]),
        "paired": estimate_paired(observations, copper, masses["fixture"], areas),
    }
    path = public / "estimates.json"
    with path.open("x") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    digest = sha256(path.read_bytes()).hexdigest()
    with path.with_suffix(".sha256").open("x") as file:
        file.write(digest + "\n")
    print(f"SHA-256 оценки {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    estimate(args.public, args.catalog)


if __name__ == "__main__":
    main()
