"""Compare the conditional Chao fits and audit the saved paired energy budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from model import ColdStorage, Copper, cold_storage_weight
from run import CATALOG, NODES, chao_cold_balance, write_json
from wirths import CoupledMap


SEGMENTS_K = ((30., 20.), (20., 10.), (10., 6.))
HEATER_GAIN_FRACTION = .005
RADIATION_AREA_FRACTION = 1.
FIXTURE_ENTHALPY_FRACTION = .06
ENDPOINT_MISMATCH_K = .001


def segment_amplitude(balance, weight_integral_k, reference_amplitude):
    energy = balance["wirths_energy_j"]
    copper_release = balance["ofhc_energy_loss_j"]
    if energy <= 0 or weight_integral_k <= 0:
        raise ValueError("Неположительная энергия карты или интеграл формы")
    extra_release = energy - copper_release
    return {
        **balance,
        "weight_integral_k": weight_integral_k,
        "amplitude_j_k": extra_release / weight_integral_k,
        "extra_energy_fraction": extra_release / energy,
        "reference_release_minus_wirths_j": copper_release
        + reference_amplitude*weight_integral_k - energy,
    }


def pair_budget(pair, boundary_mismatch_j):
    loaded, passive = pair["loaded"], pair["passive"]
    heater, radiation, fixture = (
        loaded[field] - passive[field] for field in (
            "heater_energy_j", "radiation_energy_j", "fixture_enthalpy_change_j",
        )
    )
    difference = heater + radiation - fixture
    contributions = {
        "heater_gain": abs(heater) * HEATER_GAIN_FRACTION,
        "radiation_area": abs(radiation) * RADIATION_AREA_FRACTION,
        "fixture_enthalpy": abs(fixture) * FIXTURE_ENTHALPY_FRACTION,
        "stage2_endpoint_mismatch": boundary_mismatch_j,
    }
    conservative_sum = sum(contributions.values())
    return {
        "difference_heater_energy_j": heater,
        "difference_radiation_energy_j": radiation,
        "difference_fixture_enthalpy_change_j": fixture,
        "difference_energy_j": difference,
        "contributions_j": contributions,
        "conservative_sum_j": conservative_sum,
        "relative_fraction": conservative_sum/abs(difference) if difference else None,
    }


def audit(base, paired_report, output):
    calibration = json.loads((base / "calibration.json").read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Требуется сценарная калибровка test_only")
    copper, cooling = Copper(CATALOG), CoupledMap()
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    amplitude = calibration["stage2_extra_capacity_j_k"]
    segments = []
    for upper, lower in SEGMENTS_K:
        balance = chao_cold_balance(copper, cooling, masses, upper, lower)
        grid = copper.grid_k[(copper.grid_k >= lower) & (copper.grid_k <= upper)]
        integral = float(np.trapezoid(cold_storage_weight(grid), grid))
        segments.append(segment_amplitude(balance, integral, amplitude))
    np.testing.assert_allclose(segments[1]["amplitude_j_k"], amplitude, rtol=0, atol=1e-9)

    report = json.loads(paired_report.read_text())
    pair = next(row for row in report["paired"]
                if row["upper_k"] == 10 and row["lower_k"] == 6 and row["status"] == "matched")
    cold = ColdStorage(copper, masses[1], amplitude)
    bounds = {}
    for endpoint in (pair["upper_k"], pair["lower_k"]):
        h = cold.specific_enthalpy(endpoint)
        bounds[str(endpoint)] = float(masses[1] * np.max(abs(cold.specific_enthalpy(
            np.array([endpoint-ENDPOINT_MISMATCH_K, endpoint+ENDPOINT_MISMATCH_K])
        ) - h)))
    budget = pair_budget(pair, sum(bounds.values()))
    np.testing.assert_allclose(budget["difference_energy_j"], pair["difference_energy_j"],
                               rtol=0, atol=1e-9)
    budget.update({
        "temperature_interval_k": [pair["upper_k"], pair["lower_k"]],
        "truth_difference_energy_j": pair["truth_difference_energy_j"],
        "numerical_residual_j": pair["difference_error_j"],
        "endpoint_contributions_j": bounds,
        "scenario_inputs": {
            "common_heater_gain_fraction": HEATER_GAIN_FRACTION,
            "common_radiation_area_fraction": RADIATION_AREA_FRACTION,
            "common_fixture_enthalpy_fraction": FIXTURE_ENTHALPY_FRACTION,
            "inter_record_mismatch_k_each_endpoint": ENDPOINT_MISMATCH_K,
        },
    })
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "method-anchors.json", {
        "profile": "test_only",
        "reference_amplitude_j_k": amplitude,
        "model_stage2_capacity_at_10k_j_k": float(cold.specific_heat_capacity(10.) * masses[1]),
        "conditional_segments": segments,
        "paired_scenario_budget": budget,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("paired_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.base, args.paired_report, args.output)
