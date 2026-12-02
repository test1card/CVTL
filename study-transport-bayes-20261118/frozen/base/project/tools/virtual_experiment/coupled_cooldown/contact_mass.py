"""Run the offline mass/contact grid and prepare the loaded/passive observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from model import BRIDGE_REFERENCE_CONDUCTANCE_W_K, CONTACT_REFERENCE_RESISTANCE_K_W
from model import ColdStorage, Copper
from run import (
    CASES, CATALOG, OBSERVATION_STEP_S, TRUTH_COLUMNS, calibrate, case_summary,
    fit_cold_storage, integrate, write_case, write_json,
)
from wirths import CoupledMap


MASSES_KG = (1., 2., 5., 10., 20., 50., 100., None)
CONTACTS_K_W = (2.25, CONTACT_REFERENCE_RESISTANCE_K_W, 3.75)
LOADED = CASES["vtn-radiation"]
PASSIVE = dict(LOADED, vtn_enabled=False)
COLD_LIMIT_K = 50.
LOAD_BIAS_LIMIT = .01
COMPLETE = ("horizon", "stage2_target")
COLUMN = {name: index for index, name in enumerate(TRUTH_COLUMNS)}


class ContactScenario(Copper):
    """Vary the reference resistance while retaining its temperature law."""

    def __init__(self, reference_k_w):
        super().__init__(CATALOG)
        self.contact_ratio = reference_k_w / CONTACT_REFERENCE_RESISTANCE_K_W

    def contact(self, stage2_k, fixture_k):
        force, resistance, heat = super().contact(stage2_k, fixture_k)
        return force, resistance * self.contact_ratio, heat / self.contact_ratio


def trajectory_diagnostics(rows, copper):
    time, t2, tf, tv, request, resistance = (
        rows[:, COLUMN[field]] for field in (
            "time_s", "stage2_k", "fixture_k", "vtn_k", "requested_heat_w",
            "contact_resistance_k_w",
        )
    )
    factor = BRIDGE_REFERENCE_CONDUCTANCE_W_K / copper.conductivity[-1]
    f_integral = np.interp(tf, copper.grid_k, copper.conductivity_integral)
    cold_integral = np.interp(t2, copper.grid_k, copper.conductivity_integral)
    frozen_request = factor * (copper.conductivity_integral[-1] - f_integral)
    feedback = factor * (f_integral - cold_integral)
    local_conductance = factor * np.interp(tf, copper.grid_k, copper.conductivity)
    cold = t2 <= COLD_LIMIT_K
    bias = None
    if cold.any() and np.all(frozen_request[cold] > 0):
        bias = float(np.max(np.abs(frozen_request[cold] - request[cold]) / frozen_request[cold]))
    return {
        "worst_isothermal_bias_fraction": bias,
        "cold_start_s": float(time[cold][0]) if cold.any() else None,
        "covered_until_s": float(time[-1]),
        "min_stage2_k": float(t2.min()),
        "max_drift_k": float(300. - tv.min()),
        "max_contact_ratio": float(np.max(resistance * local_conductance)),
        "final_contact_ratio": float((resistance * local_conductance)[-1]),
        "max_feedback_difference_w": float(np.max(np.abs(feedback))),
        "final_feedback_difference_w": float(feedback[-1]),
    }


def summarize_mass(mass, runs, copper):
    details = []
    for reference, (rows, status, _, _, _) in zip(CONTACTS_K_W, runs, strict=True):
        details.append({"reference_k_w": reference, "status": status,
                        **trajectory_diagnostics(rows, copper)})
    biases = [detail["worst_isothermal_bias_fraction"] for detail in details]
    complete = all(detail["status"] in COMPLETE for detail in details)
    count = min(len(result[0]) for result in runs)
    time = runs[0][0][:count, COLUMN["time_s"]]
    for result in runs[1:]:
        if not np.array_equal(time, result[0][:count, COLUMN["time_s"]]):
            raise ValueError("Временные сетки контактных сценариев различаются")
    heater, fixture = (
        np.ptp([result[0][:count, COLUMN[field]] for result in runs], axis=0)
        for field in ("heater_w", "fixture_k")
    )
    return {
        "mass_kg": mass,
        "worst_isothermal_bias_fraction": (
            max(biases) if complete and None not in biases else None
        ),
        "contact_common_until_s": float(time[-1]),
        "max_contact_spread_heater_w": float(heater.max()),
        "final_contact_spread_heater_w": float(heater[-1]),
        "max_contact_spread_fixture_k": float(fixture.max()),
        "final_contact_spread_fixture_k": float(fixture[-1]),
        "max_contact_ratio": max(detail["max_contact_ratio"] for detail in details),
        "max_drift_k": max(detail["max_drift_k"] for detail in details),
        "contact_cases": details,
    }


def choose_mass(summary):
    return min((row["mass_kg"] for row in summary
                if row["mass_kg"] is not None
                and row["worst_isothermal_bias_fraction"] is not None
                and row["worst_isothermal_bias_fraction"] <= LOAD_BIAS_LIMIT), default=None)


def simulate_contacts(reference, mass_array, amplitude):
    copper, cooling = ContactScenario(reference), CoupledMap()
    storage = ColdStorage(copper, mass_array[1], amplitude)
    runs = {}
    for mass in MASSES_KG:
        masses = mass_array.copy()
        # The existing enthalpy derivative tends to zero as virtual mass grows.
        masses[3] = np.inf if mass is None else mass
        runs[mass] = integrate(copper, cooling, masses, LOADED, OBSERVATION_STEP_S, storage)
        print(f"R293={reference:g}, mass={mass}: {runs[mass][1]}", flush=True)
    return runs


def run(output):
    copper, cooling = Copper(CATALOG), CoupledMap()
    masses, calibration = calibrate(copper, cooling)
    amplitude, _ = fit_cold_storage(copper, cooling, masses)
    storage = ColdStorage(copper, masses[1], amplitude)
    with ProcessPoolExecutor(max_workers=len(CONTACTS_K_W)) as executor:
        pending = [executor.submit(simulate_contacts, reference, masses, amplitude)
                   for reference in CONTACTS_K_W]
        groups = [future.result() for future in pending]
    summary = [summarize_mass(mass, [group[mass] for group in groups], copper)
               for mass in MASSES_KG]
    qualified = choose_mass(summary)
    chosen = 10. if qualified is None else qualified
    masses[3] = chosen
    loaded = groups[1][chosen]
    passive = integrate(copper, cooling, masses, PASSIVE, OBSERVATION_STEP_S, storage)
    integration = {}
    output.mkdir()
    (output / "observations").mkdir()
    (output / "private").mkdir()
    for name, case, coarse in (("loaded", LOADED, loaded), ("passive", PASSIVE, passive)):
        fine = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S/2, storage)
        integration[name] = case_summary(cooling, coarse, fine)
        write_case(output, name, coarse[0])
    calibration["mass_kg"]["vtn"] = chosen
    calibration.update({
        "profile": "test_only",
        "stage2_extra_capacity_j_k": amplitude,
        "cases": {"loaded": LOADED, "passive": PASSIVE},
    })
    write_json(output / "calibration.json", calibration)
    write_json(output / "private/study.json", {
        "profile": "test_only",
        "chosen_mass_kg": chosen,
        "qualified_mass_kg": qualified,
        "isothermal_bias_limit_fraction": LOAD_BIAS_LIMIT,
        "cold_limit_k": COLD_LIMIT_K,
        "mass_summary": summary,
        "integration": integration,
        "loaded_diagnostics": trajectory_diagnostics(loaded[0], copper),
    })
    return all(result["status"] in COMPLETE and result["refined_status"] == result["status"]
               and result["convergence"]["pass"] and result["map_forward_residual"]["pass"]
               for result in integration.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    raise SystemExit(0 if run(parser.parse_args().output) else 1)
