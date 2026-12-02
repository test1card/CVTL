"""Generate offline coupled cooldown observations and separately retained truth."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from model import (
    ColdStorage, Copper, FIXTURE_MASS_KG, HeatDomainError, VTN_MASS_KG, cold_balance,
    cold_storage_weight, radiation,
)
from wirths import CoupledMap, OutsideMap


HERE = Path(__file__).resolve().parent
CATALOG = HERE.parents[2] / "data/materials/nist.csv"
CHAO = HERE.parent / "blind_heat_step/kde420_reference.csv"
NODES = ("stage1", "stage2", "fixture", "vtn")
CASES = {
    "reference": dict(stage1_area_m2=0.0, stage2_area_m2=0.0, vtn_enabled=False),
    "vtn": dict(stage1_area_m2=0.0, stage2_area_m2=.000435, vtn_enabled=True),
    "vtn-radiation": dict(stage1_area_m2=.010, stage2_area_m2=.000435, vtn_enabled=True),
}
END_S = 4500.0
TARGET_STAGE2_K = 4.2
OBSERVATION_STEP_S = 0.4
MIN_STEP_S = 0.001
EVENT_TOLERANCE_S = 1e-6
HEATER_MAX_W = 6.0
CONVERGENCE_LIMIT_K = 0.10
FORWARD_RESIDUAL_LIMIT_K = 0.20
OBSERVATION_COLUMNS = (
    "time_s", "stage1_k", "stage2_k", "fixture_k", "vtn_k", "heater_energy_j",
)
TRUTH_COLUMNS = OBSERVATION_COLUMNS + (
    "cooling_energy_j", "requested_heat_energy_j",
    "stage1_cooling_w", "stage2_cooling_w", "fixture_contact_w", "requested_heat_w",
    "heater_w", "stage1_radiation_w", "stage2_radiation_w", "preload_n",
    "contact_resistance_k_w", "limited",
)


def calibrate(copper, cooling):
    chao = np.loadtxt(CHAO, delimiter=",", skiprows=1)
    minutes = chao[:, 0] * 60
    warm = chao[(minutes >= 20-.001) & (minutes <= 35+.001)]
    if len(warm) < 2 or not np.all(np.diff(warm[:, 0]) > 0):
        raise ValueError("Недостаточная или немонотонная калибровочная запись")
    powers = np.asarray([cooling.power(t1, t2) for t1, t2 in warm[:, 1:]])
    net_j = np.trapezoid(powers, warm[:, 0]*3600, axis=0)
    delta_j_kg = copper.specific_enthalpy(warm[0, 1:]) - copper.specific_enthalpy(warm[-1, 1:])
    warm_mass, cold_mass = net_j / delta_j_kg
    masses = np.asarray([warm_mass, cold_mass-FIXTURE_MASS_KG, FIXTURE_MASS_KG, VTN_MASS_KG])
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Калибровка дала неположительную массу")
    return masses, {
        "mass_kg": dict(zip(NODES, masses.tolist(), strict=True)),
        "combined_cold_mass_kg": float(cold_mass),
        "calibration_rows": len(warm),
        "calibration_interval_min": [20, 35],
        "calibration_net_cooling_energy_j": net_j.tolist(),
        "chao_reference_sha256": sha256(CHAO.read_bytes()).hexdigest(),
        "cases": CASES,
    }


def chao_cold_balance(copper, cooling, masses, upper_k, lower_k):
    chao = np.loadtxt(CHAO, delimiter=",", skiprows=1)
    chao[:, 0] *= 3600

    def crossing(target_k):
        cold = chao[:, 2]
        indices = np.flatnonzero((cold[:-1] > target_k) & (cold[1:] <= target_k))
        if not len(indices):
            raise ValueError(f"Нет пересечения {target_k:g} К в оцифровке Chao")
        i = indices[0]
        weight = (cold[i] - target_k) / (cold[i] - cold[i+1])
        point = chao[i] + weight * (chao[i+1] - chao[i])
        point[2] = target_k
        return point

    start, end = crossing(upper_k), crossing(lower_k)
    if start[0] >= end[0]:
        raise ValueError("Недопустимый интервал охлаждения Chao")
    inside = (chao[:, 0] > start[0]) & (chao[:, 0] < end[0])
    segment = np.vstack((start, chao[inside], end))
    powers = [cooling.power(t1, t2)[1] for _, t1, t2 in segment]
    copper_loss = sum(masses[1:3]) * (
        copper.specific_enthalpy(upper_k) - copper.specific_enthalpy(lower_k)
    )
    return {
        "interval_k": [upper_k, lower_k],
        "elapsed_s": float(end[0] - start[0]),
        "wirths_energy_j": float(np.trapezoid(powers, segment[:, 0])),
        "ofhc_energy_loss_j": float(copper_loss),
    }


def fit_cold_storage(copper, cooling, masses):
    balance = chao_cold_balance(copper, cooling, masses, 20., 10.)
    grid = copper.grid_k[(copper.grid_k >= 10.) & (copper.grid_k <= 20.)]
    weight_integral = np.trapezoid(cold_storage_weight(grid), grid)
    amplitude = (balance["wirths_energy_j"] - balance["ofhc_energy_loss_j"]) / weight_integral
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Баланс Chao не дал положительную поправку энтальпии")
    return float(amplitude), balance


def stage2_power_factor(temperature_k):
    fraction = min(max((40. - temperature_k) / 20., 0.), 1.)
    return 1. + fraction**2 * (3. - 2. * fraction) / 3.


def applied_heater(requested, ceiling_w=HEATER_MAX_W):
    heater = max(requested, 0.)
    return heater if ceiling_w is None else min(heater, ceiling_w)


def rates(state, copper, cooling, masses, case, cold_storage=None, boost_stage2=False,
          *, bridge_multiplier=None, heater_ceiling_w=HEATER_MAX_W):
    # The first four coordinates are specific enthalpies. The last three
    # integrate actual heater, available stage2 cooling and requested heat.
    if cold_storage is None:
        temperatures = copper.temperature(state[:4])
    else:
        temperatures = np.empty(4)
        temperatures[[0, 2, 3]] = copper.temperature(state[[0, 2, 3]])
        temperatures[1] = cold_storage.temperature(state[1])
    stage1_k, stage2_k, fixture_k, vtn_k = temperatures
    b1, b2 = cooling.power(stage1_k, stage2_k)
    if boost_stage2:
        b2 *= stage2_power_factor(stage2_k)
    force, resistance, contact = copper.contact(stage2_k, fixture_k)
    requested = copper.bridge(vtn_k, fixture_k) if case["vtn_enabled"] else 0.0
    if case["vtn_enabled"] and bridge_multiplier is not None:
        requested *= bridge_multiplier(stage2_k)
    heater = applied_heater(requested, heater_ceiling_w)
    rad1 = radiation(stage1_k, case["stage1_area_m2"])
    rad2 = radiation(stage2_k, case["stage2_area_m2"])
    stage2, fixture = cold_balance(b2, contact, heater, rad2)
    changes = np.asarray([rad1-b1, stage2, fixture, -requested]) / masses
    diagnostics = (b1, b2, contact, requested, heater, rad1, rad2, force, resistance,
                   int(heater != requested))
    return np.r_[changes, heater, b2, requested], temperatures, diagnostics


def integrate(copper, cooling, masses, case, step_s, cold_storage=None, boost_stage2=False,
              *, bridge_multiplier=None, additional_step_limit=None):
    state = np.r_[np.full(4, copper.specific_enthalpy(300.0)), np.zeros(3)]
    if cold_storage is not None:
        state[1] = cold_storage.specific_enthalpy(300.)

    def evaluate(value):
        return rates(value, copper, cooling, masses, case, cold_storage, boost_stage2,
                     bridge_multiplier=bridge_multiplier)

    def advance(step):
        k2, _, middle2 = evaluate(state + .5*step*first)
        k3, _, middle3 = evaluate(state + .5*step*k2)
        k4, _, end_rates = evaluate(state + step*k3)
        candidate = state + (step/6)*(first + 2*k2 + 2*k3 + k4)
        new_first, new_temperatures, new_diagnostics = evaluate(candidate)
        limited = any(point[-1] for point in (
            diagnostics, middle2, middle3, end_rates, new_diagnostics,
        ))
        return candidate, new_first, new_temperatures, new_diagnostics, limited

    first, temperatures, diagnostics = evaluate(state)
    rows = [(0.0, *temperatures, *state[4:], *diagnostics)]
    subdivisions = 0
    status = "horizon"
    stop_detail = None
    for index in range(1, round(END_S/step_s)+1):
        remaining = step_s
        interval_limited = False
        while remaining > 1e-10:
            # Contact relaxation can become much faster than the observation
            # cadence at low temperatures. Keep the RK4 internal step below
            # that local time constant while retaining the exact output grid.
            capacities = copper.specific_heat_capacity(temperatures[1:3]) * masses[1:3]
            if cold_storage is not None:
                capacities[0] = cold_storage.specific_heat_capacity(temperatures[1]) * masses[1]
            relaxation_s = diagnostics[-2] / (1/capacities[0] + 1/capacities[1])
            step = min(remaining, relaxation_s)
            if additional_step_limit is not None:
                step = min(step, additional_step_limit(temperatures))
            while True:
                try:
                    candidate, new_first, new_temperatures, new_diagnostics, limited = advance(step)
                    break
                except (OutsideMap, HeatDomainError) as error:
                    step *= .5
                    if step < MIN_STEP_S:
                        status = "map_boundary" if isinstance(error, OutsideMap) else "thermal_domain"
                        stop_detail = str(error)
                        return np.asarray(rows), status, stop_detail, subdivisions, None
            if step < remaining-1e-10:
                subdivisions += 1
            if new_temperatures[1] <= TARGET_STAGE2_K:
                lower, upper = 0.0, step
                target_temperatures = new_temperatures
                while upper-lower > EVENT_TOLERANCE_S:
                    midpoint = (lower+upper)/2
                    _, _, mid_temperatures, _, _ = advance(midpoint)
                    if mid_temperatures[1] <= TARGET_STAGE2_K:
                        upper, target_temperatures = midpoint, mid_temperatures
                    else:
                        lower = midpoint
                event = {
                    "time_s": index*step_s-remaining+upper,
                    "temperature_k": dict(zip(NODES, target_temperatures.tolist(), strict=True)),
                }
                # Keep the full observation grid. The terminal event can occur
                # before the next nominal sample and is recorded separately.
                return np.asarray(rows), "stage2_target", None, subdivisions, event
            interval_limited |= limited
            state, first = candidate, new_first
            temperatures, diagnostics = new_temperatures, new_diagnostics
            remaining -= step
        rows.append((index*step_s, *temperatures, *state[4:], *diagnostics[:-1],
                     int(interval_limited)))
    return np.asarray(rows), status, stop_detail, subdivisions, None


def write_case(output, name, samples):
    with (output / "observations" / f"{name}.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(OBSERVATION_COLUMNS)
        writer.writerows(
            [f"{row[0]:.1f}", *(f"{v:.3f}" for v in row[1:5]), f"{row[5]:.9f}"]
            for row in samples
        )
    with (output / "private" / f"{name}.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(TRUTH_COLUMNS)
        writer.writerows(samples.tolist())


def case_summary(cooling, coarse_result, fine_result, boost_stage2=False):
    coarse, status, stop_detail, substeps, event = coarse_result
    fine, fine_status, _, fine_substeps, fine_event = fine_result
    fine_on_grid = fine[::2]
    count = min(len(coarse), len(fine_on_grid))
    if not np.allclose(coarse[:count, 0], fine_on_grid[:count, 0], rtol=0, atol=1e-9):
        raise ValueError("Сетки исходного и уточнённого прогонов не совпадают")
    differences = np.max(np.abs(coarse[:count, 1:5]-fine_on_grid[:count, 1:5]), axis=0)
    check_rows = coarse[np.linspace(0, len(coarse)-1, min(41, len(coarse)), dtype=int)]
    forward_errors = []
    for row in check_rows:
        b1, b2 = row[8:10]
        if boost_stage2:
            b2 /= stage2_power_factor(row[2])
        forward_errors.append(float(np.max(np.abs(cooling.forward(b1, b2)-row[1:3]))))
    forward_error = max(forward_errors)
    return {
        "status": status,
        "stop_detail": stop_detail,
        "stage2_target_event": event,
        "last_supported_time_s": float(coarse[-1, 0]),
        "sample_count": len(coarse),
        "final_k": dict(zip(NODES, coarse[-1, 1:5].tolist(), strict=True)),
        "heater_energy_j": float(coarse[-1, 5]),
        "requested_heat_energy_j": float(coarse[-1, 7]),
        "peak_applied_heater_w": float(coarse[:, 12].max()),
        "limited_intervals": int(coarse[:, 17].sum()),
        "contact_resistance_k_w_range": [float(coarse[:, 16].min()), float(coarse[:, 16].max())],
        "preload_n_range": [float(coarse[:, 15].min()), float(coarse[:, 15].max())],
        "refined_status": fine_status,
        "refined_stage2_target_event": fine_event,
        "refined_last_supported_time_s": float(fine[-1, 0]),
        "convergence": {
            "common_until_s": float(coarse[count-1, 0]),
            "max_abs_k": float(differences.max()),
            "per_node_max_abs_k": dict(zip(NODES, differences.tolist(), strict=True)),
            "limit_k": CONVERGENCE_LIMIT_K,
            "pass": bool(differences.max() <= CONVERGENCE_LIMIT_K),
            "nominal_step_s": OBSERVATION_STEP_S,
            "refined_step_s": OBSERVATION_STEP_S/2,
            "substeps": substeps,
            "refined_substeps": fine_substeps,
        },
        "map_forward_residual": {
            "checked_points": len(check_rows),
            "max_abs_k": forward_error,
            "limit_k": FORWARD_RESIDUAL_LIMIT_K,
            "pass": bool(forward_error <= FORWARD_RESIDUAL_LIMIT_K),
        },
    }


def write_json(path, value):
    with path.open("x") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def run(output, catalog, cold_storage_enabled=False):
    copper, cooling = Copper(catalog), CoupledMap()
    masses, calibration = calibrate(copper, cooling)
    summary = {}
    storage = None
    if cold_storage_enabled:
        amplitude, fit = fit_cold_storage(copper, cooling, masses)
        calibration["stage2_extra_capacity_j_k"] = amplitude
        storage = ColdStorage(copper, masses[1], amplitude)
        summary["cold_storage_fit"] = fit
        summary["chao_20_to_4_2_balance"] = chao_cold_balance(copper, cooling, masses, 20., 4.2)
    output.mkdir()
    (output / "observations").mkdir()
    (output / "private").mkdir()
    write_json(output / "calibration.json", calibration)
    results = {}
    for name, case in CASES.items():
        coarse_result = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S, storage)
        fine_result = integrate(copper, cooling, masses, case, OBSERVATION_STEP_S/2, storage)
        results[name] = case_summary(cooling, coarse_result, fine_result)
        coarse, status, _, _, _ = coarse_result
        write_case(output, name, coarse)
        print(f"{name}: {status}, {coarse[-1,0]:.1f} с, T2={coarse[-1,2]:.3f} К", flush=True)
    summary["cases"] = results
    if cold_storage_enabled:
        control = [integrate(copper, cooling, masses, CASES["reference"], step, boost_stage2=True)
                   for step in (OBSERVATION_STEP_S, OBSERVATION_STEP_S/2)]
        summary["stage2_boost_control"] = case_summary(cooling, *control, boost_stage2=True)
        with (output / "private/stage2-boost.csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(TRUTH_COLUMNS)
            writer.writerows(control[0][0].tolist())
        print(f"stage2-boost: {control[0][1]}, {control[0][0][-1,0]:.1f} с", flush=True)
    write_json(output / "private/run-summary.json", summary)
    checked = list(results.values())
    if cold_storage_enabled:
        checked.append(summary["stage2_boost_control"])
    return all(result["convergence"]["pass"] and result["map_forward_residual"]["pass"]
               for result in checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--cold-storage", action="store_true",
                        help="Сценарная поправка энтальпии stage2 по участку Chao 20–10 К")
    args = parser.parse_args()
    return 0 if run(args.output, args.catalog, args.cold_storage) else 1


if __name__ == "__main__":
    raise SystemExit(main())
