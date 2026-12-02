"""Audit an offline bridge profile for power margin and local feedback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

from contact_mass import ContactScenario
from model import CONTACT_REFERENCE_RESISTANCE_K_W, ColdStorage
from run import CASES, NODES, OBSERVATION_STEP_S, integrate, write_json
from temperature_bridge import (
    COLD_CONDUCTANCE_W_K, TAPER_LOWER_K, multiplier, rejection_reasons,
    structured, summarize,
)
from wirths import CoupledMap


NOMINAL_PEAK_LIMIT_W = 5.4
LOCAL_RATIO_LIMIT = .5
FIXTURE_FACTORS = (.9, 1.1)
CONTACT_FACTORS = (.75, 1.25)


def sampled_max_ratio(a_w_k, b_w_k):
    """Return None if the full active taper lacks finite positive denominator data."""
    a, b = np.asarray(a_w_k), np.asarray(b_w_k)
    if (not a.size or a.shape != b.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b <= 0)):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = a / b
    return float(ratio.max()) if np.isfinite(ratio).all() else None


def local_stage2_slope(cooling, t1, t2):
    """Differentiate B2 inside the same affine inverse cell that supplies power."""
    result = np.full(t2.shape, np.nan)
    unmapped = np.ones(t2.shape, dtype=bool)
    for grid in (cooling.core, cooling.upper):
        indices = grid.find(t1, t2)
        mask = unmapped & (indices >= 0)
        i = indices[mask]
        # Changes of the two barycentric coordinates at fixed T1.
        changes = grid.inverse[i, :, 1]
        loads = grid.loads[i, :, 1]
        result[mask] = np.sum(changes * (loads[:, 1:] - loads[:, :1]), axis=1)
        unmapped[mask] = False
    return result


def local_taper_diagnostics(result, copper, cooling, warm_w_k, upper_k):
    trace = structured(result)
    active = trace[(trace["stage2_k"] > TAPER_LOWER_K) & (trace["stage2_k"] < upper_k)]
    t2 = active["stage2_k"]
    s = (t2 - TAPER_LOWER_K) / (upper_k - TAPER_LOWER_K)
    # Derivative of the programmed conductance at fixed virtual and fixture temperatures.
    derivative = (warm_w_k - COLD_CONDUCTANCE_W_K) * 6 * s * (1 - s) / (upper_k - TAPER_LOWER_K)
    warm = np.interp(active["vtn_k"], copper.grid_k, copper.conductivity_integral)
    cold = np.interp(active["fixture_k"], copper.grid_k, copper.conductivity_integral)
    a = derivative * (warm - cold) / copper.conductivity[-1]
    b = local_stage2_slope(cooling, active["stage1_k"], t2)
    maximum = sampled_max_ratio(a, b)
    details = {
        "active_samples": len(active),
        "nonfinite_samples": int(np.count_nonzero(~np.isfinite(a) | ~np.isfinite(b))),
        "nonpositive_b_samples": int(np.count_nonzero(b <= 0)),
        "max_a_over_b": maximum,
        "max_stage2_k": None,
        "a_at_max_w_k": None,
        "b_at_max_w_k": None,
        "qualifies": maximum is not None and maximum <= LOCAL_RATIO_LIMIT,
    }
    if maximum is not None:
        i = int(np.argmax(a / b))
        details.update(max_stage2_k=float(t2[i]), a_at_max_w_k=float(a[i]),
                       b_at_max_w_k=float(b[i]))
    return details


def simulate(warm_w_k, upper_k, masses, case, amplitude, fixture_factor=1., contact_factor=1.):
    scenario_masses = masses.copy()
    scenario_masses[2] *= fixture_factor
    reference = CONTACT_REFERENCE_RESISTANCE_K_W * contact_factor
    copper, cooling = ContactScenario(reference), CoupledMap()
    storage = ColdStorage(copper, scenario_masses[1], amplitude)
    result = integrate(copper, cooling, scenario_masses, case, OBSERVATION_STEP_S, storage,
                       bridge_multiplier=multiplier(warm_w_k, upper_k))
    return {
        "warm_conductance_w_k": warm_w_k,
        "taper_upper_k": upper_k,
        "fixture_mass_kg": float(scenario_masses[2]),
        "contact_reference_k_w": reference,
        **summarize(result),
        "local_slope": local_taper_diagnostics(result, copper, cooling, warm_w_k, upper_k),
    }


def run(base, profile, output):
    calibration = json.loads((base / "calibration.json").read_text())
    former = json.loads((profile / "profile-summary.json").read_text())
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    case = calibration["cases"]["loaded"]
    amplitude = calibration["stage2_extra_capacity_j_k"]
    if (calibration["profile"] != "test_only" or former["profile"] != "test_only"
            or case != CASES["vtn-radiation"] or masses[-1] != 5.):
        raise ValueError("Требуются исходные архивы test_only для ВТН 5 кг")

    archived = [row for row in former["candidates"]
                if not row["rejections"] and row["peak_request_w"] <= NOMINAL_PEAK_LIMIT_W]
    baseline_duration = former["cases"]["baseline"]["warm_duration_s"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        def submit(row, fixture_factor=1., contact_factor=1.):
            return pool.submit(simulate, row["warm_conductance_w_k"], row["taper_upper_k"],
                               masses, case, amplitude, fixture_factor, contact_factor)

        previous_job = submit(former["chosen"])
        nominal_jobs = [submit(row) for row in archived]
        candidates = [job.result() for job in nominal_jobs]
        for row in candidates:
            row["nominal_rejections"] = rejection_reasons(row, baseline_duration)
            if row["peak_request_w"] > NOMINAL_PEAK_LIMIT_W:
                row["nominal_rejections"].append("nominal_power_margin")
        eligible = [row for row in candidates if not row["nominal_rejections"]]
        if not eligible:
            raise ValueError("Нет воспроизведённых кандидатов с номинальным запасом")
        qualified = [row for row in eligible if row["local_slope"]["qualifies"]]
        reserve = max(qualified or eligible, key=lambda row: row["warm_duration_s"])

        corners = {
            name: [submit(row, fixture, contact)
                   for fixture, contact in product(FIXTURE_FACTORS, CONTACT_FACTORS)]
            for name, row in (("previous", former["chosen"]), ("reserve", reserve))
        }
        previous = previous_job.result()
        perturbations = {name: [job.result() for job in jobs] for name, jobs in corners.items()}

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "profile-audit.json", {
        "profile": "test_only",
        "nominal_sampled_peak_limit_w": NOMINAL_PEAK_LIMIT_W,
        "local_ratio_limit": LOCAL_RATIO_LIMIT,
        "local_ratio_scope": "Frozen-state derivative ratio on the active taper; not a stability guarantee.",
        "selection": "ratio_qualified" if qualified else "nominal_margin_only",
        "nominal_candidates": candidates,
        "fixture_mass_factors": FIXTURE_FACTORS,
        "contact_resistance_factors": CONTACT_FACTORS,
        "previous": {"nominal": previous, "corners": perturbations["previous"]},
        "reserve": {"nominal": reserve, "corners": perturbations["reserve"]},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.base, args.profile, args.output)
