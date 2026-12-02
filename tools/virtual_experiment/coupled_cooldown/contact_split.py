"""Separate cooling sensitivities using observations and calibration alone."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from estimate import STEPS_PER_WINDOW, estimate_case, read_observations
from model import CONTACT_REFERENCE_RESISTANCE_K_W, ColdStorage, Copper, radiation


CONTACT_SCENARIOS_K_W = (2.25, CONTACT_REFERENCE_RESISTANCE_K_W, 3.75)
MIN_CONTACT_TEMPERATURE_DIFFERENCE_K = 0.02
MIN_CONTACT_FLUX_W = 0.5


def envelope(nominal, enthalpy_shift, nominal_radiation):
    """Extrema of the four enthalpy and radiation scenarios."""
    return (
        nominal + min(0.0, enthalpy_shift) - nominal_radiation,
        nominal + max(0.0, enthalpy_shift) + nominal_radiation,
    )


def effective_resistance(temperature_difference, time_s, flux_w):
    """Return the window resistance only for resolved, positive flow."""
    if flux_w < MIN_CONTACT_FLUX_W or np.any(np.asarray(temperature_difference) <= 0.0):
        return None
    mean_difference = np.trapezoid(temperature_difference, time_s) / (time_s[-1] - time_s[0])
    if mean_difference < MIN_CONTACT_TEMPERATURE_DIFFERENCE_K:
        return None
    return float(mean_difference / flux_w)


def split_windows(observations, copper, masses, area, amplitude):
    time, _, stage2, fixture, _, heater_energy = observations.T
    storage = None if amplitude == 0 else ColdStorage(copper, masses["stage2"], amplitude)
    nominal = estimate_case("loaded", observations, copper, masses, area, storage)
    without_extra_enthalpy = estimate_case("loaded", observations, copper, masses, area)
    fixture_enthalpy = masses["fixture"] * copper.specific_enthalpy(fixture)
    radiation_w = radiation(stage2, area)
    nominal_contact_w = np.array([
        copper.contact(t2, tf)[2] for t2, tf in zip(stage2, fixture, strict=True)
    ])
    contact_scales = CONTACT_REFERENCE_RESISTANCE_K_W / np.array(CONTACT_SCENARIOS_K_W)

    windows = []
    for index, (window, without_extra) in enumerate(zip(nominal, without_extra_enthalpy, strict=True)):
        _, begin, end, average_stage1, average_stage2, nominal_w = window
        left = index * STEPS_PER_WINDOW
        right = left + STEPS_PER_WINDOW
        span = slice(left, right + 1)
        elapsed = end - begin
        window_time = time[span]
        enthalpy_shift = without_extra[-1] - nominal_w
        mean_radiation = np.trapezoid(radiation_w[span], window_time) / elapsed
        lower, upper = envelope(nominal_w, enthalpy_shift, mean_radiation)
        mean_nominal_contact = np.trapezoid(nominal_contact_w[span], window_time) / elapsed
        # The balance of the fixture uses zero external input in this scenario.
        contact_flux = ((heater_energy[right] - heater_energy[left])
                        - (fixture_enthalpy[right] - fixture_enthalpy[left])) / elapsed
        resistance = effective_resistance(fixture[span] - stage2[span], window_time, contact_flux)
        windows.append({
            "begin_s": float(begin),
            "end_s": float(end),
            "stage1_k": float(average_stage1),
            "stage2_k": float(average_stage2),
            "nominal_w": float(nominal_w),
            "lower_w": float(lower),
            "upper_w": float(upper),
            "enthalpy_shift_w": float(enthalpy_shift),
            "radiation_span_w": float(2 * mean_radiation),
            "contact_stage2_only_span_w": float(np.ptp(mean_nominal_contact * contact_scales)),
            "contact_combined_span_w": 0.0,
            "contact_flux_w": float(contact_flux),
            "contact_resistance_k_w": resistance,
        })
    return windows


def estimate(public, output, catalog):
    calibration = json.loads((public / "calibration.json").read_text())
    observations = read_observations(public / "observations" / "loaded.csv")
    windows = split_windows(observations, Copper(catalog), calibration["mass_kg"],
                            calibration["cases"]["loaded"]["stage2_area_m2"],
                            calibration["stage2_extra_capacity_j_k"])
    if not windows:
        raise ValueError("Нет полных окон оценки")
    output.mkdir(parents=True)
    estimates = (json.dumps({"windows": windows}, ensure_ascii=False, indent=2, allow_nan=False)
                 + "\n").encode("utf-8")
    (output / "estimates.json").write_bytes(estimates)
    digest = sha256(estimates).hexdigest()
    (output / "estimates.sha256").write_text(digest + "\n", encoding="ascii")
    print(f"SHA-256 оценки {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    estimate(args.public, args.output, args.catalog)


if __name__ == "__main__":
    main()
