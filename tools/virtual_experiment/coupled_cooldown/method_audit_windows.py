"""Audit the 12-second VTN balances using sealed observation-only estimates."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from contact_split import split_windows
from estimate import OBSERVATION_FIELDS, STEPS_PER_WINDOW, read_observations
from model import ColdStorage, Copper, radiation


CASES = ("fixed", "selected")
HIGH_STORAGE_FRACTION = 0.70


def storage_fraction(delta_h2_j, delta_hf_j, energy_out_j):
    """Signed fraction of recovered energy from depletion of cold storage."""
    if energy_out_j == 0:
        return None
    return float(-(delta_h2_j + delta_hf_j) / energy_out_j)


def selected_rows(profile):
    with (profile / "profile-steps.csv").open(newline="") as file:
        return [row for row in csv.DictReader(file) if row["case"] == "selected"]


def prepare(base, profile, public):
    public.mkdir(parents=True)
    for case in CASES:
        case_dir = public / case
        (case_dir / "observations").mkdir(parents=True)
        copyfile(base / "calibration.json", case_dir / "calibration.json")
    copyfile(base / "observations/loaded.csv", public / "fixed/observations/loaded.csv")
    with (public / "selected/observations/loaded.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(OBSERVATION_FIELDS)
        for row in selected_rows(profile):
            time, *temperatures, heat = (float(row[field]) for field in OBSERVATION_FIELDS)
            writer.writerow((f"{time:.1f}", *(f"{value:.3f}" for value in temperatures),
                             f"{heat:.9f}"))


def window_details(observations, copper, masses, area, amplitude):
    rows = split_windows(observations, copper, masses, area, amplitude)
    time, _, stage2, fixture, _, heat = observations.T
    stage2_material = ColdStorage(copper, masses["stage2"], amplitude) if amplitude else copper
    h2 = masses["stage2"] * stage2_material.specific_enthalpy(stage2)
    hf = masses["fixture"] * copper.specific_enthalpy(fixture)
    radiative_power = radiation(stage2, area)
    contact_power = np.asarray([
        copper.contact(t2, tf)[2] for t2, tf in zip(stage2, fixture, strict=True)
    ])
    for index, row in enumerate(rows):
        left = index * STEPS_PER_WINDOW
        right = left + STEPS_PER_WINDOW
        span = slice(left, right + 1)
        duration = float(time[right] - time[left])
        eh = float(heat[right] - heat[left])
        er = float(np.trapezoid(radiative_power[span], time[span]))
        delta_h2 = float(h2[right] - h2[left])
        delta_hf = float(hf[right] - hf[left])
        e_out = row["nominal_w"] * duration
        fraction = storage_fraction(delta_h2, delta_hf, e_out)
        q_from_law = float(np.trapezoid(contact_power[span], time[span]) / duration)
        row.update({
            "duration_s": duration,
            "heater_energy_j": eh,
            "radiation_energy_j": er,
            "delta_h2_j": delta_h2,
            "delta_hf_j": delta_hf,
            "heater_average_w": eh / duration,
            "radiation_average_w": er / duration,
            "storage_release_average_w": -(delta_h2 + delta_hf) / duration,
            "storage_fraction": fraction,
            "high_storage_fraction": fraction is not None and fraction > HIGH_STORAGE_FRACTION,
            "scenario_width_w": row["upper_w"] - row["lower_w"],
            "contact_from_law_w": q_from_law,
            "contact_balance_minus_law_w": row["contact_flux_w"] - q_from_law,
        })
    return rows


def estimate(public, sealed, catalog):
    copper = Copper(catalog)
    cases = {}
    for name in CASES:
        case = public / name
        calibration = json.loads((case / "calibration.json").read_text())
        if calibration["profile"] != "test_only":
            raise ValueError("Требуется офлайн-калибровка test_only")
        rows = window_details(
            read_observations(case / "observations/loaded.csv"), copper, calibration["mass_kg"],
            calibration["cases"]["loaded"]["stage2_area_m2"],
            calibration["stage2_extra_capacity_j_k"],
        )
        if not rows:
            raise ValueError(f"Нет полных окон для {name}")
        cases[name] = rows
    sealed.mkdir(parents=True)
    payload = (json.dumps({"cases": cases}, ensure_ascii=False, indent=2, allow_nan=False)
               + "\n").encode("utf-8")
    (sealed / "estimates.json").write_bytes(payload)
    digest = sha256(payload).hexdigest()
    (sealed / "estimates.sha256").write_text(digest + "\n", encoding="ascii")
    print(f"SHA-256 оценки {digest}")


def replay_selected(base, profile):
    from bridge_analysis import STEP_FIELDS
    from run import CATALOG, NODES, OBSERVATION_STEP_S, TRUTH_COLUMNS, integrate
    from temperature_bridge import multiplier, structured
    from wirths import CoupledMap

    calibration = json.loads((base / "calibration.json").read_text())
    selected = json.loads((profile / "profile-summary.json").read_text())
    if calibration["profile"] != "test_only" or selected["profile"] != "test_only":
        raise ValueError("Требуются офлайн-архивы test_only")
    chosen = selected["chosen"]
    copper = Copper(CATALOG)
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    storage = ColdStorage(copper, masses[1], calibration["stage2_extra_capacity_j_k"])
    replay = integrate(copper, CoupledMap(), masses, calibration["cases"]["loaded"],
                       OBSERVATION_STEP_S, storage, bridge_multiplier=multiplier(
                           chosen["warm_conductance_w_k"], chosen["taper_upper_k"],
                       ))
    if replay[1] != chosen["status"]:
        raise ValueError("Повтор отличается от архива по причине останова")
    saved = np.asarray([[float(row[field]) for field in STEP_FIELDS]
                        for row in selected_rows(profile)])
    columns = [TRUTH_COLUMNS.index(field) for field in STEP_FIELDS]
    np.testing.assert_array_equal(replay[0][:, columns], saved)
    return structured(replay)


def report(base, profile, sealed, output):
    from contact_report import read_sealed_estimates
    from report import compare_windows, read_trace

    estimates, digest = read_sealed_estimates(sealed)
    traces = {
        "fixed": read_trace(base / "private/loaded.csv"),
        "selected": replay_selected(base, profile),
    }
    fields = ("begin_s", "end_s", "stage1_k", "stage2_k", "nominal_w")
    summary = {"estimate_sha256": digest, "selected_replay_matches_archive": True, "cases": {}}
    rows = []
    for name in CASES:
        case = estimates["cases"][name]
        metrics, (_, truth, _, residual) = compare_windows(
            traces[name], np.array([[row[field] for field in fields] for row in case]),
        )
        compared = [
            {"case": name, **row, "reference_w": float(expected),
             "numerical_residual_w": float(error)}
            for row, expected, error in zip(case, truth, residual, strict=True)
        ]
        rows.extend(compared)
        contact_error = np.asarray([row["contact_balance_minus_law_w"] for row in case])
        summary["cases"][name] = {
            **metrics,
            "max_width_window": max(compared, key=lambda row: row["scenario_width_w"]),
            "high_storage_windows": sum(row["high_storage_fraction"] for row in case),
            "contact_balance_vs_law_rmse_w": float(np.sqrt(np.mean(contact_error**2))),
            "contact_balance_vs_law_max_abs_w": float(np.max(np.abs(contact_error))),
        }
    summary["selected_example"] = next(
        row for row in rows if row["case"] == "selected"
        and row["begin_s"] == 2340. and row["end_s"] == 2352.
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "windows.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "windows-summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name, arguments in (
        ("prepare", ("base", "profile", "public")),
        ("estimate", ("public", "sealed")),
        ("report", ("base", "profile", "sealed", "output")),
    ):
        phase = phases.add_parser(name)
        for argument in arguments:
            phase.add_argument(argument, type=Path)
        if name == "estimate":
            phase.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.base, args.profile, args.public)
    elif args.phase == "estimate":
        estimate(args.public, args.sealed, args.catalog)
    else:
        report(args.base, args.profile, args.sealed, args.output)


if __name__ == "__main__":
    main()
