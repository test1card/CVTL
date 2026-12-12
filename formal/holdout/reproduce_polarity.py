"""Reproduce the contact_flow polarity check between Gaussian nodes."""

import argparse
import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from tools.contact_flow.examples import analytic_case

ROOT = Path(__file__).resolve().parents[2]
ROOTS = (Fraction(1, 8), Fraction(3, 8))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def retime(row, time):
    return row | {
        "t_s": time,
        "aperture_start_s": time,
        "aperture_end_s": time,
        "available_at_s": time,
    }


def make_case(directory):
    journal, passport = analytic_case()
    passport.update(
        start_s=0.0,
        end_s=1.0,
        window_lengths_s=[1.0],
        step_s=1.0,
    )
    passport["background"]["constant_W"] = 0.0
    passport["background"]["source"] = "synthetic fixed zero background"
    passport_path = write_json(directory / "polarity-passport.json", passport)
    journal["run_id"] = "synthetic-form-10"
    journal["commands"] = []
    (branch,) = passport["branches"]
    roots = dict(
        zip((branch["voltage_channel"], branch["current_channel"]), ROOTS, strict=True)
    )
    for channel in roots:
        journal["channels"][channel]["reconstruction"] = "linear"
    initial = {row["channel"]: row for row in journal["records"] if row["t_s"] == 0}
    journal["records"] = []
    for time in (0.0, 1.0):
        for channel, row in initial.items():
            sample = retime(row, time)
            if channel in roots:
                sample["value"] = time - float(roots[channel])
            journal["records"].append(sample)
    witness = write_json(directory / "journal.json", journal)
    # One extra sample on the same constant T2 trace changes the knots only.
    journal["records"].append(retime(initial["T2"], 0.25))
    journal["records"].sort(key=lambda row: row["t_s"])
    subdivided = write_json(directory / "journal-subdivided.json", journal)
    return passport_path, witness, subdivided


def run_case(journal, passport, output):
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tools.contact_flow.analyze",
            journal,
            passport,
            "--output",
            output,
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(f"contact_flow rejected the fixture: {result.stderr.strip()}")
    rows = json.loads((output / "windows.json").read_bytes())
    receipt = json.loads((output / "receipt.json").read_bytes())
    if receipt["input_sha256"] != {
        "journal": sha256(journal),
        "passport": sha256(passport),
    }:
        raise ValueError("CLI receipt does not bind the generated inputs")
    if receipt["code_sha256"] != sha256(ROOT / "tools/contact_flow/analyze.py"):
        raise ValueError("CLI receipt does not bind the analyzer")
    if len(rows) != 1 or (rows[0]["a_s"], rows[0]["b_s"]) != (0, 1):
        raise ValueError("expected exactly the intended one-second window")
    return rows[0], receipt


def exact_integral(a, b):
    """Signed integral of the reconstructed product with stored dyadic roots."""
    x, y = ROOTS

    def primitive(t):
        return t**3 / 3 - (x + y) * t**2 / 2 + x * y * t

    return primitive(b) - primitive(a)


def reproduce(output):
    output.mkdir()
    passport, witness, subdivided = make_case(output)
    one_cell, receipt = run_case(witness, passport, output / "cli")
    two_cells, control_receipt = run_case(
        subdivided, passport, output / "cli-subdivided"
    )
    energy = exact_integral(Fraction(0), Fraction(1))
    if (
        one_cell["status"] != "conditional_estimate"
        or one_cell["reasons"]
        or one_cell["E_h_J"] is None
        or one_cell["qc_W"] != one_cell["E_h_J"]
    ):
        raise ValueError("single-cell polarity counterexample did not reproduce")
    error = Fraction(one_cell["E_h_J"]) - energy
    if abs(error) > Fraction(1, 10**15):
        raise ValueError(
            "single-cell quadrature differs from the signed exact integral"
        )
    if (
        two_cells["status"] != "not_determined"
        or two_cells["qc_W"] is not None
        or two_cells["reasons"]
        != ["negative_dissipative_heater_power_check_polarity:heater"]
    ):
        raise ValueError(
            "thermometry knot did not expose the negative electrical interval"
        )
    return {
        "window_s": [0, 1],
        "single_cell": {
            "status": one_cell["status"],
            "E_h_J": one_cell["E_h_J"],
            "qc_W": one_cell["qc_W"],
            "receipt": receipt,
        },
        "same_channels_extra_T2_knot": {
            "status": two_cells["status"],
            "reasons": two_cells["reasons"],
            "receipt": control_receipt,
        },
        "exact_signed_energy_J": energy,
        "quadrature_error_J": error,
        "negative_interval_s": ROOTS,
        "negative_interval_energy_J": exact_integral(*ROOTS),
        "minimum_W": -((ROOTS[1] - ROOTS[0]) ** 2) / 4,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = reproduce(args.output)
    report_path = write_json(args.output / "comparison.json", report)
    print(report_path)


if __name__ == "__main__":
    main()
