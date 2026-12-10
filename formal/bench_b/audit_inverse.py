"""Finite-support certificate of recorded Bench B object temperature inversion."""

import argparse
import io
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from audit_readout import (
    MASS_FRACTIONS,
    TOTAL_MASS_KG,
    load_readout,
    pinned,
    read_manifest,
)
from check_balance import exact, inverse_targets, tabular_inverse_error


def inverse_readout(readout, knots, cp, mass_kg, fractions):
    """Bound each returned temperature using the exact local enthalpy residual."""
    if readout["schema"] != "bench-b-readout-v1":
        raise ValueError("unexpected readout schema")
    error_bound = tabular_inverse_error(knots, cp)
    exact_masses = [exact(mass_kg) * exact(v) for v in fractions]
    if len(exact_masses) != 3 or min(map(exact, exact_masses)) <= 0:
        raise ValueError("unexpected masses")
    limits = {
        "rounded_mass": F(2169, 10**15),
        "exact_mass": F(2163, 10**15),
        "rounded_quotient": F(2183, 10**15),
    }
    maxima = {label: (F(0), 0, 0) for label in limits}
    states, temps = readout["states_j"], readout["temperatures_k"]
    times = list(map(float.fromhex, readout["times_s"]))
    if (
        times != list(range(451))
        or len(states) != len(times)
        or len(temps) != len(times)
    ):
        raise ValueError("unexpected readout grid")
    for i, (state, row) in enumerate(zip(states, temps, strict=True)):
        if len(state) != 6 or len(row) != 4:
            raise ValueError("unexpected readout shape")
        for j in range(3):
            t = exact(float.fromhex(row[j]))
            e = exact(float.fromhex(state[j]))
            for label, target in inverse_targets(e, exact_masses[j]).items():
                radius = error_bound(t, target)
                if radius > limits[label]:
                    raise ValueError(f"{label} error exceeds gate at {i}/{j}")
                maxima[label] = max(maxima[label], (radius, i, j))
    return {
        "temperature_values": 3 * len(times),
        "initial_temperatures": 3,
        "maxima": {
            k: {
                "bound_K": str(limits[k]),
                "maximum_certificate_K": str(v[0]),
                "time_s": v[1],
                "node": v[2],
            }
            for k, v in maxima.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", type=Path, help="frozen material.npz from Bench B")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = read_manifest()
    material = pinned(
        args.material.read_bytes(), manifest["archive_sha256"]["material.npz"]
    )
    with np.load(io.BytesIO(material), allow_pickle=False) as table:
        report = inverse_readout(
            load_readout(), table["knots"], table["cp"], TOTAL_MASS_KG, MASS_FRACTIONS
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
