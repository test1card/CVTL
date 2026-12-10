"""Finite-support certificate of recorded Bench B object temperature inversion."""

import argparse
import io
import json
from bisect import bisect_right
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
from check_balance import calorimetry, exact


def inverse_readout(readout, knots, cp, mass_kg, fractions):
    """Bound each returned temperature using the exact local enthalpy residual."""
    if readout["schema"] != "bench-b-readout-v1":
        raise ValueError("unexpected readout schema")
    h = calorimetry(knots, cp)
    x = list(map(exact, knots))
    heat = list(map(exact, cp))
    exact_masses = [exact(mass_kg) * exact(v) for v in fractions]
    rounded = [exact(m) for m in exact_masses]
    if len(rounded) != 3 or min(rounded) <= 0:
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
            k = min(bisect_right(x, t) - 1, len(x) - 2)
            if not x[0] <= t <= x[-1]:
                raise ValueError("displayed temperature outside material domain")
            lo, hi, shown = h(x[k]), h(x[k + 1]), h(t)
            cmin = min(heat[k], heat[k + 1])
            targets = {
                "rounded_mass": e / rounded[j],
                "exact_mass": e / exact_masses[j],
                "rounded_quotient": exact(e / rounded[j]),
            }
            for label, target in targets.items():
                # Displayed exact knot may represent an inverse on either side.
                local_lo, local_cp = lo, cmin
                if k > 0 and t == x[k] and target < lo:
                    local_lo, local_cp = h(x[k - 1]), min(heat[k - 1], heat[k])
                if not local_lo <= target <= hi:
                    raise ValueError(
                        "inverse and displayed temperature in different segments"
                    )
                radius = abs(shown - target) / local_cp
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
