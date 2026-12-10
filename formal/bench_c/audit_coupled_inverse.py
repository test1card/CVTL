"""Certify saved temperatures against the exact table and the linear stage law."""

import argparse
import io
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from audit_coupled_readout import (
    HERE,
    RAW_SHA,
    READOUT,
    decode_inputs,
    digest,
    floats,
    read,
    read_manifest,
    require,
)

sys.path.insert(0, str(HERE.parent / "bench_b"))
from check_balance import exact, inverse_targets, tabular_inverse_error

# Femtokelvins on the top, middle, bottom and cold-stage channels.
LIMITS = {
    "rounded_mass": (6, 6, 6, 2),
    "exact_mass": (6, 6, 6, 2),
    "rounded_quotient": (6, 7, 6, 1),
}
STAGE_MASS = F(0.8)
STAGE_CP = 18


def stage_error(shown, target):
    require(
        4 <= shown <= 300 and 4 * STAGE_CP <= target <= 300 * STAGE_CP,
        "linear cold-stage inverse outside support",
    )
    return abs(STAGE_CP * shown - target) / STAGE_CP


def inverse_readout(states, temperatures, knots, cp, masses):
    require(
        len(states) == len(temperatures) == 55
        and len(masses) == 4
        and all(exact(m) > 0 for m in masses),
        "state support or mass",
    )
    bound_copper = tabular_inverse_error(knots, cp)
    maxima = {label: [(F(0), 0)] * 4 for label in LIMITS}
    for time, (state, row) in enumerate(zip(states, temperatures, strict=True)):
        require(len(state) == 9 and len(row) == 4, "state or temperature shape")
        for node, (energy, temperature, mass) in enumerate(
            zip(state[:4], row, masses, strict=True)
        ):
            bound = bound_copper if node < 3 else stage_error
            for label, target in inverse_targets(exact(energy), mass).items():
                radius = bound(exact(temperature), target)
                require(
                    radius <= F(LIMITS[label][node], 10**15),
                    f"inverse error at {time}/{node} for {label}",
                )
                maxima[label][node] = max(maxima[label][node], (radius, time))
    return {
        "temperature_values": 4 * len(states),
        "initial_temperatures": 4,
        "maxima": {
            label: [
                {
                    "bound_K": F(limit, 10**15),
                    "maximum_certificate_K": radius,
                    "time_s": time,
                }
                for (radius, time), limit in zip(values, LIMITS[label], strict=True)
            ]
            for label, values in maxima.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reconstruction", type=Path, help="frozen Bench C reconstruction.npz"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = read_manifest()
    ledger = read(READOUT, RAW_SHA)
    states, _, _ = decode_inputs(ledger, frozen)
    archive = args.reconstruction.read_bytes()
    require(
        digest(archive) == frozen["reconstruction_sha256"],
        "reconstruction hash differs",
    )
    with np.load(io.BytesIO(archive), allow_pickle=False) as table:
        masses = [exact(table["pvec"][0]) * exact(f) for f in table["masses"]] + [
            STAGE_MASS
        ]
        temperatures = list(map(floats, ledger["temperatures_k"]))
        report = inverse_readout(
            states, temperatures, table["knots"], table["cp"], masses
        )
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
