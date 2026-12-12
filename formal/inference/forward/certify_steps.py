"""Bound the exact Kvaerno5 tableau map on the FORM-07 stage support."""

import argparse
import hashlib
import json
import sys
from fractions import Fraction as F
from itertools import pairwise
from math import ceil, floor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import numpy as np

from formal.bench_a.check import Interval
from formal.inference.forward.defect import MASSES, RADIATION
from formal.inference.forward.kernels import KERNEL_INPUTS, TEMPERATURE_SUPPORT
from formal.inference.forward.material import bounds

SCALE = 2**48
GEOMETRY_SCALE = 1000
STATES = 6
STAGES = 7
DIMENSION = STATES * STAGES
# Each item has a source and (receiver, geometric multiplier) pairs. The
# two conductances out of the middle copper node share a single rate.
CHANNELS = (
    (0, ((1, 1000),)),
    (1, ((0, 1000),)),
    (1, ((2, 10),)),
    (2, ((1, 10), (3, 45))),
    (3, ((2, 45),)),
    (3, ((4, 1000),)),
    (0, ((5, 1000),)),
    (1, ((5, 1000),)),
    (2, ((5, 1000),)),
    (3, ((5, 1000),)),
)
ABSORBING = (4, 5)


def partition(lo, hi, count):
    if count < 1:
        raise ValueError("positive partition size required")
    return [lo + i * (hi - lo) / count for i in range(count + 1)]


def series_range(series, temperature):
    x = Interval(2 * (temperature.lo - 8), 2 * (temperature.hi - 8))
    result = Interval.point(F(0))
    for coefficient in reversed(series.a):
        result = Interval.point(coefficient) + x * result
    return Interval(result.lo - series.e, result.hi + series.e)


def inverse_positive(box):
    if not box.lo > 0:
        raise ValueError("heat capacity must be positive")
    return Interval(1 / box.hi, 1 / box.lo)


def material_rates(material, temperature_cells):
    base = []
    for lo, hi in pairwise(partition(*TEMPERATURE_SUPPORT, temperature_cells)):
        band = Interval(lo, hi)
        capacity = series_range(material.capacity, band)
        k = series_range(material.conductivity, band)
        reciprocal = [
            inverse_positive(Interval.point(mass) * capacity) for mass in MASSES
        ]
        radiation_derivative = Interval(4 * lo**3, 4 * hi**3)
        base.append(
            (
                Interval.point(F(".7")),
                Interval.point(F("3.5")) * reciprocal[0],
                *(k * box for box in reciprocal),
                reciprocal[2],
                Interval.point(F(".0004")),
                *(
                    Interval.point(radiation) * radiation_derivative * box
                    for radiation, box in zip(RADIATION, reciprocal, strict=True)
                ),
            )
        )
    return base


def rate_boxes(rates, conductance):
    lower, upper = [], []
    for row in rates:
        boxes = tuple(box * conductance if i == 5 else box for i, box in enumerate(row))
        lower.append([floor(SCALE * box.lo) for box in boxes])
        upper.append([ceil(SCALE * box.hi) for box in boxes])
    lo = np.array(lower, dtype=object).T
    hi = np.array(upper, dtype=object).T
    return lo + hi, hi - lo


def dyadic_matrix(matrix):
    denominator = max(entry.denominator for row in matrix for entry in row)
    rounded = np.array(
        [[int(value * denominator) for value in row] for row in matrix], dtype=object
    )
    if any(
        v != F(n, denominator)
        for row, numbers in zip(matrix, rounded, strict=True)
        for v, n in zip(row, numbers, strict=True)
    ):
        raise ValueError("expected exact dyadic tableau coefficients")
    return rounded, denominator


def candidate_inverse(h_tableau, rate_twice_center, identity):
    # Floating factorization only proposes a preconditioner. The certificate
    # subsequently checks every component with integer arithmetic.
    generator = np.zeros((STATES, STATES))
    middle = rate_twice_center.shape[1] // 2
    for rate, (source, edges) in zip(
        rate_twice_center[:, middle], CHANNELS, strict=True
    ):
        for sink, geometry in edges:
            current = (rate / (2 * SCALE)) * geometry / GEOMETRY_SCALE
            generator[source, source] -= current
            generator[sink, source] += current
    matrix = np.eye(DIMENSION) - np.kron(h_tableau, generator)
    precondition = np.vectorize(lambda value: round(value * SCALE), otypes=[object])(
        np.linalg.inv(matrix)
    )
    for j in range(STAGES):
        for sink in ABSORBING:
            column = j * STATES + sink
            precondition[:, column] = SCALE * identity[:, column]
    return precondition


def defect_majorant(precondition, integrals, integral_scale, identity, rate_boxes_2):
    mids2, widths = rate_boxes_2
    # Q = R (h A ⊗ I). R and the integrals here are scaled exact integers.
    q = precondition @ np.kron(integrals, identity[:STATES, :STATES])
    residual = (SCALE * identity - precondition) * (
        integral_scale * SCALE * GEOMETRY_SCALE
    )
    bound = np.zeros((DIMENSION, DIMENSION), dtype=object)
    divisor = 2 * SCALE * integral_scale * GEOMETRY_SCALE
    for j in range(STAGES):
        block = q[:, j * STATES : (j + 1) * STATES]
        for s in range(STATES - len(ABSORBING)):
            channels = [k for k, (src, _) in enumerate(CHANNELS) if src == s]
            coefficients = np.array(
                [
                    sum(w * (block[:, dst] - block[:, s]) for dst, w in CHANNELS[k][1])
                    for k in channels
                ],
                dtype=object,
            ).T
            col = j * STATES + s
            center2 = 2 * residual[:, col, None] + coefficients @ mids2[channels]
            width = abs(coefficients) @ widths[channels]
            num = np.max(abs(center2) + width, axis=1)
            bound[:, col] = -(-num // divisor)
    return bound


def verified_error_bound(majorant, centers, center_scale):
    h = np.asarray(majorant, dtype=float) / SCALE
    # The first column proves a strict positive weight witness. The other
    # columns are proposed upper bounds for |exact solution - center|.
    system = np.eye(DIMENSION) - h
    forcing = majorant @ abs(centers)
    candidate = np.linalg.solve(
        system,
        np.column_stack(
            (
                np.ones(DIMENSION),
                np.asarray(forcing, dtype=float) / (SCALE * center_scale) + 1e-8,
            )
        ),
    )
    weight = np.vectorize(lambda x: ceil(x * SCALE), otypes=[object])(candidate[:, 0])
    error = np.vectorize(lambda x: ceil(x * center_scale), otypes=[object])(
        candidate[:, 1:]
    )
    if (
        np.min(weight) <= 0
        or np.any(majorant @ weight >= SCALE * weight)
        or np.min(error) < 0
        or np.any(majorant @ error + forcing > SCALE * error)
    ):
        raise ArithmeticError("could not validate the proposed inverse bounds")
    return error


def certify_step(step, tableau, rates, identity):
    integrals, denominator = dyadic_matrix([[step * a for a in row] for row in tableau])
    precondition = candidate_inverse(
        np.asarray(integrals, dtype=float) / denominator, rates[0], identity
    )
    h = defect_majorant(precondition, integrals, denominator, identity, rates)
    # Stage RHS columns are repeated identity for input error, or one
    # coordinate of one stage for an additive stage defect.
    initial = precondition.reshape(DIMENSION, STAGES, STATES).sum(axis=1)
    # Add the signed rate-defect RHS h A ⊗ I. Both the identity and
    # tableau products have a common exact dyadic scale in the enclosure.
    rate_rhs = np.kron(integrals, identity[:STATES, :STATES])
    center_scale = SCALE * denominator
    centers = np.column_stack(
        (initial * denominator, precondition * denominator, precondition @ rate_rhs)
    )
    radii = verified_error_bound(h, centers, center_scale)
    stage_bounds = []
    for i in range(0, DIMENSION, STATES):
        center, radius = centers[i : i + STATES], radii[i : i + STATES]
        active = STATES - len(ABSORBING)
        # Exact conservation accounts for positive parts of input columns.
        deficits = np.maximum(0, radius[:, :active] - center[:, :active])
        gain = F(center_scale + 2 * max(deficits.sum(axis=0)), center_scale)
        state, rate = np.split(center[:, STATES:], 2, axis=1)
        state_radius, rate_radius = np.split(radius[:, STATES:], 2, axis=1)
        state_gains = column_gains(state, state_radius, center_scale)
        rate_gains = column_gains(rate, rate_radius, center_scale)
        stage_bounds.append((gain, state_gains, rate_gains))
    gain, local, rate = stage_bounds[-1]
    # The returned output is the final tableau assembly. Its difference
    # is the last witness error minus the last assembly defect.
    last_state = centers[-STATES:, STATES : STATES + DIMENSION]
    corrected = last_state - center_scale * identity[-STATES:]
    corrected_gains = column_gains(
        corrected, radii[-STATES:, STATES : STATES + DIMENSION], center_scale
    )
    return {
        "initial_error_gain": gain,
        "stage_defect_gains": local,
        "output_rate_defect_gains_s": rate,
        "output_corrected_state_defect_gains": corrected_gains,
        "stage_initial_error_gain": max(x for x, _, _ in stage_bounds),
        "stage_uniform_defect_weight": max(sum(x) for _, x, _ in stage_bounds),
        "stage_uniform_rate_weight_s": max(sum(x) for _, _, x in stage_bounds),
    }


def column_gains(center, radius, center_scale):
    local = (abs(center) + radius).sum(axis=0)
    return [F(max(columns), center_scale) for columns in local.reshape(STAGES, STATES)]


def read_tableau(data):
    grid = list(map(F, data["step_grid_s"]))
    lower = [[], *data["tableau_lower"]]
    diagonal = data["tableau_diagonal"]
    coordinates = list(map(F, data["stage_abscissae"]))
    if len(lower) != STAGES or len(diagonal) != STAGES or len(coordinates) != STAGES:
        raise ValueError("unexpected number of Kvaerno5 stages")
    tableau = [
        list(map(F, lower[i])) + [F(value)] + [F(0)] * (STAGES - i - 1)
        for i, value in enumerate(diagonal)
    ]
    if (
        len(grid) != 21
        or grid[0] != 0
        or grid[-1] != 30
        or not all(a < b for a, b in pairwise(grid))
        or any(len(row) != STAGES for row in tableau)
        or diagonal[0] != 0
        or any(a <= 0 for a in diagonal[1:])
        or list(map(F, data["tableau_output"])) != tableau[-1]
    ):
        raise ValueError("unexpected grid or a non-stiffly-accurate tableau")
    return grid, coordinates, tableau


def certify(data, conductance_cells, temperature_cells):
    grid, _, tableau = read_tableau(data)
    rates = material_rates(bounds(), temperature_cells)
    bands = [
        rate_boxes(rates, Interval(lo, hi))
        for lo, hi in pairwise(partition(F(".45"), F("1.05"), conductance_cells))
    ]
    field_lipschitz = max(
        F(
            max(
                sum(
                    max((twice_midpoints + widths)[k])
                    * sum(geometry for _, geometry in edges)
                    for k, (src, edges) in enumerate(CHANNELS)
                    if src == source
                )
                for source in range(STATES - len(ABSORBING))
            ),
            SCALE * GEOMETRY_SCALE,
        )
        for twice_midpoints, widths in bands
    )
    identity = np.eye(DIMENSION, dtype=object)
    unique_steps = {}
    report = []
    global_gain = F(1)
    stage_weight = F(0)
    output_weight = F(0)
    for left, right in pairwise(grid):
        dt = right - left
        if dt not in unique_steps:
            results = [certify_step(dt, tableau, band, identity) for band in bands]
            unique_steps[dt] = {
                key: (
                    [
                        max(col)
                        for col in zip(*(row[key] for row in results), strict=True)
                    ]
                    if isinstance(value, list)
                    else max(row[key] for row in results)
                )
                for key, value in results[0].items()
            }
        limits = unique_steps[dt]
        gain = limits["initial_error_gain"]
        global_gain *= gain
        stage_weight = gain * stage_weight + sum(limits["stage_defect_gains"])
        output_weight = gain * output_weight + 1
        report.append({"end_s": right, **limits})
    return {
        "conductance_cells": conductance_cells,
        "temperature_cells": temperature_cells,
        "distinct_durations": len(unique_steps),
        "field_lipschitz_per_s": field_lipschitz,
        "global_initial_error_gain": global_gain,
        "global_uniform_stage_defect_weight": stage_weight,
        "global_uniform_output_defect_weight": output_weight,
        "steps": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conductance-cells", type=int, default=30)
    parser.add_argument("--temperature-cells", type=int, default=32)
    args = parser.parse_args()
    digest = KERNEL_INPUTS.read_bytes()
    result = certify(json.loads(digest), args.conductance_cells, args.temperature_cells)
    result["kernel_inputs_sha256"] = hashlib.sha256(digest).hexdigest()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
