"""Verify the nonlinear FORM-07 real thermal model against the affine archive."""

import argparse
import gzip
import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from formal.inference.certify_continuous_posterior import (
    FIXTURE_SHA256,
    FORWARD_DATA_SHA256,
    archive_grid,
    read_fixture,
    read_forward_archive,
)
from formal.inference.forward.defect import EXPERIMENTS, MASSES, window_certificate
from formal.inference.forward.kernels import certify as certify_kernels
from formal.inference.forward.material import bounds
from formal.inference.forward.readout import compare_with_archive

TRAJECTORY_SHA256 = "d31b6f7ce4f359887c7a3f26b63e76142c019bd825e21d48c12d21e4117e57d6"
CAPACITY_FLOOR = F(".045")  # J/K, common to all four temperatures
TRAJECTORY_BUDGET = F(5, 10**9)  # J


def certify(trajectory, case, forward):
    knots, predictions, values = archive_grid(case, forward)
    material = bounds()
    cp, primitive, cp_lower = (
        material.capacity,
        material.primitive,
        material.capacity_lower,
    )
    if not CAPACITY_FLOOR <= min(MASSES) * cp_lower or not max(MASSES) * cp.norm() <= 5:
        raise ValueError("the heat capacity bounds do not cover the energy certificate")

    kernels = certify_kernels(material)
    rhs_error = kernels["nominal_real_rhs_l1_error_W"]
    support_lo, support_hi = kernels["state_temperature_support_K"]
    kernel_temperature_error = 30 * rhs_error / CAPACITY_FLOOR
    kernel_power_error = (10 + 30) * rhs_error / 20
    decoder_error = kernels["decoder_abs_error_K"]

    results = []
    for model, (power, ramp), experiment, means, targets in zip(
        trajectory, EXPERIMENTS, case["experiments"], predictions, values, strict=True
    ):
        result = window_certificate(model, (cp, primitive), power, ramp)
        budget = result["defect_and_join_J"]
        low, high = result["temperature_K"]
        temperature_error = budget / CAPACITY_FLOOR
        # The same estimate up to first exit keeps the exact solution on
        # the material support; the trial reconstruction is strictly interior.
        if (
            not F("7.5") + temperature_error
            < low
            <= high
            < F("8.5") - temperature_error
        ):
            raise ValueError(
                "the defect budget does not exclude exit from material support"
            )
        observed = compare_with_archive(
            model, experiment["raw_times_s"], ramp, knots, means, targets
        )
        if (
            budget > TRAJECTORY_BUDGET
            or max(observed[:3]) > F(1442, 10**9)
            or max(observed[3:]) > F(327, 10**9)
        ):
            raise ValueError(
                "failed a premise of OUTemperatureBudget.archiveThresholds"
            )
        # Each retained temperature is a convex interpolation of grid temperatures.
        # Each endpoint contributes one joint error of the two energy counters.
        power_error = 2 * budget / 20
        observed_power = dict(zip(("q_c", "N", "Q2"), observed[3:], strict=True))
        result.update(
            archive_temperature_error_K=observed[:3],
            archive_power_error_W=observed_power,
            smooth_temperature_error_K=[x + temperature_error for x in observed[:3]],
            smooth_power_error_W={
                key: value + power_error for key, value in observed_power.items()
            },
        )
        # No first exit is possible while comparing the two continuous ODEs:
        # bound the original trajectory and its perturbation in the same cell.
        enclosure_radius = temperature_error + kernel_temperature_error
        if (
            not support_lo + enclosure_radius
            < low
            <= high
            < support_hi - enclosure_radius
        ):
            raise ValueError(
                "the kernel defect budget does not exclude exit from decoder support"
            )
        result["nominal_kernel_temperature_error_K"] = [
            error + kernel_temperature_error + decoder_error
            for error in result["smooth_temperature_error_K"]
        ]
        result["nominal_kernel_power_error_W"] = {
            key: error + kernel_power_error
            for key, error in result["smooth_power_error_W"].items()
        }
        if max(result["nominal_kernel_temperature_error_K"]) > F(2, 10**6) or max(
            result["nominal_kernel_power_error_W"].values()
        ) > F(1, 10**6):
            raise ValueError(
                "the continuous kernel model exceeds the FORM-07 transfer budget"
            )
        results.append(result)
    return {
        "conductance_cells": len(knots) - 1,
        "material_interval_K": ["7.5", "8.5"],
        "copper_cp_lower_J_kg_K": cp_lower,
        "abs_cp_polynomial_error_J_kg_K": cp.e,
        "abs_conductivity_primitive_error_W_m": primitive.e,
        "energy_budget_limit_J": TRAJECTORY_BUDGET,
        "real_kernel": kernels,
        "results": results,
    }


def read_trajectory(path, expected_digest):
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError(f"unexpected reconstruction archive {path.name}")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_archive", type=Path)
    parser.add_argument("forward_archive", type=Path)
    args = parser.parse_args()
    fixture = read_fixture(args.fixture_archive)
    forward, digest = read_forward_archive(args.forward_archive)
    trajectory = read_trajectory(HERE / "trajectory-v1.json.gz", TRAJECTORY_SHA256)
    stress, control = fixture["stress"], fixture["control"]
    for first, second in zip(
        stress["experiments"], control["experiments"], strict=True
    ):
        if first["raw_times_s"] != second["raw_times_s"]:
            raise ValueError(
                "the fixture must use the same thermal readouts in both OU cases"
            )
    result = certify(trajectory, stress, forward)
    result.update(
        fixture_sha256=FIXTURE_SHA256,
        forward_archive_sha256=digest,
        forward_data_sha256=FORWARD_DATA_SHA256,
        trajectory_sha256=TRAJECTORY_SHA256,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
