"""Conditional error budget for a successful, supported FORM-07 CPU execution."""

from fractions import Fraction as F
from itertools import pairwise
from math import ceil

from .certify import CAPACITY_FLOOR
from .certify_steps import read_tableau

UNIT = F(1, 2**53)
ABS_ROUNDING = F(1, 2**100)  # overbounds subnormal rounding by a wide margin
RHS_ERROR_W = F("5e-11")
INITIAL_ERROR_J = F("1e-12")
STORED_ENERGY_NORM_J = F(36)
STORED_RATE_NORM_W = F(".088")
READOUT_ERROR_K = F("8e-9")
POWER_READOUT_ERROR_W = F("1e-12")
TEMPERATURE_BUDGET_K = F("0.366e-6")
POWER_BUDGET_W = F("0.668e-6")
COORDINATES = 6


def gamma(count):
    return count * UNIT / (1 - count * UNIT)


def upward(error):
    # Keep the exact recurrence short while preserving every upper bound.
    return F(ceil(error * 10**30), 10**30)


def cauchy_limits(options):
    if not (
        options["controller"] == "StepTo"
        and options["solver"] == "_JumpKvaerno5Fixed"
        and options["root_finder"] == "Newton"
        and options["root_norm"] == "max_norm"
        and options["cauchy_termination"] is True
        and options["root_iterations_limit"] == 16
        and options["fsal"] is True
        and options["ssal"] is False
        and options["interpolation"]
        == "ThirdOrderHermitePolynomialInterpolation.from_k"
    ):
        raise ValueError(
            "the successful-run model requires the frozen rate-space branch"
        )
    atol = F(options["root_atol"])
    rtol = F(options["root_rtol"])
    # The residual subtraction, scaling, and final Newton subtraction are
    # rounded. Also permit one reciprocal and one product for the test ratio.
    ratio_factor = (1 + UNIT) ** 2 / (1 - UNIT) ** 2
    residual_atol = (ratio_factor * atol + ABS_ROUNDING) / (1 - UNIT)
    correction_atol = ratio_factor * (
        (1 + UNIT) * atol + (2 + UNIT) * ABS_ROUNDING
    ) + ABS_ROUNDING / (1 - UNIT)
    correction_rtol = ratio_factor * (1 + UNIT) ** 2 * rtol + UNIT / (1 - UNIT)
    effective_atol = F("1.19330e-11")
    effective_rtol = F("1.00001e-9")
    if not (
        0 < atol
        and 0 <= rtol
        and max(residual_atol, correction_atol) <= effective_atol
        and correction_rtol <= effective_rtol
    ):
        raise ValueError("rounded Cauchy limits exceed the effective budgets")
    return effective_atol, effective_rtol


def assembly_limits(grid, tableau):
    # Bound expression rounding with a sum of absolute source magnitudes,
    # including step subtraction, increment scaling, and the final addition.
    h_max = max(right - left for left, right in pairwise(grid))
    max_row = max(sum(map(abs, row)) for row in tableau)
    increment_norm = h_max * STORED_RATE_NORM_W
    stage = (
        gamma(18) * (STORED_ENERGY_NORM_J + max_row * increment_norm)
        + 2**48 * ABS_ROUNDING
    )
    # Endpoint evaluation of the Hermite polynomial. At a saved step boundary
    # the normalized argument is exactly 0 or 1. Bound both cubic coefficients,
    # their Horner evaluation and the absolute initial-state contribution.
    dense = (
        gamma(12) * (11 * STORED_ENERGY_NORM_J + 6 * increment_norm)
        + 2**48 * ABS_ROUNDING
    )
    assembly_bound, dense_bound = F("0.1e-12"), F("0.6e-12")
    if stage > assembly_bound or dense > dense_bound:
        raise ValueError("cannot establish the assembly/readout arithmetic budgets")
    return assembly_bound, dense_bound


def certify_accepted_execution(data, gains, ideal_trials):
    grid, _, tableau = read_tableau(data)
    if any(row[i] != tableau[-1][-1] for i, row in enumerate(tableau) if i):
        raise ValueError("expected one common diagonal on the implicit stages")
    gamma_stage = tableau[-1][-1]
    atol, rtol = cauchy_limits(data["execution_options"])
    assembly, dense = assembly_limits(grid, tableau)
    lipschitz = gains["field_lipschitz_per_s"]
    residual = COORDINATES * atol
    correction_base = (residual + rtol * (residual + RHS_ERROR_W)) / (1 - rtol)
    correction_slope = rtol / (1 - rtol)
    rate_base = residual + RHS_ERROR_W + correction_base
    cases = []
    for trial in ideal_trials:
        bounds = []
        previous_error = INITIAL_ERROR_J
        previous_offset = F(0)
        for (start, end), steps, exact in zip(
            pairwise(grid), gains["steps"], trial["steps"], strict=True
        ):
            h = end - start
            fsal = previous_offset + 2 * assembly
            gamma_h = gamma_stage * h
            state_weight = steps["stage_uniform_defect_weight"]
            rate_weight = steps["stage_uniform_rate_weight_s"]
            incoming = steps["stage_initial_error_gain"] * previous_error
            ideal_rate = (
                exact["trial_rate_l1_W"] + lipschitz * exact["max_stage_error_J"]
            )
            # The rate at a supported old witness is bounded by the ideal
            # stage rate plus L times its state error. Substitute the affine
            # rate dependence of the Newton allowances and isolate this rate.
            intercept = (
                incoming
                + state_weight * (fsal + gamma_h * correction_base + assembly)
                + rate_weight * rate_base
            )
            slope = (state_weight * gamma_h + rate_weight) * correction_slope
            if lipschitz * slope >= 1:
                raise ValueError("the accepted-rate error budget is not contractive")
            rate = upward(
                (ideal_rate + lipschitz * intercept) / (1 - lipschitz * slope)
            )
            correction = correction_base + correction_slope * rate
            rate_gap = rate_base + correction_slope * rate
            if rate + rate_gap > STORED_RATE_NORM_W:
                raise ValueError("could not justify the stored-rate assembly scale")

            implicit = gamma_h * correction + assembly
            weights = steps["output_corrected_state_defect_gains"]
            stage_error = (
                incoming + state_weight * max(fsal, implicit) + rate_weight * rate_gap
            )
            previous_error = upward(
                steps["initial_error_gain"] * previous_error
                + weights[0] * fsal
                + sum(weights[1:]) * implicit
                + sum(steps["output_rate_defect_gains_s"]) * rate_gap
                + assembly
            )
            previous_offset = implicit
            bounds.append(
                {
                    "end_s": end,
                    "ideal_rate_at_witness_l1_W": rate,
                    "old_witness_error_l1_J": stage_error,
                    "output_error_l1_J": previous_error,
                }
            )
        saved = {
            int(row["end_s"]): row["output_error_l1_J"] + dense
            for row in bounds
            if row["end_s"] in (10, 20, 30)
        }
        temperature = max(saved.values()) / CAPACITY_FLOOR + READOUT_ERROR_K
        power = (saved[10] + saved[30]) / 20 + POWER_READOUT_ERROR_W
        if temperature > TEMPERATURE_BUDGET_K or power > POWER_BUDGET_W:
            raise ValueError("accepted execution budget exceeds the FORM-07 allowance")
        cases.append(
            {
                "steps": bounds,
                "temperature_bound_K": temperature,
                "window_power_bound_W": power,
            }
        )
    return {
        "rhs_error_assumption_W": RHS_ERROR_W,
        "initial_error_assumption_J": INITIAL_ERROR_J,
        "absolute_assembly_state_norm_assumption_J": STORED_ENERGY_NORM_J,
        "temperature_readout_assumption_K": READOUT_ERROR_K,
        "power_readout_assumption_W": POWER_READOUT_ERROR_W,
        "effective_newton_atol_W": atol,
        "effective_newton_rtol": rtol,
        "assembly_bound_J": assembly,
        "hermite_readout_bound_J": dense,
        "results": cases,
    }
