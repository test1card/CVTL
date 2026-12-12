"""Conditional error budget for a successful, supported FORM-07 CPU execution."""

from fractions import Fraction as F
from itertools import pairwise
from math import ceil

from .certify import CAPACITY_FLOOR
from .certify_steps import read_tableau
from .defect import EXPERIMENTS, MASSES
from .kernels import TEMPERATURE_SUPPORT

UNIT = F(1, 2**53)
ABS_ROUNDING = F(1, 2**100)  # overbounds subnormal rounding by a wide margin
RHS_ERROR_W = F("5e-11")
STORED_ENERGY_NORM_J = F(36)
STORED_RATE_NORM_W = F(".088")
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
    assembly_bound = F("0.1e-12")
    if stage > assembly_bound:
        raise ValueError("cannot establish the stage assembly arithmetic budget")
    return assembly_bound


def rounded(magnitude, inherited=0, size=1):
    """Propagate a sum of absolute errors through one componentwise rounding."""
    return inherited + UNIT * (magnitude + inherited) + size * ABS_ROUNDING


def readout_limits(data, grid, tableau):
    if (
        data["target_window_s"] != [10.0, 30.0]
        or data["forcing_grid_s"] != [0.0, 10.0, 20.0, 30.0]
        or data["stage_capacity_J_K"] != 2.0
        or not {0, 10, 20, 30} <= set(grid)
    ):
        raise ValueError("unexpected FORM-07 readout window")
    h = max(F(float(b - a)) for a, b in pairwise(grid))
    energy = STORED_ENERGY_NORM_J
    k = h * STORED_RATE_NORM_W

    def rn(magnitude, inherited=0):
        return rounded(magnitude, inherited, COORDINATES)

    # Exact Hermite identities hold with the same stored h in both
    # increments. Include the standalone products and contracted lowerings.
    increment = rn(k)
    a = rn(2 * k, 2 * increment)
    a = rn(2 * k + 2 * energy, a + rn(2 * energy))
    a = rn(2 * k + 4 * energy, a + rn(2 * energy))
    b = rn(2 * k, 2 * increment)
    b = rn(3 * k, b + increment)
    b = rn(3 * k + 3 * energy, b + rn(3 * energy))
    b = rn(3 * k + 6 * energy, b + rn(3 * energy))
    partial = rn(k + 2 * energy, a + b)
    partial = rn(2 * energy, partial + increment)
    dense = rn(energy, partial)

    # The retained temperature interpolation uses exact time and temperature
    # differences by Sterbenz, then one division, product and addition.
    lo, hi = map(F, data["decoder_cell_K"])
    if not F("7.5") <= lo < hi <= F("8.5"):
        raise ValueError("unexpected material cell for observation interpolation")
    interpolation = rounded(9, rounded(1, rounded(1)))

    # The host N uses enthalpy differences. On the exact tableau, conservation
    # relates this to the counter definition including the output row sum.
    norm = 2 * (energy + dense)
    qc = rounded(norm / 20, rounded(norm) / 20)
    enthalpy_sum = rounded(norm, size=4)
    for _ in range(3):
        enthalpy_sum = rounded(norm, enthalpy_sum)
    mean = rounded(norm / 20, enthalpy_sum / 20)
    weight_sum = sum(tableau[-1])
    background = F(".24")
    background_error = abs(F(data["stage_background_W"]) - background)
    windows = []
    for (power, ramp), forcing, heater in zip(
        EXPERIMENTS, data["stage_forcing_K"], data["heater_power_W"], strict=True
    ):
        _, start, _, stop = map(F, forcing)
        if not (F("7.9") <= start <= F("8.1") and F("7.9") <= stop <= F("8.1")):
            raise ValueError("unexpected stage temperatures in the host window")
        # Sterbenz makes the temperature subtraction exact. Scaling its
        # result by two is exact over this range, leaving one division.
        stage = F(float(2 * (stop - start) / 20))
        stage_error = abs(stage - 2 * ramp)
        net = rounded(power + norm / 20, abs(F(heater) - power) + mean)
        net = rounded(power + norm / 20 + abs(2 * ramp), net + stage_error)
        net += power * abs(1 - weight_sum)
        q2 = rounded(norm / 20 + background, qc + background_error)
        q2 = rounded(norm / 20 + background + abs(2 * ramp), q2 + stage_error)
        windows.append({"q_c": qc, "N": net, "Q2": q2})
    return dense, interpolation, windows


def certify_accepted_execution(data, gains, ideal_trials, kernels):
    grid, _, tableau = read_tableau(data)
    if any(row[i] != tableau[-1][-1] for i, row in enumerate(tableau) if i):
        raise ValueError("expected one common diagonal on the implicit stages")
    gamma_stage = tableau[-1][-1]
    atol, rtol = cauchy_limits(data["execution_options"])
    assembly = assembly_limits(grid, tableau)
    dense, interpolation, window_arithmetic = readout_limits(data, grid, tableau)
    lipschitz = gains["field_lipschitz_per_s"]
    rhs_error = kernels["conditional_rhs_error_l1_W"]
    decoder_error = kernels["decoder"]["decoder_error_bound_K"]
    absolute_thermal = (
        kernels["decoder"]["absolute_heater_enthalpy_J"]
        + sum(MASSES) * kernels["decoder"]["absolute_copper_enthalpy_J_kg"]
    )
    residual = COORDINATES * atol
    correction_base = (residual + rtol * (residual + rhs_error)) / (1 - rtol)
    correction_slope = rtol / (1 - rtol)
    rate_base = residual + rhs_error + correction_base
    cases = []
    for trial, arithmetic in zip(ideal_trials, window_arithmetic, strict=True):
        bounds = []
        # The trial represents the supported shifted temperatures. Both
        # counter origins are zero, so their absolute values are also bounded
        # by the archive. Every rounded step output adds its transferred error.
        absolute_trial = absolute_thermal + 2 * trial["counter_trial_abs_bound_J"]
        absolute_output = absolute_trial
        # Both coordinate systems subtract their own energy origin at the
        # common physical start. The shifted state begins at exact zero.
        previous_error = F(0)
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
            absolute_output = max(
                absolute_output,
                absolute_trial + previous_error + exact["output_error_J"],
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
        low, high = trial["temperature_trial_range_K"]
        support_low, support_high = TEMPERATURE_SUPPORT
        # The ideal stage interval already encloses a continuous family of
        # exact states up to an energy error. The enthalpy margin certifies
        # existence of an inverse for the rounded saved states in the same
        # box, before the pointwise decoder contract is applied there.
        if (max(saved.values()) + trial["max_stage_error_J"]) / CAPACITY_FLOOR >= min(
            low - support_low, support_high - high
        ):
            raise ValueError("rounded saves may leave the decoder support")
        readout = decoder_error + interpolation
        temperature = max(saved.values()) / CAPACITY_FLOOR + readout
        power = (saved[10] + saved[30]) / 20 + max(arithmetic.values())
        if temperature > TEMPERATURE_BUDGET_K or power > POWER_BUDGET_W:
            raise ValueError("accepted execution budget exceeds the FORM-07 allowance")
        if absolute_output > STORED_ENERGY_NORM_J:
            raise ValueError("rounded outputs exceed the assembly state budget")
        cases.append(
            {
                "steps": bounds,
                "temperature_bound_K": temperature,
                "window_power_bound_W": power,
                "absolute_step_output_norm_bound_J": upward(absolute_output),
            }
        )
    return {
        "rhs_allowance_W": RHS_ERROR_W,
        "conditional_rhs_error_bound_W": rhs_error,
        "initial_difference_after_rebasing_J": F(0),
        "absolute_assembly_state_norm_assumption_J": STORED_ENERGY_NORM_J,
        "temperature_decoder_readout_bound_K": decoder_error,
        "temperature_interpolation_roundoff_bound_K": interpolation,
        "power_readout_roundoff_and_bias_bounds_W": window_arithmetic,
        "effective_newton_atol_W": atol,
        "effective_newton_rtol": rtol,
        "assembly_bound_J": assembly,
        "hermite_readout_bound_J": dense,
        "results": cases,
    }
