"""Certify exact-real FORM-07 Kvaerno5 discretization against the ideal ODE."""

import hashlib
import json
import sys
from fractions import Fraction as F
from itertools import pairwise, zip_longest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from formal.inference.forward.accepted_execution import certify_accepted_execution
from formal.inference.forward.certify import (
    CAPACITY_FLOOR,
    TRAJECTORY_SHA256,
    read_trajectory,
)
from formal.inference.forward.certify_steps import certify as matrix_certificate
from formal.inference.forward.certify_steps import read_tableau
from formal.inference.forward.chebyshev import Polynomial, compose
from formal.inference.forward.defect import (
    EXPERIMENTS,
    MASSES,
    thermal_rhs,
    window_certificate,
)
from formal.inference.forward.floating_kernels import certify_rhs_prerequisites
from formal.inference.forward.kernels import KERNEL_INPUTS, TEMPERATURE_SUPPORT
from formal.inference.forward.material import bounds
from formal.inference.forward.newton_derivatives import exact_derivative_bounds
from formal.inference.forward.readout import combine, end_readout

TABLEAU_TRIALS_SHA256 = (
    "e47cfa329c201da282cee412e7e89b3535ce34e95aeae16b6c37607a2502dbfe"
)
SAVED_TIMES = (10, 20, 30)
DURATION = 20  # FORM-07 window [10, 30] s
COUNTER_LIMIT = F(10)  # J, strict interior checked for the clipped existence proof


def stage_polynomials(coefficients, cp, heat_primitive):
    if len(coefficients) != 6:
        raise ValueError("expected four temperatures and two energy counters")
    trial = [
        Polynomial.from_rational({(0, j): F(value) for j, value in enumerate(row)})
        for row in coefficients
    ]
    limits = [(p + Polynomial.constant(8)).bounds() for p in trial[:4]]
    # Integrate the specific heat approximation from T=8 K, so the
    # uniform specific enthalpy remainder on [7.5,8.5] is at most cp.e/2.
    energy = [
        trial[0].scale(5),
        *(
            compose(heat_primitive, p.scale(2), cp.e / 2).scale(m)
            for p, m in zip(trial[1:4], MASSES, strict=True)
        ),
        *trial[4:],
    ]
    return trial, energy, limits


def trial_certificate(stages, data, gains, material, power, ramp):
    grid, coordinates, tableau = read_tableau(data)
    cp = material.capacity
    heat_primitive = [F(0)] + [v / (2 * j) for j, v in enumerate(cp.a, 1)]
    previous_stage = [Polynomial.constant(0) for _ in range(6)]
    previous_error = F(0)
    saved_errors = {}
    saved_rows = {}
    overall_low = overall_high = F(8)
    counter_bound = F(0)
    steps = []
    for (lo, hi), stage_coefficients, gain in zip(
        pairwise(grid), stages, gains, strict=True
    ):
        duration = hi - lo
        fields = []
        defects = []
        limits = []
        counter_trial_bound = F(0)
        for i, (c, coefficients) in enumerate(
            zip(coordinates, stage_coefficients, strict=True)
        ):
            trial, state, temperature = stage_polynomials(
                coefficients, cp, heat_primitive
            )
            limits.extend(temperature)
            counter_trial_bound = max(
                counter_trial_bound, *(p.abs_bound() for p in trial[4:])
            )
            # Guard the approximation support before using the material series.
            if any(not F("7.5") <= a <= b <= F("8.5") for a, b in temperature):
                raise ValueError("trial stage outside the material approximation range")
            time = Polynomial.constant(lo + c * duration)
            fields.append(thermal_rhs(trial[:4], time, material.primitive, power, ramp))
            stage_error = F(0)
            for j, (new, old) in enumerate(zip(state, previous_stage, strict=True)):
                residual = new - old
                for a, field in zip(tableau[i][: i + 1], fields, strict=True):
                    residual -= field[j].scale(a * duration)
                stage_error += residual.abs_bound()
            defects.append(stage_error)
        lower = min(a for a, _ in limits)
        upper = max(b for _, b in limits)
        overall_low, overall_high = min(lower, overall_low), max(upper, overall_high)
        # Compare with the continuous family obtained by scaling the trial
        # residuals down to zero. The first possible exit would still obey
        # the matrix estimate and contradict this verified strict margin.
        stage_error = gain["stage_initial_error_gain"] * previous_error + gain[
            "stage_uniform_defect_weight"
        ] * max(defects)
        temperature_radius = stage_error / CAPACITY_FLOOR
        a, b = TEMPERATURE_SUPPORT
        if not a + temperature_radius < lower <= upper < b - temperature_radius:
            raise ValueError("the stage enclosure does not exclude exit")
        if counter_trial_bound + stage_error >= COUNTER_LIMIT:
            raise ValueError("the counter enclosure does not exclude exit")
        counter_bound = max(counter_bound, counter_trial_bound)
        previous_stage = state
        previous_error = gain["initial_error_gain"] * previous_error + sum(
            weight * defect
            for weight, defect in zip(gain["stage_defect_gains"], defects, strict=True)
        )
        steps.append(
            {
                "end_s": hi,
                "trial_stage_defects_J": defects,
                "trial_rate_l1_W": max(
                    sum(rate.abs_bound() for rate in field) for field in fields
                ),
                "max_stage_error_J": stage_error,
                "output_error_J": previous_error,
            }
        )
        if hi in SAVED_TIMES:
            saved_errors[int(hi)] = previous_error
            saved_rows[int(hi)] = [list(map(F, row)) for row in stage_coefficients[-1]]
    return {
        "temperature_trial_range_K": [overall_low, overall_high],
        "counter_trial_abs_bound_J": counter_bound,
        "saved_errors_J": saved_errors,
        "max_stage_error_J": max(step["max_stage_error_J"] for step in steps),
        "max_trial_stage_defect_J": max(
            max(step["trial_stage_defects_J"]) for step in steps
        ),
        "steps": steps,
    }, saved_rows


def norm_difference(left, right):
    return sum(abs(a - b) for a, b in zip_longest(left, right, fillvalue=0))


def trial_readout_difference(tableau, trajectory):
    time_grid = trajectory["time_grid_s"]
    blocks = trajectory["coefficients"]
    reference = {
        t: [
            end_readout(matrix, right=t == 30)
            for matrix in blocks[time_grid.index(t) - (t == 30)]
        ]
        for t in SAVED_TIMES
    }
    temperature = max(
        norm_difference(tableau[t][1], reference[t][1]) for t in SAVED_TIMES
    )
    windows = []
    for endpoints in (tableau, reference):
        contact, negative_background = [
            combine(
                (F(1, DURATION), endpoints[30][i]), (-F(1, DURATION), endpoints[10][i])
            )
            for i in (4, 5)
        ]
        windows.append((contact, combine((1, contact), (1, negative_background))))
    contact_error, net_error = (
        norm_difference(a, b) for a, b in zip(*windows, strict=True)
    )
    # The stage energy correction and reference background are identical.
    return temperature, {"q_c": contact_error, "N": net_error, "Q2": contact_error}


def certify(data, tableau_trials, continuous_trials):
    material = bounds()
    if (
        min(MASSES) * material.capacity_lower < CAPACITY_FLOOR
        or max(MASSES) * material.capacity.norm() > 5
    ):
        raise ValueError("unexpected heat capacity bounds")
    gains = matrix_certificate(data, conductance_cells=30, temperature_cells=32)
    results = []
    for stages, trajectory, (power, ramp) in zip(
        tableau_trials, continuous_trials, EXPERIMENTS, strict=True
    ):
        trial, saved = trial_certificate(
            stages, data, gains["steps"], material, power, ramp
        )
        temperature, watts = trial_readout_difference(saved, trajectory)
        continuous = window_certificate(
            trajectory, (material.capacity, material.primitive), power, ramp
        )
        ode_error = continuous["defect_and_join_J"]
        ode_temperature_error = ode_error / CAPACITY_FLOOR
        lower, upper = continuous["temperature_K"]
        if (
            not F("7.5") + ode_temperature_error
            < lower
            <= upper
            < F("8.5") - ode_temperature_error
        ):
            raise ValueError("the continuous reconstruction lacks a material margin")
        rk_temperature_error = max(trial["saved_errors_J"].values()) / CAPACITY_FLOOR
        window_endpoint_errors = (
            trial["saved_errors_J"][10] + trial["saved_errors_J"][30]
        )
        combined_window_error = (2 * ode_error + window_endpoint_errors) / DURATION
        trial.update(
            continuous_defect_bound_J=ode_error,
            trial_temperature_difference_K=temperature,
            trial_window_difference_W=watts,
            discretization_temperature_error_K=temperature
            + rk_temperature_error
            + ode_temperature_error,
            discretization_window_error_W={
                name: bound + combined_window_error for name, bound in watts.items()
            },
        )
        results.append(trial)
    kernel_contract = certify_rhs_prerequisites(data, material)
    return {
        "step_bounds": gains,
        "discretization": results,
        "accepted_execution_contract": certify_accepted_execution(
            data, gains, results, kernel_contract
        ),
        "rhs_primitive_contract": kernel_contract,
        "thermal_derivative_contract": exact_derivative_bounds(data, material),
    }


def main():
    raw = KERNEL_INPUTS.read_bytes()
    tableau_trials = read_trajectory(
        HERE / "tableau-trials-v1.json.gz", TABLEAU_TRIALS_SHA256
    )
    continuous_trials = read_trajectory(
        HERE / "trajectory-v1.json.gz", TRAJECTORY_SHA256
    )
    report = certify(json.loads(raw), tableau_trials, continuous_trials)
    report.update(
        kernel_inputs_sha256=hashlib.sha256(raw).hexdigest(),
        tableau_trials_sha256=TABLEAU_TRIALS_SHA256,
        trajectory_sha256=TRAJECTORY_SHA256,
    )
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
