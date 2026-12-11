"""Conditional predictor and Newton-iterate support for the fixed Kvaerno5 runs."""

import argparse
import hashlib
import json
import sys
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from formal.bench_a.check import Interval
from formal.inference.forward.accepted_execution import (
    ABS_ROUNDING,
    STORED_ENERGY_NORM_J,
    STORED_RATE_NORM_W,
    gamma,
    upward,
)
from formal.inference.forward.certify import read_trajectory
from formal.inference.forward.certify_steps import read_tableau, series_range
from formal.inference.forward.certify_tableau import (
    TABLEAU_TRIALS_SHA256,
    stage_polynomials,
)
from formal.inference.forward.chebyshev import Polynomial, compose
from formal.inference.forward.defect import EXPERIMENTS, MASSES, thermal_rhs
from formal.inference.forward.kernels import KERNEL_INPUTS
from formal.inference.forward.material import bounds
from formal.inference.forward.newton_bridge import (
    accepted_rate_from_tableau,
    enclose_updates,
    implicit_tableau_inverse,
)
from formal.inference.forward.newton_cauchy import (
    paired_rhs_limits,
    termination_bound,
    zero_diagonal_termination_bound,
)
from formal.inference.forward.newton_derivatives import exact_derivative_bounds


def signed_distance(poly):
    lo, hi = poly.bounds()
    return max(lo, -hi)


def weighted_error(weights, errors):
    return sum(abs(w) * e for w, e in zip(weights, errors, strict=True))


def certify_predictors(data, cert, trials):
    grid, c, A = read_tableau(data)
    lipschitz = F(cert["step_bounds"]["field_lipschitz_per_s"])
    ac = cert["accepted_execution_contract"]
    rhs = F(ac["conditional_rhs_error_bound_W"])
    atol, rtol = map(F, [ac["effective_newton_atol_W"], ac["effective_newton_rtol"]])
    residual = 6 * atol
    correction_base = (residual + rtol * (residual + rhs)) / (1 - rtol)
    rate_base = residual + rhs + correction_base
    rate_slope = rtol / (1 - rtol)
    material = bounds()
    cp = material.capacity
    cpH = [F(0)] + [v / (2 * j) for j, v in enumerate(cp.a, 1)]
    cp_range = series_range(cp, Interval(F("7.5"), F("8.5")))
    capmax = MASSES[2] * cp_range.hi
    capmins = [F(5), *(m * cp_range.lo for m in MASSES)]
    decoder = F(ac["temperature_decoder_readout_bound_K"])
    tb = F(
        cert["rhs_primitive_contract"][
            "forcing_error_bound_from_cpu_primitive_contracts_K"
        ]
    )
    # Allows time and stage-state assembly, including predictor dot and scaling.
    # The separate proof of this roundoff bound below uses the previously accepted rate scale.
    fp = F("0.2e-12")
    fmax = STORED_RATE_NORM_W
    ebase = STORED_ENERGY_NORM_J
    predictors = [list(map(F, row)) for row in data["tableau_predictor"]]
    if (
        any(len(row) != i for i, row in enumerate(predictors, 1))
        or len(predictors) != 6
        or any(row[i] != A[1][1] for i, row in enumerate(A) if i)
    ):
        raise ValueError("unexpected implicit predictor tableau")
    rowmax = max(sum(map(abs, row)) for row in A)
    pmax = max(sum(map(abs, row)) for row in predictors)
    hmax = max(b - a for a, b in pairwise(grid))
    gmax = max(row[i] for i, row in enumerate(A))
    # Permit an additional 1 W displacement of the current bottom rate in the bound
    # on evaluation of the old bottom state. The exported radii consume less than 1 W.
    if not (
        gamma(32) * (ebase + hmax * (rowmax * fmax + gmax * (pmax * fmax + 1)))
        + 2**20 * ABS_ROUNDING
        < fp
    ):
        raise ValueError("could not bound predictor assembly arithmetic")
    material_margin = capmax * (decoder + tb)
    inverse_tableau = implicit_tableau_inverse(A)
    thermal_derivatives = exact_derivative_bounds(data, material)
    curvatures = thermal_derivatives["thermal_enthalpy_hessian_l1_bound_W_J2"][1:]
    # The seventh runtime state separately records the constant heater rate.
    # Its ideal residual has zero state derivative.
    heater_rate = F(".071")
    predictor_roundoff = gamma(8) * pmax * (fmax + heater_rate) + 2**20 * ABS_ROUNDING
    paired = paired_rhs_limits(data, material, cert["rhs_primitive_contract"])
    report = []
    for n, (power, ramp) in enumerate(EXPERIMENTS):
        acc = ac["results"][n]["steps"]
        disc = cert["discretization"][n]["steps"]
        heater_encoding = abs(F(data["heater_power_W"][n]) - power)
        heater_gap = (
            atol
            + correction_base
            + heater_encoding
            + rate_slope * max(F(row["ideal_rate_at_witness_l1_W"]) for row in acc)
        )
        if power + heater_gap >= heater_rate:
            raise ValueError("unverified heater-counter returned-rate bound")
        initial_iterations = zero_diagonal_termination_bound(
            2 * power + rhs + heater_encoding, data["execution_options"]
        )
        block = trials[n]
        prevnodes = [Polynomial.constant(0)] * 4
        prev = prevnodes[3]
        carried_field = None
        carried_error = None
        previous_q_correction = F(0)
        rows = []
        for s, ((a, b), stage_coeffs) in enumerate(
            zip(pairwise(grid), block, strict=True)
        ):
            dt = b - a
            incoming = (
                F(acc[s - 1]["output_error_l1_J"]) + F(disc[s - 1]["output_error_J"])
                if s
                else F(0)
            )
            E = F(acc[s]["old_witness_error_l1_J"]) + F(disc[s]["max_stage_error_J"])
            baseline = rate_base + rate_slope * F(acc[s]["ideal_rate_at_witness_l1_W"])
            rateerr = lipschitz * E + baseline
            fields = []
            vectors = []
            errors = []
            for i, stage in enumerate(stage_coeffs):
                t = a + c[i] * dt
                trial, state, temperature = stage_polynomials(stage, cp, cpH)
                rhs_vector = thermal_rhs(
                    trial[:4], Polynomial.constant(t), material.primitive, power, ramp
                )
                fi = rhs_vector[3]
                if i:
                    lower = list(A[i][:i])
                    pred = predictors[i - 1]
                    coeff = [
                        al + A[i][i] * p for al, p in zip(lower, pred, strict=True)
                    ]
                    q = dt * A[i][i]
                    boundary = compose(
                        cpH, Polynomial.constant(2 * ramp * t), cp.e / 2
                    ).scale(MASSES[2])
                    partial = prev - boundary
                    predicted = prev - boundary
                    fd = fi
                    for al, be, w, f in zip(lower, pred, coeff, fields, strict=True):
                        partial = partial + f.scale(dt * al)
                        predicted = predicted + f.scale(dt * w)
                        fd = fd - f.scale(be)

                    # H(T2) in the trial same-origin enthalpy system. Charge
                    # the maximum relative shift from decoding and forcing.
                    common = incoming + fp + material_margin
                    predictor_prior_error = dt * weighted_error(coeff, errors)
                    trial_prior_error = dt * weighted_error(lower, errors)
                    predmargin = (
                        signed_distance(predicted) - common - predictor_prior_error
                    )
                    rootmargin = (
                        signed_distance(partial + fi.scale(q))
                        - common
                        - trial_prior_error
                    )
                    radius = rootmargin / q
                    predrate = (
                        fd.abs_bound()
                        + weighted_error(pred, errors)
                        + gamma(8) * pmax * fmax
                        + 2**20 * ABS_ROUNDING
                    )
                    node_bounds = []
                    node_rates = []
                    nominal_errors = []
                    trial_rates = []
                    for node in range(4):
                        src = prevnodes[node] - state[node]
                        for w, v in zip(coeff, vectors, strict=True):
                            src = src + v[node].scale(dt * w)
                        lo, hi = src.bounds()
                        nominal_errors.append(max(abs(lo), abs(hi)))
                        ep = incoming + fp + predictor_prior_error
                        loT, hiT = temperature[node]
                        low = loT + min(lo - ep, F(0)) / capmins[node]
                        high = hiT + max(hi + ep, F(0)) / capmins[node]
                        low -= decoder
                        high += decoder
                        if not F("7.95") < low <= high < F("8.2"):
                            raise ValueError(
                                "predictor leaves the verified temperature region"
                            )
                        trial_error = (
                            prevnodes[node] - state[node] + rhs_vector[node].scale(q)
                        )
                        for w, v in zip(lower, vectors, strict=True):
                            trial_error = trial_error + v[node].scale(dt * w)
                        elo, ehi = trial_error.bounds()
                        prior = incoming + fp + trial_prior_error
                        lower_reserve = (
                            (loT - F("7.95") - decoder) * capmins[node] + elo - prior
                        )
                        upper_reserve = (
                            (F("8.2") - hiT - decoder) * capmins[node] - ehi - prior
                        )
                        # If both trial and support limit lie inside [7.5,8.5] then
                        # the true enthalpy separation is at least Cmin times the gap.
                        trial_rates.append(min(lower_reserve, upper_reserve) / q)
                        node_bounds.append((low, high))
                        node_rates.append(
                            capmins[node] * min(low - F("7.95"), F("8.2") - high) / q
                        )
                    trial_defects = list(map(F, disc[s]["trial_stage_defects_J"]))
                    rate_gap = abs(1 - sum(pred)) * power
                    for j, rate in enumerate(rhs_vector):
                        difference = rate
                        for w, v in zip(pred, vectors, strict=True):
                            difference = difference - v[j].scale(w)
                        rate_gap += difference.abs_bound()
                    rate_gap += weighted_error(pred, errors)
                    rate_gap += sum(map(abs, pred)) * heater_gap + predictor_roundoff
                    first, invariant, following, equation_defect = enclose_updates(
                        curvatures,
                        nominal_errors,
                        incoming + fp + predictor_prior_error,
                        incoming + fp + trial_prior_error + trial_defects[i],
                        q,
                        lipschitz,
                        rate_gap,
                        trial_rate_norm=F(disc[s]["trial_rate_l1_W"]) + power,
                        rhs_error=rhs + heater_encoding + lipschitz * fp,
                    )
                    allowed = min(*trial_rates, radius)
                    if invariant >= allowed:
                        raise ValueError(
                            "stage Newton invariant exceeds domain or contact margin"
                        )
                    base_error = incoming + fp + trial_prior_error + trial_defects[i]
                    offset = base_error + q * invariant
                    spans = [
                        (trial[left] - trial[right]).abs_bound()
                        + offset * (1 / capmins[left] + 1 / capmins[right])
                        + 2 * decoder
                        for left, right in ((1, 2), (2, 3))
                    ]
                    count, residual_bound, correction_bound = termination_bound(
                        paired,
                        q,
                        lipschitz,
                        curvatures,
                        F(disc[s]["trial_rate_l1_W"]) + power,
                        base_error,
                        first,
                        invariant,
                        following,
                        spans,
                        max(x.abs_bound() for x in rhs_vector[:4]),
                        data["execution_options"],
                    )
                    rows.append(
                        {
                            "step": s,
                            "stage": i,
                            "predictor_contact_margin_J": -upward(-predmargin),
                            "predictor_min_K": -upward(
                                -min(lo for lo, _ in node_bounds)
                            ),
                            "predictor_max_K": upward(max(hi for _, hi in node_bounds)),
                            "joint_around_trial_radius_W": -upward(
                                -min(*trial_rates, radius)
                            ),
                            "joint_after_predictor_radius_W": -upward(
                                -min(*node_rates, predmargin / q)
                            ),
                            "predictor_bottom_error_W": upward(predrate),
                            "first_newton_error_W": upward(first),
                            "newton_invariant_W": upward(invariant),
                            "next_newton_error_W": upward(following),
                            "newton_rate_equation_defect_W": upward(equation_defect),
                            "newton_max_iterations": count,
                            "final_residual_bound_W": upward(residual_bound),
                            "final_correction_bound_W": upward(correction_bound),
                        }
                    )
                    # Subtract the trial tableau row from the prior old-state assembly,
                    # then account for the difference between its old and returned rates.
                    correction = correction_base + rate_slope * F(
                        acc[s]["ideal_rate_at_witness_l1_W"]
                    )
                    defect = F(disc[s]["trial_stage_defects_J"][i])
                    stored_error = min(
                        rateerr,
                        (E + incoming + trial_prior_error + fp + defect) / q
                        + correction,
                    )
                    stored_error = min(
                        stored_error,
                        accepted_rate_from_tableau(
                            inverse_tableau[i - 1],
                            A,
                            dt,
                            incoming,
                            errors[0],
                            E,
                            fp,
                            q * correction,
                            trial_defects,
                        ),
                    )
                elif carried_field is not None:
                    # Across FSAL the stored rate is the very same array.
                    field_change = sum(
                        (u - v).abs_bound()
                        for u, v in zip(rhs_vector, carried_field, strict=True)
                    )
                    stored_error = min(rateerr, carried_error + field_change)
                else:
                    stored_error = rateerr
                if i == 0:
                    # The FSAL old witness differs from this step's starting energy
                    # only by the preceding last correction and three assembly terms.
                    fsal = (
                        previous_q_correction + 3 * F(ac["assembly_bound_J"])
                        if s
                        else F(0)
                    )
                    stage0 = F(disc[s]["trial_stage_defects_J"][0])
                    stored_error = min(
                        stored_error, lipschitz * (incoming + fsal + stage0) + baseline
                    )
                errors.append(upward(stored_error))
                fields.append(fi)
                vectors.append(rhs_vector)
            previous_q_correction = q * correction
            carried_error = errors[-1]
            carried_field = vectors[-1]
            prevnodes = state[:4]
            prev = state[3]
        bad = [
            (row["step"], row["stage"])
            for row in rows
            if row["predictor_contact_margin_J"] <= 0
        ]
        if bad or any(
            not 0 < row["joint_after_predictor_radius_W"] < 1
            or not 0 < row["joint_around_trial_radius_W"] < 1
            for row in rows
        ):
            raise ValueError(
                "could not establish joint predictor or trial-centered radii"
            )
        rows[0]["initial_explicit_max_iterations"] = initial_iterations
        report.append(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tableau_certificate", type=Path)
    args = parser.parse_args()
    raw = KERNEL_INPUTS.read_bytes()
    cert = json.loads(args.tableau_certificate.read_bytes())
    if not (
        cert["kernel_inputs_sha256"] == hashlib.sha256(raw).hexdigest()
        and cert["tableau_trials_sha256"] == TABLEAU_TRIALS_SHA256
    ):
        raise ValueError(
            "predictor certification needs the matching tableau certificate"
        )
    trials = read_trajectory(HERE / "tableau-trials-v1.json.gz", TABLEAU_TRIALS_SHA256)
    print(
        json.dumps(
            certify_predictors(json.loads(raw), cert, trials), indent=2, default=str
        )
    )


if __name__ == "__main__":
    main()
