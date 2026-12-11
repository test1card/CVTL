"""Finite conditional Cauchy termination on the FORM-07 post-first-update region."""

from fractions import Fraction as F

from formal.bench_a.check import Interval

from .accepted_execution import (
    ABS_ROUNDING,
    UNIT,
    gamma,
    upward,
)
from .certify_steps import series_range
from .defect import MASSES, RADIATION
from .floating_rates import CONTACT_SPAN
from .kernels import TEMPERATURE_SUPPORT, moment_error
from .newton_bridge import (
    JACOBIAN_DEFECT,
    NEWTON_COORDINATES,
    SOLVE_ABSOLUTE_DEFECT_W,
    SOLVE_RELATIVE_DEFECT,
)

LINK_SPANS_K = (F(".0053"), F(".0015"))
RATE_CAP = F(".09")
Q_CAP = F(".521")


def cauchy_ratio(max_abs, atol):
    # Accept both a direct division and a reciprocal followed by a product.
    return max_abs / atol * (1 + UNIT) ** 4 / (1 - UNIT) ** 4 + 8 * ABS_ROUNDING / atol


def zero_diagonal_termination_bound(field_norm, options):
    """The first stage has a zero predictor, a fixed field and identity matrix."""
    atol = F(options["root_atol"])
    residual = field_norm
    rate_norm = F(0)
    floor = NEWTON_COORDINATES * ABS_ROUNDING
    for iteration in range(1, options["root_iterations_limit"] + 1):
        subtract = UNIT * (rate_norm + field_norm) + floor
        rounded_residual = residual + subtract
        correction = (rounded_residual + SOLVE_ABSOLUTE_DEFECT_W) / (
            1 - SOLVE_RELATIVE_DEFECT
        )
        if cauchy_ratio(max(rounded_residual, correction), atol) < 1:
            return iteration
        update = UNIT * (rate_norm + correction) + floor
        residual = (
            subtract
            + SOLVE_RELATIVE_DEFECT * correction
            + SOLVE_ABSOLUTE_DEFECT_W
            + update
        )
        rate_norm = field_norm + residual
    raise ValueError("initial zero-diagonal stage exceeds the fixed iteration limit")


def paired_rhs_limits(data, material, kernel):
    """Paired raw and stochastic-inverse bounds for stage-fixed input error."""
    decoder_contract = kernel["decoder"]
    if not (
        F(decoder_contract["absolute_copper_enthalpy_J_kg"]) + F("1e-12") < F("1.4")
        and F(decoder_contract["absolute_heater_enthalpy_J"]) + F("1e-12") < 32
    ):
        raise ValueError(
            "could not bound the absolute copper enthalpy in the inverse cell"
        )
    cp_low = series_range(material.capacity, Interval(*TEMPERATURE_SUPPORT)).lo
    heats = [F(32), *[F("1.4") * mass for mass in MASSES]]
    cap = [F(5), *[mass * cp_low for mass in MASSES]]
    # The previously assembled partial is fixed across all evaluations of one
    # relation. Only the two rate scalings and terminal addition vary. This
    # allows either split or contracted instructions. Some old energies are
    # rounded above 0.5 J; the common 36 J bound is too loose here.
    eround = [UNIT * h + gamma(3) * Q_CAP * RATE_CAP + 8 * ABS_ROUNDING for h in heats]
    readout = [
        F(decoder_contract["heater_decoder_error_bound_K"]),
        *[F(decoder_contract["decoder_error_bound_K"])] * 3,
    ]
    therm = [e + t / c for e, t, c in zip(readout, eround, cap, strict=True)]
    edge = F(kernel["geometric_edge_error_from_cpu_primitive_contracts_K"])
    ks = F(kernel["conductivity_derivative_bound_W_m_K2"])
    sample = F(kernel["conductivity_evaluation_error_W_m_K"]) + ks * F(
        kernel["conductivity_node_rounding_error_K"]
    )
    k = material.conductivity.norm()
    nodes = list(map(F, data["gl8_nodes"]))
    weights = list(map(F, data["gl8_weights"]))
    source_reduction = gamma(16) * sum(weights) * (k + sample) + 2**20 * ABS_ROUNDING
    integral = []
    for j, width in enumerate(LINK_SPANS_K):
        # The geometric partition may contain returned or coincident edges.
        # Sum the absolute panel widths; telescope the signed ideal integral.
        endpoint = sum(therm[j + 1 : j + 3]) + 2 * edge
        w = width + sum(therm[j + 1 : j + 3]) + 8 * edge
        integral.append(
            k * endpoint
            + w
            * (
                moment_error(material.conductivity, nodes, weights, w)
                + sum(weights) * sample
                + source_reduction
            )
        )
    bath = F(kernel["forcing_error_bound_from_cpu_primitive_contracts_K"])
    conductance = F(kernel["contact_conductance_error_bound_W_K"])
    flux = [
        F("3.5") * (therm[0] + therm[1]),
        F(".010") * integral[0],
        F(".045") * integral[1],
        F(".002") * (bath + therm[0]),
        F("1.05") * (bath + therm[3])
        + CONTACT_SPAN
        * (sum(weights) * conductance + F("1.05") * abs(1 - sum(weights))),
        sum(RADIATION) * 4 * F("8.5") ** 3 * (max(therm[1:]) + bath),
    ]
    assembly = F(kernel["coefficient_and_rate_assembly_error_l1_bound_W"])
    # Every listed transfer multiplies e_source-e_sink in the rebased basis.
    # For any column-stochastic inverse S, each entry of S(e_j-e_k) has
    # magnitude at most one. Identity has the same property. The extra working
    # heater counter is constant within the stage and cancels exactly.
    return (
        upward(2 * (sum(flux) + assembly)),
        upward(2 * (2 * sum(flux) + assembly)),
        eround,
    )


def termination_bound(
    limits,
    q,
    field_lip,
    curvatures,
    trial_norm,
    base_error,
    first,
    invariant,
    following,
    component_spans,
    max_thermal_rate,
    options,
):
    """Bound Newton step count, counted from the production predictor at old index 0."""
    projected, l1, eround = limits
    if (
        any(v > cap for v, cap in zip(component_spans, LINK_SPANS_K, strict=True))
        or q > Q_CAP
        or max_thermal_rate + invariant > RATE_CAP
    ):
        raise ValueError("Cauchy kernel support exceeded")
    if (
        options["root_norm"] != "max_norm"
        or not options["cauchy_termination"]
        or not (F(options["root_atol"]) > 0 and F(options["root_rtol"]) >= 0)
    ):
        raise ValueError("unexpected termination criterion")
    n = NEWTON_COORDINATES
    atol = F(options["root_atol"])
    old_norm = trial_norm + n * invariant
    # Only the four thermal coordinates drive F. eround shifts the evaluated
    # field away from the exactly affine rate-space comparison map.
    field_norm = (
        trial_norm
        + field_lip * (base_error + 4 * q * invariant + sum(eround))
        + F("1e-9")
    )
    if old_norm > 1 or field_norm > 2:
        raise ValueError("residual subtraction scale exceeded")
    subtract = UNIT * (old_norm + field_norm) + n * ABS_ROUNDING
    projected += 2 * subtract
    l1 += 2 * subtract
    a_norm = 1 + q * field_lip
    # If the separate CPU AD bound compares at the rounded old energy, move
    # its reference to the exactly affine stage input used for this recurrence.
    jac = JACOBIAN_DEFECT + q * max(
        m * e for m, e in zip(curvatures, eround[1:], strict=True)
    )
    relative = jac + SOLVE_RELATIVE_DEFECT
    absolute = SOLVE_ABSOLUTE_DEFECT_W
    if not 0 <= relative < 1:
        raise ValueError("linear correction bound cannot close")
    update = (UNIT * old_norm + n * ABS_ROUNDING) / (1 - UNIT)
    # First comparison is between rates after one and two updates. Both lie
    # in the invariant. The first stored rate has the tighter first bound.
    move_inf = first + following
    move1 = n * move_inf
    for old_index in range(2, options["root_iterations_limit"]):
        # move bounds the rounded rate change. The solver correction before
        # subtracting from the old iterate can exceed that only by update.
        taylor = (
            q * q * min(sum(curvatures) * move_inf**2, max(curvatures) * move1**2) / 2
        )
        common = taylor + relative * (move1 + update) + absolute + a_norm * update
        residual1 = upward(l1 + common)
        scaled = upward(projected + common)
        correction1 = upward((residual1 + absolute) / (1 - relative))
        correction_inf = upward(scaled + relative * correction1 + absolute)
        # At Cauchy f=0, so f_scale is exactly atol. The computed y_scale is
        # >= atol. Allow direct division or rounded reciprocal and product,
        # plus floors for tiny numerators and near-zero ratios.
        ratio = cauchy_ratio(max(scaled, correction_inf), atol)
        if ratio < 1:
            return old_index + 1, scaled, correction_inf
        move1 = correction1 + update
        move_inf = correction_inf + update
    raise ValueError("Cauchy termination exceeds the fixed iteration limit")
