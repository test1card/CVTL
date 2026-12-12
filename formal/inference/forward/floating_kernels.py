"""Rational error transport for the FORM-07 copper conductivity flux."""

from fractions import Fraction as F
from math import isqrt

from formal.bench_a.check import Interval

from .accepted_execution import ABS_ROUNDING, RHS_ERROR_W, UNIT, gamma, upward
from .defect import EXPERIMENTS, RADIATION
from .floating_decoder import POW_RELATIVE_ERROR, certify_decoder
from .floating_rates import CONTACT_SPAN, contact_conductance, rate_assembly
from .kernels import TEMPERATURE_SUPPORT, TIME_END, boundary_error, moment_error
from .material import catalog_rows

SQRT_ERROR_K = F(1, 2**52)
EDGE_ERROR_K = F("2e-14")
FORCING_ERROR_K = F("1e-14")
LN10_BOUND = F("2.303")


def point(value):
    return Interval.point(F(value))


def magnitude(interval):
    return max(abs(interval.lo), abs(interval.hi))


def sqrt_box(temperature):
    scale = 2**80
    lo = isqrt(temperature.lo * scale**2 // 1)
    hi = isqrt(temperature.hi * scale**2 // 1) + 1
    return Interval(F(lo, scale), F(hi, scale))


def evaluate_terms(coefficients, temperature, root):
    c0, c1, c2, c3, c4 = map(point, coefficients)
    terms = [
        c0,
        c1 * root,
        c2 * temperature,
        c3 * temperature * root,
        c4 * temperature * temperature,
    ]
    derivative = (
        c1 * Interval(1 / (2 * root.hi), 1 / (2 * root.lo))
        + c2
        + point("1.5") * c3 * root
        + point(2) * c4 * temperature
    )
    # Each source monomial undergoes at most two products, four additions,
    # and coefficient encoding. The longer allowance also covers FMA lowering.
    absolute_terms = sum(map(magnitude, terms)) + SQRT_ERROR_K * (
        magnitude(c1) + magnitude(c3 * temperature)
    )
    error = (
        gamma(12) * absolute_terms
        + 2**20 * ABS_ROUNDING
        + SQRT_ERROR_K * magnitude(c1 + c3 * temperature)
    )
    return sum(terms, point(0)), derivative, error


def conductivity_shape(material):
    a, b, c, d, e, f, g, h, i = catalog_rows()["k"]
    derivative_bound = exponent_error = F(0)
    for cell in range(750, 850):
        temperature = Interval(F(cell, 100), F(cell + 1, 100))
        root = sqrt_box(temperature)
        n, dn, en = evaluate_terms((a, c, e, g, i), temperature, root)
        denominator, dd, ed = evaluate_terms((1, b, d, f, h), temperature, root)
        if not 0 < denominator.lo - ed:
            raise ValueError("conductivity denominator close to zero")
        exact_quotient = magnitude(n) / denominator.lo
        quotient_error = (en + exact_quotient * ed) / (denominator.lo - ed)
        if (
            exact_quotient + quotient_error + UNIT * (exact_quotient + quotient_error)
            >= 5
        ):
            raise ValueError("conductivity exponent outside the native pow proof")
        exponent_error = max(
            exponent_error,
            quotient_error + UNIT * (exact_quotient + quotient_error) + ABS_ROUNDING,
        )
        derivative_bound = max(
            derivative_bound, magnitude(dn * denominator - n * dd) / denominator.lo**2
        )

    k_max = material.conductivity.norm()
    log_deviation = LN10_BOUND * exponent_error
    if not 0 <= log_deviation < 1:
        raise ValueError("conductivity exponent error too large")
    # |exp(x)-1| <= |x|/(1-|x|) from the geometric majorant of its series.
    k_rounding = k_max * (log_deviation + POW_RELATIVE_ERROR) / (1 - log_deviation)
    return k_rounding, k_max * LN10_BOUND * derivative_bound, exponent_error


def geometric_edge_rounding():
    # On the pinned CPU, the log contract covers the whole decoder cell
    # and the exp contract applies to the geometric panel kernel. The log
    # endpoint errors enter with the nonnegative weights (1-f, f).
    log_primitive = F("3.13e-16")
    exp_relative = F("9e-16")
    # The rounded endpoint logs are close enough for exact subtraction.
    # Bound the subsequent product and addition, including contraction.
    log_edge_error = log_primitive + UNIT * (F(".1") + F("2.2")) + 2 * ABS_ROUNDING
    upper_edge = F("8.3")
    return upper_edge * (log_edge_error + exp_relative) / (1 - log_edge_error)


def certify_conductivity(data, material, decoder_error):
    nodes = list(map(F, data["gl8_nodes"]))
    weights = list(map(F, data["gl8_weights"]))
    panels = list(map(F, data["conductivity_panels"]))
    if panels != [F(i, 4) for i in range(5)]:
        raise ValueError("unexpected conductivity panel layout")
    edge_bound = upward(geometric_edge_rounding())
    if edge_bound > EDGE_ERROR_K:
        raise ValueError("geometric edge error exceeds the integral budget")
    quadrature = moment_error(material.conductivity, nodes, weights, F(1))
    evaluation, slope, exponent = conductivity_shape(material)
    # The ideal geometric edges lie between the decoded temperatures.
    # No monotonicity assumption is needed on the rounded edges. Integrals
    # over the four rounded panels telescope, including reversed panels.
    endpoint = decoder_error + edge_bound
    low, high = TEMPERATURE_SUPPORT
    width = high - low + 2 * decoder_error + 8 * edge_bound
    # Endpoints near 8 K fulfill Sterbenz's condition. Each width is exact.
    # A sampled node is a product and an addition (or one FMA).
    node_error = UNIT * (F("8.5") + (1 + UNIT) * width) + 2 * ABS_ROUNDING
    if not F("7.5") + node_error < low - endpoint or not (
        high + endpoint < F("8.5") - node_error and width <= 1
    ):
        raise ValueError("rounded conductivity panels outside material region")
    k_max = material.conductivity.norm()
    weight_sum = sum(weights)
    samples = evaluation + slope * node_error
    # Weights and nodes are the exact stored binary64 values. The maximum
    # expression depth in the two reductions, including products, is below 16.
    reduction = gamma(16) * weight_sum * (k_max + samples) + 2**20 * ABS_ROUNDING
    integral = 2 * k_max * endpoint + width * (
        quadrature + weight_sum * samples + reduction
    )
    return {
        "pow_relative_error_bound_on_frozen_cpu": POW_RELATIVE_ERROR,
        "geometric_edge_error_from_cpu_primitive_contracts_K": edge_bound,
        "conductivity_exponent_error": upward(exponent),
        "conductivity_evaluation_error_W_m_K": upward(evaluation),
        "conductivity_derivative_bound_W_m_K2": upward(slope),
        "conductivity_node_rounding_error_K": upward(node_error),
        "conductivity_integral_error_W_m": upward(integral),
    }


def forcing_rounding(data):
    grid = list(map(F, data["forcing_grid_s"]))
    tables = data["forcing_coefficients"]
    pchip_error = boundary_error(grid, tables)
    # StepTo stages use the exact endpoint for c=1 and t0+c*(t1-t0)
    # otherwise. Each branch stays in the certified [0,31] s time region.
    time_error = gamma(3) * (TIME_END + F("2.5")) + 8 * ABS_ROUNDING
    stage_max = max(
        F(a) + F(c) * (F(b) - F(a))
        for a, b in zip(data["step_grid_s"][:-1], data["step_grid_s"][1:], strict=True)
        for c in data["stage_abscissae"]
    )
    if not stage_max + time_error < TIME_END:
        raise ValueError("rounded stages leave the forcing interval")
    interpolation = F(0)
    for cells in tables:
        for matrix in cells:
            for column in zip(*matrix, strict=True):
                c3, c2, c1, c0 = map(abs, map(F, column))
                # Time differences are exact on the chosen cell by Sterbenz
                # (and exact subtraction of zero on the initial cell).
                # c0 passes through at most two sums, at the end of Horner
                # and in the tangent tail. The other terms use more rounds.
                amplitude = 1300 * c3 + 120 * c2 + 11 * c1
                interpolation = max(
                    interpolation, gamma(2) * c0 + gamma(12) * amplitude
                )
    interpolation += 2**16 * ABS_ROUNDING
    ramp = max(abs(slope) for _, slope in EXPERIMENTS)
    incoming = pchip_error + interpolation + ramp * time_error
    scale = F(0.05)
    # XLA lowers division by 0.05 to multiplication by 20 and uses the
    # binary64 encoding of 0.05 when rescaling. Bound that mismatch too.
    below, above = 8 - ramp * TIME_END - incoming, 8 + ramp * TIME_END + incoming
    reduction_error = gamma(2) * F(20) * (above - 2) + 32 * ABS_ROUNDING
    if not 118 <= 20 * (below - 2) - reduction_error or not (
        20 * (above - 2) + reduction_error <= 130
    ):
        raise ValueError("boundary softplus leaves its verified branch")
    # log1p(exp(-x)) is below 2^-160 on this branch. Adding that to x
    # rounds back to x. The final reconstruction can fuse or split scale/add.
    restored_error = (above - 2) * abs(20 * scale - 1) + scale * reduction_error
    restored_error += gamma(2) * (above + restored_error) + 16 * ABS_ROUNDING
    return incoming + restored_error


def certify_rhs_prerequisites(data, material):
    decoder = certify_decoder(data, material)
    decoder_error = decoder["decoder_error_bound_K"]
    conductivity = certify_conductivity(data, material, decoder_error)
    forcing_bound = forcing_rounding(data)
    if forcing_bound > FORCING_ERROR_K:
        raise ValueError("boundary rounding exceeds the RHS allowance")
    conductance_error = contact_conductance(data)
    assembly_rounding = rate_assembly(
        data, material, decoder_error, forcing_bound, conductance_error
    )
    if conductance_error > F("3.76e-15") or assembly_rounding > F("1.4e-13"):
        raise ValueError("contact or assembly error exceeds its FORM-07 contract")
    temperature_gap = decoder_error + forcing_bound
    # The boundary ramp stays in [7.9,8.1] K through the overshooting stage.
    weights = list(map(F, data["gl8_weights"]))
    contact = F("1.05") * temperature_gap + CONTACT_SPAN * (
        sum(weights) * conductance_error + F("1.05") * abs(1 - sum(weights))
    )
    fluxes = {
        "heater_to_copper": F("3.5") * 2 * decoder_error,
        "within_copper": F(".055") * conductivity["conductivity_integral_error_W_m"],
        "contact": contact,
        "wire": F(".002") * temperature_gap,
        "radiation": sum(RADIATION) * 4 * F("8.5") ** 3 * temperature_gap,
    }
    # A transfer enters two rates in the selected energy coordinates. The
    # remainder includes heater power, coefficient and assembly rounding,
    # and all non-copper quadrature arithmetic other than the stated inputs.
    rhs = upward(2 * sum(fluxes.values()) + assembly_rounding)
    if rhs > RHS_ERROR_W:
        raise ValueError("primitive budgets exceed the accepted-run RHS target")
    return {
        **conductivity,
        "decoder": decoder,
        "forcing_error_bound_from_cpu_primitive_contracts_K": forcing_bound,
        "contact_conductance_error_bound_W_K": conductance_error,
        "coefficient_and_rate_assembly_error_l1_bound_W": assembly_rounding,
        "rhs_error_by_flux_W": fluxes,
        "conditional_rhs_error_l1_W": rhs,
    }
