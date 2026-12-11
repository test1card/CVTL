"""Numerical contracts for the nominal FORM-07 contact and rate assembly."""

from fractions import Fraction as F

from .accepted_execution import ABS_ROUNDING, UNIT, gamma, upward
from .cpu.certify_log import log_bounds
from .defect import EXPERIMENTS

NUMPY_LOG_ERROR = F("1.571e-15")
XLA_EXP_ERROR = F("9e-16")
G_MAX = F("1.05")
CONTACT_SPAN = F(".301")
THERMAL_COEFFICIENTS = tuple(
    F(float.fromhex(value))
    for value in ("0x1.cp+1", "0x1p+0", "0x1.89374bc6a7efdp-10", "0x1.0624dd2f1a9fdp-9")
)
POWER_SCALE = F(1)


def contact_conductance(data):
    basis = data["contact_spline_basis"]
    knots = list(map(F, data["contact_spline_log_knots"]))
    if knots != list(
        map(
            F,
            (1.3862943611198906, 2.70805020110221, 4.0943445622221, 5.703782474656201),
        )
    ):
        raise ValueError("unexpected binary64 log knots")
    g_max = F("1.050000000000001")
    log_limit = F(".801")
    if not (
        -log_limit < log_bounds(F(".449999999999999"))[0] - NUMPY_LOG_ERROR
        and log_bounds(g_max)[1] + NUMPY_LOG_ERROR < log_limit
    ):
        raise ValueError("encoded conductance leaves the spline input range")
    log_in = F("1.209e-15")
    log_low = log_bounds(F("7.8") / 8)[0] + 3 * log_bounds(F(2))[0]
    log_high = log_bounds(F("8.3") / 8)[1] + 3 * log_bounds(F(2))[1]
    dx = F(".74")
    if not knots[0] < log_low - log_in < log_high + log_in < knots[1]:
        raise ValueError("contact samples leave the first spline segment")
    if (log_high + log_in - knots[0]) * (1 + UNIT) + ABS_ROUNDING >= dx:
        raise ValueError("unexpected local contact spline abscissa")
    if len(basis) != 3:
        raise ValueError("unexpected contact spline shape")

    bounds = []
    for index, cell in enumerate(basis):
        if len(cell) != 4 or any(len(row) != 4 for row in cell):
            raise ValueError("unexpected contact spline basis shape")
        if cell[-1] != [int(k == index) for k in range(4)]:
            raise ValueError("contact spline value is not the common knot value")
        errors = []
        for raw in cell[:-1]:
            row = list(map(F, raw))
            # The common knot value is multiplied by the signed row sum.
            # Charge the emitted dot separately, allowing FMA or splitting.
            error = log_limit * (abs(sum(row)) + gamma(4) * sum(map(abs, row)))
            errors.append(error + 8 * ABS_ROUNDING)
        bounds.append(errors)

    # At support temperatures, only the first cubic is used. Bound rounding
    # order independently of whether the Horner multiply and add contract.
    a, b, c = bounds[0]
    polynomial = a
    for error in (b, c):
        polynomial = (dx * polynomial * (1 + UNIT) + error + ABS_ROUNDING) * (
            1 + UNIT
        ) + ABS_ROUNDING
    perturbation = dx * polynomial * (1 + UNIT) + ABS_ROUNDING
    perturbation += UNIT * (log_limit + perturbation) + ABS_ROUNDING

    # Both tangent exponentials also execute. On [2,330] K all log knot
    # differences and extrapolation distances have magnitude below six.
    # This includes the derivative of the last cubic used in the upper tail.
    tails = (
        log_limit
        + (1 + gamma(16))
        * max(4 * a * 6**3 + 3 * b * 6**2 + 2 * c * 6 for a, b, c in bounds)
        + 2**16 * ABS_ROUNDING
    )
    if not tails < 1:
        raise ValueError("a zero-width contact tail may become nonfinite")

    log_error = perturbation + NUMPY_LOG_ERROR
    return upward(g_max * (XLA_EXP_ERROR + log_error) / (1 - log_error) + UNIT)


def rate_assembly(data, material, decoder_error, forcing_error, conductance_error):
    # All computed endpoint temperatures lie near 8 K. Sterbenz gives
    # exact subtractions, and only the [4,15] K contact panel can contribute.
    if not (
        material.conductivity.norm() < 1317
        and decoder_error < F("1e-13")
        and forcing_error < F("1e-14")
    ):
        raise ValueError("rate assembly inputs outside the frozen envelopes")
    ghf, scale, emissivity_area, wire = THERMAL_COEFFICIENTS
    if list(map(F, data["source_log_coefficients"])) != list(
        map(F, (1.252762968495368, 0.0, -6.502290170873972, -6.214608098422191))
    ):
        raise ValueError("unexpected fixed thermal log scales")
    width = F(".251")
    # Includes the conductivity evaluation error already bounded upstream.
    copper = width * 1320
    geometry = [F(".010"), F(".045")]
    geometry_cpu = [F(float(x)) for x in geometry]
    fractions = list(map(F, (".25", ".55", ".20")))
    sigma = F("5.670374419e-8")
    radiation_cpu = [F(float(x)) * emissivity_area * F(float(sigma)) for x in fractions]
    radiation_ideal = [x * F(".0015") * sigma for x in fractions]
    radiation_factor = CONTACT_SPAN * 17 * 2 * F("8.5") ** 2

    coefficient_gap = max(
        abs(F(p) * POWER_SCALE - exact)
        for p, (exact, _) in zip(data["heater_power_W"], EXPERIMENTS, strict=True)
    )
    coefficient_gap += 2 * (
        abs(ghf - F("3.5")) * width
        + abs(wire - F(".002")) * CONTACT_SPAN
        + sum(abs(scale * b - a) for a, b in zip(geometry, geometry_cpu, strict=True))
        * copper
        + sum(abs(b - a) for a, b in zip(radiation_ideal, radiation_cpu, strict=True))
        * radiation_factor
    )
    weights = list(map(F, data["gl8_weights"]))
    amplitude = F(".071") + 2 * (
        CONTACT_SPAN * sum(weights) * (G_MAX + conductance_error)
        + scale * sum(geometry_cpu) * copper
        + ghf * width
        + wire * CONTACT_SPAN
        + sum(radiation_cpu) * radiation_factor
    )
    # Every monomial travels through fewer than 32 rounded operations. This
    # includes all GL8 products and sums, the panel and radiation reductions,
    # and final signed assembly. Coefficient error is added separately.
    roundoff = gamma(32) * amplitude + 2**20 * ABS_ROUNDING
    return upward(coefficient_gap + roundoff)
