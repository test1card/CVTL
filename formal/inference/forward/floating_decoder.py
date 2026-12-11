"""Binary64 error of the source enthalpy decoder in its FORM-07 cell."""

from fractions import Fraction as F
from math import comb

from formal.bench_a.check import Interval

from .accepted_execution import ABS_ROUNDING, UNIT, gamma, rounded, upward
from .cpu.certify_log import log2hi, log2lo, log10hi, log10lo, log_bounds
from .kernels import TEMPERATURE_SUPPORT, moment_error
from .material import catalog_rows

POW_RELATIVE_ERROR = 2 * UNIT
CAPACITY_MINIMUM = F(".383397")
CAPACITY_MAXIMUM = F(".55")
CAPACITY_SLOPE = F(".195555")


def polynomial_range(coefficients, low, high):
    # Shift to the middle of the argument interval before Horner enclosure.
    # The shift preserves cancellations shared by all input arguments.
    center = (low + high) / 2
    displacement = Interval(low - center, high - center)
    result = Interval.point(F(0))
    for k in reversed(range(len(coefficients))):
        coefficient = sum(
            coefficients[j] * comb(j, k) * center ** (j - k)
            for j in range(k, len(coefficients))
        )
        result = result * displacement + Interval.point(coefficient)
    return result


def maxabs(box):
    return max(abs(box.lo), abs(box.hi))


def half_ulp(magnitude):
    # Monotone absolute rounding envelope on |x| <= magnitude.
    if magnitude == 0:
        return F(0)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < F(2) ** exponent:
        exponent -= 1
    return F(2) ** max(exponent - 53, -1075)


def capacity_rounding():
    coefficients = catalog_rows()["cp"]
    encoded = [F(float(c)) for c in coefficients]
    low, high = F(".889"), F(".925")
    log_in = F("2.619e-16")
    log_lo = (3 * log2lo + log_bounds(F("7.763") / 8)[0]) / log10hi
    log_hi = (3 * log2hi + log_bounds(F("8.409") / 8)[1]) / log10lo
    if not low < log_lo - log_in < log_hi + log_in < high:
        raise ValueError("temperature logarithms outside the Horner contract")
    slope = [i * c for i, c in enumerate(coefficients) if i]
    arg_error = log_in * maxabs(polynomial_range(slope, low, high))
    coef_error = maxabs(
        polynomial_range(
            [b - a for a, b in zip(coefficients, encoded, strict=True)], low, high
        )
    )
    exponent = polynomial_range(coefficients, low, high)
    if (
        not exponent.hi < 0
        or not exponent.hi * log10lo < log_bounds(CAPACITY_MAXIMUM)[0]
    ):
        raise ValueError("capacity beyond its material budget")
    horner = F(0)
    for k in reversed(range(len(encoded) - 1)):
        suffix = maxabs(polynomial_range(encoded[k + 1 :], low, high))
        mul_error = high * horner + half_ulp(high * (suffix + horner))
        magnitude = maxabs(polynomial_range(encoded[k:], low, high))
        horner = mul_error + half_ulp(magnitude + mul_error)
    exponent_error = arg_error + coef_error + horner
    if maxabs(exponent) + exponent_error > 5:
        raise ValueError("capacity exponent outside the native pow proof")
    deviation = log10hi * exponent_error
    # The audited exp of the zero material spline is exactly one.
    return CAPACITY_MAXIMUM * (deviation + POW_RELATIVE_ERROR) / (1 - deviation)


def local_quadrature_error(data, order, a, width, material, cp_error):
    nodes = list(map(F, data[f"gl{order}_nodes"]))
    weights = list(map(F, data[f"gl{order}_weights"]))
    moment = moment_error(material.capacity, nodes, weights, width)
    # t-a is exact by Sterbenz. Each node uses one multiplication and
    # addition (or one FMA), and all computed nodes remain in the cp domain.
    node_error = UNIT * (a + width + width * (1 + UNIT)) + 2 * ABS_ROUNDING
    if not F("7.763") + node_error < a <= a + width < F("8.409") - node_error:
        raise ValueError("rounded quadrature nodes outside the capacity proof")
    samples = cp_error + CAPACITY_SLOPE * node_error
    # Products with the weights, at most seven additions, and one last
    # product with the width. Bound all orders and permitted contractions.
    arithmetic = gamma(order + 2) * (CAPACITY_MAXIMUM + samples)
    return (
        width * (moment + sum(weights) * (samples + arithmetic)) + 2**16 * ABS_ROUNDING
    )


def prefix_bounds(prefix, a, b, material):
    if prefix["weighted_cp_shape"] != [68, 8]:
        raise ValueError("unexpected prefix input shape")
    total = F(prefix["all_cell_sum_J_kg"])
    smallest = F(prefix["min_cell_sum_J_kg"])
    left = F(prefix["before_active_cell_sum_J_kg"])
    right = F(prefix["through_active_cell_sum_J_kg"])
    # Every captured entry is positive. Each reduction sums disjoint terms,
    # so 68*8 leaves bound the complete depth much more loosely than needed.
    if (
        not 0 < 2 * gamma(544) * total < smallest
        or not smallest <= left < right <= total
    ):
        raise ValueError("could not establish strict prefix ordering")
    left_rounding = gamma(544) * left + 2**20 * ABS_ROUNDING
    right_rounding = gamma(544) * right + 2**20 * ABS_ROUNDING
    if not 1 <= left - left_rounding <= left + left_rounding <= F("1.01"):
        raise ValueError("could not establish the active prefix magnitude")
    # Compare only the active cell contribution to the exact integral.
    # Previous prefix quadrature errors cancel in the rebased state.
    a_x, b_x = 2 * (a - 8), 2 * (b - 8)
    primitive = sum(
        c * (b_x**j - a_x**j) / (2 * j) for j, c in enumerate(material.capacity.a, 1)
    )
    return (
        abs(right - left - primitive)
        + (b - a) * material.capacity.e
        + left_rounding
        + right_rounding
    )


def certify_decoder(data, material):
    a, b = map(F, data["decoder_cell_K"])
    width = b - a
    if not (F("7.763") <= a < 8 < b <= F("8.409") and width <= F(".644741")):
        raise ValueError("unexpected decoder cell")
    if (
        material.capacity_lower < CAPACITY_MINIMUM
        or material.capacity_lipschitz > CAPACITY_SLOPE
        or F(float(b / a)) != F(float("1.0830492018193543"))
    ):
        raise ValueError("decoder does not meet the capacity and fixed pow contracts")
    cp_error = upward(capacity_rounding())
    cell_error = upward(prefix_bounds(data["decoder_prefix"], a, b, material))
    initial_integral_error = upward(
        local_quadrature_error(data, 8, a, 8 - a, material, cp_error)
    )
    local_integral_error = upward(
        local_quadrature_error(data, 5, a, width, material, cp_error)
    )

    # Interpret actual stored energy relative to its actual binary64 initial
    # value. Only initialization addition/multiplication, runtime division,
    # and the encoding of the mass error remain in the local target. The
    # subtraction of the shared prefix is exact by Sterbenz.
    low, high = TEMPERATURE_SUPPORT
    increment_low, increment_high = (
        CAPACITY_MAXIMUM * (low - 8),
        CAPACITY_MAXIMUM * (high - 8),
    )
    increment = max(abs(increment_low), abs(increment_high))
    initial_magnitude = F("1.01") + CAPACITY_MAXIMUM * (8 - a) + initial_integral_error
    origin_rounding = rounded(initial_magnitude, UNIT * initial_magnitude)
    mass_rounding = increment * UNIT / (1 - UNIT)
    # XLA uses a rounded reciprocal of the binary64 mass. Cover both that
    # encoding and the multiplication that evaluates the specific energy.
    divide_magnitude = initial_magnitude + increment + origin_rounding + mass_rounding
    divide_error = rounded(divide_magnitude, UNIT * divide_magnitude)
    target_error = upward(
        initial_integral_error + origin_rounding + mass_rounding + divide_error
    )
    min_target = CAPACITY_MINIMUM * (8 - a) + increment_low
    min_headroom = CAPACITY_MINIMUM * (b - 8) - increment_high
    if min(min_target, min_headroom) <= target_error + cell_error:
        raise ValueError("could not establish the active inverse cell")
    max_target = CAPACITY_MAXIMUM * (8 - a) + increment_high + target_error
    if not 0 < max_target < 1 or CAPACITY_MAXIMUM * width + cell_error >= 1:
        raise ValueError("target and prefix must be within Sterbenz's range")

    # Approximate the true fraction I(T)/I(b) with the computed one. The
    # geometric chord lemma bounds the true seed's error by .034 K.
    min_cell = CAPACITY_MINIMUM * width - cell_error
    if min_cell <= 0:
        raise ValueError("unexpected decoder cell slope")
    fraction_error = rounded(1, (target_error + cell_error) / min_cell)
    seed_rounding = F(".72") * fraction_error + gamma(6) * b + 32 * ABS_ROUNDING
    frac_margin = min(min_target, min_headroom) / (CAPACITY_MAXIMUM * width)
    # log(b/a) >= (b-a)/b gives this lower bound on the derivative of
    # the exact geometric interpolation, so the computed seed stays inside.
    seed_margin = frac_margin * a * width / b
    seed = F(".035")
    if not seed_rounding < min(seed_margin, seed - F(".034")):
        raise ValueError("rounded geometric seed cannot be enclosed")

    residual_error = upward(
        rounded(CAPACITY_MAXIMUM * width, target_error + local_integral_error)
    )
    derivative_floor = CAPACITY_MINIMUM - cp_error
    correction = (CAPACITY_MAXIMUM * width + residual_error) / derivative_floor
    update_error = upward(rounded(b + correction, UNIT * correction))
    error = seed
    errors = []
    for _ in range(4):
        error = upward(
            (CAPACITY_SLOPE * error**2 / 2 + cp_error * error + residual_error)
            / derivative_floor
            + update_error
        )
        errors.append(error)
    heater_error = gamma(4) * F("8.5") + 32 * ABS_ROUNDING
    # Absolute energies in the ideal state, using the machine's own initial
    # energies as origins. Leave room for rounding the frozen mass and origin.
    absolute_copper = upward(
        (initial_magnitude + origin_rounding + increment) * (1 + gamma(4))
        + 32 * ABS_ROUNDING
    )
    absolute_heater = 5 * max(abs(low - 2), abs(high - 2))
    absolute_heater += gamma(4) * absolute_heater + 32 * ABS_ROUNDING
    final = max(error, heater_error)
    if not (
        cp_error <= F("9e-15")
        and residual_error <= F("1e-14")
        and update_error <= F("1.2e-15")
        and final <= F("2.8e-14")
    ):
        raise ValueError("decoder exceeds the FORM-07 allowance")
    return {
        "cp_error_J_kg_K": cp_error,
        "cell_enthalpy_error_J_kg": cell_error,
        "specific_target_error_J_kg": target_error,
        "residual_error_J_kg": residual_error,
        "rounded_update_error_K": update_error,
        "seed_error_bound_K": seed,
        "iterates_error_bound_K": errors,
        "heater_decoder_error_bound_K": heater_error,
        "decoder_error_bound_K": final,
        "absolute_copper_enthalpy_J_kg": absolute_copper,
        "absolute_heater_enthalpy_J": upward(absolute_heater),
    }
