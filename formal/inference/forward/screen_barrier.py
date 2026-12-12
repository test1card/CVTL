"""Verify shifted-temperature comparison envelopes for the FORM-07 real ODE."""

from fractions import Fraction as F
from itertools import pairwise

from .chebyshev import Polynomial, exact_tensor, time_derivative
from .defect import MASSES, RADIATION
from .material import bounds

SHIFTS_K_W = tuple(map(F, ("3.346", "3.346", "3.32", "3.30")))
COPPER_GAPS_K = (F(".005"), F(".0011"))
COPPER_SPEED_K_S = F(".03")
GEOMETRY_M = (F(".010"), F(".045"))


def verify_temperature_barrier(trajectory, thermal, capacity_floor, max_forcing):
    material = bounds()
    conductivity = material.conductivity
    k_min = conductivity.a[0] - sum(map(abs, conductivity.a[1:])) - conductivity.e
    k_max = conductivity.norm()
    k_slope = material.conductivity_derivative.norm()
    cp_min = material.capacity_lower
    cp_max = material.capacity.norm()
    cp_slope = material.capacity_lipschitz
    hot, top, mid, bottom = SHIFTS_K_W
    low, high = map(F, thermal["material_interval_K"])

    # Allow every nominal temperature to differ from its reconstruction by the
    # common prefix-energy bound, then translate the thermal row back to K/s.
    field_lip = (
        2 * (F("3.5") + sum(GEOMETRY_M) * k_max)
        + F("1.05")
        + F(".002")
        + 4 * high**3 * sum(RADIATION)
    )
    for model, report in zip(trajectory, thermal["results"], strict=True):
        pad = report["defect_and_join_J"] / capacity_floor
        tlo, thi = report["temperature_K"]
        shifts = pad + max(SHIFTS_K_W) * max_forcing
        if not low < tlo - shifts <= thi + shifts < high:
            raise ValueError(
                "the shifted temperatures leave the proved material interval"
            )
        for (start, stop), raw, cell in zip(
            pairwise(model["time_grid_s"]),
            model["coefficients"],
            report["cells"],
            strict=True,
        ):
            tensors = list(map(exact_tensor, raw[:4]))
            temperatures = list(map(Polynomial.from_rational, tensors))
            for i, gap in enumerate(COPPER_GAPS_K, 1):
                if (temperatures[i] - temperatures[i + 1]).abs_bound() + 2 * pad > gap:
                    raise ValueError(
                        "the copper temperature gap exceeds the barrier contract"
                    )
            for mass, tensor in zip(MASSES, tensors[1:], strict=True):
                speed = time_derivative(tensor, F(stop) - F(start)).abs_bound()
                flux = mass * cp_max * speed + field_lip * pad + cell["residual_W"]
                if flux > mass * cp_min * COPPER_SPEED_K_S:
                    raise ValueError(
                        "a nominal temperature slope exceeds the barrier contract"
                    )

    def edge(area, gap, upper_shift, lower_shift):
        # The mean value formula uses the same shift fraction at both ends.
        # The resulting temperatures can differ by one extra shift difference.
        shift_difference = upper_shift - lower_shift
        shared = k_slope * lower_shift * (gap + max_forcing * shift_difference)
        return (
            area * (k_min * shift_difference - shared),
            area * (k_max * shift_difference + shared),
        )

    xlo, xhi = edge(GEOMETRY_M[0], COPPER_GAPS_K[0], top, mid)
    ylo, yhi = edge(GEOMETRY_M[1], COPPER_GAPS_K[1], mid, bottom)
    top_cost, mid_cost, bottom_cost = (
        mass * cp_slope * COPPER_SPEED_K_S * shift
        for mass, shift in zip(MASSES, (top, mid, bottom), strict=True)
    )
    margins = (
        F(".002") * hot,
        xlo - F(".25") - top_cost,
        ylo - xhi - F(".55") - mid_cost,
        F(".45") * bottom - yhi - F(".20") - bottom_cost,
    )
    if min(margins) <= 0 or hot != top:
        raise ValueError("a shifted temperature is not a strict comparison barrier")
    return margins
