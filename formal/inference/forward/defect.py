"""Enclose FORM-07 thermal defects for the continuous smooth material model."""

from fractions import Fraction as F

from .chebyshev import Polynomial, compose, endpoint, exact_tensor, time_derivative

MASSES = tuple(map(F, (".12", ".70", ".15")))
RADIATION = [F("5.670374419e-8") * F(".0015") * F(r) for r in (".25", ".55", ".20")]
EXPERIMENTS = [(F(".04"), F("-.003")), (F(".07"), F(".002"))]
CONDUCTANCE = Polynomial.from_rational({(0, 0): F(".75"), (0, 1): F(".30")})


def thermal_rhs(centered, time, primitive, power, ramp):
    """Polynomial envelope of the same six physical rates for both reconstructions."""
    temperatures = [x + Polynomial.constant(8) for x in centered[1:]]
    material_x = [x.scale(2) for x in centered[1:]]
    k_integrals = [compose(primitive.a, x, primitive.e) for x in material_x]
    radiation = [
        (Polynomial.constant(8**4) - compose([0, 0, 0, 0, 1], x, 0)).scale(r)
        for x, r in zip(temperatures, RADIATION, strict=True)
    ]
    ht = (centered[0] - centered[1]).scale(F("3.5"))
    tm = (k_integrals[0] - k_integrals[1]).scale(F(".010"))
    mb = (k_integrals[1] - k_integrals[2]).scale(F(".045"))
    contact = CONDUCTANCE * (centered[3] - time.scale(ramp))
    wire = centered[0].scale(F("-.002"))
    background = wire + radiation[0] + radiation[1] + radiation[2]
    return [
        Polynomial.constant(power) + wire - ht,
        ht - tm + radiation[0],
        tm - mb + radiation[1],
        mb - contact + radiation[2],
        contact,
        background.scale(-1),
    ]


def window_certificate(trajectory, material, power, ramp):
    times = list(map(F, trajectory["time_grid_s"]))
    if (
        times[0] != 0
        or times[-1] != 30
        or trajectory["temperature_increase_base_K"] != 8
    ):
        raise ValueError("unexpected thermal trajectory support")
    if len(trajectory["coefficients"]) != len(times) - 1:
        raise ValueError("misaligned trajectory and time grid")

    cp, primitive = material
    ambient_box = [F(8), F(8)]
    previous_end = [Polynomial.constant(F(0)) for _ in range(6)]
    prefix = F(0)
    cells = []
    for left, right, coefficients in zip(
        times[:-1], times[1:], trajectory["coefficients"], strict=True
    ):
        duration = right - left
        if duration <= 0 or len(coefficients) != 6:
            raise ValueError("expected ordered times and six reconstructed coordinates")
        exact = [exact_tensor(a) for a in coefficients]
        centered = [Polynomial.from_rational(a) for a in exact[:4]]
        rates = [time_derivative(a, duration) for a in exact]
        start = [endpoint(a, right=False) for a in exact]
        join = sum(
            (5 if i < 4 else 1) * (a - b).abs_bound()
            for i, (a, b) in enumerate(zip(start, previous_end, strict=True))
        )
        previous_end = [endpoint(a, right=True) for a in exact]
        time = Polynomial.from_rational(
            {(0, 0): (left + right) / 2, (1, 0): duration / 2}
        )
        temperatures = [x + Polynomial.constant(8) for x in centered]
        for temperature in temperatures:
            lower, upper = temperature.bounds()
            ambient_box[0] = min(ambient_box[0], lower)
            ambient_box[1] = max(ambient_box[1], upper)
            if lower <= F("7.5") or upper >= F("8.5"):
                raise ValueError("reconstruction leaves the verified material interval")

        material_x = [x.scale(2) for x in centered[1:]]
        capacities = [
            compose(cp.a, x, cp.e).scale(m)
            for x, m in zip(material_x, MASSES, strict=True)
        ]
        flux = thermal_rhs(centered, time, primitive, power, ramp)
        reconstruction = [
            rates[0].scale(5),
            *(a * b for a, b in zip(capacities, rates[1:4], strict=True)),
            *rates[4:],
        ]
        residual = sum(
            (a - b).abs_bound() for a, b in zip(reconstruction, flux, strict=True)
        )
        prefix += residual * duration + join
        cells.append(
            {"end_s": right, "residual_W": residual, "join_J": join, "prefix_J": prefix}
        )
    return {"temperature_K": ambient_box, "defect_and_join_J": prefix, "cells": cells}
