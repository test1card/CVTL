"""Exact enthalpy residual and temperature support of the Bench B reconstruction."""

import sys
from bisect import bisect_right
from fractions import Fraction as F
from math import ceil, comb
from pathlib import Path
from typing import NamedTuple

# Reuse the reviewed exact cubic, Bernstein and tabulated-primitive operations.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench_c"))
from defect import Material, Polynomial, dense_polynomials, exact


class StepEnclosure(NamedTuple):
    defect_J: F
    correction_radius_J: F


def upward(value):
    """Round up to a common dyadic grid before accumulating bounds."""
    return F(ceil(value * 2**72), 2**72)


def magnitude(bounds):
    return max(abs(value) for value in bounds)


def restrict(polynomial, left, width):
    """Coefficients of p(left + width*x), for x in [0, 1]."""
    return Polynomial(
        width**i
        * sum(
            polynomial[j] * comb(j, i) * left ** (j - i)
            for j in range(i, len(polynomial))
        )
        for i in range(len(polynomial))
    )


class CopperTable(Material):
    def __init__(self, data):
        super().__init__(data)
        widths = [b - a for a, b in zip(self.x, self.x[1:])]
        self.cp_slope = [(b - a) / dx for a, b, dx in zip(self.cp, self.cp[1:], widths)]
        self.k_slope = [(b - a) / dx for a, b, dx in zip(self.k, self.k[1:], widths)]
        self.heat_area = [F(0)]
        for width, start, stop in zip(widths, self.cp, self.cp[1:]):
            self.heat_area.append(self.heat_area[-1] + width * (start + stop) / 2)
        if (self.x[0], self.x[-1]) != (4, 300):
            raise ValueError("unexpected material support")

    def index(self, temperature):
        if not self.x[0] <= temperature <= self.x[-1]:
            raise ValueError("temperature outside material support")
        return min(bisect_right(self.x, temperature) - 1, len(self.x) - 2)

    def extrema(self, values, low, high):
        if low > high:
            raise ValueError("empty temperature enclosure")
        # All values of a piecewise linear property lie between the endpoint samples.
        covered = values[self.index(low) : self.index(high) + 2]
        return min(covered), max(covered)

    def primitive(self, t, cell):
        dx = t - self.x[cell]
        return self.area[cell] + dx * (self.k[cell] + dx * self.k_slope[cell] / 2)

    def enthalpy(self, temperature):
        cell = self.index(temperature)
        dx = temperature - self.x[cell]
        return self.heat_area[cell] + dx * (
            self.cp[cell] + dx * self.cp_slope[cell] / 2
        )

    def local_terms(self, temp, duration):
        """Approximate with one cell polynomial and bound deviation on every visited cell."""
        low, high = temp.bounds()
        cell = self.index((low + high) / 2)
        cp, conductivity, _ = self.pieces(temp, cell)
        cp_gap = k_primitive_gap = F(0)
        for j in range(self.index(low), self.index(high) + 1):
            if j == cell:
                continue
            a, b = max(low, self.x[j]), min(high, self.x[j + 1])
            for t in (a, b):
                actual = self.cp[j] + (t - self.x[j]) * self.cp_slope[j]
                nominal = self.cp[cell] + (t - self.x[cell]) * self.cp_slope[cell]
                cp_gap = max(cp_gap, abs(actual - nominal))
                k_primitive_gap = max(
                    k_primitive_gap, abs(self.primitive(t, j) - self.primitive(t, cell))
                )
            # The derivative of the primitive difference is affine on this cell.
            slope = self.k_slope[j] - self.k_slope[cell]
            if slope:
                delta = (
                    self.k[j]
                    - self.k[cell]
                    - (self.x[j] - self.x[cell]) * self.k_slope[cell]
                )
                critical = self.x[j] - delta / slope
                if a < critical < b:
                    k_primitive_gap = max(
                        k_primitive_gap,
                        abs(
                            self.primitive(critical, j) - self.primitive(critical, cell)
                        ),
                    )

        rate = (temp.derivative() or Polynomial((F(0),))) * (1 / duration)
        return (
            cp * rate,
            conductivity,
            cp_gap * magnitude(rate.bounds()),
            k_primitive_gap,
        )


class Model:
    def __init__(self, data, table):
        self.table = table
        mass, self.contact, scale, self.background = map(exact, data["pvec"])
        self.masses = [mass * exact(v) for v in data["masses"]]
        self.geometry = [scale * exact(v) for v in data["geom"]]
        self.min_cp = min(table.cp)
        if min(*self.masses, *self.geometry, self.contact) <= 0 or self.background < 0:
            raise ValueError("invalid thermal coefficients")

    def defect_step(self, temps, duration, power):
        terms = [self.table.local_terms(t, duration) for t in temps]
        k0, k1, k2 = (item[1] for item in terms)
        g0, g1 = self.geometry
        q01, q12 = g0 * (k0 - k1), g1 * (k1 - k2)
        qc = self.contact * (temps[2] - 4)
        rhs = [power - q01, q01 - q12, self.background + q12 - qc]
        defect = sum(
            magnitude((mass * item[0] - flux).bounds()) + mass * item[2]
            for mass, item, flux in zip(self.masses, terms, rhs, strict=True)
        )
        # Each link affects two rows. A wrong cell affects each endpoint primitive.
        flux_radius = 2 * sum(
            g * (terms[j][3] + terms[j + 1][3]) for j, g in enumerate(self.geometry)
        )
        return (
            duration * (defect + flux_radius),
            tuple(duration * value.integral(F(1)) for value in rhs),
            duration * flux_radius,
        )

    def enthalpy_change(self, temps):
        return tuple(
            mass
            * (self.table.enthalpy(temp.evaluate(F(1))) - self.table.enthalpy(temp[0]))
            for mass, temp in zip(self.masses, temps, strict=True)
        )

    def corrected_step(self, temps, duration, rough, mean_defect):
        """Bound the defect after subtracting the centered exact residual primitive."""
        radius = rough / 2
        adjacent_geometry = (self.geometry[0], sum(self.geometry), self.geometry[1])
        slopes = []
        for i, (temp, mass, geometry) in enumerate(
            zip(temps, self.masses, adjacent_geometry, strict=True)
        ):
            low, high = temp.bounds()
            temperature_radius = radius / (mass * self.min_cp)
            low, high = low - temperature_radius, high + temperature_radius
            if low < 4 or high > 300:
                # The correction is optional at a material boundary.
                return StepEnclosure(rough, F(0))
            minimum_cp, _ = self.table.extrema(self.table.cp, low, high)
            _, maximum_k = self.table.extrema(self.table.k, low, high)
            direct_contact = self.contact if i == 2 else 0
            # An internal link enters two rows. The exterior sink enters one.
            slopes.append(
                (2 * maximum_k * geometry + direct_contact) / (mass * minimum_cp)
            )
        corrected = upward(mean_defect + duration * max(slopes) * radius)
        return (
            StepEnclosure(corrected, radius)
            if corrected < rough
            else StepEnclosure(rough, F(0))
        )


def check_upper_faces(model, temperatures_at_12, error_at_12):
    """After 12 s the stronger upper box contains the exact state and is invariant."""
    table = model.table
    caps = (300, 298, 296)
    margins = []
    for t, cap, m in zip(temperatures_at_12, caps, model.masses, strict=True):
        min_cp, _ = table.extrema(table.cp, t, F(cap))
        margins.append(m * min_cp * (cap - t))
    phi = [table.primitive(F(cap), table.index(cap)) for cap in caps]
    q01, q12 = [g * (phi[i] - phi[i + 1]) for i, g in enumerate(model.geometry)]
    rates = (9 - q01, q01 - q12, model.background + q12 - model.contact * (caps[2] - 4))
    if error_at_12 >= min(margins) or max(rates) > 0:
        raise ValueError("upper comparison box failed")
    return {
        "upper_face_rates_W": rates,
        "margins_at_12_J": margins,
        "error_at_12_J": error_at_12,
    }


def residual_bounds(data, model):
    """Compute one uniform residual upper bound (times duration) for every base step."""
    mesh = [F(x) for x in (0, 12, 58, 165, 245, 275, 450)]
    powers = (0, 9, 1, 5, 4, 0)
    min_t, max_t = F(300), F(4)
    previous = None
    joined = F(0)
    max_cp = max(model.table.cp)
    steps = []
    uncorrected = []
    schedule_segment = 0
    barrier = None
    accumulated = F(0)
    previous_end = F(0)
    for i, (start, stop) in enumerate(zip(data["start"], data["stop"], strict=True)):
        start, stop = exact(start), exact(stop)
        if start != previous_end or stop <= start:
            raise ValueError("gap, overlap or empty step")
        if start == mesh[schedule_segment + 1]:
            schedule_segment += 1
        power = exact(data["p"][i])
        if stop > mesh[schedule_segment + 1] or power != powers[schedule_segment]:
            raise ValueError("wrong heater schedule")
        temps = dense_polynomials(data, i, 3)
        for t in temps:
            lo, hi = t.bounds()
            if not 4 <= lo <= hi <= 300:
                raise ValueError("dense temperature outside support")
            min_t, max_t = min(min_t, lo), max(max_t, hi)
        left = [t[0] for t in temps]
        if previous is None:
            if left != list(map(exact, (300.0, 299.9, 299.8))):
                raise ValueError("unexpected initial state")
        else:
            joined += sum(
                m * max_cp * abs(a - b)
                for m, a, b in zip(model.masses, left, previous, strict=True)
            )
        if start == 12:
            barrier = check_upper_faces(model, left, accumulated + joined)
        previous = [t.evaluate(F(1)) for t in temps]
        previous_end = stop
        duration = stop - start
        rough, flux_integral, flux_radius = model.defect_step(temps, duration, power)
        bound = upward(rough)
        enthalpy_change = model.enthalpy_change(temps)
        mean = flux_radius + sum(
            abs(change - flux)
            for change, flux in zip(enthalpy_change, flux_integral, strict=True)
        )
        uncorrected.append(bound)
        steps.append(model.corrected_step(temps, duration, bound, mean))
        accumulated += bound
    if previous_end != 450 or barrier is None:
        raise ValueError("incomplete time range")

    # Retain a uniform bound even when a readout cuts across a refined step.
    subdivisions = 16
    for i in sorted(range(len(steps)), key=uncorrected.__getitem__, reverse=True)[
        :12000
    ]:
        temps = dense_polynomials(data, i, 3)
        duration = exact(data["stop"][i]) - exact(data["start"][i])
        power = exact(data["p"][i])
        leaf_energy = F(0)
        integrated_flux = [F(0)] * 3
        flux_radius = F(0)
        for j in range(subdivisions):
            sub = [restrict(t, F(j, subdivisions), F(1, subdivisions)) for t in temps]
            rough, flux, radius = model.defect_step(sub, duration / subdivisions, power)
            leaf_energy = max(leaf_energy, rough)
            flux_radius += radius
            for k, item in enumerate(flux):
                integrated_flux[k] += item
        uncorrected[i] = min(uncorrected[i], upward(subdivisions * leaf_energy))
        mean = flux_radius + sum(
            abs(change - flux)
            for change, flux in zip(
                model.enthalpy_change(temps), integrated_flux, strict=True
            )
        )
        steps[i] = min(
            steps[i],
            model.corrected_step(temps, duration, uncorrected[i], mean),
        )

    return (
        steps,
        joined,
        {
            "uncorrected_uniform_defect_integral_J": sum(uncorrected),
            "uniform_defect_integral_J": sum(step.defect_J for step in steps),
            "centered_steps": sum(step.correction_radius_J > 0 for step in steps),
            "max_centered_displacement_J": max(
                step.correction_radius_J for step in steps
            ),
            "join_bound_J": joined,
            "dense_support_K": [min_t, max_t],
            **barrier,
        },
    )
