"""Exact rational enclosure for a fixed Radau reconstruction of Bench C."""

from bisect import bisect_left, bisect_right
from fractions import Fraction as F
from itertools import product
from math import comb


class Polynomial(tuple):
    """Polynomial coefficients in increasing powers, all exact rationals."""

    def __add__(self, value):
        if not isinstance(value, Polynomial):
            value = Polynomial((value,))
        return Polynomial(
            (self[k] if k < len(self) else 0) + (value[k] if k < len(value) else 0)
            for k in range(max(len(self), len(value)))
        )

    __radd__ = __add__

    def __neg__(self):
        return Polynomial(-v for v in self)

    def __sub__(self, value):
        return self + (-value)

    def __rsub__(self, value):
        return -self + value

    def __mul__(self, value):
        if not isinstance(value, Polynomial):
            return Polynomial(x * value for x in self)
        return Polynomial(
            sum(
                self[i] * value[k - i]
                for i in range(max(0, k + 1 - len(value)), min(k + 1, len(self)))
            )
            for k in range(len(self) + len(value) - 1)
        )

    __rmul__ = __mul__

    def evaluate(self, x):
        result = F(0)
        for coefficient in reversed(self):
            result = result * x + coefficient
        return result

    def integral(self, x):
        antiderivative = Polynomial(c / (i + 1) for i, c in enumerate(self))
        return x * antiderivative.evaluate(x)

    def derivative(self):
        return Polynomial(j * self[j] for j in range(1, len(self)))

    def bernstein(self):
        """Power to Bernstein coefficients of the same degree on [0,1]."""
        n = len(self) - 1
        return [
            sum(self[i] * F(comb(j, i), comb(n, i)) for i in range(j + 1))
            for j in range(n + 1)
        ]

    def bounds(self):
        b = self.bernstein()
        return min(b), max(b)


def exact(x):
    return F.from_float(float(x))


class Material:
    def __init__(self, data):
        self.x, self.cp, self.k, self.stored = [
            tuple(map(exact, data[key])) for key in ("knots", "cp", "k", "karea")
        ]
        if not (len(self.x) == len(self.cp) == len(self.k) == len(self.stored)):
            raise ValueError("table dimensions")
        if (
            not all(a < b for a, b in zip(self.x, self.x[1:]))
            or min(self.cp) <= 0
            or min(self.k) <= 0
        ):
            raise ValueError("nonpositive value or knot width")
        self.area = [F(0)]
        for i in range(len(self.x) - 1):
            self.area.append(
                self.area[-1]
                + (self.x[i + 1] - self.x[i]) * (self.k[i + 1] + self.k[i]) / 2
            )

    def covering_cells(self, t):
        """Shared endpoint values allow a cell touching only at a knot to be omitted."""
        lo, hi = t.bounds()
        if not (self.x[0] <= lo <= hi <= self.x[-1]):
            raise ValueError("material range")
        first = min(bisect_right(self.x, lo) - 1, len(self.x) - 2)
        last = max(first, bisect_left(self.x, hi) - 1)
        return range(first, last + 1)

    def pieces(self, t, i):
        dx = t - self.x[i]
        h = self.x[i + 1] - self.x[i]
        cp = self.cp[i] + dx * ((self.cp[i + 1] - self.cp[i]) / h)
        primitive = self.area[i] + dx * (
            self.k[i] + dx * ((self.k[i + 1] - self.k[i]) / (2 * h))
        )
        # Either one-sided stored-knot formula differs from the continuous primitive
        # by that anchor's additive rounding error in exact arithmetic.
        area_error = max(abs(self.stored[j] - self.area[j]) for j in (i, i + 1))
        return cp, primitive, area_error


def dense_polynomials(data, step, count):
    """Polynomials on x in [0,1], keeping SciPy's stored binary64 denominator."""
    start, stop, h = (exact(data[key][step]) for key in ("start", "stop", "h"))
    if not (stop > start and h > 0):
        raise ValueError("nonpositive step duration")
    scale = (stop - start) / h
    return [
        Polynomial(
            [exact(base), *(exact(v) * scale ** (i + 1) for i, v in enumerate(row))]
        )
        for base, row in zip(
            data["y"][step, :count], data["Q"][step, :count], strict=True
        )
    ]


def flows(temp, conductance, background_split):
    """Instantaneous exterior object input, contact and reference cooling in W."""
    _, t1, t2, stage = temp
    radiative = exact(0.008) * exact(5.670374419e-8) * (77**4 - (t1 * t1) * (t1 * t1))
    conductive = exact(0.002) * (45 - t2)
    contact = (
        conductance * (1 + exact(0.01) * ((t2 + stage) * F(1, 2) - 4)) * (t2 - stage)
    )
    cooling = exact(0.44) * (stage - 4) + exact(0.012) * (51 - 50)
    return (
        (
            background_split[0],
            background_split[1] + radiative,
            background_split[2] + conductive,
        ),
        contact,
        cooling,
    )


def bound_piece(data, mat, step, t, start, stop, depth):
    span = stop - start
    ranges = [v.bounds() for v in t]
    if not all(4 <= a and b <= 300 for a, b in ranges):
        raise ValueError("temperature outside support")
    cells = [mat.covering_cells(v) for v in t[:3]]
    # Subdivide near a material knot. Leaves still use every possible cell.
    if depth and any(len(indices) > 1 for indices in cells):
        left_t = [Polynomial(v[i] / 2**i for i in range(len(v))) for v in t]
        right_t = [
            Polynomial(
                sum(v[j] * F(comb(j, i), 2**j) for j in range(i, len(v)))
                for i in range(len(v))
            )
            for v in t
        ]
        mid = (start + stop) / 2
        l = bound_piece(data, mat, step, left_t, start, mid, depth - 1)
        r = bound_piece(data, mat, step, right_t, mid, stop, depth - 1)
        return {
            "start": start,
            "stop": stop,
            "span": span,
            "temperature": ranges,
            "cells": [list(v) for v in cells],
            "def_W": [
                (min(a[0], b[0]), max(a[1], b[1]))
                for a, b in zip(l["def_W"], r["def_W"])
            ],
            "K_anchor_gap_W": list(map(max, l["K_anchor_gap_W"], r["K_anchor_gap_W"])),
            "L1_integral_J": l["L1_integral_J"] + r["L1_integral_J"],
            "L1_integral_stored_anchor_J": l["L1_integral_stored_anchor_J"]
            + r["L1_integral_stored_anchor_J"],
        }
    td = [v.derivative() * (1 / span) for v in t]
    mass, g, kscale, bobj = map(exact, data["pvec"])
    masses = [mass * exact(v) for v in data["masses"]]
    ar = [kscale * exact(v) for v in data["geom"]]
    b = [bobj * exact(v) for v in data["bsplit"]]
    background, contact, lift = flows(t, g, b)
    b2 = exact(0.14)
    d2 = td[3] * (exact(0.8) * 18) - (contact + b2 - lift)
    power = exact(data["p"][step])
    bounds = [None] * 4
    impl = [F(0)] * 4
    for tup in product(*cells):
        copper = [mat.pieces(temp, i) for temp, i in zip(t[:3], tup, strict=True)]
        j01 = ar[0] * (copper[0][1] - copper[1][1])
        j12 = ar[1] * (copper[1][1] - copper[2][1])
        rhs = [
            power + background[0] - j01,
            background[1] + j01 - j12,
            background[2] + j12 - contact,
        ]
        residuals = [
            m * cp * dt - f
            for m, (cp, _, _), dt, f in zip(masses, copper, td[:3], rhs, strict=True)
        ] + [d2]
        link_err = [ar[i] * (copper[i][2] + copper[i + 1][2]) for i in range(2)]
        for i, (pol, e) in enumerate(
            zip(residuals, [link_err[0], sum(link_err), link_err[1], 0], strict=True)
        ):
            left, right = pol.bounds()
            bounds[i] = (
                (left, right)
                if bounds[i] is None
                else (min(left, bounds[i][0]), max(right, bounds[i][1]))
            )
            impl[i] = max(impl[i], e)
    energy = span * sum(max(abs(lo), abs(hi)) for lo, hi in bounds)
    return {
        "start": start,
        "stop": stop,
        "span": span,
        "temperature": [v.bounds() for v in t],
        "cells": [list(v) for v in cells],
        "def_W": bounds,
        "K_anchor_gap_W": impl,
        "L1_integral_J": energy,
        "L1_integral_stored_anchor_J": energy + span * sum(impl),
    }


def defect_budget(data, mat):
    """Accumulate uniform Bernstein bounds on leaves and enthalpy jumps at joins."""
    tot = F(0)
    anchor = F(0)
    jump = F(0)

    first_step = None
    maxnode = [F(0)] * 4
    prev = None
    for n in range(len(data["start"])):
        start, stop = exact(data["start"][n]), exact(data["stop"][n])
        temps = dense_polynomials(data, n, 4)
        row = bound_piece(data, mat, n, temps, start, stop, 3)
        tot += row["L1_integral_J"]
        anchor += row["L1_integral_stored_anchor_J"] - row["L1_integral_J"]
        if n == 0:
            first_step = row
        for i, bounds in enumerate(row["def_W"]):
            maxnode[i] = max(maxnode[i], *(abs(x) for x in bounds))
        yc = [exact(val) for val in data["y"][n, :4]]
        if prev is not None:
            if data["start"][n] != data["stop"][n - 1]:
                raise ValueError("time gap")
            for i, (l, r) in enumerate(zip(prev, yc, strict=True)):
                if i == 3:
                    cap = exact(0.8) * 18
                else:
                    lo, hi = sorted((l, r))
                    if not (mat.x[0] <= lo <= hi <= mat.x[-1]):
                        raise ValueError("jump support")
                    a = min(len(mat.x) - 2, bisect_right(mat.x, lo) - 1)
                    b = min(len(mat.x) - 1, bisect_left(mat.x, hi) + 1)
                    cap = (
                        exact(data["pvec"][0])
                        * exact(data["masses"][i])
                        * max(mat.cp[a : b + 1])
                    )
                jump += cap * abs(r - l)
        prev = [sum(p) for p in temps]
    return {
        "steps": len(data["start"]),
        "knot_subdivision_depth": 3,
        "first_step": first_step,
        "sum_integrated_defect_J": tot,
        "sum_jump_H_J": jump,
        "sum_stored_anchor_allowance_J": anchor,
        "peak_by_node_W": maxnode,
    }
