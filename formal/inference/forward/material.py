"""Certified power series on |x|<=1, x=2(T-8). Errors in absolute l1 norm."""

import csv
import hashlib
from dataclasses import dataclass
from fractions import Fraction as F
from math import factorial, isqrt
from pathlib import Path

DEGREE = 26
UNIT = 2**180


def up(q):
    return F(-(-q.numerator * UNIT // q.denominator), UNIT)


class Series:
    def __init__(self, a, e=0):
        self.a = [F(F(v) * UNIT // 1, UNIT) for v in a[: DEGREE + 1]]
        self.e = up(
            F(e)
            + sum(abs(v - w) for v, w in zip(a, self.a))
            + sum(map(abs, a[DEGREE + 1 :]))
        )

    def norm(self):
        return sum(map(abs, self.a)) + self.e

    def __add__(self, b):
        b = pol(b)
        return Series(
            [
                (self.a[j] if j < len(self.a) else 0) + (b.a[j] if j < len(b.a) else 0)
                for j in range(max(len(self.a), len(b.a)))
            ],
            self.e + b.e,
        )

    __radd__ = __add__

    def __mul__(self, b):
        b = pol(b)
        a = [F(0)] * (len(self.a) + len(b.a) - 1)
        for j, v in enumerate(self.a):
            for l, w in enumerate(b.a):
                a[j + l] += v * w
        return Series(a, self.e * b.norm() + sum(map(abs, self.a)) * b.e)

    __rmul__ = __mul__


def pol(q):
    return q if isinstance(q, Series) else Series([F(q)])


def inv(p):
    p = pol(p)
    c = p.a[0]
    h = 1 + p * (-1 / c)
    if h.norm() >= 1:
        raise ValueError("the approximation requires a norm strictly below one")
    # Invert polynomial coefficients recursively then certify the residual.
    a = [1 / c]
    for j in range(1, DEGREE + 1):
        a.append(
            F(
                -sum(p.a[l] * a[j - l] for l in range(1, min(j + 1, len(p.a))))
                / c
                * UNIT
                // 1,
                UNIT,
            )
        )
    z = Series(a)
    err = (1 + (-1) * p * z).norm() / (abs(c) * (1 - h.norm()))
    return Series(z.a, err)


def exp(p):
    h = p * F(1, 16)
    if h.norm() >= 1:
        raise ValueError("the approximation requires a norm strictly below one")
    z = pol(1)
    for j in reversed(range(1, 43)):
        z = 1 + z * h * F(1, j)
    z = Series(z.a, z.e + 3 * h.norm() ** 43 / factorial(43))
    for _ in range(4):
        z = z * z
    return z


def logconst(v):
    h = F(v - 1, v + 1)
    n = 320
    a = 2 * sum(h ** (2 * j + 1) / (2 * j + 1) for j in range(n))
    return Series([a], 2 * h ** (2 * n + 1) / ((2 * n + 1) * (1 - h * h)))


@dataclass(frozen=True)
class Material:
    capacity: Series
    conductivity: Series
    conductivity_derivative: Series
    primitive: Series
    capacity_lower: F
    capacity_lipschitz: F


def catalog_rows():
    catalog = Path(__file__).resolve().parents[3] / "data/materials/nist.csv"
    raw = catalog.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "8fc2db9ac619476918fc8ac51fc9ca201763f64d7350da0e20d6b35c61757801"
    ):
        raise ValueError("expected the frozen NIST material catalog")
    return {
        row[1]: list(map(F, row[5:]))
        for row in csv.reader(raw.decode().splitlines())
        if row and row[0] == "ofhc_rrr100"
    }


def bounds():
    rows = catalog_rows()
    t = Series([8, F(1, 2)])
    logt = logconst(2) * 3 + Series(
        [0] + [(-1) ** (j + 1) * F(1, j * 16**j) for j in range(1, DEGREE + 1)],
        F(1, 16 ** (DEGREE + 1)) * 16 / 15,
    )
    ln10 = logconst(10)
    lg = logt * inv(ln10)
    z, derivative = pol(0), pol(0)
    for v in reversed(rows["cp"]):
        derivative = derivative * lg + z
        z = z * lg + v
    cp = exp(z * ln10)
    # d cp/dT = cp * p'(log10 T) / T for cp = 10^p(log10 T).
    capacity_lipschitz = cp.norm() * derivative.norm() / F("7.5")
    coeff = [F(1)]
    for j in range(1, DEGREE + 1):
        coeff.append(coeff[-1] * (F(1, 2) - j + 1) / (j * 16))
    rt = Series([F(isqrt(8 * UNIT * UNIT), UNIT)], F(1, UNIT)) * Series(
        coeff, F(1, 16 ** (DEGREE + 1)) * 16 / 15
    )
    a, b, c, d, e, f, g, h, i = rows["k"]
    numerator = a + c * rt + e * t + g * t * rt + i * t * t
    inverse_denominator = inv(1 + b * rt + d * t + f * t * rt + h * t * t)
    exponent = numerator * inverse_denominator
    k = exp(exponent * ln10)
    # Enclose the analytic temperature derivative directly, without
    # differentiating the uniform remainder of a truncated series.
    inverse_twice_root = F(1, 2) * inv(rt)
    n_prime = c * inverse_twice_root + e + F(3, 2) * g * rt + 2 * i * t
    d_prime = b * inverse_twice_root + d + F(3, 2) * f * rt + 2 * h * t
    k_prime = k * ln10 * (n_prime + (-1) * exponent * d_prime) * inverse_denominator
    # dx/dT=2. Integrate the approximant from x=0 and charge the uniform tail.
    primitive = Series([F(0)] + [v / (2 * j) for j, v in enumerate(k.a, 1)], k.e / 2)
    cp_lower = cp.a[0] - sum(map(abs, cp.a[1:])) - cp.e
    return Material(cp, k, k_prime, primitive, cp_lower, capacity_lipschitz)
