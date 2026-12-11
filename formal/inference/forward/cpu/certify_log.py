"""Exact rational bounds for the f64 XLA CPU log implementation extracted from optimized IR."""

import struct
from dataclasses import dataclass
from fractions import Fraction as F

u = F(1, 2**53)


def binary(bits):
    return F(struct.unpack(">d", bytes.fromhex(bits))[0])


# Ascending-power coefficients as encoded in the production object.
N = list(
    map(
        binary,
        [
            "BFD147AE147AE146",
            "BFE6276B9B2AA250",
            "BFE49727521DDAA7",
            "BFD0BB903AAE25CF",
            "BFA65E187B09795A",
            "BF616D4859CD5274",
        ],
    )
)
D = list(
    map(
        binary,
        [
            "3FE147AE147AE148",
            "3FFBE9FAF7539815",
            "4001709C38F0C35E",
            "3FF51E575817EE8B",
            "3FD94A70F951DE32",
            "3FAADF52F67FD085",
            "3F61C8E8DAFEDFB8",
        ],
    )
)
L2 = binary("3FE62E42FEFA39EF")
INV_L10 = binary("3FDBCB7B1526E50E")


def log_bounds(x, terms=55):
    # log(x) = 2 atanh((x-1)/(x+1)); geometric absolute tail.
    t = (x - 1) / (x + 1)
    s = 2 * sum(t ** (2 * k + 1) / (2 * k + 1) for k in range(terms))
    tail = 2 * abs(t) ** (2 * terms + 1) / ((2 * terms + 1) * (1 - t**2))
    return (s - tail, s + tail)


log2lo, log2hi = log_bounds(F(2))
log125lo, log125hi = log_bounds(F(5, 4))
log10lo = 3 * log2lo + log125lo
log10hi = 3 * log2hi + log125hi
l2err = max(abs(L2 - log2lo), abs(L2 - log2hi))
inv10err = max(abs(INV_L10 - 1 / log10lo), abs(INV_L10 - 1 / log10hi))


def add(a, b):
    return [x + y for x, y in zip(a + [F(0)] * len(b), b + [F(0)] * len(a))][
        : max(len(a), len(b))
    ]


def prod(a, b):
    c = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return c


def derivative(p):
    return [i * coeff for i, coeff in enumerate(p) if i]


def neg(p):
    return [-x for x in p]


def poly(p, x):
    val = 0
    for v in reversed(p):
        val = val * x + v
    return val


# rational R(y)=A(y)/D(y); sign exact cancellation before interval evaluation.
A = add([0] + D, [0, 0] + N)
S = add(
    prod([1, 1], add(prod(derivative(A), D), neg(prod(A, derivative(D))))),
    neg(prod(D, D)),
)


@dataclass(frozen=True)
class I:
    a: F
    b: F

    def __add__(x, y):
        return I(x.a + y.a, x.b + y.b)

    def __mul__(x, y):
        vals = [x.a * y.a, x.a * y.b, x.b * y.a, x.b * y.b]
        return I(min(vals), max(vals))

    def __truediv__(x, y):
        assert y.a > 0
        return x * I(1 / y.b, 1 / y.a)

    def norm(x):
        return max(abs(x.a), abs(x.b))


def point(x):
    return I(x, x)


def poly_range(p, x):
    v = point(F(0))
    for c in reversed(p):
        v = v * x + point(c)
    return v


def error_up(v):
    den = 2**125
    return F(-((-v.numerator * den) // v.denominator), den)


@dataclass(frozen=True)
class B:
    # ideal range, absolute deviation of actual value
    i: I
    e: F


def val(x):
    return B(point(x), F(0))


def rounded(i, e):
    return B(i, error_up(e + (i.norm() + e) * u + F(1, 2**1075)))


def fma(x, y, z):
    return rounded(
        x.i * y.i + z.i, x.e * y.i.norm() + y.e * x.i.norm() + x.e * y.e + z.e
    )


def divided(x, y):
    i = x.i / y.i
    assert y.i.a > y.e
    return rounded(i, (x.e + i.norm() * y.e) / (y.i.a - y.e))


def approx_poly(coeffs, y, sq):
    # even-odd Horner using one FMA at each node
    parts = []
    for cs in [coeffs[::2], coeffs[1::2]]:
        r = val(cs[-1])
        for c in reversed(cs[:-1]):
            r = fma(sq, r, val(c))
        parts.append(r)
    return fma(y, parts[1], parts[0])


def cert(a, b, exponents, n=64):
    worst = {name: F(0) for name in ("approx", "reduced_round", "ln", "log10")}
    for j in range(n):
        low, high = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
        xi = I(low, high)
        den = poly_range(D, xi).a
        assert den > 0
        # Midpoint residual plus maximum derivative times cell radius.
        mid = (low + high) / 2
        l, h = log_bounds(1 + mid, 25)
        r = poly(A, mid) / poly(D, mid)
        approx = max(abs(r - l), abs(r - h)) + poly_range(S, xi).norm() * (
            high - low
        ) / 2 / ((1 + low) * den**2)
        y = B(xi, F(0))
        sq = fma(y, y, val(F(0)))
        pn = approx_poly(N, y, sq)
        qn = approx_poly(D, y, sq)
        red = fma(sq, divided(pn, qn), y)
        for exponent in exponents:
            ln = fma(val(F(exponent)), val(L2), red)
            err = ln.e + abs(exponent) * l2err + approx
            l10 = (
                err * abs(INV_L10)
                + (ln.i.norm() + abs(exponent) * l2err + approx) * inv10err
                + u * (ln.i.norm() + ln.e) * abs(INV_L10)
                + F(1, 2**1075)
            )
            for k, v in zip(worst, (approx, red.e, err, l10)):
                worst[k] = max(worst[k], v)
    return worst


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU arithmetic checks without -O")
    for label, a, b, e, n in [
        ("active_cell_7.763_to_8.409", F("7.763") / 8 - 1, F("8.409") / 8 - 1, [3], 16),
        ("temperature_7.95_to_8.20", F("7.95") / 8 - 1, F("8.2") / 8 - 1, [3], 16),
        ("seed_ratio_1_to_1.084", F(0), F(".084"), [0], 16),
        ("all_inputs_1_to_330", F("-.293"), F(".415"), range(10), 128),
    ]:
        w = cert(a, b, e, n)
        upper = {
            "active_cell_7.763_to_8.409": ("3.127e-16", "2.619e-16"),
            "temperature_7.95_to_8.20": ("3.063e-16", "2.576e-16"),
            "seed_ratio_1_to_1.084": ("2.041e-17", "1.367e-17"),
            "all_inputs_1_to_330": ("1.209e-15", "8.744e-16"),
        }[label]
        assert w["ln"] < F(upper[0]) and w["log10"] < F(upper[1])
        print(label, "ln <", upper[0], "log10 <", upper[1])
