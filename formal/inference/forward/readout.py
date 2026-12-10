"""Exact Bernstein bounds for the difference from the piecewise affine archive."""

from fractions import Fraction as F
from itertools import pairwise
from math import comb


def end_readout(matrix, right):
    """Collapse the exact tensor coefficients to a polynomial in G alone."""
    sign = 1 if right else -1
    return [
        sum(sign**i * F(value) for i, value in enumerate(column))
        for column in zip(*matrix, strict=True)
    ]


def combine(*terms):
    weights, vectors = zip(*terms, strict=True)
    return [
        sum(weight * value for weight, value in zip(weights, column, strict=True))
        for column in zip(*vectors, strict=True)
    ]


def power_coefficients(coefficients):
    basis = [[1], [0, 1]]
    for _ in range(2, len(coefficients)):
        polynomial = [0] + [2 * c for c in basis[-1]]
        for k, c in enumerate(basis[-2]):
            polynomial[k] -= c
        basis.append(polynomial)
    return [
        sum(c * p[j] for c, p in zip(coefficients, basis) if j < len(p))
        for j in range(len(coefficients))
    ]


def bernstein_coefficients(polynomial, a, b):
    # Shift and scale x = a+(b-a)*u, then convert to the Bernstein basis on [0,1].
    degree = len(polynomial) - 1
    powers_a = [a**k for k in range(degree + 1)]
    powers_width = [(b - a) ** k for k in range(degree + 1)]
    shifted = [
        powers_width[k]
        * sum(
            polynomial[i] * comb(i, k) * powers_a[i - k] for i in range(k, degree + 1)
        )
        for k in range(degree + 1)
    ]
    return [
        sum(shifted[k] * F(comb(j, k), comb(degree, k)) for k in range(j + 1))
        for j in range(degree + 1)
    ]


def bisected_maximum(coefficients):
    """Bound the polynomial on the two halves using the de Casteljau triangle."""
    left, right = [], []
    row = coefficients
    while row:
        left.append(row[0])
        right.append(row[-1])
        row = [(a + b) / 2 for a, b in pairwise(row)]
    return max(map(abs, left + right))


def compare_with_archive(trajectory, raw_times, ramp, knots, predictions, targets):
    blocks = trajectory["coefficients"]
    grid = trajectory["time_grid_s"]
    ends = {
        time: [end_readout(matrix, right=False) for matrix in block]
        for time, block in zip(grid[:-1], blocks, strict=True)
        if time in (10, 20)
    }
    ends[30] = [end_readout(matrix, right=True) for matrix in blocks[-1]]
    t10, t20, t30 = (ends[t][1] for t in (10, 20, 30))
    c, n = (combine((F(1, 20), ends[30][i]), (-F(1, 20), ends[10][i])) for i in (4, 5))
    if not (10 <= raw_times[0] <= raw_times[1] < 20 and raw_times[2] == 30):
        raise ValueError("unexpected retained interpolation cells")
    offsets = [(F(t) - 10) / 10 for t in raw_times[:2]]
    polynomials = [
        *(combine((1 - offset, t10), (offset, t20)) for offset in offsets),
        t30,
        c,
        combine((1, c), (1, n)),
        c.copy(),
    ]
    constants = [8, 8, 8, 0, -2 * ramp, F(".24") - 2 * ramp]
    for polynomial, constant in zip(polynomials, constants, strict=True):
        polynomial[0] += constant
    reference = [
        *zip(*predictions, strict=True),
        *([row[name] for row in targets] for name in ("q_c", "N", "Q2")),
    ]
    maxima = []
    for coefficients, values in zip(polynomials, reference, strict=True):
        p = power_coefficients(coefficients)
        degree = len(p) - 1
        worst = F(0)
        for (lo, hi), (a, b) in zip(pairwise(knots), pairwise(values), strict=True):
            left = (lo - F(".75")) / F(".30")
            right = (hi - F(".75")) / F(".30")
            bernstein = bernstein_coefficients(p, left, right)
            residual = [
                x - F(a) - (F(b) - F(a)) * F(j, degree) for j, x in enumerate(bernstein)
            ]
            worst = max(worst, bisected_maximum(residual))
        maxima.append(worst)
    return maxima
