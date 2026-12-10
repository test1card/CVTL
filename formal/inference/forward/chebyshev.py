"""Dyadic enclosures for bivariate Chebyshev polynomials on [-1, 1]²."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

UNIT = 2**64
# Small coefficients and high-degree products are charged to the uniform error.
SMALL = 2**9
MAX_DEGREES = (24, 18)
ORIGIN = (0, 0)


def ceil_div(n, d):
    return -(-n // d)


@dataclass
class Polynomial:
    coefficients: dict[tuple[int, int], int]
    radius: int = 0

    @classmethod
    def from_rational(cls, values, error=0):
        coefficients = {index: round(value * UNIT) for index, value in values.items()}
        remainder = sum(
            abs(value * UNIT - coefficients[index]) for index, value in values.items()
        )
        remainder += error * UNIT
        return cls(
            {index: value for index, value in coefficients.items() if value},
            ceil_div(remainder.numerator, remainder.denominator),
        )

    @classmethod
    def constant(cls, value):
        return cls.from_rational({ORIGIN: Fraction(value)})

    def norm_units(self):
        return sum(map(abs, self.coefficients.values()))

    def bounds(self):
        constant = self.coefficients.get(ORIGIN, 0)
        variation = self.norm_units() - abs(constant) + self.radius
        return Fraction(constant - variation, UNIT), Fraction(
            constant + variation, UNIT
        )

    def abs_bound(self):
        return Fraction(self.norm_units() + self.radius, UNIT)

    def __add__(self, other):
        coefficients = self.coefficients.copy()
        for index, value in other.coefficients.items():
            total = coefficients.get(index, 0) + value
            if total:
                coefficients[index] = total
            else:
                coefficients.pop(index, None)
        return Polynomial(coefficients, self.radius + other.radius)

    def scale(self, value):
        return Polynomial.from_rational(
            {
                index: Fraction(coefficient, UNIT) * value
                for index, coefficient in self.coefficients.items()
            },
            Fraction(self.radius, UNIT) * abs(value),
        )

    def __sub__(self, other):
        return self + Polynomial(
            {index: -value for index, value in other.coefficients.items()}, other.radius
        )

    def __mul__(self, other):
        # T_i T_j = (T_(i+j) + T_|i-j|)/2 in each coordinate.
        # The intermediate coefficients are exact integers in units 1/(4 UNIT²).
        numerator = {}
        for (i, j), a in self.coefficients.items():
            for (k, l), b in other.coefficients.items():
                term = a * b
                for index in product((i + k, abs(i - k)), (j + l, abs(j - l))):
                    numerator[index] = numerator.get(index, 0) + term
        coefficients = {}
        remainder = 4 * (
            self.norm_units() * other.radius
            + other.norm_units() * self.radius
            + self.radius * other.radius
        )
        denominator = 4 * UNIT
        for (i, j), value in numerator.items():
            coefficient = (value + denominator // 2) // denominator
            if abs(coefficient) < SMALL or i > MAX_DEGREES[0] or j > MAX_DEGREES[1]:
                remainder += abs(value)
            else:
                coefficients[i, j] = coefficient
                remainder += abs(value - coefficient * denominator)
        return Polynomial(coefficients, ceil_div(remainder, denominator))


def compose(coefficients, argument, uniform_error):
    """Horner evaluation with an independently established uniform material error."""
    result = Polynomial.constant(coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        result = result * argument + Polynomial.constant(coefficient)
    extra = uniform_error * UNIT
    return Polynomial(
        result.coefficients,
        result.radius + ceil_div(extra.numerator, extra.denominator),
    )


def exact_tensor(matrix):
    return {
        (i, j): Fraction(value)
        for i, row in enumerate(matrix)
        for j, value in enumerate(row)
        if value
    }


def time_derivative(coefficients, duration):
    """Differentiate the exact stored coefficients, before any projection."""
    result = {}
    for (i, j), value in coefficients.items():
        term = value * (4 * i / duration)
        for k in range(i - 1, -1, -2):
            index = (k, j)
            result[index] = result.get(index, 0) + (term / 2 if k == 0 else term)
    return Polynomial.from_rational(result)


def endpoint(coefficients, right):
    """Reduce at the exact time-cell endpoint and retain conductance polynomial."""
    result = {}
    for (i, j), value in coefficients.items():
        index = (0, j)
        result[index] = result.get(index, 0) + (
            (-value) if (not right and i % 2) else value
        )
    return Polynomial.from_rational(result)
