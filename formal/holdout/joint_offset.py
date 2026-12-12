"""Rational storage corner bounds for one qualified thermometer offset."""

from dataclasses import dataclass
from itertools import pairwise


def capacity_cells(knots, a, b):
    """Clip the calibrated affine cells to a closed temperature interval."""
    for (left, start), (right, end) in pairwise(knots):
        x, y = max(a, left), min(b, right)
        if x <= y:
            fractions = ((x - left) / (right - left), (y - left) / (right - left))
            left_band, right_band = (
                tuple(p + fraction * (q - p) for p, q in zip(start, end, strict=True))
                for fraction in fractions
            )
            yield y - x, left_band, right_band


def signed_trapezoids(knots, a, b):
    low, high = 0, 0
    for width, x, y in capacity_cells(knots, min(a, b), max(a, b)):
        low += width * (x[0] + y[0]) / 2
        high += width * (x[1] + y[1]) / 2
    return (low, high) if a <= b else (-high, -low)


@dataclass(frozen=True)
class ShiftedStorage:
    """Validated affine capacity knots and endpoint bands before applying the shift."""

    knots: tuple
    start: tuple
    end: tuple
    offset_K: tuple


def corner_extremum(nodes, offsets, side):
    """Minimize the lower corner (side 0) or maximize the upper corner (side 1)."""
    left, right = offsets
    split = {left, right}
    corners = []
    for node in nodes:
        start, end = node.start[1 - side], node.end[side]
        # The signed integral selects the opposite capacity envelope for cooling.
        capacity_side = side if start <= end else 1 - side
        corners.append((node.knots, start, end, capacity_side))
        for temperature, _ in node.knots:
            for endpoint in (start, end):
                delta = temperature - endpoint
                if left < delta < right:
                    split.add(delta)

    def storage(delta):
        return sum(
            signed_trapezoids(knots, start + delta, end + delta)[side]
            for knots, start, end, _ in corners
        )

    def capacity(knots, temperature, envelope):
        # Both adjoining cells yield the same value at a knot.
        _, value, _ = next(capacity_cells(knots, temperature, temperature))
        return value[envelope]

    def derivative(delta):
        return sum(
            capacity(knots, end + delta, envelope)
            - capacity(knots, start + delta, envelope)
            for knots, start, end, envelope in corners
        )

    points = sorted(split)
    slopes = [derivative(delta) for delta in points]
    candidates = set(points)
    for (x, y), (sx, sy) in zip(pairwise(points), pairwise(slopes), strict=True):
        if sx * sy < 0:
            candidates.add(x - sx * (y - x) / (sy - sx))
    select = max if side else min
    return select(
        ((storage(delta), delta) for delta in sorted(candidates)),
        key=lambda candidate: candidate[0],
    )
