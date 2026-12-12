"""Rational Euler enclosures for the short-time contact-contrast fixture."""

from fractions import Fraction as F
from math import ceil, floor, isqrt
from typing import NamedTuple

SCALE = 2**80
STEP = F(1, 2**16)
CHECKPOINTS = (F(1, 512), F(1, 256))


def check(test, why):
    if not test:
        raise ValueError(why)


class Box(NamedTuple):
    lo: F
    hi: F

    def __add__(a, b):
        b = interval(b)
        return Box(a.lo + b.lo, a.hi + b.hi)

    __radd__ = __add__

    def __neg__(a):
        return Box(-a.hi, -a.lo)

    def __sub__(a, b):
        return a + -interval(b)

    def __rsub__(a, b):
        return interval(b) + -a

    def __mul__(a, b):
        b = interval(b)
        values = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
        return Box(min(values), max(values))

    __rmul__ = __mul__

    def __truediv__(a, b):
        b = interval(b)
        check(b.lo > 0, "nonpositive denominator")
        return a * Box(1 / b.hi, 1 / b.lo)

    def outward(a):
        return Box(F(floor(a.lo * SCALE), SCALE), F(ceil(a.hi * SCALE), SCALE))

    def sqrt(a):
        check(a.lo > 0, "positive square root required")
        return Box(
            F(isqrt(floor(a.lo * SCALE * SCALE)), SCALE),
            F(1 + isqrt(floor(a.hi * SCALE * SCALE)), SCALE),
        )

    def mag(a):
        return max(abs(a.lo), abs(a.hi))

    def distance(a, value):
        return (a - value).mag()


def interval(x):
    return x if isinstance(x, Box) else Box(F(x), F(x))


def inverse_exp(x):
    # Positive exp(x) Taylor terms. Bound the omitted tail by a geometric series.
    check(0 <= x < 6, "invalid log_tau")
    term = F(1)
    total = term
    n = 40
    for k in range(1, n + 1):
        term = term * x / k
        total += term
    tail = term * x / (n + 1) / (1 - x / (n + 2))
    return (interval(1) / Box(total, total + tail)).outward()


def stage_enclosures(record):
    """Apply IntervalEuler.step to the field reduced in ContactSource.lean."""
    mass, gain, _, background = record["params"]
    stage_scale = 1 + record["static"]
    head_start = gain * record["c"] + F(1, 8) - stage_scale
    object_start = record["power"] + background - gain * record["c"]
    inverse_tau = inverse_exp(record["log_tau"])
    alpha = 1 / (2 * record["den"])

    def rhs(t, state):
        x, y, w = state
        contact = gain * (x - y) / 16
        dy = 2 * (
            head_start
            + contact
            - stage_scale * (record["ramp"] * t + y) / 16
            - record["lag"] * w
        )
        return (
            2 * (object_start - contact) / mass,
            dy,
            -inverse_tau * w - alpha * dy / (64 + y),
        )

    state = (interval(0),) * 3
    object_squared = 64 + 16 * record["c"]
    output = {}
    for i in range(ceil(CHECKPOINTS[-1] / STEP)):
        a = i * STEP
        t = a + STEP
        margin = 4 * STEP
        tube = tuple(s + Box(-margin, margin) for s in state)
        check(
            object_squared + tube[0].lo > 16
            and object_squared + tube[0].hi < 256
            and 64 + tube[1].lo > 16
            and 64 + tube[1].hi < 256,
            "tube leaves material table",
        )
        derivative = rhs(Box(a, t), tube)
        check(
            all(s.mag() * STEP < margin for s in derivative),
            "first-exit condition failed",
        )
        state = tuple(
            (s + STEP * v).outward() for s, v in zip(state, derivative, strict=True)
        )
        if t in CHECKPOINTS:
            output[t] = (64 + state[1]).sqrt()
    return output
