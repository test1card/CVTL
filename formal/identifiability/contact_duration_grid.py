"""Find the first sampling tick that satisfies a deterministic contact error budget."""

import argparse
import json
from collections.abc import Callable
from fractions import Fraction


def first_true(lower: int, upper: int, predicate: Callable[[int], bool]) -> int:
    """Find the first true value of a monotone predicate whose upper end is true."""
    while lower < upper:
        middle = (lower + upper) // 2
        if predicate(middle):
            upper = middle
        else:
            lower = middle + 1
    return lower


def earliest_tick(
    endpoint: Fraction,
    curvature: Fraction,
    margin: Fraction,
    horizon: Fraction,
    step: Fraction,
) -> int | None:
    """Minimize the positive sampling tick within the certified horizon."""
    if min(endpoint, curvature, horizon) < 0 or step <= 0:
        raise ValueError("budgets and horizon must be nonnegative and step positive")
    last = horizon // step
    if last < 1:
        return None

    def cost(tick):
        span = tick * step
        return endpoint / span + curvature * span

    # The forward difference of cost changes sign at most once. Clamp its
    # first nonnegative value to the last tick if the cost keeps decreasing.
    minimum_tick = first_true(
        1,
        last,
        lambda k: k == last or endpoint <= curvature * step**2 * k * (k + 1),
    )
    if cost(minimum_tick) > margin:
        return None
    return first_true(1, minimum_tick, lambda k: cost(k) <= margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint", type=Fraction, required=True, help="endpoint budget in J"
    )
    parser.add_argument(
        "--curvature", type=Fraction, required=True, help="drift bound in W/s"
    )
    parser.add_argument(
        "--margin", type=Fraction, required=True, help="available margin in W"
    )
    parser.add_argument(
        "--horizon", type=Fraction, required=True, help="certified horizon in s"
    )
    parser.add_argument(
        "--step", type=Fraction, required=True, help="sampling step in s"
    )
    args = parser.parse_args()
    tick = earliest_tick(
        args.endpoint, args.curvature, args.margin, args.horizon, args.step
    )
    if tick is None:
        print(json.dumps({"feasible": False, "tick": None}))
        return
    span = tick * args.step
    cost = args.endpoint / span + args.curvature * span
    print(
        json.dumps(
            {
                "feasible": True,
                "tick": tick,
                "duration_s": str(span),
                "cost_W": str(cost),
            }
        )
    )


if __name__ == "__main__":
    main()
