"""Exact binomial decisions and fixed-size plans for independent full cycles."""

import argparse
import json
from fractions import Fraction
from math import comb


def weights(n, probability):
    a, b = probability.as_integer_ratio()
    return [comb(n, k) * a**k * (b - a) ** (n - k) for k in range(n + 1)], b**n


def unit_interval(value):
    try:
        p = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError("expected an exact probability") from error
    if not 0 <= p <= 1:
        raise argparse.ArgumentTypeError("expected a probability in [0, 1]")
    return p


def assess(
    n, definite_pass, definite_fail, target, risk_above, risk_below, reference_risk
):
    if (
        n < 1
        or min(definite_pass, definite_fail) < 0
        or definite_pass + definite_fail > n
    ):
        raise ValueError(
            "confirmed counts must be nonnegative and fit the planned cycles"
        )
    if risk_above + risk_below >= 1:
        raise ValueError("the sum of the two test risks must be less than one")
    possible_pass = n - definite_fail
    mass, denominator = weights(n, target)
    above_tail = Fraction(sum(mass[definite_pass:]), denominator)
    below_tail = Fraction(sum(mass[: possible_pass + 1]), denominator)
    status = "inconclusive"
    if above_tail <= risk_above:
        status = "above_target"
    elif below_tail <= risk_below:
        status = "below_target"
    return {
        "planned_cycles": n,
        "definite_pass": definite_pass,
        "possible_pass": possible_pass,
        "unresolved": possible_pass - definite_pass,
        "target": target,
        "above_null_tail": above_tail,
        "below_null_tail": below_tail,
        "above_error_bound": min(1, risk_above + reference_risk),
        "below_error_bound": min(1, risk_below + reference_risk),
        "both_directions_error_bound": min(1, risk_above + risk_below + reference_risk),
        "status": status,
    }


def acceptance_count(n, target, risk):
    mass, denominator = weights(n, target)
    limit = denominator * risk
    accepted_mass = 0
    for k in range(n, -1, -1):
        accepted_mass += mass[k]
        if accepted_mass > limit:
            return k + 1
    return 0


def plan(target, risk_above, alternative, power, max_cycles):
    if max_cycles < 1 or alternative <= target:
        raise ValueError(
            "plan needs a positive cycle limit and an alternative above target"
        )
    for n in range(1, max_cycles + 1):
        threshold = acceptance_count(n, target, risk_above)
        if threshold > n:
            continue
        mass, denom = weights(n, alternative)
        attained_power = Fraction(sum(mass[threshold:]), denom)
        if attained_power >= power:
            return {
                "status": "sufficient",
                "cycles": n,
                "minimum_definite_pass": threshold,
                "power_at_alternative": attained_power,
                "target": target,
                "alternative_definite_pass_probability": alternative,
                "size_limit": risk_above,
            }
    return {"status": "no_sufficient_plan_in_range", "max_cycles": max_cycles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    decisions = subcommands.add_parser("assess", help="evaluate planned cycle counts")
    decisions.add_argument("--cycles", type=int, required=True)
    decisions.add_argument("--pass", dest="definite_pass", type=int, required=True)
    decisions.add_argument("--fail", dest="definite_fail", type=int, required=True)
    decisions.add_argument("--risk-below", type=unit_interval, required=True)
    decisions.add_argument("--reference-risk", type=unit_interval, required=True)
    planning = subcommands.add_parser(
        "plan", help="choose the fewest sufficient cycles"
    )
    planning.add_argument("--max-cycles", type=int, required=True)
    planning.add_argument("--power", type=unit_interval, required=True)
    planning.add_argument("--alternative", type=unit_interval, required=True)
    for command in (decisions, planning):
        command.add_argument("--target", type=unit_interval, required=True)
        command.add_argument("--risk-above", type=unit_interval, required=True)
    args = parser.parse_args()
    try:
        if args.command == "assess":
            report = assess(
                args.cycles,
                args.definite_pass,
                args.definite_fail,
                args.target,
                args.risk_above,
                args.risk_below,
                args.reference_risk,
            )
        else:
            report = plan(
                args.target,
                args.risk_above,
                args.alternative,
                args.power,
                args.max_cycles,
            )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
