"""Finite, exact development oracle for a local OED2 cooldown experiment."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from pathlib import Path

PROTOCOL = Path(__file__).with_name("local_protocol.json")
DIGEST = "02c65bd5c3ec55766bfd99d95ac42d7eebce0e6e019aadc30b0f9bb0838b4657"


@dataclass(frozen=True)
class Hypothesis:
    net: F
    capacity: F
    correction: F
    offset: F

    @property
    def q2(self):
        return self.net + self.correction


@dataclass(frozen=True)
class Belief:
    tick: int
    energy: F
    previous: F
    weights: tuple[F, ...]


def thermometer(temperature, quantum):
    """Independent stochastic rounding. Outcomes are integer thermometer codes."""
    lower, remainder = divmod(temperature, quantum)
    upper_probability = remainder / quantum
    result = {lower: 1 - upper_probability}
    if remainder:
        result[lower + 1] = upper_probability
    return result


class Experiment:
    def __init__(self, *, anchor=None, target="Q2", model_offset=False):
        raw = PROTOCOL.read_bytes()
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError("the local protocol changed; version the experiment first")
        spec = json.loads(raw)
        self.dt = F(spec["tick_s"])
        self.initial = F(spec["initial_K"])
        self.quantum = F(spec["quantum_K"])
        self.span = F(spec["maximum_drop_K"])
        self.half_width = F(spec["target_half_width_W"])
        self.penalty = spec["failure_cost_ticks"]
        self.calendar = tuple(spec["observation_ticks"])
        self.powers = tuple(map(F, spec["menu_W"]))
        self.increase = F(spec["increase_per_tick_W"])
        self.decrease = F(spec["decrease_per_tick_W"])
        self.policies = spec["policies"]
        self.corrections = tuple(map(F, spec["stage_background_corrections_W"]))
        if target not in ("N", "Q2") or (
            anchor is not None and anchor not in self.corrections
        ):
            raise ValueError("unknown target or background anchor")
        self.target = target
        offsets = (F(-1, 200), F(0), F(1, 200)) if model_offset else (F(0),)
        self.worlds = tuple(
            Hypothesis(F(net), F(capacity), correction, offset)
            for net, capacity in spec["net_W_capacity_J_per_K"]
            for correction in self.corrections
            if anchor is None or anchor == correction
            for offset in offsets
        )
        self.start = Belief(0, F(0), F(0), (F(1, len(self.worlds)),) * len(self.worlds))
        self.targets = tuple(h.net if target == "N" else h.q2 for h in self.worlds)
        self.actions = {}
        # A cache belongs to one frozen experiment, including its anchor.
        self.cost = cache(self._cost)

    def interval(self, state):
        active = [q for q, w in zip(self.targets, state.weights, strict=True) if w]
        return min(active), max(active)

    def status(self, state):
        low, high = self.interval(state)
        if high - low <= 2 * self.half_width:
            return "sufficient"
        if state.tick >= self.calendar[-1]:
            return "censored"
        return "continue"

    def drop(self, world, tick, energy):
        return (world.net * tick * self.dt - energy) / world.capacity

    def menu(self, state):
        for power in self.powers:
            if not -self.decrease <= power - state.previous <= self.increase:
                continue
            energy = state.energy + power * self.dt
            if all(
                power <= h.net and self.drop(h, state.tick + 1, energy) <= self.span
                for h, weight in zip(self.worlds, state.weights, strict=True)
                if weight
            ):
                yield power

    def predict(self, state, power):
        """One update per scheduled conversion, including repeated numeric codes."""
        tick = state.tick + 1
        energy = state.energy + power * self.dt
        if tick not in self.calendar:
            return {None: (F(1), Belief(tick, energy, power, state.weights))}
        joint = {}
        for i, (world, weight) in enumerate(
            zip(self.worlds, state.weights, strict=True)
        ):
            if not weight:
                continue
            temperature = self.initial - self.drop(world, tick, energy)
            for code, likelihood in thermometer(
                temperature + world.offset, self.quantum
            ).items():
                joint.setdefault(code, [F(0)] * len(self.worlds))[i] = (
                    weight * likelihood
                )
        result = {}
        for code, masses in joint.items():
            probability = sum(masses)
            posterior = tuple(mass / probability for mass in masses)
            result[code] = probability, Belief(tick, energy, power, posterior)
        return result

    def _cost(self, state):
        """Expected ticks until decision plus a fixed penalty for missing the goal."""
        status = self.status(state)
        if status != "continue":
            return F(0) if status == "sufficient" else F(self.penalty)
        costs = {}
        for power in self.menu(state):
            costs[power] = 1 + sum(
                probability * self.cost(child)
                for probability, child in self.predict(state, power).values()
            )
        if not costs:
            raise ValueError("empty menu outside the frozen oracle domain")
        chosen = min(costs, key=lambda p: (costs[p], p))
        self.actions[state] = chosen, costs
        return costs[chosen]

    def choose(self, state, policy):
        if self.status(state) != "continue":
            raise ValueError("trial already ended")
        if policy == "adaptive":
            self.cost(state)
            return self.actions[state][0]
        if isinstance(policy, tuple):
            power = policy[state.tick]
        elif policy == "passive":
            power = self.powers[0]
        elif policy == "fixed":
            power = self.powers[1]
        elif policy == "ramp":
            power = max(self.menu(state))
        else:
            raise ValueError("unknown policy")
        if power not in self.menu(state):
            raise ValueError("infeasible comparator")
        return power


def evaluate(experiment, policy, *, sensor_offset=F(0), condition_offset=None):
    """Enumerate truth and all noise branches outside the planner, with no sampling."""
    success = elapsed = squared_error = energy = F(0)
    mass = false_success = incompatible = F(0)
    outcomes = []

    def advance(index, temperature, state, probability, history):
        nonlocal \
            success, \
            elapsed, \
            squared_error, \
            energy, \
            mass, \
            false_success, \
            incompatible
        world = experiment.worlds[index]
        status = experiment.status(state)
        if status != "continue":
            low, high = experiment.interval(state)
            truth = experiment.targets[index]
            if not sensor_offset and not low <= truth <= high:
                raise ArithmeticError(
                    "posterior support lost the generating hypothesis"
                )
            estimate = sum(
                w * q for w, q in zip(state.weights, experiment.targets, strict=True)
            )
            mass += probability
            success += probability * (status == "sufficient")
            if status == "sufficient" and not low <= truth <= high:
                false_success += probability
            elapsed += probability * state.tick
            squared_error += probability * (estimate - truth) ** 2
            energy += probability * state.energy
            outcomes.append(
                {
                    "hypothesis": index,
                    "probability": probability,
                    "trace": history,
                    "interval_W": [low, high],
                    "estimate_W": estimate,
                    "status": status,
                }
            )
            return
        power = experiment.choose(state, policy)
        # Truth evolves by the local energy increment. The filter uses the
        # cumulative heater ledger and the initial state for each hypothesis.
        new_temperature = (
            temperature
            + experiment.dt * (power + world.correction - world.q2) / world.capacity
        )
        tick = state.tick + 1
        if new_temperature != experiment.initial - experiment.drop(
            world, tick, state.energy + power * experiment.dt
        ):
            raise ArithmeticError("inconsistent signed storage")
        predictions = experiment.predict(state, power)
        readings = (
            thermometer(
                new_temperature + world.offset + sensor_offset, experiment.quantum
            )
            if tick in experiment.calendar
            else {None: F(1)}
        )
        for code, likelihood in readings.items():
            if code not in predictions:
                if not sensor_offset:
                    raise ArithmeticError("missing in-model branch")
                branch = probability * likelihood
                mass += branch
                incompatible += branch
                energy += branch * (state.energy + experiment.dt * power)
                elapsed += branch * tick
                outcomes.append(
                    {
                        "hypothesis": index,
                        "probability": branch,
                        "trace": history + [(tick, power, code)],
                        "status": "incompatible",
                    }
                )
                continue
            _, posterior = predictions[code]
            advance(
                index,
                new_temperature,
                posterior,
                probability * likelihood,
                history + [(tick, power, code)],
            )

    indices = [
        i
        for i, world in enumerate(experiment.worlds)
        if condition_offset is None or world.offset == condition_offset
    ]
    if not indices:
        raise ValueError("the requested offset has no prior support")
    for index in indices:
        advance(index, experiment.initial, experiment.start, F(1, len(indices)), [])
    if mass != 1:
        raise ArithmeticError("lost probability mass")
    risk = elapsed + experiment.penalty * (1 - success)
    if (
        not sensor_offset
        and condition_offset is None
        and policy == "adaptive"
        and risk != experiment.cost(experiment.start)
    ):
        raise ArithmeticError("forward enumeration disagrees with Bellman recursion")
    return {
        "declared_success": success,
        "false_success": false_success,
        "covered_success": success - false_success,
        "incompatible": incompatible,
        "censored": 1 - success - incompatible,
        "expected_decision_s": elapsed * experiment.dt,
        "mean_heater_J": energy,
        "mse_W2": None if incompatible else squared_error,
        "risk_ticks": None if sensor_offset else risk,
        "leaves": outcomes,
    }


def frontier(points):
    """Undominated pairs (mean time, success probability) for deterministic policies."""
    best = F(-1)
    result = []
    for time, success in sorted(set(points), key=lambda p: (p[0], -p[1])):
        if success > best:
            result.append((time, success))
            best = success
    return result


def feedback_frontier(experiment):
    """Combine possible continuations separately for every observed outcome."""

    @cache
    def solve(state):
        status = experiment.status(state)
        if status != "continue":
            return [(F(0), F(status == "sufficient"))]
        points = []
        for power in experiment.menu(state):
            options = [(experiment.dt, F(0))]
            for probability, child in experiment.predict(state, power).values():
                # Positive weights preserve dominance when adding later branches.
                options = frontier(
                    (t + probability * dt, s + probability * ds)
                    for t, s in options
                    for dt, ds in solve(child)
                )
            points.extend(options)
        return frontier(points)

    return solve(experiment.start)


def open_loop_comparison(experiment):
    """Optimize the whole power schedule before observing data, with identical stopping."""

    def programs(state):
        if state.tick == experiment.calendar[-1]:
            yield ()
            return
        for power in experiment.menu(state):
            child = Belief(
                state.tick + 1,
                state.energy + power * experiment.dt,
                power,
                state.weights,
            )
            for suffix in programs(child):
                yield (power, *suffix)

    best = None
    points = []
    for program in programs(experiment.start):
        row = evaluate(experiment, program)
        points.append((row["expected_decision_s"], row["covered_success"]))
        if best is None or row["risk_ticks"] < best["risk_ticks"]:
            best = {**row, "schedule_W": program}
    return {**best, "programs": len(points), "frontier_s_success": frontier(points)}


def decision_examples(experiment):
    """Export exact finite menu minima for all decision states searched."""
    experiment.cost(experiment.start)
    for chosen, costs in experiment.actions.values():
        menu = ", ".join(
            f"⟨{experiment.powers.index(p)}, ({risk.numerator} / {risk.denominator} : Rat)⟩"
            for p, risk in costs.items()
        )
        yield (
            f"example : AdaptiveOED.checkDecision [{menu}] "
            f"{experiment.powers.index(chosen)} = true := by decide +kernel"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lean", type=Path, help="write kernel-checkable minimum witnesses"
    )
    parser.add_argument(
        "--report", type=Path, help="write exact masses and all terminal traces"
    )
    args = parser.parse_args(argv)
    result = {"protocol_sha256": DIGEST, "origin": "test_only", "runs": {}}
    examples = set()
    for label, experiment in [
        ("unanchored_Q2", Experiment()),
        ("unanchored_N", Experiment(target="N")),
        ("anchored_Q2", Experiment(anchor=F(1, 20))),
    ]:
        for policy in experiment.policies:
            row = evaluate(experiment, policy)
            result["runs"][f"{label}/{policy}"] = row
            print(
                label,
                policy,
                "success",
                row["covered_success"],
                "mean decision s",
                row["expected_decision_s"],
                "MSE W²",
                row["mse_W2"],
            )
        examples.update(decision_examples(experiment))
    anchored = Experiment(anchor=F(1, 20))
    best = open_loop_comparison(anchored)
    result["best_preplanned_anchored_Q2"] = best
    result["feedback_frontier_s_success"] = feedback_frontier(anchored)
    print(
        "best preplanned",
        best["programs"],
        "schedules, success",
        best["covered_success"],
        "mean decision s",
        best["expected_decision_s"],
    )
    stress = evaluate(anchored, "adaptive", sensor_offset=F(1, 200))
    result["exploratory_anchored_Q2_offset_5mK"] = stress
    print(
        "offset +5 mK, covered",
        stress["covered_success"],
        "false success",
        stress["false_success"],
        "incompatible",
        stress["incompatible"],
    )
    expanded = Experiment(anchor=F(1, 20), model_offset=True)
    result["exploratory_offset_prior"] = evaluate(expanded, "adaptive")
    matched = evaluate(expanded, "adaptive", condition_offset=F(1, 200))
    result["exploratory_offset_prior_true_plus_5mK"] = matched
    print(
        "offset in prior, true +5 mK, covered",
        matched["covered_success"],
        "false success",
        matched["false_success"],
        "incompatible",
        matched["incompatible"],
    )
    examples.update(decision_examples(expanded))
    if args.report:
        args.report.write_text(json.dumps(result, default=str, indent=2) + "\n")
    if args.lean:
        args.lean.write_text(
            "import DecisionCheck\n\n" + "\n".join(sorted(examples)) + "\n"
        )


if __name__ == "__main__":
    main()
