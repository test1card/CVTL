"""Enclose each frozen Bench A window with exact rational arithmetic."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ATTO = 10**18
GATE_W = Fraction(1, 10**6)


def binary64(text):
    return Fraction.from_float(float.fromhex(text))


@dataclass(frozen=True)
class Interval:
    lo: Fraction
    hi: Fraction

    @classmethod
    def point(cls, value):
        return cls(value, value)

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        corners = [x * y for x in (self.lo, self.hi) for y in (other.lo, other.hi)]
        return Interval(min(corners), max(corners))

    def error_bound(self, value):
        return max(abs(value - self.lo), abs(value - self.hi))


def decay(x):
    if not 0 <= x < 2:
        raise ValueError("Taylor enclosure requires 0 <= x < 2")
    term = total = Fraction(1)
    for k in range(1, 25):
        term *= -x / k
        total += term
    return Interval(total + term * (-x / 25), total)


def cumulative(time, conductance, background):
    capacity, bath = 10, 15
    temperature = Interval.point(22)
    heater_energy = Fraction(0)
    contact_energy = Interval.point(0)
    for a, b, power in [(0, 11, 0), (11, 29, 2), (29, 48, 0)]:
        dt = max(0, min(b, time) - a)
        if dt == 0:
            continue
        equilibrium = Interval.point(bath + (power + background) / conductance)
        factor = decay(conductance * dt / capacity)
        difference = temperature - equilibrium
        # Integrate G*(T(s)-bath) on this constant-power segment.
        contact_energy += Interval.point((power + background) * dt) + Interval.point(
            capacity
        ) * difference * (Interval.point(1) - factor)
        temperature = equilibrium + difference * factor
        heater_energy += power * dt
    return Interval.point(capacity) * temperature, heater_energy, contact_energy


def ceil_atto(value):
    return -((-value.numerator * ATTO) // value.denominator)


def certify(rows, conductance, background):
    lengths = (6, 12, 24)
    expected = {(a, a + length) for length in lengths for a in range(0, 49 - length, 6)}
    expected.update(
        (jump - length // 2, jump + length // 2)
        for jump in (11, 29)
        for length in lengths
        if 0 <= jump - length // 2 < jump + length // 2 <= 48
    )
    expected.add((0, 48))
    if len(rows) != len(expected) or {(r[0], r[1]) for r in rows} != expected:
        raise ValueError("missing, duplicate or unexpected Bench A windows")
    ends = {
        t: cumulative(t, conductance, background)
        for t in {x for edge in expected for x in edge}
    }
    report = []
    for a, b, length, heater, bg, delta_h, contact, numerator, residual in rows:
        if length != b - a or length <= 0:
            raise ValueError(f"invalid duration for window [{a}, {b}]")
        h_a, heater_a, contact_a = ends[a]
        h_b, heater_b, contact_b = ends[b]
        energy_errors = [
            abs(heater - (heater_b - heater_a)),
            abs(bg - background * length),
            (h_b - h_a).error_bound(delta_h),
            (contact_b - contact_a).error_bound(contact),
            abs(numerator - (heater + bg - delta_h - contact)),
        ]
        energy_bounds = [ceil_atto(error) for error in energy_errors]
        division_bound = ceil_atto(abs(residual - numerator / length))
        bound_w = (sum(energy_bounds) / length + division_bound) / ATTO
        if not abs(residual) <= bound_w <= GATE_W:
            raise ValueError(
                f"absolute residual or error budget exceeds its bound on [{a}, {b}]"
            )
        report.append(
            {
                "window_s": [int(a), int(b)],
                "energy_bounds_aJ": energy_bounds,
                "division_bound_aW": division_bound,
                "bound_aW": ceil_atto(bound_w),
                "observed_residual_W_hex": float(residual).hex(),
            }
        )
    return report


def decode_inputs(raw):
    data = json.loads(raw)
    if data["columns"] != [
        "a",
        "b",
        "L",
        "heater",
        "background",
        "deltaH",
        "contact",
        "numerator",
        "residual",
    ]:
        raise ValueError("invalid or reordered Bench A columns")
    mass, conductance, conductivity_scale, background = map(
        binary64, data["parameters"]
    )
    if (mass, conductance, conductivity_scale, background) != (
        1,
        Fraction.from_float(0.6),
        1,
        Fraction.from_float(0.2),
    ):
        raise ValueError("unexpected physical parameters")
    return [list(map(binary64, row)) for row in data["rows"]], conductance, background


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="binary64 JSON produced by freeze.py")
    parser.add_argument(
        "output", type=Path, help="path for the per-window certificates"
    )
    args = parser.parse_args()
    raw = args.inputs.read_bytes()
    windows = certify(*decode_inputs(raw))
    report = {
        "inputs_sha256": hashlib.sha256(raw).hexdigest(),
        "energy_columns": ["heater", "background", "deltaH", "contact", "numerator"],
        "windows": windows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    worst = max(windows, key=lambda row: row["bound_aW"])
    print(
        f"{len(windows)} windows verified. Maximum bound {worst['bound_aW']} aW on {worst['window_s']} s."
    )


if __name__ == "__main__":
    main()
