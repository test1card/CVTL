"""Replay the frozen Bench A readout and generate exact Lean checks."""

import argparse
import hashlib
import json
import math
import operator
import struct
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path

from check import ceil_atto, decode_inputs
from freeze_grid import LEDGER_SOURCES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WINDOW_SHA = "50487c9ebe1522b10d3f4f0677ee7671f40b182095036e9961491d09e61f1a41"
GRID_SHA = "fdd81376ff98b764b3a6acb9d101dd2bd5f89bf9b27d56a6ad9dcd2207fb9a19"
OPS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, sha256):
    raw = path.read_bytes()
    if digest(raw) != sha256:
        raise ValueError(f"{path.name}: unexpected frozen bytes")
    return raw


def bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def floats(row):
    numbers = tuple(map(float.fromhex, row))
    if not all(map(math.isfinite, numbers)):
        raise ValueError("the ledger requires finite binary64")
    return numbers


def load(ledger_path, directory=HERE):
    windows_raw = pinned(directory / "window-inputs.json", WINDOW_SHA)
    grid = json.loads(pinned(directory / "grid.json", GRID_SHA))
    ledger_bytes = ledger_path.read_bytes()
    ledger = json.loads(ledger_bytes)
    if (
        ledger["window_archive_sha256"] != WINDOW_SHA
        or ledger["grid_sha256"] != GRID_SHA
        or ledger["columns"] != ["t_s", "H_object_J", "E_background_J", "E_contact_J"]
        or floats(ledger["heater_times_s"]) != (0, 11, 29, 48)
        or floats(ledger["heater_levels_W"]) != (0, 2, 0, 0)
    ):
        raise ValueError("unexpected ledger binding or Bench A profile")
    checksums = {s: digest((ROOT / s).read_bytes()) for s in LEDGER_SOURCES}
    if ledger["source_sha256"] != checksums:
        raise ValueError("state ledger and current production sources differ")
    decode_inputs(windows_raw)
    return json.loads(windows_raw)["rows"], grid, ledger, digest(ledger_bytes)


class Trace:
    def __init__(self):
        self.steps = []

    def record(self, op, left, right, expected=None):
        # Python proposes a finite candidate. The generated Lean proof checks
        # the midpoint and parity inequalities independently of this conversion.
        exact = OPS[op](F(left), F(right))
        value = float(exact)
        if expected is not None and bits(value) != bits(expected):
            raise ValueError(
                f"{op}: {left.hex()}, {right.hex()} do not give {expected.hex()}"
            )
        self.steps.append((op, bits(left), bits(right), bits(value)))
        return value


def trace_held_energy(a, b, times, levels, trace):
    # The source min/max select finite ends before subtraction, despite the
    # infinite outer knots. Replay the eager CPU dot in left-associated order.
    knots = (float("-inf"), *times[1:], float("inf"))
    total = 0.0
    for (left, right), power in zip(pairwise(knots), levels, strict=True):
        span = max(0.0, trace.record("sub", min(b, float(right)), max(a, float(left))))
        total = trace.record("add", total, trace.record("mul", span, float(power)))
    return total


def window(row, grid_row, states):
    a, b, length, heater, bg, delta, contact, numerator, residual = floats(row)
    ga, gb, qc = floats(grid_row)
    if (
        not (a, b) == (ga, gb)
        or not a.is_integer()
        or not b.is_integer()
        or not 0 <= a < b <= 48
    ):
        raise ValueError("mismatched window support")
    left, right = states[int(a)], states[int(b)]
    trace = Trace()
    trace.record("sub", b, a, length)
    supplied = trace_held_energy(a, b, (0, 11, 29, 48), (0, 2, 0, 0), trace)
    if bits(supplied) != bits(heater):
        raise ValueError("held heater integral differs from the returned value")
    for stop, start, saved in zip(right, left, (delta, bg, contact), strict=True):
        trace.record("sub", stop, start, saved)
    n1 = trace.record("add", heater, bg)
    n2 = trace.record("sub", n1, delta)
    trace.record("sub", n2, contact, numerator)
    trace.record("div", numerator, length, residual)
    trace.record("div", contact, length, qc)

    d_h, d_b, d_c = [F(y) - F(x) for x, y in zip(left, right, strict=True)]
    exact_duration = F(b) - F(a)
    exact_heater = 2 * max(F(0), min(F(b), 29) - max(F(a), 11))
    if F(supplied) != exact_heater or F(length) != exact_duration:
        raise ValueError("duration and pulse integration must be exact")
    defect = exact_heater + d_b - d_h - d_c
    report = {
        "window_s": [int(a), int(b)],
        "stored_state_defect_J": defect,
        "stored_state_defect_W": defect / exact_duration,
        "object_residual_W": F(residual),
        "contact_W": F(qc),
        "residual_arithmetic_W": F(residual) - defect / exact_duration,
        "contact_arithmetic_W": F(qc) - d_c / exact_duration,
    }
    return report, trace.steps


def audit(rows, grid, ledger):
    states = {}
    inversion = []
    inversion_steps = []
    for i, (state_row, temp_row) in enumerate(
        zip(ledger["states"], grid["temperatures"], strict=True)
    ):
        t, h, eb, ec = floats(state_row)
        t2, temperature, stage = floats(temp_row)
        if t != i or t2 != t or not 40 < h < 3000 or stage != 15:
            raise ValueError("unexpected grid or inverse enthalpy branch")
        states[i] = (h, eb, ec)
        if i == 0:
            if temperature != 22 or h != 220:
                raise ValueError("unexpected prescribed initial temperature")
            continue
        trace = Trace()
        trace.record("div", h, 10.0, temperature)
        inversion_steps.extend(trace.steps)
        inversion.append((i, F(temperature), F(h), F(temperature) - F(h) / 10))
    if len(states) != 49 or len(rows) != 26:
        raise ValueError("incomplete Bench A grid or windows")
    windows, steps = zip(
        *(
            window(row, grid_row, states)
            for row, grid_row in zip(rows, grid["windows"], strict=True)
        ),
        strict=True,
    )
    return windows, steps, states, inversion, inversion_steps


def real(value):
    v = F(value)
    return f"((({v.numerator} : Int) : ℝ) / (({v.denominator} : Nat) : ℝ))"


def word(value):
    return f"0x{bits(float(value)):016x}"


def decoded(value):
    return f"(decodedValue {word(value)})"


def decode_lemma(value):
    return f"d_{word(value)}"


def append_operations(lines, name, group):
    lines.extend(
        [
            f"def {name} : List (Op × Nat × Nat × Nat) := [",
            ",\n".join(
                f"  (.{op}, 0x{a:016x}, 0x{b:016x}, 0x{c:016x})"
                for op, a, b, c in group
            ),
            "]",
            f"theorem {name}_checked :",
            f"    {name}.all (fun (op, a, b, c) => opOK op a b c) = true := by decide",
            "",
        ]
    )


def append_decodings(lines, values):
    for value in sorted(set(map(F, values))):
        lines.extend(
            [
                f"theorem {decode_lemma(value)} : {decoded(value)} = {real(value)} :=",
                (
                    f"  decodeSound (word := {word(value)}) (n := {value.numerator}) "
                    f"(d := {value.denominator}) (by decide) (by decide)"
                ),
            ]
        )
    lines.append("")


def lean_certificate(windows, steps, states, inversion, inverse_steps):
    lines = [
        "import BenchABinary64",
        "import BenchAResidual",
        "",
        "set_option exponentiation.threshold 2100",
        "namespace CVTL.BenchARounding",
        "open BenchABinary64 CVTL.BenchAResidual",
        "",
    ]

    ends = sorted({t for row in windows for t in row["window_s"]})
    values = {F(value) for t in ends for value in states[t]}
    for row in windows:
        values.update((row["object_residual_W"], row["contact_W"]))
    for _, observed, h, _ in inversion:
        values.update((observed, h))
    append_decodings(lines, values)

    for t in ends:
        h, b, c = map(decoded, states[t])
        lines.append(f"noncomputable def s{t} : Saved := ⟨{h}, {b}, {c}⟩")
    lines.append("")
    for row, group in zip(windows, steps, strict=True):
        a, b = row["window_s"]
        name = f"w{a}_{b}"
        append_operations(lines, name, group)
        numerator = f"(savedNumerator {a} {b} s{a} s{b})"
        report = decoded(row["object_residual_W"])
        qc = decoded(row["contact_W"])
        state_lemmas = ", ".join(
            sorted(set(map(decode_lemma, (*states[a], *states[b]))))
        )
        unfold = (
            f"savedNumerator, heldEnergy, s{a}, s{b}, min_def, max_def, {state_lemmas}"
        )
        lines.extend(
            [
                f"theorem {name}_arithmetic :",
                f"    |{report} - {numerator} / ({b} - {a})| ≤ (149 : ℝ) / 10^18 := by",
                f"  norm_num [{unfold}, {decode_lemma(row['object_residual_W'])}]",
                f"theorem {name}_contact_arithmetic :",
                f"    |{qc} - (s{b}.contact - s{a}.contact) / ({b} - {a})| ≤ (149 : ℝ) / 10^18 := by",
                f"  norm_num [s{a}, s{b}, {state_lemmas}, {decode_lemma(row['contact_W'])}]",
                f"theorem {name}_defect :",
                f"    {numerator} = {real(row['stored_state_defect_J'])} := by",
                f"  norm_num [{unfold}]",
                f"theorem {name}_state_bound :",
                f"    |{numerator} / ({b} - {a})| ≤ (14507 : ℝ) / 10^18 := by",
                f"  rw [{name}_defect]",
                "  norm_num",
                f"theorem {name}_reported_bound : |{report}| ≤ (15 : ℝ) / 10^15 := by",
                f"  have bound := abs_sub_abs_le_abs_sub {report} ({numerator} / ({b} - {a}))",
                f"  linarith [{name}_arithmetic, {name}_state_bound]",
                "",
            ]
        )
    for i, (t, observed, h, _) in enumerate(inversion):
        append_operations(lines, f"t{t}", [inverse_steps[i]])
        lines.extend(
            [
                f"theorem t{t}_error : |{decoded(observed)} - {decoded(h)} / 10| ≤ (1422 : ℝ) / 10^18 := by",
                f"  norm_num [{decode_lemma(observed)}, {decode_lemma(h)}]",
                "",
            ]
        )
    lines.append("end CVTL.BenchARounding")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path)
    parser.add_argument("--ledger", type=Path, default=HERE / "state-inputs.json")
    args = parser.parse_args()
    rows, grid, ledger, ledger_hash = load(args.ledger)
    windows, steps, states, inversion, inverse_steps = audit(rows, grid, ledger)
    keys = [key for key in windows[0] if key != "window_s"]
    maxima = {}
    for key in keys:
        row = max(windows, key=lambda r: abs(r[key]))
        maxima[key] = {"window_s": row["window_s"], "abs": abs(row[key])}
    report = {
        "ledger_sha256": ledger_hash,
        "rounded_operations": sum(map(len, steps)) + len(inverse_steps),
        "windows": windows,
        "maxima": maxima,
        "inverse_max_error_aK": ceil_atto(max(abs(row[3]) for row in inversion)),
    }
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    if args.lean is not None:
        args.lean.write_text(
            lean_certificate(windows, steps, states, inversion, inverse_steps)
        )


if __name__ == "__main__":
    main()
