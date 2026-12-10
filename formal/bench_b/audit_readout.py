"""Replay the frozen Bench B window arithmetic and emit Lean certificates."""

import argparse
import gzip
import hashlib
import json
import sys
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "bench_a"))
from check_rounding import (
    Trace,
    append_decodings,
    append_operations,
    bits,
    decode_lemma,
    decoded,
    floats,
    real,
)

MANIFEST_SHA = "3144fb11c9ce49bea2ca8fa9d63e72a41b40519c9e3ec3479b11a918a914e109"
READOUT_SHA = "a346570c0335a1fb64c12b6422b0162cb73156fba8ee7561b2d56a91cda94ad3"
READOUT = HERE / "readout-v1.json.gz"
NAMES = (
    "length_s",
    "e_h_j",
    "e_h_ode_j",
    "e_b_object_j",
    "delta_h_object_j",
    "e_qc_j",
    "qc_w",
    "object_residual_w",
)
KNOTS = (0, 12, 58, 165, 245, 275, 450)
POWER = (0, 9, 1, 5, 4, 0, 0)
TOTAL_MASS_KG = 0.972
MASS_FRACTIONS = (0.22, 0.48, 0.30)
# Numbers are atto-watts. Fix the acceptance limits separately from the reported maxima.
LIMITS = {
    "residual_arithmetic_W": 63000,
    "contact_arithmetic_W": 38000,
    "stored_state_defect_W": 10840000,
    "object_residual_W": 10820000,
}


def pinned(data, sha):
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"input does not match pinned SHA-256 {sha}")
    return data


def read_manifest():
    manifest = json.loads(pinned((HERE / "inputs.json").read_bytes(), MANIFEST_SHA))
    for path, digest in manifest["source_sha256"].items():
        pinned((ROOT / path).read_bytes(), digest)
    return manifest


def load_readout(path=READOUT):
    return json.loads(pinned(gzip.decompress(path.read_bytes()), READOUT_SHA))


def heater_energy(a, b, trace):
    # Each min and max selects a finite operand before the subtraction.
    # Values in the dot are small integers, so its reassociation cannot round.
    knots = (float("-inf"), *KNOTS[1:], float("inf"))
    total = 0.0
    for (left, right), power in zip(pairwise(knots), POWER, strict=True):
        span = max(0.0, trace.record("sub", min(b, float(right)), max(a, float(left))))
        product = trace.record("mul", span, float(power))
        total = trace.record("add", total, product)
    return total


def replay_window(a, b, left, right, changes, window):
    length, heater, heater_ode, background, delta_h, contact, qc, residual = window
    trace = Trace()
    trace.record("sub", b, a, length)
    if bits(heater_energy(a, b, trace)) != bits(heater):
        raise ValueError("held heater integral differs from window_balance")
    for stop, start, saved in zip(
        right, left, (*changes, heater_ode, background, contact), strict=True
    ):
        trace.record("sub", stop, start, saved)
    # The eager CPU reduction of the three object terms is left-associated.
    first_two = trace.record("add", changes[0], changes[1])
    trace.record("add", first_two, changes[2], delta_h)
    numerator = trace.record("sub", trace.record("add", heater, background), delta_h)
    numerator = trace.record("sub", numerator, contact)
    trace.record("div", numerator, length, residual)
    trace.record("div", contact, length, qc)

    duration = Fraction(b) - Fraction(a)
    heat = sum(
        p * max(0, min(int(b), hi) - max(int(a), lo))
        for (lo, hi), p in zip(pairwise(KNOTS), POWER[:-1], strict=True)
    )
    if heater != heat or Fraction(length) != duration:
        raise ValueError("window duration or heating was not exact")
    stored = [
        Fraction(stop) - Fraction(start)
        for stop, start in zip(right, left, strict=True)
    ]
    defect = Fraction(heat) + stored[4] - sum(stored[:3]) - stored[5]
    return {
        "window_s": [int(a), int(b)],
        "stored_state_defect_W": defect / duration,
        "object_residual_W": Fraction(residual),
        "contact_W": Fraction(qc),
        "residual_arithmetic_W": Fraction(residual) - defect / duration,
        "contact_arithmetic_W": Fraction(qc) - stored[5] / duration,
    }, trace.steps


def audit(ledger):
    times = floats(ledger["times_s"])
    states = [floats(row) for row in ledger["states_j"]]
    temps = [floats(row) for row in ledger["temperatures_k"]]
    windows = list(map(floats, ledger["windows_s"]))
    if (
        ledger["schema"] != "bench-b-readout-v1"
        or times != tuple(range(451))
        or len(states) != len(times)
        or any(len(row) != 6 for row in states)
        or len(temps) != len(times)
        or any(len(row) != 4 or row[-1] != 4 for row in temps)
        or len(windows) != 234
        or len(set(windows)) != len(windows)
    ):
        raise ValueError("unexpected Bench B window or state support")
    standard = {(a, a + d) for d in (6, 12, 24) for a in range(0, 451 - d, 6)}
    crossings = {
        (t - d // 2, t + d // 2)
        for t in KNOTS[1:-1]
        for d in (6, 12, 24)
        if 0 <= t - d // 2 < t + d // 2 <= 450
    }
    if windows != sorted(standard | crossings) + [(0, 450)]:
        raise ValueError("window support differs from the original fixture")
    outputs = zip(*(floats(ledger[k]) for k in NAMES), strict=True)
    rows, steps = [], []
    for (a, b), (i, j), changes, window in zip(
        windows, ledger["endpoint_indices"], ledger["delta_h_j"], outputs, strict=True
    ):
        if (i, j) != (a, b) or type(i) is not int or type(j) is not int:
            raise ValueError("saved endpoint index differs from window")
        row, group = replay_window(a, b, states[i], states[j], floats(changes), window)
        for key, limit in LIMITS.items():
            if abs(row[key]) > Fraction(limit, 10**18):
                raise ValueError(f"bound exceeded: {key} at {a}, {b}")
        rows.append(row)
        steps.append(group)
    return rows, steps, states


def lean_certificate(windows, steps, states):
    lines = [
        "import BenchBResidual",
        "",
        "set_option exponentiation.threshold 2100",
        "namespace CVTL.BenchBRounding",
        "open BenchABinary64 CVTL.BenchBResidual",
        "",
    ]
    ends = sorted({t for row in windows for t in row["window_s"]})
    used = {t: (*states[t][:3], *states[t][4:]) for t in ends}
    values = {value for state in used.values() for value in state}
    for row in windows:
        values.update((row["object_residual_W"], row["contact_W"]))
    append_decodings(lines, values)
    for t, state in used.items():
        fields = ", ".join(map(decoded, state))
        lines.append(f"noncomputable def s{t} : Saved := ⟨{fields}⟩")
    lines.append("")

    for row, group in zip(windows, steps, strict=True):
        a, b = row["window_s"]
        name = f"w{a}_{b}"
        append_operations(lines, name, group)
        numerator = f"(savedNumerator {a} {b} s{a} s{b}) / ({b} - {a})"
        target = f"(s{b}.contact - s{a}.contact) / ({b} - {a})"
        report = decoded(row["object_residual_W"])
        qc = decoded(row["contact_W"])
        state_lemmas = ", ".join(sorted(set(map(decode_lemma, (*used[a], *used[b])))))
        unfold = f"savedNumerator, heldEnergy, overlap, s{a}, s{b}, min_def, max_def, {state_lemmas}"
        lines.extend(
            [
                f"theorem {name}_defect : {numerator} = {real(row['stored_state_defect_W'])} := by",
                f"  norm_num [{unfold}]",
                f"theorem {name}_arithmetic :",
                f"    |{report} - {numerator}| ≤ ({LIMITS['residual_arithmetic_W']} : ℝ) / 10^18 := by",
                f"  rw [{name}_defect]",
                f"  norm_num [{decode_lemma(row['object_residual_W'])}]",
                f"theorem {name}_contact_arithmetic :",
                f"    |{qc} - {target}| ≤ ({LIMITS['contact_arithmetic_W']} : ℝ) / 10^18 := by",
                f"  norm_num [s{a}, s{b}, {state_lemmas}, {decode_lemma(row['contact_W'])}]",
                f"theorem {name}_state_bound : |{numerator}| ≤ ({LIMITS['stored_state_defect_W']} : ℝ) / 10^18 := by",
                f"  rw [{name}_defect]",
                "  norm_num",
                f"theorem {name}_reported_bound : |{report}| ≤ ({LIMITS['object_residual_W']} : ℝ) / 10^18 := by",
                f"  norm_num [{decode_lemma(row['object_residual_W'])}]",
                "",
            ]
        )
    return "\n".join([*lines, "end CVTL.BenchBRounding", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path)
    args = parser.parse_args()
    read_manifest()
    windows, steps, states = audit(load_readout())
    maxima = {}
    for key in LIMITS:
        row = max(windows, key=lambda r: abs(r[key]))
        maxima[key] = {"window_s": row["window_s"], "abs": abs(row[key])}
    report = {
        "readout_payload_sha256": READOUT_SHA,
        "rounded_operations": sum(map(len, steps)),
        "maxima": maxima,
        "windows": windows,
    }
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    if args.lean:
        args.lean.write_text(lean_certificate(windows, steps, states))


if __name__ == "__main__":
    main()
