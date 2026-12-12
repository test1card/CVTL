"""Verify the frozen coupled Bench C window arithmetic in rational arithmetic and Lean."""

import argparse
import json
import struct
import sys
from collections import Counter
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path

from audit_balance import (
    HERE,
    MANIFEST,
    RAW_SHA,
    RETURNED_SHA,
    ROOT,
    digest,
    read,
    require,
)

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
    trace_held_energy,
)

MANIFEST_SHA = "1e7d34ea99993e27bf555472e5c925ff8e691d6e3002d878289777f0b4890df0"
READOUT = HERE / "readout-v1.json"
FIELDS = (
    "length_s",
    "e_h_j",
    "e_h_ode_j",
    "e_b_object_j",
    "delta_h_object_j",
    "e_qc_j",
    "qc_w",
    "object_residual_w",
    "delta_h2_j",
    "e_b2_j",
    "e_q2_j",
    "n_w",
    "q2_w",
    "total_residual_w",
)
METRICS = ("qc", "qcMinusBackground", "net", "q2", "objectResidual", "totalResidual")
KNOTS = (0, 12, 30, 54)
POWER = (0.2, 6.2, 0, 0)
# Acceptance limits in atto-watts, with the heater-only limit in atto-joules.
LIMITS = dict(zip(METRICS, (426, 667, 630, 297, 889, 824), strict=True))
EXACT_RESIDUAL_LIMITS = {"objectResidual": 9576, "totalResidual": 26794}
RETURNED_RESIDUAL_LIMITS = {"objectResidual": 9622, "totalResidual": 26650}
HEATER_LIMIT = 11000


def read_manifest():
    frozen = read(MANIFEST, MANIFEST_SHA)
    for source, expected in frozen["source_sha256"].items():
        require(
            digest((ROOT / source).read_bytes()) == expected,
            f"source hash differs: {source}",
        )
    return frozen


def decode_inputs(ledger, frozen):
    require(
        ledger["schema_version"] == 1
        and ledger["candidate_sha256"] == frozen["candidate_sha256"]
        and ledger["returned_sha256"] == RETURNED_SHA,
        "readout provenance differs from the original candidate",
    )
    times = floats(ledger["times_s"])
    states = [floats(row) for row in ledger["states_j"]]
    temps = [floats(row) for row in ledger["temperatures_k"]]
    windows = list(map(floats, ledger["window_s"]))
    require(
        times == tuple(range(55))
        and len(states) == len(times) == len(temps)
        and all(len(row) == 9 for row in states)
        and all(len(row) == 4 for row in temps),
        "state or temperature grid differs",
    )
    require(
        len(windows) == len(set(windows)) == 26
        and all(
            a.is_integer() and b.is_integer() and 0 <= a < b <= 54 for a, b in windows
        )
        and Counter(b - a for a, b in windows) == {6: 11, 12: 8, 24: 6, 54: 1},
        "window support differs",
    )
    fields = ledger["balance_fields"]
    require(
        set(fields) == set(FIELDS) and all(len(fields[k]) == 26 for k in FIELDS),
        "balance fields",
    )
    values = {k: floats(fields[k]) for k in FIELDS}
    values["qc_minus_background_w"] = floats(ledger["qc_minus_background_w"])
    powers = zip(
        *(values[k] for k in ("qc_w", "qc_minus_background_w", "n_w", "q2_w")),
        strict=True,
    )
    block = [
        *times,
        *(x for row in temps for x in row),
        *(x for row in windows for x in row),
        *(x for row in powers for x in row),
    ]
    require(
        digest(struct.pack(f"<{len(block)}d", *block)) == frozen["candidate_sha256"],
        "candidate outputs differ from the original published bits",
    )
    original_returned = {
        "source_sha256": frozen["source_sha256"],
        "backend": frozen["backend"],
        "versions": frozen["versions"],
        "candidate_sha256": frozen["candidate_sha256"],
        "window_s": windows,
        "balance_fields": {k: fields[k] for k in FIELDS},
    }
    require(
        digest(
            (json.dumps(original_returned, indent=2, allow_nan=False) + "\n").encode()
        )
        == RETURNED_SHA,
        "original returned window fields differ",
    )
    return states, windows, values


def rounded_window(a, b, left, right, row):
    trace = Trace()
    length = trace.record("sub", b, a, row["length_s"])
    heater = trace_held_energy(a, b, KNOTS, POWER, trace)
    require(
        bits(heater) == bits(row["e_h_j"]),
        "held heater differs",
    )
    h0, h1, h2 = [trace.record("sub", right[i], left[i]) for i in range(3)]
    cold, _, bg, contact, bg2, q2 = [
        trace.record("sub", stop, start, row[name])
        for stop, start, name in zip(
            right[3:],
            left[3:],
            ("delta_h2_j", "e_h_ode_j", "e_b_object_j", "e_qc_j", "e_b2_j", "e_q2_j"),
            strict=True,
        )
    ]
    first_two = trace.record("add", h0, h1)
    obj = trace.record("add", first_two, h2, row["delta_h_object_j"])
    qc = trace.record("div", contact, length, row["qc_w"])
    mean_bg = trace.record("div", bg, length)
    trace.record("sub", qc, mean_bg, row["qc_minus_background_w"])
    net = trace.record("sub", trace.record("sub", heater, obj), cold)
    trace.record("div", net, length, row["n_w"])
    trace.record("div", q2, length, row["q2_w"])
    common = trace.record("add", heater, bg)
    object_res = trace.record("sub", trace.record("sub", common, obj), contact)
    trace.record("div", object_res, length, row["object_residual_w"])
    both_bg = trace.record("add", common, bg2)
    total = trace.record(
        "sub", trace.record("sub", trace.record("sub", both_bg, q2), obj), cold
    )
    trace.record("div", total, length, row["total_residual_w"])
    return trace.steps


def exact_window(a, b, left, right):
    h0, h1, h2, cold, _, bg, contact, bg2, q2 = (
        F(y) - F(x) for x, y in zip(left, right, strict=True)
    )
    heater = sum(
        F(p) * max(0, min(b, hi) - max(a, lo))
        for (lo, hi), p in zip(pairwise(KNOTS), POWER[:-1], strict=True)
    )
    obj = h0 + h1 + h2
    numerators = (
        contact,
        contact - bg,
        heater - obj - cold,
        q2,
        heater + bg - obj - contact,
        heater + bg + bg2 - q2 - obj - cold,
    )
    return dict(
        zip(METRICS, (value / (b - a) for value in numerators), strict=True)
    ), heater


def check_limits(values, limits, a, b):
    for name, limit in limits.items():
        require(
            abs(values[name]) <= F(limit, 10**18), f"{name} exceeds bound on [{a},{b}]"
        )


def audit(ledger, frozen):
    states, windows, values = decode_inputs(ledger, frozen)
    rows, steps = [], []
    for i, (start, stop) in enumerate(windows):
        a, b = int(start), int(stop)
        row = {k: arr[i] for k, arr in values.items()}
        steps.append(rounded_window(start, stop, states[a], states[b], row))
        exact, heat = exact_window(a, b, states[a], states[b])
        results = {
            name: F(row[key])
            for name, key in zip(
                METRICS,
                (
                    "qc_w",
                    "qc_minus_background_w",
                    "n_w",
                    "q2_w",
                    "object_residual_w",
                    "total_residual_w",
                ),
                strict=True,
            )
        }
        error = {name: results[name] - exact[name] for name in METRICS}
        heating = F(row["e_h_j"])
        check_limits(error, LIMITS, a, b)
        check_limits(exact, EXACT_RESIDUAL_LIMITS, a, b)
        check_limits(results, RETURNED_RESIDUAL_LIMITS, a, b)
        require(
            abs(heating - heat) <= F(HEATER_LIMIT, 10**18),
            f"heater error bound on [{a},{b}]",
        )
        rows.append(
            {
                "window_s": [a, b],
                "exact_W": exact,
                "returned_W": results,
                "arithmetic_W": error,
                "returned_heater_J": heating,
                "exact_heater_J": heat,
                "heater_arithmetic_J": heating - heat,
            }
        )
    return rows, steps, states


def lean_certificate(windows, steps, states):
    lines = [
        "import BenchCCoupled",
        "",
        "set_option exponentiation.threshold 2100",
        "namespace CVTL.BenchCRounding",
        "open BenchABinary64 CVTL.BenchCCoupled",
        "",
    ]
    ends = sorted({t for row in windows for t in row["window_s"]})
    used = {t: (*states[t][:4], *states[t][5:]) for t in ends}
    values = {value for state in used.values() for value in state}
    for row in windows:
        values.update(row["returned_W"].values())
        values.add(row["returned_heater_J"])
    append_decodings(lines, values)
    for t, (h0, h1, h2, cold, bg, q, bg2, q2) in used.items():
        obj = ", ".join(map(decoded, (h0, h1, h2, bg, q)))
        stage = ", ".join(map(decoded, (cold, bg2, q2)))
        lines.append(f"noncomputable def s{t} : Saved := ⟨⟨{obj}⟩, {stage}⟩")
    lines.append("")
    for row, group in zip(windows, steps, strict=True):
        a, b = row["window_s"]
        name = f"w{a}_{b}"
        append_operations(lines, name, group)
        source = f"(readout {a} {b} s{a} s{b})"
        state_lemmas = ", ".join(sorted(set(map(decode_lemma, (*used[a], *used[b])))))
        unfold = (
            f"readout, deltaObject, heldEnergy, BenchBResidual.overlap, low, high, "
            f"s{a}, s{b}, min_def, max_def, {state_lemmas}"
        )
        for key in METRICS:
            target = row["returned_W"][key]
            exact = real(row["exact_W"][key])
            lines.extend(
                [
                    f"theorem {name}_{key}_exact : {source}.{key} = {exact} := by",
                    f"  norm_num [{unfold}]",
                    f"theorem {name}_{key}_arithmetic :",
                    f"    |{decoded(target)} - {source}.{key}| ≤ ({LIMITS[key]} : ℝ) / 10^18 := by",
                    f"  rw [{name}_{key}_exact]",
                    f"  norm_num [{decode_lemma(target)}]",
                ]
            )
            if key in EXACT_RESIDUAL_LIMITS:
                lines.extend(
                    [
                        f"theorem {name}_{key}_state_bound : |{source}.{key}| ≤ ({EXACT_RESIDUAL_LIMITS[key]} : ℝ) / 10^18 := by",
                        f"  rw [{name}_{key}_exact]",
                        "  norm_num",
                        f"theorem {name}_{key}_returned_bound : |{decoded(target)}| ≤ ({RETURNED_RESIDUAL_LIMITS[key]} : ℝ) / 10^18 := by",
                        f"  norm_num [{decode_lemma(target)}]",
                    ]
                )
        heat = row["returned_heater_J"]
        lines.extend(
            [
                f"theorem {name}_heater_error : |{decoded(heat)} - heldEnergy {a} {b}| ≤ ({HEATER_LIMIT} : ℝ) / 10^18 := by",
                f"  norm_num [heldEnergy, BenchBResidual.overlap, low, high, min_def, max_def, {decode_lemma(heat)}]",
                "",
            ]
        )
    return "\n".join([*lines, "end CVTL.BenchCRounding", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path)
    args = parser.parse_args()
    rows, steps, states = audit(read(READOUT, RAW_SHA), read_manifest())
    maxima = {}
    for group, keys in (
        ("arithmetic_W", METRICS),
        ("exact_W", EXACT_RESIDUAL_LIMITS),
        ("returned_W", RETURNED_RESIDUAL_LIMITS),
    ):
        maxima[group] = {}
        for key in keys:
            row = max(rows, key=lambda r: abs(r[group][key]))
            maxima[group][key] = {
                "window_s": row["window_s"],
                "abs": abs(row[group][key]),
            }
    row = max(rows, key=lambda r: abs(r["heater_arithmetic_J"]))
    maxima["heater_arithmetic_J"] = {
        "window_s": row["window_s"],
        "abs": abs(row["heater_arithmetic_J"]),
    }
    report = {
        "archive_sha256": RAW_SHA,
        "rounded_operations": sum(map(len, steps)),
        "single_round_heater_mismatches": sum(
            F(float(row["exact_heater_J"])) != row["returned_heater_J"] for row in rows
        ),
        "maxima": maxima,
        "windows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    if args.lean:
        args.lean.write_text(lean_certificate(rows, steps, states))


if __name__ == "__main__":
    main()
