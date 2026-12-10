"""Build three conditional menus from one certified Bench C reference."""

import argparse
import io
import json
from fractions import Fraction as F
from math import ceil
from pathlib import Path

import numpy as np
from audit_balance import (
    NUMERICAL_RECEIPT_SHA,
    PREFIX_HORIZONS,
    PREFIX_SHA,
    PREFIX_TARGETS,
    TARGETS,
    load_archive,
    read,
    require,
)
from defect import Polynomial, dense_polynomials, exact


def decimal_upper(bound):
    # MenuDuration reads JSON decimals exactly. Verify the serialization is outward.
    units = ceil(bound * 10**12)
    value = units / 10**12
    require(F(json.dumps(value)) == F(units, 10**12) >= bound, "invalid serialization")
    return value


def stage_band(data, end, pad):
    lo = hi = F(8)
    last = F(0)
    powers = set()
    for k in range(len(data["start"])):
        start, stop = (exact(data[name][k]) for name in ("start", "stop"))
        require(start == last, "gap in dense support")
        if start >= end:
            break
        stage = dense_polynomials(data, k, 4)[3]
        scale = (min(end, stop) - start) / (stop - start)
        restricted = Polynomial(c * scale**i for i, c in enumerate(stage))
        lower, upper = restricted.bounds()
        lo, hi, last = min(lo, lower), max(hi, upper), stop
        powers.add(exact(data["p"][k]))
        if stop >= end:
            break
    require(last >= end, "missing dense support")
    return (lo - pad, hi + pad), sorted(powers)


def menu(table, *, fixed_end=None, reference_known=True):
    variants = []
    for item in table:
        end = item["end_s"]
        compatible = fixed_end is None or end == fixed_end
        q, n, ref = item["shortened_error_W"]
        row = {
            "id": end,
            "h": end,
            "setup": 0,
            "cycle": end,
            "allowed": reference_known
            and compatible
            and len(item["heater_levels_W"]) == 1,
            "qcBound": decimal_upper(q),
            "netBound": decimal_upper(n),
            "refBound": decimal_upper(ref),
            "temperatureSpan": decimal_upper(item["temperature_span_K"]),
            "failureEvents": [],
            "lowerBounds": [],
        }
        variants.append({"row": row, "scoreRisk": None})
    # This is one noiseless synthetic run. No physical preparation or reset is timed.
    targets = {
        "qc": 4e-8,
        "net": 1e-8,
        "reference": 1e-8,
        "temperatureSpan": 1,
        "jointFailure": 0,
    }
    return {"targets": targets, "variants": variants}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("prefix_receipt", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    frozen, cert, candidate, raw_reconstruction = load_archive(args.archive)
    short = read(args.prefix_receipt, PREFIX_SHA)
    require(set(short) == set(map(str, PREFIX_HORIZONS)), "prefix horizons differ")
    budgets = cert["window_budgets"]
    require(tuple(budgets["target_order"]) == TARGETS, "target identity mismatch")
    rows = {tuple(r["window_s"]): r["candidate_error_W"] for r in budgets["windows"]}
    observations = {
        tuple(r["window_s"]): r["diffrax_W"] for r in candidate["per_window"]
    }
    require(
        len(rows) == len(observations) == 26 and rows.keys() == observations.keys(),
        "window mismatch",
    )
    pad = F(budgets["global_defect_plus_jumps_J"]) / F(budgets["Cmin_J_per_K"][3])
    table = []
    with np.load(io.BytesIO(raw_reconstruction), allow_pickle=False) as data:
        for end in PREFIX_HORIZONS:
            (lo, hi), powers = stage_band(data, end, pad)
            errors = [F(rows[0, end][TARGETS.index(key)]) for key in PREFIX_TARGETS]
            prefix = short[str(end)]
            values = [F(float.fromhex(prefix[key]["value"])) for key in PREFIX_TARGETS]
            shifts = [
                abs(v - F(observations[0, end][k]))
                for k, v in zip(PREFIX_TARGETS, values, strict=True)
            ]
            require(
                shifts == [F(prefix[k]["shift"]) for k in PREFIX_TARGETS],
                "short/full mismatch",
            )
            table.append(
                {
                    "end_s": end,
                    "stage_band_K": [lo, hi],
                    "heater_levels_W": powers,
                    "temperature_span_K": hi - lo,
                    "archived_error_W": errors,
                    "shortened_difference_W": shifts,
                    "shortened_error_W": [
                        e + s for e, s in zip(errors, shifts, strict=True)
                    ],
                    "shortened_value_W": values,
                }
            )
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = {
        "any_pre_switch": menu(table),
        "fixed_0_6": menu(table, fixed_end=6),
        "missing_reference": menu(table, reference_known=False),
        "evidence": {
            "archive_numerical_receipt_sha256": NUMERICAL_RECEIPT_SHA,
            "candidate_sha256": frozen["candidate_sha256"],
            "reconstruction_sha256": frozen["reconstruction_sha256"],
            "prefix_sha256": PREFIX_SHA,
            "target_order": PREFIX_TARGETS,
            "reference": "Bench C lift with fixed stage-background 0.14 W",
            "windows": table,
        },
    }
    for name, result in cases.items():
        (output / f"{name}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False, default=str) + "\n"
        )


if __name__ == "__main__":
    main()
