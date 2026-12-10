"""Run the frozen Bench C equations with three actual stopping horizons."""

import argparse
import json
import platform
from fractions import Fraction as F
from pathlib import Path

import compare
import numpy as np
from audit_balance import (
    PREFIX_HORIZONS,
    PREFIX_SHA,
    PREFIX_TARGETS,
    digest,
    load_archive,
    require,
)
from cvtl_v2.thermal import solve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    frozen, _, candidate, _ = load_archive(args.archive)
    versions = {
        "python": platform.python_version(),
        "jax": compare.jax.__version__,
        "diffrax": compare.diffrax.__version__,
        "numpy": np.__version__,
        "scipy": compare.scipy.__version__,
    }
    require(
        compare.jax.default_backend() == frozen["backend"] == "cpu",
        "CPU backend required",
    )
    require(versions == frozen["versions"], "environment differs from archive")
    rows = {tuple(r["window_s"]): r["diffrax_W"] for r in candidate["per_window"]}
    bench = compare.bench_c.__wrapped__()
    values = {}
    for stop in PREFIX_HORIZONS:
        times = bench.times_s[bench.times_s <= stop]
        require(
            times[0] == 0 and times[-1] == stop, "prefix endpoints missing from grid"
        )
        run = solve(
            bench.model,
            bench.parameters,
            bench.initial_k,
            times,
            rtol=1e-11,
            atol=1e-13,
        )
        np.testing.assert_array_equal(run.times_s, times)
        row = compare.window_balance(bench.model, run, [[0, stop]])
        powers = (float(value[0]) for value in (row.qc_w, row.n_w, row.q2_w))
        values[stop] = {
            key: {"value": val.hex(), "shift": str(abs(F(val) - F(rows[0, stop][key])))}
            for key, val in zip(PREFIX_TARGETS, powers, strict=True)
        }
    report = json.dumps(values, indent=2, allow_nan=False) + "\n"
    require(digest(report.encode()) == PREFIX_SHA, "shortened candidate bytes differ")
    print(report, end="")


if __name__ == "__main__":
    main()
