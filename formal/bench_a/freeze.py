"""Reproduce the CPU binary64 values used by test_closed_form_step_and_off."""

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path for the reproduced JSON")
    args = parser.parse_args()
    # Restrict backend selection before JAX or the fixtures initialize a backend.
    os.environ["JAX_PLATFORMS"] = "cpu"
    project = Path(__file__).resolve().parents[2] / "python"
    sys.path[:0] = [str(project / "tests"), str(project / "src")]
    import conftest
    import jax
    import numpy as np
    from cvtl_v2.balance import window_balance

    bench = conftest.bench_a.__wrapped__()
    run = conftest.a_tight.__wrapped__(bench)
    result = window_balance(bench.model, run, bench.windows_s)
    if jax.default_backend() != "cpu" or np.asarray(run.states_j).dtype != np.float64:
        raise ValueError("the frozen reference requires CPU and binary64 states")
    if not set(bench.windows_s.ravel()) <= set(np.asarray(run.times_s)):
        raise ValueError("window endpoint missing from saved times")
    numerator = (
        result.e_h_j + result.e_b_object_j - result.delta_h_object_j - result.e_qc_j
    )
    if not np.array_equal(numerator / result.length_s, result.object_residual_w):
        raise ValueError("reconstructed numerator disagrees with reported residual")

    columns = [
        bench.windows_s[:, 0],
        bench.windows_s[:, 1],
        result.length_s,
        result.e_h_j,
        result.e_b_object_j,
        result.delta_h_object_j,
        result.e_qc_j,
        numerator,
        result.object_residual_w,
    ]
    data = {
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("jax", "jaxlib", "diffrax", "numpy")
        },
        "parameters": [float(value).hex() for value in bench.parameters],
        "columns": [
            "a",
            "b",
            "L",
            "heater",
            "background",
            "deltaH",
            "contact",
            "numerator",
            "residual",
        ],
        "rows": [
            [float(value).hex() for value in row] for row in zip(*columns, strict=True)
        ],
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
