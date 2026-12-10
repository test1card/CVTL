"""Freeze actual returned outputs of a_tight; require every published window byte."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--archive", type=Path, default=Path(__file__).with_name("window-inputs.json")
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [str(root / "python/tests"), str(root / "python/src")]
    import conftest
    import jax
    import numpy as np
    from cvtl_v2.balance import window_balance

    bench = conftest.bench_a.__wrapped__()
    run = conftest.a_tight.__wrapped__(bench)
    result = window_balance(bench.model, run, bench.windows_s)
    archive_bytes = args.archive.read_bytes()
    archive = json.loads(archive_bytes)
    versions = {k: importlib.metadata.version(k) for k in archive["versions"]}

    def hexf(x):
        return float(x).hex()

    if (
        versions != archive["versions"]
        or [hexf(x) for x in bench.parameters] != archive["parameters"]
    ):
        raise ValueError("fixture versions or parameters differ from published archive")
    if jax.default_backend() != "cpu" or run.temperatures_k.dtype != np.float64:
        raise ValueError("CPU and binary64 temperatures required")
    np.testing.assert_array_equal(run.times_s, np.arange(49))
    np.testing.assert_equal(run.temperatures_k.shape, (49, 2))
    numerator = (
        result.e_h_j + result.e_b_object_j - result.delta_h_object_j - result.e_qc_j
    )
    cols = (
        *bench.windows_s.T,
        result.length_s,
        result.e_h_j,
        result.e_b_object_j,
        result.delta_h_object_j,
        result.e_qc_j,
        numerator,
        result.object_residual_w,
    )
    rows = [[hexf(x) for x in row] for row in zip(*cols, strict=True)]
    if rows != archive["rows"]:
        raise ValueError("same solve must regenerate every archived float")
    companion = {
        "window_archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "temperature_columns": ["t_s", "object_k", "stage_k"],
        "temperatures": [
            [hexf(x) for x in row]
            for row in zip(run.times_s, *run.temperatures_k.T, strict=True)
        ],
        "window_columns": ["a_s", "b_s", "returned_qc_w"],
        "windows": [
            [r[0], r[1], hexf(q)] for r, q in zip(rows, result.qc_w, strict=True)
        ],
    }
    args.output.write_text(json.dumps(companion, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
