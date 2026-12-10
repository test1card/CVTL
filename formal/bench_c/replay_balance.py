"""Recompute just the short Diffrax candidate and verify its frozen output digest."""

import argparse
import json
import platform
from hashlib import sha256
from pathlib import Path

import certify
import compare
import numpy as np
from audit_balance import MANIFEST, RAW_SHA, RETURNED_SHA, ROOT


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(cond, message):
    if not cond:
        raise ValueError(message)


def hex_array(values, shape):
    arr = np.asarray(values)
    verify(
        arr.shape == shape and arr.dtype == np.float64 and np.isfinite(arr).all(),
        f"unexpected raw array: {arr.shape}, {arr.dtype}",
    )
    return np.vectorize(float.hex, otypes=[str])(arr).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-archive", type=Path, help="write the full binary64 state archive"
    )
    args = parser.parse_args()
    frozen = json.loads(MANIFEST.read_bytes())
    inputs = {ROOT / p: d for p, d in frozen["source_sha256"].items()}
    provenance = {
        "backend": compare.jax.default_backend(),
        "versions": {
            "python": platform.python_version(),
            "jax": compare.jax.__version__,
            "diffrax": compare.diffrax.__version__,
            "numpy": np.__version__,
            "scipy": compare.scipy.__version__,
        },
    }
    for k, v in provenance.items():
        verify(v == frozen[k], f"{k} differs from archive")
    for p, d in inputs.items():
        verify(digest(p) == d, f"source differs: {p}")
    bench = compare.bench_c.__wrapped__()
    run = bench.solve(rtol=1e-11, atol=1e-13)
    np.testing.assert_array_equal(run.times_s, bench.times_s)
    balance = compare.window_balance(bench.model, run, bench.windows_s)
    mean = np.column_stack(
        (
            balance.qc_w,
            balance.qc_w - balance.e_b_object_j / balance.length_s,
            balance.n_w,
            balance.q2_w,
        )
    )
    projection = {
        "trajectory": {
            "times_s": np.asarray(run.times_s),
            "diffrax_K": np.asarray(run.temperatures_k),
        },
        "per_window": [
            {"window_s": w, "diffrax_W": dict(zip(compare.TARGETS, m, strict=True))}
            for w, m in zip(bench.windows_s, mean, strict=True)
        ],
    }
    candidate_sha = certify.candidate_digest(projection)
    verify(
        candidate_sha == frozen["candidate_sha256"],
        "projected candidate differs from the frozen archive",
    )
    out = {
        "source_sha256": frozen["source_sha256"],
        **provenance,
        "candidate_sha256": candidate_sha,
        "window_s": bench.windows_s.tolist(),
        "balance_fields": {},
    }
    for k, arr in balance._asdict().items():
        v = np.asarray(arr)
        verify(
            v.shape == (26,)
            and v.dtype == np.dtype("float64")
            and np.isfinite(v).all(),
            k,
        )
        out["balance_fields"][k] = [float(x).hex() for x in v]
    for p, d in inputs.items():
        verify(digest(p) == d, f"source changed: {p}")
    report = json.dumps(out, indent=2, allow_nan=False) + "\n"
    verify(
        sha256(report.encode()).hexdigest() == RETURNED_SHA,
        "full returned ledger differs",
    )
    if args.raw_archive:
        raw = {
            "schema_version": 1,
            "candidate_sha256": candidate_sha,
            "returned_sha256": RETURNED_SHA,
            "times_s": hex_array(run.times_s, (55,)),
            "states_j": hex_array(run.states_j, (55, 9)),
            "temperatures_k": hex_array(run.temperatures_k, (55, 4)),
            "window_s": hex_array(bench.windows_s, (26, 2)),
            "balance_fields": out["balance_fields"],
            "qc_minus_background_w": hex_array(mean[:, 1], (26,)),
        }
        payload = (json.dumps(raw, indent=2, allow_nan=False) + "\n").encode()
        verify(sha256(payload).hexdigest() == RAW_SHA, "raw state archive differs")
        args.raw_archive.write_bytes(payload)
    print(report, end="")


if __name__ == "__main__":
    main()
