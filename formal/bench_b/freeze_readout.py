"""Reproduce the original Bench B candidate and freeze its energy readout."""

import argparse
import gzip
import io
import json
import os
import platform
import sys
from pathlib import Path

from audit_readout import (
    KNOTS,
    MASS_FRACTIONS,
    POWER,
    READOUT_SHA,
    ROOT,
    TOTAL_MASS_KG,
    pinned,
    read_manifest,
)


def npz_bytes(np, **arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def freeze(output):
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [str(ROOT / "python/tests"), str(ROOT / "python/src")]
    import diffrax
    import jax
    import numpy as np
    import scipy
    from conftest import bench_b
    from cvtl_v2.balance import window_balance

    manifest = read_manifest()
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "diffrax": diffrax.__version__,
        "scipy": scipy.__version__,
        "jax": jax.__version__,
    }
    if versions != manifest["versions"] or jax.default_backend() != "cpu":
        raise ValueError("CPU environment differs from the original Bench B run")
    bench = bench_b.__wrapped__()
    model = bench.model
    if (
        model.mode != "stage2_boundary"
        or model.n_object != 3
        or tuple(model.heater_w.times_s) != KNOTS
        or tuple(model.heater_w.values) != POWER
        or not model.heater_w.previous
        or bench.parameters[0] != TOTAL_MASS_KG
        or tuple(model.mass_fractions) != MASS_FRACTIONS
    ):
        raise ValueError("boundary mode, masses or held heater profile differs")
    run = bench.solve(rtol=1e-11, atol=1e-13)
    balance = window_balance(model, run, bench.windows_s)
    state = np.asarray(run.states_j)
    times = np.asarray(run.times_s)
    windows = bench.windows_s
    temps = np.asarray(run.temperatures_k)
    np.testing.assert_array_equal(times, bench.times_s)
    candidate = npz_bytes(
        np,
        times=bench.times_s,
        windows=windows,
        temps=temps,
        qc=np.asarray(balance.qc_w),
        balance_residual=np.asarray(balance.object_residual_w),
    )
    pinned(candidate, manifest["archive_sha256"]["candidate.npz"])
    copper = model.materials[0]
    material = npz_bytes(
        np,
        knots=copper._cp.t,
        cp=copper._cp.y,
        k=copper._k.y,
        karea=copper._k.area,
    )
    pinned(material, manifest["archive_sha256"]["material.npz"])
    ends = np.searchsorted(times, windows)
    np.testing.assert_array_equal(times[ends], windows)
    active = {k: np.asarray(v) for k, v in balance._asdict().items() if v is not None}
    fields = {
        "times_s": times,
        "windows_s": windows,
        "states_j": state,
        "temperatures_k": temps,
        "delta_h_j": state[ends[:, 1], :3] - state[ends[:, 0], :3],
        **active,
    }
    payload = {"schema": "bench-b-readout-v1", "endpoint_indices": ends.tolist()}
    for key, array in fields.items():
        if array.dtype.str != "<f8" or not np.isfinite(array).all():
            raise ValueError(f"{key} must contain finite binary64 values")
        payload[key] = (
            np.asarray([float(x).hex() for x in array.flat])
            .reshape(array.shape)
            .tolist()
        )
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "ascii"
    )
    pinned(serialized, READOUT_SHA)
    output.mkdir(parents=True, exist_ok=False)
    (output / "candidate.npz").write_bytes(candidate)
    (output / "material.npz").write_bytes(material)
    (output / "readout-v1.json.gz").write_bytes(
        gzip.compress(serialized, compresslevel=9, mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    freeze(parser.parse_args().output)
