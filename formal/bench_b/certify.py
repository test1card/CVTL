"""Reproduce the CPU Bench B candidate and certify all of its contact-power windows."""

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

os.environ["JAX_PLATFORMS"] = "cpu"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "python/tests"), str(ROOT / "python/src")]

import diffrax
import jax
import numpy as np
import scipy
import test_scipy_oracle as oracle
from conftest import bench_b
from cvtl_v2.balance import window_balance
from enclosure import CopperTable, Model, residual_bounds
from scipy.integrate import solve_ivp
from windows import window_budgets


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(output):
    bench = bench_b.__wrapped__()
    model = bench.model
    copper = model.materials[0]
    if not (
        model.mode == "stage2_boundary"
        and tuple(model.stage2_k.values) == (4,)
        and tuple(model.fixed_masses_kg) == (0, 0, 0)
        and tuple(model.background_fractions) == (0, 0, 1)
        and not model.background_paths
        and model.contact_shape is None
        and all(material is copper for material in model.materials)
        and all(link.material is copper for link in model.links)
        and copper._cp.linear
        and copper._k.linear
        and np.array_equal(copper._cp.t, copper._k.t)
    ):
        raise ValueError("unexpected Bench B topology, boundary or material")
    np.savez(
        output / "material.npz",
        knots=copper._cp.t,
        cp=copper._cp.y,
        k=copper._k.y,
        karea=copper._k.area,
    )
    solution = bench.solve(rtol=1e-11, atol=1e-13)
    if not np.array_equal(solution.times_s, bench.times_s):
        raise ValueError("candidate output times differ from fixture grid")
    balance = window_balance(model, solution, bench.windows_s)
    np.savez(
        output / "candidate.npz",
        times=bench.times_s,
        windows=bench.windows_s,
        temps=np.asarray(solution.temperatures_k),
        qc=np.asarray(balance.qc_w),
        balance_residual=np.asarray(balance.object_residual_w),
    )

    steps = []

    def record(*args, **kwargs):
        kwargs.update(rtol=3e-14, atol=1e-16)
        result = solve_ivp(*args, **kwargs)
        if not result.success:
            raise ValueError(result.message)
        for out in result.sol.interpolants:
            if out.Q.shape != (4, 3) or out.y_old.shape != (4,):
                raise ValueError("unexpected SciPy Radau output")
            steps.append(
                (
                    out.t_old,
                    out.t,
                    out.h,
                    out.y_old.copy(),
                    out.Q.copy(),
                    kwargs["args"][0],
                )
            )
        return result

    with patch.object(oracle, "solve_ivp", record):
        oracle._radau_reference(bench)
    start, stop, h, y, Q, power = map(np.array, zip(*steps, strict=True))
    np.savez(
        output / "reconstruction.npz",
        start=start,
        stop=stop,
        h=h,
        y=y,
        Q=Q,
        p=power,
        pvec=bench.parameters,
        masses=model.mass_fractions,
        geom=[link.area_over_length_m for link in model.links],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="read the three pinned arrays from an existing directory",
    )
    args = parser.parse_args()
    manifest_path = HERE / "inputs.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    checker_paths = [
        "formal/bench_b/certify.py",
        "formal/bench_b/enclosure.py",
        "formal/bench_b/windows.py",
        "formal/bench_b/PrimitiveCorrection.lean",
        "formal/numerics/ThermalStability.lean",
        "formal/numerics/WeightedStability.lean",
        "formal/numerics/ComponentStability.lean",
    ]
    snapshots = {
        name: digest(ROOT / name)
        for name in [*checker_paths, *manifest["source_sha256"]]
    }
    snapshots["formal/bench_b/inputs.json"] = hashlib.sha256(manifest_bytes).hexdigest()
    versions = {
        "python": platform.python_version(),
        "jax": jax.__version__,
        "diffrax": diffrax.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    if versions != manifest["versions"] or jax.default_backend() != "cpu":
        raise ValueError("CPU environment differs from the frozen run")
    for path, expected in manifest["source_sha256"].items():
        if snapshots[path] != expected:
            raise ValueError(f"source hash mismatch: {path}")

    cache = ROOT / ".local/formal/bench_b"
    cache.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="certificate.", dir=cache))
    print(f"Evidence directory: {output}", flush=True)
    archive_path = args.archive if args.archive is not None else output
    if args.archive is None:
        freeze(archive_path)
    for name, expected in manifest["archive_sha256"].items():
        if digest(archive_path / name) != expected:
            raise ValueError(f"frozen archive hash mismatch: {name}")
    with np.load(archive_path / "material.npz") as archive:
        table = CopperTable(archive)
    with np.load(archive_path / "reconstruction.npz") as archive:
        data = dict(archive)
    if len(data["start"]) != manifest["radau_steps"]:
        raise ValueError("unexpected step count")
    model = Model(data, table)
    steps, joins, summary = residual_bounds(data, model)
    with np.load(archive_path / "candidate.npz") as candidate:
        rows, trajectory = window_budgets(data, candidate, model, steps, joins)
        observed_residual = max(
            map(abs, map(Fraction.from_float, candidate["balance_residual"]))
        )
    bounds = [r["absolute_error_bound_W"] for r in rows]
    if len(rows) != manifest["windows"] or max(bounds) >= Fraction(10, 10**6):
        raise ValueError("contact window coverage or error criterion failed")
    if len(trajectory) != manifest["temperature_times"]:
        raise ValueError("incomplete temperature trajectory")
    maximum_temp, temp_time, temp_node = max(
        (error, row["time_s"], j)
        for row in trajectory
        for j, error in enumerate(row["absolute_error_bound_K"])
    )
    below_10_microkelvin = sum(
        max(row["absolute_error_bound_K"]) < Fraction(10, 10**6) for row in trajectory
    )
    if below_10_microkelvin != len(trajectory):
        raise ValueError("temperature error criterion failed")
    summary.update(
        windows=len(rows),
        steps=len(steps),
        worst_window_s=rows[bounds.index(max(bounds))]["window_s"],
        maximum_error_W=max(bounds),
        below_1_microwatt=sum(b < Fraction(1, 10**6) for b in bounds),
        temperature_times=len(trajectory),
        below_10_microkelvin=below_10_microkelvin,
        maximum_temperature_error_K=maximum_temp,
        worst_temperature_time_s=temp_time,
        worst_temperature_node=temp_node,
        observed_max_binary64_object_residual_W=observed_residual,
    )
    for path, prior in snapshots.items():
        if digest(ROOT / path) != prior:
            raise ValueError(f"source changed during certificate: {path}")
    for name, expected in manifest["archive_sha256"].items():
        if digest(archive_path / name) != expected:
            raise ValueError(f"numeric input changed during certificate: {name}")
    report = {
        "inputs": manifest,
        "verified_file_sha256": snapshots,
        "summary": summary,
        "per_window": rows,
        "temperature_trajectory": trajectory,
    }
    (output / "certificate.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )
    print(
        f"{len(rows)}/{len(rows)} windows below 10 µW, maximum {float(max(bounds) * 10**6):.9f} µW"
    )
    print(
        f"{below_10_microkelvin}/{len(trajectory)} times below 10 µK, maximum {float(maximum_temp * 10**6):.9f} µK"
    )


if __name__ == "__main__":
    main()
