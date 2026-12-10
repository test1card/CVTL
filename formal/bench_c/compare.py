"""Numerical comparison of the public Bench C fixture with temperature-coordinate Radau."""

import hashlib
import json
import os
import platform
import sys
from itertools import pairwise
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python/tests"), str(ROOT / "python/src")]

import diffrax
import jax
import numpy as np
import scipy
from conftest import bench_c
from cvtl_v2.balance import window_balance
from scipy.integrate import solve_ivp
from test_scipy_oracle import _copper_curves

TARGETS = ("q_c_W", "q_c_minus_B_object_W", "N_W", "Q_2_W")


def radau(bench, rtol, atol):
    """Direct T-coordinate reference on the frozen fixture. Last four rates have units W."""
    cp, integral_k = _copper_curves()
    model = bench.model
    mass, contact, scale_k, background = bench.parameters
    masses = mass * np.asarray(model.mass_fractions) + np.asarray(model.fixed_masses_kg)
    links = scale_k * np.array([link.area_over_length_m for link in model.links])
    background_split = background * np.asarray(model.background_fractions)
    t1 = model.stage1_k.values[0]
    b2 = model.stage2_background_w
    radiation, conduction = model.background_paths
    if (model.mode, radiation.node, conduction.node) != ("coupled_stage2", 1, 2):
        raise ValueError("unexpected Bench C topology or background path")
    if not (
        len(model.stage1_k.values)
        == len(radiation.source_k.values)
        == len(conduction.source_k.values)
        == 1
        and radiation.conductance_w_k == conduction.emissivity_area_m2 == 0
        and model.heater_w.previous
    ):
        raise ValueError("unexpected Bench C forcing or background law")
    stage_capacity = model.stage2_mass_kg * 18.0
    sigma = 5.670374419e-8

    def rhs(_time, state, power):
        obj = state[:3]
        cold = state[3]
        if not np.all((4 <= state[:4]) & (state[:4] <= 300)):
            raise ValueError("Radau trial lies outside the 4–300 K material support")
        # Independent implementation of the two frozen lambdas in bench_c().
        contact_w = contact * (1.0 + 0.01 * ((obj[2] + cold) / 2 - 4)) * (obj[2] - cold)
        lift = 0.44 * (cold - 4) + 0.012 * (t1 - 50)
        q01, q12 = -links * np.diff(integral_k(obj))
        b = background_split.copy()
        b[1] += (
            radiation.emissivity_area_m2
            * sigma
            * (radiation.source_k.values[0] ** 4 - obj[1] ** 4)
        )
        b[2] += conduction.conductance_w_k * (conduction.source_k.values[0] - obj[2])
        tdot = (b + [power - q01, q01 - q12, q12 - contact_w]) / (masses * cp(obj))
        cold_dot = (contact_w + b2 - lift) / stage_capacity
        # N uses the stage-side flux identity independently of the endpoint-H candidate.
        return np.r_[
            tdot, cold_dot, contact_w, contact_w - b.sum(), lift - b.sum() - b2, lift
        ]

    times = bench.times_s
    heater_times, power = map(
        np.asarray, (model.heater_w.times_s, model.heater_w.values)
    )
    cuts = [times[0], *model.heater_w.jump_ts, times[-1]]
    state = np.r_[bench.initial_k, np.zeros(4)]
    samples = np.empty((len(times), len(state)))
    samples[0] = state
    counts = []
    for left, right in pairwise(cuts):
        take = (times > left) & (times <= right)
        idx = np.searchsorted(heater_times, left, side="right") - 1
        sol = solve_ivp(
            rhs,
            (left, right),
            state,
            args=(power[idx],),
            method="Radau",
            rtol=rtol,
            atol=atol,
            dense_output=True,
        )
        if not sol.success or not np.all((4 <= sol.y[:4]) & (sol.y[:4] <= 300)):
            raise ValueError(
                f"invalid reference step on [{left},{right}]: {sol.message}"
            )
        samples[take] = sol.sol(times[take]).T
        state = sol.y[:, -1]
        counts.append(len(sol.t) - 1)
    if not np.all(np.isfinite(samples)) or not np.all(
        (4 <= samples[:, :4]) & (samples[:, :4] <= 300)
    ):
        raise ValueError("invalid interpolated reference state")
    ends = np.searchsorted(times, bench.windows_s)
    np.testing.assert_array_equal(times[ends], bench.windows_s)
    left, right = ends.T
    means = (samples[right, 4:] - samples[left, 4:]) / np.diff(bench.windows_s, axis=1)
    return samples[:, :4], means, counts


def summarize(temperatures, means, bench):
    i, j = np.unravel_index(np.argmax(np.abs(temperatures)), temperatures.shape)
    idx = np.argmax(np.abs(means), axis=0)
    return {
        "max_temperature_discrepancy_K": float(abs(temperatures[i, j])),
        "temperature_worst": {
            "time_s": float(bench.times_s[i]),
            "node": ["object_0", "object_1", "object_2", "stage_2"][j],
        },
        "per_node_K": np.abs(temperatures).max(axis=0).tolist(),
        "max_window_discrepancy_uW": {
            name: {
                "uW": float(1e6 * abs(means[row, col])),
                "window_s": bench.windows_s[row].tolist(),
            }
            for col, (name, row) in enumerate(zip(TARGETS, idx, strict=True))
        },
    }


def main():
    bench = bench_c.__wrapped__()
    candidate = bench.solve(rtol=1e-11, atol=1e-13)
    np.testing.assert_array_equal(candidate.times_s, bench.times_s)
    windows = window_balance(bench.model, candidate, bench.windows_s)
    temp = np.asarray(candidate.temperatures_k)
    means = np.column_stack(
        (
            windows.qc_w,
            windows.qc_w - windows.e_b_object_j / windows.length_s,
            windows.n_w,
            windows.q2_w,
        )
    )
    coarse = radau(bench, 1e-10, 1e-12)
    fine = radau(bench, 1e-12, 1e-14)
    if not (
        np.isfinite(temp).all()
        and np.isfinite(means).all()
        and np.isfinite(fine[1]).all()
        and np.isfinite(coarse[1]).all()
    ):
        raise ValueError("nonfinite outputs")
    # These are observed-discrepancy regression tolerances for this fixture.
    for ref_k, ref_means in ((temp, means), coarse[:2]):
        np.testing.assert_allclose(ref_k, fine[0], atol=1e-5, rtol=0)
        np.testing.assert_allclose(ref_means, fine[1], atol=1e-6, rtol=0)
    paths = (
        "formal/bench_c/compare.py",
        "python/tests/conftest.py",
        "python/tests/test_scipy_oracle.py",
        "data/materials/nist.csv",
        "python/src/cvtl_v2/materials.py",
        "python/src/cvtl_v2/thermal.py",
        "python/src/cvtl_v2/balance.py",
    )
    report = {
        "status": "TESTED",
        "backend": jax.default_backend(),
        "versions": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "diffrax": diffrax.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "sha256": {
            f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in paths
        },
        "trajectory_samples": len(temp),
        "nodes": temp.shape[1],
        "windows": len(means),
        "piecewise_fronts_s": list(bench.model.heater_w.jump_ts),
        "solver_tolerances": {
            "diffrax": {"rtol": 1e-11, "atol": 1e-13},
            "radau_coarse": {"rtol": 1e-10, "atol": 1e-12},
            "radau_fine": {"rtol": 1e-12, "atol": 1e-14},
        },
        "radau_accepted_steps": {"coarse": coarse[2], "fine": fine[2]},
        "window_counts_by_duration_s": {
            str(float(k)): int(v)
            for k, v in zip(
                *np.unique(windows.length_s, return_counts=True), strict=True
            )
        },
        "diffrax_vs_fine_radau": summarize(temp - fine[0], means - fine[1], bench),
        "radau_refinement": summarize(coarse[0] - fine[0], coarse[1] - fine[1], bench),
        "trajectory": {
            "times_s": bench.times_s.tolist(),
            "diffrax_K": temp.tolist(),
            "radau_K": fine[0].tolist(),
        },
        "per_window": [
            {
                "window_s": win.tolist(),
                "diffrax_W": dict(zip(TARGETS, c.tolist(), strict=True)),
                "radau_W": dict(zip(TARGETS, r.tolist(), strict=True)),
            }
            for win, c, r in zip(bench.windows_s, means, fine[1], strict=True)
        ],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
