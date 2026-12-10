"""Simultaneous conditional coverage in the TRAIN two-parameter affine submodel."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import reproduce_ude_target_intervals as pilot
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]


def oracle(z):
    temperatures, net_cooling = pilot.oracle(z)
    f = pilot.fixture
    cp_mass = f.PARAMETERS[0] * f.CP_OBJ
    background = f.PARAMETERS[3] + 0.05 * z[0]
    starts, stops = np.searchsorted(pilot.TIMES, pilot.WIN).T
    lengths = np.diff(pilot.WIN).ravel()
    heat = np.array([f._heater_overlap(f.TRAIN, a, b) for a, b in pilot.WIN])
    qc = (
        background
        + (heat - cp_mass * (temperatures[stops, 0] - temperatures[starts, 0]))
        / lengths
    )
    return np.column_stack((qc, net_cooling)).ravel()


def directions_coverage(unit_vectors, k):
    angles = np.sort(np.arctan2(unit_vectors[:, 1], unit_vectors[:, 0]) % np.pi)
    gaps = np.diff(np.r_[angles, angles[0] + np.pi])
    # Isotropic posterior errors have a Rayleigh radius. Integrate the CDF
    # to the nearest strip boundary in each undirected angular sector.
    return (
        sum(
            2
            * quad(
                lambda x: -np.expm1(-0.5 * (k / np.cos(x)) ** 2),
                0,
                gap / 2,
                epsabs=1e-13,
            )[0]
            for gap in gaps
        )
        / np.pi
    )


def geometry():
    cov = pilot.affine_reference()[-1]
    central = oracle(np.zeros(2))
    gradient = np.column_stack([oracle(row) - central for row in np.eye(2)])
    a = gradient @ np.linalg.cholesky(cov)
    sd = np.linalg.norm(a, axis=1)
    u = a / sd[:, None]
    k = brentq(lambda x: directions_coverage(u, x) - 0.9, 1, 3)
    return (
        central,
        gradient,
        {
            "windows_s": pilot.WIN.tolist(),
            "order_per_window": ["qc", "N", "Q2"],
            "centre_at_zero_w": central.tolist(),
            "gradient_w": gradient.tolist(),
            "sd_w": sd.tolist(),
            "singular_values_gradient": np.linalg.svd(
                gradient, compute_uv=False
            ).tolist(),
            "coordinate_90_simultaneous_probability": directions_coverage(
                u, norm.ppf(0.95)
            ),
            "joint_90_multiplier": k,
            "joint_90_halfwidth_w": (k * sd).tolist(),
        },
    )


def production_check(central, gradient):
    import jax
    import jax.numpy as jnp

    f = pilot.fixture
    model = f._model(static_features=lambda _a, _b: jnp.ones(1))
    exp = f._experiment(
        model,
        f.TRAIN,
        pilot.TIMES,
        sigma_k=pilot.SIGMA,
        rho=pilot.RHO,
        rtol=1e-9,
        atol=1e-11,
        max_steps=512,
    )

    def targets(z):
        parameters = jnp.asarray(f.PARAMETERS).at[3].add(0.05 * z[0])
        run = pilot.ude.solve_ude(
            exp, parameters, 0.12 * z[1:], jnp.empty(0), jnp.empty(0), enable_ude=False
        )
        ledgers = pilot.Ledgers(run.times_s, run.states[:, : model.thermal.n_state + 5])
        balance = pilot.window_balance(model.thermal, ledgers, pilot.WIN)
        return jnp.stack((balance.qc_w, balance.n_w, balance.q2_w), axis=1).ravel()

    # Fixed design points, independent of all observations. No MAP fit or holdout.
    compiled_targets = jax.jit(targets)
    points = [[0.0, 0.0], [0.75, -0.5]]
    errors = [
        float(np.max(np.abs(compiled_targets(jnp.array(p)) - (central + gradient @ p))))
        for p in points
    ]
    observed_gradient = pilot.ude._jacobian(targets, jnp.zeros(2))
    return {
        "points_z": points,
        "max_abs_centre_errors_w": errors,
        "max_abs_gradient_error_w": float(np.max(np.abs(observed_gradient - gradient))),
    }


def run():
    central, gradient, result = geometry()
    result["production"] = production_check(central, gradient)
    result["versions"] = {
        "python": platform.python_version(),
        **{k: version(k) for k in ("numpy", "scipy", "jax", "diffrax")},
    }
    paths = [
        "formal/inference/reproduce_ude_target_intervals.py",
        "python/tests/test_ude.py",
        "python/src/cvtl_v2/ude.py",
        "python/src/cvtl_v2/balance.py",
    ]
    result["sha256"] = {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths
    }
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
