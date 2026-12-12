"""Continuous uniform conductance and shared Gamma(2,rate=2) precision comparison."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import reproduce_posterior_fixture as fixture
from reproduce_posterior_fixture import jax
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.optimize import brentq
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
PROBS = [0.05, 0.5, 0.95]
GRID = np.linspace(0.45, 1.05, 129)
# These deterministic off-grid points check interpolation against additional forward solves.
OFF = GRID[:-1:4] + (GRID[1] - GRID[0]) * 0.3819660112501051


def run_case(index, g):
    model = fixture.setup(index, 20.0)
    mask = fixture.design(model)

    @jax.jit
    def solve(logg):
        z = jnp.zeros(model.dimension).at[4:8].set(logg)
        run = model.forward(z)
        return run.ok, model.predict(z), run.states_j, model.targets(z)

    predictions, targets, closures = [], [], []
    for conductance in g:
        ok, prediction, state, object_targets = solve(np.log(conductance))
        if not bool(ok):
            raise ValueError(f"failed solve {index=} {conductance=}")
        predictions.append(np.asarray(prediction)[mask])
        dh = np.asarray(state)[-1] - np.asarray(state)[1]
        duration = np.diff(fixture.WINDOW[0]).item()
        stage = (
            fixture.STAGE_C * (model.forcing[-1, 0] - model.forcing[1, 0]) / duration
        )
        qc = dh[6] / duration
        heater = fixture.SETTINGS[index][0]
        net = heater - dh[:4].sum() / duration - stage
        q2 = qc + fixture.STAGE_B - stage
        np.testing.assert_allclose(
            np.asarray(object_targets)[0],
            [qc, qc - dh[5] / duration],
            atol=1e-12,
            rtol=0,
        )
        targets.append([qc, net, q2])
        closures.append(
            [
                heater + (dh[5] - dh[:4].sum() - dh[6]) / duration,
                net + dh[5] / duration + fixture.STAGE_B - q2,
            ]
        )
    np.testing.assert_allclose(closures, 0, atol=1e-6, rtol=0)
    return np.array(predictions), np.array(targets), float(np.abs(closures).max())


def posterior(g, predictions, targets, times, tau, noise_prior="gamma", discrete=False):
    k = fixture.covariance(times, 0.015, 0.020, tau)
    r = np.asarray(fixture.OBS)[:, None, :] - predictions
    q = np.sum(
        np.linalg.solve(np.linalg.cholesky(k), r.reshape(-1, 3).T).T.reshape(r.shape)
        ** 2,
        axis=(0, 2),
    )
    if noise_prior == "gamma":
        logw = -5 * np.log(2 + q / 2)
    elif noise_prior == "three_eta":
        eta = fixture.ETA[:, None]
        logw = logsumexp(-6 * np.log(eta) - q / (2 * eta**2), axis=0)
    else:
        raise ValueError(noise_prior)
    w = np.exp(logw - logw.max())
    if discrete:
        indices = np.searchsorted(np.cumsum(w) / w.sum(), PROBS)
        return targets[:, indices, :]
    integral = PchipInterpolator(g, w).antiderivative()
    mass = integral(g[-1]) - integral(g[0])
    quantiles = [
        brentq(
            lambda x, level=p: (integral(x) - integral(g[0])) / mass - level,
            g[0],
            g[-1],
            xtol=1e-14,
        )
        for p in PROBS
    ]
    if np.min(np.diff(targets, axis=1)) <= 0:
        raise ValueError("the sampled targets are not strictly increasing")
    return PchipInterpolator(g, targets, axis=1)(quantiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    allg = np.r_[GRID, OFF, fixture.G[1]]
    runs = [run_case(i, allg) for i in range(2)]
    pred = np.stack([r[0] for r in runs])
    target = np.stack([r[1] for r in runs])

    def error(a):
        return float(
            np.max(
                np.abs(
                    PchipInterpolator(GRID, a[:, : len(GRID)], axis=1)(OFF)
                    - a[:, len(GRID) : len(GRID) + len(OFF)]
                )
            )
        )

    knot_indices = np.array([0, len(allg) - 1, len(GRID) - 1])

    def sparse_error(values):
        linear = interp1d(fixture.G, values[:, knot_indices], axis=1)
        return float(np.max(np.abs(linear(allg) - values)))

    out = {
        "versions": {
            k: importlib.metadata.version(k)
            for k in ["numpy", "scipy", "jax", "jaxlib", "diffrax"]
        },
        "python": platform.python_version(),
        "backend": jax.default_backend(),
        "x64": bool(jax.config.x64_enabled),
        "sources": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).resolve(),
                ROOT / "formal/inference/reproduce_posterior_fixture.py",
                *[
                    ROOT / "python/src/cvtl_v2/sciml" / name
                    for name in ["physics.py", "model.py", "observation.py"]
                ],
            ]
        },
        "quantile_probabilities": PROBS,
        "target_order": ["q_c", "N", "Q2"],
        "offgrid_check_count": len(OFF),
        "offgrid_prediction_error_K": error(pred),
        "offgrid_target_error_W": error(target),
        "three_knot_sampled_prediction_error_K": sparse_error(pred),
        "three_knot_sampled_target_error_W": sparse_error(target),
        "max_closure_W": max(r[2] for r in runs),
        "failed_forwards": 0,
        "distinct_forward_inputs": len(allg) * 2,
        "common_G_W_K": allg.tolist(),
        "retained_prediction_K": pred.tolist(),
        "target_W": target.tolist(),
        "cases": {},
        "factorial": {},
    }
    for case, tau in [("stress", 0.5e-9), ("control", 20.0)]:
        curves = {}
        for stride in [8, 4, 2, 1]:
            ix = np.arange(0, len(GRID), stride)
            curves[str(len(ix))] = {
                law: posterior(
                    GRID[ix], pred[:, ix], target[:, ix], times[1:], tau
                ).tolist()
                for law, times in [("raw", fixture.RAW), ("event", fixture.EVENT)]
            }
        out["cases"][case] = curves
        out["factorial"][case] = {}
        for discrete, indices in [
            (False, np.arange(len(GRID))),
            (True, knot_indices),
        ]:
            for prior in ["gamma", "three_eta"]:
                label = ("discrete" if discrete else "continuous") + "_" + prior
                out["factorial"][case][label] = {
                    law: posterior(
                        allg[indices],
                        pred[:, indices],
                        target[:, indices],
                        times[1:],
                        tau,
                        prior,
                        discrete,
                    ).tolist()
                    for law, times in [("raw", fixture.RAW), ("event", fixture.EVENT)]
                }
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
