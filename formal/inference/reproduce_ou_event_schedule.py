"""FORM-07. Compare scalar likelihood, simulated noise and LOO event times."""

import json
import os
import platform
import sys
from pathlib import Path
from unittest.mock import patch


class BasisNoise:
    """Supply one basis vector across successive calls for standard normal draws."""

    def __init__(self, column):
        self.column = column
        self.consumed = 0

    def normal(self, loc, scale, size):
        import numpy as np

        count = int(np.prod(size))
        entries = np.arange(self.consumed, self.consumed + count) == self.column
        self.consumed += count
        return loc + scale * entries.reshape(size)


def gaussian_score(matrix, residual):
    import numpy as np

    chol = np.linalg.cholesky(matrix)
    whitened = np.linalg.solve(chol, residual)
    return -0.5 * (
        whitened @ whitened
        + 2 * np.log(chol.diagonal()).sum()
        + len(residual) * np.log(2 * np.pi)
    )


def correlated_control():
    """Use same-time distinct events, partial masks and entirely empty events."""
    import numpy as np
    from reproduce_ou_event_order import model_on_grid

    model = model_on_grid(np.array([0.0, 10.0, 10.0, 30.0]), 0.5)
    z = np.zeros(model.dimension)
    prediction = np.asarray(model.predict(z))
    mask = np.array(
        [
            [False, False, False],
            [True, True, False],
            [True, False, False],
            [True, False, True],
        ]
    )
    offsets = np.array(
        [[0, 0, 0], [0.025, -0.031, 0], [-0.035, 0, 0], [0.012, 0, 0.020]]
    )
    observed = np.where(mask, prediction + offsets, np.nan)
    times, rows, valid = model._obs_event_schedule
    slots = valid & mask[rows, np.arange(prediction.shape[1])]
    event, channel = np.nonzero(slots)
    kept_times = times[event]
    if not (
        np.any(~slots.any(axis=1))
        and event[0] != event[1]
        and kept_times[0] == kept_times[1]
    ):
        raise AssertionError(
            "the control must contain empty rows and distinct events at the same time"
        )
    residual = (observed - prediction)[rows[event, channel], channel]
    white, corr, tau = map(float, model.noise_params(model.theta(z)))
    distance = np.abs(kept_times[:, None] - kept_times)
    spatial = np.where(channel[:, None] == channel, 1, model.channel_corr)
    ou_cov = corr**2 * spatial * np.exp(-distance / tau)
    cov = ou_cov + white**2 * spatial * (event[:, None] == event)
    dense = gaussian_score(cov, residual)
    public = float(model.log_likelihood(z, observed, mask))
    if not np.isfinite([dense, public]).all():
        raise ValueError("correlated event control must have a finite log likelihood")
    np.testing.assert_allclose(public, dense, atol=1e-10, rtol=0)
    wrong_cov = ou_cov + white**2 * spatial * (distance == 0)
    eigenvalues = np.linalg.eigvalsh(wrong_cov)
    if min(abs(eigenvalues)) > 1e-15:
        raise AssertionError(
            "treating same-time rows as one white-noise event should be singular"
        )
    return {"retained": len(event), "dense": dense, "public": public}


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "src"))
    import jax
    import numpy as np
    from cvtl_v2.sciml import loo_pit
    from cvtl_v2.sciml.observation import _simulate_ar1_obs
    from reproduce_ou_event_order import model_on_grid

    raw = np.array([0.0, 10.0 + 0.8e-9, 10.0 + 1.2e-9, 30.0])
    # Choose tau comparable to the implementation's 1 ns grouping threshold.
    model = model_on_grid(raw, 0.0, tau_s=0.5e-9)
    z = np.zeros(model.dimension)
    if not bool(model.forward(z).ok):
        raise ValueError("synthetic forward solve failed")
    prediction = np.asarray(model.predict(z))
    mask = np.zeros_like(prediction, dtype=bool)
    mask[1:, 0] = True
    obs = np.where(
        mask, prediction + np.array([0, 0.025, -0.035, 0.012])[:, None], np.nan
    )
    residual = (obs - prediction)[mask]
    white, corr, tau = map(float, model.noise_params(model.theta(z)))
    event_times, rows, valid = model._obs_event_schedule
    event_column = np.full_like(raw, np.nan)
    for i in np.flatnonzero(valid[:, 0]):
        event_column[rows[i, 0]] = event_times[i]
    np.testing.assert_array_equal(event_column, [raw[0], 10.0, raw[2], raw[3]])

    def covariance(times):
        distances = np.abs(times[:, None] - times)
        return corr**2 * np.exp(-distances / tau) + white**2 * np.eye(len(times))

    raw_cov = covariance(raw[1:])
    event_cov = covariance(event_column[1:])
    raw_score = gaussian_score(raw_cov, residual)
    event_score = gaussian_score(event_cov, residual)
    public_score = float(model.log_likelihood(z, obs, mask))
    if not np.isfinite([raw_score, event_score, public_score]).all():
        raise ValueError("both synthetic schedules must have finite log likelihoods")
    np.testing.assert_allclose(public_score, raw_score, atol=1e-10, rtol=0)
    if abs(public_score - event_score) <= 0.4:
        raise AssertionError("event and scalar observation laws were not distinguished")

    # Recover the linear map from every independent standard normal variate
    # to the retained observations of the actual simulator. Its Gram is the law's covariance.
    columns = []
    count = 2 * len(event_times) * prediction.shape[1]
    for i in range(count):
        source = BasisNoise(i)
        draw = _simulate_ar1_obs(model, z, mask, source, pred=np.zeros_like(prediction))
        if source.consumed != count:
            raise AssertionError("generator draw layout changed")
        columns.append(draw[mask])
    factor = np.column_stack(columns)
    np.testing.assert_allclose(factor @ factor.T, event_cov, rtol=0, atol=1e-17)

    # Observe the conditional normals passed to the actual PSIS implementation.
    # The repeated z isolates a single Gaussian observation law.
    with patch.object(loo_pit, "psis_loo_pit", wraps=loo_pit.psis_loo_pit) as recorder:
        loo_pit.ou_conditional_loo_pit(
            model, np.tile(z, (2, 1)), obs, mask, seed=7, require_reliable=False
        )
        mean, sd = recorder.call_args.kwargs["conditional_params"]

    def conditional(matrix):
        precision = np.linalg.inv(matrix)
        variance = 1 / np.diag(precision)
        return residual - (precision @ residual) * variance, np.sqrt(variance)

    raw_mean, raw_sd = conditional(raw_cov)
    event_mean, event_sd = conditional(event_cov)
    for mean_draw, sd_draw in zip(mean, sd, strict=True):
        np.testing.assert_allclose(
            mean_draw[mask] - prediction[mask], event_mean, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(sd_draw[mask], event_sd, rtol=0, atol=1e-12)
    print(
        json.dumps(
            {
                "test_only": True,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "jax": jax.__version__,
                "backend": jax.default_backend(),
                "x64": bool(jax.config.x64_enabled),
                "n_retained": len(residual),
                "white_sd_k": white,
                "corr_sd_k": corr,
                "tau_s": tau,
                "raw_retained_s": raw[1:].tolist(),
                "event_retained_s": event_column[1:].tolist(),
                "raw_first_gap_s": raw[2] - raw[1],
                "event_first_gap_s": event_column[2] - event_column[1],
                "raw_cov12_k2": raw_cov[0, 1],
                "event_cov12_k2": event_cov[0, 1],
                "loglik": {
                    "raw": raw_score,
                    "event": event_score,
                    "public_scalar": public_score,
                },
                "first_loo_conditional_residual_mean_k": {
                    "raw": raw_mean[0],
                    "event": event_mean[0],
                },
                "first_loo_conditional_sd_k": {"raw": raw_sd[0], "event": event_sd[0]},
                "correlated_event_control": correlated_control(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
