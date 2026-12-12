"""Check row ordering and nonsingularity of the public scalar OU likelihood."""

import numpy as np
from cvtl_v2.sciml.model import BayesV2Model


def model_on_grid(observation_times, corr, white_sd=0.015, tau_s=20.0):
    grid = np.arange(4, dtype=float) * 10
    knots = (4.0, 15.0, 60.0, 300.0)
    sensors = (1, 2, 3)
    dimension = 2 * len(knots) + 9 + len(sensors) + 1
    times = np.repeat(grid[:, None], len(sensors), axis=1)
    times[:, 0] = observation_times
    return BayesV2Model(
        grid,
        np.tile([5.0, 30.0, 30.0, 0.0], (len(grid), 1)),
        [0.12, 0.70, 0.15, 10.0, 0.010, 0.045],
        [5.0, 5.0, 5.0, 5.0],
        sensors,
        [[10.0, 30.0]],
        np.zeros(dimension),
        np.eye(dimension),
        white_sd=white_sd,
        corr_sd=0.020,
        tau_s=tau_s,
        channel_corr=corr,
        knots_k=knots,
        obs_times_s=times,
    )


def log_likelihood(
    observation_times, observations, mask, corr, white_sd=0.015, tau_s=20.0
):
    model = model_on_grid(observation_times, corr, white_sd, tau_s)
    z = np.zeros(model.dimension)
    if not bool(model.forward(z).ok):
        raise ValueError("the forward model rejected the synthetic fixture")
    return float(model.log_likelihood(z, observations, mask))


def check_singularity(mask):
    times = np.array([0.0, 10.0, 20.0, 30.0])
    tied_times = np.array([0.0, 10.0, 10.0, 30.0])
    near_times = tied_times.copy()
    near_times[2] = np.nextafter(10.0, 11.0)
    readings = []
    for physical_times in (times, tied_times):
        model = model_on_grid(physical_times, 0.0, white_sd=0.0)
        prediction = np.asarray(model.predict(np.zeros(model.dimension)))
        readings.append(
            np.where(
                mask, prediction + np.array([0, 0.025, 0.025, 0.012])[:, None], np.nan
            )
        )

    distinct = log_likelihood(times, readings[0], mask, 0.0, white_sd=0.0)
    tied = log_likelihood(tied_times, readings[1], mask, 0.0, white_sd=0.0)
    nonsingular = log_likelihood(tied_times, readings[1], mask, 0.0)
    near_tied = log_likelihood(
        near_times, readings[1], mask, 0.0, white_sd=0.0, tau_s=100.0
    )
    print(f"pure OU, distinct times:      {distinct:.12f}")
    print(f"pure OU, tied times:           {tied}")
    print(f"OU + white, tied times:        {nonsingular:.12f}")
    print(f"pure OU, nextafter times:      {near_tied}")
    if not (np.isfinite(distinct) and np.isfinite(nonsingular)):
        raise AssertionError(
            "the nonsingular controls did not return finite likelihoods"
        )
    if not (np.isnan(tied) and np.isnan(near_tied)):
        raise AssertionError(
            "the coincident or rounded-away time step was not reproduced"
        )


def main():
    times = np.array([0.0, 10.0, 20.0, 30.0])
    permutation = [0, 2, 1, 3]
    model = model_on_grid(times, 0.0)
    z = np.zeros(model.dimension)
    predictions = np.asarray(model.predict(z))
    mask = np.zeros_like(predictions, dtype=bool)
    mask[1:, 0] = True
    observations = np.full_like(predictions, np.nan)
    observations[mask] = predictions[mask] + [0.025, -0.035, 0.012]
    residual = observations[mask] - predictions[mask]
    permuted = observations.copy()
    permuted[:, 0] = observations[permutation, 0]

    delta = times[1:, None] - times[None, 1:]
    covariance = model.corr_sd**2 * np.exp(-np.abs(delta) / model.tau_s)
    covariance += model.white_sd**2 * np.eye(len(residual))
    sign, log_det = np.linalg.slogdet(covariance)
    if sign != 1:
        raise ValueError("invalid determinant for the dense covariance")
    dense = -0.5 * (
        residual @ np.linalg.solve(covariance, residual)
        + log_det
        + len(residual) * np.log(2 * np.pi)
    )
    ordered = log_likelihood(times, observations, mask, 0.0)
    unordered = log_likelihood(times[permutation], permuted, mask, 0.0)
    event_order = log_likelihood(times[permutation], permuted, mask, 0.5)
    print(f"dense stationary OU:          {dense:.12f}")
    print(f"public API, ordered rows:     {ordered:.12f}")
    print(f"public API, permuted rows:    {unordered:.12f}")
    print(f"public API, event-order path: {event_order:.12f}")
    np.testing.assert_allclose([ordered, event_order], dense, atol=1e-10, rtol=0)
    if not np.isfinite(unordered) or abs(unordered - dense) <= 0.1:
        raise AssertionError("the row-order discrepancy was not reproduced")
    check_singularity(mask)


if __name__ == "__main__":
    main()
