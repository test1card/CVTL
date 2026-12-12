"""Reproduce the SciML window contract finding with synthetic inputs."""

import numpy as np
from cvtl_v2.sciml.model import BayesV2Model


def main() -> None:
    times = np.array([0.0, 10.0, 20.0])
    knots = (4.0, 15.0, 60.0, 300.0)
    sensors = (1, 2, 3)
    dimension = 2 * len(knots) + 9 + len(sensors) + 1
    z = np.zeros(dimension)
    windows = [[10.0, 10.0], [20.0, 10.0], [10.0, 20.0]]
    model = BayesV2Model(
        times,
        np.tile([5.0, 30.0, 30.0, 0.0], (times.size, 1)),
        [0.12, 0.70, 0.15, 10.0, 0.010, 0.045],
        [5.0, 5.0, 5.0, 5.0],
        sensors,
        windows,
        z,
        np.eye(dimension),
        white_sd=0.015,
        corr_sd=0.02,
        tau_s=20.0,
        knots_k=knots,
    )
    run = model.forward(z)
    targets = np.asarray(model.targets(z))
    print(f"forward accepted: {bool(run.ok)}")
    for window, target in zip(windows, targets, strict=True):
        print(f"{window} -> {target.tolist()}")
    assert bool(run.ok)
    assert np.isnan(targets[0]).all()
    assert np.isfinite(targets[2]).all()
    np.testing.assert_array_equal(targets[1], targets[2])


if __name__ == "__main__":
    main()
