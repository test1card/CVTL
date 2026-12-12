"""Reproduce the cold-profile witness on two offline CPU BayesV2Model experiments."""

import hashlib
import json
from fractions import Fraction


def frozen_direction(matrix):
    """Use exact rationals for the stored binary64 coefficients."""
    rows = [[Fraction(float(v)) for v in row] for row in matrix]
    if any(rows[1][1:]) or rows[3] != [1, 0, 0, 0]:
        raise ValueError(
            "the stored first-piece matrix differs from the frozen witness"
        )
    p, q = rows[0][1:], rows[2][1:]
    cross = [
        p[1] * q[2] - p[2] * q[1],
        p[2] * q[0] - p[0] * q[2],
        p[0] * q[1] - p[1] * q[0],
    ]
    if any(cross[i] == 0 for i in (0, 1)):
        raise ValueError(
            "expected an independent pair of rows and nonzero column-2,3 minor"
        )
    null = [Fraction(0), *(value / cross[1] for value in cross)]
    if any(sum(a * b for a, b in zip(row, null, strict=True)) for row in rows):
        raise ValueError("exact kernel check failed")
    return cross[0], null


def main():
    import os
    import sys
    from pathlib import Path

    os.environ["JAX_PLATFORMS"] = "cpu"
    project = Path(__file__).resolve().parents[2] / "python"
    sys.path[:0] = [str(project / "tests"), str(project / "src")]
    import jax
    import numpy as np
    from cvtl_v2.sciml.model import BayesV2Model
    from cvtl_v2.sciml.observation import _simulate_ar1_obs
    from cvtl_v2.sciml.physics import _enthalpy_ops, _natural_cubic_basis
    from test_sciml_convergence import _make_multijump_fixture

    seed = 20261210
    ref, _ = _make_multijump_fixture()
    knots = ref.knots_k
    basis, log_knots = _natural_cubic_basis(knots)
    h, w = np.diff(log_knots)[1:]
    direction = np.array([0.0, 0.0, 1.0, (h + w) * (h + 2 * w) / h**2])
    minor, null = frozen_direction(basis[0])
    spline = _enthalpy_ops(knots)[0]
    data = {
        "knots_K": knots,
        "seed": seed,
        "jax": jax.__version__,
        "ideal_nodal_direction": direction.tolist(),
        "cold_basis_sha256_le_f64": hashlib.sha256(
            np.asarray(basis[0], dtype="<f8").tobytes()
        ).hexdigest(),
        "two_column_minor": str(minor),
        "kernel_of_stored_matrix": [str(v) for v in null],
        "max_cold_direction_101_samples": float(
            np.max(np.abs(spline(direction, np.linspace(2.0, 15.0, 101))))
        ),
        "experiments": [],
    }
    for idx, topology in enumerate(("serial", "c1_t_branch")):
        times = np.arange(5.0)
        t2 = 5.3 + idx + 0.1 * times
        heater = (
            [0.0, 0.07, 0.02, 0.09, 0.0] if idx == 0 else [0.12, 0.03, 0.0, 0.08, 0.06]
        )
        model = BayesV2Model(
            times,
            np.column_stack((t2, t2 + 2, t2 + 1, heater)),
            ref.assembly,
            np.array([6.8, 6.6, 6.3, 6.5]) + idx,
            (1, 2, 3),
            [[0.0, 2.0], [2.0, 4.0]],
            ref.theta0,
            ref.prior_cholesky,
            0.015,
            0.020,
            20.0,
            fit_eta=True,
            fit_rrr=True,
            topology=topology,
            ss304_mass_by_node=(0.0, 0.045, 0.0),
            channel_corr=0.5,
            solver="kvaerno3",
            max_dt_s=0.2,
            n_sub_jump=4,
        )
        baseline = np.zeros(model.dimension)
        perturbation = np.zeros(model.dimension)
        perturbation[4:8] = 0.2 * direction
        shifted = np.linalg.solve(model.prior_cholesky, perturbation)
        nuisance = np.r_[0:4, 8 : model.dimension]
        if not np.array_equal(
            model.theta(baseline)[nuisance], model.theta(shifted)[nuisance]
        ):
            raise ValueError("non-profile parameters changed under whitening")
        first, second = model.forward(baseline), model.forward(shifted)
        if not bool(first.ok) or not bool(second.ok):
            raise ValueError("one of the two forward solves failed")
        p0, p1 = np.asarray(model.predict(baseline)), np.asarray(model.predict(shifted))
        q0, q1 = np.asarray(model.targets(baseline)), np.asarray(model.targets(shifted))
        mask = np.ones(p0.shape, bool)
        mask[0] = False
        mask[2, 1] = False
        y = _simulate_ar1_obs(
            model, baseline, mask, np.random.default_rng(seed + idx), pred=p0
        )
        ll0, ll1 = (
            float(model.log_likelihood(z, y, mask)) for z in (baseline, shifted)
        )
        max_contact_k = max(
            float(np.max(run.temperatures_k[:, 3 if topology == "serial" else 2]))
            for run in (first, second)
        )
        temp_diff = float(np.max(np.abs(p0 - p1)))
        if not (
            max_contact_k < knots[1]
            and np.max(t2) < knots[1]
            and temp_diff < 1e-10
            and np.isfinite(ll0)
            and np.isfinite(ll1)
            and np.any(y[mask] != p0[mask])
        ):
            raise ValueError("the finite cold/noisy experiment did not reproduce")
        data["experiments"].append(
            {
                "topology": topology,
                "measured_T2_K": t2.tolist(),
                "heater_W": heater,
                "saved_contact_max_K": max_contact_k,
                "accepted_steps": [int(first.accepted), int(second.accepted)],
                "sensor_difference_K": temp_diff,
                "state_difference_J": float(
                    np.max(
                        np.abs(np.asarray(first.states_j) - np.asarray(second.states_j))
                    )
                ),
                "target_difference_W": float(np.max(np.abs(q0 - q1))),
                "first_contact_flux_W": q0[:, 0].tolist(),
                "observations_used": int(mask.sum()),
                "observations_total": int(mask.size),
                "loglikelihood": [ll0, ll1],
                "G300_ratio": float(np.exp(0.2 * direction[-1])),
            }
        )
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
