"""Two dynamic public coupled-stage experiments with one common pair of hypotheses."""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path


def feature(t1, t2):
    return (t1 - 48 + t2**2 - 64) / 16


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    root = next(
        p
        for p in Path(__file__).resolve().parents
        if (p / "python/src/cvtl_v2").is_dir()
    )
    sys.path[:0] = [str(root / "python/src"), str(root / "formal/identifiability")]
    import jax
    import jax.numpy as jnp
    import numpy as np
    from cvtl_v2.balance import window_balance
    from cvtl_v2.materials import _linear_curve, from_passport
    from cvtl_v2.thermal import COUPLED_STAGE2, Link, Model, Signal
    from cvtl_v2.ude import UdeCoupledModel, UdeExperiment, solve_ude, whiten_ar1
    from reproduce_net_removal import ThermalLedgers

    if jax.default_backend() != "cpu":
        raise ValueError("this reproducer requires the CPU backend")
    knots = np.array([4.0, 9.0, 10.0, 11.0, 16.0])
    mat = from_passport({"kind": "cp_table", "T_K": knots, "cp_J_kg_K": knots})
    mat = replace(mat, _k=_linear_curve(knots.copy(), knots.copy()))
    link = Link(mat, 0.125)
    times = np.arange(9.0)
    windows = [[0.0, 4.0], [2.0, 8.0]]
    sigma = np.array([0.025, 0.03, 0.035, 0.04])
    rho = 0.5
    rng = np.random.default_rng(35872)
    worlds = [
        (np.array([1.0, 1.0, 1.0, 0.25]), 0.0),
        (np.array([1.25, 33 / 32, 1.0, 3 / 8]), 1 / 32),
    ]
    reports = []
    for c in (1.5, 2.0):
        rate = 0.5 - c / 8
        q12 = c + rate - 0.25
        q01 = q12 + rate / 2
        cold = 64 + 16 * c
        mid = cold + 16 * q12
        hot = mid + 16 * q01
        initial_square = np.array([hot, mid, cold, 64.0])
        trajectory = np.sqrt(initial_square + 2 * rate * times[:, None])
        power = 2 * rate - 0.25 + c
        model = Model(
            materials=(mat,) * 3,
            mass_fractions=(0, 0, 1),
            background_fractions=(0, 0, 1),
            fixed_masses_kg=(0.5, 0.5, 0),
            links=(link, link),
            heater_w=Signal((0.0, 8.0), (power, power), previous=True),
            mode=COUPLED_STAGE2,
            contact_shape=lambda avg: avg / 8,
            stage2_material=mat,
            stage2_mass_kg=1.0,
            stage2_background_w=1 / 8,
            stage1_k=Signal((0.0, 8.0), (48 + 16 * c, 48 + 16 * c - 16 * rate)),
            cooling_w=lambda t1, t2: 9 / 8 * feature(t1, t2) - 3 / 8,
        )
        ude = UdeCoupledModel(
            model,
            width=1,
            depth=1,
            static_features=lambda t1, t2: jnp.stack([feature(t1, t2)]),
        )
        noise = rng.normal(size=trajectory.shape) * sigma
        for i in range(1, len(times)):
            noise[i] = rho * noise[i - 1] + np.sqrt(1 - rho**2) * noise[i]
        e = UdeExperiment(
            ude,
            trajectory[0],
            times,
            worlds[0][0],
            observed_k=trajectory + noise,
            sigma_k=sigma,
            rho=rho,
            rtol=1e-10,
            atol=1e-12,
            dt0=0.1,
            max_steps=512,
        )
        temperatures, contact, effective, net, scores = [], [], [], [], []
        for p, psi in worlds:
            run = solve_ude(e, p, [psi], ude.initial_phi(), np.log([90.0]))
            temp = np.asarray(run.temperatures_k)
            np.testing.assert_allclose(temp, trajectory, rtol=0, atol=5e-8)
            tab = window_balance(
                model, ThermalLedgers(run.times_s, run.states[:, :9]), windows
            )
            np.testing.assert_allclose(tab.qc_w, p[1] * c, rtol=0, atol=1e-7)
            np.testing.assert_allclose(
                tab.q2_w, p[1] * c + 1 / 8 - rate, rtol=0, atol=1e-7
            )
            reference = 9 / 8 * c - 3 / 8
            np.testing.assert_allclose(
                model.cooling_w(model.stage1_k(run.times_s), temp[:, -1]),
                reference,
                rtol=0,
                atol=1e-7,
            )
            np.testing.assert_allclose(
                tab.n_w, power - (2 + p[0]) * rate, rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(run.delta_q_w, 0.0, rtol=0, atol=1e-14)
            effective.append(np.asarray(tab.q2_w))
            net.append(np.asarray(tab.n_w))
            temperatures.append(temp)
            contact.append(np.asarray(tab.qc_w))
            scores.append(
                -0.5 * float((whiten_ar1(temp - e.observed_k, sigma, rho) ** 2).sum())
            )
        np.testing.assert_allclose(contact[1] - contact[0], c / 32, rtol=0, atol=1e-7)
        np.testing.assert_allclose(
            effective[1] - effective[0], c / 32, rtol=0, atol=1e-7
        )
        np.testing.assert_allclose(net[1] - net[0], -rate / 4, rtol=0, atol=1e-7)
        np.testing.assert_allclose(scores[0], scores[1], rtol=0, atol=1e-6)
        reports.append(
            {
                "contact_feature_k": c,
                "heater_w": power,
                "reference_cooling_w_both_worlds": reference,
                "window_effective_cooling_gap_w": (
                    effective[1] - effective[0]
                ).tolist(),
                "window_net_gap_w": (net[1] - net[0]).tolist(),
                "window_contact_gap_w": (contact[1] - contact[0]).tolist(),
                "max_temperature_gap_k": float(
                    np.max(np.abs(temperatures[1] - temperatures[0]))
                ),
                "loglik_up_to_common_constant": scores,
            }
        )
    print(
        json.dumps(
            {
                "test_only": True,
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "seed": 35872,
                "windows_s": windows,
                "rho": rho,
                "sigma_k": sigma.tolist(),
                "shared_hypotheses": [
                    {
                        "p": p.tolist(),
                        "static_coefficient": psi,
                        "tau_s": 90.0,
                        "learned_lift_w": 0.0,
                    }
                    for p, psi in worlds
                ],
                "experiments": reports,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
