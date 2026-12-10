"""Synthetic mass/background ambiguity in a nonlinear four-temperature coupled model."""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from reproduce_net_removal import ThermalLedgers


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "src"))
    import jax
    import numpy as np
    from cvtl_v2.balance import window_balance
    from cvtl_v2.materials import _linear_curve, from_passport
    from cvtl_v2.thermal import COUPLED_STAGE2, Link, Model, Signal
    from cvtl_v2.ude import UdeCoupledModel, UdeExperiment, solve_ude, whiten_ar1

    # As in run_ude_study._fit_link_material, attach a validated conductivity
    # table separately: the passport's cp_table defines calorimetry only.
    knots = np.array([4.0, 9.0, 10.0, 11.0, 16.0])
    mat = from_passport({"kind": "cp_table", "T_K": knots, "cp_J_kg_K": knots})
    mat = replace(mat, _k=_linear_curve(knots.copy(), knots.copy()))
    frac = (0.25, 0.5, 0.25)
    link = Link(mat, 0.125)
    times = np.arange(9.0)
    windows = [[0.0, 4.0], [2.0, 8.0]]
    parameters = [[1.0, 1.0, 1.0, 0.25], [1.25, 1.0, 1.0, 0.28125]]
    rho, seed = 0.5, 314159
    sigma = np.array([0.025, 0.03, 0.035, 0.04])
    rng = np.random.default_rng(seed)
    reports = []
    joint_scores = np.zeros(2)
    for c in (1.5, 2.0):
        power = c - 1 / 8
        model = Model(
            materials=(mat,) * 3,
            mass_fractions=frac,
            background_fractions=frac,
            links=(link, link),
            heater_w=Signal((0.0, 8.0), (power, power), previous=True),
            mode=COUPLED_STAGE2,
            contact_shape=lambda avg: avg / 8,
            stage2_material=mat,
            stage2_mass_kg=1.0,
            stage2_background_w=1 / 8,
            stage1_k=Signal((0.0, 8.0), (48 + 16 * c, 46 + 16 * c)),
            cooling_w=lambda t1, t2: (t2**2 - 64) / 16 + (t1 - 48) / 16,
        )
        ude = UdeCoupledModel(model, width=1, depth=1)
        last_sq = 64 + 16 * c
        mid_sq = last_sq + 16 * (c - 1 / 32)
        initial_sq = np.array([mid_sq + 16 * (c - 3 / 32), mid_sq, last_sq, 64.0])
        trajectory = np.sqrt(initial_sq + times[:, None] / 4)
        noise = rng.normal(size=trajectory.shape) * sigma
        for i in range(1, len(times)):
            noise[i] = rho * noise[i - 1] + np.sqrt(1 - rho**2) * noise[i]
        e = UdeExperiment(
            ude,
            trajectory[0],
            times,
            parameters[0],
            observed_k=trajectory + noise,
            sigma_k=sigma,
            rho=rho,
            rtol=1e-10,
            atol=1e-12,
            dt0=0.1,
            max_steps=512,
        )
        temperatures = []
        nets = []
        worlds = []
        for j, p in enumerate(parameters):
            run = solve_ude(e, p, [], ude.initial_phi(), np.log([90.0]))
            temp = np.asarray(run.temperatures_k)
            np.testing.assert_allclose(temp, trajectory, rtol=0, atol=5e-8)
            masses = np.r_[np.array(frac) * p[0], model.stage2_mass_kg]
            exact_h = masses * (initial_sq + times[:, None] / 4 - knots[0] ** 2) / 2
            np.testing.assert_allclose(run.states[:, :4], exact_h, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(run.delta_q_w, np.zeros(len(times)))
            for i, flux in enumerate((c - 3 / 32, c - 1 / 32)):
                np.testing.assert_allclose(
                    link.area_over_length_m
                    * mat.conductivity_difference(temp[:, i], temp[:, i + 1]),
                    flux,
                    rtol=0,
                    atol=1e-7,
                )
            w = window_balance(
                model, ThermalLedgers(run.times_s, run.states[:, :9]), windows
            )
            np.testing.assert_allclose(w.qc_w, c, rtol=0, atol=1e-7)
            np.testing.assert_allclose(w.q2_w, c, rtol=0, atol=1e-7)
            np.testing.assert_allclose(w.n_w, power - (p[0] + 1) / 8, rtol=0, atol=1e-7)
            residual = whiten_ar1(temp - e.observed_k, sigma, rho)
            score = -0.5 * float((residual**2).sum())
            joint_scores[j] += score
            temperatures.append(temp)
            nets.append(np.asarray(w.n_w))
            worlds.append(
                {
                    "net_w": w.n_w.tolist(),
                    "qc_w": w.qc_w.tolist(),
                    "q2_w": w.q2_w.tolist(),
                    "temperature_loglik_up_to_common_constant": score,
                    "max_analytic_temperature_error_k": float(
                        np.max(np.abs(temp - trajectory))
                    ),
                }
            )
        np.testing.assert_allclose(nets[1] - nets[0], -1 / 32, rtol=0, atol=1e-7)
        reports.append(
            {
                "power_w": power,
                "contact_w": c,
                "worlds": worlds,
                "max_pair_temperature_gap_k": float(
                    np.max(np.abs(temperatures[0] - temperatures[1]))
                ),
            }
        )
    np.testing.assert_allclose(joint_scores[0], joint_scores[1], rtol=0, atol=5e-7)
    print(
        json.dumps(
            {
                "test_only": True,
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "parameters": parameters,
                "windows_s": windows,
                "seed": seed,
                "rho": rho,
                "sigma_k": sigma.tolist(),
                "joint_temperature_loglik_up_to_common_constant": joint_scores.tolist(),
                "experiments": reports,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
