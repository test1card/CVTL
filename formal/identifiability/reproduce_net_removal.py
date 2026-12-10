"""Synthetic coupled-stage example with equal temperature laws and distinct window N."""

import json
import os
import sys
from pathlib import Path
from typing import NamedTuple


class ThermalLedgers(NamedTuple):
    times_s: object
    states_j: object


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "src"))
    import jax
    import numpy as np
    from cvtl_v2.balance import window_balance
    from cvtl_v2.materials import from_passport
    from cvtl_v2.thermal import COUPLED_STAGE2, Model, Signal
    from cvtl_v2.ude import UdeCoupledModel, UdeExperiment, solve_ude, whiten_ar1

    material = from_passport({"kind": "constant_cp", "cp_J_kg_K": 8.0})
    times = np.arange(9.0)
    windows = [[0.0, 4.0], [2.0, 8.0]]
    parameters = [[1.0, 1.0, 1.0, 0.25], [1.25, 1.0, 1.0, 0.28125]]
    rho, sigma, seed = 0.5, np.array([0.025, 0.04]), 314159
    rng = np.random.default_rng(seed)
    reports = []
    for gap in (1.5, 2.0):
        power = gap - 0.125
        warm = 48.0 + 16 * (gap - 1.0)
        model = Model(
            materials=(material,),
            mass_fractions=(1.0,),
            links=(),
            heater_w=Signal((0.0, 8.0), (power, power), previous=True),
            mode=COUPLED_STAGE2,
            stage2_material=material,
            stage2_mass_kg=1.0,
            stage1_k=Signal((0.0, 8.0), (warm, warm - 0.5)),
            cooling_w=lambda t1, t2: (t2 - 4.0) / 4.0 + (t1 - 48.0) / 16.0,
            stage2_background_w=0.125,
        )
        ude = UdeCoupledModel(model, width=1, depth=1)
        initial = np.array([8.0 + gap, 8.0])
        trajectory = initial + times[:, None] / 64.0
        # The same synthetic observations score both candidate worlds in each experiment.
        noise = rng.normal(size=trajectory.shape) * sigma
        for i in range(1, len(times)):
            noise[i] = rho * noise[i - 1] + np.sqrt(1 - rho**2) * noise[i]
        experiment = UdeExperiment(
            ude,
            initial,
            times,
            parameters[0],
            observed_k=trajectory + noise,
            sigma_k=sigma,
            rho=rho,
            rtol=1e-9,
            atol=1e-11,
            dt0=0.1,
            max_steps=256,
        )
        results = []
        temperatures = []
        for p in parameters:
            # The standard initialized network has zero terminal weights and bias.
            run = solve_ude(experiment, p, [], ude.initial_phi(), np.log([90.0]))
            n = model.n_state
            budget = window_balance(
                model, ThermalLedgers(run.times_s, run.states[:, : n + 5]), windows
            )
            temp = np.asarray(run.temperatures_k)
            np.testing.assert_allclose(temp, trajectory, rtol=0, atol=5e-8)
            np.testing.assert_array_equal(run.delta_q_w, np.zeros(len(times)))
            for value in (budget.qc_w, budget.q2_w):
                np.testing.assert_allclose(value, gap, rtol=0, atol=5e-8)
            expected_n = power - (p[0] + model.stage2_mass_kg) * 8 / 64
            np.testing.assert_allclose(budget.n_w, expected_n, rtol=0, atol=5e-8)
            residual = whiten_ar1(temp - experiment.observed_k, sigma, rho)
            results.append(
                {
                    "net_w": budget.n_w.tolist(),
                    "qc_w": budget.qc_w.tolist(),
                    "q2_w": budget.q2_w.tolist(),
                    "temperature_loglik_up_to_common_constant": -0.5
                    * float((residual**2).sum()),
                }
            )
            temperatures.append(temp)
        scores = [r["temperature_loglik_up_to_common_constant"] for r in results]
        np.testing.assert_allclose(scores[0], scores[1], rtol=0, atol=5e-7)
        np.testing.assert_allclose(
            np.subtract(results[1]["net_w"], results[0]["net_w"]),
            -1 / 32,
            rtol=0,
            atol=5e-8,
        )
        reports.append(
            {
                "power_w": power,
                "gap_k": gap,
                "max_pair_temperature_gap_k": float(
                    np.max(np.abs(temperatures[0] - temperatures[1]))
                ),
                "worlds": results,
            }
        )
    print(
        json.dumps(
            {
                "test_only": True,
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "windows_s": windows,
                "parameters": parameters,
                "seed": seed,
                "rho": rho,
                "sigma_k": sigma.tolist(),
                "experiments": reports,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
