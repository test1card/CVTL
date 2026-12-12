"""Offline CPU checks of two distinct coupled-stage identifiability examples."""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple


class WindowRun(NamedTuple):
    """The five legacy energy ledgers directly following the physical enthalpies."""

    times_s: object
    states_j: object


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "src"))
    import jax
    import numpy as np
    from cvtl_v2 import run_ude_study as study
    from cvtl_v2.balance import window_balance
    from cvtl_v2.thermal import solve
    from cvtl_v2.ude import UdeCoupledModel, UdeExperiment, solve_ude

    times = np.array([0.0, 1.0, 2.0, 4.0, 6.0])
    windows = np.array([[0.0, 2.0], [1.0, 6.0]])
    temperatures = (22.0, 15.0)
    warm = 50.0
    gap = temperatures[0] - temperatures[1]
    shift_w = 0.125
    b2 = study.B_STAGE2
    base = float(study._cooling_w(warm, temperatures[1]))
    conductance = (base - b2) / gap
    power = conductance * gap - study.B_OBJECT
    p = np.array([1.0, conductance, 1.0, study.B_OBJECT])
    solver = {"rtol": 1e-9, "atol": 1e-11, "max_steps": 1024, "dt0": 0.05}
    plateau = study.Schedule(temperatures, ((0, power),), ((0, warm),), 6)
    varying = replace(plateau, heater=((0, power), (2, power + 0.25)))
    model = study._thermal(varying)
    calibration = replace(
        model,
        cooling_w=lambda t1, t2: model.cooling_w(t1, t2) + shift_w,
        stage2_background_w=b2 + shift_w,
    )
    first, second = (
        solve(m, p, temperatures, times, **solver) for m in (model, calibration)
    )
    w = window_balance(model, first, windows)
    v = window_balance(calibration, second, windows)
    np.testing.assert_allclose(
        first.temperatures_k, second.temperatures_k, atol=2e-7, rtol=0
    )
    np.testing.assert_allclose(v.n_w, w.n_w, atol=2e-7, rtol=0)
    np.testing.assert_allclose(v.q2_w - w.q2_w, shift_w, atol=2e-7, rtol=0)
    np.testing.assert_allclose(
        (v.e_b2_j - w.e_b2_j) / w.length_s, shift_w, atol=2e-7, rtol=0
    )

    ude = study._model(UdeCoupledModel, plateau, "linear_lag", width=1, depth=1)
    experiment = UdeExperiment(ude, temperatures, times, p, **solver)
    feature = float(ude.features(warm, temperatures[1])[0])
    shifted_p = p + [0.0, shift_w / gap, 0.0, shift_w]
    psi = np.array([(conductance * gap + b2 - base) / feature, 0.0])
    shifted_psi = psi + [shift_w / feature, 0.0]
    runs = [
        solve_ude(experiment, params, static, np.array([0.75]), np.log([90.0]))
        for params, static in ((p, psi), (shifted_p, shifted_psi))
    ]
    n = ude.thermal.n_state
    target = [
        window_balance(ude.thermal, WindowRun(r.times_s, r.states[:, : n + 5]), windows)
        for r in runs
    ]
    for r, budget in zip(runs, target, strict=True):
        np.testing.assert_allclose(
            r.temperatures_k,
            np.broadcast_to(temperatures, (len(times), n)),
            atol=2e-7,
            rtol=0,
        )
        np.testing.assert_allclose(r.delta_q_w, 0.0, atol=2e-7, rtol=0)
        np.testing.assert_allclose(budget.n_w, power, atol=2e-7, rtol=0)
    lift_difference = target[1].q2_w - target[0].q2_w
    np.testing.assert_allclose(lift_difference, shift_w, atol=2e-7, rtol=0)
    print(
        json.dumps(
            {
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "windows_s": windows.tolist(),
                "c_W": shift_w,
                "calibration_pair": {
                    "max_temperature_difference_K": float(
                        np.max(np.abs(first.temperatures_k - second.temperatures_k))
                    ),
                    "net_difference_W": (v.n_w - w.n_w).tolist(),
                    "lift_difference_W": (v.q2_w - w.q2_w).tolist(),
                },
                "fixed_model_plateau_pair": {
                    "power_W": power,
                    "stage_background_W": b2,
                    "feature": feature,
                    "object_fit": [p.tolist(), shifted_p.tolist()],
                    "static_fit": [psi.tolist(), shifted_psi.tolist()],
                    "max_temperature_difference_K": float(
                        np.max(np.abs(runs[0].temperatures_k - runs[1].temperatures_k))
                    ),
                    "net_W": [budget.n_w.tolist() for budget in target],
                    "lift_difference_W": lift_difference.tolist(),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
