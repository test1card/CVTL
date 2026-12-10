"""Two matched stage starts. Right secants approximate the contact-gain contrast."""

import json
import os
import sys
from pathlib import Path


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    root = next(
        p
        for p in Path(__file__).resolve().parents
        if (p / "python/src/cvtl_v2").is_dir()
    )
    sys.path.insert(0, str(root / "python/src"))
    import jax
    import jax.numpy as jnp
    import numpy as np
    from cvtl_v2.materials import from_passport
    from cvtl_v2.thermal import COUPLED_STAGE2, Model, Signal
    from cvtl_v2.ude import UdeCoupledModel, UdeExperiment, solve_ude

    if jax.default_backend() != "cpu":
        raise ValueError("this reproducer requires the CPU backend")
    knots = [4.0, 9.0, 10.0, 11.0, 16.0]
    mat = from_passport({"kind": "cp_table", "T_K": knots, "cp_J_kg_K": knots})
    times = np.r_[0.0, [1 / 512, 1 / 128, 1 / 32, 1 / 8]]
    trials = []
    for p, psi, phi in [
        ([1.0, 1.0, 1.0, 0.25], 0.0, 0.8),
        ([1.25, 33 / 32, 1.0, 3 / 8], 0.125, -0.5),
    ]:
        secants = []
        for c, pheat, ramp in [(1.5, 1.875, -0.5), (2.0, 2.25, -1.0)]:
            model = Model(
                materials=(mat,),
                mass_fractions=(1,),
                links=(),
                heater_w=Signal((0.0, 1.0), (pheat, pheat), previous=True),
                mode=COUPLED_STAGE2,
                contact_shape=lambda avg: avg / 8,
                stage2_material=mat,
                stage2_mass_kg=1.0,
                stage2_background_w=1 / 8,
                stage1_k=Signal((0.0, 1.0), (64.0, 64.0 + ramp)),
                cooling_w=lambda t1, t2: (t1 - 48 + t2**2 - 64) / 16,
            )
            ude = UdeCoupledModel(
                model,
                family="linear_lag",
                static_features=lambda t1, t2: jnp.stack([(t1 - 48 + t2**2 - 64) / 16]),
            )
            initial = np.sqrt([64 + 16 * c, 64])
            e = UdeExperiment(
                ude,
                initial,
                times,
                p,
                rtol=1e-11,
                atol=1e-13,
                dt0=1 / 1024,
                max_steps=512,
            )
            run = solve_ude(e, p, [psi], [phi], np.log([90.0]))
            stage = np.asarray(run.temperatures_k)[:, -1]
            secants.append((stage[1:] - stage[0]) / times[1:])
            np.testing.assert_allclose(run.delta_q_w[0], 0, rtol=0, atol=1e-15)
        recovered = 8 * (secants[1] - secants[0]) / (2.0 - 1.5)
        errors = np.abs(recovered - p[1])
        if not np.all(errors[:-1] < errors[1:]):
            raise AssertionError(
                "the secant error must increase with the tested step size"
            )
        np.testing.assert_allclose(recovered[0], p[1], rtol=0, atol=1e-3)
        trials.append(
            {
                "object_parameters": p,
                "static": psi,
                "linear_lag": phi,
                "exact_gain_w_per_k": p[1],
                "gain_from_secants_w_per_k": recovered.tolist(),
            }
        )
    print(
        json.dumps(
            {
                "test_only": True,
                "jax": jax.__version__,
                "backend": jax.default_backend(),
                "seconds": times[1:].tolist(),
                "trials": trials,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
