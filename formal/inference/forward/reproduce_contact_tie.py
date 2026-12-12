"""Reproduce the FORM-09 contact derivative at equal endpoint temperatures."""

import inspect
import os
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from reproduce_posterior_fixture import setup


class InitialStage(Exception):
    """Stop the fixture before time integration and retain the actual RHS."""


def capture_initial_stage(model, theta):
    def intercept(term, solver, **options):
        raise InitialStage(
            term.vector_field, options["t0"], options["y0"], options["args"]
        )

    with patch.object(diffrax, "diffeqsolve", intercept):
        try:
            model._simulate_with_diag(theta)
        except InitialStage as result:
            return result.args
    raise AssertionError("the fixture did not construct the solver call")


def evaluate(model, theta):
    rhs, time, initial, args = capture_initial_stage(model, theta)
    decode = inspect.getclosurevars(rhs).nonlocals["decode"]
    (_, _, alpha, _, _, _, _, prefix, lo, hi), _ = args

    def outputs(state):
        contact_temperature = decode(state[:4], alpha, prefix, lo, hi)[3]
        return jnp.stack((contact_temperature, rhs(time, state, args)[6]))

    bottom_direction = jnp.zeros_like(initial).at[3].set(1.0)
    return jnp.asarray(
        [
            jax.jvp(outputs, (initial.at[3].add(delta),), (bottom_direction,))
            for delta in (0.0, -1e-8, 1e-8)
        ]
    )


def main():
    for case in range(2):
        model = setup(case, 0.5e-9)
        common_g = 0.7
        z = jnp.zeros(model.dimension).at[4:8].set(np.log(common_g))
        observed = np.asarray(jax.jit(partial(evaluate, model))(model.theta(z)))
        np.testing.assert_array_equal(observed[0, 0], [8.0, 0.0])
        np.testing.assert_equal(observed[0, 1, 0] > 0, True)
        np.testing.assert_equal(observed[0, 1, 1], 0)
        np.testing.assert_allclose(
            observed[1:, 1, 1] / observed[1:, 1, 0], common_g, rtol=1e-13
        )
        print(f"Case {case + 1}")
        for (temperature, q), (dtemperature, dq) in observed:
            print(
                f"T [K]={temperature:.16g} q [W]={q:.16g} dT/dH [K/J]={dtemperature:.16g} dq/dH [W/J]={dq:.16g}"
            )


if __name__ == "__main__":
    main()
