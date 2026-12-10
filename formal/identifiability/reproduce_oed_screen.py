"""Reproduce the OED-1 screen derivative with an independent LSODA solve."""

import hashlib
import json
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from cvtl_v2.materials import load_nist
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
FEATURES = np.array(
    [
        3,
        9,
        15,
        24,
        43,
        61,
        110,
        178,
        221,
        280,
        351,
        381,
        430,
        461,
        465,
        471,
        490,
        502,
        540,
        700,
        900,
    ]
)
WEIGHT = np.array([1.3, 0.9, 0.5, 0.2])
SCALE = np.where(FEATURES < 430, 300.0, 15.0)[:, None]


def independent(times, theta, assembly, forcing, tol):
    copper = load_nist("ofhc_rrr100")
    log_knots = np.log([4.0, 15.0, 60.0, 300.0])
    gh, internal, emissivity, wire = np.exp(theta[8:12])
    radiation = emissivity * 5.670374419e-8
    bulk = internal * assembly[4:]
    conductivity = copper._k
    temperature_knots, conductivity_knots = conductivity.t, conductivity.y
    prefix = np.r_[
        0.0,
        np.cumsum(
            np.diff(temperature_knots)
            * (conductivity_knots[:-1] + conductivity_knots[1:])
            / 2
        ),
    ]

    def capacity(temperature):
        cp = np.interp(temperature[1:], copper._cp.t, copper._cp.y)
        factor = np.exp(np.interp(np.log(temperature[1:]), log_knots, theta[:4]))
        return np.r_[assembly[3], assembly[:3] * cp * factor]

    def rhs(t, state, power):
        temperature = state[:4]
        cap = capacity(temperature)
        # Integrate the enthalpy tangent. At fixed material properties
        # dT/dscreen = (dH/dscreen)/C(T), avoiding a derivative of C(T).
        tangent = state[4:] / cap
        t2, screen, intercept = (
            np.array([np.interp(t, times, forcing[:, i]) for i in range(3)])
            + theta[[15, 13, 14]]
        )
        material_t = temperature[1:]
        cell = (
            np.searchsorted(temperature_knots, material_t).clip(
                1, len(temperature_knots) - 1
            )
            - 1
        )
        dt = material_t - temperature_knots[cell]
        k = np.interp(material_t, temperature_knots, conductivity_knots)
        primitive = prefix[cell] + dt * (k + conductivity_knots[cell]) / 2
        q_tm, q_mb = -bulk * np.diff(primitive)
        dq_tm, dq_mb = -bulk * np.diff(k * tangent[1:])
        heater, top, _, bottom = temperature
        q_ht = gh * (heater - top)
        dq_ht = gh * (tangent[0] - tangent[1])
        log_mean = np.log((bottom + t2) / 2)
        idx = np.searchsorted(log_knots, log_mean).clip(1, 3) - 1
        beta = theta[4:8]
        slope = (beta[idx + 1] - beta[idx]) / (log_knots[idx + 1] - log_knots[idx])
        conductance = np.exp(beta[idx] + slope * (log_mean - log_knots[idx]))
        contact = conductance * (bottom - t2)
        d_contact = (conductance + contact * slope / (bottom + t2)) * tangent[3]
        flux = np.array(
            [
                power + wire * (intercept - heater) - q_ht,
                q_ht + radiation * (screen**4 - top**4) - q_tm,
                q_tm - q_mb,
                q_mb + theta[12] - contact,
            ]
        )
        d_flux = [
            -wire * tangent[0] - dq_ht,
            dq_ht + 4 * radiation * (screen**3 - top**3 * tangent[1]) - dq_tm,
            dq_tm - dq_mb,
            dq_mb - d_contact,
        ]
        return np.r_[flux / cap, d_flux]

    ext_bends = np.flatnonzero(
        np.any(np.abs(np.diff(forcing[:, :3], n=2, axis=0)) > 1e-10, axis=1)
    )
    power_jumps = np.flatnonzero(np.diff(forcing[:, 3]))
    cuts = np.unique(np.r_[0, ext_bends + 1, power_jumps + 1, times.size - 1])
    state = np.r_[np.full(4, 297.0), np.zeros(4)]
    saved = {}
    for left, right in pairwise(cuts):
        a, b = times[[left, right]]
        power = forcing[left, 3] * (1 + theta[16])
        evaluation = np.union1d(
            times[FEATURES[(times[FEATURES] > a) & (times[FEATURES] <= b)]], b
        )
        sol = solve_ivp(
            rhs,
            (a, b),
            state,
            args=(power,),
            method="LSODA",
            rtol=tol,
            atol=tol * 0.03,
            t_eval=evaluation,
        )
        if not sol.success or not np.isfinite(sol.y).all():
            raise RuntimeError(sol.message)
        saved.update(zip(sol.t, sol.y.T, strict=True))
        state = sol.y[:, -1]
    results = np.array([saved[t] for t in times[FEATURES]])
    temperatures = results[:, :4]
    column = np.array([y[4:] / capacity(y[:4]) for y in results])
    slope = float(np.sum(2 * (temperatures - 2) * WEIGHT * column / SCALE**2))
    return column, slope


def run():
    sys.path.insert(0, str(ROOT / "python/tests"))
    from test_oed1 import cooldown

    with redirect_stdout(sys.stderr):
        times, forward, theta, assembly, forcing, compiled, _ = cooldown.__wrapped__()

    def prediction(th):
        return forward(th, assembly, forcing).temperatures_k[FEATURES]

    def weighted_loss(temperatures):
        return jnp.sum(((temperatures - 2) / SCALE) ** 2 * WEIGHT)

    screen_direction = jnp.zeros_like(theta).at[13].set(1)
    column = np.asarray(
        jax.jit(lambda x: jax.jvp(prediction, (x,), (screen_direction,))[1])(theta)
    )
    adjoint = float(
        jax.jit(jax.grad(lambda th: weighted_loss(prediction(th))))(theta)[13]
    )
    fd_errors = {}
    for step in (0.01, 0.02):
        plus, minus, half_plus, half_minus = [
            float(
                weighted_loss(
                    compiled(
                        theta + scale * step * screen_direction, assembly, forcing
                    ).temperatures_k[FEATURES]
                )
            )
            for scale in (1, -1, 0.5, -0.5)
        ]
        wide = (plus - minus) / (2 * step)
        narrow = (half_plus - half_minus) / step
        fd = (4 * narrow - wide) / 3
        fd_errors[str(step)] = abs(adjoint - fd) / abs(fd)
    inputs = (times, np.asarray(theta), np.asarray(assembly), np.asarray(forcing))
    coarse, coarse_slope = independent(*inputs, 2e-9)
    fine, fine_slope = independent(*inputs, 2e-11)
    return {
        "entries": column.size,
        "screen_loss_derivative_jax": adjoint,
        "screen_loss_derivative_lsoda": fine_slope,
        "loss_richardson_vs_jax_relative_by_outer_step_K": fd_errors,
        "column_jax_vs_lsoda_relative": float(
            np.linalg.norm(column - fine) / np.linalg.norm(fine)
        ),
        "column_lsoda_refinement_relative": float(
            np.linalg.norm(coarse - fine) / np.linalg.norm(fine)
        ),
        "loss_jax_vs_lsoda_relative": abs(adjoint - fine_slope) / abs(fine_slope),
        "loss_lsoda_refinement_relative": abs(coarse_slope - fine_slope)
        / abs(fine_slope),
        "versions": {p: version(p) for p in ("scipy", "jax", "diffrax", "numpy")},
        "fixture_sha256": hashlib.sha256(
            (ROOT / "python/tests/test_oed1.py").read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
