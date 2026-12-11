"""Numerical gates for the offline OED-1 thermal model."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvtl_v2._oed_thermal import (
    KNOTS_K,
    _prefix_enthalpy,
    _specific_enthalpy,
    _temperature,
    make_forward,
)
from cvtl_v2.materials import load_nist


def _timed(fun, *args):
    start = perf_counter()
    compiled = jax.jit(fun).lower(*args).compile()
    compile_s = perf_counter() - start
    jax.block_until_ready(compiled(*args))
    start = perf_counter()
    result = jax.block_until_ready(compiled(*args))
    return compiled, result, compile_s, perf_counter() - start


def _central(evaluate, x, steps):
    # Richardson-extrapolated central differences from independent primal solves.
    rows = []
    for axis, step in zip(np.eye(len(x)), steps, strict=True):
        direction = axis * step
        wide = (evaluate(x + direction) - evaluate(x - direction)) / (2 * step)
        narrow = (evaluate(x + direction / 2) - evaluate(x - direction / 2)) / step
        rows.append((4 * narrow - wide) / 3)
    return np.stack(rows, axis=-1)


@pytest.fixture(scope="module")
def cooldown():
    times = np.arange(901.0)
    jumps = (9.0, 17.0, 36.0, 60.0, 350.0, 362.0, 460.0, 501.0, 900.0)
    t2 = np.interp(
        times, (0, 40, 100, 220, 380, 490, 900), (300, 240, 145, 55, 10, 4, 4)
    )
    screen = np.interp(times, (0, 50, 180, 640, 900), (295, 200, 125, 69, 68))
    intercept = np.interp(times, (0, 90, 280, 500, 900), (297, 160, 47, 7, 5))
    power = np.zeros_like(times)
    power[9:17], power[36:60], power[350:362], power[460:501], power[-1] = (
        2,
        4,
        0.8,
        2,
        2,
    )
    forcing = jnp.asarray(np.column_stack((t2, screen, intercept, power)))
    theta = jnp.array(
        [
            0.13,
            -0.07,
            0.11,
            -0.05,
            0.18,
            0.05,
            0.37,
            0.58,
            *np.log([1.3, 0.92, 0.017, 0.032]),
            0.09,
            0.11,
            -0.09,
            -0.025,
            0.023,
        ]
    )
    assembly = jnp.array([0.36, 0.32, 0.292, 3.2, 0.015, 0.019])
    forward = make_forward(times, jumps)
    compiled, result, ct, rt = _timed(forward, theta, assembly, forcing)
    print(
        f"forward compile={ct:.3f}s warmed={rt:.3f}s; "
        f"steps accepted={result.accepted} rejected={result.rejected}"
    )
    assert result.ok
    return times, forward, theta, assembly, forcing, compiled, result


def test_balance_and_warm_forward(cooldown):
    times, _, theta, assembly, forcing, compiled, result = cooldown
    temp, y = map(np.asarray, (result.temperatures_k, result.states_j))
    assert temp.shape == (len(times), 4) and y.shape == (len(times), 7)
    assert temp.dtype == y.dtype == np.float64
    np.testing.assert_array_equal(temp[0], np.full(4, 297.0))
    assert 4.0 < temp.min() < 5.0 and 297.0 <= temp.max() <= 300.0
    worst = {}
    for dt in (6, 12, 24, 900):
        dy = y[dt:] - y[:-dt]
        closure_w = (dy[:, :4].sum(axis=1) - dy[:, 4] - dy[:, 5] + dy[:, 6]) / dt
        # Also independently integrate the nominal hold column, including the
        # final instant's jump that must add no energy to this solve.
        heater = np.r_[
            0.0, np.cumsum(np.asarray(forcing[:-1, 3]) * (1 + float(theta[16])))
        ]
        hold_w = (dy[:, 4] - (heater[dt:] - heater[:-dt])) / dt
        worst[dt] = (float(np.max(np.abs(closure_w))), float(np.max(np.abs(hold_w))))
    print(f"worst (closure, exact power integral) residual W by window s: {worst}")
    assert np.max(list(worst.values())) < 1e-6

    # Change runtime arrays without recompiling. A zero-power scenario can use
    # exactly the same scheduled jump list and has identically zero E_h.
    other = compiled(
        theta.at[15].set(0.06), assembly.at[4].set(0.004), forcing.at[:, 3].set(0)
    )
    assert other.ok
    np.testing.assert_array_equal(other.states_j[:, 4], 0)
    bad = compiled(theta, assembly, forcing.at[2, 3].set(1))
    assert not bad.ok and np.isnan(bad.states_j).all()


def test_thermal_jacfwd_and_grad(cooldown):
    _, forward, theta, assembly, forcing, compiled, _ = cooldown
    ind = np.array(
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
    weight = jnp.array([1.3, 0.9, 0.5, 0.2])
    scale = jnp.where(jnp.asarray(ind) < 430, 300.0, 15.0)[:, None]

    def prediction(th, asm, signal):
        return forward(th, asm, signal).temperatures_k[ind]

    def loss_from_prediction(pred):
        return jnp.sum(((pred - 2) / scale) ** 2 * weight)

    def loss(th, asm, signal):
        return loss_from_prediction(prediction(th, asm, signal))

    _, jac, jc, jt = _timed(jax.jacfwd(prediction), theta, assembly, forcing)
    _, grad, gc, gt = _timed(jax.grad(loss), theta, assembly, forcing)

    def evaluate(th):
        pred = compiled(th, assembly, forcing).temperatures_k[ind]
        return np.r_[np.asarray(pred).ravel(), float(loss_from_prediction(pred))]

    steps = np.full(len(theta), 0.01)
    # The independent LSODA screen tangent in formal/identifiability/OED_SENSITIVITY.md
    # supports the 20 mK outer perturbation for this coordinate.
    steps[13] = 0.02
    fd = _central(evaluate, theta, steps)
    values, scalar = fd[:-1].reshape(jac.shape), fd[-1]
    jac_denom = np.linalg.norm(values, axis=(0, 1))
    assert np.all(jac_denom > 0) and np.all(np.abs(scalar) > 0)
    jac_error = np.linalg.norm(jac - values, axis=(0, 1)) / jac_denom
    grad_error = np.abs(grad - scalar) / np.abs(scalar)
    print(f"jacfwd rel={jac_error.tolist()} compile={jc:.3f}s warmed={jt:.3f}s")
    print(f"grad rel={grad_error.tolist()} compile={gc:.3f}s warmed={gt:.3f}s")
    assert np.max(jac_error) < 1e-5 and np.max(grad_error) < 1e-5


def test_enthalpy_against_power_law_primitive():
    # Independent long-double cell integrals of (c0 + slope*(T-a)) * T**p.
    # The true table has no interpolated effective-cp curve.
    cu = load_nist("ofhc_rrr100")
    t, cp = (np.asarray(x, dtype=np.longdouble) for x in (cu._cp.t, cu._cp.y))
    log_k = np.log(np.array(KNOTS_K, dtype=np.longdouble))
    alpha = np.array([-0.8, 0.3, -0.52, 1.0], dtype=np.float64)
    a = t[:-1]
    i = np.searchsorted(log_k[1:-1], np.log(a), side="right")
    p = np.diff(alpha.astype(np.longdouble))[i] / np.diff(log_k)[i]
    factor = np.exp(alpha[i] + p * (np.log(a) - log_k[i]))
    slope = np.diff(cp) / np.diff(t)

    def analytic(end, index):
        left, exponent = a[index], p[index]
        x = np.log1p((end - left) / left)

        def integral(exponent):
            return np.expm1(exponent * x) / exponent

        q = integral(exponent + 1)
        r = integral(exponent + 2)
        return factor[index] * left * (cp[index] * q + slope[index] * left * (r - q))

    expected_prefix = np.r_[
        np.longdouble(0), np.cumsum(analytic(t[1:], np.arange(len(a))))
    ]
    test_t = np.array(
        [
            4,
            4.00012,
            4.51,
            14.999,
            15,
            15.001,
            16.23,
            58.884,
            59.999,
            60,
            60.001,
            129.726,
            297,
            299.994,
            300,
        ]
    )
    cell = np.clip(np.searchsorted(t, test_t, side="right") - 1, 0, len(t) - 2)
    expected = expected_prefix[cell] + analytic(test_t, cell)
    jalpha = jnp.asarray(alpha)
    prefix = jax.jit(_prefix_enthalpy)(jalpha)
    h = jax.jit(_specific_enthalpy)(jnp.asarray(test_t), jalpha, prefix)
    inv = jax.jit(_temperature)(h, jalpha, prefix)
    integral_err = float(np.max(np.abs(h - expected.astype(float))))
    inverse_err = float(np.max(np.abs(inv - test_t)))
    print(
        f"enthalpy primitive max |error|={integral_err:.6g} J/kg; inverse={inverse_err:.6g} K"
    )
    np.testing.assert_allclose(prefix, expected_prefix, rtol=2e-14, atol=1e-15)
    np.testing.assert_allclose(h, expected, rtol=2e-14, atol=1e-15)
    assert inverse_err < 2e-12


@pytest.mark.parametrize(
    "temperature,external,offset,b0", [(4, 4, -0.04, 0.13), (299.95, 300, 0.09, 0.01)]
)
def test_physical_offsets_at_material_ends(temperature, external, offset, b0):
    times = np.array([0.0, 0.002, 0.01, 0.05])
    forward = jax.jit(make_forward(times, (), initial_k=(temperature,) * 4))
    theta = jnp.zeros(17).at[10:12].set(-7.0).at[12].set(b0).at[15].set(offset)
    signal = jnp.tile(
        jnp.array([external, temperature, temperature, 0.0]), (len(times), 1)
    )
    assembly = jnp.array([0.36, 0.32, 0.292, 3.2, 0.006, 0.014])
    run = forward(theta, assembly, signal)
    assert run.ok
    assert np.sign(run.states_j[-1, 6]) == -np.sign(offset)
    assert np.all((run.temperatures_k >= 4) & (run.temperatures_k <= 300))
    assert run.temperatures_k[-1, 3] > temperature
