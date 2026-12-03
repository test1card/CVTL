from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvtl_v2.thermal import solve


def _timed(fun, x):
    start = perf_counter()
    compiled = jax.jit(fun).lower(x).compile()
    compile_s = perf_counter() - start
    jax.block_until_ready(compiled(x))
    start = perf_counter()
    result = jax.block_until_ready(compiled(x))
    return result, compiled, compile_s, perf_counter() - start


def _central(fun, x):
    # Same integration grid/tolerances for all perturbations; symmetric Richardson
    # removes the O(eps^2) truncation term without following the AD computation.
    scales = np.array([2e-4, 4e-4, 2e-4, 2e-4])
    derivatives = []
    for i, scale in enumerate(scales):
        dp = np.eye(4)[i] * scale
        wide = (np.asarray(fun(x + dp)) - np.asarray(fun(x - dp))) / (2 * scale)
        narrow = (np.asarray(fun(x + 0.5 * dp)) - np.asarray(fun(x - 0.5 * dp))) / scale
        derivatives.append((4 * narrow - wide) / 3)
    return np.stack(derivatives, axis=-1)


@pytest.fixture(scope="module")
def differentiated_cooldown(bench_b):
    x = jnp.asarray(bench_b.parameters)
    indices = np.searchsorted(bench_b.times_s,
                              [8, 12, 24, 60, 90, 120, 165, 185, 210, 245, 275, 300, 450])

    def forward(parameters):
        return solve(bench_b.model, parameters, bench_b.initial_k, bench_b.times_s,
                     rtol=1e-11, atol=1e-13).temperatures_k[:, :3]

    def predictions(parameters):
        return forward(parameters)[indices]

    def loss_from_temperature(temp):
        # Fixed, non-fitted synthetic reference, scale temperatures into [0,1].
        return jnp.sum(((temp - 5.0) / 300.0) ** 2)

    def loss(parameters):
        return loss_from_temperature(predictions(parameters))

    _, compiled, comp_s, run_s = _timed(forward, x)
    print(f"JIT forward compile {comp_s:.6g} s; synchronized steady execution {run_s:.6g} s")
    return x, predictions, loss, lambda p: compiled(p)[indices], loss_from_temperature


def test_jacfwd_vs_central(differentiated_cooldown):
    x, predictions, _, evaluate, _ = differentiated_cooldown
    auto, _, compile_s, run_s = _timed(jax.jacfwd(predictions), x)
    fd = _central(evaluate, x)
    denominator = np.linalg.norm(fd, axis=(0, 1))
    rel = np.linalg.norm(auto - fd, axis=(0, 1)) / denominator
    print(f"jacfwd rel by parameter {rel.tolist()}, compile {compile_s:.6g} s, run {run_s:.6g} s")
    assert np.isfinite(auto).all() and np.all(denominator > 0)
    assert np.max(rel) < 1e-5


def test_grad_vs_central(differentiated_cooldown):
    x, _, loss, evaluate, loss_from_temperature = differentiated_cooldown
    auto, _, compile_s, run_s = _timed(jax.grad(loss), x)
    fd = _central(lambda p: loss_from_temperature(evaluate(p)), x)
    rel = np.abs(auto - fd) / np.abs(fd)
    print(f"grad rel by parameter {rel.tolist()}, compile {compile_s:.6g} s, run {run_s:.6g} s")
    assert np.isfinite(auto).all() and np.all(np.abs(fd) > 0)
    assert np.max(rel) < 1e-5
