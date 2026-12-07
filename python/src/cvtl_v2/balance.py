"""Finite-window budgets from integrated state, with no sample quadrature."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class WindowBalance(NamedTuple):
    length_s: jax.Array
    e_h_j: jax.Array
    e_h_ode_j: jax.Array
    e_b_object_j: jax.Array
    delta_h_object_j: jax.Array
    e_qc_j: jax.Array
    qc_w: jax.Array
    object_residual_w: jax.Array
    delta_h2_j: jax.Array | None
    e_b2_j: jax.Array | None
    e_q2_j: jax.Array | None
    n_w: jax.Array | None
    q2_w: jax.Array | None
    total_residual_w: jax.Array | None


def _windows(windows_s):
    windows = np.asarray(windows_s, dtype=np.float64)
    if (windows.ndim != 2 or windows.shape[1] != 2 or len(windows) == 0
            or not np.isfinite(windows).all() or np.any(windows[:, 1] <= windows[:, 0])):
        raise ValueError("provide positive finite [a, b] windows in seconds")
    if np.any(windows[:, 1] - windows[:, 0] < 1e-12):
        raise ValueError("window length below 1e-12 s grid resolution")
    return windows


def solve_windows(model, parameters, initial_k, times_s, windows_s, **solver_options):
    """Add arbitrary window endpoints to the solve, then return (run, balances)."""
    from .thermal import solve

    windows = _windows(windows_s)
    times = np.asarray(times_s, dtype=np.float64)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("invalid time grid")
    if windows.min() < times[0] or windows.max() > times[-1]:
        raise ValueError("windows outside solve interval")
    merged = np.union1d(times, windows)
    # Coalesce floating-point near-duplicates within 1e-12 s against the last kept point:
    # priority: solve endpoints {times[0], times[-1]} > window endpoints > interior grid knots.
    win_set = set(np.unique(windows.ravel()).tolist())
    end_set = {float(times[0]), float(times[-1])}
    if merged.size > 1 and np.any(np.diff(merged) < 1e-12):
        def _prio(t_val: float) -> int:
            if t_val in end_set:
                return 2
            if t_val in win_set:
                return 1
            return 0

        kept = [float(merged[0])]
        for t_raw in merged[1:]:
            t_cur = float(t_raw)
            if t_cur - kept[-1] < 1e-12:
                if _prio(t_cur) > _prio(kept[-1]):
                    kept[-1] = t_cur
            else:
                kept.append(t_cur)
        merged = np.asarray(kept, dtype=np.float64)
    run = solve(model, parameters, initial_k, merged, **solver_options)
    return run, window_balance(model, run, windows)


def window_balance(model, run, windows_s):
    """Use any [a,b] whose two ends were supplied as save times to solve()."""
    windows = _windows(windows_s)
    ends = jnp.asarray(windows)
    i = jnp.clip(jnp.searchsorted(run.times_s, ends), 0, len(run.times_s) - 1)
    i_prev = jnp.maximum(i - 1, 0)
    use_prev = jnp.abs(run.times_s[i_prev] - ends) < jnp.abs(run.times_s[i] - ends)
    i = jnp.where(use_prev, i_prev, i)
    supported = jnp.all(jnp.abs(run.times_s[i] - ends) <= 1e-12, axis=1)
    if not isinstance(supported, jax.core.Tracer) and not bool(jnp.all(supported)):
        raise ValueError("window endpoints must be present in the solve's save times")
    change = run.states_j[i[:, 1]] - run.states_j[i[:, 0]]
    change = jnp.where(supported[:, None], change, jnp.nan)
    a, b = ends.T
    length = b - a
    e_h = jnp.where(supported, model.heater_w.held_energy(a, b), jnp.nan)
    e_h_ode, e_b, e_qc = change[:, model.n_state:model.n_state + 3].T
    delta_obj = jnp.sum(change[:, :model.n_object], axis=1)
    obj_res = (e_h + e_b - delta_obj - e_qc) / length
    if model.coupled:
        delta_h2 = change[:, model.n_object]
        e_b2, e_q2 = change[:, -2:].T
        net = (e_h - delta_obj - delta_h2) / length
        total = (e_h + e_b + e_b2 - e_q2 - delta_obj - delta_h2) / length
        return WindowBalance(length, e_h, e_h_ode, e_b, delta_obj, e_qc, e_qc / length,
                             obj_res, delta_h2, e_b2, e_q2, net, e_q2 / length, total)
    return WindowBalance(length, e_h, e_h_ode, e_b, delta_obj, e_qc, e_qc / length,
                         obj_res, None, None, None, None, None, None)
