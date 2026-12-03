"""Offline OED-1: prescribed stage-2 boundary and four object enthalpies (SI)."""

from functools import lru_cache
from typing import NamedTuple

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from .materials import _segment, load_nist
from .thermal import SIGMA, _JumpKvaerno5, _RoundoffAwareChord

KNOTS_K = (4.0, 15.0, 60.0, 300.0)
COPPER_MASS_KG = 0.972
CONTACT_REFERENCE_W_K = 1.0
_LOG_KNOTS = np.log(KNOTS_K)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)
_GL_X, _GL_W = (_GL_X + 1.0) * 0.5, _GL_W * 0.5


class ThermalRun(NamedTuple):
    temperatures_k: jax.Array  # heater, copper top, copper mid, copper bottom
    states_j: jax.Array  # H_heater, H_top, H_mid, H_bot, E_h, E_B, E_qc
    ok: jax.Array
    accepted: jax.Array
    rejected: jax.Array


def _log_interval(t):
    return (t >= KNOTS_K[1]).astype(jnp.int32) + (t >= KNOTS_K[2]).astype(jnp.int32)


def _log_spline(values, t):
    # Continue the first/last interval if an external offset pushes the contact
    # mean outside the knot support; no material property is evaluated there.
    i = _log_interval(t)
    knots = jnp.asarray(_LOG_KNOTS)
    f = (jnp.log(t) - knots[i]) / (knots[i + 1] - knots[i])
    return values[i] + f * (values[i + 1] - values[i])


@lru_cache(maxsize=1)
def _copper():
    return load_nist("ofhc_rrr100")


@lru_cache(maxsize=1)
def _full_cell_quadrature():
    """Static positions/weights; only the log-spline multiplier depends on theta."""
    curve = _copper()._cp
    a, b = curve.t[:-1], curve.t[1:]
    cell = np.searchsorted(KNOTS_K[1:-1], a, side="right")
    points = a[:, None] + (b - a)[:, None] * _GL_X
    f = (np.log(points) - _LOG_KNOTS[cell, None]) / np.diff(_LOG_KNOTS)[cell, None]
    cp = curve.y[:-1, None] + (curve.y[1:] - curve.y[:-1])[:, None] * _GL_X
    return cell, f, (b - a)[:, None] * _GL_W * cp


def _prefix_enthalpy(alpha, *, at_15=False):
    # On a 0.01 K cell cp_nom is linear and exp(spline) is a power law.
    # Four-point Gauss–Legendre integrates their product to roundoff on this
    # grid for the OED perturbations, without interpolating the corrected cp.
    i, f, w = map(jnp.asarray, _full_cell_quadrature())
    cells = jnp.sum(
        w * jnp.exp(alpha[i, None] + f * (alpha[i + 1] - alpha[i])[:, None]), -1
    )
    zero = jnp.zeros(1, dtype=alpha.dtype)
    if at_15:
        # Set the numerical reference to 15 K, summing independently on each
        # side. In particular alpha[0] cannot affect any warm state or its
        # adaptive error scale through an arbitrary additive enthalpy offset.
        below = round((KNOTS_K[1] - KNOTS_K[0]) / _copper()._cp.step)
        return jnp.concatenate(
            (-jnp.cumsum(cells[:below][::-1])[::-1], zero, jnp.cumsum(cells[below:]))
        )
    return jnp.concatenate((zero, jnp.cumsum(cells)))


def _partial_cell(alpha, a, b, cp_a, cp_b):
    # Integrate a signed subinterval inside one NIST cell, possibly right-to-left.
    d = (b - a)[..., None]
    t = a[..., None] + d * _GL_X
    cp = cp_a[..., None] + (cp_b - cp_a)[..., None] * _GL_X
    return (b - a) * jnp.sum(cp * _GL_W * jnp.exp(_log_spline(alpha, t)), axis=-1)


def _cell_geometry(i, t, right):
    curve = _copper()._cp
    knots, cp = jnp.asarray(curve.t), jnp.asarray(curve.y)
    lo, hi = knots[i], knots[i + 1]
    low, high = cp[i], cp[i + 1]
    cp_t = low + (t - lo) / (hi - lo) * (high - low)
    return jnp.where(right, hi, lo), jnp.where(right, high, low), cp_t


def _specific_enthalpy(t, alpha, prefix):
    curve = _copper()._cp
    knots = jnp.asarray(curve.t)
    i = _segment(knots, t, curve.step)
    right = (t - knots[i]) > (knots[i + 1] - t)
    a, cp_a, cp_t = _cell_geometry(i, t, right)
    return prefix[i + right] + _partial_cell(alpha, a, t, cp_a, cp_t)


@jax.custom_jvp
def _temperature(h, alpha, prefix):
    """Invert the per-kg enthalpy, with endpoint-local arithmetic."""
    i = _segment(prefix, h)
    curve = _copper()._cp
    t, cp = jnp.asarray(curve.t), jnp.asarray(curve.y)
    lo, hi = t[i], t[i + 1]
    left, right = h - prefix[i], prefix[i + 1] - h
    from_right = right < left
    frac = jnp.where(from_right, right, left) / (prefix[i + 1] - prefix[i])
    cp_lo, cp_hi = cp[i], cp[i + 1]
    a, b = jnp.where(from_right, cp_hi, cp_lo), jnp.where(from_right, cp_lo, cp_hi)
    # Seed with the stable quadratic inverse using the *nominal* linear cp;
    # only the Newton correction determines the corrected-cp solution.
    f = frac * (a + b) / (a + jnp.sqrt((1.0 - frac) * a**2 + frac * b**2))
    anchor = jnp.where(from_right, hi, lo)
    d = jnp.where(from_right, -right, left)
    temp = anchor + jnp.where(from_right, -1.0, 1.0) * f * (hi - lo)
    for _ in range(2):
        cp_t = cp_lo + (temp - lo) / (hi - lo) * (cp_hi - cp_lo)
        err = _partial_cell(alpha, anchor, temp, a, cp_t) - d
        temp = jnp.clip(temp - err / (cp_t * jnp.exp(_log_spline(alpha, temp))), lo, hi)
    return temp


@_temperature.defjvp
def _temperature_jvp(primals, tangents):
    h, alpha, prefix = primals
    dh, dalpha, dprefix = tangents
    t = _temperature(h, alpha, prefix)
    curve = _copper()._cp
    knots = jnp.asarray(curve.t)
    i = _segment(knots, t, curve.step)
    right = (t - knots[i]) > (knots[i + 1] - t)
    a, cp_a, cp_t = _cell_geometry(i, t, right)
    # dH/dalpha at fixed T is the prefix tangent plus the integral of
    # cp_eff(T') * (hat_basis(log(T')) @ dalpha).  Differentiate neither the
    # table-search path nor the iterations of the inverse.
    dlocal = jax.jvp(lambda x: _partial_cell(x, a, t, cp_a, cp_t), (alpha,), (dalpha,))[
        1
    ]
    cp_eff = cp_t * jnp.exp(_log_spline(alpha, t))
    return t, (dh - dprefix[i + right] - dlocal) / cp_eff


def make_forward(
    times_s, jump_ts, *, rtol=5e-13, atol=1e-13, max_steps=8192, initial_k=297.0
):
    """Build ``forward(theta, assembly, forcing)``; JIT once per static grid/schedule.

    ``theta`` (17): alpha[4], beta[4], ln(G_h-f), ln(k scale), ln(epsA),
    ln(G_wire), B0 [W], screen/intercept/stage-2 offsets [K], power gain error.
    Actual prescribed temperatures are nominal + offset; power is nominal *
    (1 + error). Radiation acts on copper top, wiring on heater, B0 on copper
    bottom. Contact is 1 W/K times exp(beta spline at arithmetic mean T).

    ``assembly`` (6): copper masses top/mid/bottom [kg], heater heat capacity
    [J/K], Fourier A/L top–mid and mid–bottom [m]. ``forcing`` (time,4): T2,
    screen, intercept [K] linearly reconstructed, and physical power [W]
    right-held. ``jump_ts`` supplies all changed power sample times, optionally
    with extra scheduled times at which power does not change.

    All enthalpies reference 4 K; E_h and E_B are signed inputs and E_qc is
    signed heat leaving the object. Out-of-support dynamic states invalidate
    the run (``ok=False``, NaN histories); offsets only impose positivity on
    external temperatures. Select floating fields when calling JAX AD.
    """
    times = np.asarray(times_s, dtype=np.float64)
    init = np.asarray(initial_k, dtype=np.float64)
    if init.ndim == 0:
        init = np.broadcast_to(init, (4,))
    if (
        times.ndim != 1
        or times.size < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("times_s must be finite and strictly increasing")
    if init.shape != (4,) or not np.all((init >= KNOTS_K[0]) & (init <= KNOTS_K[-1])):
        raise ValueError(
            "initial_k must provide one or four temperatures in [4, 300] K"
        )
    if (
        not np.isfinite([rtol, atol, max_steps]).all()
        or min(rtol, atol, max_steps) <= 0
    ):
        raise ValueError("solver controls must be finite and positive")
    jumps = tuple(sorted({float(j) for j in jump_ts}))
    if not all(np.isfinite(j) and times[0] <= j <= times[-1] for j in jumps):
        raise ValueError("jump times must be finite and in the solve interval")
    jumps = tuple(j for j in jumps if j > times[0])
    scheduled = np.isin(times[1:], jumps)
    copper = _copper()
    # The dynamic forcing may have a slope break at any sample, independent
    # of the power-jump schedule. End steps at each sample. Kvaerno's stage
    # beyond t1 must continue the interval's linear forcing, not sample the
    # next segment, to preserve smooth-step accuracy and sensitivities.
    continuous_cuts = times[1:-1][~scheduled[:-1]]
    controller = dfx.ClipStepSizeController(
        dfx.PIDController(rtol=rtol, atol=atol, pcoeff=0.25, icoeff=0.8),
        step_ts=continuous_cuts if continuous_cuts.size else None,
        jump_ts=jumps or None,
    )
    chord = _RoundoffAwareChord(rtol=max(rtol, 1e-8), atol=max(atol, 1e-9))
    solver = _JumpKvaerno5(
        jumps=tuple(map(float, np.union1d(times[1:], jumps))), root_finder=chord
    )

    def support(assembly, prefix):
        return jnp.stack(
            (
                jnp.concatenate((jnp.zeros(1), assembly[:3] * prefix[0])),
                jnp.concatenate(
                    (
                        assembly[3:4] * (KNOTS_K[-1] - KNOTS_K[0]),
                        assembly[:3] * prefix[-1],
                    )
                ),
            )
        )

    def decode(h, assembly, alpha, prefix, bounds):
        # During rejected stages use a finite evaluation at the nearest
        # physical endpoint. No clipping is applied to saved enthalpies;
        # every accepted endpoint and observation is checked below.
        lower, upper = bounds
        safe = jnp.where(h < lower, lower, jnp.where(h > upper, upper, h))
        specific = safe[..., 1:] / assembly[:3]
        # Correct the roundoff of (m * prefix[end]) / m, preserving the JVP.
        specific += jax.lax.stop_gradient(
            jnp.where(
                safe[..., 1:] == lower[1:],
                prefix[0] - specific,
                jnp.where(safe[..., 1:] == upper[1:], prefix[-1] - specific, 0.0),
            )
        )
        t_cu = _temperature(specific, alpha, prefix)
        heater = KNOTS_K[0] + safe[..., :1] / assembly[3]
        return jnp.concatenate((heater, t_cu), axis=-1)

    def rhs(t, state, args):
        (assembly, prescribed, alpha, beta, coeff, b0, prefix, bounds), held_until = (
            args
        )
        grid = jnp.asarray(times)
        u = jnp.minimum(t, held_until)
        i = _segment(grid, u)
        frac = (t - grid[i]) / (grid[i + 1] - grid[i])
        delta = prescribed[i + 1, :3] - prescribed[i, :3]
        ext = prescribed[i, :3] + frac * delta
        t2, screen, intercept = jnp.where(ext > 0, ext, prescribed[i + 1, :3])
        power = prescribed[i, 3]
        th, top, _, bot = temp = decode(state[:4], assembly, alpha, prefix, bounds)
        ghf, k_scale, eps_a, g_wire = coeff
        q_ht = ghf * (th - top)
        q_tm, q_mb = (
            k_scale
            * assembly[4:]
            * copper.conductivity_difference(temp[1:3], temp[2:4])
        )
        qc = (
            CONTACT_REFERENCE_W_K
            * jnp.exp(_log_spline(beta, (bot + t2) * 0.5))
            * (bot - t2)
        )
        rad = eps_a * SIGMA * (screen - top) * (screen + top) * (screen**2 + top**2)
        wire = g_wire * (intercept - th)
        return jnp.stack(
            (
                power + wire - q_ht,
                q_ht + rad - q_tm,
                q_tm - q_mb,
                q_mb + b0 - qc,
                power,
                rad + wire + b0,
                qc,
            )
        )

    def diagnostic(_, state, args):
        h = state[:4]
        lower, upper = args[0][-1]
        valid = jnp.all(jnp.isfinite(state)) & jnp.all((h >= lower) & (h <= upper))
        return jax.lax.stop_gradient(valid.astype(state.dtype))

    def forward(theta, assembly, forcing):
        theta, assembly, forcing = (
            jnp.asarray(x, dtype=jnp.float64) for x in (theta, assembly, forcing)
        )
        if (
            theta.shape != (17,)
            or assembly.shape != (6,)
            or forcing.shape != (len(times), 4)
        ):
            raise ValueError(
                "expected theta (17,), assembly (6,), and forcing (time,4)"
            )
        offsets = theta[jnp.array([15, 13, 14])]
        ext = forcing[:, :3] + offsets
        power = forcing[:, 3] * (1.0 + theta[16])
        valid = jnp.all(jnp.isfinite(theta)) & jnp.all(jnp.isfinite(assembly))
        valid &= jnp.all(assembly > 0) & (
            jnp.abs(jnp.sum(assembly[:3]) - COPPER_MASS_KG) <= 1e-12
        )
        valid &= jnp.all(jnp.isfinite(ext) & (ext > 0)) & jnp.all(
            jnp.isfinite(power) & (power >= 0)
        )
        valid &= (theta[16] >= -1) & jnp.all(forcing[:, 3] >= 0)
        valid &= jnp.all((forcing[1:, 3] == forcing[:-1, 3]) | jnp.asarray(scheduled))

        assembly = jnp.where(
            valid, assembly, jnp.array([0.324, 0.324, 0.324, 1, 0.01, 0.01])
        )
        theta = jnp.where(valid, theta, jnp.zeros_like(theta))
        prescribed = jnp.column_stack(
            (jnp.where(valid, ext, init[-1]), jnp.where(valid, power, 0.0))
        )
        alpha, beta = theta[:4], theta[4:8]
        coeff = jnp.exp(theta[8:12])
        prefix = _prefix_enthalpy(alpha, at_15=True)
        bounds = support(assembly, prefix)
        cu_h0 = assembly[:3] * _specific_enthalpy(jnp.asarray(init[1:]), alpha, prefix)
        heater_h0 = assembly[3:4] * (init[0] - KNOTS_K[0])
        y0 = jnp.concatenate((heater_h0, cu_h0, jnp.zeros(3, dtype=theta.dtype)))
        args = (assembly, prescribed, alpha, beta, coeff, theta[12], prefix, bounds)
        result = dfx.diffeqsolve(
            dfx.ODETerm(rhs),
            solver,
            t0=times[0],
            t1=times[-1],
            dt0=min(0.01, times[1] - times[0]),
            y0=y0,
            args=(args, jnp.inf),
            saveat=dfx.SaveAt(
                subs=(
                    dfx.SubSaveAt(ts=jnp.asarray(times)),
                    dfx.SubSaveAt(steps=True, fn=diagnostic),
                )
            ),
            stepsize_controller=controller,
            adjoint=dfx.DirectAdjoint(),
            max_steps=max_steps,
            throw=False,
        )
        states, accepted_valid = result.ys
        ok = valid & (result.result == dfx.RESULTS.successful)
        ok &= jnp.all(jnp.where(jnp.isfinite(result.ts[1]), accepted_valid == 1, True))
        h = states[:, :4]
        ok &= jnp.all(jnp.isfinite(states)) & jnp.all(
            (h >= bounds[0]) & (h <= bounds[1])
        )
        temp = decode(
            jnp.where(jnp.isfinite(h), h, 0.0), assembly, alpha, prefix, bounds
        )
        temp = temp.at[0].set(init)
        ok &= jnp.all(jnp.isfinite(temp) & (temp >= KNOTS_K[0]) & (temp <= KNOTS_K[-1]))
        states = states.at[:, 1:4].add(-bounds[0, 1:])  # reported reference is 4 K
        return ThermalRun(
            jnp.where(ok, temp, jnp.nan),
            jnp.where(ok, states, jnp.nan),
            ok,
            result.stats["num_accepted_steps"],
            result.stats["num_rejected_steps"],
        )

    return forward
