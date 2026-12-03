"""Deterministic enthalpy dynamics (SI); no equipment or observation estimator."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .materials import Material

SIGMA = 5.670374419e-8  # W m^-2 K^-4
STAGE2_BOUNDARY = "stage2_boundary"
COUPLED_STAGE2 = "coupled_stage2"


@dataclass(frozen=True)
class Signal:
    """Finite right-held or piecewise-linear prescribed time series (seconds)."""

    times_s: tuple[float, ...]
    values: tuple[float, ...]
    previous: bool = False

    def __post_init__(self):
        t, y = np.asarray(self.times_s, dtype=float), np.asarray(self.values, dtype=float)
        if (t.ndim != 1 or t.size == 0 or t.shape != y.shape
                or not np.isfinite(t).all() or not np.isfinite(y).all()
                or np.any(np.diff(t) <= 0)):
            raise ValueError("invalid prescribed signal")
        object.__setattr__(self, "times_s", tuple(t))
        object.__setattr__(self, "values", tuple(y))

    def __call__(self, t):
        knots = jnp.asarray(self.times_s, dtype=jnp.float64)
        y = jnp.asarray(self.values, dtype=jnp.float64)
        if self.previous:
            return y[jnp.clip(jnp.searchsorted(knots, t, side="right") - 1, 0, y.size - 1)]
        return jnp.interp(t, knots, y)

    @property
    def jump_ts(self):
        if self.previous:
            return tuple(t for i, t in enumerate(self.times_s) if i and
                         self.values[i] != self.values[i - 1])
        return ()

    def held_energy(self, a, b):
        """Exact integral on the overlap of each right-held segment and [a,b]."""
        if not self.previous:
            raise ValueError("held_energy requires previous reconstruction")
        a, b = jnp.asarray(a, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)
        cuts = jnp.asarray(self.times_s[1:], dtype=jnp.float64)
        left = jnp.concatenate((jnp.array([-jnp.inf]), cuts))
        right = jnp.concatenate((cuts, jnp.array([jnp.inf])))
        overlap = jnp.maximum(0, jnp.minimum(b[..., None], right) - jnp.maximum(a[..., None], left))
        return overlap @ jnp.asarray(self.values, dtype=jnp.float64)


@dataclass(frozen=True)
class Link:
    """Conductive link with A/L in m and a verified conductivity curve."""

    material: Material
    area_over_length_m: float


@dataclass(frozen=True)
class BackgroundPath:
    """Prescribed temperature at the far end of a path to one object node."""

    node: int
    source_k: Signal
    emissivity_area_m2: float = 0.0
    conductance_w_k: float = 0.0


@dataclass(frozen=True)
class Model:
    """Fixed topology; parametric masses are fixed masses + m_cu times fractions.

    The parameter vector is (m_cu [kg], G_c [W/K], k_cu_scale [1], B_f [W]).
    G_c is multiplied by contact_shape(T_avg); B_f is a constant object input
    distributed by background_fractions, in addition to background_paths.
    In coupled mode stage2_background_w is the additive/reference-relative B2
    for the specified cooling law Q2(T1,T2); stage2_mass_kg * cp gives C2.
    """

    materials: tuple[Material, ...]
    mass_fractions: tuple[float, ...]
    links: tuple[Link, ...]
    heater_w: Signal
    mode: str
    stage2_k: Signal | None = None
    fixed_masses_kg: tuple[float, ...] | None = None
    background_fractions: tuple[float, ...] | None = None
    background_paths: tuple[BackgroundPath, ...] = ()
    contact_shape: Callable | None = None
    stage2_material: Material | None = None
    stage2_mass_kg: float | None = None
    stage1_k: Signal | None = None
    cooling_w: Callable | None = None
    stage2_background_w: float | None = None

    @property
    def n_object(self):
        return len(self.materials)

    @property
    def coupled(self):
        return self.mode == COUPLED_STAGE2

    @property
    def n_state(self):
        return self.n_object + int(self.coupled)

    def __post_init__(self):
        n = self.n_object
        if n < 1 or len(self.links) != n - 1:
            raise ValueError("provide at least one object node and one link per neighboring pair")
        for name, default, normalize in (
            ("mass_fractions", None, True), ("fixed_masses_kg", (0.0,) * n, False),
            ("background_fractions", (1.0,) + (0.0,) * (n - 1), True),
        ):
            raw = getattr(self, name)
            v = np.asarray(default if raw is None else raw, dtype=float)
            if v.shape != (n,) or not np.isfinite(v).all() or np.any(v < 0):
                raise ValueError(f"invalid per-node {name}")
            if normalize and abs(v.sum() - 1.0) > 1e-14:
                raise ValueError(f"{name} must sum to one")
            object.__setattr__(self, name, tuple(v))
        if not self.heater_w.previous or min(self.heater_w.values) < 0:
            raise ValueError("heater power must be nonnegative and right-held")
        for mat in self.materials:
            mat.specific_heat(mat.t_min)  # refuse unverified cp before tracing
        for link in self.links:
            if not np.isfinite(link.area_over_length_m) or link.area_over_length_m <= 0:
                raise ValueError("A/L must be finite and positive")
            link.material.conductivity_integral(link.material.t_min)
        for path in self.background_paths:
            coefficients = (path.emissivity_area_m2, path.conductance_w_k)
            if (not 0 <= path.node < n or not np.isfinite(coefficients).all()
                    or min(coefficients) < 0 or min(path.source_k.values) <= 0):
                raise ValueError("invalid object background path")
        coupled_only = (self.stage2_material, self.stage2_mass_kg, self.stage1_k,
                        self.cooling_w, self.stage2_background_w)
        if self.mode == STAGE2_BOUNDARY:
            if (self.stage2_k is None or any(x is not None for x in coupled_only)
                    or min(self.stage2_k.values) < 4 or max(self.stage2_k.values) > 300):
                raise ValueError("provide only the measured stage2 boundary, within [4, 300] K")
        elif self.coupled:
            if (self.stage2_k is not None or any(x is None for x in coupled_only)
                    or not np.isfinite(self.stage2_mass_kg) or self.stage2_mass_kg <= 0
                    or not np.isfinite(self.stage2_background_w) or min(self.stage1_k.values) <= 0):
                raise ValueError("coupled stage2 requires its own material, mass, T1, Q2 and B2")
            self.stage2_material.specific_heat(self.stage2_material.t_min)
        else:
            raise ValueError(f"unknown boundary mode {self.mode!r}")

    def jump_times(self):
        signals = [self.heater_w, *(p.source_k for p in self.background_paths)]
        signals.append(self.stage1_k if self.coupled else self.stage2_k)
        return tuple(sorted({t for signal in signals for t in signal.jump_ts}))

    def mass_vector(self, parameters):
        masses = jnp.asarray(self.fixed_masses_kg) + parameters[0] * jnp.asarray(self.mass_fractions)
        if self.coupled:
            masses = jnp.append(masses, self.stage2_mass_kg)
        return masses

    def thermal_materials(self):
        return (*self.materials, self.stage2_material) if self.coupled else self.materials

    def support_k(self):
        bounds = np.array([(m.t_min, m.t_max) for m in self.thermal_materials()])
        for i, link in enumerate(self.links):
            low, high = link.material.conductivity_bounds
            bounds[i:i + 2, 0] = np.maximum(bounds[i:i + 2, 0], low)
            bounds[i:i + 2, 1] = np.minimum(bounds[i:i + 2, 1], high)
        return bounds

    def temperatures(self, enthalpies_j, masses):
        # Correct only the roundoff introduced by H / m at an *exact* total-H
        # endpoint. The JVP of the quotient must be preserved there.
        out = []
        for i, mat in enumerate(self.thermal_materials()):
            low, high = mat.specific_enthalpy_bounds
            total = enthalpies_j[..., i]
            h = total / masses[i]
            corrected = jnp.where(total == low * masses[i], low,
                                  jnp.where(total == high * masses[i], high, h))
            at_bound = (total == low * masses[i]) | (total == high * masses[i])
            h += jax.lax.stop_gradient(jnp.where(at_bound, corrected - h, 0.0))
            out.append(mat.temperature_from_specific_enthalpy(h))
        return jnp.stack(out, axis=-1)

    def vector_field(self, t, state, parameters, held_until=jnp.inf):
        """ODE state: H_nodes, E_h, E_B_object, E_qc[, E_B2, E_Q2]."""
        def forcing(signal):
            return signal(jnp.minimum(t, held_until) if signal.previous else t)

        n = self.n_object
        masses = self.mass_vector(parameters)
        limits = jnp.asarray([mat.specific_enthalpy_bounds for mat in self.thermal_materials()])
        lower, upper = limits.T * masses
        h = state[:self.n_state]
        physical = (h >= lower) & (h <= upper)
        # Keep intermediates finite on rejected Newton trials: a masked NaN
        # multiplying a zero cotangent can otherwise leak into the VJP.
        temp = self.temperatures(jnp.where(physical, h, lower), masses)
        t2 = temp[n] if self.coupled else forcing(self.stage2_k)
        avg = (temp[n - 1] + t2) * 0.5
        shape = 1.0 if self.contact_shape is None else self.contact_shape(avg)
        qc = parameters[1] * shape * (temp[n - 1] - t2)
        b = parameters[3] * jnp.asarray(self.background_fractions)
        for path in self.background_paths:
            source, local = forcing(path.source_k), temp[path.node]
            heat = path.emissivity_area_m2 * SIGMA * (source**4 - local**4)
            heat += path.conductance_w_k * (source - local)
            b = b.at[path.node].add(heat)
        p = forcing(self.heater_w)
        dh = b.at[0].add(p).at[-1].add(-qc)
        links_valid = jnp.array(True)
        for i, link in enumerate(self.links):
            lo, hi = link.material.conductivity_bounds
            pair = temp[i:i + 2]
            inside = (pair >= lo) & (pair <= hi)
            safe = jnp.where(inside, pair, lo)
            links_valid &= jnp.all(inside)
            q = parameters[2] * link.area_over_length_m * link.material.conductivity_difference(*safe)
            dh = dh.at[i].add(-q).at[i + 1].add(q)
        energies = jnp.stack((p, jnp.sum(b), qc))
        if self.coupled:
            q2 = self.cooling_w(forcing(self.stage1_k), t2)
            b2 = self.stage2_background_w
            dh = jnp.append(dh, qc + b2 - q2)
            energies = jnp.concatenate((energies, jnp.stack((b2, q2))))
        rhs = jnp.concatenate((dh, energies))
        valid = jnp.all(physical) & links_valid & jnp.isfinite(shape) & (shape >= 0)
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError("RHS input outside material, link or contact-law support")
        return jnp.where(valid, rhs, jnp.nan)


class Run(NamedTuple):
    times_s: jax.Array
    temperatures_k: jax.Array  # object nodes then stage2 in both modes
    states_j: jax.Array       # only dynamic nodes followed by integrated powers
    accepted_times_s: jax.Array  # finite prefix; Diffrax pads the remainder with +inf
    stats: dict


class _JumpKvaerno5(dfx.Kvaerno5):
    # Kvaerno5 has an internal stage at c=1.2303. ClipStepSizeController
    # clips accepted endpoints, not that stage's time. Keep right-held signals
    # on their current segment even during that internal evaluation.
    jumps: tuple[float, ...] = eqx.field(static=True, default=())

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        if self.jumps:
            jumps = jnp.asarray((*self.jumps, np.inf), dtype=jnp.float64)
            left_limits = jnp.asarray((*np.nextafter(self.jumps, -np.inf), np.inf))
            i = jnp.searchsorted(jumps, jax.lax.stop_gradient(t0), side="right")
            args = (args[0], left_limits[i])
        return super().step(terms, t0, t1, y0, args, solver_state, made_jump)


class _RoundoffAwareChord(dfx.VeryChord):
    def terminate(self, fn, y, args, options, state, tags):
        # A tiny correction near a steady state often has no measurable linear
        # convergence rate. The default's rate test can reject on roundoff alone.
        # Require two corrections below 1% of the chord scale instead.
        settled = (state.step >= 2) & (state.diffsize < 0.01) & (state.diffsize_prev < 0.01)
        ranked = eqx.tree_at(lambda s: s.diffsize, state, jnp.where(settled, 0.0, state.diffsize))
        return super().terminate(fn, y, args, options, ranked, tags)


def solve(model, parameters, initial_k, times_s, *, rtol=1e-8, atol=1e-10,
          dt0=0.01, max_steps=8192):
    """Evolve H in J. Supply any requested observation/window endpoint in times_s.

    Model, initial temperatures, output times and solver controls are static for
    derivatives with respect to parameters. Call once eagerly to validate the run;
    under JIT/AD, failed runs return NaNs rather than raising a Python exception.
    """
    t = np.asarray(times_s, dtype=np.float64)
    init = np.asarray(initial_k, dtype=np.float64)
    if (t.ndim != 1 or t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or init.shape != (model.n_state,) or not np.isfinite(init).all()):
        raise ValueError("invalid time grid or initial temperatures")
    if not np.isfinite([rtol, atol, dt0]).all() or min(rtol, atol, dt0, max_steps) <= 0:
        raise ValueError("solver controls must be finite and positive")
    for signal in (model.heater_w, *(x.source_k for x in model.background_paths),
                   model.stage1_k if model.coupled else model.stage2_k):
        if len(signal.times_s) > 1 and (t[0] < signal.times_s[0] or t[-1] > signal.times_s[-1]):
            raise ValueError("prescribed series does not span the solve")
    mats = model.thermal_materials()
    low, high = model.support_k().T
    if not np.all((low <= init) & (init <= high)):
        raise ValueError("initial temperature outside material or link support")
    p = jnp.asarray(parameters, dtype=jnp.float64)
    if p.shape != (4,):
        raise ValueError("parameters must be (m_cu, G_c, k_cu_scale, B_f)")
    masses = model.mass_vector(p)
    valid_params = jnp.all(jnp.isfinite(p)) & (p[0] > 0) & (p[1] >= 0) & (p[2] > 0)
    valid_params &= jnp.all(jnp.isfinite(masses) & (masses > 0))
    if not isinstance(valid_params, jax.core.Tracer) and not bool(valid_params):
        raise ValueError("invalid mass, conductance, scale or object background")
    h0 = jnp.stack([mat.specific_enthalpy(float(k)) for mat, k in zip(mats, init, strict=True)])
    y0 = jnp.concatenate((h0 * masses, jnp.zeros(5 if model.coupled else 3, dtype=jnp.float64)))

    # Save every accepted step for support checks, independently of user observations.
    # Only diagnostics are detached; the reported solution retains exact AD paths.
    h_low = jnp.stack([mat.specific_enthalpy(float(k)) for mat, k in zip(mats, low, strict=True)])
    h_high = jnp.stack([mat.specific_enthalpy(float(k)) for mat, k in zip(mats, high, strict=True)])

    def diagnostic(_, state, args):
        mass = model.mass_vector(args[0])
        h = state[:model.n_state]
        finite = jnp.all(jnp.isfinite(state))
        # Save a real so Diffrax can use +inf as padding and distinguish failures.
        return jax.lax.stop_gradient(jnp.where(finite & jnp.all((h >= h_low*mass) & (h <= h_high*mass)),
                                               1.0, 0.0))

    # ClipStepSizeController owns jump_ts in Diffrax >= 0.7.
    # At a terminal discontinuity use its left limit (the state itself is continuous).
    jumps = tuple(float(j) for j in model.jump_times() if t[0] < j <= t[-1])
    controller = dfx.ClipStepSizeController(dfx.PIDController(rtol=rtol, atol=atol,
                                                               pcoeff=0.25, icoeff=0.8),
                                            jump_ts=jumps or None)

    def rhs(time, state, args):
        return model.vector_field(time, state, *args)

    # Chord iterations operate on stage slopes, not accumulated H. At the cold
    # steady state, inversion and differencing of Fourier primitives limit the
    # precision of those slopes. The PID still controls the local state error.
    chord = _RoundoffAwareChord(rtol=max(rtol, 1e-8), atol=max(atol, 1e-9))
    sol = dfx.diffeqsolve(
        dfx.ODETerm(rhs), _JumpKvaerno5(jumps=jumps, root_finder=chord),
        t0=t[0], t1=t[-1], dt0=dt0,
        y0=y0, args=(p, jnp.asarray(jnp.inf, dtype=jnp.float64)), max_steps=max_steps,
        throw=False, stepsize_controller=controller,
        adjoint=dfx.DirectAdjoint(),
        saveat=dfx.SaveAt(subs=(dfx.SubSaveAt(ts=jnp.asarray(t)),
                                dfx.SubSaveAt(steps=True, fn=diagnostic))),
    )
    states, accepted_valid = sol.ys
    accepted_ts = sol.ts[1]
    ok = (sol.result == dfx.RESULTS.successful) & valid_params
    ok &= jnp.all(jnp.where(jnp.isfinite(accepted_ts), accepted_valid == 1, True))
    if not isinstance(ok, jax.core.Tracer) and not bool(ok):
        last = float(jnp.max(jnp.where(jnp.isfinite(accepted_ts), accepted_ts, t[0])))
        raise ValueError(f"integration failed or trajectory left material support at {last:g} s: "
                         f"{sol.result}; {sol.stats}")
    # At a material endpoint H = m*h can incur one rounding on division. Use the
    # exact prescribed initial temperatures (independent of parameters).
    temps = jnp.concatenate((jnp.asarray(init)[None, :],
                             model.temperatures(states[1:, :model.n_state], masses)))
    ok &= jnp.all((temps >= low) & (temps <= high))
    if not model.coupled:
        temps = jnp.column_stack((temps, model.stage2_k(jnp.asarray(t))))
    ok &= jnp.all(jnp.isfinite(temps)) & jnp.all(jnp.isfinite(states))
    if not isinstance(ok, jax.core.Tracer) and not bool(ok):
        raise ValueError(f"integration failed or trajectory left material support: {sol.result}")
    return Run(jnp.asarray(t), jnp.where(ok, temps, jnp.nan), jnp.where(ok, states, jnp.nan),
               accepted_ts, sol.stats)
