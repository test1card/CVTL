"""Offline enthalpy-conserving discrepancy models and C1 → C2 inference."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import qr, svd
from scipy.optimize import minimize

from .thermal import Model, _JumpKvaerno5, _RoundoffAwareChord

_Z90 = 1.6448536269514722
_LOG_MIN, _LOG_MAX = np.log([5., 600.])


@dataclass(frozen=True, eq=False)
class UdeCoupledModel:
    thermal: Model
    d: int = 1
    width: int = 16
    equilibrium: Callable | None = None
    static_features: Callable | None = None
    correction_scale_w: float = 1.0
    family: str = "ude"
    depth: int = 2

    def __post_init__(self):
        if (not self.thermal.coupled or self.d not in (1, 2) or self.width < 1
                or self.depth < 1 or self.family not in ("ude", "linear_lag")
                or (self.family == "linear_lag" and self.d != 1)
                or not np.isfinite(self.correction_scale_w) or self.correction_scale_w <= 0):
            raise ValueError("invalid coupled UDE architecture")
        if self.family == "linear_lag":
            object.__setattr__(self, "_phi_size", 1)
        else:
            mlp = self._mlp(0)
            phi, unravel = ravel_pytree(eqx.filter(mlp, eqx.is_array))
            object.__setattr__(self, "_static_tree", eqx.filter(mlp, eqx.is_array, inverse=True))
            object.__setattr__(self, "_unravel", unravel)
            object.__setattr__(self, "_phi_size", phi.size)
        if self.z_eq(50., 15.).shape != (self.d,):
            raise ValueError("equilibrium map has wrong dimension")
        if self.features(50., 15.).ndim != 1:
            raise ValueError("static features must be a vector")

    def _mlp(self, seed):
        return eqx.nn.MLP(2 + self.d, 1, self.width, self.depth, activation=jnp.tanh,
                          dtype=jnp.float64, key=jax.random.PRNGKey(seed))

    def initial_phi(self, seed=0):
        if self.family == "linear_lag":
            return jnp.zeros(1, dtype=jnp.float64)
        mlp = self._mlp(seed)
        # Preserve hidden symmetry breaking, but start with exactly zero ΔQ.
        mlp = eqx.tree_at(lambda m: (m.layers[-1].weight, m.layers[-1].bias), mlp,
                          (jnp.zeros_like(mlp.layers[-1].weight), jnp.zeros(1, dtype=jnp.float64)))
        return ravel_pytree(eqx.filter(mlp, eqx.is_array))[0]

    @staticmethod
    def scaled_log(t):
        return (jnp.log(jnp.asarray(t, dtype=jnp.float64)) - (np.log(4.) + np.log(300.))/2
                ) / ((np.log(300.) - np.log(4.))/2)

    def z_eq(self, t1, t2):
        if self.equilibrium is not None:
            return jnp.asarray(self.equilibrium(t1, t2), dtype=jnp.float64)
        a = self.scaled_log(t2)
        return jnp.stack((a,)) if self.d == 1 else jnp.stack((a, self.scaled_log(t1)))

    def features(self, t1, t2):
        return (jnp.empty(0, dtype=jnp.float64) if self.static_features is None
                else jnp.asarray(self.static_features(t1, t2), dtype=jnp.float64))

    def delta_q(self, t1, t2, z, phi):
        zeq = self.z_eq(t1, t2)
        if self.family == "linear_lag":
            value = (z - zeq) @ phi
        else:
            mlp = eqx.combine(self._unravel(phi), self._static_tree)
            x = jnp.stack((self.scaled_log(t1), self.scaled_log(t2)))
            g = mlp(jnp.concatenate((x, z)))[0]
            value = ((z - zeq)[0] * g if self.d == 1 else
                     g - mlp(jnp.concatenate((x, zeq)))[0])
        return self.correction_scale_w * value


@dataclass(frozen=True, eq=False)
class UdeExperiment:
    model: UdeCoupledModel
    initial_k: object
    times_s: object
    object_parameters: object
    observed_k: object = None
    sigma_k: object = 0.03
    rho: float = 0.
    plateau_mask: object = None
    rtol: float = 1e-7
    atol: float = 1e-9
    max_steps: int = 1024
    dt0: float = .05
    sensor_indices: tuple[int, ...] | None = None
    observed_delta_q_w: object = None

    def __post_init__(self):
        t, initial, p = (np.array(a, dtype=float, copy=True) for a in
                         (self.times_s, self.initial_k, self.object_parameters))
        m = self.model.thermal
        low, high = m.support_k().T
        if (t.ndim != 1 or t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
                or initial.shape != (m.n_state,) or not np.all((low <= initial) & (initial <= high))
                or p.shape != (4,) or not np.isfinite(p).all() or p[0] <= 0 or p[1] < 0 or p[2] <= 0
                or not np.isfinite([self.rtol, self.atol, self.dt0]).all()
                or min(self.rtol, self.atol, self.dt0, self.max_steps) <= 0):
            raise ValueError("invalid grid, initial temperature, parameters, or solver controls")
        for s in (m.heater_w, m.stage1_k, *(path.source_k for path in m.background_paths)):
            if len(s.times_s) > 1 and (t[0] < s.times_s[0] or t[-1] > s.times_s[-1]):
                raise ValueError("prescribed signal does not span solve interval")
        cols = tuple(range(m.n_state)) if self.sensor_indices is None else tuple(self.sensor_indices)
        if (not cols or len(set(cols)) != len(cols) or min(cols) < 0 or max(cols) >= m.n_state):
            raise ValueError("invalid sensor indices")
        sigma = np.broadcast_to(np.asarray(self.sigma_k, dtype=float), (len(cols),)).copy()
        obs = None if self.observed_k is None else np.array(self.observed_k, dtype=float, copy=True)
        mask = (np.zeros(t.size, dtype=bool) if self.plateau_mask is None else
                np.array(self.plateau_mask, dtype=bool, copy=True))
        flux = (None if self.observed_delta_q_w is None else
                np.array(self.observed_delta_q_w, dtype=float, copy=True))
        if (not np.isfinite(sigma).all() or np.any(sigma <= 0) or not abs(self.rho) < 1
                or mask.shape != t.shape or (obs is not None and
                    (obs.shape != (t.size, len(cols)) or not np.isfinite(obs).all()))
                or (flux is not None and (flux.shape != t.shape or not np.isfinite(flux).all()))):
            raise ValueError("invalid observations, noise, or plateau mask")
        for name, value in (("times_s", t), ("initial_k", initial), ("object_parameters", p),
                            ("observed_k", obs), ("sigma_k", sigma), ("plateau_mask", mask),
                            ("observed_delta_q_w", flux), ("sensor_indices", cols)):
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
            object.__setattr__(self, name, value)


class UdeRun(NamedTuple):
    times_s: jax.Array
    temperatures_k: jax.Array
    delta_q_w: jax.Array
    states: jax.Array
    accepted_times_s: jax.Array


def solve_ude(experiment, object_parameters, static_coefficients, phi, log_tau, *, enable_ude=True):
    """Kvaerno5 / DirectAdjoint; states are H, five legacy ledgers, z, E_stat, E_delta.

    The legacy ledgers are E_h, E_B,obj, E_qc, E_B2, E_Q2,eff. z is dimensionless.
    """
    e, u = experiment, experiment.model
    model = u.thermal
    t, init = e.times_s, e.initial_k
    p, psi, phi, log_tau = (jnp.asarray(x, dtype=jnp.float64) for x in
                            (object_parameters, static_coefficients, phi, log_tau))
    ell = jnp.atleast_1d(log_tau)
    if p.shape != (4,) or psi.shape != u.features(50., 15.).shape:
        raise ValueError("wrong physical or static parameter shape")
    d = u.d if enable_ude else 0
    if enable_ude and (phi.shape != (u._phi_size,) or ell.shape != (d,)):
        raise ValueError("wrong phi or log-tau shape")
    n = model.n_state
    masses = model.mass_vector(p)
    mats = model.thermal_materials()
    h0 = jnp.stack([mat.specific_enthalpy(float(k)) for mat, k in zip(mats, init, strict=True)])
    zeq0 = u.z_eq(model.stage1_k(t[0]), init[-1]) if d else jnp.empty(0, dtype=jnp.float64)
    y0 = jnp.concatenate((h0*masses, jnp.zeros(5), zeq0, jnp.zeros(2)))
    low, high = model.support_k().T
    h_low = jnp.stack([mat.specific_enthalpy(float(k)) for mat, k in zip(mats, low, strict=True)])
    h_high = jnp.stack([mat.specific_enthalpy(float(k)) for mat, k in zip(mats, high, strict=True)])

    def rhs(time, state, args):
        (par, stat, weights, log_times), held_until = args
        m = model.mass_vector(par)
        h = state[:n]
        lo, hi = h_low*m, h_high*m
        # A rejected implicit trial may leave the material support. Keep both
        # its primal and tangent finite; validity is audited on accepted steps.
        clipped = h + jax.lax.stop_gradient(jnp.clip(h, lo, hi) - h)
        t2 = model.temperatures(clipped, m)[-1]
        s = model.stage1_k
        t1 = s(jnp.minimum(time, held_until) if s.previous else time)
        mech = u.features(t1, t2) @ stat
        if d:
            z = state[n+5:n+5+d]
            dz = (u.z_eq(t1, t2) - z) / jnp.exp(log_times)
            delta = u.delta_q(t1, t2, z, weights)
        else:
            dz, delta = jnp.empty(0, dtype=jnp.float64), jnp.asarray(0., dtype=jnp.float64)
        base = model.vector_field(time, state.at[:n].set(clipped), par, held_until)
        q_stat = base[-1] + mech
        base = base.at[n-1].add(-mech-delta).at[-1].set(q_stat+delta)
        return jnp.concatenate((base, dz, jnp.stack((q_stat, delta))))

    jumps = tuple(float(j) for j in model.jump_times() if t[0] < j <= t[-1])
    controller = dfx.ClipStepSizeController(
        dfx.PIDController(rtol=e.rtol, atol=e.atol, pcoeff=.25, icoeff=.8), jump_ts=jumps or None)
    chord = _RoundoffAwareChord(rtol=max(e.rtol, 1e-8), atol=max(e.atol, 1e-9))

    def check_support(_, state, args):
        m = model.mass_vector(args[0][0])
        h = state[:n]
        good = jnp.all(jnp.isfinite(state)) & jnp.all((h >= h_low*m) & (h <= h_high*m))
        return jax.lax.stop_gradient(good.astype(jnp.float64))

    sol = dfx.diffeqsolve(
        dfx.ODETerm(rhs), _JumpKvaerno5(jumps=jumps, root_finder=chord),
        t0=t[0], t1=t[-1], dt0=e.dt0, y0=y0, args=((p, psi, phi, ell), jnp.asarray(jnp.inf)),
        max_steps=e.max_steps, throw=False, stepsize_controller=controller, adjoint=dfx.DirectAdjoint(),
        saveat=dfx.SaveAt(subs=(dfx.SubSaveAt(ts=jnp.asarray(t)),
                                dfx.SubSaveAt(steps=True, fn=check_support))))
    solved = sol.result == dfx.RESULTS.successful
    if not isinstance(solved, jax.core.Tracer) and not bool(solved):
        last = float(jnp.max(jnp.where(jnp.isfinite(sol.ts[1]), sol.ts[1], t[0])))
        raise ValueError(f"coupled UDE integration failed at {last:g} s: {sol.result}; {sol.stats}")
    states, accepted_valid = sol.ys
    h = states[1:, :n]
    inside = (h >= h_low*masses) & (h <= h_high*masses)
    safe_h = jnp.where(inside, h, h_low*masses)
    temp = jnp.concatenate((jnp.asarray(init)[None], model.temperatures(safe_h, masses)))
    delta = (jax.vmap(lambda time, t2, z: u.delta_q(model.stage1_k(time), t2, z, phi))(
        jnp.asarray(t), temp[:, -1], states[:, n+5:n+5+d]) if d else jnp.zeros(t.size))
    ok = solved & jnp.all(inside) & jnp.all(jnp.isfinite(temp))
    ok &= jnp.all((temp >= low) & (temp <= high)) & jnp.all(jnp.isfinite(states))
    ok &= jnp.all(jnp.where(jnp.isfinite(sol.ts[1]), accepted_valid == 1., True))
    ok &= jnp.all(jnp.isfinite(masses) & (masses > 0)) & (p[0] > 0) & (p[1] >= 0) & (p[2] > 0)
    if d:
        ok &= jnp.all(jnp.isfinite(delta)) & jnp.all((ell >= _LOG_MIN-1e-14) & (ell <= _LOG_MAX+1e-14))
        if d == 2:
            ok &= ell[0] < ell[1]
    if not isinstance(ok, jax.core.Tracer) and not bool(ok):
        raise ValueError(f"coupled UDE solve failed or left support: {sol.result}")
    return UdeRun(jnp.asarray(t), jnp.where(ok, temp, jnp.nan), jnp.where(ok, delta, jnp.nan),
                  jnp.where(ok, states, jnp.nan), sol.ts[1])


def whiten_ar1(residual, sigma, rho):
    """Whiten independent sensors with stationary marginal σ and sample-index AR(1)."""
    x = residual / sigma
    return jnp.concatenate((x[:1], (x[1:] - rho*x[:-1])/jnp.sqrt(1.-rho**2)), axis=0)


class UdePrediction(NamedTuple):
    temperatures_k: np.ndarray
    delta_q_w: np.ndarray
    delta_std_w: np.ndarray


@dataclass(frozen=True)
class UdeFit:
    model: UdeCoupledModel
    theta: np.ndarray
    object_parameters: np.ndarray
    static_coefficients: np.ndarray
    phi: np.ndarray
    tau_s: np.ndarray
    cost: float
    converged: bool
    covariance: np.ndarray
    enable_ude: bool
    _decode: Callable | None = None
    training_rmse_k: float | None = None
    optimizer_messages: tuple[str, ...] = ()

    @classmethod
    def frozen(cls, model, object_parameters, static_coefficients, phi, log_tau, *, enable_ude=True):
        """A deterministic hypothesis (zero parameter covariance), e.g. a test oracle."""
        return cls(model, np.empty(0), np.asarray(object_parameters), np.asarray(static_coefficients),
                   np.asarray(phi), np.exp(np.atleast_1d(log_tau)), 0., True, np.empty((0, 0)), enable_ude)

    def predict(self, experiment, *, band=True, transfer_mass=True):
        u, m = self.model, experiment.model
        if (u.family, u.d, u.width, u.depth) != (m.family, m.d, m.width, m.depth) and self.enable_ude:
            raise ValueError("C2 architecture must match frozen fit")

        def solve(theta):
            p, psi, phi, ell = (self._decode(theta) if self._decode is not None else
                                (jnp.asarray(self.object_parameters), self.static_coefficients,
                                 self.phi, np.log(self.tau_s)))
            if transfer_mass:
                p = p.at[0].set(experiment.object_parameters[0])
            return solve_ude(experiment, p, psi, phi, ell, enable_ude=self.enable_ude)

        def observables(theta):
            r = solve(theta)
            return r.temperatures_k, r.delta_q_w

        temperature, delta = map(np.asarray, jax.jit(observables)(self.theta))
        if not (np.isfinite(temperature).all() and np.isfinite(delta).all()):
            raise ValueError("frozen prediction failed")
        std = np.zeros_like(delta)
        if band and self.enable_ude and self.theta.size:
            jac = _jacobian(lambda x: observables(x)[1], self.theta)
            std = np.sqrt(np.maximum(0., np.einsum("ij,jk,ik->i", jac, self.covariance, jac)))
        return UdePrediction(temperature, delta, std)


def _jacobian(fun, theta):
    """Forward linearization in bounded batches (no dense solver tape per parameter)."""
    if not theta.size:
        return np.empty((np.size(fun(jnp.asarray(theta))), 0))

    @jax.jit
    def linear_columns(x):
        _, linear = jax.linearize(fun, x)
        indices = jnp.arange((x.size+7)//8*8).reshape((-1, 8))
        return jax.lax.map(lambda ix: jax.vmap(linear)(jax.nn.one_hot(ix, x.size, dtype=x.dtype)), indices)

    columns = np.asarray(linear_columns(theta))
    jac = columns.reshape((-1, np.prod(columns.shape[2:], dtype=int)))[:theta.size].T
    if not np.isfinite(jac).all():
        raise ValueError("nonfinite Gauss–Newton sensitivity")
    return jac


def _enthalpy_start(experiment, fit_indices):
    """Initialize an optional one-node mass from C1's *object* balance only."""
    m = experiment.model.thermal
    p = experiment.object_parameters
    e = experiment
    if (0 not in fit_indices or m.n_object != 1 or m.background_paths or m.contact_shape is not None
            or e.sensor_indices != (0, 1) or len(e.times_s) < 30):
        return p.copy()
    t = e.times_s
    tc, t2 = e.observed_k.T
    material = m.materials[0]
    # The initialization is not the final likelihood. Integrate over wide
    # windows to avoid fitting a derivative of sensor noise.
    stride = max(3, (len(t)-1)//40)
    a = np.arange(0, len(t)-stride, stride)
    b = a + stride
    lo, hi = material.t_min, material.t_max
    h = np.asarray(material.specific_enthalpy(np.clip(tc, lo, hi)))
    contact = cumulative_trapezoid(tc-t2, t, initial=0.)
    design = np.column_stack((h[b]-h[a], contact[b]-contact[a], np.zeros(a.size), t[a]-t[b]))
    y = (np.asarray(m.heater_w.held_energy(t[a], t[b])) -
         m.fixed_masses_kg[0]*design[:, 0])
    active = np.array([i for i in fit_indices if i != 2])
    known = np.setdiff1d(np.arange(p.size), active)
    x, _, rank, _ = np.linalg.lstsq(design[:, active], y-design[:, known]@p[known], rcond=None)
    updated = p.copy()
    if rank == active.size and np.isfinite(x).all():
        updated[active] = x
    return updated


def fit_ude_map(experiment, *, enable_ude=True, static_sigma=1., fit_object=(False,)*4,
                object_sigma=(.10, 1., .2, .2), sigma_phi=1., tau_median_s=None,
                sigma_log_tau=.8, starts=2, seed=0, maxiter=150, compute_covariance=True,
                start_object_from_enthalpy=True):
    """Fit C1 only: AR(1) temperature likelihood, physical priors and multistart MAP.

    For d=2 use (log τ_fast, fraction of remaining log-time span), which enforces
    strict ordering with a 10⁻⁴ log-second separation without sorting labels.
    Covariance is stored in optimizer coordinates, with the physical transform
    included in the propagation Jacobian. `compute_covariance=False` is diagnostic.
    """
    e, m = experiment, experiment.model
    if e.observed_k is None or starts < 1 or maxiter < 1:
        raise ValueError("training observations and positive optimizer limits required")
    fit_object = np.asarray(fit_object, dtype=bool)
    if fit_object.shape != (4,):
        raise ValueError("fit_object requires four components")
    idx = np.flatnonzero(fit_object)
    p0 = e.object_parameters
    ps = np.broadcast_to(np.asarray(object_sigma, dtype=float), (4,))[idx]
    k = m.features(50., 15.).size
    ss = np.broadcast_to(np.asarray(static_sigma, dtype=float), (k,))
    nphi = m._phi_size if enable_ude else 0
    d = m.d if enable_ude else 0
    median = tau_median_s if tau_median_s is not None else (90. if m.d == 1 else (25., 150.))
    mu = np.log(np.broadcast_to(np.asarray(median, dtype=float), (m.d,)))[:d]
    ts = np.broadcast_to(np.asarray(sigma_log_tau, dtype=float), (m.d,))[:d]
    scales = np.r_[ps, ss, np.full(nphi, sigma_phi), ts]
    gap = 1e-4
    if (not np.isfinite(scales).all() or np.any(scales <= 0) or not np.isfinite(mu).all()
            or np.any((mu < _LOG_MIN) | (mu > _LOG_MAX)) or (d == 2 and mu[1]-mu[0] <= gap)):
        raise ValueError("invalid prior scales or time medians")
    a, b = idx.size, idx.size + k

    def decode(x):
        p = jnp.asarray(p0).at[idx].add(x[:a]*ps)
        ell = x[b+nphi:]
        if d == 2:
            ell = jnp.stack((ell[0], ell[0]+gap+ell[1]*(_LOG_MAX-ell[0]-gap)))
        return p, x[a:b]*ss, x[b:b+nphi]*sigma_phi, ell

    def residual(x):
        r = solve_ude(e, *decode(x), enable_ude=enable_ude)
        obs = (r.temperatures_k[:, np.asarray(e.sensor_indices)] - e.observed_k)
        _, _, _, ell = decode(x)
        return jnp.concatenate((jnp.ravel(whiten_ar1(obs, e.sigma_k, e.rho)),
                                x[:b+nphi], (ell-mu)/ts))

    def loss(x):
        r = residual(x)
        return .5 * (r @ r)

    value_grad = jax.jit(jax.value_and_grad(loss))
    best = None
    rejected = 0

    def objective(x):
        nonlocal best, rejected
        try:
            v, g = value_grad(x)
        except (jax.errors.JaxRuntimeError, ValueError) as err:
            # Unsupported trial parameters sometimes fail inside the implicit
            # transpose solver before it can return a NaN to the outer solve.
            if "A linear solver" not in str(err) or "non-finite" not in str(err):
                raise
            rejected += 1
            return np.inf, np.zeros_like(x)
        v, g = float(v), np.asarray(g)
        if not np.isfinite(v) or not np.isfinite(g).all():
            rejected += 1
            return np.inf, np.zeros_like(x)
        if best is None or v < best[0]:
            best = (v, False, x.copy())
        return v, g

    physical_min = (1e-6, 0., 1e-6, -np.inf)
    bounds = [((physical_min[i]-p0[i])/s, None) for i, s in zip(idx, ps, strict=True)]
    bounds += [(None, None)] * (k+nphi)
    if d == 1:
        bounds += [(_LOG_MIN, _LOG_MAX)]
    elif d == 2:
        bounds += [(_LOG_MIN, _LOG_MAX-2*gap), (0., 1.)]
    rng = np.random.default_rng(seed)
    candidates = []
    messages = []
    initial_object = (_enthalpy_start(e, idx) if start_object_from_enthalpy and idx.size else p0)
    anchored = np.clip((initial_object[idx]-p0[idx])/ps, -3., 3.)
    anchored = np.array([np.clip(z, lo, hi) for z, (lo, hi) in
                         zip(anchored, bounds[:a], strict=True)])
    for i in range(starts if nphi or 0 in idx else 1):
        ell = np.clip(mu + (rng.normal(0., .45, d) if i else 0.), _LOG_MIN, _LOG_MAX)
        if d == 2:
            fast = np.clip(ell[0], _LOG_MIN, _LOG_MAX-2*gap)
            ell = np.array([fast, np.clip((ell[1]-fast-gap)/(_LOG_MAX-fast-gap), .001, .999)])
        weights = np.asarray(m.initial_phi(seed+i))/sigma_phi if d else np.empty(0)
        x0 = np.r_[anchored if i == 0 else np.zeros(a), np.zeros(k), weights, ell]
        if x0.size:
            before = rejected
            result = minimize(objective, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                              options={"maxiter": maxiter, "maxls": 30, "ftol": 1e-10})
            messages.append(f"{result.message}; rejected solver trials: {rejected-before}")
            if np.isfinite(result.fun) and np.isfinite(result.x).all():
                candidates.append((float(result.fun), bool(result.success), result.x))
        else:
            candidates.append((float(loss(jnp.asarray(x0))), True, x0))
    if best is not None:
        candidates.append(best)
    if not candidates or not np.isfinite(min(c[0] for c in candidates)):
        raise ValueError("no finite MAP result")
    cost, converged, theta = min(candidates, key=lambda x: (x[0], not x[1]))
    if compute_covariance and theta.size:
        J = _jacobian(residual, theta)
        r = qr(J, mode="r")[0][:theta.size]
        _, singular, vt = svd(r, full_matrices=False)
        if singular[-1] <= np.finfo(float).eps * J.shape[0] * singular[0]:
            raise ValueError("augmented Gauss–Newton factor is numerically rank deficient")
        factor = vt.T / singular
        cov = factor @ factor.T
    else:
        cov = np.zeros((theta.size, theta.size))
    p, psi, phi, ell = map(np.asarray, decode(theta))
    training = solve_ude(e, p, psi, phi, ell, enable_ude=enable_ude)
    rmse = float(np.sqrt(np.mean((np.asarray(training.temperatures_k)[:, e.sensor_indices]-e.observed_k)**2)))
    return UdeFit(m, np.asarray(theta), p, psi, phi, np.exp(ell), cost, converged, cov, enable_ude,
                  decode, rmse, tuple(messages))


@dataclass(frozen=True)
class UdeTransfer:
    verdict: str
    baseline_rmse_k: float
    ude_rmse_k: float
    gain_fraction: float
    signal_rms_w: float
    resolved_fraction: float
    mass_rmse_k: float | None
    plateau_rmse_k: float | None
    training_gain_fraction: float | None
    baseline_flux_rmse_w: float | None
    ude_flux_rmse_w: float | None


def evaluate_ude_transfer(fit, baseline, c2, *, mass_alternative=None, signal_floor_w=.10,
                          gain_fraction=.15, resolved_fraction=.10, plateau_slack_k=.03,
                          training_gain_fraction=None, prediction=None, baseline_prediction=None,
                          mass_prediction=None, minimum_flux_gain_fraction=0.):
    """Score untouched C2, including independently observed flux when supplied.

    A C1 gain followed by a C2 failure flags generic confounding, not proof of
    mass causality. A mass alternative is scored separately; it never learns C2.
    """
    if c2.observed_k is None:
        raise ValueError("held-out temperature observations required")

    def pred(f, cached, band, *, use_fit_arch=False):
        if cached is not None:
            return cached
        if use_fit_arch:
            u = f.model
            same_protocol = replace(u, thermal=c2.model.thermal)
            return f.predict(replace(c2, model=same_protocol), band=band)
        return f.predict(c2, band=band)

    base = pred(baseline, baseline_prediction, False, use_fit_arch=True)
    ude = pred(fit, prediction, True)
    mask = c2.plateau_mask
    use = ~mask if np.any(~mask) else np.ones_like(mask)
    err_base = base.temperatures_k[:, c2.sensor_indices] - c2.observed_k
    err_ude = ude.temperatures_k[:, c2.sensor_indices] - c2.observed_k

    def rms(x):
        return float(np.sqrt(np.mean(np.asarray(x)**2)))

    b, u = rms(err_base[use]), rms(err_ude[use])
    gain = (b-u)/max(b, 1e-15)
    signal = rms(ude.delta_q_w[use])
    resolved = float(np.mean(np.abs(ude.delta_q_w[use]) >
                             np.maximum(signal_floor_w, _Z90*ude.delta_std_w[use])))
    plate = rms(err_ude[mask]) if np.any(mask) else None
    plate_ok = plate is None or plate <= rms(err_base[mask]) + plateau_slack_k
    mass_rmse = (rms((pred(mass_alternative, mass_prediction, False, use_fit_arch=True).temperatures_k[
        :, c2.sensor_indices] - c2.observed_k)[use]) if mass_alternative is not None else None)
    if training_gain_fraction is None and fit.training_rmse_k is not None and baseline.training_rmse_k is not None:
        training_gain_fraction = ((baseline.training_rmse_k-fit.training_rmse_k) /
                                  max(baseline.training_rmse_k, 1e-15))
    fb = fu = None
    if c2.observed_delta_q_w is not None:
        fb = rms((base.delta_q_w-c2.observed_delta_q_w)[use])
        fu = rms((ude.delta_q_w-c2.observed_delta_q_w)[use])
    flux_ok = fb is None or (fb-fu)/max(fb, 1e-15) > minimum_flux_gain_fraction
    if (gain >= gain_fraction and signal >= signal_floor_w and resolved >= resolved_fraction
            and plate_ok and flux_ok):
        verdict = "detected"
    elif (training_gain_fraction is not None and training_gain_fraction >= gain_fraction
          and (gain < gain_fraction or not plate_ok or not flux_ok)):
        verdict = "confounded"
    else:
        verdict = "negligible"
    return UdeTransfer(verdict, b, u, gain, signal, resolved, mass_rmse, plate,
                       training_gain_fraction, fb, fu)
