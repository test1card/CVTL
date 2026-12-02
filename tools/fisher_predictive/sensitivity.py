"""Joint state plus analytic parameter sensitivities for the frozen direct model.

The frozen ``fisher_identifiability.model.Model`` is imported, never edited: it
supplies the PCHIP properties, the 2 s slew knots, the 100 ms three-point Gauss
aperture, the 12-coordinate order and the bounds.  Added here is the 26-state
variational ODE ``dS/dt = f_x S + f_xi diag(scales)`` for ``S = dstate/dz`` with
``z = xi/scales``; the physical Jacobian is ``S/scales`` per column, which removes
the J/K vs W ill-conditioning without changing the answer.

Integration is piecewise on the explicit knots, merged only while the slew slope
is unchanged (constant-power U1 is one solve; U4 keeps every slope change), with
state and sensitivity carried continuously and the same aperture on every row.

``quadratic_truth_W`` adds ``-k r**2`` to the c2 balance as a truth-only stress
term (dynamics and state sensitivity only; the Jacobian keeps 12 columns).
``future_s`` continues the same balances under the last design power; that
endpoint is the physical state memory, not a learned parameter nor a fixed-state
functional.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

_TOOLS = Path(__file__).resolve().parents[1]
if str(_TOOLS/'fisher_identifiability') not in sys.path:  # append: never shadow local modules
    sys.path.append(str(_TOOLS/'fisher_identifiability'))
from model import Model, DomainError  # noqa: E402  frozen package, not edited
if Path(sys.modules['model'].__file__).resolve() != (_TOOLS/'fisher_identifiability/model.py').resolve():
    raise ImportError('foreign module shadowing the frozen model on sys.path')

OFFSETS = np.array([.1127016653792583, .5, .8872983346207417])
WEIGHTS = np.array([5/18, 8/18, 5/18])
APERTURE = .1
DEFAULT_INPUTS = Path(__file__).resolve().parents[2]/'.local/output/vtn-fisher-predictive-20261123/inputs'


def load_inputs(path=None):
    """Frozen inputs: explicit path, predictive-package copy, else frozen sibling file."""
    for candidate in (path, DEFAULT_INPUTS, DEFAULT_INPUTS/'inputs.json',
                      _TOOLS/'fisher_identifiability/inputs.json'):
        if candidate is not None and Path(candidate).is_file():
            return json.loads(Path(candidate).read_text())
    raise FileNotFoundError('no inputs.json found; pass the frozen inputs explicitly')


class VariationalModel(Model):
    """Frozen model plus joint analytic sensitivity propagation."""

    def __init__(self, inputs, anchor):
        super().__init__(inputs, anchor)
        self.c2d = self.c2.derivative()
        self.cfd = self.cf.derivative()
        self.ggd = self.gg.derivative()
        self._env4 = self.env**4
        self._den = self._env4 - self.Tr**4

    # ---------------------------------------------------------------- physics
    def _eval(self, xi, y, z, u, k, full):
        """Rates, and optionally f_x (2,2) and f_xi (2,12), at one state."""
        den = self._den
        c2 = (1.+xi[1])*float(self.c2(y))
        cf = (1.+xi[0])*float(self.cf(z))
        G = np.exp(xi[2])*float(self.gg(.5*(y+z)))
        if not np.isfinite([c2, cf, G]).all() or min(c2, cf, G) <= 0.:
            raise DomainError('Thermal property domain')
        phi = (self._env4 - z**4)/den
        r = (y - self.Tr)/self.sT
        D = z - y
        q = G*D
        Bf = xi[3]*phi
        A = q - xi[3] - xi[4] - xi[5]*r - k*r*r
        B = (1.+xi[11])*u + Bf - q
        f2 = A/c2
        ff = B/cf
        if not full:
            return f2, ff
        c2p = (1.+xi[1])*float(self.c2d(y))
        cfp = (1.+xi[0])*float(self.cfd(z))
        Gp = np.exp(xi[2])*float(self.ggd(.5*(y+z)))
        phip = -4.*z**3/den
        qy = .5*Gp*D - G
        qz = .5*Gp*D + G
        fx = np.array([[(qy - xi[5]/self.sT - 2.*k*r/self.sT)/c2 - f2*c2p/c2, qz/c2],
                       [-qy/cf, (xi[3]*phip - qz)/cf - ff*cfp/cf]])
        fxi = np.zeros((2, 12))
        fxi[0, 1] = -f2/(1.+xi[1])
        fxi[0, 2] = q/c2
        fxi[0, 3] = fxi[0, 4] = -1./c2
        fxi[0, 5] = -r/c2
        fxi[1, 0] = -ff/(1.+xi[0])
        fxi[1, 2] = -q/cf
        fxi[1, 3] = phi/cf
        fxi[1, 11] = u/cf
        return f2, ff, fx, fxi

    def fx_fxi(self, xi, y=5., z=5., u=0., quadratic_truth_W=0.):
        """Analytic f_x and f_xi at one state (pure point, no integration)."""
        xi = np.asarray(xi, float)
        return self._eval(xi, float(y), float(z), float(u), float(quadratic_truth_W), True)[2:]

    def _rhs(self, xi, t0, u0, slope, k, with_sens, scales):
        if not with_sens:
            def rhs(t, Y):
                return np.array(self._eval(xi, Y[0], Y[1], u0 + slope*(t - t0), k, False))
            return rhs

        def rhs(t, Y):
            f2, ff, fx, fxi = self._eval(xi, Y[0], Y[1], u0 + slope*(t - t0), k, True)
            S = Y[2:].reshape(2, 12)
            return np.concatenate(([f2, ff], (fx@S + fxi*scales).ravel()))
        return rhs

    # ------------------------------------------------------------- integration
    def _knots(self, design, future_s):
        """Explicit piecewise-linear segments, merged only across unchanged slope."""
        t = np.asarray(design['time_s'], float)
        p = np.asarray(design['power_W'], float)
        keep = np.concatenate(([True], np.diff(t) > 1e-12))
        t, p = t[keep], p[keep]
        horizon = float(self.horizon)
        keep = t <= horizon + 1e-9
        t, p = t[keep], p[keep]
        last = float(p[-1])
        ts, ps = list(t), list(p)
        if ts[-1] < horizon - 1e-9:
            ts.append(horizon)
            ps.append(last)
        if future_s > 0:
            for step in list(np.arange(2., future_s, 2.)) + [future_s]:
                ts.append(horizon + float(step))
                ps.append(last)
        t = np.asarray(ts)
        p = np.asarray(ps)
        sl = np.diff(p)/np.diff(t)
        tol = 1e-12*np.maximum(1., np.abs(sl))
        segs = []
        start, u0, m = 0, float(p[0]), float(sl[0])
        for j in range(1, len(sl)):
            if abs(sl[j] - m) > tol[j]:
                segs.append((float(t[start]), float(t[j]), u0, m))
                start, u0, m = j, float(p[j]), float(sl[j])
        segs.append((float(t[start]), float(t[-1]), u0, m))
        return segs

    def _integrate(self, xi, segs, k, with_sens, refined):
        nvar = 26 if with_sens else 2
        Y = np.zeros(nvar)
        Y[:2] = xi[7:9]
        if with_sens:
            S0 = Y[2:].reshape(2, 12)
            S0[0, 7] = self.scales[7]
            S0[1, 8] = self.scales[8]
        rtol, atol, mstep = (2e-10, 2e-11, .5) if refined else (1e-9, 1e-10, 1.)
        start = time.monotonic()
        nfev = 0
        sols = []
        for ta, tb, u0, m in segs:
            sol = solve_ivp(self._rhs(xi, ta, u0, m, k, with_sens, self.scales), (ta, tb), Y,
                            method='Radau', dense_output=True, max_step=mstep,
                            rtol=rtol, atol=atol)
            if not sol.success:
                raise DomainError(sol.message)
            nfev += sol.nfev
            Y = sol.y[:, -1].copy()
            sols.append({'t0': ta, 't1': tb, 'sol': sol})
        return sols, nfev, time.monotonic() - start

    def _dense(self, sols, times):
        times = np.atleast_1d(np.asarray(times, float))
        starts = np.array([s['t0'] for s in sols])
        idx = np.clip(np.searchsorted(starts, times, side='right') - 1, 0, len(sols) - 1)
        out = np.empty((sols[0]['sol'].y.shape[0], times.size))
        for j, s in enumerate(sols):
            mask = idx == j
            if mask.any():
                out[:, mask] = s['sol'].sol(times[mask])
        return out

    # ------------------------------------------------------------------- domain
    def _check(self, xi):
        if xi.shape != (12,) or not np.isfinite(xi).all():
            raise DomainError('Invalid parameter vector')
        if np.any(np.abs(xi[:2]) > .1) or abs(xi[2]) > np.log(2.) or abs(xi[11]) > .05:
            raise DomainError('Parameter outside declared domain')
        # Estimator bounds stay the frozen ones; forward also admits the
        # truth-stress envelope bf in [0, max(2 W, 2*nominal)] (never estimated).
        if xi[3] < 0. or xi[3] > max(2., 2.*self.anchor['Bf_W']):
            raise DomainError('Bias power outside truth-stress envelope')
        if np.any(xi[7:9] < self.grid[0]) or np.any(xi[7:9] > self.grid[-1]):
            raise DomainError('Initial temperature outside property table')

    # ------------------------------------------------------------------ public
    def forward(self, xi, design, refined=False, with_sensitivity=True,
                quadratic_truth_W=0., future_s=0.):
        """Return (mean_flat, J_physical, metadata); J_physical is None if disabled."""
        start = time.monotonic()
        xi = np.asarray(xi, float)
        self._check(xi)
        k = float(quadratic_truth_W)
        future_s = float(future_s)
        horizon = float(self.horizon)
        segs = self._knots(design, future_s)
        sols, nfev, wall = self._integrate(xi, segs, k, with_sensitivity, refined)
        m = len(self.measurement_end)
        loc = self.measurement_end[:, None] - APERTURE + APERTURE*OFFSETS
        V = self._dense(sols, loc.ravel())
        means = np.tensordot(V[:2].reshape(2, m, 3), WEIGHTS, axes=([2], [0]))
        mean = (means + np.array([xi[9], xi[10]])[:, None]).T.ravel()
        if not np.isfinite(mean).all():
            raise DomainError('Nonfinite temperature prediction')
        grid = np.concatenate([np.arange(s['t0'], s['t1'], .1) for s in sols]
                              + [np.array([s['t1'] for s in sols])])
        trace = self._dense(sols, np.unique(grid))[:2]
        excursion = float(np.max(np.abs(trace - xi[7:9, None])))
        Yh = self._dense(sols, [horizon])[:, 0]
        J = None
        final_J = None
        if with_sensitivity:
            S = V[2:].reshape(2, 12, m, 3)
            J = (np.tensordot(S, WEIGHTS, axes=([3], [0]))/self.scales[None, :, None]
                 ).transpose(2, 0, 1).reshape(2*m, 12)
            J[0::2, 9] += 1.
            J[1::2, 10] += 1.
            final_J = Yh[2:].reshape(2, 12)/self.scales[None, :]
        future_state = future_J = None
        if future_s > 0:
            Yf = self._dense(sols, [horizon + future_s])[:, 0]
            future_state = Yf[:2].copy()
            if with_sensitivity:
                future_J = Yf[2:].reshape(2, 12)/self.scales[None, :]
        wall_s = time.monotonic() - start
        meta = {'wall_s': wall_s, 'wall': wall_s,
                'nfev': nfev, 'n_segments': len(segs), 'n_meas': m,
                'horizon_s': horizon, 'future_s': future_s,
                'quadratic_truth_W': k,
                'truth_only_terms': 'quadratic_N_truth_not_estimated' if k else None,
                'future_endpoint_kind': 'physical_state_memory_not_learned_parameter',
                'excursion_K': excursion, 'local_domain_ok': bool(excursion <= min(10., .1*self.Tr)),
                'minimum_temperature_K': float(trace.min()), 'maximum_temperature_K': float(trace.max()),
                'final_state_K': Yh[:2].copy(), 'final_state_J_physical': final_J,
                'future_state_K': future_state, 'future_state_J_physical': future_J}
        return mean, J, meta
