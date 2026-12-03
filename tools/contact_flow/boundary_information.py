#!/usr/bin/env python3
"""Boundary-conditioned contact flow: T2 as a measured input, Tf-only likelihood.

This is a *distinct* required method, not a second opinion on ``local_5k.py``.
``local_5k.py`` keeps the old two-node likelihood in which T2 is a predicted
state.  Here T2 is a **measured boundary input**, which is what the handoff
section 4 step 3 asks for: when T2 becomes a boundary condition, the Jacobian and
the likelihood must be recomputed, and the old likelihood must not be reused.

Object
------
One ODE, fixture only::

    C_eff(Tf) dTf/dt = (1+gain) P(t) + Bf*phi(Tf) - q_c(t)
    q_c(t)         = G(m) (Tf - T2obs(t)),      m = (T2obs + Tf)/2
    C_eff(Tf)      = (1+af) Cf(Tf),   phi = (env^4 - Tf^4)/(env^4 - Tr^4)

``T2_true(t) = T2_observed_mean(t) - bias_T2 - sum_k delta_k h_k(t)`` with
``T2_observed_mean`` the old-model nominal path used as the synthetic conditional
curve, ``bias_T2`` the observed-minus-true sensor error, and ``h_k`` linear hats at the0.4s sampling
timestamps (150 nodes including t=0).  There is **no C2, N0 or NT coordinate** in
this likelihood: the second stage is an input, not a modelled object.

Likelihood
----------
Tf rows only.  The 149 T2 samples are consumed as input; adding them again as
observations would double-count, so they are excluded structurally and the row
count is asserted to equal the Tf sample count.

Posterior
---------
``Kpost = (K0^-1 + Jy^T Sigma_Tf^-1 Jy)^-1`` with ``Sigma_Tf = white_sd_K^2 I``.
At this anchor the original drift ramp is saturated; its variance is included
once in both sensor-bias variances and their covariance in K0. Thus
``cov(bias_T2,bias_Tf)=0.005^2+drift_sd_K^2``. It is not whitened a second time.
Boundary white errors have the stated ``white_sd_K`` prior on each hat mode.
This is expected local covariance information, not a fitted posterior-mean update.

Every number here is dry synthetic 5 K, ``test_only``, conditional on the old
nominal T2 curve.  No real-stand threshold, no empirical coverage, no
copper-conductivity claim (that coordinate does not exist), no server execution.
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import csv
import hashlib
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
TOOLS = ROOT / "tools"
LOCAL5K = ROOT / ".local/output/cvtl-first-trial-20261124/release/local-5K"
OUT = LOCAL5K / "boundary-conditioned"

THETA = ("af", "log_G", "Bf_W", "gain_P", "Tf0_K", "bias_Tf_K", "bias_T2_K")
N_ACT = len(THETA)
OLD_INDEX = (0, 2, 3, 11, 8, 10, 9)     # new -> old 12-vector index
OLD_NAMES = ("af", "a2", "log_G", "Bf_W", "N0_W", "NT_W", "h_W",
             "T20_K", "Tf0_K", "bias_T2_K", "bias_Tf_K", "gain_P")
HORIZON = 60.0
FRONT_END = 18.0
STEPS = {"coarse": 0.01, "refine": 0.005}
MAX_OBJECT_SOLVES = 4                   # 2 designs x 2 resolutions

FROZEN_SHA = {
    "tools/fisher_identifiability/model.py": "7dda13a56b1ed294db4ceb77a196fb0024bc366abaafc0d0947937b71fd54f03",
    "tools/fisher_identifiability/information.py": "53933f73ca1732282ff9aa9ce3fd48ebe97a0864d08756de4eee4a59c189a6d0",
    "tools/fisher_predictive/sensitivity.py": "78fb16fd13d34bfae864d61d0d34a6ce92985b4320d7785b62b1a642594aa9de",
    "tools/fisher_predictive/inputs.json": "13af464dbfaed1477627426dc792431390e442df9f85be3f68b428d4a0a9e190",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tkey(t):
    return round(float(t), 9)


def gate(cond, msg):
    if not cond:
        raise RuntimeError(msg)


# ------------------------------------------------------------------ hat basis
def hat_basis(t, nodes):
    """Linear hat functions at ``nodes``; index k is 1 at nodes[k]."""
    t = np.asarray(t, float).ravel()
    nodes = np.asarray(nodes, float)
    out = np.zeros((t.size, nodes.size))
    i = np.clip(np.searchsorted(nodes, t) - 1, 0, nodes.size - 2)
    span = nodes[i + 1] - nodes[i]
    w = (t - nodes[i]) / span
    keep_lo = (t >= nodes[0] - 1e-12) & (t <= nodes[-1] + 1e-12)
    j = np.arange(t.size)[keep_lo]
    out[j, i[keep_lo]] = 1.0 - w[keep_lo]
    out[j, i[keep_lo] + 1] = w[keep_lo]
    return out


class Dense1D:
    """Fast scalar evaluation of one component of the frozen dense solution."""

    def __init__(self, rec, row):
        self.row = int(row)
        self.starts = np.array([s["t0"] for s in rec["sols"]], float)
        self.sols = [s["sol"] for s in rec["sols"]]

    def __call__(self, t):
        i = int(np.searchsorted(self.starts, float(t), side="right")) - 1
        i = min(max(i, 0), len(self.sols) - 1)
        return float(self.sols[i].sol(float(t))[self.row])


# --------------------------------------------------------------- object model
class BoundaryObject:
    """Tf-only object ODE with T2 as a known curve, plus variational columns."""

    def __init__(self, cf, G, env, Tr, bf, t2fun, nodes, white_sd):
        self.cf, self.G = cf, G
        self.cfd, self.Gd = cf.derivative(), G.derivative()
        self.A_cf = cf.antiderivative()
        self.env, self.Tr = float(env), float(Tr)
        self._env4 = self.env ** 4
        self._den = self._env4 - self.Tr ** 4
        self.bf = float(bf)
        self.t2 = t2fun
        self.nodes = np.asarray(nodes, float)
        self.white_sd = float(white_sd)
        self.n_hat = self.nodes.size
        self.n_sens = N_ACT + self.n_hat
        self.n_state = 1 + self.n_sens

    # --- physics pieces at one state
    def _pieces(self, Tf, T2, P, th):
        af, lg, bf, gain = th["af"], th["log_G"], th["Bf_W"], th["gain_P"]
        C = (1.0 + af) * float(self.cf(Tf))
        dC = (1.0 + af) * float(self.cfd(Tf))
        scale = np.exp(lg)
        m = 0.5 * (T2 + Tf)
        dT = Tf - T2
        Gm = scale * float(self.G(m))
        Gd = scale * float(self.Gd(m))
        q = Gm * dT
        phi = (self._env4 - Tf ** 4) / self._den
        dphi = -4.0 * Tf ** 3 / self._den
        Pe = (1.0 + gain) * P
        f = (Pe + bf * phi - q) / C
        q_Tf = 0.5 * Gd * dT + Gm
        q_T2 = 0.5 * Gd * dT - Gm
        f_Tf = (bf * dphi - q_Tf) / C - f * dC / C
        f_T2 = -q_T2 / C
        direct = np.zeros(self.n_sens)
        direct[0] = -f / (1.0 + af)
        direct[1] = -q / C
        direct[2] = phi / C
        direct[3] = P / C
        return {"f": f, "f_Tf": f_Tf, "f_T2": f_T2, "direct": direct,
                "q": q, "phi": phi, "C": C, "q_Tf": q_Tf, "q_T2": q_T2}

    def _dT2_dtheta(self, t):
        v = np.zeros(self.n_sens)
        v[5] = 0.0                    # bias_Tf does not touch the input
        # y2 = T2_true + bias_T2 + eps2.  The same positive sensor-bias
        # convention is used for Tf, so a measured boundary is corrected with
        # a MINUS sign; keep the positive common calibration covariance.
        v[6] = -1.0
        v[N_ACT:] = -hat_basis(t, self.nodes)[0]
        return v

    # --- integrator, chunked so dense output never accumulates
    def _solve(self, th, edges, want_times, with_sens, step, rtol, atol, Pfun):
        Tf0 = float(th["Tf0_K"])
        if with_sens:
            Y = np.zeros(self.n_state)
            Y[0] = Tf0
            Y[1 + 4] = 1.0            # dTf/dTf0 = 1
        else:
            Y = np.array([Tf0])

        def rhs(t, y):
            Tf = y[0]
            input_error=th.get('boundary_error_K')
            boundary=self.t2(t)-th.get('bias_T2_K',0.)
            if input_error is not None:boundary-=hat_basis(t,self.nodes)[0]@input_error
            p = self._pieces(Tf, boundary, Pfun(t), th)
            if not with_sens:
                return np.array([p["f"]])
            S = y[1:]
            dS = p["f_Tf"] * S + p["direct"] + p["f_T2"] * self._dT2_dtheta(t)
            return np.concatenate(([p["f"]], dS))

        from scipy.integrate import solve_ivp
        got = {}
        for a, b in zip(edges[:-1], edges[1:]):
            sel = want_times[(want_times > a + 1e-12) & (want_times < b - 1e-12)]
            te = np.concatenate(([a], sel, [b])) if sel.size else np.array([a, b])
            # the contact transient has tau ~ 16 ms: resolve it explicitly rather
            # than trusting a 5 ms cap to carry the startup exponential
            mstep = step if a >= 0.2 else min(step, 5e-4)
            sol = solve_ivp(rhs, (a, b), Y, method="DOP853", t_eval=te,
                            rtol=rtol, atol=atol, max_step=mstep)
            gate(sol.success, f"object solve failed in [{a},{b}]: {sol.message}")
            for j, tt in enumerate(sol.t):
                got[tkey(tt)] = sol.y[:, j].copy()
            Y = sol.y[:, -1].copy()
        return got

    # --- observation assembly
    def observe(self, got, ap_times, ap_w, tf_times):
        """Tf aperture mean and Jy (Tf rows only)."""
        S = np.empty((tf_times.size, self.n_sens))
        mean = np.empty(tf_times.size)
        pos = 0
        for j in range(tf_times.size):
            cols = slice(pos, pos + 3)
            Ys = np.stack([got[tkey(t)] for t in ap_times[cols]])
            mean[j] = ap_w @ Ys[:, 0]
            S[j] = ap_w @ Ys[:, 1:]
            pos += 3
        # bias_Tf is coordinate 5 of the augmented theta: it is a pure observation
        # offset, so its state-sensitivity column is structurally zero and the
        # column is exactly 1.  No extra column is appended.
        gate(np.abs(S[:, 5]).max() < 1e-300, "bias_Tf leaked into the state")
        J = S.copy()
        J[:, 5] = 1.0
        return mean, J

    def mean_only(self, th, edges, want_times, step, rtol, atol, Pfun):
        got = self._solve(th, edges, want_times, False, step, rtol, atol, Pfun)
        return np.array([got[tkey(t)][0] for t in want_times])

    def aperture_mean(self, th, edges, ap_times, ap_w, tf_times, step, rtol, atol, Pfun):
        """Same 100 ms three-point aperture as ``observe``, mean-only solve."""
        want = np.unique(ap_times)
        vals = self.mean_only(th, edges, want, step, rtol, atol, Pfun)
        look = {tkey(t): v for t, v in zip(want, vals)}
        out = np.empty(tf_times.size)
        for j in range(tf_times.size):
            out[j] = ap_w @ np.array([look[tkey(t)] for t in ap_times[3 * j:3 * j + 3]])
        return out+th.get('bias_Tf_K',0.)


# ---------------------------------------------------------------- quadrature
def leggauss_edges(edges, n=8):
    xg, wg = np.polynomial.legendre.leggauss(int(n))
    ts, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        h = 0.5 * (b - a)
        c = 0.5 * (b + a)
        ts.append(c + h * xg)
        ws.append(h * wg)
    return np.concatenate(ts), np.concatenate(ws)


def integrate_power(a, b, tk, pk):
    total = 0.0
    inner = [float(k) for k in tk if a < float(k) < b]
    edges = [float(a)] + inner + [float(b)]
    for l, r in zip(edges[:-1], edges[1:]):
        total += 0.5 * (float(np.interp(l, tk, pk)) + float(np.interp(r, tk, pk))) * (r - l)
    return total


def build_edges(design, horizon=HORIZON):
    pw = np.asarray(design["time_s"], float)
    pw = pw[pw <= horizon + 1e-9]
    ints = np.arange(0.0, horizon + 1e-9, 1.0)
    # geometric refinement matched to the contact time constant (16 ms): the
    # startup transient must be resolved by the quadrature, not only by the solver
    near = np.concatenate(([0.0], np.geomspace(1e-4, 2.0, 30)))
    e = np.unique(np.concatenate([pw, ints, near, [horizon]]))
    return e[(e >= 0.0) & (e <= horizon + 1e-9)]


# ----------------------------------------------------------------------- main
def main():
    global OUT
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    OUT=args.output.resolve()
    if OUT.exists():raise FileExistsError('Existing boundary result preserved; choose --output NEW')
    t_start = time.monotonic()
    for rel, want in FROZEN_SHA.items():
        got = sha256(ROOT / rel)
        gate(got == want, f"frozen library changed: {rel} {got} != {want}")

    if str(TOOLS / "fisher_identifiability") not in sys.path:
        sys.path.append(str(TOOLS / "fisher_identifiability"))

    l5 = _load("local_5k_mod", TOOLS / "contact_flow/local_5k.py")
    base = l5.Local5K()
    gate(base.inputs["profile"] == "test_only", "profile must be test_only")
    gate(abs(base.anchor["Tr_K"] - 5.0) < 1e-12, "5 K only")
    gate(base.anchor["regime"] == "T5", "T5 only")

    designs = {d["id"]: d for d in base.model.designs() if d["id"] in ("U1", "U4")}
    gate(set(designs) == {"U1", "U4"}, f"expected U1,U4 got {sorted(designs)}")

    # ---- old-model nominal trajectories supply the conditional T2 curve (2 solves)
    old_rec = {d: base.solve(designs[d], True) for d in ("U1", "U4")}
    old_model_solves = base.n_ode

    white_sd = float(base.inputs["white_sd_K"])
    ap = np.array([.1127016653792583, .5, .8872983346207417])
    ap_w = np.array([5 / 18, 8 / 18, 5 / 18])
    meas_end = np.asarray(base.model.measurement_end, float)
    ap_times = (meas_end[:, None] - 0.1 + 0.1 * ap[None, :]).ravel()
    nodes = np.concatenate(([0.0], meas_end))          # 150 hat nodes

    results, object_solves, fd_scalar_solves = {}, 0, 0
    checks = {"object_solves": {}, "fd": {}, "resolution": {}, "tf_reproduction": {},
              "balance": {}, "gauge": {}}

    for did in ("U1", "U4"):
        design = designs[did]
        t2fun = Dense1D(old_rec[did], 0)
        obj = BoundaryObject(base.model.cf, base.model.gg,
                             base.model.env, base.model.Tr, base.anchor["Bf_W"],
                             t2fun, nodes, white_sd)
        edges = build_edges(design)
        gn, gw = leggauss_edges(edges, 12)
        tk = np.asarray(design["time_s"], float)
        pk = np.asarray(design["power_W"], float)
        Pfun = lambda t: float(np.interp(t, tk, pk))

        th = {"af": 0.0, "log_G": 0.0, "Bf_W": float(base.anchor["Bf_W"]),
              "gain_P": 0.0, "Tf0_K": float(base.anchor["Tf_initial_K"]),
              "bias_Tf_K": 0.0, "bias_T2_K": 0.0}

        per_res = {}
        for tag in ("coarse", "refine"):
            gate(object_solves < MAX_OBJECT_SOLVES, "object ODE budget exceeded")
            want = np.unique(np.concatenate([ap_times, gn, edges, meas_end]))
            got = obj._solve(th, edges, want, True, STEPS[tag],
                             2e-9 if tag == "coarse" else 2e-10,
                             1e-11 if tag == "coarse" else 1e-12, Pfun)
            object_solves += 1
            per_res[tag] = got
            checks["object_solves"][f"{did}/{tag}"] = {
                "step_s": STEPS[tag], "n_times": int(want.size),
                "n_state": obj.n_state, "n_hat": obj.n_hat}

        got = per_res["refine"]
        mean_tf, Jy = obj.observe(got, ap_times, ap_w, meas_end)

        # T2 is an input: the likelihood must not contain T2 rows
        gate(Jy.shape[0] == meas_end.size,
             f"{did}: {Jy.shape[0]} rows, expected {meas_end.size} Tf rows only")

        # --- old model reproduces the object when the true T2 is the input
        Tf_ref = np.array([got[tkey(t)][0] for t in meas_end])
        oldTf = np.array([float(base.model._dense(old_rec[did]["sols"], [t])[1, 0])
                          for t in meas_end])
        checks["tf_reproduction"][did] = float(np.abs(Tf_ref - oldTf).max())

        # --- priors
        K0_old = base.priors()
        K0_act = K0_old[np.ix_(OLD_INDEX, OLD_INDEX)]
        # At this frozen5K anchor the shared drift ramp has saturated, so the
        # original rank-one drift is exactly a constant common sensor offset.
        # Put it in BOTH sensor priors with their cross-covariance, rather than
        # whitening Tf by it while silently omitting it from the T2 boundary.
        gate(float(base.anchor['source_time_s'])>=float(base.inputs['drift_ramp_s']),
             'non-saturated boundary drift requires an explicit temporal mode')
        drift_variance=float(base.inputs['drift_sd_K'])**2
        K0_act[np.ix_([5,6],[5,6])]+=drift_variance
        n_aug = N_ACT + obj.n_hat
        K0 = np.zeros((n_aug, n_aug))
        K0[:N_ACT, :N_ACT] = K0_act
        K0[N_ACT:, N_ACT:] = white_sd ** 2 * np.eye(obj.n_hat)
        gate(abs(K0[5, 6] - (0.005 ** 2+drift_variance)) < 1e-18, "bias_T2/bias_Tf/common drift correlation lost")

        # --- Tf-only likelihood and posterior
        src = float(base.anchor["source_time_s"])
        Jw = Jy/white_sd  # common calibration/drift already lives in augmented K0
        fim = Jw.T @ Jw
        Kpost = np.linalg.inv(np.linalg.inv(K0) + fim)
        Kpost = 0.5 * (Kpost + Kpost.T)
        gate(np.linalg.eigvalsh(Kpost).min() > -1e-12,
             f"{did}: Kpost is not PSD")

        # --- window contact mean and its gradient, same units as the point
        rows, win_J = [], {}
        for label, a, b in request():
            if a < 0.0 or b > HORIZON or b <= a:
                rows.append({"design": did, "label": label,
                             "status": "not_available", "t_lo_s": a, "t_hi_s": b,
                             "reason": "needs t<0: no steady state before the program starts"
                             if a < 0.0 else "outside [0,60] s"})
                continue
            mskip = (gn >= a - 1e-12) & (gn <= b + 1e-12)
            ts, ws = gn[mskip], gw[mskip]
            Y = np.stack([got[tkey(t)] for t in ts])
            Tf = Y[:, 0]
            S = Y[:, 1:1 + obj.n_sens]
            T2 = np.array([t2fun(float(t)) for t in ts])
            pcs = [obj._pieces(Tf[j], T2[j], Pfun(ts[j]), th) for j in range(ts.size)]
            q = np.array([p["q"] for p in pcs])
            q_tf = np.array([p["q_Tf"] for p in pcs])
            q_t2 = np.array([p["q_T2"] for p in pcs])
            dT2 = np.stack([obj._dT2_dtheta(float(t)) for t in ts])
            dq = (q_tf[:, None] * S + q_t2[:, None] * dT2)
            dq[:, 1] += q                                    # direct dq/dlog_G
            L = b - a
            q_int = float(ws @ q)
            gq = (ws[:, None] * dq).sum(axis=0) / L
            gq_aug = np.zeros(n_aug)
            gq_aug[:N_ACT] = gq[:N_ACT]
            gq_aug[N_ACT:] = gq[N_ACT:]
            # closure: integral of the object ODE rearranged for q
            ip = integrate_power(a, b, tk, pk)
            ibf = float(th["Bf_W"]) * float(ws @ np.array([p["phi"] for p in pcs]))
            # true window endpoints, not the first/last Gauss node
            Tf_a = float(got[tkey(a)][0])
            Tf_b = float(got[tkey(b)][0])
            dHf = float(obj.A_cf(Tf_b) - obj.A_cf(Tf_a)) * (1.0 + th["af"])
            qbal = (1.0 + th["gain_P"]) * ip + ibf - dHf
            rows.append({
                "design": did, "label": label, "status": "computed",
                "role": ("no_front_constant_power" if did == "U1" else
                         ("on_front" if b <= FRONT_END else
                          ("after_front_flat" if a >= FRONT_END else "spanning_front_to_flat"))),
                "t_lo_s": a, "t_hi_s": b, "L_s": L,
                "q_mean_W": q_int / L,
                "u_prior_mW": float(1e3 * np.sqrt(gq_aug @ K0 @ gq_aug)),
                "u_post_mW": float(1e3 * np.sqrt(gq_aug @ Kpost @ gq_aug)),
                "balance_err_mW": 1e3 * (q_int - qbal) / L,
                "reason": ""})
            win_J[(did, label)] = gq_aug

        # --- instantaneous 60 s control
        T60 = got[tkey(60.0)]
        p60 = obj._pieces(T60[0], float(t2fun(60.0)), Pfun(60.0), th)
        g60 = p60["q_Tf"] * T60[1:1 + obj.n_sens] + \
            p60["q_T2"] * obj._dT2_dtheta(60.0)
        g60 = g60.copy()
        g60[1] += p60["q"]
        g60_aug = np.zeros(n_aug)
        g60_aug[:N_ACT] = g60[:N_ACT]
        g60_aug[N_ACT:] = g60[N_ACT:]

        # --- refinement / resolution check
        got_c = per_res["coarse"]
        dq_res = 0.0
        for label, a, b in request():
            if a < 0 or b > HORIZON or b <= a:
                continue
            m2 = (gn >= a - 1e-12) & (gn <= b + 1e-12)
            qr = [obj._pieces(got[tkey(t)][0], float(t2fun(float(t))),
                              Pfun(float(t)), th)["q"] for t in gn[m2]]
            qc = [obj._pieces(got_c[tkey(t)][0], float(t2fun(float(t))),
                              Pfun(float(t)), th)["q"] for t in gn[m2]]
            dq_res = max(dq_res, abs(float(gw[m2] @ np.array(qr))
                                     - float(gw[m2] @ np.array(qc)))
                         / (b - a))
        checks["resolution"][did] = float(1e3 * dq_res)

        # --- independent FD on the af, Bf, log_G columns
        # Central differences at three steps: truncation scales as h^2 and roundoff
        # as 1/h, so the converged value is the best of the sequence and the
        # sequence itself is the evidence that the analytic column is right.
        for name, idx in (("af", 0), ("Bf_W", 2), ("log_G", 1), ("bias_Tf_K",5), ("bias_T2_K",6)):
            sd = float(np.sqrt(K0[idx, idx]))
            an = Jy[:, idx]
            scale_an = max(np.abs(an).max(), 1e-300)
            seq = []
            for frac in (0.1, 0.02, 0.004):
                h = frac * sd
                out = []
                for sgn in (+1, -1):
                    thp = dict(th)
                    thp[name] = th[name] + sgn * h
                    out.append(obj.aperture_mean(thp, edges, ap_times, ap_w, meas_end,
                                                 0.01, 1e-9, 1e-11, Pfun))
                    fd_scalar_solves+=1
                fd = (out[0] - out[1]) / (2 * h)
                seq.append({"step": h, "max_rel_err": float(np.abs(fd - an).max() / scale_an)})
            best = min(seq, key=lambda d: d["max_rel_err"])
            checks["fd"][f"{did}/{name}"] = {
                "steps": [d["step"] for d in seq],
                "max_rel_err_by_step": [d["max_rel_err"] for d in seq],
                "converged_rel_err": best["max_rel_err"],
                "converged_step": best["step"],
                "max_abs_analytic": float(np.abs(an).max())}
        h=1e-4;node=obj.n_hat//2;out=[]
        for sign in [1.,-1.]:
            shifted=dict(th);shifted['boundary_error_K']=np.zeros(obj.n_hat);shifted['boundary_error_K'][node]=sign*h
            out.append(obj.aperture_mean(shifted,edges,ap_times,ap_w,meas_end,.01,1e-9,1e-11,Pfun));fd_scalar_solves+=1
        fd=(out[0]-out[1])/(2*h);an=Jy[:,N_ACT+node]
        checks['fd'][f'{did}/boundary_white_hat']={'converged_rel_err':float(np.max(abs(fd-an))/max(np.max(abs(an)),1e-12)),
           'converged_step':h,'boundary_node':node}

        # --- gauge: contact offset vs background.  The least-shrunk direction is
        # the one the Tf-only data does not constrain; its prior must not vanish.
        Ka = Kpost[:N_ACT, :N_ACT]
        K0a = K0[:N_ACT, :N_ACT]
        ev, evec = np.linalg.eigh(Ka)
        ratios, dirs = [], []
        for k in range(N_ACT):
            u = evec[:, k]
            pri = float(u @ K0a @ u)
            ratios.append(float(np.sqrt(max(ev[k], 0.0) / pri)) if pri > 0 else np.inf)
            dirs.append(u)
        kmin = int(np.argmax(ratios))
        u = dirs[kmin]
        nrm = float(np.linalg.norm(u[1:3])) or 1.0
        checks["gauge"][did] = {
            "least_shrunk_ratio": ratios[kmin],
            "prior_sd_along_it": float(np.sqrt(u @ K0a @ u)),
            "post_sd_along_it": float(np.sqrt(max(u @ Ka @ u, 0.0))),
            "Bf_component": float(u[2]), "log_G_component": float(u[1]),
            "Bf_over_logG_normalised": float(u[2] / nrm), "logG_over_logG_normalised": float(u[1] / nrm),
            "interpretation": ("prior-dominated: the Tf-only likelihood barely shrinks "
                              "this combination of background Bf and contact log_G" if
                              ratios[kmin] > 0.9 else
                              "partly constrained by the Tf data"),
        }
        # the physically named degeneracy: background Bf vs contact log_G
        idx2 = [1, 2]
        G2 = K0[np.ix_(idx2, idx2)]
        H2 = Kpost[np.ix_(idx2, idx2)]
        w, V = np.linalg.eigh(G2)
        Wh = V @ np.diag(1.0 / np.sqrt(w)) @ V.T
        ev2 = np.linalg.eigvalsh(Wh @ H2 @ Wh)
        r2 = np.sqrt(np.clip(ev2, 0.0, None))
        vmin = V @ np.diag(1.0 / np.sqrt(w)) @ np.linalg.eigh(Wh @ H2 @ Wh)[1][:, -1]
        vmin = vmin / np.linalg.norm(vmin)
        checks["gauge"][did]["bg_vs_contact"] = {
            "shrink_factors": [float(x) for x in r2],
            "least_shrunk": float(r2[-1]),
            "prior_dominated": bool(r2[-1] > 0.9),
            "direction_logG_over_Bf": [float(vmin[0]), float(vmin[1])],
            "post_corr_Bf_logG": float(H2[0, 1] / np.sqrt(H2[0, 0] * H2[1, 1])),
            "note": ("background offset and contact conductance are degenerate in the "
                     "steady balance G(Tf-T2)=P+Bf*phi, so their combination survives "
                     "at prior width; this is not a copper-conductivity measurement"),
        }

        results[did] = {
            "obj": obj, "got": got, "mean_tf": mean_tf, "Jy": Jy, "Jw": Jw,
            "K0": K0, "Kpost": Kpost, "fim": fim, "th": th, "edges": edges,
            "gn": gn, "gw": gw, "rows": rows, "win_J": win_J,
            "g60_aug": g60_aug, "q60": float(p60["q"]),
            "n_aug": n_aug,
        }

    gate(object_solves == MAX_OBJECT_SOLVES,
         f"object solves {object_solves} != {MAX_OBJECT_SOLVES}")

    # ------------------------------------------------------------- outputs
    OUT.mkdir(parents=True, exist_ok=True)

    # per-source table and window changes
    src_rows, win_rows = [], []
    for did in ("U1", "U4"):
        r = results[did]
        K0, Kp = r["K0"], r["Kpost"]
        cn = np.linalg.norm(r["Jw"] * np.r_[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                           np.ones(r["obj"].n_hat)], axis=0)
        g = r["g60_aug"]
        tot = float(g @ Kp @ g)
        labels = list(THETA) + [f"T2hat_{i:03d}" for i in range(r["obj"].n_hat)]
        for i, nm in enumerate(labels):
            src_rows.append({
                "design": did, "coordinate": nm, "index": i,
                "prior_sd": float(np.sqrt(K0[i, i])),
                "post_sd": float(np.sqrt(max(Kp[i, i], 0.0))),
                "whitened_visibility": float(cn[i]),
                "dq_dtheta": float(g[i]),
                "dq_times_prior_sd_mW": float(1e3 * g[i] * np.sqrt(K0[i, i])),
                "sigma_after_contribution_mW": float(1e3 * abs(g[i]) * np.sqrt(max(Kp[i, i], 0.0))),
                "variance_share_post": float(g[i] ** 2 * Kp[i, i] / tot) if tot > 0 else 0.0,
            })
        for row in r["rows"]:
            if row["status"] != "computed":
                win_rows.append({**row, "u_old_control_mW": None, "delta_vs_control_mW": None})
                continue
            win_rows.append({**row,
                             "u_old_control_mW": None,
                             "delta_vs_control_mW": None})

    # old-model control widths for the same windows (labels aligned)
    control = {}
    for did in ("U1", "U4"):
        Kold = base.old_package(did)["Kpost"]
        for label, a, b in request():
            if a < 0 or b > HORIZON or b <= a:
                continue
            w = base.window(old_rec[did], designs[did], a, b, n=8)
            control[(did, label)] = float(1e3 * np.sqrt(w["grad_mean"] @ Kold @ w["grad_mean"]))
    for row in win_rows:
        if row["status"] != "computed":
            continue
        key = (row["design"], row["label"])
        row["u_old_control_mW"] = control.get(key)
        row["delta_vs_control_mW"] = (None if control.get(key) is None
                                      else row["u_post_mW"] - control[key])

    # prior-calibration price: halve Bf / sensor / contact, one at a time
    cal_rows = []
    for did in ("U1", "U4"):
        r = results[did]
        K0, Kp, g = r["K0"], r["Kpost"], r["g60_aug"]
        for label, idx in (("none", []), ("Bf_W", [2]), ("log_G_contact", [1]),
                           ("sensor_bias", [5, 6])):
            if not idx:
                val = float(1e3 * np.sqrt(g @ Kp @ g))
                cal_rows.append({"design": did, "refined": label, "mW": val})
                continue
            S = np.array(idx, int)
            R = K0[np.ix_(S,S)]/3.0  # preserve common errors in the external calibration
            Kn = Kp - Kp[:, S] @ np.linalg.solve(Kp[np.ix_(S, S)] + R, Kp[S, :])
            cal_rows.append({"design": did, "refined": label,
                             "mW": float(1e3 * np.sqrt(g @ Kn @ g))})

    # arrays
    np.savez_compressed(
        OUT / "boundary_jacobians.npz",
        t_tf=meas_end, theta_active=np.array(THETA),
        hat_nodes=results["U1"]["obj"].nodes,
        Jy_U1=results["U1"]["Jy"], Jy_U4=results["U4"]["Jy"],
        Jw_U1=results["U1"]["Jw"], Jw_U4=results["U4"]["Jw"],
        K0=results["U1"]["K0"], Kpost_U1=results["U1"]["Kpost"],
        Kpost_U4=results["U4"]["Kpost"],
        fim_U1=results["U1"]["fim"], fim_U4=results["U4"]["fim"],
        Tf_mean_U1=results["U1"]["mean_tf"], Tf_mean_U4=results["U4"]["mean_tf"],
    )
    wk = sorted(set(results["U1"]["win_J"]) | set(results["U4"]["win_J"]))
    np.savez_compressed(
        OUT / "boundary_window_jacobians.npz",
        win_design=np.array([k[0] for k in wk]),
        win_label=np.array([k[1] for k in wk]),
        win_Jq=np.array([results[k[0]]["win_J"][k] for k in wk]),
        theta_active=np.array(THETA),
        hat_nodes=results["U1"]["obj"].nodes,
    )

    # public journal + server inputs
    grid = np.round(np.arange(0.0, HORIZON + 1e-9, 0.05), 6)
    jl = ["t_s,design,T2_input_K,Tf_K,P_W,q_c_W"]
    srv = {"object": "cf_dTf = (1+gainP)P + Bf*phi(Tf) - G((T2+Tf)/2)(Tf-T2_input)",
           "units": {"T": "K", "P": "W", "q_c": "W", "Cf": "J/K"},
           "Tr_K": float(base.model.Tr), "T_env_K": float(base.model.env),
           "horizon_s": HORIZON, "profile": "test_only",
           "environment_branch": base.anchor["environment_branch"],
           "theta_active": list(THETA),
           "prior_sd": {THETA[i]: float(np.sqrt(results["U1"]["K0"][i, i]))
                        for i in range(N_ACT)},
           "cov_bias_T2_bias_Tf_K2": float(results['U1']['K0'][5,6]),
           "t2_hat_prior_sd_K": white_sd,
           "sigma": {"white_sd_K": float(base.inputs["white_sd_K"]),
                     "drift_sd_K": float(base.inputs["drift_sd_K"]),
                     "drift_ramp_s": float(base.inputs["drift_ramp_s"]),
                     "source_time_s": float(base.anchor["source_time_s"])},
           "likelihood": "Tf rows only; T2 samples are input and must not be added as observations",
           "unknown_registry": {
               "screens": "nominal 0, not fitted, unknown magnitude",
               "wiring": "nominal 0, not fitted, unknown magnitude",
               "Bf_background": "assumed Bf*phi, dry env 300 K, test_only, not a measured load",
               "field": "0, test_only",
               "k_Cu": "absent from the model; no conductivity identifiability claim"},
           "programs": {}, "t2_input": {}}
    for did in ("U1", "U4"):
        r = results[did]
        tk = np.asarray(designs[did]["time_s"], float)
        pk = np.asarray(designs[did]["power_W"], float)
        srv["programs"][did] = {"t_s": tk.tolist(), "P_W": pk.tolist()}
        T2g = [float(r["obj"].t2(float(t))) for t in grid]
        srv["t2_input"][did] = {"t_s": grid.tolist(), "T2_K": T2g}

    (OUT / "boundary-inputs.json").write_text(json.dumps(srv, indent=1))

    for did in ("U1", "U4"):
        r = results[did]
        tk = np.asarray(designs[did]["time_s"], float)
        pk = np.asarray(designs[did]["power_W"], float)
        for t in grid:
            Tf = float(base.model._dense(old_rec[did]["sols"], [t])[1, 0])
            T2 = float(r["obj"].t2(float(t)))
            q = float(r["obj"]._pieces(Tf, T2, float(np.interp(t, tk, pk)),
                                       r["th"])["q"])
            jl.append(f"{t:.3f},{did},{T2:.9f},{Tf:.9f},"
                      f"{float(np.interp(t, tk, pk)):.9f},{q:.9f}")
    (OUT / "journal.csv").write_text("\n".join(jl) + "\n")

    with open(OUT / "windows.csv", "w", newline="") as fh:
        cols = ["design", "label", "status", "role", "t_lo_s", "t_hi_s", "L_s",
                "q_mean_W", "u_prior_mW", "u_post_mW", "u_old_control_mW",
                "delta_vs_control_mW", "balance_err_mW", "reason"]
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(win_rows)
    with open(OUT / "sources.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(src_rows[0]))
        wr.writeheader()
        wr.writerows(src_rows)
    with open(OUT / "prior-calibration.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(cal_rows[0]))
        wr.writeheader()
        wr.writerows(cal_rows)

    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    wall = time.monotonic() - t_start
    bal = {d: max(abs(x["balance_err_mW"]) for x in results[d]["rows"]
                  if x["status"] == "computed") for d in ("U1", "U4")}
    rec = {
        "scope": ("boundary-conditioned object model, T2 as measured input, Tf-only "
                  "likelihood, dry synthetic 5 K test_only, conditional on the old "
                  "nominal T2 curve; no real-data claim, no coverage, no k_Cu claim"),
        "table_column_scope": {
            "u_post_mW": ("conditional width of this boundary-conditioned model: T2 an "
                          "input, Tf-only likelihood, its own prior including 150 T2 "
                          "hat modes"),
            "u_old_control_mW": ("the old two-node model's width at the same window, kept "
                                 "as a control only"),
            "delta_vs_control_mW": ("u_post_mW - u_old_control_mW; different object, "
                                    "different parameter set, different likelihood -- it "
                                    "is not a comparison of data and not a statement "
                                    "that one model is better"),
            "no_real_data": True,
        },
        "is_distinct_method": ("not a second opinion on local_5k.py: different object, "
                              "different observation vector, different parameter set"),
        "frozen_library_sha256": {k: sha256(ROOT / k) for k in FROZEN_SHA},
        "theta_active": list(THETA),
        "theta_inactive": [n for i, n in enumerate(OLD_NAMES) if i not in OLD_INDEX],
        "no_C2_N0_NT_in_likelihood": True,
        "t2_role": ("input; 150 hat nodes at 0 and the 0.4 s Tf sample times, white "
                    "prior sd = white_sd_K; bias_T2 common offset correlated with "
                    "bias_Tf at 0.005^2 K^2"),
        "t2_rows_in_likelihood": 0,
        "tf_rows_in_likelihood": int(meas_end.size),
        "ode_accounting": {"old_model_solves_for_t2_curve": old_model_solves,
                           "object_solves": object_solves,
                           "object_budget": MAX_OBJECT_SOLVES,
                           "fd_scalar_solves": fd_scalar_solves,
                           "note": "scalar mean-only solves are diagnostics, not "
                                   "variational; local_5k.py keeps its own 4"},
        "checks": checks,
        "instant_60s": {d: {"q_c_W": results[d]["q60"],
                            "u_prior_mW": float(1e3 * np.sqrt(
                                results[d]["g60_aug"] @ results[d]["K0"]
                                @ results[d]["g60_aug"])),
                            "u_post_mW": float(1e3 * np.sqrt(
                                results[d]["g60_aug"] @ results[d]["Kpost"]
                                @ results[d]["g60_aug"]))} for d in ("U1", "U4")},
        "full_trajectory_forecast": {
            "status": "cannot_price_from_local_toy",
            "why": ("this is a 60 s two-state pilot; a full-length trajectory changes "
                    "horizon and stiffness, so per-trajectory cost does not follow from "
                    "these numbers. No extrapolation is offered."),
            "measured": "resource.wall_s and object solves below",
            "would_price_it": ("an old full-length run's recorded per-trajectory cost "
                               "metadata; that is the lead's A1 ask, not this file"),
        },
        "resource": {"wall_s": wall, "rss_max_bytes": rss,
                     "threads": {k: os.environ.get(k) for k in
                                 ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}},
    }
    # old-model control at the same point, from the old two-node Kpost
    ctl = {}
    for d in ("U1", "U4"):
        Kold = base.old_package(d)["Kpost"]
        T60o, S60o = base.states(old_rec[d], [HORIZON])
        qo, go = base.flow.gradient(T60o[0, 0], T60o[1, 0], S60o[:, :, 0])
        ctl[d] = {"u_old_control_mW": float(1e3 * np.sqrt(go @ Kold @ go)),
                  "q_W": float(qo)}
    rec["old_control_60s_mW"] = ctl
    (OUT / "run.json").write_text(json.dumps(rec, indent=1, default=float))
    (OUT / "passport.json").write_text(json.dumps({
        "kind": "public_normalized_synthetic", "qc_fields_present": False,
        "method": "boundary-conditioned (T2 input, Tf likelihood)",
        "designs": ["U1", "U4"], "horizon_s": HORIZON,
        "profile": "test_only",
        "environment_branch": base.anchor["environment_branch"],
        "units": {"t": "s", "T": "K", "P": "W", "q_c": "W"},
        "not_for": ("real-data accuracy, coverage, field or 300 K extrapolation, "
                    "copper-conductivity identifiability"),
    }, indent=1))

    # ---- gates
    for d in ("U1", "U4"):
        gate(checks["tf_reproduction"][d] < 1e-6,
             f"{d}: object does not reproduce the old Tf ({checks['tf_reproduction'][d]} K)")
        gate(bal[d] < 1e-3, f"{d}: balance closure {bal[d]} mW")
        gate(checks["resolution"][d] < 0.1, f"{d}: resolution {checks['resolution'][d]} mW")
        for k, v in checks["fd"].items():
            if k.startswith(d):
                gate(v["converged_rel_err"] < 1e-3, f"{k}: FD rel err {v['converged_rel_err']}")
        gate(results[d]["Jy"].shape[0] == meas_end.size, f"{d}: T2 rows leaked in")
    out = {
        "q60_W": {d: results[d]["q60"] for d in ("U1", "U4")},
        "u_post_60s_mW": {d: rec["instant_60s"][d]["u_post_mW"] for d in ("U1", "U4")},
        "u_prior_60s_mW": {d: rec["instant_60s"][d]["u_prior_mW"] for d in ("U1", "U4")},
        "u_old_control_60s_mW": {d: ctl[d]["u_old_control_mW"] for d in ("U1", "U4")},
        "tf_reproduction_max_K": checks["tf_reproduction"],
        "balance_max_mW": bal,
        "resolution_mW": checks["resolution"],
        "fd_converged_rel": {k: v["converged_rel_err"] for k, v in checks["fd"].items()},
        "gauge_least_shrunk_ratio": {d: checks["gauge"][d]["least_shrunk_ratio"] for d in ("U1", "U4")},
        "calibration_mW": {f"{c['design']}/{c['refined']}": round(c["mW"], 3) for c in cal_rows},
        "object_solves": object_solves, "wall_s": round(wall, 2),
        "rss_max_bytes": rss,
        "out": str(OUT),
    }
    print(json.dumps(out, indent=1))
    return 0


def request():
    """Windows, with before-front ones deliberately out of range."""
    rows = [("before_front_6", -6.0, 0.0), ("before_front_12", -12.0, 0.0),
            ("before_front_24", -24.0, 0.0),
            ("on_front_6", 0.0, 6.0), ("on_front_12", 0.0, 12.0),
            ("on_front_24", 0.0, 24.0),
            ("w_0_6", 0.0, 6.0), ("w_0_12", 0.0, 12.0), ("w_0_24", 0.0, 24.0),
            ("w_4_16", 4.0, 16.0), ("w_12_24", 12.0, 24.0),
            ("w_24_36", 24.0, 36.0), ("w_36_60", 36.0, 60.0),
            ("w_48_60", 48.0, 60.0), ("trailing_60_full", 0.0, 60.0),
            ("after_front_steady_42_60", 42.0, 60.0)]
    rows += [(f"front_seg_{2*i}_{2*(i+1)}", 2.0 * i, 2.0 * (i + 1)) for i in range(9)]
    return rows


if __name__ == "__main__":
    sys.exit(main())
