#!/usr/bin/env python3
"""Local 5 K contact-flow analysis for C-CVTL-FIRST-TRIAL.

Isolated scientific analysis.  Scope and limits, stated once:

* Read-only use of the frozen variational model
  (``tools/fisher_predictive/sensitivity.py``, class ``VariationalModel``) through
  its ``_knots`` / ``_integrate`` / ``_dense`` private APIs.  The library is
  imported, never edited; its SHA-256 is asserted against the frozen record.
* Exactly four variational ODE solves for the whole run:
  designs {U1, U4} x refinements {normal, refined}.  No finite-difference
  campaign: the gradient chain is analytic and is cross-checked against two
  independent energy balances and an independent FIM route, none of which needs
  a new ODE.
* Contact flow and its gradient re-derived here from scratch, not copied:
      q_c(t) = exp(log_G) * G0((T2+Tf)/2) * (Tf - T2)
      dq/dtheta = (G0'*dT/2 - G0) * dT2/dtheta
                + (G0'*dT/2 + G0) * dTf/dtheta
                + q_c * e_logG
  with ``dT2/dtheta``, ``dTf/dtheta`` the physical variational sensitivities
  ``S/scales``.  The two instrument-bias coordinates enter the observation, not
  the state: their state-sensitivity columns are structurally zero, and no
  direct +1 column is added to them.
* Window integrals are genuine integrals of the dense solution by
  Gauss-Legendre on each power-knot sub-interval, checked by doubling the node
  count and by re-running the refined solve.  They are not means of the 0.4 s
  observation grid.
* Everything is dry synthetic 5 K, ``profile = test_only``,
  ``environment_branch = historical_dry_synthetic``.  No real-data claim, no
  identifiability claim (there is no k_Cu coordinate in the 12-vector), no field
  measurement, no 300 K trajectory, no SSH.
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

# --------------------------------------------------------------------- layout
HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]                        # tools/contact_flow/local_5k.py -> CVTL
TOOLS = ROOT / "tools"
PACKAGE = ROOT / ".local/output/vtn-fisher-predictive-20261123/server-output-notimer"
OUT = ROOT / ".local/output/cvtl-first-trial-20261124/release/local-5K"

NAMES = ("af", "a2", "log_G", "Bf_W", "N0_W", "NT_W", "h_W",
         "T20_K", "Tf0_K", "bias_T2_K", "bias_Tf_K", "gain_P")
HORIZON = 60.0
FRONT_END = 18.0                              # U4 ramp program ends here, flat after
MASS_KG = 0.972                               # fixture mass for the public Cp table

FROZEN_SHA = {                                # from the package's source-hashes.json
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


# ------------------------------------------------------------- hard domain gate
class InputDomainError(ValueError):
    """Raised instead of silently accepting an input outside this module's domain."""


def validate_domain(inputs, anchor):
    """Hard input domain.  A refusal to compute off-scope, not a machine check."""
    if inputs.get("profile") != "test_only":
        raise InputDomainError(f"profile must be 'test_only', got {inputs.get('profile')!r}")
    if anchor["regime"] != "T5":
        raise InputDomainError(f"this module is 5 K only, got regime {anchor['regime']!r}")
    if abs(float(anchor["Tr_K"]) - 5.0) > 1e-12:
        raise InputDomainError(f"Tr_K must be 5.0, got {anchor['Tr_K']!r}")
    if anchor.get("environment_branch") != "historical_dry_synthetic":
        raise InputDomainError("environment_branch must be historical_dry_synthetic")
    grid = np.asarray(inputs["temperature_K"], float)
    for key in ("T2_initial_K", "Tf_initial_K"):
        v = float(anchor[key])
        if not (grid[0] <= v <= grid[-1]):
            raise InputDomainError(f"{key}={v} outside property table [{grid[0]}, {grid[-1]}]")
    if not 50.0 < float(anchor["T1_initial_K"]) < 400.0:
        raise InputDomainError("T1_initial_K outside the declared conditional-history range")
    if not np.isfinite(float(anchor["Bf_W"])) or float(anchor["Bf_W"]) < 0.0:
        raise InputDomainError("Bf_W must be finite and non-negative")


# --------------------------------------------------------------- contact chain
class ContactFlow:
    """q_c = G((T2+Tf)/2)(Tf-T2) and its exact first derivatives in theta."""

    def __init__(self, inputs):
        from scipy.interpolate import PchipInterpolator
        self._G = PchipInterpolator(np.asarray(inputs["temperature_K"], float),
                                    np.asarray(inputs["G_W_K"], float),
                                    extrapolate=False)
        self._Gp = self._G.derivative()

    def pieces(self, T2, Tf, log_gain=0.0):
        """q and the two state-derivative coefficients (at fixed log_G)."""
        T2 = np.asarray(T2, float)
        Tf = np.asarray(Tf, float)
        mid = 0.5 * (T2 + Tf)
        dT = Tf - T2
        scale = np.exp(log_gain)
        Gm = scale * self._G(mid)
        Gd = scale * self._Gp(mid)
        q = Gm * dT
        a2 = 0.5 * Gd * dT - Gm       # dq/dT2
        af = 0.5 * Gd * dT + Gm       # dq/dTf
        return q, a2, af

    def gradient(self, T2, Tf, S_state, log_gain=0.0):
        """dq/dtheta at one point; ``S_state`` is (2, 12) physical dstate/dtheta."""
        q, a2, af = self.pieces(T2, Tf, log_gain)
        S_state = np.asarray(S_state, float)
        g = a2 * S_state[0] + af * S_state[1]
        g = np.array(g, float, copy=True)
        g[2] += q                     # direct dq/dlog_G = q
        return q, g                   # coordinates 9,10 untouched: structurally zero


# ------------------------------------------------------------- quadrature rules
def _sub_intervals(a, b, knots):
    inner = [float(k) for k in knots if a < float(k) < b]
    edges = [float(a)] + inner + [float(b)]
    return [(l, r) for l, r in zip(edges[:-1], edges[1:]) if r - l > 1e-12]


def gauss_nodes(a, b, knots, n):
    """Composite Gauss-Legendre nodes/weights on [a,b], split at the power knots."""
    xg, wg = np.polynomial.legendre.leggauss(int(n))
    ts, ws = [], []
    for l, r in _sub_intervals(a, b, knots):
        h = 0.5 * (r - l)
        c = 0.5 * (r + l)
        ts.append(c + h * xg)
        ws.append(h * wg)
    if not ts:
        return np.empty(0), np.empty(0)
    return np.concatenate(ts), np.concatenate(ws)


def integrate_power(a, b, tk, pk):
    """Exact integral of the piecewise-linear realised power program over [a,b]."""
    total = 0.0
    for l, r in _sub_intervals(a, b, tk):
        pl = float(np.interp(l, tk, pk))
        pr = float(np.interp(r, tk, pk))
        total += 0.5 * (pl + pr) * (r - l)
    return total


def classify(did, a, b):
    """Honest geometric role of a window on this design."""
    if did == "U1":
        return "no_front_constant_power"
    if b <= FRONT_END:
        return "on_front"
    if a >= FRONT_END:
        return "after_front_flat"
    return "spanning_front_to_flat"


# ------------------------------------------------------------------ the run
class Local5K:
    def __init__(self):
        for rel, want in FROZEN_SHA.items():
            got = sha256(ROOT / rel)
            if got != want:
                raise RuntimeError(f"frozen library changed: {rel} {got} != {want}")
        if str(TOOLS / "fisher_identifiability") not in sys.path:
            sys.path.append(str(TOOLS / "fisher_identifiability"))
        self.sensitivity = _load("vtf_sensitivity", TOOLS / "fisher_predictive/sensitivity.py")
        self.information = _load("vtf_information", TOOLS / "fisher_identifiability/information.py")

        self.inputs = json.loads((TOOLS / "fisher_predictive/inputs.json").read_text())
        self.anchor = next(a for a in self.inputs["anchors"] if a["regime"] == "T5")
        validate_domain(self.inputs, self.anchor)

        self.model = self.sensitivity.VariationalModel(self.inputs, self.anchor)
        self.flow = ContactFlow(self.inputs)
        self.xi = np.array(self.model.x, float)
        self.scales = np.array(self.model.scales, float)
        self.cache = {}
        self.n_ode = 0
        # exact antiderivatives of the model's own heat-capacity tables: the
        # enthalpy change of an object is A(T_b) - A(T_a), not Cf(T_a)*(T_b - T_a).
        self._A_cf = self.model.cf.antiderivative()
        self._A_c2 = self.model.c2.antiderivative()

    # ---- priors and the old package copies
    def priors(self):
        K0 = np.diag(self.scales ** 2)
        K0[9, 10] = K0[10, 9] = 0.005 ** 2
        return K0

    def old_package(self, design):
        d = PACKAGE / f"qualification/{design}"
        info = np.load(d / "information.npz")
        meta = json.loads((d / "checks.json").read_text())["meta"]
        return {"Kpost": info["Kpost"], "prior_sd": info["prior_sd"],
                "fim_physical": info["fim_physical"], "meta": meta,
                "J": np.load(d / "sensitivities.npz")["J"]}

    # ---- one ODE solve, cached dense output
    def solve(self, design, refined):
        key = (design["id"], bool(refined))
        if key in self.cache:
            return self.cache[key]
        if self.n_ode >= 4:
            raise RuntimeError("ODE budget is 4 solves for the whole run")
        segs = self.model._knots(design, 0.0)
        sols, nfev, wall = self.model._integrate(self.xi, segs, 0.0, True, bool(refined))
        self.n_ode += 1
        rec = {"sols": sols, "nfev": int(nfev), "wall_s": float(wall),
               "n_segments": len(segs), "design": design["id"], "refined": bool(refined)}
        self.cache[key] = rec
        return rec

    @staticmethod
    def breakpoints(rec):
        """Union of the solver's own step boundaries, for exact piecewise integration."""
        return np.unique(np.concatenate([np.asarray(s["sol"].sol.ts, float)
                                        for s in rec["sols"]]))

    def enthalpy(self, T_a, T_b):
        """(DeltaH_fixture, DeltaH_stage2) in J from the table antiderivatives."""
        return (float(self._A_cf(T_b[1]) - self._A_cf(T_a[1])),
                float(self._A_c2(T_b[0]) - self._A_c2(T_a[0])))

    def states(self, rec, times):
        """(2, N) states and (2, 12, N) physical dstate/dtheta."""
        Y = self.model._dense(rec["sols"], np.atleast_1d(np.asarray(times, float)))
        S = Y[2:].reshape(2, 12, -1) / self.scales[None, :, None]
        return Y[:2].copy(), S

    # ---- window integral: direct contact route, plus two independent balances
    def window(self, rec, design, a, b, n=8):
        knots = np.unique(np.concatenate([np.asarray(design["time_s"], float),
                                          self.breakpoints(rec)]))
        ts, ws = gauss_nodes(a, b, knots, n)
        T, S = self.states(rec, ts)
        q, a2, af = self.flow.pieces(T[0], T[1])
        L = b - a
        q_int = float(np.sum(ws * q))
        dq = a2[None, :] * S[0] + af[None, :] * S[1]          # (12, N)
        gq = dq @ ws                                          # (12,)
        gq[2] += q_int

        env4 = self.model.env ** 4
        den = env4 - self.model.Tr ** 4
        phi = (env4 - T[1] ** 4) / den
        Tend, _ = self.states(rec, [a, b])
        r = (T[0] - self.model.Tr) / self.model.sT

        i_power = integrate_power(a, b, np.asarray(design["time_s"], float),
                                  np.asarray(design["power_W"], float))
        i_bf = float(self.anchor["Bf_W"]) * float(np.sum(ws * phi))
        i_dHf, i_dH2 = self.enthalpy(Tend[:, 0], Tend[:, 1])
        q_bal_fixture = i_power + i_bf - i_dHf          # ∫Cf dTf = ∫P + ∫Bfφ - ∫q
        q_bal_stage2 = (i_dH2 + float(self.anchor["Bf_W"]) * L
                        + float(self.anchor["N0_W"]) * L
                        + float(self.anchor["NT_W"]) * float(np.sum(ws * r)))

        return {"L": L, "q_mean": q_int / L, "q_int": q_int,
                "grad_mean": gq / L, "grad_int": gq,
                "q_mean_balance": q_bal_fixture / L,
                "balance_err_mW": 1e3 * (q_int - q_bal_fixture) / L,
                "balance2_err_mW": 1e3 * (q_int - q_bal_stage2) / L,
                "i_power_J": i_power, "i_bf_J": i_bf, "i_dHf_J": i_dHf,
                "n_nodes": int(ts.size)}

    def pointwise(self, rec, times):
        T, S = self.states(rec, times)
        q, a2, af = self.flow.pieces(T[0], T[1])
        dq = a2[None, :] * S[0] + af[None, :] * S[1]          # (12, N)
        dq[2, :] += q
        return q, dq.T, T                                     # (N, 12) rows per time

    def message_jacobian(self, rec):
        """Jy with the frozen aperture and the direct instrument-offset column."""
        ap = self.sensitivity.APERTURE
        loc = self.model.measurement_end[:, None] - ap + ap * self.sensitivity.OFFSETS
        V = self.model._dense(rec["sols"], loc.ravel())
        m = len(self.model.measurement_end)
        S = V[2:].reshape(2, 12, m, 3)
        J = np.tensordot(S, self.sensitivity.WEIGHTS, axes=([3], [0])) / self.scales[None, :, None]
        J = J.transpose(2, 0, 1).reshape(2 * m, 12)
        J[0::2, 9] += 1.0            # observation offset, not a state sensitivity
        J[1::2, 10] += 1.0
        mean = np.tensordot(V[:2].reshape(2, m, 3), self.sensitivity.WEIGHTS,
                            axes=([2], [0])).T.ravel()
        return J, mean


# ----------------------------------------------------------------------- main
def main():
    global OUT
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    OUT=args.output.resolve()
    if OUT.exists():raise FileExistsError('Existing local5K result preserved; choose --output NEW')
    t_start = time.monotonic()
    run = Local5K()
    OUT.mkdir(parents=True, exist_ok=True)

    designs = {d["id"]: d for d in run.model.designs() if d["id"] in ("U1", "U4")}
    if set(designs) != {"U1", "U4"}:
        raise RuntimeError(f"expected U1 and U4 designs, got {sorted(designs)}")

    traj = {(did, r): run.solve(designs[did], r) for did in ("U1", "U4") for r in (False, True)}

    # ---- message Jacobians for both refinements (four solves, no extra)
    Jy = {}
    for did in ("U1", "U4"):
        for r in (False, True):
            J, mean = run.message_jacobian(traj[(did, r)])
            Jy[(did, r)] = {"J": J, "mean": mean}

    # ---- 60 s instantaneous control, from the trajectory
    control = {}
    for did in ("U1", "U4"):
        old = run.old_package(did)
        K0 = run.priors()
        c = {}
        for tag, r in (("refined", True), ("coarse", False)):
            T60, S60 = run.states(traj[(did, r)], [HORIZON])
            q60, g60 = run.flow.gradient(T60[0, 0], T60[1, 0], S60[:, :, 0])
            c[tag] = {"T2_K": float(T60[0, 0]), "Tf_K": float(T60[1, 0]),
                      "q_c_W": float(q60), "gradient": g60,
                      "sd_prior_mW": float(1e3 * np.sqrt(g60 @ K0 @ g60)),
                      "sd_old_Kpost_mW": float(1e3 * np.sqrt(g60 @ old["Kpost"] @ g60)),
                      "bias_columns_max": float(np.abs(S60[:, 9:11, 0]).max())}
        c["primary"] = c["refined"]
        control[did] = c

    # ---- priors vs posterior, new (recomputed) against old (stored) Kpost
    newpost = {}
    for did in ("U1", "U4"):
        info, arrays = run.information.analyze(
            Jy[(did, True)]["J"], Jy[(did, False)]["J"], run.model.row_time,
            run.scales, run.priors(), source_time=float(run.anchor["source_time_s"]))
        newpost[did] = {"info": info, "arrays": arrays}

    # ---- windows
    requested = [
        ("before_front_6", "before_front", -6.0, 0.0),
        ("before_front_12", "before_front", -12.0, 0.0),
        ("before_front_24", "before_front", -24.0, 0.0),
        ("on_front_6", "on_front", 0.0, 6.0),
        ("on_front_12", "on_front", 0.0, 12.0),
        ("on_front_24", "on_front", 0.0, 24.0),
        ("w_0_6", "explicit", 0.0, 6.0),
        ("w_0_12", "explicit", 0.0, 12.0),
        ("w_0_24", "explicit", 0.0, 24.0),
        ("w_4_16", "explicit", 4.0, 16.0),
        ("w_12_24", "explicit", 12.0, 24.0),
        ("w_24_36", "explicit", 24.0, 36.0),
        ("w_36_60", "explicit", 36.0, 60.0),
        ("w_48_60", "explicit", 48.0, 60.0),
        ("trailing_60_full", "trailing", 0.0, 60.0),
        ("after_front_steady_42_60", "after_front", 42.0, 60.0),
    ]
    front_segments = [(f"front_seg_{2*i}_{2*(i+1)}", "front_segment", 2.0 * i, 2.0 * (i + 1))
                      for i in range(9)]
    keys = ("design", "label", "role_requested", "role", "t_lo_s", "t_hi_s", "L_s",
            "status", "reason", "q_mean_W", "q_mean_balance_W", "u_prior_mW",
            "u_post_mW", "balance_err_mW", "balance2_err_mW", "quad_n12_n24_mW",
            "refine_delta_mW", "contains_excitation", "n_nodes", "note")
    rows, win_grad = [], {}
    for did in ("U1", "U4"):
        K0 = run.priors()
        Kold = run.old_package(did)["Kpost"]
        for label, role_req, a, b in requested + front_segments:
            base = dict.fromkeys(keys)
            base.update({"design": did, "label": label, "role_requested": role_req,
                         "t_lo_s": a, "t_hi_s": b, "L_s": (b - a) if b > a else None})
            if a < 0.0 or b > HORIZON or b <= a:
                base["status"] = "not_available"
                base["role"] = "not_available"
                base["reason"] = ("no steady state exists before the program starts at "
                                  "t=0; a window of this length would need t<0"
                                  if a < 0.0 else f"outside [0,{HORIZON:g}] s")
                base["note"] = "recorded as not_available; not fabricated"
                rows.append(base)
                continue
            w = run.window(traj[(did, True)], designs[did], a, b, n=8)
            w24 = run.window(traj[(did, True)], designs[did], a, b, n=16)
            wcoarse = run.window(traj[(did, False)], designs[did], a, b, n=8)
            g = w["grad_mean"]
            base.update({
                "role": classify(did, a, b),
                "status": "computed", "reason": "",
                "q_mean_W": float(w["q_mean"]),
                "q_mean_balance_W": float(w["q_mean_balance"]),
                "u_prior_mW": float(1e3 * np.sqrt(g @ K0 @ g)),
                "u_post_mW": float(1e3 * np.sqrt(g @ Kold @ g)),
                "balance_err_mW": w["balance_err_mW"],
                "balance2_err_mW": w["balance2_err_mW"],
                "quad_n12_n24_mW": float(1e3 * abs(w["q_mean"] - w24["q_mean"])),
                "refine_delta_mW": float(1e3 * abs(w["q_mean"] - wcoarse["q_mean"])),
                "contains_excitation": bool(did == "U4" and a < FRONT_END),
                "n_nodes": w["n_nodes"],
                "note": ("U1 is flat from t=0: no before/on/after split exists"
                         if did == "U1" else
                         ("overlaps the 0-18 s ramp program"
                          if a < FRONT_END <= b else
                          ("inside the 0-18 s ramp program" if b <= FRONT_END
                           else "fully inside the flat 18-60 s segment"))),
            })
            rows.append(base)
            win_grad[(did, label)] = g

    # ---- per-parameter units, one unit system throughout (mW)
    units = []
    for did in ("U1", "U4"):
        K0 = run.priors()
        old = run.old_package(did)
        K = old["Kpost"]
        cn = newpost[did]["arrays"]["column_norms"]
        g = control[did]["primary"]["gradient"]
        tot = float(g @ K @ g)
        for i, n in enumerate(NAMES):
            units.append({
                "design": did, "index": i, "name": n,
                "dq_dtheta": float(g[i]),
                "prior_sd_theta": float(np.sqrt(K0[i, i])),
                "dq_times_prior_sd_mW": float(1e3 * g[i] * np.sqrt(K0[i, i])),
                "post_sd_theta": float(np.sqrt(K[i, i])),
                "post_contribution_mW": float(1e3 * abs(g[i]) * np.sqrt(K[i, i])),
                "whitened_visibility_colnorm": float(cn[i]),
                "variance_share_post": float(g[i] ** 2 * K[i, i] / tot),
            })

    # ---- halved one-at-a-time calibration: covariance route vs existing-FIM route
    recal = []
    for did in ("U1", "U4"):
        K0 = run.priors()
        old = run.old_package(did)
        K = old["Kpost"]
        fim = old["fim_physical"]
        g = control[did]["primary"]["gradient"]

        def cov_route(idx):
            if not idx:
                return 1e3 * float(np.sqrt(g @ K @ g))
            S = np.array(idx, int)
            R = np.diag([K0[i, i] / 3.0 for i in S])
            Kp = K - K[:, S] @ np.linalg.solve(K[np.ix_(S, S)] + R, K[S, :])
            return 1e3 * float(np.sqrt(g @ Kp @ g))

        def fim_route(idx):
            Kp0 = np.linalg.inv(np.linalg.inv(K0) + fim)
            if not idx:
                return 1e3 * float(np.sqrt(g @ Kp0 @ g))
            S = np.array(idx, int)
            R = np.diag([K0[i, i] / 3.0 for i in S])
            Kp = Kp0 - Kp0[:, S] @ np.linalg.solve(Kp0[np.ix_(S, S)] + R, Kp0[S, :])
            return 1e3 * float(np.sqrt(g @ Kp @ g))

        for label, idx in (("baseline", []), ("log_G", [2]), ("Bf_W", [3]),
                           ("gain_P", [11]), ("Bf_W+gain_P", [3, 11])):
            a1, a2 = cov_route(idx), fim_route(idx)
            recal.append({"design": did, "refined_input": label, "indices": idx,
                          "covariance_route_mW": a1, "fim_route_mW": a2,
                          "route_disagreement_mW": abs(a1 - a2)})

    # ---- saved linear propagation budget on the existing Kpost
    rng = np.random.default_rng(20261124)
    NMC = 200_000
    mc = []
    for did in ("U1", "U4"):
        K = run.old_package(did)["Kpost"]
        K0 = run.priors()
        Lc = np.linalg.cholesky(0.5 * (K + K.T))
        draws = (Lc @ rng.standard_normal((12, NMC))).T
        for (k_did, label), g in sorted(win_grad.items()):
            if k_did != did:
                continue
            mc.append({"design": did, "label": label,
                       "analytic_post_mW": float(1e3 * np.sqrt(g @ K @ g)),
                       "mc_post_mW": float(1e3 * np.std(draws @ g, ddof=1)),
                       "analytic_prior_mW": float(1e3 * np.sqrt(g @ K0 @ g)),
                       "label_kind": "linear_gaussian_propagation_not_real_data"})

    # ---- public synthetic journal (raw, no qc fields) and Cp table
    grid = np.round(np.arange(0.0, HORIZON + 1e-9, 0.2), 6)
    lines = ["t_s,design,T2_K,Tf_K,T1_K,P_W,q_c_W"]
    for did in ("U1", "U4"):
        qv, _, T = run.pointwise(traj[(did, True)], grid)
        tk = np.asarray(designs[did]["time_s"], float)
        pk = np.asarray(designs[did]["power_W"], float)
        for j, t in enumerate(grid):
            lines.append(f"{t:.3f},{did},{T[0, j]:.9f},{T[1, j]:.9f},"
                         f"{run.anchor['T1_initial_K']:.9f},{np.interp(t, tk, pk):.9f},"
                         f"{qv[j]:.9f}")
    (OUT / "journal.csv").write_text("\n".join(lines) + "\n")

    cpgrid = np.asarray(run.inputs["temperature_K"], float)
    cp = np.asarray(run.inputs["Cf_J_K"], float) / MASS_KG
    (OUT / "cp_table.csv").write_text(
        "T_K,Cp_Jkg\n" + "\n".join(f"{t:.6f},{c:.9f}" for t, c in zip(cpgrid, cp)) + "\n")

    # ---- arrays
    trow = run.model.row_time
    src = float(run.anchor["source_time_s"])
    np.savez_compressed(
        OUT / "Jy.npz", t_row=trow, names=np.array(NAMES), scales=run.scales,
        J_U1=Jy[("U1", True)]["J"], J_U4=Jy[("U4", True)]["J"],
        J_coarse_U1=Jy[("U1", False)]["J"], J_coarse_U4=Jy[("U4", False)]["J"],
        Jw_U1=run.information.whiten(Jy[("U1", True)]["J"], trow, source_time=src) * run.scales,
        Jw_U4=run.information.whiten(Jy[("U4", True)]["J"], trow, source_time=src) * run.scales,
        mean_U1=Jy[("U1", True)]["mean"], mean_U4=Jy[("U4", True)]["mean"],
    )
    pt = np.round(np.arange(0.0, HORIZON + 1e-9, 0.1), 6)
    qU1, dqU1, TU1 = run.pointwise(traj[("U1", True)], pt)
    qU4, dqU4, TU4 = run.pointwise(traj[("U4", True)], pt)
    wkeys = sorted(win_grad)
    np.savez_compressed(
        OUT / "Jq.npz", t_s=pt, names=np.array(NAMES), scales=run.scales,
        q_c_U1=qU1, Jq_point_U1=dqU1, T_U1=TU1,
        q_c_U4=qU4, Jq_point_U4=dqU4, T_U4=TU4,
        win_design=np.array([k[0] for k in wkeys]),
        win_label=np.array([k[1] for k in wkeys]),
        win_Jq=np.array([win_grad[k] for k in wkeys]),
    )

    # ---- resource probe
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    wall_total = time.monotonic() - t_start
    res = {
        "n_ode_solves": run.n_ode, "ode_budget": 4,
        "per_solve": [{"design": r["design"], "refined": r["refined"],
                       "n_segments": r["n_segments"], "nfev": r["nfev"],
                       "wall_s": r["wall_s"]} for r in traj.values()],
        "wall_total_s": wall_total, "rss_max_bytes": rss,
        "rss_note": "macOS ru_maxrss is bytes; peak for this whole run",
        "threads": {k: os.environ.get(k) for k in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS")},
        "full_trajectory_forecast": {
            "status": "cannot_price_from_local_toy",
            "why": ("the local pilot is four 60 s solves of a two-state model; a "
                    "full-length trajectory changes horizon, segment count and "
                    "stiffness, so per-trajectory cost does not follow from these "
                    "numbers. No extrapolation is offered."),
            "measured": "per_solve wall_s and nfev above",
            "would_price_it": ("an old full-length run's recorded per-trajectory cost "
                               "metadata; that is the lead's A1 resource ask, not this "
                               "worker's file"),
        },
    }

    record = {
        "scope": "local 5 K dry synthetic, test_only, conditional, no real-data claim",
        "profile": run.inputs["profile"],
        "environment_branch": run.anchor["environment_branch"],
        "frozen_library_sha256": {k: sha256(ROOT / k) for k in FROZEN_SHA},
        "anchor": {k: run.anchor[k] for k in
                   ("regime", "Tr_K", "T2_initial_K", "Tf_initial_K", "T1_initial_K",
                    "Bf_W", "N0_W", "NT_W", "Cf_J_K", "C2_J_K", "G_W_K",
                    "T_env_f_K", "source_time_s", "conditional_on_T1_history")},
        "controls": {d: {tag: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                              for k, v in c[tag].items()}
                         for tag in ("primary", "coarse")}
                     for d, c in control.items()},
        "control_targets": {"q_c_W": 2.596468, "sd_mW_U1": 15.3741,
                            "sd_mW_U4": 15.2804, "tolerance_mW": 1e-3},
        "new_vs_old_Kpost": {}, "windows": rows, "recalibration": recal,
        "mc_propagation": mc, "resource": res,
        "notes": {
            "kCu": "absent from the 12-vector; no copper-conductivity claim is made",
            "background": ("Bf*phi is a known assumed background, dry, env 300 K, "
                           "test_only; not a measured radiative load"),
            "field": "field term is 0, test_only",
            "T1_channel": ("constant conditional history from the anchor "
                           f"(T1_initial_K={run.anchor['T1_initial_K']:.6f} K); no T1 "
                           "covariance propagation, no invented value"),
            "T2_boundary": ("the intended new inverse model takes T2 as a measured "
                            "boundary condition and does not reuse the old likelihood; "
                            "every old number here is conditional on the old model"),
            "variational_ODE": "4 solves total, normal/refined x U1/U4, no FD campaign",
            "windows": ("integral, not a mean of the 0.4 s grid; before-front windows "
                        "are not_available because no steady state exists before t=0"),
        },
    }
    for did in ("U1", "U4"):
        old = run.old_package(did)
        newK = newpost[did]["arrays"]["Kpost"]
        g = control[did]["primary"]["gradient"]
        s_new = float(1e3 * np.sqrt(g @ newK @ g))
        s_old = float(1e3 * np.sqrt(g @ old["Kpost"] @ g))
        record["new_vs_old_Kpost"][did] = {
            "max_abs_diff": float(np.abs(newK - old["Kpost"]).max()),
            "sd_new_mW": s_new, "sd_old_mW": s_old,
            "negligible": bool(abs(s_new - s_old) < 1e-3),
            "fim_column_norms": newpost[did]["arrays"]["column_norms"].tolist(),
            "analyze_pass": newpost[did]["info"].get("pass_strict"),
        }

    (OUT / "run.json").write_text(json.dumps(record, indent=1, default=float))
    with open(OUT / "windows.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(keys))
        wr.writeheader()
        wr.writerows(rows)
    with open(OUT / "gradient_units.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(units[0]))
        wr.writeheader()
        wr.writerows(units)
    (OUT / "passport.json").write_text(json.dumps({
        "kind": "public_normalized_synthetic", "qc_fields_present": False,
        "designs": ["U1", "U4"], "horizon_s": HORIZON,
        "profile": run.inputs["profile"],
        "environment_branch": run.anchor["environment_branch"],
        "units": {"t": "s", "T": "K", "P": "W", "q_c": "W", "Cp": "J/(kg K)"},
        "cp_mass_kg": MASS_KG,
        "cp_equivalence": "mass * Cp_Jkg == Cf_J_K elementwise by construction",
        "T1_K": run.anchor["T1_initial_K"],
        "conditional": ("T2/Tf from the frozen 5 K model; T1 is a constant conditional "
                        "history; no qc fields are present by design"),
        "not_for": ("physical claim, real-data accuracy, field or 300 K extrapolation, "
                    "copper-conductivity identifiability"),
    }, indent=1))

    # ---- hard gates
    tgt = record["control_targets"]
    for did in ("U1", "U4"):
        for tag in ("primary", "coarse"):
            c = control[did][tag]
            if abs(c["q_c_W"] - tgt["q_c_W"]) > 1e-6:
                raise AssertionError(f"{did}/{tag}: q_c {c['q_c_W']} vs {tgt['q_c_W']}")
            if abs(c["sd_old_Kpost_mW"] - tgt["sd_mW_" + did]) > tgt["tolerance_mW"]:
                raise AssertionError(
                    f"{did}/{tag}: sd {c['sd_old_Kpost_mW']} outside tolerance")
            if c["bias_columns_max"] > 1e-12:
                raise AssertionError(f"{did}/{tag}: bias state columns not zero")
    for did in ("U1", "U4"):
        worst = max(abs(r["balance_err_mW"]) for r in rows
                    if r["design"] == did and r["status"] == "computed")
        if worst > 1.0:
            raise AssertionError(f"{did}: fixture balance residual {worst} mW > 1 mW")
    if run.n_ode != 4:
        raise AssertionError(f"ODE budget: {run.n_ode} solves, expected 4")

    summary = {
        "q60_W": {d: control[d]["primary"]["q_c_W"] for d in ("U1", "U4")},
        "sd_mW_primary": {d: control[d]["primary"]["sd_old_Kpost_mW"] for d in ("U1", "U4")},
        "sd_mW_coarse": {d: control[d]["coarse"]["sd_old_Kpost_mW"] for d in ("U1", "U4")},
        "new_vs_old_maxabs": {d: record["new_vs_old_Kpost"][d]["max_abs_diff"]
                              for d in ("U1", "U4")},
        "new_vs_old_negligible": {d: record["new_vs_old_Kpost"][d]["negligible"]
                                  for d in ("U1", "U4")},
        "n_ode": run.n_ode, "wall_total_s": round(wall_total, 3), "rss_max_bytes": rss,
        "n_computed": sum(1 for r in rows if r["status"] == "computed"),
        "n_not_available": sum(1 for r in rows if r["status"] == "not_available"),
        "max_balance_err_mW": max(abs(r["balance_err_mW"]) for r in rows
                                 if r["status"] == "computed"),
        "max_balance2_err_mW": max(abs(r["balance2_err_mW"]) for r in rows
                                   if r["status"] == "computed"),
        "max_quad_n12_n24_mW": max(r["quad_n12_n24_mW"] for r in rows
                                   if r["status"] == "computed"),
        "max_refine_delta_mW": max(r["refine_delta_mW"] for r in rows
                                   if r["status"] == "computed"),
        "out": str(OUT),
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
