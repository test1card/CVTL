"""Paired N/Q2 windows in a static affine subclass of the production coupled UDE API."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python/src"), str(ROOT / "python/tests")]
import itertools

import jax.numpy as jnp
import numpy as np
import test_ude as fixture
from cvtl_v2 import ude
from cvtl_v2.balance import window_balance
from scipy.linalg import expm
from scipy.stats import norm

PLAN = {
    "purpose": "engineering pilot of paired 90% pointwise window intervals from scratch projection of published coupled MAP covariance",
    "reps": 4,
    "seeds": [4251, 4252, 4253, 4254],
    "windows_s": [[0, 4], [4, 9]],
    "grid_s": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "fixture": "test_ude.TRAIN, one object plus stage, static no memory, fixed G and mass",
    "prior": "independent z~N(0,I2); Bf=.13+.05*z0, constant lift correction=.12*z1 W; report invalid solves without replacement",
    "reference": "synthetic B_ref,2=0 W, B_actual,2=.24 W",
    "noise": "independent sensors; stationary sample-index AR(1) sigma=.03 K rho=.4; noise also on initial observation",
    "interval": "MAP target +/- scipy.stats.norm.ppf(.95)*sqrt(g Sigma g^T)",
    "valid": "production MAP converged, finite positive covariance and widths, temperature reference discrepancy <=2e-6K, target reference <=2e-6W, affine posterior mean/cov tolerances 1e-4/1e-5; record every failure and all counts",
    "outcomes": "per-window and paired hits for N,Q2, one conditional synthetic reference; no general calibration verdict",
}
PLAN_BYTES = (
    json.dumps(PLAN, separators=(",", ":"), ensure_ascii=False) + "\n"
).encode()
PLAN_SHA = "375baf3caf893eab4c24a5219fb9ecd6f482c34accb2ba79dd5930ae0fe23a6c"
NUMERIC_SHA = "d2a6d3c210eef8336f3dc1a4b9e245d741c71ff5a7397f8f66086593c52f9827"

TIMES = np.array(PLAN["grid_s"], dtype=float)
WIN = np.array(PLAN["windows_s"], dtype=float)
SIGMA = 0.03
RHO = 0.4


class Ledgers(NamedTuple):
    times_s: object
    states_j: object


def oracle(z):
    # Independent constant-cp temperature equation and cooling integral via 4x4 expm.
    schedule = fixture.TRAIN
    heater, warm = map(dict, (schedule.heater, schedule.stage1))
    mass, g, _, b0 = fixture.PARAMETERS
    co = mass * fixture.CP_OBJ
    ch = fixture.HEAD_MASS * fixture.CP_HEAD
    b = b0 + 0.05 * z[0]
    psi = 0.12 * z[1]
    y = np.array(
        [*schedule.initial_k, 0.0, 1.0]
    )  # object K, stage K, integral of Qref, unit affine term
    out = {0.0: y.copy()}
    work = {0.0: 0.0}
    energy = 0.0
    knots = sorted(set(heater) | set(warm) | set(TIMES))
    power, t1 = heater[0.0], warm[0.0]
    for a, c in itertools.pairwise(knots):
        power = heater.get(a, power)
        t1 = warm.get(a, t1)
        q0 = 0.3 - 2.8 + 0.06 * (t1 - 50) + psi
        generator = np.array(
            [
                [-g / co, g / co, 0, (power + b) / co],
                [g / ch, (-g - 0.28) / ch, 0, (fixture.B2 - q0) / ch],
                [0, 0.28, 0, q0],
                [0, 0, 0, 0],
            ]
        )
        y = expm((c - a) * generator) @ y
        energy += power * (c - a)
        out[c] = y.copy()
        work[c] = energy
    targets = []
    for a, c in WIN:
        d = out[c] - out[a]
        targets.append(
            [(work[c] - work[a] - co * d[0] - ch * d[1]) / (c - a), d[2] / (c - a)]
        )
    return np.array([out[t][:2] for t in TIMES]), np.array(targets)


def white(x):
    return np.concatenate([x[:1], (x[1:] - RHO * x[:-1]) / np.sqrt(1 - RHO**2)]) / SIGMA


def simulate(seed):
    """Independent temperature generator and held-out window truths."""
    rng = np.random.default_rng(seed)
    temperatures, truth = oracle(rng.normal(size=2))
    if np.any((temperatures < 4) | (temperatures > 300)):
        raise ValueError("oracle temperature at requested times outside support")
    eps = rng.normal(size=temperatures.shape) * SIGMA
    for i in range(1, len(eps)):
        eps[i] = RHO * eps[i - 1] + np.sqrt(1 - RHO**2) * eps[i]
    return temperatures + eps, truth


def affine_reference():
    """Whitened design and Gaussian conditional covariance of the unrestricted equations."""
    t0, v0 = oracle(np.zeros(2))
    basis = [oracle(row) for row in np.eye(2)]
    design = np.stack([white(t - t0).ravel() for t, _ in basis], axis=-1)
    oracle_g = np.stack([v - v0 for _, v in basis], axis=-1)
    cov = np.linalg.inv(np.eye(2) + design.T @ design)
    return t0, v0, design, oracle_g, cov


def run(output):
    start = time.monotonic()
    model = fixture._model(static_features=lambda _a, _b: jnp.ones(1))
    base = fixture._experiment(
        model,
        fixture.TRAIN,
        TIMES,
        sigma_k=SIGMA,
        rho=RHO,
        rtol=1e-9,
        atol=1e-11,
        max_steps=512,
    )
    t0, v0, design, oracle_g, cov = affine_reference()
    reports = []
    for seed in PLAN["seeds"]:
        report = {"seed": seed, "valid": False, "rows": []}
        reports.append(report)
        try:
            data, truth = simulate(seed)
            fit = ude.fit_ude_map(
                replace(base, observed_k=data),
                enable_ude=False,
                fit_object=(False, False, False, True),
                object_sigma=(0.1, 1.0, 0.2, 0.05),
                static_sigma=0.12,
                starts=1,
                seed=seed,
                maxiter=80,
                compute_covariance=True,
            )
            report["map_converged"] = bool(fit.converged)
            report["optimizer_messages"] = fit.optimizer_messages

            def target(x, fitted=fit):
                run = ude.solve_ude(base, *fitted._decode(x), enable_ude=False)
                n = model.thermal.n_state
                bal = window_balance(
                    model.thermal, Ledgers(run.times_s, run.states[:, : n + 5]), WIN
                )
                return jnp.stack([bal.n_w, bal.q2_w], axis=-1)

            # Project production covariance after the fit was frozen, preserving optimizer coordinates.
            centre = np.asarray(target(fit.theta))
            grad = ude._jacobian(target, fit.theta).reshape(2, 2, 2)
            variance = np.einsum("...i,ij,...j->...", grad, fit.covariance, grad)
            if np.min(np.linalg.eigvalsh(fit.covariance)) <= 0 or not np.all(
                np.isfinite(variance) & (variance > 0)
            ):
                raise ValueError("invalid covariance or widths")
            halfwidth = norm.ppf(0.95) * np.sqrt(variance)
            lower = centre - halfwidth
            upper = centre + halfwidth
            oracle_mean = cov @ design.T @ white(data - t0).ravel()
            oracle_lo = (
                v0
                + oracle_g @ oracle_mean
                - norm.ppf(0.95)
                * np.sqrt(np.einsum("...i,ij,...j->...", oracle_g, cov, oracle_g))
            )
            oracle_hi = 2 * (v0 + oracle_g @ oracle_mean) - oracle_lo
            fitted_t = fit.predict(base, band=True, transfer_mass=False).temperatures_k
            report["diffs"] = {
                "temp_K": np.max(np.abs(fitted_t - oracle(fit.theta)[0])),
                "target_W": np.max(np.abs(centre - oracle(fit.theta)[1])),
                "post_mean_z": np.max(np.abs(fit.theta - oracle_mean)),
                "post_cov_z": np.max(np.abs(cov - fit.covariance)),
                "jacobian_W": np.max(np.abs(oracle_g - grad)),
                "oracle_bounds_W": max(
                    np.max(np.abs(oracle_hi - upper)), np.max(np.abs(oracle_lo - lower))
                ),
            }
            report["valid"] = bool(
                fit.converged
                and all(
                    report["diffs"][k] <= lim
                    for k, lim in [
                        ("temp_K", 2e-6),
                        ("target_W", 2e-6),
                        ("post_mean_z", 1e-4),
                        ("post_cov_z", 1e-5),
                    ]
                )
            )
            for i, w in enumerate(WIN):
                for j, name in enumerate(["N", "Q2"]):
                    report["rows"].append(
                        {
                            "target": name,
                            "window": w.tolist(),
                            "truth_W": truth[i, j],
                            "lower_W": lower[i, j],
                            "upper_W": upper[i, j],
                            "hit": bool(lower[i, j] <= truth[i, j] <= upper[i, j]),
                        }
                    )
            if not report["valid"]:
                report["failure"] = "failed preregistered numerical or convergence gate"
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as exc:
            report["failure"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(report), flush=True)
        (output / "result.json").write_text(
            json.dumps(
                {
                    "plan_sha256": PLAN_SHA,
                    "elapsed_s": time.monotonic() - start,
                    "reports": reports,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


def audit(path):
    report = json.loads(path.read_bytes())
    reps = report["reports"]
    if report["plan_sha256"] != PLAN_SHA or [r["seed"] for r in reps] != PLAN["seeds"]:
        raise ValueError("incomplete replicate sequence or changed plan")
    t0, v0, design, gradient, cov = affine_reference()
    width = norm.ppf(0.95) * np.sqrt(
        np.einsum("...i,ij,...j->...", gradient, cov, gradient)
    )
    for rep in reps:
        if not rep["rows"]:
            if rep["valid"] or not rep.get("failure"):
                raise ValueError("unexplained missing row")
            continue
        keys = {(r["target"], tuple(r["window"])) for r in rep["rows"]}
        if len(rep["rows"]) != 4 or keys != {
            (k, tuple(w)) for w in WIN for k in ("N", "Q2")
        }:
            raise ValueError("missing or duplicate paired event")
        data, truth = simulate(rep["seed"])
        mean = cov @ design.T @ white(data - t0).ravel()
        centre = v0 + gradient @ mean
        for row in rep["rows"]:
            i = PLAN["windows_s"].index(row["window"])
            j = ("N", "Q2").index(row["target"])
            lower, upper = row["lower_W"], row["upper_W"]
            if row["truth_W"] != truth[i, j] or row["hit"] != (
                lower <= truth[i, j] <= upper
            ):
                raise ValueError("incorrect truth or interval inclusion")
            if row["hit"] != bool(
                centre[i, j] - width[i, j] <= truth[i, j] <= centre[i, j] + width[i, j]
            ):
                raise ValueError(
                    "hit differs from independently evaluated affine interval"
                )
    groups = {}
    for name, group in [
        ("all_computable", [r for r in reps if r["rows"]]),
        ("valid_only", [r for r in reps if r["valid"]]),
    ]:
        by_window = []
        for w in PLAN["windows_s"]:
            pairs = [
                {x["target"]: x["hit"] for x in r["rows"] if x["window"] == w}
                for r in group
            ]
            by_window.append(
                {
                    "window_s": w,
                    "N_hits": sum(p["N"] for p in pairs),
                    "Q2_hits": sum(p["Q2"] for p in pairs),
                    "both_hits": sum(all(p.values()) for p in pairs),
                    "pairs": len(pairs),
                }
            )
        groups[name] = by_window
    scientific = {k: v for k, v in report.items() if k != "elapsed_s"}
    numeric_sha = hashlib.sha256(
        json.dumps(
            scientific, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    audit_result = {
        "requested": PLAN["reps"],
        "attempted": len(reps),
        "converged": sum(r.get("map_converged", False) for r in reps),
        "computable": sum(bool(r["rows"]) for r in reps),
        "valid": sum(r["valid"] for r in reps),
        "failures": [(r["seed"], r.get("failure")) for r in reps if not r["valid"]],
        "coverage": groups,
        "scientific_sha256": numeric_sha,
        "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    print(json.dumps(audit_result, indent=2))
    if numeric_sha != NUMERIC_SHA:
        raise ValueError(
            "scientific digest differs from the original four-replicate run"
        )


def provenance():
    inputs = [
        "python/uv.lock",
        "python/tests/test_ude.py",
        *[
            "python/src/cvtl_v2/" + name + ".py"
            for name in ("balance", "ude", "materials", "thermal")
        ],
    ]
    return {
        "python": platform.python_version(),
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("jax", "diffrax", "numpy", "scipy")
        },
        "source_sha256": {
            k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in inputs
        },
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        help="new output directory, or existing result JSON with --audit",
    )
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(PLAN_BYTES).hexdigest() != PLAN_SHA:
        raise ValueError("embedded preregistration differs from its original bytes")
    if args.audit:
        audit(args.path)
        return
    args.path.mkdir(parents=True, exist_ok=False)
    before = provenance()
    (args.path / "provenance.json").write_text(json.dumps(before, indent=2) + "\n")
    (args.path / "plan.json").write_bytes(PLAN_BYTES)
    run(args.path)
    if before != provenance():
        raise ValueError("source changed during run")
    audit(args.path / "result.json")


if __name__ == "__main__":
    main()
