"""Replay the preregistered four-replicate local posterior SBC with paired target scoring."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/src"))
os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import numpy as np
import scipy
from cvtl_v2.sciml import diagnostics as diag
from cvtl_v2.sciml.inference import (
    fit_map_laplace_v2,
    laplace_student_t_is,
    weighted_quantiles,
)
from cvtl_v2.sciml.model import BayesV2Model, build_gp_prior_cholesky


def fixture():
    # Identical design, prior, mask, original-data generation and seeds to
    # test_audit_regressions_map_is_gate_diagnostics_and_double_likelihood_sbc.
    times = np.arange(0.0, 121.0, 15.0)
    t2 = (
        4.5
        + 6 * np.exp(-times / 40)
        + np.where(times >= 60, 2 * (1 - np.exp(-(times - 60) / 30)), 0.0)
    )
    forcing = np.column_stack(
        (
            t2,
            np.full_like(times, 32),
            np.full_like(times, 30),
            np.where(times < 60, 0.0, 3.0),
        )
    )
    knots = (4.0, 15.0, 60.0, 300.0)
    theta = [
        0,
        0,
        0,
        0,
        0.4,
        0.9,
        1.4,
        1.8,
        math.log(3.5),
        0,
        math.log(1.5e-3),
        math.log(2e-3),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        math.log(50),
        0,
    ]
    chol = build_gp_prior_cholesky(
        knots,
        alpha_sd=0.04,
        beta_sd=0.50,
        kernel="matern32",
        other_sds=[
            0.3,
            0.3,
            0.5,
            0.5,
            0.03,
            0.4,
            0.4,
            0.05,
            0.005,
            0.02,
            0.02,
            0.02,
            0.9,
            0.5,
        ],
    )
    model = BayesV2Model(
        times,
        forcing,
        np.array([0.12, 0.70, 0.15, 5.0, 0.010, 0.045]),
        np.array([10.8, 10.7, 10.6, 10.5]),
        (1, 2, 3),
        np.array([[15.0, 45.0], [75.0, 105.0]]),
        np.array(theta),
        chol,
        white_sd=0.015,
        corr_sd=0.02,
        tau_s=20.0,
        rtol=1e-8,
        knots_k=knots,
        fit_eta=True,
        fit_rrr=True,
        channel_corr=0.5,
        eta_min=0.95,
    )
    mask = np.ones((len(times), 3), dtype=bool)
    mask[0, :] = False
    rng = np.random.default_rng(19)
    obs = diag._simulate_ar1_obs(model, rng.normal(0, 0.15, model.dimension), mask, rng)
    return model, mask, obs


def sha(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(a.tobytes()).hexdigest()


def safe(obj):
    if isinstance(obj, dict):
        return {k: safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


TARGETS = ("qc", "qc_minus_background")
SCIENTIFIC_SHA256 = "f43ebd7d00a1370dc792f3854b4233c2e2be024c7590cbf549e82c4039001ff2"


def coverage(replicates):
    return {
        target: {
            "covered": sum(
                row["hits"]
                for rep in replicates
                for row in rep["rows"]
                if row["target"] == target
            ),
            "window_replicate_pairs": sum(
                1
                for rep in replicates
                for row in rep["rows"]
                if row["target"] == target
            ),
        }
        for target in TARGETS
    }


def audit(report):
    """Check all event denominators and original numeric evidence, including under python -O."""
    reps = report["replicates"]
    statuses = [rep["production_status"] for rep in reps]
    counts = report["production_denominators"]
    if [s["rep"] for s in statuses] != list(range(4)) or counts["requested"] != 4:
        raise ValueError("missing, duplicate or unplanned replicate")
    actual_counts = {
        "attempted": sum(s["attempted"] for s in statuses),
        "map_converged": sum(s["map_converged"] for s in statuses),
        "computable": sum(rep["scorable"] for rep in reps),
        "valid": sum(s["is_valid"] for s in statuses),
    }
    for key, value in actual_counts.items():
        if counts[key] != value:
            raise ValueError(f"{key} denominator differs from production")
    expected = {(target, window) for target in TARGETS for window in (0, 1)}
    for rep in reps:
        rows = rep["rows"]
        if rep["scorable"]:
            if (
                len(rows) != len(expected)
                or {(r["target"], r["window"]) for r in rows} != expected
            ):
                raise ValueError("incomplete paired scoring")
        elif rows:
            raise ValueError("unscorable replicate has scored rows")
        for r in rows:
            if r["hits"] != (r["q05_W"] <= r["truth_W"] <= r["q95_W"]):
                raise ValueError("coverage flag differs from closed interval inclusion")
    valid = [r for r in reps if r["production_status"]["is_valid"]]
    groups = {
        "all_computable": reps,
        "replicate_is_valid_only": valid,
        "base_and_replicate_is_valid_only": valid
        if report["metadata"]["valid_conditioning"]["is_valid"]
        else [],
    }
    for key, members in groups.items():
        if report[key] != coverage(members):
            raise ValueError(f"coverage numerator or denominator differs for {key}")
    scientific = {k: v for k, v in report.items() if k != "timings_s"}
    scientific["replicates"] = [
        {k: v for k, v in r.items() if k != "times_s"} for r in reps
    ]
    payload = json.dumps(
        scientific, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    fingerprint = hashlib.sha256(payload).hexdigest()
    if fingerprint != SCIENTIFIC_SHA256:
        raise ValueError(
            f"scientific results differ from the preregistered run: {fingerprint}"
        )
    return fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        help="new output directory, or existing report JSON with --audit",
    )
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        print(audit(json.loads(args.path.read_text())))
        return
    d = args.path
    d.mkdir(parents=True, exist_ok=False)
    clock = time.perf_counter
    start = clock()
    model, mask, obs = fixture()
    info = {
        "seed_obs": 19,
        "seed_base_map": 1,
        "seed_base_is": 3,
        "seed_sbc": 5,
        "reps_requested": 4,
        "is_draws": 2048,
        "mode": "joint local posterior SBC p(z|y_obs,y_rep); IS weighted ECDFs and closed 90% intervals",
        "versions": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "dim": model.dimension,
        "step_mode": model.step_mode,
        "noise": {
            "white_sd": 0.015,
            "correlated_sd": 0.02,
            "tau_s": 20,
            "channel_corr": 0.5,
            "learned_eta": True,
        },
        "window_s": model.windows_s.tolist(),
        "valid_conditioning": None,
        "design_sha256": {
            k: sha(v)
            for k, v in [
                ("forcing", model.forcing),
                ("times", model.times_s),
                ("mask", mask),
                ("y_obs", obs),
            ]
        },
        "source_sha256": {
            k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest()
            for k in [
                "python/src/cvtl_v2/sciml/" + n
                for n in (
                    "model.py",
                    "diagnostics.py",
                    "inference.py",
                    "observation.py",
                    "physics.py",
                )
            ]
            + ["python/tests/test_bayes_v2.py"]
        },
    }
    timings = {"setup": clock() - start}

    def progress(label):
        print(f"{label}: elapsed {clock() - start:.3f}s", flush=True)
        (d / "progress.json").write_text(
            json.dumps(
                safe({"stage": label, "timings_s": timings, "metadata": info}), indent=2
            )
        )

    t = clock()
    progress("base_map_start")
    fit = fit_map_laplace_v2(
        model, obs, mask, seed=1, starts=1, lbfgs_maxiter=80, newton_steps=8
    )
    timings["base_map"] = clock() - t
    progress("base_map_done")
    t = clock()
    base = laplace_student_t_is(model, fit, obs, mask, draws=2048, seed=3)
    timings["base_is"] = clock() - t
    info["valid_conditioning"] = {
        k: base[k]
        for k in ("is_valid", "ess", "pareto_k", "khat_threshold", "invalid_reasons")
    }
    info["valid_conditioning"]["map_converged"] = fit.converged
    info["valid_conditioning"]["weight_sha256"] = sha(base["weights"])
    info["valid_conditioning"]["sample_sha256"] = sha(base["samples"])
    progress("base_is_done")
    # Observe the production call without altering its inputs/outputs. True z is used only
    # for simulating y_rep and in a scorer after the fits and all predictions are frozen.
    history = []
    orig_sim = diag._simulate_ar1_obs
    orig_map = diag.fit_map_laplace_v2
    orig_is = diag.laplace_student_t_is
    orig_eval = diag.evaluate_targets_batch

    def sim(m, z, mask, rng):
        h = {"z": np.array(z, copy=True), "times": {}}
        history.append(h)
        t = clock()
        y = orig_sim(m, z, mask, rng)
        h["times"]["generate"] = clock() - t
        h["y_sha256"] = sha(y)
        return y

    def mapfit(*a, **kw):
        t = clock()
        v = orig_map(*a, **kw)
        history[-1]["times"]["map"] = clock() - t
        progress("rep_map_done")
        return v

    def imp(*a, **kw):
        t = clock()
        v = orig_is(*a, **kw)
        h = history[-1]
        h["times"]["is"] = clock() - t
        h["weights"] = np.asarray(v["weights"]).copy()
        h["sample_sha256"] = sha(v["samples"])
        progress("rep_is_done")
        return v

    def eval_targets(*a, **kw):
        t = clock()
        v = orig_eval(*a, **kw)
        h = history[-1]
        h["terms"] = np.asarray(v).copy()
        h["times"]["eval_targets"] = clock() - t
        return v

    t = clock()
    with (
        patch.object(diag, "_simulate_ar1_obs", sim),
        patch.object(diag, "fit_map_laplace_v2", mapfit),
        patch.object(diag, "laplace_student_t_is", imp),
        patch.object(diag, "evaluate_targets_batch", eval_targets),
    ):
        result = diag.posterior_sbc(
            model,
            base["samples"],
            mask,
            observations_obs=obs,
            posterior_weights=base["weights"],
            n_reps=4,
            is_draws=2048,
            starts=1,
            lbfgs_maxiter=40,
            newton_steps=4,
            seed=5,
        )
    timings["posterior_sbc"] = clock() - t
    progress("production_sbc_done")
    reports = []
    for h, status in zip(history, result["replicate_status"], strict=True):
        row = {
            "production_status": status,
            "times_s": h["times"],
            "truth_sha256": sha(h["z"]),
            "rep_y_sha256": h.get("y_sha256"),
            "sample_sha256": h.get("sample_sha256"),
            "scorable": False,
            "rows": [],
        }
        reports.append(row)
        if not status["computable"]:
            continue
        w = h["weights"]
        good = w > 0
        w = w / w[good].sum()
        truth = np.asarray(model.targets(jnp.asarray(h["z"])))
        vals = h["terms"]
        row["weight_sha256"] = sha(w)
        row["targets_sha256"] = sha(vals)
        if not np.all(np.isfinite(vals[good])) or not np.all(np.isfinite(truth)):
            row["score_reason"] = "nonfinite_positive_weight_target_or_truth"
            continue
        row["scorable"] = True
        for j, target in enumerate(TARGETS):
            qs = weighted_quantiles(vals[:, :, j], w, (0.05, 0.95))
            for k, actual in enumerate(truth[:, j]):
                outcomes = vals[:, k, j]
                row["rows"].append(
                    {
                        "target": target,
                        "window": k,
                        "truth_W": actual,
                        "q05_W": qs[0, k],
                        "q95_W": qs[1, k],
                        "hits": bool(qs[0, k] <= actual <= qs[1, k]),
                        "weighted_lower_ecdf": w[outcomes < actual].sum(),
                        "tie_weight": w[outcomes == actual].sum(),
                    }
                )
    total = coverage(reports)
    valid = coverage([r for r in reports if r["production_status"]["is_valid"]])
    for score, official in ((total, result), (valid, result["valid_only"])):
        net = score["qc_minus_background"]
        if (net["covered"], net["window_replicate_pairs"]) != (
            official["comb_hits"],
            official["comb_total"],
        ):
            raise ValueError(
                "paired net target differs from the production SBC numerator/denominator"
            )
    timings["total"] = clock() - start
    report = {
        "metadata": info,
        "timings_s": timings,
        "replicates": reports,
        "attempted": sum(r["production_status"]["attempted"] for r in reports),
        "computable": sum(r["scorable"] for r in reports),
        "is_valid_reps": sum(r["production_status"]["is_valid"] for r in reports),
        "all_computable": total,
        "replicate_is_valid_only": valid,
        "base_and_replicate_is_valid_only": valid if base["is_valid"] else coverage([]),
        "verdict": "pilot only; replicate rank/coverage calibration not established",
        "production_denominators": result["denominators"],
    }
    (d / "report.json").write_text(
        json.dumps(safe(report), indent=2, allow_nan=False) + "\n"
    )
    print(
        safe(
            {
                k: report[k]
                for k in (
                    "timings_s",
                    "attempted",
                    "is_valid_reps",
                    "all_computable",
                    "replicate_is_valid_only",
                )
            }
        ),
        flush=True,
    )
    print("Scientific fingerprint:", audit(safe(report)), flush=True)


if __name__ == "__main__":
    main()
