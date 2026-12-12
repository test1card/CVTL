"""Finite witness of raw ln_RRR non-identifiability in two powered test-only experiments."""

import json
import math
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from cvtl_v2.contracts import prepare_receipt_inputs
from cvtl_v2.sciml import from_journal_and_passport
from cvtl_v2.sciml.observation import _simulate_ar1_obs

# Reuse the canonical, explicitly test-only input builder used by the holdout probe.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "holdout"))
from reproduce import synthetic_inputs, write_json


def at_raw_rrr(model, raw):
    idx = model.parameter_names.index("ln_RRR")
    target = model.theta0.copy()
    target[idx] = raw
    z = np.linalg.solve(model.prior_cholesky, target - model.theta0)
    return z, np.asarray(model.theta(z)), idx


def observe(model, z, theta, y, mask, seed):
    run = model.forward(z)
    if not bool(run.ok):
        raise ValueError(f"Unsuccessful forward solve: {model.diagnose_forward(z)}")
    prediction = np.asarray(model.predict(z))
    noisy = _simulate_ar1_obs(
        model, z, mask, np.random.default_rng(seed), pred=prediction
    )
    if not np.isfinite(noisy[mask]).all() or np.array_equal(
        noisy[mask], prediction[mask]
    ):
        raise ValueError("Expected a finite nonzero noise realization")
    values = {name: np.asarray(getattr(run, name)) for name in run._fields}
    values.update(
        prediction=prediction,
        noise_params=np.asarray(model.noise_params(theta)),
        coupled_observations=noisy[mask],
        likelihood=np.asarray(model.log_likelihood(z, y, mask)),
        synthetic_likelihood=np.asarray(model.log_likelihood(z, noisy, mask)),
        targets=np.asarray(model.targets(z)),
    )
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite model output")
    return values


def compare_experiment(journal_path, passport, config, seed):
    j, p, c, receipt = prepare_receipt_inputs(
        journal_path, passport, config, "rrr-witness"
    )
    model, y, mask, meta = from_journal_and_passport(
        j,
        p,
        grid_step_s=30.0,
        window_lengths_s=tuple(c["windows"]["lengths_s"]),
        window_step_s=c["windows"]["step_s"],
    )
    if not (meta["fit_rrr"] and meta["has_watt_excitation"] and model.corr_sd > 0):
        raise ValueError(
            "Expected the default fitted RRR and a noisy powered experiment"
        )

    z1, t1, idx = at_raw_rrr(model, math.log(1000.0) + 1.0)
    z2, t2, _ = at_raw_rrr(model, math.log(1000.0) + 2.0)
    if np.flatnonzero(t1 != t2).tolist() != [idx] or min(t1[idx], t2[idx]) <= math.log(
        1000.0
    ):
        raise ValueError(
            "Expected precisely one distinct coordinate, above the clipping threshold"
        )
    a = observe(model, z1, t1, y, mask, seed)
    b = observe(model, z2, t2, y, mask, seed)
    for name in a:
        left, right = a[name], b[name]
        if (
            left.dtype != right.dtype
            or left.shape != right.shape
            or left.tobytes() != right.tobytes()
        ):
            raise ValueError(f"Different {name} at saturated raw coordinates")

    z_ref, _, _ = at_raw_rrr(model, math.log(50.0))
    ref = model.forward(z_ref)
    if not bool(ref.ok):
        raise ValueError("In-range control solve failed")
    contrast = float(np.max(np.abs(np.asarray(model.predict(z_ref)) - a["prediction"])))
    if not contrast > 0:
        raise ValueError(
            "The in-range positive control did not change predicted temperatures"
        )

    priors = [float(model.log_prior(z)) for z in (z1, z2)]
    if not all(map(math.isfinite, priors)) or priors[0] == priors[1]:
        raise ValueError("Expected finite, unequal log prior densities")
    effective = float(jnp.exp(jnp.clip(t1[idx], math.log(5.0), math.log(1000.0))))
    report = {
        "run": j["run_id"],
        "journal_sha256": receipt["journal"]["sha256"],
        "energy_J": meta["exact_energy_total_J"],
        "usable": int(mask.sum()),
        "effective_RRR_binary64": effective,
        "raw_ln_RRR": [float(t1[idx]), float(t2[idx])],
        "log_priors": priors,
        "log_likelihood": float(a["likelihood"]),
        "noise_seed": seed,
        "in_range_contrast_K": contrast,
        "bitwise_equal": sorted(a),
    }
    return report, t1, t2


def main():
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    with tempfile.TemporaryDirectory(prefix="cvtl-rrr-") as tmp:
        base = Path(tmp)
        paths, passport, config = synthetic_inputs(base)
        first = paths[0]
        stepped = json.loads(first.read_text(encoding="utf-8"))
        stepped["run_id"] = "synthetic-stepped"
        for row in stepped["records"]:
            if row["channel"] == "U_A":
                row["value"] = 2.0 if row["t_s"] < 90 else 4.0
            elif row["channel"] == "Tf_mid" and 40 <= row["t_s"] <= 80:
                row.update(quality="bad", value=None)
        second = write_json(base / "stepped.json", stepped)
        experiments = [
            compare_experiment(path, passport, config, seed)
            for path, seed in ((first, 17), (second, 29))
        ]
        (a, a1, a2), (b, b1, b2) = experiments
        if not (np.array_equal(a1, b1) and np.array_equal(a2, b2)):
            raise ValueError(
                "The pair of physical parameter vectors must be shared across designs"
            )
        if a["energy_J"] == b["energy_J"] or a["usable"] == b["usable"]:
            raise ValueError(
                "Expected different excitation and different observation masks"
            )
        print(
            json.dumps(
                {
                    "experiments": [a, b],
                    "joint_log_likelihood_if_independent": sum(
                        e["log_likelihood"] for e in (a, b)
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
