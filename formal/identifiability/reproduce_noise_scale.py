"""Compare the journal-backed Kalman likelihood to an independent dense Gaussian density."""

import json
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
from cvtl_v2.contracts import prepare_receipt_inputs
from cvtl_v2.sciml import from_journal_and_passport

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "holdout"))
from reproduce import synthetic_inputs, write_json


def dense_loglik(model, residual, mask, scale):
    """Marginal density on just the selected scalar observations, in row-major order."""
    rows, cols = np.nonzero(mask)
    t = model.obs_times_s[rows, cols]
    dt = np.abs(t[:, None] - t)
    # The fixtures contain exact ties and well-separated distinct times. No
    # claim is made for timestamps merged by the production schedule tolerance.
    if np.any((dt > 0) & (dt <= 1e-9)):
        raise ValueError("Ambiguous event time in dense reference")
    gamma = np.where(cols[:, None] == cols, 1.0, model.channel_corr)
    cov = (
        scale**2
        * gamma
        * (model.corr_sd**2 * np.exp(-dt / model.tau_s) + model.white_sd**2 * (dt == 0))
    )
    l = np.linalg.cholesky(cov)
    v = np.linalg.solve(l, residual[mask])
    return -0.5 * (v @ v + 2 * np.log(l.diagonal()).sum() + len(v) * np.log(2 * np.pi))


def experiment(path, passport, config, **options):
    j, p, c, receipt = prepare_receipt_inputs(path, passport, config, "noise-scale")
    model, y, mask, meta = from_journal_and_passport(
        j,
        p,
        grid_step_s=30.0,
        window_lengths_s=tuple(c["windows"]["lengths_s"]),
        window_step_s=c["windows"]["step_s"],
        **options,
    )
    if not (
        meta["has_watt_excitation"]
        and model.fit_eta
        and model.parameter_names[-1] == "ln_eta"
    ):
        raise ValueError("Expected powered experiment with fitted ln_eta")

    def parameter(raw):
        target = model.theta0.copy()
        target[-1] = raw
        z = np.linalg.solve(model.prior_cholesky, target - model.theta0)
        np.testing.assert_array_equal(np.asarray(model.theta(z)), target)
        return z

    ll = jax.jit(model.log_likelihood)
    pred0 = np.asarray(model.predict(parameter(0)))
    # Probe typical residuals as well as the actual test-only journal values.
    probe = pred0 + 0.015 * np.cos(np.arange(y.size).reshape(y.shape))
    error = 0.0
    scales = []
    for raw in (-0.5, 0.0, 0.5):
        z = parameter(raw)
        if not bool(model.forward(z).ok):
            raise ValueError("Forward solve failed")
        np.testing.assert_array_equal(model.predict(z), pred0)
        scale = np.exp(raw)
        if model.eta_min > 0:
            scale = model.eta_min + 0.05 * np.logaddexp(
                0.0, (scale - model.eta_min) / 0.05
            )
        scales.append(float(scale))
        np.testing.assert_allclose(
            model.noise_params(model.theta(z)),
            [model.white_sd * scale, model.corr_sd * scale, model.tau_s],
            rtol=2e-15,
            atol=0,
        )
        for obs in (y, probe):
            dense = dense_loglik(model, obs - pred0, mask, scale)
            actual = float(ll(z, np.where(mask, obs, np.nan), mask))
            np.testing.assert_allclose(actual, dense, atol=1e-9, rtol=5e-14)
            error = max(error, abs(actual - dense))

    collision = None
    if model.eta_min > 0.0:
        raw_pair = (-4.0, -3.99999999)
        samples = []
        for raw in raw_pair:
            z = parameter(raw)
            theta = model.theta(z)
            samples.append(
                tuple(
                    np.asarray(value)
                    for value in (
                        model._eta_from_theta(theta),
                        model.predict(z),
                        model.noise_params(theta),
                        ll(z, y, mask),
                    )
                )
            )
        for left, right in zip(*samples, strict=True):
            if (
                left.dtype != np.float64
                or right.dtype != np.float64
                or left.shape != right.shape
                or left.tobytes() != right.tobytes()
                or not np.isfinite(left).all()
            ):
                raise ValueError(
                    "Binary64 collision failed for distinct in-support raw ln_eta"
                )
        collision = {
            "raw_pair": raw_pair,
            "effective_scale_hex": float(samples[0][0]).hex(),
            "log_likelihood_hex": float(samples[0][-1]).hex(),
        }

    for edge in (-5.0, 5.0):
        if float(ll(parameter(edge), y, mask)) != -np.inf:
            raise ValueError("Expected strict open support for raw ln_eta")
    bad = y.copy()
    bad[np.nonzero(mask)[0][0], np.nonzero(mask)[1][0]] = np.nan
    if float(ll(parameter(0), bad, mask)) != -np.inf:
        raise ValueError("A selected nonfinite reading must invalidate the likelihood")
    if float(ll(parameter(0), y, np.zeros_like(mask))) != 0.0:
        raise ValueError("An empty likelihood selection must give log density zero")
    return {
        "journal_sha256": receipt["journal"]["sha256"],
        "energy_J": meta["exact_energy_total_J"],
        "usable_per_sensor": mask.sum(axis=0).tolist(),
        "distinct_active_times": int(np.unique(model.obs_times_s[mask]).size),
        "binary64_collision": collision,
        "rho": model.channel_corr,
        "eta_min": model.eta_min,
        "scales_at_ln_eta_minus_half_zero_half": scales,
        "max_abs_loglik_error": error,
    }


def main():
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    with tempfile.TemporaryDirectory(prefix="cvtl-noise-") as tmp:
        base = Path(tmp)
        paths, passport, config = synthetic_inputs(base)
        stepped = json.loads(paths[0].read_text(encoding="utf-8"))
        stepped["run_id"] = "synthetic-stepped-async"
        for row in stepped["records"]:
            t = row["t_s"]
            if row["channel"] == "U_A":
                row["value"] = 2.0 if t < 90 else 4.0
            elif row["channel"] == "Tf_mid":
                if 40 <= t <= 80:
                    row.update(quality="bad", value=None)
                if 0 < t < 180:
                    for field in (
                        "t_s",
                        "aperture_start_s",
                        "aperture_end_s",
                        "available_at_s",
                    ):
                        row[field] += 0.75
        stepped["records"].sort(key=lambda row: row["t_s"])
        second = write_json(base / "stepped.json", stepped)
        a = experiment(paths[0], passport, config)
        b = experiment(second, passport, config)
        if (
            a["usable_per_sensor"] == b["usable_per_sensor"]
            or a["energy_J"] == b["energy_J"]
            or b["distinct_active_times"] <= max(b["usable_per_sensor"])
        ):
            raise ValueError(
                "Expected different masks, power and asynchronous active events"
            )
        independent = experiment(
            second, passport, config, channel_corr=0.0, eta_min=0.0
        )
        print(
            json.dumps(
                {"default": [a, b], "independent_no_floor": independent}, indent=2
            )
        )


if __name__ == "__main__":
    main()
