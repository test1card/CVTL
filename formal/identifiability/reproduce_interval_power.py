"""Two simple Gaussian alternatives under the fixed-mask, two-level synthetic design."""

import json
import tempfile
from pathlib import Path

import jax
import numpy as np
from cvtl_v2.contracts import prepare_receipt_inputs
from cvtl_v2.sciml import from_journal_and_passport
from reproduce_target_design import (
    CONTACT_OFFSET_K,
    INTERCEPT_OFFSET_K,
    POWER_WIDTH,
    REFERENCE_POWER_W,
    design,
    synthetic_inputs,
    whiten,
    write_json,
)
from scipy.special import ndtr, ndtri


def alternatives(model):
    theta = model.theta0.copy()
    k = len(model.knots_k)
    theta[k : 2 * k] = 0.0
    idx = model.parameter_names.index
    theta[idx("B0_W")] = 0.125
    contact = theta.copy()
    contact[idx("B0_W")] -= CONTACT_OFFSET_K  # 1 W/K constant contact profile
    contact[idx("delta_T2_K")] += CONTACT_OFFSET_K
    wire = theta.copy()
    wire[idx("delta_T_intercept_K")] += INTERCEPT_OFFSET_K
    increment = np.exp(theta[idx("ln_G_wire")]) * INTERCEPT_OFFSET_K
    scale = (
        POWER_WIDTH * np.logaddexp(0.0, 1 / POWER_WIDTH) - increment / REFERENCE_POWER_W
    )
    wire[idx("delta_P_fraction")] = (
        POWER_WIDTH * np.log(np.expm1(scale / POWER_WIDTH)) - 1
    )
    return theta, (("contact", contact, 0), ("wire", wire, 1))


def evaluate(model, theta, mask):
    z = np.linalg.solve(model.prior_cholesky, theta - model.theta0)
    np.testing.assert_array_equal(model.theta(z), theta)
    if not bool(model.forward(z).ok):
        raise ValueError(f"Unsuccessful solve: {model.diagnose_forward(z)}")
    predictions = np.asarray(model.predict(z))
    noise = np.asarray(model.noise_params(theta))
    targets = np.asarray(model.targets(z))
    if not (
        np.isfinite(predictions[mask]).all()
        and np.isfinite(targets).all()
        and np.isfinite(noise).all()
    ):
        raise ValueError("Nonfinite model output")
    return z, predictions, noise, targets


def optimal_power(size, distance):
    return float(ndtr(ndtri(size) + distance))


def compare(model, observations, mask):
    theta0, points = alternatives(model)
    z0, mu0, noise, target0 = evaluate(model, theta0, mask)
    ll = jax.jit(model.log_likelihood)
    results = {}
    for name, theta, target_column in points:
        z1, mu1, noise1, target1 = evaluate(model, theta, mask)
        np.testing.assert_array_equal(noise1, noise)
        delta = whiten((mu1 - mu0)[mask], model, mask, noise)
        distance = np.linalg.norm(delta)
        if not np.isfinite(distance) or distance <= 0.0:
            raise ValueError("Expected distinct finite retained means")
        # Same stationary OU+white covariance as reproduce_noise_scale.py.
        # The mean-vector controls test opposite signs of the log likelihood
        # ratio. The fixed synthetic journal provides a third residual vector.
        ratios = {}
        for label, y in (
            ("journal", observations),
            ("null_mean", mu0),
            ("alternative_mean", mu1),
        ):
            residual = whiten((y - mu0)[mask], model, mask, noise)
            dense = delta @ residual - 0.5 * distance**2
            actual = float(ll(z1, y, mask) - ll(z0, y, mask))
            np.testing.assert_allclose(actual, dense, atol=2e-8, rtol=0)
            ratios[label] = actual

        # Under the baseline standardized projection is N(0,1); under the
        # alternative it is N(d,1). This calibrates a *simple* one-sided test.
        miss = 0.10
        repetitions = int(np.ceil(((ndtri(0.8) - ndtri(0.05)) / distance) ** 2))
        if not (
            ndtr(ndtri(0.05) + np.sqrt(repetitions - 1) * distance)
            < 0.8
            <= ndtr(ndtri(0.05) + np.sqrt(repetitions) * distance)
        ):
            raise ValueError("Independent repeat threshold failed")
        gaps = np.abs(target1[:, target_column] - target0[:, target_column])
        results[name] = {
            "target": ("q_c_W", "q_c_minus_B_W")[target_column],
            "absolute_window_gaps_W": gaps.tolist(),
            "mahalanobis_distance": float(distance),
            "equal_prior_optimal_classification_error": float(ndtr(-distance / 2)),
            "size_05_optimal_power": optimal_power(0.05, distance),
            "size_10_optimal_power": optimal_power(miss, distance),
            "minimal_iid_repeats_size_05_power_80": repetitions,
            "prob_width_at_least_each_gap_if_each_point_coverage_90": max(
                0.0, 1 - miss - optimal_power(miss, distance)
            ),
            "production_loglik_ratio_alt_vs_null": ratios,
        }
    return results, noise


def main():
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    with tempfile.TemporaryDirectory(prefix="cvtl-interval-power-") as tmp:
        base = Path(tmp)
        paths, passport, config = synthetic_inputs(base)
        path = write_json(base / "within.json", design(paths[0], "within", 2.05, 2.0))
        journal, physical, settings, receipt = prepare_receipt_inputs(
            path, passport, config, "simple-alternatives"
        )
        model, y, mask, meta = from_journal_and_passport(
            journal,
            physical,
            grid_step_s=30.0,
            window_lengths_s=tuple(settings["windows"]["lengths_s"]),
            window_step_s=settings["windows"]["step_s"],
            topology="c1_t_branch",
        )
        results, noise = compare(model, y, mask)
        print(
            json.dumps(
                {
                    "journal_sha256": receipt["journal"]["sha256"],
                    "nominal_energy_J": meta["exact_energy_total_J"],
                    "usable_per_sensor": mask.sum(axis=0).tolist(),
                    "windows_s": model.windows_s.tolist(),
                    "white_sd_K": float(noise[0]),
                    "ou_sd_K": float(noise[1]),
                    "tau_s": float(noise[2]),
                    "channel_corr": model.channel_corr,
                    "alternatives": results,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
