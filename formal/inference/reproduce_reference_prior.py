"""Coverage sensitivity to a common unobserved calibration shift in the affine pilot."""

import hashlib
import json
from pathlib import Path

import numpy as np
import reproduce_ude_target_intervals as pilot
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from scipy.stats import norm


def fixed_shift_coverage(shift, half_width, baseline_sd):
    return ndtr((half_width - shift) / baseline_sd) - ndtr(
        (-half_width - shift) / baseline_sd
    )


def weighted_coverage(u, prior_sd, baseline_sd, half_width):
    return norm.pdf(u) * fixed_shift_coverage(prior_sd * u, half_width, baseline_sd)


def paired_coverage(shift, half_widths, covariance):
    sd = np.sqrt(np.diag(covariance))
    rho = covariance[0, 1] / (sd[0] * sd[1])
    if not abs(rho) < 1:
        raise ValueError("paired covariance is singular")
    residual_sd = np.sqrt(1 - rho**2)
    lower = (-half_widths - shift) / sd
    upper = (half_widths - shift) / sd

    def integrand(first):
        return norm.pdf(first) * (
            ndtr((upper[1] - rho * first) / residual_sd)
            - ndtr((lower[1] - rho * first) / residual_sd)
        )

    value, error = quad(integrand, lower[0], upper[0], epsabs=1e-12, epsrel=1e-12)
    marginal = fixed_shift_coverage(shift, half_widths, sd)
    tolerance = 2e-11
    if error > tolerance or not (
        max(0, sum(marginal) - 1) - tolerance <= value <= min(marginal) + tolerance
    ):
        raise ValueError("invalid paired coverage")
    return value


def source_digest(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def main():
    _, _, _, gradients, cov_z = pilot.affine_reference()
    variance_n = np.einsum("wi,ij,wj->w", gradients[:, 0], cov_z, gradients[:, 0])
    covariance_q = gradients[:, 1] @ cov_z @ gradients[:, 1].T
    sd_q = np.sqrt(np.diag(covariance_q))
    if np.any(sd_q <= 0) or np.any(variance_n <= 0):
        raise ValueError("nonpositive baseline variance")
    z = ndtri(0.95)
    rows = []
    prior_coverage = []
    for prior_sd in (0.0, 0.02, 0.05):
        # A single shift affects both windows: its covariance contribution has rank one.
        total = covariance_q + prior_sd**2 * np.ones_like(covariance_q)
        half_widths = z * np.sqrt(np.diag(total))
        integrated = []
        for sd, hw in zip(sd_q, half_widths, strict=True):
            value, error = quad(
                weighted_coverage,
                -12,
                12,
                args=(prior_sd, sd, hw),
                epsabs=1e-12,
                epsrel=1e-12,
            )
            if abs(value - 0.9) > 2e-11 or error > 2e-11:
                raise ValueError(
                    f"prior predictive quadrature check failed: {value}, {error}"
                )
            integrated.append(value)
        prior_coverage.append(
            {
                "prior_sd_W": prior_sd,
                "coverage_q": integrated,
                "paired_q": paired_coverage(0.0, half_widths, total),
            }
        )
        for truth in (0.0, 0.05):
            cond = fixed_shift_coverage(truth, half_widths, sd_q)
            if not np.all(np.isfinite(cond)):
                raise ValueError("nonfinite conditional coverage")
            rows.append(
                {
                    "prior_sd_W": prior_sd,
                    "true_shift_W": truth,
                    "q_half_width_W": half_widths.tolist(),
                    "fixed_shift_coverage_q": cond.tolist(),
                    "fixed_shift_paired_q": paired_coverage(
                        truth, half_widths, covariance_q
                    ),
                }
            )
    sd_n = np.sqrt(variance_n)
    print(
        json.dumps(
            {
                "pilot_sha256": source_digest(pilot),
                "fixture_sha256": source_digest(pilot.fixture),
                "windows_s": pilot.PLAN["windows_s"],
                "n_sd_W": sd_n.tolist(),
                "fixed_shift_coverage_n": fixed_shift_coverage(
                    0.0, z * sd_n, sd_n
                ).tolist(),
                "q_sd_W": sd_q.tolist(),
                "q_covariance_W2": covariance_q.tolist(),
                "rows": rows,
                "integrated_q_coverage": prior_coverage,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
