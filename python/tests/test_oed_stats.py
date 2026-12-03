"""Analytic and dense-oracle checks of the offline OED statistics."""

import math
from itertools import pairwise

import numpy as np
import pytest
from scipy.linalg import solve

from cvtl_v2._oed_stats import (
    channel_information,
    information,
    noise_covariance,
    posterior_from_information,
    target_uncertainty,
)


def test_two_sample_ar_mean_and_difference():
    times = [8.0, 21.0]
    white_var = 0.002**2
    corr_var = 0.005**2
    rho = math.exp(-13.0 / 20.0)
    # The sample mean and difference are independent sufficient statistics
    # for the corresponding level and contrast parameters below.
    mean_var = (white_var + corr_var * (1 + rho)) / 2
    diff_var = 2 * (white_var + corr_var * (1 - rho))
    covariance = noise_covariance(times)
    contrasts = np.array([[0.5, 0.5], [-1.0, 1.0]])
    np.testing.assert_allclose(
        contrasts @ covariance @ contrasts.T, np.diag([mean_var, diff_var]), atol=1e-19
    )

    prior = np.array([0.010, 0.005])
    jac = np.array([[[1.0, -0.5], [1.0, 0.5]]])
    result = information(jac, times, prior)
    expected_precision = 1 + prior**2 / [mean_var, diff_var]
    np.testing.assert_allclose(
        result.information_matrix, np.diag(expected_precision), atol=1e-14
    )
    np.testing.assert_allclose(result.eigenvalues, expected_precision, rtol=2e-15)
    assert result.eig == pytest.approx(0.5 * np.log(expected_precision).sum())
    print(
        f"AR analytic SDs: mean={1e3 * math.sqrt(mean_var):.6f} mK, "
        f"difference={1e3 * math.sqrt(diff_var):.6f} mK"
    )


@pytest.mark.parametrize(
    ("white", "corr", "tau", "repeated_time"),
    [
        (0.002, 0.005, 20.0, True),
        (0.002, 0.000, 20.0, True),
        (0.002, 0.010, 60.0, True),
        (0.000, 0.005, 20.0, False),
    ],
    ids=["default", "white-only", "long-correlation", "pure-ar"],
)
def test_irregular_innovations_match_dense_oracle(white, corr, tau, repeated_time):
    rng = np.random.default_rng(20261203)
    times = np.r_[0.0, np.cumsum(rng.lognormal(1.0, 2.0, 38))]
    if repeated_time:
        times[16] = times[15]
    times = times[rng.permutation(times.size)]
    jac = rng.normal(0.0, 0.02, (3, times.size, 4))
    prior = np.array([0.8, 0.03, 0.2, 1.5])
    noise = {"white_k": white, "corr_k": corr, "tau_s": tau}

    covariance = np.array(
        [[corr**2 * math.exp(-abs(t - s) / tau) for s in times] for t in times]
    ) + white**2 * np.eye(times.size)
    np.testing.assert_allclose(
        noise_covariance(times, **noise), covariance, atol=1e-19, rtol=2e-15
    )
    scaled = jac * prior
    expected = np.array([j.T @ solve(covariance, j, assume_a="pos") for j in scaled])
    by_channel = channel_information(jac, times, prior, **noise)
    np.testing.assert_allclose(by_channel, expected, atol=1e-11, rtol=1e-11)

    selected = [0, 2]
    precision = np.eye(prior.size) + expected[selected].sum(axis=0)
    inverse = solve(precision, np.eye(prior.size), assume_a="pos")
    result = posterior_from_information(by_channel[selected].sum(axis=0), prior)
    direct = information(jac[selected], times, prior, **noise)
    # QR/SVD and direct Gram diagonalization need not round identically.
    np.testing.assert_allclose(result.posterior, direct.posterior, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(direct.posterior, prior[:, None] * inverse * prior[None, :],
                               rtol=2e-12, atol=1e-16)
    np.testing.assert_allclose(
        result.information_matrix, precision, atol=1e-11, rtol=1e-11
    )
    np.testing.assert_allclose(
        result.posterior_whitened, inverse, atol=1e-12, rtol=1e-11
    )
    np.testing.assert_allclose(
        result.posterior, inverse * np.outer(prior, prior), atol=1e-12
    )
    assert result.eig == pytest.approx(0.5 * np.linalg.slogdet(precision)[1], rel=1e-11)
    np.testing.assert_allclose(
        result.eigenvalues, np.linalg.eigvalsh(precision)[::-1], rtol=1e-11
    )
    vectors = result.eigenvectors
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(prior.size), atol=1e-14)
    np.testing.assert_allclose(
        precision @ vectors, vectors * result.eigenvalues, atol=1e-10
    )
    relative_error = np.max(np.abs(by_channel - expected)) / np.max(np.abs(expected))
    print(
        f"white={white:g}, corr={corr:g}, tau={tau:g}: scaled Fisher error={relative_error:.3e}"
    )


def test_nested_channel_subsets_add_psd_information_with_the_same_prior():
    times = [0.0, 0.7, 17.0, 70.0]
    prior = np.array([0.2, 1.5, 2.0])
    # Each channel has only one informative combination, so the increment
    # is rank one and its smallest eigenvalue sits at the PSD boundary.
    direction = np.array([[1.0, 3.0, -1.0], [1.0, 2.0, 0.0], [2.0, 1.0, 1.0]])
    jac = direction[:, None, :] * np.array([0.5, 0.7, 0.8, 1.0])[None, :, None] * 0.002
    results = [information(jac[:n], times, prior) for n in range(4)]
    minima = []
    for left, right in pairwise(results):
        increment = right.information_matrix - left.information_matrix
        minima.append(np.linalg.eigvalsh(increment)[0])
        assert (
            np.linalg.eigvalsh(left.posterior_whitened - right.posterior_whitened)[0]
            >= -1e-12
        )
        assert right.eig > left.eig
    assert min(minima) >= -1e-12
    print(f"Nested channel Fisher increments: min eigenvalue={min(minima):.3e}")


def test_weak_combination_and_scenario_specific_target_uncertainty():
    # A sensor sees Q - B, where Q is absolute capacity and B an uncertain
    # background. The unequal prior scales set the null direction in z-space.
    prior = np.array([0.02, 0.01])
    sensitivities = np.array([0.1, 0.5, 1.0, 0.7])
    jac = sensitivities[None, :, None] * np.array([1.0, -1.0])
    fit = information(jac, [0.0, 2.0, 21.0, 48.0], prior)
    weak = prior[::-1] / np.linalg.norm(prior)
    assert fit.eigenvalues[-1] == pytest.approx(1.0, abs=1e-14)
    assert abs(fit.eigenvectors[:, -1] @ weak) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(fit.posterior_whitened @ weak, weak, atol=1e-14)

    gradients = [[1.0, -1.0], [1.0, 0.0]]
    std, blocks = target_uncertainty(
        gradients, fit.posterior, {"capacity": [0], "background": [1]}
    )
    # Closed-form rank-one precision update in physical coordinates.
    observation_precision = sensitivities @ solve(
        noise_covariance([0.0, 2.0, 21.0, 48.0]), sensitivities, assume_a="pos"
    )
    net_prior_var = (prior**2).sum()
    threshold = 1 + net_prior_var * observation_precision
    np.testing.assert_allclose(
        std**2,
        [
            net_prior_var / threshold,
            prior[0] ** 2 - prior[0] ** 4 * observation_precision / threshold,
        ],
    )
    np.testing.assert_allclose(sum(blocks.values()), std**2, atol=1e-18)
    assert std[0] < std[1]
    # The inequality is not a property of the API: in the prior this order is reversed.
    assert math.sqrt(net_prior_var) > prior[0]
    print(
        f"Q-B example: weak eigenvalue={fit.eigenvalues[-1]:.6g}, "
        f"SD(net)={std[0]:.6g}, SD(absolute)={std[1]:.6g}"
    )


def test_signed_variance_allocation_with_batched_gradients():
    cov = np.array([[3.0, -1.5, 0.0], [-1.5, 1.0, 0.25], [0.0, 0.25, 2.0]])
    gradients = [[[1.0, 1.0, 0.0]], [[0.0, 2.0, -1.0]]]
    std, blocks = target_uncertainty(
        gradients, cov, {"a": [2, 0], "b": [1], "empty": []}
    )
    np.testing.assert_allclose(std**2, [[1.0], [5.0]])
    np.testing.assert_array_equal(blocks["a"], [[1.5], [1.5]])
    np.testing.assert_array_equal(blocks["b"], [[-0.5], [3.5]])
    np.testing.assert_array_equal(blocks["empty"], [[0.0], [0.0]])
    np.testing.assert_allclose(sum(blocks.values()), std**2)


@pytest.mark.parametrize("blocks", [{"a": [0]}, {"a": [0, 1], "b": [1]}, {"a": [0, 2]}])
def test_variance_blocks_require_a_partition(blocks):
    with pytest.raises(ValueError, match="partition"):
        target_uncertainty([1.0, 2.0], np.eye(2), blocks)


def test_edge_cases_empty_time_singular_noise_and_tiny_pure_ar_gap():
    fit = information(np.empty((2, 0, 2)), [], [0.02, 0.1])
    assert fit.eig == 0
    np.testing.assert_array_equal(fit.eigenvalues, [1.0, 1.0])
    np.testing.assert_allclose(fit.posterior, np.diag(np.array([0.02, 0.1]) ** 2))
    scalar_std, _ = target_uncertainty([1.0, 0.0], fit.posterior, {"all": [0, 1]})
    assert scalar_std == pytest.approx(0.02)
    with pytest.raises(ValueError, match="duplicate times"):
        information(np.zeros((1, 2, 1)), [0.0, 0.0], [1.0], white_k=0.0)

    gap = 1e-14
    var = 2 * math.exp(-gap / 20.0) * math.sinh(gap / 20.0) * 0.005**2
    impulse = channel_information([[[0.0], [1.0]]], [0.0, gap], [1.0], white_k=0.0)
    np.testing.assert_allclose(impulse, [[[1 / var]]], rtol=2e-15)


def test_eig_retains_sub_epsilon_data_information():
    result = posterior_from_information([[1e-20]], [1.0])
    assert result.eigenvalues[0] == 1.0  # H rounds to the prior here.
    assert result.eig == pytest.approx(5e-21, rel=1e-15, abs=0.0)
