"""Linearized Gaussian design statistics for independent temperature channels."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class InformationResult:
    """Posterior statistics; eigenpairs of H in prior-standardized coordinates.

    Eigenvalues are descending and eigenvectors are columns. ``eig`` is in
    nats, ``posterior`` is in physical parameter coordinates, and
    ``information_matrix`` is H (including the unit prior).
    """

    eig: float
    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.float64]
    posterior: NDArray[np.float64]
    posterior_whitened: NDArray[np.float64]
    information_matrix: NDArray[np.float64]


def _noise_inputs(times_s, white_k, corr_k, tau_s):
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("times_s must be a finite vector")
    noise = np.asarray([white_k, corr_k, tau_s], dtype=float)
    if noise.shape != (3,) or not np.isfinite(noise).all():
        raise ValueError("noise scales and tau_s must be finite scalars")
    white_k, corr_k, tau_s = map(float, noise)
    if white_k < 0 or corr_k < 0 or (white_k == corr_k == 0) or tau_s <= 0:
        raise ValueError("noise SDs must be nonnegative with positive sum and tau_s")
    return times, white_k**2, corr_k**2, tau_s


def _prior(prior_sd):
    sd = np.asarray(prior_sd, dtype=float)
    if sd.ndim != 1 or not sd.size or not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ValueError("prior_sd must be a nonempty vector of finite positive SDs")
    return sd


def noise_covariance(times_s, white_k=0.002, corr_k=0.005, tau_s=20.0):
    """Return the dense per-channel covariance in K², in input sample order.

    The covariance is white variance on the diagonal plus stationary AR(1)
    variance times exp(-|t_i - t_j| / tau_s). With only correlated noise,
    duplicate times yield a singular covariance.
    """
    times, white_var, corr_var, tau = _noise_inputs(times_s, white_k, corr_k, tau_s)
    if corr_var == 0:
        return white_var * np.eye(times.size)
    cov = corr_var * np.exp(-np.abs(times[:, None] - times) / tau)
    cov[np.diag_indices(times.size)] += white_var
    return cov


def _whitened_channels(
    jacobians, times_s, prior_sd, *, white_k=0.002, corr_k=0.005, tau_s=20.0
):
    """Scale (channel, time, parameter) by the prior and whiten via AR innovations."""
    times, white_var, corr_var, tau = _noise_inputs(times_s, white_k, corr_k, tau_s)
    sd = _prior(prior_sd)
    jac = np.asarray(jacobians, dtype=float)
    if jac.ndim != 3 or jac.shape[1:] != (times.size, sd.size):
        raise ValueError("jacobians must have shape (channel, time, parameter)")
    if not np.isfinite(jac).all():
        raise ValueError("jacobians must be finite")

    # Time-major so all right-hand sides at a given instant are contiguous.
    if corr_var == 0:
        whitened = np.ascontiguousarray(jac.transpose(1, 0, 2)) * (
            sd / np.sqrt(white_var)
        )
    else:
        order = np.argsort(times, kind="stable")
        gaps = np.diff(times[order])
        if white_var == 0 and np.any(gaps == 0):
            raise ValueError(
                "duplicate times require nonzero white noise for whitening"
            )
        whitened = jac.transpose(1, 0, 2)[order] * sd
        decay = -gaps / tau
        rho = np.exp(decay)
        process_var = -corr_var * np.expm1(2 * decay)

        # The latent correlated component is scalar. Its predicted variance
        # and gain are shared by all RHS; the state estimates are independent.
        predicted_var = corr_var
        predicted_mean = np.zeros((jac.shape[0], sd.size))
        for i, sample in enumerate(whitened):
            innovation = sample - predicted_mean
            innovation_var = predicted_var + white_var
            if i < rho.size:
                gain = predicted_var / innovation_var
                white_fraction = white_var / innovation_var
                predicted_mean = rho[i] * (
                    white_fraction * predicted_mean + gain * sample
                )
                filtered_var = predicted_var * white_fraction
                predicted_var = rho[i] ** 2 * filtered_var + process_var[i]
            sample[:] = innovation / np.sqrt(innovation_var)

    return whitened.transpose(1, 0, 2)


def channel_information(jacobians, times_s, prior_sd, **noise):
    """Data-only information matrices, one per independent channel."""
    by_channel = _whitened_channels(jacobians, times_s, prior_sd, **noise)
    return by_channel.swapaxes(1, 2) @ by_channel


def channel_factors(jacobians, times_s, prior_sd, **noise):
    """Reduced QR row factors; stack selected channels without squaring conditioning."""
    return np.linalg.qr(_whitened_channels(jacobians, times_s, prior_sd, **noise), mode="r")


def _posterior(data_values, vectors, data, sd):
    values = 1.0 + data_values
    factors = vectors / np.sqrt(values)
    whitened_cov = factors @ factors.T
    physical_factors = sd[:, None] * factors
    return InformationResult(
        eig=float(0.5 * np.log1p(data_values).sum()), eigenvalues=values,
        eigenvectors=vectors, posterior=physical_factors @ physical_factors.T,
        posterior_whitened=whitened_cov, information_matrix=data + np.eye(sd.size),
    )


def posterior_from_factors(factors, prior_sd):
    """Stable spectral update of H = I + RᵀR, even with nearly redundant channels."""
    sd = _prior(prior_sd)
    r = np.asarray(factors, dtype=float)
    if r.ndim != 3 or r.shape[2] != sd.size or not np.isfinite(r).all():
        raise ValueError("factors must be (channel, row, parameter) and finite")
    r = r.reshape(-1, sd.size)
    if len(r) < sd.size:
        r = np.pad(r, ((0, sd.size - len(r)), (0, 0)))
    _, s, vt = np.linalg.svd(r, full_matrices=False)
    return _posterior(s**2, vt.T, r.T @ r, sd)


def posterior_from_information(matrix, prior_sd):
    """Add the unit prior once to a SUM of prior-whitened channel matrices."""
    sd = _prior(prior_sd)
    data = np.asarray(matrix, dtype=float)
    if data.shape != (sd.size, sd.size) or not np.isfinite(data).all():
        raise ValueError("matrix must be a finite square data-information matrix")
    if not np.allclose(data, data.T, rtol=1e-12, atol=1e-14):
        raise ValueError("matrix must be symmetric")
    data = (data + data.T) * 0.5

    # H = I + data has the same eigenvectors. Diagonalizing data lets log1p
    # retain information from modes whose eigenvalues would round to 1 in H.
    data_values, vectors = np.linalg.eigh(data)
    tol = np.finfo(float).eps * sd.size * max(1.0, data_values[-1])
    if data_values[0] < -tol:
        raise ValueError("matrix must be positive semidefinite")
    data_values = np.maximum(data_values[::-1], 0.0)
    vectors = vectors[:, ::-1]
    return _posterior(data_values, vectors, data, sd)


def information(
    jacobians, times_s, prior_sd, *, white_k=0.002, corr_k=0.005, tau_s=20.0
):
    """Return information and posterior statistics for all given channels."""
    by_channel = channel_factors(
        jacobians, times_s, prior_sd, white_k=white_k, corr_k=corr_k, tau_s=tau_s
    )
    return posterior_from_factors(by_channel, prior_sd)


def target_uncertainty(
    gradients: ArrayLike, posterior: ArrayLike, blocks: Mapping[str, Sequence[int]]
) -> tuple[
    NDArray[np.float64] | np.float64, dict[str, NDArray[np.float64] | np.float64]
]:
    """Return delta-method SDs and signed contributions in target units squared.

    Gradients are in physical coordinates, with shape (..., parameter).
    ``blocks`` must partition the parameter indices. A block gets its own
    within-block variance plus one copy of its covariance with each other
    block (half of each cross term in the total). Contributions can be
    negative, and sum to the target variance up to floating-point roundoff.
    """
    grad = np.asarray(gradients, dtype=float)
    cov = np.asarray(posterior, dtype=float)
    if grad.ndim == 0 or cov.shape != (grad.shape[-1], grad.shape[-1]):
        raise ValueError(
            "posterior must be square and match the last gradient dimension"
        )
    if not np.isfinite(grad).all() or not np.isfinite(cov).all():
        raise ValueError("gradients and posterior must be finite")
    if not np.allclose(cov, cov.T, rtol=1e-12, atol=1e-14):
        raise ValueError("posterior must be symmetric")

    terms = grad * (grad @ cov)
    block_indices = {}
    for name, indices in blocks.items():
        idx = np.asarray(indices)
        if idx.ndim != 1 or (idx.size and idx.dtype.kind not in "iu"):
            raise ValueError("block indices must be one-dimensional integer sequences")
        block_indices[name] = idx
    if sorted(i for idx in block_indices.values() for i in idx.tolist()) != list(
        range(grad.shape[-1])
    ):
        raise ValueError("blocks must partition all parameter indices")
    contributions = {
        name: terms[..., idx.astype(np.intp)].sum(axis=-1)
        for name, idx in block_indices.items()
    }

    variance = terms.sum(axis=-1)
    if np.any(variance < 0):
        abs_grad = np.abs(grad)
        bound = (abs_grad * (abs_grad @ np.abs(cov))).sum(axis=-1)
        tol = np.finfo(float).eps * grad.shape[-1] * bound
        if np.any(variance < -tol):
            raise ValueError("posterior implies a negative target variance")
    return np.sqrt(np.maximum(variance, 0.0)), contributions
