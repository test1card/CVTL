"""Reproduce the response of the OED-1 rankings to one changed column."""

import hashlib
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from cvtl_v2 import oed
from cvtl_v2._oed_stats import (
    channel_factors,
    posterior_from_factors,
    target_uncertainty,
)
from cvtl_v2._oed_thermal import make_forward
from cvtl_v2.run_oed1 import SOLVER, _json, _protocol, _source_hashes

LAYOUTS = ("cu_top+cu_mid", "cu_top+cu_bot", "cu_mid+cu_bot")
COLUMN = oed.PARAMETERS.index("dT_screen_K")
OBS_TIMES = oed.TIMES_S[oed.OBS_IDX]
PRIOR = np.asarray(oed.PRIOR_SD)
OUTER_STEP = 0.02


def posterior_scores(obs, grad, delta_obs, delta_grad, bands):
    j = COLUMN
    dy = np.zeros_like(obs)
    dy[..., j] = delta_obs
    dq = np.zeros_like(grad)
    dq[..., j] = delta_grad
    settings = oed.NOISE["ar1"]
    base_factors = channel_factors(obs, OBS_TIMES, PRIOR, **settings)
    changed_factors = channel_factors(obs + dy, OBS_TIMES, PRIOR, **settings)
    delta_factors = channel_factors(
        delta_obs[..., None], OBS_TIMES, PRIOR[j : j + 1], **settings
    )
    scores, eigs, envelopes = [], [], []
    for layout in LAYOUTS:
        rows = [oed.OBSERVATIONS.index(name) for name in oed.LAYOUTS[layout]]
        base = posterior_from_factors(base_factors[rows], PRIOR)
        changed = posterior_from_factors(changed_factors[rows], PRIOR)
        s, _ = target_uncertainty(grad, base.posterior, oed.BLOCKS)
        t, _ = target_uncertainty(grad + dq, changed.posterior, oed.BLOCKS)
        c = np.sqrt(base.posterior_whitened[j, j])
        relative = np.linalg.norm(delta_factors[rows]) * c
        absolute = np.abs(delta_grad) * PRIOR[j] * c
        if relative >= 1:
            raise ValueError(
                f"column perturbation exceeds the norm comparison for {layout}"
            )
        lo = np.maximum(0, (s - absolute) / (1 + relative))
        hi = (s + absolute) / (1 - relative)
        violation = np.maximum(lo - t, t - hi).max()
        envelopes.append([relative, absolute.max(), violation])
        eigs.append([base.eig, changed.eig])
        scores.append(
            [
                [1000 * np.median(metric[bands == band], axis=0) for band in oed.BANDS]
                for metric in (s, t, lo, hi)
            ]
        )
    return scores, eigs, envelopes


def differences(left, right):
    """Matched subtraction, preserving the interval by cross-subtracting ends."""
    a, b, low, high = np.moveaxis(left, -3, 0)
    c, d, lower, upper = np.moveaxis(right, -3, 0)
    return np.stack((c - a, d - b, lower - high, upper - low), axis=-3)


def report_gaps(gaps):
    base, changed, lower, upper = np.moveaxis(gaps, -3, 0)
    flip = np.sign(base) != np.sign(changed)
    return {
        "count": base.size,
        "sign_changes": int(flip.sum()),
        "max_gap_change_mW": float(np.max(np.abs(changed - base))),
        "max_flipped_gap_mW": float(
            np.max(np.maximum(np.abs(base[flip]), np.abs(changed[flip])), initial=0)
        ),
        "min_base_gap_mW": float(np.min(np.abs(base))),
        "sign_resolved_by_column_envelope": int(((lower > 0) | (upper < 0)).sum()),
    }


def changed_rows(gaps, dimensions):
    base, changed = np.moveaxis(gaps[..., :2, :, :], -3, 0)
    return [
        [list(labels)[i] for labels, i in zip(dimensions, location, strict=True)]
        for location in np.argwhere(np.sign(base) != np.sign(changed))
    ]


def run():
    cases = tuple(oed.assemblies())
    forward = make_forward(oed.TIMES_S, oed.JUMPS_S, **SOLVER)

    def model(theta, assembly, forcing):
        prediction, result = oed.design_outputs(forward, theta, assembly, forcing)
        return prediction, result.ok

    differentiate = jax.jit(jax.jacfwd(model, has_aux=True))
    predict = jax.jit(model)
    scores, eigs, envelopes, deltas = [], [], [], []
    for case, speed, excitation in product(cases, oed.SPEEDS, oed.EXCITATIONS):
        theta, nodes, forcing = map(
            jnp.asarray, (case.center, case.nodes, oed.forcing_for(speed, excitation))
        )
        (obs, grad), valid = jax.device_get(differentiate(theta, nodes, forcing))
        if not valid or not (np.isfinite(obs).all() and np.isfinite(grad).all()):
            raise ValueError(f"invalid baseline: {case.name}, {speed}, {excitation}")
        step = jnp.zeros_like(theta).at[COLUMN].set(OUTER_STEP)
        displaced = []
        for offset in (1, -1, 0.5, -0.5):
            output, valid = jax.device_get(
                predict(theta + offset * step, nodes, forcing)
            )
            if not valid or not all(np.isfinite(x).all() for x in output):
                raise ValueError(
                    f"invalid displaced solve: {case.name}, {speed}, {excitation}"
                )
            displaced.append(output)
        delta_obs, delta_grad = [
            (8 * (half_plus - half_minus) - (plus - minus)) / (6 * OUTER_STEP)
            - derivative[..., COLUMN]
            for (plus, minus, half_plus, half_minus), derivative in zip(
                zip(*displaced, strict=True), (obs, grad), strict=True
            )
        ]
        bands = oed.window_bands(np.asarray(forcing[:, 0]))
        score, eig, envelope = posterior_scores(obs, grad, delta_obs, delta_grad, bands)
        scores.append(score)
        eigs.append(eig)
        envelopes.extend(envelope)
        deltas.append([np.max(np.abs(delta_obs)), np.max(np.abs(delta_grad))])

    # Geometry, contrast, speed, excitation, layout, score or edge, band, target.
    prefix = (
        len(oed.GEOMETRIES),
        len(oed.CONTRASTS),
        len(oed.SPEEDS),
        len(oed.EXCITATIONS),
    )
    scores = np.asarray(scores).reshape(*prefix, len(LAYOUTS), 4, len(oed.BANDS), 2)
    eigs = np.asarray(eigs).reshape(*prefix, len(LAYOUTS), 2)
    geometry = np.median(scores, axis=(1, 2, 3))
    selected_pairs = differences(geometry[:, 0], geometry[:, 1])
    raw_pairs = differences(scores[..., 0, :, :, :], scores[..., 1, :, :, :])
    heating = differences(scores[:, :, :, 0, 1], scores[:, :, :, 1, 1])
    heating_median = np.median(heating, axis=(0, 1, 2))
    heating_unresolved = [
        {
            "band_K": oed.BANDS[i],
            "target": ("qc_minus_background", "qc")[k],
            "interval_mW": heating_median[2:, i, k].tolist(),
        }
        for i, k in np.argwhere((heating_median[2] <= 0) & (heating_median[3] >= 0))
    ]
    eig_gap = eigs[..., 1, :] - eigs[..., 0, :]
    winners = geometry[:, :, :2].argmin(axis=1)
    maxima = np.max(envelopes, axis=0)
    dimensions = (oed.GEOMETRIES, oed.CONTRASTS, oed.SPEEDS)
    outcomes = (oed.BANDS, ("qc_minus_background", "qc"))
    return {
        "scenarios": len(deltas),
        "noise": "ar1",
        "external": "none",
        "layouts": LAYOUTS,
        "outer_step_K": OUTER_STEP,
        "raw_pairs": report_gaps(raw_pairs),
        "raw_pairs_changed_rows": changed_rows(
            raw_pairs, (*dimensions, oed.EXCITATIONS, *outcomes)
        ),
        "geometry_median_pairs": report_gaps(selected_pairs),
        "geometry_winner_changes": int(
            np.count_nonzero(winners[:, 0] != winners[:, 1])
        ),
        "raw_heating": report_gaps(heating),
        "raw_heating_changed_rows": changed_rows(heating, (*dimensions, *outcomes)),
        "median_paired_heating": report_gaps(heating_median),
        "median_heating_unresolved": heating_unresolved,
        "eig_pair_sign_changes": int(
            (np.sign(eig_gap[..., 0]) != np.sign(eig_gap[..., 1])).sum()
        ),
        "eig_min_base_pair_gap_nats": float(np.min(np.abs(eig_gap[..., 0]))),
        "eig_max_pair_gap_change_nats": float(
            np.max(np.abs(np.diff(eig_gap, axis=-1)))
        ),
        "observation_and_target_column_max_abs": np.max(deltas, axis=0).tolist(),
        "max_relative_augmented_design_change": float(maxima[0]),
        "max_target_gradient_change_in_dual_bound_W": float(maxima[1]),
        "max_observed_envelope_violation_W": float(max(0, maxima[2])),
        "versions": {p: version(p) for p in ("jax", "diffrax", "numpy")},
        "protocol_sha256": hashlib.sha256(_json(_protocol(cases))).hexdigest(),
        "source_sha256": _source_hashes(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
