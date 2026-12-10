"""Finite discrete synthetic schedule comparison using the public Bayes v2 API."""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/src"))

import jax
import numpy as np
from cvtl_v2.sciml.model import BayesV2Model
from reproduce_ou_event_schedule import gaussian_score
from scipy.special import softmax

GRID = np.array([0.0, 10.0, 20.0, 30.0])
RAW = np.array([0.0, 10.0 + 0.8e-9, 10.0 + 1.2e-9, 30.0])
EVENT = np.array([0.0, 10.0, RAW[2], 30.0])
WINDOW = [[10.0, 30.0]]
G = np.array([0.45, 0.70, 1.05])  # W/K, constant at every contact spline knot
ETA = np.array([0.5, 1.0, 2.0])
SETTINGS = [(0.04, -0.003), (0.07, 0.002)]  # heater W, stage ramp K/s
OBS = [[8.04, 8.01, 8.01], [8.10, 8.07, 8.14]]  # test-only retained sensor readings
THRESHOLDS_W = [
    {"q_c": 0.050, "N": 0.055, "Q2": 0.295},
    {"q_c": 0.052, "N": 0.048, "Q2": 0.288},
]
STAGE_C = 2.0  # J/K
STAGE_B = 0.24  # W


def setup(index, tau):
    power, slope = SETTINGS[index]
    forcing = np.column_stack(
        (8.0 + slope * GRID, np.full(4, 8.0), np.full(4, 8.0), np.full(4, power))
    )
    timestamps = np.repeat(GRID[:, None], 3, axis=1)
    timestamps[:, 0] = RAW
    initial = np.full(4, 8.0)
    theta0 = np.zeros(21)
    # Thermal and assembly scales follow the object SBC pilot.
    theta0[8:12] = np.log([3.5, 1.0, 1.5e-3, 2.0e-3])
    return BayesV2Model(
        GRID,
        forcing,
        [0.12, 0.70, 0.15, 5.0, 0.010, 0.045],
        initial,
        (1, 2, 3),
        WINDOW,
        theta0,
        np.eye(len(theta0)),
        white_sd=0.015,
        corr_sd=0.020,
        tau_s=tau,
        channel_corr=0.0,
        obs_times_s=timestamps,
        knots_k=(4.0, 15.0, 60.0, 300.0),
    )


def design(model):
    mask = np.zeros((4, 3), dtype=bool)
    mask[1:, 0] = True
    event_t, rows, valid = model._obs_event_schedule
    assigned = np.empty_like(RAW)
    np.put(assigned, rows[valid[:, 0], 0], event_t[valid[:, 0]])
    np.testing.assert_array_equal(assigned, EVENT)
    return mask


def covariance(times, white, corr, tau):
    return corr**2 * np.exp(-abs(times[:, None] - times) / tau) + white**2 * np.eye(
        len(times)
    )


def experiment(index, tau):
    m = setup(index, tau)
    mask = design(m)
    y = np.full(mask.shape, np.nan)
    y[mask] = OBS[index]
    rows = []

    @jax.jit
    def evaluate(z):
        return m.forward(z), m.predict(z), m.targets(z), m.log_likelihood(z, y, mask)

    for g, eta in itertools.product(G, ETA):
        z = np.zeros(m.dimension)
        z[4:8] = np.log(g)
        z[-1] = np.log(eta)
        run, all_predictions, object_targets, public = evaluate(z)
        if not bool(run.ok):
            raise ValueError(f"failed forward at G={g}")
        prediction = np.asarray(all_predictions)[mask]
        residual = y[mask] - prediction
        white, corr, tau = map(float, m.noise_params(m.theta(z)))
        k_raw = covariance(RAW[1:], white, corr, tau)
        k_event = covariance(EVENT[1:], white, corr, tau)
        ll_raw = gaussian_score(k_raw, residual)
        ll_event = gaussian_score(k_event, residual)
        public = float(public)
        np.testing.assert_array_equal([white, corr], [0.015 * eta, 0.020 * eta])
        np.testing.assert_allclose(public, ll_raw, rtol=0, atol=1e-10)
        state = np.asarray(run.states_j)
        # Bayes v2 saves four object enthalpies, E_heater, E_background and E_contact.
        obj = state[-1] - state[1]
        stage_dh = STAGE_C * (m.forcing[-1, 0] - m.forcing[1, 0])
        duration = WINDOW[0][1] - WINDOW[0][0]
        heater = SETTINGS[index][0] * duration
        qc = obj[6] / duration
        net = (heater - obj[:4].sum() - stage_dh) / duration
        # Infer the lift required by the *prescribed* stage trajectory and reference background.
        q2 = qc + STAGE_B - stage_dh / duration
        object_closure = (heater + obj[5] - obj[:4].sum() - obj[6]) / duration
        total_closure = net + obj[5] / duration + STAGE_B - q2
        np.testing.assert_allclose(
            [object_closure, total_closure], 0, atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            np.asarray(object_targets)[0],
            [qc, qc - obj[5] / duration],
            atol=1e-12,
            rtol=0,
        )
        rows.append(
            {
                "G_W_K": g,
                "eta": eta,
                "white_sd_K": white,
                "corr_sd_K": corr,
                "prediction_K": prediction.tolist(),
                "residual_K": residual.tolist(),
                "loglik_public": public,
                "loglik_raw": ll_raw,
                "loglik_event": ll_event,
                "targets_W": {"q_c": qc, "N": net, "Q2": q2},
                "object_closure_W": object_closure,
                "total_closure_W": total_closure,
                "delta_H_object_nodes_J": obj[:4].tolist(),
                "E_heater_J": heater,
                "E_background_object_J": obj[5],
                "E_contact_J": obj[6],
                "delta_H_stage_J": stage_dh,
                "E_background_stage_J": STAGE_B * duration,
            }
        )
    return {
        "raw_times_s": RAW[1:].tolist(),
        "event_times_s": EVENT[1:].tolist(),
        "mask": mask.tolist(),
        "retained_observations_K": OBS[index],
        "heater_W": SETTINGS[index][0],
        "stage_ramp_K_s": SETTINGS[index][1],
        "tau_s": tau,
        "hypotheses": rows,
        "base_white_sd_K": m.white_sd,
        "base_corr_sd_K": m.corr_sd,
        "raw_times_by_slot_s": m.obs_times_s.tolist(),
        "retained_channel": [0, 0, 0],
        "stage_C_J_K": STAGE_C,
        "stage_B_W": STAGE_B,
        "target_window_s": WINDOW[0],
    }


def summarize(experiments, weights):
    output = []
    for experiment, thresholds in zip(experiments, THRESHOLDS_W, strict=True):
        targets = {}
        for name, threshold in thresholds.items():
            values = np.asarray(
                [h["targets_W"][name] for h in experiment["hypotheses"]]
            )
            order = np.argsort(values)
            per_law = {}
            for law, w in zip(("public", "event"), weights, strict=True):
                cdf = np.cumsum(w[order])
                per_law[law] = {
                    "mean_W": float(w @ values),
                    "equal_tail_90_W": values[
                        order[np.searchsorted(cdf, [0.05, 0.95])]
                    ].tolist(),
                    "prob_above_threshold": float(w[values > threshold].sum()),
                }
            targets[name] = dict(threshold_W=threshold, **per_law)
        output.append(targets)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    sources = [
        ROOT / "formal/inference/reproduce_ou_event_schedule.py",
        ROOT / "python/src/cvtl_v2/sciml/model.py",
        ROOT / "python/src/cvtl_v2/sciml/physics.py",
        ROOT / "python/src/cvtl_v2/sciml/observation.py",
    ]
    cases = {
        "metadata": {
            "test_only": True,
            "python": platform.python_version(),
            "versions": {
                key: importlib.metadata.version(key)
                for key in ["jax", "jaxlib", "numpy", "scipy", "diffrax"]
            },
            "backend": jax.default_backend(),
            "x64": bool(jax.config.x64_enabled),
            "n_hypotheses": len(G) * len(ETA),
            "exploratory": True,
            "data_definition": "fixed decimal readings selected to exhibit sensitivity; no generating truth or random sampling",
            "target_definition": "same object run plus prescribed stage T2 with fixed synthetic C2 and B2",
            "per_case_denominators": {
                "experiments": 2,
                "retained_slots": 6,
                "omitted_slots": 18,
                "hypothesis_experiment_pairs": 18,
                "failed_forwards": 0,
                "omission_reason": "design masks rows/channels before likelihood evaluation",
            },
            "retained_slots_per_experiment": [3, 3],
            "prior": "independent discrete uniform G and eta, shared across both experiments",
            "experiments_conditionally_independent": True,
            "seeds": [],
            "stage_model": "inferred lift for prescribed T2(t), known constant synthetic stage heat capacity and background",
            "source_sha256": {
                str(src.relative_to(ROOT)): hashlib.sha256(src.read_bytes()).hexdigest()
                for src in sources
            },
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
    }
    for case, tau in [("stress", 0.5e-9), ("control", 20.0)]:
        exps = [experiment(i, tau) for i in range(len(SETTINGS))]
        logs = np.array(
            [
                [[h["loglik_" + law] for h in e["hypotheses"]] for e in exps]
                for law in ["public", "event"]
            ]
        )
        weights = softmax(logs.sum(axis=1), axis=1)
        if not np.all(np.isfinite(weights)) or not np.all(weights > 0):
            raise ValueError("all hypotheses must retain positive finite weight")
        summary = summarize(exps, weights)
        for exp in summary:
            for target in exp.values():
                a, b = target["public"], target["event"]
                if case == "stress":
                    if not (
                        a["prob_above_threshold"] > 0.05 > b["prob_above_threshold"]
                        and a["equal_tail_90_W"][1] - b["equal_tail_90_W"][1] > 0.003
                    ):
                        raise ValueError(
                            "the stress schedule did not change the stated upper endpoint"
                        )
                else:
                    if (
                        a["equal_tail_90_W"] != b["equal_tail_90_W"]
                        or abs(a["prob_above_threshold"] - b["prob_above_threshold"])
                        > 1e-8
                    ):
                        raise ValueError(
                            "the long-tau control exceeds the comparison tolerance"
                        )
        cases[case] = {
            "experiments": exps,
            "weights": {"public": weights[0].tolist(), "event": weights[1].tolist()},
            "total_variation": float(abs(weights[0] - weights[1]).sum() / 2),
            "target_posteriors": summary,
        }
    opt.output.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
