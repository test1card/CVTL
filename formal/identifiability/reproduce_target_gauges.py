"""Numerical cross-check of two target-changing real-arithmetic design symmetries."""

import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np
from cvtl_v2.contracts import prepare_receipt_inputs
from cvtl_v2.sciml import from_journal_and_passport
from cvtl_v2.sciml.physics import _GL8_W

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "holdout"))
from reproduce import synthetic_inputs, write_json


class Observation(NamedTuple):
    states: np.ndarray
    temperatures: np.ndarray
    predictions: np.ndarray
    noise: np.ndarray
    loglik: float
    targets: np.ndarray


def examine(name, path, passport, config, topology):
    j, p, c, receipt = prepare_receipt_inputs(path, passport, config, "target-shifts")
    model, y, mask, meta = from_journal_and_passport(
        j,
        p,
        grid_step_s=30.0,
        window_lengths_s=tuple(c["windows"]["lengths_s"]),
        window_step_s=c["windows"]["step_s"],
        topology=topology,
    )
    names = model.parameter_names
    k = len(model.knots_k)

    def whiten(theta):
        return np.linalg.solve(model.prior_cholesky, theta - model.theta0)

    def observe(theta):
        zz = whiten(theta)
        np.testing.assert_allclose(model.theta(zz), theta, rtol=0, atol=1e-14)
        state = model.forward(zz)
        if not bool(state.ok):
            raise RuntimeError("failed solve")
        if not np.isfinite(model.log_prior(zz)):
            raise ValueError("Non-finite log prior at candidate")
        sample = Observation(
            np.asarray(state.states_j),
            np.asarray(state.temperatures_k),
            np.asarray(model.predict(zz)),
            np.asarray(model.noise_params(model.theta(zz))),
            float(model.log_likelihood(zz, y, mask)),
            np.asarray(model.targets(zz)),
        )

        if not all(np.isfinite(v).all() for v in sample):
            raise ValueError("Nonfinite state, target or likelihood")
        return sample

    def diff(gauge, base, shift, wanted):
        a, b = observe(base), observe(shift)
        delta = b.targets - a.targets
        temp = max(
            np.max(np.abs(b.temperatures - a.temperatures)),
            np.max(np.abs(b.predictions - a.predictions)),
        )
        if (
            temp > 1e-8
            or not np.array_equal(a.noise, b.noise)
            or abs(b.loglik - a.loglik) > 1e-5
        ):
            raise ValueError((gauge, temp, b.loglik - a.loglik))
        np.testing.assert_allclose(
            delta, np.broadcast_to(wanted, delta.shape), rtol=0, atol=1e-8
        )
        return {
            "gauge": gauge,
            "changed_parameters": {
                key: [float(left), float(right)]
                for key, left, right in zip(names, base, shift, strict=True)
                if left != right
            },
            "d_target_W": delta.tolist(),
            "max_abs_temperature_or_mean_K": float(temp),
            "delta_ll": b.loglik - a.loglik,
            "delta_energy_final_J": (b.states[-1, 4:] - a.states[-1, 4:]).tolist(),
            "max_thermal_state_delta_J": float(
                np.max(np.abs(a.states[:, :4] - b.states[:, :4]))
            ),
            "theta_roundtrip": float(
                max(
                    np.max(np.abs(np.asarray(model.theta(whiten(t))) - t))
                    for t in (base, shift)
                )
            ),
        }

    def temp_floor(t):
        return 2 + 0.05 * np.logaddexp(0.0, (t - 2) / 0.05)

    if not meta["has_watt_excitation"] or model.effective_cold_lead_fraction != 0.0:
        raise ValueError("Expected powered design with zero cold-lead heat")
    out = {}
    base = model.theta0.copy()
    base[k : 2 * k] = 0.0
    # Keep both B0 values positive.
    base[names.index("B0_W")] = 0.125
    shift = base.copy()
    T2 = model.forcing[:, 0]
    np.testing.assert_allclose(T2, 12.0, rtol=0.0, atol=1e-13)
    perturb = 0.03125
    # For beta=0 each panel integrates its width times the sum of the eight
    # stored weights. Their exact dyadic sum is reported; the binary64 sum
    # is consistent with the gain 1 W/K to roundoff on these fixtures.
    weight_sum = sum(map(Fraction.from_float, _GL8_W))
    d = float(weight_sum) * (temp_floor(12.0 + perturb) - temp_floor(12.0))
    shift[names.index("delta_T2_K")] += perturb
    shift[names.index("B0_W")] -= d
    out["contact"] = diff("contact", base, shift, [-d, 0.0])
    if name != "step":
        base = model.theta0.copy()
        shift = base.copy()
        intercept = model.forcing[:, 2]
        power = model.forcing[:, 3]
        np.testing.assert_allclose(intercept, 32.0, rtol=0.0, atol=1e-13)
        np.testing.assert_array_equal(power, 5.0)
        perturb = 0.5
        d = np.exp(base[names.index("ln_G_wire")]) * (
            temp_floor(32.0 + perturb) - temp_floor(32.0)
        )
        shift[names.index("delta_T_intercept_K")] += perturb
        scale0 = 0.02 * np.logaddexp(0.0, 1 / 0.02)
        new_scale = scale0 - d / 5.0
        if new_scale <= 0:
            raise ValueError("Requested power scale is outside the range of softplus")
        shift[names.index("delta_P_fraction")] = (
            0.02 * np.log(np.expm1(new_scale / 0.02)) - 1
        )
        out["net"] = diff("net", base, shift, [0.0, -d])
    return {
        "experiment": name,
        "exact_stored_gl8_weight_sum": str(weight_sum),
        "topology": topology,
        "power": model.forcing[:, 3].tolist(),
        "screen": model.forcing[:, 1].tolist(),
        "usable": int(mask.sum()),
        "windows_s": model.windows_s.tolist(),
        "journal_sha256": receipt["journal"]["sha256"],
        **out,
    }


def main():
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        paths, pp, c = synthetic_inputs(td)
        results = [examine("base", paths[0], pp, c, "serial")]
        for name in ("screen", "step"):
            j = json.loads(paths[0].read_text())
            j["run_id"] = "syn-" + name
            for row in j["records"]:
                if row["channel"] == "T_screen_1":
                    row["value"] += row["t_s"] / 18.0
                elif row["channel"] == "Tf_mid" and 40 <= row["t_s"] <= 80:
                    row.update(quality="bad", value=None)
                elif name == "step" and row["channel"] == "U_A":
                    row["value"] = 2.0 if row["t_s"] < 90 else 4.0
            results.append(
                examine(
                    name, write_json(td / (name + ".json"), j), pp, c, "c1_t_branch"
                )
            )
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
