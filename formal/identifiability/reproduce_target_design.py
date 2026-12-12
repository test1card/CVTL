"""Finite two-direction probes on synthetic designs for the four-node SciML estimator."""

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

CONTACT_OFFSET_K = 0.03125
INTERCEPT_OFFSET_K = 0.5
REFERENCE_POWER_W = 5.0
STAGE_FLOOR_K = 2.0
STAGE_WIDTH_K = 0.05
POWER_WIDTH = 0.02


def design(template, name, stage_k, power_w):
    journal = json.loads(template.read_text(encoding="utf-8"))
    journal["run_id"] = "syn-" + name
    for row in journal["records"]:
        after_step = name == "within" and row["t_s"] >= 90.0
        channel = row["channel"]
        if channel == "T2":
            row["value"] = 12.0 if after_step else stage_k
        elif channel == "U_A":
            # The fixture has a 1 A constant current.
            row["value"] = REFERENCE_POWER_W if after_step else power_w
        elif channel == "Tf_mid" and name != "reference" and 40 <= row["t_s"] <= 80:
            row.update(quality="bad", value=None)
        elif channel in ("Tf_hot", "Tf_mid", "Tf_tail"):
            row["value"] += max(3.0, stage_k) - 12.0
    return journal


def whiten(columns, model, mask, noise):
    """Fixed-mask Gaussian marginal for the synchronous observed slots in these fixtures."""
    rows, sensors = np.nonzero(mask)
    times = model.obs_times_s[rows, sensors]
    dt = np.abs(times[:, None] - times)
    white, corr, tau = noise
    gamma = np.where(sensors[:, None] == sensors, 1.0, model.channel_corr)
    cov = gamma * (corr**2 * np.exp(-dt / tau) + white**2 * (dt == 0))
    return np.linalg.solve(np.linalg.cholesky(cov), columns)


def probe(path, passport, config):
    j, p, c, receipt = prepare_receipt_inputs(path, passport, config, "design-contrast")
    model, _, mask, meta = from_journal_and_passport(
        j,
        p,
        grid_step_s=30.0,
        window_lengths_s=tuple(c["windows"]["lengths_s"]),
        window_step_s=c["windows"]["step_s"],
        topology="c1_t_branch",
    )
    if not meta["has_watt_excitation"] or model.effective_cold_lead_fraction != 0.0:
        raise ValueError("Expected powered design with zero cold-lead heat")
    np.testing.assert_array_equal(model.forcing[:, 2], 32.0)
    names = model.parameter_names
    k = len(model.knots_k)
    baseline = model.theta0.copy()
    baseline[k : 2 * k] = 0.0  # constant G_c = 1 W/K
    baseline[names.index("B0_W")] = 0.125

    def observe(theta):
        z = np.linalg.solve(model.prior_cholesky, theta - model.theta0)
        np.testing.assert_array_equal(model.theta(z), theta)
        if not bool(model.forward(z).ok):
            raise ValueError(f"Unsuccessful solve: {model.diagnose_forward(z)}")
        pred = np.asarray(model.predict(z))[mask]
        noise = np.asarray(model.noise_params(theta))
        if not (np.isfinite(pred).all() and np.isfinite(noise).all()):
            raise ValueError("Nonfinite prediction or noise parameter")
        return pred, noise

    contact = baseline.copy()
    contact[names.index("B0_W")] -= CONTACT_OFFSET_K  # 1 W/K
    contact[names.index("delta_T2_K")] += CONTACT_OFFSET_K
    wire = baseline.copy()
    wire[names.index("delta_T_intercept_K")] += INTERCEPT_OFFSET_K
    wire_change = np.exp(baseline[names.index("ln_G_wire")]) * INTERCEPT_OFFSET_K
    raw_scale = POWER_WIDTH * np.logaddexp(0.0, 1 / POWER_WIDTH)
    new_scale = raw_scale - wire_change / REFERENCE_POWER_W
    wire[names.index("delta_P_fraction")] = (
        POWER_WIDTH * np.log(np.expm1(new_scale / POWER_WIDTH)) - 1
    )
    ref, noise = observe(baseline)
    delta = []
    for theta in (contact, wire):
        pred, shifted_noise = observe(theta)
        np.testing.assert_array_equal(shifted_noise, noise)
        delta.append(pred - ref)
    columns = np.column_stack(delta)
    whitened = whiten(columns, model, mask, noise)
    # Stable nominal rate residual for the ideal normalized constant-contact
    # rule. The warm-side form avoids subtracting two almost-linear softplus
    # values; this reference is independent of the rounded solver predictions.
    x = (model.forcing[:, 0] - STAGE_FLOOR_K) / STAGE_WIDTH_K
    contact_residual = STAGE_WIDTH_K * (
        np.log1p(np.exp(-x - CONTACT_OFFSET_K / STAGE_WIDTH_K)) - np.log1p(np.exp(-x))
    )
    return {
        "journal_sha256": receipt["journal"]["sha256"],
        "nominal_energy_J": meta["exact_energy_total_J"],
        "grid_s": model.times_s.tolist(),
        "adapter_T2_K": model.forcing[:, 0].tolist(),
        "adapter_power_W": model.forcing[:, 3].tolist(),
        "usable_per_sensor": mask.sum(axis=0).tolist(),
        "raw_wire_power_fraction": float(wire[names.index("delta_P_fraction")]),
        "ideal_contact_rhs_residual_W": contact_residual.tolist(),
        "nominal_heater_rhs_residual_W": (
            wire_change * (1 - model.forcing[:, 3] / REFERENCE_POWER_W)
        ).tolist(),
        "max_retained_mean_change_K": np.max(np.abs(columns), axis=0).tolist(),
        "mahalanobis_displacements": np.linalg.norm(whitened, axis=0).tolist(),
        "singular_values_of_two_finite_displacements": np.linalg.svd(
            whitened, compute_uv=False
        ).tolist(),
    }, whitened


def main():
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    with tempfile.TemporaryDirectory(prefix="cvtl-target-design-") as tmp:
        base = Path(tmp)
        paths, passport, config = synthetic_inputs(base)
        reports = {}
        reference = None
        for name, stage, power in (
            ("reference", 12.0, 5.0),
            ("ordinary", 8.0, 2.0),
            ("edge25", 2.5, 2.0),
            ("edge205", 2.05, 2.0),
            ("within", 2.05, 2.0),
        ):
            journal = design(paths[0], name, stage, power)
            report, columns = probe(
                write_json(base / (name + ".json"), journal), passport, config
            )
            reports[name] = report
            if reference is None:
                reference = columns
            else:
                report["with_reference_singular_values_if_runs_independent"] = (
                    np.linalg.svd(
                        np.vstack((reference, columns)), compute_uv=False
                    ).tolist()
                )
        ordinary = reports["ordinary"]["mahalanobis_displacements"]
        edge = reports["edge205"]["mahalanobis_displacements"]
        within = reports["within"]
        if not (
            ordinary[0] < 1e-8
            and edge[0] > 0.1
            and ordinary[1] > 0.05
            and min(within["singular_values_of_two_finite_displacements"]) > 0.01
        ):
            raise ValueError(
                "Expected contrasting finite displacements in these fixed designs"
            )
        if not (
            {2.0, 5.0} == set(within["adapter_power_W"])
            and min(within["adapter_T2_K"]) < 2.1
            and max(within["adapter_T2_K"]) == 12.0
        ):
            raise ValueError("Within-run input contrast was lost in the adapter")
        print(
            json.dumps(
                {"displacement_column_order": ["contact", "wire"], "designs": reports},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
