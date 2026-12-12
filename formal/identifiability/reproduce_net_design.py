"""Synthetic three-start mass contrast, CPU solver and rational interval Euler."""

import hashlib
import json
import os
import sys
from fractions import Fraction as F
from pathlib import Path

from contact_slope_enclosure import Box, check, interval

STEP = F(1, 2**18)
h = F(1, 256)
powers = (F(15, 8), F(2), F(9, 4))
cs = (F(3, 2), F(7, 4), F(2))
ramps = (-F(1, 2), -F(3, 4), -F(1))
weights = (1, -2, 1)
SOURCE_HASHES = {
    "materials.py": "851e27c9ee93599942fc9a22d9fcac80f60ab1c19c22927eaf68a57508173406",
    "thermal.py": "7efbd19abe4f5e7498b2079c5ef197edaad93564205b5eccefa462fdd8bd5a2e",
    "ude.py": "3503418b779ebb9e34ad15e80efe9ee1b80bc88f34abfa8548b243d833aa825b",
}


def enclosure(c, p, ramp):
    # X=O²-O0², Y=S²-64. Zero static and lag outputs; the internal z
    # state is decoupled. Exactly q=G*(O²-S²)/16 with G=1.
    X = Y = interval(0)
    for k in range(int(h / STEP)):
        margin = 4 * STEP
        xx, yy = [s + Box(-margin, margin) for s in (X, Y)]
        t = Box(k * STEP, (k + 1) * STEP)
        check(
            16 < 64 + 16 * c + xx.lo
            and 64 + 16 * c + xx.hi < 256
            and 16 < 64 + yy.lo
            and 64 + yy.hi < 256,
            "material support",
        )
        q = c + (xx - yy) / 16
        dx = 2 * (p + F(1, 4) - q)
        dy = 2 * (q + F(1, 8) - (1 + (ramp * t + yy) / 16))
        check(max(dx.mag(), dy.mag()) * STEP < margin, "first-exit condition")
        X, Y = (X + STEP * dx).outward(), (Y + STEP * dy).outward()
    x = X / (2 * h)
    return x, p + F(1, 4) - x, Y / (2 * h)


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    source = Path(__file__).resolve().parents[2] / "python/src/cvtl_v2"
    for name, sha in SOURCE_HASHES.items():
        check(
            hashlib.sha256((source / name).read_bytes()).hexdigest() == sha,
            f"source changed: {name}",
        )
    sys.path.insert(0, str(source.parent))
    import jax
    import jax.numpy as jnp
    import numpy as np
    from cvtl_v2.materials import from_passport
    from cvtl_v2.thermal import COUPLED_STAGE2, Model, Signal
    from cvtl_v2.ude import UdeCoupledModel, UdeExperiment, solve_ude

    check(jax.default_backend() == "cpu", "CPU backend")
    knots = [4.0, 9.0, 10.0, 11.0, 16.0]
    mat = from_passport({"kind": "cp_table", "T_K": knots, "cp_J_kg_K": knots})
    rows = []
    real_x, real_z, real_head = [], [], []
    for c, pheat, ramp in zip(cs, powers, ramps, strict=True):
        model = Model(
            materials=(mat,),
            mass_fractions=(1,),
            links=(),
            heater_w=Signal((0.0, 1.0), (float(pheat), float(pheat)), previous=True),
            mode=COUPLED_STAGE2,
            contact_shape=lambda avg: avg / 8,
            stage2_material=mat,
            stage2_mass_kg=1.0,
            stage2_background_w=1 / 8,
            stage1_k=Signal((0.0, 1.0), (64.0, float(64 + ramp))),
            cooling_w=lambda t1, t2: (t1 - 48 + t2**2 - 64) / 16,
        )
        ude = UdeCoupledModel(
            model,
            family="linear_lag",
            static_features=lambda t1, t2: jnp.stack([(t1 - 48 + t2**2 - 64) / 16]),
        )
        initial = np.sqrt([64 + 16 * float(c), 64.0])
        params = [1.0, 1.0, 1.0, 0.25]
        exp = UdeExperiment(
            ude,
            initial,
            np.array([0.0, float(h)]),
            params,
            rtol=1e-11,
            atol=1e-13,
            dt0=1 / 1024,
            max_steps=512,
        )
        run = solve_ude(exp, params, [0.0], [0.0], np.log([90.0]))
        temps = np.asarray(run.temperatures_k)
        check(
            np.array_equal(temps[0], initial), "returned initial temperatures changed"
        )
        c_binary = (F(float(temps[0, 0])) ** 2 - 64) / 16
        # Exact material enthalpy applied to the two binary64 output temperatures.
        x = (F(float(temps[1, 0])) ** 2 - F(float(temps[0, 0])) ** 2) / (2 * h)
        eq = np.asarray(run.states)[:, model.n_state + 2]
        z = (F(float(eq[1])) - F(float(eq[0]))) / h
        bx, bz, head = enclosure(c_binary, pheat, ramp)
        nominal_x, nominal_z, _ = enclosure(c, pheat, ramp)
        stage_rate = (F(float(temps[1, 1])) ** 2 - F(float(temps[0, 1])) ** 2) / (2 * h)
        net = pheat - x - stage_rate
        r0 = pheat + F(1, 4) - c
        d, e = bx.distance(r0), bx.distance(x)
        check(
            max(d, nominal_x.distance(r0)) <= F(1, 128)
            and max(e, nominal_x.distance(x)) <= F(1, 256),
            "window or computed x error outside design assumptions",
        )
        real_x.append(bx)
        real_z.append(bz)
        real_head.append(head)
        rows.append(
            {
                "zHat_K": c,
                "heater_W": pheat,
                "xHat_W_kg": x,
                "cpu_z_K": z,
                "start_c_error_K": abs(c_binary - c),
                "window_drift_bound_W_kg": d,
                "x_error_bound_W_kg": e,
                "z_error_bound_K": bz.distance(z),
                "zHat_error_bound_K": bz.distance(c),
                "ideal_start_drift_bound_W_kg": nominal_x.distance(r0),
                "ideal_start_x_error_bound_W_kg": nominal_x.distance(x),
                "ideal_start_z_error_bound_K": nominal_z.distance(z),
                "head_storage_W": stage_rate,
                "head_storage_error_bound_W": head.distance(stage_rate),
                "net_at_known_mass_W": net,
                "net_at_known_mass_error_bound_W": (pheat - bx - head).distance(net),
            }
        )

    def contrast(v):
        return sum(w * a for w, a in zip(weights, v, strict=True))

    x_box, z_box = contrast(real_x), contrast(real_z)
    measured = contrast(row["xHat_W_kg"] for row in rows)
    check(z_box.lo > 0, "positive true window contact contrast")
    check(x_box.lo >= F(11, 160) and measured >= F(17, 320), "design contrast")
    check(contrast(cs) == 0, "fixed contact proxy must cancel")
    m_max, g_max = F(5, 4), F(33, 32)
    mass = contrast(powers) / measured
    dm = (
        sum(
            abs(weight)
            * (m_max * row["x_error_bound_W_kg"] + g_max * row["zHat_error_bound_K"])
            for weight, row in zip(weights, rows, strict=True)
        )
        / measured
    )
    check(abs(mass - 1) <= dm, "mass estimate outside certified error")
    for row, bx, head in zip(rows, real_x, real_head, strict=True):
        x = row["xHat_W_kg"]
        net_estimate = row["heater_W"] - row["head_storage_W"] - mass * x
        bound = (
            row["head_storage_error_bound_W"]
            + abs(x) * dm
            + m_max * row["x_error_bound_W_kg"]
        )
        check(
            (row["heater_W"] - head - bx).distance(net_estimate) <= bound,
            "net estimate outside certified error",
        )
        row["net_at_estimated_mass_W"] = net_estimate
        row["net_estimator_bound_W"] = bound
    print(
        json.dumps(
            {
                "test_only": True,
                "jax": jax.__version__,
                "h": str(h),
                "interval_step": str(STEP),
                "rows": rows,
                "source_sha256": SOURCE_HASHES,
                "x_contrast_W_kg": measured,
                "z_contrast_K": contrast(row["cpu_z_K"] for row in rows),
                "true_x_contrast_W_kg": list(x_box),
                "true_z_contrast_K": list(z_box),
                "mass_estimate_kg": mass,
                "mass_error_bound_kg": dm,
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
