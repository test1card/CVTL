"""Exact-input and a posteriori output bounds for the published matched-start fixture."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

from contact_slope_enclosure import CHECKPOINTS, STEP, stage_enclosures

ENDPOINT_CAP = F(1, 2**20)
GAIN_CAP = F(1, 32)
FEATURE_CAP = F(1, 2**40)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fixture_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gain_from_temperatures(a0, a1, b0, b1, h, contrast):
    return 8 * ((b1 - b0) / h - (a1 - a0) / h) / contrast


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    root = next(
        p
        for p in Path(__file__).resolve().parents
        if (p / "python/src/cvtl_v2").is_dir()
    )
    sys.path.insert(0, str(root / "python/src"))
    import numpy as np
    from cvtl_v2 import ude

    paths = root / "formal/identifiability"
    driver = paths / "reproduce_coupled_contact_contrast.py"
    pinned = {
        "formal/identifiability/reproduce_coupled_contact_contrast.py": "09f0086261891beac340e4a59646bf92fa7e7c9b54b9db4c832f91f2780b0ce0",
        "python/src/cvtl_v2/materials.py": "851e27c9ee93599942fc9a22d9fcac80f60ab1c19c22927eaf68a57508173406",
        "python/src/cvtl_v2/thermal.py": "7efbd19abe4f5e7498b2079c5ef197edaad93564205b5eccefa462fdd8bd5a2e",
        "python/src/cvtl_v2/ude.py": "3503418b779ebb9e34ad15e80efe9ee1b80bc88f34abfa8548b243d833aa825b",
    }
    for path, digest in pinned.items():
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == digest,
            f"{path} changed; recheck source transcription before reporting a bound",
        )
    hashes = {
        **pinned,
        "formal/identifiability/contact_duration_grid.py": hashlib.sha256(
            (paths / "contact_duration_grid.py").read_bytes()
        ).hexdigest(),
        "formal/identifiability/contact_slope_enclosure.py": hashlib.sha256(
            (paths / "contact_slope_enclosure.py").read_bytes()
        ).hexdigest(),
    }
    study = fixture_module("source_fixture", driver)
    planner = fixture_module("source_planner", paths / "contact_duration_grid.py")
    underlying_solve = ude.solve_ude
    records = []

    def as_rat(x):
        return F.from_float(float(x))

    def observe_solve(experiment, params, static, learned, log_tau, *args, **kwargs):
        # Replay the original call and then add one save point without changing the RHS.
        result = underlying_solve(
            experiment, params, static, learned, log_tau, *args, **kwargs
        )
        temps = np.asarray(result.temperatures_k)
        t = [as_rat(v) for v in np.asarray(result.times_s)]
        init = [as_rat(v) for v in experiment.initial_k]
        gain = as_rat(params[1])
        c = (init[0] ** 2 - 64) / 16
        targ, slope = (F(3, 2), F(1, 20)) if c < F(7, 4) else (F(2), F(3, 40))
        check(
            abs(c - targ) <= FEATURE_CAP and init[1] == 8,
            "initial contact or stage outside proof bounds",
        )
        check(
            abs(as_rat(learned[0])) <= 1 and as_rat(log_tau[0]) >= 0,
            "lag outside proof bounds",
        )
        # z_eq normalizer in UdeCoupledModel.scaled_log uses two host binary64 constants.
        log_den = as_rat((np.log(300.0) - np.log(4.0)) / 2)
        check(log_den >= 1, "log normalization outside proof bounds")
        check(
            np.all(np.isfinite(temps))
            and np.all(np.isfinite(np.asarray(result.states))),
            "nonfinite solver result",
        )
        check(
            t == [F(0), F(1, 512), F(1, 128), F(1, 32), F(1, 8)],
            "saved times outside certified grid",
        )
        # Integration of the slope bound gives the independent tangent enclosure L*t²/2.
        s = (gain * c + F(1, 8) - (1 + as_rat(static[0]))) / 8
        candidate = [as_rat(v) for v in temps[:, -1]]
        bounds = [
            abs(v - (8 + s * h)) + slope * h * h / 2
            for v, h in zip(candidate, t, strict=True)
        ]
        check(t[0] == 0 and candidate[0] == 8, "unexpected initial CPU stage")
        model = experiment.model.thermal
        power = as_rat(model.heater_w.values[0])
        ramp = as_rat(model.stage1_k.values[1]) - as_rat(model.stage1_k.values[0])
        check(
            (power, ramp)
            == ((F(15, 8), F(-1, 2)) if targ == F(3, 2) else (F(9, 4), F(-1)))
            and as_rat(model.stage2_background_w) == F(1, 8)
            and as_rat(model.stage2_mass_kg) == 1,
            "thermal inputs outside established assumptions",
        )
        extra_experiment = replace(
            experiment,
            times_s=np.union1d(experiment.times_s, [float(CHECKPOINTS[-1])]),
            plateau_mask=None,
        )
        extra = underlying_solve(
            extra_experiment, params, static, learned, log_tau, *args, **kwargs
        )
        extra_grid = list(map(as_rat, np.asarray(extra.times_s)))
        extra_stage = list(map(as_rat, np.asarray(extra.temperatures_k)[:, -1]))
        check(extra_grid == sorted([*t, CHECKPOINTS[-1]]), "invalid extra save grid")
        check(
            extra_stage[0] == candidate[0] and extra_stage[1] == candidate[1],
            "common initial or first save value changed",
        )
        records.append(
            {
                "c": c,
                "targ": targ,
                "L": slope,
                "t": t,
                "log_tau": as_rat(log_tau[0]),
                "den": log_den,
                "params": list(map(as_rat, params)),
                "static": as_rat(static[0]),
                "lag": as_rat(learned[0]),
                "candidate": candidate,
                "err": bounds,
                "gain": gain,
                "power": power,
                "ramp": ramp,
                "short_candidates": {
                    h: extra_stage[extra_grid.index(h)] for h in CHECKPOINTS
                },
            }
        )
        return result

    stdout = io.StringIO()
    with (
        contextlib.redirect_stdout(stdout),
        patch.object(ude, "solve_ude", observe_solve),
    ):
        study.main()
    source = json.loads(stdout.getvalue())
    check(len(records) == 4, "expected two hypotheses in two programs")
    report = []
    for i, hypothesis in enumerate(source["trials"]):
        a, b = records[2 * i : 2 * i + 2]
        check(
            a["t"] == b["t"] and a["gain"] == b["gain"],
            "paired programs have different grids or gains",
        )
        check((a["targ"], b["targ"]) == (F(3, 2), F(2)), "unexpected programs")
        d_hat = b["targ"] - a["targ"]
        e_d = abs((b["c"] - a["c"]) - d_hat)
        check(e_d <= FEATURE_CAP, "initial contrast error outside planner bound")
        values = []
        for j, h in enumerate(a["t"][1:], start=1):
            # All reported costs are gain units W/K. Include the candidate's actual
            # arithmetic discrepancy relative to the exact rational expression.
            candidate_gain = gain_from_temperatures(
                a["candidate"][0],
                a["candidate"][j],
                b["candidate"][0],
                b["candidate"][j],
                h,
                d_hat,
            )
            public_gain = as_rat(hypothesis["gain_from_secants_w_per_k"][j - 1])
            arithmetic = abs(public_gain - candidate_gain)
            cpu = 8 * (a["err"][j] + b["err"][j]) / (d_hat * h) + arithmetic
            secant = 8 * (a["L"] + b["L"]) * h / (2 * d_hat) + a["gain"] * e_d / d_hat
            check(
                abs(public_gain - a["gain"]) <= secant + cpu,
                "reported gain outside certified envelope",
            )
            values.append(
                {
                    "h_s": str(h),
                    "candidate_T2_error_bound_K": [str(a["err"][j]), str(b["err"][j])],
                    "secant_and_feature_error_bound_W_K": str(secant),
                    "solver_and_arithmetic_error_bound_W_K": str(cpu),
                    "total_error_bound_W_K": str(secant + cpu),
                    "observed_gain_error_W_K": str(abs(public_gain - a["gain"])),
                }
            )
        bands_a, bands_b = stage_enclosures(a), stage_enclosures(b)
        short = []
        for h in CHECKPOINTS:
            av, bv = a["short_candidates"][h], b["short_candidates"][h]
            stage_a, stage_b = bands_a[h], bands_b[h]
            ea, eb = stage_a.distance(av), stage_b.distance(bv)
            check(
                max(ea, eb) <= ENDPOINT_CAP, "short-time temperature error exceeded cap"
            )
            exact = gain_from_temperatures(F(8), av, F(8), bv, h, d_hat)
            binary64 = as_rat(
                gain_from_temperatures(
                    8.0, float(av), 8.0, float(bv), float(h), float(d_hat)
                )
            )
            # Use the exact starts and allow all the bounded drift of both secants.
            secant = 8 * (a["L"] + b["L"]) * h / (2 * d_hat) + a["gain"] * e_d / d_hat
            numeric = 8 * (ea + eb) / (d_hat * h) + abs(binary64 - exact)
            total = secant + numeric
            gain_error = abs(binary64 - a["gain"])
            check(gain_error <= total <= GAIN_CAP, "short-time gain error exceeded cap")
            flux_limits = []
            for record in (a, b):
                applied = binary64 * record["targ"]
                flux = as_rat(float(binary64) * float(record["targ"]))
                bound = (
                    total * record["targ"]
                    + a["gain"] * abs(record["targ"] - record["c"])
                    + abs(flux - applied)
                )
                check(
                    abs(flux - a["gain"] * record["c"]) <= bound,
                    "contact flow exceeded transferred bound",
                )
                flux_limits.append(str(bound))
            short.append(
                {
                    "h_s": str(h),
                    "stage_K": [[str(v) for v in box] for box in (stage_a, stage_b)],
                    "cpu_T2_K": [str(av), str(bv)],
                    "cpu_T2_error_bound_K": [str(ea), str(eb)],
                    "observed_gain_error_W_K": str(gain_error),
                    "total_error_bound_W_K": str(total),
                    "initial_q_error_bound_W": flux_limits,
                }
            )
        report.append(
            {
                "object_parameters": [str(v) for v in a["params"]],
                "static_coefficient": str(a["static"]),
                "linear_lag_coefficient": str(a["lag"]),
                "log_tau": str(a["log_tau"]),
                "scaled_log_divisor": str(a["den"]),
                "gain": str(a["gain"]),
                "initial_features": [str(a["c"]), str(b["c"])],
                "initial_feature_errors_K": [
                    str(abs(r["c"] - r["targ"])) for r in (a, b)
                ],
                "computed_D_error": str(e_d),
                "rows": values,
                "short_independent_enclosures": short,
            }
        )

    # Plan with the same assigned cap for all four endpoints, including both starts.
    energy = 8 * 4 * ENDPOINT_CAP
    drift = 8 * F(1, 8) / 2
    margin = GAIN_CAP * F(1, 2) - F(33, 32) * FEATURE_CAP
    delta, horizon = CHECKPOINTS[0], F(1, 8)
    k = planner.earliest_tick(energy, drift, margin, horizon, delta)
    check(k == 2, "uniform-grid disposition changed")
    saved = next(
        str(h) for h in records[0]["t"][1:] if energy / h + drift * h <= margin
    )
    check(saved == "1/128", "recorded-grid disposition changed")
    print(
        json.dumps(
            {
                "jax_backend": source["backend"],
                "jax": source["jax"],
                "source_sha256": hashes,
                "material_cp_J_per_kg_K": "T on [4,16] K",
                "initial_stage_K": "8",
                "stage_capacity_at_start_J_per_K": "8",
                "stage_background_W": "1/8",
                "heater_W": ["15/8", "9/4"],
                "stage1_ramp_K_per_s": ["-1/2", "-1"],
                "L_K_s2": ["1/20", "3/40"],
                "H_s": "1/8",
                "worlds": report,
                "example": {
                    "max_error_each_endpoint_K": str(ENDPOINT_CAP),
                    "Gmax_W_K": "33/32",
                    "eD_K": str(FEATURE_CAP),
                    "UG_W_K": str(GAIN_CAP),
                    "transfer_initial_feature_K": "2",
                    "transfer_initial_feature_error_bound_K": str(FEATURE_CAP),
                    "transfer_initial_q_error_bound_W": str(
                        GAIN_CAP * 2 + F(33, 32) * FEATURE_CAP
                    ),
                    "energy_J": str(energy),
                    "drift_W_s": str(drift),
                    "margin_W": str(margin),
                    "grid_tick": k,
                    "duration_s": str(k * delta),
                    "first_saved_s": saved,
                    "validated_euler_step_s": str(STEP),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
