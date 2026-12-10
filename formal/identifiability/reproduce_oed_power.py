"""Finite two-alternative screen of held, test-only heat inputs on OED-1 boundary histories."""

import json
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
from cvtl_v2 import oed
from cvtl_v2.contracts import prepare_receipt_inputs
from cvtl_v2.sciml import from_journal_and_passport
from reproduce_interval_power import alternatives, evaluate, optimal_power
from reproduce_target_design import synthetic_inputs, whiten, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "holdout"))
from reproduce import record

PROGRAMS = ("free", "oed1", "reverse")
TOLERANCES = (1e-8, 1e-10)


def input_journal(template, speed, program):
    journal = json.loads(template.read_text(encoding="utf-8"))
    journal["run_id"] = f"{speed}-{program}"
    rows = journal["records"] = []
    times = oed.TIMES_S
    forcing = oed.forcing_for(
        speed, "E0_free" if program == "free" else "E1_probe_steps"
    )
    if program == "reverse":
        for (start, stop, _), (_, _, power) in zip(
            oed.PULSES, reversed(oed.PULSES), strict=True
        ):
            forcing[(times >= start) & (times < stop), 3] = power
    for t, (stage, screen, intercept, power) in zip(times, forcing, strict=True):
        # The synthetic branch has constant 1 A current and held voltage.
        for channel, value in (
            ("T2", stage),
            ("T_screen_1", screen),
            ("T1", intercept),
            ("U_A", power),
            ("I_A", 1.0),
        ):
            rows.append(record(channel, float(t), float(value)))
        if int(t) % 3 == 0:
            # Initial condition and fixed mask. The metric compares predictions.
            for channel in ("Tf_hot", "Tf_mid", "Tf_tail", "Tf_check"):
                rows.append(record(channel, float(t), 297.0))
    return journal, forcing


def screen(journal, passport, forcing, rtol):
    model, _, mask, meta = from_journal_and_passport(
        journal,
        passport,
        grid_step_s=3.0,
        window_lengths_s=(6.0, 12.0, 24.0),
        window_step_s=12.0,
        topology="c1_t_branch",
        step_mode="adaptive",
        rtol=rtol,
    )
    np.testing.assert_array_equal(model.times_s, oed.TIMES_S[oed.OBS_IDX])
    np.testing.assert_array_equal(mask[0], False)
    np.testing.assert_array_equal(mask[1:], True)
    np.testing.assert_array_equal(
        model.windows_s, np.array(sorted(map(tuple, oed.WINDOWS)))
    )
    np.testing.assert_allclose(
        model.forcing[:-1, 3], forcing[oed.OBS_IDX[:-1], 3], atol=2e-13, rtol=0.0
    )
    np.testing.assert_allclose(
        meta["exact_energy_total_J"],
        float(np.sum(forcing[:-1, 3])),
        atol=2e-10,
        rtol=0.0,
    )
    if np.min(model.forcing[:, 0]) < 4.0 or np.max(model.forcing[:, 0]) > 300.0:
        raise ValueError("Adapter stage input outside the prescribed synthetic history")
    theta, points = alternatives(model)
    _, reference, noise, targets = evaluate(model, theta, mask)
    results = {}
    for name, shifted, column in points:
        _, predicted, other_noise, other_targets = evaluate(model, shifted, mask)
        np.testing.assert_array_equal(other_noise, noise)
        delta = whiten((predicted - reference)[mask], model, mask, noise)
        distance = float(np.linalg.norm(delta))
        gaps = 1e3 * np.abs(other_targets[:, column] - targets[:, column])
        results[name] = {
            "distance": distance,
            "gap_mW_min_median_max": np.quantile(gaps, [0, 0.5, 1]).tolist(),
            "width_probability_floor_if_both_90pct": max(
                0.0, 0.9 - optimal_power(0.1, distance)
            ),
            "optimal_power_size_05": optimal_power(0.05, distance),
        }
    duration = float(model.times_s[-1] - model.times_s[0])
    energy = float(meta["exact_energy_total_J"])
    worst = min(row["distance"] for row in results.values())
    return {
        "rtol": rtol,
        "alternatives": results,
        "duration_s": duration,
        "energy_J": energy,
        "retained": int(mask.sum()),
        "windows": len(model.windows_s),
        "min_d2_per_s": worst**2 / duration,
        "min_d2_per_J": worst**2 / energy if energy else None,
    }


def main():
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    with tempfile.TemporaryDirectory(prefix="cvtl-oed-power-") as tmp:
        base = Path(tmp)
        paths, original_passport, original_config = synthetic_inputs(base)
        settings = json.loads(original_config.read_text(encoding="utf-8"))
        settings["windows"] = {"lengths_s": [6.0, 12.0, 24.0], "step_s": 12.0}
        config = write_json(base / "oed-config.json", settings)
        passport = json.loads(original_passport.read_text(encoding="utf-8"))
        passport["end_s"] = 1200
        passport_path = write_json(base / "oed-passport.json", passport)
        for speed in ("fast", "slow"):
            for program in PROGRAMS:
                draft, forcing = input_journal(paths[0], speed, program)
                path = write_json(base / (draft["run_id"] + ".json"), draft)
                journal, physical, _, receipt = prepare_receipt_inputs(
                    path, passport_path, config, "synthetic-oed"
                )
                runs = [screen(journal, physical, forcing, rtol) for rtol in TOLERANCES]
                print(
                    json.dumps(
                        {
                            "design": draft["run_id"],
                            "journal_sha256": receipt["journal"]["sha256"],
                            "runs": runs,
                        },
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
