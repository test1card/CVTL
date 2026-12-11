"""Check the offline SciML channel projection using only synthetic journal rows."""

import argparse
import copy
import json
import tempfile
from pathlib import Path

import jax
import numpy as np
from cvtl_v2.contracts import prepare_receipt_inputs
from cvtl_v2.sciml import from_journal_and_passport, run_sciml_offline

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def record(channel, time, value):
    return {
        "channel": channel,
        "t_s": time,
        "value": value,
        "quality": "bad" if value is None else "good",
        "aperture_start_s": time,
        "aperture_end_s": time,
        "available_at_s": time,
    }


def channel_metadata(channel):
    unit = {"U_A": "V", "I_A": "A"}.get(channel, "K")
    return {
        "unit": unit,
        "location": channel,
        "aperture_model": "point",
        "max_gap_s": 30,
        "reconstruction": "linear" if unit == "K" else "previous",
    }


def synthetic_inputs(directory):
    fixture = ROOT / "docs/bench/c1-fixture-passport.template.json"
    passport = json.loads(fixture.read_text(encoding="utf-8"))
    passport.update(assembly_id="SYNTH_ONLY", status="test_only", start_s=0, end_s=180)
    masses = {
        "cu_hot_zone": 0.118,
        "cu_mid_zone": 0.705,
        "cu_tail_zone": 0.152,
        "ss_fasteners": 0.045,
        "heaters_body": 0.025,
    }
    for part in passport["parts"]:
        part["mass_kg"] = masses[part["id"]]
    passport["branches"] = [
        {
            "id": "A",
            "voltage_channel": "U_A",
            "current_channel": "I_A",
            "current_sign": 1,
            "physical_boundary": "heater_sense",
        }
    ]
    passport["temperatures"]["screens"] = ["T_screen_1"]
    passport_path = write_json(directory / "passport.json", passport)
    config_path = write_json(
        directory / "config.json",
        {
            "schema_version": 1,
            "target_quantity": "q_c",
            "seed": 7,
            "noise_model": "ar1",
            "model": {
                "node_count": 4,
                "boundary_mode": "stage2_boundary",
                "parameters": {},
            },
            "windows": {"lengths_s": [60.0], "step_s": 60.0},
            "holdout_policy": {"exclude_holdout_sections": True, "exclude_c2": True},
        },
    )
    values = {
        "T1": 32.0,
        "T2": 12.0,
        "T_screen_1": 32.0,
        "Tf_hot": 12.6,
        "Tf_mid": 12.5,
        "Tf_tail": 12.45,
        "U_A": 5.0,
        "I_A": 1.0,
        "Tf_check": 12.495,
    }
    original = {
        "schema_version": 1,
        "run_id": "synthetic",
        "assembly_id": passport["assembly_id"],
        "origin": {"kind": "test_only"},
        "snapshot": {
            "assembly": "synthetic",
            "scheme": "s",
            "calibration": {"aperture": "point"},
            "software": "v1",
            "clock": "s",
        },
        "channels": {ch: channel_metadata(ch) for ch in values},
        "commands": [],
        "records": [
            record(ch, t, v) for t in range(0, 181, 10) for ch, v in values.items()
        ],
    }
    edited = copy.deepcopy(original)
    edited["records"] = [r for r in edited["records"] if r["channel"] != "Tf_check"]
    edited["channels"]["aux"] = channel_metadata("aux")
    for ch in ("Tf_check", "aux"):
        edited["records"].extend(
            record(ch, t, None if t == 37 else 212 + t * 0.01)
            for t in (0, 7, 37, 67, 182, 239)
        )
    edited["records"].sort(key=lambda row: row["t_s"])
    return (
        [
            write_json(directory / "original.json", original),
            write_json(directory / "edited.json", edited),
        ],
        passport_path,
        config_path,
    )


def evaluate(journal_path, passport_path, config_path):
    journal, passport, config, receipt = prepare_receipt_inputs(
        journal_path, passport_path, config_path, "synthetic-projection"
    )
    model, y, mask, meta = from_journal_and_passport(
        journal,
        passport,
        grid_step_s=30.0,
        window_lengths_s=tuple(config["windows"]["lengths_s"]),
        window_step_s=config["windows"]["step_s"],
    )
    z = np.zeros(model.dimension)
    arrays = {
        "observations": y,
        "mask": mask,
        "obs_times": model.obs_times_s,
        "grid": model.times_s,
        "windows": model.windows_s,
        "forcing": model.forcing,
        "initial_k": model.initial_k,
        "theta0": model.theta0,
        "prior_cholesky": model.prior_cholesky,
        "log_posterior": np.asarray(model.log_posterior(z, y, mask)),
        "targets": np.asarray(model.targets(z)),
    }
    if not (
        np.isfinite(arrays["log_posterior"]) and np.isfinite(arrays["targets"]).all()
    ):
        raise ValueError("Non-finite posterior or window targets")
    if arrays["targets"].shape != (3, 2) or int(mask.sum()) != 18:
        raise ValueError(
            "Expected two targets for each of three windows and 18 usable observations"
        )
    return arrays, meta, receipt, len(journal["records"])


def compare_pipeline(directory, paths, passport, config):
    reports = [
        run_sciml_offline(
            path,
            passport,
            config,
            output_dir=directory / path.stem,
            grid_step_s=30.0,
            starts=1,
            lbfgs_maxiter=8,
            newton_steps=0,
            compute_exact_hessian=False,
            is_draws=32,
        )
        for path in paths
    ]
    first, second = reports
    if first.keys() != second.keys():
        raise ValueError("Report fields changed")
    different = [k for k in first if first[k] != second[k]]
    if different != ["receipt"]:
        raise ValueError(f"Expected only the receipt to differ, got {different}")
    if len(first["windows"]) != 3:
        raise ValueError("Expected three inferred windows")
    return {
        "windows": len(first["windows"]),
        "status": first["suitability"]["overall_status"],
        "equal_fields": len(first) - 1,
        "different_fields": different,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-cli",
        action="store_true",
        help="also fit MAP and run importance sampling twice",
    )
    parser.add_argument(
        "--first-report", type=Path, help="save the exact first synthetic CLI report"
    )
    args = parser.parse_args()
    if args.first_report is not None and not args.full_cli:
        parser.error("--first-report requires --full-cli")
    if jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu")
    with tempfile.TemporaryDirectory(prefix="cvtl-holdout-") as tmp:
        directory = Path(tmp)
        paths, passport, config = synthetic_inputs(directory)
        left, right = (evaluate(path, passport, config) for path in paths)
        arrays, meta, receipt, count = left
        other, other_meta, other_receipt, other_count = right
        if meta != other_meta or "Tf_check" in meta["sensor_names"]:
            raise ValueError("Adapter metadata changed or Tf_check was selected")
        differing_inputs = [k for k in receipt if receipt[k] != other_receipt[k]]
        if differing_inputs != ["journal"]:
            raise ValueError(
                f"Expected only journal provenance to differ, got {differing_inputs}"
            )
        for key, array in arrays.items():
            pair = other[key]
            if (
                array.shape != pair.shape
                or array.dtype != pair.dtype
                or array.tobytes() != pair.tobytes()
            ):
                raise ValueError(f"Estimator input or result differs: {key}")
        summary = {
            "records": [count, other_count],
            "usable": meta["n_usable_obs"],
            "journal_sha256": [
                r["journal"]["sha256"] for r in (receipt, other_receipt)
            ],
            "bitwise_equal": list(arrays),
            "windows_s": arrays["windows"].tolist(),
            "log_posterior_at_zero": float(arrays["log_posterior"]),
        }
        if args.full_cli:
            summary["pipeline"] = compare_pipeline(directory, paths, passport, config)
            if args.first_report is not None:
                report_path = directory / paths[0].stem / "sciml_report.json"
                with args.first_report.open("xb") as target:
                    target.write(report_path.read_bytes())
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
