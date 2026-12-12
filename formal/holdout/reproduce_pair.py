"""Reproduce the paired availability check with two actual test-only estimators."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from cvtl_v2.sciml import run_sciml_offline

from formal.holdout.absolute_accuracy import audit as audit_accuracy
from formal.holdout.paired_accuracy import compare
from formal.holdout.reproduce import synthetic_inputs, write_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    output.mkdir()
    (journal, _), source_passport, config = synthetic_inputs(output)
    passport = json.loads(source_passport.read_bytes())
    passport.update(
        window_lengths_s=[60.0],
        step_s=60.0,
        background={
            "status": "known",
            "constant_W": 0.0,
            "source": "synthetic scenario",
        },
        field_correction={
            "status": "test_only",
            "constant_W": 0.0,
            "source": "synthetic field correction",
        },
        uncertainty={
            "kind": "scenario",
            "parameters": [],
            "samples": 1,
            "seed": 7,
            "coverage": 0.95,
        },
    )
    passport_path = write_json(output / "aligned-passport.json", passport)
    windows = [[0, 60], [60, 120], [120, 180]]
    plan = write_json(
        output / "plan.json",
        {
            "schema_version": 1,
            "temperature_coordinate": "T2",
            "suitability_profile": "strict",
            "reference_origin": "test_only",
            "paired_accuracy": {"minimum_paired_fraction": 1, "minimum_gain_W": 0},
            "absolute_accuracy": [
                {
                    "id": "contact",
                    "operating_regime": "test_only",
                    "window_family": "three_nonoverlapping_windows",
                    "minimum_fraction": 1,
                    "error_limit_W": "1/2",
                    "estimator_half_width_limit_W": "3/8",
                }
            ],
            "cycles": [
                {
                    "id": "test_only",
                    "rows": [
                        {
                            "target": "q_c",
                            "boundary": "object_to_stage2",
                            "temperature_band_K": [11, 13],
                            "maximum_span_K": 2,
                            "reference_half_width_limit_W": "1/5",
                            "accuracy_group": "contact",
                            "window_s": window,
                        }
                        for window in windows
                    ],
                }
            ],
        },
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tools.contact_flow.analyze",
            journal,
            passport_path,
            "--output",
            output / "contact_flow",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    sciml = run_sciml_offline(
        journal,
        passport_path,
        config,
        output_dir=output / "sciml",
        grid_step_s=30.0,
        starts=1,
        lbfgs_maxiter=8,
        newton_steps=0,
        compute_exact_hessian=False,
        is_draws=32,
    )
    base_windows = json.loads((output / "contact_flow/windows.json").read_bytes())
    for rows in (sciml["windows"], base_windows):
        if [[r["a_s"], r["b_s"]] for r in rows] != windows:
            raise ValueError("the estimators must use the exact planned windows")
    sciml_path = output / "sciml/sciml_report.json"
    receipt_path = output / "contact_flow/receipt.json"
    windows_path = output / "contact_flow/windows.json"
    passport_sha = digest(passport_path)
    estimates = write_json(
        output / "estimates.json",
        {
            "schema_version": 1,
            "plan_sha256": digest(plan),
            "cycles": [
                {
                    "id": "test_only",
                    "journal_sha256": digest(journal),
                    "report": {
                        "path": str(sciml_path.relative_to(output)),
                        "sha256": digest(sciml_path),
                        "passport_sha256": passport_sha,
                        "config_sha256": digest(config),
                    },
                    "baseline": {
                        "receipt_path": str(receipt_path.relative_to(output)),
                        "receipt_sha256": digest(receipt_path),
                        "windows_path": str(windows_path.relative_to(output)),
                        "windows_sha256": digest(windows_path),
                        "passport_sha256": passport_sha,
                    },
                }
            ],
        },
    )
    references = write_json(
        output / "references.json",
        {
            "schema_version": 1,
            "plan_sha256": digest(plan),
            "estimates_sha256": digest(estimates),
            "origin": "test_only",
            "rows": [],
        },
    )
    result = compare(plan, estimates, references)
    (summary,) = result["by_temperature_band"]
    if (
        result["cycles"][0]["sciml_report_status"] != "rejected"
        or summary["contact_flow_only"] != 3
        or summary["paired_with_reference"] != 0
    ):
        raise ValueError("unexpected eligibility for the fixed test-only scenario")
    (output / "comparison.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
    )
    accuracy = audit_accuracy(plan, estimates, references)
    (accuracy_group,) = accuracy["groups"]
    if any(row["reason"] != "report_rejected" for row in accuracy_group["rows"]):
        raise ValueError("a rejected SciML point was admitted to absolute accuracy")
    (output / "absolute_accuracy.json").write_text(
        json.dumps(accuracy, indent=2, default=str) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
