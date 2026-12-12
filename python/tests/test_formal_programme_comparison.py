"""Exercise matched campaign timing on frozen estimator and thermometer inputs."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_formal_absolute_accuracy import make_frozen_accuracy_case, write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.programme_comparison import audit
    from formal.holdout.reference_watts import build_references


RECIPE = {
    "effective_options_schema": 1,
    "git_sha": "a" * 40,
    "code_version": "test-sciml",
    "config_sha256": "b" * 64,
    "run_options": {
        "solver": "kvaerno5",
        "grid_step_s": 1,
        "seed": 7,
        "window_lengths_s": [10],
        "window_step_s": 10,
        "node_count": 4,
        "knots_k": [4, 15, 60, 300],
        "white_sd": 0.015,
        "corr_sd": 0.02,
        "tau_s": 25,
        "unshielded_ambient_k": None,
        "cold_lead_loss_fraction": 0,
        "r_cold_lead_ohm": 0,
        "r_heater_ohm": None,
        "g_mli_w_per_k": 0,
        "rad_fractions": [0.25, 0.55, 0.2],
        "starts": 1,
        "lbfgs_maxiter": 8,
        "newton_steps": 0,
        "compute_exact_hessian": False,
        "step_mode": "fixed",
        "is_draws": 32,
        "use_nuts": False,
        "auto_escalate_nuts": False,
        "auto_escalate_ess_threshold": None,
        "nuts_prior_power": 1,
        "nuts_chains": None,
        "nuts_warmup": None,
        "nuts_samples": None,
        "requested_nuts_settings": None,
        "nuts_settings": None,
        "eta_min": 0.95,
        "beta_sd": 1.05,
        "beta_prior_center_log_w_k": [-1, 0, 1, 3],
        "effective_cold_lead_fraction": 0,
    },
}
START = "first_planned_preparation"
STOP = "end_of_recovery"


def arm(root, campaign_id, start, stop, *, cold=False, recipe_changed=False):
    folder = root / campaign_id
    folder.mkdir()
    plan, estimates, measurements, report, *_ = make_frozen_accuracy_case(
        folder, targets=("q_c",)
    )
    document = json.loads(plan.read_bytes())
    document["coverage"].update(target="1/10", risk_above="1/10", reference_risk=0)
    document["absolute_accuracy"][0]["window_family"] = campaign_id
    plan_sha = write(plan, document)
    journal = hashlib.sha256(campaign_id.encode()).hexdigest()
    frozen_report = json.loads(report.read_bytes())
    frozen_report["receipt"].update(
        code_version=RECIPE["code_version"], journal={"sha256": journal}
    )
    frozen_report["effective_run_options"] = RECIPE["run_options"] | {
        "git_sha": RECIPE["git_sha"],
        "code_version": RECIPE["code_version"],
        "start_s": None,
        "end_s": None,
    }
    frozen_report["escalated_to_nuts"] = False
    if recipe_changed == "truncated":
        del frozen_report["effective_run_options"]["solver"]
    elif recipe_changed:
        frozen_report["effective_run_options"]["seed"] = 8
    report_sha = write(report, frozen_report)
    manifest = json.loads(estimates.read_bytes())
    manifest["cycles"][0].update(journal_sha256=journal)
    manifest["cycles"][0]["report"]["sha256"] = report_sha
    estimates_sha = write(estimates, manifest | {"plan_sha256": plan_sha})
    source = json.loads(measurements.read_bytes())
    source.update(plan_sha256=plan_sha, estimates_sha256=estimates_sha)
    for measurement in source["rows"]:
        measurement["estimation_journal_sha256"] = journal
        if cold:
            descriptor = measurement["band_thermometer"]
            thermometer_path = folder / descriptor["path"]
            thermometer = json.loads(thermometer_path.read_bytes())
            for sample, value in zip(thermometer["samples"], (7, "7.5"), strict=True):
                sample["temperature_K"] = value
            descriptor["sha256"] = write(thermometer_path, thermometer)
    write(measurements, source)
    references = folder / "references.json"
    references.write_text(
        json.dumps(build_references(plan, estimates, measurements), default=str)
    )
    times = folder / "timing.json"
    time_sha = write(
        times,
        {
            "schema_version": 1,
            "campaign_id": campaign_id,
            "plan_sha256": plan_sha,
            "estimates_sha256": estimates_sha,
            "clock_evidence_id": "test-only-elapsed-clock",
            "clock_id": f"{campaign_id}-clock",
            "events_s": {START: start, STOP: stop},
        },
    )
    return (
        {"campaign_id": campaign_id, "plan_sha256": plan_sha},
        {
            "campaign_id": campaign_id,
            "plan": str(plan.relative_to(root)),
            "estimates": str(estimates.relative_to(root)),
            "references": str(references.relative_to(root)),
            "measurements": str(measurements.relative_to(root)),
            "timing": {"path": str(times.relative_to(root)), "sha256": time_sha},
        },
    )


def inputs(root, *, cold=False, stop=(1040, 1041), cap="1/5", recipe_changed=False):
    c, c_evidence = arm(root, "candidate", (100, 101), (130, 131))
    b, b_evidence = arm(
        root, "comparator", (1000, 1001), stop, cold=cold, recipe_changed=recipe_changed
    )
    comparison = root / "comparison.json"
    comparison_sha = write(
        comparison,
        {
            "schema_version": 1,
            "candidate": c,
            "comparator": b,
            "estimator_recipe": RECIPE,
            "start_event": START,
            "stop_event": STOP,
            "maximum_combined_coverage_risk": cap,
            "matched_groups": [
                {
                    "candidate_group": "q_c",
                    "comparator_group": "q_c",
                    "minimum_common_temperature_fraction": "1/4",
                }
            ],
        },
    )
    evidence = root / "evidence.json"
    write(
        evidence,
        {
            "schema_version": 1,
            "comparison_sha256": comparison_sha,
            "candidate": c_evidence,
            "comparator": b_evidence,
        },
    )
    return comparison, evidence


def test_comparison_cli_certifies_observed_wall_time_on_common_support(tmp_path):
    comparison, evidence = inputs(tmp_path)
    command = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.programme_comparison",
        comparison,
        evidence,
    ]
    result = json.loads(
        subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    )
    assert result["reference_origin"] == "test_only"
    assert result["candidate"]["timing"]["elapsed_s"] == ["29", "31"]
    assert result["comparator"]["timing"]["elapsed_s"] == ["39", "41"]
    assert result["comparator_minus_candidate_elapsed_s"] == ["8", "12"]
    assert result["groups"][0]["common_fraction_bounds"] == ["1/4", "1/4"]
    assert (
        result["conditional_joint_cycle_coverage"]["combined_above_error_bound"]
        == "1/5"
    )
    assert (
        result["observed_comparison"]
        == result["comparison_with_cycle_coverage"]
        == "candidate_faster"
    )
    timing_path = tmp_path / "comparator" / "timing.json"
    timing_path.write_bytes(timing_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit(comparison, evidence)


@pytest.mark.parametrize(
    ("kwargs", "observed", "coverage"),
    [
        ({"cold": True}, "matched_criteria_failed", "matched_criteria_failed"),
        ({"stop": (1029, 1031)}, "time_order_unresolved", "time_order_unresolved"),
        ({"stop": None}, "timing_unresolved", "timing_unresolved"),
        ({"cap": "19/100"}, "candidate_faster", "cycle_coverage_unresolved"),
        (
            {"recipe_changed": True},
            "estimator_recipe_mismatch",
            "estimator_recipe_mismatch",
        ),
        (
            {"recipe_changed": "truncated"},
            "estimator_recipe_unresolved",
            "estimator_recipe_unresolved",
        ),
    ],
)
def test_criteria_precede_time_order_and_population_is_separate(
    tmp_path, kwargs, observed, coverage
):
    result = audit(*inputs(tmp_path, **kwargs))
    assert result["observed_comparison"] == observed
    assert result["comparison_with_cycle_coverage"] == coverage
    if kwargs.get("cold"):
        assert result["groups"][0]["candidate_temperature_decision"] == "pass"
        assert result["groups"][0]["comparator_temperature_decision"] == "pass"
        assert result["groups"][0]["common_fraction_bounds"] == (0, 0)
    if "stop" in kwargs and kwargs["stop"] is None:
        assert result["comparator"]["timing"]["status"] == "timing_event_missing"
    if kwargs.get("recipe_changed") == "truncated":
        assert result["comparator"]["estimator_recipe"]["missing_metadata_cycles"] == [
            "test"
        ]


def test_impossible_campaign_chronology_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="chronological"):
        audit(*inputs(tmp_path, stop=(900, 999)))


def test_frozen_recipe_requires_complete_effective_settings(tmp_path):
    comparison, evidence = inputs(tmp_path, recipe_changed="truncated")
    specification = json.loads(comparison.read_bytes())
    specification["estimator_recipe"]["run_options"] = {"seed": 7}
    digest = write(comparison, specification)
    write(evidence, json.loads(evidence.read_bytes()) | {"comparison_sha256": digest})
    with pytest.raises(
        ValueError, match="complete version 1 effective estimator options"
    ):
        audit(comparison, evidence)
