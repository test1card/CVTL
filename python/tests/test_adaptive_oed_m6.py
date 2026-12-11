"""Tests for OED2 M6: evaluator, replay determinism, two-track benchmark, and HTML/MD reports."""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.baselines import B1FreeCooldownController
from formal.adaptive_oed.benchmark import (
    B2PreoptController,
    FixedWindowOed2Planner,
    _reevaluate_non_adaptive_for_target_sd,
    build_benchmark_analytics,
    run_benchmark,
)
from formal.adaptive_oed.contracts import (
    BeliefSnapshot,
    BenchmarkScenario,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    TruthReference,
)
from formal.adaptive_oed.evaluator import (
    Z_90,
    compute_continuous_domain_coverage,
    compute_schur_conditional_sd_gain_mw,
    evaluate_belief_against_truth,
    evaluate_release_against_truth,
    run_closed_loop,
    run_gauge_shift_counterexample,
    verify_release_by_replay,
)
from formal.adaptive_oed.inference import SequentialBayesianEstimator
from formal.adaptive_oed.physics import DEFAULT_T_GRID_K, true_q2_curve_w
from formal.adaptive_oed.planner import Oed2Planner
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import (
    main as replay_main,
)
from formal.adaptive_oed.replay import (
    replay_trace,
    replay_trace_file,
    run_journal_shadow_replay,
    run_journal_shadow_replay_objects,
    save_trace_bundle,
)
from formal.adaptive_oed.report import (
    main as report_main,
)
from formal.adaptive_oed.report import (
    render_html_report,
    render_markdown_report,
)


def _make_full_truth_and_ledger(
    scenario: BenchmarkScenario,
    *,
    t_min_reached_k: float = 4.5,
    t_max_reached_k: float = 290.0,
) -> tuple[TruthReference, ObservationLedger]:
    t_hist = tuple(np.linspace(t_max_reached_k, t_min_reached_k, 400).tolist())
    q2_true = tuple(true_q2_curve_w(t, scenario) for t in DEFAULT_T_GRID_K)
    truth = TruthReference(
        scenario_id=scenario.scenario_id,
        t_grid_k=DEFAULT_T_GRID_K,
        q2_true_w=q2_true,
        background_true_w=0.08,
        contact_g20_w_per_k=scenario.contact_g20_w_per_k,
        heater_contact_w_per_k=scenario.heater_contact_w_per_k,
        cp_scale_true=scenario.cp_scale,
        memory_strength_w=scenario.memory_strength_w,
        memory_tau_s=scenario.memory_tau_s,
        screen_final_k=scenario.screen_final_k,
        gm_ripple_amp_k=scenario.gm_ripple_amp_k,
        is_out_of_model=scenario.is_out_of_model,
        energy_ledger_max_residual_w=2.5e-7,
        history_t_s=tuple(float(i) for i in range(len(t_hist))),
        history_t2_k=t_hist,
        history_qc_w=(1.5,),
        history_q2_w=(1.6,),
        history_background_w=(0.08,),
    )
    ledger = ObservationLedger()
    evs = [
        InputEvent(
            channel="T2",
            conversion_id=i,
            sample_time_s=float(i),
            available_time_s=float(i),
            aperture_s=0.05,
            value=t_val,
            unit="K",
        )
        for i, t_val in enumerate(t_hist)
    ]
    ledger.ingest(evs, now_s=float(len(t_hist)))
    return truth, ledger


def _make_belief(
    q2_mean: tuple[float, ...],
    q2_sd: tuple[float, ...],
    *,
    visited_mask: tuple[bool, ...] | None = None,
    miscalibration_flag: bool = False,
    with_assembly_params: bool = False,
) -> BeliefSnapshot:
    vis = visited_mask if visited_mask is not None else tuple(True for _ in DEFAULT_T_GRID_K)
    if with_assembly_params:
        return BeliefSnapshot(
            now_s=1000.0,
            unique_conversions=400,
            t_grid_k=DEFAULT_T_GRID_K,
            q2_mean_w=q2_mean,
            q2_sd_w=q2_sd,
            qc_latest_mean_w=1.48,
            qc_latest_sd_w=0.05,
            net_latest_mean_w=1.51,
            net_latest_sd_w=0.05,
            background_mean_w=0.075,
            background_sd_w=0.03,
            visited_mask=vis,
            nis_chi2=1.05,
            miscalibration_flag=miscalibration_flag,
            covariance_inflated=False,
            relin_count=5,
            last_map_relin_s=950.0,
            prior_dominated_params=("rad_eps_a",),
            param_names=("contact_g20", "cu_rrr", "cu_cp_scale", "background_b0", "rad_eps_a"),
            param_prior_mean=(1.15, 100.0, 1.0, 0.08, 0.008),
            param_prior_sd=(0.45, 35.0, 0.05, 0.25, 0.006),
            param_post_mean=(1.12, 98.5, 1.004, 0.075, 0.0078),
            param_post_sd=(0.14, 33.0, 0.018, 0.06, 0.0057),
            param_sd_ratio=(0.311, 0.943, 0.360, 0.240, 0.950),
            param_corr_top=(("background_b0", "rad_eps_a", -0.62), ("contact_g20", "cu_cp_scale", 0.31)),
            q2_sensitivity_by_param={
                "contact_g20": 0.04,
                "cu_rrr": 0.01,
                "cu_cp_scale": 0.18,
                "background_b0": 0.25,
                "rad_eps_a": 0.09,
            },
            q2_conditional_sd_gain_by_group_mw={
                "background_and_radiation": 185.0,
                "copper_cp_scale": 42.5,
                "contact_conductance": 11.2,
            },
            unidentifiable_params=("cu_rrr", "rad_eps_a"),
            contact_g20_post_mean_w_per_k=1.12,
            contact_g20_post_sd_w_per_k=0.14,
            cu_rrr_post_mean=98.5,
            cu_rrr_post_sd=33.0,
            stage2_mass_post_mean_kg=0.64,
            stage2_mass_post_sd_kg=0.09,
        )
    return BeliefSnapshot(
        now_s=1000.0,
        unique_conversions=400,
        t_grid_k=DEFAULT_T_GRID_K,
        q2_mean_w=q2_mean,
        q2_sd_w=q2_sd,
        qc_latest_mean_w=1.48,
        qc_latest_sd_w=0.05,
        net_latest_mean_w=1.51,
        net_latest_sd_w=0.05,
        background_mean_w=0.075,
        background_sd_w=0.03,
        visited_mask=vis,
        nis_chi2=1.05,
        miscalibration_flag=miscalibration_flag,
        covariance_inflated=False,
        relin_count=5,
        last_map_relin_s=950.0,
    )


def test_evaluator_strict_anti_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    """`plant.truth_for_evaluator()` MUST ONLY be called after the final controller step finishes."""
    scenario = make_benchmark_scenarios()[0]
    config = PlantConfig(dt_control_s=0.2, max_horizon_s=10.0, target_sd_w=0.30)

    call_log: list[str] = []
    orig_truth = CoupledCryoPlant.truth_for_evaluator

    def spy_truth(self: CoupledCryoPlant) -> TruthReference:
        call_log.append("truth_for_evaluator")
        return orig_truth(self)

    monkeypatch.setattr(CoupledCryoPlant, "truth_for_evaluator", spy_truth)

    base_ctrl = B1FreeCooldownController()

    class SpyController:
        name = "B1_free_spy"

        def reset(self, cfg: PlantConfig) -> None:
            call_log.append("reset")
            base_ctrl.reset(cfg)

        def step(self, state, new_events, ledger):
            assert "truth_for_evaluator" not in call_log, "Truth leaked before controller finished!"
            call_log.append("step")
            return base_ctrl.step(state, new_events, ledger)

        def belief(self) -> BeliefSnapshot:
            return base_ctrl.belief()

    outcome, trace = run_closed_loop(scenario, config, SpyController(), record_trace=False)
    assert trace == []
    assert call_log.count("truth_for_evaluator") == 1
    assert call_log[-1] == "truth_for_evaluator"
    assert outcome.energy_ledger_max_uW <= 1.0
    assert outcome.extra["scenario_params_qualification"] == "test_only"


def test_evaluator_exact_metrics_and_unified_external_certification() -> None:
    """Verify exact metric values, mandatory cold-end gate, continuous domain coverage, and false confidence."""
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(target_sd_w=0.20, target_resolution_k=5.0)
    truth, ledger = _make_full_truth_and_ledger(scenario, t_min_reached_k=4.5, t_max_reached_k=290.0)
    q2_true = np.asarray(truth.q2_true_w, dtype=np.float64)

    # Case 1: Well-calibrated, full domain covered, within target_sd -> certified & succeeded
    offsets = np.array([0.05, -0.04, 0.06, -0.05, 0.08, -0.07, 0.09, -0.08, 0.06, -0.05, 0.04, -0.03, 0.02])
    q2_mean = tuple((q2_true + offsets).tolist())
    q2_sd = tuple([0.15] * len(DEFAULT_T_GRID_K))
    belief = _make_belief(q2_mean, q2_sd, with_assembly_params=True)

    out_ok = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="ok",
        total_time_s=1800.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0, 2.0, 3.0, 4.0, 5.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=1.2,
        decision_period_s=2.0,
    )
    assert math.isclose(out_ok.mae_q2_w, float(np.mean(np.abs(offsets))), rel_tol=1e-12)
    assert math.isclose(out_ok.rmse_q2_w, float(np.sqrt(np.mean(offsets**2))), rel_tol=1e-12)
    assert math.isclose(out_ok.max_err_q2_w, float(np.max(np.abs(offsets))), rel_tol=1e-12)
    assert math.isclose(out_ok.mean_bias_q2_w, float(np.mean(offsets)), rel_tol=1e-12)
    assert math.isclose(out_ok.coverage_68_pointwise, 1.0, rel_tol=1e-12)
    assert math.isclose(out_ok.coverage_90_pointwise, 1.0, rel_tol=1e-12)
    assert out_ok.coverage_90_simultaneous is True
    assert out_ok.false_confidence is False
    assert out_ok.succeeded is True
    assert out_ok.extra["external_certified"] is True
    assert out_ok.extra["cold_end_covered"] is True
    assert out_ok.extra["warm_end_covered"] is True
    assert out_ok.extra["min_t2_k"] == pytest.approx(4.5)
    assert out_ok.extra["q2_recovered_range_k"] == [4.5, 280.0]
    assert out_ok.extra["decision_period_s"] == 2.0
    assert out_ok.extra["dt_control_s"] == 0.2
    assert out_ok.extra["prior_vs_posterior_assembly"]["has_full_assembly_params"] is True
    assert "physical_boundaries" in out_ok.extra
    assert "q_c - B_obj" in out_ok.extra["physical_boundaries"]["note"]

    # Case 2: Skipping cold end (4.5 K) with SD=1.0 W while 12/13 knots have SD=0.01 W MUST NEVER certify!
    truth_no_cold, ledger_no_cold = _make_full_truth_and_ledger(
        scenario, t_min_reached_k=8.5, t_max_reached_k=290.0
    )
    sd_skip_cold = tuple([1.0] + [0.01] * (len(DEFAULT_T_GRID_K) - 1))
    vis_skip_cold = tuple([False] + [True] * (len(DEFAULT_T_GRID_K) - 1))
    belief_skip_cold = _make_belief(tuple(q2_true.tolist()), sd_skip_cold, visited_mask=vis_skip_cold)

    out_skip = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="skipped_cold_end",
        total_time_s=1200.0,
        belief=belief_skip_cold,
        truth=truth_no_cold,
        ledger=ledger_no_cold,
        latencies_ms=[1.0, 2.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.5,
    )
    assert out_skip.extra["cold_end_physically_reached"] is False
    assert out_skip.extra["cold_end_covered"] is False
    assert out_skip.extra["external_certified"] is False
    assert out_skip.succeeded is False
    assert out_skip.false_confidence is True
    assert out_skip.extra["log_domain_coverage_frac"] < out_skip.extra["linear_domain_coverage_frac"]
    assert out_skip.domain_coverage_frac == pytest.approx(out_skip.extra["log_domain_coverage_frac"])
    assert out_skip.extra["min_t2_k"] == pytest.approx(8.5)
    assert out_skip.extra["q2_recovered_range_k"][0] > 4.5

    # Case 3: False confidence from high RMSE (> 1.5 * target_sd) and under-coverage (< 0.70)
    bad_err = np.full(len(DEFAULT_T_GRID_K), 0.45)  # > 1.5 * 0.20 = 0.30, > 1.645 * 0.15
    belief_overconf = _make_belief(tuple((q2_true + bad_err).tolist()), q2_sd)
    out_fc = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="overconfident",
        total_time_s=1500.0,
        belief=belief_overconf,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0, 250.0],
        deadline_miss_count=1,
        fallback_count=1,
        wall_time_s=0.5,
    )
    assert out_fc.false_confidence is True
    assert out_fc.succeeded is False
    assert out_fc.coverage_90_pointwise == 0.0
    assert out_fc.deadline_miss_count == 1
    assert out_fc.fallback_count == 1

    # Case 4: Diminishing returns / incomplete NEVER marked succeeded
    out_dr = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="diminishing_returns",
        stopping_reason="low_gain",
        total_time_s=1800.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.5,
    )
    assert out_dr.succeeded is False
    assert out_dr.false_confidence is False
    assert Z_90 == pytest.approx(1.6448536269514722, abs=1e-6)


def test_continuous_domain_coverage_distinguishes_log_vs_linear_cold_skip() -> None:
    """Skipping [4.5, 12 K] leaves linear span ~97% covered but drops log-T coverage sharply."""
    cfg = PlantConfig(t_domain_min_k=4.5, t_domain_max_k=280.0, target_resolution_k=5.0)
    samples = np.linspace(12.0, 280.0, 500).tolist()
    cov = compute_continuous_domain_coverage(samples, cfg)
    assert cov["linear_cov_frac"] > 0.96
    assert cov["log_cov_frac"] < 0.85
    assert cov["log_cov_frac"] < cov["linear_cov_frac"] - 0.15
    assert cov["continuous_cov_frac"] == pytest.approx(cov["log_cov_frac"])
    assert cov["cold_end_physically_reached"] is False
    assert cov["warm_end_physically_reached"] is True


def test_replay_bit_for_bit_determinism_and_tamper_detection(tmp_path: Path) -> None:
    """Replaying a recorded 5 Hz Oed2Planner ObservationLedger stream reproduces every tick bit-for-bit."""
    # Use a stress scenario with dropouts (NaN bad events) to also verify strict JSON round-trip!
    stress_dropout = next(
        s for s in make_benchmark_scenarios() if s.scenario_id == "stress_05_high_ripple_dropout"
    )
    config = PlantConfig(dt_control_s=0.2, max_horizon_s=40.0, target_sd_w=0.25)
    planner = Oed2Planner(clock_fn=lambda: 0.0)

    outcome, trace = run_closed_loop(stress_dropout, config, planner, record_trace=True)
    assert len(trace) == 200  # 0.0 .. 39.8 s at 5 Hz (Oed2Planner stops at max_horizon - dt)
    assert outcome.unique_conversions > 0
    assert outcome.duplicate_polls_ignored > 0

    trace_path = save_trace_bundle(
        tmp_path / "oed2_trace.json",
        config=config,
        trace=trace,
        scenario_id=stress_dropout.scenario_id,
        controller_name=planner.name,
    )

    # Verify via Python API and CLI
    res = replay_trace_file(trace_path)
    assert res.passed is True
    assert res.total_ticks == len(trace)
    assert res.mismatches == ()
    assert res.unique_conversions == outcome.unique_conversions
    assert res.duplicate_polls_ignored == outcome.duplicate_polls_ignored
    assert replay_main(["--trace", str(trace_path)]) == 0

    # Tamper detection: alter power_w on one tick -> replay MUST fail and identify exact tick
    tampered = json.loads(trace_path.read_text(encoding="utf-8"))
    tampered["ticks"][25]["action"]["power_w"] = float(tampered["ticks"][25]["action"]["power_w"]) + 0.123
    tampered_path = tmp_path / "tampered_trace.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    res_bad = replay_trace(tampered["ticks"], config)
    assert res_bad.passed is False
    assert len(res_bad.mismatches) >= 1
    assert "power_w" in res_bad.mismatches[0]["diffs"]
    assert replay_main(["--trace", str(tampered_path)]) == 1


def test_non_adaptive_target_sd_reevaluation_matches_fresh_run() -> None:
    """Re-evaluating a non-adaptive baseline across target_sd_w matches a fresh run identically."""
    sc = make_benchmark_scenarios()[0]
    cfg_a = PlantConfig(dt_control_s=0.2, max_horizon_s=20.0, target_sd_w=0.30)
    cfg_b = PlantConfig(dt_control_s=0.2, max_horizon_s=20.0, target_sd_w=0.12)

    out_a, _ = run_closed_loop(sc, cfg_a, B1FreeCooldownController())
    out_b_fresh, _ = run_closed_loop(sc, cfg_b, B1FreeCooldownController())
    stop_reason = str(out_a.extra.get("stopping_reason", ""))
    out_b_re = _reevaluate_non_adaptive_for_target_sd(
        out_a,
        0.12,
        program_completed=not stop_reason.startswith("horizon_reached:"),
    )

    assert out_b_re.stopping_status == out_b_fresh.stopping_status
    assert out_b_re.succeeded == out_b_fresh.succeeded
    assert out_b_re.false_confidence == out_b_fresh.false_confidence
    assert out_b_re.rmse_q2_w == pytest.approx(out_b_fresh.rmse_q2_w, abs=1e-12)
    assert out_b_re.extra["external_certified"] == out_b_fresh.extra["external_certified"]
    assert out_b_re.extra["q2_recovered_range_k"] == out_b_fresh.extra["q2_recovered_range_k"]


def test_smoke_benchmark_two_tracks_ablations_and_artifacts(tmp_path: Path) -> None:
    """End-to-end smoke benchmark across B0/B1/B2/B2_preopt/B3 + ablations and full artifact suite."""
    all_sc = make_benchmark_scenarios()
    # 1 dev, 1 held_out, 1 stress scenario; bounded horizon for fast 5 Hz integration test
    smoke_scenarios = [
        next(s for s in all_sc if s.split == "dev"),
        next(s for s in all_sc if s.split == "held_out"),
        next(s for s in all_sc if s.split == "stress"),
    ]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=30.0, target_sd_w=0.30)

    res = run_benchmark(
        tmp_path,
        mode="smoke",
        target_sd_grid=[0.30, 0.20],
        include_ablations=True,
        tracks="both",
        scenarios=smoke_scenarios,
        base_config=cfg,
        workers=1,
        bootstrap_samples=200,
        record_sample_trace=True,
        cli_command="python -m formal.adaptive_oed.benchmark --mode smoke --include-ablations",
    )

    # All required artifacts exist
    expected_files = [
        "manifest.json",
        "outcomes.csv",
        "outcomes.json",
        "pareto.json",
        "summary.json",
        "report.html",
        "report.md",
        "sample_b3_trace.json",
    ]
    for fname in expected_files:
        assert (tmp_path / fname).is_file(), f"Missing artifact {fname}"

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["scenario_parameters_qualification"] == "test_only"
    assert manifest["target_sd_grid"] == [0.30, 0.20]
    assert set(manifest["methods"]) == {
        "B0_stationary",
        "B1_free",
        "B2_cvtl",
        "B0_stationary_with_m2_bayes",
        "B1_free_with_m2_bayes",
        "B2_cvtl_with_m2_bayes",
        "B2_preopt",
        "fixed_assembly_prior",
        "joint_assembly_fixed_prog",
        "B3_oed2_fixed_window",
        "B3_oed2",
    }

    # Verify outcomes CSV matches JSON count:
    # 3 scenarios * 2 target_sds * (11 controller methods + 1 evaluator-only oracle_known_assembly) = 72
    outcomes_json = json.loads((tmp_path / "outcomes.json").read_text(encoding="utf-8"))
    with (tmp_path / "outcomes.csv").open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(outcomes_json) == 72
    assert len(csv_rows) == 72
    assert all(r["scenario_params_qualification"] == "test_only" for r in csv_rows)
    oracle_rows = [o for o in outcomes_json if o["method"] == "oracle_known_assembly"]
    assert len(oracle_rows) == 6
    assert all(o["extra"]["evaluator_only_diagnostic"] is True for o in oracle_rows)

    # Verify pareto.json has NO infinite speedup ratios and tracks censoring explicitly
    pareto = json.loads((tmp_path / "pareto.json").read_text(encoding="utf-8"))
    assert len(pareto["by_target_sd"]) == 2
    paired = pareto["paired_comparisons"]
    assert any(p["baseline_method"] == "B2_preopt" for p in paired)
    for p in paired:
        for key in (
            "certified_time_ratio_median",
            "all_runs_time_ratio_median",
            "equal_time_rmse_ratio_median",
        ):
            val = p[key]
            assert val is None or math.isfinite(float(val))
        if p["n_both_succeeded"] == 0:
            assert p["certified_time_ratio_median"] is None
            assert p["certified_status"] in ("censored", "infeasible")

    # Verify summary.json structure (three tracks, splits, ablations, latency, assembly, gauge, negative findings)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["tracks"]["shared_m2_estimator"]) > 0
    assert len(summary["tracks"]["native_estimator"]) > 0
    addendum_methods = {row["method"] for row in summary["tracks"]["joint_assembly_addendum"]}
    assert addendum_methods == {
        "fixed_assembly_prior",
        "joint_assembly_fixed_prog",
        "B3_oed2",
        "oracle_known_assembly",
    }
    assert set(summary["by_split_and_method"].keys()) == {"dev", "held_out", "stress"}
    assert "prior_vs_posterior_assembly" in summary
    assert "gauge_counterexample" in summary
    assert summary["gauge_counterexample"]["extra_wait_resolves_q2_bias"] is False
    assert len(summary["negative_findings"]) > 0
    lat_by_m = {row["method"]: row for row in summary["latency"]}
    assert lat_by_m["B3_oed2"]["dt_control_s"] == pytest.approx(0.2)
    assert lat_by_m["B3_oed2"]["decision_period_s"] == pytest.approx(2.0)
    assert lat_by_m["B2_preopt"]["decision_period_s"] == pytest.approx(2.0)
    assert lat_by_m["B1_free"]["decision_period_s"] is None

    # Verify HTML & MD report contents and standalone report CLI regeneration
    html_text = (tmp_path / "report.html").read_text(encoding="utf-8")
    md_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "Track A — Shared M2 Bayesian Estimator" in html_text
    assert "Track B — Native Estimator Pipelines" in html_text
    assert "Track C — Joint Assembly Identification Addendum" in html_text
    assert "Prior vs Posterior: Physical Assembly Parameters &amp; Identifiability" in html_text
    assert "Schur Conditional Q2 SD Gain by Parameter Group (mW)" in html_text
    assert "Gauge Shift Counterexample" in html_text
    assert "Negative Findings &amp; Failure Boundaries" in html_text
    assert "B2_preopt" in html_text
    assert "oracle_known_assembly" in html_text
    assert "Prior vs Posterior: Physical Assembly Parameters & Identifiability" in md_text
    assert "Gauge Shift Counterexample" in md_text
    assert report_main(["--input", str(tmp_path)]) == 0

    # Verify sample B3 trace replays bit-for-bit identically!
    replay_res = replay_trace_file(tmp_path / "sample_b3_trace.json")
    assert replay_res.passed is True
    assert replay_res.total_ticks > 0

    # Ensure FixedWindowOed2Planner & B2PreoptController expose clean names
    assert FixedWindowOed2Planner().name == "B3_oed2_fixed_window"
    assert B2PreoptController().name == "B2_preopt"
    assert res["output_dir"] == str(tmp_path)


def test_report_renders_full_assembly_prior_vs_posterior_section() -> None:
    """When BeliefSnapshot populates param_* fields, report renders Prior vs Posterior, compression, sensitivity & correlations."""
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(target_sd_w=0.20)
    truth, ledger = _make_full_truth_and_ledger(scenario)
    q2_true = np.asarray(truth.q2_true_w, dtype=np.float64)
    belief_full = _make_belief(
        tuple(q2_true.tolist()),
        tuple([0.12] * len(DEFAULT_T_GRID_K)),
        with_assembly_params=True,
    )
    out = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="ok",
        total_time_s=2000.0,
        belief=belief_full,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.5, 2.0, 2.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=1.0,
        decision_period_s=2.0,
    )
    pareto, summary = build_benchmark_analytics([out], [0.20], bootstrap_samples=100)
    manifest = {
        "git_sha": "deadbeef1234",
        "mode": "unit_test",
        "timestamp_utc": "2026-12-11T00:00:00Z",
        "target_sd_grid": [0.20],
        "scenario_parameters_qualification": "test_only",
    }
    html_text = render_html_report(manifest=manifest, summary=summary, pareto=pareto)
    md_text = render_markdown_report(manifest=manifest, summary=summary, pareto=pareto)

    for token in (
        "contact_g20",
        "cu_rrr",
        "cu_cp_scale",
        "background_b0",
        "rad_eps_a",
        "-0.620",
        "0.311",
        "185.00 mW",
        "MUST NOT be summed",
        "Gauge Shift Counterexample",
    ):
        assert token in html_text, f"Missing {token} in report.html"
        assert token in md_text, f"Missing {token} in report.md"
    assert summary["prior_vs_posterior_assembly"]["has_full_assembly_params"] is True
    assert set(summary["prior_vs_posterior_assembly"]["unidentifiable_params"]) == {"cu_rrr", "rad_eps_a"}


def test_schur_conditional_sd_gain_and_gauge_counterexample() -> None:
    """Verify Schur conditional SD gain formula and explicit Q2/background gauge invariance counterexample."""
    # Correlated 3x3 covariance: 1 Q2 variable + 2 correlated nuisance variables (g1, g2)
    cov = np.array(
        [
            [0.25, 0.16, 0.16],
            [0.16, 0.16, 0.14],
            [0.16, 0.14, 0.16],
        ],
        dtype=np.float64,
    )
    gains = compute_schur_conditional_sd_gain_mw(
        cov,
        n_q2=1,
        group_indices={"g1": [1], "g2": [2], "both": [1, 2]},
    )
    assert gains["g1"] > 0.0
    assert gains["g2"] > 0.0
    assert gains["both"] >= max(gains["g1"], gains["g2"]) - 1e-9
    # Correlated groups overlap -> sum of individual gains exceeds joint gain (non-additive!)
    assert gains["g1"] + gains["g2"] > gains["both"]

    # Explicit gauge shift counterexample: shifting Q2 and B0 by +0.50 W leaves N invariant
    gauge = run_gauge_shift_counterexample(PlantConfig(target_sd_w=0.15), shift_w=0.50)
    assert gauge["max_observable_net_diff_w"] == pytest.approx(0.0, abs=1e-12)
    assert gauge["long_wait"]["net_mean_sd_w"] < gauge["short_wait"]["net_mean_sd_w"]
    assert gauge["long_wait"]["q2_rmse_twin_b_w"] > 0.35
    assert gauge["long_wait"]["q2_certified_twin_b_at_target"] is False
    assert gauge["extra_wait_resolves_q2_bias"] is False


def test_evaluator_rejects_empty_and_single_sample_ledgers_and_unvisited_belief() -> None:
    """Regression for audit probes: empty ledger, 1-sample 182.64 K gap, and unvisited belief MUST FAIL."""
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(target_sd_w=0.20, target_resolution_k=5.0)
    # Full simulator truth reaching 4.5..290 K (must NOT rescue an empty or sparse ledger!)
    truth, _ = _make_full_truth_and_ledger(scenario, t_min_reached_k=4.5, t_max_reached_k=290.0)
    q2_true = tuple(truth.q2_true_w)
    tight_sd = tuple([0.05] * len(DEFAULT_T_GRID_K))

    # Probe A: Empty ledger + visited_mask = (False,) * 13 + unique_conversions = 0
    empty_ledger = ObservationLedger()
    belief_empty = BeliefSnapshot(
        now_s=100.0,
        unique_conversions=0,
        t_grid_k=DEFAULT_T_GRID_K,
        q2_mean_w=q2_true,
        q2_sd_w=tight_sd,
        qc_latest_mean_w=0.0,
        qc_latest_sd_w=0.1,
        net_latest_mean_w=0.0,
        net_latest_sd_w=0.1,
        background_mean_w=0.08,
        background_sd_w=0.05,
        visited_mask=tuple(False for _ in DEFAULT_T_GRID_K),
        nis_chi2=1.0,
        miscalibration_flag=False,
        covariance_inflated=False,
        relin_count=0,
        last_map_relin_s=0.0,
    )
    out_empty = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="probe_empty_ledger",
        stopping_status="target_reached",
        stopping_reason="bogus_empty_claim",
        total_time_s=100.0,
        belief=belief_empty,
        truth=truth,
        ledger=empty_ledger,
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.01,
    )
    assert out_empty.extra["external_certified"] is False
    assert out_empty.succeeded is False
    assert out_empty.false_confidence is True
    assert out_empty.domain_coverage_frac == 0.0
    assert out_empty.temp_resolution_k == pytest.approx(cfg.t_domain_max_k - cfg.t_domain_min_k)
    assert out_empty.extra["sim_min_t2_k"] == pytest.approx(4.5)
    assert out_empty.extra["obs_min_t2_k"] is None
    assert out_empty.extra["q2_recovered_range_k"] is None
    failures_empty = set(out_empty.extra["certification_failures"])
    assert "empty_ledger_observations" in failures_empty
    assert "temp_resolution_exceeds_target" in failures_empty
    assert "belief_extremes_unvisited" in failures_empty

    # Probe B: 1-sample ledger at T2 = 97.36 K -> gap to 280 K is 182.64 K (>> 5 K requirement!)
    one_sample_ledger = ObservationLedger()
    one_sample_ledger.ingest(
        [
            InputEvent(
                channel="T2",
                conversion_id=1,
                sample_time_s=1.0,
                available_time_s=1.0,
                aperture_s=0.05,
                value=97.36,
                unit="K",
            )
        ],
        now_s=1.0,
    )
    belief_one = _make_belief(q2_true, tight_sd, visited_mask=tuple(True for _ in DEFAULT_T_GRID_K))
    out_one = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="probe_single_sample",
        stopping_status="target_reached",
        stopping_reason="bogus_1sample_claim",
        total_time_s=100.0,
        belief=belief_one,
        truth=truth,
        ledger=one_sample_ledger,
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.01,
    )
    assert out_one.extra["external_certified"] is False
    assert out_one.succeeded is False
    assert out_one.false_confidence is True
    assert out_one.temp_resolution_k == pytest.approx(280.0 - 97.36, abs=1e-6)
    assert out_one.extra["sim_min_t2_k"] == pytest.approx(4.5)
    assert out_one.extra["obs_min_t2_k"] == pytest.approx(97.36)
    assert out_one.extra["q2_recovered_range_k"] is None or 4.5 not in out_one.extra["q2_recovered_knots_k"]
    failures_one = set(out_one.extra["certification_failures"])
    assert "empty_ledger_observations" in failures_one
    assert "temp_resolution_exceeds_target" in failures_one


def test_frozen_assembly_prior_estimator_runs_cleanly_with_sealed_windows() -> None:
    """Verify FrozenAssemblyPriorEstimator handles updated WindowSummary variance fields cleanly."""
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=45.0, target_sd_w=0.30)
    ctrl_frozen = B2PreoptController(
        freeze_assembly_prior=True,
        controller_name="fixed_assembly_prior",
    )
    ctrl_joint = B2PreoptController(
        freeze_assembly_prior=False,
        controller_name="joint_assembly_fixed_prog",
    )
    out_frozen, _ = run_closed_loop(scenario, cfg, ctrl_frozen)
    out_joint, _ = run_closed_loop(scenario, cfg, ctrl_joint)
    assert len(ctrl_frozen._estimator.windows) > 0
    assert out_frozen.mean_sd_q2_w > 0.0
    assert math.isfinite(out_frozen.mean_sd_q2_w)
    assert out_joint.mean_sd_q2_w > 0.0


def test_evaluator_rejects_endpoint_only_and_interior_gap_belief_masks() -> None:
    """Regression for coverage_probe.py: endpoints-only and interior-gap masks MUST FAIL certification."""
    scenario = make_benchmark_scenarios()[0]
    truth, ledger = _make_full_truth_and_ledger(scenario, t_min_reached_k=4.5, t_max_reached_k=290.0)
    n = len(truth.q2_true_w)
    q2_est = tuple(x + 0.02 for x in truth.q2_true_w)
    tight_sd = (0.05,) * n
    cfg = PlantConfig()

    # 1. Control: all 13 knots visited -> certified & succeeded
    out_ctrl = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="probe_control",
        total_time_s=400.0,
        belief=_make_belief(q2_est, tight_sd, visited_mask=(True,) * n),
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=1.0,
        decision_period_s=2.0,
    )
    assert out_ctrl.succeeded is True
    assert out_ctrl.extra["external_certified"] is True
    assert out_ctrl.false_confidence is False
    assert out_ctrl.extra["obs_domain_coverage_frac"] >= 0.95
    assert out_ctrl.extra["belief_visited_domain_coverage_frac"] == pytest.approx(1.0)
    assert out_ctrl.extra["q2_recovered_domain_coverage_frac"] == pytest.approx(1.0)
    assert out_ctrl.extra["q2_recovered_max_interior_gap_k"] == 0.0
    assert out_ctrl.extra["certification_failures"] == []

    # 2. Only endpoints visited (exact coverage_probe.py counterexample) -> MUST FAIL!
    mask_endpoints = (True,) + (False,) * (n - 2) + (True,)
    out_end = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="probe_endpoints_only",
        total_time_s=400.0,
        belief=_make_belief(q2_est, tight_sd, visited_mask=mask_endpoints),
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=1.0,
        decision_period_s=2.0,
    )
    assert out_end.succeeded is False
    assert out_end.extra["external_certified"] is False
    assert out_end.false_confidence is True
    assert out_end.extra["obs_domain_coverage_frac"] >= 0.95
    assert out_end.extra["q2_recovered_domain_coverage_frac"] < 0.20
    assert out_end.extra["q2_recovered_max_interior_gap_k"] > 200.0
    fails_end = set(out_end.extra["certification_failures"])
    assert "q2_recovered_coverage_below_threshold" in fails_end
    assert "q2_interior_unrecovered_gap" in fails_end
    assert "belief_visited_coverage_below_threshold" in fails_end

    # 3. Interior gap variant: missing middle 4 knots [30, 45, 70, 110 K] -> MUST FAIL!
    mask_mid_gap = tuple(not (30.0 <= t <= 110.0) for t in DEFAULT_T_GRID_K)
    out_mid = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="probe_mid_gap",
        total_time_s=400.0,
        belief=_make_belief(q2_est, tight_sd, visited_mask=mask_mid_gap),
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=1.0,
        decision_period_s=2.0,
    )
    assert out_mid.succeeded is False
    assert out_mid.extra["external_certified"] is False
    assert out_mid.false_confidence is True
    assert out_mid.extra["q2_recovered_domain_coverage_frac"] < 0.70
    assert out_mid.extra["q2_recovered_max_interior_gap_k"] > 100.0
    fails_mid = set(out_mid.extra["certification_failures"])
    assert "q2_recovered_coverage_below_threshold" in fails_mid
    assert "q2_interior_unrecovered_gap" in fails_mid


def test_evaluator_rejects_nan_and_fabricated_prior_and_verifies_replay_provenance() -> None:
    """Regression for review-04/release.py: NaN mean, nonpositive SD, fabricated prior, and replay provenance."""
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig()
    truth, ledger = _make_full_truth_and_ledger(scenario, t_min_reached_k=4.5, t_max_reached_k=290.0)

    # 1. Fabricated prior-only snapshot with manually overwritten tight SD (exact release.py pattern)
    prior_snap = SequentialBayesianEstimator(cfg).snapshot()
    fake = replace(
        prior_snap,
        now_s=3000.0,
        q2_sd_w=(0.10,) * len(DEFAULT_T_GRID_K),
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        unique_conversions=ledger.unique_count,
    )
    out_fake = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="fabricated_prior",
        stopping_status="target_reached",
        stopping_reason="fabricated",
        total_time_s=3000.0,
        belief=fake,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_fake.succeeded is False
    assert out_fake.extra["external_certified"] is False
    assert out_fake.false_confidence is True
    assert "unbacked_fabricated_belief" in out_fake.extra["certification_failures"]

    # 2. NaN in q2_mean_w MUST NOT bypass numeric comparisons
    bad_nan = replace(fake, q2_mean_w=(float("nan"),) + fake.q2_mean_w[1:])
    out_nan = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="fabricated_nan",
        stopping_status="target_reached",
        stopping_reason="nan_claim",
        total_time_s=3000.0,
        belief=bad_nan,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_nan.succeeded is False
    assert out_nan.extra["external_certified"] is False
    assert out_nan.false_confidence is True
    nan_fails = set(out_nan.extra["certification_failures"])
    assert "nonfinite_or_invalid_belief" in nan_fails
    assert "rmse_exceeds_1.5x_target" in nan_fails

    # 3. Nonpositive SD and conversions > ledger count rejected
    bad_sd = replace(
        _make_belief(tuple(truth.q2_true_w), (0.0,) + (0.05,) * (len(DEFAULT_T_GRID_K) - 1)),
        unique_conversions=ledger.unique_count + 5,
    )
    out_bad_sd = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="invalid_sd",
        stopping_status="target_reached",
        stopping_reason="zero_sd",
        total_time_s=3000.0,
        belief=bad_sd,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_bad_sd.succeeded is False
    assert "nonfinite_or_invalid_belief" in out_bad_sd.extra["certification_failures"]
    assert "belief_conversions_exceed_ledger" in out_bad_sd.extra["certification_failures"]

    # 4. verify_release_by_replay: passes on genuine SequentialBayesianEstimator run, fails on fake
    cfg_short = PlantConfig(dt_control_s=0.2, max_horizon_s=30.0, target_sd_w=0.25)
    plant = CoupledCryoPlant(scenario, cfg_short)
    st = plant.state()
    ld_short = ObservationLedger()
    est_real = SequentialBayesianEstimator(cfg_short)
    applied_powers: list[tuple[float, float]] = []
    for _ in range(150):
        ev_new = ld_short.ingest(plant.observe(), st.now_s)
        applied_powers.append((st.now_s, st.last_applied_power_w))
        est_real.update(st, ev_new, ld_short)
        st = plant.advance(0.0, dt_s=cfg_short.dt_control_s)
    real_snap = est_real.snapshot()
    rep_ok = verify_release_by_replay(ld_short, applied_powers, cfg_short, real_snap)
    assert rep_ok["passed"] is True
    assert rep_ok["max_mean_diff_w"] == pytest.approx(0.0, abs=1e-12)
    assert rep_ok["min_sd_ratio_vs_replay"] == pytest.approx(1.0, abs=1e-12)
    assert rep_ok["max_sd_ratio_vs_replay"] == pytest.approx(1.0, abs=1e-12)
    rep_bad = verify_release_by_replay(ld_short, applied_powers, cfg_short, fake)
    assert rep_bad["passed"] is False
    assert len(rep_bad["reasons"]) >= 1

    # 5. Strict numerical parity: +45 mW shift OR 0.86x SD scaling MUST be rejected!
    shifted_45mw = replace(
        real_snap,
        q2_mean_w=tuple(x + 0.045 for x in real_snap.q2_mean_w),
    )
    rep_shift = verify_release_by_replay(ld_short, applied_powers, cfg_short, shifted_45mw)
    assert rep_shift["passed"] is False
    assert any("q2_mean_diverges_from_replay" in r for r in rep_shift["reasons"])

    scaled_sd_086 = replace(
        real_snap,
        q2_sd_w=tuple(0.86 * s for s in real_snap.q2_sd_w),
    )
    rep_sd = verify_release_by_replay(ld_short, applied_powers, cfg_short, scaled_sd_086)
    assert rep_sd["passed"] is False
    assert any("q2_sd_understated_vs_replay" in r for r in rep_sd["reasons"])

    # 6. Copied-M2-diagnostics fabrication (real nis_chi2/param_post_sd/qc + fake q2_mean/q2_sd)
    # MUST be rejected by BOTH evaluate_release_against_truth AND default evaluate_belief_against_truth!
    copied_diag_fake = replace(
        real_snap,
        q2_mean_w=prior_snap.q2_mean_w,
        q2_sd_w=(0.10,) * len(DEFAULT_T_GRID_K),
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        unique_conversions=ledger.unique_count,
    )
    out_rel = evaluate_release_against_truth(
        scenario=scenario,
        config=cfg_short,
        method="copied_diag_fake",
        stopping_status="target_reached",
        stopping_reason="copied_diagnostics",
        total_time_s=30.0,
        belief=copied_diag_fake,
        truth=truth,
        ledger=ld_short,
        applied_powers=applied_powers,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_rel.succeeded is False
    assert out_rel.extra["external_certified"] is False
    assert out_rel.false_confidence is True
    assert "provenance_replay_mismatch" in out_rel.extra["certification_failures"]
    assert "unbacked_fabricated_belief" in out_rel.extra["certification_failures"]

    # Even in default evaluate_belief_against_truth (without replay), copied-M2-diagnostics fake fails!
    out_def = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="copied_diag_fake_default",
        stopping_status="target_reached",
        stopping_reason="copied_diagnostics",
        total_time_s=3000.0,
        belief=copied_diag_fake,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
    )
    assert out_def.succeeded is False
    assert out_def.extra["external_certified"] is False
    assert out_def.false_confidence is True
    assert "unbacked_fabricated_belief" in out_def.extra["certification_failures"]


def test_shadow_replay_analytic_case_branch_power_and_contact_flow(tmp_path: Path) -> None:
    """Shadow-mode journal v1 replay on analytic_case(): U*I*sign, Tf_check, null mass refusal, contact_flow."""
    from tools.contact_flow.examples import analytic_case

    journal, passport = analytic_case()

    # 1. Valid analytic_case with negative current_sign polarity (-1 * -0.5 A * 4 V = +2 W)
    j_neg = copy.deepcopy(journal)
    p_neg = copy.deepcopy(passport)
    p_neg["branches"][0]["current_sign"] = -1
    for rec in j_neg["records"]:
        if rec["channel"] == "I_sense" and rec["value"] is not None:
            rec["value"] = -float(rec["value"])
    # Inject reserved Tf_check record to prove strict quarantine BEFORE ObservationLedger
    j_neg["channels"]["Tf_check"] = dict(j_neg["channels"]["Tf"])
    j_neg["records"].append(
        {
            "channel": "Tf_check",
            "t_s": 5.0,
            "aperture_start_s": 5.0,
            "aperture_end_s": 5.0,
            "available_at_s": 5.0,
            "value": 292.0,
            "quality": "good",
        }
    )

    out_ok = tmp_path / "shadow_analytic"
    summary = run_journal_shadow_replay_objects(
        j_neg,
        p_neg,
        out_ok,
        target_window_s=6.0,
    )
    assert summary["quarantined_tf_check_records"] == 1
    assert summary["hardware_enabled"] is False
    assert "Unknown" in summary["off_ab_status"]
    assert summary["windows_sealed"] >= 1
    assert summary["contact_flow_comparison"]["total_windows"] > 0
    assert summary["contact_flow_comparison"]["determined_windows"] > 0
    for fname in ("shadow_summary.json", "shadow_report.md", "window_residuals.csv", "receipt.json"):
        assert (out_ok / fname).is_file(), f"Missing shadow artifact {fname}"
    receipt = json.loads((out_ok / "receipt.json").read_text(encoding="utf-8"))
    assert "shadow_summary.json" in receipt["output_sha256"]
    assert "Unknown" in receipt["off_ab_status"]

    # Write-once protection: re-running into non-empty output dir MUST raise FileExistsError
    with pytest.raises(FileExistsError):
        run_journal_shadow_replay_objects(j_neg, p_neg, out_ok)

    # 2. Negative dissipative heater power (wrong sign!) MUST be rejected
    p_wrong_sign = copy.deepcopy(passport)
    p_wrong_sign["branches"][0]["current_sign"] = -1
    with pytest.raises(ValueError, match="negative_dissipative_heater_power"):
        run_journal_shadow_replay_objects(journal, p_wrong_sign, tmp_path / "shadow_wrong_sign")

    # 3. Passport referencing Tf_check MUST be refused
    p_bad_tf = copy.deepcopy(passport)
    p_bad_tf["temperatures"]["Tf"] = "Tf_check"
    j_with_tf = copy.deepcopy(journal)
    j_with_tf["channels"]["Tf_check"] = dict(j_with_tf["channels"]["Tf"])
    with pytest.raises(ValueError, match="Tf_check_forbidden_in_passport"):
        run_journal_shadow_replay_objects(j_with_tf, p_bad_tf, tmp_path / "shadow_bad_tf")

    # 4. Passport with mass_kg: null refused unless --provisional-prior-masses is passed
    p_null_mass = copy.deepcopy(passport)
    p_null_mass["parts"][0]["mass_kg"] = None
    p_null_mass["background"]["status"] = "unknown"
    p_null_mass["background"]["constant_W"] = None
    p_null_mass["uncertainty"]["kind"] = "unknown"
    p_null_mass["uncertainty"]["parameters"] = []
    with pytest.raises(ValueError, match="unconfirmed_passport_masses_or_models"):
        run_journal_shadow_replay_objects(journal, p_null_mass, tmp_path / "shadow_null_refuse")

    out_prov = tmp_path / "shadow_null_provisional"
    sum_prov = run_journal_shadow_replay_objects(
        journal,
        p_null_mass,
        out_prov,
        provisional_prior_masses=True,
    )
    assert sum_prov["provisional_stamp"] == "PROVISIONAL_UNCONFIRMED_MASSES"
    assert sum_prov["q2_qualification"] == "prior_conditional_only"
    assert "PROVISIONAL_UNCONFIRMED_MASSES" in (out_prov / "shadow_report.md").read_text(encoding="utf-8")


def test_shadow_replay_c1_rehearsal_tf_check_quarantine_and_holdout_isolation(tmp_path: Path) -> None:
    """End-to-end tabular shadow replay on _c1_rehearsal with Tf_check quarantine & cooldown cutoff."""
    import _c1_rehearsal

    rehearsal_dir = tmp_path / "rehearsal_inputs"
    paths = _c1_rehearsal.make_rehearsal(rehearsal_dir)

    out_dir = tmp_path / "c1_shadow_out"
    rc = replay_main(
        [
            "--journal",
            str(paths["tabular"]),
            "--format",
            "tabular",
            "--mapping",
            str(paths["mapping"]),
            "--passport",
            str(paths["passport"]),
            "--cooldown-end-s",
            "2160",
            "--target-window-s",
            "12.0",
            "--output",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "shadow_summary.json").read_text(encoding="utf-8"))
    assert summary["quarantined_tf_check_records"] > 0
    assert summary["excluded_cooldown_records"] > 0
    assert summary["cooldown_end_s"] == pytest.approx(2160.0)
    assert summary["windows_sealed"] > 20
    assert summary["t1_summary"]["count"] > 0
    assert summary["contact_flow_comparison"]["total_windows"] > 0
    assert summary["prior_vs_posterior_assembly"]["has_full_assembly_params"] is True
    assert len(summary["prior_vs_posterior_assembly"]["q2_conditional_sd_gain_by_group_mw"]) > 0

    # Verify window_residuals.csv and receipt.json hashes exist and match
    with (out_dir / "window_residuals.csv").open("r", encoding="utf-8") as f:
        res_rows = list(csv.DictReader(f))
    assert len(res_rows) == summary["windows_sealed"]
    assert any(r["spans_gap_or_bad"] == "True" for r in res_rows)

    # Also verify Python API run_journal_shadow_replay with --exclude-intervals works cleanly
    out_excl = tmp_path / "c1_shadow_excl"
    sum_excl = run_journal_shadow_replay(
        paths["tabular"],
        paths["passport"],
        out_excl,
        input_format="tabular",
        mapping_path=paths["mapping"],
        exclude_intervals=[[2584.0, 4504.0]],
        target_window_s=12.0,
    )
    assert sum_excl["excluded_interval_records"] > 0
    assert sum_excl["quarantined_tf_check_records"] > 0
