"""Tests for OED2 M6: evaluator, replay determinism, two-track benchmark, and HTML/MD reports."""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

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
    SnodgrassM2Controller,
    _reevaluate_non_adaptive_for_target_sd,
    _TerminalZeroLoadSettleFSM,
    build_benchmark_analytics,
    build_controller,
    build_paired_screen_controllers,
    run_benchmark,
)
from formal.adaptive_oed.contracts import (
    AssemblyPriorSpec,
    BeliefSnapshot,
    BenchmarkScenario,
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    SettlementWitness,
    StoppingDecision,
    TruthReference,
)
from formal.adaptive_oed.evaluator import (
    Z_90,
    _interp_frozen_q2_and_sd,
    _predict_frozen_net_cooling_and_sd,
    compute_achievability_map,
    compute_continuous_domain_coverage,
    compute_schur_conditional_sd_gain_mw,
    evaluate_belief_against_truth,
    evaluate_release_against_truth,
    outcome_to_flat_dict,
    resolve_controller_protocol_profile,
    run_closed_loop,
    run_gauge_shift_counterexample,
    run_terminal_stationary_shelves_post_freeze,
    serialize_control_action,
    serialize_input_event,
    serialize_plant_state,
    validate_settlement_witness,
    verify_closed_loop_decisions_by_replay,
    verify_release_by_replay,
)
from formal.adaptive_oed.inference import (
    IDX_B0,
    IDX_LN_RAD,
    N_ASSEMBLY_PARAMS,
    SequentialBayesianEstimator,
    q2_basis_weights,
)
from formal.adaptive_oed.physics import DEFAULT_T_GRID_K, true_q2_curve_w
from formal.adaptive_oed.planner import B3FrozenPlanner, Oed2Planner, PlannerConfig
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
        applied_powers=[(float(i), 1.0) for i in range(1, 31)],
        branch_powers=[(float(i), 0.5, 0.5) for i in range(1, 31)],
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
        "Snodgrass_deriv",
        "B0_stationary_with_m2_bayes",
        "B1_free_with_m2_bayes",
        "B2_cvtl_with_m2_bayes",
        "Snodgrass_deriv_with_m2_bayes",
        "B2_preopt",
        "fixed_assembly_prior",
        "joint_assembly_fixed_prog",
        "B3_frozen",
        "B3_oed2_fixed_window",
        "B3_oed2",
    }

    # Verify outcomes CSV matches JSON count:
    # 3 scenarios * 2 target_sds * (14 controller methods + 1 evaluator-only oracle_known_assembly) = 90
    outcomes_json = json.loads((tmp_path / "outcomes.json").read_text(encoding="utf-8"))
    with (tmp_path / "outcomes.csv").open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(outcomes_json) == 90
    assert len(csv_rows) == 90
    assert all(r["scenario_params_qualification"] == "test_only" for r in csv_rows)
    assert "rmse_vs_path_q2_w" in csv_rows[0]
    assert "physical_regime_departure_rms_w" in csv_rows[0]
    assert "strictly_continuous_positive" in csv_rows[0]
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
    assert "achievability_map" in summary
    assert len(summary["achievability_map"]["bands"]) == 4
    assert "gauge_counterexample" in summary
    assert summary["gauge_counterexample"]["extra_wait_resolves_q2_bias"] is False
    assert all("restricted_mean_time_s" in row for row in summary["tracks"]["shared_m2_estimator"])
    assert len(summary["negative_findings"]) > 0
    lat_by_m = {row["method"]: row for row in summary["latency"]}
    assert lat_by_m["B3_oed2"]["dt_control_s"] == pytest.approx(0.2)
    assert lat_by_m["B3_oed2"]["decision_period_s"] == pytest.approx(5.0)
    assert lat_by_m["B3_frozen"]["decision_period_s"] == pytest.approx(5.0)
    assert lat_by_m["Snodgrass_deriv_with_m2_bayes"]["decision_period_s"] == pytest.approx(5.0)
    assert lat_by_m["B2_preopt"]["decision_period_s"] == pytest.approx(5.0)
    assert lat_by_m["B1_free"]["decision_period_s"] is None

    # Verify HTML & MD report contents and standalone report CLI regeneration
    html_text = (tmp_path / "report.html").read_text(encoding="utf-8")
    md_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "Track A — Shared M2 Bayesian Estimator" in html_text
    assert "Track B — Native Estimator Pipelines" in html_text
    assert "Track C — Joint Assembly Identification Addendum" in html_text
    assert "Prior vs Posterior: Physical Assembly Parameters &amp; Identifiability" in html_text
    assert "Achievability Map by Temperature Band" in html_text
    assert "RMTC" in html_text
    assert "T_min_initial [K]" in html_text
    assert "Physical Departure [mW]" in html_text
    assert "Protocol Adherence" in html_text
    assert "Snodgrass_deriv" in html_text
    assert "B3_frozen" in html_text
    assert "Schur Conditional Q2 SD Gain by Parameter Group (mW)" in html_text
    assert "Gauge Shift Counterexample" in html_text
    assert "Negative Findings &amp; Failure Boundaries" in html_text
    assert "B2_preopt" in html_text
    assert "oracle_known_assembly" in html_text
    assert "Prior vs Posterior: Physical Assembly Parameters & Identifiability" in md_text
    assert "Achievability Map by Temperature Band" in md_text
    assert "Gauge Shift Counterexample" in md_text
    assert report_main(["--input", str(tmp_path)]) == 0

    # Verify sample B3 trace replays bit-for-bit identically!
    replay_res = replay_trace_file(tmp_path / "sample_b3_trace.json")
    assert replay_res.passed is True
    assert replay_res.total_ticks > 0

    # Ensure FixedWindowOed2Planner, B2PreoptController & SnodgrassM2Controller expose clean names
    assert FixedWindowOed2Planner().name == "B3_oed2_fixed_window"
    assert B2PreoptController().name == "B2_preopt"
    assert SnodgrassM2Controller().name == "Snodgrass_deriv_with_m2_bayes"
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
        applied_powers=[(float(i), 1.0) for i in range(1, 31)],
        branch_powers=[(float(i), 0.5, 0.5) for i in range(1, 31)],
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
        applied_powers=[(float(i), 1.0) for i in range(1, 31)],
        branch_powers=[(float(i), 0.5, 0.5) for i in range(1, 31)],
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

    # Analytic toy case uses constant_cp=10 J/(kg*K), so strict inventory check refuses unless provisional flag is set
    with pytest.raises(ValueError, match="unsupported_passport_material_model"):
        run_journal_shadow_replay_objects(
            j_neg,
            p_neg,
            tmp_path / "shadow_analytic_refuse",
            target_window_s=6.0,
        )

    out_ok = tmp_path / "shadow_analytic"
    summary = run_journal_shadow_replay_objects(
        j_neg,
        p_neg,
        out_ok,
        provisional_prior_masses=True,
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
        run_journal_shadow_replay_objects(
            j_neg, p_neg, out_ok, provisional_prior_masses=True
        )

    # 2. Negative dissipative heater power (wrong sign!) MUST be rejected
    p_wrong_sign = copy.deepcopy(passport)
    p_wrong_sign["branches"][0]["current_sign"] = -1
    with pytest.raises(ValueError, match="negative_dissipative_heater_power"):
        run_journal_shadow_replay_objects(
            journal,
            p_wrong_sign,
            tmp_path / "shadow_wrong_sign",
            provisional_prior_masses=True,
        )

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
    assert "PROVISIONAL_UNCONFIRMED_MASSES" in str(sum_prov["provisional_stamp"])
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
            "--provisional-prior-masses",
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

    # Verify window_residuals.csv and receipt.json hashes exist and match;
    # hardened pre-sealing max_gap_s prevents gap-bridged windows from being sealed.
    with (out_dir / "window_residuals.csv").open("r", encoding="utf-8") as f:
        res_rows = list(csv.DictReader(f))
    assert len(res_rows) == summary["windows_sealed"]
    assert summary["windows_spanning_gap_or_bad"] == 0
    assert all(r["spans_gap_or_bad"] == "False" for r in res_rows)

    # Also verify Python API run_journal_shadow_replay with --exclude-intervals works cleanly
    out_excl = tmp_path / "c1_shadow_excl"
    sum_excl = run_journal_shadow_replay(
        paths["tabular"],
        paths["passport"],
        out_excl,
        input_format="tabular",
        mapping_path=paths["mapping"],
        exclude_intervals=[[2584.0, 4504.0]],
        provisional_prior_masses=True,
        target_window_s=12.0,
    )
    assert sum_excl["excluded_interval_records"] > 0
    assert sum_excl["quarantined_tf_check_records"] > 0


# ---------------------------------------------------------------------------
# Stage 2B Tests: 3-Metric Split, TRIP Forwarding, Continuity & Achievability,
# Post-Freeze Terminal Shelves, Custom Prior Forwarding, Multiprocess Smoke
# ---------------------------------------------------------------------------


def test_evaluator_three_metric_regime_split_on_memory_and_t1_coupling() -> None:
    """3-metric evaluator split separates path reconstruction RMSE from physical regime departure."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    for sid in ("stress_04_strong_memory", "stress_07_t1_direct_coupling"):
        sc = scenarios[sid]
        cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=120.0, target_sd_w=0.25)
        ctrl = B2PreoptController(controller_name="B2_preopt")
        out, _ = run_closed_loop(sc, cfg, ctrl, record_trace=False)

        split = out.extra["regime_split"]
        assert split["n_path_knots"] >= 1
        assert math.isfinite(split["rmse_vs_path_q2_w"])
        assert math.isfinite(split["bias_vs_path_q2_w"])
        assert math.isfinite(split["physical_regime_departure_rms_w"])
        assert math.isfinite(split["physical_regime_departure_max_w"])
        # Memory or T1-coupling induces strictly non-zero physical departure from stationary Q2_ref!
        assert split["physical_regime_departure_rms_w"] > 0.0
        assert split["physical_regime_departure_max_w"] >= split["physical_regime_departure_rms_w"]

        # Flat CSV export exposes all four 3-metric split columns cleanly
        flat = outcome_to_flat_dict(out)
        assert flat["rmse_vs_path_q2_w"] == pytest.approx(split["rmse_vs_path_q2_w"])
        assert flat["bias_vs_path_q2_w"] == pytest.approx(split["bias_vs_path_q2_w"])
        assert flat["physical_regime_departure_rms_w"] == pytest.approx(
            split["physical_regime_departure_rms_w"]
        )
        assert flat["physical_regime_departure_max_w"] == pytest.approx(
            split["physical_regime_departure_max_w"]
        )


def test_evaluator_forwards_actuator_mode_trip_to_plant_and_trace() -> None:
    """actuator_mode='TRIP' is forwarded to plant.advance (immediate 0 W cutoff) and serialized in trace."""

    class _TripAtTick5Controller:
        name = "test_trip_ctrl"
        decision_period_s = 0.2

        def __init__(self) -> None:
            self._cfg = PlantConfig()
            self._est = SequentialBayesianEstimator(self._cfg)
            self._tick = 0

        def reset(self, config: PlantConfig) -> None:
            self._cfg = config
            self._est = SequentialBayesianEstimator(config)
            self._tick = 0

        def step(
            self,
            state: PlantState,
            new_events: list[InputEvent],
            ledger: ObservationLedger,
        ) -> ControlAction:
            self._est.update(state, new_events, ledger)
            self._tick += 1
            if self._tick <= 5:
                return ControlAction(
                    power_w=10.0,
                    mode="active_probe",
                    reason="warm_track",
                    menu_id="warm_track",
                    stopping_decision=None,
                    actuator_mode="TRACK",
                )
            return ControlAction(
                power_w=0.0,
                mode="safe_fallback",
                reason="emergency_trip",
                menu_id="emergency_trip",
                stopping_decision=None,
                actuator_mode="TRIP",
            )

        def belief(self) -> BeliefSnapshot:
            return self._est.snapshot()

    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=2.0, target_sd_w=0.25)
    out, trace = run_closed_loop(scenario, cfg, _TripAtTick5Controller(), record_trace=True)
    assert len(trace) >= 8

    # Before tick 5: TRACK mode ramps applied power > 0 W
    assert trace[0]["action"]["actuator_mode"] == "TRACK"
    assert trace[4]["action"]["actuator_mode"] == "TRACK"
    # Tick 5 (index 5) issues TRIP -> plant immediately cuts applied power to 0.0 W bypassing slew-down!
    assert trace[5]["action"]["actuator_mode"] == "TRIP"
    assert trace[6]["state"]["last_applied_power_w"] == pytest.approx(0.0, abs=1e-12)
    assert trace[7]["state"]["last_applied_power_w"] == pytest.approx(0.0, abs=1e-12)
    assert out.total_time_s > 0.0


def test_evaluator_continuity_audit_and_achievability_map() -> None:
    """Continuity audit and 4-band achievability map (incl. Watt-reference bounds) populate outcome.extra & CSV."""
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=60.0, target_sd_w=0.25)
    ctrl = SnodgrassM2Controller()
    out, _ = run_closed_loop(scenario, cfg, ctrl, record_trace=False)

    audit = out.extra["continuity_audit"]
    assert "strictly_continuous_positive" in audit
    assert "zero_drop_count" in audit
    assert "abrupt_step_count" in audit
    assert "max_abs_slew_w_per_s" in audit

    amap = out.extra["achievability_map"]
    bands_by_label = {b["band"]: b for b in amap["bands"]}
    assert set(bands_by_label.keys()) == {"280-300 K", "20-280 K", "6-20 K", "3-6 K"}
    for bdata in bands_by_label.values():
        assert "watt_ref_gain_sd_bounds_mw" in bdata
        assert set(bdata["watt_ref_gain_sd_bounds_mw"].keys()) == {
            "gain_0.25pct_mw",
            "gain_0.50pct_mw",
            "gain_1.00pct_mw",
        }
        assert "mean_sd_mw" in bdata
        assert "visited_knot_frac" in bdata

    # Direct compute_achievability_map call with estimator windows populates cold_tail diagnostics
    truth, _ = _make_full_truth_and_ledger(scenario)
    amap_direct = compute_achievability_map(
        ctrl.belief(),
        truth,
        cfg,
        windows=ctrl._estimator.windows,
    )
    assert "cold_tail" in amap_direct
    assert amap_direct["cold_tail"] is not None
    assert "n_fit_windows" in amap_direct["cold_tail"]
    assert "has_4p2k_support" in amap_direct["cold_tail"]

    flat = outcome_to_flat_dict(out)
    assert flat["strictly_continuous_positive"] == audit["strictly_continuous_positive"]
    assert flat["zero_drop_count"] == audit["zero_drop_count"]
    assert flat["abrupt_step_count"] == audit["abrupt_step_count"]


def _build_producer_settled_six_phase_run(
    scenario: Any | None = None,
    *,
    t_init_k: float = 3.2,
    active_power_w: float = 0.6,
    active_steps: int = 30,
    ramp_steps: int = 15,
    max_settle_ticks: int = 2500,
    noiseless: bool = True,
    match_env_t1_k: float | None = 40.0,
    match_env_t_screen_k: float | None = 45.0,
    mark_all_visited: bool = True,
) -> dict[str, Any]:
    """Generate a genuine producer-computed 6-phase settled run (`_TerminalZeroLoadSettleFSM`).

    Produces self-consistent `plant`, `ledger`, `estimator`, `applied_powers`, `branch_powers`,
    `lifecycle_events`, `settlement_witness`, `settlement_belief`, and `planner_cfg` with
    zero hand-fabricated witness numbers.
    """
    base_sc = scenario if scenario is not None else make_benchmark_scenarios()[0]
    if noiseless:
        sc = replace(
            base_sc,
            white_noise_k=0.0,
            ou_noise_k=0.0,
            gm_ripple_amp_k=0.0,
            screen_init_k=float(match_env_t_screen_k)
            if match_env_t_screen_k is not None
            else float(base_sc.screen_final_k),
            screen_final_k=float(match_env_t_screen_k)
            if match_env_t_screen_k is not None
            else float(base_sc.screen_final_k),
        )
    else:
        sc = base_sc

    cfg = PlantConfig(t_init_k=float(t_init_k), dt_control_s=0.2, max_horizon_s=2000.0, target_sd_w=0.25)
    raw_plant = CoupledCryoPlant()
    st = raw_plant.reset(sc, cfg)
    if match_env_t1_k is not None:
        raw_plant._t1_k = float(match_env_t1_k)
    if match_env_t_screen_k is not None:
        raw_plant._t_screen_k = float(match_env_t_screen_k)

    class _MatchedEnvPlant:
        def __init__(self, inner: CoupledCryoPlant) -> None:
            self._inner = inner
            self.advance_powers: list[float] = []

        def state(self) -> Any:
            return self._inner.state()

        def advance(self, power_w: float, **kwargs: Any) -> Any:
            self.advance_powers.append(float(power_w))
            return self._inner.advance(power_w, **kwargs)

        def observe(self) -> list[Any]:
            out = []
            for ev in self._inner.observe():
                val = float(ev.value)
                if ev.channel == "T1" and match_env_t1_k is not None:
                    val = float(match_env_t1_k)
                elif ev.channel == "T_screen" and match_env_t_screen_k is not None:
                    val = float(match_env_t_screen_k)
                out.append(replace(ev, value=val) if val != ev.value else ev)
            return out

        def truth_for_evaluator(self) -> Any:
            return self._inner.truth_for_evaluator()

    proxy = _MatchedEnvPlant(raw_plant)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    fsm = _TerminalZeroLoadSettleFSM(off_threshold_w=1e-6)
    pcfg = PlannerConfig()

    applied_powers: list[tuple[float, float]] = []
    branch_powers: list[tuple[float, float, float]] = []
    phases_seen: list[str] = ["PRE_ENGAGE"]
    engage_time_s: float | None = None
    ramp_begin_s: float | None = None
    zero_confirmed_s: float | None = None
    base_settled_s: float | None = None
    witness: SettlementWitness | None = None
    settle_belief: BeliefSnapshot | None = None

    total_pre = active_steps + ramp_steps
    for step_idx in range(total_pre + max_settle_ticks):
        evs = ledger.ingest(proxy.observe(), st.now_s)
        est.update(st, evs, ledger)
        fsm.observe_events(evs)
        now_t = float(st.now_s)
        applied_powers.append((now_t, float(st.last_applied_power_w)))
        branch_powers.append((now_t, float(st.power_a_w), float(st.power_b_w)))

        if step_idx < active_steps:
            frac_up = float(step_idx + 1) / float(max(active_steps, 1))
            p_cmd = float(active_power_w) * (0.25 + 0.75 * frac_up)
            if engage_time_s is None and float(st.last_applied_power_w) >= 0.05:
                engage_time_s = now_t
                phases_seen.append("ACTIVE_CONTINUOUS_HEATING")
        elif step_idx < total_pre:
            frac = 1.0 - float(step_idx - active_steps + 1) / float(max(ramp_steps, 1))
            p_cmd = max(0.0, float(active_power_w) * frac)
            if ramp_begin_s is None:
                ramp_begin_s = now_t
                phases_seen.append("TERMINAL_RAMP_DOWN")
        else:
            p_cmd = 0.0
            a_off = abs(float(st.power_a_w)) <= 1e-6
            b_off = abs(float(st.power_b_w)) <= 1e-6
            p_off = abs(float(st.last_applied_power_w)) <= 1e-6
            if zero_confirmed_s is None and a_off and b_off and p_off:
                zero_confirmed_s = now_t
                fsm.phase = "ZERO_LOAD_COOLDOWN_SETTLE"
                fsm.zero_confirmed_at_s = now_t
                fsm._clear_zl_buffers()
                fsm._ingest_zl_events(evs)
                phases_seen.append("ZERO_LOAD_COOLDOWN_SETTLE")
            if zero_confirmed_s is not None:
                w_now = fsm._evaluate_zero_load_settlement(
                    state=st,
                    live_belief=est.snapshot(),
                    config=cfg,
                    estimator=est,
                    planner_cfg=pcfg,
                )
                if w_now.settled:
                    witness = w_now
                    settle_belief = est.snapshot()
                    base_settled_s = now_t
                    phases_seen.append("BASE_SETTLED")
                    phases_seen.append("RUN_COMPLETE")
                    break

        st = proxy.advance(p_cmd, dt_s=cfg.dt_control_s, actuator_mode="TRACK")

    assert witness is not None and witness.settled is True
    assert settle_belief is not None
    if mark_all_visited:
        est._cached_snapshot = replace(est.snapshot(), visited_mask=(True,) * len(DEFAULT_T_GRID_K))
        settle_belief = replace(settle_belief, visited_mask=(True,) * len(DEFAULT_T_GRID_K))

    lifecycle_events = {
        "phases_seen": phases_seen,
        "engage_time_s": engage_time_s,
        "ramp_begin_s": ramp_begin_s,
        "zero_confirmed_s": zero_confirmed_s,
        "base_settled_s": base_settled_s,
        "trip_time_s": None,
        "stop_time_s": float(st.now_s),
        "trip_count": 0,
        "uses_6phase_lifecycle": True,
    }
    return {
        "scenario": sc,
        "config": cfg,
        "plant": proxy,
        "raw_plant": raw_plant,
        "ledger": ledger,
        "estimator": est,
        "applied_powers": applied_powers,
        "branch_powers": branch_powers,
        "lifecycle_events": lifecycle_events,
        "witness": witness,
        "settle_belief": settle_belief,
        "planner_cfg": pcfg,
        "state": st,
    }


def test_post_freeze_terminal_stationary_shelves_keeps_descent_immutable() -> None:
    """run_terminal_stationary_shelves_post_freeze freezes descent BEFORE shelves and returns 3 separate products."""
    run = _build_producer_settled_six_phase_run()
    cfg = run["config"]
    plant = run["plant"]
    ledger = run["ledger"]
    estimator = run["estimator"]
    witness = run["witness"]

    snap_before = estimator.snapshot()
    windows_before = len(estimator.windows)

    products = run_terminal_stationary_shelves_post_freeze(
        plant,
        ledger,
        estimator,
        cfg,
        shelf_powers_w=(0.8, 0.4),
        aba_return_check=True,
        shelf_dwell_s=15.0,
        max_shelf_s=120.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=run["planner_cfg"],
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
    )

    assert {
        "frozen_descent",
        "t_min_initial_k",
        "t_min_post_heat_k",
        "delta_t_min_hysteresis_k",
        "terminal_stationary_controls",
        "post_shelf_refined_posterior",
    }.issubset(set(products.keys()))
    frozen = products["frozen_descent"]
    controls = products["terminal_stationary_controls"]
    refined = products["post_shelf_refined_posterior"]

    # 1. Frozen descent is strictly identical to pre-shelf snapshot (zero contamination!)
    assert frozen.q2_mean_w == snap_before.q2_mean_w
    assert frozen.q2_sd_w == snap_before.q2_sd_w
    assert frozen.now_s == pytest.approx(snap_before.now_s)
    assert frozen.unique_conversions == snap_before.unique_conversions

    # 2. Terminal stationary controls execute A-B-A return check and 3-way verdicts
    assert controls["tolerance_w"] == pytest.approx(0.05)
    assert len(controls["shelves"]) == 4  # 0_pre -> 0.8 W -> 0.4 W -> 0_post
    for sh in controls["shelves"]:
        assert sh["verdict"] in ("equivalent", "excluded", "unresolved")
        assert math.isfinite(sh["n_stationary_w"])
        if sh["in_descent_support"]:
            assert math.isfinite(sh["contrast_d_w"])
        else:
            assert sh["contrast_d_w"] is None
            assert sh["verdict"] == "unresolved"
    aba = controls["aba_return_check"]
    assert aba is not None
    assert aba["pre_label"] == "0_pre"
    assert aba["post_label"] == "0_post"
    assert math.isfinite(aba["delta_t2_k"])
    assert math.isfinite(aba["delta_n_stationary_w"])

    # 3. Post-shelf refined posterior strictly advances beyond frozen descent
    assert refined.now_s > frozen.now_s
    assert refined.unique_conversions > frozen.unique_conversions
    assert len(estimator.windows) >= windows_before


def test_build_controller_honors_custom_assembly_prior() -> None:
    """build_controller forwards custom config.assembly_prior (no silent build_default_prior override!)."""
    custom_spec = AssemblyPriorSpec(
        background_b0_w_mean=0.42,
        background_b0_w_sd=0.07,
        cu_cp_scale_mean=1.08,
        cu_cp_scale_sd=0.04,
    )
    cfg = PlantConfig(
        dt_control_s=0.2,
        max_horizon_s=30.0,
        target_sd_w=0.25,
        assembly_prior=custom_spec,
    )
    methods_to_check = (
        "B0_stationary_with_m2_bayes",
        "B1_free_with_m2_bayes",
        "B2_cvtl_with_m2_bayes",
        "Snodgrass_deriv_with_m2_bayes",
        "B2_preopt",
        "fixed_assembly_prior",
        "joint_assembly_fixed_prog",
        "B3_frozen",
        "B3_oed2_fixed_window",
        "B3_oed2",
    )
    for m in methods_to_check:
        ctrl = build_controller(m, cfg)
        ctrl.reset(cfg)
        snap = ctrl.belief()
        assert snap.background_mean_w == pytest.approx(0.42, abs=1e-6), (
            f"{m} ignored custom background_b0_w_mean (got {snap.background_mean_w})"
        )
        assert snap.background_sd_w == pytest.approx(0.07, abs=1e-6), (
            f"{m} ignored custom background_b0_w_sd (got {snap.background_sd_w})"
        )
        if snap.param_names and "cu_cp_scale" in snap.param_names:
            idx = snap.param_names.index("cu_cp_scale")
            assert snap.param_prior_mean[idx] == pytest.approx(1.08, abs=1e-6), (
                f"{m} ignored custom cu_cp_scale_mean"
            )


def test_benchmark_multiprocess_workers_smoke(tmp_path: Path) -> None:
    """run_benchmark(..., workers=2) executes cleanly with BLAS-pinned ProcessPoolExecutor."""
    scenarios = [make_benchmark_scenarios()[0]]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=30.0, target_sd_w=0.30)
    res = run_benchmark(
        tmp_path,
        mode="smoke",
        target_sd_grid=(0.30,),
        include_ablations=False,
        tracks="native",
        scenarios=scenarios,
        base_config=cfg,
        workers=2,
        bootstrap_samples=50,
        record_sample_trace=False,
    )
    assert len(res["outcomes"]) == 8  # 5 native + fixed/joint addendum + oracle_known_assembly
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "report.html").is_file()


# ---------------------------------------------------------------------------
# Stage 2C Tests: Cold-Probe Zero Exterior Dilation, Exact Static Regime Split,
# Higher-Base Censoring & T_min_initial vs T_min_post_heat, Shared Terminal Settle
# ---------------------------------------------------------------------------


def test_cold_probe_zero_exterior_dilation_and_four_cold_facts() -> None:
    """Regression for review-05/cold_probe.py: 5.0 K MUST NOT pass 4.5 K, zero exterior dilation, 4 facts."""
    cfg = PlantConfig()  # t_domain_min_k=4.5, t_domain_max_k=280.0
    observed = [280.0 - i / 10.0 for i in range(2751)]
    assert min(observed) == pytest.approx(5.0)

    r = compute_continuous_domain_coverage(observed, cfg)
    assert r["min_t2_k"] == pytest.approx(5.0)
    assert r["cold_end_physically_reached"] is False
    assert r["warm_end_physically_reached"] is True
    # Zero exterior dilation: no covered interval extends below min(observed) = 5.0 K!
    assert r["covered_intervals_k"]
    assert r["covered_intervals_k"][0][0] >= 5.0 - 1e-12
    expected_log_frac = math.log(280.0 / 5.0) / math.log(280.0 / 4.5)
    assert r["continuous_cov_frac"] == pytest.approx(expected_log_frac, abs=1e-9)

    # Exact traversal to 4.5 K passes
    observed_exact = [*observed, 4.5]
    r_ok = compute_continuous_domain_coverage(observed_exact, cfg)
    assert r_ok["cold_end_physically_reached"] is True

    # 4 strictly separated cold/coverage facts in evaluate_belief_against_truth
    scenario = make_benchmark_scenarios()[0]
    truth, ledger = _make_full_truth_and_ledger(scenario, t_min_reached_k=3.2, t_max_reached_k=290.0)
    belief = _make_belief(
        tuple(truth.q2_true_w),
        (0.10,) * len(DEFAULT_T_GRID_K),
        with_assembly_params=True,
    )
    out = evaluate_belief_against_truth(
        scenario=scenario,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="ok",
        total_time_s=1800.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=1.0,
    )
    assert out.extra["raw_min_t2_k"] == pytest.approx(3.2)
    assert out.extra["sim_min_t2_k"] == pytest.approx(3.2)
    assert out.extra["cold_end_physically_reached"] is True
    assert out.extra["q2_recovered_range_k"] == [4.5, 280.0]
    assert out.extra["cold_tail_support_range_k"] is not None
    assert out.extra["cold_tail_support_range_k"][0] == pytest.approx(3.2)
    assert out.extra["cold_tail_support_range_k"][1] <= 4.5 + 1e-9


def test_regime_split_zero_on_static_and_positive_on_memory_t1() -> None:
    """Pointwise regime split MUST report exact 0.0 W physical departure on static runs and >0 on memory/T1."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}

    # 1. Static nominal scenario: memory_strength_w == 0 and t1_coupling_w_per_k == 0 -> exact 0.0 W!
    sc_static = scenarios["dev_01_nominal"]
    assert sc_static.memory_strength_w == 0.0
    assert sc_static.t1_coupling_w_per_k == 0.0
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=120.0, target_sd_w=0.25)
    out_static, _ = run_closed_loop(sc_static, cfg, B2PreoptController(), record_trace=False)
    split_static = out_static.extra["regime_split"]
    assert split_static["n_path_points"] >= 1
    assert split_static["physical_regime_departure_rms_w"] < 1e-12
    assert split_static["physical_regime_departure_max_w"] < 1e-12

    # 2. Memory and T1-coupled stress scenarios -> strictly positive physical departure!
    for sid in ("stress_04_strong_memory", "stress_07_t1_direct_coupling"):
        out_dyn, _ = run_closed_loop(scenarios[sid], cfg, B2PreoptController(), record_trace=False)
        split_dyn = out_dyn.extra["regime_split"]
        assert split_dyn["physical_regime_departure_rms_w"] > 1e-4
        assert split_dyn["physical_regime_departure_max_w"] >= split_dyn["physical_regime_departure_rms_w"]


def test_higher_base_censoring_and_t_min_initial_vs_post_heat_separation() -> None:
    """Higher-base (B0=0.35 W -> ~3.10 K) flags censoring and separates T_min_initial vs post-heat."""
    base_sc = make_benchmark_scenarios()[0]
    sc_high_base = replace(
        base_sc,
        scenario_id="stress_high_base_test",
        background_b0_w=0.35,
        screen_init_k=45.0,
        screen_final_k=45.0,
    )
    run = _build_producer_settled_six_phase_run(
        sc_high_base,
        t_init_k=3.2,
        match_env_t1_k=40.0,
        match_env_t_screen_k=45.0,
    )
    cfg = run["config"]
    sc_eff = run["scenario"]
    witness = run["witness"]
    t_init_settled = float(witness.t_min_initial_k)
    assert t_init_settled > 3.05

    truth_hb = run["plant"].truth_for_evaluator()
    out = evaluate_belief_against_truth(
        scenario=sc_eff,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="ok",
        total_time_s=float(run["state"].now_s),
        belief=run["settle_belief"],
        truth=truth_hb,
        ledger=run["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=1.0,
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
        settlement_witness=witness,
        planner_config=run["planner_cfg"],
        noise_config=run["estimator"].noise,
        settlement_belief=run["settle_belief"],
    )
    assert out.extra["higher_base_censored"] is True
    assert out.extra["higher_base_censoring_note"] is not None
    assert out.extra["t_min_initial_k"] == pytest.approx(t_init_settled)
    assert out.extra["settlement_status"] == "settled"
    flat = outcome_to_flat_dict(out)
    assert flat["higher_base_censored"] is True
    assert flat["t_min_initial_k"] == pytest.approx(t_init_settled)

    # Verify post-freeze terminal shelves NEVER overwrite t_min_initial_k and store t_min_post_heat_k separately
    products = run_terminal_stationary_shelves_post_freeze(
        run["plant"],
        run["ledger"],
        run["estimator"],
        cfg,
        shelf_powers_w=(1.0,),
        aba_return_check=True,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=witness,
        planner_config=run["planner_cfg"],
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
    )
    assert products["t_min_initial_k"] == pytest.approx(t_init_settled)
    assert products["terminal_stationary_controls"]["t_min_initial_k"] == pytest.approx(t_init_settled)
    assert products["terminal_stationary_controls"]["control_heating_allowed"] is True
    assert products["t_min_post_heat_observed_k"] is not None
    assert products["t_min_post_heat_k"] is not None
    assert products["t_min_post_heat_settled_k"] == pytest.approx(products["t_min_post_heat_k"])
    assert products["delta_t_min_hysteresis_k"] == pytest.approx(
        float(products["t_min_post_heat_k"]) - t_init_settled
    )


def test_shared_terminal_zero_load_settle_and_lifecycle_adherence() -> None:
    """Shared terminal zero-load settle FSM + protocol adherence enforcement on continuous OED2."""
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=40.0, target_sd_w=0.25)
    ctrls = build_paired_screen_controllers(cfg, enable_terminal_settle=True)
    assert set(ctrls.keys()) == {
        "B2_preopt",
        "Snodgrass_deriv_with_m2_bayes",
        "B3_frozen",
        "B3_oed2",
    }
    assert isinstance(ctrls["B3_frozen"], B3FrozenPlanner)

    # Trigger terminal ramp-down on SnodgrassM2Controller(enable_terminal_settle=True) -> verify lifecycle & trace
    sc = make_benchmark_scenarios()[0]
    snod = SnodgrassM2Controller(enable_terminal_settle=True)
    out_snod, trace_snod = run_closed_loop(sc, cfg, snod, record_trace=True)
    assert len(trace_snod) > 0
    assert "lifecycle_phase" in trace_snod[0]["action"]
    assert out_snod.extra["protocol_adherence"]["profile"] == "comparator_with_terminal_settle"
    assert out_snod.extra["protocol_adherence"]["continuous_required"] is False

    # Protocol adherence rejects B3_oed2 target_reached if TRIP or premature zero drop occurred
    truth, ledger = _make_full_truth_and_ledger(sc, t_min_reached_k=4.5, t_max_reached_k=290.0)
    belief = _make_belief(
        tuple(truth.q2_true_w),
        (0.10,) * len(DEFAULT_T_GRID_K),
        with_assembly_params=True,
    )
    bad_powers = [(0.0, 0.0), (10.0, 2.0), (20.0, 0.0), (30.0, 2.0), (40.0, 2.0)]
    out_trip = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="B3_oed2",
        stopping_status="target_reached",
        stopping_reason="claimed_after_trip",
        total_time_s=40.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.5,
        applied_powers=bad_powers,
        lifecycle_events={"trip_count": 1, "trip_time_s": 20.0, "uses_6phase_lifecycle": True},
        settlement_witness=None,
    )
    assert out_trip.succeeded is False
    assert out_trip.extra["external_certified"] is False
    assert out_trip.extra["protocol_adherence"]["passed"] is False
    assert "trip_occurred" in out_trip.extra["protocol_adherence"]["violations"]
    assert "premature_zero_or_step_violation" in out_trip.extra["protocol_adherence"]["violations"]
    assert "incomplete_terminal_zero_load_settle" in out_trip.extra["protocol_adherence"]["violations"]
    assert "protocol_adherence_failed" in out_trip.extra["certification_failures"]


def test_verify_closed_loop_decisions_by_replay_passes_live_and_catches_2c_3c_5a2() -> None:
    """Astra Consultation #5: full-tick closed-loop decision replay + adaptive window release replay.

    Verifies:
      1. Live Oed2Planner prefix (`t_init_k=140.0`, ~25 s) passes full-tick replay cleanly AND
         passes `verify_release_by_replay(..., target_window_schedule=...)` bit-for-bit.
      2. Mutating a candidate cost (`2c`), `window_duration_s` (`3c`), or relabeling a `REPLAN`
         tick to `HOLD` (`5a2`) is IMMEDIATELY caught (`passed is False`, `mismatch`).
    """
    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(
        dt_control_s=0.2,
        max_horizon_s=25.0,
        t_init_k=140.0,
        target_sd_w=0.25,
    )

    def _factory(_cfg: PlantConfig) -> Oed2Planner:
        return Oed2Planner(clock_fn=lambda: 0.0)

    plant = CoupledCryoPlant()
    state = plant.reset(scenario, cfg)
    ledger = ObservationLedger()
    planner = _factory(cfg)
    planner.reset(cfg)

    trace: list[dict[str, object]] = []
    decision_records: list[dict[str, object]] = []
    applied_powers: list[tuple[float, float]] = []
    target_window_schedule: list[tuple[float, float | None]] = []

    tick_idx = 0
    while True:
        raw_events = plant.observe()
        new_events = ledger.ingest(raw_events, state.now_s)
        # Capture exact pre-step active target_window_s forwarded into estimator.update()
        prev_win = getattr(planner, "_active_window", None)
        t2_cur = (
            float(state.t2_latest_k)
            if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
            else float(cfg.t_init_k)
        )
        if prev_win is not None and prev_win.status == "within_model_budget":
            tw_s: float | None = (
                max(float(prev_win.duration_s), 15.0)
                if t2_cur > float(planner._planner_cfg.cold_brake_entry_k)
                else float(prev_win.duration_s)
            )
        else:
            tw_s = None
        target_window_schedule.append((float(state.now_s), tw_s))
        applied_powers.append((float(state.now_s), float(state.last_applied_power_w)))

        action = planner.step(state, new_events, ledger)
        trace.append(
            {
                "tick_index": tick_idx,
                "now_s": float(state.now_s),
                "state": serialize_plant_state(state),
                "raw_events": [serialize_input_event(ev) for ev in raw_events],
                "action": serialize_control_action(action),
            }
        )
        decision_records.append(copy.deepcopy(planner.last_decision_record))
        tick_idx += 1

        if (action.stopping_decision is not None and action.stopping_decision.status != "continue") or (
            state.done or state.now_s >= cfg.max_horizon_s - 1e-9
        ):
            break
        state = plant.advance(
            action.power_w,
            dt_s=cfg.dt_control_s,
            actuator_mode=action.actuator_mode,
        )

    # Confirm live prefix actually executed REPLAN ticks with evaluated_candidates & window_duration_s
    replan_indices = [
        i
        for i, dr in enumerate(decision_records)
        if str(dr.get("decision_kind", "")).upper() == "REPLAN"
        and len(dr.get("evaluated_candidates", [])) > 0
        and dr.get("window_duration_s") is not None
    ]
    assert len(replan_indices) >= 1, "Expected at least one live REPLAN tick in 25 s prefix at 140 K"
    r_idx = replan_indices[0]

    # 1a. Unmodified full-tick closed-loop decision replay MUST PASS
    ok_res = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        _factory,
        decision_records=decision_records,
    )
    assert ok_res["passed"] is True
    assert ok_res["decision_provenance_status"] == "verified"
    assert ok_res["ticks_replayed"] == len(trace)
    assert ok_res["mismatches"] == []

    # 1b. Adaptive-window belief replay (`verify_release_by_replay`) MUST PASS with tightened keys
    rel_res = verify_release_by_replay(
        ledger,
        applied_powers,
        cfg,
        planner.belief(),
        target_window_schedule=target_window_schedule,
        relin_every_windows=36,
    )
    assert rel_res["passed"] is True
    assert rel_res["visited_mask_match"] is True
    assert rel_res["max_mean_diff_w"] <= 1e-4
    assert 0.999 <= rel_res["min_sd_ratio"] <= rel_res["max_sd_ratio"] <= 1.001

    # 2. Attack (2c): mutate a candidate cost (`cost_lo`) on a REPLAN tick -> MUST BE CAUGHT!
    dr_2c = copy.deepcopy(decision_records)
    dr_2c[r_idx]["evaluated_candidates"][0]["cost_lo"] = (
        float(dr_2c[r_idx]["evaluated_candidates"][0]["cost_lo"]) + 0.05
    )
    res_2c = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        _factory,
        decision_records=dr_2c,
    )
    assert res_2c["passed"] is False
    assert res_2c["decision_provenance_status"] == "mismatch"
    assert any("cost_lo" in str(m["field"]) for m in res_2c["mismatches"])

    # 3. Attack (3c): mutate `window_duration_s` (both on trace action AND on decision_records) -> CAUGHT!
    tr_3c = copy.deepcopy(trace)
    tr_3c[r_idx]["action"]["window_duration_s"] = (
        float(tr_3c[r_idx]["action"]["window_duration_s"]) + 5.0
    )
    res_3c_action = verify_closed_loop_decisions_by_replay(
        tr_3c,
        cfg,
        _factory,
        decision_records=decision_records,
    )
    assert res_3c_action["passed"] is False
    assert res_3c_action["decision_provenance_status"] == "mismatch"
    assert any(m["field"] == "window_duration_s" for m in res_3c_action["mismatches"])

    dr_3c = copy.deepcopy(decision_records)
    dr_3c[r_idx]["window_duration_s"] = float(dr_3c[r_idx]["window_duration_s"]) + 5.0
    res_3c_dr = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        _factory,
        decision_records=dr_3c,
    )
    assert res_3c_dr["passed"] is False
    assert res_3c_dr["decision_provenance_status"] == "mismatch"
    assert any(m["field"] == "decision_record.window_duration_s" for m in res_3c_dr["mismatches"])

    # 4. Attack (5a2): relabel a REPLAN tick to HOLD -> MUST BE CAUGHT (zero sampling)!
    dr_5a2 = copy.deepcopy(decision_records)
    dr_5a2[r_idx]["decision_kind"] = "HOLD"
    res_5a2 = verify_closed_loop_decisions_by_replay(
        trace,
        cfg,
        _factory,
        decision_records=dr_5a2,
    )
    assert res_5a2["passed"] is False
    assert res_5a2["decision_provenance_status"] == "mismatch"
    assert any(m["field"] == "decision_kind" for m in res_5a2["mismatches"])


# ---------------------------------------------------------------------------
# Stage 3 Surgical Patch Tests (Astra Consultation #6 §§1–2):
# Unified comparator settlement (60–300 s, 5 mK drift + fail-closed env,
# BASE_SETTLED -> RUN_COMPLETE, slew_down_w_per_s), profile-bound protocol
# adherence (no rename bypass), and natural log-T cubic spline regime split.
# ---------------------------------------------------------------------------


def test_comparator_terminal_settle_unified_5mk_and_fail_closed_env() -> None:
    """Unified comparator settlement enforces 60–300 s 5 mK + env bounds and BASE_SETTLED -> RUN_COMPLETE."""
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=2000.0, target_sd_w=0.15)
    pcfg = PlannerConfig(settle_block_s=60.0, settle_drift_tol_k=0.005, settle_env_tol_k=0.005)
    est = SequentialBayesianEstimator(cfg)
    fsm = _TerminalZeroLoadSettleFSM(planner_config=pcfg)
    ledger = ObservationLedger()

    pre_stop = StoppingDecision(
        status="target_reached",
        reason="pre_ramp_target",
        achieved_max_sd_w=0.10,
        achieved_rms_sd_w=0.08,
        target_sd_w=0.15,
        domain_coverage_frac=1.0,
        marginal_gain_w_per_hr=0.0,
    )
    def _mk_state(t_s: float, t2_k: float, p_w: float) -> PlantState:
        return PlantState(
            now_s=t_s,
            t2_latest_k=t2_k,
            tf_top_latest_k=t2_k + 0.02,
            tf_mid_latest_k=t2_k + 0.015,
            tf_bot_latest_k=t2_k + 0.01,
            heater_temp_est_k=t2_k + 0.05,
            t1_latest_k=45.0,
            t_screen_latest_k=110.0,
            last_applied_power_w=p_w,
            power_a_w=0.5 * p_w,
            power_b_w=0.5 * p_w,
        )

    st0 = _mk_state(500.0, 3.2, 1.6)
    fsm.start_terminal_ramp(state=st0, stopping_decision=pre_stop)
    assert fsm.phase == "TERMINAL_RAMP_DOWN"

    # 1. Verify benchmark.py:353 fix (`config.slew_down_w_per_s`): smooth ramp down without AttributeError
    belief_ok = replace(
        est.snapshot(),
        q2_sd_w=(0.08,) * len(DEFAULT_T_GRID_K),
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        unique_conversions=200,
        miscalibration_flag=False,
    )
    ramp_powers: list[float] = []
    t_now = 500.0
    p_cur = 1.6
    for _ in range(25):
        st = _mk_state(t_now, 3.2, p_cur)
        act = fsm.step_terminal(
            state=st,
            new_events=[],
            ledger=ledger,
            config=cfg,
            live_belief=belief_ok,
            estimator=est,
            planner_cfg=pcfg,
            prefix="test_comp",
        )
        ramp_powers.append(act.power_w)
        p_cur = act.power_w
        t_now += 0.2
        if fsm.phase == "ZERO_LOAD_COOLDOWN_SETTLE":
            break
    assert fsm.phase == "ZERO_LOAD_COOLDOWN_SETTLE"
    assert len(ramp_powers) >= 3
    assert all(ramp_powers[i] >= ramp_powers[i + 1] - 1e-12 for i in range(len(ramp_powers) - 1))
    assert ramp_powers[-1] == pytest.approx(0.0)

    def _mk_ev(ch: str, ts: float, val: float, conv_id: int) -> InputEvent:
        return InputEvent(
            channel=ch,
            conversion_id=conv_id,
            sample_time_s=ts,
            available_time_s=ts,
            aperture_s=0.1,
            value=val,
            unit="K",
            quality="good",
        )

    # 2. Fail-closed when T_screen/T1 are missing during zero-load settlement (even after 160 s of flat T2!)
    t_zero = float(fsm.zero_confirmed_at_s or t_now)
    cid = 1
    for dt_i in range(165):
        ts = t_zero + float(dt_i)
        evs = [_mk_ev("T2", ts, 2.900, cid)]
        cid += 1
        ledger.ingest(evs, ts)
        st = _mk_state(ts, 2.900, 0.0)
        act = fsm.step_terminal(
            state=st,
            new_events=evs,
            ledger=ledger,
            config=cfg,
            live_belief=belief_ok,
            estimator=est,
            planner_cfg=pcfg,
            prefix="test_comp",
        )
        assert act.lifecycle_phase == "ZERO_LOAD_COOLDOWN_SETTLE"
    w_missing_env = fsm._evaluate_zero_load_settlement(
        state=st,
        live_belief=belief_ok,
        config=cfg,
        estimator=est,
        planner_cfg=pcfg,
    )
    assert w_missing_env.settled is False
    assert w_missing_env.status == "unresolved_settlement"
    assert w_missing_env.env_displacement_upper_k is None
    assert w_missing_env.reason == "missing_environmental_settlement_evidence"

    # 2b. Stale (> 60 s old) T_screen + T1 samples must ALSO fail closed!
    stale_evs = [
        _mk_ev("T_screen", t_zero + 10.0 + float(k), 110.0, cid + k)
        for k in range(8)
    ] + [
        _mk_ev("T1", t_zero + 10.0 + float(k), 45.0, cid + 20 + k)
        for k in range(8)
    ]
    cid += 40
    fsm._ingest_zl_events(stale_evs)
    w_stale_env = fsm._evaluate_zero_load_settlement(
        state=st,
        live_belief=belief_ok,
        config=cfg,
        estimator=est,
        planner_cfg=pcfg,
    )
    assert w_stale_env.settled is False
    assert w_stale_env.status == "unresolved_settlement"
    assert w_stale_env.env_displacement_upper_k is None
    assert w_stale_env.reason == "missing_environmental_settlement_evidence"

    # 3. Supply fresh steady T_screen + T1 + Tf_top -> emits BASE_SETTLED first, then RUN_COMPLETE!
    # Also flip post-settlement live_belief to miscalibrated so we verify RUN_COMPLETE recomputes
    # stopping_decision on live_belief instead of returning stale pre-ramp `target_reached`!
    base_settled_action: ControlAction | None = None
    run_complete_action: ControlAction | None = None
    belief_post_miscal = replace(belief_ok, miscalibration_flag=True, nis_chi2=5.2)
    for dt_i in range(165, 450):
        ts = t_zero + float(dt_i)
        evs = [
            _mk_ev("T2", ts, 2.900, cid),
            _mk_ev("T1", ts, 45.000, cid + 1),
            _mk_ev("T_screen", ts, 110.000, cid + 2),
            _mk_ev("Tf_top", ts, 2.920, cid + 3),
        ]
        cid += 4
        ledger.ingest(evs, ts)
        st = _mk_state(ts, 2.900, 0.0)
        act = fsm.step_terminal(
            state=st,
            new_events=evs,
            ledger=ledger,
            config=cfg,
            live_belief=belief_post_miscal,
            estimator=est,
            planner_cfg=pcfg,
            prefix="test_comp",
        )
        if act.lifecycle_phase == "BASE_SETTLED":
            base_settled_action = act
        elif act.lifecycle_phase == "RUN_COMPLETE":
            run_complete_action = act
            break

    assert base_settled_action is not None
    assert base_settled_action.stopping_decision is None
    assert base_settled_action.settlement_witness is not None
    assert base_settled_action.settlement_witness.settled is True
    assert base_settled_action.settlement_witness.zero_load_duration_s >= 120.0
    assert base_settled_action.settlement_witness.block_drift_upper_95_k is not None
    assert base_settled_action.settlement_witness.block_drift_upper_95_k <= 0.005
    assert base_settled_action.settlement_witness.env_displacement_upper_k is not None
    assert base_settled_action.settlement_witness.env_displacement_upper_k <= 0.005

    assert run_complete_action is not None
    assert run_complete_action.mode == "stop"
    assert run_complete_action.stopping_decision is not None
    # Recomputed on miscalibrated post-settlement live_belief — NOT stale pre-ramp `target_reached`!
    assert run_complete_action.stopping_decision.status != "target_reached"

    # 4. End-to-end closed-loop check on SnodgrassM2Controller & B2PreoptController with enable_terminal_settle=True
    sc = make_benchmark_scenarios()[0]
    cold_cfg = PlantConfig(t_init_k=12.0, max_horizon_s=450.0, target_sd_w=0.50)
    for ctrl in (
        SnodgrassM2Controller(enable_terminal_settle=True),
        B2PreoptController(enable_terminal_settle=True),
    ):
        outcome, trace = run_closed_loop(sc, cold_cfg, ctrl, record_trace=True)
        assert outcome.total_time_s > 0.0
        assert outcome.extra["protocol_adherence"]["profile"] == "comparator_with_terminal_settle"
        assert len(trace) > 0


def test_protocol_adherence_profile_bound_catches_renamed_continuous_controller() -> None:
    """Renamed continuous controllers cannot bypass mandatory protocol_adherence gating."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(t_init_k=30.0, max_horizon_s=180.0, target_sd_w=1.5)
    truth, ledger = _make_full_truth_and_ledger(sc, t_min_reached_k=4.5, t_max_reached_k=280.0)
    q2_true = tuple(float(v) for v in truth.q2_true_w)
    good_belief = BeliefSnapshot(
        now_s=180.0,
        t_grid_k=DEFAULT_T_GRID_K,
        q2_mean_w=q2_true,
        q2_sd_w=(0.08,) * len(DEFAULT_T_GRID_K),
        qc_latest_mean_w=1.2,
        qc_latest_sd_w=0.05,
        net_latest_mean_w=1.1,
        net_latest_sd_w=0.05,
        background_mean_w=float(truth.background_true_w),
        background_sd_w=0.05,
        nis_chi2=1.05,
        miscalibration_flag=False,
        covariance_inflated=False,
        last_map_relin_s=170.0,
        relin_count=3,
        unique_conversions=ledger.unique_count,
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
    )

    # 1. Renamed Oed2Planner instance automatically resolves to `continuous_six_phase`
    renamed_planner = Oed2Planner()
    renamed_planner.name = "Arm_A_renamed"
    assert (
        resolve_controller_protocol_profile(renamed_planner, renamed_planner.name)
        == "continuous_six_phase"
    )

    # 2. Custom renamed controller with `protocol_profile = "continuous_six_phase"` + premature zero drop
    class _RenamedContinuousBadController:
        name: str = "Arm_D_renamed"
        protocol_profile: str = "continuous_six_phase"

        def __init__(self) -> None:
            self._belief = good_belief
            self._tick = 0

        def reset(self, config: PlantConfig) -> None:
            _ = config
            self._tick = 0

        def belief(self) -> BeliefSnapshot:
            return self._belief

        def step(
            self,
            state: PlantState,
            new_events: list[InputEvent],
            ledger: ObservationLedger,
        ) -> ControlAction:
            _ = new_events
            self._tick += 1
            # Engage to 1.0 W, drop abruptly to 0.0 W mid-descent, then resume 1.0 W, then claim target_reached
            if self._tick <= 5:
                p_cmd = 1.0
            elif self._tick <= 10:
                p_cmd = 0.0
            elif self._tick <= 15:
                p_cmd = 1.0
            else:
                stop = StoppingDecision(
                    status="target_reached",
                    reason="premature_claim",
                    achieved_max_sd_w=0.08,
                    achieved_rms_sd_w=0.08,
                    target_sd_w=1.5,
                    domain_coverage_frac=1.0,
                )
                return ControlAction(
                    power_w=0.0,
                    mode="stop",
                    reason="done",
                    menu_id="stop",
                    stopping_decision=stop,
                    evidence_event_count=ledger.unique_count,
                    lifecycle_phase="RUN_COMPLETE",
                )
            return ControlAction(
                power_w=p_cmd,
                mode="hold_pace",
                reason="test",
                menu_id="test",
                evidence_event_count=ledger.unique_count,
                lifecycle_phase="ACTIVE_CONTINUOUS_HEATING",
            )

    bad_ctrl = _RenamedContinuousBadController()
    assert resolve_controller_protocol_profile(bad_ctrl, bad_ctrl.name) == "continuous_six_phase"
    outcome, _ = run_closed_loop(sc, cfg, bad_ctrl, record_trace=False)
    pa = outcome.extra["protocol_adherence"]
    assert pa["profile"] == "continuous_six_phase"
    assert pa["continuous_required"] is True
    assert pa["passed"] is False
    assert "premature_zero_or_step_violation" in pa["violations"]
    assert "incomplete_terminal_zero_load_settle" in pa["violations"]
    assert "protocol_adherence_failed" in outcome.extra["certification_failures"]
    assert outcome.succeeded is False

    # 3. Direct evaluate_belief_against_truth with explicit required_protocol_profile="continuous_six_phase"
    # passes continuity on smooth positive powers + complete A/B branch powers, YET still fails when SettlementWitness is missing!
    smooth_powers = [(float(i), 1.0) for i in range(1, 31)]
    smooth_branches = [(float(i), 0.5, 0.5) for i in range(1, 31)]
    out_no_settle = evaluate_belief_against_truth(
        scenario=sc,
        config=PlantConfig(target_sd_w=0.15),
        method="Arm_Z_custom",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=30.0,
        belief=good_belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.01,
        applied_powers=smooth_powers,
        branch_powers=smooth_branches,
        required_protocol_profile="continuous_six_phase",
    )
    pa2 = out_no_settle.extra["protocol_adherence"]
    assert pa2["profile"] == "continuous_six_phase"
    assert pa2["continuity_passed"] is True
    assert pa2["settlement_verified"] is False
    assert "incomplete_terminal_zero_load_settle" in pa2["violations"]
    assert "protocol_adherence_failed" in out_no_settle.extra["certification_failures"]
    assert out_no_settle.succeeded is False


def test_regime_split_uses_exact_natural_log_t_cubic_spline_representation() -> None:
    """`_compute_regime_split` uses natural log-T cubic spline matching `inference.py` with 0.0 mW static null."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(target_sd_w=0.20)
    t_grid = np.asarray(DEFAULT_T_GRID_K, dtype=np.float64)
    q2_knots = np.maximum(np.asarray(true_q2_curve_w(t_grid, sc), dtype=np.float64), 0.0)

    # Sample strictly between knots across [4.5, 280 K] where log-linear != natural cubic spline
    t_hist = np.geomspace(4.5, 280.0, 250)
    # 1. Exact static curve check: physical_regime_departure == 0.0 mW
    q2_static_hist = np.maximum(np.asarray(true_q2_curve_w(t_hist, sc), dtype=np.float64), 0.0)
    truth_static, ledger = _make_full_truth_and_ledger(sc, t_min_reached_k=4.5, t_max_reached_k=280.0)
    truth_static = replace(
        truth_static,
        history_t2_k=tuple(float(x) for x in t_hist),
        history_q2_w=tuple(float(x) for x in q2_static_hist),
    )
    belief_exact_knots = BeliefSnapshot(
        now_s=1000.0,
        t_grid_k=DEFAULT_T_GRID_K,
        q2_mean_w=tuple(float(x) for x in q2_knots),
        q2_sd_w=(0.05,) * len(DEFAULT_T_GRID_K),
        qc_latest_mean_w=1.0,
        qc_latest_sd_w=0.04,
        net_latest_mean_w=0.9,
        net_latest_sd_w=0.04,
        background_mean_w=float(truth_static.background_true_w),
        background_sd_w=0.05,
        nis_chi2=1.0,
        miscalibration_flag=False,
        covariance_inflated=False,
        last_map_relin_s=990.0,
        relin_count=2,
        unique_conversions=ledger.unique_count,
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
    )
    out_static = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="B1_free_with_m2_bayes",
        stopping_status="target_reached",
        stopping_reason="done",
        total_time_s=1000.0,
        belief=belief_exact_knots,
        truth=truth_static,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.01,
    )
    reg_static = out_static.extra["regime_split"]
    assert reg_static["interpolation_basis"] == "natural_log_t_cubic_spline"
    assert reg_static["physical_regime_departure_rms_w"] < 1e-12
    assert reg_static["physical_regime_departure_max_w"] < 1e-12

    # 2. Exact spline-representation check: if history_q2_w lies on the natural log-T cubic spline,
    # `rmse_vs_path_q2_w` MUST be 0.000 mW (whereas log-linear np.interp has > 50 mW artifact!).
    q2_spline_hist = np.asarray(
        [float(q2_basis_weights(float(t_val), DEFAULT_T_GRID_K) @ q2_knots) for t_val in t_hist],
        dtype=np.float64,
    )
    log_lin_hist = np.interp(np.log(t_hist), np.log(t_grid), q2_knots)
    assert float(np.sqrt(np.mean((log_lin_hist - q2_spline_hist) ** 2))) > 0.05

    truth_spline = replace(
        truth_static,
        history_t2_k=tuple(float(x) for x in t_hist),
        history_q2_w=tuple(float(x) for x in q2_spline_hist),
    )
    out_spline = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="B1_free_with_m2_bayes",
        stopping_status="target_reached",
        stopping_reason="done",
        total_time_s=1000.0,
        belief=belief_exact_knots,
        truth=truth_spline,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.01,
    )
    reg_spline = out_spline.extra["regime_split"]
    assert reg_spline["interpolation_basis"] == "natural_log_t_cubic_spline"
    assert reg_spline["rmse_vs_path_q2_w"] < 1e-12
    assert abs(reg_spline["bias_vs_path_q2_w"]) < 1e-12


# ---------------------------------------------------------------------------
# Codex Review P2 Regression Tests (4 items in evaluator.py)
# ---------------------------------------------------------------------------


def test_compute_achievability_map_forwards_config_to_cold_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`compute_achievability_map` forwards `config=config` into `estimate_local_cold_tail`."""
    import formal.adaptive_oed.evaluator as ev_mod

    sc = make_benchmark_scenarios()[0]
    cfg_heavy = PlantConfig(
        nominal_fixture_mass_cu_kg=1.944,
        assembly_prior=AssemblyPriorSpec(fixture_mass_cu_kg_mean=1.944),
    )
    truth, _ledger = _make_full_truth_and_ledger(sc, t_min_reached_k=4.5, t_max_reached_k=280.0)
    est = SequentialBayesianEstimator(cfg_heavy)
    belief = est.snapshot()

    seen_configs: list[PlantConfig | None] = []
    orig_fn = ev_mod.estimate_local_cold_tail

    def _spy(windows: object, b: BeliefSnapshot, **kwargs: object) -> object:
        seen_configs.append(kwargs.get("config"))  # type: ignore[arg-type]
        return orig_fn(windows, b, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ev_mod, "estimate_local_cold_tail", _spy)
    amap = compute_achievability_map(belief, truth, cfg_heavy, windows=())
    assert amap["cold_tail"] is not None
    assert len(seen_configs) == 1
    assert seen_configs[0] is cfg_heavy
    assert seen_configs[0] is not None
    assert seen_configs[0].nominal_fixture_mass_cu_kg == pytest.approx(1.944)


def test_terminal_stationary_shelves_unsettled_forces_unresolved_verdict_and_aba() -> None:
    """Unsettled 0_pre aborts before positive heating (even with valid witness); unsettled heated shelf stays unresolved."""
    # (a) Valid producer witness + impossible 0_pre dwell (60s > 4s) -> Astra #10 §3 bypass #2 aborts before heating!
    run = _build_producer_settled_six_phase_run()
    run["plant"].advance_powers.clear()
    res_aba = run_terminal_stationary_shelves_post_freeze(
        plant=run["plant"],
        ledger=run["ledger"],
        estimator=run["estimator"],
        config=run["config"],
        shelf_powers_w=(1.2,),
        aba_return_check=True,
        max_shelf_s=4.0,
        shelf_dwell_s=60.0,
        tol_w=0.05,
        settlement_witness=run["witness"],
        planner_config=run["planner_cfg"],
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
    )
    ctrl_aba = res_aba["terminal_stationary_controls"]
    assert ctrl_aba["control_heating_allowed"] is False
    assert ctrl_aba["control_heating_blocked_reason"] == "pre_shelf_unsettled_blocks_control_heating"
    assert all(p <= 0.0 for p in run["plant"].advance_powers)  # ZERO positive power applied!
    assert len(ctrl_aba["shelves"]) == 1
    assert ctrl_aba["shelves"][0]["label"] == "0_pre"
    assert ctrl_aba["shelves"][0]["settled"] is False
    aba = ctrl_aba["aba_return_check"]
    assert aba is not None
    assert aba["both_settled"] is False
    assert aba["return_consistent"] is None
    assert aba["status"] == "unresolved"

    # (b) Direct unsettled heated shelf (`aba_return_check=False`) preserves diagnostics yet forces `unresolved`!
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(t_init_k=80.0, dt_control_s=0.2, max_horizon_s=600.0)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    for _ in range(30):
        new_evs = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, new_evs, ledger)
        st = plant.advance(0.0, dt_s=cfg.dt_control_s)
    est._cached_snapshot = replace(est.snapshot(), visited_mask=(True,) * len(DEFAULT_T_GRID_K))
    res = run_terminal_stationary_shelves_post_freeze(
        plant=plant,
        ledger=ledger,
        estimator=est,
        config=cfg,
        shelf_powers_w=(1.2,),
        aba_return_check=False,
        max_shelf_s=4.0,
        shelf_dwell_s=60.0,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    shelves = res["terminal_stationary_controls"]["shelves"]
    assert len(shelves) == 1
    sh = shelves[0]
    assert sh["settled"] is False
    assert sh["verdict"] == "unresolved"
    assert sh["unresolved_reason"] == "shelf_not_settled"
    assert sh["n_stationary_w"] is not None
    assert sh["contrast_d_w"] is not None


def test_higher_base_censored_uses_equilibrium_background_not_transient_warm_screen() -> None:
    """`higher_base_censored` uses 3 K equilibrium background, not warm transient `history_background_w[-1]`."""
    sc_nom = make_benchmark_scenarios()[0]  # dev_01_nominal: B0=0.070 W, screen_final_k=82 K
    cfg = PlantConfig(target_sd_w=0.15)
    truth_nom, ledger_nom = _make_full_truth_and_ledger(
        sc_nom, t_min_reached_k=4.5, t_max_reached_k=280.0
    )
    # Inject warm transient background (0.42 -> 0.40 W as if run stopped early at T_screen=200 K)
    truth_warm_transient = replace(
        truth_nom,
        history_background_w=(0.42, 0.41, 0.40),
    )
    est = SequentialBayesianEstimator(cfg)
    belief = replace(
        est.snapshot(),
        q2_mean_w=tuple(float(v) for v in truth_nom.q2_true_w),
        q2_sd_w=(0.08,) * len(DEFAULT_T_GRID_K),
        unique_conversions=ledger_nom.unique_count,
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
    )
    out_nom = evaluate_belief_against_truth(
        scenario=sc_nom,
        config=cfg,
        method="B1_free_with_m2_bayes",
        stopping_status="incomplete",
        stopping_reason="horizon_reached",
        total_time_s=600.0,
        belief=belief,
        truth=truth_warm_transient,
        ledger=ledger_nom,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.01,
    )
    assert out_nom.extra["bg_cold_equilibrium_3k_w"] < 0.12
    assert out_nom.extra["higher_base_censored"] is False

    # True higher-base scenario (B0=0.18 W, T_screen_final=165 K -> eq bg ~0.348 W > Q2(3 K))
    sc_high = replace(
        sc_nom,
        scenario_id="high_base_eq_test",
        background_b0_w=0.18,
        screen_final_k=165.0,
    )
    truth_high = replace(truth_nom, background_true_w=0.18, history_background_w=(0.05,))
    out_high = evaluate_belief_against_truth(
        scenario=sc_high,
        config=cfg,
        method="B1_free_with_m2_bayes",
        stopping_status="incomplete",
        stopping_reason="horizon_reached",
        total_time_s=600.0,
        belief=belief,
        truth=truth_high,
        ledger=ledger_nom,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.01,
    )
    assert out_high.extra["bg_cold_equilibrium_3k_w"] > 0.30
    assert out_high.extra["higher_base_censored"] is True


def test_evaluate_release_against_truth_forwards_terminal_evidence_for_six_phase_certification() -> None:
    """`evaluate_release_against_truth` forwards settlement_witness, lifecycle_events, and branch_powers."""
    run = _build_producer_settled_six_phase_run(mark_all_visited=False)
    sc = run["scenario"]
    cfg = run["config"]
    ledger = run["ledger"]
    est = run["estimator"]
    applied_powers = run["applied_powers"]
    branch_powers = run["branch_powers"]
    lifecycle_events = run["lifecycle_events"]
    witness = run["witness"]
    st = run["state"]

    truth = run["plant"].truth_for_evaluator()
    belief = est.snapshot()

    out_without = evaluate_release_against_truth(
        scenario=sc,
        config=cfg,
        method="Arm_Release_Test",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=float(st.now_s),
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.05,
        applied_powers=applied_powers,
        required_protocol_profile="continuous_six_phase",
    )
    assert out_without.extra["provenance_replay"]["passed"] is True
    assert out_without.extra["protocol_adherence"]["settlement_verified"] is False
    assert "incomplete_terminal_zero_load_settle" in out_without.extra["protocol_adherence"]["violations"]
    assert "missing_branch_powers_evidence" in out_without.extra["protocol_adherence"]["violations"]

    out_with = evaluate_release_against_truth(
        scenario=sc,
        config=cfg,
        method="Arm_Release_Test",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=float(st.now_s),
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.05,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lifecycle_events,
        settlement_witness=witness,
        required_protocol_profile="continuous_six_phase",
        planner_config=run["planner_cfg"],
        noise_config=est.noise,
        settlement_belief=run["settle_belief"],
    )
    assert out_with.extra["provenance_replay"]["passed"] is True
    assert out_with.extra["settlement_status"] == "settled"
    assert out_with.extra["t_min_initial_k"] == pytest.approx(float(witness.t_min_initial_k))
    assert out_with.extra["protocol_adherence"]["continuity_passed"] is True
    assert out_with.extra["protocol_adherence"]["settlement_verified"] is True
    assert "incomplete_terminal_zero_load_settle" not in out_with.extra["protocol_adherence"]["violations"]
    assert "protocol_adherence_failed" not in out_with.extra["certification_failures"]


def test_verify_closed_loop_decisions_by_replay_closes_replay54_power_missing_and_none() -> None:
    """Closes all three `replay54.py` bypasses: tampered executed_power_w, omitted costs, and decision_records=None."""
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=25.0, t_init_k=140.0, target_sd_w=0.25)

    def _factory(c: PlantConfig) -> Oed2Planner:
        _ = c
        return Oed2Planner(clock_fn=lambda: 0.0)

    planner = _factory(cfg)
    planner.reset(cfg)
    plant = CoupledCryoPlant()
    st = plant.reset(make_benchmark_scenarios()[0], cfg)
    ledger = ObservationLedger()

    trace: list[dict[str, object]] = []
    decision_records: list[dict[str, object]] = []
    for idx in range(125):
        raw_evs = plant.observe()
        new_evs = ledger.ingest(raw_evs, st.now_s)
        act = planner.step(st, new_evs, ledger)
        rec = copy.deepcopy(planner.last_decision_record)
        trace.append(
            {
                "tick_index": idx,
                "now_s": float(st.now_s),
                "state": serialize_plant_state(st),
                "raw_events": [serialize_input_event(e) for e in raw_evs],
                "action": serialize_control_action(act),
            }
        )
        decision_records.append(rec)
        st = plant.advance(act.power_w, dt_s=cfg.dt_control_s, actuator_mode=act.actuator_mode)
        if (
            str(rec.get("decision_kind", "")).lower() == "replan"
            and act.power_w > 0.0
            and len(rec.get("evaluated_candidates") or ()) > 1
            and idx > 10
        ):
            break

    last_rec = decision_records[-1]
    cands = last_rec["evaluated_candidates"]
    assert isinstance(cands, (list, tuple)) and len(cands) > 1
    chosen_id = trace[-1]["action"]["menu_id"]  # type: ignore[index]
    alt_idx = next(i for i, c in enumerate(cands) if c["menu_id"] != chosen_id)

    # 0. Original untouched trace + decision_records -> verified
    res_orig = verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=decision_records
    )
    assert res_orig["passed"] is True
    assert res_orig["decision_provenance_status"] == "verified"
    assert res_orig["decision_records_verified"] is True
    assert res_orig["actions_matched"] is True

    # 1. Case (a): tamper executed_power_w on a non-chosen alternative candidate (0.05 -> 0.0)
    dr_power = copy.deepcopy(decision_records)
    dr_power[-1]["evaluated_candidates"][alt_idx]["executed_power_w"] = 0.0  # type: ignore[index]
    res_power = verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=dr_power
    )
    assert res_power["passed"] is False
    assert res_power["decision_provenance_status"] == "mismatch"
    assert any("executed_power_w" in str(m["field"]) for m in res_power["mismatches"])

    # 2. Case (b): delete cost_lo / cost_hi / objective_j from candidates -> MUST NOT silently skip!
    dr_missing = copy.deepcopy(decision_records)
    for item in dr_missing[-1]["evaluated_candidates"]:  # type: ignore[union-attr]
        for key in ("cost_hi", "cost_lo", "objective_j"):
            del item[key]
    res_missing = verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=dr_missing
    )
    assert res_missing["passed"] is False
    assert res_missing["decision_provenance_status"] == "mismatch"
    reasons = {str(m.get("reason", "")) for m in res_missing["mismatches"]}
    assert "missing_candidate_field:cost_lo" in reasons
    assert "missing_candidate_field:cost_hi" in reasons
    assert "missing_candidate_field:objective_j" in reasons

    # 2b. Non-finite cost_lo -> also rejected
    dr_nan = copy.deepcopy(decision_records)
    dr_nan[-1]["evaluated_candidates"][alt_idx]["cost_lo"] = float("nan")  # type: ignore[index]
    res_nan = verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=dr_nan
    )
    assert res_nan["passed"] is False
    assert res_nan["decision_provenance_status"] == "mismatch"

    # 3. Case (c): decision_records=None -> actions_only_unverified (NEVER "verified"!)
    res_none = verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=None
    )
    assert res_none["passed"] is False
    assert res_none["decision_provenance_status"] == "actions_only_unverified"
    assert res_none["actions_matched"] is True
    assert res_none["decision_records_verified"] is False
    assert res_none["mismatches"] == []


def test_verify_closed_loop_decisions_by_replay_next63_positive_tie_and_all_10_bypasses() -> None:
    """Preserves genuine equal-power overlapping-cost tie on tick 34 while catching all 10 `probe_all_bypasses` tampers."""
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=25.0, t_init_k=140.0, target_sd_w=0.25)

    def _factory(c: PlantConfig) -> Oed2Planner:
        _ = c
        return Oed2Planner(clock_fn=lambda: 0.0)

    planner = _factory(cfg)
    planner.reset(cfg)
    plant = CoupledCryoPlant()
    st = plant.reset(make_benchmark_scenarios()[0], cfg)
    ledger = ObservationLedger()

    trace: list[dict[str, object]] = []
    dec: list[dict[str, object]] = []
    for idx in range(125):
        raw_evs = plant.observe()
        new_evs = ledger.ingest(raw_evs, st.now_s)
        act = planner.step(st, new_evs, ledger)
        rec = copy.deepcopy(planner.last_decision_record)
        trace.append(
            {
                "tick_index": idx,
                "now_s": float(st.now_s),
                "state": serialize_plant_state(st),
                "raw_events": [serialize_input_event(e) for e in raw_evs],
                "action": serialize_control_action(act),
            }
        )
        dec.append(rec)
        st = plant.advance(act.power_w, dt_s=cfg.dt_control_s, actuator_mode=act.actuator_mode)
        if (
            str(rec.get("decision_kind", "")).lower() == "replan"
            and act.power_w > 0.0
            and len(rec.get("evaluated_candidates") or ()) > 1
            and idx > 10
        ):
            break

    # Verify serialize_control_action exposes settlement booleans
    act_dict = trace[-1]["action"]
    assert isinstance(act_dict, dict)
    for k in ("branch_a_off_confirmed", "branch_b_off_confirmed", "settled"):
        assert k in act_dict

    # 0. POSITIVE CONTROL: genuine equal-power overlapping-cost tie (`nominal_smooth` vs `fast_smooth`)
    cands = dec[-1]["evaluated_candidates"]
    assert isinstance(cands, (list, tuple)) and len(cands) > 1
    chosen_id = str(act_dict["menu_id"])
    chosen_c = next(c for c in cands if c["menu_id"] == chosen_id)
    alt_c = next(c for c in cands if c["menu_id"] != chosen_id)
    alt_menu = str(alt_c["menu_id"])
    assert float(chosen_c["executed_power_w"]) == pytest.approx(float(alt_c["executed_power_w"]))
    assert float(alt_c["cost_lo"]) <= float(chosen_c["cost_hi"])
    assert float(chosen_c["cost_lo"]) <= float(alt_c["cost_hi"])

    res_pos = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=dec)
    assert res_pos["passed"] is True
    assert res_pos["decision_provenance_status"] == "verified"
    assert res_pos["mismatches"] == []

    # Non-deterministic wall-clock `tick_ms` value variation passes if finite when `use_recorded_clock=False`,
    # fails if NaN/missing, and is strictly verified against replayed witness timing when `use_recorded_clock=True`.
    d_tick_ok = copy.deepcopy(dec)
    d_tick_ok[-1]["tick_ms"] = 42.5
    assert verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=d_tick_ok, use_recorded_clock=False
    )["passed"] is True
    assert verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=d_tick_ok, use_recorded_clock=True
    )["passed"] is False
    d_tick_nan = copy.deepcopy(dec)
    d_tick_nan[-1]["tick_ms"] = float("nan")
    assert verify_closed_loop_decisions_by_replay(
        trace, cfg, _factory, decision_records=d_tick_nan, use_recorded_clock=False
    )["passed"] is False

    # 1a. next63 (a): mutate dr["menu_id"] = alt_menu
    d1a = copy.deepcopy(dec)
    d1a[-1]["menu_id"] = alt_menu
    r1a = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d1a)
    assert r1a["passed"] is False
    assert r1a["decision_provenance_status"] == "mismatch"
    assert any(m["field"] == "decision_record.menu_id" for m in r1a["mismatches"])

    # 1b. next63 (b): inject dr["chosen_mode_id"] = alt_menu
    d1b = copy.deepcopy(dec)
    d1b[-1]["chosen_mode_id"] = alt_menu
    r1b = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d1b)
    assert r1b["passed"] is False
    assert r1b["decision_provenance_status"] == "mismatch"
    assert any("unexpected_decision_record_keys:chosen_mode_id" in str(m.get("reason", "")) for m in r1b["mismatches"])

    # 2. Inject dr["tie_break_rule"]
    d2 = copy.deepcopy(dec)
    d2[-1]["tie_break_rule"] = "forged_adversarial_tie_break"
    r2 = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d2)
    assert r2["passed"] is False
    assert r2["decision_provenance_status"] == "mismatch"
    assert any("unexpected_decision_record_keys:tie_break_rule" in str(m.get("reason", "")) for m in r2["mismatches"])

    # 3a. Inject dr["chosen_power_w"] = 999.0
    d3a = copy.deepcopy(dec)
    d3a[-1]["chosen_power_w"] = 999.0
    r3a = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d3a)
    assert r3a["passed"] is False
    assert r3a["decision_provenance_status"] == "mismatch"
    assert any("unexpected_decision_record_keys:chosen_power_w" in str(m.get("reason", "")) for m in r3a["mismatches"])

    # 3b. Inject dr["chosen_power_w"] = 0.05 (shadow equal to clipped power)
    d3b = copy.deepcopy(dec)
    d3b[-1]["chosen_power_w"] = 0.05
    r3b = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d3b)
    assert r3b["passed"] is False
    assert r3b["decision_provenance_status"] == "mismatch"
    assert any("unexpected_decision_record_keys:chosen_power_w" in str(m.get("reason", "")) for m in r3b["mismatches"])

    # 4. Mutate dr["applied_interval_s"]
    d4 = copy.deepcopy(dec)
    prev_end = d4[-2]["applied_interval_s"][1]  # type: ignore[index]
    d4[-1]["applied_interval_s"] = [prev_end, float(prev_end) + 0.7]
    r4 = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d4)
    assert r4["passed"] is False
    assert r4["decision_provenance_status"] == "mismatch"
    assert any(m["field"] == "decision_record.applied_interval_s" for m in r4["mismatches"])

    # 5. Mutate dr["power_a_w"] and dr["power_b_w"]
    d5 = copy.deepcopy(dec)
    d5[-1]["power_a_w"] = 0.034
    d5[-1]["power_b_w"] = 0.016
    r5 = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d5)
    assert r5["passed"] is False
    assert r5["decision_provenance_status"] == "mismatch"
    f5 = {m["field"] for m in r5["mismatches"]}
    assert "decision_record.power_a_w" in f5 and "decision_record.power_b_w" in f5

    # 6. Strip optional fields + corrupt previously unchecked fields in trace[-1]["action"]
    t6 = copy.deepcopy(trace)
    a6 = t6[-1]["action"]
    assert isinstance(a6, dict)
    for k in ("mode", "actuator_mode", "lifecycle_phase", "window_duration_s", "window_status"):
        a6.pop(k, None)
    a6["fallback_used"] = True
    a6["stopping_status"] = "target_reached"
    a6["settlement_status"] = "settled"
    a6["no_reversal_capped"] = True
    a6["evidence_event_count"] = 999999
    r6 = verify_closed_loop_decisions_by_replay(t6, cfg, _factory, decision_records=dec)
    assert r6["passed"] is False
    assert r6["decision_provenance_status"] == "mismatch"
    assert any("missing_action_keys:" in str(m.get("reason", "")) for m in r6["mismatches"])
    f6 = {m["field"] for m in r6["mismatches"]}
    assert {"fallback_used", "stopping_status", "settlement_status", "no_reversal_capped", "evidence_event_count"} <= f6

    # 6b. Missing menu_id + unexpected shadow key in trace[-1]["action"]
    t6b = copy.deepcopy(trace)
    a6b = t6b[-1]["action"]
    assert isinstance(a6b, dict)
    a6b.pop("menu_id")
    a6b["shadow_action_key"] = "forged"
    r6b = verify_closed_loop_decisions_by_replay(t6b, cfg, _factory, decision_records=dec)
    assert r6b["passed"] is False
    assert r6b["decision_provenance_status"] == "mismatch"
    r6b_reasons = [str(m.get("reason", "")) for m in r6b["mismatches"]]
    assert any("missing_action_keys:menu_id" in x for x in r6b_reasons)
    assert any("unexpected_action_keys:shadow_action_key" in x for x in r6b_reasons)

    # 7. Corrupt 9 top-level fields in decision_record
    d7 = copy.deepcopy(dec)
    d7[-1]["now_s"] = 9999.0
    d7[-1]["power_w"] = 99.0
    d7[-1]["mode"] = "stop"
    d7[-1]["actuator_mode"] = "TRIP"
    d7[-1]["lifecycle_phase"] = "RUN_COMPLETE"
    d7[-1]["fallback_used"] = True
    d7[-1]["stopping_status"] = "target_reached"
    d7[-1]["q2_certified"] = True
    d7[-1]["window_choice"] = {"duration_s": 999.0, "status": "unresolved"}
    r7 = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d7)
    assert r7["passed"] is False
    assert r7["decision_provenance_status"] == "mismatch"
    f7 = {m["field"] for m in r7["mismatches"]}
    assert {
        "decision_record.now_s",
        "decision_record.power_w",
        "decision_record.mode",
        "decision_record.actuator_mode",
        "decision_record.lifecycle_phase",
        "decision_record.fallback_used",
        "decision_record.stopping_status",
        "decision_record.q2_certified",
        "decision_record.window_choice",
    } <= f7

    # 8. Inject shadow aliases into candidate & decision_record ("mode_id", "cost_tol")
    d8 = copy.deepcopy(dec)
    cands8 = [dict(c) for c in d8[-1]["evaluated_candidates"]]  # type: ignore[union-attr]
    cands8[0]["mode_id"] = "shadow_alias_mode"
    cands8[0]["cost_tol"] = 1000.0
    d8[-1]["evaluated_candidates"] = tuple(cands8)
    d8[-1]["cost_tol"] = 1000.0
    r8 = verify_closed_loop_decisions_by_replay(trace, cfg, _factory, decision_records=d8)
    assert r8["passed"] is False
    assert r8["decision_provenance_status"] == "mismatch"
    r8_reasons = {str(m.get("reason", "")) for m in r8["mismatches"]}
    assert "unexpected_candidate_field:mode_id" in r8_reasons
    assert "unexpected_candidate_field:cost_tol" in r8_reasons
    assert "unexpected_decision_record_keys:cost_tol" in r8_reasons


def test_continuous_protocol_rejects_missing_applied_powers_and_checks_trip_independently() -> None:
    """P1 regression: missing `applied_powers` fails continuous protocol; `TRIP` checked independently."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(target_sd_w=0.20)
    truth, ledger = _make_full_truth_and_ledger(sc, t_min_reached_k=4.5, t_max_reached_k=280.0)
    belief = _make_belief(
        tuple(float(v) for v in truth.q2_true_w),
        (0.08,) * len(DEFAULT_T_GRID_K),
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        with_assembly_params=True,
    )
    valid_witness = SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=2.890,
        t_min_initial_sd_k=0.001,
        t_raw_min_k=2.875,
        block_drift_k=0.0005,
        block_drift_upper_95_k=0.0025,
        env_displacement_upper_k=0.001,
        zero_load_duration_s=240.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        t1_at_settle_k=45.0,
        t_screen_at_settle_k=85.0,
        reason="settled_within_bounds",
    )

    # (a) Clean lifecycle_events but applied_powers=None -> MUST reject continuous_six_phase!
    out_missing = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="Arm_Missing_Power",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=1800.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=None,
        lifecycle_events={"phases_seen": ["PRE_ENGAGE", "ACTIVE_CONTINUOUS_HEATING", "RUN_COMPLETE"], "trip_count": 0},
        settlement_witness=valid_witness,
        required_protocol_profile="continuous_six_phase",
    )
    pa_miss = out_missing.extra["protocol_adherence"]
    assert pa_miss["passed"] is False
    assert pa_miss["continuity_passed"] is False
    assert "missing_applied_powers_evidence" in pa_miss["violations"]
    assert "protocol_adherence_failed" in out_missing.extra["certification_failures"]
    assert out_missing.succeeded is False

    # (b) Recorded TRIP with applied_powers=None -> MUST explicitly flag TRIP violation!
    out_trip_none = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="Arm_Trip_No_Power",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=1800.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=None,
        lifecycle_events={"trip_count": 1, "trip_time_s": 2.0, "phases_seen": ["PRE_ENGAGE", "TRIP"]},
        settlement_witness=valid_witness,
        required_protocol_profile="continuous_six_phase",
    )
    pa_trip = out_trip_none.extra["protocol_adherence"]
    assert pa_trip["passed"] is False
    assert "trip_occurred" in pa_trip["violations"]
    assert "safety_trip_blocks_nominal_certification" in pa_trip["violations"]
    assert "missing_applied_powers_evidence" in pa_trip["violations"]
    assert "protocol_adherence_failed" in out_trip_none.extra["certification_failures"]
    assert out_trip_none.succeeded is False

    # (c) TRIP recorded solely via phases_seen=["PRE_ENGAGE", "TRIP"] on legacy profile -> still caught!
    out_trip_phase = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="B1_free_with_m2_bayes",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=1800.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=None,
        lifecycle_events={"phases_seen": ["PRE_ENGAGE", "TRIP"]},
    )
    assert out_trip_phase.extra["protocol_adherence"]["passed"] is False
    assert "safety_trip_blocks_nominal_certification" in out_trip_phase.extra["protocol_adherence"]["violations"]
    assert out_trip_phase.succeeded is False


def test_terminal_stationary_shelves_out_of_support_2p9k_is_unresolved_not_excluded() -> None:
    """P2 regression: settled 2.9 K shelf (< 4.5 K lowest knot) is `unresolved`, never `excluded`."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(t_init_k=3.2, dt_control_s=0.2, max_horizon_s=2000.0)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)
    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)

    # Let plant cool down to ~2.9 K base equilibrium under zero power
    for _ in range(300):
        new_evs = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, new_evs, ledger)
        st = plant.advance(0.0, dt_s=cfg.dt_control_s)

    # Mark all core [4.5, 280 K] knots visited with realistic curve so 4.5+ K shelves ARE in support
    est._cached_snapshot = replace(est.snapshot(), visited_mask=(True,) * len(DEFAULT_T_GRID_K))

    # Diagnostic cold-start A-B-A shelves (t_init_k=3.2 -> T1 drifts ~5 K between endpoints)
    # Run with require_initial_settlement=False so 0_pre settles genuinely before heating!
    res = run_terminal_stationary_shelves_post_freeze(
        plant=plant,
        ledger=ledger,
        estimator=est,
        config=cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=True,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        require_initial_settlement=False,
    )
    shelves = res["terminal_stationary_controls"]["shelves"]
    assert len(shelves) == 3
    sh_pre, sh_warm, sh_post = shelves

    # 2.9 K zero-load base shelves are settled, below 4.5 K -> MUST be unresolved (never excluded!)
    for sh_zero in (sh_pre, sh_post):
        assert sh_zero["settled"] is True
        assert sh_zero["t2_settled_k"] is not None and sh_zero["t2_settled_k"] < 4.5
        assert sh_zero["in_descent_support"] is False
        assert sh_zero["verdict"] == "unresolved"
        assert sh_zero["unresolved_reason"] == "shelf_temp_outside_descent_support"
        assert sh_zero["descent_n_pred_w"] is None
        assert sh_zero["descent_n_sd_w"] is None
        assert sh_zero["contrast_d_w"] is None
        assert sh_zero["contrast_z"] is None
        assert sh_zero["n_stationary_w"] is not None

    # Separate power_return_check, temp_return_check, and aba_return_check:
    # t_init_k=3.2 initializes T1=3.2 K so T1 warms by ~5 K between endpoints -> env_comparable=False
    # -> power return is consistent while temp_return_check and aba_return_check remain unresolved!
    pwr_chk = res["terminal_stationary_controls"]["power_return_check"]
    tmp_chk = res["terminal_stationary_controls"]["temp_return_check"]
    aba = res["terminal_stationary_controls"]["aba_return_check"]
    assert pwr_chk is not None
    assert pwr_chk["both_settled"] is True
    assert pwr_chk["power_return_ok"] is True
    assert pwr_chk["status"] == "consistent"
    assert tmp_chk is not None
    assert tmp_chk["env_comparable"] is False
    assert tmp_chk["status"] == "unresolved"
    assert aba is not None
    assert aba["both_settled"] is True
    assert aba["env_comparable"] is False
    assert aba["status"] == "unresolved"
    assert aba["return_consistent"] is None

    # In-support heated shelf (>= 4.5 K) still computes matched-temperature contrast cleanly
    assert sh_warm["t2_settled_k"] is not None and sh_warm["t2_settled_k"] >= 4.5
    assert sh_warm["in_descent_support"] is True
    assert sh_warm["descent_n_pred_w"] is not None
    assert sh_warm["descent_n_sd_w"] is not None
    assert sh_warm["contrast_d_w"] is not None
    assert sh_warm["contrast_z"] is not None


# ---------------------------------------------------------------------------
# Codex Review (9471644) Regression Tests:
# P1: Comparator terminal FSM thermal TRIP guard + latching
# P2: Full spline weights + covariance propagation in stationary contrast
# P2: Radiative background (T_screen=165 K, eps_a=0.004 m^2) in stationary contrast
# ---------------------------------------------------------------------------


def test_comparator_terminal_fsm_enforces_and_latches_thermal_trip() -> None:
    """P1: B2PreoptController & SnodgrassM2Controller trip and latch on heater overheat during terminal ramp."""
    cfg = PlantConfig()  # default t_heater_max_safe_k = 305.0 -> trip ceiling 302.0 K
    pre_stop = StoppingDecision(
        status="target_reached",
        reason="pre_ramp_done",
        achieved_max_sd_w=0.10,
        achieved_rms_sd_w=0.08,
        target_sd_w=cfg.target_sd_w,
        domain_coverage_frac=1.0,
        marginal_gain_w_per_hr=0.0,
    )

    for ctrl in (
        B2PreoptController(enable_terminal_settle=True),
        SnodgrassM2Controller(enable_terminal_settle=True),
    ):
        ctrl.reset(cfg)
        ledger = ObservationLedger()
        st_enter = PlantState(
            now_s=500.0,
            t2_latest_k=10.0,
            tf_top_latest_k=12.0,
            tf_mid_latest_k=11.0,
            tf_bot_latest_k=10.5,
            heater_temp_est_k=280.0,
            t1_latest_k=50.0,
            t_screen_latest_k=100.0,
            last_applied_power_w=5.0,
            power_a_w=2.5,
            power_b_w=2.5,
        )
        ctrl._settle_fsm.start_terminal_ramp(state=st_enter, stopping_decision=pre_stop)
        assert ctrl._settle_fsm.phase == "TERMINAL_RAMP_DOWN"

        # Overheat tick during active terminal ramp (305.0 K > 302.0 K trip ceiling)
        st_hot = replace(st_enter, now_s=500.2, heater_temp_est_k=305.0)
        act_trip = ctrl.step(st_hot, [], ledger)
        assert act_trip.actuator_mode == "TRIP"
        assert act_trip.power_w == 0.0
        assert act_trip.mode == "stop"
        assert act_trip.menu_id == "trip"
        assert act_trip.stopping_decision is not None
        assert act_trip.stopping_decision.status == "incomplete"
        assert ctrl._settle_fsm.tripped is True
        assert ctrl._settle_fsm.trip_count == 1
        assert ctrl._settle_fsm.trip_time_s == pytest.approx(500.2)

        # Subsequent normal-temperature tick MUST stay latched in TRIP (never positive TRACK!)
        st_cool = replace(
            st_enter,
            now_s=500.4,
            heater_temp_est_k=200.0,
            last_applied_power_w=0.0,
            power_a_w=0.0,
            power_b_w=0.0,
        )
        act_after = ctrl.step(st_cool, [], ledger)
        assert act_after.actuator_mode == "TRIP"
        assert act_after.power_w == 0.0
        assert act_after.mode == "stop"
        assert ctrl._settle_fsm.trip_count == 2


def test_stationary_contrast_propagates_full_spline_weights_and_covariance() -> None:
    """P2: Spline contrast SD propagates full spline weights (diagonal & correlated `frozen_cov`)."""
    t_grid = (4.5, 9.0, 18.0)
    t_mid = math.sqrt(4.5 * 9.0)
    phi = np.asarray(q2_basis_weights(t_mid, t_grid), dtype=np.float64)
    assert np.allclose(phi, np.array([0.40625, 0.6875, -0.09375]), atol=1e-6)

    q2_sd = (0.01, 0.01, 1.0)
    q2_mean = (2.0, 8.0, 20.0)
    belief = BeliefSnapshot(
        now_s=1000.0,
        t_grid_k=t_grid,
        q2_mean_w=q2_mean,
        q2_sd_w=q2_sd,
        qc_latest_mean_w=2.0,
        qc_latest_sd_w=0.05,
        net_latest_mean_w=1.9,
        net_latest_sd_w=0.05,
        background_mean_w=0.07,
        background_sd_w=0.0,
        nis_chi2=1.0,
        miscalibration_flag=False,
        covariance_inflated=False,
        last_map_relin_s=990.0,
        relin_count=2,
        unique_conversions=100,
        visited_mask=(True, True, True),
        param_names=("background_b0_w", "ln_rad_eps_a"),
        param_post_mean=(0.07, math.log(4.0e-3)),
        param_post_sd=(0.0, 0.0),
    )

    # 1. Diagonal spline SD (no frozen_cov): MUST include third-knot weight (-0.09375 * 1.0 -> ~0.0941 W!)
    expected_diag_sd = float(math.sqrt(float(np.sum((phi * np.asarray(q2_sd)) ** 2))))
    assert expected_diag_sd == pytest.approx(0.094089, abs=1e-4)
    q2_m, q2_s_diag = _interp_frozen_q2_and_sd(belief, t_mid, frozen_cov=None)
    assert q2_m == pytest.approx(float(phi @ np.asarray(q2_mean)), rel=1e-12)
    assert q2_s_diag == pytest.approx(expected_diag_sd, rel=1e-12)
    assert q2_s_diag > 0.09  # much larger than naive 2-knot linear interpolation (0.01 W)!

    # 2. Full correlated covariance `frozen_cov` covering Q2 + B0 + ln_rad_eps_a
    cfg = PlantConfig()
    dim = len(t_grid) + N_ASSEMBLY_PARAMS
    rng = np.random.default_rng(2026)
    a_mat = rng.normal(0.0, 0.05, size=(dim, dim))
    full_cov = a_mat @ a_mat.T + np.diag([1e-4] * dim)

    t_scr = 165.0
    n_pred, n_sd, q_rad = _predict_frozen_net_cooling_and_sd(
        belief, t_mid, t_scr, cfg, frozen_cov=full_cov
    )
    grad = np.zeros(len(t_grid) + max(IDX_B0, IDX_LN_RAD) + 1, dtype=np.float64)
    grad[: len(t_grid)] = phi
    grad[len(t_grid) + IDX_B0] = -1.0
    grad[len(t_grid) + IDX_LN_RAD] = -q_rad
    expected_full_sd = float(math.sqrt(float(grad @ full_cov[: grad.size, : grad.size] @ grad)))
    assert n_pred == pytest.approx(q2_m - 0.07 - q_rad, rel=1e-12)
    assert n_sd == pytest.approx(expected_full_sd, rel=1e-12)


def test_stationary_contrast_includes_radiative_background_at_165k_screen() -> None:
    """P2: At T_screen = 165 K (q_rad ≈ 0.168 W), static matched shelf yields `equivalent`, not `excluded`."""
    sc0 = make_benchmark_scenarios()[0]
    sc = replace(
        sc0,
        scenario_id="static_165k_rad_shelf",
        background_b0_w=0.070,
        screen_init_k=165.0,
        screen_final_k=165.0,
        white_noise_k=0.0,
        ou_noise_k=0.0,
        gm_ripple_amp_k=0.0,
    )
    cfg = PlantConfig(t_init_k=165.0, dt_control_s=0.2, max_horizon_s=2000.0)
    plant = CoupledCryoPlant()
    plant.reset(sc, cfg)
    # Initialize cold stage near 5.0 K with equilibrium 165 K radiation screen
    plant._temps = [5.0] * 5
    plant._enthalpies = [plant._node_enthalpy_j(i, 5.0) for i in range(5)]
    plant._t1_k = 48.0
    plant._t_screen_k = 165.0

    ledger = ObservationLedger()
    est = SequentialBayesianEstimator(cfg)
    st = plant.state()
    for _ in range(10):
        st = plant.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
        new_evs = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, new_evs, ledger)

    # Exact frozen descent reconstruction with eps_a = 4.0e-3 m^2 and tight posterior SDs
    q2_true_knots = tuple(float(true_q2_curve_w(t, sc)) for t in DEFAULT_T_GRID_K)
    base_snap = est.snapshot()
    p_mean = list(base_snap.param_post_mean)
    p_sd = list(base_snap.param_post_sd)
    p_mean[IDX_B0] = 0.070
    p_sd[IDX_B0] = 0.002
    p_mean[IDX_LN_RAD] = math.log(4.0e-3)
    p_sd[IDX_LN_RAD] = 0.01
    est._cached_snapshot = replace(
        base_snap,
        q2_mean_w=q2_true_knots,
        q2_sd_w=(0.005,) * len(DEFAULT_T_GRID_K),
        background_mean_w=0.070,
        background_sd_w=0.002,
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        param_post_mean=tuple(p_mean),
        param_post_sd=tuple(p_sd),
    )
    # Pass exact tight diagonal frozen_cov matching the frozen snapshot
    dim = len(DEFAULT_T_GRID_K) + N_ASSEMBLY_PARAMS
    diag_vars = [0.005**2] * len(DEFAULT_T_GRID_K) + [s**2 for s in p_sd]
    tight_cov = np.diag(diag_vars[:dim])

    res = run_terminal_stationary_shelves_post_freeze(
        plant=plant,
        ledger=ledger,
        estimator=est,
        config=cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=False,
        shelf_dwell_s=20.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.04,
        tol_w=0.05,
        require_initial_settlement=False,
        frozen_cov=tight_cov,
    )
    shelves = res["terminal_stationary_controls"]["shelves"]
    assert len(shelves) == 1
    sh = shelves[0]
    assert sh["settled"] is True
    assert sh["in_descent_support"] is True
    assert sh["t_screen_settled_k"] == pytest.approx(165.0, abs=0.5)
    assert sh["q_rad_pred_w"] == pytest.approx(0.1681, abs=0.005)
    assert sh["contrast_d_w"] is not None
    assert abs(float(sh["contrast_d_w"])) < 0.01
    assert sh["verdict"] == "equivalent"


def test_terminal_stationary_shelves_blocks_control_heating_without_settled_initial_witness() -> None:
    """Bonney hysteresis P1 guard: block all positive-power control heating until T_min_initial is settled."""

    class _CountingPlantProxy:
        def __init__(self, inner: CoupledCryoPlant) -> None:
            self._inner = inner
            self.advance_powers: list[float] = []

        def state(self) -> Any:
            return self._inner.state()

        def advance(self, power_w: float, **kwargs: Any) -> Any:
            self.advance_powers.append(float(power_w))
            return self._inner.advance(power_w, **kwargs)

        def observe(self) -> Any:
            return self._inner.observe()

    def _fresh_setup() -> tuple[PlantConfig, _CountingPlantProxy, ObservationLedger, SequentialBayesianEstimator]:
        sc = make_benchmark_scenarios()[0]
        cfg = PlantConfig(t_init_k=80.0, dt_control_s=0.2, max_horizon_s=600.0)
        raw_plant = CoupledCryoPlant()
        st = raw_plant.reset(sc, cfg)
        ld = ObservationLedger()
        est = SequentialBayesianEstimator(cfg)
        for _ in range(25):
            evs = ld.ingest(raw_plant.observe(), st.now_s)
            est.update(st, evs, ld)
            st = raw_plant.advance(0.0, dt_s=cfg.dt_control_s)
        return cfg, _CountingPlantProxy(raw_plant), ld, est

    # (a) settlement_witness=None -> blocked before any plant.advance
    cfg, proxy_none, ld, est = _fresh_setup()
    snap_before = est.snapshot()
    res_none = run_terminal_stationary_shelves_post_freeze(
        proxy_none,  # type: ignore[arg-type]
        ld,
        est,
        cfg,
        shelf_powers_w=(1.2, 0.4),
        aba_return_check=True,
        settlement_witness=None,
    )
    ctrl_none = res_none["terminal_stationary_controls"]
    assert ctrl_none["control_heating_allowed"] is False
    assert ctrl_none["control_heating_blocked_reason"] == "missing_initial_settlement_witness"
    assert ctrl_none["shelves"] == []
    assert all(p <= 0.0 for p in proxy_none.advance_powers)
    assert len(proxy_none.advance_powers) == 0
    assert ctrl_none["aba_return_check"]["status"] == "unresolved"
    assert ctrl_none["aba_return_check"]["return_consistent"] is None
    assert ctrl_none["power_return_check"]["status"] == "unresolved"
    assert ctrl_none["temp_return_check"]["status"] == "unresolved"
    assert res_none["t_min_initial_k"] is None
    assert res_none["t_min_post_heat_k"] is None
    assert res_none["t_min_post_heat_settled_k"] is None
    assert res_none["t_min_post_heat_observed_k"] is None
    assert res_none["delta_t_min_hysteresis_k"] is None
    assert res_none["frozen_descent"] == snap_before
    assert res_none["post_shelf_refined_posterior"] == snap_before

    # (b) unsettled SettlementWitness(settled=False, ...) -> blocked, zero p > 0 calls
    cfg, proxy_unsettled, ld, est = _fresh_setup()
    w_unsettled = SettlementWitness(
        settled=False,
        status="unresolved_settlement",
        t_min_initial_k=2.87,
        t_min_initial_sd_k=0.004,
        t_raw_min_k=2.86,
        block_drift_k=0.012,
        block_drift_upper_95_k=0.020,
        env_displacement_upper_k=0.001,
        zero_load_duration_s=120.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        reason="drift_above_threshold",
    )
    res_unsettled = run_terminal_stationary_shelves_post_freeze(
        proxy_unsettled,  # type: ignore[arg-type]
        ld,
        est,
        cfg,
        shelf_powers_w=(1.2,),
        settlement_witness=w_unsettled,
    )
    ctrl_unsettled = res_unsettled["terminal_stationary_controls"]
    assert ctrl_unsettled["control_heating_allowed"] is False
    assert (
        ctrl_unsettled["control_heating_blocked_reason"]
        == "witness_not_settled_or_bad_status"
    )
    assert len(proxy_unsettled.advance_powers) == 0
    assert ctrl_unsettled["aba_return_check"]["status"] == "unresolved"

    # (c) settled=True but missing uncertainty (t_min_initial_sd_k=None) -> blocked, zero p > 0 calls
    cfg, proxy_no_sd, ld, est = _fresh_setup()
    w_no_sd = SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=2.87,
        t_min_initial_sd_k=None,
        t_raw_min_k=2.86,
        block_drift_k=0.001,
        block_drift_upper_95_k=0.003,
        env_displacement_upper_k=0.001,
        zero_load_duration_s=120.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        t1_at_settle_k=40.0,
        t_screen_at_settle_k=45.0,
        reason="missing_sd",
    )
    res_no_sd = run_terminal_stationary_shelves_post_freeze(
        proxy_no_sd,  # type: ignore[arg-type]
        ld,
        est,
        cfg,
        shelf_powers_w=(1.2,),
        settlement_witness=w_no_sd,
    )
    ctrl_no_sd = res_no_sd["terminal_stationary_controls"]
    assert ctrl_no_sd["control_heating_allowed"] is False
    assert ctrl_no_sd["control_heating_blocked_reason"] == "invalid_t_min_initial_sd_k"
    assert len(proxy_no_sd.advance_powers) == 0

    # (d) require_initial_settlement=False with unsettled 0_pre -> STILL blocks positive-power shelves!
    cfg, proxy_pre_unsettled, ld, est = _fresh_setup()
    res_pre_unsettled = run_terminal_stationary_shelves_post_freeze(
        proxy_pre_unsettled,  # type: ignore[arg-type]
        ld,
        est,
        cfg,
        shelf_powers_w=(1.2, 0.4),
        aba_return_check=True,
        shelf_dwell_s=60.0,
        max_shelf_s=4.0,
        settlement_witness=None,
        require_initial_settlement=False,
    )
    ctrl_pre = res_pre_unsettled["terminal_stationary_controls"]
    assert ctrl_pre["control_heating_allowed"] is False
    assert ctrl_pre["control_heating_blocked_reason"] == "pre_shelf_unsettled_blocks_control_heating"
    assert len(proxy_pre_unsettled.advance_powers) > 0  # ran 0_pre zero-load only
    assert all(p <= 0.0 for p in proxy_pre_unsettled.advance_powers)  # ZERO p > 0 calls!
    assert len(ctrl_pre["shelves"]) == 1
    assert ctrl_pre["shelves"][0]["label"] == "0_pre"
    assert ctrl_pre["shelves"][0]["settled"] is False
    assert ctrl_pre["aba_return_check"]["status"] == "unresolved"
    assert ctrl_pre["aba_return_check"]["return_consistent"] is None
    assert res_pre_unsettled["t_min_post_heat_k"] is None
    assert res_pre_unsettled["t_min_post_heat_observed_k"] is None


def test_evaluate_belief_rejects_settled_witness_missing_t_min_initial_or_sd() -> None:
    """P2 regression: settlement certification gate rejects witness missing finite T_min_initial or positive SD."""
    run = _build_producer_settled_six_phase_run()
    sc = run["scenario"]
    cfg = run["config"]
    truth = run["plant"].truth_for_evaluator()
    ledger = run["ledger"]
    belief = run["settle_belief"]
    applied = run["applied_powers"]
    branch = run["branch_powers"]
    lc = run["lifecycle_events"]
    good_witness = run["witness"]
    total_t = float(run["state"].now_s)

    # Positive control: genuine producer witness with finite t_min_initial_k & positive SD passes!
    out_ok = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="Arm_Valid_Witness",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=total_t,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=applied,
        branch_powers=branch,
        lifecycle_events=lc,
        settlement_witness=good_witness,
        required_protocol_profile="continuous_six_phase",
        planner_config=run["planner_cfg"],
        noise_config=run["estimator"].noise,
        settlement_belief=belief,
    )
    assert out_ok.extra["protocol_adherence"]["settlement_verified"] is True
    assert "incomplete_terminal_zero_load_settle" not in out_ok.extra["protocol_adherence"]["violations"]

    # Negative controls: missing t_min_initial_k or missing/non-positive t_min_initial_sd_k MUST fail!
    for bad_tmin, bad_sd in ((None, None), (good_witness.t_min_initial_k, None), (good_witness.t_min_initial_k, 0.0), (None, good_witness.t_min_initial_sd_k)):
        out_bad = evaluate_belief_against_truth(
            scenario=sc,
            config=cfg,
            method="Arm_Incomplete_Witness",
            stopping_status="target_reached",
            stopping_reason="claimed",
            total_time_s=total_t,
            belief=belief,
            truth=truth,
            ledger=ledger,
            latencies_ms=[1.0],
            deadline_miss_count=0,
            fallback_count=0,
            wall_time_s=0.1,
            applied_powers=applied,
            branch_powers=branch,
            lifecycle_events=lc,
            settlement_witness=replace(
                good_witness,
                t_min_initial_k=bad_tmin,
                t_min_initial_sd_k=bad_sd,
            ),
            required_protocol_profile="continuous_six_phase",
            planner_config=run["planner_cfg"],
            noise_config=run["estimator"].noise,
            settlement_belief=belief,
        )
        assert out_bad.extra["protocol_adherence"]["settlement_verified"] is False
        assert out_bad.extra["protocol_adherence"]["passed"] is False
        assert out_bad.succeeded is False
        assert "incomplete_terminal_zero_load_settle" in out_bad.extra["protocol_adherence"]["violations"]
        assert "protocol_adherence_failed" in out_bad.extra["certification_failures"]


def test_continuous_six_phase_rejects_missing_empty_and_single_sample_branch_powers() -> None:
    """@codex P1 end-to-end: `continuous_six_phase` rejects branch_powers=None, [], and 1-sample traces."""
    run = _build_producer_settled_six_phase_run()
    sc = run["scenario"]
    cfg = run["config"]
    truth = run["plant"].truth_for_evaluator()
    belief = run["settle_belief"]
    total_t = float(run["state"].now_s)

    # Positive control: complete applied_powers + branch_powers passes continuity & settlement
    out_ok = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="B3_branch_ok",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=total_t,
        belief=belief,
        truth=truth,
        ledger=run["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.05,
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
        settlement_witness=run["witness"],
        required_protocol_profile="continuous_six_phase",
        planner_config=run["planner_cfg"],
        noise_config=run["estimator"].noise,
        settlement_belief=belief,
    )
    assert out_ok.extra["protocol_adherence"]["continuity_passed"] is True
    assert out_ok.extra["protocol_adherence"]["settlement_verified"] is True
    assert out_ok.extra["protocol_adherence"]["passed"] is True

    # Negative controls: None, [], and single-sample branch_powers MUST fail closed!
    for bad_branches in (None, [], [run["branch_powers"][0]]):
        out_bad = evaluate_belief_against_truth(
            scenario=sc,
            config=cfg,
            method="B3_branch_bad",
            stopping_status="target_reached",
            stopping_reason="claimed",
            total_time_s=total_t,
            belief=belief,
            truth=truth,
            ledger=run["ledger"],
            latencies_ms=[1.0],
            deadline_miss_count=0,
            fallback_count=0,
            wall_time_s=0.05,
            applied_powers=run["applied_powers"],
            branch_powers=bad_branches,
            lifecycle_events=run["lifecycle_events"],
            settlement_witness=run["witness"],
            required_protocol_profile="continuous_six_phase",
            planner_config=run["planner_cfg"],
            noise_config=run["estimator"].noise,
            settlement_belief=belief,
        )
        pa = out_bad.extra["protocol_adherence"]
        assert pa["continuity_passed"] is False
        assert pa["passed"] is False
        assert "missing_branch_powers_evidence" in pa["violations"]
        assert "protocol_adherence_failed" in out_bad.extra["certification_failures"]
        assert out_bad.succeeded is False


def test_validate_settlement_witness_rejects_check_settle84_corruptions_identically_at_both_gates() -> None:
    """Astra #10 + check_settle84: identical rejection at BOTH certification & post-freeze shelf gates."""
    run = _build_producer_settled_six_phase_run()
    sc = run["scenario"]
    cfg = run["config"]
    truth = run["plant"].truth_for_evaluator()
    belief = run["settle_belief"]
    good_w = run["witness"]
    total_t = float(run["state"].now_s)

    # Positive control passes validate_settlement_witness directly with tail binding
    ok_direct, reason_direct, vw_direct = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=run["planner_cfg"],
        noise_config=run["estimator"].noise,
        ledger=run["ledger"],
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_direct is True
    assert reason_direct is None
    assert vw_direct == good_w

    # All 5 check_settle84 corruptions + bool-as-number + missing env fields MUST be rejected
    # identically by BOTH `evaluate_belief_against_truth` AND `run_terminal_stationary_shelves_post_freeze`!
    corruptions: list[tuple[dict[str, Any], str]] = [
        ({"status": "unresolved_settlement"}, "witness_not_settled_or_bad_status"),
        ({"zero_load_duration_s": 0.0}, "invalid_zero_load_duration_s"),
        ({"env_displacement_upper_k": 0.3}, "invalid_or_excessive_env_displacement"),
        ({"block_drift_upper_95_k": 0.3}, "invalid_or_excessive_block_drift"),
        ({"t_min_initial_k": -5.0}, "invalid_t_min_initial_k"),
        ({"t_min_initial_sd_k": True}, "invalid_t_min_initial_sd_k"),
        ({"t1_at_settle_k": None}, "invalid_t1_at_settle_k"),
        ({"t_screen_at_settle_k": None}, "invalid_t_screen_at_settle_k"),
    ]
    for mutation, expected_reason in corruptions:
        bad_w = replace(good_w, **mutation)

        # Gate 1: evaluate_belief_against_truth (both target_reached AND diminishing_returns!)
        for stop_st in ("target_reached", "diminishing_returns"):
            out = evaluate_belief_against_truth(
                scenario=sc,
                config=cfg,
                method="B3_oed2",
                stopping_status=stop_st,  # type: ignore[arg-type]
                stopping_reason="claimed",
                total_time_s=total_t,
                belief=belief,
                truth=truth,
                ledger=run["ledger"],
                latencies_ms=[1.0],
                deadline_miss_count=0,
                fallback_count=0,
                wall_time_s=0.05,
                applied_powers=run["applied_powers"],
                branch_powers=run["branch_powers"],
                lifecycle_events=run["lifecycle_events"],
                settlement_witness=bad_w,
                required_protocol_profile="continuous_six_phase",
                planner_config=run["planner_cfg"],
                noise_config=run["estimator"].noise,
                settlement_belief=belief,
            )
            pa = out.extra["protocol_adherence"]
            assert pa["settlement_verified"] is False
            assert pa["settlement_failure_reason"] == expected_reason
            assert "incomplete_terminal_zero_load_settle" in pa["violations"]
            assert "protocol_adherence_failed" in out.extra["certification_failures"]
            assert out.extra["t_min_initial_k"] is None  # NEVER export -5.0 K or unvalidated T_min!
            assert out.extra["t_min_initial_sd_k"] is None
            assert out.succeeded is False

        # Gate 2: run_terminal_stationary_shelves_post_freeze (ZERO positive power!)
        run["plant"].advance_powers.clear()
        shelf_res = run_terminal_stationary_shelves_post_freeze(
            run["plant"],
            run["ledger"],
            run["estimator"],
            cfg,
            shelf_powers_w=(2.5,),
            aba_return_check=True,
            shelf_dwell_s=15.0,
            max_shelf_s=180.0,
            tol_w=0.05,
            settlement_witness=bad_w,
            planner_config=run["planner_cfg"],
            applied_powers=run["applied_powers"],
            branch_powers=run["branch_powers"],
            lifecycle_events=run["lifecycle_events"],
        )
        ctrl = shelf_res["terminal_stationary_controls"]
        assert ctrl["control_heating_allowed"] is False
        assert ctrl["control_heating_blocked_reason"] == expected_reason
        assert len(run["plant"].advance_powers) == 0  # ZERO plant.advance calls!
        assert ctrl["shelves"] == []
        assert ctrl["aba_return_check"]["status"] == "unresolved"
        assert ctrl["aba_return_check"]["return_consistent"] is None
        assert shelf_res["t_min_initial_k"] is None
        assert shelf_res["t_min_post_heat_k"] is None
        assert shelf_res["delta_t_min_hysteresis_k"] is None


def test_evaluate_release_against_truth_forwards_relin_every_windows(monkeypatch) -> None:
    """P2 regression: `evaluate_release_against_truth` accepts and forwards `relin_every_windows` to replay."""
    import formal.adaptive_oed.evaluator as ev_mod

    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(target_sd_w=0.20)
    truth, ledger = _make_full_truth_and_ledger(sc, t_min_reached_k=4.5, t_max_reached_k=280.0)
    belief = _make_belief(
        tuple(float(v) for v in truth.q2_true_w),
        (0.08,) * len(DEFAULT_T_GRID_K),
        visited_mask=(True,) * len(DEFAULT_T_GRID_K),
        with_assembly_params=True,
    )
    seen: dict[str, Any] = {}

    def _stub_replay(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {
            "passed": True,
            "max_mean_diff_w": 0.0,
            "min_sd_ratio": 1.0,
            "max_sd_ratio": 1.0,
            "visited_mask_match": True,
            "reasons": [],
        }

    monkeypatch.setattr(ev_mod, "verify_release_by_replay", _stub_replay)
    out = evaluate_release_against_truth(
        scenario=sc,
        config=cfg,
        method="Arm_Relin_Forward",
        stopping_status="target_reached",
        stopping_reason="claimed",
        total_time_s=1800.0,
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        target_window_schedule=[(10.0, 12.0)],
        relin_every_windows=36,
    )
    assert seen["relin_every_windows"] == 36
    assert seen["target_window_schedule"] == [(10.0, 12.0)]
    assert out.extra["provenance_replay"]["passed"] is True


def test_tail94_symmetry_sd_raw_and_missing_branch_powers_at_both_gates() -> None:
    """Astra #11 + tail94: symmetric rejection of SD -0.95 mK, raw=2.51 K, missing/empty A/B, & diagnostic separation."""
    run = _build_producer_settled_six_phase_run()
    sc = run["scenario"]
    cfg = run["config"]
    truth = run["plant"].truth_for_evaluator()
    belief = run["settle_belief"]
    good_w = run["witness"]
    total_t = float(run["state"].now_s)

    # Positive control: canonical witness returned, extra['settlement_witness'] set, diagnostic None
    ok_pos, reason_pos, canon_w = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=run["planner_cfg"],
        noise_config=run["estimator"].noise,
        ledger=run["ledger"],
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_pos is True and reason_pos is None
    assert canon_w is not None and canon_w is not good_w
    assert canon_w.t_min_initial_k == pytest.approx(float(good_w.t_min_initial_k), abs=1e-12)
    assert canon_w.t_min_initial_sd_k == pytest.approx(float(good_w.t_min_initial_sd_k), abs=1e-12)
    assert canon_w.t_raw_min_k == pytest.approx(float(good_w.t_raw_min_k), abs=1e-12)

    out_good = evaluate_belief_against_truth(
        scenario=sc,
        config=cfg,
        method="B2_preopt",
        stopping_status="target_reached",
        stopping_reason="tail94_good",
        total_time_s=total_t,
        belief=belief,
        truth=truth,
        ledger=run["ledger"],
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.05,
        applied_powers=run["applied_powers"],
        branch_powers=run["branch_powers"],
        lifecycle_events=run["lifecycle_events"],
        settlement_witness=good_w,
        required_protocol_profile="comparator_with_terminal_settle",
        planner_config=run["planner_cfg"],
        noise_config=run["estimator"].noise,
        settlement_belief=belief,
    )
    assert out_good.extra["protocol_adherence"]["settlement_verified"] is True
    assert out_good.extra["settlement_witness"] is not None
    assert out_good.extra["unverified_witness_diagnostic"] is None
    assert out_good.extra["t_raw_min_k"] == pytest.approx(float(good_w.t_raw_min_k), abs=1e-12)

    cases: list[tuple[str, dict[str, Any], str]] = [
        (
            "sd_minus_0p95mK",
            {"settlement_witness": replace(good_w, t_min_initial_sd_k=float(good_w.t_min_initial_sd_k) - 0.00095)},
            "witness_t2_stats_mismatch_ledger_recomputation",
        ),
        (
            "raw_2p51K",
            {"settlement_witness": replace(good_w, t_raw_min_k=2.51)},
            "witness_t_raw_min_mismatch_ledger_min",
        ),
        (
            "missing_branch_powers",
            {"branch_powers": None},
            "insufficient_evidence:missing_branch_powers",
        ),
        (
            "empty_branch_powers",
            {"branch_powers": []},
            "insufficient_evidence:missing_branch_powers",
        ),
        (
            "missing_applied_powers",
            {"applied_powers": None},
            "insufficient_evidence:missing_applied_powers",
        ),
    ]
    for label, overrides, expected_reason in cases:
        kw = {
            "applied_powers": run["applied_powers"],
            "branch_powers": run["branch_powers"],
            "lifecycle_events": run["lifecycle_events"],
            "settlement_witness": good_w,
            "planner_config": run["planner_cfg"],
        }
        kw.update(overrides)

        out = evaluate_belief_against_truth(
            scenario=sc,
            config=cfg,
            method="B2_preopt",
            stopping_status="target_reached",
            stopping_reason=f"tail94_{label}",
            total_time_s=total_t,
            belief=belief,
            truth=truth,
            ledger=run["ledger"],
            latencies_ms=[0.5],
            deadline_miss_count=0,
            fallback_count=0,
            wall_time_s=0.05,
            required_protocol_profile="comparator_with_terminal_settle",
            noise_config=run["estimator"].noise,
            settlement_belief=belief,
            **kw,
        )
        pa = out.extra["protocol_adherence"]
        assert pa["settlement_verified"] is False, label
        assert pa["settlement_failure_reason"] == expected_reason, label
        assert out.extra["settlement_witness"] is None, label
        assert out.extra["unverified_witness_diagnostic"] is not None, label
        assert out.extra["t_min_initial_k"] is None, label
        assert out.extra["t_min_initial_sd_k"] is None, label
        assert out.extra["t_raw_min_k"] is None, label

        run["plant"].advance_powers.clear()
        res = run_terminal_stationary_shelves_post_freeze(
            run["plant"],
            run["ledger"],
            run["estimator"],
            cfg,
            shelf_powers_w=(2.5,),
            aba_return_check=True,
            shelf_dwell_s=15.0,
            max_shelf_s=180.0,
            tol_w=0.05,
            **kw,
        )
        ctrl = res["terminal_stationary_controls"]
        assert ctrl["control_heating_allowed"] is False, label
        assert ctrl["control_heating_blocked_reason"] == expected_reason, label
        assert len(run["plant"].advance_powers) == 0, label
        assert ctrl["aba_return_check"]["status"] == "unresolved", label
        assert res["t_min_initial_k"] is None, label
        assert res["t_min_initial_sd_k"] is None, label


def test_astra11_strict_power_trace_cadence_alignment_and_exact_tolerances() -> None:
    """Astra #11 §4: reject 4 s hole, duplicate timestamp, missing 1 tick, 0.4 s early end, +9 mK T1, missing anchors/belief."""
    run = _build_producer_settled_six_phase_run()
    cfg = run["config"]
    pcfg = run["planner_cfg"]
    noise_cfg = run["estimator"].noise
    ledger = run["ledger"]
    belief = run["settle_belief"]
    good_w = run["witness"]
    applied = list(run["applied_powers"])
    branch = list(run["branch_powers"])
    lc = dict(run["lifecycle_events"])
    total_t = float(run["state"].now_s)
    t0 = float(lc["zero_confirmed_s"])

    # Locate an interior index strictly inside the zero-load interval
    mid_idx = next(i for i, (t, _) in enumerate(applied) if t >= t0 + 60.0)

    # 1. 4 s hole in BOTH applied & branch powers inside zero-load interval (drop 20 ticks = 4.0 s)
    applied_hole = applied[:mid_idx] + applied[mid_idx + 20 :]
    branch_hole = branch[:mid_idx] + branch[mid_idx + 20 :]
    ok_hole, reason_hole, _ = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=pcfg,
        noise_config=noise_cfg,
        ledger=ledger,
        applied_powers=applied_hole,
        branch_powers=branch_hole,
        lifecycle_events=lc,
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_hole is False
    assert reason_hole == "reheating_or_gap_in_zero_load_applied_powers"

    # 2. Duplicate branch timestamp -> strictly increasing timestamp check rejects!
    branch_dup = list(branch)
    branch_dup.insert(mid_idx, branch_dup[mid_idx])
    ok_dup, reason_dup, _ = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=pcfg,
        noise_config=noise_cfg,
        ledger=ledger,
        applied_powers=applied,
        branch_powers=branch_dup,
        lifecycle_events=lc,
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_dup is False
    assert reason_dup == "nonfinite_or_nonmonotonic_branch_powers"

    # 3. Missing 1 single 0.2 s branch tick in the middle -> rejected!
    branch_miss1 = branch[:mid_idx] + branch[mid_idx + 1 :]
    ok_m1, reason_m1, _ = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=pcfg,
        noise_config=noise_cfg,
        ledger=ledger,
        applied_powers=applied,
        branch_powers=branch_miss1,
        lifecycle_events=lc,
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_m1 is False
    assert reason_m1 in (
        "reheating_or_gap_in_zero_load_branch_powers",
        "branch_vs_applied_power_mismatch",
    )

    # 4. Ending 0.4 s (2 ticks) early on applied + branch -> rejected!
    ok_early, reason_early, _ = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=pcfg,
        noise_config=noise_cfg,
        ledger=ledger,
        applied_powers=applied[:-2],
        branch_powers=branch[:-2],
        lifecycle_events=lc,
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_early is False
    assert reason_early in (
        "zero_load_applied_power_clock_mismatch",
        "insufficient_zero_load_applied_power_tail",
    )

    # 5. +9 mK T1 perturbation -> rejected at 1e-9 K tolerance!
    ok_t1, reason_t1, _ = validate_settlement_witness(
        replace(good_w, t1_at_settle_k=float(good_w.t1_at_settle_k) + 0.009),
        config=cfg,
        planner_config=pcfg,
        noise_config=noise_cfg,
        ledger=ledger,
        applied_powers=applied,
        branch_powers=branch,
        lifecycle_events=lc,
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_t1 is False
    assert reason_t1 == "witness_t1_mismatch_ledger"

    # 6. Missing lifecycle anchors under require_tail_binding=True -> rejected!
    ok_lc, reason_lc, _ = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=pcfg,
        noise_config=noise_cfg,
        ledger=ledger,
        applied_powers=applied,
        branch_powers=branch,
        lifecycle_events=None,
        belief=belief,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_lc is False
    assert reason_lc == "insufficient_evidence:missing_lifecycle_anchors"

    # 7. Missing settlement belief under require_tail_binding=True -> rejected!
    ok_bel, reason_bel, _ = validate_settlement_witness(
        good_w,
        config=cfg,
        planner_config=pcfg,
        noise_config=noise_cfg,
        ledger=ledger,
        applied_powers=applied,
        branch_powers=branch,
        lifecycle_events=lc,
        belief=None,
        total_time_s=total_t,
        require_tail_binding=True,
    )
    assert ok_bel is False
    assert reason_bel == "insufficient_evidence:missing_settlement_belief"


def test_clock104_two_sided_clock_seam_live_entry_off_and_diag_noab_separation() -> None:
    """Astra #12 + clock104: two-sided clock seam, mandatory live entry OFF, diag_noab, & +1 tick completion."""
    # 1. `later` (20 s unrecorded zero-load drift past t_B) -> blocked at BOTH gates
    run_later = _build_producer_settled_six_phase_run()
    cfg = run_later["config"]
    for _ in range(100):
        run_later["plant"].advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    now_later = float(run_later["plant"].state().now_s)
    out_later = evaluate_belief_against_truth(
        scenario=run_later["scenario"],
        config=cfg,
        method="B2_preopt",
        stopping_status="target_reached",
        stopping_reason="clock104_later",
        total_time_s=now_later,
        belief=run_later["settle_belief"],
        truth=run_later["plant"].truth_for_evaluator(),
        ledger=run_later["ledger"],
        latencies_ms=[0.5],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.05,
        applied_powers=run_later["applied_powers"],
        branch_powers=run_later["branch_powers"],
        lifecycle_events=run_later["lifecycle_events"],
        settlement_witness=run_later["witness"],
        required_protocol_profile="comparator_with_terminal_settle",
        planner_config=run_later["planner_cfg"],
        noise_config=run_later["estimator"].noise,
        settlement_belief=run_later["settle_belief"],
    )
    pa_later = out_later.extra["protocol_adherence"]
    assert pa_later["settlement_verified"] is False
    assert pa_later["settlement_failure_reason"] == "settlement_clock_gap_to_completion"
    assert out_later.extra["t_min_initial_k"] is None

    run_later["plant"].advance_powers.clear()
    res_later = run_terminal_stationary_shelves_post_freeze(
        run_later["plant"],
        run_later["ledger"],
        run_later["estimator"],
        cfg,
        shelf_powers_w=(2.5,),
        aba_return_check=True,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        tol_w=0.05,
        settlement_witness=run_later["witness"],
        planner_config=run_later["planner_cfg"],
        applied_powers=run_later["applied_powers"],
        branch_powers=run_later["branch_powers"],
        lifecycle_events=run_later["lifecycle_events"],
    )
    ctrl_later = res_later["terminal_stationary_controls"]
    assert ctrl_later["control_heating_allowed"] is False
    assert ctrl_later["control_heating_blocked_reason"] == "settlement_clock_gap_to_completion"
    assert ctrl_later["initial_settlement_certified"] is False
    assert res_later["initial_settlement_certified"] is False
    assert len(run_later["plant"].advance_powers) == 0
    assert res_later["t_min_initial_k"] is None
    assert res_later["delta_t_min_hysteresis_k"] is None

    # 2. `hidden_heat` & `stale_noaba` (live plant heated 0.3 W past t_B) -> ALWAYS blocked, even with aba_return_check=False or require_initial_settlement=False!
    for aba_flag, req_flag in ((True, True), (False, True), (False, False)):
        run_hh = _build_producer_settled_six_phase_run()
        for _ in range(100):
            run_hh["plant"].advance(0.3, dt_s=run_hh["config"].dt_control_s, actuator_mode="TRACK")
        run_hh["plant"].advance_powers.clear()
        res_hh = run_terminal_stationary_shelves_post_freeze(
            run_hh["plant"],
            run_hh["ledger"],
            run_hh["estimator"],
            run_hh["config"],
            shelf_powers_w=(2.5,),
            aba_return_check=aba_flag,
            require_initial_settlement=req_flag,
            shelf_dwell_s=15.0,
            max_shelf_s=180.0,
            tol_w=0.05,
            settlement_witness=run_hh["witness"],
            planner_config=run_hh["planner_cfg"],
            applied_powers=run_hh["applied_powers"],
            branch_powers=run_hh["branch_powers"],
            lifecycle_events=run_hh["lifecycle_events"],
        )
        ctrl_hh = res_hh["terminal_stationary_controls"]
        assert ctrl_hh["control_heating_allowed"] is False
        assert ctrl_hh["control_heating_blocked_reason"] == "live_plant_not_confirmed_off_at_control_entry"
        assert ctrl_hh["initial_settlement_certified"] is False
        assert len(run_hh["plant"].advance_powers) == 0
        assert res_hh["t_min_initial_k"] is None
        assert res_hh["delta_t_min_hysteresis_k"] is None
        if aba_flag:
            assert ctrl_hh["aba_return_check"]["status"] == "unresolved"
        else:
            assert ctrl_hh["aba_return_check"] is None

    # Tripped live plant ALSO blocked even in diagnostic mode!
    run_trip = _build_producer_settled_six_phase_run()
    run_trip["raw_plant"]._tripped = True
    run_trip["plant"].advance_powers.clear()
    res_trip = run_terminal_stationary_shelves_post_freeze(
        run_trip["plant"],
        run_trip["ledger"],
        run_trip["estimator"],
        run_trip["config"],
        shelf_powers_w=(2.5,),
        aba_return_check=False,
        require_initial_settlement=False,
        settlement_witness=run_trip["witness"],
        planner_config=run_trip["planner_cfg"],
        applied_powers=run_trip["applied_powers"],
        branch_powers=run_trip["branch_powers"],
        lifecycle_events=run_trip["lifecycle_events"],
    )
    assert res_trip["terminal_stationary_controls"]["control_heating_allowed"] is False
    assert (
        res_trip["terminal_stationary_controls"]["control_heating_blocked_reason"]
        == "live_plant_tripped_or_done_at_control_entry"
    )
    assert len(run_trip["plant"].advance_powers) == 0

    # 3. `diag_noab` (require_initial_settlement=False, branch_powers=None, live plant OFF):
    #    Diagnostic shelves run, YET initial_settlement_certified=False and t_min_initial_k / hysteresis stay None!
    run_diag = _build_producer_settled_six_phase_run()
    res_diag = run_terminal_stationary_shelves_post_freeze(
        run_diag["plant"],
        run_diag["ledger"],
        run_diag["estimator"],
        run_diag["config"],
        shelf_powers_w=(2.5,),
        aba_return_check=True,
        require_initial_settlement=False,
        shelf_dwell_s=15.0,
        max_shelf_s=180.0,
        slope_limit_k_per_min=0.08,
        tol_w=0.05,
        settlement_witness=run_diag["witness"],
        planner_config=run_diag["planner_cfg"],
        applied_powers=run_diag["applied_powers"],
        branch_powers=None,
        lifecycle_events=run_diag["lifecycle_events"],
    )
    ctrl_diag = res_diag["terminal_stationary_controls"]
    assert res_diag["initial_settlement_certified"] is False
    assert ctrl_diag["initial_settlement_certified"] is False
    assert ctrl_diag["initial_settlement_failure_reason"] == "insufficient_evidence:missing_branch_powers"
    assert ctrl_diag["control_heating_allowed"] is True
    assert res_diag["t_min_initial_k"] is None
    assert res_diag["t_min_initial_sd_k"] is None
    assert res_diag["delta_t_min_hysteresis_k"] is None
    assert ctrl_diag["t_min_initial_k"] is None
    assert ctrl_diag["t_min_initial_sd_k"] is None
    assert ctrl_diag["delta_t_min_hysteresis_k"] is None
    assert ctrl_diag["aba_return_check"] is not None
    assert ctrl_diag["aba_return_check"]["delta_t2_k"] is not None

    # 4. Nominal +1 tick RUN_COMPLETE (`E = t_B + dt`): passes intact, rejects deleted final tick,
    #    rejects positive power on the completion step, rejects missing total_time_s & bad stop_time_s!
    run_p1 = _build_producer_settled_six_phase_run()
    dt_p1 = float(run_p1["config"].dt_control_s)
    t_b = float(run_p1["lifecycle_events"]["base_settled_s"])
    st_p1 = run_p1["plant"].advance(0.0, dt_s=dt_p1, actuator_mode="TRACK")
    t_e_plus1 = float(st_p1.now_s)
    assert t_e_plus1 == t_b + dt_p1
    lc_plus1 = dict(run_p1["lifecycle_events"], stop_time_s=t_e_plus1)
    applied_plus1 = list(run_p1["applied_powers"]) + [(t_e_plus1, st_p1.last_applied_power_w)]
    branch_plus1 = list(run_p1["branch_powers"]) + [(t_e_plus1, st_p1.power_a_w, st_p1.power_b_w)]

    completion_check = {
        "config": run_p1["config"],
        "planner_config": run_p1["planner_cfg"],
        "noise_config": run_p1["estimator"].noise,
        "ledger": run_p1["ledger"],
        "applied_powers": applied_plus1,
        "branch_powers": branch_plus1,
        "lifecycle_events": lc_plus1,
        "belief": run_p1["settle_belief"],
        "total_time_s": t_e_plus1,
        "require_tail_binding": True,
    }
    ok_no_observation, reason_no_observation, _ = validate_settlement_witness(run_p1["witness"], **completion_check)
    assert ok_no_observation is False and reason_no_observation == "UNVERIFIED"

    run_p1["ledger"].ingest(run_p1["plant"].observe(), t_e_plus1)
    ok_p1, reason_p1, _ = validate_settlement_witness(run_p1["witness"], **completion_check)
    assert ok_p1 is True and reason_p1 is None

    # Deleting the final completion tick from applied_powers (or branch_powers) MUST fail!
    ok_del_a, reason_del_a, _ = validate_settlement_witness(
        run_p1["witness"],
        config=run_p1["config"],
        planner_config=run_p1["planner_cfg"],
        noise_config=run_p1["estimator"].noise,
        ledger=run_p1["ledger"],
        applied_powers=applied_plus1[:-1],
        branch_powers=branch_plus1,
        lifecycle_events=lc_plus1,
        belief=run_p1["settle_belief"],
        total_time_s=t_e_plus1,
        require_tail_binding=True,
    )
    assert ok_del_a is False and reason_del_a == "zero_load_applied_power_clock_mismatch"

    ok_del_b, reason_del_b, _ = validate_settlement_witness(
        run_p1["witness"],
        config=run_p1["config"],
        planner_config=run_p1["planner_cfg"],
        noise_config=run_p1["estimator"].noise,
        ledger=run_p1["ledger"],
        applied_powers=applied_plus1,
        branch_powers=branch_plus1[:-1],
        lifecycle_events=lc_plus1,
        belief=run_p1["settle_belief"],
        total_time_s=t_e_plus1,
        require_tail_binding=True,
    )
    assert ok_del_b is False and reason_del_b == "zero_load_branch_power_clock_mismatch"

    # Reheating on the +1 tick completion step [t_B, t_B + dt] MUST fail!
    ok_reheat_p1, reason_reheat_p1, _ = validate_settlement_witness(
        run_p1["witness"],
        config=run_p1["config"],
        planner_config=run_p1["planner_cfg"],
        noise_config=run_p1["estimator"].noise,
        ledger=run_p1["ledger"],
        applied_powers=list(run_p1["applied_powers"]) + [(t_e_plus1, 0.2)],
        branch_powers=list(run_p1["branch_powers"]) + [(t_e_plus1, 0.1, 0.1)],
        lifecycle_events=lc_plus1,
        belief=run_p1["settle_belief"],
        total_time_s=t_e_plus1,
        require_tail_binding=True,
    )
    assert ok_reheat_p1 is False and reason_reheat_p1 == "reheating_or_gap_in_zero_load_applied_powers"

    # Missing total_time_s under require_tail_binding=True & mismatched stop_time_s MUST fail!
    ok_no_e, reason_no_e, _ = validate_settlement_witness(
        run_p1["witness"],
        config=run_p1["config"],
        planner_config=run_p1["planner_cfg"],
        noise_config=run_p1["estimator"].noise,
        ledger=run_p1["ledger"],
        applied_powers=applied_plus1,
        branch_powers=branch_plus1,
        lifecycle_events=lc_plus1,
        belief=run_p1["settle_belief"],
        total_time_s=None,
        require_tail_binding=True,
    )
    assert ok_no_e is False and reason_no_e == "insufficient_evidence:missing_total_time_s"

    ok_bad_stop, reason_bad_stop, _ = validate_settlement_witness(
        run_p1["witness"],
        config=run_p1["config"],
        planner_config=run_p1["planner_cfg"],
        noise_config=run_p1["estimator"].noise,
        ledger=run_p1["ledger"],
        applied_powers=applied_plus1,
        branch_powers=branch_plus1,
        lifecycle_events=dict(lc_plus1, stop_time_s=t_e_plus1 + 5.0),
        belief=run_p1["settle_belief"],
        total_time_s=t_e_plus1,
        require_tail_binding=True,
    )
    assert ok_bad_stop is False and reason_bad_stop == "settlement_clock_gap_to_completion"
