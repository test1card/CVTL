"""M5 Lean 4 <-> Python executable certificate bridge tests.

Verifies:
1. Positive end-to-end certification of real `CoupledCryoPlant` + `B2CvtlController`
   traces (with signed enthalpy balance <= 1 uW, deduplicated causal ledger, VirtualBody
   capacity, and `select_window` optimality) in BOTH Python and Lean 4 (`decide +kernel`,
   `-DwarningAsError=true`).
2. Real `Oed2Planner` (`B3_oed2`) traced decisions with overlapping interval-cost menus
   and window-optimality certificates verified in BOTH Python and Lean 4.
3. Explicit Python <-> Lean parity on missed-deadline fallback decisions.
4. Rejection of ALL 3 audit counterexamples (empty events without valid prior history /
   below minRequiredSamples, out-of-range coverage=2 & maxSd=-1, negative aperture in
   badEvents) in BOTH Python and Lean 4.
5. Comprehensive per-field corruption matrix flipping every invariant field of a valid
   certificate and proving rejection in BOTH Python and Lean 4 (`decide +kernel`).
6. CLI end-to-end execution (`--trace`, `--out`, `--run-lean`) on valid and tampered traces.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

# Local repo-root bootstrap so pytest runs cleanly from `python/` without manual PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.baselines import B2CvtlController
from formal.adaptive_oed.certify_trace import (
    MenuCertificate,
    MenuOptionCert,
    RationalEvent,
    StepCertificate,
    ThermalStepLedger,
    TraceCertificateCollector,
    WindowCertificate,
    audit_certificates,
    build_menu_certificate,
    build_prior_chain_witness,
    build_step_certificate,
    build_window_certificate,
    check_step_certificate,
    check_terminal_release,
    check_trace_chain,
    load_trace_certificates,
    resolve_lean_toolchain,
    safe_fallback_power_rat,
    seal_publication_bundle,
    snapshot_plant_energy,
    verify_certificates_in_lean,
    verify_publication_bundle,
    verify_terminal_release_in_lean,
    verify_trace_chain_in_lean,
)
from formal.adaptive_oed.certify_trace import (
    main as certify_cli_main,
)
from formal.adaptive_oed.contracts import (
    BenchmarkScenario,
    InputEvent,
    ObservationLedger,
    PlantConfig,
)
from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant
from formal.adaptive_oed.windows import select_window

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _has_lean_mathlib() -> bool:
    """Return True when Lean 4 + Mathlib are available (or force-enabled via OED2_REQUIRE_LEAN=1)."""
    if os.environ.get("OED2_REQUIRE_LEAN", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        resolve_lean_toolchain()
    except FileNotFoundError:
        return False
    return True


def _make_clean_baseline_cert() -> StepCertificate:
    """Build a valid rational StepCertificate with both WindowCertificate and MenuCertificate."""
    ev1 = RationalEvent(
        channel="T2",
        conversion_id=101,
        sample_time_s=Fraction(10, 1),
        available_time_s=Fraction(51, 5),
        aperture_s=Fraction(1, 10),
        value=Fraction(42, 1),
        is_good=True,
        unit="K",
        source_id="ls218",
    )
    ev2 = RationalEvent(
        channel="T2",
        conversion_id=102,
        sample_time_s=Fraction(11, 1),
        available_time_s=Fraction(56, 5),
        aperture_s=Fraction(1, 10),
        value=Fraction(41, 1),
        is_good=True,
        unit="K",
        source_id="ls218",
    )
    bad_ev = RationalEvent(
        channel="T1",
        conversion_id=103,
        sample_time_s=Fraction(11, 1),
        available_time_s=Fraction(57, 5),
        aperture_s=Fraction(1, 20),
        value=Fraction(0, 1),
        is_good=False,
        unit="K",
        source_id="ls218",
    )
    wcert = WindowCertificate(
        a_eff=Fraction(2, 1),
        b_eff=Fraction(1, 20),
        d_eff=Fraction(1, 500),
        l_min=Fraction(10, 1),
        l_max=Fraction(30, 1),
        quantum=Fraction(2, 1),
        n_grid=10,
        chosen_idx=4,
        target_err=Fraction(1, 5),
        domain_valid=True,
        claimed_status="within_model_budget",
        reason="shortest_sufficient_k=4_of_10",
    )
    mcert = MenuCertificate(
        options=(
            MenuOptionCert(
                mode_id="hold_pace",
                power_w=Fraction(5, 1),
                cost_lo=Fraction(9, 10),
                cost_hi=Fraction(1, 1),
                admissible=True,
            ),
            MenuOptionCert(
                mode_id="slow_brake",
                power_w=Fraction(6, 1),
                cost_lo=Fraction(19, 20),
                cost_hi=Fraction(11, 10),
                admissible=True,
            ),
            MenuOptionCert(
                mode_id="over_limit",
                power_w=Fraction(45, 1),
                cost_lo=Fraction(0, 1),
                cost_hi=Fraction(0, 1),
                admissible=False,
            ),
        ),
        chosen_mode_id="hold_pace",
        chosen_power_w=Fraction(5, 1),
        chosen_cost_lo=Fraction(9, 10),
        chosen_cost_hi=Fraction(1, 1),
        possible_winners=("hold_pace", "slow_brake"),
        tie_break_rule="deterministic_first_argmin_on_nominal_cost",
    )
    return StepCertificate(
        c_real=Fraction(120, 1),
        c_virt=Fraction(25, 1),
        d_h_real=Fraction(-5, 1),
        e_in=Fraction(10, 1),
        e_out=Fraction(15, 1),
        energy_tol=Fraction(1, 1000),
        now=Fraction(12, 1),
        events=(ev1, ev2),
        bad_events=(bad_ev,),
        prior_ledger_valid=True,
        prior_unique_count=100,
        min_required_samples=10,
        power_w=Fraction(5, 1),
        p_env=Fraction(38, 1),
        p_prev=Fraction(6, 1),
        slew_up=Fraction(1, 2),
        slew_down=Fraction(2, 1),
        p_no_rev=Fraction(12, 1),
        deadline_missed=False,
        coverage=Fraction(1, 1),
        min_coverage=Fraction(19, 20),
        max_sd=Fraction(1, 10),
        target_sd=Fraction(3, 20),
        calibrated=True,
        best_marginal_gain=Fraction(1, 100),
        gain_threshold=Fraction(1, 20),
        allow_diminishing_stop=True,
        horizon_exhausted=False,
        feasible_menu_nonempty=True,
        claimed_stop="target_reached",
        window_cert=wcert,
        menu_cert=mcert,
        step_index=0,
        label="baseline_valid",
    )


def _run_real_b2_trace_certificates() -> list[StepCertificate]:
    """Run a real CoupledCryoPlant + B2CvtlController trace and collect certified steps."""
    scenario = BenchmarkScenario(
        scenario_id="cert_b2_smoke",
        seed=4041,
        split="dev",
        dropout_prob=0.05,
    )
    # Start near VirtualBody engage temperature so we cover armed + running ticks quickly.
    cfg = PlantConfig(
        dt_control_s=1.0,
        max_horizon_s=4000.0,
        t_init_k=212.0,
        ls218_poll_interval_s=0.6,
        keithley_poll_interval_s=0.25,
    )
    plant = CoupledCryoPlant()
    state = plant.reset(scenario, cfg)
    ledger = ObservationLedger()
    ctrl = B2CvtlController(t_engage_k=210.0, p_max_w=26.0, min_heat_capacity_j_per_k=120.0)
    ctrl.reset(cfg)

    collector = TraceCertificateCollector(
        cfg,
        min_coverage=0.85,
        min_required_samples=10,
        default_c_virt_j_per_k=120.0,
    )

    selected_certs: list[StepCertificate] = []
    # Run 35 real 1-second ticks covering armed cooldown -> VirtualBody engagement -> active power ramp.
    for tick in range(35):
        raw_events = plant.observe()
        # Separate genuinely new bad/dropped events (not already seen) for explicit aperture auditing.
        seen_before = {(ev.channel, ev.conversion_id) for ev in ledger.events}
        accepted = ledger.ingest(raw_events, state.now_s)
        accepted_keys = {(ev.channel, ev.conversion_id) for ev in accepted}
        new_bad: list[InputEvent] = []
        seen_bad_batch: set[tuple[str, int]] = set()
        for ev in raw_events:
            key = (ev.channel, ev.conversion_id)
            if (
                key not in seen_before
                and key not in accepted_keys
                and key not in seen_bad_batch
                and ev.quality != "good"
            ):
                new_bad.append(ev)
                seen_bad_batch.add(key)

        action = ctrl.step(state, accepted, ledger)
        belief = ctrl.belief()

        e_before = snapshot_plant_energy(plant)
        next_state = plant.advance(action.power_w, dt_s=cfg.dt_control_s)
        e_after = snapshot_plant_energy(plant)

        # Evaluate a real continuous adaptive window at this plant state too.
        t2_cur = state.t2_latest_k if state.t2_latest_k is not None else cfg.t_init_k
        win_dec = select_window(
            now_s=state.now_s,
            temp_k=t2_cur,
            cooling_rate_k_per_s=0.05,
            belief=belief,
            config=cfg,
            applied_power_w=state.last_applied_power_w,
        )
        c_virt = (
            ctrl.virtual_body.heat_capacity_j_per_k()
            if ctrl.virtual_body is not None
            else 120.0
        )
        cert = collector.record_step(
            state_before=state,
            action=action,
            belief=belief,
            accepted_events=accepted,
            bad_events=new_bad,
            dt_s=cfg.dt_control_s,
            energy_before=e_before,
            energy_after=e_after,
            applied_power_w=next_state.last_applied_power_w,
            c_virt_j_per_k=c_virt,
            window_decision=win_dec,
            label=f"b2_{ctrl.phase}_tick_{tick}",
        )
        # Keep a representative subset (first tick, armed/running transition, active VB ticks, final tick)
        if tick in (0, 5, 12, 20, 28, 34) or len(new_bad) > 0:
            selected_certs.append(cert)
        state = next_state

    assert ctrl.phase == "running", f"expected B2 VirtualBody to engage, got phase={ctrl.phase}"
    assert any(c.power_w > 0 for c in selected_certs), "expected nonzero B2 heater power in trace"
    return selected_certs


# ---------------------------------------------------------------------------
# 1. Positive tests: real CoupledCryoPlant + B2CvtlController & Oed2Planner
# ---------------------------------------------------------------------------


def test_real_b2_trace_passes_python_and_lean(tmp_path: Path) -> None:
    """Real CoupledCryoPlant + B2CvtlController trace passes BOTH Python mirror & Lean decide +kernel."""
    certs = _run_real_b2_trace_certificates()
    assert len(certs) >= 6

    # Python mirror check on every real step
    for cert in certs:
        py_res = check_step_certificate(cert)
        assert py_res.passed, f"Python rejected valid B2 step {cert.label}: {py_res.failures}"

    # Verify JSON roundtrip preserves exact rational certificates
    trace_file = tmp_path / "b2_trace.json"
    trace_file.write_text(
        json.dumps({"certificates": [c.to_dict() for c in certs]}, indent=2),
        encoding="utf-8",
    )
    reloaded = load_trace_certificates(trace_file)
    assert reloaded == certs

    # Real Lean 4 kernel verification (`decide +kernel`, `-DwarningAsError=true`)
    if _has_lean_mathlib():
        lean_res = verify_certificates_in_lean(reloaded, expected=True)
        assert lean_res.exit_code == 0, f"Lean verification failed:\n{lean_res.stderr}"
        assert lean_res.passed is True
        assert lean_res.checked_count == len(reloaded)


def test_real_oed2_planner_traced_decision_and_interval_menu_pass_lean() -> None:
    """Real Oed2Planner traced step + overlapping interval-cost menu passes Python and Lean."""
    scenario = BenchmarkScenario(scenario_id="cert_b3_smoke", seed=5051, split="dev")
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=4000.0, t_init_k=140.0)
    plant = CoupledCryoPlant()
    state = plant.reset(scenario, cfg)
    ledger = ObservationLedger()

    planner_cfg = PlannerConfig(decision_period_s=2.0, deadline_ms=500.0)
    planner = Oed2Planner(planner_config=planner_cfg)
    planner.reset(cfg)

    traced_certs: list[StepCertificate] = []
    prior_count = 0
    for tick in range(6):
        raw = plant.observe()
        accepted = ledger.ingest(raw, state.now_s)
        action = planner.step(state, accepted, ledger)
        belief = planner.belief()

        e_before = snapshot_plant_energy(plant)
        next_state = plant.advance(action.power_w, dt_s=cfg.dt_control_s)
        e_after = snapshot_plant_energy(plant)

        # Build an interval-cost menu around the real applied power with overlapping uncertainty bounds
        p_app = next_state.last_applied_power_w
        p_alt = min(cfg.p_max_w, p_app + 0.1)
        menu_cert = build_menu_certificate(
            candidates=[
                (action.menu_id or action.mode, p_app, 0.42, 0.50),
                ("alt_neighbor", p_alt, 0.46, 0.55),
                ("inadmissible_spike", cfg.p_max_w + 5.0, 0.01, 0.02),
            ],
            chosen_mode_id=action.menu_id or action.mode,
            chosen_power_w=p_app,
            p_env_w=cfg.p_max_w,
            p_prev_w=state.last_applied_power_w,
            slew_up_w=cfg.slew_up_w_per_s * cfg.dt_control_s,
            slew_down_w=cfg.slew_down_w_per_s * cfg.dt_control_s,
            p_no_rev_w=cfg.p_max_w,
        )
        # Overlapping intervals [0.42, 0.50] and [0.46, 0.55] -> both admissible options are possible winners
        assert len(menu_cert.possible_winners) == 2
        assert menu_cert.tie_break_rule == "deterministic_first_argmin_on_nominal_cost"

        t2_ref = state.t2_latest_k if state.t2_latest_k is not None else cfg.t_init_k
        thermal = ThermalStepLedger(
            c_real_j_per_k=max(
                action.window_decision.local_c_j_per_k
                if action.window_decision is not None
                else 0.0,
                100.0,
            ),
            c_virt_j_per_k=max(planner_cfg.virtual_body_c_min_j_per_k, 12.0),
            d_h_real_j=e_after[0] - e_before[0],
            e_in_j=e_after[1] - e_before[1],
            e_out_j=e_after[2] - e_before[2],
            energy_tol_j=1e-6 * cfg.dt_control_s,
        )
        win_cert = (
            build_window_certificate(
                action.window_decision,
                temp_k=t2_ref,
                config=cfg,
                belief=belief,
                applied_power_w=state.last_applied_power_w,
            )
            if action.window_decision is not None
            else None
        )
        cert = build_step_certificate(
            state=state,
            config=cfg,
            action=action,
            belief=belief,
            ledger=ledger,
            events=accepted,
            prior_ledger_valid=True,
            prior_unique_count=prior_count,
            min_required_samples=10,
            dt_s=cfg.dt_control_s,
            power_w_override=p_app,
            thermal=thermal,
            min_coverage=planner_cfg.target_coverage_frac,
            gain_threshold=planner_cfg.min_gain_w_per_hr,
            allow_diminishing_stop=False,
            window_cert=win_cert,
            menu_cert=menu_cert,
            step_index=tick,
            label=f"b3_tick_{tick}",
        )
        if tick in (0, 2, 5):
            traced_certs.append(cert)
        prior_count += sum(1 for ev in accepted if ev.quality == "good")
        state = next_state

    for cert in traced_certs:
        res = check_step_certificate(cert)
        assert res.passed, f"Python rejected valid B3 step {cert.label}: {res.failures}"

    if _has_lean_mathlib():
        lean_res = verify_certificates_in_lean(traced_certs, expected=True)
        assert lean_res.exit_code == 0, f"Lean rejected valid B3 trace:\n{lean_res.stderr}"
        assert lean_res.passed is True


# ---------------------------------------------------------------------------
# 2. Missed-deadline fallback parity test (Python <-> Lean)
# ---------------------------------------------------------------------------


def test_deadline_miss_fallback_parity_python_and_lean() -> None:
    """Missed-deadline fallback decision achieves exact Python <-> Lean parity (pass & reject)."""
    # 1) Trigger a real deadline-miss fallback inside Oed2Planner using a synthetic slow clock.
    scenario = BenchmarkScenario(scenario_id="cert_deadline", seed=6061, split="dev")
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=1000.0, t_init_k=120.0)
    plant = CoupledCryoPlant()
    state = plant.reset(scenario, cfg)
    ledger = ObservationLedger()

    ticks = [0.0]

    def slow_clock() -> float:
        ticks[0] += 0.25  # +250 ms per call -> immediately exceeds 100 ms deadline_ms
        return ticks[0]

    planner = Oed2Planner(
        planner_config=PlannerConfig(deadline_ms=100.0),
        clock_fn=slow_clock,
    )
    planner.reset(cfg)
    accepted = ledger.ingest(plant.observe(), state.now_s)
    fb_action = planner.step(state, accepted, ledger)
    assert fb_action.fallback_used is True

    # 2) Build both valid fallback (power_w == safe_fallback_power_rat) and corrupted fallback certs.
    base = _make_clean_baseline_cert()
    valid_fallback = replace(
        base,
        deadline_missed=True,
        power_w=safe_fallback_power_rat(base),  # max(0, 6 - 2) = 4
        label="valid_deadline_fallback",
    )
    corrupted_fallback = replace(
        base,
        deadline_missed=True,
        power_w=Fraction(5, 1),  # admissible normally, but != fallback 4!
        label="corrupted_deadline_fallback",
    )

    assert check_step_certificate(valid_fallback).passed is True
    bad_py = check_step_certificate(corrupted_fallback)
    assert bad_py.passed is False
    assert "control.deadline_fallback_power_mismatch" in bad_py.failures

    if _has_lean_mathlib():
        # Lean MUST accept valid fallback (expected=True -> exit 0)
        lean_ok = verify_certificates_in_lean([valid_fallback], expected=True)
        assert lean_ok.passed is True and lean_ok.exit_code == 0

        # Lean MUST reject corrupted fallback when claiming true (exit != 0)
        lean_reject_claim = verify_certificates_in_lean([corrupted_fallback], expected=True)
        assert lean_reject_claim.passed is False and lean_reject_claim.exit_code != 0

        # AND Lean kernel MUST prove corrupted fallback evaluates to false (expected=False -> exit 0)
        lean_prove_false = verify_certificates_in_lean([corrupted_fallback], expected=False)
        assert lean_prove_false.passed is True and lean_prove_false.exit_code == 0


# ---------------------------------------------------------------------------
# 3. Audit counterexamples + full per-field corruption matrix (Python & Lean)
# ---------------------------------------------------------------------------


def test_audit_counterexamples_and_per_field_corruptions_rejected_both_python_and_lean() -> None:
    """Every audit counterexample & per-field corruption MUST be rejected by BOTH Python and Lean."""
    valid = _make_clean_baseline_cert()
    assert check_step_certificate(valid).passed is True
    if _has_lean_mathlib():
        assert verify_certificates_in_lean([valid], expected=True).passed is True

    ev1 = valid.events[0]
    neg_aperture_ev = RationalEvent(
        channel="T2",
        conversion_id=999,
        sample_time_s=Fraction(10, 1),
        available_time_s=Fraction(51, 5),
        aperture_s=Fraction(-1, 10),
        value=Fraction(40, 1),
        is_good=False,
    )
    future_ev = RationalEvent(
        channel="T2",
        conversion_id=205,
        sample_time_s=Fraction(12, 1),
        available_time_s=Fraction(13, 1),
        aperture_s=Fraction(1, 10),
        value=Fraction(40, 1),
        is_good=True,
    )
    acausal_ev = RationalEvent(
        channel="T2",
        conversion_id=206,
        sample_time_s=Fraction(11, 1),
        available_time_s=Fraction(10, 1),
        aperture_s=Fraction(1, 10),
        value=Fraction(40, 1),
        is_good=True,
    )
    assert valid.window_cert is not None
    assert valid.menu_cert is not None

    corruptions: list[tuple[str, StepCertificate]] = [
        # --- Section 5 Audit Counterexamples (a), (b), (c) ---
        (
            "audit_a1_empty_events_no_prior",
            replace(valid, events=(), prior_ledger_valid=False, prior_unique_count=0),
        ),
        (
            "audit_a2_target_reached_below_min_samples",
            replace(valid, events=(), prior_ledger_valid=True, prior_unique_count=3, min_required_samples=10),
        ),
        (
            "audit_b_coverage_2_maxsd_neg1_empty",
            replace(valid, events=(), coverage=Fraction(2, 1), max_sd=Fraction(-1, 1)),
        ),
        (
            "audit_c_negative_aperture_in_bad_events",
            replace(valid, bad_events=(neg_aperture_ev,)),
        ),
        # --- Per-field corruption matrix covering every invariant field ---
        ("thermal_c_real_zero", replace(valid, c_real=Fraction(0, 1))),
        ("thermal_c_virt_negative", replace(valid, c_virt=Fraction(-1, 1))),
        ("thermal_energy_tol_negative", replace(valid, energy_tol=Fraction(-1, 100))),
        ("thermal_energy_balance_violated", replace(valid, d_h_real=Fraction(-4, 1))),
        ("ledger_duplicate_conversion_id", replace(valid, events=(ev1, ev1))),
        ("ledger_future_available_time", replace(valid, events=(ev1, future_ev))),
        ("ledger_acausal_sample_after_avail", replace(valid, events=(acausal_ev,))),
        ("ledger_negative_aperture_in_events", replace(valid, events=(ev1, neg_aperture_ev))),
        ("ledger_nonzero_prior_without_valid_flag", replace(valid, prior_ledger_valid=False, prior_unique_count=50)),
        ("range_min_required_samples_zero", replace(valid, min_required_samples=0)),
        ("range_coverage_negative", replace(valid, coverage=Fraction(-1, 10))),
        ("range_coverage_gt_1", replace(valid, coverage=Fraction(11, 10))),
        ("range_min_coverage_gt_1", replace(valid, min_coverage=Fraction(6, 5))),
        ("range_max_sd_negative", replace(valid, max_sd=Fraction(-1, 100))),
        ("range_target_sd_zero", replace(valid, target_sd=Fraction(0, 1))),
        ("control_power_negative", replace(valid, power_w=Fraction(-1, 1), p_prev=Fraction(0, 1))),
        ("control_power_gt_p_env", replace(valid, power_w=Fraction(39, 1), p_prev=Fraction(39, 1), p_no_rev=Fraction(40, 1))),
        ("control_slew_up_violated", replace(valid, power_w=Fraction(7, 1))),
        ("control_slew_down_violated", replace(valid, power_w=Fraction(3, 1))),
        ("control_no_reversal_violated", replace(valid, power_w=Fraction(15, 1), p_prev=Fraction(15, 1))),
        ("control_deadline_fallback_mismatch", replace(valid, deadline_missed=True, power_w=Fraction(5, 1))),
        ("stop_uncalibrated_target_reached", replace(valid, calibrated=False)),
        ("stop_wrong_claimed_status_continue", replace(valid, claimed_stop="continue")),
        ("stop_false_diminishing_returns", replace(valid, coverage=Fraction(1, 2), allow_diminishing_stop=False, claimed_stop="diminishing_returns")),
        (
            "window_non_minimal_index",
            replace(valid, window_cert=replace(valid.window_cert, chosen_idx=5)),
        ),
        (
            "window_wrong_status_budget_unreachable",
            replace(valid, window_cert=replace(valid.window_cert, claimed_status="budget_unreachable")),
        ),
        (
            "window_unresolved_when_domain_valid",
            replace(valid, window_cert=replace(valid.window_cert, claimed_status="unresolved")),
        ),
        (
            "menu_strictly_dominated_choice",
            replace(
                valid,
                power_w=Fraction(6, 1),
                menu_cert=MenuCertificate(
                    options=(
                        MenuOptionCert("hold_pace", Fraction(5, 1), Fraction(1, 2), Fraction(3, 5), True),
                        MenuOptionCert("slow_brake", Fraction(6, 1), Fraction(9, 10), Fraction(1, 1), True),
                    ),
                    chosen_mode_id="slow_brake",
                    chosen_power_w=Fraction(6, 1),
                    chosen_cost_lo=Fraction(9, 10),
                    chosen_cost_hi=Fraction(1, 1),
                ),
            ),
        ),
    ]

    # 1. Every single tampered certificate MUST fail Python mirror validator
    for name, bad_cert in corruptions:
        py_res = check_step_certificate(bad_cert)
        assert py_res.passed is False, f"Python failed to reject {name}"
        assert len(py_res.failures) >= 1, f"Python reported no failure reason for {name}"

    # 2. Prove ALL tampered certificates evaluate to `false` inside Lean 4 kernel (`decide +kernel`)!
    if _has_lean_mathlib():
        all_bad = [c for _, c in corruptions]
        lean_all_false = verify_certificates_in_lean(all_bad, expected=False)
        assert lean_all_false.exit_code == 0, (
            f"Lean failed to prove all {len(all_bad)} corruptions evaluate to false:\n{lean_all_false.stderr}"
        )
        assert lean_all_false.passed is True

        # 3. Also explicitly verify Lean rejects claiming `= true` on key counterexamples (non-zero exit!)
        key_bad = [
            corruptions[0][1],  # audit (a1)
            corruptions[2][1],  # audit (b)
            corruptions[3][1],  # audit (c)
            dict(corruptions)["ledger_duplicate_conversion_id"],
            dict(corruptions)["control_power_gt_p_env"],
            dict(corruptions)["window_non_minimal_index"],
        ]
        for sample_bad in key_bad:
            lean_reject = verify_certificates_in_lean([sample_bad], expected=True)
            assert lean_reject.passed is False
            assert lean_reject.exit_code != 0


def _make_valid_fresh_chain() -> list[StepCertificate]:
    """Build a valid 2-step fresh-start chain (`prior_unique_count`: 0 -> 2, `p_prev` continuous, disjoint IDs)."""
    base = _make_clean_baseline_cert()
    chain_menu = MenuCertificate(
        options=(
            MenuOptionCert("hold_pace", Fraction(5, 1), Fraction(9, 10), Fraction(1, 1), True),
            MenuOptionCert(
                "slow_brake", Fraction(11, 2), Fraction(19, 20), Fraction(11, 10), True
            ),
            MenuOptionCert("over_limit", Fraction(45, 1), Fraction(0, 1), Fraction(0, 1), False),
        ),
        chosen_mode_id="hold_pace",
        chosen_power_w=Fraction(5, 1),
        chosen_cost_lo=Fraction(9, 10),
        chosen_cost_hi=Fraction(1, 1),
        possible_winners=("hold_pace", "slow_brake"),
    )
    step0 = replace(
        base,
        now=Fraction(12, 1),
        p_prev=Fraction(5, 1),
        power_w=Fraction(5, 1),
        menu_cert=chain_menu,
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=4,
        allow_diminishing_stop=False,
        claimed_stop="continue",
        step_index=0,
        label="chain_step_0",
    )
    ev3 = RationalEvent(
        channel="T2",
        conversion_id=104,
        sample_time_s=Fraction(13, 1),
        available_time_s=Fraction(66, 5),
        aperture_s=Fraction(1, 10),
        value=Fraction(40, 1),
        is_good=True,
        unit="K",
        source_id="ls218",
    )
    ev4 = RationalEvent(
        channel="T2",
        conversion_id=105,
        sample_time_s=Fraction(14, 1),
        available_time_s=Fraction(71, 5),
        aperture_s=Fraction(1, 10),
        value=Fraction(39, 1),
        is_good=True,
        unit="K",
        source_id="ls218",
    )
    step1 = replace(
        base,
        now=Fraction(15, 1),
        events=(ev3, ev4),
        bad_events=(),
        p_prev=Fraction(5, 1),
        power_w=Fraction(5, 1),
        menu_cert=chain_menu,
        prior_ledger_valid=True,
        prior_unique_count=2,
        min_required_samples=4,
        claimed_stop="target_reached",
        step_index=1,
        label="chain_step_1",
    )
    return [step0, step1]


# ---------------------------------------------------------------------------
# 4. Trace-chain audit probes (`probes.py` 3 gaps) in Python & Lean 4
# ---------------------------------------------------------------------------


def test_trace_chain_audit_probes_rejected_python_and_lean() -> None:
    """All 3 `probes.py` trace-chain gaps MUST be rejected in BOTH Python and Lean `checkTraceChain`."""
    use_lean = _has_lean_mathlib()
    chain = _make_valid_fresh_chain()
    step0, step1 = chain

    # Baseline valid fresh 2-step chain passes BOTH Python & Lean
    rep_ok = audit_certificates(chain, run_lean=use_lean)
    assert rep_ok.passed is True
    assert rep_ok.chain_ok is True
    assert rep_ok.chain_failures == ()
    if use_lean:
        assert rep_ok.lean_passed is True

    # Probe 1: empty certificate chain [] MUST fail with `empty_certificate_chain`
    rep_empty = audit_certificates([], run_lean=use_lean)
    assert rep_empty.passed is False
    assert rep_empty.chain_ok is False
    assert "empty_certificate_chain" in rep_empty.chain_failures
    if use_lean:
        assert rep_empty.lean_passed is False
        assert verify_trace_chain_in_lean([], require_fresh_start=True, expected=False).passed is True

    # Probe 2a: duplicate step [step0, step0] MUST fail (timestamp, cumulative count, duplicate IDs)
    rep_dup = audit_certificates([step0, step0], run_lean=use_lean)
    assert rep_dup.passed is False
    assert rep_dup.chain_ok is False
    assert any("non_increasing_timestamp" in f for f in rep_dup.chain_failures)
    assert any("prior_unique_count_mismatch" in f for f in rep_dup.chain_failures)
    assert any("cross_step_duplicate_id" in f for f in rep_dup.chain_failures)
    if use_lean:
        assert rep_dup.lean_passed is False
        assert (
            verify_trace_chain_in_lean([step0, step0], require_fresh_start=True, expected=False).passed
            is True
        )

    # Probe 2b: non-increasing timestamp only
    bad_ts_chain = [step0, replace(step1, now=step0.now)]
    ok_ts, fails_ts = check_trace_chain(bad_ts_chain)
    assert ok_ts is False and any("non_increasing_timestamp" in f for f in fails_ts)
    if use_lean:
        assert verify_trace_chain_in_lean(bad_ts_chain, expected=False).passed is True

    # Probe 2c: cumulative prior_unique_count link mismatch only
    bad_cnt_chain = [step0, replace(step1, prior_unique_count=99)]
    ok_cnt, fails_cnt = check_trace_chain(bad_cnt_chain)
    assert ok_cnt is False and any("prior_unique_count_mismatch" in f for f in fails_cnt)
    if use_lean:
        assert verify_trace_chain_in_lean(bad_cnt_chain, expected=False).passed is True

    # Probe 2d: cross-step conversion_id reuse only (valid timestamps & counts, reused ID from step0)
    reused_ev = replace(
        step0.events[0],
        sample_time_s=Fraction(13, 1),
        available_time_s=Fraction(66, 5),
    )
    bad_id_chain = [step0, replace(step1, events=(reused_ev, step1.events[1]))]
    ok_id, fails_id = check_trace_chain(bad_id_chain)
    assert ok_id is False and any("cross_step_duplicate_id" in f for f in fails_id)
    if use_lean:
        assert verify_trace_chain_in_lean(bad_id_chain, expected=False).passed is True

    # Probe 3a: single step with window_cert=None, menu_cert=None, events=(), prior_unique_count=1_000_000
    bogus_single = replace(
        _make_clean_baseline_cert(),
        events=(),
        bad_events=(),
        prior_unique_count=1_000_000,
        window_cert=None,
        menu_cert=None,
    )
    rep_bogus = audit_certificates([bogus_single], run_lean=use_lean)
    assert rep_bogus.passed is False
    assert rep_bogus.chain_ok is False
    assert any("initial_prior_unique_count_nonzero" in f for f in rep_bogus.chain_failures)
    assert any("missing_window_cert_on_active_step" in f for f in rep_bogus.chain_failures)
    assert any("missing_menu_cert_on_active_step" in f for f in rep_bogus.chain_failures)
    if use_lean:
        assert rep_bogus.lean_passed is False
        assert verify_trace_chain_in_lean([bogus_single], expected=False).passed is True

    # Probe 3b: active decision step starting at 0 but missing window_cert or menu_cert MUST fail
    missing_win = [replace(step0, window_cert=None)]
    missing_menu = [replace(step0, menu_cert=None)]
    assert audit_certificates(missing_win, run_lean=False).passed is False
    assert audit_certificates(missing_menu, run_lean=False).passed is False
    if use_lean:
        assert verify_trace_chain_in_lean(missing_win, expected=False).passed is True
        assert verify_trace_chain_in_lean(missing_menu, expected=False).passed is True

    # Probe 3c: inactive (incomplete or deadline-missed fallback) step MAY omit window_cert/menu_cert
    fallback_step = replace(
        step0,
        deadline_missed=True,
        power_w=safe_fallback_power_rat(step0),
        window_cert=None,
        menu_cert=None,
    )
    incomplete_step = replace(
        step0,
        horizon_exhausted=True,
        claimed_stop="incomplete",
        window_cert=None,
        menu_cert=None,
    )
    assert audit_certificates([fallback_step], run_lean=use_lean).passed is True
    assert audit_certificates([incomplete_step], run_lean=use_lean).passed is True

    # Probe 3d: verified structured PriorChainWitness (NOT raw string) allows continuation slice
    prefix_rep = audit_certificates([step0], run_lean=False)
    assert prefix_rep.passed is True and prefix_rep.prior_chain_witness is not None
    # Standalone continuation without witness MUST fail (prior_unique_count=2 != 0)
    assert audit_certificates([step1], run_lean=False).passed is False
    # Passing verified prefix report as prior_chain_witness passes both Python & Lean
    rep_cont = audit_certificates(
        [step1],
        run_lean=use_lean,
        prior_chain_witness=prefix_rep,
        expected_initial_prior_count=2,
    )
    assert rep_cont.passed is True
    if use_lean:
        assert rep_cont.lean_passed is True


# ---------------------------------------------------------------------------
# 5. Astra independent scientific audit: 4 regression counterexamples
# ---------------------------------------------------------------------------


def _make_valid_terminal_release_chain() -> list[StepCertificate]:
    """Build a valid 2-step fresh chain spanning warm (210 K) through interior points (25 K spacing) to cold (15 K)."""
    step0_base, step1_base = _make_valid_fresh_chain()

    def _ev(cid: int, t_s: int, val_k: int) -> RationalEvent:
        return RationalEvent(
            channel="T2",
            conversion_id=cid,
            sample_time_s=Fraction(t_s, 1),
            available_time_s=Fraction(t_s * 5 + 1, 5),
            aperture_s=Fraction(1, 10),
            value=Fraction(val_k, 1),
            is_good=True,
            unit="K",
            source_id="ls218",
        )

    step0 = replace(
        step0_base,
        now=Fraction(12, 1),
        events=(
            _ev(201, 10, 210),
            _ev(202, 10, 185),
            _ev(203, 10, 160),
            _ev(204, 11, 135),
            _ev(205, 11, 110),
        ),
        bad_events=(),
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=9,
        allow_diminishing_stop=False,
        claimed_stop="continue",
        step_index=0,
        label="release_warm_step",
    )
    step1 = replace(
        step1_base,
        now=Fraction(15, 1),
        events=(
            _ev(206, 13, 85),
            _ev(207, 13, 60),
            _ev(208, 14, 35),
            _ev(209, 14, 15),
        ),
        bad_events=(),
        prior_ledger_valid=True,
        prior_unique_count=5,
        min_required_samples=9,
        claimed_stop="target_reached",
        step_index=1,
        label="release_cold_step",
    )
    return [step0, step1]


def test_astra_audit_four_counterexamples_python_and_lean(tmp_path: Path) -> None:
    """Reproduce and reject all 4 Astra audit counterexamples in BOTH Python and Lean (`decide +kernel`)."""
    use_lean = _has_lean_mathlib()
    release_chain = _make_valid_terminal_release_chain()
    step0, step1 = release_chain

    # --- Astra Fix 1: standalone check_trace_chain rejects invalid step (c_real = -1) ---
    bad_creal = [replace(step0, c_real=Fraction(-1, 1))]
    ok_creal, fails_creal = check_trace_chain(bad_creal)
    assert ok_creal is False
    assert any("thermal.c_real_nonpositive" in f for f in fails_creal)
    if use_lean:
        assert verify_trace_chain_in_lean(bad_creal, expected=True).passed is False
        assert verify_trace_chain_in_lean(bad_creal, expected=False).passed is True

    # --- Astra Fix 2: raw prior_chain_digest="x" and forged witnesses are rejected ---
    fixture = _make_clean_baseline_cert()  # prior_unique_count=100
    rep_raw_x = audit_certificates([fixture], prior_chain_digest="x", run_lean=False)
    assert rep_raw_x.passed is False
    assert any("unverified_raw_prior_chain_digest_rejected" in f for f in rep_raw_x.chain_failures)

    rep_raw_hex = audit_certificates(
        [fixture], prior_chain_digest="sha256:" + "0" * 64, run_lean=False
    )
    assert rep_raw_hex.passed is False
    assert any("unverified_raw_prior_chain_digest_rejected" in f for f in rep_raw_hex.chain_failures)

    forged_dict_witness = {
        "digest": "x",
        "prefix_sha256": "sha256:" + "a" * 64,
        "final_unique_count": 100,
        "final_now_s": "10",
        "total_steps": 5,
        "chain_ok": True,
    }
    rep_forged = audit_certificates([fixture], prior_chain_witness=forged_dict_witness, run_lean=False)
    assert rep_forged.passed is False
    assert any("prior_witness_invalid_digest_format" in f for f in rep_forged.chain_failures)

    # Genuine structured witness from a verified prefix succeeds (and tampering its count fails!)
    genuine_witness = build_prior_chain_witness([step0])
    assert audit_certificates([step1], prior_chain_witness=genuine_witness, run_lean=use_lean).passed is True
    tampered_witness = replace(genuine_witness, final_unique_count=999)
    rep_tamp_w = audit_certificates([step1], prior_chain_witness=tampered_witness, run_lean=False)
    assert rep_tamp_w.passed is False
    assert any("prior_witness_digest_mismatch" in f for f in rep_tamp_w.chain_failures)

    # --- Astra Fix 3: separate prefix validity from terminal release (continue + two 297 K events) ---
    # 3a: Valid prefix ending in `continue` passes `check_trace_chain` but FAILS `check_terminal_release`
    assert check_trace_chain([step0])[0] is True
    ok_cont_rel, fails_cont_rel = check_terminal_release([step0], t_cold_max_k=20.0, t_warm_min_k=200.0)
    assert ok_cont_rel is False
    assert any("terminal_step_not_target_reached" in f for f in fails_cont_rel)
    rep_cont_rel = audit_certificates([step0], require_terminal_release=True, run_lean=use_lean)
    assert rep_cont_rel.passed is False
    assert rep_cont_rel.terminal_release_ok is False
    if use_lean:
        assert rep_cont_rel.lean_passed is False
        assert verify_terminal_release_in_lean([step0], t_cold_max_k=20, t_warm_min_k=200, expected=False).passed is True

    # 3b: Two identical 297 K events claiming coverage=1 & TargetReached fail terminal release in Python & Lean
    ev_297_a = RationalEvent("T2", 301, Fraction(10), Fraction(51, 5), Fraction(1, 10), Fraction(297), True)
    ev_297_b = RationalEvent("T2", 302, Fraction(11), Fraction(56, 5), Fraction(1, 10), Fraction(297), True)
    two_297_chain = [
        replace(
            step1,
            now=Fraction(12, 1),
            events=(ev_297_a, ev_297_b),
            prior_unique_count=0,
            min_required_samples=2,
            coverage=Fraction(1, 1),
            claimed_stop="target_reached",
        )
    ]
    ok_297, fails_297 = check_terminal_release(two_297_chain, t_cold_max_k=20.0, t_warm_min_k=200.0)
    assert ok_297 is False
    assert any("missing_cold_t2_support" in f for f in fails_297)
    rep_297 = audit_certificates(two_297_chain, require_terminal_release=True, run_lean=use_lean)
    assert rep_297.passed is False
    if use_lean:
        assert rep_297.lean_passed is False
        assert verify_terminal_release_in_lean(two_297_chain, t_cold_max_k=20, t_warm_min_k=200, expected=False).passed is True

    # 3c: Terminal release WITHOUT publication MUST fail (`terminal_release.missing_publication`)
    rep_no_pub = audit_certificates(
        release_chain,
        require_terminal_release=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        publication=None,
        run_lean=False,
    )
    assert rep_no_pub.passed is False
    assert "terminal_release.missing_publication" in rep_no_pub.terminal_release_failures
    assert "terminal_release.missing_publication" in rep_no_pub.publication_failures

    # --- Astra Fix 4: cryptographic publication binding rejects -100/+100/NaN/unsealed payloads ---
    base_pub = {
        "q2_mean_w": [1.2 + 0.5 * i for i in range(13)],
        "q2_sd_w": [0.10] * 13,
        "visited_mask": [True] * 13,
        "config_digest": "sha256:" + "1" * 64,
        "prior_digest": "sha256:" + "2" * 64,
    }
    # 4a: Unsealed publication (-100 * 13) attached without terminal binding MUST fail
    unsealed_pub = {"q2_mean_w": [-100.0] * 13, "q2_sd_w": [0.10] * 13}
    ok_unsealed, fails_unsealed = verify_publication_bundle(release_chain, unsealed_pub)
    assert ok_unsealed is False
    assert "publication.missing_terminal_binding_sha256" in fails_unsealed
    assert audit_certificates(release_chain, publication=unsealed_pub, require_terminal_release=True).passed is False

    # 4b: Properly sealed publication passes audit_certificates & CLI with --require-terminal-release --run-lean
    sealed_certs, sealed_pub = seal_publication_bundle(release_chain, base_pub)
    assert verify_publication_bundle(sealed_certs, sealed_pub) == (True, ())
    rep_sealed = audit_certificates(
        sealed_certs,
        publication=sealed_pub,
        require_terminal_release=True,
        run_lean=use_lean,
    )
    assert rep_sealed.passed is True
    assert rep_sealed.publication_checked is True
    assert rep_sealed.publication_ok is True
    if use_lean:
        assert rep_sealed.lean_passed is True

    # 4c: Modifying q2_mean_w to -100, +100, or NaN MUST immediately fail
    for bad_val in (-100.0, 100.0, float("nan")):
        tamp_pub = dict(sealed_pub)
        tamp_pub["q2_mean_w"] = [bad_val] * 13
        ok_p, fails_p = verify_publication_bundle(sealed_certs, tamp_pub)
        assert ok_p is False and len(fails_p) >= 1
        rep_p = audit_certificates(
            sealed_certs, publication=tamp_pub, require_terminal_release=True, run_lean=False
        )
        assert rep_p.passed is False
        assert rep_p.publication_ok is False

    # 4d: Non-positive SD or SD exceeding target_sd on target_reached MUST fail even if re-sealed
    bad_sd_certs, bad_sd_pub = seal_publication_bundle(
        release_chain, {**base_pub, "q2_sd_w": [0.50] * 13}
    )
    ok_sd, fails_sd = verify_publication_bundle(bad_sd_certs, bad_sd_pub)
    assert ok_sd is False
    assert "publication.max_q2_sd_exceeds_target_sd" in fails_sd

    zero_sd_certs, zero_sd_pub = seal_publication_bundle(
        release_chain, {**base_pub, "q2_sd_w": [0.0] * 13}
    )
    ok_zsd, fails_zsd = verify_publication_bundle(zero_sd_certs, zero_sd_pub)
    assert ok_zsd is False
    assert any("q2_sd_w_nonpositive" in f for f in fails_zsd)

    # 4e: CLI end-to-end with sealed vs tampered publication bundle
    bundle_good = tmp_path / "sealed_release.json"
    out_good = tmp_path / "sealed_report.json"
    bundle_good.write_text(
        json.dumps(
            {"certificates": [c.to_dict() for c in sealed_certs], "publication": sealed_pub},
            indent=2,
        ),
        encoding="utf-8",
    )
    cli_good_args = [
        "--trace",
        str(bundle_good),
        "--out",
        str(out_good),
        "--require-terminal-release",
    ]
    if use_lean:
        cli_good_args.append("--run-lean")
    assert certify_cli_main(cli_good_args) == 0

    bundle_bad = tmp_path / "tampered_pub_release.json"
    out_bad = tmp_path / "tampered_pub_report.json"
    bundle_bad.write_text(
        json.dumps(
            {
                "certificates": [c.to_dict() for c in sealed_certs],
                "publication": {**sealed_pub, "q2_mean_w": [-100.0] * 13},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    assert (
        certify_cli_main(
            [
                "--trace",
                str(bundle_bad),
                "--out",
                str(out_bad),
                "--require-terminal-release",
            ]
        )
        == 1
    )


# ---------------------------------------------------------------------------
# 6. Astra discussion02/terminal.py: interior gap, single knot, replay gate,
#    power continuity, and ActuatorMode TRACK/TRIP latching
# ---------------------------------------------------------------------------


def test_astra_discussion02_three_counterexamples_python_and_lean() -> None:
    """Close all 3 discussion02 counterexamples in BOTH Python and Lean (`decide +kernel`)."""
    use_lean = _has_lean_mathlib()
    step0, step1 = _make_valid_fresh_chain()

    # Build Astra's exact 4-reading `[280, 280]` + `[4, 4]` chain (endpoints match, 275.5 K interior gap!)
    gap_step0 = replace(
        step0,
        events=tuple(replace(e, value=Fraction(280, 1)) for e in step0.events),
    )
    gap_step1 = replace(
        step1,
        events=tuple(replace(e, value=Fraction(4, 1)) for e in step1.events),
    )
    gap_chain = [gap_step0, gap_step1]

    # 1) count=0 (missing publication) -> FAIL
    rep_0 = audit_certificates(
        gap_chain,
        require_terminal_release=True,
        publication=None,
        t_cold_max_k=4.5,
        t_warm_min_k=280.0,
    )
    assert rep_0.passed is False
    assert "terminal_release.missing_publication" in rep_0.publication_failures
    assert any("interior_temperature_gap_exceeded" in f for f in rep_0.terminal_release_failures)

    # 2) count=1 (single-knot publication + interior gap) -> FAIL
    ch1, pub1 = seal_publication_bundle(
        gap_chain, {"q2_mean_w": [999.0], "q2_sd_w": [0.001], "visited_mask": [True]}
    )
    rep_1 = audit_certificates(
        ch1,
        require_terminal_release=True,
        publication=pub1,
        t_cold_max_k=4.5,
        t_warm_min_k=280.0,
    )
    assert rep_1.passed is False
    assert any("too_few_knots_lt_2" in f for f in rep_1.publication_failures)
    assert any("interior_temperature_gap_exceeded" in f for f in rep_1.terminal_release_failures)

    # 3) count=13 (self-sealed 999 W curve on `[280, 280, 4, 4]` chain) -> FAIL in BOTH Python and Lean!
    ch13, pub13 = seal_publication_bundle(
        gap_chain,
        {"q2_mean_w": [999.0] * 13, "q2_sd_w": [0.001] * 13, "visited_mask": [True] * 13},
    )
    rep_13 = audit_certificates(
        ch13,
        require_terminal_release=True,
        publication=pub13,
        t_cold_max_k=4.5,
        t_warm_min_k=280.0,
        run_lean=use_lean,
    )
    assert rep_13.passed is False
    assert any("interior_temperature_gap_exceeded" in f for f in rep_13.terminal_release_failures)
    if use_lean:
        assert rep_13.lean_passed is False
        assert (
            verify_terminal_release_in_lean(
                ch13,
                t_cold_max_k=Fraction(9, 2),
                t_warm_min_k=280,
                max_allowed_temp_gap_k=30,
                expected=False,
            ).passed
            is True
        )

    # 4) Self-sealed 999 W curve on a valid-interior chain is rejected when `require_replay_verified=True`
    rel_chain = _make_valid_terminal_release_chain()
    ch_unrep, pub_unrep = seal_publication_bundle(
        rel_chain,
        {"q2_mean_w": [999.0] * 13, "q2_sd_w": [0.05] * 13, "visited_mask": [True] * 13},
    )
    rep_unrep = audit_certificates(
        ch_unrep,
        require_terminal_release=True,
        publication=pub_unrep,
        require_replay_verified=True,
    )
    assert rep_unrep.passed is False
    assert "publication.replay_not_verified" in rep_unrep.publication_failures

    ch_rep_ok, pub_rep_ok = seal_publication_bundle(
        rel_chain,
        {
            "q2_mean_w": [1.5 + 0.4 * i for i in range(13)],
            "q2_sd_w": [0.08] * 13,
            "visited_mask": [True] * 13,
            "replay_verified": True,
            "replay_max_mean_diff_w": 0.012,
            "replay_min_sd_ratio": 0.94,
        },
    )
    rep_rep_ok = audit_certificates(
        ch_rep_ok,
        require_terminal_release=True,
        publication=pub_rep_ok,
        require_replay_verified=True,
        run_lean=use_lean,
    )
    assert rep_rep_ok.passed is True
    if use_lean:
        assert rep_rep_ok.lean_passed is True

    # 5) Power continuity (`p_prev[k+1] == power_w[k]`) and ActuatorMode `TRACK` / `TRIP` latching
    bad_p_cont = [step0, replace(step1, p_prev=Fraction(6, 1))]
    ok_pc, fails_pc = check_trace_chain(bad_p_cont)
    assert ok_pc is False and any("power_discontinuity" in f for f in fails_pc)
    if use_lean:
        assert verify_trace_chain_in_lean(bad_p_cont, expected=False).passed is True

    # TRIP bypasses slew_down (`5 -> 0` with `slew_down = 2`) and latches TRIP + power_w=0
    trip_step1 = replace(
        step1,
        now=Fraction(15, 1),
        p_prev=Fraction(5, 1),
        power_w=Fraction(0, 1),
        slew_down=Fraction(2, 1),
        actuator_mode="TRIP",
        claimed_stop="continue",
        allow_diminishing_stop=False,
        min_required_samples=10,
        window_cert=None,
        menu_cert=None,
    )
    trip_step2 = replace(
        step1,
        now=Fraction(18, 1),
        events=(),
        bad_events=(),
        prior_unique_count=4,
        p_prev=Fraction(0, 1),
        power_w=Fraction(0, 1),
        slew_down=Fraction(2, 1),
        actuator_mode="TRIP",
        claimed_stop="incomplete",
        horizon_exhausted=True,
        min_required_samples=10,
        window_cert=None,
        menu_cert=None,
    )
    trip_chain = [step0, trip_step1, trip_step2]
    assert audit_certificates(trip_chain, run_lean=use_lean).passed is True

    # Unlatching TRIP -> TRACK MUST fail in BOTH Python and Lean
    unlatch_chain = [step0, trip_step1, replace(trip_step2, actuator_mode="TRACK")]
    ok_un, fails_un = check_trace_chain(unlatch_chain)
    assert ok_un is False and any("trip_latch_violated" in f for f in fails_un)
    if use_lean:
        assert verify_trace_chain_in_lean(unlatch_chain, expected=False).passed is True

    # TRIP with nonzero power MUST fail in BOTH Python and Lean
    nonzero_trip = [step0, replace(trip_step1, power_w=Fraction(1, 1))]
    assert check_trace_chain(nonzero_trip)[0] is False
    if use_lean:
        assert verify_trace_chain_in_lean(nonzero_trip, expected=False).passed is True


# ---------------------------------------------------------------------------
# 7. CLI & M6 audit_certificates end-to-end test
# ---------------------------------------------------------------------------


def test_cli_and_audit_certificates_end_to_end(tmp_path: Path) -> None:
    """CLI `--trace ... --out ... [--run-lean]` returns 0 on valid chain and 1 on tampered chain."""
    use_lean = _has_lean_mathlib()
    chain = _make_valid_fresh_chain()
    good_trace = tmp_path / "good_trace.json"
    good_out = tmp_path / "good_report.json"
    good_trace.write_text(
        json.dumps({"certificates": [c.to_dict() for c in chain]}, indent=2),
        encoding="utf-8",
    )

    good_args = ["--trace", str(good_trace), "--out", str(good_out)]
    if use_lean:
        good_args.append("--run-lean")
    rc_good = certify_cli_main(good_args)
    assert rc_good == 0
    rep_good = json.loads(good_out.read_text(encoding="utf-8"))
    assert rep_good["passed"] is True
    assert rep_good["chain_ok"] is True
    assert rep_good["chain_failures"] == []
    assert rep_good["lean_requested"] is use_lean
    if use_lean:
        assert rep_good["lean_passed"] is True
    else:
        assert rep_good["lean_passed"] is None
    assert rep_good["python_passed_steps"] == 2
    assert rep_good["python_failed_steps"] == 0

    tampered_chain = [chain[0], replace(chain[1], calibrated=False)]
    bad_trace = tmp_path / "bad_trace.json"
    bad_out = tmp_path / "bad_report.json"
    bad_trace.write_text(
        json.dumps({"certificates": [c.to_dict() for c in tampered_chain]}, indent=2),
        encoding="utf-8",
    )

    bad_args = ["--trace", str(bad_trace), "--out", str(bad_out)]
    if use_lean:
        bad_args.append("--run-lean")
    rc_bad = certify_cli_main(bad_args)
    assert rc_bad == 1
    rep_bad = json.loads(bad_out.read_text(encoding="utf-8"))
    assert rep_bad["passed"] is False
    if use_lean:
        assert rep_bad["lean_passed"] is False
    else:
        assert rep_bad["lean_passed"] is None
    assert rep_bad["python_failed_steps"] == 1

    # Fast Python-only audit_certificates check on valid chain
    fast_rep = audit_certificates(chain, run_lean=False)
    assert fast_rep.passed is True
    assert fast_rep.chain_ok is True
    assert fast_rep.lean_requested is False
    assert fast_rep.lean_passed is None
