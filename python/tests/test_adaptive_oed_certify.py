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

import pytest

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
    assemble_chunked_certificates,
    audit_certificates,
    build_menu_certificate,
    build_menu_certificate_from_decision_record,
    build_prior_chain_witness,
    build_step_certificate,
    build_window_certificate,
    check_chunk_assembly,
    check_nominal_descent,
    check_physical_descent_completion,
    check_settlement_evidence,
    check_step_certificate,
    check_terminal_release,
    check_trace_chain,
    has_cold_warm_and_interior_t2_support,
    has_cooling_direction,
    is_valid_settlement_witness,
    load_trace_certificates,
    resolve_lean_toolchain,
    safe_fallback_power_rat,
    seal_publication_bundle,
    snapshot_plant_energy,
    summarize_chunk,
    verify_certificates_in_lean,
    verify_chunk_assembly_in_lean,
    verify_nominal_descent_in_lean,
    verify_physical_descent_completion_in_lean,
    verify_publication_bundle,
    verify_settlement_evidence_in_lean,
    verify_terminal_release_in_lean,
    verify_trace_chain_in_lean,
)
from formal.adaptive_oed.certify_trace import (
    main as certify_cli_main,
)
from formal.adaptive_oed.contracts import (
    BenchmarkScenario,
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    SettlementWitness,
    StoppingDecision,
)
from formal.adaptive_oed.inference import SequentialBayesianEstimator
from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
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
        interval_start=Fraction(10, 1),
        events=(ev1, ev2),
        bad_events=(bad_ev,),
        prior_ledger_valid=True,
        prior_unique_count=100,
        min_required_samples=10,
        power_w=Fraction(5, 1),
        power_a_w=Fraction(10, 3),
        power_b_w=Fraction(5, 3),
        p_env=Fraction(38, 1),
        p_prev=Fraction(6, 1),
        slew_up=Fraction(1, 2),
        slew_down=Fraction(2, 1),
        p_no_rev=Fraction(12, 1),
        deadline_missed=False,
        decision_kind="REPLAN",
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
            applied_state=next_state,
            action=action,
            belief=belief,
            accepted_events=accepted,
            bad_events=new_bad,
            dt_s=cfg.dt_control_s,
            decision_kind="HOLD",
            energy_before=e_before,
            energy_after=e_after,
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
            applied_state=next_state,
            config=cfg,
            action=action,
            belief=belief,
            ledger=ledger,
            events=accepted,
            prior_ledger_valid=True,
            prior_unique_count=prior_count,
            min_required_samples=10,
            dt_s=cfg.dt_control_s,
            decision_kind="REPLAN",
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


def test_real_oed2_planner_positive_power_and_planner_menu_pass_lean() -> None:
    """Certify ACTUAL decision-time `planner.last_decision_record` & real Keithley 2:1 A/B branch
    split (`R_A=50 Ohm, R_B=25 Ohm`) across `PRE_ENGAGE -> REPLAN -> HOLD -> REPLAN` in Python & Lean.

    Zero post-hoc menu recomputation, zero hooks/monkeypatches, and zero `0.5*P` A/B fabrication:
    - Consumes `planner.last_decision_record` natively as emitted inside `Oed2Planner.step(...)`;
    - Uses real `next_state.power_a_w` / `next_state.power_b_w` applied over `[state.now_s, next_state.now_s)`;
    - Proves tampering `chosen_mode_id`, candidate cost, `window_cert`, `A/B` split at identical sum
      (`0.5*P / 0.5*P` and `0.99*P / 0.01*P`), `interval_start > now`, or missing `menu_cert` on
      `REPLAN` is strictly REJECTED by BOTH Python AND Lean 4 (`decide +kernel`).
    """
    use_lean = _has_lean_mathlib()
    scenario = BenchmarkScenario(scenario_id="cert_b3_decision_time", seed=5053, split="dev")
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=4000.0, t_init_k=191.0)
    plant = CoupledCryoPlant()
    state = plant.reset(scenario, cfg)
    ledger = ObservationLedger()

    planner_cfg = PlannerConfig(
        decision_period_s=3.0,
        deadline_ms=2000.0,
        engage_drop_k=0.5,
        min_warm_dwell_s=0.0,
    )
    planner = Oed2Planner(planner_config=planner_cfg)
    planner.reset(cfg)

    collector = TraceCertificateCollector(
        cfg,
        min_coverage=planner_cfg.target_coverage_frac,
        min_required_samples=10,
        gain_threshold=planner_cfg.min_gain_w_per_hr,
        allow_diminishing_stop=False,
        default_c_virt_j_per_k=max(planner_cfg.virtual_body_c_min_j_per_k, 18.0),
    )

    replan_pos_certs: list[StepCertificate] = []
    hold_pos_certs: list[StepCertificate] = []
    for tick in range(24):
        raw = plant.observe()
        accepted = ledger.ingest(raw, state.now_s)
        action = planner.step(state, accepted, ledger)
        belief = planner.belief()
        decision_record = planner.last_decision_record
        assert isinstance(decision_record, dict) and "decision_kind" in decision_record

        e_before = snapshot_plant_energy(plant)
        next_state = plant.advance(action.power_w, dt_s=cfg.dt_control_s)
        e_after = snapshot_plant_energy(plant)

        cert = collector.record_step(
            state_before=state,
            applied_state=next_state,
            decision_record=decision_record,
            action=action,
            belief=belief,
            accepted_events=accepted,
            dt_s=cfg.dt_control_s,
            energy_before=e_before,
            energy_after=e_after,
            c_virt_j_per_k=max(planner_cfg.virtual_body_c_min_j_per_k, 18.0),
            label=f"b3_live_tick_{tick}_{decision_record['decision_kind']}",
        )
        if cert.power_w > 0:
            # Verify genuine Keithley 2:1 branch split from plant (NOT 0.5*P / 0.5*P!)
            assert cert.power_a_w > cert.power_b_w > 0
            assert cert.interval_start == Fraction(tick, 1)
            assert cert.now == Fraction(tick + 1, 1)
            if cert.decision_kind == "REPLAN":
                assert len(decision_record["evaluated_candidates"]) >= 2
                assert cert.menu_cert is not None
                assert len(cert.menu_cert.options) == len(decision_record["evaluated_candidates"])
                assert cert.menu_cert.chosen_mode_id == action.menu_id
                replan_pos_certs.append(cert)
            elif cert.decision_kind == "HOLD":
                assert cert.menu_cert is None
                assert cert.window_cert is None
                hold_pos_certs.append(cert)

        state = next_state
        if len(replan_pos_certs) >= 2 and len(hold_pos_certs) >= 2:
            break

    assert len(replan_pos_certs) >= 2, "expected >= 2 positive-power REPLAN ticks from Oed2Planner"
    assert len(hold_pos_certs) >= 2, "expected >= 2 positive-power HOLD ticks from Oed2Planner"

    # Full fresh-start trace (including PRE_ENGAGE, REPLAN with menu, HOLD without menu) passes Python & Lean!
    full_chain = list(collector.certificates)
    rep_live = audit_certificates(full_chain, run_lean=False)
    assert rep_live.passed is True, f"Python rejected live B3 trace: {rep_live.chain_failures}"
    assert rep_live.experiment_execution_ok is True

    # Verify representative positive REPLAN + HOLD steps AND prefix chain in Lean 4 kernel (`decide +kernel`)
    lean_sample = [replan_pos_certs[0], hold_pos_certs[0], replan_pos_certs[1]]
    if use_lean:
        lean_steps = verify_certificates_in_lean(lean_sample, expected=True)
        assert lean_steps.exit_code == 0, f"Lean rejected live B3 steps:\n{lean_steps.stderr}"
        assert lean_steps.passed is True
        # Also verify contiguous fresh chain including HOLD (no menu_cert) + REPLAN (with menu_cert)
        lean_chain = verify_trace_chain_in_lean(full_chain, require_fresh_start=True, expected=True)
        assert lean_chain.exit_code == 0, f"Lean rejected live B3 chain:\n{lean_chain.stderr}"
        assert lean_chain.passed is True

    # --- Tampering tests on the ACTUAL captured positive-power REPLAN certificate ---
    target = replan_pos_certs[1]
    assert target.menu_cert is not None and target.window_cert is not None
    other_opt = next(
        o for o in target.menu_cert.options if o.mode_id != target.menu_cert.chosen_mode_id
    )
    tampered_cases: list[tuple[str, StepCertificate]] = [
        # 1) Tampered chosen_mode_id
        (
            "tamper_chosen_id",
            replace(
                target,
                menu_cert=replace(target.menu_cert, chosen_mode_id="forged_mode_id"),
            ),
        ),
        # 2) Tampered candidate cost (making chosen option strictly dominated by another admissible option)
        (
            "tamper_cost_dominated",
            replace(
                target,
                menu_cert=replace(
                    target.menu_cert,
                    options=tuple(
                        replace(o, cost_lo=o.cost_lo - Fraction(10, 1), cost_hi=o.cost_hi - Fraction(10, 1))
                        if o.mode_id == other_opt.mode_id
                        else o
                        for o in target.menu_cert.options
                    ),
                ),
            ),
        ),
        # 3) Tampered window_cert (shifted chosen_idx)
        (
            "tamper_window",
            replace(
                target,
                window_cert=replace(target.window_cert, chosen_idx=target.window_cert.chosen_idx + 1),
            ),
        ),
        # 4a) Fabricated 50/50 A/B split at IDENTICAL sum P_a + P_b = P
        (
            "tamper_ab_50_50_same_sum",
            replace(
                target,
                power_a_w=target.power_w * Fraction(1, 2),
                power_b_w=target.power_w * Fraction(1, 2),
            ),
        ),
        # 4b) Fabricated 99/1 A/B split at IDENTICAL sum P_a + P_b = P
        (
            "tamper_ab_99_1_same_sum",
            replace(
                target,
                power_a_w=target.power_w * Fraction(99, 100),
                power_b_w=target.power_w * Fraction(1, 100),
            ),
        ),
        # 5) Corrupted half-open interval (interval_start > now)
        (
            "tamper_interval_start_after_now",
            replace(target, interval_start=target.now + Fraction(1, 1)),
        ),
    ]
    for name, bad_c in tampered_cases:
        py_bad = check_step_certificate(bad_c)
        assert py_bad.passed is False, f"Python failed to reject {name}"
    if use_lean:
        lean_bad = verify_certificates_in_lean([c for _, c in tampered_cases], expected=False)
        assert lean_bad.exit_code == 0 and lean_bad.passed is True, (
            f"Lean failed to reject tampered live B3 certs:\n{lean_bad.stderr}"
        )

    # 6) Missing menu_cert on REPLAN MUST fail check_trace_chain, while HOLD without menu_cert PASSES
    replan_idx = full_chain.index(replan_pos_certs[0])
    replan_no_menu_chain = [
        *full_chain[:replan_idx],
        replace(full_chain[replan_idx], menu_cert=None),
        *full_chain[replan_idx + 1 :],
    ]
    ok_rnm, fails_rnm = check_trace_chain(replan_no_menu_chain)
    assert ok_rnm is False and any("missing_menu_cert_on_active_step" in f for f in fails_rnm)
    if use_lean:
        assert verify_trace_chain_in_lean(replan_no_menu_chain, expected=False).passed is True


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

    # 2) Build both valid fallback (power_w == safe_fallback_power_rat, 2:1 branch split) and corrupted fallback certs.
    base = _make_clean_baseline_cert()
    fb_p = safe_fallback_power_rat(base)  # max(0, 6 - 2) = 4
    valid_fallback = replace(
        base,
        deadline_missed=True,
        decision_kind="FALLBACK",
        power_w=fb_p,
        power_a_w=fb_p * Fraction(2, 3),
        power_b_w=fb_p * Fraction(1, 3),
        menu_cert=None,
        label="valid_deadline_fallback",
    )
    corrupted_fallback = replace(
        base,
        deadline_missed=True,
        decision_kind="FALLBACK",
        power_w=Fraction(5, 1),  # admissible normally, but != fallback 4!
        power_a_w=Fraction(10, 3),
        power_b_w=Fraction(5, 3),
        menu_cert=None,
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
        ("branch_50_50_split_same_sum", replace(valid, power_a_w=Fraction(5, 2), power_b_w=Fraction(5, 2))),
        ("branch_99_1_split_same_sum", replace(valid, power_a_w=Fraction(495, 100), power_b_w=Fraction(5, 100))),
        ("branch_sum_mismatch", replace(valid, power_a_w=Fraction(0, 1), power_b_w=Fraction(0, 1))),
        ("interval_start_after_now", replace(valid, interval_start=Fraction(13, 1), now=Fraction(12, 1))),
        ("decision_kind_trip_in_track", replace(valid, decision_kind="TRIP")),
        ("decision_kind_fallback_not_missed", replace(valid, decision_kind="FALLBACK")),
        ("decision_kind_zero_load_nonzero_power", replace(valid, decision_kind="ZERO_LOAD_SETTLE")),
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
        interval_start=Fraction(12, 1),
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

    # Probe 3c: inactive (incomplete, deadline-missed fallback, or Hold) step MAY omit menu_cert
    fb_p0 = safe_fallback_power_rat(step0)
    fallback_step = replace(
        step0,
        deadline_missed=True,
        decision_kind="FALLBACK",
        power_w=fb_p0,
        power_a_w=fb_p0 * Fraction(2, 3),
        power_b_w=fb_p0 * Fraction(1, 3),
        window_cert=None,
        menu_cert=None,
    )
    hold_step = replace(
        step0,
        decision_kind="HOLD",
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
    assert audit_certificates([hold_step], run_lean=use_lean).passed is True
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


def _make_valid_nominal_6phase_release_chain(*, core_bounds: bool = False) -> list[StepCertificate]:
    """Build a valid 6-phase fresh nominal descent & zero-load terminal release chain.

    Phases:
      `PRE_ENGAGE -> ACTIVE_CONTINUOUS_HEATING -> TERMINAL_RAMP_DOWN ->
       ZERO_LOAD_COOLDOWN_SETTLE -> BASE_SETTLED -> RUN_COMPLETE`.

    When `core_bounds=False`, spans `[15, 210] K` with `<= 25 K` gaps (matches Lean
    `sampleNominal6PhaseChain`, fast for `decide +kernel`).
    When `core_bounds=True`, spans `[4.5, 280.0] K` with `<= 5.0 K` gaps (passes strict core
    defaults `t_cold_max_k=4.5, t_warm_min_k=280.0, max_allowed_temp_gap_k=5.0`).
    """
    step0_base, step1_base = _make_valid_fresh_chain()

    zero_menu = MenuCertificate(
        options=(MenuOptionCert("zero_load_settle", Fraction(0), Fraction(0), Fraction(0), True),),
        chosen_mode_id="zero_load_settle",
        chosen_power_w=Fraction(0),
        chosen_cost_lo=Fraction(0),
        chosen_cost_hi=Fraction(0),
        possible_winners=("zero_load_settle",),
    )
    p3_menu = MenuCertificate(
        options=(
            MenuOptionCert("active_3w", Fraction(3), Fraction(4, 5), Fraction(9, 10), True),
        ),
        chosen_mode_id="active_3w",
        chosen_power_w=Fraction(3),
        chosen_cost_lo=Fraction(4, 5),
        chosen_cost_hi=Fraction(9, 10),
        possible_winners=("active_3w",),
    )
    p3half_menu = MenuCertificate(
        options=(
            MenuOptionCert("ramp_1p5w", Fraction(3, 2), Fraction(4, 5), Fraction(9, 10), True),
        ),
        chosen_mode_id="ramp_1p5w",
        chosen_power_w=Fraction(3, 2),
        chosen_cost_lo=Fraction(4, 5),
        chosen_cost_hi=Fraction(9, 10),
        possible_winners=("ramp_1p5w",),
    )

    def _ev(cid: int, t_s: Fraction, val_k: Fraction) -> RationalEvent:
        return RationalEvent(
            channel="T2",
            conversion_id=cid,
            sample_time_s=t_s,
            available_time_s=t_s + Fraction(1, 5),
            aperture_s=Fraction(1, 10),
            value=val_k,
            is_good=True,
            unit="K",
            source_id="ls218",
        )

    if not core_bounds:
        batches = [
            (Fraction(12), (_ev(501, Fraction(10), Fraction(210)), _ev(502, Fraction(11), Fraction(185)))),
            (Fraction(15), (_ev(503, Fraction(13), Fraction(160)), _ev(504, Fraction(14), Fraction(135)))),
            (Fraction(18), (_ev(505, Fraction(16), Fraction(110)), _ev(506, Fraction(17), Fraction(85)))),
            (Fraction(22), (_ev(507, Fraction(20), Fraction(60)), _ev(508, Fraction(21), Fraction(35)))),
            (Fraction(30), (_ev(509, Fraction(28), Fraction(15)),)),
            (Fraction(35), (_ev(510, Fraction(34), Fraction(15)),)),
        ]
    else:
        temps = [Fraction(t, 1) for t in range(280, 4, -5)] + [Fraction(9, 2), Fraction(9, 2)]
        all_evs = [
            _ev(2001 + i, Fraction(i + 1, 1), t_val)
            for i, t_val in enumerate(temps)
        ]
        # Partition chronologically across the 6 ordered phases
        batches = [
            (Fraction(10), tuple(all_evs[0:8])),
            (Fraction(35), tuple(all_evs[8:32])),
            (Fraction(50), tuple(all_evs[32:48])),
            (Fraction(60), tuple(all_evs[48:55])),
            (Fraction(90), (all_evs[55],)),
            (Fraction(120), (all_evs[56],)),
        ]

    total_samples = sum(len(evs) for _, evs in batches)
    # Exact Keithley 2604B 2:1 branch split (`R_A=50 Ohm, R_B=25 Ohm`: P_a = 2*P_b)
    specs = [
        ("PRE_ENGAGE", "HOLD", Fraction(0), Fraction(0), Fraction(0), Fraction(0), False, False, False, False, "continue", zero_menu, "nom_0_pre_engage"),
        ("ACTIVE_CONTINUOUS_HEATING", "REPLAN", Fraction(0), Fraction(3), Fraction(2), Fraction(1), False, False, False, False, "continue", p3_menu, "nom_1_active"),
        ("TERMINAL_RAMP_DOWN", "TERMINAL_RAMP", Fraction(3), Fraction(3, 2), Fraction(1), Fraction(1, 2), False, False, False, False, "continue", p3half_menu, "nom_2_ramp_down"),
        ("ZERO_LOAD_COOLDOWN_SETTLE", "ZERO_LOAD_SETTLE", Fraction(3, 2), Fraction(0), Fraction(0), Fraction(0), True, True, False, False, "continue", zero_menu, "nom_3_zero_settle"),
        ("BASE_SETTLED", "ZERO_LOAD_SETTLE", Fraction(0), Fraction(0), Fraction(0), Fraction(0), True, True, True, False, "continue", zero_menu, "nom_4_base_settled"),
        ("RUN_COMPLETE", "ZERO_LOAD_SETTLE", Fraction(0), Fraction(0), Fraction(0), Fraction(0), True, True, True, True, "target_reached", zero_menu, "nom_5_run_complete"),
    ]

    certs: list[StepCertificate] = []
    cum = 0
    prev_now = Fraction(0)
    for idx, ((now_q, evs), spec) in enumerate(zip(batches, specs)):
        (
            phase,
            dk,
            p_prev_q,
            p_w_q,
            p_a_q,
            p_b_q,
            a_off,
            b_off,
            settled,
            frozen,
            stop_st,
            m_cert,
            lbl,
        ) = spec
        base = step1_base if idx == len(specs) - 1 else step0_base
        step_dt_q = now_q - prev_now
        e_in_step = max(base.e_in, p_w_q * step_dt_q)
        e_out_step = e_in_step - base.d_h_real
        certs.append(
            replace(
                base,
                e_in=e_in_step,
                e_out=e_out_step,
                now=now_q,
                interval_start=prev_now,
                events=evs,
                bad_events=(),
                prior_ledger_valid=True,
                prior_unique_count=cum,
                min_required_samples=total_samples,
                p_prev=p_prev_q,
                power_w=p_w_q,
                slew_up=Fraction(4, 1),
                slew_down=Fraction(2, 1),
                actuator_mode="TRACK",
                decision_kind=dk,
                lifecycle_phase=phase,
                power_a_w=p_a_q,
                power_b_w=p_b_q,
                branch_a_off_confirmed=a_off,
                branch_b_off_confirmed=b_off,
                settlement_verified=settled,
                frozen_before_post_heat=frozen,
                allow_diminishing_stop=False,
                claimed_stop=stop_st,
                menu_cert=m_cert,
                step_index=idx,
                label=lbl,
            )
        )
        cum += len(evs)
        prev_now = now_q
    return certs


def test_astra_audit_four_counterexamples_python_and_lean(tmp_path: Path) -> None:
    """Reproduce and reject all 4 Astra audit counterexamples in BOTH Python and Lean (`decide +kernel`)."""
    use_lean = _has_lean_mathlib()
    legacy_release_chain = _make_valid_terminal_release_chain()
    step0, step1 = legacy_release_chain
    nominal_release_chain = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    nominal_core_chain = _make_valid_nominal_6phase_release_chain(core_bounds=True)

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
    ok_cont_rel, fails_cont_rel = check_terminal_release(
        [step0], t_cold_max_k=20.0, t_warm_min_k=200.0, max_allowed_temp_gap_k=30.0
    )
    assert ok_cont_rel is False
    assert any("terminal_step_not_target_reached" in f for f in fails_cont_rel)
    rep_cont_rel = audit_certificates([step0], require_terminal_release=True, run_lean=use_lean)
    assert rep_cont_rel.passed is False
    assert rep_cont_rel.terminal_release_ok is False
    assert rep_cont_rel.experiment_execution_ok is True
    assert rep_cont_rel.descent_completion_ok is False
    if use_lean:
        assert rep_cont_rel.lean_passed is False
        assert verify_terminal_release_in_lean(
            [step0], t_cold_max_k=20, t_warm_min_k=200, max_allowed_temp_gap_k=30, expected=False
        ).passed is True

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
    ok_297, fails_297 = check_terminal_release(
        two_297_chain, t_cold_max_k=20.0, t_warm_min_k=200.0, max_allowed_temp_gap_k=30.0
    )
    assert ok_297 is False
    assert any("missing_cold_t2_support" in f for f in fails_297)
    rep_297 = audit_certificates(two_297_chain, require_terminal_release=True, run_lean=use_lean)
    assert rep_297.passed is False
    if use_lean:
        assert rep_297.lean_passed is False
        assert verify_terminal_release_in_lean(
            two_297_chain, t_cold_max_k=20, t_warm_min_k=200, max_allowed_temp_gap_k=30, expected=False
        ).passed is True

    # 3c: Terminal release WITHOUT publication MUST fail (`terminal_release.missing_publication`)
    rep_no_pub = audit_certificates(
        nominal_release_chain,
        require_terminal_release=True,
        require_settlement_evidence=False,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        publication=None,
        run_lean=False,
    )
    assert rep_no_pub.passed is False
    assert rep_no_pub.experiment_execution_ok is True
    assert rep_no_pub.descent_completion_ok is True
    assert rep_no_pub.curve_validity_ok is False
    assert "terminal_release.missing_publication" in rep_no_pub.terminal_release_failures
    assert "terminal_release.missing_publication" in rep_no_pub.curve_validity_failures

    # --- Astra Fix 4: cryptographic publication binding rejects -100/+100/NaN/unsealed payloads ---
    base_pub = {
        "t_grid_k": [4.5, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, 80.0, 120.0, 170.0, 220.0, 280.0],
        "q2_mean_w": [1.2 + 0.5 * i for i in range(13)],
        "q2_sd_w": [0.10] * 13,
        "visited_mask": [True] * 13,
        "recovered_mask": [True] * 13,
        "config_digest": "sha256:" + "1" * 64,
        "prior_digest": "sha256:" + "2" * 64,
    }
    # 4a: Unsealed publication (-100 * 13) attached without terminal binding MUST fail
    unsealed_pub = {"q2_mean_w": [-100.0] * 13, "q2_sd_w": [0.10] * 13}
    ok_unsealed, fails_unsealed = verify_publication_bundle(nominal_release_chain, unsealed_pub)
    assert ok_unsealed is False
    assert "publication.missing_terminal_binding_sha256" in fails_unsealed
    assert audit_certificates(
        nominal_release_chain,
        publication=unsealed_pub,
        require_terminal_release=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
    ).passed is False

    # 4b: Properly sealed publication on valid 6-phase nominal chain passes audit_certificates & CLI
    sealed_certs, sealed_pub = seal_publication_bundle(nominal_release_chain, base_pub)
    assert verify_publication_bundle(sealed_certs, sealed_pub) == (True, ())
    rep_sealed = audit_certificates(
        sealed_certs,
        publication=sealed_pub,
        require_terminal_release=True,
        require_settlement_evidence=False,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        run_lean=use_lean,
    )
    assert rep_sealed.passed is True
    assert rep_sealed.experiment_execution_ok is True
    assert rep_sealed.descent_completion_ok is True
    assert rep_sealed.curve_validity_ok is True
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
            sealed_certs,
            publication=tamp_pub,
            require_terminal_release=True,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
            run_lean=False,
        )
        assert rep_p.passed is False
        assert rep_p.publication_ok is False
        assert rep_p.curve_validity_ok is False

    # 4d: Non-positive SD or SD exceeding target_sd on target_reached MUST fail even if re-sealed
    bad_sd_certs, bad_sd_pub = seal_publication_bundle(
        nominal_release_chain, {**base_pub, "q2_sd_w": [0.50] * 13}
    )
    ok_sd, fails_sd = verify_publication_bundle(bad_sd_certs, bad_sd_pub)
    assert ok_sd is False
    assert "publication.max_q2_sd_exceeds_target_sd" in fails_sd

    zero_sd_certs, zero_sd_pub = seal_publication_bundle(
        nominal_release_chain, {**base_pub, "q2_sd_w": [0.0] * 13}
    )
    ok_zsd, fails_zsd = verify_publication_bundle(zero_sd_certs, zero_sd_pub)
    assert ok_zsd is False
    assert any("q2_sd_w_nonpositive" in f for f in fails_zsd)

    # 4e: CLI end-to-end with default core bounds (4.5, 280, 5) on valid 6-phase sealed bundle vs tampered
    core_sealed_certs, core_sealed_pub = seal_publication_bundle(nominal_core_chain, base_pub)
    bundle_good = tmp_path / "sealed_release.json"
    out_good = tmp_path / "sealed_report.json"
    bundle_good.write_text(
        json.dumps(
            {"certificates": [c.to_dict() for c in core_sealed_certs], "publication": core_sealed_pub},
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
        "--no-require-settlement-evidence",
    ]
    if use_lean:
        cli_good_args.append("--run-lean")
    assert certify_cli_main(cli_good_args) == 0

    bundle_bad = tmp_path / "tampered_pub_release.json"
    out_bad = tmp_path / "tampered_pub_report.json"
    bundle_bad.write_text(
        json.dumps(
            {
                "certificates": [c.to_dict() for c in core_sealed_certs],
                "publication": {**core_sealed_pub, "q2_mean_w": [-100.0] * 13},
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

    # 4) Self-sealed 999 W curve on a valid-interior 6-phase chain is rejected when `require_replay_verified=True`
    rel_chain = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    ch_unrep, pub_unrep = seal_publication_bundle(
        rel_chain,
        {"q2_mean_w": [999.0] * 13, "q2_sd_w": [0.05] * 13, "visited_mask": [True] * 13},
    )
    rep_unrep = audit_certificates(
        ch_unrep,
        require_terminal_release=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        publication=pub_unrep,
        require_replay_verified=True,
    )
    assert rep_unrep.passed is False
    assert "publication.replay_not_verified" in rep_unrep.publication_failures

    ch_rep_ok, pub_rep_ok = seal_publication_bundle(
        rel_chain,
        {
            "t_grid_k": [4.5, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, 80.0, 120.0, 170.0, 220.0, 280.0],
            "q2_mean_w": [1.5 + 0.4 * i for i in range(13)],
            "q2_sd_w": [0.08] * 13,
            "visited_mask": [True] * 13,
            "recovered_mask": [True] * 13,
            "replay_verified": True,
            "replay_max_mean_diff_w": 1e-5,
            "replay_min_sd_ratio": 0.9995,
            "replay_max_sd_ratio": 1.0004,
        },
    )
    rep_rep_ok = audit_certificates(
        ch_rep_ok,
        require_terminal_release=True,
        require_settlement_evidence=False,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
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
        interval_start=Fraction(12, 1),
        p_prev=Fraction(5, 1),
        power_w=Fraction(0, 1),
        power_a_w=Fraction(0, 1),
        power_b_w=Fraction(0, 1),
        slew_down=Fraction(2, 1),
        actuator_mode="TRIP",
        decision_kind="TRIP",
        claimed_stop="incomplete",
        horizon_exhausted=False,
        allow_diminishing_stop=False,
        min_required_samples=10,
        window_cert=None,
        menu_cert=None,
    )
    trip_step2 = replace(
        step1,
        now=Fraction(18, 1),
        interval_start=Fraction(15, 1),
        events=(),
        bad_events=(),
        prior_unique_count=4,
        p_prev=Fraction(0, 1),
        power_w=Fraction(0, 1),
        power_a_w=Fraction(0, 1),
        power_b_w=Fraction(0, 1),
        slew_down=Fraction(2, 1),
        actuator_mode="TRIP",
        decision_kind="TRIP",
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
    assert fast_rep.experiment_execution_ok is True
    assert fast_rep.descent_completion_ok is None
    assert fast_rep.curve_validity_ok is None
    assert fast_rep.lean_requested is False
    assert fast_rep.lean_passed is None


# ---------------------------------------------------------------------------
# 8. Stage 2C: 6-phase nominal lifecycle, release04.py, review-06 warming,
#    3 separated verdicts, and build_step_certificate TRIP/lifecycle bridge
# ---------------------------------------------------------------------------


def test_stage2c_nominal_6phase_lifecycle_release04_and_warming_python_and_lean() -> None:
    """Verify full 6-phase lifecycle, release04.py + review-06 warming rejections,
    3 separated verdicts, and build_step_certificate bridge parity in Python & Lean."""
    use_lean = _has_lean_mathlib()

    # 0. Bridge fix: build_step_certificate preserves TRIP, lifecycle_phase, branch powers, & settlement_witness
    cfg = PlantConfig()
    plant = CoupledCryoPlant(make_benchmark_scenarios()[0], cfg)
    sw = SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=3.25,
        t_min_initial_sd_k=0.002,
        t_raw_min_k=3.24,
        block_drift_k=0.001,
        block_drift_upper_95_k=0.003,
        env_displacement_upper_k=0.002,
        zero_load_duration_s=130.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        t1_at_settle_k=40.0,
        t_screen_at_settle_k=65.0,
    )
    trip_action = ControlAction(
        power_w=0.0,
        mode="stop",
        reason="trip",
        menu_id="trip",
        actuator_mode="TRIP",
        lifecycle_phase="TERMINAL_RAMP_DOWN",
        settlement_witness=sw,
    )
    st_trip = build_step_certificate(
        state=plant.state(),
        config=cfg,
        action=trip_action,
        belief=SequentialBayesianEstimator(cfg).snapshot(),
        events=plant.observe(),
        frozen_before_post_heat=True,
    )
    assert st_trip.actuator_mode == "TRIP"
    assert st_trip.lifecycle_phase == "TERMINAL_RAMP_DOWN"
    assert st_trip.power_a_w == Fraction(0)
    assert st_trip.power_b_w == Fraction(0)
    assert st_trip.branch_a_off_confirmed is True
    assert st_trip.branch_b_off_confirmed is True
    assert st_trip.settlement_verified is True
    assert st_trip.frozen_before_post_heat is True

    # 1. Positive: compact pre-settlement 6-phase nominal release passes at strict core bounds
    core_chain = _make_valid_nominal_6phase_release_chain(core_bounds=True)
    assert check_nominal_descent(core_chain) == (True, ())
    assert has_cooling_direction(core_chain) == (True, ())
    assert check_terminal_release(core_chain, require_settlement_evidence=False) == (True, ())

    core_pub = {
        "t_grid_k": [4.5, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, 80.0, 120.0, 170.0, 220.0, 280.0],
        "q2_mean_w": [1.0 + 0.4 * i for i in range(13)],
        "q2_sd_w": [0.08] * 13,
        "visited_mask": [True] * 13,
        "recovered_mask": [True] * 13,
        "replay_verified": True,
        "replay_max_mean_diff_w": 1e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0003,
    }
    sealed_core, sealed_core_pub = seal_publication_bundle(core_chain, core_pub)
    rep_core = audit_certificates(
        sealed_core,
        require_terminal_release=True,
        require_settlement_evidence=False,
        publication=sealed_core_pub,
        require_replay_verified=True,
        run_lean=use_lean,
    )
    assert rep_core.passed is True
    assert rep_core.experiment_execution_ok is True
    assert rep_core.descent_completion_ok is True
    assert rep_core.curve_validity_ok is True
    assert rep_core.nominal_descent_ok is True
    if use_lean:
        assert rep_core.lean_passed is True
        assert verify_nominal_descent_in_lean(core_chain, expected=True).passed is True

    # 3-verdict separation: recovered_mask with interior gap fails ONLY curve_validity_ok
    gap_rec_mask = [True, True, True, False, True, True, True, True, True, True, True, True, True]
    sealed_rec_gap, pub_rec_gap = seal_publication_bundle(
        core_chain, {**core_pub, "recovered_mask": gap_rec_mask}
    )
    rep_rec_gap = audit_certificates(
        sealed_rec_gap,
        require_terminal_release=True,
        require_settlement_evidence=False,
        publication=pub_rec_gap,
        run_lean=False,
    )
    assert rep_rec_gap.passed is False
    assert rep_rec_gap.experiment_execution_ok is True
    assert rep_rec_gap.descent_completion_ok is True
    assert rep_rec_gap.curve_validity_ok is False
    assert "publication.recovered_interior_gap" in rep_rec_gap.curve_validity_failures

    # Use compact 6-phase chain (`[15, 210] K`, 25 K spacing) for fast Lean kernel negative tests
    nom = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    legacy_a, legacy_b = _make_valid_terminal_release_chain()

    # Negative 1 (release04.py case 1): final TRACK at 5 W -> REJECTED in Python & Lean
    ok_t5, fails_t5 = check_terminal_release(
        [legacy_a, legacy_b],
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_nominal_descent=False,
    )
    assert ok_t5 is False and any("terminal_step_nonzero_power" in f for f in fails_t5)
    assert check_terminal_release([legacy_a, legacy_b])[0] is False
    if use_lean:
        assert verify_terminal_release_in_lean(
            [legacy_a, legacy_b],
            t_cold_max_k=20,
            t_warm_min_k=200,
            max_allowed_temp_gap_k=30,
            require_nominal_descent=False,
            expected=False,
        ).passed is True

    # Negative 2 (release04.py case 2): final TRIP at 0 W -> REJECTED in Python & Lean
    trip_final_legacy = [
        legacy_a,
        replace(legacy_b, actuator_mode="TRIP", power_w=Fraction(0), window_cert=None, menu_cert=None),
    ]
    ok_trip, fails_trip = check_terminal_release(
        trip_final_legacy,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_nominal_descent=False,
    )
    assert ok_trip is False and any("terminal_step_in_trip_mode" in f for f in fails_trip)
    trip_final_nom = [
        *nom[:-1],
        replace(nom[-1], actuator_mode="TRIP", power_w=Fraction(0), window_cert=None, menu_cert=None),
    ]
    assert check_nominal_descent(trip_final_nom)[0] is False
    assert check_terminal_release(
        trip_final_nom, t_cold_max_k=20.0, t_warm_min_k=200.0, max_allowed_temp_gap_k=30.0
    )[0] is False
    if use_lean:
        assert verify_terminal_release_in_lean(
            trip_final_nom,
            t_cold_max_k=20,
            t_warm_min_k=200,
            max_allowed_temp_gap_k=30,
            expected=False,
        ).passed is True

    # Negative 3: suppressed branch-B OFF confirmation (`branch_b_off_confirmed=False`)
    suppressed_b_off = [*nom[:3], replace(nom[3], branch_b_off_confirmed=False), *nom[4:]]
    assert check_nominal_descent(suppressed_b_off)[0] is False
    assert check_terminal_release(
        suppressed_b_off, t_cold_max_k=20.0, t_warm_min_k=200.0, max_allowed_temp_gap_k=30.0
    )[0] is False
    if use_lean:
        assert verify_nominal_descent_in_lean(suppressed_b_off, expected=False).passed is True
        assert verify_terminal_release_in_lean(
            suppressed_b_off, t_cold_max_k=20, t_warm_min_k=200, max_allowed_temp_gap_k=30, expected=False
        ).passed is True

    # Negative 4: premature zero during ACTIVE_CONTINUOUS_HEATING + resume
    zero_menu = nom[0].menu_cert
    premature_zero = [
        nom[0],
        replace(nom[1], power_w=Fraction(0), power_a_w=Fraction(0), power_b_w=Fraction(0), menu_cert=zero_menu),
        replace(nom[1], now=Fraction(16), events=(), prior_unique_count=4, p_prev=Fraction(0)),
        *nom[2:],
    ]
    ok_pz, fails_pz = check_nominal_descent(premature_zero)
    assert ok_pz is False and any("active_heating_requires_positive_ab_branches" in f for f in fails_pz)
    if use_lean:
        assert verify_nominal_descent_in_lean(premature_zero, expected=False).passed is True

    # Negative 5: phase skip (`ACTIVE -> BASE_SETTLED` and `TERMINAL_RAMP_DOWN -> BASE_SETTLED`)
    skip_active_to_base = [nom[0], nom[1], replace(nom[4], p_prev=Fraction(3)), nom[5]]
    skip_ramp_to_base = [nom[0], nom[1], nom[2], replace(nom[4], p_prev=Fraction(3, 2)), nom[5]]
    assert check_nominal_descent(skip_active_to_base)[0] is False
    assert check_nominal_descent(skip_ramp_to_base)[0] is False
    if use_lean:
        assert verify_nominal_descent_in_lean(skip_active_to_base, expected=False).passed is True
        assert verify_nominal_descent_in_lean(skip_ramp_to_base, expected=False).passed is True

    # Negative 6: reactivation after TERMINAL_RAMP_DOWN (phase jump + power increase)
    reactivate_phase = [
        nom[0],
        nom[1],
        nom[2],
        replace(nom[1], now=Fraction(20), events=(), prior_unique_count=6, p_prev=Fraction(3, 2)),
        *nom[3:],
    ]
    reactivate_power = [
        nom[0],
        nom[1],
        nom[2],
        replace(
            nom[2],
            now=Fraction(20),
            events=(),
            prior_unique_count=6,
            p_prev=Fraction(3, 2),
            power_w=Fraction(3),
            power_a_w=Fraction(2),
            power_b_w=Fraction(1),
            menu_cert=nom[1].menu_cert,
        ),
        *nom[3:],
    ]
    assert check_nominal_descent(reactivate_phase)[0] is False
    assert check_nominal_descent(reactivate_power)[0] is False
    if use_lean:
        assert verify_nominal_descent_in_lean(reactivate_phase, expected=False).passed is True
        assert verify_nominal_descent_in_lean(reactivate_power, expected=False).passed is True

    # Negative 7: post-freeze heat (`frozen_before_post_heat=False` on RUN_COMPLETE)
    unfrozen = [*nom[:-1], replace(nom[-1], frozen_before_post_heat=False)]
    assert check_nominal_descent(unfrozen)[0] is False
    assert check_terminal_release(
        unfrozen, t_cold_max_k=20.0, t_warm_min_k=200.0, max_allowed_temp_gap_k=30.0
    )[0] is False
    if use_lean:
        assert verify_nominal_descent_in_lean(unfrozen, expected=False).passed is True
        assert verify_terminal_release_in_lean(
            unfrozen, t_cold_max_k=20, t_warm_min_k=200, max_allowed_temp_gap_k=30, expected=False
        ).passed is True

    # Negative 8 (review-06/TerminalScope.lean counterexample 2): warming trajectory `[4, 30, ..., 300]`
    def _warm_ev(cid: int, t_s: int, val_k: int) -> RationalEvent:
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

    warming_chain = [
        replace(
            nom[0],
            now=Fraction(12),
            events=(
                _warm_ev(601, 1, 4),
                _warm_ev(602, 2, 30),
                _warm_ev(603, 3, 60),
                _warm_ev(604, 4, 90),
                _warm_ev(605, 5, 120),
                _warm_ev(606, 6, 150),
            ),
            prior_unique_count=0,
            min_required_samples=11,
            claimed_stop="continue",
        ),
        replace(
            nom[-1],
            now=Fraction(20),
            events=(
                _warm_ev(607, 13, 180),
                _warm_ev(608, 14, 210),
                _warm_ev(609, 15, 240),
                _warm_ev(610, 16, 270),
                _warm_ev(611, 17, 300),
            ),
            prior_unique_count=6,
            min_required_samples=11,
            claimed_stop="target_reached",
        ),
    ]
    ok_cool, cool_fails = has_cooling_direction(warming_chain, t_cold_max_k=4.5, t_warm_min_k=280.0)
    assert ok_cool is False and len(cool_fails) >= 1
    ok_warm_rel, warm_fails = check_terminal_release(
        warming_chain,
        t_cold_max_k=4.5,
        t_warm_min_k=280.0,
        max_allowed_temp_gap_k=30.0,
        require_nominal_descent=False,
    )
    assert ok_warm_rel is False and any("cooling." in f for f in warm_fails)
    if use_lean:
        assert verify_terminal_release_in_lean(
            warming_chain,
            t_cold_max_k=Fraction(9, 2),
            t_warm_min_k=280,
            max_allowed_temp_gap_k=30,
            require_nominal_descent=False,
            expected=False,
        ).passed is True


# ---------------------------------------------------------------------------
# 9. Red-Team audit: 4 residual P0/P1 bypasses closed in Python & Lean 4
# ---------------------------------------------------------------------------


def test_redteam_four_residual_attacks_rejected_python_and_lean() -> None:
    """Close Red-Team Attacks 6a/6b, 7c, 5b, and 2b/2c/3b in BOTH Python and Lean (`decide +kernel`)."""
    use_lean = _has_lean_mathlib()
    nom = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    base = _make_clean_baseline_cert()

    # --- Attack 6a: good P_a event reading 99 W contradicts power_a_w = 2 W ---
    ev_pa_99 = RationalEvent(
        channel="P_a",
        conversion_id=701,
        sample_time_s=Fraction(13, 1),
        available_time_s=Fraction(66, 5),
        aperture_s=Fraction(1, 50),
        value=Fraction(99, 1),
        is_good=True,
        unit="W",
        source_id="keithley2604b",
    )
    bad_6a_step = replace(nom[1], events=(*nom[1].events, ev_pa_99))
    res_6a = check_step_certificate(bad_6a_step)
    assert res_6a.passed is False
    assert any("pa_event_mismatch" in f for f in res_6a.failures)

    # --- Attack 6b: good P_a event reading 5.0 W contradicts branch_a_off_confirmed = True ---
    ev_pa_5 = RationalEvent(
        channel="P_a",
        conversion_id=702,
        sample_time_s=Fraction(20, 1),
        available_time_s=Fraction(101, 5),
        aperture_s=Fraction(1, 50),
        value=Fraction(5, 1),
        is_good=True,
        unit="W",
        source_id="keithley2604b",
    )
    bad_6b_step = replace(nom[3], events=(*nom[3].events, ev_pa_5))
    bad_6b_chain = [*nom[:3], bad_6b_step, *nom[4:]]
    res_6b = check_step_certificate(bad_6b_step)
    assert res_6b.passed is False
    assert any("pa_event_contradicts_off_confirmed" in f for f in res_6b.failures)
    assert check_nominal_descent(bad_6b_chain)[0] is False
    assert check_terminal_release(
        bad_6b_chain, t_cold_max_k=20.0, t_warm_min_k=200.0, max_allowed_temp_gap_k=30.0
    )[0] is False

    # --- Attack 7c: bad/NaN P_a event in bad_events during ACTIVE_CONTINUOUS_HEATING,
    #     and bad T2 event in bad_events on BASE_SETTLED ---
    bad_pa_ev = RationalEvent(
        channel="P_a",
        conversion_id=703,
        sample_time_s=Fraction(13, 1),
        available_time_s=Fraction(66, 5),
        aperture_s=Fraction(1, 50),
        value=Fraction(0, 1),
        is_good=False,
        unit="W",
        source_id="keithley2604b",
    )
    bad_t2_ev = RationalEvent(
        channel="T2",
        conversion_id=704,
        sample_time_s=Fraction(28, 1),
        available_time_s=Fraction(141, 5),
        aperture_s=Fraction(1, 10),
        value=Fraction(0, 1),
        is_good=False,
        unit="K",
        source_id="ls218",
    )
    bad_7c_power_chain = [nom[0], replace(nom[1], bad_events=(bad_pa_ev,)), *nom[2:]]
    bad_7c_t2_chain = [*nom[:4], replace(nom[4], bad_events=(bad_t2_ev,)), nom[5]]
    ok_7cp, fails_7cp = check_nominal_descent(bad_7c_power_chain)
    assert ok_7cp is False and any("active_heating_invalid_power_evidence" in f for f in fails_7cp)
    ok_7ct, fails_7ct = check_nominal_descent(bad_7c_t2_chain)
    assert ok_7ct is False and any("base_settled_invalid_t2_evidence" in f for f in fails_7ct)

    # --- Attack 5b: deadline_missed=True with blatantly dominated menu_cert attached ---
    dom_menu = MenuCertificate(
        options=(
            MenuOptionCert("hold_pace", Fraction(4), Fraction(1, 2), Fraction(3, 5), True),
            MenuOptionCert("bad_dom", Fraction(4), Fraction(9), Fraction(10), True),
        ),
        chosen_mode_id="bad_dom",
        chosen_power_w=Fraction(4),
        chosen_cost_lo=Fraction(9),
        chosen_cost_hi=Fraction(10),
    )
    bad_5b_step = replace(
        base,
        deadline_missed=True,
        decision_kind="FALLBACK",
        power_w=Fraction(4),
        power_a_w=Fraction(8, 3),
        power_b_w=Fraction(4, 3),
        menu_cert=dom_menu,
    )
    res_5b = check_step_certificate(bad_5b_step)
    assert res_5b.passed is False
    assert any("fallback_forbids_menu_cert" in f for f in res_5b.failures)
    assert any("menu.chosen_strictly_dominated_by" in f for f in res_5b.failures)

    if use_lean:
        assert verify_certificates_in_lean([bad_6a_step, bad_6b_step, bad_5b_step], expected=False).passed is True
        assert verify_nominal_descent_in_lean(bad_6b_chain, expected=False).passed is True
        assert verify_nominal_descent_in_lean(bad_7c_power_chain, expected=False).passed is True
        assert verify_nominal_descent_in_lean(bad_7c_t2_chain, expected=False).passed is True
        assert verify_terminal_release_in_lean(
            bad_6b_chain, t_cold_max_k=20, t_warm_min_k=200, max_allowed_temp_gap_k=30, expected=False
        ).passed is True

    # --- Attacks 2b/2c/3b: post-hoc tampering of menu_cert, window_cert, power_a/b, lifecycle_phase,
    #     or decision_kind MUST break publication_binding_sha256 immediately ---
    base_pub = {
        "t_grid_k": [4.5, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, 80.0, 120.0, 170.0, 220.0, 280.0],
        "q2_mean_w": [1.2 + 0.5 * i for i in range(13)],
        "q2_sd_w": [0.08] * 13,
        "visited_mask": [True] * 13,
        "recovered_mask": [True] * 13,
    }
    sealed_certs, sealed_pub = seal_publication_bundle(nom, base_pub)
    assert verify_publication_bundle(sealed_certs, sealed_pub) == (True, ())
    assert "decisions_digest" in sealed_pub

    assert sealed_certs[1].menu_cert is not None and sealed_certs[1].window_cert is not None
    tamper_variants = [
        (
            "tamper_menu_cost",
            [
                sealed_certs[0],
                replace(
                    sealed_certs[1],
                    menu_cert=replace(
                        sealed_certs[1].menu_cert,
                        chosen_cost_hi=sealed_certs[1].menu_cert.chosen_cost_hi + Fraction(1, 10),
                    ),
                ),
                *sealed_certs[2:],
            ],
        ),
        (
            "tamper_window_coeff",
            [
                sealed_certs[0],
                replace(
                    sealed_certs[1],
                    window_cert=replace(
                        sealed_certs[1].window_cert,
                        b_eff=sealed_certs[1].window_cert.b_eff + Fraction(1, 100),
                    ),
                ),
                *sealed_certs[2:],
            ],
        ),
        (
            "tamper_ab_power",
            [
                sealed_certs[0],
                replace(
                    sealed_certs[1],
                    power_a_w=Fraction(3, 2),
                    power_b_w=Fraction(3, 2),
                ),
                *sealed_certs[2:],
            ],
        ),
        (
            "tamper_lifecycle_phase",
            [
                sealed_certs[0],
                replace(sealed_certs[1], lifecycle_phase="TERMINAL_RAMP_DOWN"),
                *sealed_certs[2:],
            ],
        ),
        (
            "tamper_decision_kind",
            [
                sealed_certs[0],
                replace(sealed_certs[1], decision_kind="HOLD"),
                *sealed_certs[2:],
            ],
        ),
    ]
    for label, tamp_certs in tamper_variants:
        ok_pub, fails_pub = verify_publication_bundle(tamp_certs, sealed_pub)
        assert ok_pub is False, f"verify_publication_bundle failed to reject {label}"
        assert "publication.binding_sha256_mismatch" in fails_pub, (
            f"expected binding_sha256_mismatch for {label}, got {fails_pub}"
        )
        assert "publication.decisions_digest_mismatch" in fails_pub, (
            f"expected decisions_digest_mismatch for {label}, got {fails_pub}"
        )


# ---------------------------------------------------------------------------
# 10. Astra Consultation #5: Exact Rational Settlement Evidence (`7d2` & 588 s gap)
# ---------------------------------------------------------------------------


def _mk_t2_ev(cid: int, t_s: Fraction, temp_k: Fraction) -> RationalEvent:
    return RationalEvent(
        channel="T2",
        conversion_id=cid,
        sample_time_s=t_s,
        available_time_s=t_s + Fraction(1, 5),
        aperture_s=Fraction(1, 10),
        value=temp_k,
        is_good=True,
    )


def _mk_power_ev(
    channel: str,
    cid: int,
    t_s: Fraction,
    power_w: Fraction = Fraction(0),
) -> RationalEvent:
    return RationalEvent(
        channel=channel,
        conversion_id=cid,
        sample_time_s=t_s,
        available_time_s=t_s + Fraction(1, 5),
        aperture_s=Fraction(1, 50),
        value=power_w,
        is_good=True,
        unit="W",
        source_id="keithley2604b",
    )


def test_astra5_settlement_evidence_7d2_and_588s_gap_python_and_lean(tmp_path: Path) -> None:
    """Astra Consultation #5 settlement evidence (`checkSettlementEvidence`) in Python AND Lean 4:
    1. Valid two-block zero-load `T2` settlement (`L=60 s`, bounded gaps, fresh `T2`, `1 mK <= 5 mK`)
       passes BOTH Python and Lean (`decide +kernel`) + CLI `--require-settlement-evidence`;
    2. Red-Team `7d2`: stale 500 s settle dwell with ZERO `T2` events is rejected in Python & Lean;
    3. Astra #5: two dense clusters separated by a 588 s gap (`101..106 s` & `694..699 s`) is
       rejected in Python & Lean (even though counts, `L=300`, freshness, and `0 mK` drift pass!);
    4. Block-mean drift (`10 mK > 5 mK`) and short settle duration (`< 120 s`) are rejected in both.
    """
    use_lean = _has_lean_mathlib()
    base = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    s0, s1, s2, b3, b4, b5 = base

    base_pub = {
        "t_grid_k": [4.5, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, 80.0, 120.0, 170.0, 220.0, 280.0],
        "q2_mean_w": [1.2 + 0.5 * i for i in range(13)],
        "q2_sd_w": [0.08] * 13,
        "visited_mask": [True] * 13,
        "recovered_mask": [True] * 13,
        "replay_verified": True,
        "replay_max_mean_diff_w": 1e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0004,
    }

    # --- 1. Positive: valid two-block settlement (`t_off=100`, `t_end=220`, `L=60`, drift=1 mK) ---
    s3_ok = replace(
        b3,
        now=Fraction(100),
        interval_start=Fraction(18),
        events=(
            _mk_t2_ev(801, Fraction(40), Fraction(60)),
            _mk_t2_ev(802, Fraction(80), Fraction(35)),
        ),
        prior_unique_count=6,
        min_required_samples=16,
    )
    s4_ok = replace(
        b4,
        now=Fraction(210),
        interval_start=Fraction(100),
        events=(
            _mk_t2_ev(803, Fraction(110), Fraction(15)),
            _mk_t2_ev(804, Fraction(125), Fraction(15001, 1000)),
            _mk_t2_ev(805, Fraction(140), Fraction(14999, 1000)),
            _mk_t2_ev(806, Fraction(155), Fraction(15)),
            _mk_t2_ev(807, Fraction(170), Fraction(15)),
            _mk_t2_ev(808, Fraction(185), Fraction(14998, 1000)),
            _mk_t2_ev(809, Fraction(200), Fraction(15)),
            *tuple(
                ev
                for cid, ts in (
                    (903, Fraction(110)),
                    (904, Fraction(125)),
                    (905, Fraction(140)),
                    (906, Fraction(155)),
                    (907, Fraction(170)),
                    (908, Fraction(185)),
                    (909, Fraction(200)),
                )
                for ev in (_mk_power_ev("P_a", cid, ts), _mk_power_ev("P_b", cid, ts))
            ),
        ),
        prior_unique_count=8,
        min_required_samples=16,
    )
    s5_ok = replace(
        b5,
        now=Fraction(220),
        interval_start=Fraction(210),
        events=(
            _mk_t2_ev(810, Fraction(215), Fraction(14998, 1000)),
            _mk_power_ev("P_a", 910, Fraction(215)),
            _mk_power_ev("P_b", 910, Fraction(215)),
        ),
        prior_unique_count=29,
        min_required_samples=16,
    )
    settled_chain = [s0, s1, s2, s3_ok, s4_ok, s5_ok]

    assert check_settlement_evidence(settled_chain, min_block_samples=4, max_gap_s=20) == (True, ())
    assert check_terminal_release(
        settled_chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=True,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
    ) == (True, ())

    sealed_ok, pub_ok = seal_publication_bundle(settled_chain, base_pub)
    rep_ok = audit_certificates(
        sealed_ok,
        require_terminal_release=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=True,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
        publication=pub_ok,
        require_replay_verified=True,
        run_lean=use_lean,
    )
    assert rep_ok.passed is True
    assert rep_ok.settlement_evidence_ok is True
    assert rep_ok.descent_completion_ok is True
    assert rep_ok.curve_validity_ok is True
    if use_lean:
        assert rep_ok.lean_passed is True
        assert (
            verify_settlement_evidence_in_lean(
                settled_chain, min_block_samples=4, max_gap_s=20, expected=True
            ).passed
            is True
        )

    # --- 2. Negative (`7d2`): 500 s stale zero-load dwell with ZERO `T2` events ---
    stale_chain = [
        s0,
        s1,
        s2,
        replace(
            b3,
            now=Fraction(100),
            interval_start=Fraction(18),
            events=(
                _mk_t2_ev(821, Fraction(40), Fraction(60)),
                _mk_t2_ev(822, Fraction(80), Fraction(35)),
                _mk_t2_ev(823, Fraction(95), Fraction(15)),
            ),
            prior_unique_count=6,
            min_required_samples=10,
        ),
        replace(
            b4,
            now=Fraction(600),
            interval_start=Fraction(100),
            events=(),
            prior_unique_count=9,
            min_required_samples=10,
        ),
        replace(
            b5,
            now=Fraction(605),
            interval_start=Fraction(600),
            events=(),
            prior_unique_count=9,
            min_required_samples=9,
        ),
    ]
    # Passes legacy release without settlement evidence, REJECTED with settlement evidence
    assert check_terminal_release(
        stale_chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=False,
    ) == (True, ())
    ok_stale, fails_stale = check_settlement_evidence(stale_chain, min_block_samples=2, max_gap_s=5)
    assert ok_stale is False
    assert any("block1_insufficient_samples" in f for f in fails_stale)
    assert any("block2_insufficient_samples" in f for f in fails_stale)
    assert any("stale_or_future_latest_t2" in f for f in fails_stale)

    sealed_stale, pub_stale = seal_publication_bundle(stale_chain, base_pub)
    rep_stale = audit_certificates(
        sealed_stale,
        require_terminal_release=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=True,
        settle_min_block_samples=2,
        settle_max_gap_s=5.0,
        publication=pub_stale,
        require_replay_verified=True,
        run_lean=False,
    )
    assert rep_stale.passed is False
    assert rep_stale.experiment_execution_ok is True
    assert rep_stale.settlement_evidence_ok is False
    assert rep_stale.descent_completion_ok is False
    if use_lean:
        assert (
            verify_settlement_evidence_in_lean(
                stale_chain, min_block_samples=2, max_gap_s=5, expected=False
            ).passed
            is True
        )
        assert (
            verify_terminal_release_in_lean(
                stale_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                require_settlement_evidence=True,
                settle_min_block_samples=2,
                settle_max_gap_s=5.0,
                expected=False,
            ).passed
            is True
        )

    # --- 3. Negative (Astra #5): 588 s gap between two dense clusters (`101..106 s` & `694..699 s`) ---
    gap588_chain = [
        s0,
        s1,
        s2,
        replace(
            b3,
            now=Fraction(100),
            interval_start=Fraction(18),
            events=(
                _mk_t2_ev(841, Fraction(40), Fraction(60)),
                _mk_t2_ev(842, Fraction(80), Fraction(35)),
            ),
            prior_unique_count=6,
            min_required_samples=20,
        ),
        replace(
            b4,
            now=Fraction(699),
            interval_start=Fraction(100),
            events=(
                _mk_t2_ev(843, Fraction(101), Fraction(15)),
                _mk_t2_ev(844, Fraction(102), Fraction(15)),
                _mk_t2_ev(845, Fraction(103), Fraction(15)),
                _mk_t2_ev(846, Fraction(104), Fraction(15)),
                _mk_t2_ev(847, Fraction(105), Fraction(15)),
                _mk_t2_ev(848, Fraction(106), Fraction(15)),
                _mk_t2_ev(849, Fraction(694), Fraction(15)),
                _mk_t2_ev(850, Fraction(695), Fraction(15)),
                _mk_t2_ev(851, Fraction(696), Fraction(15)),
                _mk_t2_ev(852, Fraction(697), Fraction(15)),
                _mk_t2_ev(853, Fraction(698), Fraction(15)),
            ),
            prior_unique_count=8,
            min_required_samples=20,
        ),
        replace(
            b5,
            now=Fraction(700),
            interval_start=Fraction(699),
            events=(_mk_t2_ev(854, Fraction(699), Fraction(15)),),
            prior_unique_count=19,
            min_required_samples=20,
        ),
    ]
    assert check_terminal_release(
        gap588_chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=False,
    ) == (True, ())
    ok_gap, fails_gap = check_settlement_evidence(gap588_chain, min_block_samples=2, max_gap_s=5)
    assert ok_gap is False
    assert any("block1_gap_exceeded" in f for f in fails_gap)
    assert any("block2_gap_exceeded" in f for f in fails_gap)
    if use_lean:
        assert (
            verify_settlement_evidence_in_lean(
                gap588_chain, min_block_samples=2, max_gap_s=5, expected=False
            ).passed
            is True
        )
        assert (
            verify_terminal_release_in_lean(
                gap588_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                require_settlement_evidence=True,
                settle_min_block_samples=2,
                settle_max_gap_s=5.0,
                expected=False,
            ).passed
            is True
        )

    # --- 4. Negative: block-mean drift `10 mK > 5 mK` & short `< 120 s` settle duration ---
    drift_chain = [
        s0,
        s1,
        s2,
        s3_ok,
        replace(
            s4_ok,
            events=(
                _mk_t2_ev(863, Fraction(110), Fraction(15010, 1000)),
                _mk_t2_ev(864, Fraction(125), Fraction(15010, 1000)),
                _mk_t2_ev(865, Fraction(140), Fraction(15010, 1000)),
                _mk_t2_ev(866, Fraction(155), Fraction(15010, 1000)),
                _mk_t2_ev(867, Fraction(170), Fraction(15)),
                _mk_t2_ev(868, Fraction(185), Fraction(15)),
                _mk_t2_ev(869, Fraction(200), Fraction(15)),
            ),
        ),
        replace(s5_ok, events=(_mk_t2_ev(870, Fraction(215), Fraction(15)),)),
    ]
    ok_drift, fails_drift = check_settlement_evidence(drift_chain, min_block_samples=4, max_gap_s=20)
    assert ok_drift is False
    assert any("block_mean_drift_exceeded" in f for f in fails_drift)
    if use_lean:
        assert (
            verify_settlement_evidence_in_lean(
                drift_chain, min_block_samples=4, max_gap_s=20, expected=False
            ).passed
            is True
        )

    # Short 13 s zero-load dwell (`base` has t_off=22 -> t_end=35, dur=13 s < 120 s)
    ok_short, fails_short = check_settlement_evidence(base, min_block_samples=1, max_gap_s=20)
    assert ok_short is False
    assert any("insufficient_zero_load_duration" in f for f in fails_short)

    # --- 5. CLI `--require-settlement-evidence` passes on settled_chain and rejects gap588_chain ---
    good_json = tmp_path / "settled_good.json"
    good_out = tmp_path / "settled_good_report.json"
    good_json.write_text(
        json.dumps(
            {"certificates": [c.to_dict() for c in sealed_ok], "publication": pub_ok}, indent=2
        ),
        encoding="utf-8",
    )
    assert (
        certify_cli_main(
            [
                "--trace",
                str(good_json),
                "--out",
                str(good_out),
                "--require-terminal-release",
                "--require-replay-verified",
                "--require-settlement-evidence",
                "--t-cold-max-k",
                "20",
                "--t-warm-min-k",
                "200",
                "--max-allowed-temp-gap-k",
                "30",
                "--settle-min-block-samples",
                "4",
                "--settle-max-gap-s",
                "20",
            ]
        )
        == 0
    )

    sealed_gap, pub_gap = seal_publication_bundle(gap588_chain, base_pub)
    bad_json = tmp_path / "settled_gap588.json"
    bad_out = tmp_path / "settled_gap588_report.json"
    bad_json.write_text(
        json.dumps(
            {"certificates": [c.to_dict() for c in sealed_gap], "publication": pub_gap}, indent=2
        ),
        encoding="utf-8",
    )
    assert (
        certify_cli_main(
            [
                "--trace",
                str(bad_json),
                "--out",
                str(bad_out),
                "--require-terminal-release",
                "--require-replay-verified",
                "--require-settlement-evidence",
                "--t-cold-max-k",
                "20",
                "--t-warm-min-k",
                "200",
                "--max-allowed-temp-gap-k",
                "30",
                "--settle-min-block-samples",
                "2",
                "--settle-max-gap-s",
                "5",
            ]
        )
        == 1
    )


# ---------------------------------------------------------------------------
# 11. Stage 3 Hardening: `splice43.py` seams/dupID, compositional assembly & phase-gated stops
# ---------------------------------------------------------------------------


def _shift_cert_time(cert: StepCertificate, delta_s: Fraction) -> StepCertificate:
    return replace(
        cert,
        now=cert.now + delta_s,
        interval_start=cert.interval_start + delta_s,
        events=tuple(
            replace(
                ev,
                sample_time_s=ev.sample_time_s + delta_s,
                available_time_s=ev.available_time_s + delta_s,
            )
            for ev in cert.events
        ),
        bad_events=tuple(
            replace(
                ev,
                sample_time_s=ev.sample_time_s + delta_s,
                available_time_s=ev.available_time_s + delta_s,
            )
            for ev in cert.bad_events
        ),
    )


def test_stage3_splice43_chunk_assembly_and_phase_gated_stops_python_and_lean() -> None:
    """Stage 3 M5 hardening regressions (`splice43.py` + Astra Consultation #6 & #6B):
    1. Exact interval-seam continuity (`gap600` & `overlap1` rejected in full chain, chunked
       continuation, `check_chunk_assembly`, AND Lean 4 `decide +kernel`);
    2. Exact cross-chunk duplicate ID rejection (`dupID` `T2#501` rejected on `right`, in 3-chunk
       cumulative chaining, AND in `check_chunk_assembly`, while legitimate late-arriving lower
       unseen conversion IDs are ACCEPTED!);
    3. Interval stretching (`dt = 603 > max_step_dt = 5`) rejected in Python & Lean;
    4. Phase-gated terminal stop semantics (Astra #6 §4): early `target_sd` allows `continue`
       during active descent, `diminishing_returns` is forbidden during `PRE_ENGAGE..BASE_SETTLED`,
       and verified `BASE_SETTLED -> RUN_COMPLETE` with `target_sd` unmet separates
       `descent_completion_ok=True` from `target_sd_attained=False` (`completed_target_unmet`)
       in both Python and Lean!
    """
    use_lean = _has_lean_mathlib()
    base = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    s0, s1, s2, b3, b4, b5 = base

    # Build settled 6-phase chain (`t_off=100, t_end=220, L=60`)
    s3 = replace(
        b3,
        now=Fraction(100),
        interval_start=Fraction(18),
        events=(
            _mk_t2_ev(801, Fraction(40), Fraction(60)),
            _mk_t2_ev(802, Fraction(80), Fraction(35)),
        ),
        prior_unique_count=6,
        min_required_samples=16,
    )
    s4 = replace(
        b4,
        now=Fraction(210),
        interval_start=Fraction(100),
        events=(
            _mk_t2_ev(803, Fraction(110), Fraction(15)),
            _mk_t2_ev(804, Fraction(125), Fraction(15001, 1000)),
            _mk_t2_ev(805, Fraction(140), Fraction(14999, 1000)),
            _mk_t2_ev(806, Fraction(155), Fraction(15)),
            _mk_t2_ev(807, Fraction(170), Fraction(15)),
            _mk_t2_ev(808, Fraction(185), Fraction(14998, 1000)),
            _mk_t2_ev(809, Fraction(200), Fraction(15)),
            *tuple(
                ev
                for cid, ts in (
                    (903, Fraction(110)),
                    (904, Fraction(125)),
                    (905, Fraction(140)),
                    (906, Fraction(155)),
                    (907, Fraction(170)),
                    (908, Fraction(185)),
                    (909, Fraction(200)),
                )
                for ev in (_mk_power_ev("P_a", cid, ts), _mk_power_ev("P_b", cid, ts))
            ),
        ),
        prior_unique_count=8,
        min_required_samples=16,
    )
    s5 = replace(
        b5,
        now=Fraction(220),
        interval_start=Fraction(210),
        events=(
            _mk_t2_ev(810, Fraction(215), Fraction(14998, 1000)),
            _mk_power_ev("P_a", 910, Fraction(215)),
            _mk_power_ev("P_b", 910, Fraction(215)),
        ),
        prior_unique_count=29,
        min_required_samples=16,
    )
    settled = [s0, s1, s2, s3, s4, s5]
    base_pub = {
        "t_grid_k": [4.5, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, 80.0, 120.0, 170.0, 220.0, 280.0],
        "q2_mean_w": [1.2 + 0.5 * i for i in range(13)],
        "q2_sd_w": [0.08] * 13,
        "visited_mask": [True] * 13,
        "recovered_mask": [True] * 13,
        "replay_verified": True,
        "replay_max_mean_diff_w": 1e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0004,
    }

    # --- 1. `splice43.py`: control passes; gap600 & overlap1 rejected in Python AND Lean ---
    gap600 = [*settled[:2], *[_shift_cert_time(c, Fraction(600)) for c in settled[2:]]]
    overlap1 = [*settled[:2], *[_shift_cert_time(c, Fraction(-1)) for c in settled[2:]]]
    dup_id = [
        *settled[:2],
        replace(
            settled[2],
            events=(
                replace(settled[2].events[0], conversion_id=settled[0].events[0].conversion_id),
                *settled[2].events[1:],
            ),
        ),
        *settled[3:],
    ]

    left_ok = audit_certificates(settled[:2])
    assert left_ok.passed is True and left_ok.prior_chain_witness is not None
    right_ok = audit_certificates(settled[2:], prior_chain_witness=left_ok.prior_chain_witness)
    assert right_ok.passed is True
    assert right_ok.prior_chain_witness is not None
    assert right_ok.prior_chain_witness.total_steps == 6

    for attack_name, attack_chain, expected_tag in (
        ("gap600", gap600, "interval_gap"),
        ("overlap1", overlap1, "interval_overlap"),
    ):
        ok_ch, fails_ch = check_trace_chain(attack_chain)
        assert ok_ch is False, f"{attack_name} must fail check_trace_chain"
        assert any(expected_tag in f for f in fails_ch), f"{attack_name}: {fails_ch}"

        right_bad = audit_certificates(
            attack_chain[2:], prior_chain_witness=left_ok.prior_chain_witness
        )
        assert right_bad.passed is False, f"{attack_name} must fail chunk continuation"
        assert any(expected_tag in f for f in right_bad.chain_failures)

        asm_bad = assemble_chunked_certificates(
            [attack_chain[:2], attack_chain[2:]],
            require_terminal_release=True,
            require_settlement_evidence=True,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
            settle_min_block_samples=4,
            settle_max_gap_s=20.0,
            publication=seal_publication_bundle(attack_chain, base_pub)[1],
            require_replay_verified=True,
            run_lean=False,
        )
        assert asm_bad.passed is False and asm_bad.assembly_ok is False
        if use_lean:
            assert (
                verify_terminal_release_in_lean(
                    attack_chain,
                    t_cold_max_k=20.0,
                    t_warm_min_k=200.0,
                    max_allowed_temp_gap_k=30.0,
                    require_settlement_evidence=True,
                    settle_min_block_samples=4,
                    settle_max_gap_s=20.0,
                    expected=False,
                ).passed
                is True
            )

    # --- 2. `dupID` (`T2#501`) rejected on `right`, 3-chunk chaining, AND `check_chunk_assembly` ---
    right_dup = audit_certificates(dup_id[2:], prior_chain_witness=left_ok.prior_chain_witness)
    assert right_dup.passed is False
    assert any("cross_chunk_duplicate_id:T2#501" in f for f in right_dup.chain_failures)

    # 3-chunk cumulative witness chaining (Astra #6B): dup from chunk 0 caught in chunk 2!
    c0_rep = audit_certificates(settled[:2])
    c1_rep = audit_certificates(settled[2:4], prior_chain_witness=c0_rep.prior_chain_witness)
    assert c1_rep.passed is True and c1_rep.prior_chain_witness is not None
    assert c1_rep.prior_chain_witness.total_steps == 4
    c2_dup = [
        replace(
            settled[4],
            events=(
                replace(settled[4].events[0], conversion_id=settled[0].events[0].conversion_id),
                *settled[4].events[1:],
            ),
        ),
        settled[5],
    ]
    c2_dup_rep = audit_certificates(c2_dup, prior_chain_witness=c1_rep.prior_chain_witness)
    assert c2_dup_rep.passed is False
    assert any("cross_chunk_duplicate_id:T2#501" in f for f in c2_dup_rep.chain_failures)

    # Legitimate late-arriving lower unseen conversion_id (`T2#499` < `504`, never seen!) ACCEPTED!
    late_unseen_s2 = replace(
        settled[2],
        events=(replace(settled[2].events[0], conversion_id=499), *settled[2].events[1:]),
    )
    right_late = audit_certificates(
        [late_unseen_s2, *settled[3:]], prior_chain_witness=left_ok.prior_chain_witness
    )
    assert right_late.passed is True, f"late unseen ID rejected: {right_late.chain_failures}"

    # Compositional assembly passes on valid 2-chunk split in BOTH Python & Lean, rejects dupID
    sealed_ok, pub_ok = seal_publication_bundle(settled, base_pub)
    asm_ok = assemble_chunked_certificates(
        [sealed_ok[:2], sealed_ok[2:]],
        require_terminal_release=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
        publication=pub_ok,
        require_replay_verified=True,
        run_lean=use_lean,
    )
    assert asm_ok.passed is True
    assert asm_ok.assembly_ok is True
    assert asm_ok.global_report is not None and asm_ok.global_report.passed is True
    if use_lean:
        assert asm_ok.lean_assembly_passed is True
        dup_sums = [summarize_chunk(dup_id[:2]), summarize_chunk(dup_id[2:])]
        assert (
            check_chunk_assembly(
                dup_sums,
                require_nominal_descent=True,
                require_settlement_evidence=True,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                settle_min_block_samples=4,
                settle_max_gap_s=20.0,
            )[0]
            is False
        )
        assert (
            verify_chunk_assembly_in_lean(
                dup_sums,
                require_nominal_descent=True,
                require_settlement_evidence=True,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                settle_min_block_samples=4,
                settle_max_gap_s=20.0,
                expected=False,
            ).passed
            is True
        )

    # --- 3. Interval stretch (`now - interval_start = 603 > max_step_dt = 5`) rejected ---
    stretched = replace(s2, interval_start=Fraction(15), now=Fraction(618), max_step_dt=Fraction(5))
    st_res = check_step_certificate(stretched)
    assert st_res.passed is False
    assert any("step_duration_exceeds_max_step_dt" in f for f in st_res.failures)
    if use_lean:
        assert verify_certificates_in_lean([stretched], expected=[False]).passed is True

    # --- 4. Phase-gated terminal stop semantics (Astra #6 §4) ---
    # 4a: Early target attainment during ACTIVE_CONTINUOUS_HEATING still allows `continue`
    active_early = replace(
        s1,
        coverage=Fraction(1),
        max_sd=Fraction(1, 10),
        calibrated=True,
        min_required_samples=1,
        claimed_stop="continue",
    )
    assert check_step_certificate(active_early).passed is True

    # 4b: `diminishing_returns` during ACTIVE_CONTINUOUS_HEATING is forbidden even with allow=True
    active_bad_dim = replace(
        s1,
        allow_diminishing_stop=True,
        best_marginal_gain=Fraction(0),
        gain_threshold=Fraction(1, 20),
        claimed_stop="diminishing_returns",
    )
    assert check_step_certificate(active_bad_dim).passed is False

    # 4c: Verified BASE_SETTLED -> RUN_COMPLETE with target_sd unmet (`completed_target_unmet`)
    s5_unmet = replace(
        s5,
        max_sd=Fraction(1, 4),
        target_sd=Fraction(3, 20),
        allow_diminishing_stop=False,
        claimed_stop="diminishing_returns",
    )
    unmet_chain = [s0, active_early, s2, s3, s4, s5_unmet]
    assert check_physical_descent_completion(
        unmet_chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=True,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
    ) == (True, ())
    assert (
        check_terminal_release(
            unmet_chain,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
            require_settlement_evidence=True,
            settle_min_block_samples=4,
            settle_max_gap_s=20.0,
        )[0]
        is False
    )

    unmet_pub = {**base_pub, "q2_sd_w": [0.25] * 13}
    sealed_unmet, pub_unmet = seal_publication_bundle(unmet_chain, unmet_pub)
    # Strict target-release audit separates descent_completion_ok=True from target_sd_attained=False
    rep_strict = audit_certificates(
        sealed_unmet,
        require_terminal_release=True,
        require_target_sd_attained=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
        publication=pub_unmet,
        require_replay_verified=True,
        run_lean=False,
    )
    assert rep_strict.passed is False
    assert rep_strict.experiment_execution_ok is True
    assert rep_strict.descent_completion_ok is True
    assert rep_strict.target_sd_attained is False
    assert rep_strict.terminal_classification == "completed_target_unmet"
    assert rep_strict.terminal_release_ok is False

    # Physical-completion-only audit (`require_target_sd_attained=False`) passes BOTH Python & Lean!
    rep_phys = audit_certificates(
        sealed_unmet,
        require_terminal_release=True,
        require_target_sd_attained=False,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
        publication=pub_unmet,
        require_replay_verified=True,
        run_lean=use_lean,
    )
    assert rep_phys.passed is True
    assert rep_phys.descent_completion_ok is True
    assert rep_phys.target_sd_attained is False
    assert rep_phys.terminal_classification == "completed_target_unmet"
    if use_lean:
        assert rep_phys.lean_passed is True
        assert (
            verify_physical_descent_completion_in_lean(
                unmet_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                require_settlement_evidence=True,
                settle_min_block_samples=4,
                settle_max_gap_s=20.0,
                expected=True,
            ).passed
            is True
        )


def test_replay54_missing_costs_and_power_fail_closed() -> None:
    """Regression for `replay54.py` Case (b): deleting `cost_lo`/`cost_hi`/`objective_j`,
    half-interval costs, non-finite costs, empty `menu_id`, or missing `executed_power_w`/`power_w`
    from `evaluated_candidates` MUST fail closed with `ValueError` (zero silent zero-fill!).
    """
    common_kw = {
        "chosen_mode_id": "nominal_smooth",
        "chosen_power_w": 0.05,
        "p_env_w": 38.0,
        "p_prev_w": 0.0,
        "slew_up_w": 0.5,
        "slew_down_w": 0.5,
        "p_no_rev_w": 10.0,
    }
    valid_cands = [
        {
            "menu_id": "nominal_smooth",
            "executed_power_w": 0.05,
            "objective_j": 12.0,
            "cost_lo": 11.9,
            "cost_hi": 12.1,
        },
        {
            "menu_id": "fast_smooth",
            "executed_power_w": 0.05,
            "objective_j": 14.0,
            "cost_lo": 13.9,
            "cost_hi": 14.1,
        },
    ]
    # Baseline valid explicit interval & valid objective_j-only symmetric interval both pass
    mc_full = build_menu_certificate_from_decision_record(
        {"evaluated_candidates": valid_cands}, **common_kw
    )
    assert mc_full is not None and len(mc_full.options) == 2

    obj_only_cands = [
        {"menu_id": "nominal_smooth", "executed_power_w": 0.05, "objective_j": 12.0},
        {"menu_id": "fast_smooth", "power_w": 0.05, "objective_j": 14.0},
    ]
    mc_obj = build_menu_certificate_from_decision_record(
        {"evaluated_candidates": obj_only_cands}, **common_kw
    )
    assert mc_obj is not None
    assert mc_obj.options[0].cost_lo == Fraction(12, 1)
    assert mc_obj.options[0].cost_hi == Fraction(12, 1)
    assert mc_obj.options[1].cost_lo == Fraction(14, 1)
    assert mc_obj.options[1].cost_hi == Fraction(14, 1)

    # 1. `replay54.py` Case (b): deleting cost_lo, cost_hi, AND objective_j -> ValueError
    missing_costs = [
        {"menu_id": "nominal_smooth", "executed_power_w": 0.05},
        {"menu_id": "fast_smooth", "executed_power_w": 0.05},
    ]
    with pytest.raises(ValueError, match="missing_or_incomplete_menu_candidate_costs"):
        build_menu_certificate_from_decision_record(
            {"evaluated_candidates": missing_costs}, **common_kw
        )

    # 2. Only one half of (cost_lo, cost_hi) present -> ValueError
    half_cost = [
        {"menu_id": "nominal_smooth", "executed_power_w": 0.05, "cost_lo": 11.9, "objective_j": 12.0},
        valid_cands[1],
    ]
    with pytest.raises(ValueError, match="missing_or_incomplete_menu_candidate_costs"):
        build_menu_certificate_from_decision_record(
            {"evaluated_candidates": half_cost}, **common_kw
        )

    # 3. None / NaN / inverted cost interval -> ValueError
    for bad_cost_entry in (
        {"menu_id": "nominal_smooth", "executed_power_w": 0.05, "cost_lo": None, "cost_hi": 12.1},
        {"menu_id": "nominal_smooth", "executed_power_w": 0.05, "objective_j": float("nan")},
        {"menu_id": "nominal_smooth", "executed_power_w": 0.05, "cost_lo": 13.0, "cost_hi": 12.0},
    ):
        with pytest.raises(ValueError, match="missing_or_incomplete_menu_candidate_costs"):
            build_menu_certificate_from_decision_record(
                {"evaluated_candidates": [bad_cost_entry, valid_cands[1]]}, **common_kw
            )

    # 4. Missing or None / NaN executed_power_w & power_w (even if target_power_w is set!) -> ValueError
    for bad_power_entry in (
        {"menu_id": "nominal_smooth", "target_power_w": 5.0, "cost_lo": 11.9, "cost_hi": 12.1},
        {"menu_id": "nominal_smooth", "executed_power_w": None, "cost_lo": 11.9, "cost_hi": 12.1},
        {"menu_id": "nominal_smooth", "power_w": float("inf"), "cost_lo": 11.9, "cost_hi": 12.1},
    ):
        with pytest.raises(ValueError, match="missing_or_invalid_menu_candidate_power"):
            build_menu_certificate_from_decision_record(
                {"evaluated_candidates": [bad_power_entry, valid_cands[1]]}, **common_kw
            )

    # 5. Missing or empty menu_id -> ValueError
    with pytest.raises(ValueError, match="missing_or_empty_menu_candidate_id"):
        build_menu_certificate_from_decision_record(
            {
                "evaluated_candidates": [
                    {"menu_id": "   ", "executed_power_w": 0.05, "cost_lo": 11.9, "cost_hi": 12.1}
                ]
            },
            **common_kw,
        )


def test_next63_chosen_id_and_shadow_aliases_fail_closed_and_preserve_tie() -> None:
    """§5A regression (`next63.py` + `field_source_audit.md`):
    1. Positive control (Python + Lean `decide +kernel`): genuine tick-34 equal-power overlapping-cost
       tie (`nominal_smooth` vs `fast_smooth` at 0.05 W) with consistent `action.menu_id == dr["menu_id"]`
       PASSES both Python `check_trace_chain` and Lean 4 `verify_trace_chain_in_lean`, preserving
       overlapping cost intervals (`len(possible_winners) >= 2`).
    2. Negative regressions (fail-closed `ValueError` BEFORE building any certificate):
       - `next63` case (a): `dr["menu_id"] = "fast_smooth"` (both REPLAN and HOLD);
       - `next63` case (b): `dr["chosen_mode_id"] = "fast_smooth"` + all other chosen-ID aliases;
       - forged `tie_break_rule`, conflicting `chosen_power_w`, candidate `mode_id` alias conflict,
         duplicate candidate `mode_id`, injected `cost_tol`, and `window_duration_s`/action conflicts.
    """
    from copy import deepcopy

    from formal.adaptive_oed.windows import WindowPhysicsConfig

    use_lean = _has_lean_mathlib()
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=25.0, t_init_k=140.0, target_sd_w=0.25)
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    planner.reset(cfg)
    plant = CoupledCryoPlant()
    state = plant.reset(make_benchmark_scenarios()[0], cfg)
    ledger = ObservationLedger()

    inputs: list[dict[str, object]] = []
    recs: list[dict[str, object]] = []
    for tick in range(125):
        raw_events = plant.observe()
        accepted = ledger.ingest(raw_events, state.now_s)
        action = planner.step(state, accepted, ledger)
        rec = deepcopy(planner.last_decision_record)
        assert rec is not None
        e_before = snapshot_plant_energy(plant)
        nxt = plant.advance(action.power_w, dt_s=cfg.dt_control_s, actuator_mode=action.actuator_mode)
        e_after = snapshot_plant_energy(plant)
        inputs.append(
            {
                "state_before": state,
                "applied_state": nxt,
                "action": action,
                "belief": planner.belief(),
                "accepted_events": accepted,
                "dt_s": cfg.dt_control_s,
                "energy_before": e_before,
                "energy_after": e_after,
                "c_virt_j_per_k": 18.0,
            }
        )
        recs.append(rec)
        state = nxt
        if (
            str(rec.get("decision_kind", "")).lower() == "replan"
            and action.power_w > 0.0
            and len(rec.get("evaluated_candidates", ())) > 1
            and tick > 10
        ):
            break

    last_rec = recs[-1]
    last_inp = inputs[-1]
    last_act = last_inp["action"]
    assert isinstance(last_act, ControlAction)
    alt_id = next(
        c["menu_id"] for c in last_rec["evaluated_candidates"] if c["menu_id"] != last_act.menu_id
    )

    # --- 1. Positive control: consistent genuine equal-power overlapping-cost tie PASSES Python + Lean ---
    custom_phys = WindowPhysicsConfig(quantum_s=cfg.ls218_poll_interval_s)
    collector = TraceCertificateCollector(
        cfg,
        min_required_samples=10,
        allow_diminishing_stop=False,
        window_physics=custom_phys,
    )
    for kw, rec in zip(inputs, recs, strict=True):
        cert = collector.record_step(**kw, decision_record=rec)
    certs = list(collector.certificates)
    assert cert.menu_cert is not None
    assert cert.menu_cert.chosen_mode_id == last_act.menu_id
    assert len(cert.menu_cert.possible_winners) >= 2, (
        "positive control must preserve genuine equal-power overlapping-cost tie"
    )
    ok_chain, chain_fails = check_trace_chain(certs)
    assert ok_chain is True, f"positive control chain failed: {chain_fails}"
    if use_lean:
        lean_res = verify_trace_chain_in_lean(certs, require_fresh_start=True, expected=True)
        assert lean_res.passed is True, lean_res.stderr

    # Helper calling build_step_certificate on the tick-34 REPLAN step with a mutated decision_record
    def _build_replan(mut_rec: dict[str, object]) -> StepCertificate:
        return build_step_certificate(
            state=last_inp["state_before"],
            config=cfg,
            action=last_act,
            belief=last_inp["belief"],
            events=last_inp["accepted_events"],
            dt_s=cfg.dt_control_s,
            applied_state=last_inp["applied_state"],
            decision_record=mut_rec,
            window_physics=custom_phys,
        )

    # --- 2a. `next63` case (a): dr["menu_id"] mutated to alt_id -> fail closed (REPLAN & HOLD!) ---
    bad_a = deepcopy(last_rec)
    bad_a["menu_id"] = alt_id
    with pytest.raises(ValueError, match="conflicting_chosen_mode_id_aliases"):
        _build_replan(bad_a)

    # Also verify non-REPLAN HOLD step rejects conflicting dr["menu_id"] even when menu_cert is NOT built
    hold_idx = next(
        idx for idx, r in enumerate(recs) if str(r.get("decision_kind", "")).lower() == "hold"
    )
    bad_hold = deepcopy(recs[hold_idx])
    bad_hold["menu_id"] = "forged_hold_menu_id"
    with pytest.raises(ValueError, match="conflicting_chosen_mode_id_aliases"):
        build_step_certificate(
            state=inputs[hold_idx]["state_before"],
            config=cfg,
            action=inputs[hold_idx]["action"],
            belief=inputs[hold_idx]["belief"],
            events=inputs[hold_idx]["accepted_events"],
            dt_s=cfg.dt_control_s,
            applied_state=inputs[hold_idx]["applied_state"],
            decision_record=bad_hold,
        )

    # --- 2b. `next63` case (b): ALL chosen-ID shadow aliases conflict / blank / non-string ---
    for alias_key in (
        "chosen_mode_id",
        "chosen_menu_id",
        "selected_mode_id",
        "selected_menu_id",
    ):
        for bad_val in (alt_id, "", 123):
            bad_b = deepcopy(last_rec)
            bad_b[alias_key] = bad_val
            with pytest.raises(ValueError, match="conflicting_chosen_mode_id_aliases"):
                _build_replan(bad_b)

    # --- 2c. Forged `tie_break_rule` ---
    bad_tie = deepcopy(last_rec)
    bad_tie["tie_break_rule"] = "forged_adversarial_tie_break"
    with pytest.raises(ValueError, match="unexpected_tie_break_rule"):
        _build_replan(bad_tie)

    # --- 2d. Conflicting `chosen_power_w` ---
    bad_cp = deepcopy(last_rec)
    bad_cp["chosen_power_w"] = float(last_act.power_w) + 0.01
    with pytest.raises(ValueError, match="conflicting_chosen_power_w"):
        _build_replan(bad_cp)

    # --- 2e. Candidate `mode_id` alias conflict ---
    bad_cmid = deepcopy(last_rec)
    cands_cmid = [dict(c) for c in bad_cmid["evaluated_candidates"]]
    cands_cmid[0]["mode_id"] = "shadow_alias_mode"
    bad_cmid["evaluated_candidates"] = cands_cmid
    with pytest.raises(ValueError, match="conflicting_candidate_mode_id_alias"):
        _build_replan(bad_cmid)

    # --- 2f. Duplicate candidate `mode_id` ---
    bad_dup = deepcopy(last_rec)
    cands_dup = [dict(c) for c in bad_dup["evaluated_candidates"]]
    cands_dup[1]["menu_id"] = cands_dup[0]["menu_id"]
    bad_dup["evaluated_candidates"] = cands_dup
    with pytest.raises(ValueError, match="duplicate_candidate_mode_id"):
        _build_replan(bad_dup)

    # --- 2g. Injected `cost_tol` shadow key (top-level AND candidate-level) ---
    bad_tol_top = deepcopy(last_rec)
    bad_tol_top["cost_tol"] = 1000.0
    with pytest.raises(ValueError, match="unexpected_cost_tol_shadow_key"):
        _build_replan(bad_tol_top)

    bad_tol_cand = deepcopy(last_rec)
    cands_tol = [dict(c) for c in bad_tol_cand["evaluated_candidates"]]
    cands_tol[0]["cost_tol"] = 1000.0
    bad_tol_cand["evaluated_candidates"] = cands_tol
    with pytest.raises(ValueError, match="unexpected_cost_tol_shadow_key"):
        _build_replan(bad_tol_cand)

    # --- 2h. `window_duration_s`, `window_status`, `actuator_mode`, `lifecycle_phase`, `fallback_used` conflicts ---
    bad_wd = deepcopy(last_rec)
    bad_wd["window_duration_s"] = float(last_rec["window_duration_s"]) + 10.0
    with pytest.raises(ValueError, match="conflicting_decision_record_window_duration_s"):
        _build_replan(bad_wd)

    bad_ws = deepcopy(last_rec)
    bad_ws["window_status"] = "unresolved"
    with pytest.raises(ValueError, match="conflicting_decision_record_window_status"):
        _build_replan(bad_ws)

    bad_am = deepcopy(last_rec)
    bad_am["actuator_mode"] = "TRIP"
    with pytest.raises(ValueError, match="conflicting_decision_record_actuator_mode"):
        _build_replan(bad_am)

    bad_lp = deepcopy(last_rec)
    bad_lp["lifecycle_phase"] = "RUN_COMPLETE"
    with pytest.raises(ValueError, match="conflicting_decision_record_lifecycle_phase"):
        _build_replan(bad_lp)

    bad_fb = deepcopy(last_rec)
    bad_fb["fallback_used"] = not bool(last_act.fallback_used)
    with pytest.raises(ValueError, match="conflicting_decision_record_fallback_used"):
        _build_replan(bad_fb)


# ---------------------------------------------------------------------------
# 16. Lean <-> Python Seam S1, S3 (T2 > 0), and S4 (mid-run TRIP => incomplete)
# ---------------------------------------------------------------------------


def test_seam_s1_s3_s4_settlement_witness_negative_t2_and_midrun_trip_python_and_lean() -> None:
    """Close Lean <-> Python seam gaps S1 (`check_settle84`), S3 (`T2 > 0`), and S4 (`TRIP => incomplete`)."""
    use_lean = _has_lean_mathlib()

    # ------------------------------------------------------------------
    # Part A (Seam S3): T2 = -5.0 K rejected in BOTH Python and Lean
    # ------------------------------------------------------------------
    base = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    s3_neg = replace(
        base[3],
        now=Fraction(100, 1),
        interval_start=Fraction(18, 1),
        events=(
            _mk_t2_ev(851, Fraction(40, 1), Fraction(60, 1)),
            _mk_t2_ev(852, Fraction(80, 1), Fraction(20, 1)),
        ),
        prior_unique_count=6,
        min_required_samples=16,
    )
    s4_neg = replace(
        base[4],
        now=Fraction(210, 1),
        interval_start=Fraction(100, 1),
        events=(
            _mk_t2_ev(853, Fraction(110, 1), Fraction(-5, 1)),
            _mk_t2_ev(854, Fraction(125, 1), Fraction(-5, 1)),
            _mk_t2_ev(855, Fraction(140, 1), Fraction(-5, 1)),
            _mk_t2_ev(856, Fraction(155, 1), Fraction(-5, 1)),
            _mk_t2_ev(857, Fraction(170, 1), Fraction(-5, 1)),
            _mk_t2_ev(858, Fraction(185, 1), Fraction(-5, 1)),
            _mk_t2_ev(859, Fraction(200, 1), Fraction(-5, 1)),
        ),
        prior_unique_count=8,
        min_required_samples=16,
    )
    s5_neg = replace(
        base[5],
        now=Fraction(220, 1),
        interval_start=Fraction(210, 1),
        events=(_mk_t2_ev(860, Fraction(215, 1), Fraction(-5, 1)),),
        prior_unique_count=15,
        min_required_samples=16,
    )
    neg_chain = [base[0], base[1], base[2], s3_neg, s4_neg, s5_neg]

    ok_settle_neg, fails_settle_neg = check_settlement_evidence(
        neg_chain, min_block_samples=4, max_gap_s=20, drift_tol_k=Fraction(1, 200)
    )
    assert ok_settle_neg is False
    assert "settlement.block1_nonpositive_t2" in fails_settle_neg
    assert "settlement.block2_nonpositive_t2" in fails_settle_neg

    ok_sup_neg, fails_sup_neg = has_cold_warm_and_interior_t2_support(
        neg_chain, t_cold_max_k=20.0, t_warm_min_k=200.0, max_allowed_temp_gap_k=30.0
    )
    assert ok_sup_neg is False
    assert "release.nonpositive_t2_sample" in fails_sup_neg

    ok_cool_neg, fails_cool_neg = has_cooling_direction(
        neg_chain, t_cold_max_k=20.0, t_warm_min_k=200.0, cooling_noise_tol_k=1.0
    )
    assert ok_cool_neg is False
    assert "cooling.nonpositive_t2_sample" in fails_cool_neg

    ok_rel_neg_se, _ = check_terminal_release(
        neg_chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=True,
        settle_min_block_samples=4,
        settle_max_gap_s=20,
        settle_drift_tol_k=Fraction(1, 200),
    )
    assert ok_rel_neg_se is False
    ok_rel_neg_no_se, _ = check_terminal_release(
        neg_chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=False,
    )
    assert ok_rel_neg_no_se is False

    if use_lean:
        assert (
            verify_settlement_evidence_in_lean(
                neg_chain,
                min_block_samples=4,
                max_gap_s=20,
                drift_tol_k=Fraction(1, 200),
                expected=False,
            ).passed
            is True
        )
        assert (
            verify_terminal_release_in_lean(
                neg_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                require_settlement_evidence=True,
                settle_min_block_samples=4,
                settle_max_gap_s=20,
                settle_drift_tol_k=Fraction(1, 200),
                expected=False,
            ).passed
            is True
        )
        assert (
            verify_terminal_release_in_lean(
                neg_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                require_settlement_evidence=False,
                expected=False,
            ).passed
            is True
        )

    # ------------------------------------------------------------------
    # Part B (Seam S1): All 5 check_settle84 corruptions yield settlement_verified=False
    # ------------------------------------------------------------------
    cfg = PlantConfig()
    plant_sw = CoupledCryoPlant(make_benchmark_scenarios()[0], cfg)
    est_sw = SequentialBayesianEstimator(cfg)
    st_sw = plant_sw.state()
    ev_sw = plant_sw.observe()
    bel_sw = est_sw.snapshot()

    valid_sw = SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=3.25,
        t_min_initial_sd_k=0.002,
        t_raw_min_k=3.24,
        block_drift_k=0.001,
        block_drift_upper_95_k=0.003,
        env_displacement_upper_k=0.002,
        zero_load_duration_s=130.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        t1_at_settle_k=40.0,
        t_screen_at_settle_k=65.0,
    )
    assert is_valid_settlement_witness(valid_sw, config=cfg) is True

    def _cert_for_witness(sw_obj: SettlementWitness) -> StepCertificate:
        act = ControlAction(
            power_w=0.0,
            mode="stop",
            reason="run_complete",
            menu_id="run_complete",
            actuator_mode="TRACK",
            lifecycle_phase="RUN_COMPLETE",
            settlement_witness=sw_obj,
        )
        return build_step_certificate(
            state=st_sw,
            config=cfg,
            action=act,
            belief=bel_sw,
            events=ev_sw,
            frozen_before_post_heat=True,
        )

    assert _cert_for_witness(valid_sw).settlement_verified is True

    corrupted_witnesses: list[tuple[str, SettlementWitness]] = [
        ("status_unresolved", replace(valid_sw, status="unresolved_settlement")),
        ("zero_load_duration_0", replace(valid_sw, zero_load_duration_s=0.0)),
        ("zero_load_duration_119", replace(valid_sw, zero_load_duration_s=119.0)),
        ("env_displacement_0.3", replace(valid_sw, env_displacement_upper_k=0.3)),
        ("env_displacement_none", replace(valid_sw, env_displacement_upper_k=None)),
        ("env_displacement_neg", replace(valid_sw, env_displacement_upper_k=-0.001)),
        ("block_drift_u95_0.3", replace(valid_sw, block_drift_upper_95_k=0.3)),
        ("block_drift_gt_u95", replace(valid_sw, block_drift_k=0.004, block_drift_upper_95_k=0.002)),
        ("t_min_initial_neg5", replace(valid_sw, t_min_initial_k=-5.0)),
        ("t_min_initial_1.5", replace(valid_sw, t_min_initial_k=1.5)),
        ("t_min_initial_nan", replace(valid_sw, t_min_initial_k=float("nan"))),
        ("t_min_sd_zero", replace(valid_sw, t_min_initial_sd_k=0.0)),
        ("branch_a_unconfirmed", replace(valid_sw, branch_a_off_confirmed=False)),
        ("branch_b_unconfirmed", replace(valid_sw, branch_b_off_confirmed=False)),
        ("missing_t1", replace(valid_sw, t1_at_settle_k=None)),
        ("nonpositive_t_screen", replace(valid_sw, t_screen_at_settle_k=0.0)),
    ]
    for label, bad_sw in corrupted_witnesses:
        assert is_valid_settlement_witness(bad_sw, config=cfg) is False, label
        assert _cert_for_witness(bad_sw).settlement_verified is False, label

    # ------------------------------------------------------------------
    # Part C (Seam S4): Mid-run TRIP with horizon_exhausted=False, applied_state=None
    # ------------------------------------------------------------------
    plant_trip = CoupledCryoPlant(make_benchmark_scenarios()[0], cfg)
    ledger_trip = ObservationLedger()
    est_trip = SequentialBayesianEstimator(cfg)

    # Tick 0 ([0.0, 0.2)): PRE_ENGAGE at 0.0 W matching t=0.0 P_a=0, P_b=0 events
    st0 = plant_trip.state()
    ev0 = ledger_trip.ingest(plant_trip.observe(), st0.now_s)
    bel0 = est_trip.update(st0, ev0, ledger_trip)
    e0 = snapshot_plant_energy(plant_trip)
    act0 = ControlAction(
        power_w=0.0,
        mode="free",
        reason="pre_engage",
        menu_id="pre_engage_free",
        actuator_mode="TRACK",
        lifecycle_phase="PRE_ENGAGE",
    )
    st1 = plant_trip.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    e1 = snapshot_plant_energy(plant_trip)
    cert0 = build_step_certificate(
        state=st0,
        applied_state=st1,
        config=cfg,
        action=act0,
        belief=bel0,
        events=ev0,
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        decision_kind="HOLD",
        thermal=ThermalStepLedger(
            c_real_j_per_k=120.0,
            c_virt_j_per_k=120.0,
            d_h_real_j=e1[0] - e0[0],
            e_in_j=e1[1] - e0[1],
            e_out_j=e1[2] - e0[2],
            energy_tol_j=1e-4,
        ),
    )
    assert check_step_certificate(cert0).passed is True

    # Tick 1 ([0.2, 0.4)): ACTIVE_CONTINUOUS_HEATING at 0.1 W -> nonzero 2:1 branch powers on st2
    ev1 = ledger_trip.ingest(plant_trip.observe(), st1.now_s)
    bel1 = est_trip.update(st1, ev1, ledger_trip)
    act1 = ControlAction(
        power_w=0.1,
        mode="track_cvtl",
        reason="active_pre_trip",
        menu_id="nominal_smooth",
        actuator_mode="TRACK",
        lifecycle_phase="ACTIVE_CONTINUOUS_HEATING",
    )
    st2 = plant_trip.advance(0.1, dt_s=cfg.dt_control_s, actuator_mode="TRACK")
    e2 = snapshot_plant_energy(plant_trip)
    assert st2.power_a_w > 0.0 and st2.power_b_w > 0.0
    n_good_0 = sum(1 for e in cert0.events if e.is_good)
    cert1 = build_step_certificate(
        state=st1,
        applied_state=st2,
        config=cfg,
        action=act1,
        belief=bel1,
        events=ev1,
        prior_ledger_valid=True,
        prior_unique_count=n_good_0,
        min_required_samples=1,
        decision_kind="HOLD",
        thermal=ThermalStepLedger(
            c_real_j_per_k=120.0,
            c_virt_j_per_k=120.0,
            d_h_real_j=e2[0] - e1[0],
            e_in_j=e2[1] - e1[1],
            e_out_j=e2[2] - e1[2],
            energy_tol_j=1e-4,
        ),
    )
    assert check_step_certificate(cert1).passed is True

    # Tick 2 ([0.4, 0.6)): Mid-run thermal TRIP tick where loop exits BEFORE plant.advance
    # (so applied_state=None, st2 has nonzero pre-trip branch powers, and horizon_exhausted=False!)
    ev2 = ledger_trip.ingest(plant_trip.observe(), st2.now_s)
    bel2 = est_trip.update(st2, ev2, ledger_trip)
    trip_stop = StoppingDecision(
        status="incomplete",
        reason="emergency_heater_thermal_trip",
        achieved_max_sd_w=max(bel2.q2_sd_w),
        achieved_rms_sd_w=max(bel2.q2_sd_w),
        target_sd_w=cfg.target_sd_w,
        domain_coverage_frac=0.1,
        marginal_gain_w_per_hr=0.0,
    )
    trip_act = ControlAction(
        power_w=0.0,
        mode="stop",
        reason="emergency_heater_thermal_trip",
        menu_id="trip",
        actuator_mode="TRIP",
        lifecycle_phase="RUN_COMPLETE",
        stopping_decision=trip_stop,
    )
    n_good_1 = n_good_0 + sum(1 for e in cert1.events if e.is_good)
    plant_trip.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRIP")
    e3 = snapshot_plant_energy(plant_trip)
    trip_cert = build_step_certificate(
        state=st2,
        applied_state=None,
        config=cfg,
        action=trip_act,
        belief=bel2,
        events=ev2,
        prior_ledger_valid=True,
        prior_unique_count=n_good_1,
        min_required_samples=1,
        interval_start_s=st2.now_s,
        decision_record={
            "decision_kind": "trip",
            "menu_id": "trip",
            "actuator_mode": "TRIP",
            "lifecycle_phase": "RUN_COMPLETE",
            "fallback_used": False,
            "power_a_w": st2.power_a_w,
            "power_b_w": st2.power_b_w,
            "applied_interval_s": [st2.now_s, st2.now_s + cfg.dt_control_s],
        },
        thermal=ThermalStepLedger(
            c_real_j_per_k=120.0,
            c_virt_j_per_k=120.0,
            d_h_real_j=e3[0] - e2[0],
            e_in_j=e3[1] - e2[1],
            e_out_j=e3[2] - e2[2],
            energy_tol_j=1e-4,
        ),
        horizon_exhausted=None,
    )
    assert trip_cert.actuator_mode == "TRIP"
    assert trip_cert.decision_kind == "TRIP"
    assert trip_cert.power_w == Fraction(0)
    assert trip_cert.power_a_w == Fraction(0)
    assert trip_cert.power_b_w == Fraction(0)
    assert trip_cert.horizon_exhausted is False
    assert trip_cert.claimed_stop == "incomplete"

    res_trip = check_step_certificate(trip_cert)
    assert res_trip.passed is True, res_trip.failures
    trip_chain = [cert0, cert1, trip_cert]
    assert check_trace_chain(trip_chain) == (True, ())

    # TRIP with claimed_stop="continue" MUST be rejected
    bad_trip_cont = replace(trip_cert, claimed_stop="continue")
    assert check_step_certificate(bad_trip_cont).passed is False

    # TRIP chain MUST still be rejected by check_nominal_descent and check_terminal_release
    assert check_nominal_descent(trip_chain)[0] is False
    assert (
        check_terminal_release(
            trip_chain,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
        )[0]
        is False
    )

    if use_lean:
        assert verify_trace_chain_in_lean(trip_chain, expected=True).passed is True
        assert verify_certificates_in_lean([bad_trip_cont], expected=[False]).passed is True
        assert (
            verify_terminal_release_in_lean(
                trip_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                expected=False,
            ).passed
            is True
        )


# ---------------------------------------------------------------------------
# 17. Gap (a) non-vacuous zero-load P_a/P_b evidence & Gap (c) t_raw_min_k
# ---------------------------------------------------------------------------


def test_gap_a_zero_load_power_evidence_and_gap_c_t_raw_min_k_python_and_lean() -> None:
    """Prove Gap (a) (missing P_a/P_b during settle) and Gap (c) (tampered t_raw_min_k) are rejected."""
    use_lean = _has_lean_mathlib()
    base = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    s0, s1, s2, b3, b4, b5 = base

    # Build a valid settled chain WITH dense zero-load P_a/P_b readings across both blocks
    s3 = replace(
        b3,
        now=Fraction(100),
        interval_start=Fraction(18),
        events=(
            _mk_t2_ev(801, Fraction(40), Fraction(60)),
            _mk_t2_ev(802, Fraction(80), Fraction(35)),
        ),
        prior_unique_count=6,
        min_required_samples=16,
    )
    s4_t2 = (
        _mk_t2_ev(803, Fraction(110), Fraction(15)),
        _mk_t2_ev(804, Fraction(125), Fraction(15001, 1000)),
        _mk_t2_ev(805, Fraction(140), Fraction(14999, 1000)),
        _mk_t2_ev(806, Fraction(155), Fraction(15)),
        _mk_t2_ev(807, Fraction(170), Fraction(15)),
        _mk_t2_ev(808, Fraction(185), Fraction(14998, 1000)),
        _mk_t2_ev(809, Fraction(200), Fraction(15)),
    )
    s4_pa = tuple(
        _mk_power_ev("P_a", cid, Fraction(ts))
        for cid, ts in ((903, 110), (904, 125), (905, 140), (906, 155), (907, 170), (908, 185), (909, 200))
    )
    s4_pb = tuple(
        _mk_power_ev("P_b", cid, Fraction(ts))
        for cid, ts in ((903, 110), (904, 125), (905, 140), (906, 155), (907, 170), (908, 185), (909, 200))
    )
    s4_ok = replace(
        b4,
        now=Fraction(210),
        interval_start=Fraction(100),
        events=(*s4_t2, *s4_pa, *s4_pb),
        prior_unique_count=8,
        min_required_samples=16,
    )
    s5_ok = replace(
        b5,
        now=Fraction(220),
        interval_start=Fraction(210),
        events=(
            _mk_t2_ev(810, Fraction(215), Fraction(14998, 1000)),
            _mk_power_ev("P_a", 910, Fraction(215)),
            _mk_power_ev("P_b", 910, Fraction(215)),
        ),
        prior_unique_count=29,
        min_required_samples=16,
    )
    valid_chain = [s0, s1, s2, s3, s4_ok, s5_ok]

    # Positive control passes in Python & Lean
    assert check_settlement_evidence(valid_chain, min_block_samples=4, max_gap_s=20) == (True, ())
    assert check_terminal_release(
        valid_chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_settlement_evidence=True,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
    ) == (True, ())

    # Gap (a1): strip ALL P_a & P_b events from ZERO_SETTLE / BASE_SETTLED / RUN_COMPLETE
    no_pow_chain = [
        s0,
        s1,
        s2,
        s3,
        replace(s4_ok, events=s4_t2),
        replace(s5_ok, events=(_mk_t2_ev(810, Fraction(215), Fraction(14998, 1000)),), prior_unique_count=15),
    ]
    ok_np, fails_np = check_settlement_evidence(no_pow_chain, min_block_samples=4, max_gap_s=20)
    assert ok_np is False
    assert any("missing_p_a_samples" in f for f in fails_np)
    assert any("missing_p_b_samples" in f for f in fails_np)
    assert (
        check_terminal_release(
            no_pow_chain,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
            require_settlement_evidence=True,
            settle_min_block_samples=4,
            settle_max_gap_s=20.0,
        )[0]
        is False
    )

    # Gap (a2): strip ONLY P_b events (leaving P_a intact)
    only_pa_chain = [
        s0,
        s1,
        s2,
        s3,
        replace(s4_ok, events=(*s4_t2, *s4_pa)),
        replace(
            s5_ok,
            events=(
                _mk_t2_ev(810, Fraction(215), Fraction(14998, 1000)),
                _mk_power_ev("P_a", 910, Fraction(215)),
            ),
            prior_unique_count=22,
        ),
    ]
    ok_op, fails_op = check_settlement_evidence(only_pa_chain, min_block_samples=4, max_gap_s=20)
    assert ok_op is False and any("missing_p_b_samples" in f for f in fails_op)

    # Gap (a3): chunk assembly rejects stripped P_a/P_b identically
    sums_np = [summarize_chunk(no_pow_chain[:2]), summarize_chunk(no_pow_chain[2:])]
    assert (
        check_chunk_assembly(
            sums_np,
            require_nominal_descent=True,
            require_settlement_evidence=True,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
            settle_min_block_samples=4,
            settle_max_gap_s=20.0,
        )[0]
        is False
    )

    if use_lean:
        assert (
            verify_settlement_evidence_in_lean(
                no_pow_chain, min_block_samples=4, max_gap_s=20, expected=False
            ).passed
            is True
        )
        assert (
            verify_terminal_release_in_lean(
                no_pow_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                require_settlement_evidence=True,
                settle_min_block_samples=4,
                settle_max_gap_s=20.0,
                expected=False,
            ).passed
            is True
        )
        assert (
            verify_settlement_evidence_in_lean(
                only_pa_chain, min_block_samples=4, max_gap_s=20, expected=False
            ).passed
            is True
        )
        assert (
            verify_chunk_assembly_in_lean(
                sums_np,
                require_nominal_descent=True,
                require_settlement_evidence=True,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                settle_min_block_samples=4,
                settle_max_gap_s=20.0,
                expected=False,
            ).passed
            is True
        )

    # Gap (c): `t_raw_min_k` validation (2.51 K ledger mismatch, -5.0 K, NaN, None, > t_min_initial_k)
    cfg = PlantConfig()
    plant_c = CoupledCryoPlant(make_benchmark_scenarios()[0], cfg)
    est_c = SequentialBayesianEstimator(cfg)
    st_c = plant_c.state()
    bel_c = est_c.snapshot()
    led_c = ObservationLedger()
    led_c.ingest(
        [
            InputEvent(
                channel="T2", conversion_id=1, sample_time_s=0.0, available_time_s=0.0,
                aperture_s=0.0, value=12.0, unit="K", quality="good", source_id="ls218",
            ),
            InputEvent(
                channel="T2", conversion_id=2, sample_time_s=0.0, available_time_s=0.0,
                aperture_s=0.0, value=2.8190, unit="K", quality="good", source_id="ls218",
            ),
            InputEvent(
                channel="T2", conversion_id=3, sample_time_s=0.0, available_time_s=0.0,
                aperture_s=0.0, value=2.8556, unit="K", quality="good", source_id="ls218",
            ),
        ],
        now_s=st_c.now_s,
    )
    good_sw = SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=2.8556,
        t_min_initial_sd_k=0.0014,
        t_raw_min_k=2.8190,
        block_drift_k=0.0004,
        block_drift_upper_95_k=0.0049,
        env_displacement_upper_k=0.0,
        zero_load_duration_s=465.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        t1_at_settle_k=31.4,
        t_screen_at_settle_k=12.0,
    )

    def _cert_with_sw(sw_obj: SettlementWitness) -> StepCertificate:
        return build_step_certificate(
            state=st_c,
            config=cfg,
            action=ControlAction(
                power_w=0.0,
                mode="stop",
                reason="run_complete",
                menu_id="run_complete",
                actuator_mode="TRACK",
                lifecycle_phase="RUN_COMPLETE",
                settlement_witness=sw_obj,
            ),
            belief=bel_c,
            ledger=led_c,
            events=(),
            prior_ledger_valid=True,
            prior_unique_count=3,
            frozen_before_post_heat=True,
        )

    assert is_valid_settlement_witness(good_sw, config=cfg, observed_min_t2_k=2.8190) is True
    assert _cert_with_sw(good_sw).settlement_verified is True

    for bad_label, bad_raw in (
        ("tampered_2.51K", 2.51),
        ("negative_minus_5K", -5.0),
        ("nan", float("nan")),
        ("none", None),
        ("above_t_min_initial", 2.90),
        ("bool_true", True),
    ):
        sw_bad = replace(good_sw, t_raw_min_k=bad_raw)  # type: ignore[arg-type]
        assert (
            is_valid_settlement_witness(sw_bad, config=cfg, observed_min_t2_k=2.8190) is False
        ), bad_label
        bad_cert = _cert_with_sw(sw_bad)
        assert bad_cert.settlement_verified is False, bad_label
        # Verify downstream Lean rejection when settlement_verified becomes False on RUN_COMPLETE
        tampered_chain = [*valid_chain[:-1], replace(s5_ok, settlement_verified=bad_cert.settlement_verified)]
        assert (
            check_terminal_release(
                tampered_chain,
                t_cold_max_k=20.0,
                t_warm_min_k=200.0,
                max_allowed_temp_gap_k=30.0,
                require_settlement_evidence=True,
                settle_min_block_samples=4,
                settle_max_gap_s=20.0,
            )[0]
            is False
        )
        if use_lean and bad_label == "tampered_2.51K":
            assert (
                verify_terminal_release_in_lean(
                    tampered_chain,
                    t_cold_max_k=20.0,
                    t_warm_min_k=200.0,
                    max_allowed_temp_gap_k=30.0,
                    require_settlement_evidence=True,
                    settle_min_block_samples=4,
                    settle_max_gap_s=20.0,
                    expected=False,
                ).passed
                is True
            )


# ---------------------------------------------------------------------------
# 18. `clock104` safe-default `require_settlement_evidence=True` regressions
# ---------------------------------------------------------------------------


def test_clock104_default_terminal_release_rejects_stretched_and_hidden_heat_python_and_lean() -> None:
    """By DEFAULT (without passing `require_settlement_evidence=True`), `check_terminal_release`,
    `audit_certificates(..., require_terminal_release=True)`, and Lean `ClosedLoop.checkTerminalRelease`
    (`decide +kernel`) MUST accept a valid settled chain AND reject all 3 `clock104` attacks:
      - `A2/C1`: stretched 20 s `RUN_COMPLETE` (`[220, 240]`, `0` events, `max_step_dt=0`);
      - `C3`: 10x2s empty steps (`220 -> 240`, `dt=2s <= max_step_dt=5s`, `0` events);
      - `B4`: hidden `6 J` in `e_in`/`d_h_real` on `0 W` stretched `RUN_COMPLETE` (`0` events).
    """
    use_lean = _has_lean_mathlib()
    base = _make_valid_nominal_6phase_release_chain(core_bounds=False)
    s0, s1, s2, b3, b4, b5 = base

    # Build a production-cadence settled 6-phase chain (`t_off=100`, `BASE_SETTLED@220`,
    # `RUN_COMPLETE@220.2`, dense 4 s `T2`/`P_a`/`P_b` in `[104..220]`, default `max_gap=5s`, `min=10`)
    s3 = replace(
        b3,
        now=Fraction(100),
        interval_start=Fraction(18),
        events=(
            _mk_t2_ev(801, Fraction(40), Fraction(60)),
            _mk_t2_ev(802, Fraction(80), Fraction(35)),
        ),
        prior_unique_count=6,
        min_required_samples=16,
    )
    settle_evs: list[RationalEvent] = []
    cid = 1000
    for ts_i in range(104, 221, 4):
        ts = Fraction(ts_i)
        # Keep available_time_s <= 220 so the final sample at t=220 is strictly causal on s4 (now=220)
        settle_evs.append(
            RationalEvent("T2", cid, ts, ts, Fraction(1, 50), Fraction(15), True, "K", "ls218")
        )
        settle_evs.append(
            RationalEvent("P_a", cid, ts, ts, Fraction(1, 50), Fraction(0), True, "W", "keithley2604b")
        )
        settle_evs.append(
            RationalEvent("P_b", cid, ts, ts, Fraction(1, 50), Fraction(0), True, "W", "keithley2604b")
        )
        cid += 1
    s4 = replace(
        b4,
        now=Fraction(220),
        interval_start=Fraction(100),
        events=tuple(settle_evs),
        prior_unique_count=8,
        min_required_samples=16,
    )
    s5_ok = replace(
        b5,
        now=Fraction(1101, 5),  # 220.2 s
        interval_start=Fraction(220),
        events=(),
        prior_unique_count=8 + len(settle_evs),
        min_required_samples=16,
    )
    valid_chain = [s0, s1, s2, s3, s4, s5_ok]

    pub_ok = {
        "t_grid_k": [4.5, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 50.0, 80.0, 120.0, 170.0, 220.0, 280.0],
        "q2_mean_w": [1.2 + 0.5 * i for i in range(13)],
        "q2_sd_w": [0.08] * 13,
        "visited_mask": [True] * 13,
        "recovered_mask": [True] * 13,
        "replay_verified": True,
        "replay_max_mean_diff_w": 1e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0004,
    }

    # Positive control: DEFAULT `require_settlement_evidence` (omitted!) + production `min=10, max_gap=5s`
    assert (
        check_terminal_release(
            valid_chain,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
        )
        == (True, ())
    )
    sealed_valid, sealed_pub = seal_publication_bundle(valid_chain, pub_ok)
    rep_valid = audit_certificates(
        sealed_valid,
        require_terminal_release=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        publication=sealed_pub,
        require_replay_verified=True,
        run_lean=use_lean,
    )
    assert rep_valid.passed is True
    assert rep_valid.settlement_evidence_ok is True
    if use_lean:
        assert rep_valid.lean_passed is True

    # Attack A2/C1: stretched 20 s RUN_COMPLETE ([220, 240], 0 events, default max_step_dt=0)
    a2_c1_chain = [
        s0,
        s1,
        s2,
        s3,
        s4,
        replace(s5_ok, interval_start=Fraction(220), now=Fraction(240), events=()),
    ]

    # Attack C3: 10 x 2 s empty steps (220 -> 240, each dt=2s <= max_step_dt=5s, 0 events)
    c3_chain: list[StepCertificate] = [s0, s1, s2, s3, s4]
    for k in range(10):
        t0 = Fraction(220 + 2 * k)
        t1 = Fraction(220 + 2 * (k + 1))
        is_last = k == 9
        c3_chain.append(
            replace(
                s5_ok if is_last else s4,
                interval_start=t0,
                now=t1,
                max_step_dt=Fraction(5),
                events=(),
                prior_unique_count=s5_ok.prior_unique_count,
                claimed_stop="target_reached" if is_last else "continue",
            )
        )

    # Attack B4: hidden 6 J in e_in/d_h_real on 0 W stretched RUN_COMPLETE ([220, 240], 0 events)
    b4_chain = [
        s0,
        s1,
        s2,
        s3,
        s4,
        replace(
            s5_ok,
            interval_start=Fraction(220),
            now=Fraction(240),
            events=(),
            d_h_real=Fraction(6),
            e_in=Fraction(6),
            e_out=Fraction(0),
        ),
    ]

    for label, attack_chain in (
        ("A2_C1_stretched_20s", a2_c1_chain),
        ("C3_10x2s_empty_steps", c3_chain),
        ("B4_hidden_6J_stretched", b4_chain),
    ):
        # Call with DEFAULT `require_settlement_evidence` (omitted — must be True!)
        ok_atk, fails_atk = check_terminal_release(
            attack_chain,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
        )
        assert ok_atk is False, label
        assert any("stale_or_future_latest_t2" in f for f in fails_atk), (label, fails_atk)
        assert any("block2_gap_exceeded" in f for f in fails_atk), (label, fails_atk)

        sealed_atk, pub_atk = seal_publication_bundle(attack_chain, pub_ok)
        rep_atk = audit_certificates(
            sealed_atk,
            require_terminal_release=True,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
            publication=pub_atk,
            require_replay_verified=True,
            run_lean=False,
        )
        assert rep_atk.passed is False, label
        assert rep_atk.settlement_evidence_ok is False, label

        if use_lean:
            assert (
                verify_terminal_release_in_lean(
                    attack_chain,
                    t_cold_max_k=20.0,
                    t_warm_min_k=200.0,
                    max_allowed_temp_gap_k=30.0,
                    expected=False,
                ).passed
                is True
            ), label
