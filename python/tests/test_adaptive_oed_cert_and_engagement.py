"""Hardening PR #41 regressions: fail-closed thermal certification & smooth engagement."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.baselines import audit_continuous_heating
from formal.adaptive_oed.certify_trace import (
    StepCertificate,
    ThermalStepLedger,
    TraceCertificateCollector,
    audit_certificates,
    build_prior_chain_witness,
    build_step_certificate,
    check_chunk_assembly,
    check_step_certificate,
    check_trace_chain,
    compute_thermal_digest,
    resolve_lean_toolchain,
    seal_publication_bundle,
    snapshot_plant_energy,
    summarize_chunk,
    to_rational,
    verify_chunked_trace_in_lean,
    verify_publication_bundle,
    verify_trace_chain_in_lean,
)
from formal.adaptive_oed.contracts import (
    ControlAction,
    ObservationLedger,
    PlantConfig,
)
from formal.adaptive_oed.evaluator import evaluate_release_against_truth
from formal.adaptive_oed.inference import DEFAULT_T_GRID_K, SequentialBayesianEstimator
from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios


def _has_lean_mathlib() -> bool:
    try:
        resolve_lean_toolchain()
        return True
    except (FileNotFoundError, RuntimeError):
        return False


def _make_heated_plant_step() -> dict[str, Any]:
    """Advance CoupledCryoPlant to an active heated state (`P = 0.5 W`, `dH ~ -12.3 J`) with matching A/B events."""
    sc = {s.scenario_id: s for s in make_benchmark_scenarios()}["dev_01_nominal"]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=600.0)
    plant = CoupledCryoPlant(sc, cfg)
    est = SequentialBayesianEstimator(cfg)
    ledger = ObservationLedger()

    # Warm up smoothly to 0.5 W so branch P_a/P_b sensor readings match applied power cleanly
    st = plant.state()
    for p_warm in (0.1, 0.2, 0.3, 0.4, 0.5, 0.5):
        ev_w = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, ev_w, ledger)
        st = plant.advance(p_warm, dt_s=cfg.dt_control_s)

    prior_cnt = ledger.unique_count
    st0 = st
    ev0 = ledger.ingest(plant.observe(), st0.now_s)
    bel0 = est.update(st0, ev0, ledger)
    act0 = ControlAction(
        power_w=0.5,
        mode="track_cvtl",
        reason="heated_probe",
        menu_id="heated_probe",
        actuator_mode="TRACK",
        lifecycle_phase="ACTIVE_CONTINUOUS_HEATING",
    )
    e0 = snapshot_plant_energy(plant)
    st1 = plant.advance(0.5, dt_s=cfg.dt_control_s)
    e1 = snapshot_plant_energy(plant)

    ev1 = ledger.ingest(plant.observe(), st1.now_s)
    bel1 = est.update(st1, ev1, ledger)
    act1 = ControlAction(
        power_w=0.5,
        mode="track_cvtl",
        reason="heated_probe_2",
        menu_id="heated_probe_2",
        actuator_mode="TRACK",
        lifecycle_phase="ACTIVE_CONTINUOUS_HEATING",
    )
    st2 = plant.advance(0.5, dt_s=cfg.dt_control_s)
    e2 = snapshot_plant_energy(plant)
    ev2 = ledger.ingest(plant.observe(), st2.now_s)
    bel2 = est.update(st2, ev2, ledger)
    act2 = ControlAction(
        power_w=0.5,
        mode="track_cvtl",
        reason="heated_probe_3",
        menu_id="heated_probe_3",
        actuator_mode="TRACK",
        lifecycle_phase="ACTIVE_CONTINUOUS_HEATING",
    )
    st3 = plant.advance(0.5, dt_s=cfg.dt_control_s)
    e3 = snapshot_plant_energy(plant)
    return {
        "scenario": sc,
        "plant": plant,
        "config": cfg,
        "prior_cnt": prior_cnt,
        "st0": st0,
        "st1": st1,
        "st2": st2,
        "st3": st3,
        "ev0": ev0,
        "ev1": ev1,
        "ev2": ev2,
        "bel0": bel0,
        "bel1": bel1,
        "bel2": bel2,
        "act0": act0,
        "act1": act1,
        "act2": act2,
        "e0": e0,
        "e1": e1,
        "e2": e2,
        "e3": e3,
    }


def test_missing_thermal_snapshot_counterexample_fails_python_receipts_and_lean() -> None:
    """Astra #40 #1 & Stage Review #2 Phase 1 (`-12.3 J` heated tick): honest snapshots PASS; missing FAIL."""
    s = _make_heated_plant_step()
    cfg = s["config"]
    dh_real = s["e1"].h_total_j - s["e0"].h_total_j
    assert dh_real < -5.0, f"Expected real cooling enthalpy drop (~ -12 J), got {dh_real}"

    # 1. Positive control (#1): real provenance-bound ThermalEnergySnapshot passes Python, receipts, and Lean
    good_cert = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        energy_before=s["e0"],
        energy_after=s["e1"],
        plant=s["plant"],
        c_real_j_per_k=120.0,
        c_virt_j_per_k=120.0,
    )
    good_res = check_step_certificate(good_cert)
    assert good_res.passed is True, good_res.failures
    assert good_res.thermal_certified is True
    assert good_res.python_thermal_binding_verified is True

    # JSON roundtrip preserves full ThermalEnergySnapshot provenance
    good_reloaded = StepCertificate.from_dict(json.loads(json.dumps(good_cert.to_dict())))
    good_rel_res = check_step_certificate(good_reloaded)
    assert good_rel_res.passed is True and good_rel_res.thermal_certified is True

    # 2. Missing thermal snapshot (thermal=None) on the exact same heated tick -> FAIL CLOSED!
    missing_cert = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        thermal=None,
    )
    assert missing_cert.thermal_evidence_present is False
    assert missing_cert.thermal_evidence_status == "missing"
    assert missing_cert.energy_tol < Fraction(0)

    miss_res = check_step_certificate(missing_cert)
    assert miss_res.passed is False
    assert miss_res.thermal_ok is False
    assert miss_res.thermal_certified is False
    assert any("thermal.missing_or_invalid_evidence:missing" in f for f in miss_res.failures)
    assert "thermal.energy_tol_negative" in miss_res.failures

    # Even with allow_nonthermal_audit=True, accidentally missing thermal evidence is NEVER excused!
    assert check_step_certificate(missing_cert, allow_nonthermal_audit=True).passed is False

    # Serialized receipt roundtrip preserves fail-closed status
    raw_dict = missing_cert.to_dict()
    assert raw_dict["thermal_evidence_present"] is False
    assert raw_dict["thermal_evidence_status"] == "missing"
    reloaded = StepCertificate.from_dict(json.loads(json.dumps(raw_dict)))
    assert reloaded.thermal_evidence_present is False
    assert reloaded.energy_tol < Fraction(0)
    assert check_step_certificate(reloaded).passed is False

    # Tampered receipt trying to force positive energy_tol while thermal_evidence_present=False -> blocked!
    tampered = dict(raw_dict)
    tampered["energy_tol"] = "1/1000"
    reloaded_tampered = StepCertificate.from_dict(tampered)
    assert reloaded_tampered.energy_tol < Fraction(0)
    assert check_step_certificate(reloaded_tampered).passed is False

    # TraceAuditReport serializes thermal_certified=False
    rep = audit_certificates([missing_cert])
    assert rep.passed is False
    assert rep.thermal_certified is False
    rep_json = rep.to_dict()
    assert rep_json["thermal_certified"] is False
    assert rep_json["verdicts"]["thermal_certified"] is False

    # 3. Direct Lean 4 kernel check (when toolchain available or OED2_REQUIRE_LEAN=1)
    require_lean = os.environ.get("OED2_REQUIRE_LEAN", "0") == "1"
    if require_lean or _has_lean_mathlib():
        lean_good = verify_trace_chain_in_lean([good_cert], require_fresh_start=True, expected=True)
        assert lean_good.passed is True, lean_good.stderr
        lean_miss_pos = verify_trace_chain_in_lean(
            [missing_cert], require_fresh_start=True, expected=True
        )
        assert lean_miss_pos.passed is False
        lean_miss_neg = verify_trace_chain_in_lean(
            [missing_cert], require_fresh_start=True, expected=False
        )
        assert lean_miss_neg.passed is True, lean_miss_neg.stderr


def test_partial_stale_mismatched_reversed_and_nonfinite_energy_snapshots_fail_closed() -> None:
    """Partial, stale, seam-mismatched, reversed, nonfinite, and heated-zero snapshots fail closed."""
    s = _make_heated_plant_step()
    cfg = s["config"]

    # 1. Partial snapshots via TraceCertificateCollector (only energy_before OR only energy_after)
    for label, eb, ea in (
        ("only_before", s["e0"], None),
        ("only_after", None, s["e1"]),
    ):
        col = TraceCertificateCollector(cfg, min_required_samples=1)
        cert = col.record_step(
            state_before=s["st0"],
            applied_state=s["st1"],
            action=s["act0"],
            belief=s["bel0"],
            accepted_events=s["ev0"],
            decision_kind="HOLD",
            energy_before=eb,
            energy_after=ea,
        )
        assert cert.thermal_evidence_status == "partial", label
        assert cert.energy_tol < Fraction(0), label
        res = check_step_certificate(cert)
        assert res.passed is False and res.thermal_certified is False, label

    # 2. Stale identical snapshot (energy_before == energy_after on dt > 0 -> nonconsecutive index)
    col_stale = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    cert_stale = col_stale.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=s["e0"],
        energy_after=s["e0"],
    )
    assert cert_stale.thermal_evidence_present is False
    assert cert_stale.energy_tol < Fraction(0)
    assert check_step_certificate(cert_stale).passed is False

    # 3. Seam-mismatched snapshot on tick 1 (energy_before != tick 0 energy_after)
    col_seam = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    c0 = col_seam.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=s["e0"],
        energy_after=s["e1"],
    )
    assert check_step_certificate(c0).passed is True
    c1_bad_seam = col_seam.record_step(
        state_before=s["st1"],
        applied_state=s["st2"],
        action=s["act1"],
        belief=s["bel1"],
        accepted_events=s["ev1"],
        decision_kind="HOLD",
        energy_before=s["e0"],  # stale seam from tick 0 instead of e1!
        energy_after=s["e2"],
    )
    assert c1_bad_seam.thermal_evidence_present is False
    assert check_step_certificate(c1_bad_seam).passed is False

    # 4. Reversed snapshots (e1 -> e0)
    col_rev = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    cert_rev = col_rev.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=s["e1"],
        energy_after=s["e0"],
    )
    assert cert_rev.thermal_evidence_present is False
    assert check_step_certificate(cert_rev).passed is False

    # 5. Non-finite / bool thermal fields
    for bad_ledger in (
        ThermalStepLedger(120.0, 120.0, float("nan"), 0.0, 0.0, 1e-4),
        ThermalStepLedger(120.0, 120.0, True, 0.0, 0.0, 1e-4),  # type: ignore[arg-type]
    ):
        c_nf = build_step_certificate(
            state=s["st0"],
            applied_state=s["st1"],
            config=cfg,
            action=s["act0"],
            belief=s["bel0"],
            events=s["ev0"],
            decision_kind="HOLD",
            prior_ledger_valid=True,
            prior_unique_count=0,
            min_required_samples=1,
            thermal=bad_ledger,
        )
        assert c_nf.thermal_evidence_status == "invalid_nonfinite"
        assert check_step_certificate(c_nf).passed is False

    # 6. Manual ThermalStepLedger without ThermalEnergySnapshot provenance MUST fail closed (Astra #40 §5)
    for bad_th in (
        ThermalStepLedger(120.0, 120.0, 0.0, 0.0, 0.0, 1e-4),
        ThermalStepLedger(120.0, 120.0, -12.3417, 0.01, 12.3517, 1e-4),
    ):
        c_mm = build_step_certificate(
            state=s["st0"],
            applied_state=s["st1"],
            config=cfg,
            action=s["act0"],
            belief=s["bel0"],
            events=s["ev0"],
            decision_kind="HOLD",
            prior_ledger_valid=True,
            prior_unique_count=0,
            min_required_samples=1,
            thermal=bad_th,
        )
        assert c_mm.thermal_evidence_status == "unprovenanced_manual_ledger"
        assert c_mm.energy_tol < Fraction(0)
        assert check_step_certificate(c_mm).passed is False
        assert check_step_certificate(c_mm).thermal_certified is False


def test_explicit_nonthermal_audit_mode_is_separated_and_never_certifies_thermal_or_lean() -> None:
    """`nonthermal_audit=True` allows explicit structural audit only; NEVER sets `thermal_certified` or passes Lean."""
    s = _make_heated_plant_step()
    cfg = s["config"]

    # Mutually exclusive with thermal evidence
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_step_certificate(
            state=s["st0"],
            applied_state=s["st1"],
            config=cfg,
            action=s["act0"],
            belief=s["bel0"],
            events=s["ev0"],
            decision_kind="HOLD",
            thermal=ThermalStepLedger(120.0, 120.0, -12.0, 0.4, 12.4, 1e-4),
            nonthermal_audit=True,
        )

    nt_cert = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        nonthermal_audit=True,
    )
    assert nt_cert.nonthermal_audit is True
    assert nt_cert.thermal_evidence_present is False
    assert nt_cert.thermal_evidence_status == "nonthermal_audit"
    assert nt_cert.energy_tol < Fraction(0)

    # Default check fails closed
    res_default = check_step_certificate(nt_cert)
    assert res_default.passed is False
    assert res_default.thermal_certified is False

    # Explicit structural mode passes non-thermal gates while STILL keeping thermal_certified=False
    res_struct = check_step_certificate(nt_cert, allow_nonthermal_audit=True)
    assert res_struct.passed is True, res_struct.failures
    assert res_struct.thermal_ok is False
    assert res_struct.thermal_certified is False

    ok_chain_def, _ = check_trace_chain([nt_cert])
    assert ok_chain_def is False
    ok_chain_nt, nt_fails = check_trace_chain([nt_cert], allow_nonthermal_audit=True)
    assert ok_chain_nt is True, nt_fails

    rep_nt = audit_certificates([nt_cert], allow_nonthermal_audit=True)
    assert rep_nt.passed is True
    assert rep_nt.nonthermal_audit_mode is True
    assert rep_nt.thermal_certified is False
    assert rep_nt.prior_chain_witness is None
    assert rep_nt.to_dict()["thermal_certified"] is False

    # Even if someone mutates in-memory energy_tol > 0 on a nonthermal_audit cert, to_lean() forces < 0!
    mutated_nt = replace(nt_cert, energy_tol=Fraction(1, 1000))
    assert "energyTol := (mkRat (-1) 1)" in mutated_nt.to_lean()

    require_lean = os.environ.get("OED2_REQUIRE_LEAN", "0") == "1"
    if require_lean or _has_lean_mathlib():
        assert verify_trace_chain_in_lean([nt_cert], expected=False).passed is True
        assert verify_trace_chain_in_lean([nt_cert], expected=True).passed is False


def test_smooth_engagement_eliminates_21_tick_0p05w_plateau_and_continuity_audit_catches_shelves() -> None:
    """B3 engages smoothly with 0 flat active ticks, 2:1 positive branches, and continuity audit rejects shelves."""
    sc = {s.scenario_id: s for s in make_benchmark_scenarios()}["dev_01_nominal"]
    cfg = PlantConfig()
    plant = CoupledCryoPlant(sc, cfg)
    planner = Oed2Planner(planner_config=PlannerConfig(), clock_fn=lambda: 0.0)
    planner.reset(cfg)
    st = plant.state()
    ld = ObservationLedger()

    applied_powers: list[tuple[float, float]] = []
    branch_powers: list[tuple[float, float, float]] = []
    lc_events: list[tuple[float, str]] = []
    seen_active = False
    active_powers_first_50: list[float] = []
    max_abs_d2p = 0.0
    prev_rate: float | None = None
    prev_p: float | None = None

    for _ in range(300):  # 60 s covers full 30 s engagement ramp + steady active tracking
        evs = ld.ingest(plant.observe(), st.now_s)
        act = planner.step(st, evs, ld)
        st_next = plant.advance(act.power_w, cfg.dt_control_s)
        applied_powers.append((float(st_next.now_s), float(st_next.last_applied_power_w)))
        branch_powers.append((float(st_next.now_s), float(st_next.power_a_w), float(st_next.power_b_w)))
        if act.lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING":
            if not seen_active:
                seen_active = True
                lc_events.append((float(st_next.now_s), "ACTIVE_CONTINUOUS_HEATING"))
            if len(active_powers_first_50) < 50:
                active_powers_first_50.append(float(st_next.last_applied_power_w))
            assert st_next.power_a_w > 0.0 and st_next.power_b_w > 0.0
            assert abs(st_next.power_a_w - 2.0 * st_next.power_b_w) <= 1e-6
            if prev_p is not None:
                rate = (st_next.last_applied_power_w - prev_p) / cfg.dt_control_s
                if prev_rate is not None:
                    max_abs_d2p = max(max_abs_d2p, abs(rate - prev_rate) / cfg.dt_control_s)
                prev_rate = rate
            prev_p = float(st_next.last_applied_power_w)
        st = st_next

    assert len(active_powers_first_50) == 50
    # First engaged tick starts at the 0.02 W active floor (both branches strictly positive),
    # and the VERY NEXT tick rises strictly above 0.02 W (0 flat ticks, no 21-tick 0.05 W shelf!).
    assert active_powers_first_50[0] == pytest.approx(0.02, abs=1e-6)
    assert active_powers_first_50[1] > 0.020001
    # Strictly increasing across the entire first 40 engagement ticks (no 0.05 W shelf, no 0.15 W jump!)
    for i in range(1, 40):
        assert active_powers_first_50[i] > active_powers_first_50[i - 1] + 1e-6, (
            f"Non-strict rise at engagement tick {i}: {active_powers_first_50[i-1]} -> {active_powers_first_50[i]}"
        )
    # Smooth curvature bound respected (no 19x jump at ramp=0.15!)
    assert max_abs_d2p <= 0.06, f"Curvature spike detected during engagement: {max_abs_d2p} W/s^2"

    aud = audit_continuous_heating(
        applied_powers,
        branch_powers=branch_powers,
        lifecycle_events=lc_events,
        require_branch_powers=True,
        enforce_no_flat_plateau=True,
    )
    assert aud["verdict"] == "nominal_continuous", aud
    assert aud["strictly_continuous_positive"] is True
    assert aud["engagement_flat_run_ticks"] == 1
    assert aud["max_flat_run_ticks"] == 1
    assert aud["flat_plateau_count"] == 0

    # Negative regression: the exact historical 21-tick 0.05 W plateau MUST be caught!
    legacy_plateau = (
        [(0.2 * k, 0.0) for k in range(34)]
        + [(0.2 * k, 0.05) for k in range(34, 55)]  # 21 consecutive ticks at 0.05 W
        + [(0.2 * k, 0.05 + 0.02 * (k - 54)) for k in range(55, 100)]
    )
    legacy_branches = [(t, (2.0 / 3.0) * p, (1.0 / 3.0) * p) for t, p in legacy_plateau]
    aud_legacy = audit_continuous_heating(
        legacy_plateau,
        branch_powers=legacy_branches,
        lifecycle_events=[(6.8, "ACTIVE_CONTINUOUS_HEATING")],
        require_branch_powers=True,
        enforce_no_flat_plateau=True,
    )
    assert aud_legacy["verdict"] == "flat_plateau_violation"
    assert aud_legacy["strictly_continuous_positive"] is False
    assert aud_legacy["engagement_flat_run_ticks"] == 21
    assert aud_legacy["max_flat_run_ticks"] == 21
    assert aud_legacy["flat_plateau_count"] >= 1

    # Codex P2-2 negative regression: a 21-tick flat 0.02 W plateau below the 0.05 W default
    # engagement threshold MUST STILL be caught when explicit ACTIVE_CONTINUOUS_HEATING is present!
    low_plateau_end_step = (
        [(0.2 * k, 0.0) for k in range(34)]
        + [(0.2 * k, 0.02) for k in range(34, 55)]  # 21 consecutive ticks at 0.02 W
        + [(0.2 * k, 0.02 + 0.015 * (k - 54)) for k in range(55, 100)]
    )
    low_branches_end = [(t, (2.0 / 3.0) * p, (1.0 / 3.0) * p) for t, p in low_plateau_end_step]
    aud_low_end = audit_continuous_heating(
        low_plateau_end_step,
        branch_powers=low_branches_end,
        lifecycle_events=[(6.8, "ACTIVE_CONTINUOUS_HEATING")],
        require_branch_powers=True,
        enforce_no_flat_plateau=True,
    )
    assert aud_low_end["verdict"] == "flat_plateau_violation", aud_low_end
    assert aud_low_end["strictly_continuous_positive"] is False
    assert aud_low_end["engagement_flat_run_ticks"] == 21
    assert aud_low_end["max_flat_run_ticks"] == 21
    assert aud_low_end["flat_plateau_count"] >= 1

    # Also verify under start-of-step acquisition convention (t == 6.8 s still reports 0.0 W,
    # followed by 21 consecutive ticks at 0.02 W starting at t == 7.0 s).
    low_plateau_start_step = (
        [(0.2 * k, 0.0) for k in range(35)]
        + [(0.2 * k, 0.02) for k in range(35, 56)]  # 21 consecutive ticks at 0.02 W
        + [(0.2 * k, 0.02 + 0.015 * (k - 55)) for k in range(56, 100)]
    )
    low_branches_start = [(t, (2.0 / 3.0) * p, (1.0 / 3.0) * p) for t, p in low_plateau_start_step]
    aud_low_start = audit_continuous_heating(
        low_plateau_start_step,
        branch_powers=low_branches_start,
        lifecycle_events=[(6.8, "ACTIVE_CONTINUOUS_HEATING")],
        require_branch_powers=True,
        enforce_no_flat_plateau=True,
    )
    assert aud_low_start["verdict"] == "flat_plateau_violation", aud_low_start
    assert aud_low_start["strictly_continuous_positive"] is False
    assert aud_low_start["engagement_flat_run_ticks"] == 21
    assert aud_low_start["max_flat_run_ticks"] == 21
    assert aud_low_start["flat_plateau_count"] >= 1


def test_forged_receipt_stripped_keys_and_verified_zero_heated_step_fail_python_and_lean() -> None:
    """P1-1: stripped thermal provenance keys OR forged verified zero-energy heated step MUST fail Python + Lean."""
    s = _make_heated_plant_step()
    cfg = s["config"]

    missing_cert = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        thermal=None,
    )

    # (a) Strip all 4 thermal provenance keys and inject positive energy_tol="1/1000"
    forged_stripped = missing_cert.to_dict()
    for key in (
        "thermal_evidence_present",
        "thermal_evidence_status",
        "thermal_evidence_reason",
        "nonthermal_audit",
    ):
        forged_stripped.pop(key, None)
    forged_stripped["energy_tol"] = "1/1000"
    reloaded_stripped = StepCertificate.from_dict(json.loads(json.dumps(forged_stripped)))
    assert reloaded_stripped.thermal_evidence_present is False
    assert reloaded_stripped.thermal_evidence_status == "missing_in_receipt"
    assert reloaded_stripped.energy_tol < Fraction(0)
    res_stripped = check_step_certificate(reloaded_stripped)
    assert res_stripped.passed is False
    assert res_stripped.thermal_ok is False
    assert res_stripped.thermal_certified is False
    assert any("missing_in_receipt" in f for f in res_stripped.failures)

    # (b1) Forged JSON receipt with thermal_evidence_present=True, status="verified", energy_tol="1/1000"
    #      on a heated step carrying zero energy terms (d_h=e_in=e_out=0, P=0.5 W, dt=0.2 s)
    forged_verified_dict = missing_cert.to_dict()
    forged_verified_dict["thermal_evidence_present"] = True
    forged_verified_dict["thermal_evidence_status"] = "verified"
    forged_verified_dict["nonthermal_audit"] = False
    forged_verified_dict["energy_tol"] = "1/1000"
    reloaded_forged = StepCertificate.from_dict(json.loads(json.dumps(forged_verified_dict)))
    assert reloaded_forged.thermal_evidence_present is False
    assert reloaded_forged.thermal_evidence_status == "mismatched_zero_energy_on_heated_step"
    assert reloaded_forged.energy_tol < Fraction(0)
    assert check_step_certificate(reloaded_forged).passed is False

    # (b2) Direct in-memory StepCertificate bypass (skipping build_step_certificate & from_dict)
    in_memory_forged = replace(
        missing_cert,
        thermal_evidence_present=True,
        thermal_evidence_status="verified",
        nonthermal_audit=False,
        energy_tol=Fraction(1, 1000),
    )
    res_mem = check_step_certificate(in_memory_forged)
    assert res_mem.passed is False
    assert res_mem.thermal_ok is False
    assert res_mem.thermal_certified is False
    assert "thermal.mismatched_zero_energy_on_heated_step" in res_mem.failures

    # Both forged certificates MUST be rejected by the real Lean 4 kernel (`decide +kernel`)
    require_lean = os.environ.get("OED2_REQUIRE_LEAN", "0") == "1"
    if require_lean or _has_lean_mathlib():
        for forged_cert in (reloaded_stripped, reloaded_forged, in_memory_forged):
            lean_pos = verify_trace_chain_in_lean(
                [forged_cert], require_fresh_start=True, expected=True
            )
            assert lean_pos.passed is False
            lean_neg = verify_trace_chain_in_lean(
                [forged_cert], require_fresh_start=True, expected=False
            )
            assert lean_neg.passed is True, lean_neg.stderr


def test_publication_bundle_rejects_unverified_nonthermal_and_forged_certificates() -> None:
    """P1-2: seal_publication_bundle refuses and verify_publication_bundle rejects non-verified chains."""
    s = _make_heated_plant_step()
    cfg = s["config"]

    c_miss = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        thermal=None,
    )
    c_nt = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        thermal=None,
        nonthermal_audit=True,
    )
    c_forged = replace(
        c_miss,
        thermal_evidence_present=True,
        thermal_evidence_status="verified",
        nonthermal_audit=False,
        energy_tol=Fraction(1, 1000),
    )

    pub = {
        "t_grid_k": list(DEFAULT_T_GRID_K),
        "q2_mean_w": [1.5 + 0.12 * t for t in DEFAULT_T_GRID_K],
        "q2_sd_w": [0.08] * len(DEFAULT_T_GRID_K),
        "visited_mask": [True] * len(DEFAULT_T_GRID_K),
        "recovered_mask": [True] * len(DEFAULT_T_GRID_K),
    }

    for bad_cert in (c_miss, c_nt, c_forged):
        with pytest.raises(ValueError, match="unverified/nonthermal"):
            seal_publication_bundle([bad_cert], pub)
        ok, fails = verify_publication_bundle([bad_cert], pub)
        assert ok is False
        assert any("publication.unverified_thermal_evidence" in f for f in fails), fails


def test_numpy_bool_string_and_complex_thermal_values_fail_closed() -> None:
    """P1-3 & Astra #40 #11: np.bool_, numeric strings, complex numbers, bare 3-tuples, and wrong units fail closed."""
    s = _make_heated_plant_step()
    cfg = s["config"]
    e0, e1 = s["e0"], s["e1"]

    for bad_val in (np.bool_(True), "10.0", np.complex128(1.0 + 0.0j)):
        # 1. Direct ThermalStepLedger field
        bad_ledger = ThermalStepLedger(
            c_real_j_per_k=120.0,
            c_virt_j_per_k=120.0,
            d_h_real_j=bad_val,  # type: ignore[arg-type]
            e_in_j=float(
                (e1.e_heater_absorbed_j - e0.e_heater_absorbed_j)
                + (e1.e_bg_signed_j - e0.e_bg_signed_j)
            ),
            e_out_j=float(e1.e_cool_j - e0.e_cool_j),
            energy_tol_j=1e-6 * cfg.dt_control_s,
        )
        cert = build_step_certificate(
            state=s["st0"],
            applied_state=s["st1"],
            config=cfg,
            action=s["act0"],
            belief=s["bel0"],
            events=s["ev0"],
            decision_kind="HOLD",
            prior_ledger_valid=True,
            prior_unique_count=0,
            min_required_samples=1,
            thermal=bad_ledger,
        )
        assert cert.thermal_evidence_present is False
        assert cert.thermal_evidence_status == "invalid_nonfinite"
        assert cert.energy_tol < Fraction(0)
        res = check_step_certificate(cert)
        assert res.passed is False
        assert res.thermal_certified is False

        # 2. Via ThermalEnergySnapshot into TraceCertificateCollector
        bad_snap = replace(e1, h_total_j=bad_val)  # type: ignore[arg-type]
        col = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
        col_cert = col.record_step(
            state_before=s["st0"],
            applied_state=s["st1"],
            action=s["act0"],
            belief=s["bel0"],
            accepted_events=s["ev0"],
            decision_kind="HOLD",
            energy_before=e0,
            energy_after=bad_snap,
        )
        assert col_cert.thermal_evidence_present is False
        assert col_cert.thermal_evidence_status == "invalid"
        assert col_cert.energy_tol < Fraction(0)
        assert check_step_certificate(col_cert).passed is False

    # 3. Bare 3-tuple (legacy unprovenanced) MUST fail closed
    raw_t0 = (e0.h_total_j, e0.e_heater_absorbed_j + e0.e_bg_signed_j, e0.e_cool_j)
    raw_t1 = (e1.h_total_j, e1.e_heater_absorbed_j + e1.e_bg_signed_j, e1.e_cool_j)
    col_tup = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    tup_cert = col_tup.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=raw_t0,
        energy_after=raw_t1,
    )
    assert tup_cert.thermal_evidence_status == "unprovenanced_legacy_tuple"
    assert tup_cert.energy_tol < Fraction(0)
    assert check_step_certificate(tup_cert).passed is False
    assert check_step_certificate(tup_cert).thermal_certified is False

    # 4. Wrong physical units (time_unit/power_unit/energy_unit) fail closed
    good_cert = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        energy_before=e0,
        energy_after=e1,
        plant=s["plant"],
    )
    for bad_units in (
        {"time_unit": "ms"},
        {"power_unit": "mW"},
        {"energy_unit": "kJ"},
    ):
        u_cert = replace(good_cert, **bad_units)
        assert check_step_certificate(u_cert).passed is False
        assert check_step_certificate(u_cert).thermal_certified is False
        reloaded_u = StepCertificate.from_dict(json.loads(json.dumps(u_cert.to_dict())))
        assert reloaded_u.energy_tol < Fraction(0)
        assert check_step_certificate(reloaded_u).passed is False


def test_evaluate_release_against_truth_catches_21_tick_0p05w_flat_plateau() -> None:
    """P2: evaluate_release_against_truth forwards enforce_no_flat_plateau for continuous protocols."""
    sc = {s.scenario_id: s for s in make_benchmark_scenarios()}["dev_01_nominal"]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=40.0)
    plant = CoupledCryoPlant(sc, cfg)
    est = SequentialBayesianEstimator(cfg)
    ledger = ObservationLedger()

    # Reproduce the historical 21-tick flat 0.05 W shelf on t = 6.8..10.8 s
    applied_powers: list[tuple[float, float]] = []
    branch_powers: list[tuple[float, float, float]] = []
    st = plant.state()
    for k in range(100):
        evs = ledger.ingest(plant.observe(), st.now_s)
        est.update(st, evs, ledger)
        if k < 34:
            p_cmd = 0.0
        elif k < 55:
            p_cmd = 0.05  # 21 consecutive flat ticks at 0.05 W
        else:
            p_cmd = 0.05 + 0.02 * (k - 54)
        st = plant.advance(p_cmd, cfg.dt_control_s)
        applied_powers.append((float(st.now_s), float(st.last_applied_power_w)))
        branch_powers.append((float(st.now_s), float(st.power_a_w), float(st.power_b_w)))

    belief = est.snapshot()
    truth = plant.truth_for_evaluator()
    out = evaluate_release_against_truth(
        scenario=sc,
        config=cfg,
        method="B3_oed2",
        stopping_status="incomplete",
        stopping_reason="horizon_exhausted",
        total_time_s=float(st.now_s),
        belief=belief,
        truth=truth,
        ledger=ledger,
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=applied_powers,
        branch_powers=branch_powers,
        lifecycle_events={
            "uses_6phase_lifecycle": True,
            "events": [(6.8, "ACTIVE_CONTINUOUS_HEATING")],
        },
    )
    cont_audit = out.extra["continuity_audit"]
    assert cont_audit["verdict"] == "flat_plateau_violation", cont_audit
    assert cont_audit["strictly_continuous_positive"] is False
    assert cont_audit["engagement_flat_run_ticks"] == 21
    assert out.succeeded is False


def _make_dummy_pub() -> dict[str, Any]:
    return {
        "t_grid_k": list(DEFAULT_T_GRID_K),
        "q2_mean_w": [1.5 + 0.12 * t for t in DEFAULT_T_GRID_K],
        "q2_sd_w": [0.08] * len(DEFAULT_T_GRID_K),
        "visited_mask": [True] * len(DEFAULT_T_GRID_K),
        "recovered_mask": [True] * len(DEFAULT_T_GRID_K),
    }


def test_astra40_stretched_shifted_run_id_index_dt_ab_and_bg_compensation_rejections() -> None:
    """Astra #40 §7 Regressions #2–#8: stretched/shifted snapshots, run_id, index, dt/A-B, bg compensation."""
    s = _make_heated_plant_step()
    cfg = s["config"]
    use_lean = os.environ.get("OED2_REQUIRE_LEAN", "0") == "1" or _has_lean_mathlib()

    # Honest 2-step chain via bound collector
    col_ok = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    c0 = col_ok.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=s["e0"],
        energy_after=s["e1"],
    )
    c1 = col_ok.record_step(
        state_before=s["st1"],
        applied_state=s["st2"],
        action=s["act1"],
        belief=s["bel1"],
        accepted_events=s["ev1"],
        decision_kind="HOLD",
        energy_before=s["e1"],
        energy_after=s["e2"],
    )
    assert check_trace_chain([c0, c1])[0] is True
    sealed_2, pub_2 = seal_publication_bundle([c0, c1], _make_dummy_pub())
    assert verify_publication_bundle(sealed_2, pub_2) == (True, ())

    # #2 Stretched e0 -> e2 on st0 -> st1
    c_e0_e2 = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        energy_before=s["e0"],
        energy_after=s["e2"],
        plant=s["plant"],
    )
    assert c_e0_e2.energy_tol < Fraction(0)
    assert check_step_certificate(c_e0_e2).passed is False
    assert check_step_certificate(StepCertificate.from_dict(c_e0_e2.to_dict())).passed is False

    # #3 Shifted e1 -> e2 on st0 -> st1
    c_e1_e2 = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        energy_before=s["e1"],
        energy_after=s["e2"],
        plant=s["plant"],
    )
    assert c_e1_e2.energy_tol < Fraction(0)
    assert check_step_certificate(c_e1_e2).passed is False

    # #4a Stretched LAST tick (e1 -> e3 on st1 -> st2)
    c1_stretched = build_step_certificate(
        state=s["st1"],
        applied_state=s["st2"],
        config=cfg,
        action=s["act1"],
        belief=s["bel1"],
        events=s["ev1"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=c1.prior_unique_count,
        min_required_samples=1,
        energy_before=s["e1"],
        energy_after=s["e3"],
        plant=s["plant"],
    )
    assert check_trace_chain([c0, c1_stretched])[0] is False
    assert verify_publication_bundle([sealed_2[0], c1_stretched], pub_2)[0] is False

    # #4b Shifted LAST tick substituted into JSON (valid local step e2->e3 spliced after c0!)
    c1_shifted_local = build_step_certificate(
        state=s["st2"],
        applied_state=s["st3"],
        config=cfg,
        action=s["act2"],
        belief=s["bel2"],
        events=s["ev1"],
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=c1.prior_unique_count,
        min_required_samples=1,
        energy_before=s["e2"],
        energy_after=s["e3"],
        plant=s["plant"],
    )
    spliced_json = [
        StepCertificate.from_dict(json.loads(json.dumps(sealed_2[0].to_dict()))),
        StepCertificate.from_dict(
            json.loads(
                json.dumps(
                    replace(
                        c1_shifted_local,
                        publication_binding_sha256=sealed_2[1].publication_binding_sha256,
                    ).to_dict()
                )
            )
        ),
    ]
    assert check_trace_chain(spliced_json)[0] is False
    assert verify_publication_bundle(spliced_json, pub_2)[0] is False

    # #5 Different plant instance with SAME seed, repeated reset(), and swapping BOTH endpoints
    plant_clone = CoupledCryoPlant(s["scenario"], cfg)
    assert plant_clone._plant_run_id != s["plant"]._plant_run_id
    for p_warm in (0.1, 0.2, 0.3, 0.4, 0.5, 0.5):
        plant_clone.advance(p_warm, dt_s=cfg.dt_control_s)
    ec0 = snapshot_plant_energy(plant_clone)
    plant_clone.advance(0.5, dt_s=cfg.dt_control_s)
    ec1 = snapshot_plant_energy(plant_clone)
    assert ec0.plant_run_id != s["e0"].plant_run_id
    col_bound = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    c_other_inst = col_bound.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=ec0,  # BOTH endpoints from clone with same seed!
        energy_after=ec1,
    )
    assert c_other_inst.thermal_evidence_status == "plant_run_id_mismatch"
    assert check_step_certificate(c_other_inst).passed is False

    old_clone_id = plant_clone._plant_run_id
    plant_clone.reset(s["scenario"], cfg)
    assert plant_clone._plant_run_id != old_clone_id
    assert plant_clone._plant_step_index == 0

    # #6 Skipped, repeated, reversed, or tampered plant_step_index
    for bad_after_idx in (s["e0"].plant_step_index, s["e0"].plant_step_index + 2, s["e0"].plant_step_index - 1):
        bad_snap = replace(s["e1"], plant_step_index=bad_after_idx)
        c_bad_idx = replace(c0, thermal_after=bad_snap, plant_step_index_after=bad_after_idx)
        assert check_step_certificate(c_bad_idx).passed is False
        assert check_step_certificate(StepCertificate.from_dict(c_bad_idx.to_dict())).passed is False

    # #7 Tampered dt_s=0.4, interval_start_s, now, or A/B branch powers
    c_bad_dt = build_step_certificate(
        state=s["st0"],
        applied_state=s["st1"],
        config=cfg,
        action=s["act0"],
        belief=s["bel0"],
        events=s["ev0"],
        dt_s=0.4,  # forged dt_s on 0.2 s step!
        decision_kind="HOLD",
        prior_ledger_valid=True,
        prior_unique_count=0,
        min_required_samples=1,
        energy_before=s["e0"],
        energy_after=s["e1"],
        plant=s["plant"],
    )
    assert check_step_certificate(c_bad_dt).passed is False
    assert check_step_certificate(replace(c0, interval_start=c0.interval_start + Fraction(1, 100))).passed is False
    assert check_step_certificate(replace(c0, now=c0.now + Fraction(1, 100))).passed is False
    assert check_step_certificate(replace(c0, power_a_w=c0.power_a_w + Fraction(1, 5))).passed is False

    # #8 Wrong dE_AB with compensating background tampering (balances dH == e_in - e_out, yet dE_AB fails!)
    bad_e1_comp = replace(
        s["e1"],
        e_heater_ab_j=s["e1"].e_heater_ab_j + 0.05,
        e_heater_absorbed_j=s["e1"].e_heater_absorbed_j + 0.05,
        e_bg_signed_j=s["e1"].e_bg_signed_j - 0.05,  # keeps e_in_total IDENTICAL!
    )
    c_comp = replace(c0, thermal_after=bad_e1_comp)
    assert check_step_certificate(c_comp).passed is False
    assert check_step_certificate(StepCertificate.from_dict(c_comp.to_dict())).passed is False

    # Lean 4 checks (positive fails, expected=False confirms rejection via negative sentinel)
    if use_lean:
        for bad_chain in ([c_e0_e2], [c_e1_e2], [c0, c1_stretched], spliced_json, [c_bad_dt], [c_comp]):
            assert verify_trace_chain_in_lean(bad_chain, require_fresh_start=True, expected=True).passed is False
            assert verify_trace_chain_in_lean(bad_chain, require_fresh_start=True, expected=False).passed is True


def test_astra40_post_seal_thermal_tampering_and_tolerance_inflation_rejected() -> None:
    """Astra #40 §7 Regressions #9 & #10: post-seal e_in+=5/e_out+=5, dH+=1, step_index=37, tol=2 J."""
    s = _make_heated_plant_step()
    cfg = s["config"]
    col = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    c0 = col.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=s["e0"],
        energy_after=s["e1"],
    )
    sealed, pub = seal_publication_bundle([c0], _make_dummy_pub())
    assert "thermal_digest" in pub
    assert pub["thermal_digest"] == compute_thermal_digest(sealed)
    assert verify_publication_bundle(sealed, pub) == (True, ())

    # #9 Post-seal tampering attacks from Astra #40 §1 table
    tamp_balanced = [replace(sealed[0], e_in=sealed[0].e_in + Fraction(5), e_out=sealed[0].e_out + Fraction(5))]
    tamp_dh = [replace(sealed[0], d_h_real=sealed[0].d_h_real + Fraction(1))]
    tamp_idx = [replace(sealed[0], step_index=37)]
    tamp_tol = [replace(sealed[0], d_h_real=sealed[0].d_h_real + Fraction(1), energy_tol=Fraction(2))]
    for atk in (tamp_balanced, tamp_dh, tamp_idx, tamp_tol):
        ok, fails = verify_publication_bundle(atk, pub)
        assert ok is False, f"Failed to reject post-seal tampering: {atk}"
        assert any("thermal_digest_mismatch" in f or "binding_sha256_mismatch" in f for f in fails), fails

    # #10 Re-sealing 1 J residual, inflated energy_tol=2 J, or forged verified flag MUST fail seal & verify!
    for bad_c in (tamp_dh[0], tamp_tol[0], replace(c0, energy_tol=Fraction(1, 1000))):
        with pytest.raises(ValueError, match="unverified/nonthermal"):
            seal_publication_bundle([bad_c], _make_dummy_pub())
        assert check_step_certificate(bad_c).passed is False


def test_astra40_continuation_witness_and_inter_chunk_thermal_seam_rejected() -> None:
    """Astra #40 §7 Regression #12: tampered continuation snapshot or inter-chunk seam MUST fail."""
    s = _make_heated_plant_step()
    cfg = s["config"]
    col = TraceCertificateCollector(cfg, min_required_samples=1, plant=s["plant"])
    c0 = col.record_step(
        state_before=s["st0"],
        applied_state=s["st1"],
        action=s["act0"],
        belief=s["bel0"],
        accepted_events=s["ev0"],
        decision_kind="HOLD",
        energy_before=s["e0"],
        energy_after=s["e1"],
    )
    c1 = col.record_step(
        state_before=s["st1"],
        applied_state=s["st2"],
        action=s["act1"],
        belief=s["bel1"],
        accepted_events=s["ev1"],
        decision_kind="HOLD",
        energy_before=s["e1"],
        energy_after=s["e2"],
    )
    c2 = col.record_step(
        state_before=s["st2"],
        applied_state=s["st3"],
        action=s["act2"],
        belief=s["bel2"],
        accepted_events=s["ev2"],
        decision_kind="HOLD",
        energy_before=s["e2"],
        energy_after=s["e3"],
    )

    # Honest continuation via PriorChainWitness passes
    w0 = build_prior_chain_witness([c0])
    assert w0.final_plant_run_id == s["plant"]._plant_run_id
    assert w0.final_plant_step_index == s["e1"].plant_step_index
    assert w0.final_thermal_snapshot_digest.startswith("sha256:")
    assert check_trace_chain([c1, c2], prior_chain_witness=w0)[0] is True

    # Tampered first snapshot of continuation (c2 spliced after w0 instead of c1!)
    ok_cont, cont_fails = check_trace_chain([c2], prior_chain_witness=w0)
    assert ok_cont is False
    assert any("continuation_thermal_snapshot_seam_mismatch" in f or "continuation_plant_step_index_mismatch" in f for f in cont_fails), cont_fails

    # Inter-chunk assembly seam check: chunk0=[c0], chunk1=[c2] (skipped c1!)
    s0_ch = summarize_chunk([c0])
    s1_bad = summarize_chunk([c2])
    ok_asm, asm_fails = check_chunk_assembly([s0_ch, s1_bad], require_fresh_start=True)
    assert ok_asm is False
    assert any("thermal_snapshot_seam_mismatch" in f for f in asm_fails), asm_fails

    # External Lean chunk verifier pre-validates inter-chunk thermal provenance!
    if os.environ.get("OED2_REQUIRE_LEAN", "0") == "1" or _has_lean_mathlib():
        lean_chunk_bad = verify_chunked_trace_in_lean([[c0], [c2]], require_fresh_start=True)
        assert lean_chunk_bad.passed is False
        assert "python_thermal_binding_failed" in lean_chunk_bad.stderr


def test_astra40_stress11b_negative_radiative_background_passes_python_and_lean() -> None:
    """Astra #40 §4 & §7 Regression #13 (`Codex P2-1`): stress_11b_adr0020_contact (297 K -> 78 K) PASSES at 0 W and 0.5 W."""
    sc = {s.scenario_id: s for s in make_benchmark_scenarios()}["stress_11b_adr0020_contact"]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=600.0, slew_up_w_per_s=5.0)
    plant = CoupledCryoPlant(sc, cfg)
    est = SequentialBayesianEstimator(cfg)
    ledger = ObservationLedger()
    col = TraceCertificateCollector(cfg, min_required_samples=1, plant=plant)

    # Tick 0: 0.0 W (pure negative radiative background ~ -0.339 J per 0.2 s!)
    st0 = plant.state()
    ev0 = ledger.ingest(plant.observe(), st0.now_s)
    bel0 = est.update(st0, ev0, ledger)
    e0 = snapshot_plant_energy(plant)
    st1 = plant.advance(0.0, dt_s=cfg.dt_control_s)
    e1 = snapshot_plant_energy(plant)
    assert (e1.e_bg_signed_j - e0.e_bg_signed_j) < -0.25, "Expected strong negative radiative bg on stress_11b"
    act0 = ControlAction(
        power_w=0.0,
        mode="free",
        reason="stress11b_0w",
        menu_id="stress11b_0w",
        actuator_mode="TRACK",
        lifecycle_phase="PRE_ENGAGE",
    )
    c0 = col.record_step(
        state_before=st0,
        applied_state=st1,
        action=act0,
        belief=bel0,
        accepted_events=ev0,
        decision_kind="HOLD",
        energy_before=e0,
        energy_after=e1,
    )

    # Tick 1: 0.5 W (net e_in = +0.100 - 0.339 = -0.239 J < 0, STILL physically exact!)
    ev1 = ledger.ingest(plant.observe(), st1.now_s)
    bel1 = est.update(st1, ev1, ledger)
    st2 = plant.advance(0.5, dt_s=cfg.dt_control_s)
    e2 = snapshot_plant_energy(plant)
    assert (e2.e_heater_ab_j - e1.e_heater_ab_j) == pytest.approx(0.10, abs=1e-9)
    assert (e2.e_bg_signed_j - e1.e_bg_signed_j) < -0.25
    act1 = ControlAction(
        power_w=0.5,
        mode="track_cvtl",
        reason="stress11b_0p5w",
        menu_id="stress11b_0p5w",
        actuator_mode="TRACK",
        lifecycle_phase="ACTIVE_CONTINUOUS_HEATING",
    )
    c1 = col.record_step(
        state_before=st1,
        applied_state=st2,
        action=act1,
        belief=bel1,
        accepted_events=ev1,
        decision_kind="HOLD",
        energy_before=e1,
        energy_after=e2,
    )

    assert float(c0.e_in) < -0.25 and float(c1.e_in) < -0.15
    for c in (c0, c1):
        res = check_step_certificate(c)
        assert res.passed is True, res.failures
        assert res.thermal_certified is True
        assert res.python_thermal_binding_verified is True

    sealed, pub = seal_publication_bundle([c0, c1], _make_dummy_pub())
    assert verify_publication_bundle(sealed, pub) == (True, ())

    run_lean = os.environ.get("OED2_REQUIRE_LEAN", "0") == "1" or _has_lean_mathlib()
    rep = audit_certificates(sealed, publication=pub, run_lean=run_lean)
    assert rep.passed is True, (rep.chain_failures, rep.thermal_certification_failures, rep.lean_stderr)
    assert rep.thermal_certified is True
    assert rep.python_thermal_binding_verified is True
    assert rep.thermal_publication_binding_verified is True
    if run_lean:
        assert rep.lean_energy_balance_verified is True


def test_astra40_power_gain_1p01_clamped_multistep_sdirk2_and_long_binary64_sequence() -> None:
    """Astra #40 §7 Regressions #14 & #15: power_gain_true=1.01, hardware clamp, multi-substep SDIRK2, & 0.2 s binary64 accumulation."""
    base_sc = {s.scenario_id: s for s in make_benchmark_scenarios()}["dev_01_nominal"]
    sc_gain = replace(base_sc, power_gain_true=1.01)
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=600.0, t_init_k=15.0)
    plant = CoupledCryoPlant(sc_gain, cfg)
    est = SequentialBayesianEstimator(cfg)
    ledger = ObservationLedger()
    col = TraceCertificateCollector(cfg, min_required_samples=1, plant=plant)

    # #14: Tick 0 pre-engage (0 W), then command large 10 W jump (hardware slew-clamped!)
    # over dt_s=1.5 s at T2=15 K (3 internal SDIRK2 substeps, yet plant_step_index increments by +1!).
    st0 = plant.state()
    ev0 = ledger.ingest(plant.observe(), st0.now_s)
    bel0 = est.update(st0, ev0, ledger)
    e0 = snapshot_plant_energy(plant)
    assert e0.plant_step_index == 0
    st1 = plant.advance(0.0, dt_s=cfg.dt_control_s)
    e1 = snapshot_plant_energy(plant)
    assert e1.plant_step_index == 1
    act0 = ControlAction(
        power_w=0.0,
        mode="free",
        reason="pre_engage",
        menu_id="pre_engage",
        actuator_mode="TRACK",
        lifecycle_phase="PRE_ENGAGE",
    )
    c_pre = col.record_step(
        state_before=st0,
        applied_state=st1,
        action=act0,
        belief=bel0,
        accepted_events=ev0,
        dt_s=cfg.dt_control_s,
        decision_kind="HOLD",
        energy_before=e0,
        energy_after=e1,
    )
    assert check_step_certificate(c_pre).passed is True

    ev1 = ledger.ingest(plant.observe(), st1.now_s)
    bel1 = est.update(st1, ev1, ledger)
    # dt_s=1.5 s at 15 K -> max_sub=0.5 -> n_sub=3 internal SDIRK2 substeps, yet plant_step_index increments by +1!
    st2 = plant.advance(10.0, dt_s=1.5)
    e2 = snapshot_plant_energy(plant)
    assert e2.plant_step_index == 2
    assert st2.last_applied_power_w < 10.0, "Expected hardware slew clamp on 10 W jump"
    assert (e2.e_heater_absorbed_j - e1.e_heater_absorbed_j) == pytest.approx(
        1.01 * (e2.e_heater_ab_j - e1.e_heater_ab_j), rel=1e-9
    )
    act1 = ControlAction(
        power_w=st2.last_applied_power_w,
        mode="track_cvtl",
        reason="gain_1p01_multistep",
        menu_id="gain_1p01_multistep",
        actuator_mode="TRACK",
        lifecycle_phase="ACTIVE_CONTINUOUS_HEATING",
    )
    c_gain = col.record_step(
        state_before=st1,
        applied_state=st2,
        action=act1,
        belief=bel1,
        accepted_events=ev1,
        dt_s=1.5,
        decision_kind="HOLD",
        energy_before=e1,
        energy_after=e2,
    )
    res_g = check_step_certificate(c_gain)
    assert res_g.passed is True, res_g.failures
    assert res_g.thermal_certified is True
    assert res_g.python_thermal_binding_verified is True
    ok_ch2, fails_ch2 = check_trace_chain([c_pre, c_gain])
    assert ok_ch2 is True, fails_ch2

    # #15: Long honest 0.2 s sequence (60 consecutive ticks) + explicit binary64 step-14795 quantization check!
    cfg_long = PlantConfig(dt_control_s=0.2, max_horizon_s=4000.0)
    plant_long = CoupledCryoPlant(base_sc, cfg_long)
    est_long = SequentialBayesianEstimator(cfg_long)
    ledger_long = ObservationLedger()
    col_long = TraceCertificateCollector(cfg_long, min_required_samples=1, plant=plant_long)
    st = plant_long.state()
    for k in range(60):
        evs = ledger_long.ingest(plant_long.observe(), st.now_s)
        bel = est_long.update(st, evs, ledger_long)
        eb = snapshot_plant_energy(plant_long)
        p_cmd = 0.0 if k < 5 else 0.02 + 0.005 * (k - 5)
        st_next = plant_long.advance(p_cmd, dt_s=0.2)
        ea = snapshot_plant_energy(plant_long)
        act = ControlAction(
            power_w=st_next.last_applied_power_w,
            mode="free" if k < 5 else "track_cvtl",
            reason=f"long_{k}",
            menu_id=f"long_{k}",
            actuator_mode="TRACK",
            lifecycle_phase="PRE_ENGAGE" if k < 5 else "ACTIVE_CONTINUOUS_HEATING",
        )
        col_long.record_step(
            state_before=st,
            applied_state=st_next,
            action=act,
            belief=bel,
            accepted_events=evs,
            decision_kind="HOLD",
            energy_before=eb,
            energy_after=ea,
        )
        st = st_next
    rep_long = audit_certificates(col_long.certificates)
    assert rep_long.passed is True, (rep_long.chain_failures, rep_long.thermal_certification_failures)
    assert rep_long.thermal_certified is True
    assert rep_long.python_thermal_binding_verified is True

    # Binary64 accumulation step 14795 (`t_acc` after 14795 * 0.2 s has rationalized dt = 0.199999999 s!)
    t_b64 = 0.0
    for _ in range(14795):
        t_b64 = t_b64 + 0.2
    t_b64_next = t_b64 + 0.2
    assert (to_rational(t_b64_next) - to_rational(t_b64)) == Fraction(199_999_999, 1_000_000_000)
    c_last = col_long.certificates[-1]
    assert c_last.thermal_before is not None and c_last.thermal_after is not None
    c_q14795 = replace(
        c_last,
        interval_start=to_rational(t_b64),
        now=to_rational(t_b64_next),
        events=(),
        bad_events=(),
        thermal_before=replace(c_last.thermal_before, now_s=t_b64),
        thermal_after=replace(c_last.thermal_after, now_s=t_b64_next),
        executed_dt_s=0.2,
    )
    res_q = check_step_certificate(c_q14795)
    assert res_q.thermal_ok is True, res_q.failures
    assert res_q.python_thermal_binding_verified is True
    assert res_q.thermal_certified is True
