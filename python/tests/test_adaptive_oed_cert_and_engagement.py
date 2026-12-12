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
    build_step_certificate,
    check_step_certificate,
    check_trace_chain,
    resolve_lean_toolchain,
    seal_publication_bundle,
    snapshot_plant_energy,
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
    return {
        "config": cfg,
        "prior_cnt": prior_cnt,
        "st0": st0,
        "st1": st1,
        "st2": st2,
        "ev0": ev0,
        "ev1": ev1,
        "bel0": bel0,
        "bel1": bel1,
        "act0": act0,
        "act1": act1,
        "e0": e0,
        "e1": e1,
        "e2": e2,
    }


def test_missing_thermal_snapshot_counterexample_fails_python_receipts_and_lean() -> None:
    """Astra Stage Review #2 Phase 1 (`-12.3417 J` heated tick): missing thermal evidence MUST fail closed."""
    s = _make_heated_plant_step()
    cfg = s["config"]
    dh_real = s["e1"][0] - s["e0"][0]
    assert dh_real < -5.0, f"Expected real cooling enthalpy drop (~ -12 J), got {dh_real}"

    # 1. Positive control: real thermal ledger passes Python, receipts, and Lean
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
        thermal=ThermalStepLedger(
            c_real_j_per_k=120.0,
            c_virt_j_per_k=120.0,
            d_h_real_j=s["e1"][0] - s["e0"][0],
            e_in_j=s["e1"][1] - s["e0"][1],
            e_out_j=s["e1"][2] - s["e0"][2],
            energy_tol_j=1e-4,
        ),
    )
    good_res = check_step_certificate(good_cert)
    assert good_res.passed is True, good_res.failures
    assert good_res.thermal_certified is True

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

    # 2. Stale identical snapshot (energy_before == energy_after on dt > 0)
    col_stale = TraceCertificateCollector(cfg, min_required_samples=1)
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
    assert cert_stale.thermal_evidence_status == "stale"
    assert check_step_certificate(cert_stale).passed is False

    # 3. Seam-mismatched snapshot on tick 1 (energy_before != tick 0 energy_after)
    col_seam = TraceCertificateCollector(cfg, min_required_samples=1)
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
    assert c1_bad_seam.thermal_evidence_status == "stale_or_mismatched_seam"
    assert check_step_certificate(c1_bad_seam).passed is False

    # 4. Reversed cumulative cooling (e_out went backwards)
    col_rev = TraceCertificateCollector(cfg, min_required_samples=1)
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
    assert cert_rev.thermal_evidence_status == "stale_or_reversed"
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

    # 6. Zero energy or grossly under-reported e_in on a heated step (`P = 2.0 W, dt = 0.2 s -> 0.4 J`)
    for bad_tag, bad_th in (
        ("mismatched_zero_energy_on_heated_step", ThermalStepLedger(120.0, 120.0, 0.0, 0.0, 0.0, 1e-4)),
        ("mismatched_e_in_below_applied_heater_energy", ThermalStepLedger(120.0, 120.0, -12.3417, 0.01, 12.3517, 1e-4)),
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
        assert c_mm.thermal_evidence_status == bad_tag
        assert c_mm.energy_tol < Fraction(0)
        assert check_step_certificate(c_mm).passed is False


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
        assert any("publication.unverified_thermal_evidence_at_0:" in f for f in fails), fails


def test_numpy_bool_string_and_complex_thermal_values_fail_closed() -> None:
    """P1-3: np.bool_, numeric strings, and complex numbers MUST be rejected as non-valid scalars."""
    s = _make_heated_plant_step()
    cfg = s["config"]

    for bad_val in (np.bool_(True), "10.0", np.complex128(1.0 + 0.0j)):
        # 1. Direct ThermalStepLedger field
        e0, e1 = s["e0"], s["e1"]
        bad_ledger = ThermalStepLedger(
            c_real_j_per_k=120.0,
            c_virt_j_per_k=120.0,
            d_h_real_j=bad_val,  # type: ignore[arg-type]
            e_in_j=float(e1[1] - e0[1]),
            e_out_j=float(e1[2] - e0[2]),
            energy_tol_j=1e-3,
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

        # 2. Via energy snapshot tuple into TraceCertificateCollector
        bad_snap = (bad_val, e1[1], e1[2])
        col = TraceCertificateCollector(cfg, min_required_samples=1)
        col_cert = col.record_step(
            state_before=s["st0"],
            applied_state=s["st1"],
            action=s["act0"],
            belief=s["bel0"],
            accepted_events=s["ev0"],
            decision_kind="HOLD",
            energy_before=e0,
            energy_after=bad_snap,  # type: ignore[arg-type]
        )
        assert col_cert.thermal_evidence_present is False
        assert col_cert.thermal_evidence_status == "invalid"
        assert col_cert.energy_tol < Fraction(0)
        assert check_step_certificate(col_cert).passed is False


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
