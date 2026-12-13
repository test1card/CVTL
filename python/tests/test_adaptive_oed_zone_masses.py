"""Standalone regressions for Mini-PR #44C: as-built per-zone Cu masses, contact_flow numeric gate, and full-inventory capacity helpers."""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "python" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.contracts import (
    InputEvent,
    ObservationLedger,
    PlantConfig,
    SettlementWitness,
)
from formal.adaptive_oed.evaluator import (
    _local_updated_capacity_for_settlement,
    _recompute_env_displacement_upper_k,
    compute_provenance_digests,
    run_terminal_stationary_shelves_post_freeze,
    validate_settlement_witness,
)
from formal.adaptive_oed.inference import (
    NoiseModelConfig,
    SequentialBayesianEstimator,
    copper_cp_j_per_kg_k,
    predict_information_gain,
    resolve_fixture_cu_masses,
    ss304_cp_j_per_kg_k,
)
from formal.adaptive_oed.physics import (
    C1FixtureMasses,
    specific_enthalpy_j_kg,
    specific_heat_j_kg_k,
)
from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import (
    _summarize_contact_flow_agreement,
    _translate_passport_inventory,
    run_journal_shadow_replay_objects,
)


def _nist_models() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    t_dense = [float(x) for x in np.linspace(3.0, 315.0, 625)]
    t_h_dense = [float(x) for x in np.linspace(3.0, 315.0, 6241)]
    cu_cp = [float(specific_heat_j_kg_k("copper_ofhc", t)) for t in t_dense]
    cu_h = [float(specific_enthalpy_j_kg("copper_ofhc", t)) for t in t_h_dense]
    ss_cp = [float(specific_heat_j_kg_k("ss304", t)) for t in t_dense]
    return (
        {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
        {"kind": "H_table", "T_K": t_h_dense, "H_J_kg": cu_h},
        {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
    )


def _build_zone_shift_journal_and_passport(
    *,
    cu_hot_kg: float,
    cu_mid_kg: float,
    cu_tail_kg: float,
    cu_htr_kg: float = 0.052,
    include_t_heater: bool = True,
    use_h_table: bool = False,
    hot_cp_scale: float = 1.0,
    duration_s: float = 36.0,
    dt_s: float = 1.0,
    power_w: float = 4.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cu_cp_model, cu_h_model, _ = _nist_models()
    base_cu_model = cu_h_model if use_h_table else cu_cp_model
    hot_cu_model = copy.deepcopy(base_cu_model)
    if hot_cp_scale != 1.0:
        if hot_cu_model["kind"] == "cp_table":
            hot_cu_model["cp_J_kg_K"] = [float(v * hot_cp_scale) for v in hot_cu_model["cp_J_kg_K"]]
        else:
            hot_cu_model["H_J_kg"] = [float(v * hot_cp_scale) for v in hot_cu_model["H_J_kg"]]

    chs = ("T2", "T1", "Tf_hot", "Tf_mid", "Tf_tail", "T_screen") + (
        ("T_heater",) if include_t_heater else ()
    )
    ch_meta: dict[str, Any] = {
        ch: {
            "unit": "K",
            "location": ch,
            "reconstruction": "linear",
            "max_gap_s": 5.0,
            "aperture_model": "point",
        }
        for ch in chs
    }
    ch_meta["U_A"] = {
        "unit": "V",
        "location": "A",
        "reconstruction": "previous",
        "max_gap_s": 5.0,
        "aperture_model": "point",
    }
    ch_meta["I_A"] = {
        "unit": "A",
        "location": "A",
        "reconstruction": "previous",
        "max_gap_s": 5.0,
        "aperture_model": "point",
    }

    i_a = math.sqrt(power_w / 50.0)
    u_a = 50.0 * i_a
    n_steps = round(duration_s / dt_s) + 1
    records: list[dict[str, Any]] = []
    for k in range(n_steps):
        tk = float(k * dt_s)
        vals = {
            "T_heater": 45.0 - 0.80 * tk,
            "Tf_hot": 34.0 - 0.25 * tk,
            "Tf_mid": 30.0 - 0.10 * tk,
            "Tf_tail": 27.0 - 0.06 * tk,
            "T2": 22.0 - 0.06 * tk,
            "T1": 75.0 - 0.05 * tk,
            "T_screen": 85.0,
            "U_A": u_a,
            "I_A": i_a,
        }
        for ch in ch_meta:
            records.append(
                {
                    "channel": ch,
                    "t_s": tk,
                    "aperture_start_s": tk,
                    "aperture_end_s": tk,
                    "available_at_s": tk,
                    "value": float(vals[ch]),
                    "quality": "good",
                }
            )

    journal: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "c1_zone_cu_shift",
        "assembly_id": "c1_zone_cu_shift",
        "origin": {"kind": "test_only", "description": "Stage Review #3 Cu zone-mass shift regression"},
        "snapshot": {
            "assembly": "c1_zone_cu_shift",
            "scheme": "synthetic",
            "calibration": {"aperture": "point"},
            "software": "pytest",
            "clock": {"epoch": "0", "unit": "s", "monotonic": True},
        },
        "channels": ch_meta,
        "records": records,
        "commands": [],
    }
    parts: list[dict[str, Any]] = [
        {
            "id": "cu_hot_zone",
            "mass_kg": float(cu_hot_kg),
            "temperature_channel": "Tf_hot",
            "model": hot_cu_model,
            "source": "pytest",
        },
        {
            "id": "cu_mid_zone",
            "mass_kg": float(cu_mid_kg),
            "temperature_channel": "Tf_mid",
            "model": copy.deepcopy(base_cu_model),
            "source": "pytest",
        },
        {
            "id": "cu_tail_zone",
            "mass_kg": float(cu_tail_kg),
            "temperature_channel": "Tf_tail",
            "model": copy.deepcopy(base_cu_model),
            "source": "pytest",
        },
    ]
    if include_t_heater and cu_htr_kg > 0.0:
        parts.insert(
            0,
            {
                "id": "htr_cu",
                "mass_kg": float(cu_htr_kg),
                "temperature_channel": "T_heater",
                "model": copy.deepcopy(base_cu_model),
                "source": "pytest",
            },
        )

    passport: dict[str, Any] = {
        "schema_version": 1,
        "assembly_id": "c1_zone_cu_shift",
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": parts,
        "branches": [
            {
                "id": "A",
                "voltage_channel": "U_A",
                "current_channel": "I_A",
                "current_sign": 1,
                "physical_boundary": "heater_sense",
            }
        ],
        "temperatures": {"Tf": "Tf_mid", "T2": "T2", "T1": "T1", "screens": ["T_screen"]},
        "background": {"status": "known", "constant_W": 0.0, "source": "pytest"},
        "field_correction": {"status": "test_only", "constant_W": 0.0, "source": "pytest"},
        "uncertainty": {"kind": "unknown", "parameters": []},
        "window_lengths_s": [10.0],
        "step_s": 10.0,
        "start_s": 0.0,
        "end_s": float(duration_s),
    }
    return journal, passport


def test_cu_zone_mass_shift_matches_contact_flow_sub_mw_and_updates_inference(tmp_path: Path) -> None:
    """Stage Review #3 §3.D counterexample: shifting 0.100 kg Cu from mid -> hot at constant total Cu.

    Before Mini-PR #44C, replay ignored per-zone Cu masses (0.0 W change in Q2) and diverged from
    contact_flow by ~0.30-0.60 W while still reporting status='resolved'. Now BOTH 4-node and 3-zone
    passports agree with contact_flow to < 1 mW (<= 1 uW on exact H_table) and propagate the shift.
    """
    # 1. 4-node (T_heater present): nominal (0.052 / 0.120 / 0.620 / 0.180) vs shifted (+0.100 mid -> hot)
    j_nom, p_nom = _build_zone_shift_journal_and_passport(
        cu_hot_kg=0.120, cu_mid_kg=0.620, cu_tail_kg=0.180, cu_htr_kg=0.052, include_t_heater=True
    )
    j_shf, p_shf = _build_zone_shift_journal_and_passport(
        cu_hot_kg=0.220, cu_mid_kg=0.520, cu_tail_kg=0.180, cu_htr_kg=0.052, include_t_heater=True
    )
    s_nom = run_journal_shadow_replay_objects(j_nom, p_nom, tmp_path / "nom_4node", target_window_s=10.0)
    s_shf = run_journal_shadow_replay_objects(j_shf, p_shf, tmp_path / "shf_4node", target_window_s=10.0)

    assert s_shf["fixture_mass_cu_kg"] == pytest.approx(0.972, abs=1e-12)
    assert s_shf["cu_node0_kg"] == pytest.approx(0.052, abs=1e-12)
    assert s_shf["effective_cu_node0_kg"] == pytest.approx(0.052, abs=1e-12)
    assert s_shf["effective_cu_mass_by_zone"]["Tf_top"] == pytest.approx(0.220, abs=1e-12)
    assert s_shf["effective_cu_mass_by_zone"]["Tf_mid"] == pytest.approx(0.520, abs=1e-12)
    assert s_shf["effective_cu_mass_by_zone"]["Tf_bot"] == pytest.approx(0.180, abs=1e-12)

    cf_shf = s_shf["contact_flow_comparison"]
    assert cf_shf["status"] == "resolved"
    assert cf_shf["paired"] is True
    assert cf_shf["numeric_agreement_passed"] is True
    assert cf_shf["n_exact_paired_windows"] >= 2
    assert cf_shf["max_abs_diff_w"] < 1e-3
    assert cf_shf["max_abs_diff_measurable_comb_w"] == pytest.approx(cf_shf["max_abs_diff_w"], abs=1e-15)

    # Shifting 0.100 kg from mid (dT/dt = -0.10 K/s) to hot (dT/dt = -0.25 K/s) MUST change Q2 estimates
    q2_delta = max(
        abs(a - b)
        for a, b in zip(s_nom["retrospective"]["q2_mean_w"], s_shf["retrospective"]["q2_mean_w"])
    )
    assert q2_delta > 0.5, f"Expected real Q2 shift from 0.100 kg Cu zone move, got {q2_delta}"

    # 2. Exact H_table parity on shifted 4-node passport: < 0.1 mW
    j_h, p_h = _build_zone_shift_journal_and_passport(
        cu_hot_kg=0.220,
        cu_mid_kg=0.520,
        cu_tail_kg=0.180,
        cu_htr_kg=0.052,
        include_t_heater=True,
        use_h_table=True,
    )
    s_h = run_journal_shadow_replay_objects(j_h, p_h, tmp_path / "shf_htable", target_window_s=10.0)
    assert s_h["contact_flow_comparison"]["status"] == "resolved"
    assert s_h["contact_flow_comparison"]["max_abs_diff_w"] < 1e-4

    # 3. 3-zone C1 passport (NO T_heater part: 0.272 / 0.520 / 0.180, cu_node0_kg == 0.0)
    j_3z, p_3z = _build_zone_shift_journal_and_passport(
        cu_hot_kg=0.272,
        cu_mid_kg=0.520,
        cu_tail_kg=0.180,
        cu_htr_kg=0.0,
        include_t_heater=False,
    )
    s_3z = run_journal_shadow_replay_objects(j_3z, p_3z, tmp_path / "shf_3zone", target_window_s=10.0)
    assert s_3z["cu_node0_kg"] == pytest.approx(0.0, abs=1e-12)
    assert s_3z["effective_cu_node0_kg"] == pytest.approx(0.0, abs=1e-12)
    assert s_3z["effective_cu_mass_by_zone"]["Tf_top"] == pytest.approx(0.272, abs=1e-12)
    assert s_3z["contact_flow_comparison"]["status"] == "resolved"
    assert s_3z["contact_flow_comparison"]["paired"] is True
    assert s_3z["contact_flow_comparison"]["numeric_agreement_passed"] is True
    assert s_3z["contact_flow_comparison"]["max_abs_diff_w"] < 1e-3


def test_contact_flow_numeric_agreement_gate_catches_mismatch_never_resolved(tmp_path: Path) -> None:
    """Deliberate enthalpy disagreement MUST set status='numeric_mismatch' and numeric_agreement_passed=False."""
    # Scale cu_hot_zone cp_table by +4.5% (still passes 5% NIST copper classifier, yet creates real > 50 mW mismatch!)
    j_mis, p_mis = _build_zone_shift_journal_and_passport(
        cu_hot_kg=0.220,
        cu_mid_kg=0.520,
        cu_tail_kg=0.180,
        cu_htr_kg=0.052,
        include_t_heater=True,
        hot_cp_scale=1.045,
    )
    s_mis = run_journal_shadow_replay_objects(j_mis, p_mis, tmp_path / "mis_4p5pct", target_window_s=10.0)
    cf = s_mis["contact_flow_comparison"]
    assert cf["paired"] is True
    assert cf["n_exact_paired_windows"] >= 2
    assert cf["max_abs_diff_w"] > 0.05
    assert cf["numeric_agreement_passed"] is False
    assert cf["status"] == "numeric_mismatch"
    assert cf["status"] != "resolved"
    assert str(cf["unresolved_reason"]).startswith("max_abs_diff_exceeds_tol:")
    assert cf["n_windows_exceeding_agreement_tol"] >= 1

    # Also test custom strict tolerance catching sub-mW discrepancy
    j_ok, p_ok = _build_zone_shift_journal_and_passport(
        cu_hot_kg=0.220, cu_mid_kg=0.520, cu_tail_kg=0.180, cu_htr_kg=0.052, include_t_heater=True
    )
    s_tight = run_journal_shadow_replay_objects(
        j_ok,
        p_ok,
        tmp_path / "tight_tol",
        target_window_s=10.0,
        contact_flow_agreement_tol_w=1e-4,
    )
    assert s_tight["contact_flow_comparison"]["paired"] is True
    assert s_tight["contact_flow_comparison"]["numeric_agreement_passed"] is False
    assert s_tight["contact_flow_comparison"]["status"] == "numeric_mismatch"

    # Invalid contact_flow_agreement_tol_w fails closed
    for bad_tol in (0.0, -1e-3, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="contact_flow_agreement_tol_w"):
            run_journal_shadow_replay_objects(
                j_ok,
                p_ok,
                tmp_path / f"bad_tol_{bad_tol!r}",
                contact_flow_agreement_tol_w=bad_tol,  # type: ignore[arg-type]
            )


def test_stress14_capacity_helpers_match_full_inventory_zero_underestimation() -> None:
    """Stage Review #3 §3.D counterexample 2: stress_14 @ 4.5 K gives exact 0.681606 J/K (was 0.415151 / -39.09%)."""
    sc14 = {s.scenario_id: s for s in make_benchmark_scenarios()}["stress_14_ss304_bom_cold"]
    cfg = PlantConfig()
    plant = CoupledCryoPlant(sc14, cfg)
    true_c_4p5 = sum(
        plant._m_cu[i] * copper_cp_j_per_kg_k(4.5) + plant._m_ss[i] * ss304_cp_j_per_kg_k(4.5)
        for i in range(5)
    )
    assert true_c_4p5 == pytest.approx(0.681606, abs=1e-6)

    noise14 = NoiseModelConfig(
        ss304_fixture_kg=0.020,
        ss304_tf_mid_kg=0.0856,
        ss304_stage2_kg=0.120,
    )
    planner = Oed2Planner(noise_config=noise14)
    planner.reset(cfg)
    bel = planner.belief()
    st_iso = replace(
        plant.state(),
        t2_latest_k=4.5,
        tf_top_latest_k=4.5,
        tf_mid_latest_k=4.5,
        tf_bot_latest_k=4.5,
        heater_temp_est_k=4.5,
    )

    c_upd = planner._local_updated_capacity_j_per_k(4.5, bel)
    c_path = planner._local_path_capacity_j_per_k(st_iso, bel)
    c_eval = _local_updated_capacity_for_settlement(4.5, bel, cfg, noise_config=noise14)

    assert c_upd == pytest.approx(true_c_4p5, rel=0.0, abs=1e-12)
    assert c_path == pytest.approx(true_c_4p5, rel=0.0, abs=1e-12)
    assert c_eval == pytest.approx(true_c_4p5, rel=0.0, abs=1e-12)

    # Non-isothermal check with BOTH explicit as-built Cu zones AND per-zone SS304 masses
    noise_noniso = NoiseModelConfig(
        cu_node0_kg=0.060,
        cu_tf_top_kg=0.220,
        cu_tf_mid_kg=0.512,
        cu_tf_bot_kg=0.180,
        ss304_fixture_kg=0.025,
        ss304_tf_top_kg=0.015,
        ss304_tf_mid_kg=0.0856,
        ss304_tf_bot_kg=0.010,
        ss304_stage2_kg=0.120,
    )
    planner_ni = Oed2Planner(noise_config=noise_noniso)
    planner_ni.reset(cfg)
    bel_ni = planner_ni.belief()
    st_ni = replace(
        plant.state(),
        heater_temp_est_k=24.0,
        tf_top_latest_k=18.0,
        tf_mid_latest_k=12.0,
        tf_bot_latest_k=7.5,
        t2_latest_k=4.5,
    )
    expected_path_ni = (
        0.060 * copper_cp_j_per_kg_k(24.0)
        + 0.025 * ss304_cp_j_per_kg_k(24.0)
        + 0.220 * copper_cp_j_per_kg_k(18.0)
        + 0.015 * ss304_cp_j_per_kg_k(18.0)
        + 0.512 * copper_cp_j_per_kg_k(12.0)
        + 0.0856 * ss304_cp_j_per_kg_k(12.0)
        + 0.180 * copper_cp_j_per_kg_k(7.5)
        + 0.010 * ss304_cp_j_per_kg_k(7.5)
        + float(cfg.assembly_prior.stage2_mass_cu_kg_mean) * copper_cp_j_per_kg_k(4.5)
        + 0.120 * ss304_cp_j_per_kg_k(4.5)
    )
    assert planner_ni._local_path_capacity_j_per_k(st_ni, bel_ni) == pytest.approx(
        expected_path_ni, rel=0.0, abs=1e-12
    )

    # Settlement env-displacement recomputation uses noise_config (not hardcoded 0.100 kg)
    scr_recent = [(0.0, 50.0), (60.0, 50.0)]
    t1_recent = [(0.0, 40.0), (60.0, 40.0)]
    tf_recent = [(0.0, 4.52), (30.0, 4.51), (60.0, 4.50)]
    env_nom = _recompute_env_displacement_upper_k(
        bel, cfg, scr_recent=scr_recent, t1_recent=t1_recent, tf_recent=tf_recent, recomp_t_min=4.5
    )
    env_s14 = _recompute_env_displacement_upper_k(
        bel,
        cfg,
        scr_recent=scr_recent,
        t1_recent=t1_recent,
        tf_recent=tf_recent,
        recomp_t_min=4.5,
        noise_config=noise14,
    )
    assert env_s14 / env_nom == pytest.approx(true_c_4p5 / 0.415151, rel=1e-4)


def test_validation_unmapped_cu_provenance_digest_and_default_bit_invariance() -> None:
    """Fail-closed validation on NoiseModelConfig/passport Cu zones + provenance digest + bit-for-bit defaults."""
    # 1. NoiseModelConfig validation
    for bad in (True, np.bool_(True), -0.01, float("nan"), float("inf"), "0.2"):
        with pytest.raises(ValueError, match="cu_tf_top_kg"):
            NoiseModelConfig(cu_tf_top_kg=bad, cu_tf_mid_kg=0.5, cu_tf_bot_kg=0.2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="together"):
        NoiseModelConfig(cu_tf_top_kg=0.2)
    with pytest.raises(ValueError, match="together"):
        NoiseModelConfig(cu_node0_kg=0.052)
    with pytest.raises(ValueError, match="strictly positive"):
        NoiseModelConfig(cu_node0_kg=0.0, cu_tf_top_kg=0.0, cu_tf_mid_kg=0.0, cu_tf_bot_kg=0.0)

    # C1FixtureMasses.from_zone_masses accepts np.float32 and rejects negative/bool
    fm = C1FixtureMasses.from_zone_masses(
        cu_hot_kg=np.float32(0.272),  # type: ignore[arg-type]
        cu_mid_kg=0.520,
        cu_tail_kg=0.180,
        ss304_kg=0.0,
        ss304_mid_kg=0.0856,
    )
    assert fm.cu_hot_kg == pytest.approx(0.272, abs=1e-6)
    with pytest.raises(ValueError, match="cu_hot_kg"):
        C1FixtureMasses.from_zone_masses(cu_hot_kg=-0.1, cu_mid_kg=0.5, cu_tail_kg=0.2)

    # 2. Unmapped copper_ofhc channel fails closed unless provisional_prior_masses=True
    cu_cp_model, _, _ = _nist_models()
    bad_passport: dict[str, Any] = {
        "parts": [
            {"id": "cu_mid", "mass_kg": 0.620, "temperature_channel": "Tf_mid", "model": cu_cp_model},
            {"id": "cu_bad", "mass_kg": 0.150, "temperature_channel": "T_screen", "model": cu_cp_model},
        ]
    }
    cmap = {"Tf_mid": "Tf_mid", "T_screen": "T_screen"}
    with pytest.raises(ValueError, match="unmapped_cu_temperature_channel"):
        _translate_passport_inventory(
            passport=bad_passport, channel_map=cmap, provisional_prior_masses=False
        )
    inv_prov = _translate_passport_inventory(
        passport=bad_passport, channel_map=cmap, provisional_prior_masses=True
    )
    assert "PROVISIONAL_UNMAPPED_CU_CHANNEL" in str(inv_prov["provisional_stamp"])
    assert len(inv_prov["unmapped_cu_parts"]) == 1

    # 3. Provenance digest distinguishes shifted Cu zone masses at constant total Cu
    cfg = PlantConfig()
    est = SequentialBayesianEstimator(cfg)
    bel = est.snapshot()
    ledger = ObservationLedger()
    nm_a = NoiseModelConfig(cu_node0_kg=0.052, cu_tf_top_kg=0.120, cu_tf_mid_kg=0.620, cu_tf_bot_kg=0.180)
    nm_b = NoiseModelConfig(cu_node0_kg=0.052, cu_tf_top_kg=0.220, cu_tf_mid_kg=0.520, cu_tf_bot_kg=0.180)
    d_a = compute_provenance_digests(
        ledger=ledger, applied_powers=[], config=cfg, belief=bel, noise_config=nm_a
    )
    d_b = compute_provenance_digests(
        ledger=ledger, applied_powers=[], config=cfg, belief=bel, noise_config=nm_b
    )
    assert d_a["noise_digest"] != d_b["noise_digest"]
    assert d_a["provenance_digest"] != d_b["provenance_digest"]

    # 4. Default bit-for-bit invariance when cu_*_kg are None vs explicit nominal fractions
    m0, m1, m2, m3 = resolve_fixture_cu_masses(0.972, NoiseModelConfig())
    assert (m0, m1, m2, m3) == (0.052, pytest.approx(0.120, abs=1e-15), 0.620, 0.180)
    nm_def = NoiseModelConfig()
    p_def = Oed2Planner(noise_config=nm_def)
    p_def.reset(cfg)
    assert p_def._local_updated_capacity_j_per_k(4.5, p_def.belief()) == pytest.approx(
        0.415151, abs=1e-6
    )
    assert _local_updated_capacity_for_settlement(4.5, p_def.belief(), cfg) == pytest.approx(
        0.415151, abs=1e-6
    )
    sc0 = make_benchmark_scenarios()[0]
    plant0 = CoupledCryoPlant(sc0, cfg)
    g_def = predict_information_gain(
        p_def.belief(),
        1.0,
        12.0,
        plant0.state(),
        config=cfg,
        posterior_cov=p_def.estimator.posterior_cov,
        prior=p_def.estimator.prior,
        noise_params=nm_def,
    )
    g_exp = predict_information_gain(
        p_def.belief(),
        1.0,
        12.0,
        plant0.state(),
        config=cfg,
        posterior_cov=p_def.estimator.posterior_cov,
        prior=p_def.estimator.prior,
        noise_params=nm_a,
    )
    assert g_def.sd_reduction_rms_w == pytest.approx(g_exp.sd_reduction_rms_w, rel=0.0, abs=1e-12)
    assert g_def.predicted_t2_end_k == pytest.approx(g_exp.predicted_t2_end_k, rel=0.0, abs=1e-12)


def test_audit_p1_p2_seam_rebind_stress14_int_float_digest_and_nonfinite_cf_diff() -> None:
    """Cross-audit regressions: P1-1 stress_14 1-tick seam re-bind, P2-1 int/float noise_digest, P2-2 NaN diff."""
    # P2-1: int and float mass fields canonicalize to float and produce identical noise_digest
    cfg = PlantConfig()
    est_base = SequentialBayesianEstimator(cfg)
    bel_base = est_base.snapshot()
    empty_ledger = ObservationLedger()
    nm_int = NoiseModelConfig(
        cu_node0_kg=0,
        cu_tf_top_kg=1,
        cu_tf_mid_kg=2,
        cu_tf_bot_kg=0,
        ss304_fixture_kg=0,
        ss304_tf_top_kg=0,
        ss304_tf_mid_kg=1,
        ss304_tf_bot_kg=0,
        ss304_stage2_kg=0,
    )
    nm_flt = NoiseModelConfig(
        cu_node0_kg=0.0,
        cu_tf_top_kg=1.0,
        cu_tf_mid_kg=2.0,
        cu_tf_bot_kg=0.0,
        ss304_fixture_kg=0.0,
        ss304_tf_top_kg=0.0,
        ss304_tf_mid_kg=1.0,
        ss304_tf_bot_kg=0.0,
        ss304_stage2_kg=0.0,
    )
    for fname in ("cu_node0_kg", "cu_tf_top_kg", "cu_tf_mid_kg", "cu_tf_bot_kg", "ss304_tf_mid_kg"):
        assert type(getattr(nm_int, fname)) is float
    d_int = compute_provenance_digests(
        ledger=empty_ledger, applied_powers=[], config=cfg, belief=bel_base, noise_config=nm_int
    )
    d_flt = compute_provenance_digests(
        ledger=empty_ledger, applied_powers=[], config=cfg, belief=bel_base, noise_config=nm_flt
    )
    assert d_int["noise_digest"] == d_flt["noise_digest"]
    assert d_int["provenance_digest"] == d_flt["provenance_digest"]

    # P2-2: NaN / Inf NOT in position 0 MUST fail closed (Python max([1e-4, nan]) == 1e-4 trap!)
    for bad_diffs in ([1e-4, float("nan")], [1e-4, 2e-4, float("inf")], [float("nan"), 1e-4]):
        st, reason, passed, med_d, max_d, n_exc = _summarize_contact_flow_agreement(
            bad_diffs,
            cf_paired=True,
            cf_tol_w=1e-2,
            inventory_unsupported_or_unconfirmed=False,
            n_unresolved=0,
            has_sealed_windows=True,
        )
        assert st == "numeric_mismatch"
        assert passed is False
        assert reason == "nonfinite_abs_diff"
        assert med_d is None
        assert max_d is None
        assert n_exc == 1

    # P1-1: 1-tick BASE_SETTLED -> RUN_COMPLETE seam re-bind on stress_14 passes noise_config
    # to _recompute_env_displacement_upper_k(frozen_descent, ...) without false 64% mismatch block!
    sc14 = {s.scenario_id: s for s in make_benchmark_scenarios()}["stress_14_ss304_bom_cold"]
    cfg14 = PlantConfig(dt_control_s=0.2, max_horizon_s=600.0, t_init_k=5.0)
    noise14 = NoiseModelConfig(ss304_fixture_kg=0.020, ss304_tf_mid_kg=0.0856, ss304_stage2_kg=0.120)
    plant14 = CoupledCryoPlant(sc14, cfg14)
    est14 = SequentialBayesianEstimator(cfg14, noise=noise14)
    p_cfg14 = PlannerConfig(settle_block_s=60.0, settle_drift_tol_k=0.010, settle_env_tol_k=0.005)

    # Build clean settled 240 s zero-load tail (t_0=0.0, t_B=240.0, t_stop=240.2) with gentle Tf_top cooling
    t_b = 240.0
    t_stop = 240.2
    ledger14 = ObservationLedger()
    cid = 1
    applied_p: list[tuple[float, float]] = []
    branch_p: list[tuple[float, float, float]] = []
    for k in range(1202):  # 0.0 .. 240.2 s at 0.2 s
        tk = round(0.2 * k, 6)
        applied_p.append((tk, 0.0))
        branch_p.append((tk, 0.0, 0.0))
        if k % 5 == 0:  # 1 Hz sensors
            tf_val = 4.540 - 0.0001 * tk  # gentle 0.1 mK/s cooling -> non-zero C_fix_cold * dTf/dt!
            evs = [
                InputEvent(
                    channel="T2",
                    conversion_id=cid,
                    sample_time_s=tk,
                    available_time_s=tk,
                    aperture_s=0.1,
                    value=3.200,
                    unit="K",
                    quality="good",
                ),
                InputEvent(
                    channel="Tf_top",
                    conversion_id=cid + 1,
                    sample_time_s=tk,
                    available_time_s=tk,
                    aperture_s=0.1,
                    value=tf_val,
                    unit="K",
                    quality="good",
                ),
                InputEvent(
                    channel="T1",
                    conversion_id=cid + 2,
                    sample_time_s=tk,
                    available_time_s=tk,
                    aperture_s=0.1,
                    value=42.0,
                    unit="K",
                    quality="good",
                ),
                InputEvent(
                    channel="T_screen",
                    conversion_id=cid + 3,
                    sample_time_s=tk,
                    available_time_s=tk,
                    aperture_s=0.1,
                    value=55.0,
                    unit="K",
                    quality="good",
                ),
            ]
            evs.extend(
                InputEvent(channel, cid + offset, tk, tk, 0.0, value, "W")
                for channel, offset, value in (("P_a", 4, 1e-5), ("P_b", 5, -1e-5))
            )
            cid += 6
            ledger14.ingest(evs, tk)

    # Advance the plant and its ADC clocks together. The synthetic tail owns
    # the journal up to t_stop, so drain the simulator's earlier deliveries.
    assert plant14.advance(0.0, dt_s=t_stop, actuator_mode="TRACK").now_s == t_stop
    plant14.observe()

    # Sync estimator snapshot to simulate 1-tick seam: settlement_belief (at t_B, convs=N-1) vs frozen_descent (at t_stop, convs=N)
    raw_bel = est14.snapshot()
    frozen_bel = replace(raw_bel, now_s=t_stop, unique_conversions=100)
    settle_bel = replace(raw_bel, now_s=t_b, unique_conversions=99)

    # Recompute exact stress_14 env_u so validate_settlement_witness succeeds
    scr_rec = [(round(float(k), 6), 55.0) for k in range(180, 241)]
    t1_rec = [(round(float(k), 6), 42.0) for k in range(180, 241)]
    tf_rec = [(round(float(k), 6), 4.540 - 0.0001 * float(k)) for k in range(180, 241)]
    env_u_s14 = _recompute_env_displacement_upper_k(
        settle_bel,
        cfg14,
        scr_recent=scr_rec,
        t1_recent=t1_rec,
        tf_recent=tf_rec,
        recomp_t_min=3.200,
        noise_config=noise14,
    )
    env_u_wrong = _recompute_env_displacement_upper_k(
        settle_bel,
        cfg14,
        scr_recent=scr_rec,
        t1_recent=t1_rec,
        tf_recent=tf_rec,
        recomp_t_min=3.200,
        noise_config=None,
    )
    assert abs(env_u_s14 - env_u_wrong) / env_u_wrong > 0.50, "Expected >50% stress_14 capacity gap"

    # Compute exact 2-block SE via validate_settlement_witness baseline check
    sw_probe = SettlementWitness(
        settled=True,
        status="settled",
        t_min_initial_k=3.200,
        t_min_initial_sd_k=1e-4,
        t_raw_min_k=3.200,
        block_drift_k=0.0,
        block_drift_upper_95_k=1.6448536269514722 * 1e-4,
        env_displacement_upper_k=env_u_s14,
        zero_load_duration_s=240.0,
        branch_a_off_confirmed=True,
        branch_b_off_confirmed=True,
        t1_at_settle_k=42.0,
        t_screen_at_settle_k=55.0,
        reason="settled",
    )
    lc_ev = {
        "zero_confirmed_s": 0.0,
        "base_settled_s": t_b,
        "stop_time_s": t_stop,
        "phases_seen": ("PRE_ENGAGE", "ACTIVE_CONTINUOUS_HEATING", "TERMINAL_RAMP_DOWN", "ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED", "RUN_COMPLETE"),
        "trip_count": 0,
    }
    # Derive exact canonical witness SE from validate_settlement_witness once
    # (for constant T2=3.200 K, OU+white block-diff SE is deterministic)
    from formal.adaptive_oed.planner import _ou_block_diff_se_k

    se_diff, se_mean_2b = _ou_block_diff_se_k(
        120.0,
        [(float(k), 3.200) for k in range(120)],
        [(float(k), 3.200) for k in range(120, 241)],
        ou_k=noise14.ou_k,
        ou_tau_s=noise14.ou_tau_s,
        white_k=noise14.white_k,
    )
    sw_exact = replace(
        sw_probe,
        t_min_initial_sd_k=se_mean_2b,
        block_drift_upper_95_k=1.6448536269514722 * se_diff,
    )
    completion_check = {
        "config": cfg14,
        "planner_config": p_cfg14,
        "noise_config": noise14,
        "ledger": ledger14,
        "applied_powers": applied_p,
        "branch_powers": branch_p,
        "lifecycle_events": lc_ev,
        "belief": settle_bel,
        "total_time_s": t_stop,
        "require_tail_binding": True,
    }
    assert validate_settlement_witness(sw_exact, **completion_check) == (False, "UNVERIFIED", None)
    # At t_stop the 1 Hz ADCs still report the last conversions from t_B.
    ledger14.ingest(list(ledger14.latest_by_channel().values()), now_s=t_stop)
    ok_v, reason_v, _ = validate_settlement_witness(sw_exact, **completion_check)
    assert ok_v is True, f"Expected valid stress_14 witness, got {reason_v}"

    # Force estimator.snapshot() to return frozen_bel at t_stop so the 1-tick seam re-bind executes!
    est14.snapshot = lambda: frozen_bel  # type: ignore[method-assign]
    res = run_terminal_stationary_shelves_post_freeze(
        plant=plant14,
        ledger=ledger14,
        estimator=est14,
        config=cfg14,
        shelf_powers_w=(0.5,),
        aba_return_check=False,
        shelf_dwell_s=2.0,
        max_shelf_s=4.0,
        slope_limit_k_per_min=10.0,
        tol_w=0.5,
        settlement_witness=sw_exact,
        settlement_belief=settle_bel,
        require_initial_settlement=True,
        planner_config=p_cfg14,
        applied_powers=applied_p,
        branch_powers=branch_p,
        lifecycle_events=lc_ev,
    )
    assert res["initial_settlement_certified"] is True, res["terminal_stationary_controls"]
    assert res["terminal_stationary_controls"]["initial_settlement_failure_reason"] is None
    assert res["terminal_stationary_controls"]["control_heating_allowed"] is True
