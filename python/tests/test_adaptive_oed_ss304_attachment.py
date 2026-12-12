"""Regression suite for channel-attached SS304 fixture mass (Mini-PR A).

Covers:
1. Non-isothermal 4-node shadow replay (`T_heater = 45 - 0.8t`, `Tf_mid = 30 - 0.1t`,
   `ss_fasteners = 0.0856 kg` on `Tf_mid` + `htr_ss = 0.020 kg` on `T_heater`):
   exact `contact_flow` parity `< 1 mW` (was `3.831 W`), plus `Tf_top`/`Tf_bot` zones.
2. `c1-fixture-passport.template.json`-style passport (`0.0856 kg` on `Tf_mid`, `0 kg` on Node 0):
   `ss304_node0_kg == 0.0`, `ss304_mass_by_zone["Tf_mid"] == 0.0856`, `fixture_mass_ss304_kg == 0.0856`,
   plus `NoiseModelConfig` validation and `C1FixtureMasses.ss304_mid_kg` evaluation at `tf_mid_k`.
3. Unmapped SS304 `temperature_channel` (`T_screen` and typo `Tf_midd`):
   fail-closed `ValueError("unmapped_ss304_temperature_channel: ...")` unless
   `provisional_prior_masses=True` (which stamps `PROVISIONAL_UNMAPPED_SS304_CHANNEL`).
4. End-to-end `dev_01_nominal` with `ss304_fasteners_kg_override=0.0856`:
   physical split (`ss304_fixture_kg=0.020, ss304_tf_mid_kg=0.0856`) recovers
   `|cu_cp_scale - 1.0| < 0.02`, `|G_htr - 0.85| < 0.05`, `NIS in [0.8, 1.15]`,
   and bit-for-bit `0.0` invariance when `ss304_tf_{top,mid,bot}_kg == 0.0`.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "python" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.contracts import ObservationLedger, PlantConfig
from formal.adaptive_oed.inference import (
    IDX_CP_SCALE,
    IDX_LN_HEATER_G,
    NoiseModelConfig,
    SequentialBayesianEstimator,
    build_prior_from_assembly,
    predict_information_gain,
    solve_map_laplace,
)
from formal.adaptive_oed.physics import (
    C1FixtureMasses,
    specific_enthalpy_j_kg,
    specific_heat_j_kg_k,
)
from formal.adaptive_oed.planner import Oed2Planner, PlannerConfig
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import (
    _resolve_ss304_attachment,
    _translate_passport_inventory,
    run_journal_shadow_replay_objects,
)


def _nist_cp_tables() -> tuple[list[float], list[float], list[float]]:
    t_dense = [float(x) for x in np.linspace(3.0, 315.0, 625)]
    cu_cp = [float(specific_heat_j_kg_k("copper_ofhc", t)) for t in t_dense]
    ss_cp = [float(specific_heat_j_kg_k("ss304", t)) for t in t_dense]
    return t_dense, cu_cp, ss_cp


def _build_non_isothermal_4node_journal_and_passport(
    *,
    ss_parts: list[dict[str, Any]],
    duration_s: float = 36.0,
    dt_s: float = 1.0,
    power_w: float = 4.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t_dense, cu_cp, _ = _nist_cp_tables()
    ch_meta: dict[str, Any] = {
        ch: {
            "unit": "K",
            "location": ch,
            "reconstruction": "linear",
            "max_gap_s": 5.0,
            "aperture_model": "point",
        }
        for ch in ("T2", "T1", "Tf_hot", "Tf_mid", "Tf_tail", "T_screen", "T_heater")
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
            "T_heater": 45.0 - 0.8 * tk,
            "Tf_hot": 34.0 - 0.20 * tk,
            "Tf_mid": 30.0 - 0.10 * tk,
            "Tf_tail": 27.0 - 0.06 * tk,
            "T2": 22.0 - 0.06 * tk,
            "T1": 75.0 - 0.05 * tk,
            "T_screen": 85.0,
            "U_A": u_a,
            "I_A": i_a,
        }
        for ch, val in vals.items():
            records.append(
                {
                    "channel": ch,
                    "t_s": tk,
                    "aperture_start_s": tk,
                    "aperture_end_s": tk,
                    "available_at_s": tk,
                    "value": float(val),
                    "quality": "good",
                }
            )

    journal = {
        "schema_version": 1,
        "run_id": "non_iso_4node_ss304",
        "assembly_id": "non_iso_4node_ss304",
        "origin": {"kind": "test_only", "description": "Non-isothermal 4-node SS304 attachment test"},
        "snapshot": {
            "assembly": "non_iso_4node_ss304",
            "scheme": "synthetic",
            "calibration": {"aperture": "point"},
            "software": "pytest",
            "clock": {"epoch": "0", "unit": "s", "monotonic": True},
        },
        "channels": ch_meta,
        "records": records,
        "commands": [],
    }
    cu_parts = [
        {
            "id": "htr_cu",
            "mass_kg": 0.052,
            "temperature_channel": "T_heater",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
            "source": "pytest",
        },
        {
            "id": "cu_hot_zone",
            "mass_kg": 0.120,
            "temperature_channel": "Tf_hot",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
            "source": "pytest",
        },
        {
            "id": "cu_mid_zone",
            "mass_kg": 0.620,
            "temperature_channel": "Tf_mid",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
            "source": "pytest",
        },
        {
            "id": "cu_tail_zone",
            "mass_kg": 0.180,
            "temperature_channel": "Tf_tail",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
            "source": "pytest",
        },
    ]
    passport = {
        "schema_version": 1,
        "assembly_id": "non_iso_4node_ss304",
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": [*cu_parts, *ss_parts],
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
        "background": {"status": "unknown", "constant_W": None, "source": "pytest"},
        "field_correction": {"status": "test_only", "constant_W": 0.0, "source": "pytest"},
        "uncertainty": {"kind": "unknown", "parameters": []},
        "window_lengths_s": [10],
        "step_s": 10,
        "start_s": 0,
        "end_s": duration_s,
    }
    return journal, passport


def test_ss304_non_isothermal_4node_shadow_replay_matches_contact_flow_sub_mw(tmp_path: Path) -> None:
    """Regression 1: Non-isothermal 4-node shadow replay with Tf_mid & Node-0 SS304 matches contact_flow < 1 mW."""
    t_dense, _, ss_cp = _nist_cp_tables()
    ss_parts = [
        {
            "id": "htr_ss",
            "mass_kg": 0.020,
            "temperature_channel": "T_heater",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
            "source": "pytest",
        },
        {
            "id": "ss_fasteners",
            "mass_kg": 0.0856,
            "temperature_channel": "Tf_mid",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
            "source": "pytest",
        },
    ]
    journal, passport = _build_non_isothermal_4node_journal_and_passport(ss_parts=ss_parts)
    summary = run_journal_shadow_replay_objects(
        journal,
        passport,
        tmp_path / "non_iso_mid_and_node0",
        target_window_s=10.0,
    )
    inv = summary["inventory_translation"]
    assert inv["provisional_stamp"] is None
    assert inv["ss304_node0_kg"] == pytest.approx(0.020, abs=1e-12)
    assert inv["ss304_mass_by_zone"]["Tf_mid"] == pytest.approx(0.0856, abs=1e-12)
    assert inv["ss304_mass_by_zone"]["Tf_top"] == 0.0
    assert inv["ss304_mass_by_zone"]["Tf_bot"] == 0.0
    assert inv["fixture_mass_ss304_kg"] == pytest.approx(0.1056, abs=1e-12)

    cc = summary["contact_flow_comparison"]
    assert cc["n_exact_paired_windows"] >= 2
    assert cc["direct_measured_node0_windows"] == cc["n_exact_paired_windows"]
    assert cc["max_abs_diff_measurable_comb_w"] is not None
    assert cc["max_abs_diff_measurable_comb_w"] < 1e-3, (
        f"Expected < 1 mW contact_flow parity (was 3.831 W), got "
        f"{cc['max_abs_diff_measurable_comb_w']:.6f} W"
    )

    # Also verify non-isothermal Tf_hot (Tf_top) and Tf_tail (Tf_bot) SS304 attachment < 1 mW
    ss_all_zones = [
        *ss_parts,
        {
            "id": "ss_top_clamps",
            "mass_kg": 0.030,
            "temperature_channel": "Tf_hot",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
            "source": "pytest",
        },
        {
            "id": "ss_bot_bolts",
            "mass_kg": 0.040,
            "temperature_channel": "Tf_tail",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
            "source": "pytest",
        },
    ]
    j_all, p_all = _build_non_isothermal_4node_journal_and_passport(ss_parts=ss_all_zones)
    s_all = run_journal_shadow_replay_objects(
        j_all,
        p_all,
        tmp_path / "non_iso_all_zones",
        target_window_s=10.0,
    )
    inv_all = s_all["inventory_translation"]
    assert inv_all["ss304_node0_kg"] == pytest.approx(0.020, abs=1e-12)
    assert inv_all["ss304_mass_by_zone"] == pytest.approx(
        {"Tf_top": 0.030, "Tf_mid": 0.0856, "Tf_bot": 0.040},
        abs=1e-12,
    )
    cc_all = s_all["contact_flow_comparison"]
    assert cc_all["n_exact_paired_windows"] >= 2
    assert cc_all["max_abs_diff_measurable_comb_w"] < 1e-3


def test_ss304_c1_template_passport_routes_fasteners_to_tf_mid_not_node0() -> None:
    """Regression 2: c1-fixture-passport.template.json layout puts 0.0856 kg on Tf_mid & 0 on Node 0."""
    t_dense, cu_cp, ss_cp = _nist_cp_tables()
    passport = {
        "schema_version": 1,
        "assembly_id": "c1_template_style",
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": [
            {
                "id": "cu_hot",
                "mass_kg": 0.172,
                "temperature_channel": "Tf_hot",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
            },
            {
                "id": "cu_mid",
                "mass_kg": 0.620,
                "temperature_channel": "Tf_mid",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
            },
            {
                "id": "cu_tail",
                "mass_kg": 0.180,
                "temperature_channel": "Tf_tail",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
            },
            {
                "id": "ss_fasteners",
                "mass_kg": 0.0856,
                "temperature_channel": "Tf_mid",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
            },
        ],
    }
    inv = _translate_passport_inventory(
        passport=passport,
        channel_map={"Tf_hot": "Tf_top", "Tf_mid": "Tf_mid", "Tf_tail": "Tf_bot"},
        provisional_prior_masses=False,
    )
    assert inv["provisional_stamp"] is None
    assert inv["ss304_node0_kg"] == 0.0
    assert inv["ss304_mass_by_zone"] == {"Tf_top": 0.0, "Tf_mid": 0.0856, "Tf_bot": 0.0}
    assert inv["fixture_mass_ss304_kg"] == pytest.approx(0.0856, abs=1e-12)
    assert inv["unmapped_ss304_parts"] == []

    # NoiseModelConfig validation: finite, >= 0, non-bool for all SS304 fields
    nm = NoiseModelConfig(ss304_fixture_kg=0.0, ss304_tf_top_kg=0.01, ss304_tf_mid_kg=0.0856, ss304_tf_bot_kg=0.02)
    assert nm.ss304_fixture_body_kg == pytest.approx(0.1156, abs=1e-12)
    for bad in (-0.001, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            NoiseModelConfig(ss304_tf_mid_kg=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            NoiseModelConfig(ss304_fixture_kg=bad)  # type: ignore[arg-type]

    # C1FixtureMasses.ss304_mid_kg evaluates at tf_mid_k (NOT tf_hot_k!)
    fm_base = C1FixtureMasses(ss304_fasteners_kg=0.020, ss304_mid_kg=0.0)
    fm_mid = C1FixtureMasses(ss304_fasteners_kg=0.020, ss304_mid_kg=0.0856)
    dh_expected = 0.0856 * specific_enthalpy_j_kg("ss304", 30.0)
    assert fm_mid.enthalpy_j(45.0, 30.0, 25.0) - fm_base.enthalpy_j(45.0, 30.0, 25.0) == pytest.approx(
        dh_expected, abs=1e-12
    )
    dcp_expected = 0.0856 * specific_heat_j_kg_k("ss304", 30.0)
    assert fm_mid.heat_capacity_j_per_k(30.0) - fm_base.heat_capacity_j_per_k(30.0) == pytest.approx(
        dcp_expected, abs=1e-12
    )


def test_ss304_unmapped_temperature_channel_fails_closed_unless_provisional() -> None:
    """Regression 3: Unmapped SS304 channel (`T_screen` or typo) fails closed unless provisional."""
    t_dense, cu_cp, ss_cp = _nist_cp_tables()
    for bad_channel, cmap in (
        ("T_screen", {"Tf_mid": "Tf_mid", "T_screen": "T_screen"}),
        ("Tf_midd", {"Tf_mid": "Tf_mid"}),
    ):
        passport = {
            "schema_version": 1,
            "assembly_id": "unmapped_ss_test",
            "status": "test_only",
            "parts": [
                {
                    "id": "cu_body",
                    "mass_kg": 0.972,
                    "temperature_channel": "Tf_mid",
                    "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
                },
                {
                    "id": "ss_rogue",
                    "mass_kg": 0.050,
                    "temperature_channel": bad_channel,
                    "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
                },
            ],
        }
        with pytest.raises(ValueError, match="unmapped_ss304_temperature_channel"):
            _translate_passport_inventory(
                passport=passport,
                channel_map=cmap,
                provisional_prior_masses=False,
            )

        inv_prov = _translate_passport_inventory(
            passport=passport,
            channel_map=cmap,
            provisional_prior_masses=True,
        )
        assert inv_prov["provisional_stamp"] == "PROVISIONAL_UNMAPPED_SS304_CHANNEL"
        assert inv_prov["ss304_node0_kg"] == 0.0
        assert inv_prov["ss304_mass_by_zone"] == {"Tf_top": 0.0, "Tf_mid": 0.0, "Tf_bot": 0.0}
        assert len(inv_prov["unmapped_ss304_parts"]) == 1
        assert inv_prov["unmapped_ss304_parts"][0]["temperature_channel"] == bad_channel


def test_ss304_dev01_bom_physical_split_recovery_and_zero_body_bit_invariance() -> None:
    """Regression 4: Physical Node-0 + Tf_mid SS304 split recovers cu_cp_scale, G_htr, NIS & 0.0 diff at 0."""
    sc_base = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")

    # Part A: Bit-for-bit 0.0 invariance when ss304_tf_{top,mid,bot}_kg == 0.0
    cfg_short = PlantConfig(dt_control_s=1.0, t_init_k=55.0, max_horizon_s=160.0)
    plant_inv = CoupledCryoPlant(sc_base, cfg_short)
    st_i = plant_inv.state()
    stream_short = []
    for k in range(120):
        evs_i = list(plant_inv.observe())
        stream_short.append((st_i, evs_i))
        st_i = plant_inv.advance(2.5 if k >= 10 else 0.0, cfg_short.dt_control_s)

    prior_short = build_prior_from_assembly(cfg_short.assembly_prior)
    nm_def = NoiseModelConfig(target_window_span_k=cfg_short.target_resolution_k)
    nm_exp0 = NoiseModelConfig(
        target_window_span_k=cfg_short.target_resolution_k,
        ss304_tf_top_kg=0.0,
        ss304_tf_mid_kg=0.0,
        ss304_tf_bot_kg=0.0,
    )
    est_a = SequentialBayesianEstimator(cfg_short, prior=prior_short, noise=nm_def)
    est_b = SequentialBayesianEstimator(cfg_short, prior=prior_short, noise=nm_exp0)
    ld_a, ld_b = ObservationLedger(), ObservationLedger()
    for st_k, evs_k in stream_short:
        est_a.update(st_k, ld_a.ingest(evs_k, st_k.now_s), ld_a)
        est_b.update(st_k, ld_b.ingest(evs_k, st_k.now_s), ld_b)
    assert len(est_a.windows) == len(est_b.windows) >= 4
    assert float(np.max(np.abs(est_a.posterior_mean - est_b.posterior_mean))) == 0.0
    assert float(np.max(np.abs(est_a.raw_posterior_cov - est_b.raw_posterior_cov))) == 0.0
    assert est_a.snapshot().nis_chi2 == est_b.snapshot().nis_chi2
    g_a = predict_information_gain(
        est_a.snapshot(), 2.0, 30.0, stream_short[-1][0],
        posterior_cov=est_a.posterior_cov, posterior_mean=est_a.posterior_mean,
        config=cfg_short, prior=prior_short, noise_params=nm_def,
    )
    g_b = predict_information_gain(
        est_b.snapshot(), 2.0, 30.0, stream_short[-1][0],
        posterior_cov=est_b.posterior_cov, posterior_mean=est_b.posterior_mean,
        config=cfg_short, prior=prior_short, noise_params=nm_exp0,
    )
    assert g_a.predicted_t2_end_k == g_b.predicted_t2_end_k
    assert g_a.predicted_rms_sd_w == g_b.predicted_rms_sd_w

    # Part B: End-to-end dev_01_nominal with ss304_fasteners_kg_override=0.0856 on Node 2 (Tf_mid)
    sc_bom = replace(sc_base, scenario_id="dev_01_ss304_85p6g_mid", ss304_fasteners_kg_override=0.0856)
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=5400.0, target_sd_w=0.15)
    plant = CoupledCryoPlant(sc_bom, cfg)
    ledger = ObservationLedger()
    planner = Oed2Planner(
        planner_config=PlannerConfig(),
        noise_config=NoiseModelConfig(target_window_span_k=cfg.target_resolution_k),
        clock_fn=lambda: 0.0,
    )
    planner.reset(cfg)
    st = plant.state()
    stream: list[tuple[Any, list[Any], float | None]] = []
    for _ in range(5402):
        evs = ledger.ingest(plant.observe(), st.now_s)
        act = planner.step(st, evs, ledger)
        tw_s = float(act.window_decision.duration_s) if act.window_decision is not None else None
        stream.append((st, list(evs), tw_s))
        if (
            (act.stopping_decision and act.stopping_decision.status != "continue")
            or st.done
            or st.now_s >= cfg.max_horizon_s - 1e-9
        ):
            break
        st = plant.advance(act.power_w, cfg.dt_control_s)

    prior = build_prior_from_assembly(cfg.assembly_prior)
    n_k = prior.n_knots

    def _run_map(nm_var: NoiseModelConfig):
        est = SequentialBayesianEstimator(cfg, prior=prior, noise=nm_var, relin_every_windows=999)
        ld = ObservationLedger()
        for st_k, evs_k, tw_k in stream:
            est.update(st_k, ld.ingest(evs_k, st_k.now_s), ld, target_window_s=tw_k)
        return solve_map_laplace(
            windows=est.windows,
            prior=prior,
            noise=nm_var,
            t2_samples_k=list(est._builder.all_t2_values),
            target_resolution_k=cfg.target_resolution_k,
            now_s=float(st.now_s),
            unique_conversions=ld.unique_count,
        )

    # Fixed physical split: 0.020 kg Node-0 sheath + 0.0856 kg Tf_mid fasteners
    sol_fixed = _run_map(
        NoiseModelConfig(
            target_window_span_k=cfg.target_resolution_k,
            ss304_fixture_kg=0.020,
            ss304_tf_mid_kg=0.0856,
        )
    )
    cu_cp_fixed = float(sol_fixed.theta_map[n_k + IDX_CP_SCALE])
    g_htr_fixed = math.exp(float(sol_fixed.theta_map[n_k + IDX_LN_HEATER_G]))
    nis_fixed = float(sol_fixed.snapshot.nis_chi2)
    assert abs(cu_cp_fixed - 1.0) < 0.02, f"Expected |cu_cp_scale - 1.0| < 0.02, got {cu_cp_fixed:.4f}"
    assert abs(g_htr_fixed - 0.85) < 0.05, f"Expected |G_htr - 0.85| < 0.05, got {g_htr_fixed:.4f}"
    assert 0.5 <= nis_fixed <= 1.15, f"Expected E1-window NIS in [0.5, 1.15], got {nis_fixed:.4f}"
    assert sol_fixed.miscalibration_flag is False

    # Negative control: dumping all 0.1056 kg SS304 onto Node 0 severely biases G_htr & NIS
    sol_bug = _run_map(
        NoiseModelConfig(
            target_window_span_k=cfg.target_resolution_k,
            ss304_fixture_kg=0.1056,
            ss304_tf_mid_kg=0.0,
        )
    )
    g_htr_bug = math.exp(float(sol_bug.theta_map[n_k + IDX_LN_HEATER_G]))
    assert abs(g_htr_bug - 0.85) > 0.30, f"Expected severe G_htr bias in Node-0 bug control, got {g_htr_bug:.4f}"
    assert float(sol_bug.snapshot.nis_chi2) > nis_fixed + 0.80
    assert float(sol_bug.nis_fix) > 3.0 * float(sol_fixed.nis_fix)


def test_ss304_audit_p1_p2_validation_provisional_c1_and_channel_map_precedence(
    tmp_path: Path,
) -> None:
    """Audit P1-1, P1-2, P2-1, P2-2 regressions: strict mass validation, provisional C1 SS304, precedence, np.number."""
    # P1-1: C1FixtureMasses & scaled_to_cu_mass reject negative, NaN, Inf, bool, np.bool_
    for bad in (-0.5, float("nan"), float("inf"), True, False, np.bool_(True)):
        with pytest.raises(ValueError):
            C1FixtureMasses(ss304_mid_kg=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            C1FixtureMasses(cu_mid_kg=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            C1FixtureMasses.scaled_to_cu_mass(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            C1FixtureMasses.scaled_to_cu_mass(0.972, ss304_kg=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            C1FixtureMasses.scaled_to_cu_mass(0.972, ss304_mid_kg=bad)  # type: ignore[arg-type]

    # P2-2: NoiseModelConfig accepts numpy numeric scalars (np.float32/np.int64) while rejecting np.bool_
    nm_np = NoiseModelConfig(
        ss304_fixture_kg=np.float32(0.020),  # type: ignore[arg-type]
        ss304_tf_mid_kg=np.float32(0.0856),  # type: ignore[arg-type]
        ss304_tf_bot_kg=np.int64(0),  # type: ignore[arg-type]
    )
    assert nm_np.ss304_tf_mid_kg == pytest.approx(0.0856, abs=1e-6)
    with pytest.raises(ValueError):
        NoiseModelConfig(ss304_tf_mid_kg=np.bool_(True))  # type: ignore[arg-type]

    # P2-1: Explicit channel_map target takes precedence over raw channel name
    assert _resolve_ss304_attachment("T_heater", "Tf_top") == "Tf_top"
    assert _resolve_ss304_attachment("T_heater", None) == "Node0"
    assert _resolve_ss304_attachment("Tf_mid", "T_heater") == "Node0"
    assert _resolve_ss304_attachment("Tf_mid", "T_screen") is None

    # P1-2: Real C1-style passport with unsupported ceramic `heaters_body` + confirmed 0.0856 kg
    # `ss_fasteners` on Tf_mid under provisional_prior_masses=True MUST preserve 0.0856 kg on Tf_mid
    # (and 0.0 kg on Node 0) instead of discarding confirmed fasteners back to default 0.020 kg Node 0!
    t_dense, _, ss_cp = _nist_cp_tables()
    ss_and_ceramic = [
        {
            "id": "ss_fasteners",
            "mass_kg": 0.0856,
            "temperature_channel": "Tf_mid",
            "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
            "source": "c1_template",
        },
        {
            "id": "heaters_body",
            "mass_kg": 0.015,
            "temperature_channel": "Tf_hot",
            "model": {
                "kind": "cp_table",
                "T_K": t_dense,
                "cp_J_kg_K": [700.0 for _ in t_dense],
            },
            "source": "c1_ceramic_unsupported",
        },
    ]
    j_c1, p_c1 = _build_non_isothermal_4node_journal_and_passport(ss_parts=ss_and_ceramic)
    s_c1 = run_journal_shadow_replay_objects(
        j_c1,
        p_c1,
        tmp_path / "provisional_c1_ceramic_with_confirmed_ss304",
        provisional_prior_masses=True,
        target_window_s=10.0,
    )
    assert s_c1["provisional_stamp"] == "PROVISIONAL_UNSUPPORTED_MATERIAL_MODEL"
    assert s_c1["effective_ss304_node0_kg"] == 0.0
    assert s_c1["effective_ss304_mass_by_zone"]["Tf_mid"] == pytest.approx(0.0856, abs=1e-12)
    assert s_c1["ss304_node0_kg"] == 0.0
    assert s_c1["ss304_mass_by_zone"]["Tf_mid"] == pytest.approx(0.0856, abs=1e-12)
    assert s_c1["contact_flow_comparison"]["status"] == "unresolved"
    # Verify actual computed window enthalpy rates in window_audit.csv match the confirmed
    # Tf_mid=0.0856 kg / Node0=0.0 kg replay identically (proving confirmed SS304 was NOT dropped
    # back to default 0.020 kg Node 0!).
    j_ref, p_ref = _build_non_isothermal_4node_journal_and_passport(ss_parts=[ss_and_ceramic[0]])
    run_journal_shadow_replay_objects(
        j_ref,
        p_ref,
        tmp_path / "confirmed_c1_ss304_ref",
        provisional_prior_masses=False,
        target_window_s=10.0,
    )
    import csv

    def _read_oed2_meas(out_dir: Path) -> list[float]:
        with (out_dir / "window_residuals.csv").open("r", encoding="utf-8") as fh:
            return [float(row["oed2_qc_minus_b_obj_w"]) for row in csv.DictReader(fh)]

    meas_prov = _read_oed2_meas(tmp_path / "provisional_c1_ceramic_with_confirmed_ss304")
    meas_ref = _read_oed2_meas(tmp_path / "confirmed_c1_ss304_ref")
    assert len(meas_prov) == len(meas_ref) >= 2
    assert float(np.max(np.abs(np.asarray(meas_prov) - np.asarray(meas_ref)))) < 1e-12

    # Contrast: when SS304 is unconfirmed (only null/unmapped SS304), fallback to default 0.020 kg Node 0
    # is transparently reported in effective_ss304_node0_kg!
    j_unm, p_unm = _build_non_isothermal_4node_journal_and_passport(
        ss_parts=[
            {
                "id": "ss_screen",
                "mass_kg": 0.050,
                "temperature_channel": "T_screen",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
                "source": "pytest",
            }
        ]
    )
    s_unm = run_journal_shadow_replay_objects(
        j_unm,
        p_unm,
        tmp_path / "provisional_unmapped_ss304_fallback",
        provisional_prior_masses=True,
        target_window_s=10.0,
    )
    assert s_unm["provisional_stamp"] == "PROVISIONAL_UNMAPPED_SS304_CHANNEL"
    assert s_unm["ss304_node0_kg"] == 0.0
    assert s_unm["effective_ss304_node0_kg"] == pytest.approx(0.020, abs=1e-12)
    assert s_unm["effective_ss304_mass_by_zone"] == {"Tf_top": 0.0, "Tf_mid": 0.0, "Tf_bot": 0.0}
