"""Comprehensive M1 + baseline tests for OED2 physics, CoupledCryoPlant, and B0/B1/B2 controllers."""

from __future__ import annotations

import math
import sys
from dataclasses import fields
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
from formal.adaptive_oed.baselines import (
    B0StationaryController,
    B1FreeCooldownController,
    B2CvtlController,
    OnlineEnthalpyQ2Estimator,
    SnodgrassDerivController,
    audit_continuous_heating,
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
    TruthReference,
)
from formal.adaptive_oed.physics import (
    DEFAULT_T_GRID_K,
    MIN_BRANCH_DRIVE_W,
    BridgeModel,
    VirtualBody,
    allocate_ab_equal_current,
    copper_conductivity_and_drrr,
    copper_conductivity_w_m_k,
    effective_enthalpy_j,
    effective_heat_capacity_j_per_k,
    max_ab_equal_current_power_w,
    prior_q2_curve_w,
    specific_enthalpy_j_kg,
    specific_heat_j_kg_k,
    temperature_from_enthalpy_j,
    true_q2_curve_w,
)
from formal.adaptive_oed.planner import Oed2Planner, apply_physical_guards
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios


def test_keithley_2604b_envelope_50_25_ohm_and_equal_current() -> None:
    """50/25 Ohm at k_v=k_i=0.9 clamps strictly to 38.88 W with 2:1 split and I_A == I_B."""
    p_max = max_ab_equal_current_power_w(50.0, 25.0, 0.9, 0.9)
    assert math.isclose(p_max, 38.88, rel_tol=0.0, abs_tol=1e-9)

    pa, pb = allocate_ab_equal_current(30.0, 50.0, 25.0, 0.9, 0.9)
    assert math.isclose(pa, 20.0, abs_tol=1e-9)
    assert math.isclose(pb, 10.0, abs_tol=1e-9)
    # Equal current I_A == I_B <=> P_A / R_A == P_B / R_B
    assert math.isclose(pa / 50.0, pb / 25.0, abs_tol=1e-12)

    # Exceeding envelope clamps to 25.92 + 12.96 = 38.88 W
    pa_hi, pb_hi = allocate_ab_equal_current(60.0, 50.0, 25.0, 0.9, 0.9)
    assert math.isclose(pa_hi, 25.92, abs_tol=1e-9)
    assert math.isclose(pb_hi, 12.96, abs_tol=1e-9)
    assert math.isclose(pa_hi + pb_hi, 38.88, abs_tol=1e-9)
    assert math.isclose(pa_hi / 50.0, pb_hi / 25.0, abs_tol=1e-12)

    # Joint minimum drive threshold and invalid margins fail closed to (0.0, 0.0)
    assert allocate_ab_equal_current(2.4e-6, 50.0, 25.0, 0.9, 0.9) == (0.0, 0.0)
    assert allocate_ab_equal_current(30.0, 50.0, 25.0, -0.9, 0.9) == (0.0, 0.0)
    assert allocate_ab_equal_current(30.0, 50.0, 25.0, 0.9, 1.2) == (0.0, 0.0)
    assert allocate_ab_equal_current(float("nan"), 50.0, 25.0, 0.9, 0.9) == (0.0, 0.0)

    pa_lo, pb_lo = allocate_ab_equal_current(3.6e-6, 50.0, 25.0, 0.9, 0.9)
    assert pa_lo > MIN_BRANCH_DRIVE_W and pb_lo > MIN_BRANCH_DRIVE_W
    assert math.isclose(pa_lo / 50.0, pb_lo / 25.0, abs_tol=1e-15)


def test_nist_specific_heat_enthalpy_roundtrip_and_cmin_floor() -> None:
    """NIST cp matches Rust reference points, H_eff is monotone with exact derivative, inverse roundtrips."""
    cp5 = specific_heat_j_kg_k("copper_ofhc", 5.0)
    cp20 = specific_heat_j_kg_k("copper_ofhc", 20.0)
    cp300 = specific_heat_j_kg_k("copper_ofhc", 300.0)
    assert abs(cp5 - 0.155) < 0.02
    assert abs(cp20 - 7.51) < 0.3
    assert abs(cp300 - 389.0) < 5.0

    # Sub-4 K continuations matched continuously at 4.0 K:
    # Cu OFHC -> Sommerfeld + Debye (gamma*T + beta*T^3), SS304 -> linear, Al6061 -> Debye T^3
    cp4_cu = specific_heat_j_kg_k("copper_ofhc", 4.0)
    gamma_cu = 0.01094
    beta_cu = (cp4_cu - 4.0 * gamma_cu) / 64.0
    assert math.isclose(
        specific_heat_j_kg_k("copper_ofhc", 2.0),
        gamma_cu * 2.0 + beta_cu * 8.0,
        rel_tol=1e-12,
    )
    cp4_ss = specific_heat_j_kg_k("ss304", 4.0)
    assert math.isclose(specific_heat_j_kg_k("ss304", 2.0), cp4_ss * 0.5, rel_tol=1e-12)
    cp4_al = specific_heat_j_kg_k("aluminum_6061", 4.0)
    assert math.isclose(specific_heat_j_kg_k("aluminum_6061", 2.0), cp4_al * (2.0 / 4.0) ** 3, rel_tol=1e-12)

    # SS304 at 5 K is > 12x higher than Cu
    assert specific_heat_j_kg_k("ss304", 5.0) / cp5 > 12.0

    # Roundtrip pure and floored enthalpy -> temperature
    for mat in ("copper_ofhc", "ss304", "aluminum_6061"):
        for t in (2.5, 4.0, 6.5, 18.0, 66.0, 180.0, 295.0):
            h_pure = effective_enthalpy_j(mat, 1.5, 0.0, t)
            assert math.isclose(h_pure, 1.5 * specific_enthalpy_j_kg(mat, t), rel_tol=1e-12)
            t_back = temperature_from_enthalpy_j(mat, 1.5, 0.0, h_pure)
            assert abs(t_back - t) < 1e-8

            h_floor = effective_enthalpy_j(mat, 1.5, 250.0, t)
            t_back_f = temperature_from_enthalpy_j(mat, 1.5, 250.0, h_floor)
            assert abs(t_back_f - t) < 1e-7

    # Pure linear C_min floor below crossover (~66 K for 1.5 kg Cu, C_min=250 J/K)
    h_span = effective_enthalpy_j("copper_ofhc", 1.5, 250.0, 30.0) - effective_enthalpy_j(
        "copper_ofhc", 1.5, 250.0, 5.0
    )
    assert abs(h_span - 250.0 * 25.0) < 1e-6

    # Derivative dH_eff/dT == C_eff(T) across crossover
    eps = 1e-4
    for t in (5.0, 30.0, 66.0, 140.0):
        dh_dt = (
            effective_enthalpy_j("copper_ofhc", 1.5, 250.0, t + eps)
            - effective_enthalpy_j("copper_ofhc", 1.5, 250.0, t - eps)
        ) / (2.0 * eps)
        c_eff = effective_heat_capacity_j_per_k("copper_ofhc", 1.5, 250.0, t)
        assert abs(dh_dt - c_eff) < 1e-2


def test_virtual_body_enthalpy_conservation_and_cmin_floor() -> None:
    """VirtualBody implicit step_bounded conserves virtual enthalpy and honors C_min floor."""
    vb = VirtualBody(
        material="copper_ofhc",
        mass_kg=1.5,
        body_heat_w=0.0,
        bridge=BridgeModel.constant(2.0),
        initial_temp_k=80.0,
        min_heat_capacity_j_per_k=250.0,
    )
    h0 = vb.enthalpy_j
    e_out = 0.0
    for _ in range(300):
        q = vb.step_bounded(5.0, 1.0, q_min_w=0.0, q_max_w=22.0)
        assert -1e-9 <= q <= 22.0 + 1e-9
        e_out += q * 1.0
    dh = h0 - vb.enthalpy_j
    assert abs(dh - e_out) < 1e-6
    assert 5.0 < vb.temperature_k < 80.0

    # Stiff 5 K stability with C_min floor
    vb5 = VirtualBody("copper_ofhc", 1.5, 0.0, 2.0, 5.1, min_heat_capacity_j_per_k=250.0)
    assert math.isclose(vb5.heat_capacity_j_per_k(), 250.0, abs_tol=1e-9)
    h5_0 = vb5.enthalpy_j
    e5_out = 0.0
    for _ in range(150):
        q = vb5.step_bounded(5.0, 5.0, q_min_w=0.0, q_max_w=22.0)
        assert q >= -1e-9
        assert 5.0 - 1e-6 <= vb5.temperature_k <= 5.1 + 1e-6
        e5_out += q * 5.0
    assert abs((h5_0 - vb5.enthalpy_j) - e5_out) < 1e-6

    # Reverse gradient (T_body < T_port) with unipolar q_min=0 absorbs zero phantom energy
    vb_rev = VirtualBody("copper_ofhc", 1.5, 0.0, 2.0, 15.0, min_heat_capacity_j_per_k=120.0)
    h_before = vb_rev.enthalpy_j
    q_rev = vb_rev.step_bounded(25.0, 1.0, q_min_w=0.0, q_max_w=26.0)
    assert abs(q_rev) < 1e-12
    assert abs(vb_rev.enthalpy_j - h_before) < 1e-12


def test_q2_prior_and_true_curves() -> None:
    """Nominal KDE420SA prior hits exact anchor points; out-of-model truth diverges smoothly."""
    anchors = [
        (4.2, 2.0),
        (6.0, 4.2),
        (10.0, 8.5),
        (20.0, 16.0),
        (40.0, 28.0),
        (80.0, 40.0),
        (150.0, 52.0),
        (300.0, 62.0),
    ]
    for t, q_exp in anchors:
        assert math.isclose(prior_q2_curve_w(t), q_exp, rel_tol=0.0, abs_tol=1e-12)

    # Strictly monotone across canonical grid
    q_grid = prior_q2_curve_w(np.asarray(DEFAULT_T_GRID_K))
    assert np.all(np.diff(q_grid) > 0.0)

    sc_nom = BenchmarkScenario(scenario_id="nom", seed=1, split="dev", cooler_scale=1.0, cooler_tilt=0.0)
    sc_oom = BenchmarkScenario(
        scenario_id="oom", seed=2, split="stress", cooler_scale=1.0, cooler_tilt=0.0, is_out_of_model=True
    )
    q_nom = true_q2_curve_w(np.asarray(DEFAULT_T_GRID_K), sc_nom)
    q_oom = true_q2_curve_w(np.asarray(DEFAULT_T_GRID_K), sc_oom)
    assert np.allclose(q_nom, q_grid, atol=1e-12)
    assert np.max(np.abs(q_oom - q_nom)) > 0.5  # genuine unmodeled curvature


def test_coupled_plant_energy_ledger_under_1uW_full_cooldown() -> None:
    """Signed energy ledger residual stays <= 1e-6 W (1 uW) over a full heated + memory cooldown."""
    sc = BenchmarkScenario(
        scenario_id="energy_test",
        seed=42,
        split="stress",
        cooler_scale=1.03,
        cooler_tilt=-0.04,
        background_b0_w=0.11,
        screen_final_k=165.0,
        contact_g20_w_per_k=0.95,
        heater_contact_w_per_k=0.70,
        cp_scale=1.06,
        memory_strength_w=0.55,
        memory_tau_s=60.0,
        is_out_of_model=True,
    )
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=5000.0)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)

    # Full cooldown from 297 K down to < 4.5 K with active mid-run heating pulses
    for k in range(4200):
        t = k * cfg.dt_control_s
        p_cmd = 18.0 if 1400.0 <= t < 1800.0 else (4.0 if 3000.0 <= t < 3200.0 else 0.0)
        st = plant.advance(p_cmd, dt_s=cfg.dt_control_s)
        if st.t2_latest_k is not None and st.t2_latest_k < 4.2 and t > 3400.0:
            break

    truth = plant.truth_for_evaluator()
    assert truth.energy_ledger_max_residual_w <= 1e-6, (
        f"energy ledger residual exceeded 1 uW: {truth.energy_ledger_max_residual_w:.3e} W"
    )
    assert st.t2_latest_k is not None and st.t2_latest_k < 4.5
    assert len(truth.history_t_s) > 100
    assert len(truth.q2_true_w) == len(DEFAULT_T_GRID_K)

    # Also verify hardest strong-memory and weak-heater stress scenarios stay <= 1 uW during free cooldown
    stress_scenarios = [s for s in make_benchmark_scenarios() if s.split == "stress"]
    for sc_stress in (stress_scenarios[3], stress_scenarios[5]):  # strong_memory, weak_heater_contact
        p2 = CoupledCryoPlant()
        st2 = p2.reset(sc_stress, PlantConfig(dt_control_s=2.0, max_horizon_s=4500.0))
        for _ in range(2000):
            st2 = p2.advance(0.0, dt_s=2.0)
            if st2.t2_latest_k is not None and st2.t2_latest_k < 4.0 and st2.now_s > 3600.0:
                break
        t_stress = p2.truth_for_evaluator()
        assert t_stress.energy_ledger_max_residual_w <= 1e-6, (
            f"{sc_stress.scenario_id} energy ledger residual exceeded 1 uW: "
            f"{t_stress.energy_ledger_max_residual_w:.3e} W"
        )


def test_observation_ledger_deduplication_causality_and_dropouts() -> None:
    """5 Hz polling vs 0.6 s LS218 cadence triggers deduplication, strict causality, and dropout filtering."""
    sc = BenchmarkScenario(
        scenario_id="cadence_test",
        seed=77,
        split="stress",
        dropout_prob=0.15,
        gm_ripple_amp_k=0.05,
    )
    cfg = PlantConfig(dt_control_s=0.2, ls218_poll_interval_s=0.6, keithley_poll_interval_s=0.25)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)
    ledger = ObservationLedger()

    # Ingest initial t=0 events
    ev0 = plant.observe()
    acc0 = ledger.ingest(ev0, st.now_s)
    assert len(acc0) == 8  # 6 temp channels + P_a + P_b

    # Poll at 5 Hz for 12 s (60 ticks)
    nonzero_aperture_seen = False
    for _ in range(60):
        st = plant.advance(10.0, dt_s=0.2)
        events = plant.observe()
        for ev in events:
            assert ev.available_time_s <= st.now_s + 1e-12
            assert ev.available_time_s >= ev.sample_time_s - 1e-12
            if ev.conversion_id > 0:
                assert ev.aperture_s > 0.0
                nonzero_aperture_seen = True
        ledger.ingest(events, st.now_s)

    assert nonzero_aperture_seen
    # 60 polls at 5 Hz with 0.6 s LS218 cadence must produce many duplicate polls ignored by ledger
    assert ledger.duplicate_count > 150
    # 12 s / 0.6 s = ~20 conversions per LS218 channel (<= 22 including t=0)
    t2_series = ledger.channel_series("T2")
    assert 10 <= len(t2_series) <= 22
    # Dropouts at 15% over ~120 temp conversions should reject at least one bad sample
    assert ledger.rejected_bad_count >= 1


def test_anti_leakage_and_hardware_envelope_enforcement() -> None:
    """PlantState exposes zero TruthReference hidden fields; plant.advance enforces hardware limits."""
    state_field_names = {f.name for f in fields(PlantState)}
    hidden_truth_names = {
        "q2_true_w",
        "background_true_w",
        "contact_g20_w_per_k",
        "heater_contact_w_per_k",
        "cp_scale_true",
        "memory_strength_w",
        "memory_tau_s",
        "screen_final_k",
        "gm_ripple_amp_k",
        "is_out_of_model",
        "energy_ledger_max_residual_w",
        "history_q2_w",
    }
    assert state_field_names.isdisjoint(hidden_truth_names)

    # Weak heater contact at warm T: commanding 100 W must respect slew, 38.88 W envelope, and T_heater safety
    sc = BenchmarkScenario(
        scenario_id="weak_heater",
        seed=99,
        split="stress",
        heater_contact_w_per_k=0.35,
    )
    cfg = PlantConfig(dt_control_s=0.2, p_max_w=38.88, slew_up_w_per_s=0.5, t_heater_max_safe_k=305.0)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)
    for _ in range(300):
        prev_p = st.last_applied_power_w
        st = plant.advance(100.0, dt_s=0.2)
        # Slew-up bound
        assert st.last_applied_power_w <= prev_p + cfg.slew_up_w_per_s * 0.2 + 1e-9
        # Keithley 38.88 W envelope & equal current
        assert st.last_applied_power_w <= 38.88 + 1e-9
        if st.last_applied_power_w > 0.0:
            assert math.isclose(st.power_a_w / 50.0, st.power_b_w / 25.0, rel_tol=1e-9, abs_tol=1e-12)
    # Plant truth_for_evaluator returns valid TruthReference
    truth = plant.truth_for_evaluator()
    assert isinstance(truth, TruthReference)
    assert truth.scenario_id == "weak_heater"
    assert truth.energy_ledger_max_residual_w <= 1e-6


def test_make_benchmark_scenarios_counts_and_determinism() -> None:
    """make_benchmark_scenarios produces exact 8 dev, 12 held_out, 16 stress deterministic scenarios."""
    s1 = make_benchmark_scenarios()
    s2 = make_benchmark_scenarios()
    assert s1 == s2
    assert len(s1) == 36
    assert sum(1 for s in s1 if s.split == "dev") == 8
    assert sum(1 for s in s1 if s.split == "held_out") == 12
    assert sum(1 for s in s1 if s.split == "stress") == 16
    assert len({s.scenario_id for s in s1}) == 36
    # Legacy 27 scenarios retain unique seeds; isolated stress_08..15 pair to dev_01_nominal (seed=1001)
    assert len({s.seed for s in s1[:27]}) == 27
    new_stress = s1[27:]
    assert len(new_stress) == 9
    assert all(s.seed == 1001 and s.q2_shape_distortion is False for s in new_stress)
    assert all(s.origin == "test_only" for s in s1)
    assert all(not s.is_out_of_model for s in s1 if s.split != "stress")
    assert all(s.is_out_of_model for s in s1 if s.split == "stress")


def test_aperture_causality_two_continuations_after_aperture_close() -> None:
    """Changing heater power at t=0.265 s MUST NOT alter P_a sampled at 0.250 s (aperture [0.240, 0.260], avail 0.270)."""
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.005, keithley_poll_interval_s=0.25)

    def run_branch(power_after_0265_w: float, tail_steps: list[float]) -> InputEvent:
        plant = CoupledCryoPlant()
        plant.reset(sc, cfg)
        plant.observe()  # drain t=0
        # Identical prefix up to t = 0.265 s (53 steps of 0.005 s at 0 W)
        for _ in range(53):
            plant.advance(0.0, dt_s=0.005)
            plant.observe()
        # Diverging continuations after 0.265 s (after aperture closed at 0.260 s!)
        captured: InputEvent | None = None
        for dt in tail_steps:
            plant.advance(power_after_0265_w, dt_s=dt)
            for ev in plant.observe():
                if ev.channel == "P_a" and ev.conversion_id == 1:
                    captured = ev
        assert captured is not None
        return captured

    ev_zero = run_branch(0.0, [0.005, 0.005])
    ev_step = run_branch(0.1, [0.005, 0.005])
    ev_split = run_branch(0.1, [0.002, 0.003, 0.005])

    assert math.isclose(ev_zero.sample_time_s, 0.250, abs_tol=1e-9)
    assert math.isclose(ev_zero.aperture_s, 0.020, abs_tol=1e-9)
    assert math.isclose(ev_zero.available_time_s, 0.270, abs_tol=1e-9)
    assert ev_zero.value == ev_step.value
    assert ev_zero.value == ev_split.value
    assert ev_zero.value < 1e-3  # strictly 0 W + tiny readback noise, ZERO leakage of 0.1 W!


def test_observation_ledger_atomicity_nan_clock_and_late_ordering() -> None:
    """Atomic batch rejection on future event, finite now_s enforcement, and sorted late arrivals."""
    ledger = ObservationLedger()
    ev_ok = InputEvent(
        channel="T2", conversion_id=1, sample_time_s=1.0, available_time_s=1.1,
        aperture_s=0.05, value=250.0, unit="K",
    )
    ev_future = InputEvent(
        channel="T2", conversion_id=2, sample_time_s=5.0, available_time_s=5.1,
        aperture_s=0.05, value=240.0, unit="K",
    )
    # NaN / inf clock must fail without mutating state
    with pytest.raises(ValueError, match="finite"):
        ledger.ingest([ev_ok], float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ledger.ingest([ev_ok], float("inf"))
    assert ledger.unique_count == 0

    # Mixed valid + future batch must reject atomically (ev_ok NOT committed!)
    with pytest.raises(ValueError, match="future leakage"):
        ledger.ingest([ev_ok, ev_future], 2.0)
    assert ledger.unique_count == 0
    assert ledger.duplicate_count == 0

    # Re-ingesting ev_ok alone must still be accepted cleanly
    acc = ledger.ingest([ev_ok], 2.0)
    assert len(acc) == 1 and ledger.unique_count == 1

    # Late arrival (earlier sample_time_s, causal available_time_s <= now_s) stays sorted in channel_series
    ev_late = InputEvent(
        channel="T2", conversion_id=0, sample_time_s=0.4, available_time_s=0.5,
        aperture_s=0.05, value=260.0, unit="K",
    )
    ledger.ingest([ev_late], 2.5)
    assert ledger.late_arrival_count == 1
    series = ledger.channel_series("T2")
    assert [e.sample_time_s for e in series] == [0.4, 1.0]


def test_t1_direct_coupling_changes_q2_and_preserves_energy_ledger() -> None:
    """Direct Stage-1 T1 coupling in stress_07 alters effective Q2 while keeping energy ledger <= 1 uW."""
    sc_base = make_benchmark_scenarios()[0]
    sc_t1 = next(s for s in make_benchmark_scenarios() if s.scenario_id == "stress_07_t1_direct_coupling")
    assert sc_t1.t1_coupling_w_per_k > 0.0

    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=600.0)
    p1 = CoupledCryoPlant()
    p1.reset(sc_t1, cfg)
    for _ in range(300):
        p1.advance(0.0, dt_s=1.0)
    truth = p1.truth_for_evaluator()
    assert truth.energy_ledger_max_residual_w <= 1e-6

    # Direct comparison at identical T2=20 K, different T1 (50 K vs 120 K)
    q_cold_t1 = p1._q2_effective(20.0, 50.0, 0.0, sc_t1)
    q_warm_t1 = p1._q2_effective(20.0, 120.0, 0.0, sc_t1)
    assert q_warm_t1 < q_cold_t1 - 0.5
    # Baseline without t1_coupling stays invariant to T1
    assert p1._q2_effective(20.0, 50.0, 0.0, sc_base) == p1._q2_effective(20.0, 120.0, 0.0, sc_base)


def _run_closed_loop_smoke(
    controller,
    scenario: BenchmarkScenario,
    config: PlantConfig,
    dt_step_s: float = 1.0,
) -> tuple[PlantState, ObservationLedger, BeliefSnapshot, list[float], str]:
    plant = CoupledCryoPlant()
    st = plant.reset(scenario, config)
    controller.reset(config)
    ledger = ObservationLedger()

    powers: list[float] = []
    last_mode = "free"
    max_ticks = int(config.max_horizon_s / dt_step_s)
    for _ in range(max_ticks):
        new_events = ledger.ingest(plant.observe(), st.now_s)
        action = controller.step(st, new_events, ledger)
        assert math.isfinite(action.power_w) and action.power_w >= 0.0
        assert action.power_w <= config.p_max_w + 1e-9
        powers.append(action.power_w)
        last_mode = action.mode
        if action.mode == "stop":
            break
        st = plant.advance(action.power_w, dt_s=dt_step_s)
        assert st.t2_latest_k is not None and math.isfinite(st.t2_latest_k)
        assert st.last_applied_power_w <= 38.88 + 1e-9
        if st.done:
            break

    belief = controller.belief()
    truth = plant.truth_for_evaluator()
    assert truth.energy_ledger_max_residual_w <= 1e-6
    return st, ledger, belief, powers, last_mode


def test_smoke_b0_b1_b2_complete_cleanly_without_nan_or_envelope_violation() -> None:
    """Smoke test: B0, B1, and B2 all complete cleanly on a dev scenario with valid BeliefSnapshot."""
    sc = make_benchmark_scenarios()[0]  # dev_01_nominal
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=18_000.0)

    # --- B1: pure free cooldown ---
    b1 = B1FreeCooldownController()
    st1, led1, bel1, p1, mode1 = _run_closed_loop_smoke(b1, sc, cfg, dt_step_s=2.0)
    assert mode1 == "stop"
    assert max(p1) == 0.0
    assert st1.t2_latest_k is not None and st1.t2_latest_k <= 6.5
    assert all(math.isfinite(x) for x in bel1.q2_mean_w)
    assert all(math.isfinite(x) and x > 0.0 for x in bel1.q2_sd_w)
    assert sum(bel1.visited_mask) >= 10
    assert led1.unique_count > 100

    # --- B2: CVTL VirtualBody + ColdConfirm (2.5, 0.0) W with strict no-reversal ---
    b2 = B2CvtlController(
        body_mass_kg=1.8,
        bridge_g_w_per_k=1.8,
        min_heat_capacity_j_per_k=120.0,
        p_max_w=26.0,
        t_engage_k=210.0,
        cold_confirm_points_w=(2.5, 0.0),
    )
    st2, _led2, bel2, p2, mode2 = _run_closed_loop_smoke(b2, sc, cfg, dt_step_s=2.0)
    assert mode2 == "stop"
    assert max(p2) > 5.0 and max(p2) <= 26.0 + 1e-9
    assert st2.now_s > st1.now_s  # VirtualBody adds controlled thermal inertia
    assert all(math.isfinite(x) for x in bel2.q2_mean_w)
    assert all(math.isfinite(x) and x > 0.0 for x in bel2.q2_sd_w)
    assert sum(bel2.visited_mask) >= 10

    # --- B0: classical stationary shelves ---
    b0 = B0StationaryController(dwell_s=60.0)
    _st0, led0, bel0, _p0, mode0 = _run_closed_loop_smoke(b0, sc, cfg, dt_step_s=2.0)
    assert mode0 == "stop"
    assert len(b0.completed_shelves) >= 4  # reachable cold/mid shelves (70, 30, 14, 6, 4.5 K)
    assert all(math.isfinite(x) for x in bel0.q2_mean_w)
    assert all(math.isfinite(x) and x > 0.0 for x in bel0.q2_sd_w)
    assert led0.unique_count > 100


def test_baselines_accept_pluggable_external_estimator() -> None:
    """B0, B1, B2 seamlessly delegate belief updates to an injected external estimator (for M6 ablations)."""

    class CountingEstimator:
        def __init__(self) -> None:
            self.inner = OnlineEnthalpyQ2Estimator()
            self.reset_calls = 0
            self.update_calls = 0

        def reset(self, config: PlantConfig) -> None:
            self.reset_calls += 1
            self.inner.reset(config)

        def update(self, state, new_events, ledger) -> BeliefSnapshot:
            self.update_calls += 1
            return self.inner.update(state, new_events, ledger)

    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=10.0)
    for cls in (B0StationaryController, B1FreeCooldownController, B2CvtlController):
        est = CountingEstimator()
        ctrl = cls(estimator=est)
        plant = CoupledCryoPlant()
        st = plant.reset(sc, cfg)
        ctrl.reset(cfg)
        ledger = ObservationLedger()
        for _ in range(10):
            evs = ledger.ingest(plant.observe(), st.now_s)
            act = ctrl.step(st, evs, ledger)
            st = plant.advance(act.power_w, dt_s=0.2)
        assert est.reset_calls == 1
        assert est.update_calls == 10
        assert ctrl.belief().now_s == pytest.approx(st.now_s - 0.2, abs=1e-9)


def test_monograph177_copper_conductivity_nist_parity_and_drrr() -> None:
    """3-term Monograph 177 k(T; RRR) matches NIST ofhc_rrr100 (< 2.5%), exact dk/dRRR FD (< 1e-7), scalar==vector."""
    nist_path = Path(_REPO_ROOT) / "data" / "materials" / "nist.csv"
    coeffs: list[float] | None = None
    for line in nist_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("ofhc_rrr100,k,"):
            parts = line.split(",")
            coeffs = [float(x) for x in parts[5:14]]
            break
    assert coeffs is not None and len(coeffs) == 9
    a, b, c, d, e, f, g, h, i_c = coeffs

    temps = np.geomspace(4.0, 300.0, 80)
    s = np.sqrt(temps)
    log_k_nist = (a + c * s + e * temps + g * temps * s + i_c * temps * temps) / (
        1.0 + b * s + d * temps + f * temps * s + h * temps * temps
    )
    k_nist = np.power(10.0, log_k_nist)

    k_vec, dk_vec = copper_conductivity_and_drrr(temps, rrr=100.0)
    max_rel_err = float(np.max(np.abs(k_vec - k_nist) / k_nist))
    assert max_rel_err < 0.025, f"Monograph 177 max error vs NIST ofhc_rrr100 was {max_rel_err:.4%}"

    # Scalar vs vectorized parity and copper_conductivity_w_m_k consistency
    for idx in (0, 15, 35, 60, 79):
        t_val = float(temps[idx])
        ks, dks = copper_conductivity_and_drrr(t_val, rrr=100.0)
        assert math.isclose(ks, float(k_vec[idx]), rel_tol=1e-13, abs_tol=1e-12)
        assert math.isclose(dks, float(dk_vec[idx]), rel_tol=1e-13, abs_tol=1e-12)
        assert math.isclose(copper_conductivity_w_m_k(t_val, rrr=100.0), ks, rel_tol=1e-14)

    # Analytical dk/dRRR matches central finite differences to < 1e-7 across T and RRR
    eps = 1e-4
    for rrr in (30.0, 100.0, 250.0):
        k_p, _ = copper_conductivity_and_drrr(temps, rrr=rrr + eps)
        k_m, _ = copper_conductivity_and_drrr(temps, rrr=rrr - eps)
        dk_fd = (k_p - k_m) / (2.0 * eps)
        _, dk_ana = copper_conductivity_and_drrr(temps, rrr=rrr)
        rel_fd_err = float(np.max(np.abs(dk_ana - dk_fd) / np.maximum(np.abs(dk_fd), 1e-9)))
        assert rel_fd_err < 1e-7, f"dk/dRRR FD error at RRR={rrr} was {rel_fd_err:.2e}"

    # At lower RRR clamp (<= 10.0), derivative is cleanly 0.0
    k_clamp_s, dk_clamp_s = copper_conductivity_and_drrr(20.0, rrr=10.0)
    k_clamp_v, dk_clamp_v = copper_conductivity_and_drrr(np.array([4.0, 20.0, 300.0]), rrr=8.0)
    assert k_clamp_s > 0.0 and dk_clamp_s == 0.0
    assert np.all(k_clamp_v > 0.0) and np.all(dk_clamp_v == 0.0)


def test_sub4k_cp_continuity_and_dh_dt_across_full_domain() -> None:
    """cp(T) is continuous at 4 K and 300 K and dH/dT == cp(T) to < 1e-7 across [2.1, 319.9] K."""
    for mat in ("copper_ofhc", "ss304", "aluminum_6061"):
        # Continuity at 4.0 K and 300.0 K knots
        assert math.isclose(
            specific_heat_j_kg_k(mat, 4.0 - 1e-9),
            specific_heat_j_kg_k(mat, 4.0 + 1e-9),
            rel_tol=1e-7,
        )
        assert math.isclose(
            specific_heat_j_kg_k(mat, 300.0 - 1e-9),
            specific_heat_j_kg_k(mat, 300.0 + 1e-9),
            rel_tol=1e-7,
        )
        # Exact dH/dT == cp(T) on interior points spanning sub-4 K, NIST [4, 300] K, and > 300 K
        for t in (2.2, 3.0, 3.8, 4.5, 10.0, 40.0, 150.0, 295.0, 305.0, 318.0):
            h_step = 1e-4 if t < 10.0 else 1e-3
            dh_dt = (
                specific_enthalpy_j_kg(mat, t + h_step) - specific_enthalpy_j_kg(mat, t - h_step)
            ) / (2.0 * h_step)
            cp = specific_heat_j_kg_k(mat, t)
            assert math.isclose(dh_dt, cp, rel_tol=1e-7, abs_tol=1e-9), (
                f"dH/dT mismatch for {mat} at {t} K: {dh_dt} vs {cp}"
            )


def test_new_stress_scenarios_energy_conservation_and_hooks() -> None:
    """All isolated stress_08..stress_15 + gain/poll hooks preserve <= 1 uW energy balance."""
    scenarios = {s.scenario_id: s for s in make_benchmark_scenarios()}
    dev01 = scenarios["dev_01_nominal"]
    new_stress_ids = (
        "stress_08_bg_split_85_15",
        "stress_09_heavy_stage2_095kg",
        "stress_10_cp_bump_9k",
        "stress_11_contact_crossover",
        "stress_11b_adr0020_contact",
        "stress_12_warm_rad_leak",
        "stress_13_weak_heater_memory",
        "stress_14_ss304_bom_cold",
        "stress_15_ripple_1hz_150mk",
    )

    q2_dev = tuple(true_q2_curve_w(t, dev01) for t in DEFAULT_T_GRID_K)
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=400.0)

    for sid in new_stress_ids:
        sc = scenarios[sid]
        # q2_shape_distortion=False keeps true_q2_curve_w identical to dev_01_nominal
        q2_sc = tuple(true_q2_curve_w(t, sc) for t in DEFAULT_T_GRID_K)
        assert q2_sc == q2_dev, f"{sid} unexpectedly distorted Q2_true"

        plant = CoupledCryoPlant()
        plant.reset(sc, cfg)
        for step in range(40):
            p_cmd = 6.0 if 10 <= step < 25 else 0.0
            plant.advance(p_cmd, dt_s=5.0)
        truth = plant.truth_for_evaluator()
        assert truth.energy_ledger_max_residual_w <= 1e-6, (
            f"{sid} energy residual {truth.energy_ledger_max_residual_w:.3e} W > 1 uW"
        )
        # Screen stays locked at 78 K when screen_init_k == screen_final_k == 78 K
        if sc.screen_init_k is not None:
            assert math.isclose(plant._t_screen_k, sc.screen_final_k, abs_tol=1e-9)

    # Verify stress_10_cp_bump_9k specifically through the 9 K bump region (cold start)
    cold_cfg = PlantConfig(dt_control_s=0.5, t_init_k=15.0, max_horizon_s=200.0)
    plant_bump = CoupledCryoPlant()
    plant_bump.reset(scenarios["stress_10_cp_bump_9k"], cold_cfg)
    for step in range(40):
        plant_bump.advance(2.0 if step < 10 else 0.0, dt_s=1.0)
    assert plant_bump.truth_for_evaluator().energy_ledger_max_residual_w <= 1e-6

    # Verify T_screen startup non-warming fix on dev_01_nominal
    plant_scr = CoupledCryoPlant()
    plant_scr.reset(dev01, PlantConfig(t_init_k=297.0))
    for _ in range(30):
        plant_scr.advance(0.0, dt_s=1.0)
        assert plant_scr._t_screen_k <= 297.0 + 1e-12

    # Verify contact crossover continuity at 20.0 K
    sc_cross = scenarios["stress_11_contact_crossover"]
    plant_c = CoupledCryoPlant(sc_cross)
    _, _, _, g_below = plant_c._link_conductances([20.0, 20.0, 20.0, 19.999999, 20.0], sc_cross)
    _, _, _, g_at = plant_c._link_conductances([20.0, 20.0, 20.0, 20.0, 20.0], sc_cross)
    _, _, _, g_above = plant_c._link_conductances([20.0, 20.0, 20.0, 20.000001, 20.0], sc_cross)
    assert math.isclose(g_at, sc_cross.contact_g20_w_per_k, rel_tol=1e-12)
    assert math.isclose(g_below, g_at, rel_tol=1e-6)
    assert math.isclose(g_above, g_at, rel_tol=1e-6)

    # Verify power_gain_true and ls218_poll_interval_override_s preserve <= 1 uW energy ledger
    sc_gain_poll = BenchmarkScenario(
        scenario_id="test_gain_poll",
        seed=1001,
        split="stress",
        power_gain_true=1.015,
        ls218_poll_interval_override_s=2.0,
        is_out_of_model=True,
        q2_shape_distortion=False,
    )
    plant_gp = CoupledCryoPlant()
    plant_gp.reset(sc_gain_poll, PlantConfig(t_init_k=120.0))
    ledger_gp = ObservationLedger()
    for _ in range(30):
        st_gp = plant_gp.advance(4.0, dt_s=0.5)
        ledger_gp.ingest(plant_gp.observe(), st_gp.now_s)
    assert plant_gp.truth_for_evaluator().energy_ledger_max_residual_w <= 1e-6
    # Reported electrical power remains indicated (not multiplied by 1.015)
    assert math.isclose(st_gp.last_applied_power_w, 4.0, abs_tol=1e-9)
    # 15 s elapsed at 2.0 s LS218 poll interval -> ~8 unique T2 conversions (including t=0)
    t2_series = ledger_gp.channel_series("T2")
    assert 6 <= len(t2_series) <= 9


def test_actuator_track_vs_trip_latching_and_applied_regression() -> None:
    """Explicit TRACK vs TRIP semantics, safe-temperature slew_down preservation, and applied.py regression."""
    sc = make_benchmark_scenarios()[0]

    # 1. Safe-temperature TRACK zero command MUST still obey slew_down (never infer TRIP from power==0)
    cfg_safe = PlantConfig(t_init_k=200.0)
    sim_safe = CoupledCryoPlant(sc, cfg_safe)
    for _ in range(20):
        st = sim_safe.advance(2.0, dt_s=0.2, actuator_mode="TRACK")
    assert math.isclose(st.last_applied_power_w, 2.0, abs_tol=1e-9)
    st_down = sim_safe.advance(0.0, dt_s=0.2, actuator_mode="TRACK")
    assert math.isclose(st_down.last_applied_power_w, 1.6, abs_tol=1e-9)

    # 2. Explicit TRIP cuts immediately to 0.0 W (zero slew lag) and latches until reset()
    st_trip = sim_safe.advance(1.0, dt_s=0.2, actuator_mode="TRIP")
    assert st_trip.last_applied_power_w == 0.0
    assert st_trip.power_a_w == 0.0 and st_trip.power_b_w == 0.0
    st_latched = sim_safe.advance(5.0, dt_s=0.2, actuator_mode="TRACK")
    assert st_latched.last_applied_power_w == 0.0

    # Reset clears latch cleanly
    sim_safe.reset(sc, cfg_safe)
    st_after_reset = sim_safe.advance(2.0, dt_s=0.2, actuator_mode="TRACK")
    assert st_after_reset.last_applied_power_w > 0.0

    # 3. ControlAction & AssemblyPriorSpec backward-compatible defaults
    act_default = ControlAction(power_w=0.0, mode="free", reason="test")
    assert act_default.actuator_mode == "TRACK"
    prior_default = AssemblyPriorSpec()
    assert math.isclose(prior_default.bg_fix_frac_mean, 0.45)
    assert math.isclose(prior_default.power_gain_sd, 0.002)
    assert math.isclose(prior_default.initial_heater_temp_sd_k, 0.5)

    # 4. Exact review-04/applied.py regression at t_init_k = 300 K
    cfg_warm = PlantConfig(t_init_k=300.0)
    ctrl = Oed2Planner()
    ctrl.reset(cfg_warm)
    sim_warm = CoupledCryoPlant(sc, cfg_warm)
    for _ in range(20):
        st_w = sim_warm.advance(2.0, dt_s=0.2)
    g = apply_physical_guards(0.0, st_w, ctrl.belief(), cfg_warm, mode="free", dt_s=0.2)
    after = sim_warm.advance(g.power_w, dt_s=0.2)
    assert g.heater_guard_capped and g.power_w == 0.0
    assert after.last_applied_power_w == 0.0


def test_observation_ledger_tf_check_quarantine_and_bad_events() -> None:
    """ObservationLedger quarantines Tf_check (case-insensitive) and records rejected bad events."""
    ledger = ObservationLedger()
    evs = [
        InputEvent("T2", 1, 1.0, 1.05, 0.05, 290.0, "K", quality="good"),
        InputEvent("Tf_check", 1, 1.0, 1.05, 0.05, 291.0, "K", quality="good"),
        InputEvent("tf_check", 2, 1.6, 1.65, 0.05, 289.0, "K", quality="good"),
        InputEvent("TF_CHECK", 3, 2.2, 2.25, 0.05, 288.0, "K", quality="good"),
        InputEvent("Tf_mid", 1, 1.2, 1.25, 0.05, float("nan"), "K", quality="bad"),
        InputEvent("Tf_bot", 2, 1.8, 1.85, 0.05, 287.0, "K", quality="suspect"),
    ]
    accepted = ledger.ingest(evs, now_s=3.0)
    assert len(accepted) == 1
    assert accepted[0].channel == "T2"
    assert ledger.unique_count == 1
    assert ledger.quarantined_holdout_count == 3
    assert ledger.rejected_bad_count == 2
    assert all(ev.channel.lower() != "tf_check" for ev in ledger.events)
    assert ledger.bad_events == (("Tf_mid", 1.2), ("Tf_bot", 1.8))

    # Re-ingesting same Tf_check conversion counts as duplicate without inflating quarantined count
    dup = ledger.ingest([evs[1]], now_s=3.0)
    assert dup == []
    assert ledger.quarantined_holdout_count == 3
    assert ledger.duplicate_count == 1


def test_snodgrass_deriv_controller_smooth_continuous_heating_on_dev01() -> None:
    """Snodgrass_deriv runs smoothly to cold settlement on dev_01_nominal with strictly continuous heating."""
    sc = make_benchmark_scenarios()[0]  # dev_01_nominal
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=14_400.0)
    ctrl = SnodgrassDerivController()
    assert ctrl.name == "Snodgrass_deriv"

    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)
    ctrl.reset(cfg)
    ledger = ObservationLedger()

    applied_trace: list[tuple[float, float]] = [(st.now_s, st.last_applied_power_w)]
    max_t_heater_true = plant._temps[0]
    last_mode = "free"
    dt_step = 0.5
    max_steps = int(cfg.max_horizon_s / dt_step) + 1
    stop_time_s: float | None = None
    for _ in range(max_steps):
        evs = ledger.ingest(plant.observe(), st.now_s)
        act = ctrl.step(st, evs, ledger)
        last_mode = act.mode
        assert act.actuator_mode == "TRACK"
        if act.mode == "stop":
            stop_time_s = st.now_s
            st = plant.advance(0.0, dt_s=dt_step, actuator_mode=act.actuator_mode)
            applied_trace.append((st.now_s, st.last_applied_power_w))
            break
        st = plant.advance(act.power_w, dt_s=dt_step, actuator_mode=act.actuator_mode)
        applied_trace.append((st.now_s, st.last_applied_power_w))
        max_t_heater_true = max(max_t_heater_true, plant._temps[0])
        if st.done:
            break

    assert last_mode == "stop"
    assert stop_time_s is not None
    assert ctrl.phase == "done"
    assert max_t_heater_true < cfg.t_heater_max_safe_k
    bel = ctrl.belief()
    assert all(math.isfinite(x) for x in bel.q2_mean_w)
    assert all(math.isfinite(x) and x > 0.0 for x in bel.q2_sd_w)
    assert plant.truth_for_evaluator().energy_ledger_max_residual_w <= 1e-6

    # Strict default audit now catches SnodgrassDerivController's long cold-settle flat plateau
    # (`min_active_power_w = 0.05 W`, >100 flat ticks), while zero drops & abrupt steps remain 0.
    audit_strict = audit_continuous_heating(
        applied_trace,
        lifecycle_events=[(stop_time_s, "STOP")],
    )
    assert audit_strict["engaged"] is True
    assert audit_strict["zero_drop_count"] == 0
    assert audit_strict["abrupt_step_count"] == 0
    assert audit_strict["flat_plateau_enforced"] is True
    assert audit_strict["verdict"] == "flat_plateau_violation"
    assert audit_strict["strictly_continuous_positive"] is False
    assert audit_strict["max_flat_run_ticks"] > 100

    audit = audit_continuous_heating(
        applied_trace,
        lifecycle_events=[(stop_time_s, "STOP")],
        enforce_no_flat_plateau=False,
        enforce_no_alternation=False,
    )
    assert audit["engaged"] is True
    assert audit["zero_drop_count"] == 0
    assert audit["abrupt_step_count"] == 0
    assert audit["strictly_continuous_positive"] is True
    assert audit["min_active_power_w"] >= 0.05 - 1e-9
    assert audit["max_active_power_w"] > 2.0
    assert audit["active_duration_s"] > 300.0


def test_audit_continuous_heating_detects_drops_and_abrupt_steps() -> None:
    """audit_continuous_heating accurately flags zero drops, abrupt steps, and unengaged runs."""
    # 1. Clean smooth positive trace with explicit STOP lifecycle boundary (no long flat plateau)
    smooth = [(float(i), 0.0 if i < 5 else (0.1 + 0.08 * (i - 5))) for i in range(60)]
    smooth.append((61.0, 0.0))  # post-STOP shutdown
    res_ok = audit_continuous_heating(
        smooth,
        engage_threshold_w=0.05,
        max_step_w=1.5,
        lifecycle_events=[(60.0, "STOP")],
    )
    assert res_ok["engaged"] is True
    assert res_ok["engage_time_s"] == 5.0
    assert res_ok["zero_drop_count"] == 0
    assert res_ok["abrupt_step_count"] == 0
    assert res_ok["strictly_continuous_positive"] is True

    # 2. Deliberate drop to 0 W mid-descent
    with_drop = [(float(i), 0.0 if i in (0, 1, 20, 21) else 1.2) for i in range(40)]
    res_drop = audit_continuous_heating(with_drop)
    assert res_drop["engaged"] is True
    assert res_drop["zero_drop_count"] == 1
    assert res_drop["strictly_continuous_positive"] is False

    # 3. Abrupt step exceeding max_step_w
    with_step = [(float(i), 1.0 if i < 15 else 4.0) for i in range(30)]
    res_step = audit_continuous_heating(with_step, max_step_w=1.5)
    assert res_step["engaged"] is True
    assert res_step["zero_drop_count"] == 0
    assert res_step["abrupt_step_count"] == 1
    assert res_step["strictly_continuous_positive"] is False
    assert math.isclose(res_step["max_abs_slew_w_per_s"], 3.0, rel_tol=1e-9)

    # 4. Never engaged (free cooldown)
    free_trace = [(float(i), 0.0) for i in range(20)]
    res_free = audit_continuous_heating(free_trace)
    assert res_free["engaged"] is False
    assert res_free["engage_time_s"] is None
    assert res_free["strictly_continuous_positive"] is False


def test_baseline_controllers_emit_trip_at_heater_thermal_ceiling() -> None:
    """B0, B1, B2, and Snodgrass_deriv emit TRIP+0W when heater_temp_est_k >= t_heater_max_safe_k - 3."""
    cfg = PlantConfig()
    controllers = (
        B0StationaryController(),
        B1FreeCooldownController(),
        B2CvtlController(),
        SnodgrassDerivController(),
    )
    hot_state = PlantState(
        now_s=10.0,
        last_applied_power_w=5.0,
        power_a_w=3.33,
        power_b_w=1.67,
        t2_latest_k=120.0,
        t1_latest_k=150.0,
        tf_top_latest_k=296.0,
        tf_mid_latest_k=295.0,
        tf_bot_latest_k=294.0,
        t_screen_latest_k=290.0,
        heater_temp_est_k=cfg.t_heater_max_safe_k - 3.0,
    )
    safe_state = PlantState(
        now_s=10.0,
        last_applied_power_w=1.0,
        power_a_w=0.67,
        power_b_w=0.33,
        t2_latest_k=120.0,
        t1_latest_k=150.0,
        tf_top_latest_k=125.0,
        tf_mid_latest_k=124.0,
        tf_bot_latest_k=123.0,
        t_screen_latest_k=140.0,
        heater_temp_est_k=130.0,
    )
    for ctrl in controllers:
        ctrl.reset(cfg)
        ledger = ObservationLedger()
        act_safe = ctrl.step(safe_state, [], ledger)
        assert act_safe.actuator_mode == "TRACK", f"{ctrl.name} unexpectedly tripped at safe T"
        act_hot = ctrl.step(hot_state, [], ledger)
        assert act_hot.actuator_mode == "TRIP", f"{ctrl.name} failed to emit TRIP at thermal ceiling"
        assert act_hot.power_w == 0.0, f"{ctrl.name} emitted non-zero power on TRIP"


def test_audit_continuous_heating_requires_complete_branch_power_evidence() -> None:
    """require_branch_powers=True enforces complete positive A/B coverage across active descent."""
    # Active descent spans t = 5..39 s (35 smoothly varying samples), followed by STOP at t = 40 s
    trace = [
        (float(i), 0.0 if i < 5 else (1.5 + 0.06 * (i - 5))) for i in range(40)
    ] + [(40.0, 0.0), (41.0, 0.0)]
    lc = [(5.0, "ACTIVE_CONTINUOUS_HEATING"), (40.0, "STOP")]
    full_branches = [
        (
            float(i),
            0.0 if i < 5 else (1.0 + 0.04 * (i - 5)),
            0.0 if i < 5 else (0.5 + 0.02 * (i - 5)),
        )
        for i in range(40)
    ] + [(40.0, 0.0, 0.0), (41.0, 0.0, 0.0)]

    # 1. Complete positive A/B branch evidence passes strictly
    res_full = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=full_branches,
        require_branch_powers=True,
    )
    assert res_full["verdict"] == "nominal_continuous"
    assert res_full["evidence_status"] == "sufficient"
    assert res_full["strictly_continuous_positive"] is True
    assert res_full["branch_evidence_complete"] is True
    assert res_full["active_branch_sample_count"] == 35
    assert res_full["branch_zero_count"] == 0

    # 2. Missing branch_powers=None fails closed when required
    res_none = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=None,
        require_branch_powers=True,
    )
    assert res_none["verdict"] == "insufficient_evidence"
    assert res_none["evidence_status"] == "insufficient_evidence"
    assert res_none["strictly_continuous_positive"] is False
    assert res_none["branch_evidence_complete"] is False
    assert res_none["active_branch_sample_count"] == 0

    # 3. Empty branch_powers=[] fails closed when required
    res_empty = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=[],
        require_branch_powers=True,
    )
    assert res_empty["verdict"] == "insufficient_evidence"
    assert res_empty["evidence_status"] == "insufficient_evidence"
    assert res_empty["strictly_continuous_positive"] is False
    assert res_empty["branch_evidence_complete"] is False
    assert res_empty["active_branch_sample_count"] == 0

    # 4. Single-sample branch_powers=[(t_engage, 2.0, 1.0)] fails closed when required
    res_single = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=[(5.0, 2.0, 1.0)],
        require_branch_powers=True,
    )
    assert res_single["verdict"] == "insufficient_evidence"
    assert res_single["evidence_status"] == "insufficient_evidence"
    assert res_single["strictly_continuous_positive"] is False
    assert res_single["branch_evidence_complete"] is False
    assert res_single["active_branch_sample_count"] == 1

    # 5. Truncated/partial branch_powers missing the second half of the active interval fails closed
    res_partial = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=full_branches[:22],
        require_branch_powers=True,
    )
    assert res_partial["verdict"] == "insufficient_evidence"
    assert res_partial["evidence_status"] == "insufficient_evidence"
    assert res_partial["strictly_continuous_positive"] is False
    assert res_partial["branch_evidence_complete"] is False
    assert res_partial["active_branch_sample_count"] == 17

    # 6. Endpoint-padded duplicates missing interior active timestamps fail closed
    padded_endpoints = [(5.0, 2.0, 1.0)] * 20 + [(39.0, 2.0, 1.0)] * 20
    res_padded = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=padded_endpoints,
        require_branch_powers=True,
    )
    assert res_padded["verdict"] == "insufficient_evidence"
    assert res_padded["strictly_continuous_positive"] is False
    assert res_padded["branch_evidence_complete"] is False

    # 7. One-branch-OFF (t, 2.0, 0.0) during active descent is caught as premature_zero_violation
    one_off = list(full_branches)
    one_off[20] = (20.0, 2.0, 0.0)
    res_one_off = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=one_off,
        require_branch_powers=True,
    )
    assert res_one_off["verdict"] == "premature_zero_violation"
    assert res_one_off["branch_zero_count"] == 1
    assert res_one_off["strictly_continuous_positive"] is False

    # 8. Legacy require_branch_powers=False preserves total-power behavior with truthful metadata
    res_legacy = audit_continuous_heating(
        trace,
        lifecycle_events=lc,
        branch_powers=None,
        require_branch_powers=False,
    )
    assert res_legacy["verdict"] == "nominal_continuous"
    assert res_legacy["strictly_continuous_positive"] is True
    assert res_legacy["branch_evidence_complete"] is False
    assert res_legacy["active_branch_sample_count"] == 0
