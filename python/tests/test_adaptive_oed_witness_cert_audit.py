"""PR #47A regression tests: lossless semantic clock witness, pre-seal thermal provenance, and
applied-power smoothness/plateau/alternation audit (Stage Review #3 Phase 2 + Astra #44 §§B2, B4)."""

from __future__ import annotations

import copy
import hashlib
import math
import os
import sys
from collections.abc import Callable
from dataclasses import make_dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed import certify_trace
from formal.adaptive_oed.baselines import (
    SnodgrassDerivController,
    audit_continuous_heating,
)
from formal.adaptive_oed.certify_trace import (
    PreSealGeneratorManifest,
    StepCertificate,
    ThermalEnergySnapshot,
    TraceCertificateCollector,
    _canonical_sha256,
    build_preseal_generator_manifest,
    check_step_certificate,
    compute_certifier_code_digest,
    compute_plant_generator_config_digest,
    seal_publication_bundle,
    snapshot_plant_energy,
    to_rational,
    verify_publication_bundle,
    verify_thermal_provenance_against_root,
    verify_trace_chain_in_lean,
)
from formal.adaptive_oed.clock_witness import (
    CLOCK_CONFIG_DIGEST_SCHEMA_VERSION,
    CLOCK_DIGEST_SCHEMA_VERSION,
    CLOCK_PUBLICATION_DIGEST_SCHEMA_VERSION,
    ClockWitnessError,
    RecordedClock,
    build_tick_clock_witness,
    compute_clock_config_digest,
    compute_tick_publication_digest,
    validate_clock_witnesses,
)
from formal.adaptive_oed.contracts import (
    BeliefSnapshot,
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.physics import DEFAULT_T_GRID_K
from formal.adaptive_oed.planner import PlannerConfig
from formal.adaptive_oed.plant import (
    BenchmarkScenario,
    CoupledCryoPlant,
    make_benchmark_scenarios,
)
from formal.adaptive_oed.sbc_coupled import (
    MatchedPriorPredictivePlant,
    PriorPredictivePlant,
    build_prior_from_assembly,
    draw_prior_theta,
)


def _sample_state(
    *, actuator_mode: str = "TRACK", tripped: bool = False, now_s: float = 1.0
) -> PlantState:
    return PlantState(
        now_s=now_s,
        t2_latest_k=285.1234567890123,
        t1_latest_k=290.25,
        tf_top_latest_k=287.0,
        tf_mid_latest_k=286.5,
        tf_bot_latest_k=286.0,
        t_screen_latest_k=290.0,
        heater_temp_est_k=288.0,
        power_a_w=0.4,
        power_b_w=0.2,
        last_applied_power_w=0.6,
        actuator_mode=actuator_mode,  # type: ignore[arg-type]
        tripped=tripped,
    )


def _sample_events(*, now_s: float = 1.0) -> tuple[InputEvent, ...]:
    return (
        InputEvent(
            channel="T2",
            conversion_id=101,
            sample_time_s=now_s - 0.05,
            available_time_s=now_s,
            aperture_s=0.125,
            value=285.1234567890123,
            unit="K",
            quality="good",
            calibration_id="ls218_cal_v1",
            source_id="ls218_sim",
        ),
        InputEvent(
            channel="U_A",
            conversion_id=102,
            sample_time_s=now_s - 0.02,
            available_time_s=now_s,
            aperture_s=0.05,
            value=4.47213595499958,
            unit="V",
            quality="good",
            calibration_id="k2604b_cal_v1",
            source_id="keithley_sim",
        ),
    )


def _run_short_certified_trace(
    scenario=None,
    *,
    n_steps: int = 3,
    dt_s: float = 0.2,
    powers_w: tuple[float, ...] = (0.0, 0.2, 0.35),
    plant_factory: Callable[[BenchmarkScenario, PlantConfig], CoupledCryoPlant] = CoupledCryoPlant,
):
    cfg = PlantConfig(dt_control_s=dt_s, t_init_k=300.0)
    sc = (
        scenario
        if scenario is not None
        else BenchmarkScenario(scenario_id="dev_01_nominal", seed=1001, split="dev")
    )
    plant = plant_factory(sc, cfg)
    st = plant.reset(sc)
    manifest = build_preseal_generator_manifest(plant)
    collector = TraceCertificateCollector(cfg, plant=plant)

    t_grid = (4.5, 10.0, 20.0, 40.0, 80.0, 170.0, 280.0)
    belief = BeliefSnapshot(
        now_s=0.0,
        unique_conversions=0,
        t_grid_k=t_grid,
        q2_mean_w=(1.0, 5.0, 12.0, 22.0, 35.0, 48.0, 55.0),
        q2_sd_w=tuple(0.25 for _ in t_grid),
        qc_latest_mean_w=50.0,
        qc_latest_sd_w=0.25,
        net_latest_mean_w=49.5,
        net_latest_sd_w=0.25,
        background_mean_w=0.35,
        background_sd_w=0.10,
        visited_mask=tuple(True for _ in t_grid),
        nis_chi2=1.0,
        miscalibration_flag=False,
        covariance_inflated=False,
        relin_count=1,
        last_map_relin_s=0.0,
    )

    ledger = ObservationLedger()
    for k in range(n_steps):
        p_cmd = float(powers_w[k % len(powers_w)])
        e_before = snapshot_plant_energy(plant)
        st_after = plant.advance(p_cmd, dt_s=dt_s, actuator_mode="TRACK")
        e_after = snapshot_plant_energy(plant)
        raw_evs = plant.observe()
        accepted_evs = ledger.ingest(raw_evs, st_after.now_s)
        # Filter out pre-interval t=0 power samples on heated steps so step power events match [t_k, t_{k+1}]
        good_evs = tuple(e for e in accepted_evs if e.quality == "good")
        bad_evs = tuple(e for e in accepted_evs if e.quality != "good")
        act = ControlAction(
            power_w=p_cmd,
            mode="free" if p_cmd == 0.0 else "active",
            reason="unit_test_ramp",
            actuator_mode="TRACK",
            lifecycle_phase="PRE_ENGAGE" if p_cmd == 0.0 else "ACTIVE_CONTINUOUS_HEATING",
        )
        belief_k = replace(
            belief,
            now_s=float(st_after.now_s),
            unique_conversions=ledger.unique_count,
        )
        collector.record_step(
            state_before=st,
            action=act,
            belief=belief_k,
            accepted_events=good_evs,
            bad_events=bad_evs,
            dt_s=dt_s,
            interval_start_s=float(st.now_s),
            applied_state=st_after,
            decision_kind="HOLD",
            energy_before=e_before,
            energy_after=e_after,
            applied_power_w=float(st_after.last_applied_power_w),
            power_a_w=float(st_after.power_a_w),
            power_b_w=float(st_after.power_b_w),
            actuator_mode=st_after.actuator_mode,
            lifecycle_phase="PRE_ENGAGE" if p_cmd == 0.0 else "ACTIVE_CONTINUOUS_HEATING",
        )
        st = st_after

    pub = {
        "t_grid_k": [float(x) for x in t_grid],
        "q2_mean_w": [float(x) for x in belief.q2_mean_w],
        "q2_sd_w": [float(x) for x in belief.q2_sd_w],
        "visited_mask": [True] * len(t_grid),
        "recovered_mask": [True] * len(t_grid),
        "replay_verified": False,
    }
    return sc, cfg, plant, manifest, list(collector.certificates), pub


# ---------------------------------------------------------------------------
# 1. clock_witness.py — lossless binary64 & full semantic binding (Phase2.md:68, Astra #44 §B2)
# ---------------------------------------------------------------------------


def test_clock_witness_lossless_binary64_distinguishes_sub_12_digit_deltas() -> None:
    assert CLOCK_DIGEST_SCHEMA_VERSION == "oed2_clock_digest_v2"
    assert CLOCK_CONFIG_DIGEST_SCHEMA_VERSION == "oed2_clock_config_digest_v2"
    assert CLOCK_PUBLICATION_DIGEST_SCHEMA_VERSION == "oed2_tick_publication_digest_v2"

    cfg_a = PlantConfig(t_init_k=300.0)
    cfg_b = PlantConfig(t_init_k=300.0 + 1e-12)
    planner_cfg = PlannerConfig()
    # Both format identically under `:.12g` ("300"), but IEEE-754 hex MUST distinguish them.
    assert f"{cfg_a.t_init_k:.12g}" == f"{cfg_b.t_init_k:.12g}"
    assert compute_clock_config_digest(cfg_a, planner_cfg) != compute_clock_config_digest(
        cfg_b, planner_cfg
    )

    st_a = _sample_state()
    st_b = replace(st_a, t2_latest_k=st_a.t2_latest_k + 1e-12)
    assert f"{st_a.t2_latest_k:.12g}" == f"{st_b.t2_latest_k:.12g}"
    evs = _sample_events()
    assert compute_tick_publication_digest(
        tick_index=0, state=st_a, new_events=evs, ledger_unique_count=2
    ) != compute_tick_publication_digest(
        tick_index=0, state=st_b, new_events=evs, ledger_unique_count=2
    )


def test_clock_witness_rejects_nonfinite_and_bool_as_number() -> None:
    planner_cfg = PlannerConfig()
    with pytest.raises(ClockWitnessError):
        compute_clock_config_digest(PlantConfig(t_init_k=float("nan")), planner_cfg)
    with pytest.raises(ClockWitnessError):
        compute_clock_config_digest(PlantConfig(p_max_w=float("inf")), planner_cfg)
    with pytest.raises(ClockWitnessError):
        compute_clock_config_digest(PlantConfig(dt_control_s=True), planner_cfg)  # type: ignore[arg-type]

    st_bad = replace(_sample_state(), now_s=True)  # type: ignore[arg-type]
    with pytest.raises(ClockWitnessError):
        compute_tick_publication_digest(
            tick_index=0, state=st_bad, new_events=_sample_events(), ledger_unique_count=2
        )

    ev_nan = replace(_sample_events()[0], value=float("nan"))
    with pytest.raises(ClockWitnessError):
        compute_tick_publication_digest(
            tick_index=0, state=_sample_state(), new_events=(ev_nan,), ledger_unique_count=2
        )

    # Legitimate bad-quality dropout event (quality="bad", value=NaN) hashes deterministically
    # and stays distinct from +inf and 0.0 while still rejecting bool-as-number.
    ev_bad_nan = replace(_sample_events()[0], quality="bad", value=float("nan"))
    ev_bad_inf = replace(_sample_events()[0], quality="bad", value=float("inf"))
    ev_bad_zero = replace(_sample_events()[0], quality="bad", value=0.0)
    d_bad_nan = compute_tick_publication_digest(
        tick_index=0, state=_sample_state(), new_events=(ev_bad_nan,), ledger_unique_count=2
    )
    d_bad_inf = compute_tick_publication_digest(
        tick_index=0, state=_sample_state(), new_events=(ev_bad_inf,), ledger_unique_count=2
    )
    d_bad_zero = compute_tick_publication_digest(
        tick_index=0, state=_sample_state(), new_events=(ev_bad_zero,), ledger_unique_count=2
    )
    assert len({d_bad_nan, d_bad_inf, d_bad_zero}) == 3
    with pytest.raises(ClockWitnessError):
        compute_tick_publication_digest(
            tick_index=0,
            state=_sample_state(),
            new_events=(replace(_sample_events()[0], quality="bad", value=True),),  # type: ignore[arg-type]
            ledger_unique_count=2,
        )


def test_clock_config_digest_preserves_disabled_speed_veto_sentinel() -> None:
    config = PlantConfig()
    planner = PlannerConfig()
    disabled = replace(planner, terminal_ramp_veto_v_guard_k_per_s=math.inf)
    digest = compute_clock_config_digest(config, disabled)
    assert digest == compute_clock_config_digest(config, disabled)
    for value in (0.0, planner.terminal_ramp_veto_v_guard_k_per_s, sys.float_info.max):
        finite = replace(planner, terminal_ramp_veto_v_guard_k_per_s=value)
        assert compute_clock_config_digest(config, finite) != digest

    for value in (math.nan, -math.inf, True, np.bool_(False), {"__nonfinite__": "+inf"}):
        invalid = replace(planner, terminal_ramp_veto_v_guard_k_per_s=value)
        with pytest.raises(ClockWitnessError, match="planner_config.terminal_ramp_veto_v_guard_k_per_s"):
            compute_clock_config_digest(config, invalid)
    with pytest.raises(ClockWitnessError, match="planner_config.deadline_ms"):
        compute_clock_config_digest(config, replace(planner, deadline_ms=math.inf))

    other_config = make_dataclass("OtherConfig", [("terminal_ramp_veto_v_guard_k_per_s", float)])
    with pytest.raises(ClockWitnessError, match="planner_config.terminal_ramp_veto_v_guard_k_per_s"):
        compute_clock_config_digest(config, other_config(math.inf))


def test_clock_config_digest_rejects_reserved_sentinel_key_in_user_config() -> None:
    config = PlantConfig()
    planner = PlannerConfig()
    fake_tag = {"__nonfinite__": "+inf"}
    fake_tag_type = make_dataclass("FakeTag", [("__nonfinite__", str)])

    with pytest.raises(ClockWitnessError, match="^reserved_sentinel_key:__nonfinite__$"):
        compute_clock_config_digest(
            config, replace(planner, engagement_mode=fake_tag)  # type: ignore[arg-type]
        )

    for probe in (fake_tag, [fake_tag], fake_tag_type("+inf")):
        with pytest.raises(ClockWitnessError, match="^reserved_sentinel_key:__nonfinite__$"):
            compute_clock_config_digest(config, planner, extra_config={"probe": probe})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_clock_publication_still_rejects_nonfinite_state_and_good_event(value: float) -> None:
    state = _sample_state()
    event = _sample_events()[0]
    with pytest.raises(ClockWitnessError, match="state.t2_latest_k"):
        compute_tick_publication_digest(
            tick_index=0, state=replace(state, t2_latest_k=value),
            new_events=(event,), ledger_unique_count=1,
        )
    with pytest.raises(ClockWitnessError, match="value"):
        compute_tick_publication_digest(
            tick_index=0, state=state,
            new_events=(replace(event, value=value),), ledger_unique_count=1,
        )


def test_clock_witness_binds_all_semantic_state_and_event_fields_and_fails_replay_on_mutation() -> None:
    st_base = _sample_state(actuator_mode="TRACK", tripped=False)
    evs_base = _sample_events()
    base_digest = compute_tick_publication_digest(
        tick_index=1,
        state=st_base,
        new_events=evs_base,
        ledger_unique_count=2,
        journal_id="journal_c1_a",
    )

    # Every semantic mutation MUST change the publication digest
    mutations = [
        ("actuator_mode", replace(st_base, actuator_mode="TRIP"), evs_base, "journal_c1_a"),
        ("tripped", replace(st_base, tripped=True), evs_base, "journal_c1_a"),
        ("t2_unit", st_base, (replace(evs_base[0], unit="C"), evs_base[1]), "journal_c1_a"),
        (
            "calibration_id",
            st_base,
            (replace(evs_base[0], calibration_id="ls218_cal_v2"), evs_base[1]),
            "journal_c1_a",
        ),
        (
            "source_id",
            st_base,
            (replace(evs_base[0], source_id="spoofed_sensor"), evs_base[1]),
            "journal_c1_a",
        ),
        (
            "aperture_s",
            st_base,
            (replace(evs_base[0], aperture_s=0.25), evs_base[1]),
            "journal_c1_a",
        ),
        (
            "sample_time_s",
            st_base,
            (replace(evs_base[0], sample_time_s=0.90), evs_base[1]),
            "journal_c1_a",
        ),
        (
            "available_time_s",
            st_base,
            (replace(evs_base[0], available_time_s=0.99), evs_base[1]),
            "journal_c1_a",
        ),
        (
            "conversion_id",
            st_base,
            (replace(evs_base[0], conversion_id=999), evs_base[1]),
            "journal_c1_a",
        ),
        (
            "quality",
            st_base,
            (replace(evs_base[0], quality="bad"), evs_base[1]),
            "journal_c1_a",
        ),
        ("journal_id", st_base, evs_base, "journal_c1_b"),
    ]
    for label, st_mut, evs_mut, j_mut in mutations:
        mut_digest = compute_tick_publication_digest(
            tick_index=1,
            state=st_mut,
            new_events=evs_mut,
            ledger_unique_count=2,
            journal_id=j_mut,
        )
        assert mut_digest != base_digest, f"mutation {label!r} failed to change publication digest"

    # End-to-end build_tick_clock_witness -> RecordedClock & validate_clock_witnesses reject every semantic mutation
    cfg = PlantConfig()
    pcfg = PlannerConfig()
    cfg_digest = compute_clock_config_digest(cfg, pcfg, journal_id="journal_c1_a")
    pub_digest = compute_tick_publication_digest(
        tick_index=0,
        state=st_base,
        new_events=evs_base,
        ledger_unique_count=2,
        journal_id="journal_c1_a",
    )
    w = build_tick_clock_witness(
        tick_index=0,
        now_s=st_base.now_s,
        config_digest=cfg_digest,
        publication_digest=pub_digest,
        t_start_monotonic_s=10.0,
        t_post_infer_s=10.002,
        t_budget_check_s=10.003,
        t_post_plan_s=10.006,
        t_end_monotonic_s=10.007,
        stage_labels=("t_start", "t_post_infer", "t_budget_check", "t_post_plan", "t_end"),
        deadline_budget_ms=100.0,
    )
    audit = validate_clock_witnesses(
        [w],
        expected_deadline_budget_ms=100.0,
        expected_tick_count=1,
        expected_now_s_seq=[st_base.now_s],
        expected_config_digest=cfg_digest,
        expected_publication_digests=[pub_digest],
    )
    assert audit["structural_valid"] is True, audit

    # Honest replay passes
    rec_ok = RecordedClock([w], expected_config_digest=cfg_digest)
    rec_ok.begin_tick(
        tick_index=0,
        now_s=st_base.now_s,
        config_digest=cfg_digest,
        publication_digest=pub_digest,
    )

    # Replaying with mutated actuator_mode, tripped, unit, calibration_id, source_id, or quality MUST fail
    for st_mut, evs_mut in (
        (replace(st_base, actuator_mode="TRIP"), evs_base),
        (replace(st_base, tripped=True), evs_base),
        (st_base, (replace(evs_base[0], unit="C"), evs_base[1])),
        (st_base, (replace(evs_base[0], calibration_id="tampered_cal"), evs_base[1])),
        (st_base, (replace(evs_base[0], source_id="tampered_src"), evs_base[1])),
        (st_base, (replace(evs_base[0], quality="bad"), evs_base[1])),
    ):
        mut_pub_digest = compute_tick_publication_digest(
            tick_index=0,
            state=st_mut,
            new_events=evs_mut,
            ledger_unique_count=2,
            journal_id="journal_c1_a",
        )
        rec_bad = RecordedClock([w], expected_config_digest=cfg_digest)
        with pytest.raises(ClockWitnessError):
            rec_bad.begin_tick(
                tick_index=0,
                now_s=st_mut.now_s,
                config_digest=cfg_digest,
                publication_digest=mut_pub_digest,
            )
        audit_bad = validate_clock_witnesses(
            [w],
            expected_deadline_budget_ms=100.0,
            expected_config_digest=cfg_digest,
            expected_publication_digests=[mut_pub_digest],
        )
        assert audit_bad["structural_valid"] is False


# ---------------------------------------------------------------------------
# 2. certify_trace.py — full generator_config_digest, pre-seal +1 J shift,
#    PreSealGeneratorManifest, & independent plant replay (Phase2.md:70, Astra #44 §B4)
# ---------------------------------------------------------------------------


def test_generator_config_digest_covers_all_physics_and_prior_draw_fields() -> None:
    base_sc = BenchmarkScenario(scenario_id="dev_01_nominal", seed=1001, split="dev")
    base_cfg = PlantConfig(dt_control_s=0.2, t_init_k=300.0)
    p0 = CoupledCryoPlant(base_sc, base_cfg)
    p0.reset(base_sc)
    d0 = compute_plant_generator_config_digest(p0)
    assert d0.startswith("sha256:") and len(d0) == 71
    assert compute_certifier_code_digest().startswith("sha256:")

    # Identical scenario & config produce identical digest
    p0_clone = CoupledCryoPlant(base_sc, base_cfg)
    p0_clone.reset(base_sc)
    assert compute_plant_generator_config_digest(p0_clone) == d0

    # Every physically relevant scenario/config mutation MUST change generator_config_digest
    scenario_mutations = [
        ("background_b0_w", replace(base_sc, background_b0_w=base_sc.background_b0_w + 1.0)),
        ("cp_scale", replace(base_sc, cp_scale=base_sc.cp_scale * 1.10)),
        ("memory_strength_w", replace(base_sc, memory_strength_w=base_sc.memory_strength_w + 1.5)),
        ("background_fix_frac", replace(base_sc, background_fix_frac=0.35)),
        ("gm_ripple_amp_k", replace(base_sc, gm_ripple_amp_k=base_sc.gm_ripple_amp_k + 0.02)),
        ("screen_final_k", replace(base_sc, screen_final_k=base_sc.screen_final_k + 5.0)),
        ("seed", replace(base_sc, seed=base_sc.seed + 1)),
    ]
    for name, sc_mut in scenario_mutations:
        p_mut = CoupledCryoPlant(sc_mut, base_cfg)
        p_mut.reset(sc_mut)
        assert compute_plant_generator_config_digest(p_mut) != d0, (
            f"generator_config_digest missed scenario field {name!r}"
        )

    cfg_mut = replace(base_cfg, t_init_k=299.0)
    p_cfg_mut = CoupledCryoPlant(base_sc, cfg_mut)
    p_cfg_mut.reset(base_sc)
    assert compute_plant_generator_config_digest(p_cfg_mut) != d0

    # PriorPredictivePlant draw mutation MUST change generator_config_digest
    prior = build_prior_from_assembly(base_cfg.assembly_prior)
    draw_a = draw_prior_theta(prior, np.random.default_rng(1001))
    draw_b = draw_prior_theta(prior, np.random.default_rng(1002))
    pp_a = PriorPredictivePlant(draw_a, base_sc, base_cfg)
    pp_a.reset(base_sc)
    pp_b = PriorPredictivePlant(draw_b, base_sc, base_cfg)
    pp_b.reset(base_sc)
    assert compute_plant_generator_config_digest(pp_a) != compute_plant_generator_config_digest(pp_b)


@pytest.mark.parametrize("plant_type", [PriorPredictivePlant, MatchedPriorPredictivePlant])
def test_root_provenance_binds_prior_predictive_temperature_grid(
    plant_type: type[PriorPredictivePlant],
) -> None:
    prior = build_prior_from_assembly(PlantConfig().assembly_prior)
    draw = draw_prior_theta(prior, np.random.default_rng(1001))
    grid = DEFAULT_T_GRID_K
    sc, cfg, plant, manifest, certs, _ = _run_short_certified_trace(
        n_steps=1, plant_factory=lambda sc, cfg: plant_type(draw, sc, cfg, t_grid_k=grid)
    )
    genuine = verify_thermal_provenance_against_root(certs, expected_manifest=manifest)
    assert genuine["passed"] is True, genuine["failures"]
    assert manifest.generator_config_digest == compute_plant_generator_config_digest(plant)

    for changed_knot in (grid[1] + 1.0, math.nextafter(grid[1], math.inf)):
        other_grid = (grid[0], changed_knot, *grid[2:])
        other = plant_type(draw, sc, cfg, t_grid_k=other_grid)
        other.reset(sc)
        # Match the run identity and salt so only the generator grid can distinguish the roots.
        other._plant_run_id = plant._plant_run_id
        other_digest = compute_plant_generator_config_digest(other)
        other_manifest = build_preseal_generator_manifest(other, salt=manifest.commitment_salt)
        assert other_manifest.initial_snapshot_digest == manifest.initial_snapshot_digest
        assert other_digest != manifest.generator_config_digest
        assert other_manifest.generator_config_digest == other_digest
        assert other_manifest.manifest_sha256 != manifest.manifest_sha256

        verdict = verify_thermal_provenance_against_root(certs, expected_manifest=other_manifest)
        assert verdict["passed"] is False
        assert verdict["root_provenance_verified"] is False
        assert any("generator_config_digest_mismatch_with_root" in f for f in verdict["failures"])


def test_empty_or_whitespace_generator_config_digest_rejected_under_strict_provenance() -> None:
    _sc, _cfg, _plant, _manifest, certs, pub = _run_short_certified_trace()

    for bad_digest in ("", "   ", "sha256:not_hex"):
        bad_certs = [replace(c, generator_config_digest=bad_digest) for c in certs]
        with pytest.raises(ValueError, match="generator_config_digest"):
            seal_publication_bundle(bad_certs, pub, require_snapshot_provenance=True)
        ok, fails = verify_publication_bundle(bad_certs, pub, require_snapshot_provenance=True)
        assert not ok
        assert any("generator_config_digest" in f for f in fails)

    # Whitespace / malformed non-empty digest fails even at single-step level
    ws_cert = replace(certs[0], generator_config_digest="   ")
    res = check_step_certificate(ws_cert)
    assert not res.passed
    assert not res.thermal_certified


def test_preseal_paired_plus_1j_accumulator_shift_and_index_shift_blocked() -> None:
    _sc, _cfg, _plant, _manifest, certs, pub = _run_short_certified_trace()

    def _shift_snap(snap: ThermalEnergySnapshot, *, dh_ab: float = 0.0, dbg: float = 0.0, dstep: int = 0) -> ThermalEnergySnapshot:
        return replace(
            snap,
            plant_step_index=snap.plant_step_index + dstep,
            e_heater_ab_j=snap.e_heater_ab_j + dh_ab,
            e_heater_absorbed_j=snap.e_heater_absorbed_j + dh_ab,
            e_bg_signed_j=snap.e_bg_signed_j + dbg,
            e_cool_j=snap.e_cool_j + dbg,
        )

    # 1) Pre-seal +1 J paired shift on (e_heater_ab_j, e_heater_absorbed_j) keeping all deltas exact
    shifted_ab = [
        replace(
            c,
            thermal_before=_shift_snap(c.thermal_before, dh_ab=1.0),  # type: ignore[arg-type]
            thermal_after=_shift_snap(c.thermal_after, dh_ab=1.0),  # type: ignore[arg-type]
        )
        for c in certs
    ]
    res_ab = check_step_certificate(shifted_ab[0])
    assert not res_ab.passed
    assert not res_ab.thermal_certified
    assert any("reset_step0_nonzero_energy_accumulators" in f for f in res_ab.failures)
    # Survives JSON round-trip fail-closed
    rt_ab = StepCertificate.from_dict(shifted_ab[0].to_dict())
    assert not check_step_certificate(rt_ab).thermal_certified
    with pytest.raises(ValueError, match="reset_step0_nonzero_energy_accumulators"):
        seal_publication_bundle(shifted_ab, pub, require_snapshot_provenance=True)

    # 2) Pre-seal +1 J paired shift on (e_bg_signed_j, e_cool_j)
    shifted_bg = [
        replace(
            c,
            thermal_before=_shift_snap(c.thermal_before, dbg=1.0),  # type: ignore[arg-type]
            thermal_after=_shift_snap(c.thermal_after, dbg=1.0),  # type: ignore[arg-type]
        )
        for c in certs
    ]
    res_bg = check_step_certificate(shifted_bg[0])
    assert not res_bg.passed
    assert not res_bg.thermal_certified

    # 3) Attempt to dodge step-0 reset check by shifting plant_step_index 0->1 without PriorChainWitness
    shifted_idx = [
        replace(
            c,
            interval_start=c.interval_start + Fraction(1, 5),
            now=c.now + Fraction(1, 5),
            plant_step_index_before=(c.plant_step_index_before or 0) + 1,
            plant_step_index_after=(c.plant_step_index_after or 0) + 1,
            thermal_before=replace(
                _shift_snap(c.thermal_before, dh_ab=1.0, dstep=1),  # type: ignore[arg-type]
                now_s=c.thermal_before.now_s + 0.2,  # type: ignore[union-attr]
            ),
            thermal_after=replace(
                _shift_snap(c.thermal_after, dh_ab=1.0, dstep=1),  # type: ignore[arg-type]
                now_s=c.thermal_after.now_s + 0.2,  # type: ignore[union-attr]
            ),
        )
        for c in certs
    ]
    with pytest.raises(ValueError, match="unanchored_nonzero_plant_step_index_without_prior_witness"):
        seal_publication_bundle(shifted_idx, pub, require_snapshot_provenance=True)
    ok_idx, fails_idx = verify_publication_bundle(
        shifted_idx, pub, require_snapshot_provenance=True
    )
    assert not ok_idx
    assert any("unanchored_nonzero_plant_step_index_without_prior_witness" in f for f in fails_idx)

    # 4) Lean 4 kernel rejects pre-seal +1 J shifted step when Lean is available or required
    lean_req = os.environ.get("OED2_REQUIRE_LEAN", "0") == "1"
    try:
        lean_res = verify_trace_chain_in_lean(
            shifted_ab, require_fresh_start=True, expected=False
        )
    except FileNotFoundError:
        if lean_req:
            raise
    else:
        assert lean_res.passed, lean_res.stderr


def test_preseal_generator_manifest_and_independent_plant_replay_catch_preseal_fabrication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sc, cfg, _plant, manifest, certs, pub = _run_short_certified_trace()

    # Manifest hiding salt & self-verification
    manifest_rt = PreSealGeneratorManifest.from_dict(manifest.to_dict())
    assert manifest_rt == manifest
    tampered_m = replace(manifest, expected_power_gain=manifest.expected_power_gain + 0.01)
    ok_tm, _ = tampered_m.verify_self()
    assert not ok_tm

    sealed_certs, sealed_pub = seal_publication_bundle(
        certs,
        pub,
        require_snapshot_provenance=True,
        expected_generator_config_digest=manifest.generator_config_digest,
        expected_initial_snapshot_digest=manifest.initial_snapshot_digest,
        expected_plant_run_id=manifest.plant_run_id,
    )

    # Independent fresh verifier-owned plant passes full root + replay verification
    verifier_plant = CoupledCryoPlant(sc, cfg)
    verifier_plant.reset(sc)
    verdict_ok = verify_thermal_provenance_against_root(
        sealed_certs,
        expected_manifest=manifest,
        expected_manifest_sha256=manifest.manifest_sha256,
        publication=sealed_pub,
        independent_replay_plant=verifier_plant,
    )
    assert verdict_ok["passed"] is True, verdict_ok["failures"]
    assert verdict_ok["thermal_certified"] is True
    assert verdict_ok["python_thermal_binding_verified"] is True
    assert verdict_ok["thermal_publication_binding_verified"] is True
    assert verdict_ok["root_provenance_verified"] is True
    assert verdict_ok["independent_plant_replay_verified"] is True
    assert verdict_ok["plant_physics_validation"] == "independent_plant_replay_verified"

    # Pre-seal fabrication: attacker adds +0.5 J to BOTH e_cool_j and subtracts 0.5 J from h_total_j
    # AFTER step 0 (preserving step-0 zeros, local exact balance dH == e_in - e_out, and re-sealing!)
    forged_certs = copy.deepcopy(certs)
    shift_j = 0.5
    for idx in range(len(forged_certs)):
        c = forged_certs[idx]
        tb = c.thermal_before
        ta = c.thermal_after
        assert tb is not None and ta is not None
        if idx == 0:
            new_ta = replace(
                ta,
                h_total_j=ta.h_total_j - shift_j,
                e_cool_j=ta.e_cool_j + shift_j,
            )
            dh = new_ta.h_total_j - tb.h_total_j
            de_in = (new_ta.e_heater_absorbed_j - tb.e_heater_absorbed_j) + (
                new_ta.e_bg_signed_j - tb.e_bg_signed_j
            )
            de_out = new_ta.e_cool_j - tb.e_cool_j
            forged_certs[idx] = replace(
                c,
                thermal_after=new_ta,
                d_h_real=Fraction(round(dh * 10**9), 10**9),
                e_in=Fraction(round(de_in * 10**9), 10**9),
                e_out=Fraction(round(de_out * 10**9), 10**9),
            )
        else:
            new_tb = replace(
                tb,
                h_total_j=tb.h_total_j - shift_j,
                e_cool_j=tb.e_cool_j + shift_j,
            )
            new_ta = replace(
                ta,
                h_total_j=ta.h_total_j - shift_j,
                e_cool_j=ta.e_cool_j + shift_j,
            )
            forged_certs[idx] = replace(c, thermal_before=new_tb, thermal_after=new_ta)

    # Attacker legitimately re-seals the fabricated bundle (still passes local self-consistency!)
    forged_sealed, forged_pub = seal_publication_bundle(
        forged_certs, pub, require_snapshot_provenance=True
    )
    pub_local_ok, _ = verify_publication_bundle(
        forged_sealed, forged_pub, require_snapshot_provenance=True
    )
    assert pub_local_ok is True

    # Independent verifier plant replay CATCHES the pre-seal fabrication immediately!
    verifier_plant_2 = CoupledCryoPlant(sc, cfg)
    verifier_plant_2.reset(sc)
    verdict_forged = verify_thermal_provenance_against_root(
        forged_sealed,
        expected_manifest=manifest,
        publication=forged_pub,
        independent_replay_plant=verifier_plant_2,
    )
    assert verdict_forged["passed"] is False
    assert verdict_forged["independent_plant_replay_verified"] is False
    assert verdict_forged["plant_physics_validation"] == "unverified"
    assert any("independent_replay.step_0:" in f for f in verdict_forged["failures"])

    invalid_tolerances = (
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        math.nan,
        math.inf,
        -math.inf,
        -1e-9,
        0.5,
        2e-6,
        "1e-7",
        None,
    )
    verifier_plant_2.reset(sc)
    with monkeypatch.context() as patch:
        patch.setattr(
            certify_trace,
            "snapshot_plant_energy",
            lambda _plant: pytest.fail("replay started with an invalid tolerance"),
        )
        for field in ("replay_energy_tol_j", "replay_temp_tol_k"):
            for value in invalid_tolerances:
                verdict = verify_thermal_provenance_against_root(
                    forged_sealed,
                    expected_manifest=manifest,
                    publication=forged_pub,
                    independent_replay_plant=verifier_plant_2,
                    **{field: value},
                )
                assert verdict["passed"] is False
                assert verdict["thermal_certified"] is False
                assert verdict["independent_plant_replay_verified"] is False
                assert verdict["plant_physics_validation"] == "unverified"
                assert verdict["failures"] == [f"independent_replay.invalid_{field}"]
                assert verdict[f"effective_{field}"] is None

    # Swapping scenario parameter (+1 W background_b0_w) is caught by PreSealGeneratorManifest alone!
    sc_alt = replace(sc, background_b0_w=sc.background_b0_w + 1.0)
    _, _, _, _, alt_certs, alt_pub = _run_short_certified_trace(scenario=sc_alt)
    alt_sealed, alt_sealed_pub = seal_publication_bundle(
        alt_certs, alt_pub, require_snapshot_provenance=True
    )
    verdict_alt = verify_thermal_provenance_against_root(
        alt_sealed,
        expected_manifest=manifest,
        publication=alt_sealed_pub,
    )
    assert verdict_alt["passed"] is False
    assert any("generator_config_digest_mismatch_with_root" in f for f in verdict_alt["failures"])


@pytest.mark.parametrize("step_index", [0, 1], ids=["initial", "after-step"])
@pytest.mark.parametrize(
    ("field", "energy_tol_j", "temp_tol_k"),
    [("t2_model_k", 1e-6, 1e-7), ("h_total_j", 1e-7, 1e-6)],
)
def test_independent_replay_tolerances_match_snapshot_units(
    monkeypatch: pytest.MonkeyPatch,
    step_index: int,
    field: str,
    energy_tol_j: float,
    temp_tol_k: float,
) -> None:
    sc, cfg, _, manifest, certs, _ = _run_short_certified_trace()
    verifier = CoupledCryoPlant(sc, cfg)
    verifier.reset(sc)

    def offset_snapshot(plant: CoupledCryoPlant) -> ThermalEnergySnapshot:
        snapshot = snapshot_plant_energy(plant)
        if snapshot.plant_step_index == step_index:
            return replace(snapshot, **{field: getattr(snapshot, field) + 5e-7})
        return snapshot

    monkeypatch.setattr(certify_trace, "snapshot_plant_energy", offset_snapshot)
    verdict = verify_thermal_provenance_against_root(
        certs,
        expected_manifest=manifest,
        independent_replay_plant=verifier,
        replay_energy_tol_j=energy_tol_j,
        replay_temp_tol_k=temp_tol_k,
    )
    assert verdict["passed"] is False
    assert verdict["independent_plant_replay_verified"] is False
    prefix = "initial_" if step_index == 0 else "step_0:"
    assert any(f.startswith(f"independent_replay.{prefix}{field}_mismatch:") for f in verdict["failures"])


@pytest.mark.parametrize("field", ["t2_model_k", "h_total_j"])
@pytest.mark.parametrize("step_index", [0, 1], ids=["initial", "after-step"])
def test_independent_replay_rejects_nonfinite_snapshot_values(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    step_index: int,
) -> None:
    sc, cfg, _, manifest, certs, _ = _run_short_certified_trace(n_steps=1)
    verifier = CoupledCryoPlant(sc, cfg)
    snapshot_field = "thermal_before" if step_index == 0 else "thermal_after"
    snapshot = getattr(certs[0], snapshot_field)
    assert snapshot is not None
    prefix = "initial_" if step_index == 0 else "step_0:"

    def nonfinite_replay_snapshot(plant: CoupledCryoPlant) -> ThermalEnergySnapshot:
        actual = snapshot_plant_energy(plant)
        if actual.plant_step_index == step_index:
            return replace(actual, **{field: math.nan})
        return actual

    for corrupt_replay in (False, True):
        verifier.reset(sc)
        checked_certs = certs
        with monkeypatch.context() as patch:
            if corrupt_replay:
                patch.setattr(certify_trace, "snapshot_plant_energy", nonfinite_replay_snapshot)
            else:
                corrupt = replace(snapshot, **{field: math.nan})
                checked_certs = [replace(certs[0], **{snapshot_field: corrupt})]
            verdict = verify_thermal_provenance_against_root(
                checked_certs, expected_manifest=manifest, independent_replay_plant=verifier
            )
        assert verdict["passed"] is False
        assert verdict["independent_plant_replay_verified"] is False
        assert any(
            f.startswith(f"independent_replay.{prefix}{field}_mismatch:") for f in verdict["failures"]
        )


@pytest.mark.parametrize("tolerance", [0.0, 5e-7])
def test_independent_replay_accepts_stricter_tolerances_on_identical_trace(tolerance: float) -> None:
    sc, cfg, _, manifest, certs, _ = _run_short_certified_trace(n_steps=1)
    verifier = CoupledCryoPlant(sc, cfg)
    verifier.reset(sc)
    verdict = verify_thermal_provenance_against_root(
        certs,
        expected_manifest=manifest,
        independent_replay_plant=verifier,
        replay_energy_tol_j=tolerance,
        replay_temp_tol_k=tolerance,
    )
    assert verdict["passed"] is True, verdict["failures"]
    assert verdict["independent_plant_replay_verified"] is True
    assert verdict["effective_replay_energy_tol_j"] == tolerance
    assert verdict["effective_replay_temp_tol_k"] == tolerance
    assert verdict["replay_tolerance_policy_version"] == "oed2_replay_tol_v1"


def test_snapshot_power_sum_tolerance_is_independent_of_energy_tolerance() -> None:
    _, _, _, _, certs, _ = _run_short_certified_trace(dt_s=2.0)
    cert = certs[1]
    for tol_j in (Fraction(1, 1_000_000), Fraction(2, 1_000_000)):
        for delta_w, passes in ((Fraction(1, 1_000_000), True), (Fraction(3, 2_000_000), False)):
            modified = replace(
                cert, energy_tol=tol_j, power_a_w=cert.power_w - cert.power_b_w + delta_w
            )
            result = check_step_certificate(modified, require_snapshot_provenance=True)
            assert result.thermal_certified is passes, result.failures
            assert ("thermal.power_w_branch_sum_mismatch" in result.failures) == (not passes)


def test_independent_replay_uses_bound_binary64_applied_power() -> None:
    power_w = 0.12345678949
    sc, cfg, plant, manifest, certs, pub = _run_short_certified_trace(
        n_steps=32, powers_w=(0.0,) + (power_w,) * 31,
    )
    sealed, publication = seal_publication_bundle(certs, pub, require_snapshot_provenance=True)
    # Exercise the serialized certificate path and the rational representation retained for Lean.
    chain = [StepCertificate.from_dict(c.to_dict()) for c in sealed]
    actual_power_w = plant.state().last_applied_power_w
    assert abs(actual_power_w - power_w) <= math.ulp(power_w)
    assert chain[-1].applied_power_w_exact_hex == actual_power_w.hex()
    assert chain[-1].power_w == Fraction(123456789, 1_000_000_000)

    verifier = CoupledCryoPlant(sc, cfg)
    verifier.reset(sc)
    exact = verify_thermal_provenance_against_root(
        chain, expected_manifest=manifest, publication=publication,
        independent_replay_plant=verifier, replay_energy_tol_j=math.nextafter(1e-12, 0.0),
    )
    assert exact["passed"] is True, exact["failures"]
    assert exact["independent_plant_replay_verified"] is True

    # Legacy receipts without the optional field still use the rational value.
    legacy = [replace(c, applied_power_w_exact_hex=None) for c in chain]
    verifier.reset(sc)
    quantized = verify_thermal_provenance_against_root(
        legacy, expected_manifest=manifest, independent_replay_plant=verifier,
        replay_energy_tol_j=1e-12,
    )
    assert quantized["passed"] is False
    assert quantized["independent_plant_replay_verified"] is False
    assert any("independent_replay.step_" in failure for failure in quantized["failures"])

    # Even a compatible alternative binary64 value changes the sealed publication binding.
    compatible_hex = math.nextafter(actual_power_w, math.inf).hex()
    compatible = [*chain[:-1], replace(chain[-1], applied_power_w_exact_hex=compatible_hex)]
    assert check_step_certificate(compatible[-1], require_snapshot_provenance=True).thermal_certified
    bound, failures = verify_publication_bundle(compatible, publication, require_snapshot_provenance=True)
    assert bound is False
    assert "publication.applied_powers_digest_mismatch" in failures
    assert "publication.binding_sha256_mismatch" in failures

    inconsistent_hex = (float(chain[-1].power_w) + 2e-9).hex()
    inconsistent = [*chain[:-1], replace(chain[-1], applied_power_w_exact_hex=inconsistent_hex)]
    verifier.reset(sc)
    rejected = verify_thermal_provenance_against_root(
        inconsistent, expected_manifest=manifest, independent_replay_plant=verifier,
    )
    assert rejected["passed"] is rejected["thermal_certified"] is False
    assert rejected["independent_plant_replay_verified"] is False
    assert "independent_replay.step_31:applied_power_w_exact_mismatch" in rejected["failures"]

    for malformed in (True, "nan", "inf", "0x1p+1024"):
        invalid = [*chain[:-1], replace(chain[-1], applied_power_w_exact_hex=malformed)]
        verifier.reset(sc)
        verdict = verify_thermal_provenance_against_root(
            invalid, expected_manifest=manifest, independent_replay_plant=verifier,
        )
        assert verdict["passed"] is verdict["independent_plant_replay_verified"] is False
        assert "independent_replay.step_31:invalid_applied_power_w_exact_hex" in verdict["failures"]


def test_root_provenance_checks_manifest_code_digest() -> None:
    _, _, _, manifest, certs, _ = _run_short_certified_trace()
    changed = replace(manifest, code_digest="sha256:" + "a" * 64)
    forged = replace(changed, manifest_sha256=_canonical_sha256(changed.canonical_payload()))
    assert forged.verify_self() == (True, ())

    verdict = verify_thermal_provenance_against_root(certs, expected_manifest=forged)
    assert verdict["passed"] is False
    assert verdict["root_provenance_verified"] is False
    assert verdict["failures"] == ["root_provenance.code_digest_mismatch"]

    pinned = verify_thermal_provenance_against_root(
        certs, expected_manifest=forged, expected_code_digest=forged.code_digest
    )
    assert pinned["passed"] is False
    assert pinned["root_provenance_verified"] is False
    assert pinned["failures"] == ["root_provenance.code_digest_mismatch"]

    for invalid_pin in ("", " \t", 123, True):
        verdict = verify_thermal_provenance_against_root(
            certs, expected_manifest=manifest, expected_code_digest=invalid_pin
        )
        assert verdict["passed"] is False
        assert verdict["root_provenance_verified"] is False
        assert verdict["failures"] == ["root_provenance.code_digest_mismatch"]

    for invalid_digest in ("", " \t", 123, None, True):
        for payload in (
            replace(manifest, code_digest=invalid_digest),
            {**manifest.to_dict(), "code_digest": invalid_digest},
        ):
            verdict = verify_thermal_provenance_against_root(certs, expected_manifest=payload)
            assert verdict["passed"] is False
            assert verdict["root_provenance_verified"] is False
            assert "root_provenance.code_digest_mismatch" in verdict["failures"]


def test_root_provenance_checks_explicit_code_digest_without_manifest() -> None:
    sc, cfg, _, manifest, certs, _ = _run_short_certified_trace()
    for pin in (manifest.code_digest, "sha256:" + "a" * 64, "", " \t", 123, True):
        verifier_plant = CoupledCryoPlant(sc, cfg)
        verifier_plant.reset(sc)
        verdict = verify_thermal_provenance_against_root(
            certs, expected_code_digest=pin, independent_replay_plant=verifier_plant
        )
        matches = pin == manifest.code_digest
        assert verdict["passed"] is matches
        assert verdict["root_provenance_verified"] is matches
        assert verdict["failures"] == ([] if matches else ["root_provenance.code_digest_mismatch"])


def test_root_provenance_checks_manifest_power_gain_against_independent_replay() -> None:
    sc, cfg, _, manifest, certs, _ = _run_short_certified_trace()
    changed = replace(manifest, expected_power_gain=manifest.expected_power_gain + 0.01)
    forged = replace(changed, manifest_sha256=_canonical_sha256(changed.canonical_payload()))
    assert forged.verify_self() == (True, ())

    verifier_plant = CoupledCryoPlant(sc, cfg)
    verifier_plant.reset(sc)
    verdict = verify_thermal_provenance_against_root(
        certs, expected_manifest=forged, independent_replay_plant=verifier_plant
    )
    assert verdict["passed"] is False
    assert verdict["independent_plant_replay_verified"] is False
    assert verdict["failures"] == ["root_provenance.expected_power_gain_mismatch"]


@pytest.mark.parametrize(
    ("first_changed_step", "delta_gain", "passes"),
    [
        pytest.param(0, 0.1, False, id="whole-trace"),
        pytest.param(2, 0.1, False, id="last-step-only"),
        pytest.param(2, 5e-13, True, id="within-tolerance"),
        pytest.param(2, 2e-12, False, id="outside-tolerance"),
    ],
)
def test_root_provenance_binds_certificate_power_gains_without_replay(
    first_changed_step: int, delta_gain: float, passes: bool
) -> None:
    _, _, _, manifest, certs, _ = _run_short_certified_trace()
    assert verify_thermal_provenance_against_root(certs, expected_manifest=manifest)["passed"] is True

    before = certs[first_changed_step].thermal_before
    assert before is not None
    initial_e_ab = before.e_heater_ab_j
    forged = certs[:first_changed_step]
    for cert in certs[first_changed_step:]:
        after = cert.thermal_after
        assert after is not None
        # Increase absorbed and cooling energy equally, preserving enthalpy and the snapshot seams.
        extra_absorbed = delta_gain * (after.e_heater_ab_j - initial_e_ab)
        after = replace(
            after,
            e_heater_absorbed_j=after.e_heater_absorbed_j + extra_absorbed,
            e_cool_j=after.e_cool_j + extra_absorbed,
        )
        forged.append(
            replace(
                cert,
                expected_power_gain=manifest.expected_power_gain + delta_gain,
                thermal_before=before,
                thermal_after=after,
                e_in=to_rational(
                    (after.e_heater_absorbed_j - before.e_heater_absorbed_j)
                    + (after.e_bg_signed_j - before.e_bg_signed_j)
                ),
                e_out=to_rational(after.e_cool_j - before.e_cool_j),
            )
        )
        before = after

    assert forged[0].thermal_before == certs[0].thermal_before
    assert all(cert.generator_config_digest == manifest.generator_config_digest for cert in forged)
    verdict = verify_thermal_provenance_against_root(forged, expected_manifest=manifest)
    assert verdict["python_thermal_binding_verified"] is True
    assert verdict["independent_plant_replay_verified"] is None
    assert verdict["passed"] is passes
    assert verdict["root_provenance_verified"] is passes
    assert verdict["thermal_certified"] is passes
    assert verdict["failures"] == ([] if passes else ["root_provenance.expected_power_gain_mismatch"])


_INVALID_POWER_GAINS = [
    math.nan,
    math.inf,
    None,
    True,
    False,
    0.0,
    -1.0,
    pytest.param(np.bool_(True), id="numpy-bool"),
    "1.0",
    "invalid",
    pytest.param(10**400, id="float-overflow"),
    pytest.param(np.timedelta64(1, "ns"), id="timedelta-ns"),
    pytest.param(np.timedelta64(1, "s"), id="timedelta-s"),
]


@pytest.mark.parametrize("gain", _INVALID_POWER_GAINS)
def test_root_provenance_rejects_invalid_manifest_power_gain(gain: object) -> None:
    sc, cfg, _, manifest, certs, _ = _run_short_certified_trace()
    for payload in (
        replace(manifest, expected_power_gain=gain),
        {**manifest.to_dict(), "expected_power_gain": gain},
    ):
        manifest_only = verify_thermal_provenance_against_root(certs, expected_manifest=payload)
        assert manifest_only["passed"] is False
        assert manifest_only["root_provenance_verified"] is False
        assert manifest_only["thermal_certified"] is False

        verifier_plant = CoupledCryoPlant(sc, cfg)
        verifier_plant.reset(sc)
        verdict = verify_thermal_provenance_against_root(
            certs, expected_manifest=payload, independent_replay_plant=verifier_plant
        )
        assert verdict["passed"] is False
        assert verdict["independent_plant_replay_verified"] is False
        assert "root_provenance.expected_power_gain_mismatch" in verdict["failures"]


@pytest.mark.parametrize("gain", _INVALID_POWER_GAINS)
def test_root_provenance_rejects_invalid_certificate_power_gain(gain: object) -> None:
    _, _, _, manifest, certs, pub = _run_short_certified_trace()
    sealed, publication = seal_publication_bundle(certs, pub, require_snapshot_provenance=True)
    for chain, publication_payload in ((certs, None), (sealed, publication)):
        chain[-1] = replace(chain[-1], expected_power_gain=gain)
        verdict = verify_thermal_provenance_against_root(
            chain, expected_manifest=manifest, publication=publication_payload
        )
        assert verdict["passed"] is False
        assert verdict["root_provenance_verified"] is False
        assert verdict["thermal_certified"] is False
        assert verdict["thermal_publication_binding_verified"] is (None if publication_payload is None else False)
        assert "root_provenance.expected_power_gain_mismatch" in verdict["failures"]


@pytest.mark.parametrize("gain", _INVALID_POWER_GAINS)
def test_root_provenance_rejects_invalid_independent_replay_power_gain(
    gain: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc, cfg, _, manifest, certs, _ = _run_short_certified_trace()
    assert manifest.expected_power_gain == 1.0
    verifier_plant = CoupledCryoPlant(sc, cfg)
    verifier_plant.reset(sc)
    monkeypatch.setattr(verifier_plant, "effective_power_gain", lambda: gain)
    verdict = verify_thermal_provenance_against_root(
        certs, expected_manifest=manifest, independent_replay_plant=verifier_plant
    )
    assert verdict["passed"] is False
    assert verdict["independent_plant_replay_verified"] is False
    assert "root_provenance.expected_power_gain_mismatch" in verdict["failures"]


# ---------------------------------------------------------------------------
# 3. baselines.py — alternating train & long flat-plateau rejection (Phase2.md:71)
# ---------------------------------------------------------------------------


def test_audit_continuous_heating_rejects_100_tick_alternating_train() -> None:
    # Exact Phase2.md:71 counterexample: 100 ticks alternating 0.10 / 0.19 W at dt=0.2 s
    dt_s = 0.2
    trace = [
        (round(k * dt_s, 6), 0.10 if (k % 2 == 0) else 0.19)
        for k in range(100)
    ]
    audit = audit_continuous_heating(trace)
    assert audit["strictly_continuous_positive"] is False
    assert audit["verdict"] == "oscillatory_alternation_violation"
    assert audit["alternation_violation"] is True
    assert audit["sign_flip_count"] == 98
    assert audit["max_consecutive_sign_flips"] == 98
    assert audit["max_abs_curvature_w_per_s2"] >= 4.0
    assert audit["total_variation_w"] >= 8.5


def test_audit_continuous_heating_rejects_snodgrass_long_flat_plateau_by_default() -> None:
    sc = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=14_400.0)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg)
    ctrl = SnodgrassDerivController()
    ctrl.reset(cfg)
    ledger = ObservationLedger()

    trace: list[tuple[float, float]] = [(st.now_s, st.last_applied_power_w)]
    dt_step = 0.5
    stop_time_s: float | None = None
    for _ in range(int(cfg.max_horizon_s / dt_step) + 1):
        evs = ledger.ingest(plant.observe(), st.now_s)
        act = ctrl.step(st, evs, ledger)
        if act.mode == "stop":
            stop_time_s = st.now_s
            st = plant.advance(0.0, dt_s=dt_step, actuator_mode=act.actuator_mode)
            trace.append((float(st.now_s), float(st.last_applied_power_w)))
            break
        st = plant.advance(act.power_w, dt_s=dt_step, actuator_mode=act.actuator_mode)
        trace.append((float(st.now_s), float(st.last_applied_power_w)))
        if st.done:
            break

    assert stop_time_s is not None
    audit = audit_continuous_heating(trace, lifecycle_events=[(stop_time_s, "STOP")])
    assert audit["flat_plateau_enforced"] is True
    assert audit["strictly_continuous_positive"] is False
    assert audit["verdict"] == "flat_plateau_violation"
    assert audit["flat_violation_count"] >= 1
    assert audit["max_flat_run_ticks"] > 100


def test_audit_continuous_heating_accepts_smooth_positive_ramp_and_enforces_curvature_bound() -> None:
    dt_s = 0.2
    # Smooth positive cosine-modulated ramp with <= 1 derivative sign change and zero plateaus
    trace = [
        (round(k * dt_s, 6), 0.20 + 0.015 * k + 0.08 * math.sin(2.0 * math.pi * k / 120.0))
        for k in range(120)
    ]
    audit = audit_continuous_heating(trace)
    assert audit["verdict"] == "nominal_continuous", audit
    assert audit["strictly_continuous_positive"] is True
    assert audit["alternation_violation"] is False
    assert audit["curvature_violation"] is False
    assert audit["flat_violation_count"] == 0

    # Explicit tight curvature bound flags a sharp V-bend without oscillation
    kink = [
        (round(k * dt_s, 6), 0.20 + 0.04 * k if k <= 20 else 1.00 - 0.04 * (k - 20))
        for k in range(35)
    ]
    audit_curv = audit_continuous_heating(kink, max_curvature_w_per_s2=1.0)
    assert audit_curv["strictly_continuous_positive"] is False
    assert audit_curv["verdict"] == "curvature_violation"
    assert audit_curv["curvature_violation"] is True
    assert audit_curv["max_abs_curvature_w_per_s2"] > 1.0


def test_closed_loop_lean_file_untouched_sha256() -> None:
    lean_path = Path(__file__).resolve().parents[2] / "formal" / "adaptive_oed" / "ClosedLoop.lean"
    digest = hashlib.sha256(lean_path.read_bytes()).hexdigest()
    assert digest == "4832fb3c448c09b22d31416ee854a4e4d5ead9cfeee12dcbb7cc5f4a2d045734"
