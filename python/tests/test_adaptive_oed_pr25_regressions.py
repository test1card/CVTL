"""Dedicated deterministic regression tests for PR #25 @codex review findings (F2-F8).

Closes every missing/partial automated regression gap identified in the PR #25 8-finding
reconciliation audit (F1 is already covered by `test_adaptive_oed_m2_m4.py` and
`test_adaptive_oed_certify.py`):

- F2 (P2, evaluator.py:1396): `actuator_mode="TRIP"` forwarded to plant & latches against later TRACK.
- F3 (P2, replay.py:835): passport material models (`constant_cp` / Al6061 & zero-Cu SS304-only)
  rejected unless `--provisional-prior-masses`, and mixed Cu+SS304 `inventory_translation` recorded.
- F4 (P1, replay.py:1031): `contact_flow` comparison pairs ONLY exact-endpoint `[a, b]` windows
  (`<= 1e-6 s`) and excludes unpaired windows from residual statistics.
- F5 (P1, replay.py:478): expired voltage/current sense channels (`max_gap_s`) invalidate derived
  heater power as `quality="bad"` (never holding stale values as fresh `good` events).
- F6 (P2, sbc_coupled.py:1386): pooled cross-knot SBC rank stats are descriptive-only (`ks_p_value`
  and `chi2_p_value` are `None`) while per-knot Holm-Bonferroni & trial-level Mahalanobis p-values
  remain finite.
- F7 (P2, benchmark.py:485): shared-M2 baselines honor custom `config.assembly_prior`.
- F8 (P2, inference.py:3224): `batch_map_laplace(..., now_s=...)` and `ledger.bad_events_as_of`
  filter rejected bad events strictly by `available_time_s`, not `sample_time_s`.
"""

from __future__ import annotations

import copy
import csv
import math
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Local repo-root bootstrap so pytest runs cleanly from `python/` without manual PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.benchmark import build_controller
from formal.adaptive_oed.certify_trace import (
    RationalEvent,
    StepCertificate,
    audit_certificates,
    seal_publication_bundle,
    verify_publication_bundle,
)
from formal.adaptive_oed.contracts import (
    AssemblyPriorSpec,
    BeliefSnapshot,
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.evaluator import run_closed_loop
from formal.adaptive_oed.inference import (
    NoiseModelConfig,
    SequentialBayesianEstimator,
    _CausalWindowBuilder,
    batch_map_laplace,
    build_prior_from_assembly,
)
from formal.adaptive_oed.physics import DEFAULT_T_GRID_K, specific_heat_j_kg_k
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import (
    _match_exact_cf_row,
    _reconstruct_branch_power_events,
    _translate_passport_inventory,
    run_journal_shadow_replay_objects,
)
from formal.adaptive_oed.sbc_coupled import (
    TrialSpec,
    _aggregate_stage,
    _descriptive_rank_hist,
    _run_single_trial,
)

# ---------------------------------------------------------------------------
# F2 (P2): evaluator.py — TRIP forwarding & latch against later TRACK commands
# ---------------------------------------------------------------------------


def test_pr25_f2_trip_latches_against_subsequent_track_commands() -> None:
    """TRIP immediately cuts applied power to 0.0 W and latches against subsequent TRACK 10 W."""

    class _TripThenTrackController:
        name = "pr25_f2_trip_then_track"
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
            if self._tick == 6:
                return ControlAction(
                    power_w=0.0,
                    mode="safe_fallback",
                    reason="emergency_trip",
                    menu_id="emergency_trip",
                    stopping_decision=None,
                    actuator_mode="TRIP",
                )
            return ControlAction(
                power_w=10.0,
                mode="active_probe",
                reason="attempt_resume_after_trip",
                menu_id="attempt_resume_after_trip",
                stopping_decision=None,
                actuator_mode="TRACK",
            )

        def belief(self) -> BeliefSnapshot:
            return self._est.snapshot()

    scenario = make_benchmark_scenarios()[0]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=3.0, target_sd_w=0.25)
    outcome, trace = run_closed_loop(scenario, cfg, _TripThenTrackController(), record_trace=True)

    assert outcome.total_time_s > 0.0
    assert len(trace) >= 12
    # Before TRIP (after 5 TRACK ticks): plant applied positive power
    assert trace[5]["action"]["actuator_mode"] == "TRIP"
    assert trace[5]["state"]["last_applied_power_w"] > 0.0
    # Immediately after TRIP tick: bypassed slew-down to exact 0.0 W
    assert trace[6]["state"]["last_applied_power_w"] == pytest.approx(0.0, abs=1e-12)
    # Next 5 ticks emit TRACK 10 W, yet plant remains latched at 0.0 W
    for idx in range(7, 12):
        assert trace[idx - 1]["action"]["actuator_mode"] == "TRACK"
        assert trace[idx - 1]["action"]["power_w"] == pytest.approx(10.0, abs=1e-12)
        assert trace[idx]["state"]["last_applied_power_w"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# F3 (P2): replay.py — preserve passport material models & reject unsupported
# ---------------------------------------------------------------------------


def test_pr25_f3_passport_rejects_non_copper_and_zero_copper_inventories(tmp_path: Path) -> None:
    """Reject constant_cp, Al6061, and zero-copper SS304-only inventories; audit mixed Cu+SS304."""
    from tools.contact_flow.examples import analytic_case

    journal, passport = analytic_case()
    t_grid = [4.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0]
    cu_cp = [specific_heat_j_kg_k("copper_ofhc", t) for t in t_grid]
    ss_cp = [specific_heat_j_kg_k("ss304", t) for t in t_grid]
    # Representative Al6061 cryogenic cp [J/(kg*K)] — far from both OFHC Cu and SS304
    al6061_cp = [0.26, 1.4, 8.9, 142.0, 481.0, 797.0, 896.0]

    # 1. constant_cp refused without --provisional-prior-masses
    with pytest.raises(ValueError, match="unsupported_passport_material_model"):
        run_journal_shadow_replay_objects(
            journal, passport, tmp_path / "refuse_constant_cp", target_window_s=6.0
        )

    # 2. Al6061 cp_table refused without --provisional-prior-masses
    p_al = copy.deepcopy(passport)
    p_al["parts"] = [
        {
            "id": "al6061_block",
            "mass_kg": 0.90,
            "temperature_channel": "Tf",
            "model": {"kind": "cp_table", "T_K": t_grid, "cp_J_kg_K": al6061_cp},
            "source": "pr25_f3_test",
        }
    ]
    with pytest.raises(ValueError, match="unsupported_passport_material_model"):
        run_journal_shadow_replay_objects(
            journal, p_al, tmp_path / "refuse_al6061", target_window_s=6.0
        )

    # 3. Zero-copper SS304-only passport refused without --provisional-prior-masses
    p_ss_only = copy.deepcopy(passport)
    p_ss_only["parts"] = [
        {
            "id": "ss304_only_block",
            "mass_kg": 0.80,
            "temperature_channel": "Tf",
            "model": {"kind": "cp_table", "T_K": t_grid, "cp_J_kg_K": ss_cp},
            "source": "pr25_f3_test",
        }
    ]
    with pytest.raises(ValueError, match="no_copper_parts_in_passport"):
        run_journal_shadow_replay_objects(
            journal, p_ss_only, tmp_path / "refuse_ss_only", target_window_s=6.0
        )

    # Explicit provisional override succeeds and stamps the output
    prov_summary = run_journal_shadow_replay_objects(
        journal,
        p_al,
        tmp_path / "provisional_al6061",
        provisional_prior_masses=True,
        target_window_s=6.0,
    )
    assert prov_summary["provisional_stamp"] == "PROVISIONAL_UNSUPPORTED_MATERIAL_MODEL"
    assert len(prov_summary["inventory_translation"]["unsupported_material_parts"]) == 1

    # 4. Mixed Cu + SS304 records exact per-material inventory translation (not collapsed to sum!)
    p_mixed = copy.deepcopy(passport)
    p_mixed["parts"] = [
        {
            "id": "cu_body",
            "mass_kg": 0.72,
            "temperature_channel": "Tf",
            "model": {"kind": "cp_table", "T_K": t_grid, "cp_J_kg_K": cu_cp},
            "source": "pr25_f3_test",
        },
        {
            "id": "ss304_flange",
            "mass_kg": 0.18,
            "temperature_channel": "Tf",
            "model": {"kind": "cp_table", "T_K": t_grid, "cp_J_kg_K": ss_cp},
            "source": "pr25_f3_test",
        },
    ]
    inv = _translate_passport_inventory(
        passport=p_mixed,
        channel_map={"Tf": "Tf_mid"},
        provisional_prior_masses=False,
    )
    assert inv["confirmed_cu_mass_kg"] == pytest.approx(0.72, abs=1e-12)
    assert inv["fixture_mass_cu_kg"] == pytest.approx(0.72, abs=1e-12)
    assert inv["fixture_mass_ss304_kg"] == pytest.approx(0.18, abs=1e-12)
    assert inv["unsupported_material_parts"] == []
    assert any("0.1800 kg confirmed ss304" in w for w in inv["warnings"])

    mixed_summary = run_journal_shadow_replay_objects(
        journal,
        p_mixed,
        tmp_path / "mixed_cu_ss304",
        target_window_s=6.0,
    )
    assert mixed_summary["inventory_translation"]["confirmed_cu_mass_kg"] == pytest.approx(0.72)
    assert mixed_summary["inventory_translation"]["fixture_mass_ss304_kg"] == pytest.approx(0.18)


# ---------------------------------------------------------------------------
# F4 (P1): replay.py — compare contact_flow estimates on identical [a, b] only
# ---------------------------------------------------------------------------


def test_pr25_f4_replay_contact_flow_matches_exact_windows_only(tmp_path: Path) -> None:
    """Overlapping mismatched windows [2,14] vs [0,20] never pair; only exact [a,b] enter stats."""
    from tools.contact_flow.examples import analytic_case

    # Direct unit proof: overlapping [0, 20] MUST NOT match target [2, 14]
    cf_grid_rows = [
        {"window_id": "w_0_20", "a_s": 0.0, "b_s": 20.0, "measurable_combination_W": 5.0},
        {"window_id": "w_2_14", "a_s": 2.0, "b_s": 14.0, "measurable_combination_W": 3.5},
    ]
    assert _match_exact_cf_row([cf_grid_rows[0]], 2.0, 14.0, tol_s=1e-6) is None
    exact_hit = _match_exact_cf_row(cf_grid_rows, 2.0, 14.0, tol_s=1e-6)
    assert exact_hit is not None and exact_hit["window_id"] == "w_2_14"

    # End-to-end shadow replay where passport fixed grid (10 s) != OED2 target window (6 s),
    # using a confirmed NIST copper_ofhc cp_table truncated at 293.8 K so earlier windows pair
    # identically while the warmest window [28, 34] (Tf(34)=294.15 K) is honestly unpaired
    # (`temperature_outside_enthalpy_table`) without relying on unbracketed trailing power.
    journal, passport = analytic_case()
    t_grid = [4.0, 10.0, 20.0, 50.0, 100.0, 150.0, 200.0, 250.0, 280.0, 290.0, 293.8]
    cu_cp = [specific_heat_j_kg_k("copper_ofhc", t) for t in t_grid]
    p_mod = copy.deepcopy(passport)
    p_mod["parts"][0]["model"] = {"kind": "cp_table", "T_K": t_grid, "cp_J_kg_K": cu_cp}
    p_mod["step_s"] = 10.0
    p_mod["window_lengths_s"] = [10.0]

    out_dir = tmp_path / "f4_exact_windows"
    summary = run_journal_shadow_replay_objects(
        journal,
        p_mod,
        out_dir,
        target_window_s=6.0,
    )
    cf_cmp = summary["contact_flow_comparison"]
    assert cf_cmp["status"] == "resolved"
    assert cf_cmp["window_pairing_mode"] == "exact_same_window_only"

    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 2

    paired_abs_diffs: list[float] = []
    unpaired_count = 0
    for row in rows:
        status = row["contact_flow_pairing_status"]
        if status == "exact_same_window":
            assert abs(float(row["contact_flow_a_s"]) - float(row["t_start_s"])) <= 1e-6
            assert abs(float(row["contact_flow_b_s"]) - float(row["t_end_s"])) <= 1e-6
            paired_abs_diffs.append(abs(float(row["residual_vs_measurable_comb_w"])))
        else:
            unpaired_count += 1
            assert row["residual_vs_measurable_comb_w"] == ""

    assert len(paired_abs_diffs) == cf_cmp["n_exact_paired_windows"] > 0
    assert unpaired_count == cf_cmp["n_unpaired_windows"] >= 1
    assert cf_cmp["median_abs_diff_measurable_comb_w"] == pytest.approx(
        float(np.median(paired_abs_diffs)), abs=1e-12
    )
    assert cf_cmp["max_abs_diff_measurable_comb_w"] == pytest.approx(
        float(np.max(paired_abs_diffs)), abs=1e-12
    )


# ---------------------------------------------------------------------------
# F5 (P1): replay.py — invalidate reconstructed power when either channel expires
# ---------------------------------------------------------------------------


def test_pr25_f5_replay_invalidates_power_on_expired_sense_channel() -> None:
    """U sampled only at 0 s (max_gap_s=2 s) with I at 0..20 s emits good ONLY for t <= 2 s."""
    journal = {
        "channels": {
            "U_sense": {"reconstruction": "previous", "max_gap_s": 2.0},
            "I_sense": {"reconstruction": "previous", "max_gap_s": 2.0},
        }
    }
    passport = {
        "branches": [
            {
                "id": "b1",
                "voltage_channel": "U_sense",
                "current_channel": "I_sense",
                "current_sign": 1,
            }
        ]
    }
    records = [
        {
            "channel": "U_sense",
            "t_s": 0.0,
            "aperture_start_s": 0.0,
            "aperture_end_s": 0.0,
            "available_at_s": 0.0,
            "value": 2.0,
            "quality": "good",
        }
    ]
    for t in range(21):
        records.append(
            {
                "channel": "I_sense",
                "t_s": float(t),
                "aperture_start_s": float(t),
                "aperture_end_s": float(t),
                "available_at_s": float(t),
                "value": 0.5,
                "quality": "good",
            }
        )

    events, bad_times = _reconstruct_branch_power_events(
        journal=journal,
        passport=passport,
        filtered_records=records,
    )
    good_events = [e for e in events if e.quality == "good"]
    bad_events = [e for e in events if e.quality == "bad"]

    assert [e.sample_time_s for e in good_events] == [0.0, 1.0, 2.0]
    assert all(e.value == pytest.approx(1.0, abs=1e-12) for e in good_events)
    assert [e.sample_time_s for e in bad_events] == [float(t) for t in range(3, 21)]
    assert all(math.isnan(e.value) for e in bad_events)
    assert bad_times["P_a"] == [float(t) for t in range(3, 21)]


# ---------------------------------------------------------------------------
# F6 (P2): sbc_coupled.py — pooled cross-knot SBC ranks descriptive only
# ---------------------------------------------------------------------------


def test_pr25_f6_sbc_pooled_cross_knot_ranks_are_descriptive_only() -> None:
    """Pooled cross-knot SBC summaries omit i.i.d. p-values; per-knot Holm & Mahalanobis are finite."""
    desc = _descriptive_rank_hist([0.1, 0.25, 0.5, 0.75, 0.9] * 4)
    assert desc["ks_stat"] is None
    assert desc["ks_pvalue"] is None
    assert desc["ks_p_value"] is None
    assert desc["chi2_stat"] is None
    assert desc["chi2_pvalue"] is None
    assert desc["chi2_p_value"] is None
    assert desc["independence_note"] == "descriptive_only_within_trial_knot_correlation"
    assert sum(desc["hist_10"]) == 20

    cfg = PlantConfig(dt_control_s=2.0, max_horizon_s=180.0, target_sd_w=0.25)
    prior = build_prior_from_assembly(cfg.assembly_prior)
    trials = [
        _run_single_trial(
            TrialSpec(
                trial_idx=i,
                seed=5100 + i,
                policy="free",
                checkpoint_s=90.0,
                max_horizon_s=180.0,
                dt_control_s=2.0,
                target_sd_w=0.25,
                with_ripple=False,
            )
        )
        for i in range(2)
    ]
    agg = _aggregate_stage(trials, "stop", prior)

    for key in (
        "q2_pooled_all_rank",
        "q2_pooled_visited_rank",
        "n_pooled_all_rank",
        "n_pooled_visited_rank",
    ):
        pooled = agg[key]
        assert pooled["ks_stat"] is None
        assert pooled["ks_pvalue"] is None
        assert pooled["ks_p_value"] is None
        assert pooled["chi2_stat"] is None
        assert pooled["chi2_pvalue"] is None
        assert pooled["chi2_p_value"] is None
        assert pooled["independence_note"] == "descriptive_only_within_trial_knot_correlation"

    assert agg["min_knot_ks_p_holm"] is not None
    assert math.isfinite(float(agg["min_knot_ks_p_holm"]))
    assert 0.0 <= float(agg["min_knot_ks_p_holm"]) <= 1.0

    maha_q2_p = agg["multivariate_chi2"]["q2_13d"]["rank"]["ks_pvalue"]
    maha_full_p = agg["multivariate_chi2"]["full_joint"]["rank"]["ks_pvalue"]
    assert maha_q2_p is not None and math.isfinite(float(maha_q2_p))
    assert maha_full_p is not None and math.isfinite(float(maha_full_p))


# ---------------------------------------------------------------------------
# F7 (P2): benchmark.py — shared-M2 baselines honor custom assembly_prior
# ---------------------------------------------------------------------------


def test_pr25_f7_shared_m2_baselines_honor_custom_assembly_prior() -> None:
    """build_controller propagates custom AssemblyPriorSpec to all shared-M2 baseline tracks."""
    custom_spec = AssemblyPriorSpec(
        origin="pr25_f7_custom_prior",
        background_b0_w_mean=0.37,
        background_b0_w_sd=0.06,
        cu_cp_scale_mean=1.09,
        cu_cp_scale_sd=0.03,
        stage2_mass_cu_kg_mean=0.81,
    )
    cfg = PlantConfig(
        dt_control_s=0.2,
        max_horizon_s=30.0,
        target_sd_w=0.25,
        assembly_prior=custom_spec,
    )
    methods = (
        "B0_stationary_with_m2_bayes",
        "B1_free_with_m2_bayes",
        "B2_cvtl_with_m2_bayes",
        "B2_preopt",
        "Snodgrass_deriv_with_m2_bayes",
        "fixed_assembly_prior",
    )
    for method in methods:
        ctrl = build_controller(method, cfg)
        ctrl.reset(cfg)
        snap = ctrl.belief()
        assert snap.background_mean_w == pytest.approx(0.37, abs=1e-6), method
        assert snap.background_sd_w == pytest.approx(0.06, abs=1e-6), method
        assert "cu_cp_scale" in snap.param_names, method
        cp_idx = snap.param_names.index("cu_cp_scale")
        assert snap.param_prior_mean[cp_idx] == pytest.approx(1.09, abs=1e-6), method
        s2_idx = snap.param_names.index("stage2_mass_cu_kg")
        assert snap.param_prior_mean[s2_idx] == pytest.approx(0.81, abs=1e-6), method


# ---------------------------------------------------------------------------
# F8 (P2): inference.py / contracts.py — filter bad_events by available_time_s
# ---------------------------------------------------------------------------


def test_pr25_f8_batch_map_laplace_filters_bad_events_by_available_time_s() -> None:
    """Bad T2 sampled at 5 s but available at 100 s is invisible at now_s=10 s, active at 100 s."""
    scenario = replace(
        make_benchmark_scenarios()[0],
        scenario_id="pr25_f8_causal_bad_prefix",
        seed=8081,
        cooler_scale=1.12,
        dropout_prob=0.0,
    )
    cfg = PlantConfig(dt_control_s=1.0, max_horizon_s=60.0, t_init_k=112.0)
    plant = CoupledCryoPlant(scenario, cfg)
    state = plant.state()
    led_clean = ObservationLedger()
    led_late_bad = ObservationLedger()

    for step in range(26):
        raw = plant.observe()
        led_clean.ingest(raw, now_s=state.now_s)
        led_late_bad.ingest(raw, now_s=state.now_s)
        if step < 25:
            state = plant.advance(0.0, dt_s=cfg.dt_control_s, actuator_mode="TRACK")

    led_late_bad.ingest(
        [
            InputEvent(
                channel="T2",
                conversion_id=99999,
                sample_time_s=5.0,
                available_time_s=100.0,
                aperture_s=0.1,
                value=float("nan"),
                unit="K",
                quality="bad",
            )
        ],
        now_s=100.0,
    )

    # Causality prefix on ObservationLedger
    assert led_late_bad.bad_events_as_of(10.0) == ()
    assert led_late_bad.bad_events_as_of(99.9) == ()
    assert led_late_bad.bad_events_as_of(100.0) == (("T2", 5.0),)

    # Prefix at now_s=10.0 s MUST be bit-for-bit identical to clean ledger
    res_clean_10 = batch_map_laplace(led_clean, cfg, target_window_s=6.0, now_s=10.0)
    res_late_10 = batch_map_laplace(led_late_bad, cfg, target_window_s=6.0, now_s=10.0)
    assert res_clean_10.n_windows == res_late_10.n_windows >= 1
    assert np.allclose(res_clean_10.snapshot.q2_mean_w, res_late_10.snapshot.q2_mean_w, atol=1e-12)
    assert np.allclose(res_clean_10.snapshot.q2_sd_w, res_late_10.snapshot.q2_sd_w, atol=1e-12)

    # Once available at now_s=100.0 s, the bad T2 event at t=5.0 s splits/excludes t=5.0 s
    def _sealed_bounds(led: ObservationLedger, cutoff: float) -> list[tuple[float, float]]:
        pr = build_prior_from_assembly(cfg.assembly_prior)
        nm = NoiseModelConfig(target_window_span_k=cfg.target_resolution_k)
        builder = _CausalWindowBuilder(cfg, nm, t_grid_k=pr.t_grid_k)
        ev_cut = tuple(e for e in led.events if e.available_time_s <= cutoff + 1e-12)
        bads = led.bad_events_as_of(cutoff)
        if bads:
            builder.record_bad_events(bads)
        wins = []
        idx = 0
        while idx < len(ev_cut):
            t_av = ev_cut[idx].available_time_s
            while idx < len(ev_cut) and abs(ev_cut[idx].available_time_s - t_av) <= 1e-12:
                builder.ingest_event(ev_cut[idx])
                idx += 1
            wins.extend(builder.try_seal_windows(target_duration_s=6.0))
        wins.extend(builder.try_seal_windows(target_duration_s=6.0, flush_final=True))
        return [(w.t_start_s, w.t_end_s) for w in wins]

    assert _sealed_bounds(led_clean, 10.0) == _sealed_bounds(led_late_bad, 10.0)
    bounds_clean_100 = _sealed_bounds(led_clean, 100.0)
    bounds_late_100 = _sealed_bounds(led_late_bad, 100.0)
    assert any(a <= 5.0 <= b for a, b in bounds_clean_100)
    assert not any(a <= 5.0 <= b for a, b in bounds_late_100)

    res_clean_100 = batch_map_laplace(led_clean, cfg, target_window_s=6.0, now_s=100.0)
    res_late_100 = batch_map_laplace(led_late_bad, cfg, target_window_s=6.0, now_s=100.0)
    assert not np.allclose(
        res_clean_100.snapshot.q2_mean_w, res_late_100.snapshot.q2_mean_w, atol=1e-12
    )
    assert not np.allclose(
        res_clean_100.snapshot.q2_sd_w, res_late_100.snapshot.q2_sd_w, atol=1e-12
    )
    assert res_clean_100.nis_chi2 != pytest.approx(res_late_100.nis_chi2, abs=1e-9)


# ---------------------------------------------------------------------------
# review-0334: Independent regression tests for `curve_validity_ok` hardening
# ---------------------------------------------------------------------------


def _make_valid_release_cert_chain() -> list[StepCertificate]:
    """Build a minimal fresh 1-step valid `target_reached` certificate chain."""
    ev1 = RationalEvent(
        channel="T2",
        conversion_id=1,
        sample_time_s=Fraction(1, 1),
        available_time_s=Fraction(6, 5),
        aperture_s=Fraction(1, 10),
        value=Fraction(280, 1),
        is_good=True,
        unit="K",
        source_id="ls218",
    )
    ev2 = RationalEvent(
        channel="T2",
        conversion_id=2,
        sample_time_s=Fraction(2, 1),
        available_time_s=Fraction(11, 5),
        aperture_s=Fraction(1, 10),
        value=Fraction(45, 10),
        is_good=True,
        unit="K",
        source_id="ls218",
    )
    return [
        StepCertificate(
            c_real=Fraction(120, 1),
            c_virt=Fraction(25, 1),
            d_h_real=Fraction(-5, 1),
            e_in=Fraction(10, 1),
            e_out=Fraction(15, 1),
            energy_tol=Fraction(1, 1000),
            now=Fraction(3, 1),
            interval_start=Fraction(0, 1),
            events=(ev1, ev2),
            bad_events=(),
            prior_ledger_valid=True,
            prior_unique_count=0,
            min_required_samples=2,
            power_w=Fraction(0, 1),
            power_a_w=Fraction(0, 1),
            power_b_w=Fraction(0, 1),
            p_env=Fraction(38, 1),
            p_prev=Fraction(0, 1),
            slew_up=Fraction(1, 2),
            slew_down=Fraction(2, 1),
            p_no_rev=Fraction(12, 1),
            deadline_missed=False,
            decision_kind="ZERO_LOAD_SETTLE",
            lifecycle_phase="RUN_COMPLETE",
            branch_a_off_confirmed=True,
            branch_b_off_confirmed=True,
            settlement_verified=True,
            frozen_before_post_heat=True,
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
            window_cert=None,
            menu_cert=None,
            step_index=0,
            label="pr25_curve_validity_release",
        )
    ]


def _make_valid_publication(t_grid_k: list[float] | None = None) -> dict[str, Any]:
    """Build a valid publication payload matching `t_grid_k` (default 13-knot grid)."""
    grid = list(DEFAULT_T_GRID_K) if t_grid_k is None else [float(x) for x in t_grid_k]
    n = len(grid)
    return {
        "t_grid_k": grid,
        "q2_mean_w": [1.5 + 0.12 * t for t in grid],
        "q2_sd_w": [0.08] * n,
        "visited_mask": [True] * n,
        "recovered_mask": [True] * n,
        "replay_verified": True,
        "replay_max_mean_diff_w": 5e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0004,
        "replay_visited_mask_match": True,
    }


def _audit_sealed_publication(pub: dict[str, Any]):
    """Seal `pub` onto a fresh valid release chain and run `audit_certificates` (Python path)."""
    certs, sealed_pub = seal_publication_bundle(_make_valid_release_cert_chain(), pub)
    rep = audit_certificates(
        certs,
        publication=sealed_pub,
        require_replay_verified=True,
        run_lean=False,
    )
    ok_direct, fails_direct = verify_publication_bundle(
        certs, sealed_pub, require_replay_verified=True
    )
    return rep, ok_direct, fails_direct


def test_curve_validity_rejects_replay_tolerance_disagreement() -> None:
    """Replay tolerance violations or missing `replay_max_sd_ratio` fail `curve_validity_ok`."""
    # Positive control: valid replay parity passes cleanly
    valid_pub = _make_valid_publication()
    rep_ok, direct_ok, direct_fails = _audit_sealed_publication(valid_pub)
    assert direct_ok is True and direct_fails == ()
    assert rep_ok.passed is True
    assert rep_ok.experiment_execution_ok is True
    assert rep_ok.curve_validity_ok is True
    assert rep_ok.curve_validity_failures == ()

    # Counterexample 1: replay_max_mean_diff_w = 100.0 W
    bad_mean = dict(valid_pub, replay_max_mean_diff_w=100.0)
    rep, ok, fails = _audit_sealed_publication(bad_mean)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert any("replay_max_mean_diff_exceeds_tol" in f for f in fails)
    assert any("replay_max_mean_diff_exceeds_tol" in f for f in rep.curve_validity_failures)

    # Counterexample 2: replay_min_sd_ratio = 0.001
    bad_min_sd = dict(valid_pub, replay_min_sd_ratio=0.001)
    rep, ok, fails = _audit_sealed_publication(bad_min_sd)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert any("replay_min_sd_ratio_out_of_tol" in f for f in fails)

    # Counterexample 3: replay_max_sd_ratio = 1.05
    bad_max_sd = dict(valid_pub, replay_max_sd_ratio=1.05)
    rep, ok, fails = _audit_sealed_publication(bad_max_sd)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert any("replay_max_sd_ratio_out_of_tol" in f for f in fails)

    # Counterexample 4: missing replay_max_sd_ratio when replay_verified=True
    missing_max_sd = dict(valid_pub)
    del missing_max_sd["replay_max_sd_ratio"]
    rep, ok, fails = _audit_sealed_publication(missing_max_sd)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert "publication.missing_replay_max_sd_ratio" in fails


def test_curve_validity_requires_recovered_mask_and_domain_spanning_t_grid() -> None:
    """Require `recovered_mask` and domain-spanning `t_grid_k` without hardcoding 13 knots."""
    # 1. Missing recovered_mask -> rejected
    pub_no_rec = _make_valid_publication()
    del pub_no_rec["recovered_mask"]
    rep, ok, fails = _audit_sealed_publication(pub_no_rec)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert "publication.missing_recovered_mask" in fails

    # 2. Missing t_grid_k -> rejected
    pub_no_grid = _make_valid_publication()
    del pub_no_grid["t_grid_k"]
    rep, ok, fails = _audit_sealed_publication(pub_no_grid)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert "publication.missing_t_grid_k" in fails

    # 3. Short 2-knot [4.5, 280.0] (ln(280/4.5) = 4.13 > 0.70) -> rejected
    pub_two_knots = _make_valid_publication([4.5, 280.0])
    rep, ok, fails = _audit_sealed_publication(pub_two_knots)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert any("recovered_log_grid_gap_exceeded" in f for f in fails)

    # 4. Unanchored [10.0, 20.0] -> rejected at both cold and warm ends
    pub_unanchored = _make_valid_publication([10.0, 20.0])
    rep, ok, fails = _audit_sealed_publication(pub_unanchored)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert any("t_grid_cold_end_above_target" in f for f in fails)
    assert any("t_grid_warm_end_below_target" in f for f in fails)

    # 5. Valid 13-knot grid [4.5..280.0] -> PASS
    assert len(DEFAULT_T_GRID_K) == 13
    rep_13, ok_13, fails_13 = _audit_sealed_publication(_make_valid_publication(list(DEFAULT_T_GRID_K)))
    assert ok_13 is True and fails_13 == ()
    assert rep_13.passed is True
    assert rep_13.curve_validity_ok is True

    # 6. Valid custom 10-knot log-spaced grid [4.5..280.0] -> PASS (no hardcoded 13-knot rule!)
    grid_10 = [float(x) for x in np.geomspace(4.5, 280.0, 10)]
    rep_10, ok_10, fails_10 = _audit_sealed_publication(_make_valid_publication(grid_10))
    assert ok_10 is True and fails_10 == ()
    assert rep_10.passed is True
    assert rep_10.curve_validity_ok is True


def test_curve_validity_empty_arrays_return_structured_refusal_no_zerodivision() -> None:
    """Empty curve arrays and empty `t_grid_k` return structured refusals, never ZeroDivisionError."""
    empty_pub = {
        "t_grid_k": [],
        "q2_mean_w": [],
        "q2_sd_w": [],
        "visited_mask": [],
        "recovered_mask": [],
        "replay_verified": True,
        "replay_max_mean_diff_w": 5e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0004,
        "replay_visited_mask_match": True,
    }
    rep, ok, fails = _audit_sealed_publication(empty_pub)
    assert ok is False
    assert rep.passed is False
    assert rep.curve_validity_ok is False
    assert len(fails) >= 4
    assert "publication.missing_or_empty_q2_mean_w" in fails
    assert "publication.missing_or_empty_q2_sd_w" in fails
    assert "publication.visited_mask_too_few_knots_lt_2:got=0" in fails
    assert "publication.recovered_mask_too_few_knots_lt_2:got=0" in fails
    assert "publication.t_grid_k_too_few_knots_lt_2:got=0" in fails
    assert rep.curve_validity_failures == fails


# ---------------------------------------------------------------------------
# Stage 3 Shadow-Replay Hardening: pre-sealing max_gap_s & 4-node parity
# ---------------------------------------------------------------------------


def _build_4node_isothermal_journal_and_passport(
    *,
    t_end_s: int = 60,
    dt_s: float = 1.0,
    rate_k_per_s: float = 0.10,
    include_t_heater: bool = True,
    max_gap_by_ch: dict[str, float] | None = None,
    omit_times_by_ch: dict[str, set[int]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a noiseless 4-node NIST Cu+SS304 journal v1 + passport v1 with configurable gaps."""
    t_dense = [float(x) for x in np.linspace(4.0, 40.0, 3601)]
    cu_cp = [float(specific_heat_j_kg_k("copper_ofhc", t)) for t in t_dense]
    ss_cp = [float(specific_heat_j_kg_k("ss304", t)) for t in t_dense]
    gaps_cfg = max_gap_by_ch or {}
    omits = omit_times_by_ch or {}

    temp_chs = ["T2", "T1", "Tf_hot", "Tf_mid", "Tf_tail", "T_screen"]
    if include_t_heater:
        temp_chs.append("T_heater")

    ch_meta: dict[str, Any] = {
        ch: {
            "unit": "K",
            "location": ch,
            "reconstruction": "linear",
            "max_gap_s": float(gaps_cfg.get(ch, 5.0)),
            "aperture_model": "point",
        }
        for ch in temp_chs
    }
    ch_meta["U_A"] = {
        "unit": "V",
        "location": "A",
        "reconstruction": "previous",
        "max_gap_s": float(gaps_cfg.get("U_A", 5.0)),
        "aperture_model": "point",
    }
    ch_meta["I_A"] = {
        "unit": "A",
        "location": "A",
        "reconstruction": "previous",
        "max_gap_s": float(gaps_cfg.get("I_A", 5.0)),
        "aperture_model": "point",
    }

    records: list[dict[str, Any]] = []
    n_steps = round(t_end_s / dt_s)
    for k in range(n_steps + 1):
        t_s = float(k * dt_s)
        t_int = round(t_s)
        tf = 25.0 - rate_k_per_s * t_s
        vals = {
            "T2": tf - 2.0,
            "T1": 80.0,
            "Tf_hot": tf,
            "Tf_mid": tf,
            "Tf_tail": tf,
            "T_screen": 80.0,
            "U_A": 0.0,
            "I_A": 0.0,
        }
        if include_t_heater:
            vals["T_heater"] = tf
        for ch, val in vals.items():
            if t_int in omits.get(ch, set()):
                continue
            records.append(
                {
                    "channel": ch,
                    "t_s": t_s,
                    "aperture_start_s": t_s,
                    "aperture_end_s": t_s,
                    "available_at_s": t_s,
                    "value": float(val),
                    "quality": "good",
                }
            )

    node0_ch = "T_heater" if include_t_heater else "Tf_hot"
    journal: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "stage3_4node_iso",
        "assembly_id": "stage3_4node_iso",
        "origin": {"kind": "test_only", "description": "Stage 3 4-node parity fixture"},
        "snapshot": {
            "assembly": "stage3_4node_iso",
            "scheme": "synthetic",
            "calibration": {"aperture": "point"},
            "software": "stage3_test",
            "clock": {"epoch": "0", "unit": "s", "monotonic": True},
        },
        "channels": ch_meta,
        "records": records,
        "commands": [],
    }
    passport: dict[str, Any] = {
        "schema_version": 1,
        "assembly_id": "stage3_4node_iso",
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": [
            {
                "id": "htr_cu",
                "mass_kg": 0.052,
                "temperature_channel": node0_ch,
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
                "source": "stage3_test",
            },
            {
                "id": "htr_ss",
                "mass_kg": 0.020,
                "temperature_channel": node0_ch,
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": ss_cp},
                "source": "stage3_test",
            },
            {
                "id": "fix_top",
                "mass_kg": 0.120,
                "temperature_channel": "Tf_hot",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
                "source": "stage3_test",
            },
            {
                "id": "fix_mid",
                "mass_kg": 0.620,
                "temperature_channel": "Tf_mid",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
                "source": "stage3_test",
            },
            {
                "id": "fix_bot",
                "mass_kg": 0.180,
                "temperature_channel": "Tf_tail",
                "model": {"kind": "cp_table", "T_K": t_dense, "cp_J_kg_K": cu_cp},
                "source": "stage3_test",
            },
        ],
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
        "background": {"status": "known", "constant_W": 0.0, "source": "stage3_test"},
        "field_correction": {"status": "test_only", "constant_W": 0.0, "source": "stage3_test"},
        "uncertainty": {"kind": "unknown", "parameters": []},
        "window_lengths_s": [12.0],
        "step_s": 12.0,
        "start_s": 0.0,
        "end_s": float(t_end_s),
    }
    return journal, passport


def test_shadow_replay_enforces_tighter_journal_max_gap_s_before_sealing(tmp_path: Path) -> None:
    """Tighter per-channel `max_gap_s` rejects 4-6 s gaps BEFORE sealing windows."""
    # Case A: Uniform tight max_gap_s = 2.0 s with 4 s and 6 s omitted-row gaps (like _c1_rehearsal)
    omitted_all = {20, 22, 24, 46, 48}  # creates 6 s gap [18, 26] and 4 s gap [44, 50] at dt=2 s
    ch_gaps = {ch: 2.0 for ch in ("T2", "T1", "Tf_hot", "Tf_mid", "Tf_tail", "T_screen", "U_A", "I_A")}
    journal_a, passport_a = _build_4node_isothermal_journal_and_passport(
        t_end_s=70,
        dt_s=2.0,
        include_t_heater=False,
        max_gap_by_ch=ch_gaps,
        omit_times_by_ch={ch: omitted_all for ch in ch_gaps},
    )
    out_a = tmp_path / "tight_uniform_gap"
    sum_a = run_journal_shadow_replay_objects(journal_a, passport_a, out_a, target_window_s=10.0)
    assert sum_a["effective_max_gap_s"] == pytest.approx(2.0, abs=1e-12)
    assert sum_a["windows_sealed"] >= 2
    assert sum_a["windows_spanning_gap_or_bad"] == 0
    assert sum_a["windows_clean"] == sum_a["windows_sealed"]

    with (out_a / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows_a = list(csv.DictReader(fh))
    assert all(r["spans_gap_or_bad"] == "False" for r in rows_a)
    # Neither the 6 s gap [18, 26] nor the 4 s gap [44, 50] may be bridged by any sealed window
    for r in rows_a:
        a, b = float(r["t_start_s"]), float(r["t_end_s"])
        assert not (a < 26.0 and b > 18.0)
        assert not (a < 50.0 and b > 44.0)

    # Case B: Heterogeneous per-channel max_gap_s (T2=10 s, Tf_hot=2 s w/ 5 s dropout, U/I=2 s w/ 5 s pause)
    het_gaps = {
        "T2": 10.0,
        "T1": 10.0,
        "Tf_hot": 2.0,
        "Tf_mid": 10.0,
        "Tf_tail": 10.0,
        "T_screen": 10.0,
        "U_A": 2.0,
        "I_A": 2.0,
    }
    journal_b, passport_b = _build_4node_isothermal_journal_and_passport(
        t_end_s=70,
        dt_s=1.0,
        include_t_heater=False,
        max_gap_by_ch=het_gaps,
        omit_times_by_ch={
            "Tf_hot": {18, 19, 20, 21},  # 5 s gap [17, 22] > Tf_hot max_gap_s=2 s
            "U_A": {45, 46, 47, 48},  # simultaneous 5 s power pause [44, 49] > 2 s
            "I_A": {45, 46, 47, 48},
        },
    )
    out_b = tmp_path / "heterogeneous_gap"
    sum_b = run_journal_shadow_replay_objects(journal_b, passport_b, out_b, target_window_s=10.0)
    assert sum_b["windows_sealed"] >= 2
    assert sum_b["windows_spanning_gap_or_bad"] == 0
    with (out_b / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows_b = list(csv.DictReader(fh))
    assert all(r["spans_gap_or_bad"] == "False" for r in rows_b)


def test_shadow_replay_4node_contact_flow_parity_node0_metadata_and_unresolved(
    tmp_path: Path,
) -> None:
    """4-node boundary achieves <= 1 uW (measured T_heater) / < 1 mW (inferred Node 0) & marks unsupported unresolved."""
    from tools.contact_flow.examples import analytic_case

    # 1. Direct measured T_heater on matched 4-node isothermal Cu+SS304 ramp: <= 1 uW parity
    j_meas, p_meas = _build_4node_isothermal_journal_and_passport(
        t_end_s=60, dt_s=1.0, rate_k_per_s=0.10, include_t_heater=True
    )
    out_meas = tmp_path / "parity_4node_measured"
    sum_meas = run_journal_shadow_replay_objects(j_meas, p_meas, out_meas, target_window_s=12.0)
    cf_meas = sum_meas["contact_flow_comparison"]
    assert cf_meas["status"] == "resolved"
    assert cf_meas["boundary_model"] == "4node_full_fixture_E_minus_dH0_minus_dH123"
    assert cf_meas["model_assisted_node0"] is False
    assert cf_meas["direct_measured_node0_windows"] == 4
    assert cf_meas["n_exact_paired_windows"] == 4
    assert cf_meas["median_abs_diff_measurable_comb_w"] <= 1e-6  # <= 1 uW
    assert cf_meas["max_abs_diff_measurable_comb_w"] <= 1e-6  # <= 1 uW
    with (out_meas / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows_meas = list(csv.DictReader(fh))
    assert all(r["node0_source"] == "measured_t_heater" for r in rows_meas)
    assert all(r["model_assisted_node0"] == "False" for r in rows_meas)

    # 2. Unmeasured Node 0 (T_heater absent) on slow 4-node isothermal ramp: < 1 mW & model_assisted_node0=True
    j_inf, p_inf = _build_4node_isothermal_journal_and_passport(
        t_end_s=60, dt_s=1.0, rate_k_per_s=0.02, include_t_heater=False
    )
    out_inf = tmp_path / "parity_4node_inferred"
    sum_inf = run_journal_shadow_replay_objects(j_inf, p_inf, out_inf, target_window_s=12.0)
    cf_inf = sum_inf["contact_flow_comparison"]
    assert cf_inf["status"] == "resolved"
    assert cf_inf["model_assisted_node0"] is True
    assert cf_inf["model_assisted_node0_windows"] == 4
    assert cf_inf["n_exact_paired_windows"] == 4
    assert cf_inf["median_abs_diff_measurable_comb_w"] < 1e-3  # < 1 mW
    with (out_inf / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows_inf = list(csv.DictReader(fh))
    assert all(r["node0_source"] == "inferred_unified_cartridge" for r in rows_inf)
    assert all(r["model_assisted_node0"] == "True" for r in rows_inf)

    # 3. Unsupported inventory (constant_cp with provisional override) -> explicit `unresolved` status
    j_unsup, p_unsup = analytic_case()
    out_unsup = tmp_path / "parity_unresolved_unsupported"
    sum_unsup = run_journal_shadow_replay_objects(
        j_unsup, p_unsup, out_unsup, provisional_prior_masses=True, target_window_s=6.0
    )
    cf_unsup = sum_unsup["contact_flow_comparison"]
    assert cf_unsup["status"] == "unresolved"
    assert cf_unsup["unresolved_reason"] == "unsupported_or_unconfirmed_inventory"
    assert cf_unsup["n_unresolved_windows"] == sum_unsup["windows_sealed"] > 0
    assert cf_unsup["n_exact_paired_windows"] == 0
    assert cf_unsup["median_abs_diff_measurable_comb_w"] is None
    assert cf_unsup["max_abs_diff_measurable_comb_w"] is None
    with (out_unsup / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows_unsup = list(csv.DictReader(fh))
    assert all(r["contact_flow_pairing_status"] == "unresolved_unsupported_inventory" for r in rows_unsup)
    assert all(r["residual_vs_measurable_comb_w"] == "" for r in rows_unsup)


def test_shadow_replay_uses_zoh_previous_power_matching_contact_flow(tmp_path: Path) -> None:
    """replay.py integrates `previous`-held ZOH power (matching journal v1 & contact_flow <= 1 uW)."""
    journal, passport = _build_4node_isothermal_journal_and_passport(
        t_end_s=50,
        dt_s=1.0,
        rate_k_per_s=0.10,
        include_t_heater=True,
    )
    # Apply stepped electrical power on `reconstruction="previous"` sense channels:
    # P(t) = 0 W for t in [0..5], 2 W for t in [6..19], 0 W for t in [20..31], 2 W for t >= 32.
    # On window [1.0, 11.0] (L=10 s), right-held ZOH gives (5*0 + 5*2)/10 = 1.0 W exactly,
    # whereas trapezoidal integration would bias it to (4*0 + 1*1 + 5*2)/10 = 1.1 W (+100 mW!).
    for rec in journal["records"]:
        t_s = float(rec["t_s"])
        p_on = (6.0 <= t_s <= 19.0) or (t_s >= 32.0)
        if rec["channel"] == "U_A":
            rec["value"] = 2.0
        elif rec["channel"] == "I_A":
            rec["value"] = 1.0 if p_on else 0.0

    out_dir = tmp_path / "zoh_stepped_power_parity"
    summary = run_journal_shadow_replay_objects(journal, passport, out_dir, target_window_s=12.0)
    cf_cmp = summary["contact_flow_comparison"]
    assert cf_cmp["status"] == "resolved"
    assert cf_cmp["model_assisted_node0"] is False
    assert cf_cmp["n_exact_paired_windows"] >= 3
    # Under trapezoidal integration this stepped power produces ~100 mW residual vs contact_flow;
    # with `power_reconstruction="zoh"` it MUST agree to <= 1 uW!
    assert cf_cmp["median_abs_diff_measurable_comb_w"] <= 1e-6
    assert cf_cmp["max_abs_diff_measurable_comb_w"] <= 1e-6

    with (out_dir / "window_residuals.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 3
    win0 = rows[0]
    assert float(win0["t_start_s"]) == pytest.approx(1.0, abs=1e-9)
    assert float(win0["t_end_s"]) == pytest.approx(11.0, abs=1e-9)
    assert float(win0["power_avg_w"]) == pytest.approx(1.0, abs=1e-12)
    assert abs(float(win0["residual_vs_measurable_comb_w"])) <= 1e-6


def test_pr25_codex_p1_declared_unmeasured_branch_power_stays_unknown_and_blocks_sealing() -> None:
    """A branch with only bad power events stays unknown (never 0 W covered) and breaks windows."""
    from formal.adaptive_oed.inference import _CausalWindowBuilder

    cfg = PlantConfig(dt_control_s=0.2)
    noise = NoiseModelConfig(min_window_samples=4, min_window_s=4.0, max_gap_s=5.0)
    t_grid = (4.5, 10.0, 50.0, 280.0)

    # 1. Two-branch case: good P_a = 1.0 W, ONLY bad P_b events over [0, 10]
    wb = _CausalWindowBuilder(cfg, noise, t_grid)
    cid = 1
    for t_s in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        wb.ingest_event(
            InputEvent(
                channel="T2",
                value=100.0 - 0.1 * t_s,
                unit="K",
                sample_time_s=t_s,
                available_time_s=t_s,
                aperture_s=0.1,
                quality="good",
                conversion_id=cid,
            )
        )
        cid += 1
        wb.ingest_event(
            InputEvent(
                channel="P_a",
                value=1.0,
                unit="W",
                sample_time_s=t_s,
                available_time_s=t_s,
                aperture_s=0.0,
                quality="good",
                conversion_id=cid,
            )
        )
        cid += 1
    wb.record_bad_events([("P_b", float(t_s)) for t_s in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)])

    assert "power_b" in wb._required_channels()
    pwr = wb._window_power(0.0, 10.0)
    assert pwr.covered_frac == 0.0
    assert pwr.unknown_duration_s == pytest.approx(10.0, abs=1e-9)
    assert wb.try_seal_windows(target_duration_s=6.0) == []

    # 2. Single-branch control: only P_a declared (P_b never seen good or bad) -> covered 1.0 W
    wb_single = _CausalWindowBuilder(cfg, noise, t_grid)
    for k, t_s in enumerate((0.0, 2.0, 4.0, 6.0, 8.0, 10.0), start=1):
        wb_single.ingest_event(
            InputEvent(
                channel="P_a",
                value=1.0,
                unit="W",
                sample_time_s=t_s,
                available_time_s=t_s,
                aperture_s=0.0,
                quality="good",
                conversion_id=k,
            )
        )
    assert "power_b" not in wb_single._required_channels()
    pwr_single = wb_single._window_power(0.0, 10.0)
    assert pwr_single.covered_frac == pytest.approx(1.0, abs=1e-12)
    assert pwr_single.power_avg_w == pytest.approx(1.0, abs=1e-12)


def test_pr25_codex_p2_delayed_t2_insertion_preserves_nonoverlapping_sealing_cursor() -> None:
    """Delayed T2 insertions into the consumed prefix advance `_cursor` and prevent overlap."""
    from formal.adaptive_oed.inference import _CausalWindowBuilder

    cfg = PlantConfig(dt_control_s=0.2)
    noise = NoiseModelConfig(min_window_samples=4, min_window_s=6.0, max_gap_s=10.0)
    t_grid = (4.5, 10.0, 50.0, 280.0)
    wb = _CausalWindowBuilder(cfg, noise, t_grid)

    def _add_t2(t_s: float, cid: int) -> None:
        wb.ingest_event(
            InputEvent(
                channel="T2",
                value=100.0 - 0.1 * t_s,
                unit="K",
                sample_time_s=t_s,
                available_time_s=t_s,
                aperture_s=0.1,
                quality="good",
                conversion_id=cid,
            )
        )

    for cid, t_s in enumerate((0.0, 2.0, 4.0, 6.0, 8.0, 10.0), start=1):
        _add_t2(t_s, cid)
    sealed1 = wb.try_seal_windows(target_duration_s=6.0)
    assert len(sealed1) == 1
    assert sealed1[0].t_start_s == pytest.approx(0.0, abs=1e-9)
    assert sealed1[0].t_end_s == pytest.approx(6.0, abs=1e-9)
    assert wb._cursor == 4
    assert wb._t2_times[wb._cursor] == pytest.approx(8.0, abs=1e-9)

    # Deliver delayed conversions inside consumed prefix [0, 6]
    _add_t2(1.0, 101)
    _add_t2(3.0, 102)
    _add_t2(6.0, 103)
    assert wb._t2_times[wb._cursor] == pytest.approx(8.0, abs=1e-9)

    # Deliver new future samples and seal next window -> strictly non-overlapping (starts at 8.0 s!)
    for cid, t_s in enumerate((12.0, 14.0, 16.0), start=201):
        _add_t2(t_s, cid)
    sealed2 = wb.try_seal_windows(target_duration_s=6.0)
    assert len(sealed2) == 1
    assert sealed2[0].t_start_s == pytest.approx(8.0, abs=1e-9)
    assert sealed2[0].t_start_s > sealed1[0].t_end_s
