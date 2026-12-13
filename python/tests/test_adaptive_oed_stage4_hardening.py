"""Open regression checks for the Stage Review 4 phase-one findings."""

from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_adaptive_oed_aba_regressions import (
    _AbaPlantProxy,
    _build_producer_settled_matched_env_bundle,
    _clone_bundle,
)
from test_adaptive_oed_witness_cert_audit import _run_short_certified_trace

from formal.adaptive_oed import certify_trace, evaluator
from formal.adaptive_oed import confirmation_dispatcher as dispatcher
from formal.adaptive_oed import sbc_coupled as sbc
from formal.adaptive_oed.baselines import audit_continuous_heating
from formal.adaptive_oed.contracts import (
    InputEvent,
    ObservationLedger,
    verify_dual_branch_off,
)
from formal.adaptive_oed.evaluator import run_terminal_stationary_shelves_post_freeze
from formal.adaptive_oed.physics import (
    specific_enthalpy_j_kg,
    temperature_from_specific_enthalpy_k,
)
from formal.adaptive_oed.planner import Oed2Planner
from formal.adaptive_oed.replay import replay_trace


def _stage4_branch_reading(branch, second):
    return InputEvent(branch, second, float(second), float(second), 0.0, 0.0, "W")


@pytest.mark.parametrize("nonzero_first", [False, True])
def test_stage4_conflicting_branch_conversion_blocks_off_in_both_arrival_orders(nonzero_first):
    ledger = ObservationLedger()
    readings = [_stage4_branch_reading(branch, second) for second in range(12) for branch in ("P_a", "P_b")]
    zero = _stage4_branch_reading("P_a", 6)
    nonzero = replace(zero, value=0.7)
    if nonzero_first:
        readings[12] = nonzero
        readings.append(zero)
    else:
        readings.append(nonzero)
    ledger.ingest(readings, now_s=11.0)
    witness = verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0)

    assert ledger.conflict_count == 1
    assert ledger.conflicting_ids == (("P_a", 6),)
    assert {event.value for event in ledger.conflicting_events[0]} == {0.0, 0.7}
    assert ledger.duplicate_count == 0
    assert witness.confirmed is False
    assert witness.reason == "conflicting_branch_power_event_in_zero_load:P_a"

    ledger.ingest([replace(zero), replace(nonzero)], now_s=11.0)
    assert ledger.conflict_count == 1
    assert ledger.duplicate_count == 2


@pytest.mark.parametrize(
    "change", [{"unit": "mW"}, {"quality": "bad"}, {"sample_time_s": 5.0}, {"channel": "power_a"}],
)
def test_stage4_branch_content_conflict_respects_causal_cutoff(change):
    ledger = ObservationLedger()
    readings = [_stage4_branch_reading(branch, second) for second in range(13) for branch in ("P_a", "P_b")]
    ledger.ingest(readings[:-2], now_s=11.0)
    initial = _stage4_branch_reading("P_a", 6)
    ledger.ingest([replace(initial)], now_s=11.0)
    assert ledger.duplicate_count == 1
    ledger.ingest([*readings[-2:], replace(initial, available_time_s=12.0, **change)], now_s=12.0)
    assert ledger.conflict_count == 1

    assert verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=11.0, max_gap_s=2.0).confirmed
    assert not verify_dual_branch_off(ledger, t_off_s=0.0, t_end_s=12.0, max_gap_s=2.0).confirmed
    assert verify_dual_branch_off(ledger, t_off_s=8.0, t_end_s=12.0, max_gap_s=2.0).confirmed




def test_stage4_off_keeps_a_causal_readback_delivered_out_of_order():
    ledger = ObservationLedger()
    readings = [
        _stage4_branch_reading(branch, second)
        for second in (0, 1, 2, 3, 4, 6, 7)
        for branch in ("P_a", "P_b")
    ]
    ledger.ingest(readings, now_s=7.0)
    interval = {"t_off_s": 4.0, "t_end_s": 7.0, "max_gap_s": 1.5}
    assert not verify_dual_branch_off(ledger, **interval).confirmed
    ledger.ingest([_stage4_branch_reading(branch, 5) for branch in ("P_a", "P_b")], now_s=7.0)
    assert ledger.late_arrival_count == 2
    assert verify_dual_branch_off(ledger, **interval).confirmed


def test_stage4_equal_bad_nan_observations_remain_idempotent():
    ledger = ObservationLedger()
    event = replace(_stage4_branch_reading("P_a", 1), value=float("nan"), quality="bad")
    ledger.ingest([event, replace(event, value=float("nan"))], now_s=1.0)
    assert ledger.duplicate_count == 1
    assert ledger.rejected_bad_count == 1
    assert ledger.conflict_count == 0


@pytest.fixture(scope="module")
def _stage4_aba_bundle():
    return _build_producer_settled_matched_env_bundle()


@pytest.mark.parametrize("drop_before_heat", [False, True])
def test_stage4_aba_requires_continuous_measured_off(_stage4_aba_bundle, drop_before_heat):
    cfg, pcfg, plant, ledger, est, witness, _, applied, branches, lifecycle, _ = _clone_bundle(_stage4_aba_bundle)
    power = ("P_a", "P_b")
    proxy = _AbaPlantProxy(
        plant, match_env_t1_k=40.0, match_env_t_screen_k=45.0,
        drop_all_channels=power if drop_before_heat else (),
        drop_post_channels=power,
    )
    result = run_terminal_stationary_shelves_post_freeze(
        proxy, ledger, est, cfg, shelf_powers_w=(2.5,),
        shelf_dwell_s=20.0, max_shelf_s=180.0, slope_limit_k_per_min=0.08,
        settlement_witness=witness, planner_config=pcfg, applied_powers=applied,
        branch_powers=branches, lifecycle_events=lifecycle,
    )
    controls = result["terminal_stationary_controls"]
    assert controls["initial_settlement_certified"] is True
    assert controls["power_return_check"]["post_off_confirmed"] is False
    assert controls["power_return_check"]["pre_off_confirmed"] is not drop_before_heat
    assert controls["control_heating_allowed"] is not drop_before_heat
    assert controls["temp_return_check"]["status"] == "unresolved"
    assert controls["aba_return_check"]["status"] == "unresolved"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("temp_drift_budget_k", -0.2),
        ("temp_drift_budget_k", float("nan")),
        ("temp_drift_budget_k", float("inf")),
        ("temp_drift_budget_k", True),
        ("temp_equivalence_margin_k", -0.02),
        ("environment_budget_k", np.bool_(False)),
        ("env_k1_max_w_per_k", float("nan")),
        ("env_s_cold_min_w_per_k", 0.0),
        ("env_eps_a_max_m2", -1.0),
        ("tol_w", float("-inf")),
    ],
)
def test_stage4_aba_rejects_invalid_budget_before_touching_simulation(name, value):
    with pytest.raises(ValueError, match=name):
        run_terminal_stationary_shelves_post_freeze(None, None, None, None, **{name: value})


@pytest.mark.parametrize("material", ["copper_ofhc", "ss304", "aluminum_6061"])
def test_stage4_specific_enthalpy_inverse_accuracy(material):
    grid = np.geomspace(2.1, 300.0, 1200)
    enthalpy = [specific_enthalpy_j_kg(material, temp) for temp in grid]
    restored = [temperature_from_specific_enthalpy_k(material, value) for value in enthalpy]
    assert np.all(np.diff(enthalpy) > 0.0)
    assert max(np.abs(restored - grid)) < 1e-9


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("sum", "branch_power_sum_mismatch"),
        ("alternation", "oscillatory_alternation_violation"),
        ("stairs", "flat_plateau_violation"),
        ("smooth", "nominal_continuous"),
    ],
)
def test_stage4_continuous_heating_rejects_conflicting_and_discrete_waveforms(pattern, expected):
    def power(k):
        if pattern == "alternation":
            return 1.0 + 0.0008 * (k % 2)
        if pattern == "stairs":
            return 1.0 + 0.0009 * (k // 8)
        return 1.0 + 0.001 * k

    applied = [(0.2 * k, power(k)) for k in range(100)]
    branches = [(t, 0.01, 0.01) if pattern == "sum" else (t, p * 2 / 3, p / 3) for t, p in applied]
    result = audit_continuous_heating(
        applied,
        branch_powers=branches,
        require_branch_powers=True,
        max_curvature_w_per_s2=0.05,
    )

    assert result["verdict"] == expected
    assert result["strictly_continuous_positive"] is (pattern == "smooth")
    assert result["branch_sum_mismatch_count"] == (100 if pattern == "sum" else 0)
    if pattern == "alternation":
        assert result["max_subdeadband_sign_flips"] == 98
        assert result["sign_flip_count"] == 0
        assert result["curvature_violation"] is False
    if pattern == "stairs":
        assert result["max_flat_run_ticks"] == 8
        assert result["flat_violation_count"] == 1


@pytest.mark.parametrize("duplicate_first", [False, True])
def test_stage4_continuous_heating_rejects_conflicting_same_time_branch_pairs(duplicate_first):
    applied = [(0.2 * k, 1.0 + 0.001 * k) for k in range(100)]
    branches = [(t, p / 2.0, p / 2.0) for t, p in applied]
    branches.insert(30 if duplicate_first else 31, (applied[30][0], 0.01, 0.01))
    result = audit_continuous_heating(applied, branch_powers=branches, require_branch_powers=True)
    assert result["verdict"] == "branch_power_sum_mismatch"
    assert result["branch_sum_mismatch_count"] == 1
    assert result["strictly_continuous_positive"] is False


@pytest.fixture(scope="module")
def stage4_replay_fixture():
    scenario, config, _, _, _, _ = _run_short_certified_trace()
    config = replace(config, max_horizon_s=2.0)
    planner = Oed2Planner(clock_fn=lambda: 0.0)
    _, trace, *_ = evaluator._execute_closed_loop_core(scenario, config, planner, record_trace=True)
    return trace, config


@pytest.mark.parametrize(
    ("field", "invalid_value", "reason"),
    [
        ("config_digest", "a" * 64, "config_digest"),
        ("publication_digest", "a" * 64, "publication_digest"),
        ("t_end_monotonic_s", -1.0, "intra_tick_clock_regression"),
    ],
)
def test_stage4_replay_catches_clock_inconsistency_with_zero_diagnostics(
    stage4_replay_fixture, field, invalid_value, reason,
):
    trace, config = stage4_replay_fixture
    assert replay_trace(trace, config, max_mismatches=0).passed
    invalid_trace = copy.deepcopy(trace)
    invalid_trace[1]["clock_witness"][field] = invalid_value

    visible = replay_trace(invalid_trace, config)
    hidden = replay_trace(invalid_trace, config, max_mismatches=0)
    assert visible.passed is False
    assert reason in visible.mismatches[0]["diffs"]["clock_witness"]["reason"]
    assert hidden.passed is False
    assert hidden.mismatches == ()


@pytest.mark.parametrize("change_t2", [False, True])
def test_stage4_root_checks_t2_and_requires_independent_posterior_evidence(change_t2):
    scenario, _, plant, manifest, reusable_certs, publication = _run_short_certified_trace()
    certs, clean_publication = certify_trace.seal_publication_bundle(
        reusable_certs, publication, require_snapshot_provenance=True,
    )
    plant.reset(scenario)
    original = certify_trace.verify_thermal_provenance_against_root(
        certs, expected_manifest=manifest, publication=clean_publication, independent_replay_plant=plant,
    )
    assert original["passed"] is True, original["failures"]
    assert original["independent_plant_replay_verified"] is True
    assert original["posterior_replay_verified"] is False

    original_t2 = [e for e in reusable_certs[0].events if e.channel == "T2"]
    assert original_t2
    if change_t2:
        reusable_certs[0] = replace(
            reusable_certs[0],
            events=tuple(
                replace(e, value=e.value - 10) if e.channel == "T2" else e
                for e in reusable_certs[0].events
            ),
        )
    changed = dict(
        publication,
        q2_mean_w=[mean + 5.0 for mean in publication["q2_mean_w"]],
        replay_verified=True,
        replay_max_mean_diff_w=0.0,
        replay_min_sd_ratio=1.0,
        replay_max_sd_ratio=1.0,
        replay_visited_mask_match=True,
    )
    rebound_certs, rebound_publication = certify_trace.seal_publication_bundle(
        reusable_certs, changed, require_snapshot_provenance=True,
    )
    plant.reset(scenario)
    verdict = certify_trace.verify_thermal_provenance_against_root(
        rebound_certs,
        expected_manifest=manifest,
        expected_manifest_sha256=manifest.manifest_sha256,
        publication=rebound_publication,
        independent_replay_plant=plant,
        require_replay_verified=True,
    )
    assert verdict["passed"] is False
    assert verdict["thermal_publication_binding_verified"] is True
    assert verdict["posterior_replay_verified"] is False
    assert verdict["posterior_replay_status"] == "requires_verified_observations_and_recompute"
    assert verdict["independent_plant_replay_verified"] is not change_t2
    assert any("t2_event_mismatch" in failure for failure in verdict["failures"]) is change_t2


@pytest.mark.parametrize("entry", ["api", "cli", "multi-cli"])
def test_sbc_lock_gets_entire_range_before_any_trial(tmp_path: Path, monkeypatch, entry: str):
    class EndBeforeTrial(Exception):
        pass

    seen = []
    actual_lock = dispatcher.enforce_confirmation_lock

    def detect_lock(**kwargs):
        seen.append(("lock", tuple(kwargs["planned_seeds"])))
        return actual_lock(**kwargs)

    def intercept_trial(spec):
        seen.append(("trial_intercepted", spec.seed))
        raise EndBeforeTrial

    monkeypatch.setattr(dispatcher, "enforce_confirmation_lock", detect_lock)
    monkeypatch.setattr(sbc, "_run_single_trial", intercept_trial)
    output = tmp_path / "output"

    def call(seed_base: int | None):
        if entry == "api":
            seed_args = {} if seed_base is None else {"seed_base": seed_base}
            return sbc.run_sbc_campaign(
                n_trials=2, workers=1, policy="free", output_dir=output, **seed_args,
            )
        seeds = [] if seed_base is None else ["--seed-base", str(seed_base)]
        policies = ["--policies", "free,continuous_vb"] if entry == "multi-cli" else []
        return sbc.main([
            "--n-trials", "2", "--workers", "1", "--output", str(output), *seeds, *policies,
        ])

    with pytest.raises(dispatcher.ConfirmationLockError):
        call(809999)
    assert seen == [("lock", (809999, 810000))]
    assert not output.exists()
    seen.clear()
    with pytest.raises(EndBeforeTrial):
        call(None)
    assert seen == [("lock", (1001, 1002)), ("trial_intercepted", 1001)]


@pytest.mark.parametrize(
    ("rank", "hit"),
    [(1.4, "False"), (-0.1, np.nan), (np.nan, False), (True, False),
     (0.25, "False"), (0.25, np.nan), (0.25, 1)],
)
def test_sbc_rejects_malformed_rank_or_hit(rank, hit):
    def score(rank, hit):
        return sbc._aggregate_block_strict(
            [{"stop": {"rank": rank, "hit": hit}}],
            "stop", block_name="probe", rank_key="rank", hit_key="hit", df_val=2,
        )

    with pytest.raises((ValueError, TypeError), match="SBC (rank|hit)"):
        score(rank, hit)
    assert score(0.25, False)["cov90"] == 0.0


@pytest.mark.parametrize(
    ("covariance", "reason"),
    [(np.diag([-1.0, 1.0]), "positive semidefinite"),
     (np.array([[1.0, 0.1], [0.2, 1.0]]), "symmetric"),
     (np.diag([np.nan, 1.0]), "finite")],
)
def test_sbc_rejects_invalid_covariance(covariance: np.ndarray, reason: str):
    with pytest.raises(ValueError, match=reason):
        sbc._mahalanobis_chi2_rank(np.zeros(2), covariance)
    assert sbc._mahalanobis_chi2_rank(np.zeros(2), np.eye(2)) == (0.0, 0.0, 2)


def test_sbc_scores_only_completed_stop_and_exact_mode_requires_mixture(tmp_path: Path, monkeypatch):
    example = sbc._run_single_trial(sbc.TrialSpec(
        trial_idx=0, seed=1001, policy="free", checkpoint_s=999.0, max_horizon_s=24.0,
        dt_control_s=2.0, target_sd_w=0.25, with_ripple=False,
    ))

    def fake_run(spec):
        trial = copy.deepcopy(example)
        trial.update(seed=spec.seed, trial_idx=spec.trial_idx)
        if spec.trial_idx == 0:
            trial.update(
                reached_checkpoint=True, checkpoint=copy.deepcopy(example["stop"]),
                stop_status="target_reached", stop_reason="probe_completed",
            )
        return trial

    monkeypatch.setattr(sbc, "_run_single_trial", fake_run)
    kwargs = {"n_trials": 2, "workers": 1, "policy": "free", "output_dir": tmp_path, "seed_base": 1001}
    summary = sbc.run_sbc_campaign(**kwargs)
    expected = {"launched": 2, "reached_checkpoint": 1, "completed": 1, "aborted": 1}
    assert {key: summary["denominators"][key] for key in expected} == expected
    assert summary["stages"]["completed_stop"]["n_trials"] == 1
    comparison = sbc._render_comparison_markdown([summary])
    assert "Completed / launched" in comparison
    assert "| `free` | 1 / 2 |" in comparison
    assert summary["stages"]["final_at_stop"]["scoring_scope"] == "final_snapshot_diagnostic"
    with pytest.raises(ValueError, match="Mixture SBC blocks required"):
        sbc.run_sbc_campaign(**kwargs, mode="matched")

    malformed = fake_run(sbc.TrialSpec(
        trial_idx=0, seed=1001, policy="free", checkpoint_s=999.0, max_horizon_s=24.0,
        dt_control_s=2.0, target_sd_w=0.25, with_ripple=False,
    ))
    malformed["stop"]["net_hit90"][0] = "False"
    prior = sbc.build_prior_from_assembly(sbc.AssemblyPriorSpec())
    with pytest.raises(TypeError, match="SBC hit"):
        sbc._aggregate_stage([malformed], "stop", prior, completed_only=True)
