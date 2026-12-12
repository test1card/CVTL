"""Numerical and qualification gates for the offline R4 and Blackman modules."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed import confirmation_dispatcher as dispatcher
from formal.adaptive_oed import rmax_blackman, settlement_v2
from formal.adaptive_oed.physics import B2A_NAT17_MID_T_GRID_K


@pytest.mark.parametrize("case", ["CE1", "CE2"])
def test_settlement_discrete_screen_cascade(case: str) -> None:
    times = np.arange(3700.0, 5200.125, 0.125)
    weights = settlement_v2.compute_ols_drift_weights(times)
    if case == "CE1":
        elapsed = times - 5200.0
        x = np.exp(-elapsed / 900.0)
        y = 8.0 * np.exp(-elapsed / 1200.0) - 3.0 * x
        expected = 5.000000
    else:
        elapsed = times - 900.0 * math.log(252.0 / 218.0)
        x = 218.0 * np.exp(-elapsed / 900.0)
        y = 872.0 * np.exp(-elapsed / 1200.0) - 3.0 * x
        expected = 10.417712
    screen, stage1, coupling, poles = settlement_v2.bound_2pole_screen_cascade_discrete(
        t_scr=times,
        w_scr=weights,
        d_scr_upper_k=float(weights @ y),
        t_t1=times,
        w_t1=weights,
        d_t1_upper_k=float(weights @ x),
        t_end_s=5200.0,
    )
    assert y[-1] == pytest.approx(expected, abs=5e-7)
    assert screen == pytest.approx(y[-1], abs=2e-12)
    assert stage1 == pytest.approx(x[-1], abs=2e-12)
    assert poles == (900.0, 1200.0)
    # 2.07613 is the continuous OLS reference. On this inclusive 8 Hz grid,
    # the exact discrete coefficient differs in the fifth decimal place.
    assert coupling == pytest.approx(2.076159353386, abs=1e-10)
    assert coupling == pytest.approx(2.07613, abs=3e-5)


def test_settlement_cascade_equal_reversed_and_thinned_timestamps() -> None:
    times = np.arange(0.0, 1500.125, 0.125)
    weights = settlement_v2.compute_ols_drift_weights(times)
    coupling = settlement_v2.cascade_coupling_coeff_discrete
    equal = coupling(times, weights, 1000.0, 1000.0)
    assert equal == pytest.approx(1.86075414, abs=1e-8)
    assert coupling(times, weights, 999.999, 1000.0) == pytest.approx(equal, abs=2e-6)
    assert coupling(times, weights, 1000.001, 1000.0) == pytest.approx(equal, abs=2e-6)

    elapsed = times - 1500.0
    x = 0.4 * np.exp(-elapsed / 900.0)
    y = 0.8 * np.exp(-elapsed / 600.0) + 3.0 * x
    rho = settlement_v2.rho_discrete_ols(times, weights, 600.0)
    assert rho * (weights @ y) + coupling(times, weights, 900.0, 600.0) * x[-1] == pytest.approx(y[-1])

    thin = np.r_[np.arange(0.0, 750.0, 1.0), times[times >= 750.0]]
    thin_weights = settlement_v2.compute_ols_drift_weights(thin)
    assert settlement_v2.rho_discrete_ols(thin, thin_weights, 1200.0) > 2.0595
    assert settlement_v2.rho_mean600_discrete_ols(times, weights, 1200.0) == pytest.approx(2.672034829324)


@pytest.fixture(scope="module")
def settlement_samples() -> dict[str, list[settlement_v2.CausalSample]]:
    times = np.arange(500.0, 2000.125, 0.125)
    return {
        channel: [(float(t), float(t), value, i, 0.0) for i, t in enumerate(times)]
        for channel, value in (("t2", 3.2), ("t_scr", 82.0), ("t1", 48.0), ("tf_top", 3.3))
    }


def _settlement_look(
    samples: dict[str, list[settlement_v2.CausalSample]], *, now: float = 2000.0, **qualification,
) -> settlement_v2.SequentialLookResult:
    options = {"branch_a_off_confirmed": True, "branch_b_off_confirmed": True} | qualification
    return settlement_v2.evaluate_r4_seq1500_look(
        look_index=0, scheduled_s_k=2000.0, t_off_s=0.0, t_now_s=now,
        t2_samples=samples["t2"], t_scr_samples=samples["t_scr"], t1_samples=samples["t1"],
        tf_top_samples=samples["tf_top"], **options,
    )


def test_settlement_default_and_causal_reaudit(settlement_samples) -> None:
    config = settlement_v2.SequentialSettlementConfig()
    assert config.look_times_s == (2000.0, 2200.0, 2400.0)
    assert config.z_seq == pytest.approx(2.1361564, abs=4e-9)
    assert config.gm_harmonics == (1, 2, 3)
    assert settlement_v2.R4_SAMPLE_INTERVAL_S == 0.125
    assert settlement_v2.R4_HORIZON_S == 7200.0
    planner = settlement_v2.build_sequential_r4_planner_class()
    assert inspect.signature(planner).parameters["require_eq_proximity_for_settle"].default is True
    live = _settlement_look(settlement_samples)
    right_after = math.nextafter(2000.0, math.inf)
    full_log = {
        key: [(2000.0, right_after, 90.0, samples[-1][3], 0.0), *samples, (2001.0, 2001.0, 99.0, 50_000, 0.0)]
        for key, samples in settlement_samples.items()
    }
    replay = _settlement_look(full_log)
    assert live.settled_accepted
    assert live.drift_verified_5mK
    assert live.equilibrium_proximity_verified_10mK and live.equilibrium_proximity_verified_15mK
    assert live.t_min_initial_uncertainty_verified is False
    assert replay == live
    assert struct.pack("!d", live.u_seq_guarded_k) == struct.pack("!d", replay.u_seq_guarded_k)


def test_settlement_mean_uses_same_irregular_weights_as_its_uncertainty(settlement_samples) -> None:
    samples = settlement_samples.copy()
    samples["t2"] = [
        (t, at, 3.204 if t < 1700.0 else 3.200, cid, aperture)
        for t, at, _, cid, aperture in samples["t2"]
        if not (1400.0 <= t < 1700.0 and cid % 8)
    ]
    result = _settlement_look(samples)
    tail = [row[2] for row in samples["t2"] if row[0] >= 1400.0]
    assert result.two_block_ok
    assert result.two_block_abs_k == pytest.approx(0.004)
    assert result.t_min_est_k == pytest.approx(float(np.mean(tail)), abs=1e-12)
    assert result.t_min_est_k != pytest.approx(3.202)


def test_settlement_cooling_rate_requires_full_elapsed_span() -> None:
    controller = settlement_v2.build_sequential_r4_planner_class()()
    assert controller._planner_cfg.planning_settle_reserve_s == 1200.0
    assert controller._planner_cfg.max_settle_s == 2400.0
    builder = controller.estimator._builder
    builder._t2_times = [i * 0.125 for i in range(8)]
    builder._t2_vals = [5.0 - 0.01 * t for t in builder._t2_times]
    assert builder.latest_cooling_rate_k_per_s() == 0.0
    builder._t2_times = [i * 0.125 for i in range(35)]
    builder._t2_vals = [5.0 - 0.01 * t for t in builder._t2_times]
    assert builder.latest_cooling_rate_k_per_s() == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("case", "status", "reason"),
    [
        ("warm", "failed", "cold_domain_violation"),
        ("no_tf", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:Tf_top"),
        ("nan_tf", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:Tf_top"),
        ("nan_t1", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:T1"),
        ("nan_t_scr", "unresolved_missing_channels", "UNRESOLVED_MISSING_CHANNELS:T_screen"),
        ("early", "failed", "schedule_violation"),
        ("late", "failed", "schedule_violation"),
        ("unavailable", "insufficient_data", "ols_window_gap_or_short"),
    ],
)
def test_settlement_fails_closed(settlement_samples, case: str, status: str, reason: str) -> None:
    samples = settlement_samples.copy()
    if case == "warm":
        samples["t2"] = [(t, at, 90.0, cid, aperture) for t, at, _, cid, aperture in samples["t2"]]
    elif case == "no_tf":
        samples["tf_top"] = []
    elif case.startswith("nan_"):
        channel = case.removeprefix("nan_")
        channel = "tf_top" if channel == "tf" else channel
        samples[channel] = [(t, at, math.nan, cid, aperture) for t, at, _, cid, aperture in samples[channel]]
    elif case == "unavailable":
        samples["t2"] = [
            (t, at + 5.0 if at > 1995.0 else at, value, cid, aperture)
            for t, at, value, cid, aperture in samples["t2"]
        ]
    now = {"early": 1900.0, "late": 2000.2}.get(case, 2000.0)
    result = _settlement_look(samples, now=now)
    assert result.status == status
    assert reason in result.reason
    assert not result.settled_accepted
    assert not result.equilibrium_proximity_verified_5mK
    assert not result.equilibrium_proximity_verified_10mK
    assert not result.equilibrium_proximity_verified_15mK


@pytest.mark.parametrize(("qualification", "reason"), [
    ({"branch_a_off_confirmed": math.nan}, "branches_not_confirmed_off"),
    ({"branch_b_off_confirmed": "False"}, "branches_not_confirmed_off"),
    ({"descent_qualified": "no"}, "unqualified_descent_lifecycle"),
    ({"cfg": settlement_v2.SequentialSettlementConfig(z_seq=0.0)}, "settlement_parameters_outside_r4_passport"),
])
def test_settlement_requires_explicit_lifecycle_and_the_frozen_passport(settlement_samples, qualification, reason):
    result = _settlement_look(settlement_samples, **qualification)
    assert result.status == "failed"
    assert result.reason == reason
    assert not result.settled_accepted


def _blackman(
    end_s: float, left_s: float, right_s: float, *, rebound_at_s: float = math.inf, protocol: str = "E1",
):
    time_s = np.arange(0.0, end_s + 0.125, 0.125)
    temperatures = np.where(time_s >= rebound_at_s, 20.350, 20.0)
    return rmax_blackman.evaluate_rmax_blackman_v2(
        time_s, temperatures, t_eval_start_s=left_s, t_eval_end_s=right_s, protocol=protocol,
    )


@pytest.mark.parametrize(("left", "right", "missing"), [(3.375, 26.720, "right"), (3.280, 26.625, "left")])
def test_blackman_e1_checks_real_buffers(left: float, right: float, missing: str) -> None:
    result = _blackman(30.0, left, right)
    assert result["verdict"] == result["verdict_full"] == "UNRESOLVED"
    assert result["full_unqualified_reason"] == "eval_window_endpoint_buffer_lt_3p375s"
    assert not result["eval_endpoint_audit"][f"{missing}_buffer_ok"]
    assert result["eval_endpoint_audit"][f"{missing}_buffer_s"] == pytest.approx(3.280)


def test_blackman_e1_accounts_for_a_gap_straddling_buffer_edge() -> None:
    times = np.r_[0.0, np.arange(0.255, 31.0, 0.125)]
    result = rmax_blackman.evaluate_rmax_blackman_v2(
        times, np.full_like(times, 3.2), t_eval_start_s=3.376, t_eval_end_s=26.720,
    )
    assert result["max_qualified_support_gap_s"] == pytest.approx(0.255)
    assert result["full_unqualified_reason"] == "gap_exceeds_qualified_limit"
    assert result["verdict_full"] == "UNRESOLVED"


def test_blackman_e1_endpoint_and_gm_band() -> None:
    assert rmax_blackman.DEFAULT_F_BAND_HZ == (0.95, 1.35)
    assert rmax_blackman.DEFAULT_HARMONICS == (1, 2, 3)
    result = _blackman(31.0, 3.375, 26.720)
    assert result["last_center_s"] == 26.720
    assert result["eval_endpoint_audit"]["explicit_right_endpoint_evaluated"]
    assert result["eval_endpoint_audit"]["right_floor_gap_s"] == pytest.approx(0.095)
    assert result["verdict"] == result["verdict_full"] == "PASS"
    assert result["harmonic_bound_meta"]["b_max_all_mk"] == pytest.approx(0.0156, abs=0.0003)
    floored = _blackman(31.0, 3.375, 26.625, rebound_at_s=26.875)
    assert floored["verdict_full"] == "UNRESOLVED"
    rebound = _blackman(31.0, 3.375, 26.720, rebound_at_s=26.875)
    assert rebound["last_center_s"] == 26.720
    assert rebound["verdict"] == rebound["verdict_full"] == "FAIL"


def test_blackman_e2_reports_interior_without_promoting_full() -> None:
    result = _blackman(30.0, 0.0, 30.0, protocol="E2")
    assert result["verdict"] == result["verdict_full"] == "UNRESOLVED"
    assert result["rmax_full_status"] == "UNRESOLVED"
    assert result["verdict_interior"] == "PASS"
    assert result["full_qualified"] is False
    assert result["n_centers_interior"] > 0
    low_rate_t = np.arange(31.0)
    low_rate = rmax_blackman.evaluate_rmax_blackman_v2(
        low_rate_t, np.full_like(low_rate_t, 20.0), t_eval_start_s=3.375, t_eval_end_s=26.720,
    )
    assert low_rate["verdict"] == low_rate["verdict_full"] == "UNRESOLVED"


def test_blackman_e2_preserves_certified_interior_failure() -> None:
    # Independent oracle case 6: 350 mK rebound at 17 s with no buffers.
    times = np.arange(0.0, 30.125, 0.125)
    temperatures = 4.2 + 0.350 * (times >= 17.0)
    result = rmax_blackman.evaluate_rmax_blackman_v2(times, temperatures, protocol="E2")
    assert result["verdict"] == result["verdict_interior"] == result["verdict_full"] == "FAIL"
    assert result["rmax_full_status"] == "FAIL"
    assert result["interior_qualified"] is True
    assert result["full_qualified"] is False
    assert result["full_unqualified_reason"] == "e2_interior_only"


@pytest.mark.parametrize("override", [
    {"tol_k": 0.30}, {"q_k": 0.0}, {"f_band_hz": (0.95, 1.25)},
    {"a_gm_sum_k": 0.0}, {"correct_irregular": "never"},
])
def test_blackman_custom_operator_parameters_cannot_publish_a_pass(override) -> None:
    times = np.arange(0.0, 31.0, 0.125)
    result = rmax_blackman.evaluate_rmax_blackman_v2(
        times, np.full_like(times, 20.0), t_eval_start_s=3.375, t_eval_end_s=26.720, **override,
    )
    assert result["verdict"] == result["verdict_full"] == "UNRESOLVED"
    assert result["reason"] == "operator_parameters_outside_calibrated_passport"


@pytest.mark.parametrize(("panel", "seed"), [
    ("panel-b", 810000), ("panel-c-v2", 820000), ("panel-d-v2", 20261001),
    ("open", 810000), ("open", 820000), ("open", 830000), ("open", 20261001),
    ("c2", 1001),
])
def test_dispatcher_locks_panel_selection_and_seed_namespaces(panel: str, seed: int) -> None:
    # This calls only the lock. No jobs are constructed for these requests.
    with pytest.raises(dispatcher.ConfirmationLockError):
        dispatcher.enforce_confirmation_lock(panel=panel, planned_seeds=(seed,))
    if panel == "c2":
        with pytest.raises(dispatcher.ConfirmationLockError):
            dispatcher.enforce_confirmation_lock(panel="open", planned_seeds=(1001,), scenario_id="C2")


@pytest.mark.parametrize("field", ["panel", "scenario_id", "stage_review_receipt_sha256"])
@pytest.mark.parametrize("value", [True, False, b"open"])
def test_dispatcher_rejects_nonstring_lock_arguments(field: str, value: bool | bytes) -> None:
    arguments = {"panel": "open", field: value}
    with pytest.raises(dispatcher.ConfirmationLockError, match=field):
        dispatcher.enforce_confirmation_lock(planned_seeds=(1001,), **arguments)


@pytest.mark.parametrize("with_fake_signature", [False, True])
def test_dispatcher_sha_of_self_declared_approval_does_not_unlock(tmp_path: Path, with_fake_signature: bool) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"stage_review": 4, "verdict": "PASS", "signed": True}), encoding="utf-8")
    digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
    signature = None
    if with_fake_signature:
        signature = tmp_path / "receipt.sig"
        signature.write_text("self-declared signature", encoding="utf-8")
    with pytest.raises(dispatcher.ConfirmationLockError):
        dispatcher.enforce_confirmation_lock(
            panel="panel-b", planned_seeds=(810000,), unlock_confirmation_panels=True,
            stage_review_receipt=receipt, stage_review_receipt_sha256=digest,
            stage_review_signature=signature, qualification_request={},
        )


def test_dispatcher_open_cli_runs_only_open_synthetic_telemetry(capsys) -> None:
    assert dispatcher.main(["--panel", "open", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["panel"] == "open" and plan["dry_run"]
    assert plan["seeds"] == [1001]
    assert plan["horizon_s"] == 7200.0
    assert dispatcher.main(["--panel", "open", "--horizon-s", "2"]) == 0
    run, = json.loads(capsys.readouterr().out)["runs"]
    assert (run["seed"], run["origin"], run["run_complete"]) == (1001, "test_only", False)
    assert run["resources_vs_first_arm"]["status"] == "UNDEFINED"
    assert run["rmax"]["verdict_full"].upper() == "UNRESOLVED"


@pytest.mark.parametrize(("energy", "elapsed", "reference_energy", "status"), [
    (98.0, 102.0, 100.0, "MATCHED_RESOURCES"),
    (110.0, 98.0, 100.0, "NEAR_BUDGET_UNMATCHED"),
    (111.0, 100.0, 100.0, "RESOURCE_UNMATCHED"),
    (100.0, 103.0, 100.0, "RESOURCE_UNMATCHED"),
    (100.0, 100.0, 0.0, "UNDEFINED"),
    (100.0, math.nan, 100.0, "UNDEFINED"),
])
def test_dispatcher_classifies_resources(energy: float, elapsed: float, reference_energy: float, status: str) -> None:
    result = dispatcher.classify_resources(energy, elapsed, reference_energy, 100.0)
    assert result["status"] == status
    if status != "UNDEFINED":
        assert result["r_E"] == energy / reference_energy
        assert result["r_t"] == elapsed / 100.0


def test_dispatcher_scores_four_log_temperature_bands_at_first_crossing() -> None:
    temperatures = np.array([300.0, 80.0, 120.0, 20.0, 6.0, 4.5, 6.0, 4.5])
    ref = np.ones(temperatures.size)
    estimate = np.array([1.05, 1.05, 2.0, 1.05, 1.05, 1.05, 8.0, 9.0])
    scored = dispatcher.evaluate_temperature_bands(temperatures, estimate, ref)
    assert tuple(scored) == ("3_6K", "6_20K", "20_80K", "80_280K")
    assert scored["3_6K"]["unsupported_cold_continuation_k"] == [3.0, 4.5]
    for band in scored.values():
        grid = dispatcher.log_temperature_grid(*band["support_k"])
        assert grid.size == band["n_points"] == 2049
        np.testing.assert_allclose(np.diff(np.log(grid)), np.log(grid[-1] / grid[0]) / 2048, rtol=0, atol=2e-15)
        assert band["status"] == "SCORED"
    assert scored["80_280K"]["e_inf_w"] == pytest.approx(0.05)
    assert scored["3_6K"]["e_2_w"] == pytest.approx(0.05)
    assert scored["20_80K"]["e_inf_w"] > 0.05


def test_dispatcher_reports_localized_feature_loss() -> None:
    response = dispatcher.check_localized_feature_response(B2A_NAT17_MID_T_GRID_K)
    assert response["center_k"] == 137.0
    assert response["fwhm_k"] == 5.0
    assert response["retained_peak"] == pytest.approx(0.2190851, abs=1e-6)
    assert response["response_at_center"] == pytest.approx(0.2189675, abs=1e-6)
