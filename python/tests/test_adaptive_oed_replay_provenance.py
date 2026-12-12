"""Regression suite for Mini-PR B: fail-closed grid/basis/noise/terminal-MAP provenance replay."""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.contracts import (
    ObservationLedger,
    PlantConfig,
)
from formal.adaptive_oed.evaluator import (
    DEFAULT_BASIS_KIND,
    compute_provenance_digests,
    evaluate_belief_against_truth,
    evaluate_release_against_truth,
    verify_belief_provenance,
    verify_release_by_replay,
)
from formal.adaptive_oed.inference import (
    NoiseModelConfig,
    SequentialBayesianEstimator,
    build_prior_from_assembly,
)
from formal.adaptive_oed.plant import (
    CoupledCryoPlant,
    make_benchmark_scenarios,
)

GRID_17_K: tuple[float, ...] = (
    4.5,
    5.2,
    6.0,
    7.0,
    8.0,
    10.0,
    12.0,
    14.0,
    17.0,
    20.0,
    30.0,
    45.0,
    70.0,
    110.0,
    170.0,
    240.0,
    280.0,
)


def _record_short_nominal_trace(n_ticks: int = 200) -> dict[str, Any]:
    """Generate one deterministic short open-dev trace (`dev_01_nominal`, seed=1001)."""
    sc = {s.scenario_id: s for s in make_benchmark_scenarios()}["dev_01_nominal"]
    cfg = PlantConfig(dt_control_s=0.2, max_horizon_s=float(n_ticks) * 0.2, target_sd_w=0.25)
    plant = CoupledCryoPlant(sc, cfg)
    st = plant.state()
    ledger = ObservationLedger()
    applied_powers: list[tuple[float, float]] = []
    tick_stream: list[tuple[Any, list[Any]]] = []
    for k in range(n_ticks):
        evs = ledger.ingest(plant.observe(), st.now_s)
        applied_powers.append((float(st.now_s), float(st.last_applied_power_w)))
        tick_stream.append((st, list(evs)))
        p_cmd = min(6.0, 0.2 * k) if k >= 20 else 0.0
        st = plant.advance(p_cmd, dt_s=cfg.dt_control_s)
    return {
        "scenario": sc,
        "config": cfg,
        "truth": plant.truth_for_evaluator(),
        "ledger": ledger,
        "applied_powers": applied_powers,
        "tick_stream": tick_stream,
        "t_final_s": float(tick_stream[-1][0].now_s),
    }


def _run_estimator(
    trace: dict[str, Any],
    *,
    t_grid_k: tuple[float, ...] | None = None,
    noise: NoiseModelConfig | None = None,
    reorder_hold_s: float = 0.0,
    online_grid_profile: str | None = None,
) -> SequentialBayesianEstimator:
    cfg: PlantConfig = trace["config"]
    est_kwargs: dict[str, Any] = {
        "reorder_hold_s": float(reorder_hold_s),
    }
    if t_grid_k is not None:
        est_kwargs["prior"] = build_prior_from_assembly(cfg.assembly_prior, t_grid_k=t_grid_k)
    if noise is not None:
        est_kwargs["noise"] = noise
    if online_grid_profile is not None:
        est_kwargs["online_grid_profile"] = online_grid_profile
    est = SequentialBayesianEstimator(cfg, **est_kwargs)
    ld = ObservationLedger()
    for st_k, evs_k in trace["tick_stream"]:
        est.update(st_k, ld.ingest(evs_k, st_k.now_s), ld)
    return est


@pytest.fixture(scope="module")
def short_trace() -> dict[str, Any]:
    return _record_short_nominal_trace(n_ticks=200)


def test_2a_valid_17_knot_grid_binds_frozen_expected_grid_and_fails_closed_without_it(
    short_trace: dict[str, Any],
) -> None:
    """Valid 17-knot release passes ONLY when `expected_t_grid_k=GRID_17_K` is explicitly bound."""
    est17 = _run_estimator(short_trace, t_grid_k=GRID_17_K)
    snap17 = est17.snapshot()

    # Without expected_t_grid_k (defaults to 13-knot DEFAULT_T_GRID_K) -> MUST fail closed
    rep_default = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap17,
    )
    assert rep_default["passed"] is False
    assert "shape_mismatch" in rep_default["reasons"]
    assert "t_grid_k_shape_mismatch" in rep_default["reasons"]
    assert rep_default["t_grid_k_match"] is False

    # With frozen expected_t_grid_k=GRID_17_K -> exact parity PASS
    rep_17 = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap17,
        expected_t_grid_k=GRID_17_K,
    )
    assert rep_17["passed"] is True
    assert rep_17["t_grid_k_match"] is True
    assert rep_17["max_t_grid_diff_k"] == pytest.approx(0.0, abs=1e-12)
    assert rep_17["max_mean_diff_w"] == pytest.approx(0.0, abs=1e-12)
    assert rep_17["basis_kind"] == DEFAULT_BASIS_KIND
    assert rep_17["basis_kind_match"] is True
    assert rep_17["unique_conversions_match"] is True
    assert rep_17["background_match"] is True

    # Alias wrapper verify_belief_provenance forwards expected_t_grid_k identically
    rep_alias = verify_belief_provenance(
        snap17,
        short_trace["ledger"],
        short_trace["config"],
        applied_powers=short_trace["applied_powers"],
        expected_t_grid_k=GRID_17_K,
    )
    assert rep_alias["passed"] is True

    # End-to-end evaluate_release_against_truth forwards expected_t_grid_k
    out17 = evaluate_release_against_truth(
        scenario=short_trace["scenario"],
        config=short_trace["config"],
        method="test_17knot",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=short_trace["t_final_s"],
        belief=snap17,
        truth=short_trace["truth"],
        ledger=short_trace["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=short_trace["applied_powers"],
        expected_t_grid_k=GRID_17_K,
    )
    assert out17.extra["provenance_replay"]["passed"] is True
    assert "provenance_replay_mismatch" not in out17.extra.get("certification_failures", [])

    # Invalid expected_t_grid_k raises ValueError fail-closed
    for bad_grid in (
        (4.5,),
        (4.5, 4.5, 10.0),
        (10.0, 5.0, 20.0),
        (-1.0, 10.0, 20.0),
        (4.5, float("nan"), 20.0),
        (True, 10.0, 20.0),
    ):
        with pytest.raises(ValueError, match="invalid_expected_t_grid_k"):
            verify_release_by_replay(
                short_trace["ledger"],
                short_trace["applied_powers"],
                short_trace["config"],
                snap17,
                expected_t_grid_k=bad_grid,
            )


def test_2b_forged_knot_coordinate_nan_nonmonotonic_and_digest_binding(
    short_trace: dict[str, Any],
) -> None:
    """Mutating knot 110->115 K, NaN, or non-monotonic grid fails replay AND changes SHA-256."""
    est13 = _run_estimator(short_trace)
    snap13 = est13.snapshot()
    dig_orig = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=short_trace["config"],
        belief=snap13,
    )

    # 1. Forged coordinate 110.0 -> 115.0 K with identical q2_mean_w / q2_sd_w
    grid_forged = tuple(115.0 if abs(x - 110.0) < 1e-9 else x for x in snap13.t_grid_k)
    snap_forged = replace(snap13, t_grid_k=grid_forged)
    rep_forged = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap_forged,
    )
    assert rep_forged["passed"] is False
    assert rep_forged["t_grid_k_match"] is False
    assert rep_forged["max_t_grid_diff_k"] == pytest.approx(5.0, abs=1e-9)
    assert any("t_grid_k_mismatch_vs_replay" in r for r in rep_forged["reasons"])

    dig_forged = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=short_trace["config"],
        belief=snap_forged,
    )
    assert dig_forged["provenance_digest"] != dig_orig["provenance_digest"]

    # 2. NaN, non-monotonic, negative, and wrong-length t_grid_k all fail closed and stay JSON-safe
    bad_variants = [
        tuple(float("nan") if abs(x - 110.0) < 1e-9 else x for x in snap13.t_grid_k),
        tuple(50.0 if abs(x - 110.0) < 1e-9 else x for x in snap13.t_grid_k),
        tuple(-5.0 if i == 0 else x for i, x in enumerate(snap13.t_grid_k)),
    ]
    for bad_grid in bad_variants:
        rep_bad = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap13, t_grid_k=bad_grid),
        )
        assert rep_bad["passed"] is False
        assert rep_bad["t_grid_k_match"] is False
        assert "nonfinite_or_nonmonotonic_t_grid_k" in rep_bad["reasons"]
        json.dumps(rep_bad, allow_nan=False)

    # Wrong length t_grid_k even when q2_mean_w has 13 elements
    rep_len = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        replace(snap13, t_grid_k=(*snap13.t_grid_k, 300.0)),
    )
    assert rep_len["passed"] is False
    assert "t_grid_k_shape_mismatch" in rep_len["reasons"]


def test_2c_custom_noise_config_forwarded_through_release_and_belief_evaluators(
    short_trace: dict[str, Any],
) -> None:
    """Custom `NoiseModelConfig` is forwarded into replay verification and hashed into digests."""
    cfg = short_trace["config"]
    nm_custom = NoiseModelConfig(
        target_window_span_k=cfg.target_resolution_k,
        corr_residual_w=0.0,
        gm_ripple_k=0.0,
        ss304_fixture_kg=0.0856,
    )
    est_nm = _run_estimator(short_trace, noise=nm_custom)
    snap_nm = est_nm.snapshot()

    # Forwarded through evaluate_release_against_truth -> PASS
    out_ok = evaluate_release_against_truth(
        scenario=short_trace["scenario"],
        config=cfg,
        method="custom_noise_ok",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=short_trace["t_final_s"],
        belief=snap_nm,
        truth=short_trace["truth"],
        ledger=short_trace["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=short_trace["applied_powers"],
        noise_config=nm_custom,
    )
    assert out_ok.extra["provenance_replay"]["passed"] is True
    assert "provenance_replay_mismatch" not in out_ok.extra.get("certification_failures", [])

    # Omitted noise_config -> mismatched against default NoiseModelConfig -> FAIL closed
    out_mismatch = evaluate_release_against_truth(
        scenario=short_trace["scenario"],
        config=cfg,
        method="custom_noise_missing",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=short_trace["t_final_s"],
        belief=snap_nm,
        truth=short_trace["truth"],
        ledger=short_trace["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=short_trace["applied_powers"],
    )
    assert out_mismatch.extra["provenance_replay"]["passed"] is False
    assert "provenance_replay_mismatch" in out_mismatch.extra["certification_failures"]

    # evaluate_belief_against_truth(require_provenance_replay=True) also forwards noise_config + grid
    est_17_nm = _run_estimator(short_trace, t_grid_k=GRID_17_K, noise=nm_custom)
    out_b = evaluate_belief_against_truth(
        scenario=short_trace["scenario"],
        config=cfg,
        method="belief_replay_forward",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=short_trace["t_final_s"],
        belief=est_17_nm.snapshot(),
        truth=short_trace["truth"],
        ledger=short_trace["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        require_provenance_replay=True,
        applied_powers=short_trace["applied_powers"],
        noise_config=nm_custom,
        expected_t_grid_k=GRID_17_K,
    )
    assert out_b.extra["provenance_replay"]["passed"] is True
    assert "provenance_replay_mismatch" not in out_b.extra.get("certification_failures", [])

    # Canonical noise_digest: None == explicit default NoiseModelConfig, custom differs
    dig_none = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=cfg,
        belief=snap_nm,
    )
    dig_explicit_default = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=cfg,
        belief=snap_nm,
        noise_config=NoiseModelConfig(target_window_span_k=cfg.target_resolution_k),
    )
    dig_custom = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=cfg,
        belief=snap_nm,
        noise_config=nm_custom,
    )
    assert dig_none["noise_digest"] == dig_explicit_default["noise_digest"]
    assert dig_none["provenance_digest"] == dig_explicit_default["provenance_digest"]
    assert dig_custom["noise_digest"] != dig_none["noise_digest"]
    assert dig_custom["provenance_digest"] != dig_none["provenance_digest"]


def test_2d_terminal_relinearize_retrospective_map_mutual_exclusion_and_a8a_params(
    short_trace: dict[str, Any],
) -> None:
    """Terminal `relinearize()` and `retrospective_map(grid_profile='freeze')` verify cleanly."""
    est = _run_estimator(short_trace)
    t_final = short_trace["t_final_s"]

    snap_relin = copy.deepcopy(est).relinearize(now_s=t_final)
    snap_retro = est.retrospective_map(now_s=t_final, grid_profile="freeze").snapshot

    # 1. Terminal relinearize: passes with terminal_relinearize=True, fails under online_snapshot
    rep_relin_ok = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap_relin,
        terminal_relinearize=True,
    )
    assert rep_relin_ok["passed"] is True
    assert rep_relin_ok["release_mode"] == "terminal_relinearize"
    assert rep_relin_ok["max_mean_diff_w"] == pytest.approx(0.0, abs=1e-12)

    rep_relin_wrong_mode = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap_relin,
    )
    assert rep_relin_wrong_mode["passed"] is False

    # 2. Retrospective MAP (grid_profile='freeze'): passes via verify & evaluate_release_against_truth
    rep_retro_ok = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap_retro,
        retrospective_grid_profile="freeze",
    )
    assert rep_retro_ok["passed"] is True
    assert rep_retro_ok["release_mode"] == "retrospective_map:freeze"
    assert rep_retro_ok["max_mean_diff_w"] == pytest.approx(0.0, abs=1e-12)

    out_retro = evaluate_release_against_truth(
        scenario=short_trace["scenario"],
        config=short_trace["config"],
        method="retro_freeze_ok",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=t_final,
        belief=snap_retro,
        truth=short_trace["truth"],
        ledger=short_trace["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=short_trace["applied_powers"],
        retrospective_grid_profile="freeze",
    )
    assert out_retro.extra["provenance_replay"]["passed"] is True
    assert "provenance_replay_mismatch" not in out_retro.extra.get("certification_failures", [])

    # 3. Mutually exclusive modes & invalid grid profiles fail closed with ValueError
    with pytest.raises(ValueError, match="mutually exclusive"):
        verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            snap_retro,
            terminal_relinearize=True,
            retrospective_grid_profile="freeze",
        )
    with pytest.raises(ValueError, match="invalid_retrospective_grid_profile"):
        verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            snap_retro,
            retrospective_grid_profile="froze",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="invalid_online_grid_profile"):
        verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            snap_relin,
            online_grid_profile="bad_profile",  # type: ignore[arg-type]
        )

    # 4. Digest distinguishes release_mode
    dig_online = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=short_trace["config"],
        belief=snap_retro,
        release_mode="online_snapshot",
    )
    dig_freeze = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=short_trace["config"],
        belief=snap_retro,
        release_mode="retrospective_map:freeze",
    )
    assert dig_online["provenance_digest"] != dig_freeze["provenance_digest"]

    # 5. A8a reorder_hold_s & online_grid_profile replay parity
    est_hold = _run_estimator(short_trace, reorder_hold_s=1.25, online_grid_profile="online")
    rep_hold = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        est_hold.snapshot(),
        reorder_hold_s=1.25,
        online_grid_profile="online",
    )
    assert rep_hold["passed"] is True


def test_2e_forged_background_unique_conversions_and_basis_kind_rejected(
    short_trace: dict[str, Any],
) -> None:
    """Tampering with `background_mean_w/sd`, `unique_conversions`, or `basis_kind` fails closed."""
    est = _run_estimator(short_trace)
    snap = est.snapshot()
    dig_orig = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=short_trace["config"],
        belief=snap,
    )

    # 1. Forged background_mean_w (+0.50 W)
    snap_bg_mean = replace(snap, background_mean_w=float(snap.background_mean_w) + 0.50)
    rep_bg_mean = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap_bg_mean,
    )
    assert rep_bg_mean["passed"] is False
    assert rep_bg_mean["background_match"] is False
    assert any("background_mean_diverges_from_replay" in r for r in rep_bg_mean["reasons"])
    assert (
        compute_provenance_digests(
            ledger=short_trace["ledger"],
            applied_powers=short_trace["applied_powers"],
            config=short_trace["config"],
            belief=snap_bg_mean,
        )["provenance_digest"]
        != dig_orig["provenance_digest"]
    )

    # 2. Forged background_sd_w (understated, inflated, nonfinite)
    for bad_sd, expected_tag in (
        (0.5 * float(snap.background_sd_w), "background_sd_understated_vs_replay"),
        (1.5 * float(snap.background_sd_w), "background_sd_inflated_vs_replay"),
        (float("nan"), "nonfinite_or_nonpositive_claimed_background"),
    ):
        rep_bg_sd = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap, background_sd_w=bad_sd),
        )
        assert rep_bg_sd["passed"] is False
        assert rep_bg_sd["background_match"] is False
        assert any(expected_tag in r for r in rep_bg_sd["reasons"])
        json.dumps(rep_bg_sd, allow_nan=False)

    # 3. Forged unique_conversions (+9999)
    rep_conv = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        replace(snap, unique_conversions=int(snap.unique_conversions) + 9999),
    )
    assert rep_conv["passed"] is False
    assert rep_conv["unique_conversions_match"] is False
    assert any("unique_conversions_mismatch_vs_replay" in r for r in rep_conv["reasons"])

    # 4. Forged claimed_basis_kind & digest binding
    rep_basis = verify_release_by_replay(
        short_trace["ledger"],
        short_trace["applied_powers"],
        short_trace["config"],
        snap,
        claimed_basis_kind="piecewise_linear_t",
    )
    assert rep_basis["passed"] is False
    assert rep_basis["basis_kind_match"] is False
    assert any("basis_kind_mismatch_vs_replay" in r for r in rep_basis["reasons"])
    assert (
        compute_provenance_digests(
            ledger=short_trace["ledger"],
            applied_powers=short_trace["applied_powers"],
            config=short_trace["config"],
            belief=snap,
            basis_kind="piecewise_linear_t",
        )["provenance_digest"]
        != dig_orig["provenance_digest"]
    )

    # 5. Unsupported expected_basis_kind raises ValueError fail-closed
    with pytest.raises(ValueError, match="unsupported_expected_basis_kind"):
        verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            snap,
            expected_basis_kind="piecewise_linear_t",
        )


def test_p1_1_strict_numeric_type_rejection_without_type_error(
    short_trace: dict[str, Any],
) -> None:
    """Bool/str/float/None tampering in scalar and array fields returns structured `passed=False`."""
    est = _run_estimator(short_trace)
    snap = est.snapshot()

    # 1. unique_conversions: reject bool, float, None, str without TypeError
    for bad_uc in (False, True, 540.5, None, "540"):
        rep = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap, unique_conversions=bad_uc),  # type: ignore[arg-type]
        )
        assert rep["passed"] is False
        assert rep["unique_conversions_match"] is False
        assert any("invalid_unique_conversions_type" in r for r in rep["reasons"])
        json.dumps(rep, allow_nan=False)

    # 2. background_mean_w / background_sd_w: reject bool, None, str without TypeError
    for bad_bg in (False, True, None, "0.1"):
        rep_m = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap, background_mean_w=bad_bg),  # type: ignore[arg-type]
        )
        assert rep_m["passed"] is False
        assert rep_m["background_match"] is False
        assert "nonfinite_or_nonpositive_claimed_background" in rep_m["reasons"]
        json.dumps(rep_m, allow_nan=False)

        rep_s = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap, background_sd_w=bad_bg),  # type: ignore[arg-type]
        )
        assert rep_s["passed"] is False
        assert rep_s["background_match"] is False
        assert "nonfinite_or_nonpositive_claimed_background" in rep_s["reasons"]
        json.dumps(rep_s, allow_nan=False)

    # 3. t_grid_k with str, bool, None -> structured nonfinite_or_nonmonotonic_t_grid_k
    for bad_elem in ("4.5", False, None):
        bad_grid = (bad_elem, *snap.t_grid_k[1:])
        rep_g = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap, t_grid_k=bad_grid),  # type: ignore[arg-type]
        )
        assert rep_g["passed"] is False
        assert rep_g["t_grid_k_match"] is False
        assert "nonfinite_or_nonmonotonic_t_grid_k" in rep_g["reasons"]
        json.dumps(rep_g, allow_nan=False)

    # 4. q2_mean_w / q2_sd_w with str, bool, None -> structured nonfinite_or_nonpositive_claimed_belief
    for bad_elem in ("1.0", False, None):
        rep_qm = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap, q2_mean_w=(bad_elem, *snap.q2_mean_w[1:])),  # type: ignore[arg-type]
        )
        assert rep_qm["passed"] is False
        assert "nonfinite_or_nonpositive_claimed_belief" in rep_qm["reasons"]
        json.dumps(rep_qm, allow_nan=False)

        rep_qs = verify_release_by_replay(
            short_trace["ledger"],
            short_trace["applied_powers"],
            short_trace["config"],
            replace(snap, q2_sd_w=(bad_elem, *snap.q2_sd_w[1:])),  # type: ignore[arg-type]
        )
        assert rep_qs["passed"] is False
        assert "nonfinite_or_nonpositive_claimed_belief" in rep_qs["reasons"]
        json.dumps(rep_qs, allow_nan=False)


def test_p1_2_evaluate_release_and_belief_fail_closed_on_malformed_t_grid_k(
    short_trace: dict[str, Any],
) -> None:
    """Empty, 1-knot, non-monotonic, bool, and str `t_grid_k` fail closed without `ValueError`."""
    est = _run_estimator(short_trace)
    snap = est.snapshot()
    non_mono = tuple(50.0 if abs(x - 110.0) < 1e-9 else x for x in snap.t_grid_k)
    bool_grid = (True, *snap.t_grid_k[1:])
    str_grid = ("4.5", *snap.t_grid_k[1:])

    malformed_beliefs = [
        replace(snap, t_grid_k=(), q2_mean_w=(), q2_sd_w=(), visited_mask=()),
        replace(
            snap,
            t_grid_k=(4.5,),
            q2_mean_w=(snap.q2_mean_w[0],),
            q2_sd_w=(snap.q2_sd_w[0],),
            visited_mask=(True,),
        ),
        replace(snap, t_grid_k=non_mono),
        replace(snap, t_grid_k=bool_grid),  # type: ignore[arg-type]
        replace(snap, t_grid_k=str_grid),  # type: ignore[arg-type]
    ]

    for bad_belief in malformed_beliefs:
        out_rel = evaluate_release_against_truth(
            scenario=short_trace["scenario"],
            config=short_trace["config"],
            method="malformed_grid_release",
            stopping_status="target_reached",
            stopping_reason="test",
            total_time_s=short_trace["t_final_s"],
            belief=bad_belief,
            truth=short_trace["truth"],
            ledger=short_trace["ledger"],
            latencies_ms=[1.0],
            deadline_miss_count=0,
            fallback_count=0,
            wall_time_s=0.1,
            applied_powers=short_trace["applied_powers"],
        )
        assert out_rel.succeeded is False
        assert out_rel.extra["provenance_replay"]["passed"] is False
        assert "nonfinite_or_invalid_belief" in out_rel.extra["certification_failures"]
        assert "provenance_replay_mismatch" in out_rel.extra["certification_failures"]

        out_bel = evaluate_belief_against_truth(
            scenario=short_trace["scenario"],
            config=short_trace["config"],
            method="malformed_grid_belief",
            stopping_status="target_reached",
            stopping_reason="test",
            total_time_s=short_trace["t_final_s"],
            belief=bad_belief,
            truth=short_trace["truth"],
            ledger=short_trace["ledger"],
            latencies_ms=[1.0],
            deadline_miss_count=0,
            fallback_count=0,
            wall_time_s=0.1,
            applied_powers=short_trace["applied_powers"],
        )
        assert out_bel.succeeded is False
        assert "nonfinite_or_invalid_belief" in out_bel.extra["certification_failures"]


def test_p2_1_compute_provenance_digests_binds_window_options(
    short_trace: dict[str, Any],
) -> None:
    """Window/sealing options (`online_grid_profile`, `reorder_hold_s`, `edge_period_s`, `symmetric_tf_edge`) change SHA-256."""
    est = _run_estimator(short_trace)
    snap = est.snapshot()
    cfg = short_trace["config"]

    dig_default = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=cfg,
        belief=snap,
    )
    dig_explicit_online = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=cfg,
        belief=snap,
        online_grid_profile="online",
    )
    assert dig_default["provenance_digest"] == dig_explicit_online["provenance_digest"]

    for label, kwargs in (
        ("reorder_hold_s", {"reorder_hold_s": 1.0}),
        ("online_grid_profile", {"online_grid_profile": "freeze"}),
        ("edge_period_s", {"edge_period_s": 0.5}),
        ("symmetric_tf_edge", {"symmetric_tf_edge": False}),
    ):
        dig_var = compute_provenance_digests(
            ledger=short_trace["ledger"],
            applied_powers=short_trace["applied_powers"],
            config=cfg,
            belief=snap,
            **kwargs,
        )
        assert dig_var["provenance_digest"] != dig_default["provenance_digest"], label

    # evaluate_release_against_truth forwards window options into provenance_digests
    est_hold = _run_estimator(short_trace, reorder_hold_s=1.0, online_grid_profile="freeze")
    snap_hold = est_hold.snapshot()
    out_hold = evaluate_release_against_truth(
        scenario=short_trace["scenario"],
        config=cfg,
        method="hold_digest_check",
        stopping_status="target_reached",
        stopping_reason="test",
        total_time_s=short_trace["t_final_s"],
        belief=snap_hold,
        truth=short_trace["truth"],
        ledger=short_trace["ledger"],
        latencies_ms=[1.0],
        deadline_miss_count=0,
        fallback_count=0,
        wall_time_s=0.1,
        applied_powers=short_trace["applied_powers"],
        reorder_hold_s=1.0,
        online_grid_profile="freeze",
    )
    expected_dig = compute_provenance_digests(
        ledger=short_trace["ledger"],
        applied_powers=short_trace["applied_powers"],
        config=cfg,
        belief=snap_hold,
        reorder_hold_s=1.0,
        online_grid_profile="freeze",
    )
    assert out_hold.extra["provenance_replay"]["passed"] is True
    assert out_hold.extra["provenance_digests"]["provenance_digest"] == expected_dig["provenance_digest"]

