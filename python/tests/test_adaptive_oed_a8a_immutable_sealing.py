"""Regression tests for Wave B PR A8a:
- Immutable sample-time sealing boundaries & dual T2/Tf vs aux barrier (P2-2)
- Bounded reorder_hold_s across gap healing (P1-3) and idle ticks (P1-4)
- Zero leakage of exclude_intervals & unknown power through Node-0 / OU state (Astra #28 P1-1)
- Per-zone Tf_top/mid/bot edge & gap coverage gating for has_fixture_sensor / has_internal_grad
  (Astra #28 P1-2 + Hardening #1)
- Non-mutating retrospective_map & separated causal idle-tick replay in batch_map_laplace (Astra #28 P1-3)
- Symmetric period-matched 3-zone Tf edge averaging (with weighing SD P1-1 & exclusion slicing P1-2)
- Fail-closed 50 Hz EIG cap lift & dur_eff denominator (P1-5, P2-3)
- MonotonicLatestGoodTracker hardening (P2-1 + Hardening #2 & #3)
- Multi-rate dt=0.2 s (8/4/2 Hz) delayed-packet closed-loop check & 1.67 Hz bit-exact parity.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "python" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from formal.adaptive_oed.contracts import (
    AssemblyPriorSpec,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
)
from formal.adaptive_oed.inference import (
    NoiseModelConfig,
    SequentialBayesianEstimator,
    UnifiedCartridgeState,
    WindowSummary,
    _CausalWindowBuilder,
    _forward_window_channels,
    batch_map_laplace,
    build_prior_from_assembly,
    compute_period_matched_k_edge,
    predict_information_gain,
    solve_map_laplace,
)
from formal.adaptive_oed.plant import CoupledCryoPlant, make_benchmark_scenarios
from formal.adaptive_oed.replay import MonotonicLatestGoodTracker


def _ev(
    ch: str,
    cid: int,
    t_s: float,
    t_av: float,
    val: float,
    *,
    unit: str = "K",
    quality: str = "good",
) -> InputEvent:
    return InputEvent(
        channel=ch,
        conversion_id=cid,
        sample_time_s=t_s,
        available_time_s=t_av,
        aperture_s=0.05 if unit == "K" else 0.02,
        value=val,
        unit=unit,
        quality=quality,
        calibration_id="test",
        source_id="test",
    )


def _state(now_s: float, *, p_w: float = 1.0, t2_k: float = 40.0) -> PlantState:
    return PlantState(
        now_s=now_s,
        last_applied_power_w=p_w,
        power_a_w=0.5 * p_w,
        power_b_w=0.5 * p_w,
        t2_latest_k=t2_k,
        t1_latest_k=70.0,
        tf_top_latest_k=t2_k + 0.6,
        tf_mid_latest_k=t2_k + 0.4,
        tf_bot_latest_k=t2_k + 0.2,
        t_screen_latest_k=82.0,
        heater_temp_est_k=None,
        done=False,
    )


def _build_astra19_burst(
    *,
    t_end: float = 4.0,
    delay_range: tuple[float, float] = (2.0, 2.375),
    delay_avail_s: float = 3.16,
    p_w: float = 2.0,
) -> list[InputEvent]:
    """8 Hz T2 + 4 Hz Tf + 8 Hz P_a/P_b with 4 delayed T2 samples arriving at `delay_avail_s`."""
    evs: list[InputEvent] = []
    cid = 1
    n_t2 = round(t_end / 0.125) + 1
    for i in range(n_t2):
        ts = round(i * 0.125, 6)
        delayed = delay_range[0] - 1e-9 <= ts <= delay_range[1] + 1e-9
        tav = delay_avail_s if delayed else round(ts + 0.02, 6)
        t2_val = 40.0 - 0.05 * ts
        evs.append(_ev("T2", cid, ts, tav, t2_val))
        cid += 1
        evs.append(_ev("P_a", cid, ts, round(ts + 0.01, 6), 0.5 * p_w, unit="W"))
        cid += 1
        evs.append(_ev("P_b", cid, ts, round(ts + 0.01, 6), 0.5 * p_w, unit="W"))
        cid += 1
    n_tf = round(t_end / 0.25) + 1
    for i in range(n_tf):
        ts = round(i * 0.25, 6)
        t2_val = 40.0 - 0.05 * ts
        tav = round(ts + 0.03, 6)
        evs.append(_ev("Tf_top", cid, ts, tav, t2_val + 0.6))
        cid += 1
        evs.append(_ev("Tf_mid", cid, ts, tav, t2_val + 0.4))
        cid += 1
        evs.append(_ev("Tf_bot", cid, ts, tav, t2_val + 0.2))
        cid += 1
        evs.append(_ev("T_screen", cid, ts, tav, 82.0))
        cid += 1
    evs.sort(key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id))
    return evs


def test_a8a_immutable_sealing_and_reorder_hold_astra19() -> None:
    """Astra #19: late T2 burst rejected without mutating sealed buffer when hold=0,
    and cleanly healed with 0 losses when hold=1.25 s (both l_target=3 s and 10 s / max_gap=0.5 s).
    """
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    nm = NoiseModelConfig(min_window_s=2.0, max_gap_s=2.0)
    nm_tight = NoiseModelConfig(min_window_s=2.0, max_gap_s=0.5)

    # 1. hold = 0.0: 4 delayed T2 arrive AFTER window 0 seals at ~3.0 s -> rejected cleanly
    b0 = _CausalWindowBuilder(cfg, nm, reorder_hold_s=0.0)
    evs_short = _build_astra19_burst(t_end=4.0)
    wins0 = []
    for ev in evs_short:
        b0.advance_clock_s(ev.available_time_s)
        b0.ingest_event(ev)
        wins0.extend(b0.try_seal_windows(target_duration_s=3.0))
    assert len(wins0) >= 1
    assert b0.late_after_seal_t2_count == 4
    assert b0.late_sample_order_count >= 4
    assert b0.sealed_boundaries[0].n_t2 == 21
    # Verify strictly non-overlapping raw & effective sealed boundaries
    for w_prev, w_next in zip(b0.sealed_boundaries[:-1], b0.sealed_boundaries[1:]):
        assert w_next.t_raw_start_s >= w_prev.t_raw_end_s - 1e-12
        assert w_next.t_eff_start_s >= w_prev.t_eff_end_s - 1e-12

    # 2. hold = 1.25 s, l_target = 3.0 s: 4 delayed T2 heal gap before sealing -> 0 losses
    b1 = _CausalWindowBuilder(cfg, nm_tight, reorder_hold_s=1.25)
    wins1 = []
    for ev in _build_astra19_burst(t_end=5.0):
        b1.advance_clock_s(ev.available_time_s)
        b1.ingest_event(ev)
        wins1.extend(b1.try_seal_windows(target_duration_s=3.0))
    assert len(wins1) >= 1
    assert b1.late_after_seal_t2_count == 0
    assert b1.sealed_boundaries[0].n_t2 == 25

    # 3. P1-3: hold = 1.25 s, max_gap = 0.5 s, l_target = 10.0 s (nominal):
    # trailing gap check must wait past right edge of gap before advancing cursor!
    b2 = _CausalWindowBuilder(cfg, nm_tight, reorder_hold_s=1.25)
    wins2 = []
    for ev in _build_astra19_burst(t_end=12.0):
        b2.advance_clock_s(ev.available_time_s)
        b2.ingest_event(ev)
        wins2.extend(b2.try_seal_windows(target_duration_s=10.0))
    assert len(wins2) >= 1
    assert b2.late_after_seal_t2_count == 0
    assert b2.sealed_boundaries[0].t_raw_start_s == pytest.approx(0.0, abs=1e-9)
    assert b2.sealed_boundaries[0].t_raw_end_s == pytest.approx(10.0, abs=1e-9)
    assert b2.sealed_boundaries[0].n_t2 == 81


def test_a8a_dual_barrier_preserves_staggered_power_in_tail_margin() -> None:
    """P2-2: T2/Tf_* barrier is t_raw_end while power_*/t1/t_screen barrier is t_eff_end,
    preserving staggered P_a samples inside (t_eff_end, t_raw_end] for the next window.
    """
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    nm = NoiseModelConfig(min_window_s=2.0, max_gap_s=2.0)
    b = _CausalWindowBuilder(
        cfg,
        nm,
        declared_power_channels=("P_a", "P_b"),
        reorder_hold_s=0.0,
    )
    cid = 1
    for i in range(57):  # 0..7.0 s at 8 Hz
        ts = round(i * 0.125, 6)
        b.ingest_event(_ev("T2", cid, ts, ts + 0.01, 40.0 - 0.05 * ts))
        cid += 1
        # Deliver P_a/P_b normally except hold one sample inside (t_eff_end, t_raw_end]
        if abs(ts - 2.875) > 1e-6:
            b.ingest_event(_ev("P_a", cid, ts, ts + 0.01, 1.0, unit="W"))
            cid += 1
        b.ingest_event(_ev("P_b", cid, ts, ts + 0.01, 1.0, unit="W"))
        cid += 1
        if i % 2 == 0:
            for ch, off in (("Tf_top", 0.6), ("Tf_mid", 0.4), ("Tf_bot", 0.2)):
                b.ingest_event(_ev(ch, cid, ts, ts + 0.01, 40.0 - 0.05 * ts + off))
                cid += 1
        if i == 24:  # t = 3.0 s -> seal Window 0
            w0 = b.try_seal_windows(target_duration_s=3.0)
            assert len(w0) == 1
            rec0 = b.sealed_boundaries[0]
            assert rec0.t_eff_end_s < 2.875 < rec0.t_raw_end_s
            # Late T2 & Tf_top inside (t_eff_end, t_raw_end] MUST be rejected (raw barrier)
            b.ingest_event(_ev("T2", 9001, 2.875, 3.1, 39.0))
            b.ingest_event(_ev("Tf_top", 9002, 2.875, 3.1, 39.6))
            # Late P_a at <= t_eff_end MUST be rejected (eff barrier)
            b.ingest_event(_ev("P_a", 9003, rec0.t_eff_end_s, 3.1, 1.0, unit="W"))
            # Staggered P_a inside (t_eff_end, t_raw_end] MUST be accepted for Window 1!
            b.ingest_event(_ev("P_a", 9004, 2.875, 3.1, 1.0, unit="W"))

    assert b.late_after_seal_t2_count == 1
    assert b.late_after_seal_aux_count == 2  # Tf_top@2.875 + P_a@t_eff_end
    w_rest = b.try_seal_windows(target_duration_s=3.0)
    assert len(w_rest) >= 1


def test_a8a_idle_tick_sealing_in_estimator_update() -> None:
    """P1-4: SequentialBayesianEstimator.update advances reorder clock on idle ticks (fresh=[])
    and seals held windows once now_s >= t_b + reorder_hold_s.
    """
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    nm = NoiseModelConfig(min_window_s=2.0, max_gap_s=2.0)
    est = SequentialBayesianEstimator(cfg, noise=nm, target_window_s=3.0, reorder_hold_s=1.25)
    ledger = ObservationLedger()

    evs = _build_astra19_burst(t_end=3.25, delay_range=(99.0, 100.0))
    t_last = max(e.available_time_s for e in evs)
    accepted = ledger.ingest(evs, t_last)
    est.update(_state(t_last), accepted, ledger, target_window_s=3.0)
    assert len(est.windows) == 0  # held by reorder_hold_s = 1.25 s

    # Idle tick at t = 20.0 s (fresh = []) must seal the held window!
    est.update(_state(20.0), [], ledger, target_window_s=3.0)
    assert len(est.windows) == 1
    assert est._builder._reorder_clock_s() == pytest.approx(20.0, abs=1e-9)


def test_a8a_astra28_p1_1_no_exclusion_leakage_via_node0_or_ou() -> None:
    """Astra #28 P1-1: perturbation strictly inside exclude_intervals=(5, 7) (Tf_top +50 K or
    P_a +5 W) MUST produce 0.000 W change in Window 1 [7, 11] q01_bar, break segment_id,
    null gap_profile/gap_power_w, and reset Node-0/OU state in BOTH batch and online modes.
    """
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    nm = NoiseModelConfig(min_window_s=2.0, max_gap_s=5.0)
    prior = build_prior_from_assembly(cfg.assembly_prior)

    def _run_case(tf_spike_k: float, pa_spike_w: float) -> tuple[list, float, SequentialBayesianEstimator]:
        b = _CausalWindowBuilder(
            cfg,
            nm,
            declared_power_channels=("P_a", "P_b"),
            exclude_intervals=[(5.0, 7.0)],
        )
        est = SequentialBayesianEstimator(
            cfg,
            prior=prior,
            noise=nm,
            target_window_s=4.0,
            declared_power_channels=("P_a", "P_b"),
            exclude_intervals=[(5.0, 7.0)],
        )
        ledger = ObservationLedger()
        evs: list[InputEvent] = []
        cid = 1
        for i in range(97):  # 0..12.0 s at 8 Hz
            ts = round(i * 0.125, 6)
            in_excl = 5.0 < ts < 7.0
            t2_v = 40.0 - 0.05 * ts
            evs.append(_ev("T2", cid, ts, ts + 0.01, t2_v))
            cid += 1
            evs.append(
                _ev("P_a", cid, ts, ts + 0.01, 1.0 + (pa_spike_w if in_excl else 0.0), unit="W")
            )
            cid += 1
            evs.append(_ev("P_b", cid, ts, ts + 0.01, 1.0, unit="W"))
            cid += 1
            if i % 2 == 0:
                evs.append(
                    _ev(
                        "Tf_top",
                        cid,
                        ts,
                        ts + 0.01,
                        t2_v + 0.6 + (tf_spike_k if in_excl else 0.0),
                    )
                )
                cid += 1
                evs.append(_ev("Tf_mid", cid, ts, ts + 0.01, t2_v + 0.4))
                cid += 1
                evs.append(_ev("Tf_bot", cid, ts, ts + 0.01, t2_v + 0.2))
                cid += 1
                evs.append(_ev("T_screen", cid, ts, ts + 0.01, 82.0))
                cid += 1

        wins = []
        idx = 0
        evs.sort(key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id))
        while idx < len(evs):
            t_av = evs[idx].available_time_s
            batch = []
            while idx < len(evs) and abs(evs[idx].available_time_s - t_av) <= 1e-12:
                batch.append(evs[idx])
                b.ingest_event(evs[idx])
                idx += 1
            wins.extend(b.try_seal_windows(target_duration_s=4.0))
            acc = ledger.ingest(batch, t_av)
            est.update(_state(t_av, p_w=2.0), acc, ledger, target_window_s=4.0)

        # Evaluate q01_bar of Window 1 with fresh segment reset matching solve_map_laplace
        cart = UnifiedCartridgeState()
        q01_w1 = float("nan")
        prev_sid = None
        for w in wins:
            if prev_sid is not None and w.segment_id != prev_sid:
                cart = UnifiedCartridgeState()
            prev_sid = w.segment_id
            q_box: list[float] = []
            _forward_window_channels(prior.mean, w, prior.n_knots, cart, q01_out=q_box)
            if w.t_start_s >= 7.0:
                q01_w1 = q_box[-1]
                break
        return wins, q01_w1, est

    w_base, q01_base, est_base = _run_case(0.0, 0.0)
    w_tf, q01_tf, est_tf = _run_case(50.0, 0.0)
    w_pa, q01_pa, est_pa = _run_case(0.0, 5.0)

    assert len(w_base) >= 2
    assert w_base[0].segment_id == 0
    assert w_base[1].segment_id == 1
    assert w_base[1].gap_power_w is None
    assert w_base[1].gap_profile is None

    # ZERO leakage in dH_fix, q01_bar, AND online posterior!
    assert abs(w_tf[1].dh_fixture_rate_w - w_base[1].dh_fixture_rate_w) == 0.0
    assert abs(w_pa[1].dh_fixture_rate_w - w_base[1].dh_fixture_rate_w) == 0.0
    assert abs(q01_tf - q01_base) == 0.0
    assert abs(q01_pa - q01_base) == 0.0
    assert float(np.max(np.abs(est_tf.posterior_mean - est_base.posterior_mean))) == 0.0
    assert float(np.max(np.abs(est_pa.posterior_mean - est_base.posterior_mean))) == 0.0

    # Also verify solve_map_laplace produces bit-exact output across perturbations
    r_base = solve_map_laplace(w_base, prior, nm)
    r_tf = solve_map_laplace(w_tf, prior, nm)
    r_pa = solve_map_laplace(w_pa, prior, nm)
    assert float(np.max(np.abs(r_tf.theta_map - r_base.theta_map))) == 0.0
    assert float(np.max(np.abs(r_pa.theta_map - r_base.theta_map))) == 0.0


def test_a8a_astra28_p1_2_stale_and_partial_tf_coverage_gating() -> None:
    """Astra #28 P1-2 + Hardening #1:
    1. When all Tf disappear after 5 s (no exclusions), later window [12.8125, 15.9375]
       MUST have has_fixture_sensor=False, has_internal_grad=False, y_grad_k=0.0, dh_fix != 0.
    2. When Tf_top drops out after 5 s (or before exclusion) while Tf_mid/Tf_bot continue,
       has_internal_grad MUST be False (substituting Tf_mid never declares gradient measured!).
    """
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    nm = NoiseModelConfig(min_window_s=2.0, max_gap_s=15.0)

    # Case 1: ALL Tf vanish after 5.0 s (no exclude_intervals!)
    b_all = _CausalWindowBuilder(cfg, nm)
    cid = 1
    wins_all = []
    for i in range(145):  # 0..18.0 s at 8 Hz (seals Astra #28 [12.8125, 15.9375] window too!)
        ts = round(i * 0.125, 6)
        t2_v = 40.0 - 0.05 * ts
        b_all.ingest_event(_ev("T2", cid, ts, ts + 0.01, t2_v))
        cid += 1
        b_all.ingest_event(_ev("P_a", cid, ts, ts + 0.01, 1.0, unit="W"))
        cid += 1
        b_all.ingest_event(_ev("P_b", cid, ts, ts + 0.01, 1.0, unit="W"))
        cid += 1
        if i % 2 == 0 and ts <= 5.0 + 1e-9:
            b_all.ingest_event(_ev("Tf_top", cid, ts, ts + 0.01, t2_v + 0.6))
            cid += 1
            b_all.ingest_event(_ev("Tf_mid", cid, ts, ts + 0.01, t2_v + 0.4))
            cid += 1
            b_all.ingest_event(_ev("Tf_bot", cid, ts, ts + 0.01, t2_v + 0.2))
            cid += 1
        wins_all.extend(b_all.try_seal_windows(target_duration_s=4.0))

    late_wins = [w for w in wins_all if w.t_start_s >= 10.0]
    assert len(late_wins) >= 1
    for w in late_wins:
        assert w.has_fixture_sensor is False
        assert w.has_internal_grad is False
        assert w.y_grad_k == 0.0
        assert abs(w.dh_fixture_rate_w) > 0.1  # genuine T2-based enthalpy rate, NOT 0.0!

    # Case 2 (Hardening #1): Tf_top exists only in [0, 5] before exclusion (5, 7), while
    # Tf_mid and Tf_bot continue in [7, 12] -> Window after 7 s must have has_internal_grad=False!
    b_part = _CausalWindowBuilder(cfg, nm, exclude_intervals=[(5.0, 7.0)])
    cid = 1
    wins_part = []
    for i in range(97):  # 0..12.0 s at 8 Hz
        ts = round(i * 0.125, 6)
        t2_v = 40.0 - 0.05 * ts
        b_part.ingest_event(_ev("T2", cid, ts, ts + 0.01, t2_v))
        cid += 1
        b_part.ingest_event(_ev("P_a", cid, ts, ts + 0.01, 1.0, unit="W"))
        cid += 1
        b_part.ingest_event(_ev("P_b", cid, ts, ts + 0.01, 1.0, unit="W"))
        cid += 1
        if i % 2 == 0:
            if ts <= 5.0 + 1e-9:
                b_part.ingest_event(_ev("Tf_top", cid, ts, ts + 0.01, t2_v + 0.6))
                cid += 1
            b_part.ingest_event(_ev("Tf_mid", cid, ts, ts + 0.01, t2_v + 0.4))
            cid += 1
            b_part.ingest_event(_ev("Tf_bot", cid, ts, ts + 0.01, t2_v + 0.2))
            cid += 1
        wins_part.extend(b_part.try_seal_windows(target_duration_s=4.0))

    seg1_wins = [w for w in wins_part if w.t_start_s >= 7.0]
    assert len(seg1_wins) >= 1
    assert seg1_wins[0].has_fixture_sensor is True
    assert seg1_wins[0].has_internal_grad is False
    assert seg1_wins[0].y_grad_k == 0.0


def test_a8a_astra28_p1_3_retrospective_map_non_mutating_and_causal_replay_split() -> None:
    """Astra #28 P1-3:
    1. Calling retrospective_map(now_s=3.0) twice with reorder_hold_s=1.25 returns identical
       n_windows=1 (never 1 -> 0) and leaves live online builder unmutated so full run seals 2 windows.
    2. Separate final retrospective vs exact causal tick-by-tick replay with idle ticks & late bad.
    """
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    nm = NoiseModelConfig(min_window_s=2.0, max_gap_s=2.0)
    est = SequentialBayesianEstimator(cfg, noise=nm, target_window_s=3.0, reorder_hold_s=1.25)
    ledger = ObservationLedger()

    evs_all = _build_astra19_burst(t_end=7.5, delay_range=(99.0, 100.0))
    prefix = [e for e in evs_all if e.available_time_s <= 3.05]
    suffix = [e for e in evs_all if e.available_time_s > 3.05]

    acc_pre = ledger.ingest(prefix, 3.05)
    est.update(_state(3.05), acc_pre, ledger, target_window_s=3.0)
    assert len(est.windows) == 0  # still held by reorder_hold_s=1.25 s

    r1 = est.retrospective_map(now_s=3.05)
    r2 = est.retrospective_map(now_s=3.05)
    assert r1.n_windows == 1
    assert r2.n_windows == 1
    assert float(np.max(np.abs(r1.theta_map - r2.theta_map))) == 0.0
    assert est._builder._cursor == 0
    assert est._builder.sealed_raw_t_end is None

    # Continuing live stream MUST still produce both windows!
    t_end = max(e.available_time_s for e in suffix)
    acc_suf = ledger.ingest(suffix, t_end)
    est.update(_state(t_end), acc_suf, ledger, target_window_s=3.0)
    est.update(_state(t_end + 2.0), [], ledger, target_window_s=3.0)
    assert len(est.windows) == 2

    # Separate causal tick-by-tick replay vs final retrospective on late sample (1.5@5.0) & late bad
    ledger_late = ObservationLedger()
    est_live = SequentialBayesianEstimator(cfg, noise=nm, target_window_s=3.0, reorder_hold_s=1.25)
    evs_pause = [
        e for e in _build_astra19_burst(t_end=3.0, delay_range=(99.0, 100.0))
        if abs(e.sample_time_s - 1.5) > 1e-6 or e.channel != "T2"
    ]
    late_t2 = _ev("T2", 99001, 1.5, 5.0, 40.0 - 0.05 * 1.5)
    late_bad = _ev("T2", 99002, 1.6, 5.0, float("nan"), quality="bad")
    ticks = [round(k * 0.25, 6) for k in range(1, 25)]  # 0.25 .. 6.0 s including idle ticks!
    stream = sorted(
        [*evs_pause, late_t2, late_bad],
        key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id),
    )
    ptr = 0
    for tk in ticks:
        chunk = []
        while ptr < len(stream) and stream[ptr].available_time_s <= tk + 1e-12:
            chunk.append(stream[ptr])
            ptr += 1
        acc = ledger_late.ingest(chunk, tk)
        est_live.update(_state(tk), acc, ledger_late, target_window_s=3.0)

    # Live online sealed Window 0 at t=4.25 s (24 T2 samples, 1 late after seal, unaffected by bad@5.0)
    assert len(est_live.windows) == 1
    assert est_live.windows[0].n_t2 == 24
    assert est_live.late_after_seal_t2_count == 1

    # Exact causal replay via clock_ticks_s matches live online 1-to-1!
    res_causal = batch_map_laplace(
        ledger_late,
        cfg,
        noise=nm,
        target_window_s=3.0,
        reorder_hold_s=1.25,
        clock_ticks_s=ticks,
        flush_final=False,
    )
    assert res_causal.n_windows == 1
    assert float(np.max(np.abs(res_causal.theta_map[:13] - est_live.retrospective_map().theta_map[:13]))) < 1e-4
    assert float(np.max(np.abs(res_causal.theta_map - est_live.retrospective_map().theta_map))) < 1e-3

    # Final retrospective batch (clock_ticks_s=None) sees the recorded bad event at t=1.6 s -> 0 windows
    res_retro = batch_map_laplace(
        ledger_late,
        cfg,
        noise=nm,
        target_window_s=3.0,
        reorder_hold_s=1.25,
    )
    assert res_retro.n_windows == 0


def test_a8a_symmetric_tf_edge_weighing_sd_ripple_and_eig_fail_closed() -> None:
    """Verify P1-1 weighing variance at k_edge=8, >1000x 1 Hz ripple suppression on 8 Hz T2 + 4 Hz Tf,
    P1-5 fail-closed validation on invalid edge_period_s / poll intervals, and P2-3 dur_eff in EIG.
    """
    # 1. Fail-closed k_edge validation (P1-5)
    ts8 = np.linspace(0.0, 10.0, 81)
    assert compute_period_matched_k_edge(ts8, edge_period_s=1.0) == 8
    ts167 = np.linspace(0.0, 10.2, 18)
    assert compute_period_matched_k_edge(ts167, edge_period_s=1.0) == 3
    for bad_ep in (-1.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            compute_period_matched_k_edge(ts8, edge_period_s=bad_ep)
    # NaN inside sl_t filtered cleanly
    ts_nan = ts8.copy()
    ts_nan[10] = float("nan")
    assert compute_period_matched_k_edge(ts_nan, edge_period_s=1.0) == 8

    # 2. P1-1 weighing variance preserved at k_edge=8 (8 Hz)
    ap_w = AssemblyPriorSpec(fixture_weighing_sd_kg=0.02)
    ap_0 = AssemblyPriorSpec(fixture_weighing_sd_kg=0.0)
    nm = NoiseModelConfig(min_window_s=2.0, gm_ripple_k=0.0)
    b_w = _CausalWindowBuilder(
        PlantConfig(ls218_poll_interval_s=0.125, assembly_prior=ap_w), nm
    )
    b_0 = _CausalWindowBuilder(
        PlantConfig(ls218_poll_interval_s=0.125, assembly_prior=ap_0), nm
    )
    evs = _build_astra19_burst(t_end=5.0, delay_range=(99.0, 100.0))
    for ev in evs:
        b_w.ingest_event(ev)
        b_0.ingest_event(ev)
    ww = b_w.try_seal_windows(target_duration_s=4.0)
    w0 = b_0.try_seal_windows(target_duration_s=4.0)
    assert len(ww) == 1 and len(w0) == 1
    expected_delta = ((0.02 / ap_w.fixture_mass_cu_kg_mean) * ww[0].dh_fixture_rate_w) ** 2
    assert (ww[0].var_fix_w2 - w0[0].var_fix_w2) == pytest.approx(expected_delta, rel=1e-9, abs=1e-12)

    # 3. 100 mK 1.0 Hz ripple suppression on 8 Hz T2 + 4 Hz Tf
    b_clean = _CausalWindowBuilder(PlantConfig(ls218_poll_interval_s=0.125), nm)
    b_rip = _CausalWindowBuilder(PlantConfig(ls218_poll_interval_s=0.125), nm)
    cid = 1
    for i in range(85):  # 0..10.5 s at 8 Hz
        ts = round(i * 0.125, 6)
        t2_v = 40.0 - 0.05 * ts
        rip = 0.100 * math.sin(2.0 * math.pi * 1.0 * ts + 0.3)
        b_clean.ingest_event(_ev("T2", cid, ts, ts + 0.01, t2_v))
        b_rip.ingest_event(_ev("T2", cid, ts, ts + 0.01, t2_v + rip))
        cid += 1
        for b_cur in (b_clean, b_rip):
            b_cur.ingest_event(_ev("P_a", cid, ts, ts + 0.01, 1.0, unit="W"))
            b_cur.ingest_event(_ev("P_b", cid + 1, ts, ts + 0.01, 1.0, unit="W"))
        cid += 2
        if i % 2 == 0:
            for ch, off in (("Tf_top", 0.6), ("Tf_mid", 0.4), ("Tf_bot", 0.2)):
                b_clean.ingest_event(_ev(ch, cid, ts, ts + 0.01, t2_v + off))
                b_rip.ingest_event(_ev(ch, cid, ts, ts + 0.01, t2_v + off + rip))
                cid += 1
    wc = b_clean.try_seal_windows(target_duration_s=10.0)[0]
    wr = b_rip.try_seal_windows(target_duration_s=10.0)[0]
    assert abs(wr.dh_fixture_rate_w - wc.dh_fixture_rate_w) < 1e-3  # < 1 mW vs ~271 mW unsuppressed!

    # 4. EIG fail-closed on non-positive / non-finite poll intervals & lifted 5 Hz cap
    cfg_ok = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    est_ok = SequentialBayesianEstimator(cfg_ok)
    snap = est_ok.snapshot()
    eig8 = predict_information_gain(
        snap, 2.0, 20.0, _state(10.0, t2_k=40.0), config=cfg_ok, prior=est_ok.prior
    )
    assert math.isfinite(eig8.predicted_rms_sd_w) and eig8.predicted_rms_sd_w > 0.0
    assert math.isfinite(eig8.sd_reduction_rms_w) and eig8.sd_reduction_rms_w >= 0.0
    for bad_poll in (0.0, -0.1, float("nan"), float("inf")):
        cfg_bad = PlantConfig(ls218_poll_interval_s=bad_poll, keithley_poll_interval_s=0.125)
        with pytest.raises(ValueError):
            predict_information_gain(
                snap, 2.0, 20.0, _state(10.0, t2_k=40.0), config=cfg_bad, prior=est_ok.prior
            )


def test_a8a_monotonic_latest_good_tracker_hardening() -> None:
    """P2-1 + Hardening #2 (try/except float(value)) + Hardening #3 (cid <= prev_cid)."""
    tr = MonotonicLatestGoodTracker()
    assert tr.ingest_event(_ev("T2", 10, 3.0, 3.02, 10.0)) is True
    # Late stale sample must NOT roll back T2 by +5.0 K
    assert tr.ingest_event(_ev("T2", 9, 2.0, 3.16, 15.0)) is False
    assert tr.latest_good["T2"] == 10.0
    # Equal sample_time_s tie-break: smaller cid ignored, duplicate cid ignored (Hardening #3), larger wins
    assert tr.ingest_event(_ev("T2", 5, 3.0, 3.20, 15.0)) is False
    assert tr.latest_good["T2"] == 10.0
    assert tr.ingest_event(_ev("T2", 10, 3.0, 3.21, 99.0)) is False
    assert tr.latest_good["T2"] == 10.0
    assert tr.ingest_event(_ev("T2", 12, 3.0, 3.22, 11.0)) is True
    assert tr.latest_good["T2"] == 11.0

    # Order-independent bad dominance at equal (P_a, t_s=3.0)
    for order in ("good_then_bad", "bad_then_good"):
        t_p = MonotonicLatestGoodTracker()
        ev_g = _ev("P_a", 1, 3.0, 3.01, 2.5, unit="W", quality="good")
        ev_b = _ev("P_a", 2, 3.0, 3.02, float("nan"), unit="W", quality="bad")
        seq = (ev_g, ev_b) if order == "good_then_bad" else (ev_b, ev_g)
        for ev in seq:
            t_p.ingest_event(ev)
        assert "P_a" not in t_p.latest_good
        # Stale bad@2.0 does not interfere; fresher good@3.5 recovers cleanly
        t_p.ingest_event(_ev("P_a", 3, 2.0, 3.10, float("nan"), unit="W", quality="bad"))
        assert "P_a" not in t_p.latest_good
        t_p.ingest_event(_ev("P_a", 4, 3.5, 3.51, 2.5, unit="W", quality="good"))
        assert t_p.latest_good["P_a"] == 2.5

    # Hardening #2: duck-typed non-finite/None/string timestamps & values NEVER raise TypeError/ValueError
    for bad_ev in (
        SimpleNamespace(channel="T2", conversion_id=20, sample_time_s=None, value=12.0, quality="good"),
        SimpleNamespace(channel="T2", conversion_id=21, sample_time_s=float("nan"), value=12.0, quality="good"),
        SimpleNamespace(channel="T2", conversion_id=22, sample_time_s=float("inf"), value=12.0, quality="good"),
        SimpleNamespace(channel="T2", conversion_id=23, sample_time_s=4.0, value=None, quality="good"),
        SimpleNamespace(channel="T2", conversion_id=24, sample_time_s=4.0, value="oops", quality="good"),
        SimpleNamespace(channel="T2", conversion_id=25, sample_time_s=4.0, value=True, quality="good"),
    ):
        assert tr.ingest_event(bad_ev) is False
    assert tr.latest_good["T2"] == 11.0
    assert tr.invalid_ignored_count >= 5


def test_a8a_multirate_dt02_delayed_packets_and_1p67hz_parity() -> None:
    """Mandatory Astra #28 regression:
    1. Multi-rate dt=0.2 s (8 Hz T2, 4 Hz Tf, 2 Hz P_a/P_b), reorder_hold_s=0.6 s, delayed packets.
    2. Exact 0.000e+00 parity on dev_01_nominal 1.67 Hz (symmetric_tf_edge=True vs False, edge_period_s=0).
    """
    # 1. Multi-rate dt = 0.2 s with delayed T2 packets
    cfg8 = PlantConfig(
        dt_control_s=0.2,
        ls218_poll_interval_s=0.125,
        keithley_poll_interval_s=0.5,
    )
    nm8 = NoiseModelConfig(min_window_s=2.0, max_gap_s=2.0)
    est8 = SequentialBayesianEstimator(cfg8, noise=nm8, target_window_s=4.0, reorder_hold_s=0.6)
    ledger8 = ObservationLedger()
    all_ev: list[InputEvent] = []
    cid = 1
    for i in range(97):  # 0..12.0 s at 8 Hz
        ts = round(i * 0.125, 6)
        t2_v = 45.0 - 0.08 * ts
        # Delay 2 samples around t=2.0 s by 0.4 s (< reorder_hold_s=0.6 s -> healed!)
        # and delay 1 sample at t=1.0 s to t=8.5 s (> reorder_hold_s -> rejected after seal!)
        if abs(ts - 1.0) < 1e-6:
            tav = 8.5
        elif 2.0 - 1e-6 <= ts <= 2.125 + 1e-6:
            tav = round(ts + 0.4, 6)
        else:
            tav = round(ts + 0.02, 6)
        all_ev.append(_ev("T2", cid, ts, tav, t2_v))
        cid += 1
        if i % 2 == 0:  # 4 Hz Tf
            for ch, off in (("Tf_top", 0.6), ("Tf_mid", 0.4), ("Tf_bot", 0.2), ("T_screen", 40.0)):
                all_ev.append(_ev(ch, cid, ts, round(ts + 0.03, 6), t2_v + off))
                cid += 1
        if i % 4 == 0:  # 2 Hz P_a/P_b
            all_ev.append(_ev("P_a", cid, ts, round(ts + 0.02, 6), 1.0, unit="W"))
            cid += 1
            all_ev.append(_ev("P_b", cid, ts, round(ts + 0.02, 6), 1.0, unit="W"))
            cid += 1
    all_ev.sort(key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id))
    ptr = 0
    for step in range(1, 66):  # 0.2 .. 13.0 s in dt=0.2 s ticks
        tk = round(step * 0.2, 6)
        chunk = []
        while ptr < len(all_ev) and all_ev[ptr].available_time_s <= tk + 1e-12:
            chunk.append(all_ev[ptr])
            ptr += 1
        acc = ledger8.ingest(chunk, tk)
        est8.update(_state(tk, p_w=2.0, t2_k=45.0 - 0.08 * tk), acc, ledger8, target_window_s=4.0)

    assert len(est8.windows) >= 2
    assert est8.late_after_seal_t2_count == 1  # only the t=1.0@8.5 sample rejected!
    for w_prev, w_next in zip(est8.sealed_boundaries[:-1], est8.sealed_boundaries[1:]):
        assert w_next.t_raw_start_s >= w_prev.t_raw_end_s - 1e-12
        assert w_next.t_eff_start_s >= w_prev.t_eff_end_s - 1e-12

    # 2. Bit-exact 0.000e+00 parity on dev_01_nominal at 1.67 Hz (ls218=0.6 s)
    sc = next(s for s in make_benchmark_scenarios() if s.scenario_id == "dev_01_nominal")
    cfg167 = PlantConfig(dt_control_s=1.0, max_horizon_s=120.0, ls218_poll_interval_s=0.6)
    plant = CoupledCryoPlant()
    st = plant.reset(sc, cfg167)
    est_a8a = SequentialBayesianEstimator(cfg167, reorder_hold_s=0.0, edge_period_s=1.0, symmetric_tf_edge=True)
    est_leg = SequentialBayesianEstimator(cfg167, reorder_hold_s=0.0, edge_period_s=0.0, symmetric_tf_edge=False)
    led1, led2 = ObservationLedger(), ObservationLedger()
    for _ in range(120):
        raw = plant.observe()
        est_a8a.update(st, led1.ingest(raw, st.now_s), led1)
        est_leg.update(st, led2.ingest(raw, st.now_s), led2)
        st = plant.advance(2.0, cfg167.dt_control_s)
    assert len(est_a8a.windows) == len(est_leg.windows) >= 5
    assert float(np.max(np.abs(est_a8a.posterior_mean - est_leg.posterior_mean))) == 0.0
    assert float(np.max(np.abs(est_a8a.posterior_cov - est_leg.posterior_cov))) == 0.0
    r_a8a = est_a8a.retrospective_map()
    r_leg = est_leg.retrospective_map()
    assert float(np.max(np.abs(r_a8a.theta_map - r_leg.theta_map))) == 0.0
    assert float(np.max(np.abs(r_a8a.cov - r_leg.cov))) == 0.0


def test_a8a_codex_p2_1_aux_gap_right_edge_reorder_hold() -> None:
    """@codex review P2-1 regression:
    When an auxiliary Tf gap ends later than t_b_cand (e.g. T2 at 8 Hz up to 4 s,
    Tf up to 2 s + point at 4 s, l_target=3 s, reorder_hold_s=1.25 s), calling
    try_seal_windows at now_s=4.25 s MUST NOT advance `_cursor` past the gap before
    `4.0 + 1.25 = 5.25 s`, so a delayed Tf@3.125 s arriving at avail=4.375 s heals
    the gap and seals the [0, 3] s window intact.
    """
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=0.125)
    nm = NoiseModelConfig(min_window_s=2.5, max_gap_s=1.5)

    def _make_builder_at_4p25() -> tuple[_CausalWindowBuilder, int]:
        b = _CausalWindowBuilder(cfg, nm, reorder_hold_s=1.25)
        cid = 1
        for i in range(33):  # 0.0 .. 4.0 s at 8 Hz
            ts = round(i * 0.125, 6)
            t2_v = 40.0 - 0.05 * ts
            b.ingest_event(_ev("T2", cid, ts, ts + 0.01, t2_v))
            cid += 1
            b.ingest_event(_ev("P_a", cid, ts, ts + 0.01, 1.0, unit="W"))
            cid += 1
            b.ingest_event(_ev("P_b", cid, ts, ts + 0.01, 1.0, unit="W"))
            cid += 1
            if ts <= 2.0 + 1e-9 or abs(ts - 4.0) <= 1e-9:
                for ch, off in (("Tf_top", 0.6), ("Tf_mid", 0.4), ("Tf_bot", 0.2)):
                    b.ingest_event(_ev(ch, cid, ts, ts + 0.01, t2_v + off))
                    cid += 1
        b.advance_clock_s(4.25)
        return b, cid

    # 1. Delayed Tf@3.125 s arrives at avail=4.375 s (within reorder_hold_s=1.25 s) -> heals gap!
    b_heal, cid = _make_builder_at_4p25()
    wins_early = b_heal.try_seal_windows(target_duration_s=3.0)
    assert wins_early == []
    assert b_heal._cursor == 0  # MUST NOT jump to t=4.0 s at now_s=4.25 s!

    t2_3125 = 40.0 - 0.05 * 3.125
    for ch, off in (("Tf_top", 0.6), ("Tf_mid", 0.4), ("Tf_bot", 0.2)):
        b_heal.ingest_event(_ev(ch, cid, 3.125, 4.375, t2_3125 + off))
        cid += 1
    b_heal.advance_clock_s(4.375)
    wins_healed = b_heal.try_seal_windows(target_duration_s=3.0)
    assert len(wins_healed) == 1
    assert wins_healed[0].t_start_s < 1.0
    assert wins_healed[0].t_end_s <= 3.0 + 1e-9
    assert wins_healed[0].has_fixture_sensor is True

    # 2. If no delayed Tf arrives past 4.0 + 1.25 = 5.25 s, cursor cleanly advances past the gap
    b_drop, _ = _make_builder_at_4p25()
    assert b_drop.try_seal_windows(target_duration_s=3.0) == []
    assert b_drop._cursor == 0
    b_drop.advance_clock_s(5.25)
    wins_after = b_drop.try_seal_windows(target_duration_s=3.0)
    assert wins_after == []
    assert b_drop._cursor > 0


def test_a8a_codex_p2_2_window_power_bilateral_exclusion_clipping() -> None:
    """@codex review P2-2 regression:
    `_window_power` MUST use bilateral `_slice_admissible_segment` matching
    `_build_cartridge_profile`. On a pre-exclusion window `[0.4375, 9.3125]` before
    `exclude_intervals=[(10.0, 12.0)]` with 1.0 W at 0..9 s and 5.0 W at 11 s,
    `power_avg_w`, half-window averages, and the Node-0 SDIRK2 substep profile MUST
    all equal 1.000000 W with 0.0 W discrepancy (no 1.0110035 W leakage across 10 s).
    """
    gamma = 1.0 - 1.0 / math.sqrt(2.0)
    cfg = PlantConfig(ls218_poll_interval_s=0.125, keithley_poll_interval_s=1.0)
    nm = NoiseModelConfig(min_window_s=2.0, max_gap_s=15.0)

    def _run_power_mode(split_ab: bool) -> list[WindowSummary]:
        b = _CausalWindowBuilder(cfg, nm, exclude_intervals=[(10.0, 12.0)])
        cid = 1
        # Ingest 0..9.75 s at 8 Hz for T2/Tf, 1.0 W at integer seconds 0..9 s,
        # and a 5.0 W spike inside the excluded interval at t=11.0 s (+ post-exclusion point at 13 s).
        for i in range(79):  # 0.0 .. 9.75 s -> k_edge=8 -> t_a_eff=0.4375, t_b_eff=9.3125
            ts = round(i * 0.125, 6)
            t2_v = 40.0 - 0.05 * ts
            b.ingest_event(_ev("T2", cid, ts, ts + 0.01, t2_v))
            cid += 1
            for ch, off in (("Tf_top", 0.6), ("Tf_mid", 0.4), ("Tf_bot", 0.2)):
                b.ingest_event(_ev(ch, cid, ts, ts + 0.01, t2_v + off))
                cid += 1
        for tp in range(10):  # 0..9 s at 1.0 W
            if split_ab:
                b.ingest_event(_ev("P_a", cid, float(tp), float(tp) + 0.01, 0.6, unit="W"))
                cid += 1
                b.ingest_event(_ev("P_b", cid, float(tp), float(tp) + 0.01, 0.4, unit="W"))
                cid += 1
            else:
                b.ingest_event(_ev("P_total", cid, float(tp), float(tp) + 0.01, 1.0, unit="W"))
                cid += 1
        # Perturbation at 11.0 s inside excluded (10.0, 12.0) and post-exclusion at 13.0 s
        if split_ab:
            b.ingest_event(_ev("P_a", cid, 11.0, 11.01, 3.0, unit="W"))
            cid += 1
            b.ingest_event(_ev("P_b", cid, 11.0, 11.01, 2.0, unit="W"))
            cid += 1
            b.ingest_event(_ev("P_a", cid, 13.0, 13.01, 0.6, unit="W"))
            cid += 1
            b.ingest_event(_ev("P_b", cid, 13.0, 13.01, 0.4, unit="W"))
            cid += 1
        else:
            b.ingest_event(_ev("P_total", cid, 11.0, 11.01, 5.0, unit="W"))
            cid += 1
            b.ingest_event(_ev("P_total", cid, 13.0, 13.01, 1.0, unit="W"))
            cid += 1
        return b.try_seal_windows(target_duration_s=9.75, flush_final=True)

    for split_ab in (False, True):
        wins = _run_power_mode(split_ab)
        assert len(wins) == 1
        w = wins[0]
        assert abs(w.t_start_s - 0.4375) < 1e-9
        assert abs(w.t_end_s - 9.3125) < 1e-9
        assert abs(w.power_avg_w - 1.0) <= 1e-12
        assert abs(w.power_first_half_w - 1.0) <= 1e-12
        assert abs(w.power_second_half_w - 1.0) <= 1e-12
        assert w.substep_profile is not None and len(w.substep_profile) > 0
        tot_dt = sum(step[0] for step in w.substep_profile)
        prof_avg = (
            sum(step[0] * ((1.0 - gamma) * step[1] + gamma * step[2]) for step in w.substep_profile)
            / tot_dt
        )
        assert abs(prof_avg - 1.0) <= 1e-12
        assert abs(prof_avg - w.power_avg_w) <= 1e-12
