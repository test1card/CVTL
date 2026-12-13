"""State-only heater history survives exclusion of earlier temperature windows."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed import inference, replay
from test_adaptive_oed_e1_window import _collect_cooldown
from test_adaptive_oed_pr25_regressions import (
    _build_4node_isothermal_journal_and_passport,
)


def test_state_only_early_windows_reduce_background_error_and_legacy_nis(monkeypatch) -> None:
    windows, t2, _, _, config, noise = _collect_cooldown(
        "dev_01_nominal",
        t_init_k=75.0,
        n_ticks=1100,
        power_fn=lambda tick, temp: 5.0 if tick >= 30 and temp > 7.0 else 0.0,
        stop_below_k=5.0,
    )
    prior = inference.build_prior_from_assembly(config.assembly_prior)
    fit = windows[3:]
    history = [inference._cartridge_window_input(w) for w in windows]
    reset = inference.solve_map_laplace(fit, prior, noise, t2_samples_k=t2, now_s=fit[-1].t_end_s)
    carried = inference.solve_map_laplace(
        fit, prior, noise, state_history_windows=history, t2_samples_k=t2, now_s=fit[-1].t_end_s,
    )

    assert reset.n_windows == carried.n_windows == len(fit)
    assert reset.visited_mask == carried.visited_mask
    background = prior.n_knots + inference.IDX_B0
    assert abs(carried.theta_map[background] - 0.06) < 0.01
    assert abs(reset.theta_map[background] - 0.06) > 0.03

    # A wider restart prior also reduces normalized residuals. Use the old
    # cold-start rule to isolate the NIS effect of the missing thermal history.
    with monkeypatch.context() as patch:
        patch.setattr(inference, "_cartridge_segment_initial_power", lambda _: 0.0)
        cold_reset = inference.solve_map_laplace(fit, prior, noise, t2_samples_k=t2, now_s=fit[-1].t_end_s)
    assert carried.nis_chi2 < 0.5 * cold_reset.nis_chi2
    assert abs(cold_reset.theta_map[background] - 0.06) > 0.1

    # Dropping predecessor drives while promising a continuous heater segment
    # must not silently substitute the first kept window's average power.
    with pytest.raises(ValueError, match="unbridged cartridge state history gap"):
        inference.solve_map_laplace(fit, prior, noise, state_history_windows=[history[0], *history[3:]])
    altered = [*history[:3], replace(history[3], power_avg_w=history[3].power_avg_w + 0.1), *history[4:]]
    with pytest.raises(ValueError, match="state input disagrees with fixture fit window"):
        inference.solve_map_laplace(fit, prior, noise, state_history_windows=altered)


@pytest.mark.parametrize("leading_power_gap", [False, True])
def test_replay_heater_history_uses_top_and_power_when_early_t2_is_missing(tmp_path, monkeypatch, leading_power_gap):
    omitted = {"T2": set(range(20))}
    if leading_power_gap:
        omitted["U_A"] = set(range(20))
    journal, passport = _build_4node_isothermal_journal_and_passport(
        t_end_s=50, include_t_heater=False, omit_times_by_ch=omitted,
    )
    for row in journal["records"]:
        if row["t_s"] >= 8.0 and row["channel"] in {"U_A", "I_A"}:
            row["value"] = 1.8 if row["channel"] == "U_A" else 1.0

    calls, restart_sd = [], []
    stock = replay.solve_map_laplace
    stock_restart = inference._restart_sigma_th0

    def capture_restart(*args):
        sd = stock_restart(*args)
        restart_sd.append(sd)
        return sd

    def capture_fit(*args, **kwargs):
        calls.append(kwargs)
        return stock(*args, **kwargs)

    monkeypatch.setattr(replay, "solve_map_laplace", capture_fit)
    monkeypatch.setattr(inference, "_restart_sigma_th0", capture_restart)
    replay.run_journal_shadow_replay_objects(journal, passport, tmp_path, target_window_s=10.0)
    inputs, = calls
    assert inputs["windows"][0].t_start_s >= 20.0
    history = inputs["state_history_windows"]
    fit_start = inputs["windows"][0].t_start_s
    first_fit = next(i for i, drive in enumerate(history) if drive.t_start_s == fit_start)
    outputs = inference.propagate_cartridge_trajectory(history, 1.0, math.log(0.85))

    if leading_power_gap:
        assert history[0].t_start_s >= 20.0
        assert history[0].segment_id > 0
        assert outputs[0].t_h_start_k == pytest.approx(history[0].tf_top_start_k)
        assert any(sd > 4.0 for sd in restart_sd)
    else:
        assert history[0].t_start_s == 0.0
        assert first_fit > 0
        assert history[first_fit].segment_id == 0
        assert outputs[first_fit].t_h_start_k > history[first_fit].tf_top_start_k + 0.5


def test_replay_keeps_one_thermal_segment_across_an_internal_t2_gap(tmp_path):
    journal, passport = _build_4node_isothermal_journal_and_passport(
        t_end_s=70, include_t_heater=False, omit_times_by_ch={"T2": set(range(21, 31))},
    )
    for row in journal["records"]:
        if row["t_s"] >= 8.0 and row["channel"] in {"U_A", "I_A"}:
            row["value"] = 1.8 if row["channel"] == "U_A" else 1.0

    result = replay.run_journal_shadow_replay_objects(journal, passport, tmp_path, target_window_s=10.0)

    assert len(result["support_validation"]["supported_segments"]) == 2
    assert result["retrospective"]["cartridge_state_resets"] == 0
    assert result["windows_spanning_gap_or_bad"] == 0


def test_excluded_leading_history_is_not_a_cold_start(tmp_path):
    journal, passport = _build_4node_isothermal_journal_and_passport(t_end_s=50, include_t_heater=False)
    result = replay.run_journal_shadow_replay_objects(
        journal, passport, tmp_path, target_window_s=10.0, exclude_intervals=[(0.0, 10.0)],
    )

    assert result["retrospective"]["cartridge_state_resets"] == 1


def test_initial_temperature_gap_counts_restart_when_power_was_already_recorded(tmp_path):
    journal, passport = _build_4node_isothermal_journal_and_passport(t_end_s=50, include_t_heater=False)
    journal["records"] = [
        row for row in journal["records"]
        if row["t_s"] >= 11.0 or journal["channels"][row["channel"]]["unit"] in {"V", "A"}
    ]
    result = replay.run_journal_shadow_replay_objects(journal, passport, tmp_path, target_window_s=10.0)

    assert result["retrospective"]["cartridge_state_resets"] == 1


@pytest.mark.parametrize("first_sample_s", [0.0, 20.0])
def test_replay_zero_power_starts_cold_only_with_unbroken_history(tmp_path, monkeypatch, first_sample_s):
    journal, passport = _build_4node_isothermal_journal_and_passport(t_end_s=50, include_t_heater=False)
    journal["records"] = [row for row in journal["records"] if row["t_s"] >= first_sample_s]
    stock_fit = replay.solve_map_laplace
    stock_restart = inference._restart_sigma_th0
    history = []
    restart_sd = []

    def capture_restart(*args):
        sd = stock_restart(*args)
        restart_sd.append(sd)
        return sd

    def capture_fit(*args, **kwargs):
        history.extend(kwargs["state_history_windows"])
        with monkeypatch.context() as patch:
            patch.setattr(inference, "_restart_sigma_th0", capture_restart)
            return stock_fit(*args, **kwargs)

    monkeypatch.setattr(replay, "solve_map_laplace", capture_fit)
    result = replay.run_journal_shadow_replay_objects(journal, passport, tmp_path, target_window_s=10.0)

    has_gap = first_sample_s > passport["start_s"]
    assert history[0].t_start_s == first_sample_s
    assert history[0].power_avg_w == 0.0
    assert history[0].segment_id == int(has_gap)
    assert result["retrospective"]["cartridge_state_resets"] == int(has_gap)
    if has_gap:
        assert restart_sd
        assert restart_sd == pytest.approx([math.hypot(0.5, 2.0)] * len(restart_sd))
    else:
        assert restart_sd == []


@pytest.mark.parametrize("with_history", [False, True])
def test_direct_segment_zero_with_initial_power_uses_restart_prior(tmp_path, monkeypatch, with_history):
    journal, passport = _build_4node_isothermal_journal_and_passport(t_end_s=35, include_t_heater=False)
    for row in journal["records"]:
        if row["channel"] in {"U_A", "I_A"}:
            row["value"] = 1.8 if row["channel"] == "U_A" else 1.0
    fit_args = {}
    stock_restart = inference._restart_sigma_th0

    def capture_fit(*args, **kwargs):
        fit_args.update(kwargs)
        return inference.solve_map_laplace(*args, **kwargs)

    monkeypatch.setattr(replay, "solve_map_laplace", capture_fit)
    replay.run_journal_shadow_replay_objects(journal, passport, tmp_path, target_window_s=10.0)
    assert fit_args["windows"][0].power_avg_w == pytest.approx(1.8)
    fit_args["windows"] = [replace(w, segment_id=0) for w in fit_args["windows"]]
    fit_args["state_history_windows"] = (
        [replace(w, segment_id=0) for w in fit_args["state_history_windows"]] if with_history else None
    )
    restart_sd = []

    def capture_restart(sigma_th0_k, first_power_w, gh_prior):
        sd = stock_restart(sigma_th0_k, first_power_w, gh_prior)
        restart_sd.append(sd)
        assert sigma_th0_k == 0.5
        assert first_power_w == pytest.approx(1.8)
        return sd

    monkeypatch.setattr(inference, "_restart_sigma_th0", capture_restart)
    inference.solve_map_laplace(**fit_args)

    assert restart_sd and all(4.1 < sd < 4.2 for sd in restart_sd)
