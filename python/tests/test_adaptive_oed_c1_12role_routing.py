"""C1 v3 role routing at the scientific and diagnostic boundaries."""

from __future__ import annotations

import csv
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed import evaluator, replay
from formal.adaptive_oed.confirmation_dispatcher import descent_snapshot_bindings
from formal.adaptive_oed.contracts import (
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    check_claim_eligibility,
)
from formal.adaptive_oed.inference import SequentialBayesianEstimator, batch_map_laplace
from formal.adaptive_oed.planner import Oed2Planner, apply_physical_guards
from formal.adaptive_oed.rmax_blackman import evaluate_rmax_blackman_v2
from test_adaptive_oed_pr25_regressions import (
    _build_4node_isothermal_journal_and_passport,
)
from test_adaptive_oed_settlement_v2_and_blackman import _settlement_look
from test_adaptive_oed_zone_masses import _build_zone_shift_journal_and_passport

ACTIVE = {
    "T2": ("T2_primary", 22.0, -0.08),
    "T1": ("stage1_k", 48.0, 0.0),
    "Tf_top": ("Tf_hot", 24.0, -0.07),
    "Tf_mid": ("tf2", 23.5, -0.07),
    "Tf_bot": ("Tf_tail", 23.0, -0.07),
    "T_screen": ("T_screen_1", 84.3, 0.0),
}
ARCHIVE_ONLY = ("T2_opp", "T2_60", "T_heater", "T_screen_flange", "T_tank_plate", "Tf_check")
CONFIG = PlantConfig(t_init_k=22.0)


def _event(channel, value, *, time=1.0, cid=1, source="LS3"):
    return InputEvent(channel, cid, time, time, 0.0, value, "K", source_id=source)


def _state(t, values=None):
    values = values or {}
    return PlantState(
        now_s=t, last_applied_power_w=0.0, power_a_w=0.0, power_b_w=0.0,
        t2_latest_k=values.get("T2"), t1_latest_k=values.get("T1"), tf_top_latest_k=values.get("Tf_top"),
        tf_mid_latest_k=values.get("Tf_mid"), tf_bot_latest_k=values.get("Tf_bot"),
        t_screen_latest_k=values.get("T_screen"), heater_temp_est_k=None, actuator_mode="TRACK", tripped=False,
    )


def _fit(*, aliases=False, perturb=None, diagnostic=None, direct=False):
    ledger = ObservationLedger()
    estimator = SequentialBayesianEstimator(CONFIG)
    for i in range(37):
        t = float(i)
        values = {key: base + slope * t for key, (_, base, slope) in ACTIVE.items()}
        if perturb is not None:
            values[perturb] += 5.0
        raw = [
            _event(ACTIVE[key][0] if aliases else key, value, time=t, cid=i)
            for key, value in values.items()
        ]
        if diagnostic is not None:
            raw.extend(diagnostic(t, i))
        accepted = ledger.ingest(raw, t)
        estimator.update(_state(t, values), raw if direct else accepted, None if direct else ledger)
    assert estimator.windows
    return ledger, estimator


@pytest.fixture(scope="module")
def canonical_fit():
    return _fit()


def _window_signature(estimator):
    return [(w.t_start_s, w.t_end_s, w.t2_mid_k, w.t_screen_mid_k, w.power_avg_w) for w in estimator.windows]


@pytest.mark.parametrize("aliases", [False, True])
def test_twelve_roles_project_six_channels_and_preserve_raw_payload(aliases, canonical_fit):
    raw = [_event(f" {alias.upper()} " if aliases else role, value) for role, (alias, value, _) in ACTIVE.items()]
    raw.extend(_event("t_htr" if aliases and role == "T_heater" else role, 77.6) for role in ARCHIVE_ONLY)
    ledger = ObservationLedger()
    assert {ev.channel for ev in ledger.ingest(raw, 1.0)} == set(ACTIVE)
    assert ledger.unique_count == 6 and len(ledger._seen) == 12
    assert ledger.quarantined_holdout_count == 1
    assert {ev.channel for ev, _ in ledger._seen.values()} == {ev.channel for ev in raw}
    for role, (alias, value, _) in ACTIVE.items():
        assert ledger.latest_by_channel()[role].value == value
        assert ledger.channel_series(role) == ledger.channel_series(alias)
    for channel in ARCHIVE_ONLY:
        assert ledger.channel_series(channel) == []
    assert evaluator._journal_prefix_binding(ledger, 1.0)["ledger_digest"] == ledger.canonical_prefix_digest(1.0)[0]

    routed, estimate = _fit(aliases=aliases)
    control, control_estimate = canonical_fit
    assert estimate.snapshot() == control_estimate.snapshot()
    assert _window_signature(estimate) == _window_signature(control_estimate)
    assert (routed.canonical_prefix_digest(36.0) == control.canonical_prefix_digest(36.0)) == (not aliases)


@pytest.mark.parametrize("diagnostic_first", [False, True])
@pytest.mark.parametrize("flange_cid,source", [(1, "LS3"), (2, "LS3"), (1, "OTHER")])
def test_screen_has_independent_identity_and_pinned_sources(diagnostic_first, flange_cid, source):
    screen = _event("T_screen_1", 84.3, time=1.1 if diagnostic_first else 1.0)
    flange = _event("T_screen_flange", 77.6, time=1.0 if diagnostic_first else 1.1, cid=flange_cid, source=source)
    records = [flange, screen] if diagnostic_first else [screen, flange]
    with pytest.raises(ValueError, match="conflicting pinned sources for channel T_screen"):
        ObservationLedger(pinned_sources={"T_screen": "LS3", "T_screen_1": "OTHER"})
    ledger = ObservationLedger(pinned_sources={"T_screen": "LS3", "T_screen_1": "LS3"})
    assert len(ledger.ingest(records, 2.0)) == 1 and ledger.conflict_count == 0
    planner = Oed2Planner()
    planner._lifecycle_phase = "ZERO_LOAD_COOLDOWN_SETTLE"
    planner._ingest_lifecycle_samples(_state(2.0), records)
    assert planner._zl_tscr == [(screen.sample_time_s, 84.3)]
    blind = ObservationLedger()
    assert blind.ingest([flange, _event("T_screen_2", 90.0), _event("T_tank_plate", 80.0)], 2.0) == []
    assert blind.channel_series("T_screen") == []


def _dispatcher_digest(ledger):
    return descent_snapshot_bindings(
        run_id="c1-role-probe", arm="B3_oed2", scenario_id="dev_01_nominal",
        seed=1001, tick_index=36, t_s=36.0, ledger=ledger, configuration={},
    )["journal_prefix_sha256"]


@pytest.mark.parametrize("channel", ARCHIVE_ONLY)
def test_diagnostics_leave_fit_and_review_unchanged(channel, canonical_fit):
    def diagnostic(t, i):
        good = _event(channel, 107.6, time=t, cid=i)
        if i == 2:
            return [good, good, replace(good, value=137.6), replace(good, conversion_id=999, quality="bad")]
        return [good]

    control, estimate = canonical_fit
    ledger, mixed = _fit(diagnostic=diagnostic, direct=True)
    assert mixed.snapshot() == estimate.snapshot()
    assert _window_signature(mixed) == _window_signature(estimate)
    assert ledger.events == control.events
    assert ledger.canonical_prefix_digest(36.0) == control.canonical_prefix_digest(36.0)
    assert _dispatcher_digest(ledger) == _dispatcher_digest(control)
    assert ledger.conflict_count == 1
    assert ledger.bad_event_records == () and ledger.duplicate_count == 0
    assert ledger.quarantined_holdout_count == (38 if channel == "Tf_check" else 0)
    assert batch_map_laplace(ledger, CONFIG).snapshot == batch_map_laplace(control, CONFIG).snapshot


def test_diagnostic_only_delivery_does_not_schedule_a_fit_tick(canonical_fit, monkeypatch):
    control, estimator = canonical_fit
    ledger = ObservationLedger()
    for tick in range(37):
        ledger.ingest([ev for ev in control.events if ev.available_time_s == tick], float(tick))
        if tick == 2:
            ledger.ingest([_event("T_screen_flange", 99.0, time=2.1)], 2.1)
    observed_ticks = []

    class RecordingEstimator(SequentialBayesianEstimator):
        def update(self, state, new_events, ledger=None, **kwargs):
            observed_ticks.append(state.now_s)
            return super().update(state, new_events, ledger, **kwargs)

    monkeypatch.setattr(evaluator, "SequentialBayesianEstimator", RecordingEstimator)
    result = evaluator.verify_release_by_replay(
        ledger, [(float(t), 0.0) for t in range(37)], CONFIG, estimator.snapshot(),
    )
    assert result["passed"], result["reasons"]
    assert 2.1 not in observed_ticks and observed_ticks[-1] == 36.0
    assert ledger.canonical_prefix_digest(36.0) == control.canonical_prefix_digest(36.0)


@pytest.mark.parametrize("channel", ["T_screen", "T2"])
def test_real_temperature_changes_fit_and_conflicts_revoke(channel, canonical_fit):
    control, estimate = canonical_fit
    changed, refit = _fit(aliases=True, perturb=channel)
    assert refit.snapshot().q2_mean_w != estimate.snapshot().q2_mean_w
    assert changed.canonical_prefix_digest(36.0)[0] != control.canonical_prefix_digest(36.0)[0]
    if channel == "T_screen":
        assert refit.windows[0].t_screen_mid_k > estimate.windows[0].t_screen_mid_k
    original = _event(ACTIVE[channel][0], 22.0)
    conflict = replace(original, value=27.0)
    support = {"channels": (channel,), "intervals": ((0.0, 1.0),)}
    for arrival, status in ((1.0, "CONFLICTING_CONVERSION"), (2.0, "POST_FREEZE_CONFLICT")):
        ledger = ObservationLedger()
        ledger.ingest([original], 1.0)
        digest = ledger.canonical_prefix_digest(1.0)
        ledger.ingest([conflict], arrival)
        assert check_claim_eligibility(True, support, 1.0, arrival, ledger) == status
        assert (ledger.canonical_prefix_digest(1.0) == digest) == (arrival > 1.0)


def test_raw_active_alias_conflicts_fail_trace_replay_and_revoke_at_review():
    def controller(config):
        planner = Oed2Planner(clock_fn=lambda: 0.0)
        planner.reset(config)
        return planner

    event = _event("T_screen_1", 84.3)
    alternative = replace(event, channel="T_screen", value=85.0)
    ledger = ObservationLedger()
    planner = controller(CONFIG)
    state = _state(1.0)
    action = planner.step(state, ledger.ingest([event], 1.0), ledger)
    row = {
        "tick_index": 0, "now_s": 1.0, "state": evaluator.serialize_plant_state(state),
        "raw_events": [evaluator.serialize_input_event(event)], "action": evaluator.serialize_control_action(action),
    }
    clean = replay.replay_trace([row], CONFIG, controller=controller(CONFIG))
    assert clean.passed
    tampered = {**row, "raw_events": [*row["raw_events"], evaluator.serialize_input_event(alternative)]}
    rejected = replay.replay_trace([tampered], CONFIG, controller=controller(CONFIG))
    assert not rejected.passed and rejected.mismatches[-1]["diffs"]["journal_conflict"]["reason"] == "CONFLICTING_CONVERSION"
    review = {
        "tick_index": 1, "now_s": 2.0, "state": evaluator.serialize_plant_state(_state(2.0)),
        "raw_events": [evaluator.serialize_input_event(alternative)],
    }
    result = evaluator.verify_closed_loop_decisions_by_replay(
        [row, review], CONFIG, controller, decision_records=[planner.last_decision_record], freeze_s=1.0,
    )
    assert result["claim_eligibility"] == "POST_FREEZE_CONFLICT"
    assert not result["passed"] and result["ledger_digest"] == clean.journal_prefix_sha256


def test_r4_and_blackman_receive_only_projected_thermometry():
    names = {"t2": "T2_primary", "t1": "T1", "t_scr": "T_screen_1", "tf_top": "Tf_hot"}
    values = {"t2": 3.2, "t1": 48.0, "t_scr": 82.0, "tf_top": 3.3}
    raw = [
        _event(channel, values[role], time=i / 8, cid=i)
        for i in range(16001) for role, channel in names.items()
    ]
    ledger = ObservationLedger()
    ledger.ingest(raw, 2000.0)

    def measure():
        samples = {
            role: [
                (ev.sample_time_s, ev.available_time_s, ev.value, ev.conversion_id, ev.aperture_s)
                for ev in ledger.channel_series(name)
            ]
            for role, name in names.items()
        }
        look = _settlement_look(samples)
        ts, _, vals, _, _ = zip(*samples["t2"], strict=True)
        rmax = evaluate_rmax_blackman_v2(
            np.asarray(ts[:249]), np.asarray(vals[:249]), t_eval_start_s=3.375, t_eval_end_s=26.625, protocol="E1",
        )
        return look, rmax

    look, blackman = measure()
    assert look.settled_accepted
    ledger.ingest([_event(role, 110.0, time=1800.0, cid=14400) for role in ARCHIVE_ONLY], 2000.0)
    assert measure() == (look, blackman)


@pytest.mark.parametrize("scheme", ["new_50_25_ln2", "synthetic"])
def test_journal_explicit_raw_ids_and_literal_roles_have_equal_fit(tmp_path, scheme):
    journal, passport = _build_zone_shift_journal_and_passport(cu_hot_kg=0.120, cu_mid_kg=0.620, cu_tail_kg=0.180)
    journal["snapshot"]["scheme"] = scheme
    screen_records = [row for row in journal["records"] if row["channel"] == "T_screen"]
    for role in set(ARCHIVE_ONLY) - {"T_heater"}:
        journal["channels"][role] = dict(journal["channels"]["T_screen"])
        journal["records"].extend(dict(row, channel=role, value=row["value"] + 30.0) for row in screen_records)
    literal = replay.run_journal_shadow_replay_objects(journal, passport, tmp_path / "literal", target_window_s=10.0)
    names = {
        name: "T_sensor_A" if i == 0 else f"CH{i + 1}"
        for i, (name, spec) in enumerate(journal["channels"].items())
        if spec["unit"] == "K"
    }

    def remap(value):
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        if isinstance(value, list):
            return [remap(item) for item in value]
        return names.get(value, value) if isinstance(value, str) else value

    raw_journal = remap(journal)
    raw_journal["channels"] = {names.get(name, name): spec for name, spec in journal["channels"].items()}
    routed = replay.run_journal_shadow_replay_objects(
        raw_journal, remap(passport), tmp_path / "routed", target_window_s=10.0,
        channel_role_map={raw: name for name, raw in names.items()},
    )
    assert set(routed["channel_map"].values()) == set(ACTIVE) | {"T_heater"}
    assert routed["quarantined_tf_check_records"] == literal["quarantined_tf_check_records"] > 0
    assert routed["windows_sealed"] == literal["windows_sealed"] > 0
    for key in ("q2_mean_w", "q2_sd_w"):
        assert routed["retrospective"][key] == literal["retrospective"][key]


def test_c1_representative_fixture_accepts_explicit_legacy_zone_aliases():
    journal, passport = _build_zone_shift_journal_and_passport(cu_hot_kg=0.120, cu_mid_kg=0.620, cu_tail_kg=0.180)
    journal["snapshot"]["scheme"] = "new_50_25_ln2"
    aliases = {"Tf_hot": "tf1", "Tf_mid": "tf2", "Tf_tail": "tf3"}
    for channel, alias in aliases.items():
        journal["channels"][alias] = dict(journal["channels"].pop(channel), location=alias)
    for part in passport["parts"]:
        part["temperature_channel"] = aliases.get(part["temperature_channel"], part["temperature_channel"])
    passport["temperatures"]["Tf"] = "tf1"
    roles = replay._build_channel_map(passport, journal)
    assert [roles[alias] for alias in aliases.values()] == ["Tf_top", "Tf_mid", "Tf_bot"]


@pytest.mark.parametrize("role", ARCHIVE_ONLY)
@pytest.mark.parametrize("target", ["T2", "T_screen"])
def test_c1_passport_rejects_reassigned_diagnostics(role, target):
    journal, passport = _build_zone_shift_journal_and_passport(cu_hot_kg=0.120, cu_mid_kg=0.620, cu_tail_kg=0.180)
    journal["snapshot"]["scheme"] = "new_50_25_ln2"
    journal["channels"].setdefault(role, dict(journal["channels"]["T_screen"]))
    if target == "T2":
        passport["temperatures"]["T2"] = role
    else:
        passport["temperatures"]["screens"] = [role]
    reason = "Tf_check_forbidden_in_passport" if role == "Tf_check" else "c1_temperature_role_mismatch"
    with pytest.raises(ValueError, match=reason):
        replay._build_channel_map(passport, journal, channel_role_map={role: target})


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("screen_2", "c1_temperature_role_mismatch"),
        ("duplicate_heater", "channel_role_conflict:role=T_heater"),
        ("radiation", "c1_radiation_requires_passport_screen"),
    ],
)
def test_c1_passport_requires_unambiguous_physical_channels(case, reason):
    journal, passport = _build_zone_shift_journal_and_passport(cu_hot_kg=0.120, cu_mid_kg=0.620, cu_tail_kg=0.180)
    journal["snapshot"]["scheme"] = "new_50_25_ln2"
    if case == "screen_2":
        journal["channels"]["T_screen_2"] = dict(journal["channels"].pop("T_screen"), location="T_screen_2")
        passport["temperatures"]["screens"] = ["T_screen_2"]
    elif case == "duplicate_heater":
        journal["channels"]["t_htr"] = dict(journal["channels"]["T_heater"], location="t_htr")
    else:
        passport["background"]["radiation"] = [{"screen": "T2", "coefficient_W_K4": 1e-10}]
    with pytest.raises(ValueError, match=reason):
        replay._build_channel_map(passport, journal)


@pytest.mark.parametrize("case", ["swap", "screen_2"])
def test_c1_explicit_map_cannot_override_physical_roles(tmp_path, case):
    journal, passport = _build_zone_shift_journal_and_passport(cu_hot_kg=0.120, cu_mid_kg=0.620, cu_tail_kg=0.180)
    journal["snapshot"]["scheme"] = "new_50_25_ln2"
    if case == "swap":
        role_map = {"T2": "T_screen", "T_screen": "T2"}
        passport["temperatures"]["screens"] = ["T2"]
        passport["temperatures"]["T2"] = "T_screen"
        journal["channels"]["T2"]["location"] = "ln2_screen"
        journal["channels"]["T_screen"]["location"] = "stage2"
        for term in passport["background"].get("radiation", ()):
            term["screen"] = "T2"
        for part in passport["parts"]:
            part["temperature_channel"] = role_map.get(part["temperature_channel"], part["temperature_channel"])
    else:
        role_map = {"T_screen_2": "T_screen"}
        passport["temperatures"]["screens"] = ["T_screen_2"]
        journal["channels"]["T_screen_2"] = dict(journal["channels"].pop("T_screen"), location="T_screen_2")
        for row in journal["records"]:
            if row["channel"] == "T_screen":
                row["channel"] = "T_screen_2"
        for term in passport["background"].get("radiation", ()):
            term["screen"] = "T_screen_2"

    output = tmp_path / "replay"
    with pytest.raises(ValueError, match="c1_temperature_role_mismatch"):
        replay.run_journal_shadow_replay_objects(journal, passport, output, channel_role_map=role_map)
    assert not output.exists()


def test_heater_measurement_affects_node0_but_preserves_actuator_guard(tmp_path):
    journal, passport = _build_4node_isothermal_journal_and_passport(
        t_end_s=60, dt_s=1.0, rate_k_per_s=0.10, include_t_heater=True,
    )
    results = {}
    for mode in ("original", "shifted", "bad"):
        changed = deepcopy(journal)
        for row in changed["records"]:
            if row["channel"] == "T_heater" and mode == "shifted":
                row["value"] += 30.0
            elif row["channel"] == "T_heater" and mode == "bad":
                row.update(quality="bad", value=None)
        output = tmp_path / mode
        summary = replay.run_journal_shadow_replay_objects(changed, passport, output, target_window_s=12.0)
        with (output / "window_residuals.csv").open(newline="", encoding="utf-8") as file:
            results[mode] = (summary["retrospective"]["q2_mean_w"], list(csv.DictReader(file)))
    assert results["original"][0] == results["shifted"][0] == results["bad"][0]
    original, shifted, bad = (results[mode][1][0] for mode in ("original", "shifted", "bad"))
    assert original["node0_source"] == shifted["node0_source"] == "measured_t_heater"
    assert original["dh_node0_measured_rate_w"] != shifted["dh_node0_measured_rate_w"]
    assert bad["node0_source"] == "inferred_unified_cartridge"

    conflicting_journal = deepcopy(journal)
    index = next(i for i, row in enumerate(conflicting_journal["records"]) if row["channel"] == "T_heater")
    row = conflicting_journal["records"][index]
    conflicting_journal["records"].insert(index + 1, dict(row, value=row["value"] + 30.0))
    with pytest.raises(ValueError, match="strictly increasing.*T_heater"):
        replay.run_journal_shadow_replay_objects(conflicting_journal, passport, tmp_path / "conflict")

    state = replace(_state(1.0, {"T2": 22.0, "Tf_top": 24.0}), heater_temp_est_k=400.0)
    guard = apply_physical_guards(1.0, state, Oed2Planner().belief(), CONFIG, mode="hold", dt_s=0.2)
    assert guard.actuator_mode == "TRIP"
