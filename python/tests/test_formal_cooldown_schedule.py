"""Offline replay of independently predeclared physical schedule documents."""

import hashlib
import json
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.holdout.cooldown_schedule import physical_schedule as check_schedule


FIXTURE_EPOCH = "2026-12-11T00:00:00.123456789Z"
FIXTURE_RECIPES = ("c" * 64, ())


def physical_schedule(base, plan, evidence, journal):
    return check_schedule(
        base,
        plan,
        evidence,
        journal,
        effective_t0_utc=FIXTURE_EPOCH,
        replayed_recipes=FIXTURE_RECIPES,
    )


def descriptor(base, key, document):
    raw = json.dumps({"schema_version": 1, **document}).encode()
    path = base / f"{key}.json"
    path.write_bytes(raw)
    return {"path": path.name, "sha256": hashlib.sha256(raw).hexdigest()}


def prepare(
    base,
    *,
    protocol_edit=None,
    declaration_edit=None,
    acquisition_edit=None,
    settings_edit=None,
):
    # Synthetic documents exercise the physical checker; no instrument connection.
    settings = {
        "operating_regime": "test-fixture",
        "passport_sha256": "a" * 64,
        "temperature_domain_K": [3, 300],
        "start_goal_K": [299, 301],
        "minimum_goal_K": [3, 4],
        "end_goal_K": [3, 4],
        "maximum_end_above_minimum_K": "1/10",
        "heater_branches": {"A": ["UA", "IA"], "B": ["UB", "IB"]},
        "object_storage_nodes": {"obj": "Tf"},
        "stage_storage_nodes": {"stage": "T2"},
        "cadence_limits_s": {"T2": "1/10"},
        "maximum_residual_heater_W": "1/10",
        "maximum_branch_residual_W": {"A": "1/20", "B": "1/20"},
    } | (settings_edit or {})
    limits = {
        "temperature_band_K": [3, 302],
        "maximum_span_K": 20,
        "maximum_T2_mean_half_width_K": "1/100",
        "maximum_capacity_half_width_W": "1/10",
    }
    scope = {"run_id": "dry-run", "assembly_id": "test-assembly"}
    endpoint = FIXTURE_EPOCH
    journal = {
        **scope,
        "snapshot": {
            "clock": {"acquisition_started_utc": endpoint, "epoch_utc": endpoint}
        },
        "records": [
            {"channel": "T2", "quality": quality, "t_s": time, "aperture_start_s": time}
            for quality, time in [
                ("bad", "1/10"),
                ("good", 1),
                ("good", 2),
                ("bad", "12/5"),
            ]
        ]
        + [{"channel": "other", "t_s": 30, "aperture_start_s": 30, "quality": "good"}],
    }
    journal_sha = descriptor(base, "journal", journal)["sha256"]
    protocol = {
        "origin": "physical",
        **scope,
        "temperature_coordinate": "T2",
        "plan_settings": deepcopy(settings),
        "normalization_recipes": {"primary": FIXTURE_RECIPES[0], "external": []},
        "window_size_s": "1",
        "window_defaults": limits,
        "window_overrides": {"1": {"id": "middle", "maximum_span_K": 15}},
    }
    if protocol_edit:
        protocol_edit(protocol)
    p = descriptor(base, "schedule", protocol)
    declaration = {
        **scope,
        "protocol_sha256": p["sha256"],
        "authority": "synthetic-registry",
        "record_id": "register-5",
        "registered_utc": "2026-12-11T03:00:00.123456788+03:00",
    } | (declaration_edit or {})
    d = descriptor(base, "registered", declaration)
    acquisition = {
        **scope,
        "journal_sha256": journal_sha,
        "authority": "synthetic-log",
        "record_id": "record-8",
        "acquisition_started_utc": endpoint,
    } | (acquisition_edit or {})
    e = descriptor(base, "acquired", acquisition)
    plan = {
        "origin": "physical",
        "run_id": scope["run_id"],
        "temperature_coordinate": "T2",
        **settings,
        "journal_sha256": journal_sha,
        "schedule_protocol_sha256": p["sha256"],
        "schedule_declaration_sha256": d["sha256"],
        "window_s": ["1/10", "12/5"],
        "windows": [
            limits | {"id": "window-0", "window_s": ["1/10", "11/10"]},
            limits
            | {"id": "middle", "window_s": ["11/10", "21/10"], "maximum_span_K": 15},
            limits | {"id": "window-2", "window_s": ["21/10", "12/5"]},
        ],
    }
    return (
        plan,
        {"schedule_protocol": p, "schedule_declaration": d, "acquisition_receipt": e},
        journal,
    )


def test_first_and_last_bad_samples_and_rational_grid_with_short_final_window(tmp_path):
    plan, evidence, journal = prepare(tmp_path)
    report = physical_schedule(tmp_path, plan, evidence, journal)
    assert report["primary_T2_records"] == 4
    assert report["primary_T2_span_s"] == (Fraction(1, 10), Fraction(12, 5))
    assert (
        report["acquisition_receipt_sha256"]
        == evidence["acquisition_receipt"]["sha256"]
    )
    assert (
        report["timeline_trust"]
        == "external_registry_authenticity_and_acquisition_clock_required"
    )
    assert physical_schedule(tmp_path, {"origin": "test_only"}, {}, {}) is None


@pytest.mark.parametrize("side", [0, 1])
def test_trimming_including_bad_edges_rejected(tmp_path, side):
    plan, evidence, journal = prepare(tmp_path)
    plan["window_s"][side] = [1, 2][side]
    with pytest.raises(ValueError, match="first through last"):
        physical_schedule(tmp_path, plan, evidence, journal)


def test_full_per_index_settings_without_defaults(tmp_path):
    def per_index(protocol):
        defaults = protocol.pop("window_defaults")
        overrides = protocol["window_overrides"]
        protocol["window_overrides"] = {
            str(i): defaults | overrides.get(str(i), {}) for i in range(3)
        }

    plan, evidence, journal = prepare(tmp_path, protocol_edit=per_index)
    assert physical_schedule(tmp_path, plan, evidence, journal)["window_size_s"] == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda window: window.update(id="post-hoc"),
        lambda window: window.update(window_s=[1, "21/10"]),
        lambda window: window.update(maximum_span_K=16),
        lambda window: window.update(
            maximum_T2_mean_half_width_K="0.0100000000000000000001"
        ),
    ],
)
def test_grid_and_limits_reproduced_from_protocol(tmp_path, mutate):
    plan, evidence, journal = prepare(tmp_path)
    mutate(plan["windows"][1])
    with pytest.raises(ValueError, match="window 1 differs"):
        physical_schedule(tmp_path, plan, evidence, journal)


@pytest.mark.parametrize(
    "options, message",
    [
        (
            {"declaration_edit": {"registered_utc": "2026-12-11T00:00:00.123456789Z"}},
            "strictly before",
        ),
        ({"declaration_edit": {"registered_utc": "2026-12-11T00:00:00"}}, "timezone"),
        (
            {"declaration_edit": {"registered_utc": "2026-12-11T00:00:00+01:60"}},
            "timezone",
        ),
        (
            {"declaration_edit": {"registered_utc": "2026-12-11T00:00:00-00:00"}},
            "timezone",
        ),
        ({"declaration_edit": {"assembly_id": "wrong"}}, "differs from the journal"),
        ({"acquisition_edit": {"journal_sha256": "f" * 64}}, "does not bind"),
        (
            {"acquisition_edit": {"acquisition_started_utc": "2026-12-12T00:00:00Z"}},
            "differs from the journal clock",
        ),
        ({"settings_edit": {"minimum_goal_K": [3, 5]}}, "3–4 K"),
        ({"settings_edit": {"end_goal_K": [2, 3]}}, "3–4 K"),
        ({"settings_edit": {"start_goal_K": [40, 50]}}, "300 K start"),
        ({"settings_edit": {"start_goal_K": [3, 300]}}, "300 K start"),
        (
            {"settings_edit": {"maximum_branch_residual_W": None}},
            "total and per-branch",
        ),
    ],
)
def test_independent_receipts_and_physical_scope(tmp_path, options, message):
    plan, evidence, journal = prepare(tmp_path, **options)
    with pytest.raises(ValueError, match=message):
        physical_schedule(tmp_path, plan, evidence, journal)


def test_cadence_may_not_be_revised_after_acquisition(tmp_path):
    plan, evidence, journal = prepare(tmp_path)
    plan["cadence_limits_s"] = {"T2": "1/5"}
    with pytest.raises(ValueError, match="pre-acquisition protocol"):
        physical_schedule(tmp_path, plan, evidence, journal)


def test_primary_utc_epoch_cross_check_and_tamper(tmp_path):
    plan, evidence, journal = prepare(tmp_path)
    with pytest.raises(ValueError, match="absolute UTC epoch"):
        check_schedule(
            tmp_path, plan, evidence, journal, replayed_recipes=FIXTURE_RECIPES
        )
    journal["snapshot"]["clock"]["epoch_utc"] = "2026-12-01T00:00:00Z"
    with pytest.raises(ValueError, match="differs from the verified replay"):
        physical_schedule(tmp_path, plan, evidence, journal)
    with pytest.raises(ValueError, match="precedes the attested start"):
        check_schedule(
            tmp_path,
            plan,
            evidence,
            journal,
            effective_t0_utc=journal["snapshot"]["clock"]["epoch_utc"],
            replayed_recipes=FIXTURE_RECIPES,
        )
    (tmp_path / evidence["schedule_declaration"]["path"]).write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        physical_schedule(tmp_path, plan, evidence, journal)


def test_timeline_requires_separate_declaration_and_acquisition_artifacts(tmp_path):
    plan, evidence, journal = prepare(tmp_path)
    evidence["acquisition_receipt"] = evidence["schedule_declaration"]
    with pytest.raises(ValueError, match="separate artifacts"):
        physical_schedule(tmp_path, plan, evidence, journal)


@pytest.mark.parametrize("replayed", [("d" * 64, ()), ("c" * 64, ("d" * 64,))])
def test_post_acquisition_source_cannot_change_the_frozen_recipe(tmp_path, replayed):
    plan, evidence, journal = prepare(tmp_path)
    with pytest.raises(ValueError, match="normalization recipes differ"):
        check_schedule(
            tmp_path,
            plan,
            evidence,
            journal,
            effective_t0_utc=FIXTURE_EPOCH,
            replayed_recipes=replayed,
        )
