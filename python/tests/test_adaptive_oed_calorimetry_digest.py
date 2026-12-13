"""Frozen shadow calorimetry binds its inputs separately from the active fit."""

from __future__ import annotations

import csv
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formal.adaptive_oed.replay import run_journal_shadow_replay_objects
from test_adaptive_oed_pr25_regressions import (
    _build_4node_isothermal_journal_and_passport,
)


def _measurement_fixture():
    return _build_4node_isothermal_journal_and_passport(
        t_end_s=36, dt_s=1.0, rate_k_per_s=0.1, include_t_heater=True,
    )


def test_heater_measurement_changes_calorimetry_digest_only(tmp_path):
    journal, passport = _measurement_fixture()
    shifted = deepcopy(journal)
    for row in shifted["records"]:
        if row["channel"] == "T_heater":
            row["value"] += 0.1
    summaries, residuals = [], []
    for label, inputs in (("original", journal), ("shifted", shifted)):
        dest = tmp_path / label
        summary = run_journal_shadow_replay_objects(inputs, passport, dest)
        summaries.append(summary)
        receipt = json.loads((dest / "receipt.json").read_text())
        assert receipt["calorimetry_inputs_digest"] == summary["calorimetry_inputs_digest"]
        assert receipt["calorimetry_arrival_basis"] == "journal_v1_declared_availability_only"
        with (dest / "window_residuals.csv").open(newline="", encoding="utf-8") as file:
            residuals.append(next(csv.DictReader(file)))

    a, b = summaries
    assert a["journal_prefix_sha256"] == b["journal_prefix_sha256"]
    assert a["online"] == b["online"]
    assert a["retrospective"] == b["retrospective"]
    assert a["calorimetry_inputs_digest"] != b["calorimetry_inputs_digest"]
    assert residuals[0]["node0_source"] == residuals[1]["node0_source"] == "measured_t_heater"
    assert residuals[0]["oed2_qc_minus_b_obj_w"] != residuals[1]["oed2_qc_minus_b_obj_w"]


@pytest.mark.parametrize("clock", ["availability", "arrival"])
def test_cutoff_precedes_calorimetry_support_and_interpolation(tmp_path, clock):
    journal, passport = _measurement_fixture()
    cutoff = 24.0
    early_index = next(i for i, row in enumerate(journal["records"]) if row["channel"] == "T_heater" and row["t_s"] == 2.0)
    late_s = math.nextafter(cutoff, math.inf)
    arrivals = [float(row["available_at_s"]) for row in journal["records"]]
    if clock == "availability":
        journal["records"][early_index]["available_at_s"] = late_s
    else:
        arrivals[early_index] = late_s
    changed = deepcopy(journal)
    changed["records"][early_index].update(quality="bad", value=None)

    summaries, rows = [], []
    for label, inputs in (("original", journal), ("changed", changed)):
        dest = tmp_path / label
        summaries.append(run_journal_shadow_replay_objects(
            inputs, passport, dest, cooldown_end_s=cutoff, record_arrival_times_s=arrivals,
        ))
        rows.append((dest / "window_residuals.csv").read_bytes())

    assert summaries[0]["calorimetry_inputs_digest"] == summaries[1]["calorimetry_inputs_digest"]
    # A bad conversion sampled in the first window cannot invalidate its support retroactively.
    assert rows[0] == rows[1]
    assert b"measured_t_heater" in rows[0]
    assert summaries[0]["calorimetry_arrival_basis"] == "caller_arrival_timestamps"
    uncut = run_journal_shadow_replay_objects(changed, passport, tmp_path / "uncut")
    assert uncut["calorimetry_inputs_digest"] != summaries[0]["calorimetry_inputs_digest"]


def test_raw_current_is_bound_when_derived_power_is_unchanged(tmp_path):
    journal, passport = _measurement_fixture()
    changed = deepcopy(journal)
    for row in changed["records"]:
        if row["channel"] == "I_A":
            row["value"] = 0.01  # U_A remains zero, so every reconstructed P_A still equals zero.
    a = run_journal_shadow_replay_objects(journal, passport, tmp_path / "a")
    b = run_journal_shadow_replay_objects(changed, passport, tmp_path / "b")
    assert a["journal_prefix_sha256"] == b["journal_prefix_sha256"]
    assert a["calorimetry_inputs_digest"] != b["calorimetry_inputs_digest"]


def test_real_midpoint_heater_is_not_reported_as_measured(tmp_path):
    journal, passport = _measurement_fixture()
    journal["origin"]["kind"] = "external"
    journal["snapshot"]["calibration"]["aperture_assumption"] = "unverified midpoint"
    journal["channels"]["T_heater"]["aperture_model"] = "effective_midpoint"
    passport["field_correction"]["status"] = "validated"
    passport["status"] = "owner_accepted"
    result = run_journal_shadow_replay_objects(journal, passport, tmp_path)
    assert result["windows_sealed"] > 0
    with (tmp_path / "window_residuals.csv").open(newline="", encoding="utf-8") as file:
        assert {row["node0_source"] for row in csv.DictReader(file)} == {"inferred_unified_cartridge"}
