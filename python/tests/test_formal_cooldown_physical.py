"""Generated tabular acquisition through the physical checker, with no lab data."""

import json
from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_cooldown_plot import BRANCHES, descriptor, heater_certificate, samples
from test_formal_cooldown_provenance import descriptor as file_descriptor
from test_formal_planned_family import write

from cvtl_v2._c1_tabular import adapt_tabular_to_journal

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.holdout.cooldown_plot import audit
    from formal.holdout.stationary_plot_sources import PlotSources
    from tools.contact_flow.examples import analytic_case


WINDOW = [0, 256]
EPOCH = "2026-01-01T00:00:00Z"
SCOPE = {
    "run_id": "generated-physical-contract",
    "assembly_id": "generated-test-assembly",
}
UNITS = {"T2": "K", "Tf": "K", "UA": "V", "IA": "A", "UB": "V", "IB": "A"}


def readings(t, warm_K):
    # All decimal numbers, including the measured temperatures, are exact binary fractions.
    return {
        "T2": warm_K - (warm_K - 3.5) * t / 256,
        "Tf": 260 - t,
        "UA": 1,
        "UB": 1,
        "IA": 0.25,
        "IB": 0.25,
    }


def capture_table(base, passport, warm_K):
    raw = base / "generated.tsv"
    ticks = range(257)
    raw.write_text(
        "time\t"
        + "\t".join(UNITS)
        + "\n"
        + "".join(
            "\t".join(
                map(str, [t, *(readings(t, warm_K)[channel] for channel in UNITS)])
            )
            + "\n"
            for t in ticks
        )
    )
    mapping = {
        **SCOPE,
        "time_unit": "s",
        "time_column": "time",
        "origin": {
            "kind": "external",
            "description": "generated tabular regression fixture",
            "physical_acquisition_id": "generated-data-only",
        },
        "snapshot": {
            "assembly": SCOPE["assembly_id"],
            "scheme": "generated",
            "software": "generated fixture",
            "calibration": {"aperture": "point"},
            "clock": {
                "epoch": "test clock",
                "epoch_utc": EPOCH,
                "acquisition_started_utc": EPOCH,
                "unit": "s",
                "monotonic": True,
            },
        },
        "channels": {
            ch: {
                "column": ch,
                "unit": unit,
                "location": ch,
                "reconstruction": "linear",
                "aperture_model": "point",
                "aperture_s": 0,
                "max_gap_s": 1,
            }
            for ch, unit in UNITS.items()
        },
    }
    map_path = base / "mapping.json"
    map_sha = write(map_path, mapping)
    normalized = base / "normalized.json"
    adapt_tabular_to_journal(raw, map_path, normalized)
    journal = file_descriptor(normalized)
    raw_descriptor = file_descriptor(raw)
    receipt = descriptor(
        base,
        "normalization.json",
        {
            "input_format": "tabular",
            "settings": {},
            "input_sha256": {
                "input": raw_descriptor["sha256"],
                "mapping": map_sha,
                "passport": passport["sha256"],
            },
            "output_sha256": {"normalized-journal.json": journal["sha256"]},
        },
    )
    return journal, {
        "journal_sha256": journal["sha256"],
        "raw": raw_descriptor,
        "mapping": {"path": map_path.name, "sha256": map_sha},
        "receipt": receipt,
    }


def physical_fixture(base, *, warm_K=300, ended_utc="2026-01-01T00:04:16Z"):
    _, assembly = analytic_case()
    assembly.update(
        assembly_id=SCOPE["assembly_id"], status="owner_accepted", start_s=0, end_s=256
    )
    assembly["parts"][0].update(
        mass_kg=1,
        model={"kind": "constant_cp", "cp_J_kg_K": 2, "T_min_K": 3, "T_max_K": 300},
    )
    assembly["branches"] = [
        {
            "id": branch,
            "voltage_channel": voltage,
            "current_channel": current,
            "current_sign": 1,
            "physical_boundary": "heater_sense",
        }
        for branch, (voltage, current) in BRANCHES.items()
    ]
    passport = descriptor(base, "passport.json", assembly)
    settings = {
        "operating_regime": "generated-measured-heating",
        "passport_sha256": passport["sha256"],
        "temperature_domain_K": [3, 300],
        "start_goal_K": [299, 301],
        "minimum_goal_K": [3, 4],
        "end_goal_K": [3, 4],
        "maximum_end_above_minimum_K": "0.1",
        "heater_branches": BRANCHES,
        "stage_storage_nodes": {"stage2": "T2"},
        "object_storage_nodes": {"object": "Tf"},
        "cadence_limits_s": dict.fromkeys(UNITS, 1),
    }
    limits = {
        "temperature_band_K": [3, 300],
        "maximum_span_K": 297,
        "maximum_T2_mean_half_width_K": 0,
        "maximum_capacity_half_width_W": 0,
    }
    protocol = descriptor(
        base,
        "schedule.json",
        {
            **SCOPE,
            "origin": "physical",
            "temperature_coordinate": "T2",
            "plan_settings": settings,
            "window_size_s": 256,
            "window_defaults": limits,
        },
    )
    registered = descriptor(
        base,
        "declaration.json",
        {
            **SCOPE,
            "protocol_sha256": protocol["sha256"],
            "authority": "generated registry",
            "record_id": "generated-registration",
            "registered_utc": "2025-12-31T23:59:59Z",
        },
    )
    journal, source = capture_table(base, passport, warm_K)
    journal_sha = journal["sha256"]
    acquired = descriptor(
        base,
        "acquisition.json",
        {
            **SCOPE,
            "authority": "generated acquisition log",
            "record_id": "generated-start",
            "journal_sha256": journal_sha,
            "acquisition_started_utc": EPOCH,
            "cooldown_ended_utc": ended_utc,
        },
    )
    identifier = "window-0"
    plan = descriptor(
        base,
        "plan.json",
        {
            **settings,
            "origin": "physical",
            "run_id": SCOPE["run_id"],
            "temperature_coordinate": "T2",
            "schedule_protocol_sha256": protocol["sha256"],
            "schedule_declaration_sha256": registered["sha256"],
            "journal_sha256": journal_sha,
            "window_s": WINDOW,
            "windows": [limits | {"id": identifier, "window_s": WINDOW}],
        },
    )
    scope = {
        "plan_sha256": plan["sha256"],
        "origin": "physical",
        "passport_sha256": passport["sha256"],
        "journal_sha256": journal_sha,
        "operating_regime": settings["operating_regime"],
        "id": identifier,
        "window_s": WINDOW,
    }
    ticks = range(257)
    thermometers = {}
    stage_rate = str((Fraction(warm_K) - Fraction("3.5")) / 256)
    for channel, rate in (("T2", stage_rate), ("Tf", 1)):
        thermo = descriptor(
            base,
            f"{channel}.json",
            {
                "temperature_coordinate": channel,
                "journal_sha256": journal_sha,
                "rate_domain_s": WINDOW,
                "rate_bound_K_per_s": rate,
                "samples": samples(
                    ticks,
                    [readings(t, warm_K)[channel] for t in ticks],
                    "temperature_K",
                    "reading_error_K",
                ),
                "windows": [
                    {
                        "window_s": WINDOW,
                        "temperature_band_K": limits["temperature_band_K"],
                        "maximum_span_K": limits["maximum_span_K"],
                        "include_mean": True,
                    }
                ],
            },
        )
        thermometers[channel] = thermo | {
            "source_journal_sha256": journal_sha,
            "temperature_coordinate": channel,
        }
    heater = heater_certificate(base, identifier, journal_sha, WINDOW, 0.25)
    heater_path = base / heater["path"]
    energy = json.loads(heater_path.read_bytes())
    energy["origin"] = "physical"
    for branch in energy["branches"]:
        for role in ("voltage", "current"):
            channel = branch["segments"][0][role]
            channel["samples"] = samples(
                ticks,
                [readings(t, warm_K)[channel["channel"]] for t in ticks],
                "reading",
                "reading_error",
            )
    heater["sha256"] = write(heater_path, energy)
    storage = {
        f"{role}_storage": [
            {
                "id": node,
                "thermometer": thermometers[channel],
                "capacity_J_per_K": [capacity, capacity],
                "capacity_calibration_id": f"generated-{node}",
                "calibration_temperature_K": [3, 300],
            }
        ]
        for role, node, channel, capacity in (
            ("object", "object", "Tf", 2),
            ("stage", "stage2", "T2", 3),
        )
    }
    ids, witnesses = {}, {}
    for role, key in (
        ("unloaded_stage1", "stage1_unloaded_evidence_id"),
        ("storage_inventory", "storage_inventory_evidence_id"),
        ("calibration_and_acquisition", "calibration_and_acquisition_evidence_id"),
    ):
        ids[key] = f"generated-{role}"
        witnesses[role] = {
            "evidence_id": ids[key],
            "source": descriptor(
                base,
                f"{role}.json",
                {
                    "synthetic_witness": role,
                    "run_id": SCOPE["run_id"],
                },
            ),
        }
    conditions = descriptor(
        base,
        "conditions.json",
        {
            **scope,
            **storage,
            "authority": "generated reviewer",
            "witnesses": witnesses,
            "thermometer_sha256": thermometers["T2"]["sha256"],
            "heater_sha256": heater["sha256"],
        },
    )
    qualification = descriptor(
        base,
        "qualification.json",
        {
            **scope,
            **storage,
            **ids,
            "physical_conditions": conditions,
            "band_thermometer": thermometers["T2"],
            "heater_energy": heater,
        },
    )
    evidence = descriptor(
        base,
        "evidence.json",
        {
            "origin": "physical",
            "plan_sha256": plan["sha256"],
            "passport": passport,
            "journal": journal,
            "acquisition_sources": [source],
            "schedule_protocol": protocol,
            "schedule_declaration": registered,
            "acquisition_receipt": acquired,
            "observations": [{"id": identifier, "qualification": qualification}],
        },
    )
    return base / plan["path"], base / evidence["path"]


def test_generated_full_acquisition_through_physical_contract(tmp_path):
    result = audit(*physical_fixture(tmp_path))
    assert result["full_cooldown_status"] == "qualified"
    assert result["physical_schedule"]["primary_T2_records"] == 257
    assert result["planned_heating_regime"] == "measured_heating"
    assert result["full_capacity_status"] == {"N": "qualified"}
    assert result["minimum_T2_K"] == (Fraction(7, 2), Fraction(7, 2))
    (point,) = result["rows"]
    assert point["T2_mean_K"] == (Fraction("151.75"), Fraction("151.75"))
    # H_heater = 128 J, object loses 512 J and stage loses 889.5 J in 256 s.
    power = Fraction("1529.5") / 256
    assert point["N_W"] == (power, power)
    assert set(point["physical_conditions"]["witness_sha256"]) == {
        "unloaded_stage1",
        "storage_inventory",
        "calibration_and_acquisition",
    }
    assert {q["channel"] for q in point["raw_measurements"]} == set(UNITS)
    assert all(
        q["good_sample_count"] == 257
        and q["maximum_observed_gap_s"] == 1
        and q["enforced"]
        and q["status"] == "qualified"
        for q in point["raw_measurements"]
    )
    assert result["recorded_T2_time_coverage"]["time_fraction"] == 1
    assert result["coverage"]["N"]["time_fraction"] == 1


def test_approved_window_start_does_not_certify_an_unvisited_300_K(tmp_path):
    result = audit(*physical_fixture(tmp_path, warm_K=299.5))
    assert result["start_T2_K"] == (Fraction("299.5"), Fraction("299.5"))
    assert result["minimum_goal_status"] == "within"
    assert result["full_cooldown_status"] == "unresolved"
    assert result["full_cooldown_missing"] == [
        "start temperature is not certified to reach 300 K"
    ]
    assert len(result["rows"]) == 1
    assert result["full_capacity_status"] == {"N": "unresolved"}


@pytest.mark.parametrize("ended_utc", [None, "2026-01-01T00:04:17Z"])
def test_last_primary_temperature_must_match_attested_cooldown_end(tmp_path, ended_utc):
    result = audit(*physical_fixture(tmp_path, ended_utc=ended_utc))
    assert result["minimum_T2_K"] == (Fraction("3.5"), Fraction("3.5"))
    assert result["full_cooldown_status"] == "unresolved"
    assert result["full_cooldown_missing"] == [
        "attested cooldown end does not match the final primary T2 reading"
    ]


@pytest.mark.parametrize("certificate_kind", ["T2", "heater"])
def test_linked_external_journal_cannot_replace_primary_readings(
    tmp_path, certificate_kind
):
    _, evidence_path = physical_fixture(tmp_path)
    evidence = json.loads(evidence_path.read_bytes())
    primary = evidence["journal"]
    primary_path = tmp_path / primary["path"]
    external = json.loads(primary_path.read_bytes())
    external["origin"]["physical_acquisition_id"] = "different-linked-source"
    for row in external["records"]:
        if row["channel"] == "T2":
            row["value"] = 250
        if row["channel"] == "IA":
            row["value"] = 0
    external_path = tmp_path / "different-journal.json"
    external_sha = write(external_path, external)
    sources = PlotSources(
        tmp_path,
        {primary["sha256"]: primary_path, external_sha: external_path},
        {primary["sha256"], external_sha},
        origin="physical",
        primary=(primary["sha256"], SCOPE["run_id"]),
        cooldown=True,
        cadence_limits=dict.fromkeys(UNITS, 1),
    )
    observation = json.loads((tmp_path / "qualification.json").read_bytes())
    if certificate_kind == "T2":
        original = observation["band_thermometer"]
        doc = json.loads((tmp_path / original["path"]).read_bytes())
        doc["journal_sha256"] = external_sha
        for sample in doc["samples"]:
            sample["temperature_K"] = 250
        linked = descriptor(tmp_path, "external.json", doc) | {
            "source_journal_sha256": external_sha,
            "temperature_coordinate": "T2",
        }
        with pytest.raises(ValueError, match="T2:.*authoritative source journal"):
            sources.thermometer(linked, WINDOW)
    else:
        original = observation["heater_energy"]
        doc = json.loads((tmp_path / original["path"]).read_bytes())
        doc["source_journal_sha256"] = external_sha
        for branch in doc["branches"]:
            for segment in branch["segments"]:
                if segment["current"]["channel"] == "IA":
                    for sample in segment["current"]["samples"]:
                        sample["reading"] = 0
        linked = descriptor(tmp_path, "external.json", doc) | {
            "source_journal_sha256": external_sha,
        }
        with pytest.raises(ValueError, match="UA:.*authoritative source journal"):
            sources.heater(
                linked, {key: tuple(value) for key, value in BRANCHES.items()}
            )
