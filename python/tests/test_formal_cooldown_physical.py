"""Generated tabular acquisition through the physical checker, with no lab data."""

import json
from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_cooldown_plot import BRANCHES, descriptor, heater_certificate, samples
from test_formal_cooldown_provenance import descriptor as file_descriptor
from test_formal_planned_family import write

from cvtl_v2._c1_tabular import adapt_tabular_to_journal
from cvtl_v2.c1 import run_c1_pipeline

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.holdout.cooldown_background import CORRECTION_MODEL
    from formal.holdout.cooldown_plot import audit
    from formal.holdout.cooldown_provenance import normalization_recipe_sha256
    from formal.holdout.stationary_plot_sources import PlotSources
    from tools.contact_flow.examples import analytic_case


WINDOW = [0, 256]
EPOCH = "2026-01-01T00:00:00Z"
SCOPE = {
    "run_id": "generated-physical-contract",
    "assembly_id": "generated-test-assembly",
}
UNITS = {"T2": "K", "Tf": "K", "UA": "V", "IA": "A", "UB": "V", "IB": "A"}


def readings(t, warm_K, current=0.25):
    # All decimal numbers, including the measured temperatures, are exact binary fractions.
    return {
        "T2": warm_K - (warm_K - 3.5) * t / 256,
        "Tf": 260 - t,
        "UA": 1,
        "UB": 1,
        "IA": current,
        "IB": current,
    }


def table_mapping(*, reference=False, epoch=EPOCH):
    units = UNITS | {"T1": "K", "screen": "K"}
    if reference:
        units["B_ref"] = "W"
    return {
        **SCOPE,
        "run_id": "independent-anchor-fit" if reference else SCOPE["run_id"],
        "time_unit": "s",
        "time_column": "time",
        "origin": {
            "kind": "external",
            "description": "generated tabular regression fixture",
            "physical_acquisition_id": "generated-anchor-data"
            if reference
            else "generated-data-only",
        },
        "snapshot": {
            "assembly": SCOPE["assembly_id"],
            "scheme": "generated",
            "software": "generated fixture",
            "calibration": {"aperture": "point"},
            "clock": {
                "epoch": "test clock",
                **(
                    {"epoch_utc": epoch, "acquisition_started_utc": epoch}
                    if epoch is not None
                    else {}
                ),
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
            for ch, unit in units.items()
        },
    }


def capture_table(
    base,
    passport,
    warm_K,
    *,
    free_cooling=False,
    reference=False,
    epoch=EPOCH,
    delivery_column=None,
):
    folder = base / "anchor-capture" if reference else base
    folder.mkdir(exist_ok=True)
    raw = folder / "generated.tsv"
    mapping = table_mapping(reference=reference, epoch=epoch)
    units = mapping["channels"]
    columns = ["time", *units]
    if delivery_column == "delivered":
        columns.append("delivered")
    if delivery_column is not None:
        for channel in units.values():
            channel["availability_time_column"] = delivery_column

    def row(t):
        values = readings(t, warm_K, 0 if free_cooling else 0.25) | {
            "T1": 40,
            "screen": 75,
        }
        if reference:
            values.update(T2=3 + 297 * t / 256, Tf=4 + t, B_ref=0.25)
        result = [t, *(values[channel] for channel in units)]
        if delivery_column == "delivered":
            result.append(t + 1)
        return result

    ticks = range(257)
    raw.write_text(
        "\t".join(columns)
        + "\n"
        + "".join("\t".join(map(str, row(t))) + "\n" for t in ticks)
    )
    map_path = folder / "mapping.json"
    map_sha = write(map_path, mapping)
    raw_descriptor = file_descriptor(raw)
    if free_cooling or reference:
        output = folder / "c1"
        run_c1_pipeline(
            raw,
            base / passport["path"],
            output,
            input_format="tabular",
            mapping_path=map_path,
        )
        journal = file_descriptor(output / "normalized-journal.json")
        receipt = file_descriptor(output / "receipt.json")
    else:
        normalized = folder / "normalized.json"
        adapt_tabular_to_journal(raw, map_path, normalized)
        journal = file_descriptor(normalized)
        receipt = descriptor(
            folder,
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
        "mapping": file_descriptor(map_path),
        "receipt": receipt,
    }


def physical_fixture(
    base,
    *,
    warm_K=300,
    ended_utc="2026-01-01T00:04:16Z",
    free_cooling=False,
    anchor_epoch="2025-12-30T00:00:00Z",
    anchor_delivery="observed",
    adaptive=False,
):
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
        "operating_regime": "generated-free-cooling"
        if free_cooling
        else "generated-measured-heating",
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
    if free_cooling:
        anchor, anchor_source = capture_table(
            base,
            passport,
            warm_K,
            reference=True,
            epoch=anchor_epoch,
            delivery_column={"observed": "delivered", "alias": "time"}.get(
                anchor_delivery
            ),
        )
        frozen_anchors = {
            "id": "generated-constant-background",
            "temperature_coordinate": "T2",
            "domain_K": [3, 300],
            "slope_W_per_K": 0,
            "anchors": [
                {
                    "temperature_K": temp,
                    "temperature_error_K": 0,
                    "reference_background_W": ["15/64", "17/64"],
                }
                for temp in (3, 300)
            ],
        }
        anchor_scope = {
            "origin": "physical",
            "passport_sha256": passport["sha256"],
            "reference_regime": "generated-reference",
            "independent_evidence_id": "generated-fit",
            "calibration": frozen_anchors,
        }
        archive_evidence = {}
        if anchor_delivery == "attested":
            claims = {
                "raw_sha256": anchor_source["raw"]["sha256"],
                "available_by_utc": "2025-12-30T00:04:16.125Z",
                "authority": "synthetic archive custodian",
                "record_id": "generated-archive-receipt",
            }
            archive_evidence["archive_availability"] = {
                **claims,
                "source": descriptor(base, "custody-receipt.json", claims),
            }
        anchor_qualification = descriptor(
            base,
            "anchor-qualification.json",
            {
                **anchor_scope,
                **archive_evidence,
                "journal_sha256": anchor["sha256"],
                "authority": "generated independent metrology",
                "source": descriptor(
                    base,
                    "anchor-witness.json",
                    {"claim": "generated constant reference bands"},
                ),
                "anchor_records": [
                    {
                        "time_s": t,
                        "background_channel": "B_ref",
                        "background_error_W": "1/64",
                    }
                    for t in WINDOW
                ],
            },
        )
        background = descriptor(
            base,
            "anchor-calibration.json",
            {
                **anchor_scope,
                "operating_regime": settings["operating_regime"],
                "correction_model": CORRECTION_MODEL,
                "source": anchor,
                "source_acquisition": anchor_source,
                "anchor_qualification": anchor_qualification,
            },
        )
        settings.update(
            maximum_residual_heater_W=".01",
            maximum_branch_residual_W={"A": ".005", "B": ".005"},
            Q2={
                "maximum_half_width_W": "1/64",
                "reference_regime": anchor_scope["reference_regime"],
                "calibration_sha256": background["sha256"],
            },
        )
    limits = {
        "temperature_band_K": [3, 300],
        "maximum_span_K": 297,
        "maximum_T2_mean_half_width_K": 0,
        "maximum_capacity_half_width_W": 0,
    }
    window_policy = {"window_size_s": 256}
    if adaptive:
        window_policy = {
            "adaptive_window_policy": {
                "minimum_s": 256,
                "maximum_s": 512,
                "quantum_s": 1,
                "lookback_s": 5,
                "rate_margin_K_per_s": 0,
                "bands": [{
                    "temperature_band_K": [3, 310],
                    "maximum_span_K": 297,
                    "endpoint_error_J": 1,
                    "timing_coefficient_J_s_per_K": 0,
                    "power_floor_W": 0,
                    "capacity_error_J_per_K": 0,
                    "drift_W_per_s": 0,
                    "curve_slope_W_per_K": 0,
                }],
            },
        }
    protocol = descriptor(
        base,
        "schedule.json",
        {
            **SCOPE,
            "origin": "physical",
            "temperature_coordinate": "T2",
            "plan_settings": settings,
            "normalization_recipes": {
                "primary": normalization_recipe_sha256(
                    table_mapping(), "tabular", source_suffix=".tsv"
                ),
                "external": [],
            },
            **window_policy,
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
    journal, source = capture_table(base, passport, warm_K, free_cooling=free_cooling)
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
    current = 0 if free_cooling else 0.25
    heater = heater_certificate(base, identifier, journal_sha, WINDOW, current)
    heater_path = base / heater["path"]
    energy = json.loads(heater_path.read_bytes())
    energy["origin"] = "physical"
    for branch in energy["branches"]:
        for role in ("voltage", "current"):
            channel = branch["segments"][0][role]
            channel["samples"] = samples(
                ticks,
                [readings(t, warm_K, current)[channel["channel"]] for t in ticks],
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
    if free_cooling:
        integration = descriptor(
            base,
            "window-background.json",
            {
                "origin": "physical",
                "temperature_coordinate": "T2",
                "reference_regime": anchor_scope["reference_regime"],
                "thermometer": thermometers["T2"],
                "cell_edges_s": WINDOW,
                "calibration": frozen_anchors,
            },
        )
        ids["background_applicability_evidence_id"] = "generated-actual-to-reference"
        witnesses["background_applicability"] = {
            "evidence_id": ids["background_applicability_evidence_id"],
            "source": descriptor(
                base,
                "anchor-applicability.json",
                {"claim": "generated transfer to this cooldown"},
            ),
        }
        ids["heater_off_evidence_id"] = "generated-commands"
        witnesses["heater_off"] = {
            "evidence_id": ids["heater_off_evidence_id"],
            "source": descriptor(
                base, "off-commands.json", {"generated_command": "OFF A and B"}
            ),
            "branches": {
                branch: {
                    "evidence_id": f"generated-off-{branch}",
                    "source": descriptor(
                        base,
                        f"off-{branch}.json",
                        {"branch": branch, "generated_off": True},
                    ),
                }
                for branch in BRANCHES
            },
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
            **(
                {"reference_background_sha256": integration["sha256"]}
                if free_cooling
                else {}
            ),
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
            **({"reference_background": integration} if free_cooling else {}),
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
            **({"background_calibration": background} if free_cooling else {}),
            "schedule_protocol": protocol,
            "schedule_declaration": registered,
            "acquisition_receipt": acquired,
            "observations": [{"id": identifier, "qualification": qualification}],
        },
    )
    return base / plan["path"], base / evidence["path"]


@pytest.mark.parametrize("adaptive", [False, True])
def test_generated_full_acquisition_through_physical_contract(tmp_path, adaptive):
    result = audit(*physical_fixture(tmp_path, adaptive=adaptive))
    assert result["full_cooldown_status"] == "qualified"
    assert result["physical_schedule"]["primary_T2_records"] == 257
    if adaptive:
        schedule = result["physical_schedule"]
        assert schedule["window_policy"] == "adaptive"
        assert schedule["window_forecast"][0]["planning_status"] == "rate_unavailable"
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


def test_physical_schedule_rejects_an_adaptive_window_limit_edit(tmp_path):
    plan_path, evidence = physical_fixture(tmp_path, adaptive=True)
    plan = json.loads(plan_path.read_text())
    plan["windows"][0]["maximum_span_K"] = 296
    report = json.loads(evidence.read_text())
    report["plan_sha256"] = write(plan_path, plan)
    write(evidence, report)
    with pytest.raises(ValueError, match="window 0 differs from adaptive replay"):
        audit(plan_path, evidence)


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


def test_free_cooling_replays_published_c1_receipt_and_sums_signed_storage(tmp_path):
    paths = physical_fixture(tmp_path, free_cooling=True)
    report = audit(*paths)
    assert report["full_cooldown_status"] == "qualified"
    assert report["planned_heating_regime"] == "free_cooling"
    assert report["full_capacity_status"]["N"] == "qualified"
    (point,) = report["rows"]
    assert point["T2_mean_K"] == (Fraction("151.75"),) * 2
    assert point["minimum_T2_K"] == (Fraction("3.5"),) * 2
    assert point["heater"]["branch_terminal_power_upper_W"] == {"A": 0, "B": 0}
    assert point["heater"]["heater_J"] == (0, 0)
    assert set(point["physical_conditions"]["branch_off_witness_sha256"]) == {"A", "B"}
    assert point["storage_J"] == {
        "object": (-512, -512),
        "stage": (Fraction("-889.5"),) * 2,
    }
    assert point["N_W"] == (Fraction("1401.5") / 256,) * 2
    receipt = tmp_path / "c1/receipt.json"
    assert (
        report["physical_acquisitions"][report["journal_sha256"]]["receipt_sha256"]
        == file_descriptor(receipt)["sha256"]
    )
    assert "c1-summary.json" in json.loads(receipt.read_bytes())["output_sha256"]
    assert report["full_capacity_status"]["Q2"] == "qualified"
    (reference_point,) = report["Q2_rows"]
    n = Fraction("1401.5") / 256
    assert reference_point["Q2_W"] == (n + Fraction(15, 64), n + Fraction(17, 64))
    correction = reference_point["Q2_reference_correction"]
    assert correction["correction_J"] == (60, 68)
    assert correction["independent_run_id"] == "independent-anchor-fit"
    assert correction["independent_effective_t0_utc"] == "2025-12-30T00:00:00Z"
    assert correction["archive_availability_basis"] == "observed_delivery"
    assert correction["registered_utc"] == "2025-12-31T23:59:59Z"
    anchor_raw = tmp_path / "anchor-capture/generated.tsv"
    assert correction["independent_raw_sha256"] == file_descriptor(anchor_raw)["sha256"]
    anchor_raw.rename(tmp_path / "withheld-reference.tsv")
    without_reference = audit(*paths)
    assert without_reference["full_capacity_status"] == {
        "N": "qualified",
        "Q2": "unresolved",
    }
    assert without_reference["Q2_rows"] == []
    assert without_reference["rows"][0]["N_W"] == (n, n)


@pytest.mark.parametrize(
    ("anchor_epoch", "anchor_delivery", "reason"),
    [
        ("2025-12-31T23:59:58Z", "observed", "256 s after registration"),
        (None, "observed", "no replayed UTC epoch"),
        ("2025-12-30T00:00:00Z", "alias", "no external archive availability receipt"),
        (
            "2025-12-30T00:00:00Z",
            "unobserved",
            "no external archive availability receipt",
        ),
    ],
)
def test_unavailable_anchor_chronology_withholds_only_q2(
    tmp_path, anchor_epoch, anchor_delivery, reason
):
    paths = physical_fixture(
        tmp_path,
        free_cooling=True,
        anchor_epoch=anchor_epoch,
        anchor_delivery=anchor_delivery,
    )
    report = audit(*paths)
    assert report["full_cooldown_status"] == "qualified"
    assert report["full_capacity_status"] == {"N": "qualified", "Q2": "unresolved"}
    assert report["Q2_rows"] == []
    (point,) = report["rows"]
    assert point["missing"] == []
    assert point["N_W"] == (Fraction(2803, 512),) * 2
    (missing,) = point["Q2_missing"]
    assert missing["field"] == "reference_background"
    assert reason in missing["reason"]


def test_external_archive_receipt_bounds_unobserved_delivery(tmp_path):
    paths = physical_fixture(tmp_path, free_cooling=True, anchor_delivery="attested")
    report = audit(*paths)
    assert report["full_capacity_status"] == {"N": "qualified", "Q2": "qualified"}
    (point,) = report["Q2_rows"]
    assert point["Q2_W"] == (Fraction(2923, 512), Fraction(2939, 512))
    correction = point["Q2_reference_correction"]
    assert correction["archive_availability_basis"] == "external_receipt"
    assert "independent_last_available_unix_s" not in correction
    assert (
        correction["independent_available_by_unix_s"]
        - correction["independent_availability_lower_bound_unix_s"]
    ) == Fraction(1, 8)
    assert (
        correction["archive_availability"]["source_sha256"]
        == file_descriptor(tmp_path / "custody-receipt.json")["sha256"]
    )
