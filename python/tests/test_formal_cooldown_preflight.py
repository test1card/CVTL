"""Reproduce the C1 preregistration checks and the late remapping counterexample."""

import csv
import json
from pathlib import Path

import pytest
from test_formal_cooldown_physical import physical_fixture, table_mapping
from test_formal_cooldown_provenance import descriptor
from test_formal_planned_family import write

from cvtl_v2._c1_cryodaq_v1 import adapt_cryodaq_v1_to_journal
from cvtl_v2.c1 import run_c1_pipeline
from cvtl_v2.contracts import ContractError

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from formal.holdout.cooldown_plot import audit
    from formal.holdout.cooldown_preflight import main, source_recipe, verify
    from formal.holdout.cooldown_provenance import normalization_recipe_sha256


def test_source_recipe_freezes_interpretation_but_not_acquisition_identity():
    def fingerprint(mapping, **options):
        return normalization_recipe_sha256(mapping, "tabular", **options)

    planned = table_mapping()
    before = fingerprint(planned, source_suffix=".tsv")
    acquired = table_mapping()
    acquired["snapshot"]["clock"].update(
        epoch_utc="2026-01-02T00:00:00Z", acquisition_started_utc="2026-01-02T00:00:00Z"
    )
    acquired["origin"]["physical_acquisition_id"] = "other-primary-capture"
    assert before == fingerprint(acquired, source_suffix=".tsv")
    assert before != fingerprint(acquired, source_suffix=".csv")
    acquired["delimiter"] = "\t"
    assert before == fingerprint(acquired)
    acquired["channels"]["T2"]["column"] = "spare"
    assert before != fingerprint(acquired)


def test_preflight_validates_the_free_cooldown_packet(tmp_path, capsys):
    physical_fixture(tmp_path, free_cooling=True)
    rule, passport, sources = (
        tmp_path / filename
        for filename in ("schedule.json", "passport.json", "sources.json")
    )
    mapping = tmp_path / "mapping.json"
    write(
        sources,
        {
            "schema_version": 1,
            "primary": {
                "path": "mapping.json",
                "input_format": "tabular",
                "source_suffix": ".tsv",
            },
            "external": [],
        },
    )
    main(["recipe", "tabular", str(mapping), "--source-suffix", ".tsv"])
    expected_digest = json.loads(rule.read_bytes())["normalization_recipes"]["primary"]
    assert capsys.readouterr().out.strip() == expected_digest
    main(["check", str(rule), str(passport), str(sources)])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "ready_for_registry"
    assert result["required_recording_units"]["T1"] == "K"
    assert result["required_recording_units"]["IB"] == "A"
    assert result["hardware_admission"] == "external_requirement"

    incomplete = json.loads(rule.read_bytes())
    candidate = json.loads(passport.read_bytes())
    candidate["field_correction"] = {
        "status": "test_only",
        "constant_W": 0,
        "source": "synthetic field correction",
    }
    incompatible = tmp_path / "incompatible-passport.json"
    checked_rule = tmp_path / "incompatible-schedule.json"
    incompatible_plan = incomplete | {
        "plan_settings": incomplete["plan_settings"]
        | {"passport_sha256": write(incompatible, candidate)}
    }
    write(checked_rule, incompatible_plan)
    with pytest.raises(ContractError, match="test_only passport or field correction"):
        verify(checked_rule, incompatible, sources)

    write(checked_rule, incomplete | {"window_overrides": {"0": {"id": "window-1"}}})
    with pytest.raises(ValueError, match="future default window ID"):
        verify(checked_rule, passport, sources)
    incomplete["plan_settings"]["cadence_limits_s"]["spare"] = -1
    write(rule, incomplete)
    with pytest.raises(ValueError, match="spare: a positive frozen cadence"):
        verify(rule, passport, sources)
    del incomplete["plan_settings"]["cadence_limits_s"]["spare"]
    del incomplete["plan_settings"]["cadence_limits_s"]["IB"]
    write(rule, incomplete)
    with pytest.raises(ValueError, match="IB: a positive frozen cadence"):
        verify(rule, passport, sources)


def test_late_sensor_remapping_is_refused_even_when_c1_replays_identical_bytes(
    tmp_path,
):
    plan_path, evidence_path = physical_fixture(tmp_path)
    evidence = json.loads(evidence_path.read_bytes())
    map_path, raw_path = tmp_path / "mapping.json", tmp_path / "generated.tsv"
    with raw_path.open(newline="") as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    t2_column = rows[0].index("T2")
    rows[0].append("spare")
    for row in rows[1:]:
        row.append(row[t2_column])
        row[t2_column] = "250"
    with raw_path.open("w", newline="") as stream:
        csv.writer(stream, delimiter="\t").writerows(rows)
    mapping = json.loads(map_path.read_bytes())
    mapping["channels"]["T2"]["column"] = "spare"
    write(map_path, mapping)
    output = tmp_path / "late-remap"
    run_c1_pipeline(
        raw_path,
        tmp_path / "passport.json",
        output,
        input_format="tabular",
        mapping_path=map_path,
    )
    assert (
        descriptor(output / "normalized-journal.json")["sha256"]
        == evidence["journal"]["sha256"]
    )
    evidence["acquisition_sources"][0].update(
        raw=descriptor(raw_path),
        mapping=descriptor(map_path),
        receipt=descriptor(output / "receipt.json"),
    )
    write(evidence_path, evidence)
    with pytest.raises(ValueError, match="normalization recipes differ"):
        audit(plan_path, evidence_path)


@pytest.mark.parametrize(
    ("move_to_external", "clock_case", "error"),
    [
        (("UB", "IB"), "shared", "both heater branches must share"),
        (
            ("UA", "IA", "UB", "IB"),
            "different",
            "incompatible normalized clock metadata",
        ),
        (("UA", "IA", "UB", "IB"), "native", "incompatible fixed native UTC epochs"),
        (("UA", "IA", "UB", "IB"), "shared", None),
    ],
)
def test_preflight_validates_the_composition_of_source_maps(
    tmp_path, move_to_external, clock_case, error
):
    physical_fixture(tmp_path, free_cooling=True)
    rule, passport, sources = (
        tmp_path / filename
        for filename in ("schedule.json", "passport.json", "sources.json")
    )
    primary = table_mapping()
    external = table_mapping()
    external["channels"] = {
        channel: primary["channels"].pop(channel) for channel in move_to_external
    }
    input_format = "tabular"
    options = {"source_suffix": ".tsv"}
    if clock_case == "different":
        external["snapshot"]["clock"]["epoch"] = "different synchronized clock basis"
    if clock_case == "native":
        input_format = "cryodaq-v1"
        options = {"rollback": "1"}
        for mapping, utc in zip(
            (primary, external),
            ("2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"),
            strict=True,
        ):
            del mapping["time_unit"], mapping["time_column"]
            del mapping["snapshot"]["clock"]["epoch_utc"]
            mapping["t0_iso"] = utc
            for spec in mapping["channels"].values():
                spec["source_channel"] = spec.pop("column")
    write(tmp_path / "prepared-primary.json", primary)
    write(tmp_path / "prepared-external.json", external)
    prepared = json.loads(rule.read_bytes())
    prepared["normalization_recipes"] = {
        "primary": normalization_recipe_sha256(primary, input_format, **options),
        "external": [normalization_recipe_sha256(external, input_format, **options)],
    }
    write(rule, prepared)
    source = {
        "input_format": input_format,
        "source_suffix": options.get("source_suffix"),
        "max_clock_rollback_s": options.get("rollback"),
    }
    write(
        sources,
        {
            "schema_version": 1,
            "primary": source | {"path": "prepared-primary.json"},
            "external": [source | {"path": "prepared-external.json"}],
        },
    )
    if error is None:
        assert verify(rule, passport, sources)["status"] == "ready_for_registry"
    else:
        with pytest.raises(ValueError, match=error):
            verify(rule, passport, sources)


def test_native_unit_conversion_is_checked_before_recipe_can_be_frozen(tmp_path):
    mapping = table_mapping()
    del mapping["time_unit"], mapping["time_column"]
    channel = mapping["channels"]["IA"]
    channel["source_channel"] = channel.pop("column")
    channel["source_unit"] = "mA"
    mapping["channels"] = {"IA": channel}
    path = tmp_path / "native.json"
    write(path, mapping)
    source = {
        "input_format": "cryodaq-v1",
        "path": path.name,
        "max_clock_rollback_s": 1,
    }
    raw = tmp_path / "native.csv"
    raw.write_text(
        "timestamp,instrument_id,channel,value,unit,status\n"
        "2026-01-01T00:00:00Z,fixture,IA,10,mA,ok\n"
        "2026-01-01T00:00:01Z,fixture,IA,20,mA,ok\n"
    )
    with pytest.raises(ContractError, match="no automatic unit conversion"):
        adapt_cryodaq_v1_to_journal(raw, path)
    with pytest.raises(ValueError, match="no automatic unit conversion"):
        source_recipe(tmp_path, source)

    channel["scale"] = True
    write(path, mapping)
    with pytest.raises(TypeError, match="scale must be numeric"):
        source_recipe(tmp_path, source)

    channel["scale"] = 0.001
    write(path, mapping)
    prepared = source_recipe(tmp_path, source)
    assert prepared.channels["IA"]["unit"] == "A"
    journal = adapt_cryodaq_v1_to_journal(raw, path)
    assert [row["value"] for row in journal["records"]] == [0.01, 0.02]
