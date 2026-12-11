"""Reading-level provenance checks for stationary plot evidence."""

from copy import deepcopy
from pathlib import Path

import pytest
from test_formal_heater_energy import constant_segment, make_input
from test_formal_planned_family import write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.reference_watts import MissingReference
    from formal.holdout.stationary_plot_sources import PlotSources
    from tools.contact_flow.examples import analytic_case


def journal_source(base, *, origin="test_only", change=None):
    journal, _ = analytic_case()
    records = {r["channel"]: r for r in journal["records"] if r["t_s"] == 10}
    journal["records"] = [records[c] for c in ("T2", "U_sense", "I_sense")]
    if change:
        change(journal)
    path = base / "journal.json"
    digest = write(path, journal)
    return PlotSources(base, {digest: path}, {digest}, origin=origin), digest, records


def descriptor(base, cert, journal, **fields):
    path = base / "certificate.json"
    return dict(
        path=path.name,
        sha256=write(path, cert),
        source_journal_sha256=journal,
        **fields,
    )


def temperature(base, sources, journal, value, **sample):
    cert = {
        "schema_version": 1,
        "temperature_coordinate": "T2",
        "journal_sha256": journal,
        "samples": [
            {
                "time_s": 10,
                "temperature_K": value,
                "aperture_support_offsets_s": [-1, 0],
            }
            | sample
        ],
    }
    sources.thermometer(
        descriptor(base, cert, journal, temperature_coordinate="T2"), (9, 11)
    )


def test_temperature_checks_nominal_aperture_exact_reading_and_time(tmp_path):
    def widen(journal):
        journal["channels"]["T2"]["aperture_model"] = "effective_midpoint"
        journal["records"][0]["aperture_start_s"] = 9.5
        journal["records"][0]["value"] = 4

    sources, journal, _ = journal_source(tmp_path, change=widen)
    temperature(tmp_path, sources, journal, 4)
    with pytest.raises(ValueError, match="aperture excludes"):
        temperature(tmp_path, sources, journal, 4, aperture_support_offsets_s=[0, 0])
    with pytest.raises(ValueError, match="reading differs"):
        temperature(tmp_path, sources, journal, "4.00000000000000000001")
    with pytest.raises(ValueError, match="no good journal reading"):
        temperature(tmp_path, sources, journal, 4, time_s="10.00000000000000000001")


def test_journal_checks_origin_duplicate_times_and_bad_readings(tmp_path):
    sources, journal, records = journal_source(tmp_path, origin="physical")
    with pytest.raises(ValueError, match="planned origin"):
        temperature(tmp_path, sources, journal, records["T2"]["value"])

    def duplicate(data):
        data["records"].append(data["records"][0] | {"quality": "bad"})

    sources, journal, _ = journal_source(tmp_path, change=duplicate)
    with pytest.raises(ValueError, match="strictly increasing"):
        temperature(tmp_path, sources, journal, 4)

    def bad(data):
        data["records"][0]["quality"] = "bad"

    sources, journal, _ = journal_source(tmp_path, change=bad)
    with pytest.raises(ValueError, match="no good journal reading"):
        temperature(tmp_path, sources, journal, 4)


def test_heater_checks_branches_units_and_transition_premises(tmp_path):
    sources, journal, records = journal_source(tmp_path)
    seg = constant_segment(
        10, 11, records["U_sense"]["value"], records["I_sense"]["value"]
    )
    cert = make_input([10, 11], [seg])
    cert["source_journal_sha256"] = journal
    branch = cert["branches"][0]
    channels = ("U_sense", "I_sense")
    expected = {branch["id"]: channels}
    branch["voltage_channel"], branch["current_channel"] = channels
    seg["voltage"]["channel"], seg["current"]["channel"] = channels

    def check(inventory):
        sources.heater(descriptor(tmp_path, cert, journal), inventory)

    check(expected)
    with pytest.raises(ValueError, match="inventory"):
        check({})
    seg["current"]["unit"] = "V"
    with pytest.raises(ValueError, match="units"):
        check(expected)
    seg["current"]["unit"] = "A"
    duplicate = deepcopy(branch) | {"id": "second"}
    cert["branches"].append(duplicate)
    with pytest.raises(ValueError, match="distinct measured channels"):
        check(expected | {"second": channels})
    cert["branches"].pop()
    branch["nonnegative_terminal_power"] = False
    with pytest.raises(MissingReference, match="polarity"):
        check(expected)
    branch["nonnegative_terminal_power"] = True
    seg["kind"] = "bounded_transition"
    with pytest.raises(MissingReference, match="bounded transition"):
        check(expected)


def test_missing_source_and_changed_bytes_are_distinct(tmp_path):
    sources, digest, records = journal_source(tmp_path)
    path = sources.paths[digest]
    value = records["T2"]["value"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        temperature(tmp_path, sources, digest, value)
    path.unlink()
    with pytest.raises(MissingReference, match="missing plot source journal"):
        temperature(tmp_path, sources, digest, value)
