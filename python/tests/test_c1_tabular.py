"""C1 tabular normalization tests: public inputs only, no instrument access."""

import json

import pytest
import yaml

from cvtl_v2._c1_tabular import adapt_tabular_to_journal
from cvtl_v2.contracts import ContractError, load_journal


@pytest.fixture
def mapping():
    return {
        "time_column": "acq",
        "time_unit": "ms",
        "run_id": "recording",
        "assembly_id": "assembly-rev-1",
        "origin": {"kind": "external", "description": "offline logger export"},
        "snapshot": {
            "assembly": "assembly-rev-1",
            "scheme": "documented acquisition clock",
            "calibration": {"aperture": "point"},
            "software": "fixture logger",
            "clock": {"epoch": "run start", "unit": "s", "monotonic": True},
        },
        "channels": {
            "Tf": {
                "column": "T measure",
                "unit": "K",
                "location": "object",
                "reconstruction": "linear",
                "aperture_s": 0,
                "aperture_model": "point",
                "max_gap_s": 2.5,
            }
        },
    }


def _inputs(tmp_path, mapping, table, suffix=".csv", mapping_suffix=".json"):
    source = tmp_path / f"logger{suffix}"
    source.write_text(table, encoding="utf-8")
    config = tmp_path / f"mapping{mapping_suffix}"
    if mapping_suffix == ".yaml":
        text = yaml.safe_dump(mapping)
    else:
        text = json.dumps(mapping)
    config.write_text(text, encoding="utf-8")
    return source, config, tmp_path / "journal.json"


@pytest.mark.parametrize(
    ("suffix", "delimiter", "explicit", "kind", "mapping_suffix", "unit", "rows"),
    [
        (".csv", ",", False, "external", ".json", "ms", (125, 1125)),
        (".TSV", "\t", False, "external", ".yaml", "s", (0.125, 1.125)),
        (".csv", ";", True, "test_only", ".json", "ns", (125000000, 1125000000)),
    ],
)
def test_normalization_round_trip(tmp_path, mapping, suffix, delimiter, explicit, kind, mapping_suffix, unit, rows):
    if explicit:
        mapping["delimiter"] = delimiter
    mapping["origin"]["kind"] = kind
    mapping["time_unit"] = unit
    table = "\ufeff" + "\r\n".join(
        delimiter.join(row) for row in [
            ("acq", '"T measure"', "notes", "heater_confirmed_off"),
            (str(rows[0]), "4.25", f'"unused{delimiter}note"', "true"),
            (str(rows[1]), "4", "unused", "true"),
        ]
    )
    source, config, output = _inputs(tmp_path, mapping, table, suffix, mapping_suffix)
    source_bytes, config_bytes = source.read_bytes(), config.read_bytes()
    journal = adapt_tabular_to_journal(str(source), str(config), str(output))
    assert load_journal(output) == journal
    assert set(journal) == {"schema_version", "run_id", "assembly_id", "origin", "snapshot", "channels", "records", "commands"}
    assert journal["schema_version"] == 1
    assert journal["origin"] == mapping["origin"]
    assert journal["snapshot"] == mapping["snapshot"]
    assert journal["commands"] == []
    channel = journal["channels"]["Tf"]
    assert channel == {"unit": "K", "location": "object", "reconstruction": "linear",
                       "max_gap_s": 2.5, "aperture_model": "point",
                       "availability_basis": "aperture_end_not_observed"}
    assert journal["records"] == [
        {"channel": "Tf", "t_s": t, "aperture_start_s": t, "aperture_end_s": t,
         "available_at_s": t, "value": v, "quality": "good"}
        for t, v in [(0.125, 4.25), (1.125, 4.0)]
    ]
    assert (source.read_bytes(), config.read_bytes()) == (source_bytes, config_bytes)
    output_bytes = output.read_bytes()
    with pytest.raises(FileExistsError):
        adapt_tabular_to_journal(source, config, output)
    assert output.read_bytes() == output_bytes


def test_aperture_missing_values_and_async_times(tmp_path, mapping):
    mapping["channels"]["Tf"].update(aperture_model="effective_midpoint", aperture_s=0.25)
    mapping["snapshot"]["calibration"] = {"aperture": "effective_midpoint", "aperture_assumption": "fixture aperture"}
    mapping["channels"]["U_A"] = {
        "column": "sense", "unit": "V", "location": "branch:a", "reconstruction": "previous",
        "aperture_s": 0, "aperture_model": "point", "max_gap_s": 1,
        "quality_column": "q", "sample_time_column": "sense_t", "availability_time_column": "delivery",
    }
    source, config, output = _inputs(
        tmp_path, mapping,
        "acq,sense_t,delivery,q,sense,T measure\n"
        "1000,950,960,good,2.4,10\n"
        "2000,1990,2020,bad,7,NaN\n"
        "3000,2980,3020,,8,   \n"
        "4000,3990,4020,good,inf\n"
        "5000,5070,5110,good,0,9\n",
    )
    journal = adapt_tabular_to_journal(source, config, output)
    assert load_journal(output) == journal
    tf = journal["records"][::2]
    u = journal["records"][1::2]
    assert [r["t_s"] for r in tf] == [1, 2, 3, 4, 5]
    assert [r["aperture_start_s"] for r in tf] == [0.875, 1.875, 2.875, 3.875, 4.875]
    assert [r["aperture_end_s"] for r in tf] == [1.125, 2.125, 3.125, 4.125, 5.125]
    assert [r["available_at_s"] for r in tf] == [r["aperture_end_s"] for r in tf]
    assert [(r["value"], r["quality"]) for r in tf] == [
        (10, "good"), (None, "bad"), (None, "bad"), (None, "bad"), (9, "good")
    ]
    assert [r["t_s"] for r in u] == [0.95, 1.99, 2.98, 3.99, 5.07]
    assert [r["available_at_s"] for r in u] == [0.96, 2.02, 3.02, 4.02, 5.11]
    assert "availability_basis" not in journal["channels"]["U_A"]
    assert [(r["value"], r["quality"]) for r in u] == [
        (2.4, "good"), (None, "bad"), (None, "bad"), (None, "bad"), (0, "good")
    ]
    assert journal["commands"] == []


@pytest.mark.parametrize(
    ("table", "error"),
    [
        ("acq,T measure,secret_truth\n0,4,0\n", "private_or_truth_field in raw header"),
        ("acq,T measure,HeLD-Out-segment\n0,4,0\n", "private_or_truth_field in raw header"),
        ("acq,T measure,Private\n0,4,0\n", "private_or_truth_field in raw header"),
        ("acq,T measure,qc_true\n0,4,0\n", "private_or_truth_field in raw header"),
        ("acq,T measure,T measure\n0,4,0\n", "blank or duplicate names"),
        ("acq,T measure,\n0,4,0\n", "blank or duplicate names"),
        ("acq,wrong\n0,4\n", "absent from raw header"),
        ("acq,T measure\n10,4\n10.0,5\n", "shared time must be strictly increasing"),
        ("acq,T measure\n10,4\n9.9,5\n", "shared time must be strictly increasing"),
        ("acq,T measure\n,4\n", "missing or invalid acquisition clock"),
        ("acq,T measure\nNaN,4\n", "missing or invalid acquisition clock"),
        ("acq,T measure\nInfinity,4\n", "missing or invalid acquisition clock"),
        ("acq,T measure\n1e1000,4\n", "outside the journal's seconds range"),
        ("acq,T measure\n0,4,extra\n", "extra cells"),
        ("acq,T measure\n0,error\n", "nonnumeric measurement"),
        ('acq,T measure\n0,"4\n', "invalid UTF-8 delimited table"),
        ("acq,T measure\n", "invalid journal at.*records"),
    ],
)
def test_invalid_or_private_table_rejected_before_output(tmp_path, mapping, table, error):
    source, config, output = _inputs(tmp_path, mapping, table)
    with pytest.raises(ContractError, match=error):
        adapt_tabular_to_journal(source, config, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        (("commands",), [], "invalid mapping fields"),
        (("time_unit",), "us", "time_unit"),
        (("delimiter",), "|", "delimiter"),
        (("origin", "kind"), "cvtl", "origin.kind"),
        (("origin", "description"), {"flags": [{"contact_energy": 7}]}, "private_or_truth_field"),
        (("snapshot", "clock"), {"epoch": "start", "unit": "ns", "monotonic": True}, "invalid journal"),
        (("snapshot", "calibration"), {}, "invalid journal"),
        (("channels", "Tf", "column"), "Truth value", "private_or_truth_field in mapping text"),
        (("channels", "Tf", "unit"), "C", "invalid journal"),
        (("channels", "Tf", "location"), "", "invalid journal"),
        (("channels", "Tf", "reconstruction"), "cubic", "invalid journal"),
        (("channels", "Tf", "max_gap_s"), 0, "invalid journal"),
        (("channels", "Tf", "aperture_s"), True, "aperture_s must be numeric"),
        (("channels", "Tf", "aperture_s"), 0.1, "zero width for point"),
        (("channels", "Tf", "aperture_model"), "effective_midpoint", "positive width for effective_midpoint"),
        (("channels", "Tf", "quality_column"), "acq", "distinct roles"),
        (("channels", "Tf", "typo"), "s", "invalid mapping.channels"),
    ],
)
def test_mapping_mutations_fail_before_output(tmp_path, mapping, path, value, error):
    target = mapping
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    source, config, output = _inputs(tmp_path, mapping, "acq,T measure\n0,5\n")
    with pytest.raises(ContractError, match=error):
        adapt_tabular_to_journal(source, config, output)
    assert not output.exists()


@pytest.mark.parametrize("mapping_suffix", [".json", ".yaml"])
def test_repeated_mapping_keys_rejected(tmp_path, mapping, mapping_suffix):
    source, config, output = _inputs(tmp_path, mapping, "acq,T measure\n0,4\n", mapping_suffix=mapping_suffix)
    text = config.read_text(encoding="utf-8")
    if mapping_suffix == ".json":
        text = text.replace('"unit": "K"', '"unit": "K", "unit": "K"')
    else:
        text = text.replace("    unit: K\n", "    unit: K\n    unit: K\n")
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate key"):
        adapt_tabular_to_journal(source, config, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ("1000,1000,1124,good,4", "availability precedes aperture end"),
        ("1000,1000,,good,4", "missing or invalid acquisition clock"),
        ("1000,,1125,good,4", "missing or invalid acquisition clock"),
        ("1000,1000,1125,good,4\n2000,1000,1125,good,4", "sample time must be strictly increasing"),
        ("1000,1000,1125,good,4\n2000,999,1125,good,4", "sample time must be strictly increasing"),
        ("1000,1000,1125,maybe,4", "invalid quality flag"),
    ],
)
def test_explicit_clock_and_quality_errors(tmp_path, mapping, rows, error):
    mapping["channels"]["Tf"].update(
        aperture_model="effective_midpoint", aperture_s=0.25,
        sample_time_column="sample", availability_time_column="delivery", quality_column="q",
    )
    source, config, output = _inputs(tmp_path, mapping, "acq,sample,delivery,q,T measure\n" + rows)
    with pytest.raises(ContractError, match=error):
        adapt_tabular_to_journal(source, config, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("times", "error"),
    [
        (("1700000000000000000", "1700000000000001000"), None),
        (("1700000000000000000", "1700000000000000001"), "collapse in journal seconds"),
        (("1700000000000000001", "1700000000000000000"), "shared time must be strictly increasing"),
    ],
)
def test_large_nanosecond_clocks_are_not_silently_rebased_or_merged(tmp_path, mapping, times, error):
    mapping["time_unit"] = "ns"
    source, config, output = _inputs(tmp_path, mapping, f"acq,T measure\n{times[0]},4\n{times[1]},5\n")
    if error is not None:
        with pytest.raises(ContractError, match=error):
            adapt_tabular_to_journal(source, config, output)
        assert not output.exists()
    else:
        adapt_tabular_to_journal(source, config, output)
        t0, t1 = [r["t_s"] for r in load_journal(output)["records"]]
        assert t0 == 1_700_000_000
        assert t1 - t0 == pytest.approx(1e-6, abs=1.2e-7)


def test_undetectable_delivery_delay_is_not_emitted_as_aperture_end(tmp_path, mapping):
    mapping["time_unit"] = "ns"
    mapping["channels"]["Tf"]["availability_time_column"] = "delivery"
    source, config, output = _inputs(
        tmp_path, mapping, "acq,delivery,T measure\n1700000000000000000,1700000000000000001,4\n"
    )
    with pytest.raises(ContractError, match="availability collapses in journal seconds"):
        adapt_tabular_to_journal(source, config, output)
    assert not output.exists()


def test_decimal_aperture_end_with_observed_delivery_at_same_instant(tmp_path, mapping):
    mapping["channels"]["Tf"].update(
        aperture_model="effective_midpoint", aperture_s=0.4, availability_time_column="delivery",
    )
    source, config, output = _inputs(tmp_path, mapping, "acq,delivery,T measure\n100,300,4\n")
    adapt_tabular_to_journal(source, config, output)
    record, = load_journal(output)["records"]
    assert tuple(record[k] for k in ("aperture_start_s", "t_s", "aperture_end_s", "available_at_s")) == (
        -0.1, 0.1, 0.3, 0.3,
    )
