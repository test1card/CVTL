"""Reading-level provenance checks for stationary plot evidence."""

import json
from copy import deepcopy
from fractions import Fraction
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


def journal_source(base, *, origin="test_only", change=None, **options):
    journal, _ = analytic_case()
    records = {r["channel"]: r for r in journal["records"] if r["t_s"] == 10}
    journal["records"] = [records[c] for c in ("T2", "U_sense", "I_sense")]
    if change:
        change(journal)
    path = base / "journal.json"
    digest = write(path, journal)
    return (
        PlotSources(base, {digest: path}, {digest}, origin=origin, **options),
        digest,
        records,
    )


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


def cooldown_temperature(
    base,
    times,
    *,
    window=(9, 11),
    anomalies=None,
    limits=None,
    samples_to_omit=(),
    bad_times=(),
):
    def adjust(journal):
        template = journal["records"][0]
        journal["records"] = [
            template
            | {
                "t_s": t,
                "aperture_start_s": t,
                "aperture_end_s": t,
                "available_at_s": t,
                "quality": "bad" if t in bad_times else "good",
            }
            for t in times
        ]
        journal["channels"]["T2"]["max_gap_s"] = 2
        if anomalies is not None:
            journal["snapshot"]["clock_anomalies"] = anomalies

    source, digest, records = journal_source(
        base, change=adjust, cooldown=True, cadence_limits=limits
    )
    sample = {
        "temperature_K": records["T2"]["value"],
        "aperture_support_offsets_s": [0, 0],
        "timestamp_error_s": 0,
    }
    cert = {
        "schema_version": 1,
        "temperature_coordinate": "T2",
        "journal_sha256": digest,
        "samples": [
            sample | {"time_s": t}
            for t in times
            if t not in (*bad_times, *samples_to_omit)
        ],
    }
    return source, descriptor(base, cert, digest, temperature_coordinate="T2"), window


@pytest.mark.parametrize(
    ("times", "bad", "count", "gap", "reason"),
    [
        ([8, 12], (), 0, 4, "no good in-window"),
        ([8, 10, 12], (10,), 0, 4, "no good in-window"),
        ([9, 9.5], (), 2, 1.5, "measurement gap"),
        ([10.5, 11], (), 2, 1.5, "measurement gap"),
        ([9, 10.5, 11], (), 3, 1.5, "measurement gap"),
        ([9, 10, 11], (), 3, 1, None),
        ([10], (), 1, 1, None),
    ],
)
def test_cooldown_cadence_checks_good_raw_samples_and_both_window_edges(
    tmp_path, times, bad, count, gap, reason
):
    source, cert, window = cooldown_temperature(
        tmp_path, times, bad_times=bad, limits={"T2": 1}
    )
    if reason:
        with pytest.raises(MissingReference, match=reason):
            source.thermometer(cert, window)
    else:
        source.thermometer(cert, window)
    (quality,) = source.window_quality(window)
    assert quality["good_sample_count"] == count
    assert quality["maximum_observed_gap_s"] == gap
    assert quality["status"] == ("unresolved" if reason else "qualified")
    assert quality["enforced"] and quality["max_gap_s"] == 1
    assert quality["journal_max_gap_s"] == 2


def test_cooldown_cannot_omit_interior_good_sample_or_relax_journal_limit(tmp_path):
    source, cert, window = cooldown_temperature(
        tmp_path, [9, 10, 11], samples_to_omit=[10], limits={"T2": 5}
    )
    with pytest.raises(ValueError, match="omits a good"):
        source.thermometer(cert, window)
    assert source.window_quality(window)[0]["max_gap_s"] == 2


@pytest.mark.parametrize("declared", [None, {"other": 1}, {"T2": 1}])
def test_physical_cooldown_requires_a_frozen_limit_for_each_measured_channel(
    tmp_path, declared
):
    def imported(journal):
        journal["origin"] = {
            "kind": "external",
            "description": "temporary importer test",
        }

    sources, digest, records = journal_source(
        tmp_path,
        origin="physical",
        change=imported,
        cooldown=True,
        cadence_limits=declared,
    )
    if declared and "T2" in declared:
        temperature(tmp_path, sources, digest, records["T2"]["value"])
        assert sources.window_quality((9, 11))[0]["frozen_max_gap_s"] == 1
    else:
        with pytest.raises(MissingReference, match="no frozen cadence limit"):
            temperature(tmp_path, sources, digest, records["T2"]["value"])
        (raw,) = sources.window_quality((9, 11))
        assert raw["good_sample_count"] == 1 and raw["status"] == "unresolved"


@pytest.mark.parametrize(
    ("anomalies", "reason"),
    [
        (
            {"forward_jumps": [{"channel": "T2", "t_from_s": 8, "t_to_s": 10}]},
            "forward clock",
        ),
        ({"forward_jumps": [{"channel": "T2", "t_from_s": 8, "t_to_s": 9}]}, None),
        (
            {"forward_jumps": [{"channel": "U_sense", "t_from_s": 8, "t_to_s": 10}]},
            None,
        ),
        (
            {
                "forward_jump_count": 2,
                "forward_jumps_sample": [{"channel": "T2", "t_from_s": 8, "t_to_s": 9}],
            },
            "incomplete",
        ),
        ({"dropped_nonmonotonic_records": 1, "rollback_channels": ["T2"]}, "rollback"),
        ({"dropped_nonmonotonic_records": 1, "rollback_channels": ["I_sense"]}, None),
    ],
)
def test_cooldown_clock_anomalies_apply_to_the_relevant_channel(
    tmp_path, anomalies, reason
):
    source, cert, window = cooldown_temperature(
        tmp_path, [9, 10, 11], anomalies=anomalies, limits={}
    )
    if reason:
        with pytest.raises(MissingReference, match=reason):
            source.thermometer(cert, window)
    else:
        source.thermometer(cert, window)


def test_cooldown_scope_binds_coordinate_across_windows_and_certificate_within_window(
    tmp_path,
):
    source, cert, window = cooldown_temperature(tmp_path, [9, 10, 11])
    source.thermometer(cert, window)
    data = json.loads((tmp_path / cert["path"]).read_bytes())
    data["samples"][0]["timestamp_error_s"] = 1
    other = descriptor(
        tmp_path, data, cert["source_journal_sha256"], temperature_coordinate="T2"
    )
    with pytest.raises(ValueError, match="different temperature certificates"):
        source.thermometer(other, window)
    # A new certificate for a different window is permitted on the same journal.
    source.thermometer(other, (10, 11))
    path = tmp_path / "second-journal.json"
    raw = json.loads((tmp_path / "journal.json").read_bytes())
    digest = write(path, raw | {"run_id": "second-test"})
    source.allowed.add(digest)
    source.paths[digest] = path
    foreign = descriptor(
        tmp_path, data | {"journal_sha256": digest}, digest, temperature_coordinate="T2"
    )
    with pytest.raises(ValueError, match="changed source journal"):
        source.thermometer(foreign, (9, 10))


def test_boundary_does_not_split_a_gap_between_actual_conversions(tmp_path):
    source, cert, _ = cooldown_temperature(
        tmp_path, [0, 0.25, 1.75, 2], limits={"T2": 1}
    )
    for window in ((0, 1), (1, 2)):
        with pytest.raises(MissingReference, match="measurement gap"):
            source.thermometer(cert, window)
        (quality,) = source.window_quality(window)
        assert quality["maximum_observed_gap_s"] == Fraction("1.5")
        assert quality["excess_gap_intervals_s"] == [
            (Fraction("0.25"), Fraction("1.75"))
        ]


def test_external_uncertainty_is_included_in_each_temperature_and_electrical_sample(
    tmp_path,
):
    initial, digest, records = journal_source(tmp_path)

    def aligned():
        return PlotSources(
            tmp_path,
            initial.paths,
            {digest},
            origin="test_only",
            cooldown=True,
            alignment_uncertainty_s={digest: Fraction(1, 4)},
        )

    source = aligned()
    value = records["T2"]["value"]
    with pytest.raises(MissingReference, match="clock alignment uncertainty"):
        temperature(tmp_path, source, digest, value, timestamp_error_s="0.249")
    assert source.window_quality((9, 11))[0]["status"] == "unresolved"
    temperature(tmp_path, aligned(), digest, value, timestamp_error_s=".25", time_s=10)
    segment = constant_segment(
        10, 11, records["U_sense"]["value"], records["I_sense"]["value"]
    )
    cert = make_input([10, 11], [segment])
    cert["source_journal_sha256"] = digest
    branch = cert["branches"][0]
    channels = ("U_sense", "I_sense")
    branch["voltage_channel"], branch["current_channel"] = channels
    for role, channel in zip(("voltage", "current"), channels, strict=True):
        segment[role]["channel"] = channel
        segment[role]["samples"][0]["timestamp_error_s"] = ".25"
    segment["current"]["samples"][0]["timestamp_error_s"] = ".249"
    with pytest.raises(MissingReference, match="I_sense: timestamp error"):
        source.heater(descriptor(tmp_path, cert, digest), {branch["id"]: channels})


def test_external_reading_support_must_stay_inside_attested_alignment(tmp_path):
    initial, digest, records = journal_source(tmp_path)
    source = PlotSources(
        tmp_path,
        initial.paths,
        {digest},
        origin="test_only",
        cooldown=True,
        alignment_uncertainty_s={digest: Fraction(1, 4)},
        alignment_windows_s={digest: (9, 11)},
    )
    with pytest.raises(MissingReference, match="sample time support exceeds"):
        temperature(
            tmp_path, source, digest, records["T2"]["value"], timestamp_error_s=".25"
        )
    assert source.window_quality((9, 11))[0]["status"] == "unresolved"


def test_electrical_partition_cannot_hide_a_long_gap_between_actual_readings(tmp_path):
    def two_times(data):
        data["records"].extend(
            row
            | {
                "t_s": 12,
                "aperture_start_s": 12,
                "aperture_end_s": 12,
                "available_at_s": 12,
            }
            for row in list(data["records"])
        )

    channels = ("U_sense", "I_sense")
    source, digest, records = journal_source(
        tmp_path,
        change=two_times,
        cooldown=True,
        cadence_limits={channel: 1 for channel in channels},
    )
    segments = [
        constant_segment(a, b, *(records[ch]["value"] for ch in channels))
        for a, b in [(10, 11), (11, 12)]
    ]
    cert = make_input([10, 12], segments)
    cert["source_journal_sha256"] = digest
    branch = cert["branches"][0]
    branch["voltage_channel"], branch["current_channel"] = channels
    for segment, t in zip(segments, (10, 12), strict=True):
        for role, ch in zip(("voltage", "current"), channels, strict=True):
            segment[role]["channel"] = ch
            segment[role]["samples"][0]["time_s"] = t
    with pytest.raises(MissingReference, match="measurement gap"):
        source.heater(descriptor(tmp_path, cert, digest), {branch["id"]: channels})
    full = [
        row for row in source.window_quality((10, 12)) if row["window_s"] == (10, 12)
    ]
    assert len(full) == 2
    assert all(row["excess_gap_intervals_s"] == [(10, 12)] for row in full)
