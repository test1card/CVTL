"""Check the temperature share against raw thermometry and frozen E1 inputs."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from test_formal_absolute_accuracy import make_frozen_accuracy_case, write

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.reference_watts import build_references
    from formal.holdout.temperature_coverage import audit, merge_bands, window_bands
    from formal.holdout.thermometer_support import TemperatureEnvelope


@pytest.mark.parametrize("missing", [None, "energy", "measurement"])
def test_temperature_share_uses_actual_bound_inputs(tmp_path, missing):
    plan, estimates, measurements, *_ = make_frozen_accuracy_case(tmp_path)
    document = json.loads(measurements.read_bytes())
    match = next(row for row in document["rows"] if row["target"] == "q_c")
    if missing == "energy":
        del match["heater_J"]
    if missing == "measurement":
        document["rows"].remove(match)
    write(measurements, document)
    references = tmp_path / "references.json"
    references.write_text(
        json.dumps(build_references(plan, estimates, measurements), default=str)
    )
    command = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.temperature_coverage",
        plan,
        estimates,
        references,
        measurements,
    ]
    output = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
    groups = {g["target"]: g for g in json.loads(output.stdout)["groups"]}
    contact = groups["q_c"]
    expected = {
        None: (["1/4", "1/4"], "pass"),
        "energy": (["0", "1/4"], "unresolved"),
        "measurement": (["0", "1"], "unresolved"),
    }[missing]
    assert (contact["fraction_bounds"], contact["decision"]) == expected
    for target in ("N", "Q_2"):
        assert groups[target]["fraction_bounds"] == ["0", "0"]
        assert groups[target]["windows"][0]["reason"] == "excluded_by_accuracy"
    if missing == "energy":
        assert contact["guaranteed_intervals_K"] == []
        assert contact["possible_intervals_K"] == [["8", "17/2"]]
        assert contact["windows"][0]["thermometer_window_status"] == "guaranteed"
    if missing is None:
        assert contact["length_bounds_K"] == ["1/2", "1/2"]
        assert contact["guaranteed_intervals_K"] == [["8", "17/2"]]
        evidence = tmp_path / match["band_thermometer"]["path"]
        evidence.write_bytes(evidence.read_bytes() + b"\n")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            audit(plan, estimates, references, measurements)
    measurements.write_bytes(measurements.read_bytes() + b"\n")
    with pytest.raises(
        ValueError, match="reference and temperature measurements differ"
    ):
        audit(plan, estimates, references, measurements)


def test_inward_extrema_and_impossible_band_or_span():
    excursion = TemperatureEnvelope([(0, 10, 10), (1, 11, 11), (2, 10, 10)], 1)
    assert excursion.inward_extrema(0, 2) == (10, 11)
    assert excursion.inward_extrema(Fraction(1, 2), Fraction(3, 2)) == (
        Fraction(21, 2),
        11,
    )
    assert window_bands(
        (9, 12),
        Fraction(1, 2),
        {
            "inward_extrema_K": excursion.inward_extrema(0, 2),
            "extremal_temperature_K": excursion.window_extrema(0, 2),
            "status": "not_guaranteed",
        },
    ) == (None, None)
    constants = TemperatureEnvelope([(0, 15, 16)], 0)
    assert constants.inward_extrema(0, 2) == (16, 15)
    assert window_bands(
        (9, 10),
        1,
        {
            "inward_extrema_K": constants.inward_extrema(0, 2),
            "extremal_temperature_K": constants.window_extrema(0, 2),
            "status": "not_guaranteed",
        },
    ) == (None, None)
    assert window_bands(
        (15, 17),
        1,
        {
            "inward_extrema_K": constants.inward_extrema(0, 2),
            "extremal_temperature_K": constants.window_extrema(0, 2),
            "guaranteed_visited_temperature_K": None,
            "status": "guaranteed",
        },
    ) == (None, (15, 16))


def test_bench_a_frozen_windows_distinguish_time_and_temperature_length():
    grid = json.loads((ROOT / "formal/bench_a/grid.json").read_bytes())
    windows = [
        (Fraction(float.fromhex(a)), Fraction(float.fromhex(b)))
        for a, b, _ in grid["windows"]
    ]
    assert len(windows) == 26
    assert sum(b - a for a, b in windows) == 360
    assert merge_bands(windows) == [(0, 48)]
    anchors = [
        tuple(Fraction(float.fromhex(v)) for v in (t, stage, stage))
        for t, _, stage in grid["temperatures"]
    ]
    envelope = TemperatureEnvelope(anchors, 0)
    assert merge_bands(envelope.inward_extrema(a, b) for a, b in windows) == [(15, 15)]
    assert merge_bands([(1, 3), (2, 4), (4, 5), (1, 3), (8, 8), (9, 10)]) == [
        (1, 5),
        (8, 8),
        (9, 10),
    ]
