import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cvtl_v2._c1_plateaus import _temp_stats, _Trace

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.thermometer_support import (
        InconsistentBands,
        TemperatureEnvelope,
        audit,
        calibrated_band,
    )


TENT = ROOT / "formal/holdout/thermometer-tent-inputs.json"


def test_linear_trace_extrema_do_not_certify_between_sample_support():
    trace = _Trace(
        "T2",
        np.array([0.0, 10.0]),
        np.array([10.0, 10.0]),
        False,
        np.array([True, True]),
        np.array([False]),
        None,
    )
    reconstructed = _temp_stats(trace, 0, 10)
    (window,) = audit(TENT)["windows"]
    assert (
        reconstructed["min_K"],
        reconstructed["max_K"],
        reconstructed["span_K"],
    ) == (
        10,
        10,
        0,
    )
    assert window["extremal_temperature_K"] == (Fraction("9.5"), Fraction("10.5"))
    assert window["span_upper_K"] == Fraction("0.5")
    assert window["status"] == "not_guaranteed"
    assert not window["band_guaranteed"]
    center = 10 + Fraction("0.1") * 5
    assert center > window["temperature_band_K"][1]


def test_rate_and_aperture_bound_include_prehistory():
    sample = {
        "time_s": 2,
        "temperature_K": 10,
        "reading_error_K": "0.02",
        "aperture_support_offsets_s": ["-0.4", "0.4"],
        "aperture_first_abs_moment_upper_s": "0.15",
        "timestamp_error_s": "0.05",
    }
    band = calibrated_band(sample, Fraction("0.1"), (1, 3))
    assert band["time_error_K"] == Fraction("0.02")
    assert band["point_band_K"] == (Fraction("9.96"), Fraction("10.04"))
    assert band["aperture_actual_support_s"] == (Fraction("1.55"), Fraction("2.45"))
    with pytest.raises(ValueError, match="possible aperture outside rate domain"):
        calibrated_band(sample, Fraction("0.1"), (Fraction("1.56"), 3))
    sample["aperture_first_abs_moment_upper_s"] = "1"
    assert calibrated_band(sample, Fraction("0.1"), (1, 3))["time_error_K"] == Fraction(
        "0.045"
    )


@pytest.mark.parametrize(
    ("samples", "windows", "expected"),
    [
        (
            [(10, 10, 10), (0, 10, 10)],
            [(5, 5), (10, 10), (12, 14)],
            [("9.5", "10.5"), (10, 10), ("9.6", "10.4")],
        ),
        ([(0, 0, 2), (1, 0, 2), (3, 3, 3)], [(1, 3), (0, 3)], [(1, "7/2"), (0, "7/2")]),
        ([(3, 8, 11), (3, 9, 10)], [(2, 4), (3, 3)], [(8, 11), (9, 10)]),
    ],
)
def test_irregular_intersections_boundary_windows_and_repeated_times(
    samples, windows, expected
):
    rate = Fraction("0.1") if samples[0][0] == 10 else Fraction(1)
    envelope = TemperatureEnvelope(samples, rate)
    assert [envelope.window_extrema(*window) for window in windows] == [
        tuple(map(Fraction, item)) for item in expected
    ]


def test_8hz_geometry_and_one_missed_conversion():
    rate = Fraction("0.1")
    for gap, allowance in [
        (Fraction(1, 8), Fraction(1, 160)),
        (Fraction(1, 4), Fraction(1, 80)),
    ]:
        envelope = TemperatureEnvelope([(0, 10, 10), (gap, 10, 10)], rate)
        assert envelope.window_extrema(0, gap) == (10 - allowance, 10 + allowance)


def test_optional_temperature_mean_integrates_the_tent(tmp_path):
    document = json.loads(TENT.read_bytes())
    window = document["windows"][0]
    window["include_mean"] = True
    document["windows"].append(window | {"window_s": [3, 3], "include_mean": False})
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))
    mean, point = audit(path)["windows"]
    assert mean.pop("mean_temperature_K") == (Fraction(39, 4), Fraction(41, 4))
    assert mean == audit(TENT)["windows"][0]
    assert "mean_temperature_K" not in point


@pytest.mark.parametrize(
    ("samples", "rate", "window", "expected"),
    [
        # Both anchors lie outside the window. The lower and upper envelopes
        # change slope at 1 and 3, respectively.
        ([(0, 0, 0), (4, 2, 2)], 1, ("1/2", "7/2"), ("1/12", "23/12")),
        ([(0, 10, 10), (2, 12, 12), (4, 10, 10)], 1, (0, 4), (11, 11)),
        ([(2, 9, 10)], 1, (0, 6), ("22/3", "35/3")),
        ([(2, 9, 10)], 1, (4, 6), (6, 13)),
        ([(2, 9, 10)], 1, (0, 1), ("15/2", "23/2")),
        ([(0, 8, 10), (2, 9, 11)], 0, (0, 4), (9, 10)),
    ],
)
def test_mean_integrates_clipped_segments_and_exterior_anchors(
    samples, rate, window, expected
):
    mean = TemperatureEnvelope(samples, rate).window_mean(*map(Fraction, window))
    assert all(isinstance(value, Fraction) for value in mean)
    assert mean == tuple(map(Fraction, expected))


@pytest.mark.parametrize(
    ("flag", "message"),
    [(1, "boolean"), (None, "boolean"), ("false", "boolean"), (True, "positive")],
)
def test_mean_requires_boolean_request_and_positive_duration(tmp_path, flag, message):
    document = json.loads(TENT.read_bytes())
    document["windows"][0].update(window_s=[3, 3], include_mean=flag)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        audit(path)


def test_zero_rate_and_impossible_samples(tmp_path):
    doc = json.loads(TENT.read_bytes())
    doc["rate_bound_K_per_s"] = 0
    doc["samples"][0]["reading_error_K"] = "0.1"
    doc["samples"][1]["reading_error_K"] = "0.1"
    doc["windows"][0]["maximum_span_K"] = 0
    path = tmp_path / "input.json"
    path.write_text(json.dumps(doc))
    result = audit(path)
    assert result["windows"][0]["status"] == "guaranteed"
    assert result["windows"][0]["span_upper_K"] == 0

    doc["samples"][1]["temperature_K"] = 11
    doc["windows"][0]["include_mean"] = True
    path.write_text(json.dumps(doc))
    inconsistent = audit(path)
    assert inconsistent["status"] == "inconsistent"
    assert inconsistent["windows"][0]["status"] == "inconsistent"
    assert "mean_temperature_K" not in inconsistent["windows"][0]
    with pytest.raises(InconsistentBands, match="disjoint bands"):
        TemperatureEnvelope([(0, 0, 1), (0, 2, 3)], 1)


def test_signed_increment_respects_shared_path_rate_between_unobserved_endpoints(
    tmp_path,
):
    document = json.loads(TENT.read_bytes())
    document["samples"].pop()
    document["windows"][0]["window_s"] = [4, 5]
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))
    (window,) = audit(path)["windows"]
    a, b = window["endpoint_temperature_K"]
    assert b[0] - a[1] == Fraction("-0.9")
    assert b[1] - a[0] == Fraction("0.9")
    assert window["signed_temperature_change_K"] == (Fraction("-0.1"), Fraction("0.1"))


def test_cli_outputs_conditional_decision_with_input_digest():
    output = subprocess.run(
        [sys.executable, "-B", "-m", "formal.holdout.thermometer_support", TENT],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    result = json.loads(output.stdout)
    assert len(result["input_sha256"]) == 64
    assert result["windows"][0]["status"] == "not_guaranteed"
