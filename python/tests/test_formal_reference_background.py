import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

with pytest.MonkeyPatch.context() as monkeypatch:
    monkeypatch.syspath_prepend(str(ROOT))
    from formal.holdout.reference_background import audit


FIXTURE = ROOT / "formal/holdout/reference-anchor-ramp"


def write(path, document):
    raw = json.dumps(document).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def fixture_copy(tmp_path, change):
    anchor = json.loads((FIXTURE / "anchors.json").read_bytes())
    thermometer = json.loads((FIXTURE / "thermometer.json").read_bytes())
    change(anchor, thermometer)
    anchor["thermometer"]["sha256"] = write(tmp_path / "thermometer.json", thermometer)
    path = tmp_path / "anchors.json"
    write(path, anchor)
    return path


def test_triangle_average_differs_from_background_at_mean_temperature():
    result = audit(FIXTURE / "anchors.json")
    assert result["status"] == "available"
    assert result["mean_correction_W"] == (Fraction("0.045"), Fraction("0.055"))
    assert result["correction_J"] == (Fraction("0.09"), Fraction("0.11"))
    assert result["midpoint_allowance_upper_W"] == Fraction("0.005")
    assert (
        result["mean_correction_W"][0]
        < Fraction("0.05")
        < result["mean_correction_W"][1]
    )
    assert Fraction("0.1") > result["mean_correction_W"][1]  # exact b(9 K)


def test_nonuniform_cells_reduce_by_elapsed_time(tmp_path):
    def edit(anchor, _):
        anchor["cell_edges_s"] = [0, "0.5", 1, 2]

    result = audit(fixture_copy(tmp_path, edit))
    assert result["midpoint_allowance_upper_W"] == Fraction("0.01875")
    assert result["mean_correction_W"] == (Fraction("0.03125"), Fraction("0.06875"))


def test_unknown_anchor_temperature_and_zero_foreground_rate(tmp_path):
    def edit(anchor, thermometer):
        thermometer["rate_bound_K_per_s"] = 0
        for sample in thermometer["samples"]:
            sample["temperature_K"] = 9
        anchor["calibration"].update(
            slope_W_per_K="0.5",
            anchors=[
                {
                    "temperature_K": 9,
                    "temperature_error_K": "0.2",
                    "reference_background_W": ["-0.2", "-0.2"],
                }
            ],
        )

    result = audit(fixture_copy(tmp_path, edit))
    assert result["midpoint_allowance_upper_W"] == 0
    assert result["mean_correction_W"] == (Fraction("-0.3"), Fraction("-0.1"))
    assert result["correction_J"] == (Fraction("-0.6"), Fraction("-0.2"))


def test_conflicting_anchors_withhold_the_correction(tmp_path):
    def edit(anchor, _):
        anchor["calibration"]["anchors"].append(
            {
                "temperature_K": 8,
                "temperature_error_K": 0,
                "reference_background_W": [1, 1],
            }
        )

    result = audit(fixture_copy(tmp_path, edit))
    assert result["status"] == "unavailable"
    assert "inconsistent transported background anchors" in result["reason"]
    assert "correction_J" not in result


def test_domain_must_cover_foreground_and_anchor_errors(tmp_path):
    def restrict_foreground(anchor, _):
        anchor["calibration"].update(domain_K=[8, "9.5"])
        anchor["calibration"]["anchors"].pop()

    def break_anchor(anchor, _):
        anchor["calibration"]["anchors"][0]["temperature_error_K"] = ".001"

    result = audit(fixture_copy(tmp_path, restrict_foreground))
    assert result["status"] == "unavailable"
    assert "foreground temperature support" in result["reason"]
    with pytest.raises(ValueError, match="anchor temperature uncertainty"):
        audit(fixture_copy(tmp_path, break_anchor))


def test_rejects_stale_file_and_mismatched_times(tmp_path):
    def shorten(anchor, _):
        anchor["cell_edges_s"].pop()

    path = fixture_copy(tmp_path, shorten)
    with pytest.raises(ValueError, match="exact thermometer window"):
        audit(path)
    with (tmp_path / "thermometer.json").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit(path)


def test_cli_reproduces_anchored_correction_bytewise():
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "formal.holdout.reference_background",
        FIXTURE / "anchors.json",
    ]
    first = subprocess.check_output(cmd, cwd=ROOT)
    assert first == subprocess.check_output(cmd, cwd=ROOT)
    assert json.loads(first)["mean_correction_W"] == ["9/200", "11/200"]
