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
    from formal.holdout.heater_energy import audit, signed_product


FIXTURE = ROOT / "formal/holdout/heater-aperture-inputs.json"


def write(path, document):
    raw = json.dumps(document).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def constant_segment(a, b, voltage, current, *, tag=""):
    def channel(name, unit, value):
        return {
            "channel": name,
            "unit": unit,
            "calibration_id": f"cal-{name}",
            "rate_domain_s": [a, b],
            "rate_bound_per_s": 0,
            "samples": [
                {
                    "time_s": a,
                    "reading": value,
                    "reading_error": 0,
                    "aperture_support_offsets_s": [0, 0],
                    "aperture_first_abs_moment_upper_s": 0,
                    "timestamp_error_s": 0,
                }
            ],
        }

    return {
        "kind": "continuous",
        "window_s": [a, b],
        "cell_edges_s": [a, b],
        "voltage": channel("U" + tag, "V", voltage),
        "current": channel("I" + tag, "A", current),
    }


def make_input(window, segments, *, sign=1, nonnegative=True):
    document = json.loads(FIXTURE.read_bytes())
    document["window_s"] = window
    document["branches"][0].update(
        voltage_channel="U",
        current_channel="I",
        segments=segments,
        current_sign=sign,
        nonnegative_terminal_power=nonnegative,
    )
    return document


def test_full_period_apertures_admit_two_different_one_ohm_energies():
    cmd = [sys.executable, "-B", "-m", "formal.holdout.heater_energy", FIXTURE]
    first = subprocess.check_output(cmd, cwd=ROOT)
    assert first == subprocess.check_output(cmd, cwd=ROOT)
    report = json.loads(first)
    lo, hi = map(Fraction, report["heater_J"])
    assert lo <= 1 < Fraction(13, 12) <= hi
    (segment,) = report["branches"][0]["segments"]
    assert (
        segment["voltage"]["sample_bands"][0]["time_s"]
        != segment["current"]["sample_bands"][0]["time_s"]
    )


def test_exact_polarity_nonuniform_cells_and_inventory_sum(tmp_path):
    first = constant_segment(0, 2, 3, -2)
    second = constant_segment(0, 2, 2, 1, tag="2")
    first["cell_edges_s"] = [0, "0.5", 2]
    document = make_input([0, 2], [first], sign=-1)
    document["branches"].append(
        document["branches"][0]
        | {
            "id": "second",
            "segments": [second],
            "voltage_channel": "U2",
            "current_channel": "I2",
            "current_sign": 1,
        }
    )
    path = tmp_path / "input.json"
    write(path, document)
    report = audit(path)
    assert report["heater_J"] == (16, 16)
    assert [row["energy_J"] for row in report["branches"]] == [(12, 12), (4, 4)]
    assert signed_product((-2, 1), (-3, 4), -1) == (-6, 8)


def test_transition_is_bounded_by_energy_and_rate_domain_does_not_cross_it(tmp_path):
    first = constant_segment(0, 1, 3, -2)
    last = constant_segment("1.5", 2, 3, -2)
    transition = {
        "kind": "bounded_transition",
        "window_s": [1, "1.5"],
        "terminal_power_W": [-2, 4],
        "bound_evidence_id": "test-transient",
    }
    doc = make_input([0, 2], [first, transition, last], sign=-1, nonnegative=False)
    path = tmp_path / "input.json"
    write(path, doc)
    report = audit(path)
    assert report["heater_J"] == (8, 11)
    assert report["branches"][0]["segments"][1]["energy_J"] == (-1, 2)

    first["current"]["rate_domain_s"] = [0, "1.1"]
    write(path, doc)
    with pytest.raises(ValueError, match="rate domain overlaps a bounded transition"):
        audit(path)
    first["current"]["rate_domain_s"] = [0, 1]
    first["current"]["samples"][0]["aperture_support_offsets_s"] = [0, "1.1"]
    write(path, doc)
    with pytest.raises(ValueError, match="possible aperture outside rate domain"):
        audit(path)


def test_contradictory_dissipative_polarity_withholds_energy(tmp_path):
    doc = make_input([0, 2], [constant_segment(0, 2, -3, 2)])
    path = tmp_path / "input.json"
    write(path, doc)
    report = audit(path)
    assert report["status"] == "unavailable"
    assert "contradicts qualified dissipative polarity" in report["reason"]
    assert "heater_J" not in report


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("duplicate", "duplicate key"),
        ("scope", "heater sense"),
        ("units", "expected channel units"),
        ("gap", "exactly partition the requested window"),
        ("cells", "exactly partition the continuous segment"),
    ],
)
def test_rejects_mismatched_heater_inputs(tmp_path, defect, message):
    segment = constant_segment(0, 2, 3, 2)
    doc = make_input([0, 2], [segment])
    if defect == "duplicate":
        doc["branches"].append(doc["branches"][0] | {"id": "second"})
    elif defect == "scope":
        doc["branches"][0]["physical_boundary"] = "at_supply"
    elif defect == "units":
        segment["voltage"]["unit"] = "mV"
    elif defect == "gap":
        segment["window_s"] = [0, 1]
    else:
        segment["cell_edges_s"] = [0, 0, 2]
    path = tmp_path / "input.json"
    write(path, doc)
    with pytest.raises(ValueError, match=message):
        audit(path)
