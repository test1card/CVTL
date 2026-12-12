"""Verify the frozen window replay and the exact local calorimetry check."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "formal/bench_b"


def test_frozen_windows_regenerate_lean_checks(tmp_path):
    report, evidence = tmp_path / "report.json", tmp_path / "BenchB.lean"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(BENCH / "audit_readout.py"),
            str(report),
            "--lean",
            str(evidence),
        ],
        check=True,
    )
    result = json.loads(report.read_text())
    assert len(result["windows"]) == 234
    assert result["rounded_operations"] == 8190
    maxima = result["maxima"]
    assert maxima["residual_arithmetic_W"]["window_s"] == [66, 90]
    assert Fraction(maxima["contact_arithmetic_W"]["abs"]) == Fraction(
        1, 26388279066624
    )
    assert Fraction(maxima["stored_state_defect_W"]["abs"]) == Fraction(24405, 2**51)
    assert evidence.read_text().count("_checked :") == 234


def test_changed_intermediate_is_rejected(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from audit_readout import audit, load_readout

    ledger = load_readout()
    ledger["delta_h_j"][0][1] = float.hex(1.0)
    with pytest.raises(ValueError, match="do not give"):
        audit(ledger)


def test_calorimetric_bound_uses_enthalpy_residual_and_local_support(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from audit_inverse import inverse_readout

    # C = 2 J/(kg K), initial knot 4 K, T = 6 K and three exact masses.
    # The first displayed value differs from the true T by 2^-42 K.
    t = float.hex(6.0)
    shown = [t, t, t, float.hex(4.0)]
    state = [float.hex(x) for x in (1.0, 1.0, 2.0, 0.0, 0.0, 0.0)]
    ledger = {
        "schema": "bench-b-readout-v1",
        "times_s": [float.hex(float(i)) for i in range(451)],
        "states_j": [state.copy() for _ in range(451)],
        "temperatures_k": [shown.copy() for _ in range(451)],
    }
    ledger["temperatures_k"][6][0] = float.hex(6.0 + 2.0**-42)
    params = ([4, 10, 300], [2, 2, 2], 1, (0.25, 0.25, 0.5))
    report = inverse_readout(ledger, *params)
    assert report["temperature_values"] == 1353
    assert report["initial_temperatures"] == 3
    result = report["maxima"]["rounded_mass"]
    assert Fraction(result["maximum_certificate_K"]) == Fraction(1, 2**42)
    assert (result["time_s"], result["node"]) == (6, 0)
    ledger["states_j"][6][0] = float.hex(100.0)
    with pytest.raises(ValueError, match="different segments"):
        inverse_readout(ledger, *params)
