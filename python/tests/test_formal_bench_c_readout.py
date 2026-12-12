"""Verify the frozen coupled readout, rejection of a bad energy, and inverse error."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "formal/bench_c"


def test_frozen_coupled_targets_regenerate_lean_checks(tmp_path):
    report, evidence = tmp_path / "report.json", tmp_path / "BenchC.lean"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(BENCH / "audit_coupled_readout.py"),
            str(report),
            "--lean",
            str(evidence),
        ],
        check=True,
    )
    result = json.loads(report.read_text())
    assert len(result["windows"]) == 26
    assert result["rounded_operations"] == 1040
    assert result["single_round_heater_mismatches"] == 5
    maxima = result["maxima"]
    expected = {
        "qc": Fraction(23, 54043195528445952),
        "qcMinusBackground": Fraction(3, 4503599627370496),
        "net": Fraction(17, 27021597764222976),
        "q2": Fraction(1, 3377699720527872),
    }
    for metric, bound in expected.items():
        assert Fraction(maxima["arithmetic_W"][metric]["abs"]) == bound
    assert Fraction(maxima["heater_arithmetic_J"]["abs"]) == Fraction(49, 2**52)
    assert Fraction(maxima["exact_W"]["totalResidual"]["abs"]) == Fraction(
        181, 6755399441055744
    )
    lean = evidence.read_text()
    assert lean.count("_checked :") == 26
    assert lean.count("_arithmetic :") == 6 * 26


def test_cold_stage_ledger_change_is_rejected(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from audit_coupled_readout import RAW_SHA, READOUT, audit, read, read_manifest

    ledger = read(READOUT, RAW_SHA)
    ledger["states_j"][6][8] = float.hex(100000.0)
    with pytest.raises(ValueError, match="do not give"):
        audit(ledger, read_manifest())


def test_inverse_uses_distinct_table_and_cold_stage_references(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from audit_coupled_inverse import inverse_readout

    # h = 2(T-4) for the copper fixture here; h = 18T for the stage.
    # Masses are dyadic, so the benchmark-independent arithmetic is exact.
    states = [[1.0, 1.0, 2.0, 54.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(55)]
    temperatures = [[6.0, 6.0, 6.0, 6.0] for _ in range(55)]
    temperatures[7][3] += 2.0**-50
    inputs = (
        [4, 10, 300],
        [2, 2, 2],
        (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2), Fraction(1, 2)),
    )
    result = inverse_readout(states, temperatures, *inputs)
    assert result["temperature_values"] == 220
    assert result["initial_temperatures"] == 4
    for variant in result["maxima"].values():
        assert variant[0]["maximum_certificate_K"] == 0
        assert variant[3]["maximum_certificate_K"] == Fraction(1, 2**50)
        assert variant[3]["time_s"] == 7
    states[7][3] = 0
    with pytest.raises(ValueError, match="cold-stage inverse outside support"):
        inverse_readout(states, temperatures, *inputs)
