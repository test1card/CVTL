"""Verify the frozen readout inputs and exact Bench A rounding arithmetic."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2] / "formal/bench_a"


def run_checker(output, *options):
    return subprocess.run(
        [sys.executable, "-B", str(BENCH / "check_rounding.py"), str(output), *options],
        check=False,
        capture_output=True,
        text=True,
    )


def test_frozen_windows_and_inverse_enthalpy(tmp_path):
    output = tmp_path / "rounding.json"
    lean = tmp_path / "Evidence.lean"
    result = run_checker(output, "--lean", str(lean))
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert len(report["windows"]) == 26
    assert report["rounded_operations"] == 594
    assert report["inverse_max_error_aK"] == 1422
    maxima = report["maxima"]
    expected_error = Fraction(1, 6755399441055744)
    assert Fraction(maxima["residual_arithmetic_W"]["abs"]) == expected_error
    assert Fraction(maxima["contact_arithmetic_W"]["abs"]) == expected_error
    assert Fraction(maxima["stored_state_defect_W"]["abs"]) == 49 * 2 * expected_error
    assert lean.read_text().count("_checked :") == 26 + 48


def test_changed_saved_contact_fails_to_reproduce_returned_bits(tmp_path):
    ledger = json.loads((BENCH / "state-inputs.json").read_text())
    ledger["states"][6][-1] = float(0).hex()
    changed = tmp_path / "states.json"
    changed.write_text(json.dumps(ledger))
    result = run_checker(tmp_path / "rounding.json", "--ledger", str(changed))
    assert result.returncode == 1
    assert "do not give" in result.stderr
