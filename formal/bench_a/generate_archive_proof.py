"""Generate closed Lean proof obligations for every frozen Bench A window."""

import argparse
import hashlib
import math
from pathlib import Path

from check import certify, cumulative, decode_inputs

TEMPERATURE_SCALE = 10**13


def real(value):
    return f"({value.numerator} / {value.denominator} : ℝ)"


def endpoint(time, conductance, background):
    enthalpy, _, _ = cumulative(time, conductance, background)
    lower = math.floor(enthalpy.lo * TEMPERATURE_SCALE / 10) - 1
    upper = math.ceil(enthalpy.hi * TEMPERATURE_SCALE / 10) + 1
    proof = f"""
theorem temperature_{time} :
    {lower} / {TEMPERATURE_SCALE} < savedTemperature {time} (by norm_num) ∧
      savedTemperature {time} (by norm_num) < {upper} / {TEMPERATURE_SCALE} := by
  constructor <;>
    norm_num [savedTemperature, CVTL.BenchAArchive.temperatureAt, prefixAt, evaluate,
      CVTL.BenchAODE.temperature, conductance, background]
"""
    # At t=0 the closed form is rational and norm_num closes both inequalities.
    if time != 0:
        proof += "  all_goals leancert (taylorDepth := 20) (trust := kernel)\n"
    return proof


def window(row):
    a, b = map(int, row[:2])
    ta, tb = (f"(savedTemperature {t} (by norm_num))" for t in (a, b))
    duration = b - a
    return f"""
theorem window_{a}_{b} :
    |{real(row[5])} - enthalpyChange {ta} {tb}| < (23 / 10^9 : ℝ) * {duration} ∧
    |{real(row[6])} - contactEnergy {a} {b} {ta} {tb}| < (23 / 10^9 : ℝ) * {duration} := by
  constructor <;> rw [abs_lt] <;> constructor <;>
    norm_num [contactEnergy, enthalpyChange, heaterEnergy, background, min_def, max_def] <;>
    linarith only [temperature_{a}.1, temperature_{a}.2, temperature_{b}.1, temperature_{b}.2]
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.archive.read_bytes()
    rows, conductance, background = decode_inputs(raw)
    certify(rows, conductance, background)
    endpoints = sorted({int(t) for row in rows for t in row[:2]})
    header = f"""import BenchAArchive

-- Frozen input SHA-256: {hashlib.sha256(raw).hexdigest()}
namespace CVTL.BenchAArchive.Checked

open CVTL.BenchAWindow CVTL.BenchAEndpoint

noncomputable def savedTemperature := @temperatureAt
"""
    proofs = [endpoint(time, conductance, background) for time in endpoints]
    proofs.extend(window(row) for row in rows)
    args.output.write_text(
        header + "".join(proofs) + "\nend CVTL.BenchAArchive.Checked\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
