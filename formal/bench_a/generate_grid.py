"""Generate individual kernel obligations for candidate temperatures, actual flux and residual."""

import argparse
import hashlib
import json
from pathlib import Path

from check import binary64, certify, decode_inputs
from generate_archive_proof import endpoint, real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("grid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.archive.read_bytes()
    rows, conductance, background = decode_inputs(raw)
    certify(rows, conductance, background)
    gridbytes = args.grid.read_bytes()
    companion = json.loads(gridbytes)
    if companion["window_archive_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("archive digest mismatch")
    if companion["temperature_columns"] != ["t_s", "object_k", "stage_k"] or companion[
        "window_columns"
    ] != ["a_s", "b_s", "returned_qc_w"]:
        raise ValueError("invalid column layout")
    temps = [list(map(binary64, row)) for row in companion["temperatures"]]
    fluxes = [list(map(binary64, row)) for row in companion["windows"]]
    if [r[0] for r in temps] != list(range(49)) or [r[:2] for r in fluxes] != [
        r[:2] for r in rows
    ]:
        raise ValueError("missing, reordered, or unrecognized samples/windows")
    ends = {int(t) for r in rows for t in r[:2]}
    lean = [
        f"""import BenchAFrozenArchive
-- Companion SHA256: {hashlib.sha256(gridbytes).hexdigest()}
namespace CVTL.BenchAArchive.Checked
open CVTL.BenchAWindow CVTL.BenchAEndpoint
"""
    ]
    for t, obj, stage in temps:
        t = int(t)
        if t not in ends:
            lean.append(endpoint(t, conductance, background))
        lean.append(f"""
theorem grid_temp_{t} :
    |{real(obj)} - savedTemperature {t} (by norm_num)| < (18 / 10^9 : ℝ) ∧ {real(stage)} = 15 := by
  constructor
  · rw [abs_lt]
    constructor <;> linarith only [temperature_{t}.1, temperature_{t}.2]
  · norm_num
#print axioms grid_temp_{t}
""")
    for row, (_, _, q) in zip(rows, fluxes, strict=True):
        a, b = map(int, row[:2])
        lean.append(f"""
theorem returned_window_{a}_{b} :
    |{real(q)} - contactEnergy {a} {b} (savedTemperature {a} (by norm_num))
      (savedTemperature {b} (by norm_num)) / ({b - a} : ℝ)| < 23 / 10^9 ∧
    |{real(row[-1])}| < (15 / 10^15 : ℝ) := by
  constructor
  · rw [abs_lt]
    constructor <;>
      norm_num [contactEnergy, enthalpyChange, heaterEnergy, background, min_def, max_def] <;>
      linarith only [temperature_{a}.1, temperature_{a}.2, temperature_{b}.1, temperature_{b}.2]
  · norm_num
#print axioms returned_window_{a}_{b}
""")
    args.output.write_text(
        "".join(lean) + "\nend CVTL.BenchAArchive.Checked\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
