import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _c1_rehearsal import make_rehearsal

from cvtl_v2.c1 import run_c1_pipeline
from cvtl_v2.contracts import load_passport

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {"cooling_capacity_curve.png", "cooling_capacity_curve.pdf", "fixture_diagnostics.png",
            "fixture_diagnostics.pdf", "c1-summary.json", "plateaus.csv", "c1_three_outcomes.md",
            "fixture_diagnostics.csv", "transition.csv", "normalized-journal.json", "receipt.json"}


def _json(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def combined(tmp_path_factory):
    base = tmp_path_factory.mktemp("c1-combined")
    return base, make_rehearsal(base / "inputs")


def test_combined_cli_and_deterministic_repeat(combined):
    base, files = combined
    primary, repeat = base / "result", base / "repeat"
    cmd = [sys.executable, "-B", "-m", "cvtl_v2.c1", str(files["tabular"]), str(files["passport"]),
           "--format", "tabular", "--mapping", str(files["mapping"]),
           "--reference-stage1-csv", str(ROOT / "data/machines/kde420sa_stage1_data.csv"), "--output"]
    for dest in (primary, repeat):
        run = subprocess.run([*cmd, str(dest)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr

    # Open the independent fixture truth only after freezing both reports.
    ref = _json(files["truth"])
    summary = _json(primary / "c1-summary.json")
    assert EXPECTED <= {p.name for p in primary.iterdir()}
    assert summary["accepted_plateaus"] == 4
    assert summary["absolute_windows"] == 0 and summary["combination_windows"] > 0
    assert summary["background_unknown"] and summary["transition_quantity"] == "q_c_minus_B_object_W"
    assert summary["transition_interval_windows"] > 0 and summary["non_good_records"] > 0
    assert summary["historical_reference_points"] == 6
    assert "background_unknown" in (primary / "c1_three_outcomes.md").read_text()
    assert summary["independent_accuracy"] == "not_confirmed"
    with (primary / "plateaus.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    h, times = (np.array(ref[k]) for k in ("H_object_J", "times_s"))
    all_windows = _json(primary / "contact_flow/windows.json")
    assert all(w["qc_W"] is None and w["E_B_J"] is None for w in all_windows)
    for row, expected in zip(rows, ref["plateaus"], strict=True):
        assert float(row["T2_mean_K"]) == pytest.approx(expected["T2_K"], abs=.03)
        assert float(row["P_heater_mean_W"]) == pytest.approx(expected["P_heater_W"], abs=1e-10)
        a, b = map(float, (row["start_s"], row["end_s"]))
        ha, hb = np.interp([a, b], times, h)
        assert float(row["dH_residual_mW"]) == pytest.approx(abs(hb - ha) / (b - a) * 1e3, abs=1e-5)
        assert float(row["dH_residual_mW"]) < 2 and row["dH_status"] == "complete"
        assert row["qc_window_mean_W"] == ""
        values = [w["measurable_combination_W"] for w in all_windows if w["a_s"] >= a and w["b_s"] <= b
                  and w["measurable_combination_W"] is not None]
        assert values and np.median(values) == pytest.approx(expected["P_heater_W"], abs=.001)
    # The cooldown and rising held-power program are distinct histories. Verify
    # transient energy on identical windows, rather than demanding equal power
    # at equal T2 for trajectories with different stored energy.
    e = np.array(ref["E_qc_J"]) - np.array(ref["E_B_J"])
    checks = [(w, np.interp([w["a_s"], w["b_s"]], times, e)) for w in all_windows
              if w["measurable_combination_W"] is not None]
    errors = [abs(w["measurable_combination_W"] - (v[1] - v[0]) / w["L_s"]) for w, v in checks]
    assert len(errors) >= 300 and max(errors) < 1e-6
    with (primary / "fixture_diagnostics.csv").open() as handle:
        diag = list(csv.DictReader(handle))
    assert any(r["check_minus_mid_K"] for r in diag) and any(not r["hot_minus_tail_K"] for r in diag)
    receipt = _json(primary / "receipt.json")
    assert {"input", "mapping", "passport", "reference_stage1"} == set(receipt["input_sha256"])
    for relative, expected in receipt["output_sha256"].items():
        assert hashlib.sha256((primary / relative).read_bytes()).hexdigest() == expected
        assert (primary / relative).read_bytes() == (repeat / relative).read_bytes()
        assert (primary / relative).stat().st_size
    assert (primary / "receipt.json").read_bytes() == (repeat / "receipt.json").read_bytes()
    print(f"C1 {len(rows)} plateaus, {len(errors)} supported windows, maximum error {max(errors):.4g} W")


def test_unknown_inventory_preserved(combined):
    base, files = combined
    p = load_passport(ROOT / "docs/bench/c1-fixture-passport.template.json")
    assert p["status"] == "unconfirmed" and all(x["mass_kg"] is None for x in p["parts"])
    j = _json(files["mapping"])
    synthetic = load_passport(files["passport"])
    # Map the unconfirmed inventory onto the synthetic acquisition's available
    # electronics and context, not onto invented readings.
    for key in ("assembly_id", "branches", "start_s", "end_s", "window_lengths_s", "step_s"):
        p[key] = synthetic[key]
    p["temperatures"]["screens"] = []
    assert p["assembly_id"] == j["assembly_id"]
    passport = base / "unconfirmed.json"
    passport.write_text(json.dumps(p), encoding="utf-8")
    out = base / "unconfirmed-result"
    summary = run_c1_pipeline(files["tabular"], passport, out, input_format="tabular", mapping_path=files["mapping"])
    assert summary["absolute_windows"] == summary["combination_windows"] == 0
    rows = _json(out / "contact_flow/windows.json")
    assert all(w["status"] == "not_determined" for w in rows)
    assert any(reason.startswith("unknown_object_mass:") for w in rows for reason in w["reasons"])
    with (out / "plateaus.csv").open() as handle:
        assert all(r["dH_status"] == "partial_or_unknown" and not r["dH_residual_mW"]
                   for r in csv.DictReader(handle))
