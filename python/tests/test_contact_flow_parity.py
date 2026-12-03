import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from cvtl_v2.balance import window_balance
from cvtl_v2.contracts import export_synthetic_run

ROOT = Path(__file__).resolve().parents[2]


def _public_inputs(bench, run, *, three_nodes):
    model = bench.model
    signal = model.heater_w
    k = np.asarray(run.temperatures_k)
    t = bench.times_s
    heater = np.asarray(signal(t))
    channels = {"Tf": ("K", "object", "linear", k[:, 0]),
                "T2": ("K", "stage2_surface", "linear", k[:, -1]),
                "T1": ("K", "stage1_reference", "linear", np.full_like(t, 51)),
                "U_sense": ("V", "heater_sense", "previous", heater / 0.5),
                "I_sense": ("A", "heater_sense", "previous", np.where(heater > 0, 0.5, 0.0))}
    label = "cvtl-v2-three-nodes" if three_nodes else "cvtl-v2-one-node"
    journal = {
        "schema_version": 1, "run_id": label, "assembly_id": label, "origin": {"kind": "test_only"},
        "snapshot": {"assembly": label, "scheme": "one measured object point",
                     "calibration": {"aperture": "point"}, "software": "cvtl_v2 test pack",
                     "clock": {"epoch": "synthetic", "unit": "s", "monotonic": True}},
        "channels": {name: {"unit": unit, "location": loc, "reconstruction": rec,
                            "max_gap_s": 1.01, "aperture_model": "point"}
                     for name, (unit, loc, rec, _) in channels.items()},
        "records": [{"channel": name, "t_s": x, "aperture_start_s": x, "aperture_end_s": x,
                     "available_at_s": x, "value": float(data[i]), "quality": "good"}
                    for i, x in enumerate(t) for name, (_, _, _, data) in channels.items()],
        "commands": [],
    }
    if three_nodes:
        # Derived in the temporary export from the sole NIST source: no second tracked table.
        grid = np.arange(400, 6001, dtype=np.float64) / 100
        cp = {"kind": "cp_table", "T_K": grid.tolist(),
              "cp_J_kg_K": np.asarray(model.materials[0].specific_heat(grid)).tolist()}
    else:
        cp = {"kind": "constant_cp", "cp_J_kg_K": 10, "T_min_K": 4, "T_max_K": 300}
    passport = {
        "schema_version": 1, "assembly_id": label, "status": "test_only", "boundary": "object_to_stage2",
        "parts": [{"id": "object", "mass_kg": float(bench.parameters[0]),
                   "temperature_channel": "Tf", "model": cp, "source": "test-only design"}],
        "branches": [{"id": "heater", "voltage_channel": "U_sense", "current_channel": "I_sense",
                      "current_sign": 1, "physical_boundary": "heater_sense"}],
        "temperatures": {"Tf": "Tf", "T2": "T2", "T1": "T1", "screens": []},
        "background": {"status": "known", "constant_W": float(bench.parameters[3]),
                       "radiation": [], "conduction": [], "source": "test-only constant background"},
        "field_correction": {"status": "test_only", "constant_W": 0.0,
                             "source": "uncompensated one-point baseline"},
        "uncertainty": {"kind": "scenario", "parameters": [], "covariance": [], "samples": 1,
                        "seed": 20261203, "coverage": 0.95},
        "window_lengths_s": [6, 12, 24], "step_s": 3, "start_s": float(t[0]), "end_s": float(t[-1]),
    }
    return journal, passport


def _parity(tmp_path, bench, run, three_nodes):
    journal, passport = _public_inputs(bench, run, three_nodes=three_nodes)
    windows = [(float(a), float(a+length)) for length in passport["window_lengths_s"]
               for a in np.arange(passport["start_s"], passport["end_s"] - length + 1e-10, 3)]
    exact = window_balance(bench.model, run, windows)
    private = {"windows": [{"a_s": a, "b_s": b, "qc_true": float(q)}
                           for (a, b), q in zip(windows, exact.qc_w, strict=True)]}
    public_dir, private_dir, output = (tmp_path / s for s in ("public", "checker", "estimated"))
    export_synthetic_run(public_dir, private_dir, journal=journal, passport=passport,
                         truth=private, jump_ts=bench.model.heater_w.jump_ts)
    # Analyzer subprocess gets exactly two public data inputs; checker opens truth afterward.
    cmd = [sys.executable, "-B", "-m", "tools.contact_flow.analyze",
           str(public_dir / "normalized-journal.json"), str(public_dir / "assembly-passport.json"),
           "--output", str(output)]
    process = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert process.returncode == 0, process.stdout + process.stderr
    estimates = json.loads((output / "windows.json").read_text())
    truth = json.loads((private_dir / "truth-reference.json").read_text())["windows"]
    assert len(estimates) == len(truth) == len(windows)
    ref = {(r["a_s"], r["b_s"]): r["qc_true"] for r in truth}
    assert len(ref) == len(windows)
    errors = {}
    for r in estimates:
        assert r["status"] == "conditional_estimate", r["reasons"]
        key = (r["a_s"], r["b_s"])
        errors[key] = r["qc_W"] - ref[key]
    assert set(errors) == set(ref)
    eh = dict(zip(windows, np.asarray(exact.e_h_j), strict=True))
    for r in estimates:
        np.testing.assert_allclose(r["E_h_J"], eh[(r["a_s"], r["b_s"])], atol=1e-12, rtol=0)
    return errors


def test_isothermal_cli_parity(tmp_path, bench_a, a_tight):
    err = _parity(tmp_path, bench_a, a_tight, False)
    by_length = {length: max(abs(x) for (a, b), x in err.items() if b - a == length) * 1e6
                 for length in (6, 12, 24)}
    print(f"CLI isothermal {len(err)} common windows, max µW: {by_length}")
    assert max(by_length.values()) < 1e-3  # 1 nW: numerically exact on this analytic fixture


def test_three_node_cli_one_point_bias(tmp_path, bench_c):
    # Hold the background exact to isolate spatial storage error of using Tf at the heater.
    bench = replace(bench_c, model=replace(bench_c.model, background_paths=()))
    err = _parity(tmp_path, bench, bench.solve(rtol=1e-11, atol=1e-13), True)
    bias = {str(w): 1000 * err[w] for w in ((9, 15), (6, 18))}
    print(f"CLI 3-node {len(err)} common windows, signed estimate − reference mW: {bias}")
    assert all(np.isfinite(x) and abs(x) > 1 for x in bias.values())
