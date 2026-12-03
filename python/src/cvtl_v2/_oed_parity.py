"""Frozen public part inventory and a separate, post-estimator window checker."""

import json
from pathlib import Path

import numpy as np

from .materials import load_nist

NODES = ("heater", "cu_top", "cu_mid", "cu_bot")
HEATER_MASS_KG = 0.005  # synthetic heater/clamp inventory, not a weighed physical part
ROOT = Path(__file__).resolve().parents[3]


def part_map(layout):
    indices = [NODES.index(name) for name in layout]
    # Nearest ordered mounting point; ties go toward the heater. Fixed before simulation.
    return tuple(min(indices, key=lambda j: (abs(i - j), j)) for i in range(4))


def estimate_layouts(times, temperatures, t2, power, assembly, scenario, layouts, *, stride=24):
    """Use only publicly knowable channels/configuration, never true H, B or q."""
    from .cae import estimate_sensor_layout

    col = {name: temperatures[:, i] for i, name in enumerate(NODES)}
    # The canonical v1 passport requires T1 as a context channel. This synthetic
    # context label is not used in the balance or any statistical likelihood.
    col.update({"T2": t2, "T1_context": np.full_like(t2, 50.0),
                "U_sense": power / 0.5, "I_sense": np.full_like(power, 0.5)})
    curve = load_nist("ofhc_rrr100")._cp
    mass = [HEATER_MASS_KG, *map(float, assembly[:3])]
    heater_table = {"kind": "constant_cp", "cp_J_kg_K": float(assembly[3]) / HEATER_MASS_KG,
                    "T_min_K": 4.0, "T_max_K": 300.0}
    records, channels = {}, {}
    for name, ys in col.items():
        electrical = name in ("U_sense", "I_sense")
        channels[name] = {"unit": {"U_sense": "V", "I_sense": "A"}.get(name, "K"),
                          "location": "heater_sense" if electrical else name,
                          "reconstruction": "previous" if electrical else "linear",
                          "max_gap_s": float(np.diff(times).max()) + 1e-8,
                          "aperture_model": "point"}
        records[name] = [{"channel": name, "t_s": float(t), "value": float(y),
                          "quality": "good", "aperture_start_s": float(t),
                          "aperture_end_s": float(t), "available_at_s": float(t)}
                         for t, y in zip(times, ys, strict=True)]
    result = {}
    for label, layout in layouts.items():
        # Material table on the public interpolation support of this layout only.
        grid = np.unique(np.r_[4.0, *(col[name] for name in layout), 300.0])
        i = np.clip(np.searchsorted(curve.t, grid, side="right") - 1, 0, len(curve.t) - 2)
        dx = grid - curve.t[i]
        slope = (curve.y[i + 1] - curve.y[i]) / (curve.t[i + 1] - curve.t[i])
        h = curve.area[i] + dx * (curve.y[i] + 0.5 * dx * slope)
        distinct = np.r_[True, np.diff(h) > 0]
        h_table = {"kind": "H_table", "T_K": grid[distinct].tolist(),
                   "H_J_kg": h[distinct].tolist()}
        sensors = [*layout, "T2", "T1_context", "U_sense", "I_sense"]
        journal = {
            "schema_version": 1, "run_id": scenario, "assembly_id": scenario,
            "origin": {"kind": "test_only"},
            "snapshot": {"assembly": scenario, "scheme": label, "calibration": {},
                         "software": "CVTL OED-1", "clock": {"epoch": "synthetic", "unit": "s",
                                                             "monotonic": True}},
            "channels": {name: channels[name] for name in sensors},
            "records": sorted((r for name in sensors for r in records[name]),
                              key=lambda row: row["t_s"]),
            "commands": [],
        }
        parts = [{"id": part, "mass_kg": mass[i], "temperature_channel": NODES[point],
                  "model": heater_table if i == 0 else h_table,
                  "source": "test_only; fixed nominal inventory"}
                 for i, (part, point) in enumerate(zip(NODES, part_map(layout), strict=True))]
        passport = {
            "schema_version": 1, "assembly_id": scenario, "status": "test_only",
            "boundary": "object_to_stage2", "parts": parts,
            "branches": [{"id": "heater", "voltage_channel": "U_sense", "current_channel": "I_sense",
                          "current_sign": 1, "physical_boundary": "heater_sense"}],
            "temperatures": {"Tf": layout[0], "T2": "T2", "T1": "T1_context", "screens": []},
            "background": {"status": "unknown", "constant_W": None, "radiation": [],
                           "conduction": [], "source": "unknown to estimator"},
            "field_correction": {"status": "test_only", "constant_W": 0.0,
                                 "source": "uncorrected sensor storage"},
            "uncertainty": {"kind": "scenario", "parameters": [], "covariance": [], "samples": 1,
                            "seed": 20261203, "coverage": 0.95},
            "window_lengths_s": [6, 12, 24], "step_s": stride,
            "start_s": float(times[0]), "end_s": float(times[-1]),
        }
        rows = estimate_sensor_layout(journal, passport)["windows"]
        result[label] = [{"a_s": r["a_s"], "b_s": r["b_s"], "T2_mean_K": r["T2_mean_K"],
                          "combo_W": r["measurable_combination_W"]} for r in rows]
    return result


def compare_frozen(estimates_path, truth_path, jump_times):
    """Checker only: load frozen estimates first, then the private energy reference."""
    estimates = json.loads(estimates_path.read_bytes())
    truth = json.loads(truth_path.read_bytes())
    times, eb, eqc = (np.array(truth[key]) for key in ("times_s", "E_B_J", "E_qc_J"))
    for layout, rows in estimates.items():
        for row in rows:
            a, b = row["a_s"], row["b_s"]
            i, j = np.searchsorted(times, (a, b))
            if times[i] != a or times[j] != b:
                raise ValueError("checker reference lacks exact window endpoints")
            # Compare at identical E_B: adding the same reference background to
            # both sides cancels; no absolute q is claimed by the estimator.
            q_contact = (eqc[j] - eqc[i]) / (b - a)
            background = (eb[j] - eb[i]) / (b - a)
            ref = q_contact - background
            spatial = None if row["combo_W"] is None else 1000 * (ref - row["combo_W"])
            yield {"layout": layout, **row, "reference_combo_W": float(ref),
                   "reference_contact_W": float(q_contact), "reference_background_W": float(background),
                   "correction_mW": spatial, "front": any(a < p < b for p in jump_times)}
