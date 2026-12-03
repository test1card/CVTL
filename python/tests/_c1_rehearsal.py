"""Frozen synthetic C1 rehearsal for tests and offline analysis.

Generate with ``python -B python/tests/_c1_rehearsal.py NEW_DIRECTORY``.
Only the CSV, mapping and passport are estimator inputs. The fourth output,
``truth-reference.json``, is for the checker after the estimate is frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import numpy as np

from cvtl_v2._oed_thermal import make_forward
from cvtl_v2.materials import load_nist

_RUN_ID = "c1-rehearsal-v1"
_ASSEMBLY_ID = "c1-rehearsal-four-node-v1"
_SAMPLE_S = 2
_COOLDOWN = (
    (0, 300),
    (720, 200),
    (1320, 100),
    (1740, 40),
    (1920, 15),
    (2040, 6),
    (2160, 4),
)
_PROBE_PULSES = (
    (2240, 2260, 0.6),
    (2320, 2348, 1.2),
    (2404, 2440, 2.5),
    (2492, 2540, 4.0),
)
# (start [s], end [s], boundary plateau [K], heater power [W]); power is
# right-held from start, T2 rises linearly over the first 48 s of each stage.
_PLATEAUS = (
    (2584, 3064, 4.5, 0.0),
    (3064, 3544, 8.0, 2.0),
    (3544, 4024, 13.0, 6.0),
    (4024, 4504, 22.0, 14.0),
)
_RAMP_S = 48
_STABLE_FROM_S = 144
_STABLE_UNTIL_S = 456
_OMITTED_S = (254, 256, 902, 1450, 1982, 1984, 1986)
_BAD_S = (482, 1104, 1756, 2112)
_WINDOW_LENGTHS_S = (6, 12, 24)
_SEED = 20261203
_HEATER_MASS_KG = 0.005
_HEATER_RESISTANCE_OHM = 4.0
_B_W = 0.015
# Three OFHC masses [kg], heater heat capacity [J/K], two A/L ratios [m].
_ASSEMBLY = (0.36, 0.32, 0.292, 1.2, 0.018, 0.020)
_PART_CHANNELS = {
    "heater": "T_heater",
    "cu_top": "Tf_hot",
    "cu_mid": "Tf_mid",
    "cu_bot": "Tf_tail",
}
_CHANNELS = {
    "T2": ("T2_K", "K", "stage2"),
    "T1": ("T1_K", "K", "stage1"),
    "T_heater": ("T_heater_K", "K", "heater"),
    "Tf_hot": ("Tf_hot_K", "K", "cu_top"),
    "Tf_mid": ("Tf_mid_K", "K", "cu_mid"),
    "Tf_tail": ("Tf_tail_K", "K", "cu_bot"),
    "Tf_check": ("Tf_check_K", "K", "between_cu_top_and_cu_mid"),
    "U_sense": ("U_sense_V", "V", "heater_sense"),
    "I_sense": ("I_sense_A", "A", "heater_sense"),
}


def _simulate():
    times = np.arange(0, _PLATEAUS[-1][1] + _SAMPLE_S, _SAMPLE_S)
    t2_knots = list(_COOLDOWN)
    previous_k = t2_knots[-1][1]
    for a, _, target_k, _ in _PLATEAUS:
        t2_knots.extend(((a, previous_k), (a + _RAMP_S, target_k)))
        previous_k = target_k
    t2 = np.interp(times, *zip(*t2_knots, strict=True))
    # T1 is a recorded warm-stage context only. Reuse its history as the
    # unused screen/intercept arguments of the forward solver.
    t1 = np.interp(times, (0, 720, 1580, 2160), (298, 114, 55, 50))
    power = np.zeros_like(t2)
    for a, b, watts in _PROBE_PULSES:
        power[(a <= times) & (times < b)] = watts
    for a, _, _, watts in _PLATEAUS:
        power[times >= a] = watts
    jumps = times[1:][np.diff(power) != 0]
    # Nominal cp, a temperature-dependent contact, and no cooler law. The
    # finite -1000 log coefficients exponentiate to exactly zero in binary64.
    theta = np.array(
        [0.0] * 4
        + list(np.log([2.4, 3.0, 3.4, 4.0]))
        + [np.log(1.7), 0.0, -1000.0, -1000.0, _B_W]
        + [0.0] * 4
    )
    # Resolve the stiff copper modes over the long prescribed cooldown. Use
    # a primal tolerance checked against the tighter OED-1 defaults.
    forward = jax.jit(
        make_forward(
            times, jumps, rtol=1e-8, atol=2e-9, max_steps=131072, initial_k=299.95
        )
    )
    result = forward(theta, np.asarray(_ASSEMBLY), np.column_stack((t2, t1, t1, power)))
    if not result.ok:
        raise RuntimeError(
            f"C1 fixture forward solve failed: {result.accepted} accepted, "
            f"{result.rejected} rejected"
        )
    return (
        times,
        t2,
        t1,
        power,
        jumps,
        np.asarray(result.temperatures_k),
        np.asarray(result.states_j),
    )


def _mapping():
    return {
        "delimiter": ",",
        "time_column": "elapsed_s",
        "time_unit": "s",
        "run_id": _RUN_ID,
        "assembly_id": _ASSEMBLY_ID,
        "origin": {
            "kind": "test_only",
            "description": "Synthetic combined C1 rehearsal",
        },
        "snapshot": {
            "assembly": _ASSEMBLY_ID,
            "scheme": "CryoDAQ-like single-clock table",
            "calibration": {
                "aperture": "point",
                "note": "Synthetic UI uses a fixed resistance; Tf_check is diagnostic-only.",
            },
            "software": "CVTL _oed_thermal.make_forward",
            "clock": {"epoch": "synthetic start", "unit": "s", "monotonic": True},
        },
        "channels": {
            name: {
                "column": column,
                "unit": unit,
                "location": location,
                "reconstruction": "linear" if unit == "K" else "previous",
                "aperture_s": 0.0,
                "aperture_model": "point",
                "max_gap_s": _SAMPLE_S,
                "quality_column": "quality",
            }
            for name, (column, unit, location) in _CHANNELS.items()
        },
    }


def _passport(start_s, end_s):
    cp = load_nist("ofhc_rrr100")._cp
    # Exactly the nominal forward model's piecewise-linear cp grid. Using a
    # coarse H table would introduce interpolation error unrelated to storage.
    copper = {"kind": "cp_table", "T_K": cp.t.tolist(), "cp_J_kg_K": cp.y.tolist()}
    heater = {
        "kind": "constant_cp",
        "cp_J_kg_K": _ASSEMBLY[3] / _HEATER_MASS_KG,
        "T_min_K": 4.0,
        "T_max_K": 300.0,
    }
    parts = [
        {
            "id": part,
            "temperature_channel": channel,
            "mass_kg": mass,
            "model": heater if part == "heater" else copper,
            "source": (
                "Synthetic constant heater heat capacity"
                if part == "heater"
                else "Nominal NIST OFHC RRR100 via data/materials/nist.csv"
            ),
        }
        for (part, channel), mass in zip(
            _PART_CHANNELS.items(), (_HEATER_MASS_KG, *_ASSEMBLY[:3]), strict=True
        )
    ]
    return {
        "schema_version": 1,
        "assembly_id": _ASSEMBLY_ID,
        "status": "test_only",
        "boundary": "object_to_stage2",
        "parts": parts,
        "branches": [
            {
                "id": "heater",
                "voltage_channel": "U_sense",
                "current_channel": "I_sense",
                "current_sign": 1,
                "physical_boundary": "heater_sense",
            }
        ],
        "temperatures": {"Tf": "Tf_hot", "T2": "T2", "T1": "T1", "screens": []},
        "background": {
            "status": "unknown",
            "constant_W": None,
            "radiation": [],
            "conduction": [],
            "source": "Object background unavailable to estimator",
        },
        "field_correction": {
            "status": "test_only",
            "constant_W": 0.0,
            "source": "One synthetic point observation per lumped storage node",
        },
        "uncertainty": {"kind": "scenario", "parameters": [
            {"name": "probe_gain", "target": "gain:U_sense", "half_width": .001, "source": "test_only"},
            {"name": "copper_mass", "target": "mass:cu_top", "half_width": .002, "source": "test_only"},
        ]},
        "window_lengths_s": list(_WINDOW_LENGTHS_S),
        "step_s": 24,
        "start_s": int(start_s),
        "end_s": int(end_s),
    }


def _reference(times, t2, power, jumps, temps, states):
    e_hold = np.r_[0.0, np.cumsum(power[:-1] * np.diff(times))]
    closure, hold_error = {}, {}
    for length in _WINDOW_LENGTHS_S:
        n = length // _SAMPLE_S
        dy = states[n:] - states[:-n]
        residual = dy[:, :4].sum(axis=1) - dy[:, 4] - dy[:, 5] + dy[:, 6]
        closure[str(length)] = float(np.max(np.abs(residual))) / length
        power_residual = dy[:, 4] - (e_hold[n:] - e_hold[:-n])
        hold_error[str(length)] = float(np.max(np.abs(power_residual))) / length
    if max(*closure.values(), *hold_error.values()) >= 1e-6:
        raise RuntimeError("C1 fixture failed the 1 µW closure/right-hold gate")

    plateaus = []
    for a, b, target_k, watts in _PLATEAUS:
        stable_a, stable_b = a + _STABLE_FROM_S, a + _STABLE_UNTIL_S
        i, j = np.searchsorted(times, (stable_a, stable_b))
        duration = stable_b - stable_a
        dy = states[j] - states[i]
        mean_storage = float(dy[:4].sum()) / duration
        span_k = float(np.max(np.ptp(temps[i : j + 1], axis=0)))
        if (
            duration < 300
            or not np.all(t2[i : j + 1] == target_k)
            or not np.all(power[i : j + 1] == watts)
            or span_k >= 1e-4
            or abs(mean_storage) >= 1e-6
        ):
            raise RuntimeError(f"C1 fixture did not settle on the {watts:g} W plateau")
        plateaus.append(
            {
                "start_s": a,
                "end_s": b,
                "stable_start_s": stable_a,
                "stable_end_s": stable_b,
                "T2_K": target_k,
                "P_heater_W": watts,
                "mean_qc_W": float(dy[6]) / duration,
                "mean_qc_minus_B_W": float(dy[6] - dy[5]) / duration,
                "mean_storage_W": mean_storage,
                "max_node_temperature_span_K": span_k,
            }
        )
    return {
        "schema_version": 1,
        "run_id": _RUN_ID,
        "boundary": "object_to_stage2",
        "times_s": times.tolist(),
        "jump_times_s": jumps.tolist(),
        "node_order": list(_PART_CHANNELS),
        "H_object_J": states[:, :4].sum(axis=1).tolist(),
        "E_h_J": states[:, 4].tolist(),
        "E_B_J": states[:, 5].tolist(),
        "E_qc_J": states[:, 6].tolist(),
        "B_W": _B_W,
        "cooldown_end_s": _COOLDOWN[-1][0],
        "omitted_s": list(_OMITTED_S),
        "bad_s": list(_BAD_S),
        "probe_pulses": [
            {"start_s": a, "end_s": b, "P_heater_W": p} for a, b, p in _PROBE_PULSES
        ],
        "plateaus": plateaus,
        "max_closure_W_by_window_s": closure,
        "max_hold_error_W_by_window_s": hold_error,
    }


def make_rehearsal(directory: str | Path) -> dict[str, Path]:
    """Produce three public inputs and a checker-only thermal energy reference.

    CSV values use full binary64 round-trip precision; all times use seconds.
    A bad row keeps the recorded values but flags them as unusable. Missing rows
    are not filled. ``Tf_check`` uses a synthetic midpoint of top/mid copper
    plus an independently drawn, bounded diagnostic offset (20 ± 4 mK); it
    never perturbs or adds a thermal node and is not assigned to a passport part.
    Existing output files are not overwritten.
    """
    directory = Path(directory)
    paths = {
        "tabular": directory / "cryodaq-c1.csv",
        "mapping": directory / "tabular-mapping.json",
        "passport": directory / "assembly-passport.json",
        "truth": directory / "truth-reference.json",
    }
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    times, t2, t1, power, jumps, temps, states = _simulate()
    diagnostic = (
        0.5 * (temps[:, 1] + temps[:, 2])
        + 0.020
        + np.random.default_rng(_SEED).uniform(-0.004, 0.004, len(times))
    )
    voltage = np.sqrt(power * _HEATER_RESISTANCE_OHM)
    current = np.sqrt(power / _HEATER_RESISTANCE_OHM)
    columns = np.column_stack((t2, t1, temps, diagnostic, voltage, current))

    reference = _reference(times, t2, power, jumps, temps, states)
    directory.mkdir(parents=True, exist_ok=True)
    with paths["tabular"].open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["elapsed_s", *(entry[0] for entry in _CHANNELS.values()), "quality"]
        )
        for t, values in zip(times, columns, strict=True):
            if t not in _OMITTED_S:
                writer.writerow([t, *values, "bad" if t in _BAD_S else "good"])
    for key, payload in (
        ("mapping", _mapping()),
        ("passport", _passport(times[0], times[-1])),
        ("truth", reference),
    ):
        with paths[key].open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    for label, output in make_rehearsal(parser.parse_args().directory).items():
        print(f"{label}: {output}")
