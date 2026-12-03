#!/usr/bin/env python3
"""Independent closed-form fixtures for the contact-flow analyzer.

The generator writes *only* public inputs (journal + passport) under
``examples/`` and the checker truth under ``checker-private/``.  Truth is
never part of an analyzer input; the analyzer is expected to reject any
``truth``/``private`` key recursively.

Model used to build the fixtures (all numbers follow from this model, not
from the analyzer):

    C dTf/dt = P(t) + B(t) - qc
    T2(t)    = Tf(t) - 1 K
    T1       = const
    screen   = const

Analytic case: C = 10 J/K, B = 0.2 W, qc = 1.2 W,
P = 0 for t < 12 s and P = 2 W for t >= 12 s.
Then dTf/dt = -0.1 K/s before 12 s and +0.1 K/s after 12 s, and
qc = (E_h + E_B - dH_object) / L = 1.2 W in every window.

Bench-like case: C = 12.5 J/K, B = 0.35 W, qc = 0.8 W,
P = 0 for t < 15 s and P = 1.5 W for t >= 15 s.  Slopes -0.036/+0.084 K/s.

Usage:
    python3 -B -m tools.contact_flow.examples --output NEW_DIR
    python3 -B -m tools.contact_flow.examples --selftest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

SCHEMA_VERSION = 1
WINDOW_LENGTHS = (6, 12, 24)
WINDOW_STEP = 6.0
START_S = 0.0
END_S = 36.0
RECORD_END_S = 40
SEED = 20261124
COVERAGE = 0.95

# Analytic constants (SI, temperatures in K).
ANALYTIC = {
    "T0": 293.15,          # 20.00 degC
    "step": 12.0,
    "s0": -0.1,
    "s1": 0.1,
    "mass": 1.0,
    "cp": 10.0,            # C = mass*cp = 10 J/K
    "B": 0.2,
    "q": 1.2,
    "U": 4.0,
    "I": 0.5,              # U*I = 2 W after the step
    "T1": 323.15,          # 50 degC
    "screen": 350.15,      # 77 degC
    "T2_offset": 1.0,
    "I_start": -1,
    "I_end": 37,
}

# Bench-like constants; same journal schema, same model, different numbers.
BENCH = {
    "T0": 295.15,
    "step": 15.0,
    "s0": -0.036,
    "s1": 0.084,
    "mass": 2.5,
    "cp": 5.0,             # C = 12.5 J/K
    "B": 0.35,
    "q": 0.8,
    "U": 3.0,
    "I": 0.5,              # U*I = 1.5 W after the step
    "T1": 323.15,
    "screen": 350.15,
    "T2_offset": 1.0,
    "I_start": -1,
    "I_end": 37,
}


# ---------------------------------------------------------------------------
# model helpers
# ---------------------------------------------------------------------------

def _tf(cfg: dict, t: float) -> float:
    """Piecewise-linear object temperature of the closed-form model."""
    if t <= cfg["step"]:
        return cfg["T0"] + cfg["s0"] * t
    return cfg["T0"] + cfg["s0"] * cfg["step"] + cfg["s1"] * (t - cfg["step"])


def _t2(cfg: dict, t: float) -> float:
    return _tf(cfg, t) - cfg["T2_offset"]


def _mean_linear(f, a: float, b: float, step: float) -> float:
    knots = sorted({float(a), float(b)} | ({float(step)} if a < step < b else set()))
    total = sum(0.5 * (f(x) + f(y)) * (y - x) for x, y in zip(knots, knots[1:]))
    return total / (b - a)


def _minmax_linear(f, a: float, b: float, step: float):
    values = [f(a), f(b)]
    if a < step < b:
        values.append(f(step))
    return min(values), max(values)


def _schedule():
    """Deterministic window table: length-major, 6 s stride."""
    out = []
    for L in WINDOW_LENGTHS:
        index = 0
        a = START_S
        while a + L <= END_S + 1e-12:
            out.append((float(L), float(a), float(a + L), f"{L:g}s-{index:06d}"))
            a += WINDOW_STEP
            index += 1
    return out


def _int_tf4(cfg: dict, a: float, b: float) -> float:
    """Exact integral of Tf(t)**4 over [a, b] (Tf piecewise linear)."""
    if b <= a:
        return 0.0
    cuts = {a, b}
    if a < cfg["step"] < b:
        cuts.add(cfg["step"])
    k0 = int(math.ceil(a))
    k1 = int(math.floor(b))
    for k in range(k0, k1 + 1):
        if a < k < b:
            cuts.add(float(k))
    pts = sorted(cuts)
    total = 0.0
    for t0, t1 in zip(pts, pts[1:]):
        s = cfg["s0"] if t1 <= cfg["step"] else cfg["s1"]
        T0 = _tf(cfg, t0)
        T1 = T0 + s * (t1 - t0)
        if abs(s) < 1e-15:
            total += T0 ** 4 * (t1 - t0)
        else:
            total += (T1 ** 5 - T0 ** 5) / (5.0 * s)
    return total


def radiation_coefficient(cfg: dict = None, screen_k: float = None) -> float:
    """Coefficient so that B(Tf(step)) = 0.2 W for the analytic screen."""
    cfg = ANALYTIC if cfg is None else cfg
    screen_k = cfg["screen"] if screen_k is None else screen_k
    return cfg["B"] / (screen_k ** 4 - _tf(cfg, cfg["step"]) ** 4)


# ---------------------------------------------------------------------------
# journal / passport builders
# ---------------------------------------------------------------------------

CHANNEL_META = {
    "Tf": dict(unit="K", location="object", reconstruction="linear",
               max_gap_s=2.0, aperture_model="point"),
    "T2": dict(unit="K", location="stage2_surface", reconstruction="linear",
               max_gap_s=2.0, aperture_model="point"),
    "T1": dict(unit="K", location="stage1_reference", reconstruction="linear",
               max_gap_s=2.0, aperture_model="point"),
    "screen": dict(unit="K", location="radiation_screen", reconstruction="linear",
                   max_gap_s=2.0, aperture_model="point"),
    "U_sense": dict(unit="V", location="heater_sense", reconstruction="previous",
                    max_gap_s=2.0, aperture_model="point"),
    "I_sense": dict(unit="A", location="heater_sense", reconstruction="previous",
                    max_gap_s=2.0, aperture_model="point"),
}


def _record(channel: str, t: float, value: float, available=None, quality="good"):
    return {
        "channel": channel,
        "t_s": float(t),
        "aperture_start_s": float(t),
        "aperture_end_s": float(t),
        "available_at_s": float(t if available is None else available),
        "value": float(value),
        "quality": quality,
    }


def _journal(cfg: dict, run_id: str, assembly_id: str, description: str,
             current_sign: int = 1, u_reconstruction: str = "previous"):
    records = []
    for t in range(0, RECORD_END_S + 1):
        records.append(_record("Tf", t, _tf(cfg, t)))
        records.append(_record("T2", t, _t2(cfg, t)))
        records.append(_record("T1", t, cfg["T1"]))
        records.append(_record("screen", t, cfg["screen"]))
        u = cfg["U"] if t >= cfg["step"] else 0.0
        records.append(_record("U_sense", t, u))
    for t in range(cfg["I_start"], cfg["I_end"] + 1):
        records.append(_record("I_sense", t, current_sign * cfg["I"]))
    channels = copy.deepcopy(CHANNEL_META)
    channels["U_sense"]["reconstruction"] = u_reconstruction
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "assembly_id": assembly_id,
        "origin": {"kind": "test_only", "description": description},
        "snapshot": {
            "assembly": "synthetic object -> stage2 boundary",
            "scheme": "closed-form piecewise-linear",
            "calibration": {
                "aperture": "point",
                "note": "point samples; finite-aperture reconstruction is not exercised",
            },
            "software": "tools/contact_flow/examples.py v1",
            "clock": {"epoch": "synthetic monotonic", "unit": "s", "monotonic": True},
        },
        "channels": channels,
        "records": records,
        "commands": [{
            "t_s": float(cfg["step"]),
            "kind": "setpoint",
            "channel": "heater",
            "value_W": float(cfg["mass"] * cfg["cp"] * cfg["s1"] + cfg["q"] - cfg["B"]),
            "saturated": False,
        }],
    }


def _passport(cfg: dict, assembly_id: str, *, background=None, field=None,
              uncertainty=None, current_sign: int = 1, status: str = "test_only"):
    background = background or {
        "status": "known",
        "constant_W": float(cfg["B"]),
        "radiation": [],
        "conduction": [],
        "source": "closed-form fixture: constant object-side leak",
    }
    field = field or {
        "status": "validated",
        "constant_W": 0.0,
        "source": "no transient field term in the closed-form fixture",
    }
    uncertainty = uncertainty or {
        "kind": "scenario",
        "parameters": [],
        "covariance": [],
        "samples": 1,
        "seed": SEED,
        "coverage": COVERAGE,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "assembly_id": assembly_id,
        "status": status,
        "boundary": "object_to_stage2",
        "parts": [{
            "id": "object",
            "mass_kg": float(cfg["mass"]),
            "temperature_channel": "Tf",
            "model": {
                "kind": "constant_cp",
                "cp_J_kg_K": float(cfg["cp"]),
                "T_min_K": 250.0,
                "T_max_K": 350.0,
            },
            "source": "closed-form fixture",
        }],
        "branches": [{
            "id": "heater",
            "voltage_channel": "U_sense",
            "current_channel": "I_sense",
            "current_sign": int(current_sign),
            "physical_boundary": "heater_sense",
        }],
        "temperatures": {"Tf": "Tf", "T2": "T2", "T1": "T1", "screens": ["screen"]},
        "background": background,
        "field_correction": field,
        "uncertainty": uncertainty,
        "window_lengths_s": list(WINDOW_LENGTHS),
        "step_s": WINDOW_STEP,
        "start_s": START_S,
        "end_s": END_S,
    }


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------

def analytic_case():
    return (_journal(ANALYTIC, "analytic-cooling-off", "SYN-ANALYTIC-001",
                     "closed-form analytic cooling; 0 W then 2 W at 12 s"),
            _passport(ANALYTIC, "SYN-ANALYTIC-001"))


def bench_case():
    return (_journal(BENCH, "bench-synthetic-001", "SYN-BENCH-001",
                     "bench-format-like synthetic record; test_only"),
            _passport(BENCH, "SYN-BENCH-001"))


def missing_case():
    journal, passport = analytic_case()
    journal["run_id"] = "analytic-missing-Tf"
    journal["records"] = [
        r for r in journal["records"]
        if not (r["channel"] == "Tf" and 10.0 <= r["t_s"] <= 15.0)
    ]
    return journal, passport


def unknown_case():
    journal, passport = analytic_case()
    passport = copy.deepcopy(passport)
    passport["background"] = {
        "status": "unknown",
        "constant_W": None,   # structural unknown, never a zero centre
        "radiation": [],
        "conduction": [],
        "source": "object-side leak unknown; null means no centre was measured",
    }
    passport["uncertainty"] = {
        "kind": "unknown",
        "parameters": [],
        "covariance": [],
        "samples": 1,
        "seed": SEED,
        "coverage": COVERAGE,
    }
    return journal, passport


def sign_case():
    journal = _journal(ANALYTIC, "analytic-current-sign", "SYN-ANALYTIC-002",
                       "negative measured current with passport current_sign=-1",
                       current_sign=-1)
    passport = _passport(ANALYTIC, "SYN-ANALYTIC-002", current_sign=-1)
    return journal, passport


def radiation_case(screen_k: float = None):
    screen_k = ANALYTIC["screen"] if screen_k is None else float(screen_k)
    journal = _journal(ANALYTIC, f"analytic-radiation-{screen_k:g}",
                       "SYN-ANALYTIC-003", "radiation background against the screen channel")
    for r in journal["records"]:
        if r["channel"] == "screen":
            r["value"] = screen_k
    coef = radiation_coefficient(ANALYTIC, screen_k)
    passport = _passport(ANALYTIC, "SYN-ANALYTIC-003", background={
        "status": "known",
        "constant_W": 0.0,
        "radiation": [{"screen": "screen", "coefficient_W_K4": coef}],
        "conduction": [],
        "source": "closed-form radiation coefficient tied to screen channel",
    })
    return journal, passport


def gaussian_case():
    journal, passport = analytic_case()
    passport = copy.deepcopy(passport)
    passport["uncertainty"] = {
        "kind": "gaussian",
        "parameters": [
            {"name": "background", "targets": ["background:constant"], "sd": 0.03,
             "source": "fixture: 1 sigma leak uncertainty"},
            {"name": "cp_object", "targets": ["cp:object"], "sd": 0.01,
             "source": "fixture: 1 sigma relative heat-capacity uncertainty"},
        ],
        "covariance": [[0.0009, 0.0], [0.0, 0.0001]],
        "samples": 512,
        "seed": SEED,
        "coverage": COVERAGE,
    }
    return journal, passport


def shared_offset_case():
    journal, passport = analytic_case()
    passport = copy.deepcopy(passport)
    passport["uncertainty"] = {
        "kind": "gaussian",
        "parameters": [{
            "name": "offset_Tf",
            "targets": ["offset:Tf"],
            "sd": 0.5,
            "source": "fixture: one common object-temperature offset",
        }],
        "covariance": [[0.25]],
        "samples": 512,
        "seed": SEED,
        "coverage": COVERAGE,
    }
    return journal, passport


def online_case():
    journal, passport = analytic_case()
    journal = copy.deepcopy(journal)
    journal["run_id"] = "analytic-late-delivery"
    for r in journal["records"]:
        if r["channel"] == "Tf" and r["t_s"] == END_S:
            r["available_at_s"] = 40.0
    return journal, passport


# ---------------------------------------------------------------------------
# truth
# ---------------------------------------------------------------------------

def _truth_windows(cfg: dict, *, current_sign: int = 1, radiation=None,
                   screen_k: float = None, field_w: float = 0.0):
    coef = None
    if radiation:
        # The coefficient is fixed once (calibrated at the nominal screen);
        # changing the screen temperature then changes the radiative inflow.
        coef = radiation_coefficient(cfg, cfg["screen"])
    out = {}
    for L, a, b, wid in _schedule():
        overlap = max(0.0, b - max(a, cfg["step"]))
        e_h = cfg["U"] * current_sign * cfg["I"] * overlap
        if coef is None:
            e_b = cfg["B"] * L
        else:
            e_b = coef * ((screen_k ** 4) * L - _int_tf4(cfg, a, b))
        dh = cfg["mass"] * cfg["cp"] * (_tf(cfg, b) - _tf(cfg, a)) + field_w * L
        q = (e_h + e_b - dh) / L
        t2_min, t2_max = _minmax_linear(lambda t: _t2(cfg, t), a, b, cfg["step"])
        out[wid] = {
            "window_id": wid,
            "L_s": L,
            "a_s": a,
            "b_s": b,
            "E_h_J": e_h,
            "E_B_J": e_b,
            "delta_H_object_J": dh,
            "qc_W": q,
            "measurable_combination_W": (e_h - dh) / L,
            "Tf_mean_K": _mean_linear(lambda t: _tf(cfg, t), a, b, cfg["step"]),
            "T2_min_K": t2_min,
            "T2_mean_K": _mean_linear(lambda t: _t2(cfg, t), a, b, cfg["step"]),
            "T2_max_K": t2_max,
            "T1_mean_K": cfg["T1"],
            "screen_mean_K": screen_k if screen_k is not None else cfg["screen"],
        }
    return out


def _constants(cfg: dict, current_sign: int = 1):
    return {
        "mass_kg": cfg["mass"],
        "cp_J_kg_K": cfg["cp"],
        "C_J_K": cfg["mass"] * cfg["cp"],
        "B_W": cfg["B"],
        "qc_W": cfg["q"],
        "T0_K": cfg["T0"],
        "step_s": cfg["step"],
        "slope_before_K_s": cfg["s0"],
        "slope_after_K_s": cfg["s1"],
        "U_V": cfg["U"],
        "I_A": current_sign * cfg["I"],
        "current_sign": current_sign,
        "T1_K": cfg["T1"],
        "screen_K": cfg["screen"],
        "T2_offset_K": cfg["T2_offset"],
        "window_lengths_s": list(WINDOW_LENGTHS),
        "window_step_s": WINDOW_STEP,
        "start_s": START_S,
        "end_s": END_S,
        "truth_model": "closed-form piecewise-linear; independent of analyze.py",
    }


def build_truth():
    analytic = _truth_windows(ANALYTIC)
    bench = _truth_windows(BENCH)
    sign = _truth_windows(ANALYTIC, current_sign=-1)
    radiation = _truth_windows(ANALYTIC, radiation=True, screen_k=ANALYTIC["screen"])
    radiation_cool = _truth_windows(ANALYTIC, radiation=True, screen_k=340.15)
    gauss = _truth_windows(ANALYTIC)
    # Independent GUM expectation for the Gaussian case:
    # q = (E_h + B*L - C*dT)/L, C = m*cp*(1+delta_cp)
    for wid, row in gauss.items():
        L = row["L_s"]
        dh = row["delta_H_object_J"]
        row["u_GUM_W"] = math.sqrt(0.03 ** 2 + (dh / L * 0.01) ** 2)

    missing = {
        "expected": {
            wid: {
                "status": "conditional_estimate" if wid not in {
                    "6s-000001", "6s-000002",
                    "12s-000000", "12s-000001", "12s-000002",
                    "24s-000000", "24s-000001", "24s-000002",
                } else "not_determined",
                "reason_contains": None if wid in {
                    "6s-000003", "6s-000004", "6s-000005",
                    "12s-000003", "12s-000004",
                } else "measurement_gap:Tf",
            }
            for wid in analytic
        },
        "gap_s": [10.0, 15.0],
        "note": "Tf records at 10..15 s are absent; interpolation across the gap is refused",
    }

    unknown = {
        "expected": {
            wid: {
                "status": "not_determined",
                "qc_W": None,
                "measurable_combination_W": row["measurable_combination_W"],
                "reason_contains": "unknown_object_background",
            }
            for wid, row in analytic.items()
        },
        "note": "background constant_W is null (unknown centre): absolute qc is blocked, "
                "the identified combination is (E_h-dH)/L and must not be reported as 0 W",
    }

    online = {
        "late_record": {"channel": "Tf", "t_s": END_S, "available_at_s": 40.0},
        "expected": {
            "6s-000005": "not_determined",
            "12s-000004": "not_determined",
            "24s-000002": "not_determined",
            "6s-000004": "conditional_estimate",
            "12s-000003": "conditional_estimate",
            "24s-000001": "conditional_estimate",
        },
        "reason_contains": "no_time_support_or_not_delivered:Tf",
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "tools/contact_flow/examples.py",
        "private": True,
        "warning": "checker-private truth; never pass as an analyzer input",
        "constants": {
            "analytic": _constants(ANALYTIC),
            "bench": _constants(BENCH),
        },
        "cases": {
            "analytic": {
                "journal": "examples/analytic-journal.json",
                "passport": "examples/analytic-passport.json",
                "windows": analytic,
            },
            "bench": {
                "journal": "examples/bench-journal.json",
                "passport": "examples/bench-passport.json",
                "windows": bench,
            },
            "missing": {
                "journal": "examples/missing-journal.json",
                "passport": "examples/analytic-passport.json",
                **missing,
            },
            "unknown": {
                "journal": "examples/analytic-journal.json",
                "passport": "examples/unknown-passport.json",
                **unknown,
            },
            "sign": {
                "description": "negative measured current, passport current_sign=-1",
                "windows": sign,
            },
            "radiation": {
                "screen_K": ANALYTIC["screen"],
                "coefficient_W_K4": radiation_coefficient(ANALYTIC),
                "windows": radiation,
            },
            "radiation_cool_screen": {
                "screen_K": 340.15,
                "coefficient_W_K4": radiation_coefficient(ANALYTIC),
                "windows": radiation_cool,
            },
            "gaussian": {
                "parameters": {
                    "background_sd_W": 0.03,
                    "cp_relative_sd": 0.01,
                    "samples": 512,
                    "seed": SEED,
                    "coverage": COVERAGE,
                },
                "windows": gauss,
            },
            "shared_offset": {
                "description": "one common offset on Tf; constant cp cancels in dH",
                "windows": analytic,
                "u_GUM_W": 0.0,
            },
            "online": online,
        },
    }


def build_bundle():
    """Return ({example filename: object}, truth)."""
    analytic_j, analytic_p = analytic_case()
    bench_j, bench_p = bench_case()
    missing_j, _ = missing_case()
    _, unknown_p = unknown_case()
    examples = {
        "analytic-journal.json": analytic_j,
        "analytic-passport.json": analytic_p,
        "bench-journal.json": bench_j,
        "bench-passport.json": bench_p,
        "missing-journal.json": missing_j,
        "unknown-passport.json": unknown_p,
    }
    return examples, build_truth()


# ---------------------------------------------------------------------------
# self checks
# ---------------------------------------------------------------------------

PRIVATE_WORDS = ("truth", "private", "qc_true", "contact_energy")


def _assert_no_private(value, path="root"):
    if isinstance(value, dict):
        for key, child in value.items():
            if any(word in key.lower() for word in PRIVATE_WORDS):
                raise AssertionError(f"private/truth key at {path}: {key}")
            _assert_no_private(child, f"{path}.{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _assert_no_private(child, f"{path}[{i}]")


def _finite_tree(value):
    if isinstance(value, dict):
        for child in value.values():
            _finite_tree(child)
    elif isinstance(value, list):
        for child in value:
            _finite_tree(child)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise AssertionError("non-finite number in fixture")
    elif isinstance(value, bool) or isinstance(value, int) or isinstance(value, str) or value is None:
        pass
    else:
        raise AssertionError(f"non-JSON value {type(value)!r}")


def selftest():
    examples, truth = build_bundle()
    for name, obj in examples.items():
        _assert_no_private(obj, name)
        _finite_tree(obj)
    _finite_tree(truth)

    analytic = truth["cases"]["analytic"]["windows"]
    bench = truth["cases"]["bench"]["windows"]
    assert len(analytic) == 14 == len(bench)
    for wid, row in analytic.items():
        assert abs(row["qc_W"] - ANALYTIC["q"]) < 1e-9, (wid, row["qc_W"])
        assert abs(row["measurable_combination_W"] - (ANALYTIC["q"] - ANALYTIC["B"])) < 1e-9
    for wid, row in bench.items():
        assert abs(row["qc_W"] - BENCH["q"]) < 1e-9, (wid, row["qc_W"])
    full = analytic["24s-000002"]          # [12, 36] s: the whole heated phase
    assert abs(full["E_h_J"] - 48.0) < 1e-12
    assert abs(full["E_B_J"] - 4.8) < 1e-12
    assert abs(full["delta_H_object_J"] - 24.0) < 1e-12
    # Step exactness: window immediately before the front has no heater energy.
    assert abs(analytic["6s-000001"]["E_h_J"]) < 1e-12
    assert abs(analytic["6s-000001"]["qc_W"] - 1.2) < 1e-9
    # Radiation background actually varies with the screen temperature.
    rad = truth["cases"]["radiation"]["windows"]["24s-000002"]["qc_W"]
    cool = truth["cases"]["radiation_cool_screen"]["windows"]["24s-000002"]["qc_W"]
    assert abs(rad - cool) > 0.01
    # Unknown-background combination is the identifiable part, not zero.
    unk = truth["cases"]["unknown"]["expected"]["24s-000002"]
    assert abs(unk["measurable_combination_W"] - 1.0) < 1e-9
    # Missing-gap statuses.
    miss = truth["cases"]["missing"]["expected"]
    assert miss["6s-000001"]["status"] == "not_determined"
    assert miss["6s-000003"]["status"] == "conditional_estimate"
    summary = {
        "examples": sorted(examples),
        "windows_per_case": len(analytic),
        "analytic_qc_W": ANALYTIC["q"],
        "bench_qc_W": BENCH["q"],
        "analytic_full_window": {k: full[k] for k in
                                 ("E_h_J", "E_B_J", "delta_H_object_J", "qc_W")},
        "radiation_qc_W_12_36": rad,
        "radiation_cool_qc_W_12_36": cool,
        "unknown_combination_W": unk["measurable_combination_W"],
        "sha256": {name: hashlib.sha256(
            (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
        ).hexdigest() for name, obj in examples.items()},
        "selftest": "PASS",
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return summary


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def _dump(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_bundle(out: Path, force: bool = False):
    examples, truth = build_bundle()
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not force:
        raise SystemExit(f"refusing to overwrite non-empty output: {out} (use --force)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples").mkdir(exist_ok=True)
    (out / "checker-private").mkdir(exist_ok=True)
    files = {}
    for name, obj in examples.items():
        path = out / "examples" / name
        _dump(path, obj)
        files[f"examples/{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    truth_path = out / "checker-private" / "truth.json"
    _dump(truth_path, truth)
    files["checker-private/truth.json"] = hashlib.sha256(truth_path.read_bytes()).hexdigest()
    summary = {
        "output": str(out),
        "files": files,
        "window_count": len(truth["cases"]["analytic"]["windows"]),
        "analytic_qc_W": ANALYTIC["q"],
        "bench_qc_W": BENCH["q"],
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", help="new directory for examples/ and checker-private/")
    parser.add_argument("--force", action="store_true", help="allow writing into a non-empty directory")
    parser.add_argument("--selftest", action="store_true", help="check the closed-form fixtures only")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if not args.output:
        parser.error("--output is required unless --selftest is used")
    write_bundle(Path(args.output), force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
