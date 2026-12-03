"""Offline CAE fixture checks; reference files are isolated from contact_flow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from .contracts import ContractError, _check_json, _decode, _validate, _validate_journal

_PYTHON = Path(__file__).resolve().parents[2]
_CONTACT_FLOW = _PYTHON.parent / "tools" / "contact_flow"
_FILES = {"meta.json", "sensors.csv", "enthalpy.csv", "contact_flux.csv"}
_TOTAL = "__total__"
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TIME_ATOL = 1e-9
_POWER = "P_heater_W"
_BACKGROUND = "B_object_W"
_ENCODED_U = "cae_encoded_voltage"
_ENCODED_I = "cae_encoded_current"
_T2_BANDS = ("[0,10)", "[10,40)", "[40,∞)")


@dataclass(frozen=True)
class _PublicCase:
    root: Path
    meta: dict
    times_s: np.ndarray
    sensors: dict[str, np.ndarray]
    heater_W: np.ndarray
    metadata_sha256: str
    csv_bytes: bytes


@dataclass(frozen=True)
class CaeExport:
    """Checker-only read of a complete CAE directory, in SI."""

    meta: dict
    times_s: np.ndarray
    sensors: dict[str, np.ndarray]
    enthalpy_J: dict[str, np.ndarray]
    contact_W: np.ndarray
    contact_energy_J: np.ndarray
    heater_W: np.ndarray
    background_W: np.ndarray | None
    input_sha256: dict[str, str]


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _encoded(value):
    _check_json(value)
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)


@cache
def _meta_validator():
    schema = json.loads((_PYTHON / "schemas" / "cae-export.schema.json").read_bytes())
    passport = json.loads((_CONTACT_FLOW / "passport.schema.json").read_bytes())
    Draft202012Validator.check_schema(schema)
    registry = Registry().with_resource(passport["$id"], Resource.from_contents(passport))
    return Draft202012Validator(schema, registry=registry)


@cache
def _analyzer():
    # Use the repository's exact offline analyzer from either the root or python/.
    spec = importlib.util.spec_from_file_location("_cvtl_contact_flow", _CONTACT_FLOW / "analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _indexed(rows, name):
    indexed = {row["id"]: row for row in rows}
    _require(len(indexed) == len(rows), f"duplicate {name} id")
    return indexed


def _validate_metadata(meta):
    _check_json(meta)
    error = next(_meta_validator().iter_errors(meta), None)
    if error is not None:
        raise ContractError(f"invalid CAE meta.json at {error.json_path} ({error.validator})")
    parts = _indexed(meta["parts"], "part")
    _require(not (parts.keys() & {_TOTAL, "total"}), "reserved part id: total or __total__")
    sensors = _indexed(meta["sensors"], "sensor")
    _require(not (sensors.keys() & {_ENCODED_U, _ENCODED_I}), "reserved synthetic channel id")
    for desc in sensors.values():
        _require(any(desc["orientation"]), "CAE sensor orientation must be nonzero")
        _require(not desc["held_out"] or desc["role"] in {"object", "heater"},
                 "only an object-side sensor may be held out")
    _require(any(s["held_out"] for s in sensors.values()), "need at least one held-out object sensor")
    _require(any(s["role"] in {"object", "heater"} and not s["held_out"] for s in sensors.values()),
             "need a public object temperature sensor")
    _require(sum(s["role"] == "T2" for s in sensors.values()) == 1, "need exactly one T2 sensor")
    _require(sum(s["role"] == "T1" for s in sensors.values()) <= 1, "at most one T1 sensor")
    for key, ref, role in (("radiation", "screen", "screen"), ("conduction", "warm_channel", "warm_intercept")):
        possible = {n for n, s in sensors.items() if s["role"] == role}
        if key == "conduction":
            possible.update(n for n, s in sensors.items() if s["role"] == "T1")
        _require(all(term[ref] in possible for term in meta["background"].get(key, [])),
                 f"invalid CAE {key} channel mapping")
    for part in parts.values():
        model = part["material"]["model"]
        if model["kind"] == "constant_cp":
            valid = 0 < model["T_min_K"] < model["T_max_K"]
        else:
            t = np.asarray(model["T_K"], dtype=float)
            values = np.asarray(model["cp_J_kg_K"] if model["kind"] == "cp_table" else model["H_J_kg"], dtype=float)
            valid = (t.shape == values.shape and t[0] > 0 and np.all(np.diff(t) > 0)
                     and (model["kind"] == "cp_table" or np.all(np.diff(values) > 0)))
        _require(valid, f"invalid CAE material model for {part['id']}")


def _read_csv(raw, name, columns, *, optional=None, skip=()):
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
        header = next(reader, None)
        _require(header == columns or (optional is not None and header == [*columns, optional]),
                 f"CSV header mismatch: {name}")
        keep = [i for i, column in enumerate(header) if column not in skip]
        rows = []
        for line, row in enumerate(reader, 2):
            _require(len(row) == len(header), f"invalid CSV width: {name} record {line}")
            rows.append([_number(row[i], name) for i in keep])
        _require(len(rows) >= 2, f"missing or short CSV: {name}")
        return dict(zip((header[i] for i in keep), np.asarray(rows).T, strict=True))
    except (UnicodeError, csv.Error) as exc:
        raise ContractError(f"invalid CSV: {name}") from exc


def _number(text, name):
    if not _DECIMAL.fullmatch(text) or not np.isfinite(value := float(text)):
        raise ContractError(f"nonfinite or invalid decimal: {name}")
    return value


def _verified_csv(root, meta, name):
    raw = (root / name).read_bytes()
    _require(_sha(raw) == meta["sha256"][name], f"SHA-256 mismatch: {name}")
    return raw


def _sensor_columns(meta):
    return {s["id"]: f"T_{s['id']}_K" for s in meta["sensors"]}


def _open_public(root):
    root = Path(root).resolve()
    entries = {p.name: p for p in root.iterdir()}
    _require(entries.keys() == _FILES and all(p.is_file() and not p.is_symlink() for p in entries.values()),
             "CAE export must contain exactly four regular files: " + ", ".join(sorted(_FILES)))
    raw = entries["meta.json"].read_bytes()
    meta = _decode(raw, entries["meta.json"])
    _validate_metadata(meta)
    columns = _sensor_columns(meta)
    sensor_bytes = _verified_csv(root, meta, "sensors.csv")
    hidden = {_BACKGROUND, *(columns[s["id"]] for s in meta["sensors"] if s["held_out"])}
    data = _read_csv(sensor_bytes, "sensors.csv", ["t_s", *columns.values(), _POWER],
                     optional=_BACKGROUND, skip=hidden)
    t, power = data["t_s"], data[_POWER]
    dt = np.diff(t)
    _require(t[0] >= 0 and np.all((dt > 0) & (dt <= 1 + _TIME_ATOL)),
             "sample times must strictly increase with maximum gap <= 1 s")
    _require(np.all(power >= 0), "P_heater_W must be nonnegative")
    _require(meta["fronts_s"] == t[1:][power[1:] != power[:-1]].tolist(),
             "fronts_s must equal the ordered exact P_heater_W change times")
    series = {key: data[column] for key, column in columns.items() if column in data}
    for key, values in series.items():
        _require(np.all(values > 0), f"nonpositive Kelvin temperature: {key}")
    return _PublicCase(root, meta, t, series, power, _sha(raw), sensor_bytes)


def _open_reference(public):
    meta, t = public.meta, public.times_s
    columns = _sensor_columns(meta)
    data = _read_csv(public.csv_bytes, "sensors.csv", ["t_s", *columns.values(), _POWER], optional=_BACKGROUND)
    sensors = {key: data[column] for key, column in columns.items()}
    for key, values in sensors.items():
        _require(np.all(values > 0), f"nonpositive Kelvin temperature: {key}")
    bg = data.get(_BACKGROUND)
    if meta.get("background_adiabatic", False):
        _require(bg is None or np.all(bg == 0), "B_object_W contradicts background_adiabatic")
        if bg is None:
            bg = np.zeros_like(t)
    parts = {p["id"]: f"H_{p['id']}_J" for p in meta["parts"]}
    h_data = _read_csv(_verified_csv(public.root, meta, "enthalpy.csv"), "enthalpy.csv",
                       ["t_s", "H_total_J", *parts.values()])
    _require(np.array_equal(t, h_data["t_s"]), "enthalpy times do not match the sensor grid")
    h = {_TOTAL: h_data["H_total_J"], **{key: h_data[column] for key, column in parts.items()}}
    _require(np.allclose(np.sum([h[key] for key in parts], axis=0), h[_TOTAL], rtol=0, atol=1e-8),
             "object total enthalpy does not equal the sum of all parts")
    flux = _read_csv(_verified_csv(public.root, meta, "contact_flux.csv"), "contact_flux.csv",
                     ["t_s", "qc_instant_W", "E_qc_cum_J"])
    _require(np.array_equal(flux["t_s"], t), "contact-flux times do not match the sensor grid")
    _require(flux["E_qc_cum_J"][0] == 0, "cumulative contact energy must start at zero")
    return CaeExport(meta, t, sensors, h, flux["qc_instant_W"], flux["E_qc_cum_J"], public.heater_W, bg,
                     {"meta.json": public.metadata_sha256, **meta["sha256"]})


def _background_interval_means(case):
    bg = case.background_W
    if bg is None:
        return None
    if case.meta.get("background_reconstruction", "previous") == "linear":
        return 0.5 * bg[:-1] + 0.5 * bg[1:]
    return bg[:-1]


def load_cae_export(path: str | Path) -> CaeExport:
    """Read all four files for a standalone checker, never for public estimation."""
    return _open_reference(_open_public(path))


def check_cae_energy_balance(case: CaeExport, *, tolerance_W=1e-6, flux_tolerance_W=1e-6) -> dict:
    """Require signed interval closure and agreement with sampled instantaneous Q."""
    _require(np.isfinite(tolerance_W) and tolerance_W > 0 and np.isfinite(flux_tolerance_W)
             and flux_tolerance_W > 0, "energy/flux tolerances must be finite and positive")
    t = case.times_s
    bg = _background_interval_means(case)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        dt = np.diff(t)
        q = np.diff(case.contact_energy_J) / dt
        residual = None if bg is None else case.heater_W[:-1] + bg - np.diff(case.enthalpy_J[_TOTAL]) / dt - q
        disagreement = 0.5 * case.contact_W[:-1] + 0.5 * case.contact_W[1:] - q
    _require((residual is None or np.isfinite(residual).all()) and np.isfinite(disagreement).all(),
             "nonfinite CAE energy balance")
    closure = None if residual is None else float(np.max(np.abs(residual)))
    consistency = float(np.max(np.abs(disagreement)))
    if closure is not None:
        _require(closure <= tolerance_W, f"CAE energy balance failed: max residual {closure:.9g} W")
    _require(consistency <= flux_tolerance_W, f"instantaneous/cumulative contact flux mismatch: {consistency:.9g} W")
    return {"status": "undetermined" if bg is None else "passed",
            "reason": "missing_B_object_W_without_background_adiabatic" if bg is None else None,
            "background_reconstruction": case.meta.get("background_reconstruction", "previous"),
            "intervals": len(dt), "max_abs_closure_W": closure, "max_abs_flux_disagreement_W": consistency,
            "max_abs_closure_at_s": None if residual is None else float(t[np.argmax(np.abs(residual))]),
            "max_abs_flux_disagreement_at_s": float(t[np.argmax(np.abs(disagreement))]),
            "closure_tolerance_W": tolerance_W, "flux_tolerance_W": flux_tolerance_W,
            "min_contact_W": float(np.min(case.contact_W)), "max_contact_W": float(np.max(case.contact_W))}


def _build_estimator_inputs(public, layout):
    _check_json(layout, public=True)
    _require(isinstance(layout, dict) and {"sensor_by_part", "Tf"} <= layout.keys()
             and layout.keys() <= {"sensor_by_part", "Tf", "start_s", "end_s", "step_s", "window_lengths_s"},
             "invalid CAE layout keys")
    meta, t = public.meta, public.times_s
    desc = {s["id"]: s for s in meta["sensors"] if not s["held_out"]}
    object_ids = {name for name, s in desc.items() if s["role"] in {"object", "heater"}}
    mapping = layout["sensor_by_part"]
    _require(isinstance(mapping, dict) and mapping.keys() == {p["id"] for p in meta["parts"]}
             and all(isinstance(v, str) and v in object_ids for v in mapping.values())
             and isinstance(layout["Tf"], str) and layout["Tf"] in object_ids,
             "layout must map every part and Tf to a public object sensor")
    t2 = next(n for n, s in desc.items() if s["role"] == "T2")
    t1 = next((n for n, s in desc.items() if s["role"] == "T1"), None)
    # Legacy passport requires a diagnostic T1 name. Its alias never enters the balance.
    temperatures = {"T1": t2 if t1 is None else t1, "T2": t2}
    temperatures.update(Tf=layout["Tf"], screens=[n for n, s in desc.items() if s["role"] == "screen"])

    # Export only channels used by this layout, not unselected candidates.
    active = set(mapping.values()) | {temperatures[k] for k in ("Tf", "T1", "T2")}
    active.update(temperatures["screens"])
    active.update(v["warm_channel"] for v in meta["background"].get("conduction", []))
    channels = {n: {"unit": s["unit"], "location": s["location"], "xyz_m": s["xyz_m"],
                    "orientation": s["orientation"], "reconstruction": "linear",
                    "max_gap_s": 1 + _TIME_ATOL, "aperture_model": "point"}
                for n, s in desc.items() if n in active}
    for channel, unit in ((_ENCODED_U, "V"), (_ENCODED_I, "A")):
        channels[channel] = {"unit": unit, "location": "CAE power encoding; no hardware sense",
                             "reconstruction": "previous", "max_gap_s": 1 + _TIME_ATOL,
                             "aperture_model": "point", "provenance": "synthetic encoding of P_heater_W"}
    signals = {**public.sensors, _ENCODED_U: public.heater_W, _ENCODED_I: np.ones_like(t)}
    times = t.tolist()
    records = [{"channel": n, "t_s": ts, "aperture_start_s": ts, "aperture_end_s": ts,
                "available_at_s": ts, "value": float(value), "quality": "good"}
               for n in channels for ts, value in zip(times, signals[n], strict=True)]
    journal = {"schema_version": 1, "run_id": meta["case_id"], "assembly_id": meta["assembly_id"],
               "origin": {"kind": "test_only", "description": "offline CAE sensor samples"},
               "snapshot": {"assembly": meta["assembly_id"], "scheme": "CAE point sensor layout",
                            "calibration": {"aperture": "point"},
                            "cae_t1_available": t1 is not None,
                            "software": f"{meta['solver']['name']} {meta['solver']['version']}",
                            "clock": {"epoch": "CAE run start", "unit": "s", "monotonic": True}},
               "channels": channels, "records": records, "commands": []}
    passport = {"schema_version": 1, "assembly_id": meta["assembly_id"], "status": "test_only",
                "boundary": meta["boundary"], "parts": [
                    {"id": p["id"], "mass_kg": p["mass_kg"], "temperature_channel": mapping[p["id"]],
                     "model": p["material"]["model"], "source": p["material"]["source"]} for p in meta["parts"]],
                "branches": [{"id": "cae_encoded_heater", "voltage_channel": _ENCODED_U, "current_channel": _ENCODED_I,
                              "current_sign": 1, "physical_boundary": "heater_sense"}],
                "temperatures": temperatures, "background": meta["background"],
                "field_correction": {"status": "test_only", "constant_W": 0.0,
                                     "source": "uncompensated CAE sensor-layout baseline"},
                "uncertainty": {"kind": "scenario", "parameters": []},
                "start_s": layout.get("start_s", float(t[0])), "end_s": layout.get("end_s", float(t[-1])),
                "window_lengths_s": layout.get("window_lengths_s", [6, 12, 24]), "step_s": layout.get("step_s", 3)}
    _validate_journal(journal)
    _validate("passport", passport)
    a, b = passport["start_s"], passport["end_s"]
    lengths = passport["window_lengths_s"]
    _require(t[0] <= a < b <= t[-1] and max(lengths) <= b - a + _TIME_ATOL and len(set(lengths)) == len(lengths),
             "layout windows must be distinct and supported by the sensor grid")
    return journal, passport


def estimate_sensor_layout(journal, passport, output_directory=None):
    """Use canonical contact_flow in process with only the two public inputs."""
    _check_json(journal, public=True)
    _check_json(passport, public=True)
    analyzer = _analyzer()
    result = analyzer.analyze(journal, passport)
    if journal.get("snapshot", {}).get("cae_t1_available") is False:
        for row in result["windows"]:
            row["T1_mean_K"] = None
    result["receipt"].update(input_sha256={"journal": _sha(_encoded(journal)), "passport": _sha(_encoded(passport))},
                             source_format="journal", code_sha256=_sha(Path(analyzer.__file__).read_bytes()))
    if output_directory is not None:
        analyzer.write_outputs(output_directory, result)
    return result


def _check_windows(case, frozen_estimate):
    t = case.times_s
    windows = []
    bg_mean = _background_interval_means(case)
    bg_prefix = None if bg_mean is None else np.r_[0.0, np.cumsum(np.diff(t) * bg_mean)]
    bg_linear = case.meta.get("background_reconstruction", "previous") == "linear"
    fronts = np.asarray(case.meta["fronts_s"])

    def change(a, b, series):
        x, y = np.interp([a, b], t, series)
        return float(y - x)

    def relative_difference(estimate, truth):
        return None if estimate is None or truth is None else truth - estimate

    def background_at(x):
        i = min(np.searchsorted(t, x, side="right") - 1, len(t) - 2)
        d = x - t[i]
        power = case.background_W[i]
        if bg_linear:
            power = 0.5 * power + 0.5 * np.interp(x, t, case.background_W)
        return float(bg_prefix[i] + d * power)

    for row in frozen_estimate["windows"]:
        a, b, length = row["a_s"], row["b_s"], row["L_s"]
        h = change(a, b, case.enthalpy_J[_TOTAL])
        bg = None if bg_prefix is None else background_at(b) - background_at(a)
        q = change(a, b, case.contact_energy_J) / length
        d_bg = relative_difference(row["E_B_J"], bg)
        d_q = relative_difference(row["qc_W"], q)
        d_h = relative_difference(row.get("delta_H_sensor_J"), h)
        spatial = None if d_h is None else -d_h / length
        remainder = None if d_q is None or d_bg is None or spatial is None else d_q - spatial - d_bg / length
        t2 = row.get("T2_mean_K")
        band = "undetermined" if t2 is None else _T2_BANDS[np.searchsorted([10, 40], t2, side="right")]
        active_fronts = fronts[(fronts >= a) & (fronts < b)].tolist()
        windows.append({"window_id": row["window_id"], "a_s": a, "b_s": b, "L_s": length,
                        "status": row["status"], "reasons": row["reasons"], "q_truth_W": q,
                        "q_estimator_W": row["qc_W"], "delta_q_W": d_q,
                        "delta_q_mW": None if d_q is None else 1e3 * d_q,
                        "q_minus_B_estimator_W": row["measurable_combination_W"],
                        "q_minus_B_truth_W": None if bg is None else q - bg / length,
                        "T2_mean_K": t2, "T2_band_K": band, "fronts_s": active_fronts,
                        "delta_H_field_J": h, "delta_H_sensor_J": row.get("delta_H_sensor_J"),
                        "field_only_correction_W": spatial,
                        "field_only_correction_mW": None if spatial is None else spatial * 1e3,
                        "E_background_field_J": bg,
                        "E_background_sensor_J": row["E_B_J"], "delta_background_J": d_bg,
                        "unexplained_delta_q_W": remainder})
    return windows


def _group_windows(windows):
    groups = {}
    for row in windows:
        key = (row["T2_band_K"], bool(row["fronts_s"]))
        groups.setdefault(key, []).append(row["delta_q_mW"])
    output = []
    for (band, front), values in sorted(groups.items()):
        valid = [v for v in values if v is not None]
        output.append({"T2_band_K": band, "contains_front": front, "window_count": len(values),
                       "determined_count": len(valid), "mean_delta_q_mW": float(np.mean(valid)) if valid else None,
                       "max_abs_delta_q_mW": max(map(abs, valid), default=None)})
    return output


def evaluate_cae_sensor_layout(path: str | Path, layout: dict, output_directory=None, *,
                               tolerance_W=1e-6, flux_tolerance_W=1e-6) -> dict:
    """Freeze public estimates, then read the CAE reference and report signed biases."""
    public = _open_public(path)
    journal, passport = _build_estimator_inputs(public, layout)
    out = None if output_directory is None else Path(output_directory).resolve()
    if out is not None:
        _require(not out.is_relative_to(public.root), "output directory must be outside CAE input")
        out.mkdir(parents=True, exist_ok=False)
        _write_new(out / "normalized-journal.json", _encoded(journal))
        _write_new(out / "assembly-passport.json", _encoded(passport))
    estimate = estimate_sensor_layout(journal, passport, None if out is None else out / "estimate")
    frozen = _encoded(estimate)
    if out is not None:
        _write_new(out / "frozen-estimate.json", frozen)
    case = _open_reference(public)
    energy = check_cae_energy_balance(case, tolerance_W=tolerance_W, flux_tolerance_W=flux_tolerance_W)
    receipt = {"schema_version": 1, "case_id": case.meta["case_id"], "boundary": case.meta["boundary"],
               "input_sha256": case.input_sha256, "layout_sha256": _sha(_encoded(layout)),
               "frozen_estimate_sha256": _sha(frozen), "cae_code_sha256": _sha(Path(__file__).read_bytes()),
               "contact_flow_code_sha256": estimate["receipt"]["code_sha256"],
               "tolerance_W": tolerance_W, "flux_tolerance_W": flux_tolerance_W}
    windows = _check_windows(case, json.loads(frozen))
    report = {**receipt, "run_digest": _sha(_encoded(receipt)), "energy_balance": energy,
              "held_out_sensor_ids": [s["id"] for s in case.meta["sensors"] if s["held_out"]],
              "window_count": len(windows), "determined_count": sum(w["delta_q_W"] is not None for w in windows),
              "window_groups": _group_windows(windows), "windows": windows}
    if out is not None:
        _write_new(out / "cae-report.json", _encoded(report))
    return report


def fit_4node_from_cae(case: CaeExport, *, heater_parts, body_parts, sensors, material,
                       fit_start_s, fit_end_s, background_fractions,
                       minimum_gradient_K=1e-4, tolerance_W=1e-6, flux_tolerance_W=1e-6):
    """Conditional serial h–f–c–T2 extraction, not a simultaneous nonlinear fit.

    Provide known h/f inventory groups, public h/f/c point channels, a verified
    f–c conductivity material, and known h/f fractions of E_background_J.
    All heater power must be deposited in h. T2 is a prescribed boundary.
    """
    energy = check_cae_energy_balance(case, tolerance_W=tolerance_W, flux_tolerance_W=flux_tolerance_W)
    _require(energy["status"] == "passed", "cannot fit effective links with undetermined background energy")
    t = case.times_s
    nodes = set(case.enthalpy_J) - {_TOTAL}
    h_parts, f_parts = set(heater_parts), set(body_parts)
    _require(h_parts and f_parts and not h_parts & f_parts and h_parts | f_parts < nodes,
             "provide disjoint nonempty heater/body part groups and leave a nonempty contact group")
    labels = tuple(sensors)
    public_object = {s["id"] for s in case.meta["sensors"] if s["role"] in {"object", "heater"} and not s["held_out"]}
    _require(len(labels) == len(set(labels)) == 3 and set(labels) <= public_object,
             "h/f/c must be three distinct public object sensors")
    _require(fit_start_s in t and fit_end_s in t and fit_start_s < fit_end_s,
             "fit endpoints must be ordered samples on the export grid")
    wh, wf = background_fractions
    _require(np.isfinite(wh) and np.isfinite(wf) and wh >= 0 and wf >= 0 and wh + wf <= 1,
             "invalid known heater/body background fractions")
    _require(np.isfinite(minimum_gradient_K) and minimum_gradient_K > 0, "invalid gradient threshold")
    start, stop = np.searchsorted(t, (fit_start_s, fit_end_s))
    sample, interval = slice(start, stop + 1), slice(start, stop)
    dt = np.diff(t[sample])
    if isinstance(material, str):
        from .materials import load_nist

        material_id, material = material, load_nist(material)
    else:
        material_id = None

    def mean(x):
        return 0.5 * x[:-1] + 0.5 * x[1:]

    def h_change(parts):
        return sum(np.diff(case.enthalpy_J[p][sample]) for p in sorted(parts))

    def fit(driver, flux, temperature_gradient):
        keep = np.abs(temperature_gradient) >= minimum_gradient_K
        x, y, d = driver[keep], flux[keep], dt[keep]
        _require(len(x) >= 2 and np.isfinite(x).all() and np.isfinite(y).all(),
                 "insufficient resolved thermal gradient for link fit")
        strength = float(np.dot(d * x, x))
        coefficient = np.dot(d * x, y) / strength if strength > 0 else np.nan
        _require(np.isfinite(coefficient) and coefficient > 0, "nonpositive or unresolved effective link fit")
        return {"coefficient": float(coefficient), "n_intervals": len(x),
                "rms_residual_W": float(np.sqrt(np.average((y - coefficient * x) ** 2, weights=d)))}

    th, tf, tc = [case.sensors[n][sample] for n in labels]
    eh = case.heater_W[interval] * dt
    eb = _background_interval_means(case)[interval] * dt
    q_hf = (eh + wh * eb - h_change(h_parts)) / dt
    q_fc = (eh + (wh + wf) * eb - h_change(h_parts | f_parts)) / dt
    grad_hf, grad_fc = mean(th - tf), mean(tf - tc)
    hf = fit(grad_hf, q_hf, grad_hf)
    fc = fit(mean(np.asarray(material.conductivity_difference(tf, tc))), q_fc, grad_fc)
    return {"G_h_f_W_K": hf.pop("coefficient"), "A_over_L_f_c_m": fc.pop("coefficient"),
            "h_f": hf, "f_c": fc, "fit_start_s": fit_start_s, "fit_end_s": fit_end_s,
            "temperature_range_K": [float(np.min([th, tf, tc])), float(np.max([th, tf, tc]))],
            "sensors_h_f_c": list(labels), "heater_parts": sorted(h_parts), "body_parts": sorted(f_parts),
            "background_fractions_h_f": [wh, wf], "minimum_gradient_K": minimum_gradient_K,
            "f_c_material_id": material_id, "input_sha256": case.input_sha256,
            "condition": "serial h–f–c–T2; all heater input in h; known background split; no extrapolation"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--layout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tolerance-W", type=float, default=1e-6)
    parser.add_argument("--flux-tolerance-W", type=float, default=1e-6)
    args = parser.parse_args(argv)
    try:
        layout = _decode(args.layout.read_bytes(), args.layout)
        report = evaluate_cae_sensor_layout(args.export, layout, args.output, tolerance_W=args.tolerance_W,
                                            flux_tolerance_W=args.flux_tolerance_W)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"CAE input/check error: {exc}\n")
    print(json.dumps({key: report[key] for key in ("case_id", "run_digest", "window_count", "determined_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
