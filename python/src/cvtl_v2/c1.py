"""Offline C1 pipeline for saved Journal, CryoDAQ and Rust captures."""

import argparse
import csv
import hashlib
import importlib
import itertools
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from . import __version__
from ._c1_cryodaq_v1 import (
    adapt_cryodaq2_to_journal,
    adapt_cryodaq_v1_to_journal,
    normalize_aperture_assumption,
    resolve_cryodaq2_inputs,
    resolve_cryodaq_v1_inputs,
)
from ._c1_plateaus import (
    channel_gap_limit_s,
    channel_trace,
    detect_stationary_plateaus,
    sensor_window_balance,
)
from ._c1_plots import plot_capacity, plot_fixture, plot_stationary_capacity
from ._c1_tabular import adapt_tabular_to_journal
from .contracts import _decode, _validate_journal, load_passport

__all__ = [
    "PLATEAUS_CSV_COLUMNS",
    "PLATEAUS_CSV_SCHEMA_VERSION",
    "adapt_cryodaq_v1_to_journal",
    "adapt_tabular_to_journal",
    "detect_stationary_plateaus",
    "run_c1_pipeline",
]
ROOT = Path(__file__).resolve().parents[3]
CRYODAQ2_FORMATS = ("cryodaq2-wal", "cryodaq2-journal")
C1_FORMATS = ("journal", "tabular", "cryodaq-v1", "rust", *CRYODAQ2_FORMATS)
PLATEAUS_CSV_SCHEMA_VERSION = 2
PLATEAUS_CSV_COLUMNS = (
    "plateau_id",
    "source",
    "direction",
    "start_s",
    "end_s",
    "duration_s",
    "T2_mean_K",
    "T2_sd_K",
    "T2_u_combined_K",
    "T1_mean_K",
    "Tf_hot_mean_K",
    "Tf_mid_mean_K",
    "Tf_tail_mean_K",
    "delta_T_cu_K",
    "P_heater_mean_W",
    "P_heater_sd_W",
    "P_heater_u_combined_W",
    "P_heater_ptp_W",
    "P_vac_mean_Pa",
    "P_vac_max_Pa",
    "dH_residual_mW",
    "dH_status",
    "qc_window_mean_W",
    "screens_mean_K",
    "status",
    "rejection_reasons",
    "t2_slope_k_min",
    "t1_slope_k_min",
    "t2_range_k",
    "T2_max_local_slope_K_min",
    "T1_max_local_slope_K_min",
    "T1_local_slope_satisfied_s",
    "mean_power_w",
    "mean_t2_k",
    "aperture_limitations",
    "policy_relaxations",
    "T2_regime_tags",
    "T2_regime_tags_gating",
    "T2_regime_tags_scope",
    "stage_anticorrelation_status",
    "stage_anticorrelation_outcome",
    "stage_anticorrelation_detected",
    "stage_anticorrelation_event_count",
    "stage_anticorrelation_gating",
    "stage_anticorrelation_scope",
    "stage_anticorrelation",
)
STATIONARY_EVIDENCE_COLUMNS = (
    "nominal_id",
    "stationary_evidence_status",
    "stationary_evidence_reasons",
    "uncertainty_budget_kind",
    "T2_uncertainty_components_K",
    "P_uncertainty_components_W",
    "VI_branch_uncertainty",
    "off_residual_bound_W",
    "repeat_differences",
)


def _dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")


def _csv(path, rows, columns, *, fixed_columns=False):
    fields = list(columns) if fixed_columns else (list(dict.fromkeys(k for row in rows for k in row)) or list(columns))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            projected = {}
            for k in fields:
                v = row.get(k)
                projected[k] = json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
            writer.writerow(projected)


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha_input(path, input_format):
    if path.is_dir() and input_format in ("cryodaq-v1", "cryodaq2-wal"):
        files = (resolve_cryodaq_v1_inputs(path) if input_format == "cryodaq-v1"
                 else resolve_cryodaq2_inputs(path, input_format))
        manifest = "\n".join(f"{p.relative_to(path)}:{_sha(p)}" for p in files)
        return hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    return _sha(path)


def _oracle(name):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module(f"tools.contact_flow.{name}")


def _combination_intervals(journal, passport, windows):
    """Use common nuisance draws for (E_h−ΔH)/L; do not infer E_B or q_c."""
    u = passport["uncertainty"]
    if u["kind"] == "unknown":
        return {}, "Модель неопределённости не задана"
    params = u.get("parameters", [])
    if not params:
        return {}, "Нет заданных ненулевых неопределённостей"
    if u["kind"] == "gaussian":
        cov = u.get("covariance", np.diag([p.get("sd", 0)**2 for p in params]))
        draws = np.random.default_rng(u.get("seed", 20261124)).multivariate_normal(
            np.zeros(len(params)), cov, size=u.get("samples", 512), check_valid="raise")
        tail = (1 - u.get("coverage", 0.95)) / 2
        label = "Условные квантили комбинации"
    else:
        draws = np.asarray(list(itertools.product(*[[-p["half_width"], p["half_width"]] for p in params])))
        tail = None
        label = "Сценарный диапазон комбинации"
    # Keep a time index as in the unchanged analyzer, and only use channels required
    # by its original window support and model. Explicitly discard the background
    # output of evaluate, which is not an input into this functional.
    groups = {name: [] for name in journal["channels"]}
    for row in journal["records"]:
        groups[row["channel"]].append(row)
    indexed = {**journal, "_series_index": {n: (rs, np.array([r["t_s"] for r in rs])) for n, rs in groups.items()}}
    analyzer = _oracle("analyze")
    bounds = {}
    for row in windows:
        center = row["measurable_combination_W"]
        if center is None:
            continue
        a, b = row["a_s"], row["b_s"]
        base, weights, reasons, _ = analyzer.prepare(indexed, passport, a, b, math.inf)
        if reasons:
            continue
        try:
            eh, _, dh, duration = analyzer.evaluate(base, weights, passport, b - a, draws).T
            sample = (eh - dh) / duration
            if not np.isfinite(sample).all():
                continue
        except (analyzer.NotDetermined, ValueError, FloatingPointError):
            continue
        if tail is None:
            bounds[row["window_id"]] = (float(min(sample.min(), center)), float(max(sample.max(), center)))
        else:
            bounds[row["window_id"]] = tuple(map(float, np.quantile(sample, [tail, 1 - tail])))
    return bounds, label


def _near_trace(t, values, grid, limit, reconstruction):
    if not t.size:
        return np.full_like(grid, np.nan)
    right = np.minimum(np.searchsorted(t, grid), len(t) - 1)
    left = np.maximum(0, right - 1)
    exact = t[right] == grid
    span = t[right] - t[left]
    ok = (t[left] <= grid) & (grid <= t[right]) & (span <= limit) & np.isfinite(values[left] + values[right])
    y = np.interp(grid, t, values) if reconstruction == "linear" else values[left]
    return np.where(exact, values[right], np.where(ok, y, np.nan))


def _diagnostics(journal, passport, *, respect_declared_max_gap=False):
    names = dict.fromkeys(("Tf_hot", "Tf_mid", "Tf_tail", "Tf_check", "T_heater", passport["temperatures"]["T2"],
                           *(x["temperature_channel"] for x in passport["parts"])))
    traces = {n: channel_trace(journal, n) for n in names
              if n in journal["channels"] and journal["channels"][n]["unit"] == "K"}
    gaps = [((t[:-1] + t[1:]) / 2)[np.diff(t) > channel_gap_limit_s(journal, n, t,
                                                                    respect_declared_max_gap=respect_declared_max_gap)]
            for n, (t, _) in traces.items()]
    grid = np.unique(np.concatenate([*(t for t, _ in traces.values()), *gaps])) if traces else np.empty(0)
    sampled = {}
    plot_traces = {}
    for n, (t, y) in traces.items():
        meta = journal["channels"][n]
        limit = channel_gap_limit_s(journal, n, t, respect_declared_max_gap=respect_declared_max_gap)
        sampled[n] = _near_trace(t, y, grid, limit, meta["reconstruction"])
        pos = np.flatnonzero(np.diff(t) > limit)
        plot_traces[n] = (np.insert(t, pos + 1, (t[pos] + t[pos + 1]) / 2), np.insert(y, pos + 1, np.nan))
    missing = np.full_like(grid, np.nan)
    hot_tail = sampled.get("Tf_hot", missing) - sampled.get("Tf_tail", missing)
    check_mid = sampled.get("Tf_check", missing) - sampled.get("Tf_mid", missing)

    def finite(x):
        return float(x) if math.isfinite(x) else None

    rows = [{"t_s": float(t), "hot_minus_tail_K": finite(d), "check_minus_mid_K": finite(c)}
            for t, d, c in zip(grid, hot_tail, check_mid, strict=True)]
    return plot_traces, rows


def _historical(path):
    if path is None:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        points = [(float(r["stage2_k"]), float(r["p_net_w"])) for r in csv.DictReader(handle)]
    if len(points) != 6 or not all(math.isfinite(x) and math.isfinite(y) and x > 0 for x, y in points):
        raise ValueError("reference file must contain the six finite Stage I points")
    return points


def _transition(windows, journal, passport, accepted, cooldown_end_s, plot_window_s,
                *, allow_unvalidated_aperture=False, respect_declared_max_gap=False):
    stop = cooldown_end_s if cooldown_end_s is not None else (accepted[0]["start_s"] if accepted else math.inf)
    length = plot_window_s if plot_window_s is not None else min(passport["window_lengths_s"], key=lambda x: abs(x - 12))
    chosen = sorted((r for r in windows if math.isclose(r["L_s"], length) and r["b_s"] <= stop),
                    key=lambda r: r["a_s"])
    if not any(math.isclose(length, w) for w in passport["window_lengths_s"]):
        raise ValueError("plot window length is not in the passport")
    unknown = passport["background"]["status"] == "unknown"
    key = "measurable_combination_W" if unknown else "qc_W"
    bounds, label = (_combination_intervals(journal, passport, chosen) if unknown else
                     ({r["window_id"]: (r["lower_W"], r["upper_W"]) for r in chosen},
                      "Условный интервал переходных окон" if passport["uncertainty"]["kind"] == "gaussian"
                      else "Сценарный диапазон переходных окон"))
    sensor_vals, sensor_lims = sensor_window_balance(
        journal, passport, chosen,
        allow_unvalidated_aperture=allow_unvalidated_aperture,
        respect_declared_max_gap=respect_declared_max_gap)
    rows = []
    for r in chosen:
        lo, hi = bounds.get(r["window_id"], (None, None))
        sval, st2 = sensor_vals.get(r["window_id"], (None, None))
        rows.append({**{k: r.get(k) for k in ("window_id", "a_s", "b_s", "T2_mean_K", "status")},
                     "T2_mean_K": r.get("T2_mean_K") if r.get("T2_mean_K") is not None else st2,
                     "value_W": r[key], "lower_W": lo, "upper_W": hi,
                     "sensor_combination_W": sval})
    return rows, length, label, sensor_lims


def _outcomes(path, summary):
    lims = summary.get("limitations") or []
    lim_text = f" Ограничения: {', '.join(lims)}." if lims else ""
    plateau_text = (f"Квалифицированные полки полезной нагрузки: {summary['qualified_stationary_plateaus']}. "
                    f"Принятые кандидаты: {summary['accepted_plateaus']}")
    if summary.get("rejected_plateaus", 0):
        plateau_text += f" (кандидатов: {summary['plateau_candidates']}, отклонено: {summary['rejected_plateaus']})"
    anom = summary.get("clock_anomalies")
    anom_text = ""
    if anom:
        anom_text = (
            f" Отброшено немонотонных отсчётов (NTP/дубликаты): {anom['dropped_nonmonotonic_records']} "
            f"(макс. откат {anom['max_rollback_s']:.3f} с)"
        )
        if anom.get("forward_jump_count", 0):
            anom_text += (
                f"; скачков UTC вперёд: {anom['forward_jump_count']} "
                f"(макс. {anom['max_forward_jump_s']:.3f} с)"
            )
        anom_text += "."
    path.write_text("# Три исхода C1 · черновик\n\n"
        "| Исход | Результат и ограничение |\n|---|---|\n"
        f"| 1 · Пригодность регистрации и подтверждение OFF | Запись нормализована: "
        f"{summary['record_count']} отсчётов, качество не good: {summary['non_good_records']}.{anom_text} "
        "OFF ветвей A и B: Unknown; нужны отдельные свежие свидетельства и запись независимого останова, если применялся. |\n"
        f"| 2 · Оконная определимость | Абсолютный поток: {summary['absolute_windows']}/{summary['windows']}; "
        f"комбинация (contact_flow): {summary['combination_windows']}/{summary['windows']}; "
        f"диагностика датчиков: {summary['diagnostic_sensor_windows']}. "
        f"Фон: `{summary['background_flag']}`. {plateau_text}.{lim_text} "
        "Ограничения и диапазон — в `c1-summary.json` и `contact_flow/windows.json`. |\n"
        "| 3 · Независимо подтверждённая точность | Не подтверждена: для этой оценки не предъявлена "
        "независимая квалифицированная опора на общей границе и окнах. Полки, справочные точки и замыкание расчёта "
        "сами по себе такую опору не заменяют. |\n",
        encoding="utf-8")


def run_c1_pipeline(input_path, passport_path, output_dir, *, input_format="journal", mapping_path=None,
                    reference_stage1_csv=None, plateaus=None, min_duration_s=300., slope_limit_k_min=.005,
                    range_limit_k=.05, t1_slope_limit_k_min=None, t2_range_limit_k=None,
                    allow_unvalidated_aperture=False, respect_declared_max_gap=False,
                    cooldown_end_s=None, plot_window_s=None, conditions=None,
                    instrument_t2_u_k=None, instrument_p_rel=None, instrument_p_abs_w=None,
                    max_clock_rollback_s=1.0):
    """Publish an atomic directory; a failed run leaves no apparently complete report."""
    source, passport_path, out = map(Path, (input_path, passport_path, output_dir))
    mapping = Path(mapping_path) if mapping_path is not None else None
    reference = Path(reference_stage1_csv) if reference_stage1_csv is not None else None
    if input_format not in C1_FORMATS or (mapping is None) != (input_format == "journal"):
        raise ValueError("journal accepts no mapping; every other input format requires a mapping")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"output already exists: {out}")
    if cooldown_end_s is not None and not math.isfinite(cooldown_end_s):
        raise ValueError("cooldown end must be finite")
    if plot_window_s is not None and (not math.isfinite(plot_window_s) or plot_window_s <= 0):
        raise ValueError("plot window must be finite and positive")
    for label, val in (("instrument_t2_u_k", instrument_t2_u_k), ("instrument_p_rel", instrument_p_rel),
                       ("instrument_p_abs_w", instrument_p_abs_w), ("max_clock_rollback_s", max_clock_rollback_s)):
        if val is not None and (not math.isfinite(val) or val < 0):
            raise ValueError(f"{label} must be finite and nonnegative")
    if isinstance(plateaus, (str, Path)):
        intervals_path = Path(plateaus)
        intervals = _decode(intervals_path.read_bytes(), intervals_path)
    else:
        intervals, intervals_path = plateaus, None
    raw = source
    if input_format == "rust" and source.is_dir():
        raw = next((source / n for n in ("raw.ndjson.zst", "raw.ndjson") if (source / n).is_file()),
                   source / "raw.ndjson.zst")
    inputs = {"input": raw, "passport": passport_path}
    inputs.update({k: v for k, v in (("mapping", mapping), ("reference_stage1", reference),
                                    ("plateaus", intervals_path)) if v is not None})
    hashes = {name: (_sha_input(path, input_format) if name == "input" else _sha(path))
              for name, path in inputs.items()}
    if intervals is not None and intervals_path is None:
        canonical_intervals = json.dumps(intervals, sort_keys=True, separators=(",", ":"), allow_nan=False)
        hashes["plateaus"] = hashlib.sha256(canonical_intervals.encode("utf-8")).hexdigest()
    passport = load_passport(passport_path)
    uncertainty_targets = [target for p in passport["uncertainty"].get("parameters", [])
                           for target in p.get("targets", [p.get("target")])]
    if any(p["temperature_channel"] == "Tf_check" for p in passport["parts"]) or "Tf_check" in (
            *passport["temperatures"].values(), *passport["temperatures"]["screens"],
            *(x["screen"] for x in passport["background"].get("radiation", [])),
            *(x["warm_channel"] for x in passport["background"].get("conduction", []))):
        raise ValueError("Tf_check is reserved for diagnostics")
    if any(t in {"offset:Tf_check", "gain:Tf_check"} for t in uncertainty_targets):
        raise ValueError("Tf_check must not enter the estimator's uncertainty model")
    if source.is_dir() and out.resolve().is_relative_to(source.resolve()):
        raise ValueError("output must be outside the raw capture")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".c1-", dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        normalized = stage / "normalized-journal.json"
        # Replay authenticates the exact serialization emitted by legacy adapters.
        adapter_output = Path(tmp) / "adapter-journal.json"
        if input_format == "tabular":
            journal = adapt_tabular_to_journal(source, mapping, adapter_output)
        elif input_format == "cryodaq-v1":
            journal = adapt_cryodaq_v1_to_journal(
                source, mapping, adapter_output, max_clock_rollback_s=max_clock_rollback_s
            )
        elif input_format in CRYODAQ2_FORMATS:
            journal = adapt_cryodaq2_to_journal(source, mapping, input_format=input_format)
        elif input_format == "journal":
            journal = _decode(source.read_bytes(), source)
        else:
            journal = _oracle("adapters").adapt_rust(str(source), str(mapping))
        canonical = normalize_aperture_assumption(journal)
        _validate_journal(canonical)
        analysis_input = normalized
        if adapter_output.is_file():
            adapter_output.rename(normalized)
            if canonical is not journal:
                # The tabular replay hashes the adapter's JSON verbatim. Give
                # contact_flow the equivalent canonical metadata on a copy.
                analysis_input = Path(tmp) / "analysis-journal.json"
                _dump(analysis_input, canonical)
        else:
            _dump(normalized, canonical)
        journal = canonical
        cmd = [sys.executable, "-B", "-m", "tools.contact_flow.analyze", str(analysis_input.resolve()),
               str(passport_path.resolve()), "--output", str((stage / "contact_flow").resolve())]
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        if run.returncode:
            raise ValueError(f"contact_flow exited {run.returncode}: {run.stderr.strip()}")
        windows = json.loads((stage / "contact_flow/windows.json").read_bytes())
        options = {"min_duration_s": min_duration_s, "slope_limit_k_min": slope_limit_k_min,
                   "range_limit_k": range_limit_k, "t1_slope_limit_k_min": t1_slope_limit_k_min,
                   "t2_range_limit_k": t2_range_limit_k,
                   "allow_unvalidated_aperture": allow_unvalidated_aperture,
                   "respect_declared_max_gap": respect_declared_max_gap, "plateaus": intervals}
        rows = detect_stationary_plateaus(journal, passport, **options, include_rejected=True)
        if instrument_t2_u_k is not None or instrument_p_rel is not None or instrument_p_abs_w is not None:
            for row in rows:
                if (instrument_t2_u_k is not None and row["T2_sd_K"] is not None
                        and row.get("T2_u_combined_K") is None):
                    row["T2_u_combined_K"] = math.hypot(row["T2_sd_K"], instrument_t2_u_k)
                if ((instrument_p_rel is not None or instrument_p_abs_w is not None)
                        and row["P_heater_mean_W"] is not None and row.get("P_heater_u_combined_W") is None):
                    u_inst = math.hypot(
                        (instrument_p_rel or 0.0) * abs(row["P_heater_mean_W"]),
                        instrument_p_abs_w or 0.0,
                    )
                    row["P_heater_u_combined_W"] = math.hypot(row["P_heater_sd_W"] or 0.0, u_inst)
        accepted = sorted((r for r in rows if r["status"] == "accepted"), key=lambda r: r["start_s"])
        rejected = sorted((r for r in rows if r["status"] != "accepted"), key=lambda r: r["start_s"])
        transition, length, band, sensor_lims = _transition(
            windows, journal, passport, accepted, cooldown_end_s, plot_window_s,
            allow_unvalidated_aperture=allow_unvalidated_aperture,
            respect_declared_max_gap=respect_declared_max_gap)
        traces, gradients = _diagnostics(journal, passport, respect_declared_max_gap=respect_declared_max_gap)
        history = _historical(reference)
        unknown = passport["background"]["status"] == "unknown"
        origin = journal["origin"]["kind"]
        conditions = conditions or "Условия рубашки, вакуума и экранов задаются в протоколе прохода"
        policy_relaxations = [
            {"plateau_id": r["plateau_id"], **rel}
            for r in rows
            for rel in r.get("policy_relaxations", ())
        ]
        gap_lims = sorted({
            f"cadence_gap_policy_relaxed:{rel['channel']}"
            for rel in policy_relaxations
            if rel.get("rule") == "respect_declared_max_gap"
        })
        aperture_lims = sorted({
            *(note for r in rows for note in r.get("aperture_limitations", ())),
            *(note for note in sensor_lims if not note.startswith("cadence_gap_policy_relaxed:")),
        })
        gap_lims = sorted({
            *gap_lims,
            *(note for note in sensor_lims if note.startswith("cadence_gap_policy_relaxed:")),
        })
        if allow_unvalidated_aperture:
            cal = journal["snapshot"].get("calibration", {})
            ap = cal.get("aperture")
            has_assumption = bool(
                cal.get("aperture_assumption")
                or (isinstance(ap, dict) and ap.get("aperture_assumption"))
            )
            has_unvalidated_eff = any(
                meta.get("aperture_model") == "effective_midpoint"
                and (not has_assumption or origin != "test_only")
                for meta in journal["channels"].values()
            )
            if aperture_lims or has_unvalidated_eff:
                aperture_lims = ["unvalidated_aperture", *aperture_lims]
        limitations = [*aperture_lims, *gap_lims]
        if passport["field_correction"]["status"] in {"unknown", "unvalidated"}:
            limitations.append("field_correction_unknown")
        if unknown:
            limitations.append("background_unknown")
        ts = [r["T2_mean_K"] for r in transition if r["T2_mean_K"] is not None and r["value_W"] is not None]
        vac_max_vals = [r["P_vac_max_Pa"] for r in accepted if r.get("P_vac_max_Pa") is not None]
        evidence_report = input_format in CRYODAQ2_FORMATS or isinstance(intervals, dict)
        # Legacy consumers retain the v2 header. Evidence reports also carry the budget components.
        plateau_columns = PLATEAUS_CSV_COLUMNS + STATIONARY_EVIDENCE_COLUMNS if evidence_report else PLATEAUS_CSV_COLUMNS
        evidence_columns = (*STATIONARY_EVIDENCE_COLUMNS, "T2_u_combined_K", "P_heater_u_combined_W")
        plateau_diagnostics = [
            {
                "plateau_id": r["plateau_id"],
                "source": r["source"],
                "status": r["status"],
                "direction": r["direction"],
                "start_s": r["start_s"],
                "end_s": r["end_s"],
                "duration_s": r["duration_s"],
                "mean_power_w": r.get("mean_power_w"),
                "mean_t2_k": r.get("mean_t2_k"),
                "t2_slope_k_min": r.get("t2_slope_k_min"),
                "t1_slope_k_min": r.get("t1_slope_k_min"),
                "t2_range_k": r.get("t2_range_k"),
                "t2_max_local_slope_k_min": r.get("T2_max_local_slope_K_min"),
                "t1_max_local_slope_k_min": r.get("T1_max_local_slope_K_min"),
                "rejection_reasons": list(r.get("rejection_reasons", ())),
                "policy_relaxations": list(r.get("policy_relaxations", ())),
                "T2_regime_tags": r.get("T2_regime_tags"),
                "T2_regime_tags_gating": bool(r.get("T2_regime_tags_gating", False)),
                "T2_regime_tags_scope": r.get("T2_regime_tags_scope", "non_admission_diagnostic_tag_only"),
                "stage_anticorrelation": r.get("stage_anticorrelation"),
                **{name: r.get(name) for name in evidence_columns},
            }
            for r in rows
        ]
        summary = {"schema_version": 2,
                   "plateaus_csv_schema_version": 3 if evidence_report else PLATEAUS_CSV_SCHEMA_VERSION,
                   "plateaus_csv_columns": list(plateau_columns),
                   "origin": origin, "run_id": journal["run_id"],
                   "conditions": conditions, "record_count": len(journal["records"]),
                   "non_good_records": sum(x["quality"] != "good" for x in journal["records"]),
                   "clock_anomalies": journal["snapshot"].get("clock_anomalies"),
                   "transition_quantity": "q_c_minus_B_object_W" if unknown else "q_c_W",
                   "background_unknown": unknown, "background_flag": "background_unknown" if unknown else "background_known",
                   "windows": len(windows), "absolute_windows": sum(r["qc_W"] is not None for r in windows),
                   "combination_windows": sum(r["measurable_combination_W"] is not None for r in windows),
                   "diagnostic_sensor_windows": sum(r["sensor_combination_W"] is not None for r in transition),
                   "limitations": limitations,
                   "policy_relaxations": policy_relaxations,
                   "not_determined_reasons": dict(Counter(x for r in windows for x in r["reasons"])),
                   "transition_T2_support_K": [min(ts), max(ts)] if ts else None,
                   "transition_window_s": length, "transition_interval_windows": sum(r["lower_W"] is not None for r in transition),
                   "historical_reference_points": len(history), "plateau_candidates": len(rows),
                   "accepted_plateaus": len(accepted), "rejected_plateaus": len(rejected),
                   "qualified_stationary_plateaus": sum(
                       r.get("stationary_evidence_status") == "qualified" for r in accepted),
                   "stationary_quantity": "P_useful_W", "stationary_Q2": None,
                   "stationary_Q1_zero_verified": False,
                   "stationary_repeatability": (
                       "observed_half_span_of_measured_power_and_temperature_at_same_nominal_load"
                       if evidence_report else None),
                   "stationary_uncertainty_assumptions": (
                       "conditional_quadrature_assumes_independent_components_and_branches_except_declared_UI_covariance"
                       if evidence_report else None),
                   "plateau_rejection_reasons": dict(Counter(
                       reason for r in rejected for reason in r.get("rejection_reasons", ())
                   )),
                   "plateau_diagnostics": plateau_diagnostics,
                   "accepted_plateau_temperatures_ascending_K":
                   sorted(r["T2_mean_K"] for r in accepted),
                   "plateau_p_vac_max_Pa": max(vac_max_vals) if vac_max_vals else None,
                   "off_a": "Unknown", "off_b": "Unknown",
                   "independent_accuracy": "not_confirmed"}
        _dump(stage / "c1-summary.json", summary)
        _csv(stage / "plateaus.csv", rows, plateau_columns, fixed_columns=True)
        _csv(stage / "fixture_diagnostics.csv", gradients, ["t_s", "hot_minus_tail_K", "check_minus_mid_K"],
             fixed_columns=True)
        _csv(stage / "transition.csv", transition, ["window_id", "a_s", "b_s", "T2_mean_K", "status",
             "value_W", "lower_W", "upper_W", "sensor_combination_W"], fixed_columns=True)
        _outcomes(stage / "c1_three_outcomes.md", summary)
        plot_stationary_capacity(stage / "stationary_cooling_capacity", rows, history,
                                 origin=origin, limitations=limitations)
        plot_capacity(stage / "cooling_capacity_curve", transition,
                      quantity=r"$\bar q_c-\bar B_{\rm об}$" if unknown else r"$\bar q_c$",
                      interval_label=band, origin=origin, conditions=conditions)
        plot_fixture(stage / "fixture_diagnostics", traces, gradients, origin=origin)
        if any((_sha_input(path, input_format) if name == "input" else _sha(path)) != hashes[name]
               for name, path in inputs.items()):
            raise ValueError("input bytes changed during processing")
        modules = [*sorted(Path(__file__).parent.glob("*c1*.py")), Path(__file__).parent / "contracts.py",
                   ROOT / "python/uv.lock", *(ROOT / "tools/contact_flow" / name for name in
                   ("analyze.py", "adapters.py", "journal.schema.json", "passport.schema.json"))]
        import_info = journal["snapshot"].get("cryodaq2_import") if input_format in CRYODAQ2_FORMATS else None
        _dump(stage / "receipt.json", {"schema_version": 1, "code_version": __version__, "input_format": input_format,
              **({"cryodaq2_import": import_info} if import_info is not None else {}),
              "input_sha256": hashes, "code_sha256": {str(p.relative_to(ROOT)): _sha(p) for p in modules},
              "output_sha256": {str(p.relative_to(stage)): _sha(p) for p in sorted(stage.rglob("*")) if p.is_file()},
              "settings": {**options, "plot_window_s": length, "cooldown_end_s": cooldown_end_s, "conditions": conditions,
                           "instrument_t2_u_k": instrument_t2_u_k, "instrument_p_rel": instrument_p_rel,
                           "instrument_p_abs_w": instrument_p_abs_w, "max_clock_rollback_s": max_clock_rollback_s}})
        stage.rename(out)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("passport", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=C1_FORMATS, default="journal")
    parser.add_argument("--mapping", dest="mapping_path", type=Path)
    parser.add_argument("--reference-stage1-csv", type=Path)
    parser.add_argument("--plateaus", type=Path, help="JSON [start_s, end_s] pairs or an object with windows and stationary_evidence")
    parser.add_argument("--min-duration-s", type=float, default=300.)
    parser.add_argument("--slope-limit-k-min", type=float, default=.005)
    parser.add_argument("--range-limit-k", type=float, default=.05)
    parser.add_argument("--t1-slope-limit-k-min", type=float)
    parser.add_argument("--t2-range-limit-k", type=float)
    parser.add_argument("--allow-unvalidated-aperture", action="store_true")
    parser.add_argument("--respect-declared-max-gap", action="store_true",
                        help="Relax strict 1.5*cadence gap check up to declared channel max_gap_s (logged in policy_relaxations)")
    parser.add_argument("--cooldown-end-s", type=float)
    parser.add_argument("--plot-window-s", type=float)
    parser.add_argument("--conditions")
    parser.add_argument("--instrument-t2-u-k", type=float, help="Optional instrumental 1-sigma T2 uncertainty (K)")
    parser.add_argument("--instrument-p-rel", type=float, help="Optional relative instrumental heater power uncertainty")
    parser.add_argument("--instrument-p-abs-w", type=float, help="Optional absolute instrumental heater power uncertainty (W)")
    parser.add_argument("--max-clock-rollback-s", type=float, default=1.0,
                        help="Max UTC clock rollback/duplicate drop tolerance for cryodaq-v1 (s)")
    args = vars(parser.parse_args(argv))
    source, passport, out = (args.pop(k) for k in ("input", "passport", "output"))
    try:
        summary = run_c1_pipeline(source, passport, out, input_format=args.pop("format"), **args)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"C1 input/analysis error: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
