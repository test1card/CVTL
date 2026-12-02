"""Render observed continuation outcomes and cumulative cold Q2 coverage."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


SOURCE_JOBS = {"weekend.J7yzae46": "0", "expand.uJ8dlFqJ": "1"}
HORIZON_S = 43200
COLD_CELLS = 34
STOP_LABELS = {
    "steady": ("Поздний стационар", "#008c73", ""),
    "horizon": ("Ожидание или продолжение", "#e2ae4c", "///"),
    "map_boundary": ("Граница карты", "#79889b", "xx"),
    "thermal_domain": ("Граница свойств", "#596f8c", ".."),
    "solver_failure": ("Отказ решателя", "#9e5265", "++"),
    "continuation_failure": ("Ошибка исполнения", "#82384a", "\\\\"),
}
PRIMARY_STAGES = ("WIDE_CORNER", "CORNER")
PROTOCOLS = ("F", "T06", "T24", "R06", "R24", "V1G1", "V1G80", "V5G40", "V10G1", "V10G80")


def baseline_from_json(data):
    """Normalize the original run-index or a list of original plot rows."""
    if isinstance(data, list):
        return data
    if "rows" in data:
        return data["rows"]
    rows = []
    for name, job in data["jobs"].items():
        if name not in SOURCE_JOBS:
            raise ValueError(f"Неизвестная исходная серия {name}")
        for source in job["rows"]:
            rows.append({
                "run_id": f"{SOURCE_JOBS[name]}:{source['run_id']}",
                "stage": source["stage"],
                "protocol_id": source["protocol_id"],
                "original_status": source["status"],
                "final_status": source["status"],
                "stop_time_s": source["stop_time_s"],
                "confirmed_cold_cells": source["cold_confirmed"],
            })
    return rows


def index_rows(rows, label):
    result = {}
    for row in rows:
        key = row["run_id"]
        if key in result:
            raise ValueError(f"Повтор строки {key} в {label}")
        if row["final_status"] not in STOP_LABELS:
            raise ValueError(f"Неизвестный исход {row['final_status']} для {key}")
        time_s = row["stop_time_s"]
        coverage = row["confirmed_cold_cells"]
        if (not math.isfinite(time_s) or time_s < 0
                or not isinstance(coverage, int) or not 0 <= coverage <= COLD_CELLS):
            raise ValueError(f"Некорректное время или покрытие для {key}")
        result[key] = row
    return result


def join_runs(baseline_rows, continuation):
    """Join the last verified observation to one original record per run."""
    original = index_rows(baseline_rows, "исходном срезе")
    latest = index_rows(continuation.get("rows", []), "срезе продолжения")
    failures = continuation.get("continuation_failures", {})
    unknown = (latest.keys() | failures.keys()) - original.keys()
    if unknown:
        examples = ", ".join(sorted(unknown)[:3])
        raise ValueError(f"Продолжение содержит новые ID ({examples}). "
                         "Выгрузите исходный run-index после завершения исходных серий.")
    rows = []
    for key, before in original.items():
        source_status = before["original_status"]
        after = latest.get(key, before)
        stop_s = before["stop_time_s"]
        cells = before["confirmed_cold_cells"]
        if (before["final_status"] != source_status or stop_s > HORIZON_S
                or (source_status == "horizon" and stop_s != HORIZON_S)):
            raise ValueError(f"Ожидалась исходная остановка до продолжения для {key}")
        if any(before[k] != after[k] for k in ("original_status", "stage", "protocol_id")):
            raise ValueError(f"Исходный и новый идентификаторы расходятся для {key}")
        after_s = after["stop_time_s"]
        after_cells = after["confirmed_cold_cells"]
        after_status = after["final_status"]
        if after_s < stop_s or after_cells < cells:
            raise ValueError(f"Время или накопленное покрытие уменьшилось для {key}")
        if source_status != "horizon":
            if key in failures or (after_s, after_cells, after_status) != (stop_s, cells, source_status):
                raise ValueError(f"Неожиданное продолжение завершённой исходной строки {key}")
        elif after_status == "steady" and after_s <= HORIZON_S:
            raise ValueError(f"Поздний стационар отмечен на исходном горизонте для {key}")

        # A verified event survives a later failure in post-processing.
        status = "continuation_failure" if key in failures and after_status == "horizon" else after_status
        checkpoint = source_status == "horizon" and after_s > stop_s
        rows.append({
            "run_id": key, "stage": before["stage"], "protocol_id": before["protocol_id"],
            "original_status": source_status, "latest_status": status,
            "original_stop_s": stop_s, "latest_stop_s": after_s,
            "steady_s": after_s if status == "steady" else None,
            "original_confirmed_cells": cells, "latest_confirmed_cells": after_cells,
            "coverage_gain_cells": after_cells - cells if checkpoint else None,
            "checkpoint_available": checkpoint,
            "continuation_error": failures.get(key, ""),
        })
    return rows


def quantiles(values):
    return np.quantile(values, (.1, .5, .9), method="linear").tolist() if values else [None] * 3


def group_settings(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["stage"], row["protocol_id"]].append(row)
    summary = []
    for (stage, protocol), group in groups.items():
        horizon = [r for r in group if r["original_status"] == "horizon"]
        outcomes = Counter(r["latest_status"] for r in horizon)
        n_early = sum(r["original_status"] == "steady" for r in group)
        n_late = outcomes["steady"]
        gains = [r["coverage_gain_cells"] for r in horizon if r["checkpoint_available"]]
        low, mid, high = quantiles(gains)
        summary.append({
            "stage": stage, "protocol_id": protocol, "baseline_n": len(group),
            "early_steady": n_early, "original_horizon": len(horizon),
            "late_steady": n_late, "steady_total": n_early + n_late,
            "late_share_of_original_horizon": n_late / len(horizon) if horizon else None,
            "late_share_of_all_steady": n_late / (n_early + n_late) if n_early + n_late else None,
            "pending": outcomes["horizon"], "map_boundary": outcomes["map_boundary"],
            "thermal_domain": outcomes["thermal_domain"], "solver_failure": outcomes["solver_failure"],
            "continuation_failures": outcomes["continuation_failure"],
            "with_checkpoint": len(gains), "gain_p10": low, "gain_p50": mid, "gain_p90": high,
        })
    return summary


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture_label(value):
    if not value:
        return ""
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return value
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone(timezone(timedelta(hours=3)))
    return stamp.strftime("%d.%m.%Y %H:%M МСК")


def observed_curve(ax, rows):
    steady_times = sorted(r["steady_s"] / 3600 for r in rows if r["steady_s"] is not None)
    pending_times = sorted(r["latest_stop_s"] / 3600 for r in rows
                           if r["latest_status"] in ("horizon", "continuation_failure", "solver_failure"))
    # With step-post data, an unresolved trajectory first becomes unknown
    # immediately after its last verified model time.
    unknown_after = np.nextafter(pending_times, np.inf)
    all_times = [r["latest_stop_s"] / 3600 for r in rows]
    end = max(12.0, max(all_times)) * 1.04
    grid = np.unique(np.r_[0., 12., steady_times, unknown_after, end])
    count = np.searchsorted(steady_times, grid, side="right")
    unresolved = np.searchsorted(unknown_after, grid, side="right")
    total = len(rows)
    ax.step(grid, 100 * count / total, where="post", color="#086B9D", lw=1.8,
            label="Подтверждённые стационары")
    ax.fill_between(grid, 100 * count / total, 100 * (count + unresolved) / total,
                    step="post", color="#e2ae4c", alpha=.22, label="Исход после последней отметки неизвестен")
    ax.axvline(12, color="#8191a4", lw=.85, ls=":")
    ax.set(xlim=(0, end), ylim=(0, 101), ylabel="Доля исходных траекторий, %",
           xlabel="Модельные часы от 300 К")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    ax.set_title("Подтверждённые события к каждому времени", loc="left", fontsize=11, weight="bold")


def setting_sort(row):
    stage, protocol = row["stage"], row["protocol_id"]
    if stage == "WIDE_CORNER" and protocol.startswith("V") and "G" in protocol:
        mass, bridge = map(int, protocol[1:].split("G"))
        return 0, bridge, mass
    return 1, PROTOCOLS.index(protocol) if protocol in PROTOCOLS else len(PROTOCOLS), protocol


def coverage_by_time(ax, rows):
    groups = (
        ("Ранний стационар", "#086B9D", "o", lambda r: r["original_status"] == "steady"),
        ("Поздний стационар", "#008c73", "D", lambda r: r["steady_s"] is not None
         and r["original_status"] == "horizon"),
        ("Последняя отметка", "#a76600", "|", lambda r: r["latest_status"] in (
            "horizon", "continuation_failure", "solver_failure")),
        ("Граница модели", "#79889b", "x", lambda r: r["latest_status"] in (
            "map_boundary", "thermal_domain")),
    )
    for label, color, marker, select in groups:
        group = [r for r in rows if select(r)]
        if group:
            ax.scatter([r["latest_stop_s"] / 3600 for r in group],
                       [r["latest_confirmed_cells"] for r in group], s=9, marker=marker,
                       color=color, alpha=.45, label=label)
    ax.axvline(12, color="#8191a4", lw=.85, ls=":")
    ax.set(xlabel="Модельные часы от 300 К", ylabel="Ячейки Q₂ 30–4 К",
           ylim=(-1, COLD_CELLS + 1), yticks=(0, 8, 16, 24, COLD_CELLS))
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc="best", ncol=2, frameon=False, fontsize=6.6)
    ax.set_title("Подтверждённое покрытие и время", loc="left", fontsize=11, weight="bold")


def outcome_panels(outcome_ax, gain_ax, summary):
    rows = sorted((r for r in summary if r["stage"] in PRIMARY_STAGES and r["original_horizon"]),
                  key=setting_sort)
    if not rows:
        rows = [r for r in summary if r["original_horizon"]]
    outcome_ax.set_title("Исходы после остановки на 12 ч", loc="left", fontsize=11, weight="bold")
    gain_ax.set_title("Прирост покрытия Q₂ после 12 ч", loc="left", fontsize=11, weight="bold")
    if not rows:
        for ax in (outcome_ax, gain_ax):
            ax.text(.5, .5, "В срезе нет исходных остановок на 12 ч",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        return []
    labels = [f"{r['protocol_id']} · {r['stage']}" for r in rows]
    y = np.arange(len(rows))
    outcome_ax.set_yticks(y, labels, fontsize=7)
    outcome_ax.set_ylim(len(rows)-.35, -.65)
    outcome_ax.set(xlim=(0, 137), xticks=(0, 25, 50, 75, 100), xlabel="Доля исходных остановок на 12 ч, %")
    gain_ax.set_xlim(0, COLD_CELLS + 3)
    gain_ax.set_xticks((0, 8, 16, 24, COLD_CELLS))
    gain_ax.set_xlabel("Дополнительно подтверждённые ячейки 30–4 К")
    gain_ax.tick_params(labelleft=False)
    for ax in (outcome_ax, gain_ax):
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    fields = ("late_steady", "pending", "map_boundary", "thermal_domain", "solver_failure", "continuation_failures")
    left = np.zeros(len(rows))
    handles = []
    for (label, color, hatch), field in zip(STOP_LABELS.values(), fields, strict=True):
        values = np.array([100 * r[field] / r["original_horizon"] for r in rows])
        if np.any(values):
            outcome_ax.barh(y, values, left=left, color=color, edgecolor="white", hatch=hatch,
                            linewidth=.45, height=.66)
            handles.append(Patch(facecolor=color, edgecolor="white", hatch=hatch, label=label))
        left += values
    if not np.allclose(left, 100):
        raise ValueError("Исходы продолжения не исчерпывают исходную группу")
    outcome_ax.text(103, -.88, "из 12 ч", fontsize=6.3, color="#415168")
    outcome_ax.text(120, -.88, "из стац.", fontsize=6.3, color="#415168")
    gain_ax.text(35, -.88, "n", fontsize=7, color="#415168")
    for yy, row in zip(y, rows, strict=True):
        late = row["late_steady"]
        outcome_ax.text(103, yy, f"{late}/{row['original_horizon']}", va="center", fontsize=7)
        outcome_ax.text(120, yy, f"{late}/{row['steady_total']}" if row["steady_total"] else "—",
                        va="center", fontsize=7)
        n = row["with_checkpoint"]
        gain_ax.text(35, yy, str(n), va="center", fontsize=7, color="#415168")
        if not n:
            gain_ax.text(17, yy, "—", ha="center", va="center", fontsize=7, color="#677587")
            continue
        low, center, high = row["gain_p10"], row["gain_p50"], row["gain_p90"]
        if n > 1:
            gain_ax.hlines(yy, low, high, lw=1.5, color="#086B9D")
        gain_ax.scatter(center, yy, s=12, color="#086B9D", zorder=3)
    return handles


def render_continuation(baseline_rows, continuation, output_dir, *, baseline_captured=None,
                        provenance=None):
    """Generate the continuation figure and its source tables from local snapshots."""
    continuation = continuation or {}
    rows = join_runs(baseline_rows, continuation)
    if not rows:
        raise ValueError("В исходном срезе нет траекторий")
    summary = group_settings(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / "vtn-continuation-runs.csv", output_dir / "vtn-continuation-settings.csv"]
    save_csv(paths[0], rows)
    save_csv(paths[1], summary)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none",
                         "text.color": "#203248", "axes.labelcolor": "#203248",
                         "axes.edgecolor": "#ccd5e1"})
    figure = plt.figure(figsize=(13.4, 11.2), facecolor="#FAFBFC")
    grid = figure.add_gridspec(2, 2, left=.14, right=.97, top=.83, bottom=.125,
                               height_ratios=(1.1, 2.75), width_ratios=(1.17, 1),
                               hspace=.36, wspace=.35)
    ax = figure.add_subplot(grid[0, 0])
    coverage = figure.add_subplot(grid[0, 1], sharex=ax)
    outcome = figure.add_subplot(grid[1, 0])
    gain = figure.add_subplot(grid[1, 1], sharey=outcome)
    observed_curve(ax, rows)
    coverage_by_time(coverage, rows)
    handles = outcome_panels(outcome, gain, summary)
    if handles:
        figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(.135, .092),
                      frameon=False, ncol=len(handles), fontsize=7)
    n_late = sum(r["late_steady"] for r in summary)
    n_horizon = sum(r["original_horizon"] for r in summary)
    n_steady = sum(r["steady_total"] for r in summary)
    figure.text(.14, .955, "Стационар и покрытие после продолжения", fontsize=19, weight="bold")
    lead = (f"Поздних стационаров {n_late} из {n_horizon} исходных остановок на 12 ч "
            f"и {n_late} из {n_steady} стационаров в срезе.") if continuation else (
            f"Исходный срез: {n_steady} стационаров и {n_horizon} остановок на 12 ч.")
    figure.text(.14, .925, lead, fontsize=10)
    original_stamp = capture_label(baseline_captured) or "без даты"
    latest_stamp = capture_label(continuation.get("captured")) or "без даты"
    note = f"Исходный срез {original_stamp}. Продолжение {latest_stamp}."
    if not continuation:
        note = f"Исходный срез {original_stamp}. Срез продолжения пока отсутствует."
    figure.text(.14, .901, note, fontsize=8, color="#516275")
    original_failures = len(continuation.get("original_failures", ()))
    continuation_failures = len(continuation.get("continuation_failures", {}))
    if original_failures or continuation_failures:
        figure.text(.14, .88, f"Ошибки исполнения: исходных {original_failures} без траектории, "
                    f"при продолжении {continuation_failures}.", fontsize=8, color="#516275")
    figure.text(.14, .051, "Верхние панели учитывают все исходные траектории в срезе. "
                "Внизу показаны настройки блоков CORNER и WIDE_CORNER.", fontsize=8, color="#516275")
    figure.text(.14, .031, "Прирост от 12 ч до последней подтверждённой отметки. "
                "Точка — медиана, отрезок — эмпирические P10–P90 по сохранённым продолжениям.",
                fontsize=8, color="#516275")
    for suffix in ("pdf", "svg", "png"):
        path = output_dir / f"vtn-controls-continuation.{suffix}"
        figure.savefig(path, dpi=165)
        paths.append(path)
    plt.close(figure)
    if provenance is not None:
        path = output_dir / "vtn-continuation-summary.json"
        report = dict(baseline_captured=baseline_captured, continuation_captured=continuation.get("captured"),
                      inputs=provenance, n_runs=len(rows), n_original_horizon=n_horizon,
                      n_steady=n_steady, n_late_steady=n_late,
                      original_failures=continuation.get("original_failures", []),
                      continuation_failures=continuation.get("continuation_failures", {}))
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--continuation", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    def load(path):
        raw = path.read_bytes()
        return json.loads(raw), dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())

    baseline, original_source = load(args.baseline)
    continuation, latest_source = load(args.continuation) if args.continuation else ({}, None)
    captured = baseline.get("captured") if isinstance(baseline, dict) else None
    for path in render_continuation(baseline_from_json(baseline), continuation, args.output_dir,
                                    baseline_captured=captured,
                                    provenance=dict(baseline=original_source, continuation=latest_source)):
        print(path)


if __name__ == "__main__":
    main()
