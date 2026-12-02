#!/usr/bin/env python3
"""Summarize the matched CORNER runs from a saved synthetic run index."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


STAGE = "CORNER"
RUNS_PER_PROTOCOL = 64
STAGE_TOTAL = 640
PROTOCOLS = {
    "F": (("free", "0", "", ""), "Без нагрева · 0 Вт"),
    "T24": (("temperature", "24", "", ""), "Профиль T24\nЗапрос до 24 Вт"),
    "V10G1": (("vtn", "", "10", "1"), "ВТН 10 кг\nG(293 К) = 1 Вт/К"),
}
ZONES = {"30–20": 5, "20–10": 10, "10–6": 8, "6–4.2": 9, "4.2–4": 2}
CELL_OUTCOMES = {
    "not_visited", "window", "observations", "temperature_guard", "map_support",
    "uncertainty", "false_claim", "confirmed",
}
STOP_STATES = {"steady", "map_boundary", "thermal_domain", "solver_failure", "horizon"}
CASE_FIELDS = ("scenario_id", "Gc_factor", "A1_factor", "A2_factor")
MATCH_FIELDS = (*CASE_FIELDS, "seed", "generator")
SETTING_FIELDS = ("family", "amplitude_w", "m_virtual_kg", "G293_w_k")
INDEX_SETTING_FIELDS = ("family", "amplitude_w", "mass_kg", "bridge_w_per_k_293")


def select_corner(entries):
    corner = {row["run_id"]: row for row in entries if row["stage"] == STAGE}
    if len(corner) != STAGE_TOTAL or len(corner) != sum(row["stage"] == STAGE for row in entries):
        raise ValueError(f"Ожидались {STAGE_TOTAL} уникальных записей {STAGE}")
    return corner


def group_runs(job):
    manifest = job["manifest"]
    if (manifest["profile"] != "test_only" or manifest["stage_counts"][STAGE] != STAGE_TOTAL
            or job["status"]["stages"][STAGE] != {"completed": STAGE_TOTAL, "total": STAGE_TOTAL}):
        raise ValueError(f"Требуется полный синтетический блок {STAGE}")
    planned = select_corner(manifest["runs"])
    observed = select_corner(job["rows"])
    if planned.keys() != observed.keys():
        raise ValueError(f"Идентификаторы {STAGE} расходятся с манифестом")

    groups = {}
    for protocol, (settings, _) in PROTOCOLS.items():
        group = {}
        for run_id, entry in planned.items():
            if entry["protocol_id"] != protocol:
                continue
            row = observed[run_id]
            if (row["protocol_id"] != protocol
                    or any(row[key] != entry[key] for key in MATCH_FIELDS)
                    or row.get("observations", entry["observations"]) != entry["observations"]
                    or tuple(entry[key] for key in SETTING_FIELDS) != settings
                    or tuple(row[key] for key in INDEX_SETTING_FIELDS) != settings):
                raise ValueError(f"Параметры прогона расходятся с манифестом или заданием: {run_id}")
            case = tuple(entry[field] for field in CASE_FIELDS)
            key = (case, entry["seed"], entry["generator"], entry["observations"])
            if key in group:
                raise ValueError(f"Повтор физического случая и реализации наблюдений: {run_id}")
            group[key] = row
        groups[protocol] = group

    reference = groups["F"].keys()
    cases = {case for case, *_ in reference}
    seeds = {seed for _, seed, *_ in reference}
    if (len(reference) != RUNS_PER_PROTOCOL or len(cases) != 8 or len(seeds) != 8
            or len({case[0] for case in cases}) != 8 or len({case[1:] for case in cases}) != 8
            or {(generator, observations) for _, _, generator, observations in reference} != {("nominal", "O0")}
            or any(group.keys() != reference for group in groups.values())):
        raise ValueError("Требуется парная сетка 8 физических случаев × 8 seed с nominal и O0")
    return groups


def coverage_by_zone(rows):
    counts = {name: Counter() for name in ZONES}
    for row in rows:
        zones = row["cold_zones"]
        if len(zones) != len(ZONES) or {item["zone"] for item in zones} != ZONES.keys():
            raise ValueError(f"Неверный набор зон в {row['run_id']}")
        confirmed = 0
        for zone in zones:
            name, losses = zone["zone"], zone["losses"]
            if (losses.keys() != CELL_OUTCOMES
                    or any(type(value) is not int or value < 0 for value in losses.values())
                    or sum(losses.values()) != zone["total"] or zone["total"] != ZONES[name]
                    or losses["confirmed"] != zone["confirmed"]):
                raise ValueError(f"Неверный баланс исходов ячеек в {row['run_id']}, {name} К")
            confirmed += losses["confirmed"]
            counts[name].update(losses)
        if confirmed != row["cold_confirmed"]:
            raise ValueError(f"Зональное и общее покрытия расходятся в {row['run_id']}")
    return {
        name: {"confirmed": count["confirmed"], "total": sum(count.values()),
               "cell_outcomes": dict(sorted(count.items()))}
        for name, count in counts.items()
    }


def summarize_event(rows, times):
    observed = [t for t in times if t is not None]
    missing = Counter(row["status"] for row, time_s in zip(rows, times, strict=True) if time_s is None)
    quantiles = np.quantile(observed, (0, .1, .5, .9, 1)).tolist() if observed else [None] * 5
    return {"observed": len(observed), "missing_by_stop_status": dict(missing),
            "seconds": dict(zip(("min", "p10", "p50", "p90", "max"), quantiles, strict=True))}


def summarize_protocol(rows, horizon_s):
    for row in rows:
        end, t4, status = row["stop_time_s"], row["t4_s"], row["status"]
        if (status not in STOP_STATES or not math.isfinite(end) or not 0 < end <= horizon_s
                or (status == "horizon" and end != horizon_s)
                or (t4 is not None and (not math.isfinite(t4) or not 0 < t4 <= end))):
            raise ValueError(f"Неверное время или исход прогона {row['run_id']}")
    return {
        "runs": len(rows),
        "stop_counts": dict(Counter(row["status"] for row in rows)),
        "zones": coverage_by_zone(rows),
        "t4": summarize_event(rows, [row["t4_s"] for row in rows]),
        "steady": summarize_event(rows, [row["stop_time_s"] if row["status"] == "steady" else None
                                        for row in rows]),
    }


def summarize(run_index):
    payload = run_index.read_bytes()
    data = json.loads(payload)
    matches = [(name, job) for name, job in data["jobs"].items()
               if STAGE in job["manifest"]["stage_counts"]]
    if len(matches) != 1:
        raise ValueError(f"В индексе требуется одна серия с блоком {STAGE}")
    job_name, job = matches[0]
    manifest = job["manifest"]
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    manifest_sha = hashlib.sha256(serialized.encode()).hexdigest()
    if manifest_sha != job["status"]["manifest_sha256"]:
        raise ValueError(f"Контрольная сумма манифеста {job_name} не совпадает")
    groups = group_runs(job)
    return {
        "source": {"captured": data["captured"], "run_index_sha256": hashlib.sha256(payload).hexdigest(),
                   "job": job_name, "manifest_sha256": manifest_sha},
        "stage": STAGE,
        "stage_runs": job["status"]["stages"][STAGE],
        "profile": manifest["profile"],
        "horizon_s": manifest["horizon_s"],
        "initial_k": manifest["initial_k"],
        "protocols": {name: summarize_protocol(list(group.values()), manifest["horizon_s"])
                      for name, group in groups.items()},
    }


def decimal(value, places):
    return f"{value:.{places}f}".rstrip("0").rstrip(".").replace(".", ",")


def draw_coverage(ax, protocols):
    fractions = np.array([[zone["confirmed"] / zone["total"] for zone in row["zones"].values()]
                          for row in protocols.values()])
    cmap = LinearSegmentedColormap.from_list("coverage", ["#eef2f7", "#90cfc9", "#006963"])
    ax.pcolormesh(fractions, vmin=0, vmax=1, cmap=cmap, edgecolors="white", linewidth=2)
    ax.set_xticks(np.arange(len(ZONES)) + .5, [name.replace(".", ",") for name in ZONES])
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(PROTOCOLS)) + .5, [label for _, label in PROTOCOLS.values()])
    ax.tick_params(axis="both", length=0, pad=9, labelsize=11)
    for row, info in enumerate(protocols.values()):
        for col, zone in enumerate(info["zones"].values()):
            fraction = fractions[row, col]
            color = "white" if fraction >= .7 else "#13283c"
            center = (col + .5, row + .5)
            ax.text(center[0], center[1] - .12, f"{decimal(100*fraction, 2)}%", color=color,
                    ha="center", va="center", fontsize=16, weight="bold")
            ax.text(center[0], center[1] + .16, f"{zone['confirmed']}/{zone['total']}", color=color,
                    ha="center", va="center", fontsize=10)
    ax.spines[:].set_visible(False)


def draw_events(ax, protocols, initial_k):
    styles = (
        ("t4", -.16, "#086B9D", "o", "Первое T₂ ≤ 4 К"),
        ("steady", .16, "#008c73", "D", "Полный стационар"),
    )
    for name, offset, color, marker, label in styles:
        ax.plot([], [], marker=marker, color=color, lw=2, label=label, ms=5)
        for i, info in enumerate(protocols.values()):
            event = info[name]
            n = event["observed"]
            y = i + .5 + offset
            if n:
                low, median, high = (event["seconds"][key] / 3600 for key in ("p10", "p50", "p90"))
                ax.hlines(y, low, high, color=color, lw=2)
                ax.plot(median, y, marker, color=color, ms=6)
                caption = f"{decimal(median, 2)} ч · {n}/{info['runs']}"
            else:
                caption = f"— · 0/{info['runs']}"
            ax.text(1.035, y, caption, transform=ax.get_yaxis_transform(),
                    color=color, va="center", fontsize=11)
    for y in range(len(protocols) + 1):
        ax.axhline(y, lw=.7, color="#dce3eb", zorder=0)
    ax.set(ylim=(len(protocols), 0), yticks=[], xlabel=f"Модельные часы от {initial_k:g} К")
    ax.set_xlim(left=0)
    ax.grid(axis="x", color="#e4eaf0", lw=.75)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=6, labelsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, borderaxespad=0,
              ncol=2, fontsize=10, columnspacing=1.1)


def render(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.hashsalt": "vtn-bench-choice"})
    fig = plt.figure(figsize=(15, 6.2), facecolor="white")
    ink = "#13283c"
    fig.text(.045, .92, "Выбор режимов опыта с ВТН", fontsize=25, weight="bold", color=ink)
    fig.text(.045, .873, "Симуляция · 64 одинаковых сценария для каждого режима",
             fontsize=12, color="#44566b")
    protocols = summary["protocols"]
    vtn = protocols["V10G1"]["zones"]["20–10"]
    coverage = decimal(100 * vtn["confirmed"] / vtn["total"], 1)
    cold_confirmed = sum(row["zones"][zone]["confirmed"] for row in protocols.values()
                         for zone in ("6–4.2", "4.2–4"))
    cold_note = (f"Ниже 6 К · {cold_confirmed} подтверждений" if cold_confirmed
                 else "Ниже 6 К подтверждений нет")
    fig.text(.045, .82, f"20–10 К · ВТН 10 кг: {coverage}%     |     {cold_note}",
             fontsize=13, weight="bold", color="#006963")
    fig.text(.18, .746, "Подтверждённое покрытие Q₂ по зонам T₂, К",
             fontsize=13, weight="bold", color=ink)
    fig.text(.64, .746, "Время до событий", fontsize=13, weight="bold", color=ink)
    draw_coverage(fig.add_axes((.18, .225, .39, .445)), protocols)
    draw_events(fig.add_axes((.64, .225, .232, .445)), protocols, summary["initial_k"])
    fig.text(.18, .171, "Подтверждённые / все ячейки по 64 прогонам", fontsize=10, color="#44566b")
    fig.text(.64, .112, "Точка — медиана, отрезок — P10–P90 среди достигших события.",
             fontsize=9, color="#44566b")
    captured = datetime.fromisoformat(summary["source"]["captured"]).astimezone(timezone(timedelta(hours=3)))
    stamp = captured.strftime("%d.%m.%Y %H:%M МСК")
    hours = summary["horizon_s"] / 3600
    fig.text(.045, .052, f"Срез {stamp} · исходные прогоны до {hours:g} модельных часов",
             fontsize=9, color="#44566b")
    for ext, metadata in (("png", {}), ("pdf", {"CreationDate": None}), ("svg", {"Date": None})):
        fig.savefig(output / f"vtn-bench-choice.{ext}", dpi=185, metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = summarize(args.run_index)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Не удалось собрать сводку: {error}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render(summary, args.output_dir)
    output = args.output_dir / "vtn-bench-choice.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
