from collections import Counter, defaultdict
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
old = json.loads((ROOT.parent / "error-20261113/error-data.json").read_text())
wide = json.loads((ROOT / "wide-corner.json").read_text())
MASS = (1, 2, 10, 30, 100)
BRIDGE = (1, 5, 20, 50, 100)
VARY = ("seed", "Gc_factor", "A1_factor", "A2_factor")


def same_case(row):
    return tuple(row["factors"][k] for k in VARY)


def mae(row):
    return 1000 * np.mean([abs(p["error_w"]) for p in row["points"]])


def q(values):
    return list(map(float, np.quantile(values, (.1, .5, .9)))) if values else [None] * 3


def summarize_grid():
    grouped = defaultdict(list)
    for row in wide["rows"]:
        f = row["factors"]
        grouped[int(f["m_virtual_kg"]), int(f["G293_w_k"])].append(row)
    out = {}
    assert len(grouped) == 25
    for (mass, bridge), rows in grouped.items():
        assert len(rows) == 24 and len({same_case(r) for r in rows}) == 24
        steady = [r for r in rows if r["status"] == "steady"]
        usable = [r for r in steady if r["points"]]
        ma = [mae(r) for r in usable]
        out[mass, bridge] = dict(
            mass=mass, bridge=bridge, total=len(rows), steady=len(steady), with_windows=len(usable),
            outcome=dict(Counter(r["status"] for r in rows)),
            error_mw=q(ma), confirmed_cells=q([r["coverage"] for r in steady]),
            time_h=q([r["stop_s"] / 3600 for r in steady]),
        )
    return out


def compare(rows, low, high):
    lookup = {(r["factors"]["protocol_id"], same_case(r)): r for r in rows}
    pairs = []
    total = steady = 0
    for (protocol, case), a in lookup.items():
        if protocol != low:
            continue
        b = lookup[high, case]
        total += 1
        if a["status"] != "steady" or b["status"] != "steady":
            continue
        steady += 1
        ap = {p["cell"]: abs(p["error_w"]) for p in a["points"]}
        bp = {p["cell"]: abs(p["error_w"]) for p in b["points"]}
        common = sorted(ap.keys() & bp.keys())
        if common:
            pairs.append(float(1000 * np.mean([bp[c] - ap[c] for c in common])))
    return dict(low=low, high=high, total=total, steady=steady, with_common_cells=len(pairs),
                change_mae_mw=q(pairs))


def rows_and_metrics():
    modes = [r for r in old["rows"] if r["stage"] == "CORNER"]
    assert len(modes) == 640
    choices = [
        ("Свободное → профиль 6 Вт", "F", "T06", modes),
        ("Профиль 6 → 24 Вт", "T06", "T24", modes),
        ("Темп 6 → 24 Вт", "R06", "R24", modes),
        ("Масса 2 → 10 кг · мост 1", "V2G1", "V10G1", wide["rows"]),
        ("Масса 10 → 30 кг · мост 5", "V10G5", "V30G5", wide["rows"]),
        ("Мост 1 → 5 Вт/К · 10 кг", "V10G1", "V10G5", wide["rows"]),
        ("Мост 1 → 20 Вт/К · 10 кг", "V10G1", "V10G20", wide["rows"]),
    ]
    return [dict(label=label, **compare(rows, lo, hi)) for label, lo, hi, rows in choices]


def num(x, decimals=0):
    return f"{x:.{decimals}f}".replace(".", ",").replace("-", "−")


def render(grid, paired):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "text.color": "#203248", "axes.labelcolor": "#203248",
                         "font.size": 10})
    fig = plt.figure(figsize=(15.8, 8.0), facecolor="#fafbfc")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.03, 1.1], left=.067, right=.978,
                          bottom=.19, top=.79, wspace=.64)
    ax, forest = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fig.text(.067, .945, "Как настройки ВТН меняют ошибку восстановления Q₂",
             fontsize=20, fontweight="bold")
    fig.text(.067, .904, "30–4 К · исходная опора карты · 24-секундные окна · прогоны с подтверждённым стационаром",
             fontsize=11)
    fig.text(.067, .872, "Сценарный разброс учитывает КТС, лучистые притоки и шум измерений",
             fontsize=10, color="#516275")

    values = np.array([[grid[m, b]["error_mw"][1] if grid[m, b]["error_mw"][1] is not None else np.nan
                        for b in BRIDGE] for m in MASS])
    cmap = matplotlib.colormaps["YlOrBr"].copy()
    cmap.set_bad("#edf0f4")
    art = ax.imshow(values, cmap=cmap, norm=Normalize(0, 250), aspect="auto")
    ax.set_title("Ошибка по массе и мосту", loc="left", fontweight="bold", fontsize=13, pad=12)
    ax.set_xticks(range(5), BRIDGE)
    ax.set_yticks(range(5), MASS)
    ax.set_xlabel("Виртуальный мост при 293 К, Вт/К")
    ax.set_ylabel("Виртуальная масса, кг")
    for i, m in enumerate(MASS):
        for j, b in enumerate(BRIDGE):
            r = grid[m, b]
            low, med, high = r["error_mw"]
            tint = "white" if med is not None and med >= 178 else "#203248"
            ax.text(j, i-.20, num(med) if med is not None else "—", ha="center", va="center",
                    fontsize=13, color=tint, fontweight="bold")
            if r["with_windows"] > 1:
                ax.text(j, i+.04, f"{num(low)}–{num(high)}", ha="center", va="center",
                        fontsize=9, color=tint)
            ax.text(j, i+.27, f"{r['with_windows']}/{r['total']}", ha="center", va="center",
                    fontsize=8, color=tint)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(art, ax=ax, fraction=.036, pad=.025)
    bar.set_label("Медиана MAE, мВт")
    bar.outline.set_visible(False)

    forest.set_title("Что меняется при переходе между настройками", loc="left", fontweight="bold", fontsize=13, pad=12)
    forest.axvline(0, color="#8292a6", lw=1.2)
    forest.grid(axis="x", alpha=.25)
    positions = np.arange(len(paired))[::-1]
    forest.set_yticks(positions, [r["label"] for r in paired])
    forest.tick_params(axis="y", length=0, pad=8)
    forest.spines[["top", "right", "left"]].set_visible(False)
    forest.set_ylim(-.65, len(paired)-.25)
    endpoints = [x for r in paired for x in r["change_mae_mw"] if x is not None]
    scale = max(8, max(map(abs, endpoints), default=0))
    forest.set_xlim(-1.24*scale, 1.55*scale)
    forest.xaxis.set_major_formatter(FuncFormatter(lambda x, _: num(x)))
    forest.set_xlabel("Изменение MAE в общих ячейках, мВт")
    for y, r in zip(positions, paired):
        low, center, high = r["change_mae_mw"]
        color = "#197075" if r["low"].startswith("V") else "#6555a8"
        if center is not None:
            forest.hlines(y, low, high, color=color, linewidth=2.6)
            forest.vlines((low, high), y-.075, y+.075, color=color, linewidth=1.)
            forest.scatter(center, y, color=color, s=38, zorder=3)
        forest.text(1.48*scale, y, f"{r['with_common_cells']}/{r['total']}", va="center",
                    ha="right", fontsize=9, color="#516275")

    fig.text(.067, .075, "Слева в ячейке: медиана, P10–P90 (мВт), стационары с диагностическими окнами из 24. Прочерк — данных для MAE нет.",
             fontsize=9, color="#516275")
    fig.text(.067, .045, "Справа: медиана и P10–P90 парных разностей, число пар с общими ячейками. Отрицательное значение — ошибка уменьшилась.",
             fontsize=9, color="#516275")
    for ext in ("png", "svg"):
        fig.savefig(ROOT / f"controlled-q2-error.{ext}", dpi=170)


if __name__ == "__main__":
    grid, paired = summarize_grid(), rows_and_metrics()
    summary = dict(captured=wide["captured"], states=wide["states"], grid=list(grid.values()), comparisons=paired)
    (ROOT / "controlled-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    with (ROOT / "mass-bridge.csv").open("w", newline="") as stream:
        cols = ["mass_kg", "bridge_w_per_k_293", "total", "steady", "with_windows",
                "mae_p10_mw", "mae_median_mw", "mae_p90_mw", "median_confirmed_cells", "median_time_h"]
        writer = csv.writer(stream)
        writer.writerow(cols)
        for r in grid.values():
            writer.writerow([r["mass"], r["bridge"], r["total"], r["steady"], r["with_windows"], *r["error_mw"],
                             r["confirmed_cells"][1], r["time_h"][1]])
    render(grid, paired)
