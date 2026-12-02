"""Compare saved cooldowns with the stationary RDK-415DP measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from compare_dynamics import decorate, reference_metrics, reference_path
from report import finish_figure, plt, read_trace
from run import TARGET_STAGE2_K
from wirths import CoupledMap, OutsideMap


STYLES = {
    "before": ("До поправки", "#285a96", "-"),
    "after": ("После поправки", "#087f68", "--"),
}


def load_reference(folder):
    summary = json.loads((folder / "private/run-summary.json").read_text())["cases"]["reference"]
    trace = read_trace(folder / "private/reference.csv")
    if (summary["status"] != "stage2_target"
            or trace["time_s"][0] != 0
            or trace["stage1_k"][0] != 300
            or trace["stage2_k"][0] != 300):
        raise ValueError("Требуется опорная траектория от 300 К до первого T₂ = 4,2 К")
    return reference_path(trace, summary)


def stationary_comparison(table):
    low, high = 20., 30.
    (t1_low, t2_low), = table.measurements[low, 0.]
    (t1_high, t2_high), = table.measurements[high, 0.]
    if not t2_low < TARGET_STAGE2_K < t2_high:
        raise ValueError("Измерения не ограничивают пересечение 4,2 К")
    weight = (TARGET_STAGE2_K - t2_low) / (t2_high - t2_low)
    p1 = brentq(lambda p: table.forward(p, 0.)[1] - TARGET_STAGE2_K, low, high)
    return {
        "stage2_k": TARGET_STAGE2_K,
        "heater_stage2_w": 0.,
        "linear": {
            "stage1_k": t1_low + weight * (t1_high - t1_low),
            "heater_stage1_w": low + weight * (high - low),
        },
        "coupled_map": {"stage1_k": float(table.forward(p1, 0.)[0]), "heater_stage1_w": p1},
        "measured_stage2_heater_off": [
            {"heater_stage1_w": p, "stage1_k": t1, "stage2_k": t2}
            for p in (0., 15., low, high, 40.)
            for t1, t2 in table.measurements[p, 0.]
        ],
    }


def plot(output, table, paths, metrics, stationary):
    fig, axes = plt.subplot_mosaic(
        [["stage1", "phase"], ["stage2", "phase"]],
        figsize=(13.4, 7.2), layout="constrained",
    )
    fig.suptitle("Захолаживание от 300 К и стационарные данные RDK‑415DP", fontsize=18,
                 weight="bold")
    phase = axes["phase"]
    end_min = max(path["time_s"][-1] for path in paths.values()) / 60
    for name, path in paths.items():
        label, color, style = STYLES[name]
        crossing = metrics[name]["crossings"]["4.2"]
        time_min = crossing["time_s"] / 60
        for stage in ("stage1", "stage2"):
            ax = axes[stage]
            ax.plot(path["time_s"] / 60, path[f"{stage}_k"], color=color,
                    linestyle=style, label=label)
            ax.axvline(time_min, color=color, linewidth=.85, alpha=.55, linestyle=":")
            ax.scatter(time_min, path[f"{stage}_k"][-1], color=color, s=22, zorder=4)
        phase.plot(path["stage1_k"], path["stage2_k"], color=color, linestyle=style, label=label)
        phase.scatter(crossing["stage1_k"], TARGET_STAGE2_K, s=44, color=color, zorder=5)
        phase.annotate(f"{crossing['stage1_k']:.1f} К".replace(".", ","),
                       (crossing["stage1_k"], TARGET_STAGE2_K),
                       xytext=(1, 12), textcoords="offset points", color=color,
                       ha="center", fontsize=10)
    curve = np.array([table.forward(p, 0.) for p in np.linspace(0., 40., 121)])
    phase.plot(*curve.T, color="#626670", linestyle="--", linewidth=1.1,
               label="Интерполяция, нагрев stage2 = 0 Вт")
    points = stationary["measured_stage2_heater_off"]
    phase.scatter([row["stage1_k"] for row in points], [row["stage2_k"] for row in points],
                  facecolors="white", edgecolors="#464950", marker="s", s=28, zorder=4,
                  label="Wirths, измерено в стационаре")
    for row in points:
        p1 = row["heater_stage1_w"]
        if p1 in (20., 30., 40.):
            phase.annotate(f"{p1:g} Вт", (row["stage1_k"], row["stage2_k"]),
                           xytext=(4, -14), textcoords="offset points", fontsize=9,
                           color="#464950")
    phase.axhline(TARGET_STAGE2_K, color="#60656b", alpha=.4, linewidth=.8)
    axes["stage1"].set(title="Модель без ВТН · первая ступень", ylabel="T₁, К",
                       xlim=(0, end_min * 1.05))
    axes["stage1"].legend(frameon=False)
    axes["stage2"].set(title="Модель без ВТН · вторая ступень", ylabel="T₂, К",
                       xlabel="Время от 300 К, мин", yscale="log", xlim=(0, end_min * 1.05))
    axes["stage2"].axhline(TARGET_STAGE2_K, color="#60656b", alpha=.4, linewidth=.8)
    axes["stage2"].text(.02, TARGET_STAGE2_K, "4,2 К", fontsize=9, va="bottom",
                        color="#464950", transform=axes["stage2"].get_yaxis_transform())
    phase.set(title="Холодный участок · положение на карте", xlabel="T₁, К", ylabel="T₂, К",
              xlim=(42, 124), ylim=(2.15, 21))
    phase.legend(frameon=False, fontsize=9, loc="upper left")
    decorate(axes.values())
    finish_figure(fig, output, "rdk415dp-cooldown-overlay.png")


def compare(before, after, output):
    paths = {"before": load_reference(before), "after": load_reference(after)}
    table = CoupledMap()
    stationary = stationary_comparison(table)
    metrics = {name: reference_metrics(path) for name, path in paths.items()}
    for result in metrics.values():
        crossing = result["crossings"]["4.2"]
        try:
            b1, b2 = table.power(crossing["stage1_k"], TARGET_STAGE2_K)
        except OutsideMap:
            result["stationary_map_power_at_event_w"] = None
        else:
            result["stationary_map_power_at_event_w"] = {"stage1": b1, "stage2": b2}
    result = {
        "model": "SRDK-415DP-A61D",
        "stationary_source": "10.1088/1757-899X/755/1/012042",
        "experimental_cooldown_trace": None,
        "stationary": stationary,
        "simulations": metrics,
    }
    output.mkdir()
    with (output / "rdk415dp-comparison.json").open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    plot(output, table, paths, metrics, stationary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.before, args.after, args.output)
