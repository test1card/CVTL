"""Plot the selected temperature-dependent bridge against the baseline."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bridge_plot import temperature_axis
from contact_report import style_axes
from report import finish_figure, read_trace
from run import HEATER_MAX_W


CASE_STYLE = {
    "baseline": ("Исходный мост", "#315c88", "-"),
    "selected": ("Подобранный профиль", "#087d70", "--"),
}


def plot(output):
    summary = json.loads((output / "profile-summary.json").read_text())
    data = read_trace(output / "profile-steps.csv")
    traces = {case: data[data["case"] == case] for case in CASE_STYLE}
    if any(not len(trace) for trace in traces.values()):
        raise ValueError("Для сравнения нужны исходный и выбранный прогоны")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3), layout="constrained")
    conductance, heater, net, elapsed = axes.flat
    fig.suptitle("Температурный профиль виртуального моста · ВТН 5 кг",
                 fontsize=19, weight="bold")

    same_power = True
    for case, (label, color, linestyle) in CASE_STYLE.items():
        trace = traces[case]
        temperature = trace["stage2_k"]
        time = trace["time_s"]
        crossings = summary["cases"][case]["crossings_s"]
        conductance.plot(temperature, 1000 * trace["g_ref_w_k"], color=color,
                         linestyle=linestyle, label=label)
        heater.plot(temperature, trace["heater_w"], color=color,
                    linestyle=linestyle, label=label)
        if not np.allclose(trace["requested_heat_w"], trace["heater_w"], rtol=0, atol=1e-9):
            same_power = False
            heater.plot(temperature, trace["requested_heat_w"], color=color,
                        linestyle=":", label=f"{label} · запрос")

        cold = temperature <= 50.
        net.plot(temperature[cold], trace["net_stage2_cooling_w"][cold], color=color,
                 linestyle=linestyle, label=label)
        start = crossings["50"]
        if start is not None:
            after_start = time > start
            elapsed.plot(np.r_[50., temperature[after_start]],
                         np.r_[0., (time[after_start] - start) / 60],
                         color=color, linestyle=linestyle, label=label)
            for threshold in (20, 6):
                reached = crossings[str(threshold)]
                if reached is not None:
                    elapsed.scatter(threshold, (reached - start) / 60, color=color, s=30,
                                    edgecolors="white", linewidths=.55, zorder=4)

    conductance.axvspan(20, 50, color="#e8be72", alpha=.15, linewidth=0,
                       label="Участок сравнения · 50→20 К")
    heater.axvspan(20, 50, color="#e8be72", alpha=.15, linewidth=0)
    heater.axhline(HEATER_MAX_W, color="#5c666c", linestyle=":", linewidth=.9,
                   label=f"Предел сценария · {HEATER_MAX_W:g} Вт")
    net.axhline(0, color="#5c666c", linewidth=.8)
    for threshold in (20, 6):
        elapsed.axvline(threshold, color="#5c666c", linestyle=":", linewidth=.9, alpha=.55)

    conductance.set(title="Нормировка виртуального моста", ylabel="Проводимость при 300 К, мВт/К")
    heater.set(title="Нагрев насадки · запрос совпадает с подачей" if same_power
               else "Нагрев насадки · запрос и подача", ylabel="Мощность, Вт")
    net.set(title="Отвод из теплового запаса stage2", ylabel="Отвод − стык − излучение, Вт")
    elapsed.set(title="Время прохождения температурных отметок", ylabel="Минуты после 50 К")

    for ax in (conductance, heater):
        temperature_axis(ax, (300, 200, 100, 50, 20, 10, 6, 4.2), (300, 4.2))
    for ax in (net, elapsed):
        temperature_axis(ax, (50, 30, 20, 15, 10, 8, 6, 4.2), (50, 4.2))
    for ax in axes.flat:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    style_axes(axes.flat)
    finish_figure(fig, output, "temperature-bridge.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)


if __name__ == "__main__":
    main()
