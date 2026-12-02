"""Plot the virtual bridge scenarios against the temperature of stage2."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from contact_report import style_axes
from report import finish_figure, read_trace
from run import HEATER_MAX_W


CASE_STYLE = {
    "baseline": ("#315c88", "-"),
    "stronger": ("#087d70", "--"),
    "double": ("#a74631", "-."),
}
COLD_PLOT_UPPER_K = 30.


def temperature_axis(ax, ticks, limits):
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{tick:g}".replace(".", ",") for tick in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(*limits)
    ax.set_xlabel("Температура stage2, К")


def plot(output):
    summary = json.loads((output / "bridge-summary.json").read_text())
    data = read_trace(output / "bridge-steps.csv")
    traces = {case: data[data["case"] == case] for case in CASE_STYLE}
    if any(not len(trace) for trace in traces.values()):
        raise ValueError("Нет сохранённых шагов одного из сценариев моста")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3), layout="constrained")
    heater, balance, net, elapsed = axes.flat
    fig.suptitle("Как виртуальный мост меняет захолаживание · ВТН 5 кг",
                 fontsize=19, weight="bold")

    same_power = True
    for case, (color, linestyle) in CASE_STYLE.items():
        trace = traces[case]
        info = summary["cases"][case]
        temp = trace["stage2_k"]
        label = f"{1000 * info['g300_w_k']:g} мВт/К"
        heater.plot(temp, trace["heater_w"], color=color, linestyle=linestyle, label=label)
        if not np.allclose(trace["requested_heat_w"], trace["heater_w"], rtol=0, atol=1e-9):
            same_power = False
            heater.plot(temp, trace["requested_heat_w"], color=color, linestyle=":",
                        label=f"{label} · запрос")
        heater.scatter(temp[-1], trace["heater_w"][-1], color=color, s=23, zorder=4)
        cold = temp <= COLD_PLOT_UPPER_K
        net.plot(temp[cold], trace["net_stage2_cooling_w"][cold], color=color,
                 linestyle=linestyle, label=label)
        if cold[-1]:
            net.scatter(temp[-1], trace["net_stage2_cooling_w"][-1], color=color, s=23, zorder=4)

        crossing = info["crossings_s"]["50"]
        if crossing is not None:
            reached = trace["time_s"] > crossing
            cold_temp = np.r_[50., temp[reached]]
            minutes = np.r_[0., (trace["time_s"][reached] - crossing) / 60]
            end_k = f"{cold_temp[-1]:.2f}".replace(".", ",")
            elapsed.plot(cold_temp, minutes, color=color, linestyle=linestyle,
                         label=f"{label} · {end_k} К")
            elapsed.scatter(cold_temp[-1], minutes[-1], color=color, s=23, zorder=4)

    baseline = traces["baseline"]
    for key, color, linestyle, label in (
        ("stage2_cooling_w", "#315c88", "-", "Отвод головки"),
        ("fixture_contact_w", "#73517e", "-", "Насадка → stage2"),
        ("heater_w", "#087d70", "--", "Нагрев насадки"),
        ("stage2_radiation_w", "#ad6e32", ":", "Излучение на stage2"),
    ):
        balance.plot(baseline["stage2_k"], baseline[key], color=color,
                     linestyle=linestyle, label=label)

    heater.axhline(HEATER_MAX_W, color="#5c666c", linestyle=":", linewidth=.9,
                   label=f"Предел сценария · {HEATER_MAX_W:g} Вт")
    net.axhline(0, color="#5c666c", linewidth=.8)
    for ax in (net, elapsed):
        ax.axvline(6, color="#5c666c", linestyle=":", linewidth=.9, alpha=.55)

    heater.set(title="Нагрев насадки · запрос совпадает с подачей" if same_power
               else "Нагрев насадки · запрос и подача",
               ylabel="Мощность, Вт")
    balance.set(title="Тепловые потоки · исходный мост 6 мВт/К", ylabel="Мощность, Вт")
    net.set(title="Отвод из теплового запаса stage2", ylabel="Отвод − стык − излучение, Вт")
    elapsed.set(title="Прохождение холодного участка", ylabel="Минуты после 50 К")
    for ax in (heater, balance):
        temperature_axis(ax, (300, 200, 100, 50, 20, 10, 6, 4.2), (300, 4.2))
    temperature_axis(net, (30, 20, 15, 10, 8, 7, 6, 5, 4.2), (COLD_PLOT_UPPER_K, 4.2))
    temperature_axis(elapsed, (50, 30, 20, 15, 10, 8, 7, 6, 5, 4.2), (50, 4.2))
    heater.legend(title="Проводимость при 300 К", frameon=False, fontsize=8, ncols=2)
    balance.legend(frameon=False, fontsize=8)
    net.legend(frameon=False, fontsize=8)
    if elapsed.get_legend_handles_labels()[0]:
        elapsed.legend(title="Мост · последняя температура", frameon=False, fontsize=8)
    style_axes(axes.flat)
    finish_figure(fig, output, "bridge-temperature.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)


if __name__ == "__main__":
    main()
