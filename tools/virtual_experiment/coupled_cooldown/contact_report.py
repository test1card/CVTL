"""Compare sealed contact-study estimates with synthetic truth and plot the results."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from estimate import WINDOW_S
from report import compare_windows, finish_figure, read_trace


CASES = ("loaded", "passive")
COLORS = {"loaded": "#186b67", "passive": "#365c96"}
LABELS = {"loaded": "С ВТН", "passive": "Без нагрева"}
WINDOW_FIELDS = ("begin_s", "end_s", "stage1_k", "stage2_k", "cooling_w")
BAND_LABEL = "Сценарии энтальпии и излучения"


def read_sealed_estimates(folder):
    data = (folder / "estimates.json").read_bytes()
    digest = sha256(data).hexdigest()
    if digest != (folder / "estimates.sha256").read_text(encoding="utf-8").strip():
        raise ValueError("Оценки изменились после фиксации SHA-256")
    return json.loads(data), digest


def evaluate_absolute(traces, estimates):
    metrics, series = {}, {}
    for case in CASES:
        rows = estimates[case]
        windows = np.array([[row[field] for field in WINDOW_FIELDS] for row in rows],
                           dtype=float).reshape(-1, len(WINDOW_FIELDS))
        metrics[case], curves = compare_windows(traces[case], windows)
        if not len(windows):
            raise ValueError(f"Нет полных окон для сценария {case}")
        time, truth, estimate, error = curves
        series[case] = {
            "time_min": time / 60, "stage2_k": windows[:, 3],
            "truth_w": truth, "estimate_w": estimate, "error_w": error,
        }
        if case == "loaded":
            bounds = np.array([[row["lower_w"], row["upper_w"]] for row in rows])
            lower, upper = bounds.T
            if (not np.isfinite(bounds).all() or np.any(lower > estimate + 1e-9)
                    or np.any(upper < estimate - 1e-9)):
                raise ValueError("Сценарные границы не охватывают номинальную оценку")
            series[case].update(lower_w=lower, upper_w=upper)
            metrics[case]["scenario_width_median_w"] = float(np.median(upper - lower))
            metrics[case]["scenario_width_max_w"] = float(np.max(upper - lower))
            metrics[case]["scenario_windows_containing_truth"] = int(
                np.count_nonzero((lower <= truth) & (truth <= upper))
            )
    return metrics, series


def truth_at_observed_window(trace, interval):
    begin, end = interval["begin_s"], interval["end_s"]
    time = trace["time_s"]
    if not time[0] <= begin < end <= time[-1]:
        raise ValueError("Парное окно выходит за границы эталонной записи")
    energy_begin, energy_end = np.interp((begin, end), time, trace["cooling_energy_j"])
    energy = float(energy_end - energy_begin)
    return {
        **interval, "duration_s": end - begin, "truth_energy_j": energy,
        "truth_average_cooling_w": energy / (end - begin),
    }


def evaluate_pairs(traces, pairs):
    compared = []
    for row in pairs:
        if row["status"] == "not_reached":
            compared.append(row)
            continue
        if row["status"] != "matched":
            raise ValueError(f"Неизвестное состояние парного окна {row['status']}")
        loaded = truth_at_observed_window(traces["loaded"], row["loaded"])
        passive = truth_at_observed_window(traces["passive"], row["passive"])
        truth_difference = loaded["truth_energy_j"] - passive["truth_energy_j"]
        compared.append({
            **row, "loaded": loaded, "passive": passive,
            "truth_difference_energy_j": truth_difference,
            "difference_error_j": row["difference_energy_j"] - truth_difference,
            "difference_duration_s": loaded["duration_s"] - passive["duration_s"],
            "difference_average_stage1_k": loaded["average_stage1_k"] - passive["average_stage1_k"],
            "difference_truth_average_cooling_w": (
                loaded["truth_average_cooling_w"] - passive["truth_average_cooling_w"]
            ),
        })
    return compared


def style_axes(axes):
    for ax in axes:
        ax.grid(alpha=.19)
        ax.spines[["top", "right"]].set_visible(False)


def plot_trajectories(output, traces, mass):
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.8), sharex=True, layout="constrained")
    first, cold, body, heat, rad1, rad2 = axes.flat
    fig.suptitle(f"Захолаживание от 300 К · ВТН {mass:g} кг и пассивный прогон",
                 fontsize=18, weight="bold")
    for case, trace in traces.items():
        time = trace["time_s"] / 60
        color, label = COLORS[case], LABELS[case]
        first.plot(time, trace["stage1_k"], color=color, label=label)
        cold.plot(time, trace["stage2_k"], color=color, label=f"stage2 · {label}")
        cold.plot(time, trace["fixture_k"], color=color, linestyle="--",
                  label=f"насадка · {label}")
        rad1.plot(time, trace["stage1_radiation_w"], color=color, label=label)
        rad2.plot(time, trace["stage2_radiation_w"], color=color, label=label)
    loaded = traces["loaded"]
    time = loaded["time_s"] / 60
    body.plot(time, loaded["vtn_k"], color=COLORS["loaded"])
    heat.plot(time, loaded["heater_w"], color=COLORS["loaded"], linewidth=2.2,
              label="Фактически подано")
    heat.plot(time, loaded["requested_heat_w"], color="#bd7739", linestyle="--",
              label="Запрос ВТН")
    heat.plot(time, loaded["fixture_contact_w"], color="#635486", alpha=.85,
              label="Насадка → stage2")
    first.set(title="Первая ступень", ylabel="T₁, К")
    cold.set(title="Вторая ступень и насадка", ylabel="Температура, К", yscale="log")
    body.set(title="Виртуальное тело", ylabel="Tᵥ, К")
    body.ticklabel_format(axis="y", style="plain", useOffset=False)
    heat.set(title="Нагрев и контактный поток · с ВТН", ylabel="Мощность, Вт")
    rad1.set(title="Добавочное излучение на stage1", ylabel="Мощность, Вт", xlabel="Время, мин")
    rad2.set(title="Добавочное излучение на stage2", ylabel="Мощность, Вт", xlabel="Время, мин")
    for ax in (first, cold):
        ax.legend(frameon=False, fontsize=8, ncols=2)
    heat.legend(loc="upper right", frameon=False, fontsize=8)
    style_axes(axes.flat)
    finish_figure(fig, output, "contact-mass-trajectories.png")


def plot_recovery(output, series, mass):
    fig, axes = plt.subplot_mosaic(
        [["time", "temperature"], ["error", "error"]],
        figsize=(12, 7.4), height_ratios=(2.2, 1), layout="constrained",
    )
    fig.suptitle(f"Отвод stage2 · оценка из окон по {WINDOW_S:g} с · ВТН {mass:g} кг",
                 fontsize=18, weight="bold")
    for ax, coordinate in ((axes["time"], "time_min"), (axes["temperature"], "stage2_k")):
        for case, values in series.items():
            color, label = COLORS[case], LABELS[case]
            x = values[coordinate]
            if case == "loaded":
                ax.fill_between(x, values["lower_w"], values["upper_w"], color="#6db89d",
                                alpha=.27, label=BAND_LABEL)
            ax.plot(x, values["truth_w"], color=color, linewidth=2.3,
                    label=f"{label} · эталон")
            ax.plot(x, values["estimate_w"], color="#17292b" if case == "loaded" else color,
                    linewidth=.9, linestyle="--", label=f"{label} · оценка")
    axes["time"].set(title="Вдоль времени захолаживания", xlabel="Время, мин", ylabel="Q₂, Вт")
    axes["time"].legend(loc="lower left", frameon=False, fontsize=8)
    axes["temperature"].set(
        title="Вдоль T₂ каждой траектории · T₁ меняется", xlabel="T₂, К", ylabel="Q₂, Вт",
        xscale="log",
    )
    axes["temperature"].invert_xaxis()
    residual = axes["error"]
    for case, values in series.items():
        residual.plot(values["time_min"], values["error_w"] * 1000,
                      color=COLORS[case], alpha=.83, label=LABELS[case])
    residual.axhline(0, color="#697879", linewidth=.85)
    residual.set(title="Ошибка номинальной оконной оценки", xlabel="Время, мин",
                 ylabel="Оценка − эталон, мВт")
    residual.legend(frameon=False, fontsize=8, ncols=2)
    style_axes(axes.values())
    finish_figure(fig, output, "contact-mass-recovery.png")


def plot_pairs(output, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    fig.suptitle("Парное сравнение на одинаковых границах T₂", fontsize=18, weight="bold")
    energy, error, power, state = axes.flat
    x = np.arange(len(pairs))
    labels = [f"{row['upper_k']:g} → {row['lower_k']:g}" for row in pairs]

    def values(field):
        return [row[field] if row["status"] == "matched" else np.nan for row in pairs]

    energy.plot(x, np.array(values("truth_difference_energy_j")) / 1000, "o-",
                color="#183d47", label="Эталон")
    energy.plot(x, np.array(values("difference_energy_j")) / 1000, "x--",
                color="#b27134", label="Парный баланс")
    error.bar(x, values("difference_error_j"), width=.56, color="#b27134", alpha=.85)
    for case in CASES:
        power.plot(x, [row[case]["truth_average_cooling_w"]
                       if row["status"] == "matched" else np.nan for row in pairs], "o-",
                   color=COLORS[case], label=LABELS[case])
    state.bar(x, values("difference_average_stage1_k"), width=.52, color="#635486", alpha=.79)
    for i, row in enumerate(pairs):
        if row["status"] == "matched":
            offset = 5 if row["difference_average_stage1_k"] >= 0 else -5
            state.annotate(f"Δt {row['difference_duration_s']:+.1f} с",
                           (i, row["difference_average_stage1_k"]),
                           xytext=(0, offset), textcoords="offset points", ha="center",
                           va="bottom" if offset > 0 else "top", fontsize=8)
        else:
            energy.annotate("Не достигнуто", (i, .06), xycoords=("data", "axes fraction"),
                            ha="center", fontsize=8)
    energy.set(title="Нагруженный минус пассивный", ylabel="Разность отведённых энергий, кДж")
    error.set(title="Ошибка парной оценки", ylabel="Оценка − эталон, Дж")
    power.set(title="Средний отвод каждого прогона по эталону", ylabel="Q₂, Вт",
              xlabel="Границы T₂, К")
    state.set(title="Различие средних T₁ и длительностей", ylabel="T₁ с ВТН − T₁ без нагрева, К",
              xlabel="Границы T₂, К")
    state.margins(y=.18)
    for ax in (energy, power):
        ax.legend(frameon=False, fontsize=8, ncols=2)
    for ax in axes.flat:
        ax.set_xticks(x, labels)
    style_axes(axes.flat)
    finish_figure(fig, output, "contact-mass-paired.png")


def plot_mass_sweep(output, masses, chosen_mass):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharex=True, layout="constrained")
    fig.suptitle("Чувствительность к массе ВТН и КТС", fontsize=18, weight="bold")
    bias, drift, heat, fixture = axes.flat
    x = np.arange(len(masses))
    labels = [f"{row['mass_kg']:g}" if row["mass_kg"] is not None else "∞" for row in masses]

    def values(field):
        return np.asarray([row[field] for row in masses], dtype=float)

    bias.plot(x, values("worst_isothermal_bias_fraction") * 100, "o-", color="#186b67")
    bias.axhline(1, color="#b27134", linestyle="--", label="Сценарный порог 1%")
    bias.legend(frameon=False, fontsize=8)
    drift.plot(x, values("max_drift_k"), "o-", color="#186b67")
    for ax, field, units in ((heat, "heater_w", 1000), (fixture, "fixture_k", 1)):
        ax.plot(x, values(f"max_contact_spread_{field}") * units, "o-",
                color="#635486", label="Максимум по общему времени")
        ax.plot(x, values(f"final_contact_spread_{field}") * units, "s--",
                color="#b27134", label="В конце общего времени")
        ax.legend(frameon=False, fontsize=8)
    bias.set(title="Отклонение запроса от ВТН при постоянной Tᵥ = 300 К\n"
                   "На участке T₂ ≤ 50 К", ylabel="Максимум, %")
    drift.set(title="Остывание виртуального тела", ylabel="Максимальный дрейф, К")
    heat.set(title="Изменение мощности при разбросе КТС", ylabel="Размах, мВт",
             xlabel="Проверенная масса, кг")
    fixture.set(title="Изменение T насадки при разбросе КТС", ylabel="Размах, К",
                xlabel="Проверенная масса, кг")
    for ax in axes.flat:
        ax.set_xticks(x, labels)
        if chosen_mass is not None:
            selected = next(i for i, row in enumerate(masses) if row["mass_kg"] == chosen_mass)
            ax.axvline(selected, color="#186b67", alpha=.3, linewidth=1, zorder=0)
    style_axes(axes.flat)
    finish_figure(fig, output, "contact-mass-sweep.png")


def report(run, estimator_output, output):
    estimates, digest = read_sealed_estimates(estimator_output)
    traces = {case: read_trace(run / "private" / f"{case}.csv") for case in CASES}
    study = json.loads((run / "private" / "study.json").read_text(encoding="utf-8"))
    metrics, series = evaluate_absolute(traces, estimates["absolute"])
    pairs = evaluate_pairs(traces, estimates["paired"])
    result = {
        "estimates_sha256": digest, "window_s": WINDOW_S,
        "scenario_band": (
            "Четыре угла: амплитуда добавочной энтальпии от нуля до поправки по Chao, "
            "лучистая площадь stage2 от нуля до удвоенной номинальной. "
            "Наблюдения фиксированы."
        ),
        "cases": metrics, "paired": pairs, "study": study,
    }
    output.mkdir(parents=True)
    mass = study["chosen_mass_kg"]
    representative = mass if mass is not None else 10
    plot_trajectories(output, traces, representative)
    plot_recovery(output, series, representative)
    plot_pairs(output, pairs)
    plot_mass_sweep(output, study["mass_summary"], mass)
    with (output / "comparison.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("estimator_output", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.run, args.estimator_output, args.output)


if __name__ == "__main__":
    main()
