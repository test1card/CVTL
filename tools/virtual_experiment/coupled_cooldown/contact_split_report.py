"""Verify sealed estimates, then compare contact contributions and heavy VTN runs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from contact_report import read_sealed_estimates, style_axes
from report import compare_windows, exact_indices, finish_figure, first_cooling_crossing, read_trace


MASSES = ("5", "50", "100")
LEVELS_K = (50, 20, 10, 6)
COLORS = {"5": "#52677d", "50": "#087d70", "100": "#a64b37"}
WINDOW_FIELDS = ("begin_s", "end_s", "stage1_k", "stage2_k", "nominal_w")


def archived_band_difference(archive, current):
    """Require that the new decomposition reproduces the archived band at each window."""
    archived = np.asarray([
        [row[key] for key in ("begin_s", "end_s", "cooling_w", "lower_w", "upper_w")]
        for row in archive["absolute"]["loaded"]
    ])
    rebuilt = np.asarray([
        [row[key] for key in ("begin_s", "end_s", "nominal_w", "lower_w", "upper_w")]
        for row in current
    ])
    np.testing.assert_allclose(archived, rebuilt, atol=1e-10, rtol=0)
    return float(np.max(np.abs(archived[:, 2:] - rebuilt[:, 2:])))


def evaluate_windows(trace, rows):
    windows = np.asarray([[row[field] for field in WINDOW_FIELDS] for row in rows])
    metrics, (time, truth, _, residual) = compare_windows(trace, windows)
    series = {
        key: np.asarray([row[key] for row in rows], dtype=float)
        for key in (
            "lower_w", "upper_w", "enthalpy_shift_w", "radiation_span_w",
            "contact_stage2_only_span_w", "contact_combined_span_w",
            "contact_flux_w", "contact_resistance_k_w",
        )
    }
    series["width_w"] = series["upper_w"] - series["lower_w"]
    np.testing.assert_allclose(series["width_w"],
                               abs(series["enthalpy_shift_w"]) + series["radiation_span_w"],
                               atol=1e-10, rtol=0)
    metrics.update(
        scenario_width_max_w=float(series["width_w"].max()),
        scenario_width_median_w=float(np.median(series["width_w"])),
    )
    series.update(time_min=time / 60, truth_w=truth, residual_w=residual,
                  begin_s=windows[:, 0], end_s=windows[:, 1])
    return metrics, series


def one_run_contact(trace, series):
    time = trace["time_s"]
    starts = exact_indices(time, series["begin_s"])
    stops = exact_indices(time, series["end_s"])
    q_truth, r_truth = [], []
    for first, last in zip(starts, stops, strict=True):
        window = slice(first, last + 1)
        t = time[window]
        energy = np.trapezoid(trace["fixture_contact_w"][window], t)
        temperature_difference = trace["fixture_k"][window] - trace["stage2_k"][window]
        q_truth.append(energy / (t[-1] - t[0]))
        r_truth.append(np.trapezoid(temperature_difference, t) / energy if energy > 0 else np.nan)

    q_truth, r_truth = np.array(q_truth), np.array(r_truth)
    qualified = np.isfinite(series["contact_resistance_k_w"])
    if not qualified.any() or not np.isfinite(r_truth[qualified]).all():
        raise ValueError("Нет сопоставимых положительных окон КТС")
    flux_error = series["contact_flux_w"] - q_truth
    resistance_error = series["contact_resistance_k_w"][qualified] - r_truth[qualified]
    last = np.flatnonzero(qualified)[-1]
    return {
        "flux_rmse_w": float(np.sqrt(np.mean(flux_error**2))),
        "flux_max_abs_w": float(np.max(abs(flux_error))),
        "qualified_windows": int(qualified.sum()),
        "resistance_rmse_k_w": float(np.sqrt(np.mean(resistance_error**2))),
        "resistance_max_abs_k_w": float(np.max(abs(resistance_error))),
        "last_qualified_end_s": float(series["end_s"][last]),
        "last_flux_w": float(series["contact_flux_w"][last]),
        "last_truth_flux_w": float(q_truth[last]),
        "last_resistance_k_w": float(series["contact_resistance_k_w"][last]),
        "last_truth_resistance_k_w": float(r_truth[last]),
    }, q_truth, np.where(qualified, r_truth, np.nan)


def scenario_contact_spread(traces, nominal_windows):
    """Windowed truth spread along separate trajectories at common clock times."""
    begin, end = nominal_windows["begin_s"], nominal_windows["end_s"]
    common_until = min(trace["time_s"][-1] for trace in traces)
    common = end <= common_until + 1e-8
    begin, end = begin[common], end[common]
    if not len(begin):
        raise ValueError("Нет общих окон для сценариев КТС")
    powers = []
    for trace in traces:
        a = exact_indices(trace["time_s"], begin)
        b = exact_indices(trace["time_s"], end)
        energy = trace["cooling_energy_j"]
        powers.append((energy[b] - energy[a]) / (end - begin))
    return (begin + end) / 120, np.ptp(powers, axis=0)


def plot_contributions(output, series, widest):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True, layout="constrained")
    enthalpy, radiation, contact, error = axes.flat
    fig.suptitle("ВТН 5 кг · откуда берётся ширина сценарной полосы", fontsize=17, weight="bold")
    time = series["time_min"]
    enthalpy.plot(time, series["width_w"], color="#223d51", linewidth=2, label="Полная ширина")
    enthalpy.plot(time, abs(series["enthalpy_shift_w"]), color="#b27134", linestyle="--",
                  label="Замена модели энтальпии")
    radiation.plot(time, series["radiation_span_w"], color="#087d70")
    contact.plot(time, series["contact_stage2_only_span_w"], color="#635486",
                 label="Баланс только stage2")
    contact.plot(time, series["contact_combined_span_w"], color="#087d70", linestyle="--",
                 label="stage2 вместе с насадкой")
    error.plot(time, 1000 * series["residual_w"], color="#52677d", linewidth=.95)
    error.axhline(0, color="#697879", linewidth=.85)
    enthalpy.set(title="Энтальпия и вся огибающая", ylabel="Размах, Вт")
    radiation.set(title="Излучение на stage2 · от нуля до 2× номинала", ylabel="Размах, Вт")
    contact.set(title="КТС при фиксированных температурах", ylabel="Размах, Вт",
                xlabel="Время, мин")
    error.set(title="Номинальный остаток относительно эталона", ylabel="Ошибка, мВт",
              xlabel="Время, мин")
    for ax in axes.flat:
        ax.axvline(time[widest], color="#b27134", alpha=.55, linestyle=":", linewidth=1.1)
    for ax in (enthalpy, contact):
        ax.legend(frameon=False, fontsize=8)
    style_axes(axes.flat)
    finish_figure(fig, output, "uncertainty-contributions.png")


def plot_contact(output, series, q_truth, r_truth):
    fig, (flux, resistance) = plt.subplots(2, 1, figsize=(11.3, 7.3), sharex=True,
                                           layout="constrained")
    fig.suptitle("Контакт из одного нагруженного прогона · ВТН 5 кг",
                 fontsize=17, weight="bold")
    time = series["time_min"]
    for ax, truth, recovered in (
        (flux, q_truth, series["contact_flux_w"]),
        (resistance, r_truth, series["contact_resistance_k_w"]),
    ):
        ax.plot(time, truth, color="#233c52", linewidth=2, label="Эталон")
        ax.plot(time, recovered, color="#b27134", linestyle="--", linewidth=1.15,
                label="Оценка по балансу насадки")
        ax.legend(frameon=False, fontsize=9)
    flux.set(title="Средний поток насадка → stage2", ylabel="Поток, Вт")
    resistance.set(title="Эффективное КТС · окна с разрешённым перепадом и потоком",
                   ylabel="КТС, К/Вт", xlabel="Время, мин")
    style_axes((flux, resistance))
    finish_figure(fig, output, "one-run-contact.png")


def plot_heavy(output, traces, metrics, spreads):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10.3), layout="constrained")
    cold, power, crossing, body, accuracy, contact = axes.flat
    fig.suptitle("ВТН 5, 50 и 100 кг · эффект массы при том же виртуальном мосте",
                 fontsize=17, weight="bold")
    reference = traces["5"]
    for mass in MASSES:
        trace = traces[mass]
        time = trace["time_s"]
        common = time <= reference["time_s"][-1] + 1e-8
        base_heater = np.interp(time[common], reference["time_s"], reference["heater_w"])
        label, color = f"{mass} кг", COLORS[mass]
        cold.plot(time / 60, trace["stage2_k"], color=color, label=label)
        power.plot(time[common] / 60, 1000 * (trace["heater_w"][common] - base_heater),
                   color=color, label=label)
        body.plot(time / 60, trace["vtn_k"], color=color, label=label)
        if mass in spreads:
            contact.plot(*spreads[mass], color=color, label=label)
    for mass in ("50", "100"):
        delays = metrics[mass]["crossing_delay_vs_5kg_s"]
        crossing.plot(range(len(LEVELS_K)), [delays[str(level)] for level in LEVELS_K],
                      "o-", color=COLORS[mass], label=f"{mass} кг")
    x = np.arange(len(MASSES))
    accuracy.plot(x, [metrics[m]["rmse_w"] for m in MASSES], "o-", color="#087d70",
                  label="Номинальный RMSE")
    accuracy.plot(x, [metrics[m]["scenario_width_max_w"] for m in MASSES], "s--",
                  color="#b27134", label="Максимальная ширина полосы")
    cold.set(title="Температура stage2 · номинальный КТС", ylabel="T₂, К", yscale="log",
             xlabel="Время, мин")
    power.set(title="Фактический нагрев относительно 5 кг", ylabel="Разность, мВт",
              xlabel="Время, мин")
    crossing.set(title="Запаздывание температурных отметок относительно 5 кг",
                 ylabel="Разность времени, с", xlabel="Отметка T₂, К")
    crossing.set_xticks(range(len(LEVELS_K)), [str(level) for level in LEVELS_K])
    body.set(title="Температура виртуального тела", ylabel="Tᵥ, К", xlabel="Время, мин")
    accuracy.set(title="Номинальная ошибка и сценарная ширина", ylabel="Мощность, Вт",
                 yscale="log", xlabel="Виртуальная масса")
    accuracy.set_xticks(x, [f"{mass} кг" for mass in MASSES])
    contact.set(title="Размах истинного отвода по траекториям КТС", ylabel="Размах, Вт",
                xlabel="Общее время, мин")
    for ax in axes.flat:
        ax.legend(frameon=False, fontsize=8)
    style_axes(axes.flat)
    finish_figure(fig, output, "heavy-vtn-comparison.png")


def report(base, heavy, sealed, output):
    archived, archive_digest = read_sealed_estimates(base / "estimate")
    sealed_inputs = {mass: read_sealed_estimates(sealed / mass) for mass in MASSES}
    windows = {mass: sealed_inputs[mass][0]["windows"] for mass in MASSES}
    difference = archived_band_difference(archived, windows["5"])

    # All sealed files have been verified before any truth is opened.
    traces = {"5": read_trace(base / "run/private/loaded.csv")}
    traces.update({mass: read_trace(heavy / mass / "private/loaded.csv") for mass in MASSES[1:]})
    base_study = json.loads((base / "run/private/study.json").read_text())
    heavy_study = json.loads((heavy / "summary.json").read_text())
    mass_rows = {
        str(int(row["mass_kg"])): row for row in [
            *base_study["mass_summary"], *heavy_study["mass_summary"],
        ] if row["mass_kg"] is not None
    }
    metrics, series, spreads = {}, {}, {}
    for mass in MASSES:
        trace = traces[mass]
        metrics[mass], series[mass] = evaluate_windows(trace, windows[mass])
        crossings = {}
        for level in LEVELS_K:
            crossing = first_cooling_crossing(trace, level, ("time_s",))
            crossings[str(level)] = crossing["time_s"] if crossing else None
        reference_crossings = crossings if mass == "5" else metrics["5"]["crossings_s"]
        delays = {
            level: time - reference_crossings[level]
            if time is not None and reference_crossings[level] is not None else None
            for level, time in crossings.items()
        }
        metrics[mass].update(
            crossings_s=crossings,
            crossing_delay_vs_5kg_s=delays,
            final_stage2_k=float(trace["stage2_k"][-1]),
            nominal_body_drift_k=float(trace["vtn_k"][0] - trace["vtn_k"][-1]),
            max_body_drift_k=mass_rows[mass]["max_drift_k"],
            worst_isothermal_bias_fraction=mass_rows[mass]["worst_isothermal_bias_fraction"],
            max_contact_spread_heater_w=mass_rows[mass]["max_contact_spread_heater_w"],
            peak_heater_w=float(np.max(trace["heater_w"])),
            heater_energy_j=float(trace["heater_energy_j"][-1]),
            integration=base_study["integration"]["loaded"] if mass == "5"
            else heavy_study["integration"][mass],
        )
        if mass != "5":
            others = [read_trace(heavy / mass / "private" / f"contact-{contact}.csv")
                      for contact in ("2.25", "3.75")]
            spreads[mass] = scenario_contact_spread([trace, *others], series[mass])
            metrics[mass]["dynamic_contact_cooling_spread_max_w"] = float(spreads[mass][1].max())
    main = series["5"]
    widest = int(np.argmax(main["width_w"]))
    contact_peak = int(np.argmax(main["contact_stage2_only_span_w"]))
    contact, q_truth, r_truth = one_run_contact(traces["5"], main)
    contact.update(
        widest_window_flux_w=float(main["contact_flux_w"][widest]),
        widest_window_truth_flux_w=float(q_truth[widest]),
        widest_window_resistance_k_w=windows["5"][widest]["contact_resistance_k_w"],
        widest_window_truth_resistance_k_w=(
            float(r_truth[widest]) if np.isfinite(r_truth[widest]) else None
        ),
    )
    summary = {
        "archived_sha256": archive_digest,
        "estimate_sha256": {mass: sealed_inputs[mass][1] for mass in MASSES},
        "archived_band_max_difference_w": difference,
        "widest_5kg_window": {
            **windows["5"][widest],
            "width_w": float(main["width_w"][widest]),
            "truth_w": float(main["truth_w"][widest]),
            "nominal_error_w": float(main["residual_w"][widest]),
        },
        "peak_stage2_only_contact_window": windows["5"][contact_peak],
        "one_run_contact": contact,
        "masses": metrics,
    }
    output.mkdir()
    plot_contributions(output, main, widest)
    plot_contact(output, main, q_truth, r_truth)
    plot_heavy(output, traces, metrics, spreads)
    with (output / "comparison.json").open("x") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "heavy", "sealed", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report(args.base, args.heavy, args.sealed, args.output)


if __name__ == "__main__":
    main()
