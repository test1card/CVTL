"""Compare sealed cold-side estimates to the synthetic truth and plot cooldowns."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from estimate import WINDOW_S
from model import CONTACT_REFERENCE_RESISTANCE_K_W, Copper
from wirths import CoupledMap, OutsideMap


CHAO = Path(__file__).resolve().parents[1] / "blind_heat_step/kde420_reference.csv"
CATALOG = Path(__file__).resolve().parents[3] / "data/materials/nist.csv"
COLORS = {"reference": "#31558c", "vtn": "#087d73", "vtn-radiation": "#a74631"}
LABELS = {
    "reference": "Без ВТН",
    "vtn": "ВТН 10 кг",
    "vtn-radiation": "ВТН и добавочное излучение на stage1",
}
MATCH_T2_K = (100, 50, 20)
ALIGN_T2_K = 257.49
THERMOMETER_RESOLUTION_K = .001


def read_estimates(folder):
    data = (folder / "estimates.csv").read_bytes()
    digest = sha256(data).hexdigest()
    if digest != (folder / "estimates.sha256").read_text().strip():
        raise ValueError("Оценка изменилась после фиксации SHA-256")
    reader = csv.DictReader(StringIO(data.decode("utf-8")))
    fields = ("case", "begin_s", "end_s", "stage1_k", "stage2_k", "cooling_w")
    if tuple(reader.fieldnames or ()) != fields:
        raise ValueError("Неожиданный формат оценки")
    grouped = {case: [] for case in COLORS}
    for row in reader:
        grouped[row["case"]].append(tuple(float(row[field]) for field in fields[1:]))
    return {case: np.asarray(values).reshape(-1, 5) for case, values in grouped.items()}, digest


def read_trace(path):
    rows = np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf-8")
    return np.atleast_1d(rows)


def exact_indices(times, queries):
    """Compare only windows whose endpoints exist on the truth grid."""
    index = np.searchsorted(times, queries - 1e-8)
    if np.any(index >= len(times)) or np.any(np.abs(times[index] - queries) > 1e-8):
        raise ValueError("Граница окна отсутствует в эталонной записи")
    return index


def compare_windows(trace, estimates):
    starts, ends, _, _, recovered = estimates.T
    truth_time = trace["time_s"]
    full_windows = int((truth_time[-1] - truth_time[0] + 1e-8) // WINDOW_S)
    window_starts = truth_time[0] + np.arange(full_windows)*WINDOW_S
    if (not np.all(np.isfinite(estimates)) or len(starts) != full_windows
            or not np.allclose(starts, window_starts, rtol=0, atol=1e-8)
            or not np.allclose(ends-starts, WINDOW_S, rtol=0, atol=1e-8)):
        raise ValueError("Оценки не покрывают полные неперекрывающиеся окна")
    a, b = exact_indices(truth_time, starts), exact_indices(truth_time, ends)
    energy = trace["cooling_energy_j"]
    expected = (energy[b] - energy[a]) / (ends - starts)
    errors = recovered - expected
    within = np.abs(errors) <= np.maximum(.10, .01*np.abs(expected))
    metrics = {
        "windows": len(errors),
        "windows_within_limit": int(np.sum(within)),
        "mean_signed_w": float(np.mean(errors)) if len(errors) else None,
        "rmse_w": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        "max_abs_w": float(np.max(np.abs(errors))) if len(errors) else None,
        "covered_duration_s": float(np.sum(ends - starts)),
        "uncovered_duration_s": max(0., float(truth_time[-1] - truth_time[0] - np.sum(ends-starts))),
    }
    return metrics, ((starts+ends)/2, expected, recovered, errors)


def contact_band(observations, copper):
    normalization = np.array([2.25, 3.75])
    nominal = np.array([copper.contact(cold, fixture)[1] for cold, fixture in
                        zip(observations["stage2_k"], observations["fixture_k"], strict=True)])
    resistance = nominal[:, None] * normalization / CONTACT_REFERENCE_RESISTANCE_K_W
    flow = (observations["fixture_k"]-observations["stage2_k"])[:, None] / resistance
    return {
        "basis": "Фиксированные наблюдаемые температуры. Новых тепловых траекторий нет.",
        "reference_resistance_k_w": normalization.tolist(),
        "full_resistance_range_k_w": [float(resistance.min()), float(resistance.max())],
        "final_resistance_range_k_w": resistance[-1].tolist(),
        "full_contact_flow_range_w": [float(flow.min()), float(flow.max())],
        "final_contact_flow_range_w": sorted(flow[-1].tolist()),
    }


def first_cooling_crossing(trace, target, fields):
    cold = trace["stage2_k"]
    indices = np.flatnonzero((cold[:-1] > target) & (cold[1:] <= target))
    if not len(indices):
        return None
    i = indices[0]
    weight = (target - cold[i]) / (cold[i+1] - cold[i])
    return {
        field: float(trace[field][i] + weight*(trace[field][i+1] - trace[field][i]))
        for field in fields
    }


def chao_alignment(reference, chao):
    anchor = first_cooling_crossing(reference, ALIGN_T2_K, ("time_s",))
    # Match the time of one reference milestone. Chao is excluded from the estimator.
    chao_anchor = int(np.argmin(np.abs(chao["stage2_k"] - ALIGN_T2_K)))
    if abs(chao["stage2_k"][chao_anchor] - ALIGN_T2_K) > 1e-6:
        raise ValueError("В источнике Chao отсутствует температурная опора")
    anchor_time = float(chao["time_h"][chao_anchor]*3600)
    shift = None if anchor is None else anchor["time_s"] - anchor_time
    points = []
    for row in chao:
        time = float(row["time_h"]*3600)
        if 1200-0.002 <= time <= 2100+0.002:
            continue
        match = first_cooling_crossing(reference, row["stage2_k"], ("time_s", "stage1_k"))
        if match is None:
            continue
        points.append({
            "chao_time_s": time,
            "stage2_k": float(row["stage2_k"]),
            "chao_stage1_k": float(row["stage1_k"]),
            "simulated_stage1_k": match["stage1_k"],
            "stage1_error_k": match["stage1_k"] - float(row["stage1_k"]),
            "time_error_s": (
                None if shift is None or time < anchor_time else match["time_s"] - (time+shift)
            ),
        })
    errors = [row["stage1_error_k"] for row in points]
    timing = [row["time_error_s"] for row in points if row["time_error_s"] is not None]
    return {
        "anchor_stage2_k": ALIGN_T2_K,
        "chao_time_shift_s": shift,
        "matched_points_outside_calibration": len(points),
        "timed_points_after_alignment_outside_calibration": len(timing),
        "stage1_rmse_k": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "stage1_max_abs_k": float(np.max(np.abs(errors))) if errors else None,
        "time_rmse_s": float(np.sqrt(np.mean(np.square(timing)))) if timing else None,
        "time_max_abs_s": float(np.max(np.abs(timing))) if timing else None,
        "held_out_points": points,
    }


def warm_stage_effect(traces, cases):
    fields = ("time_s", "stage1_k", "stage2_cooling_w")
    maxima = [cases[case]["max_abs_w"] for case in ("vtn", "vtn-radiation")]
    error_bound = sum(maxima) if all(value is not None for value in maxima) else None
    effects = {}
    for target in MATCH_T2_K:
        base = first_cooling_crossing(traces["vtn"], target, fields)
        warm = first_cooling_crossing(traces["vtn-radiation"], target, fields)
        if base is None or warm is None:
            effects[str(target)] = {"vtn": base, "vtn_radiation": warm, "status": "not_reached"}
            continue
        delta_t1 = warm["stage1_k"] - base["stage1_k"]
        delta_power = warm["stage2_cooling_w"] - base["stage2_cooling_w"]
        effects[str(target)] = {
            "status": "matched",
            "vtn": base,
            "vtn_radiation": warm,
            "delta_stage1_k": delta_t1,
            "delta_stage2_cooling_w": delta_power,
            "stage1_difference_above_1mk": abs(delta_t1) > THERMOMETER_RESOLUTION_K,
            "cooling_difference_above_sum_of_window_errors": (
                None if error_bound is None else abs(delta_power) > error_bound
            ),
        }
    return {
        "sum_of_observed_max_window_errors_w": error_bound,
        "comparison_note": "Диагностика: мгновенная разность сопоставляется с суммой "
                           "максимумов ошибок окон. Это не оценка экспериментальной неопределённости.",
        "at_stage2_k": effects,
    }


def finish_figure(fig, folder, filename):
    with (folder / filename).open("xb") as file:
        fig.savefig(file, dpi=150, format="png")
    plt.close(fig)


def temperatures_plot(folder, traces, chao, alignment):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.7), layout="constrained")
    fig.suptitle("Захолаживание от 300 К и связь ступеней", fontsize=20, weight="bold")
    phase, slice_axis = axes[1]
    for case, trace in traces.items():
        color, label = COLORS[case], LABELS[case]
        for ax, field in zip(axes[0], ("stage1_k", "stage2_k")):
            ax.plot(trace["time_s"]/60, trace[field], color=color, label=label)
        phase.plot(trace["stage2_k"], trace["stage1_k"], color=color)
    shift = alignment["chao_time_shift_s"]
    if shift is not None:
        times = chao["time_h"]*60 + shift/60
        for ax, field in zip(axes[0], ("stage1_k", "stage2_k")):
            ax.plot(times, chao[field], color="#454545", linestyle="--", linewidth=1.15,
                    label="Chao, выравнивание по T₂ = 257,49 К")
            ax.axvspan(20+shift/60, 35+shift/60, color="#a6a6a6", alpha=.16,
                       label="Калибровочный участок Chao")
    phase.plot(chao["stage2_k"], chao["stage1_k"], color="#454545", linestyle="--", linewidth=1.15)
    axes[0, 0].set(title="Первая ступень", xlabel="Время, мин", ylabel="T₁, К")
    axes[0, 1].set(title="Вторая ступень", xlabel="Время, мин", ylabel="T₂, К")
    axes[0, 0].legend(loc="best", fontsize=8.3, frameon=False)
    phase.set(title="Траектории при одинаковой T₂", xlabel="T₂, К", ylabel="T₁, К")
    phase.invert_xaxis()
    table = CoupledMap()
    grid = np.arange(46., 301., .5)
    for target in MATCH_T2_K:
        values = np.full(grid.shape, np.nan)
        for i, temp in enumerate(grid):
            try:
                values[i] = table.power(temp, target)[1]
            except OutsideMap:
                pass
        slice_axis.plot(grid, values, label=f"T₂ = {target} К")
    slice_axis.set(title="Срезы карты Виртса в её области опоры",
                   xlabel="T₁, К", ylabel="Эквивалентный отвод B₂, Вт")
    slice_axis.legend(loc="best", fontsize=9, frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, folder, "coupled-temperatures.png")


def cooling_plot(folder, series):
    fig, (power, residual) = plt.subplots(
        2, 1, figsize=(11.5, 6.9), sharex=True, height_ratios=(2.25, 1),
        layout="constrained",
    )
    fig.suptitle("Восстановление отвода второй ступени", fontsize=20, weight="bold")
    for case, (time, truth, observed, error) in series.items():
        color, label = COLORS[case], LABELS[case]
        power.plot(time/60, truth, color=color, linewidth=2, label=label)
        power.plot(time/60, observed, color=color, linestyle="--", linewidth=.85)
        residual.plot(time/60, error*1000, color=color, linewidth=.9)
    power.set(title="Сплошная линия — эталон, штрихи — оконная оценка",
              ylabel="B₂, Вт")
    power.legend(loc="best", frameon=False)
    residual.axhline(0, color="#a2aab2", linewidth=.8)
    residual.set(xlabel="Время, мин", ylabel="Оценка − эталон, мВт")
    for ax in (power, residual):
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, folder, "recovered-cooling.png")


def report(folder):
    estimates, digest = read_estimates(folder)
    # Read protected truth only after verifying the seal.
    traces = {case: read_trace(folder/"private"/f"{case}.csv") for case in COLORS}
    source_summary = json.loads((folder/"private"/"run-summary.json").read_text())
    copper = Copper(CATALOG)
    cases, series = {}, {}
    for case, trace in traces.items():
        metrics, curves = compare_windows(trace, estimates[case])
        observed = read_trace(folder/"observations"/f"{case}.csv")
        metrics.update({
            "final_k": {field: float(trace[field][-1])
                        for field in ("stage1_k", "stage2_k", "fixture_k", "vtn_k")},
            "contact_resistance_range_k_w": [
                float(np.min(trace["contact_resistance_k_w"])),
                float(np.max(trace["contact_resistance_k_w"])),
            ],
            "contact_sensitivity": contact_band(observed, copper),
            "limited_samples": int(np.count_nonzero(trace["limited"])),
        })
        cases[case], series[case] = metrics, curves
    chao = read_trace(CHAO)
    alignment = chao_alignment(traces["reference"], chao)
    checks = {
        "window_accuracy": all(case["windows"] > 0 and
                               case["windows"] == case["windows_within_limit"]
                               for case in cases.values()),
        "integration_and_map": all(case["convergence"]["pass"] and case["map_forward_residual"]["pass"]
                                   for case in source_summary["cases"].values()),
    }
    result = {
        "status": "pass" if all(checks.values()) else "criteria_not_met",
        "checks": checks,
        "estimates_sha256": digest,
        "cases": cases,
        "chao_alignment": alignment,
        "warm_stage_effect": warm_stage_effect(traces, cases),
        "integration": source_summary,
    }
    with (folder/"comparison.json").open("x") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    temperatures_plot(folder, traces, chao, alignment)
    cooling_plot(folder, series)
    print(json.dumps({key: result[key] for key in ("status", "cases", "warm_stage_effect")},
                     indent=2, ensure_ascii=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    raise SystemExit(report(parser.parse_args().output))
