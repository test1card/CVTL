"""Compare offline cooldowns and separately sealed estimates on common windows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from estimate import WINDOW_S
from report import (
    CHAO,
    chao_alignment,
    compare_windows,
    exact_indices,
    finish_figure,
    first_cooling_crossing,
    plt,
    read_estimates,
    read_trace,
)


LOADED_CASE = "vtn-radiation"
MILESTONES_K = (100, 50, 20, 10, 4.2)
LOADED_SNAPSHOT_S = 40 * 60
MODELS = {
    "before": ("Исходная модель", "#285a96", "-"),
    "after": ("С добавочной энтальпией", "#087f68", "-"),
    "stage2_boost": ("Диагностика с +33% B₂ на холодном участке", "#a44a29", ":"),
    "chao": ("Chao, KDE420", "#484a50", "--"),
}


def reference_path(trace, summary):
    path = {field: trace[field] for field in ("time_s", "stage1_k", "stage2_k")}
    event = summary["stage2_target_event"]
    if event is not None:
        # This endpoint is localized by the integrator between output samples.
        path = {
            "time_s": np.append(path["time_s"], event["time_s"]),
            "stage1_k": np.append(path["stage1_k"], event["temperature_k"]["stage1"]),
            "stage2_k": np.append(path["stage2_k"], 4.2),
        }
    return path


def reference_metrics(path):
    crossings = {
        str(target): first_cooling_crossing(path, target, ("time_s", "stage1_k"))
        for target in MILESTONES_K
    }
    result = {"crossings": crossings}
    for start in (20, 10):
        a, b = crossings[str(start)], crossings["4.2"]
        result[f"{start}_to_4_2_s"] = None if a is None or b is None else b["time_s"] - a["time_s"]
    return result


def common_windows(before, after, estimates):
    common_end = min(before["time_s"][-1], after["time_s"][-1])
    metrics, curves = {}, {}
    limits = {}
    for label, trace in (("before", before), ("after", after), ("after_old_enthalpy", after)):
        values = estimates[label][LOADED_CASE]
        end = exact_indices(trace["time_s"], np.array([common_end]))[0]
        common = values[values[:, 1] <= common_end + 1e-8]
        limits[label] = common[:, :2]
        metrics[label], curves[label] = compare_windows(trace, values)
        if end != len(trace)-1:
            metrics[label], curves[label] = compare_windows(trace[:end+1], common)
    if (not len(limits["before"])
            or any(not np.array_equal(value, limits["before"]) for value in limits.values())):
        raise ValueError("Сравнение требует одинаковых полных окон")
    return float(common_end), metrics, curves


def loaded_temperatures(loaded, time_s):
    result = {}
    for name, trace in loaded.items():
        index = exact_indices(trace["time_s"], np.array([time_s]))[0]
        result[name] = {field: float(trace[field][index]) for field in ("stage1_k", "stage2_k")}
    return result


def decorate(axes):
    for ax in axes:
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)


def temperatures_plot(output, paths, loaded, shift, common_end, snapshot):
    fig, axes = plt.subplot_mosaic(
        [["reference1", "reference2", "phase"], ["loaded1", "loaded2", "phase"]],
        figsize=(15, 7.6), layout="constrained",
    )
    fig.suptitle("Захолаживание от 300 К и холодный участок", fontsize=20, weight="bold")
    phase = axes["phase"]
    phase_limits = []
    for name, path in paths.items():
        label, color, style = MODELS[name]
        time = path["time_s"] + (shift if name == "chao" else 0)
        for number in (1, 2):
            axes[f"reference{number}"].plot(
                time/60, path[f"stage{number}_k"], color=color, linestyle=style, label=label,
            )
        phase.plot(path["stage2_k"], path["stage1_k"], color=color, linestyle=style)
        inside = (path["stage2_k"] >= 3.7) & (path["stage2_k"] <= 25)
        phase_limits.extend(path["stage1_k"][inside])
        point = first_cooling_crossing(path, 4.2, ("stage1_k",))
        if point is not None:
            phase.scatter(4.2, point["stage1_k"], color=color, s=27, zorder=4)
    for name, trace in loaded.items():
        label, color, style = MODELS[name]
        common = trace[trace["time_s"] <= common_end]
        for number in (1, 2):
            ax = axes[f"loaded{number}"]
            values = common[f"stage{number}_k"]
            ax.plot(common["time_s"]/60, values, color=color, linestyle=style, label=label)
            ax.scatter(common_end/60, values[-1], color=color, s=20, zorder=4)
    if snapshot is not None:
        ax = axes["loaded2"]
        minute = LOADED_SNAPSHOT_S/60
        ax.axvline(minute, color="#70747a", linestyle=":", linewidth=.9)
        for name, temperatures in snapshot.items():
            color = MODELS[name][1]
            cold_k = temperatures["stage2_k"]
            ax.scatter(minute, cold_k, color=color, s=22, zorder=4)
            label = f"{cold_k:.1f} К".replace(".", ",")
            ax.annotate(label, (minute, cold_k), xytext=(6, 5), textcoords="offset points",
                        color=color, fontsize=8, weight="bold")
    for row, label in (("reference", "Без ВТН"), ("loaded", "ВТН 10 кг с излучением")):
        for number, stage in ((1, "первая ступень"), (2, "вторая ступень")):
            ax = axes[f"{row}{number}"]
            ax.set(title=f"{label} · {stage}", ylabel=f"T{number}, К", xlabel="Время модели, мин")
        axes[f"{row}2"].set_yscale("log")
        axes[f"{row}1"].legend(loc="best", frameon=False, fontsize=8)
    axes["reference2"].set(xlabel="Время модели, мин · Chao сдвинут по T2 = 257,49 К")
    phase.axvspan(10, 20, alpha=.12, color="#087f68", label="20→10 К · оценка амплитуды")
    phase.set(title="Без ВТН · одинаковая T2", xlabel="T2, К", ylabel="T1, К", xlim=(25, 3.7))
    if phase_limits:
        phase.set_ylim(min(phase_limits)-5, max(phase_limits)+5)
    phase.legend(loc="best", frameon=False, fontsize=9)
    decorate(axes.values())
    finish_figure(fig, output, "temperatures-before-after.png")


def cooling_plot(output, curves):
    fig, (power, residual, old) = plt.subplots(
        3, 1, figsize=(11.6, 8.1), sharex=True, height_ratios=(2, 1.2, 1.15),
        layout="constrained",
    )
    fig.suptitle("Отвод второй ступени с ВТН 10 кг и излучением", fontsize=19, weight="bold")
    for name in ("before", "after"):
        label, color, _ = MODELS[name]
        time, truth, estimate, error = curves[name]
        power.plot(time/60, truth, color=color, linewidth=2, label=label)
        power.plot(time/60, estimate, color=color, linestyle="--", linewidth=1.1,
                   marker=".", markersize=4, markevery=23)
        residual.plot(time/60, error*1000, color=color, linewidth=.9)
    time, _, _, error = curves["after_old_enthalpy"]
    old.plot(time/60, error, color="#a44a29", linewidth=1.1)
    power.set(title="Эталон — сплошная линия, оценка — штрихи и маркеры", ylabel="B₂, Вт")
    power.legend(loc="best", frameon=False)
    residual.set(title="Ошибка при верной сценарной энтальпии", ylabel="Ошибка, мВт")
    old.set(title="Новая траектория, оценка с исходной энтальпией",
            xlabel="Середина 12-секундного окна, мин", ylabel="Ошибка, Вт")
    for ax in (residual, old):
        ax.axhline(0, color="#70747a", linewidth=.8, zorder=1)
    decorate((power, residual, old))
    finish_figure(fig, output, "cooling-before-after.png")


def write_windows(path, curves):
    time, before_truth, before_estimate, before_error = curves["before"]
    _, after_truth, after_estimate, after_error = curves["after"]
    _, _, old_estimate, old_error = curves["after_old_enthalpy"]
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((
            "begin_s", "end_s", "before_truth_w", "before_estimate_w", "before_error_w",
            "after_truth_w", "after_estimate_w", "after_error_w",
            "after_old_enthalpy_estimate_w", "after_old_enthalpy_error_w",
        ))
        writer.writerows(zip(
            time-WINDOW_S/2, time+WINDOW_S/2, before_truth, before_estimate, before_error,
            after_truth, after_estimate, after_error, old_estimate, old_error, strict=True,
        ))


def compare(before, after, old_enthalpy, output):
    folders = {"before": before, "after": after, "after_old_enthalpy": old_enthalpy}
    sealed = {name: read_estimates(folder) for name, folder in folders.items()}
    # All three estimation seals have been verified before opening generator truth.
    summaries = {
        name: json.loads((folders[name]/"private/run-summary.json").read_text())
        for name in ("before", "after")
    }
    base_reference = read_trace(before/"private/reference.csv")
    boost_summary = summaries["after"]["stage2_boost_control"]
    chao = read_trace(CHAO)
    paths = {
        "before": reference_path(base_reference, summaries["before"]["cases"]["reference"]),
        "after": reference_path(
            read_trace(after/"private/reference.csv"), summaries["after"]["cases"]["reference"],
        ),
        "stage2_boost": reference_path(read_trace(after/"private/stage2-boost.csv"), boost_summary),
        "chao": {"time_s": chao["time_h"]*3600, "stage1_k": chao["stage1_k"],
                 "stage2_k": chao["stage2_k"]},
    }
    shift = chao_alignment(base_reference, chao)["chao_time_shift_s"]
    if shift is None:
        raise ValueError("Исходный прогон не достиг температурной опоры Chao")
    reference = {name: reference_metrics(path) for name, path in paths.items()}
    loaded = {
        name: read_trace(folders[name]/f"private/{LOADED_CASE}.csv") for name in ("before", "after")
    }
    common_end, windows, curves = common_windows(
        loaded["before"], loaded["after"], {name: item[0] for name, item in sealed.items()},
    )
    snapshot = loaded_temperatures(loaded, LOADED_SNAPSHOT_S) if common_end >= LOADED_SNAPSHOT_S else None
    calibration = json.loads((after/"calibration.json").read_text())
    all_cases = [case for summary in summaries.values() for case in summary["cases"].values()]
    checks = {
        "within_window_limit": all(windows[name]["windows"] == windows[name]["windows_within_limit"]
                                   for name in ("before", "after")),
        "step_convergence": all(case["convergence"]["pass"] for case in [*all_cases, boost_summary]),
        "map_residual": all(case["map_forward_residual"]["pass"]
                            for case in [*all_cases, boost_summary]),
        "map_support": all(case["status"] in ("stage2_target", "horizon")
                           and case["status"] == case["refined_status"]
                           for case in [*all_cases, boost_summary]),
    }
    result = {
        "status": "pass" if all(checks.values()) else "criteria_not_met",
        "checks": checks,
        "estimates_sha256": {name: item[1] for name, item in sealed.items()},
        "chao_shift_to_model_s": shift,
        "reference": reference,
        "stage2_extra_capacity_j_k": calibration["stage2_extra_capacity_j_k"],
        "conditional_chao_20_to_4_2_energy": summaries["after"]["chao_20_to_4_2_balance"],
        "vtn_radiation": {
            "common_end_s": common_end,
            "at_common_end_k": loaded_temperatures(loaded, common_end),
            "at_40_min_k": snapshot,
            "before": summaries["before"]["cases"][LOADED_CASE],
            "after": summaries["after"]["cases"][LOADED_CASE],
        },
        "window_duration_s": WINDOW_S,
        "window_metrics": windows,
        "integration": summaries,
    }
    output.mkdir()
    with (output/"cold-dynamics-comparison.json").open("x") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    write_windows(output/"cooling-windows.csv", curves)
    temperatures_plot(output, paths, loaded, shift, common_end, snapshot)
    cooling_plot(output, curves)
    print(json.dumps({"status": result["status"], "checks": checks,
                      "window_metrics": windows}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "old_enthalpy", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raise SystemExit(compare(args.before, args.after, args.old_enthalpy, args.output))
