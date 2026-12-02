"""Verify the sealed estimates, then open the hidden input and score the run."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from estimate import WINDOW_S


def read_sealed(path: Path):
    expected = path.with_suffix(".sha256").read_text().strip()
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Оценка изменена после фиксации SHA-256")
    with path.open(newline="") as file:
        return list(csv.DictReader(file)), actual


def window_truth(begin, end, step):
    overlap = np.maximum(0, np.minimum(end, step["end_s"]) - np.maximum(begin, step["start_s"]))
    return step["power_w"] * overlap / (end - begin)


def error_stats(error, mask):
    values = error[mask]
    return {
        "windows": len(values),
        "max_abs_w": float(np.max(np.abs(values))) if len(values) else None,
        "bias_w": float(np.mean(values)) if len(values) else None,
        "rmse_w": float(np.sqrt(np.mean(values**2))) if len(values) else None,
    }


def compare(rows, truth):
    def numeric(key):
        return np.array([float(row[key]) if row[key] else np.nan for row in rows])

    start, end, pulse = (truth["step"][key] for key in ("start_s", "end_s", "power_w"))
    begin_s, end_s, center = numeric("begin_s"), numeric("end_s"), numeric("center_s")
    expected = window_truth(begin_s, end_s, truth["step"])
    estimate = numeric("power_w")
    error = estimate - expected
    mismatch = numeric("max_stage1_delta_k")
    accepted = np.array([row["status"] == "ok" for row in rows]) & np.isfinite(estimate)
    zone = (center >= start-24) & (center <= end+24)
    plateau = (begin_s >= start) & (end_s <= end)
    fronts = (expected > 0) & ~plateau
    plateau_stats = error_stats(error, accepted & plateau)
    zone_count = int(zone.sum())
    coverage = float((accepted & zone).sum() / zone_count) if zone_count else 0.0
    measured_mismatch = mismatch[zone & np.isfinite(mismatch)]
    expected_energy = pulse * (end-start)
    aligned = np.arange(np.floor(start/WINDOW_S)*WINDOW_S,
                        np.ceil(end/WINDOW_S)*WINDOW_S, WINDOW_S)
    energy_indices = [np.flatnonzero(np.isclose(begin_s, mark, rtol=0, atol=1e-8)) for mark in aligned]
    energy = None
    if all(len(indices) == 1 and accepted[indices[0]] for indices in energy_indices):
        selection = np.array([indices[0] for indices in energy_indices])
        energy = float(np.sum(estimate[selection] * (end_s[selection]-begin_s[selection])))
    energy_error = energy - expected_energy if energy is not None else None
    thresholds = {}
    for gate in (.05, .10, .25, .50):
        selected = accepted & (mismatch <= gate)
        thresholds[f"{gate:.2f}"] = {
            "coverage": float((selected & zone).sum() / zone_count) if zone_count else 0.0,
            "plateau_error": error_stats(error, selected & plateau),
        }
    limits = {
        "plateau_count": plateau_stats["windows"] >= 60,
        "plateau_error": plateau_stats["max_abs_w"] is not None
                         and plateau_stats["max_abs_w"] <= .10,
        "zone_coverage": coverage >= .95,
        "energy": energy_error is not None and abs(energy_error) <= 5,
        "convergence": truth["convergence"]["max_abs_k"] <= .01,
    }
    metrics = {
        "status": "pass" if all(limits.values()) else "criteria_not_met",
        "checks": limits,
        "window_s": WINDOW_S,
        "window_zone_total": zone_count,
        "window_zone_accepted": int((zone & accepted).sum()),
        "window_zone_coverage": coverage,
        "zone_error": error_stats(error, zone & accepted),
        "plateau_error": plateau_stats,
        "front_error": error_stats(error, fronts & accepted),
        "max_stage1_mismatch_k": float(measured_mismatch.max()) if len(measured_mismatch) else None,
        "expected_energy_j": expected_energy,
        "estimated_energy_j": energy,
        "energy_error_j": energy_error,
        "energy_window_starts_s": aligned.tolist(),
        "convergence": truth["convergence"],
        "matching_sensitivity": thresholds,
    }
    return metrics, (center[zone]-start, expected[zone], estimate[zone], error[zone])


def plot(path, metrics, series, step):
    import matplotlib.pyplot as plt

    time, expected, estimate, error = series
    duration = step["end_s"] - step["start_s"]
    fig, (power_ax, error_ax) = plt.subplots(
        2, 1, figsize=(11.8, 6.6), sharex=True, height_ratios=(2.4, 1)
    )
    fig.subplots_adjust(left=.095, right=.96, bottom=.16, top=.76, hspace=.16)
    fig.text(.095, .91, "Слепое восстановление ступени нагрева", fontsize=23, weight="bold")
    fig.text(.095, .855, "Две ступени · старт 300 К · окна 12 с · офлайн-симуляция", fontsize=12,
             color="#42566d")
    power_ax.step([-24, 0, duration, duration+24], [0, step["power_w"], 0, 0], where="post",
                  color="#254572", linewidth=1.7, linestyle="--", label="Задание генератора")
    power_ax.plot(time, expected, color="#9c6235", lw=2.6, label="Задание в окне 12 с")
    power_ax.plot(time, estimate, color="#007b70", lw=1.6, label="Слепая оценка")
    power_ax.set_ylabel("Мощность, Вт")
    handles, labels = power_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(.095, .805),
               ncols=3, frameon=False, borderaxespad=0)
    error_ax.axhline(0, color="#a5b0bc", linewidth=1)
    error_ax.plot(time, 1000*error, color="#a64028", linewidth=1.45)
    error_ax.set_ylabel("Ошибка, мВт")
    error_ax.set_xlabel("Время относительно начала ступени, с")
    for ax in (power_ax, error_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.21)
        for front in (0, duration):
            ax.axvline(front, color="#a5b0bc", lw=.8, linestyle=":")
    plateau = metrics["plateau_error"]["max_abs_w"]
    energy = metrics["energy_error_j"]
    if plateau is not None and energy is not None:
        plateau_label = f"{1000*plateau:.1f}".replace(".", ",")
        energy_label = f"{energy:+.2f}".replace(".", ",").replace("-", "−")
        summary = (f"Максимум ошибки внутри ступени {plateau_label} мВт. "
                   f"Ошибка суммарной энергии {energy_label} Дж.")
        fig.text(.095, .062, summary, fontsize=10.3, color="#42566d")
    fig.text(.095, .032, "Координата оценки — середина окна. Ошибка считается к заданию в том же окне.",
             fontsize=9.3, color="#42566d")
    with path.open("xb") as file:
        fig.savefig(file, dpi=150, format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("estimates", type=Path)
    args = parser.parse_args()
    estimates, digest = read_sealed(args.estimates)
    truth_bytes = args.truth.read_bytes()
    truth = json.loads(truth_bytes)
    metrics, series = compare(estimates, truth)
    metrics["estimates_sha256"] = digest
    metrics["truth_sha256"] = sha256(truth_bytes).hexdigest()
    directory = args.estimates.parent
    with (directory / "comparison.json").open("x") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    plot(directory / "heat-step.png", metrics, series, truth["step"])
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0 if metrics["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
