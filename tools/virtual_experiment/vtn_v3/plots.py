"""Render the same-window Q₂ comparison from a terminal synthetic run."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


STOP_LABELS = {
    "horizon": "Достигнут расчётный горизонт",
    "steady": "Подтверждён полный стационар",
    "stale_input": "Нет свежей пары температур",
    "solver_failure": "Отказ решателя",
    "map_boundary": "Достигнута граница карты",
    "thermal_domain": "Достигнута граница свойств",
}


def render_run(public: dict, truth_comparison: dict, summary: dict, path: Path,
               *, duration_s: int = 12) -> None:
    """Plot one window length, keeping chronological order and missing pairs."""
    select = np.isclose(public["duration_s"], duration_s, rtol=0, atol=1e-9)
    ticks = public["end_tick"][select]
    if (not np.array_equal(public["duration_tick"], truth_comparison["duration_tick"])
            or not np.array_equal(public["end_tick"], truth_comparison["end_tick"])):
        raise ValueError("Estimate and truth windows must have identical IDs")

    # The input includes invalid rows. Also leave a break if a tick is absent.
    differences = np.diff(ticks)
    if np.any(differences <= 0):
        raise ValueError("Window ticks must be strictly increasing for each duration")
    gaps = np.flatnonzero(differences > 1) + 1
    temperature = public["stage2_observed_mean_k"][select]
    estimate = public["Q2_est_w"][select]
    truth = truth_comparison["Q2_true_window_w"][select]
    error = truth_comparison["error_Q2_w"][select]
    valid = (public["quality_valid"][select].astype(bool) & np.isfinite(temperature)
             & np.isfinite(estimate) & np.isfinite(truth) & np.isfinite(error))

    lower = public["Q2_lower_w"][select]
    upper = public["Q2_upper_w"][select]
    radius = np.maximum(estimate - lower, upper - estimate)
    spans = [public[f"{node}_observed_max_k"][select] - public[f"{node}_observed_min_k"][select]
             for node in ("stage2", "stage1", "fixture")]

    observed_range = summary["observed_t2_range_k"]
    if observed_range is None:
        low, high = 4.0, 300.0
        observed_label = "Нет наблюдений T₂"
    else:
        low, high = observed_range
        observed_label = f"Записанная T₂ {low:.3f}–{high:.3f} К"
    pairs = int(valid.sum())
    pair_label = f"Пригодные пары {pairs}/{len(ticks)}"
    if pairs:
        usable = temperature[valid]
        pair_label += f" · средняя T₂ {usable.min():.3f}–{usable.max():.3f} К"

    figure = Figure(figsize=(12, 8), dpi=160)
    canvas = FigureCanvasAgg(figure)
    grid = figure.subplots(3, 2, sharex="col", gridspec_kw={"height_ratios": (3, 2, 2)})
    figure.subplots_adjust(top=.846, bottom=.084, left=.092, right=.974, hspace=.15, wspace=.25)
    figure.text(.092, .956, f"ВТН v3 · {summary['run_id']} · окна {duration_s} с",
                fontsize=16, weight="bold", color="#172437")
    figure.text(.092, .914, f"{observed_label}   |   {pair_label}", fontsize=10)
    reason = summary["terminal_reason"]
    terminal = STOP_LABELS.get(reason, reason)
    crossings = summary.get("observed_crossings_s", {})
    target_time = crossings.get("4")
    target_label = ("4 К · нет пересечения по наблюдениям" if target_time is None
                    else f"4 К по наблюдениям · {target_time:.1f} с")
    figure.text(.092, .885, f"{terminal} · {summary['stop_time_s']:.1f} с   |   {target_label}", fontsize=10)

    for column, warm, title in ((0, max(300, high), "Полный диапазон 300 → 4 К"),
                                (1, 30, "Холодный участок 30 → 4 К")):
        power_ax, error_ax, span_ax = grid[:, column]
        cold = min(4, low)
        visible = valid & (temperature >= cold) & (temperature <= warm)

        def with_breaks(values):
            return np.insert(np.where(visible, values, np.nan), gaps, np.nan)

        x = with_breaks(temperature)
        present = np.isfinite(x)
        neighbors = np.pad(present, 1)
        isolated = present & ~neighbors[:-2] & ~neighbors[2:]
        markers = np.flatnonzero(isolated).tolist()

        def line(ax, values, color, label, style="-"):
            ax.plot(x, with_breaks(values), color=color, label=label, lw=1.15, ls=style,
                    marker=".", markersize=5, markevery=markers)

        lower_y, upper_y = with_breaks(lower), with_breaks(upper)
        power_ax.fill_between(x, lower_y, upper_y,
                              color="#5da5b3", alpha=.28, label="Границы оценки")
        power_ax.vlines(x[isolated], lower_y[isolated], upper_y[isolated],
                        color="#5da5b3", alpha=.65, lw=1)
        line(power_ax, truth, "#253448", "Эталон того же окна", "--")
        line(power_ax, estimate, "#007683", "Оценка")
        line(error_ax, error, "#792f90", "Оценка − эталон")
        line(error_ax, radius, "#ad6319", "Радиус интервала", "--")
        error_ax.axhline(0, color="#647080", lw=.55, zorder=0)
        for span, label, color, style in zip(spans, ("T₂", "T₁", "Tf"),
                                             ("#007683", "#253448", "#ad6319"), ("-", "--", ":")):
            line(span_ax, span, color, label, style)

        power_ax.set_title(title, loc="left", fontsize=12, weight="bold")
        has_pairs = visible.any()
        for axis, ylabel in zip(grid[:, column], ("Q₂, Вт", "Ошибка и радиус, Вт", "Размах, К")):
            axis.set(xlim=(warm, cold), ylabel=ylabel)
            axis.tick_params(labelsize=9)
            axis.grid(color="#a8b5c1", alpha=.29, linewidth=.65)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            if cold < 4:
                axis.axvline(4, color="#647080", lw=.65, ls=":", zorder=0)
            if has_pairs:
                axis.legend(loc="best", fontsize=8, framealpha=.9)
            else:
                axis.set_yticks([])
        if not has_pairs:
            power_ax.text(.5, .55, "Нет пригодных пар в этом диапазоне",
                          transform=power_ax.transAxes, ha="center", color="#526172", fontsize=9)
        span_ax.set_xticks((300, 250, 200, 150, 100, 50, 4) if column == 0 else (30, 25, 20, 15, 10, 6, 4))
        span_ax.set_xlabel("Средняя наблюдаемая T₂ окна, К")

    canvas.print_png(path)
