"""Deterministic headless C1 figures; no interpolation across unavailable windows."""

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)
from matplotlib import pyplot as plt

BLUE, ORANGE, GREEN, VERMILION, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"


def _save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=180, metadata={"Software": "CVTL C1"})
    fig.savefig(path.with_suffix(".pdf"), metadata={"Creator": "CVTL C1", "CreationDate": None,
                                                   "ModDate": None})
    plt.close(fig)


def plot_capacity(path, series, plateaus, historical, *, quantity, interval_label, origin, conditions):
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(7.1, 6.8), sharex=True, layout="constrained")
        fig.suptitle("KDE420SA · диагностика C1 (переходные окна ≠ стационарная ХП $Q_2$)"
                     + (" · тестовая репетиция" if origin == "test_only" else ""))
        aux = lower.twinx()
        lower.set_xlabel("Температура холодной ступени $T_2$, К")
        lower.set_ylabel("Температура тёплой ступени $T_1$, К", color=BLUE)
        aux.set_ylabel("Остаток $|ΔH|/L$, мВт", color=VERMILION)
        upper.set_ylabel(quantity + "; $P_h$, Вт")
        t2 = [r["T2_mean_K"] for r in series]
        val = [r["value_W"] for r in series]
        sensor_val = [r.get("sensor_combination_W") for r in series]
        if any(v is not None for v in val):
            upper.plot(np.asarray(t2, float), np.asarray(val, float), color=BLUE, lw=0.85,
                       label="Переходные окна")
            lo, hi = (np.array([r[k] for r in series], dtype=float) for k in ("lower_W", "upper_W"))
            if np.isfinite(lo).any():
                upper.fill_between(np.asarray(t2, float), lo, hi, color=BLUE, alpha=0.21,
                                   label=interval_label)
            else:
                upper.text(0.99, 0.02, "Интервал неопределённости не установлен",
                           ha="right", va="bottom", transform=upper.transAxes, fontsize=8)
        elif any(v is not None for v in sensor_val):
            upper.plot(np.asarray(t2, float), np.asarray(sensor_val, float), color=GREEN, lw=0.85, ls="--",
                       label="Сенсорный баланс (без поправки поля, диагностика)")
        else:
            upper.text(0.5, 0.68, "Нет определимых переходных окон", ha="center", transform=upper.transAxes)
        rows = [r for r in plateaus if r["status"] == "accepted"]
        if rows:
            x = [r["T2_mean_K"] for r in rows]
            upper.errorbar(x, [r["P_heater_mean_W"] for r in rows],
                           xerr=[r["T2_sd_K"] or 0 for r in rows],
                           yerr=[r["P_heater_sd_W"] or 0 for r in rows], fmt="o", color=VERMILION,
                           capsize=2, label="Полки: мощность нагревателя (± SD)")
            lower.plot(x, np.array([r["T1_mean_K"] for r in rows], float), "o", color=BLUE)
            for label, style in (("complete", "s"), ("partial_or_unknown", "x")):
                chosen = [r for r in rows if r["dH_status"] == label and r["dH_residual_mW"] is not None]
                if chosen:
                    aux.plot([r["T2_mean_K"] for r in chosen], [r["dH_residual_mW"] for r in chosen],
                             style, color=VERMILION,
                             label="Весь объект" if label == "complete" else "Известная часть объекта")
            if aux.get_legend_handles_labels()[0]:
                aux.legend(loc="lower right", fontsize=7)
        if historical:
            upper.scatter([r[0] for r in historical], [r[1] for r in historical], marker="^",
                          facecolors="none", edgecolors="#666666", label="Этап I, справка (без азота)")
        lower.set_xscale("log")
        lower.set_xticks([4, 6, 10, 20, 40, 80, 160, 300], labels=["4", "6", "10", "20", "40", "80", "160", "300"])
        if upper.get_legend_handles_labels()[0]:
            upper.legend(loc="upper left", bbox_to_anchor=(0.035, 1), fontsize=8)
        upper.set_title(conditions, fontsize=8, loc="left", wrap=True)
        for label, ax in zip(("(a)", "(b)"), (upper, lower), strict=True):
            ax.text(0.005, 0.99, label, transform=ax.transAxes, va="top")
            ax.grid(alpha=0.23)
        _save(fig, path)


def plot_stationary_capacity(path, plateaus, historical, *, origin, conditions, limitations=(),
                             uncertainty_note=None):
    """Clean stationary cooling-capacity figure P_h(T_2, T_1) at Q_1 = 0 (no transient q_c curve)."""
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(7.1, 6.4), sharex=True, layout="constrained")
        title = "PRIDE KDE420SA · стационарные полки ($Q_1 = 0$)"
        if origin == "test_only":
            title += " · тестовая репетиция"
        fig.suptitle(title)
        aux = lower.twinx()
        lower.set_xlabel("Температура 2-й ступени $T_2$, К")
        lower.set_ylabel("Температура 1-й ступени $T_1$, К", color=BLUE)
        lower.ticklabel_format(axis="y", useOffset=False)
        aux.set_ylabel("Дрейф $|dT_1/dt|$, мК/мин", color=VERMILION)
        upper.set_ylabel("Мощность нагревателя $P_h$, Вт")
        rows = [r for r in plateaus if r["status"] == "accepted"]
        has_combined_u = any(
            r.get("T2_u_combined_K") is not None or r.get("P_heater_u_combined_W") is not None
            for r in rows
        )
        err_label = uncertainty_note or (
            "± u_комб (SD + прибор)" if has_combined_u else "± SD в окне, без приборной погр."
        )
        if rows:
            up = sorted((r for r in rows if r.get("direction") in (None, "initial", "up")),
                        key=lambda r: r["T2_mean_K"])
            down = [r for r in rows if r.get("direction") in ("down", "repeat")]
            if up:
                upper.plot([r["T2_mean_K"] for r in up], [r["P_heater_mean_W"] for r in up],
                           color=VERMILION, lw=1.0, alpha=0.55)
                upper.errorbar([r["T2_mean_K"] for r in up], [r["P_heater_mean_W"] for r in up],
                               xerr=[r.get("T2_u_combined_K") if r.get("T2_u_combined_K") is not None
                                     else (r["T2_sd_K"] or 0) for r in up],
                               yerr=[r.get("P_heater_u_combined_W") if r.get("P_heater_u_combined_W") is not None
                                     else (r["P_heater_sd_W"] or 0) for r in up],
                               fmt="o", color=VERMILION, capsize=2.5,
                               label=f"Полки вверх ($Q_1 = 0$, {err_label})")
            if down:
                upper.errorbar([r["T2_mean_K"] for r in down], [r["P_heater_mean_W"] for r in down],
                               xerr=[r.get("T2_u_combined_K") if r.get("T2_u_combined_K") is not None
                                     else (r["T2_sd_K"] or 0) for r in down],
                               yerr=[r.get("P_heater_u_combined_W") if r.get("P_heater_u_combined_W") is not None
                                     else (r["P_heater_sd_W"] or 0) for r in down],
                               fmt="D", color=BLUE, mfc="white", capsize=2.5,
                               label="Возврат вниз / повтор нуля (гистерезис)")
            x_all = [r["T2_mean_K"] for r in rows]
            t1_all = np.array([r["T1_mean_K"] for r in rows], float)
            if np.isfinite(t1_all).any():
                lower.plot(x_all, t1_all, "o", color=BLUE, label="$T_1$ на полке")
            slopes = np.array([abs(r["T1_slope_K_min"]) * 1000. if r.get("T1_slope_K_min") is not None else np.nan
                               for r in rows], float)
            if np.isfinite(slopes).any():
                aux.plot(x_all, slopes, "s", color=VERMILION, mfc="white", label="$|dT_1/dt|$")
                aux.set_ylim(bottom=0.0, top=max(5.0, float(np.nanmax(slopes)) * 1.25))
                aux.legend(loc="upper left", bbox_to_anchor=(0.04, 1.0), fontsize=8)
        else:
            upper.text(0.5, 0.55, "Нет принятых стационарных полок", ha="center", transform=upper.transAxes)
        if historical:
            upper.scatter([r[0] for r in historical], [r[1] for r in historical], marker="^",
                          facecolors="none", edgecolors="#555555", s=42,
                          label="Этап I, справка (другая конфигурация экрана)")
        all_t2 = [r["T2_mean_K"] for r in rows if r["T2_mean_K"] is not None] + [r[0] for r in historical]
        if all_t2 and max(all_t2) > 45:
            lower.set_xscale("log")
        if upper.get_legend_handles_labels()[0]:
            upper.legend(loc="upper left", bbox_to_anchor=(0.04, 1.0), fontsize=8)
        notes = []
        p_vac_vals = [r["P_vac_max_Pa"] for r in rows if r.get("P_vac_max_Pa") is not None]
        if p_vac_vals:
            max_mbar = max(p_vac_vals) / 100.0
            notes.append(f"p_vac ≤ {max_mbar:.1e} мбар")
        ap_channels = {
            x.split(":", 1)[1]
            for x in limitations
            if x.startswith(("finite_aperture_", "unqualified_effective_aperture:")) and ":" in x
        }
        if ap_channels:
            notes.append(f"невалидированная апертура ({len(ap_channels)} кан.)")
        elif "unvalidated_aperture" in limitations:
            notes.append("невалидированная апертура")
        if "background_unknown" in limitations:
            notes.append("фон не вычтен")
        subtitle = conditions + (f" · {', '.join(notes)}" if notes else "")
        upper.set_title(subtitle, fontsize=8, loc="left", wrap=True)
        for label, ax in zip(("(a)", "(b)"), (upper, lower), strict=True):
            ax.text(0.005, 0.99, label, transform=ax.transAxes, va="top")
            ax.grid(alpha=0.23)
        _save(fig, path)


def plot_fixture(path, traces, gradient, *, origin):
    labels = {"Tf_hot": "Горячая зона", "Tf_mid": "Средний пояс", "Tf_tail": "Нижняя юбка",
              "Tf_check": "Отложенный датчик", "T_heater": "Нагреватель", "T2": "Холодная ступень"}
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(7.1, 5.7), sharex=True, layout="constrained")
        fig.suptitle("Градиенты насадки" + (" · тестовая репетиция" if origin == "test_only" else ""))
        colors = (VERMILION, ORANGE, GREEN, PURPLE, "#555555", BLUE)
        for i, (name, (t, y)) in enumerate(traces.items()):
            upper.plot(t / 60, y, lw=0.9, color=colors[i % len(colors)],
                       linestyle="--" if name == "Tf_check" else "-", label=labels.get(name, name))
        for key, label, color in (("hot_minus_tail_K", "Горячая зона − нижняя юбка", VERMILION),
                                  ("check_minus_mid_K", "Отложенный датчик − средний пояс", BLUE)):
            if any(row[key] is not None for row in gradient):
                lower.plot([r["t_s"] / 60 for r in gradient], np.array([r[key] for r in gradient], float),
                           color=color, lw=0.85, label=label)
        upper.set_ylabel("Температура, К")
        lower.set_ylabel("Разность температур, К")
        lower.set_xlabel("Время, мин")
        for label, ax in zip(("(a)", "(b)"), (upper, lower), strict=True):
            ax.text(0.005, 0.99, label, transform=ax.transAxes, va="top")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper right", fontsize=8, ncol=2 if ax is upper else 1)
            ax.grid(alpha=0.23)
        _save(fig, path)
