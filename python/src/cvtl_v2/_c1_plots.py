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


def plot_capacity(path, series, *, quantity, interval_label, origin, conditions):
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(7.1, 4.2), layout="constrained")
        fig.suptitle("KDE420SA · диагностика переходных окон C1"
                     + (" · тестовая репетиция" if origin == "test_only" else ""))
        ax.set_xlabel("Температура холодной ступени $T_2$, К")
        ax.set_ylabel(quantity + ", Вт")
        t2 = np.array([r["T2_mean_K"] for r in series], float)
        val = np.array([r["value_W"] for r in series], float)
        sensor_val = np.array([r.get("sensor_combination_W") for r in series], float)
        if np.isfinite(val).any():
            ax.plot(t2, val, color=BLUE, lw=0.85, label="Переходные окна")
            lo, hi = (np.array([r[k] for r in series], dtype=float) for k in ("lower_W", "upper_W"))
            if np.isfinite(lo).any():
                ax.fill_between(t2, lo, hi, color=BLUE, alpha=0.21, label=interval_label)
            else:
                ax.text(0.99, 0.02, "Интервал неопределённости не установлен",
                        ha="right", va="bottom", transform=ax.transAxes, fontsize=8)
        elif np.isfinite(sensor_val).any():
            ax.plot(t2, sensor_val, color=GREEN, lw=0.85, ls="--",
                    label="Сенсорный баланс (без поправки поля, диагностика)")
        else:
            ax.text(0.5, 0.68, "Нет определимых переходных окон", ha="center", transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_xticks([4, 6, 10, 20, 40, 80, 160, 300], labels=["4", "6", "10", "20", "40", "80", "160", "300"])
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=8)
        ax.set_title(conditions, fontsize=8, loc="left", wrap=True)
        ax.grid(alpha=0.23)
        _save(fig, path)


def plot_stationary_capacity(path, plateaus, historical, *, origin, limitations=()):
    """Stationary useful load versus T2 with the measured T1 context."""
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(7.1, 6.4), sharex=True, layout="constrained")
        title = "PRIDE KDE420SA · стационарная полезная нагрузка"
        if not any(r.get("stationary_evidence_status") == "qualified" for r in plateaus):
            title += " · диагностика"
        if origin == "test_only":
            title += " · тестовая репетиция"
        fig.suptitle(title)
        aux = lower.twinx()
        lower.set_xlabel("Температура 2-й ступени $T_2$, К")
        lower.set_ylabel("Температура 1-й ступени $T_1$, К", color=BLUE)
        lower.ticklabel_format(axis="y", useOffset=False)
        aux.set_ylabel("Дрейф $|dT_1/dt|$, мК/мин", color=VERMILION)
        upper.set_ylabel(r"Полезная нагрузка $P_{\mathrm{useful}}$, Вт")
        rows = [r for r in plateaus if r["status"] == "accepted"]
        has_combined_u = any(
            r.get("T2_u_combined_K") is not None or r.get("P_heater_u_combined_W") is not None
            for r in rows
        )
        err_label = (
            "± u · условный бюджет" if has_combined_u else "± SD в окне, без приборной погр."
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
                               label=f"Полки вверх ({err_label})")
            if down:
                upper.errorbar([r["T2_mean_K"] for r in down], [r["P_heater_mean_W"] for r in down],
                               xerr=[r.get("T2_u_combined_K") if r.get("T2_u_combined_K") is not None
                                     else (r["T2_sd_K"] or 0) for r in down],
                               yerr=[r.get("P_heater_u_combined_W") if r.get("P_heater_u_combined_W") is not None
                                     else (r["P_heater_sd_W"] or 0) for r in down],
                               fmt="D", color=BLUE, mfc="white", capsize=2.5,
                               label="Возврат к номиналу")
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
        if any(p["delta_P_W"] != 0 for row in rows for p in row.get("repeat_differences", ())):
            notes.append("наблюдаемое расхождение при возврате к номиналу · мощности различаются")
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
        if notes:
            upper.set_title(" · ".join(notes), fontsize=8, loc="left", wrap=True)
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
