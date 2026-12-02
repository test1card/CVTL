"""Offline cooldown to stationarity for three VTN masses and two equal contacts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from model import HeatDomainError
from report import first_cooling_crossing
from run import HEATER_MAX_W, NODES, TRUTH_COLUMNS, rates, write_json
from steady_tail import (
    BALANCE_LIMIT_W, RATE_LIMIT_K_MIN, RANGE_LIMIT_K, TAIL_COLUMNS, WINDOW_S, SteadyWindow,
    TailCopper, continued_storage, convergence, energy_checks, thermal_equilibrium,
)
from wirths import CoupledMap, OutsideMap


MASSES_KG = (1, 10, 100)
FIXTURE_KG = .972
HORIZON_S = 12 * 3600
EXTENSION_LIMIT_W = 13.
LEVELS_K = (150., 100., 50., 30., 20., 10., 6., 4.2, 4.)


class EqualContacts(TailCopper):
    """Use the same Apiezon primitive on both contacts of the fixture."""

    def contact(self, stage2_k, fixture_k):
        flow = self.bridge(fixture_k, stage2_k)
        if flow == 0.:
            resistance = 1 / self.conductance((fixture_k + stage2_k)/2)
        else:
            resistance = (fixture_k - stage2_k) / flow
        return float("nan"), resistance, flow


class ExtendedMap:
    """Continue only the measured map's low stage1-load edge for this scenario."""

    def __init__(self, strict, clip=False):
        self.strict = strict
        self.clip = clip
        self.p2 = np.linspace(0., 50., 201)
        count = len(self.p2) - 1
        grid = strict.core
        start = len(grid.origin)//2
        self.edges = tuple(
            np.vstack((grid.origin[start+i*count:start+(i+1)*count], strict.forward(i, 50.)))
            for i in range(2)
        )
        if any(np.any(np.diff(edge[:, 1]) <= 0) for edge in self.edges):
            raise ValueError("Температура stage2 вдоль опорного ряда должна расти")

    def edge_at(self, t2):
        if not all(edge[0, 1] <= t2 <= edge[-1, 1] for edge in self.edges):
            raise OutsideMap(f"T2={t2:.6g} К вне двух опорных рядов")
        return tuple(value for edge in self.edges for value in
                     (np.interp(t2, edge[:, 1], edge[:, 0]), np.interp(t2, edge[:, 1], self.p2)))

    def sample(self, t1, t2):
        try:
            b1, b2 = self.strict.power(t1, t2)
            return b1, b2, False, b1
        except OutsideMap:
            t0, p0, t_at_1, p_at_1 = self.edge_at(t2)
            if not np.isfinite(t1) or not t_at_1 > t0 or t1 > t0 + 1e-10:
                raise
            relative = min(0., (t1-t0)/(t_at_1-t0))
            b2 = p0 + relative*(p_at_1-p0)
            if relative < -EXTENSION_LIMIT_W or not 0. <= b2 <= 50.:
                raise OutsideMap(f"Секущая вне сценарного коридора: B1={relative:.6g}, B2={b2:.6g} Вт")
            return (0. if self.clip else relative), b2, True, relative

    def power(self, t1, t2):
        return self.sample(t1, t2)[:2]

    def outside(self, t1, t2):
        return self.sample(t1, t2)[2]


def simulate(copper, storage, masses, cooling, case, max_step, rtol, atol,
             *, heater_ceiling_w=HEATER_MAX_W, horizon_s=HORIZON_S, cadence_s=1):
    state = np.r_[np.full(4, copper.specific_enthalpy(300.)), np.zeros(3)]
    state[1] = storage.specific_enthalpy(300.)
    upper_state = state[:4].copy()
    window = SteadyWindow()
    rows = []
    accepted = None

    def evaluate(y):
        return rates(y, copper, cooling, masses, case, storage, heater_ceiling_w=heater_ceiling_w)

    def derivative(_t, y):
        return evaluate(y)[0]

    def jacobian(_t, y):
        # One-sided differences at the material ceiling on the isothermal start.
        matrix = np.zeros((7, 7))
        original = derivative(_t, y)
        for i in range(4):
            step = 1e-7*max(1., abs(y[i]))
            if y[i]+step > upper_state[i]:
                step = -step
            probe = y.copy()
            probe[i] += step
            matrix[:, i] = (derivative(_t, probe)-original)/step
        return matrix

    def observe(time, y):
        changes, temperatures, flows = evaluate(y)
        balances = changes[:4] * masses
        capacity = copper.specific_heat_capacity(temperatures)
        capacity[1] = storage.specific_heat_capacity(temperatures[1])
        speed = 60*changes[:4]/capacity
        _, _, extended, signed = cooling.sample(*temperatures[:2])
        rows.append((time, *temperatures, *y[4:], *flows, *speed, *balances,
                     int(extended), signed))
        return window.observe(time, temperatures, speed, balances)

    status, detail = "horizon", None
    try:
        observe(0., state)
        for start in range(0, horizon_s, WINDOW_S):
            end = min(start + WINDOW_S, horizon_s)
            times = np.arange(start+cadence_s, end+1, cadence_s, dtype=float)
            solution = solve_ivp(
                derivative, (start, end), state, method="Radau", jac=jacobian,
                t_eval=times, max_step=max_step, rtol=rtol, atol=atol,
            )
            for time, y in zip(solution.t, solution.y.T, strict=True):
                accepted = observe(time, y)
                if accepted is not None:
                    return np.asarray(rows), "steady", None, accepted
            if not solution.success:
                status, detail = "solver_failure", solution.message
                break
            state = solution.y[:, -1]
    except (HeatDomainError, OutsideMap) as error:
        status, detail = "domain_exit", str(error)
    return np.asarray(rows), status, detail, accepted


COLUMNS = (*TAIL_COLUMNS, "map_extended", "stage1_relative_unclipped_w")


def summarize(result, copper, storage, masses, equilibrium):
    rows, status, detail, window = result
    data = np.rec.fromarrays(rows.T, names=COLUMNS)
    # Existing checks use the base trace schema; map diagnostics are appended only in export.
    energy = energy_checks(rows[:, :len(TAIL_COLUMNS)], copper, storage, masses)
    time = data["time_s"]
    elapsed = np.diff(time)
    request = data["requested_heat_w"]
    outside = data["map_extended"] != 0
    crossing = {}
    for level in LEVELS_K:
        match = first_cooling_crossing(data, level, ("time_s",))
        crossing[f"{level:g}"] = match["time_s"] if match is not None else None
    summary = dict(
        status=status, stop_detail=detail, stop_time_s=float(time[-1]), window=window,
        final_k=dict(zip(NODES, rows[-1, 1:5].tolist(), strict=True)),
        final_distance_k=float(np.max(np.abs(rows[-1, 1:5]-equilibrium))),
        crossings_s=crossing, peak_request_w=float(request.max()),
        minimum_request_w=float(request.min()), peak_applied_w=float(data["heater_w"].max()),
        peak_contact_w=float(data["fixture_contact_w"].max()),
        heater_energy_j=float(data["heater_energy_j"][-1]),
        requested_energy_j=float(data["requested_heat_energy_j"][-1]),
        deficit_j=float(data["requested_heat_energy_j"][-1]-data["heater_energy_j"][-1]),
        limited_s=int(np.sum(elapsed[data["limited"][1:] != 0])),
        above_heater_ceiling_s=int(np.sum(elapsed[request[1:] > HEATER_MAX_W])),
        negative_request_s=int(np.sum(elapsed[request[1:] < -1e-6])),
        map_extended_s=int(np.sum(elapsed[outside[1:]])),
        first_extended_s=float(time[outside][0]) if np.any(outside) else None,
        last_extended_s=float(time[outside][-1]) if np.any(outside) else None,
        min_relative_stage1_w=float(data["stage1_relative_unclipped_w"].min()),
        final_powers_w={name: float(data[name][-1]) for name in TRUTH_COLUMNS[8:15]},
        energy=energy,
    )
    return data, summary


def refinement(coarse, fine):
    # Reuse comparison on the four temperatures, energies and true node balances.
    return convergence((coarse[0][:, :len(TAIL_COLUMNS)], *coarse[1:]),
                       (fine[0][:, :len(TAIL_COLUMNS)], *fine[1:]))


def run(base, output):
    calibration = json.loads((base/"calibration.json").read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Нужна калибровка test_only")
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    masses[2] = FIXTURE_KG
    case = calibration["cases"]["loaded"]
    copper, strict = EqualContacts(), CoupledMap()
    storage = continued_storage(copper, masses[1], calibration["stage2_extra_capacity_j_k"])
    signed, clipped = ExtendedMap(strict), ExtendedMap(strict, clip=True)
    equilibrium = thermal_equilibrium(strict, case)
    output.mkdir(parents=True)
    results = {}
    for mass in MASSES_KG:
        masses[-1] = mass
        coarse = simulate(copper, storage, masses, signed, case, 10., 1e-8, 1e-10)
        fine = simulate(copper, storage, masses, signed, case, 5., 1e-9, 1e-11)
        alternative = simulate(copper, storage, masses, clipped, case, 5., 1e-9, 1e-11)
        data, summary = summarize(coarse, copper, storage, masses, equilibrium)
        sensitivity, other_summary = summarize(alternative, copper, storage, masses, equilibrium)
        summary.update(convergence=refinement(coarse, fine), clipped_map=other_summary)
        results[mass] = data, summary
        for label, trace in (("signed", data), ("clipped", sensitivity)):
            with (output/f"mass-{mass}-{label}.csv").open("x", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(COLUMNS)
                writer.writerows(trace.tolist())
        print(mass, json.dumps(summary, ensure_ascii=False), flush=True)
    write_json(output/"summary.json", dict(
        profile="test_only", fixture_kg=FIXTURE_KG, equilibrium_k=dict(zip(NODES, equilibrium.tolist(), strict=True)),
        threshold=dict(window_s=WINDOW_S, rate_k_min=RATE_LIMIT_K_MIN, range_k=RANGE_LIMIT_K,
                       balance_w=BALANCE_LIMIT_W),
        cases={mass: summary for mass, (_, summary) in results.items()},
    ))
    return results


def plot(output, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import StrMethodFormatter

    blue, gray, amber, purple, green = "#1466a8", "#657b8d", "#bc591b", "#75459e", "#117966"
    ink, rose, mint = "#15283d", "#f9e9ee", "#e3f2eb"
    temperatures = (
        ("stage1_k", "stage1", gray, "--"),
        ("stage2_k", "stage2", blue, "-"),
        ("fixture_k", "Насадка", amber, "-"),
        ("vtn_k", "ВТН", purple, ":"),
    )
    powers = (
        ("requested_heat_w", "Запрос ВТН", purple, "-"),
        ("heater_w", "Подано нагревателем", amber, "-"),
        ("fixture_contact_w", "Насадка → stage2", green, "--"),
    )
    radiation = (
        ("stage1_radiation_w", "stage1", gray, "--"),
        ("stage2_radiation_w", "stage2", blue, "-"),
    )
    rates = tuple((f"{key[:-2]}_rate_k_min", label, color, style)
                  for key, label, color, style in temperatures)
    min_power = min(float(data[key].min()) for data, _ in results.values() for key, *_ in powers)
    max_power = max(float(data[key].max()) for data, _ in results.values() for key, *_ in powers)
    power_bounds = (min(-.3, min_power*1.05), max(7., max_power*1.15))
    power_ticks = [x for x in (-1000, -100, -10, 0, 6, 20, 100, 500, 2000, 10000)
                   if power_bounds[0] <= x <= power_bounds[1]]

    def make_figure(title, subtitle, rows):
        fig, axes = plt.subplots(rows, len(results), figsize=(14, 2.25*rows+2.05),
                                 sharex="col", squeeze=False)
        fig.subplots_adjust(left=.075, right=.975, bottom=.155, top=.79,
                            hspace=.31, wspace=.25)
        fig.text(.075, .951, title, fontsize=22, weight="bold")
        fig.text(.075, .907, subtitle, fontsize=10.5, color=gray)
        return fig, axes

    def trace_lines(ax, time, data, series, absolute=False):
        for key, label, color, style in series:
            values = data[key]
            if absolute:
                values = np.maximum(abs(values), 1e-10)
            ax.plot(time, values, color=color, ls=style, lw=1.85, label=label)

    def decorate(ax, time, data, window):
        mask = data["map_extended"].astype(bool)
        transitions = np.diff(np.r_[False, mask, False].astype(int))
        starts = np.flatnonzero(transitions == 1)
        stops = np.flatnonzero(transitions == -1)
        for start, stop in zip(starts, stops, strict=True):
            left = (time[start-1]+time[start])/2 if start else time[0]
            right = (time[stop-1]+time[stop])/2 if stop < len(time) else time[-1]
            ax.axvspan(left, right, color=rose, zorder=0)
        if window:
            ax.axvspan(window["start_s"]/60, window["end_s"]/60, color=mint, zorder=0)
        ax.grid(color="#dce6ee", linewidth=.62, alpha=.86)
        ax.set_axisbelow(True)

    def footer(fig, second_line=""):
        fig.text(.075, .065, "Розовый фон — продолжение карты Виртса. Зелёный — общее окно подтверждения стационара.",
                 fontsize=9, color=gray)
        if second_line:
            fig.text(.075, .037, second_line, fontsize=9, color=gray)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": ink, "axes.labelcolor": ink, "axes.titlecolor": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42}):
        fig, axes = make_figure(
            "ВТН 1, 10 и 100 кг · захолаживание от 300 К",
            "Насадка 972 г · оба стыка Cu–Apiezon N–Cu Ø73 мм · симуляция с пределом нагревателя 6 Вт",
            3,
        )
        detail, zoom = make_figure(
            "Холодный участок · когда установился стационар",
            "Температуры холодных узлов и абсолютный дрейф всех четырёх узлов",
            2,
        )
        for j, (mass, (data, summary)) in enumerate(sorted(results.items())):
            time = data["time_s"]/60
            window = summary.get("window")
            stop = time[-1]
            stop_label = f"{stop:.2f}".replace(".", ",")
            outcome = f"стационар {stop_label} мин" if window else f"останов {stop_label} мин"
            for ax in (*axes[:, j], *zoom[:, j]):
                decorate(ax, time, data, window)
            axes[0, j].set_title(f"{mass} кг · {outcome}", loc="left", weight="bold")
            zoom[0, j].set_title(f"{mass} кг · {outcome}", loc="left", weight="bold")

            trace_lines(axes[0, j], time, data, temperatures)
            axes[0, j].set(yscale="log", ylim=(2.7, 325), yticks=[3, 10, 30, 100, 300])
            axes[0, j].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            trace_lines(axes[1, j], time, data, powers)
            axes[1, j].axhline(6, color="#b53650", ls=":", lw=1, label="Предел 6 Вт")
            axes[1, j].set_yscale("symlog", linthresh=8)
            axes[1, j].set(ylim=power_bounds, yticks=power_ticks)
            axes[1, j].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            trace_lines(axes[2, j], time, data, radiation)
            axes[2, j].set(xlim=(0, stop*1.025), ylim=(-.1, 4.9), xlabel="Время от пуска, мин")

            crossing = summary.get("crossings_s", {}).get("4.2")
            if crossing is None:
                crossing = max(0, time[-1]-40)*60
            start = max(0, min(crossing/60 - 2, stop - 15))
            trace_lines(zoom[0, j], time, data, temperatures[1:])
            for temperature in (4.2, 4.0):
                zoom[0, j].axhline(temperature, color="#9aabb9", ls=":", lw=.8)
            cold = np.column_stack([data[key] for key, *_ in temperatures[1:]])
            near = cold[time >= start]
            zoom[0, j].set_ylim(max(0, near.min()-.1), max(4.3, near.max()*1.035))
            trace_lines(zoom[1, j], time, data, rates, absolute=True)
            zoom[1, j].axhline(.001, color=ink, ls=":", lw=1, label="Порог дрейфа")
            zoom[1, j].set(yscale="log", xlim=(start, stop+1), xlabel="Время от пуска, мин")

        for i, label in enumerate(("Температура, К", "Мощность, Вт", "Излучение, Вт")):
            axes[i, 0].set_ylabel(label)
        for i, label in enumerate(("Температура, К", "|dT/dt|, К/мин")):
            zoom[i, 0].set_ylabel(label)
        for group in (axes, zoom):
            for ax in group[:, 0]:
                ax.legend(loc="best", fontsize=8, ncol=2)
        footer(fig, "Шкалы времени в столбцах различаются. По мощности показана симметричная логарифмическая шкала.")
        footer(detail, "Горизонтальные линии на температурных графиках — 4,2 и 4,0 К.")
        fig.savefig(output/"mass-steady.png", dpi=165)
        detail.savefig(output/"mass-steady-tail.png", dpi=165)
        with PdfPages(output/"mass-steady.pdf") as pdf:
            pdf.savefig(fig)
            pdf.savefig(detail)
        plt.close(fig)
        plt.close(detail)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = run(args.base, args.output)
    plot(args.output, results)
    raise SystemExit(0 if all(
        s["status"] == s["clipped_map"]["status"] == "steady" and s["convergence"]["passed"]
        and max(s["final_distance_k"], s["clipped_map"]["final_distance_k"]) <= .025
        and max(abs(s["energy"][key]) for key in ("stage2_fixture_residual_j", "virtual_residual_j")) <= .1
        for _, s in results.values()) else 1)
