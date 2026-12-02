"""Continue the archived Apiezon cooldown until its four nodes stabilize, offline."""

import argparse
from collections import deque
import csv
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from apiezon_bridge import ApiezonBridge, COLD_EXPONENT, COLD_SCALE
from model import ColdStorage, HeatDomainError, _integral, radiation
from run import NODES, TRUTH_COLUMNS, rates, write_json
from wirths import CoupledMap, OutsideMap


LOWER_K = 2.8
WINDOW_S = 600
HORIZON_S = 4 * 3600
RATE_LIMIT_K_MIN = .001
RANGE_LIMIT_K = .010
BALANCE_LIMIT_W = .005


class TailCopper(ApiezonBridge):
    """Keep the old tables and extend only the cold end for this scenario."""

    def __init__(self):
        super().__init__()
        cold = np.linspace(LOWER_K, 4., 121)[:-1]
        beta = 12*pi**4*8.31446261815324 / (5*344.3**3)

        def martin(t):
            return (.000691*t + beta*t**3) / .063546

        cp = self.heat_capacity[0] * martin(cold) / martin(4.)
        k = self.conductivity[0] * cold / 4.
        cold_h = _integral(np.r_[cold, 4.], np.r_[cp, self.heat_capacity[0]])
        cold_k = _integral(np.r_[cold, 4.], np.r_[k, self.conductivity[0]])
        self.grid_k = np.r_[cold, self.grid_k]
        self.heat_capacity = np.r_[cp, self.heat_capacity]
        self.conductivity = np.r_[k, self.conductivity]
        self.enthalpy = np.r_[cold_h[:-1] - cold_h[-1], self.enthalpy]
        self.conductivity_integral = np.r_[cold_k[:-1] - cold_k[-1], self.conductivity_integral]
        self.cold_force, self.cold_resistance, _ = super().contact(4.2, 4.2)

    def contact(self, stage2_k, fixture_k):
        mean = (stage2_k + fixture_k) / 2
        if mean >= 4.2:
            return super().contact(stage2_k, fixture_k)
        if not LOWER_K <= mean < 4.2:
            raise HeatDomainError("Холодный контакт вне области продолжения")
        k, k_anchor = np.interp([mean, 4.2], self.grid_k, self.conductivity)
        resistance = self.cold_resistance * k_anchor/k
        return self.cold_force, resistance, (fixture_k-stage2_k)/resistance

    def conductance(self, temperature):
        if LOWER_K <= temperature < 4.:
            return COLD_SCALE * temperature**COLD_EXPONENT
        return super().conductance(temperature)

    def primitive(self, temperature):
        if LOWER_K <= temperature < 4.:
            power = COLD_EXPONENT + 1
            return COLD_SCALE * (temperature**power - 4.**power) / power
        return super().primitive(temperature)


def continued_storage(copper, mass, amplitude):
    storage = ColdStorage(copper, mass, amplitude)
    i = np.searchsorted(copper.grid_k, 4.)
    storage.enthalpy -= storage.enthalpy[i]
    return storage


def make_state(row, copper, storage):
    t1, t2, tf, tv = row[1:5]
    h1, hf, hv = copper.specific_enthalpy([t1, tf, tv])
    return np.r_[h1, storage.specific_enthalpy(t2), hf, hv, row[5:8]]


class SteadyWindow:
    def __init__(self):
        self.samples = deque()

    def observe(self, time, temperatures, rate_k_min, balance_w):
        if (np.max(np.abs(rate_k_min)) > RATE_LIMIT_K_MIN
                or np.max(np.abs(balance_w)) > BALANCE_LIMIT_W):
            self.samples.clear()
            return None
        self.samples.append((time, temperatures.copy(), np.abs(rate_k_min), np.abs(balance_w)))
        while self.samples[0][0] < time-WINDOW_S-1e-8:
            self.samples.popleft()
        if time-self.samples[0][0] < WINDOW_S-1e-8:
            return None
        times, values, rates_, powers = zip(*self.samples, strict=True)
        span = np.ptp(values, axis=0)
        if np.max(span) > RANGE_LIMIT_K:
            return None
        return dict(start_s=float(times[0]), end_s=float(time),
                    max_abs_rate_k_min=np.max(rates_, axis=0).tolist(),
                    range_k=span.tolist(), max_abs_balance_w=np.max(powers, axis=0).tolist())


def continue_run(start, copper, storage, masses, cooling, case, max_step, rtol, atol):
    start_time = float(start[0])
    state = make_state(start, copper, storage)
    window = SteadyWindow()
    observations = []
    status, detail, accepted = "horizon", None, None

    def evaluate(y):
        return rates(y, copper, cooling, masses, case, storage)

    def derivative(_t, y):
        return evaluate(y)[0]

    def observe(time, y, diagnostics):
        changes, temperatures, flows = diagnostics
        balance = changes[:4] * masses
        capacity = copper.specific_heat_capacity(temperatures)
        capacity[1] = storage.specific_heat_capacity(temperatures[1])
        rate = 60 * changes[:4] / capacity
        observations.append((time, *temperatures, *y[4:], *flows, *rate, *balance))
        return window.observe(time, temperatures, rate, balance)

    try:
        observe(start_time, state, evaluate(state))
        np.testing.assert_allclose(observations[0][:17], start[:17], rtol=0, atol=1e-8)
        elapsed = 0
        while start_time+elapsed+1 <= HORIZON_S and accepted is None:
            count = min(300, int(HORIZON_S-start_time-elapsed))
            times = start_time+elapsed+np.arange(1, count+1)
            solution = solve_ivp(derivative, (start_time+elapsed, times[-1]), state,
                                 method="Radau", t_eval=times, max_step=max_step, rtol=rtol, atol=atol)
            for time, y in zip(solution.t, solution.y.T, strict=True):
                accepted = observe(time, y, evaluate(y))
                if accepted is not None:
                    status = "steady"
                    break
            if not solution.success and accepted is None:
                status, detail = "solver_failure", solution.message
                break
            state = solution.y[:, -1]
            elapsed += count
    except (HeatDomainError, OutsideMap) as error:
        status, detail = "domain_exit", str(error)
    return np.asarray(observations), status, detail, accepted


def thermal_equilibrium(cooling, case):
    def residual(temperatures):
        t1, t2 = temperatures
        return np.asarray(cooling.power(t1, t2)) - [
            radiation(t1, case["stage1_area_m2"]), radiation(t2, case["stage2_area_m2"]),
        ]

    solution = root(residual, [52., 3.1])
    if not solution.success or np.max(np.abs(residual(solution.x))) > 1e-8:
        raise ValueError("Стационарный баланс карты не замкнулся")
    t1, t2 = solution.x
    return np.array([t1, t2, t2, t2])


RATE_COLUMNS = tuple(f"{node}_rate_k_min" for node in NODES)
BALANCE_COLUMNS = tuple(f"{node}_balance_w" for node in NODES)
TAIL_COLUMNS = (*TRUTH_COLUMNS, *RATE_COLUMNS, *BALANCE_COLUMNS)


def energy_checks(rows, copper, storage, masses):
    data = np.rec.fromarrays(rows.T, names=TAIL_COLUMNS)
    dt_energy = rows[-1, 5:8] - rows[0, 5:8]
    delta_h = np.array([
        ((storage if node == "stage2" else copper).specific_enthalpy(rows[-1, i+1])
         - (storage if node == "stage2" else copper).specific_enthalpy(rows[0, i+1])) * masses[i]
        for i, node in enumerate(NODES)
    ])
    radiative_j = np.trapezoid(data["stage2_radiation_w"], data["time_s"])
    return dict(stage2_fixture_residual_j=float(delta_h[1] + delta_h[2] - dt_energy[0]
                                                - radiative_j + dt_energy[1]),
                virtual_residual_j=float(delta_h[3]+dt_energy[2]),
                radiative_stage2_j=float(radiative_j))


def convergence(coarse, fine):
    a, b = coarse[0], fine[0]
    count = min(len(a), len(b))
    np.testing.assert_array_equal(a[:count, 0], b[:count, 0])
    difference = np.abs(a[:count]-b[:count])
    values = dict(temperature_k=float(difference[:, 1:5].max()),
                  energy_j=float(difference[:, 5:8].max()),
                  balance_w=float(difference[:, -4:].max()),
                  stop_time_s=float(abs(a[-1, 0] - b[-1, 0])),
                  same_status=coarse[1] == fine[1])
    values["passed"] = (values["same_status"] and values["temperature_k"] <= .001
                        and values["energy_j"] <= 1 and values["balance_w"] <= .002
                        and values["stop_time_s"] <= 2)
    return values


def plot(output, archive, tail, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#687b8b", "#1466a8", "#ba5619", "#7b469b")
    names = ("stage1", "stage2", "Насадка", "ВТН")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 9.8))
    fig.subplots_adjust(left=.087, right=.975, top=.877, bottom=.09, hspace=.65, wspace=.25)
    fig.text(.087, .955, "ВТН Ø73 мм · захолаживание до стационара", fontsize=21, weight="bold")
    fig.text(.087, .919, "Синтетический прогон · окружение 300 К · физические законы холодного хвоста продолжены",
             color="#465b70")
    t = tail["time_s"]/60
    past = archive["time_s"]/60
    stop = t[-1]
    window = summary["window"]
    for ax in axes.ravel():
        ax.set_xlabel("Время от пуска, мин")
        ax.grid(color="#dee8ee", lw=.65)
        ax.set_axisbelow(True)
        ax.axvline(t[0], color="#778b9c", ls=":", lw=1)
        if window:
            ax.axvspan(window["start_s"]/60, stop, color="#e4f2ed", zorder=0)
    for node, color, label in zip(NODES, colors, names, strict=True):
        field = f"{node}_k"
        axes[0, 0].plot(past, archive[field], color=color, lw=1.7)
        axes[0, 0].plot(t, tail[field], color=color, lw=1.7, label=label)
    axes[0, 0].set(title="Весь прогон", ylabel="Температура, К", xlim=(0, stop+2))
    axes[0, 0].legend(ncol=2, loc="upper right")
    for node, color, label in zip(NODES[1:], colors[1:], names[1:], strict=True):
        axes[0, 1].plot(t, tail[f"{node}_k"], color=color, lw=1.8, label=label)
    axes[0, 1].axhline(4.2, color="#687b8b", ls=":", lw=.8)
    axes[0, 1].axhline(4.0, color="#687b8b", ls=":", lw=.8)
    axes[0, 1].set(title="Холодный хвост", ylabel="Температура, К")
    for level, stamp in summary["crossings_s"].items():
        if stamp is not None:
            axes[0, 1].plot(stamp/60, float(level), ".", color=colors[1], ms=5)
            axes[0, 1].annotate(level.replace(".", ",")+" К", (stamp/60, float(level)),
                                xytext=(5, 4), textcoords="offset points", fontsize=8)
    axes[0, 1].legend()
    axes[1, 0].plot(t, tail["stage1_k"], color=colors[0], lw=2)
    axes[1, 0].set(title="Температура stage1 после 4,2 К на stage2", ylabel="Температура, К")
    for j, color in ((1, colors[0]), (2, colors[1])):
        axes[1, 1].plot(t, tail[f"stage{j}_cooling_w"], color=color, lw=1.8, label=f"Отвод stage{j}")
        axes[1, 1].plot(t, tail[f"stage{j}_radiation_w"], color=color, ls="--", label=f"Излучение в stage{j}")
    axes[1, 1].set(title="Отвод и излучение", ylabel="Мощность, Вт")
    axes[1, 1].legend(ncol=2)
    for node, color, label in zip(NODES, colors, names, strict=True):
        axes[2, 0].plot(t, np.maximum(abs(tail[f"{node}_rate_k_min"]), 1e-10), color=color, label=label)
    axes[2, 0].axhline(RATE_LIMIT_K_MIN, color="#111827", ls=":", label="Критерий")
    axes[2, 0].set(title="Абсолютный дрейф четырёх узлов", ylabel="К/мин", yscale="log")
    axes[2, 0].legend(ncol=2)
    for key, label, color in (("heater_w", "Нагреватель", colors[2]),
                              ("fixture_contact_w", "Насадка → stage2", "#117b69"),
                              ("requested_heat_w", "Запрос ВТН", colors[3])):
        axes[2, 1].plot(t, tail[key]*1000, color=color, lw=1.8, label=label)
    axes[2, 1].set(title="Нагрев и контактный поток на хвосте", ylabel="Мощность, мВт")
    axes[2, 1].legend()
    for ax in axes.ravel()[1:]:
        ax.set_xlim(t[0]-.5, stop+1)
    fig.text(.087, .026, "Пунктир по вертикали — сшивка с архивом. Зелёная область — общее окно подтверждения стационара.",
             fontsize=9, color="#465b70")
    fig.savefig(output/"steady-cooldown.png", dpi=165)
    fig.savefig(output/"steady-cooldown.pdf")
    plt.close(fig)


def run(base, archive_path, output):
    calibration = json.loads((base/"calibration.json").read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Нужна калибровка test_only")
    archive = np.genfromtxt(archive_path, names=True, delimiter=",")
    start = np.array([archive[name][-1] for name in TRUTH_COLUMNS])
    masses = np.array([calibration["mass_kg"][name] for name in NODES])
    copper, cooling = TailCopper(), CoupledMap()
    storage = continued_storage(copper, masses[1], calibration["stage2_extra_capacity_j_k"])
    case = calibration["cases"]["loaded"]
    coarse = continue_run(start, copper, storage, masses, cooling, case, 10., 1e-8, 1e-10)
    fine = continue_run(start, copper, storage, masses, cooling, case, 5., 1e-9, 1e-11)
    rows, status, detail, window = coarse
    if not len(rows):
        raise ValueError(f"Нет точки продолжения: {detail}")
    eq = thermal_equilibrium(cooling, case)
    energy = energy_checks(rows, copper, storage, masses)
    numerical = convergence(coarse, fine)
    final_distance = float(np.max(np.abs(rows[-1, 1:5]-eq)))
    data = np.rec.fromarrays(rows.T, names=TAIL_COLUMNS)
    crossings = {}
    for level in (4.2, 4.0):
        indices = np.flatnonzero((data["stage2_k"][:-1] > level) & (data["stage2_k"][1:] <= level))
        crossing = None
        if len(indices):
            j = indices[0]
            crossing = float(np.interp(level, data["stage2_k"][j:j+2][::-1],
                                       data["time_s"][j:j+2][::-1]))
        crossings[str(level)] = crossing
    old_summary = json.loads(archive_path.with_name("summary.json").read_text())
    crossings["4.2"] = old_summary["apiezon"]["stop_event"]["time_s"]
    summary = dict(profile="test_only", status=status, stop_detail=detail,
                   restart_time_s=float(start[0]), stop_time_s=float(rows[-1, 0]),
                   equilibrium_k=dict(zip(NODES, eq.tolist(), strict=True)),
                   final_k=dict(zip(NODES, rows[-1, 1:5].tolist(), strict=True)),
                   final_distance_k=final_distance, crossings_s=crossings, window=window,
                   final_powers_w={name: float(data[name][-1]) for name in TRUTH_COLUMNS[8:15]},
                   energy_checks=energy, convergence=numerical,
                   thresholds=dict(window_s=WINDOW_S, rate_k_min=RATE_LIMIT_K_MIN,
                                   range_k=RANGE_LIMIT_K, balance_w=BALANCE_LIMIT_W))
    output.mkdir(parents=True)
    with (output/"tail.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(TAIL_COLUMNS)
        writer.writerows(rows.tolist())
    write_json(output/"summary.json", summary)
    plot(output, archive, data, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return (status == "steady" and numerical["passed"] and final_distance <= .025
            and abs(energy["stage2_fixture_residual_j"]) <= .1
            and abs(energy["virtual_residual_j"]) <= .1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.base, args.archive, args.output) else 1)
