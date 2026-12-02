"""Compare a virtual Cu–Apiezon N–Cu contact with the archived bridge, offline."""

import argparse
import csv
import json
from math import expm1, isfinite, log, pi
from pathlib import Path

import numpy as np

from contact_mass import ContactScenario
from model import CONTACT_REFERENCE_RESISTANCE_K_W, ColdStorage, HeatDomainError
from report import first_cooling_crossing
from run import (
    HEATER_MAX_W, NODES, OBSERVATION_STEP_S, TRUTH_COLUMNS, integrate, write_json,
)
from temperature_bridge import multiplier, profile_conductance, structured, summarize
from wirths import CoupledMap


AREA_M2 = pi * .073**2 / 4
COLD_EXPONENT = 1.55
COLD_SCALE = .0149 * (73 / 10.2)**2  # Salerno Table 2, rows 112 and 224 N.
# Gmelin et al., MPI 1997, Fig. 72, curve 9. Digitized (K, W/(m² K)).
WARM = ((20.1, 5270), (39.2, 7910), (58.6, 7220), (77.4, 13190),
        (96.6, 14460), (146.4, 17370), (196., 12030), (248.1, 19810), (293., 19040))
LEVELS = (200, 150, 100, 80, 50, 40, 30, 20, 15, 10, 8, 6, 5, 4.5, 4.2, 4.0)


class ApiezonBridge(ContactScenario):
    """Replace only the virtual link with an area-scaled published contact law."""

    def __init__(self):
        super().__init__(CONTACT_REFERENCE_RESISTANCE_K_W)
        self.knots = np.array([4., 6., *(t for t, _ in WARM), 300.])
        cold = COLD_SCALE * self.knots[:2]**COLD_EXPONENT
        warm = np.array([h * AREA_M2 for _, h in WARM])
        exponent = log(warm[-1] / warm[-2]) / log(self.knots[-2] / self.knots[-3])
        upper = warm[-1] * (300. / self.knots[-2])**exponent
        self.values = np.r_[cold, warm, upper]
        self.exponents = np.diff(np.log(self.values)) / np.diff(np.log(self.knots))
        self.integrals = np.r_[0., np.cumsum([
            self.segment_integral(i, right) for i, right in enumerate(self.knots[1:])
        ])]

    def segment(self, temperature):
        if not isfinite(temperature) or not 4. <= temperature <= 300.:
            raise HeatDomainError("Виртуальный контакт Cu–Apiezon N–Cu вне диапазона 4–300 К")
        return min(np.searchsorted(self.knots, temperature, side="right") - 1,
                   len(self.exponents) - 1)

    def conductance(self, temperature):
        i = self.segment(temperature)
        return self.values[i] * (temperature / self.knots[i])**self.exponents[i]

    def segment_integral(self, i, right):
        left = self.knots[i]
        power = self.exponents[i] + 1.
        ratio = log(right / left)
        return self.values[i] * left * expm1(power * ratio) / power

    def primitive(self, temperature):
        i = self.segment(temperature)
        return self.integrals[i] + self.segment_integral(i, temperature)

    def bridge(self, vtn_k, fixture_k):
        return self.primitive(vtn_k) - self.primitive(fixture_k)

    def step_limit(self, temperatures, mass_f, mass_v, fraction=.5):
        tf, tv = temperatures[2:]
        cf, cv = self.specific_heat_capacity(temperatures[2:]) * (mass_f, mass_v)
        return fraction / (self.conductance(tf)/cf + self.conductance(tv)/cv)


def crossing_times(result):
    trace = structured(result)
    times = {}
    for level in LEVELS:
        match = first_cooling_crossing(trace, level, ("time_s",))
        times[str(level)] = match["time_s"] if match else None
    if result[4] is not None:
        times["4.2"] = result[4]["time_s"]
    return times


def convergence(coarse, fine, step, fine_step):
    stride = round(step / fine_step)
    a, b = coarse[0], fine[0][::stride]
    count = min(len(a), len(b))
    np.testing.assert_allclose(a[:count, 0], b[:count, 0], rtol=0, atol=1e-9)
    difference = np.abs(a[:count] - b[:count])
    col = TRUTH_COLUMNS.index
    times_a, times_b = crossing_times(coarse), crossing_times(fine)
    same_levels = all((t is None) == (times_b[key] is None) for key, t in times_a.items())
    events_s = max((abs(t - times_b[key]) for key, t in times_a.items()
                    if t is not None and times_b[key] is not None), default=0.)
    temperature = float(difference[:, 1:5].max())
    request = float(difference[:, col("requested_heat_w")].max())
    energy = float(difference[:, [col("heater_energy_j"), col("requested_heat_energy_j"),
                                  col("cooling_energy_j")]].max())
    return dict(step_s=step, fine_step_s=fine_step, compared_until_s=float(a[count-1, 0]),
                temperature_error_k=temperature, request_error_w=request, energy_error_j=energy,
                crossing_error_s=events_s, same_crossings=same_levels,
                coarse_status=coarse[1], fine_status=fine[1],
                passed=bool(temperature <= .1 and request <= .2 and energy <= 10.
                            and events_s <= 1. and same_levels and coarse[1] == fine[1]))


def compare_reserve(result, archive):
    for key, value in summarize(result).items():
        reference = archive[key]
        if isinstance(value, dict):
            assert value.keys() == reference.keys()
            for level, time in value.items():
                np.testing.assert_allclose(time, reference[level], rtol=0, atol=1e-7)
        elif isinstance(value, (int, float)):
            np.testing.assert_allclose(value, reference, rtol=0, atol=1e-7)
        else:
            assert value == reference, (key, value, reference)


def export(output, name, result, copper, masses, storage, local_conductance):
    trace = structured(result)
    t2, tf, tv = trace["stage2_k"], trace["fixture_k"], trace["vtn_k"]
    h_v = masses[-1] * copper.specific_enthalpy(tv)
    np.testing.assert_allclose(h_v[0] - h_v, trace["requested_heat_energy_j"], rtol=0, atol=1e-6)
    applied, request = trace["heater_w"], trace["requested_heat_w"]
    np.testing.assert_array_equal(applied, np.clip(request, 0., HEATER_MAX_W))
    contact, radiation = trace["fixture_contact_w"], trace["stage2_radiation_w"]
    released_stage2 = trace["stage2_cooling_w"] - contact - radiation
    released_fixture = contact - applied
    deficit = trace["requested_heat_energy_j"] - trace["heater_energy_j"]
    delta = tv - tf
    effective = np.divide(request, delta, out=np.full_like(delta, np.nan), where=delta != 0.)
    capacity = masses[1] * storage.specific_heat_capacity(t2)
    extra = dict(
        vtn_enthalpy_j=h_v, energy_deficit_j=deficit, bridge_effective_w_k=effective,
        bridge_local_or_reference_w_k=local_conductance, contact_conductance_w_k=1/trace["contact_resistance_k_w"],
        stage2_storage_release_w=released_stage2, fixture_storage_release_w=released_fixture,
        stage2_rate_k_s=released_stage2/capacity,
        fixture_external_w=np.zeros(len(trace)),
    )
    with (output / f"{name}.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((*TRUTH_COLUMNS, *extra))
        writer.writerows(zip(*(trace[field] for field in TRUTH_COLUMNS), *extra.values(), strict=True))
    summary = summarize(result)
    peak = int(np.argmax(request))
    limited = np.flatnonzero(trace["limited"] != 0)
    summary.update(
        crossings_s=crossing_times(result), stop_event=result[4],
        temperature_end_k={node: float(trace[field][-1])
                           for node, field in zip(NODES, TRUTH_COLUMNS[1:5], strict=True)},
        peak_request_time_s=float(trace["time_s"][peak]),
        peak_request_temperatures_k={node: float(trace[field][peak])
                                     for node, field in zip(NODES, TRUTH_COLUMNS[1:5], strict=True)},
        first_limited_end_s=float(trace["time_s"][limited[0]]) if len(limited) else None,
        last_limited_end_s=float(trace["time_s"][limited[-1]]) if len(limited) else None,
        sampled_peak_contact_w=float(contact.max()),
        requested_energy_j=float(trace["requested_heat_energy_j"][-1]),
        energy_deficit_j=float(deficit[-1]), sample_count=len(trace),
    )
    return summary


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    old = np.genfromtxt(output / "reserve.csv", names=True, delimiter=",")
    new = np.genfromtxt(output / "apiezon.csv", names=True, delimiter=",")
    blue, amber, purple, green, gray, red = "#1466a8", "#b65414", "#7645a0", "#117b69", "#627487", "#b6374e"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(12.6, 10.2))
    fig.subplots_adjust(left=.09, right=.97, top=.87, bottom=.09, hspace=.65, wspace=.25)
    fig.text(.09, .958, "ВТН с виртуальным контактом Cu–Apiezon N–Cu Ø73 мм",
             fontsize=20, weight="bold", color="#15283d")
    fig.text(.09, .922, "Изотермический старт 300 К  •  синтетическая головка  •  предел нагрева 6 Вт",
             fontsize=11, color=gray)
    limit = new["limited"] != 0

    def draw(ax, fields, title, unit, trace=new, shade=True):
        time = trace["time_s"] / 60
        if shade:
            ax.fill_between(new["time_s"]/60, 0, 1, where=limit,
                            transform=ax.get_xaxis_transform(), color="#fae6eb", alpha=.85)
        for field, label, color, style in fields:
            ax.plot(time, trace[field], label=label, color=color, ls=style, lw=1.8)
        ax.set(xlabel="Время от пуска, мин", ylabel=unit, xlim=(0, 75))
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(color="#dce5ee", linewidth=.65, alpha=.8)
        ax.legend(fontsize=9, loc="best")

    temps = [("stage1_k", "stage1", gray, "--"), ("stage2_k", "stage2", blue, "-"),
             ("fixture_k", "Насадка", amber, "-"), ("vtn_k", "ВТН", purple, "-")]
    draw(axes[0, 0], temps, "Новый контакт · температуры", "К")
    draw(axes[0, 1], temps, "Прежний мост 18→6 мВт/К · температуры", "К", old, shade=False)
    axes[0, 0].set_ylim(0, 314)
    axes[0, 1].set_ylim(0, 314)
    axes[1, 0].axhline(HEATER_MAX_W, color=red, ls=":", lw=1)
    draw(axes[1, 0], [("requested_heat_w", "Запрос ВТН", purple, "-"),
                      ("heater_w", "Подано на насадку", amber, "-")], "Запрос и фактический нагрев", "Вт")
    draw(axes[1, 1], [("fixture_contact_w", "Через стык в stage2", green, "-"),
                      ("stage2_cooling_w", "Отвод stage2", blue, "-"),
                      ("heater_w", "Подано на насадку", amber, "-")], "Потоки у холодной ступени", "Вт")
    draw(axes[2, 0], [("stage1_radiation_w", "Излучение в stage1", gray, "-"),
                      ("stage2_radiation_w", "Излучение в stage2", blue, "-"),
                      ("fixture_external_w", "Приток к насадке", amber, ":")], "Паразитные притоки модели", "Вт")
    draw(axes[2, 1], [("bridge_effective_w_k", "Виртуальный контакт · поток / перепад", purple, "-"),
                      ("contact_conductance_w_k", "Физический стык · 1/КТС", green, "-")],
         "Проводимости двух разных контактов", "Вт/К")
    axes[2, 1].set_yscale("log")
    fig.text(.09, .029, "Розовый фон — насыщение. Температура ВТН рассчитана по запросу и относится к идеальной эмуляции.",
             fontsize=9, color=gray)
    fig.savefig(output / "time-comparison.png", dpi=170)

    detail, (a, b) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    detail.subplots_adjust(left=.09, right=.97, top=.78, bottom=.20, wspace=.26)
    detail.text(.09, .94, "Расхождение в энергии и ход stage2", fontsize=20, weight="bold", color="#15283d")
    draw(a, [("stage2_k", "Виртуальный контакт Ø73 мм", blue, "-")], "Холодная часть траектории", "К")
    a.plot(old["time_s"]/60, old["stage2_k"], color=gray, ls="--", lw=1.8, label="Прежний мост")
    a.set(xlim=(35, 75), ylim=(0, 105))
    a.legend(fontsize=9)
    # Plot energy in kJ so the magnitude can be read directly.
    energy = new.copy()
    for field in ("requested_heat_energy_j", "heater_energy_j", "energy_deficit_j"):
        energy[field] /= 1000
    draw(b, [("requested_heat_energy_j", "Запрошено", purple, "-"),
             ("heater_energy_j", "Подано", amber, "-"),
             ("energy_deficit_j", "Недодано", red, "--")], "Сколько энергии воспроизвёл нагреватель", "кДж", energy)
    detail.text(.09, .055, "Розовый фон — интервалы, в которых запрос вышел за пределы нагревателя.", fontsize=9, color=gray)
    detail.savefig(output / "time-energy.png", dpi=170)
    with PdfPages(output / "time-comparison.pdf") as pdf:
        pdf.savefig(fig)
        pdf.savefig(detail)
    plt.close("all")


def run(base, audit, output):
    calibration = json.loads((base / "calibration.json").read_text())
    archive = json.loads(audit.read_text())
    if calibration["profile"] != "test_only" or archive["profile"] != "test_only":
        raise ValueError("Нужны архивы test_only")
    nominal = archive["reserve"]["nominal"]
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    case = calibration["cases"]["loaded"]
    cooling, copper = CoupledMap(), ApiezonBridge()
    original = ContactScenario(CONTACT_REFERENCE_RESISTANCE_K_W)
    storage = ColdStorage(copper, masses[1], calibration["stage2_extra_capacity_j_k"])
    warm, upper = nominal["warm_conductance_w_k"], nominal["taper_upper_k"]
    reserve = integrate(original, cooling, masses, case, OBSERVATION_STEP_S, storage,
                        bridge_multiplier=multiplier(warm, upper))
    compare_reserve(reserve, nominal)
    step = OBSERVATION_STEP_S
    mass_f, mass_v = masses[2:]

    def simulate(observation_step, fraction):
        return integrate(
            copper, cooling, masses, case, observation_step, storage,
            additional_step_limit=lambda temperatures: copper.step_limit(
                temperatures, mass_f, mass_v, fraction),
        )

    checks = []
    for fraction in (.5, .25, .125):
        coarse = simulate(step, fraction)
        fine = simulate(step/2, fraction)
        internal = simulate(step, fraction/2)
        grid_check = convergence(coarse, fine, step, step/2)
        internal_check = convergence(coarse, internal, step, step)
        check = dict(step_fraction=fraction, observation_grid=grid_check,
                     halved_internal_limit=internal_check,
                     passed=grid_check["passed"] and internal_check["passed"])
        checks.append(check)
        print(check, flush=True)
        if check["passed"]:
            break
    output.mkdir(parents=True)
    old_local = np.array([
        profile_conductance(t, warm, upper) for t in structured(reserve)["stage2_k"]
    ])
    trace = structured(coarse)
    new_local = np.array([copper.conductance(t) for t in (trace["vtn_k"] + trace["fixture_k"])/2])
    metrics = dict(profile="test_only", contact_area_m2=AREA_M2, convergence=checks,
                   reserve=export(output, "reserve", reserve, original, masses, storage, old_local),
                   apiezon=export(output, "apiezon", coarse, copper, masses, storage, new_local))
    write_json(output / "summary.json", metrics)
    plot(output)
    return check["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.base, args.audit, args.output) else 1)
