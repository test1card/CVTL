"""Compare ideal heating with archived 6 W, then evaluate cooling from observations."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from mass_steady import (
    COLUMNS, EXTENSION_LIMIT_W, FIXTURE_KG, MASSES_KG, EqualContacts, ExtendedMap, refinement, simulate, summarize,
)
from model import radiation
from run import NODES, rates, write_json
from steady_tail import continued_storage, thermal_equilibrium
from wirths import CoupledMap, OutsideMap, _TemperatureGrid


class WarmMap(ExtendedMap):
    """Complete the warm load strips for this synthetic scenario only."""

    def __init__(self, strict, lower=40.):
        super().__init__(strict)
        left_p2 = np.arange(50., 70.25, .25)
        right_p2 = np.linspace(50., 60., 81)
        left_p1, right_p1 = np.arange(71.), np.arange(100., 201.)

        def edge_delta(p1, p2, measured):
            boundary = strict.forward(p1, 50.)
            if measured:
                return np.array([strict.forward(p1, p) - boundary for p in p2])
            slope = (boundary - strict.forward(p1, lower))/(50.-lower)
            return (p2[:, None]-50.)*slope

        def patch(p1, p2, left_measured, right_measured):
            base = np.array([strict.forward(p, 50.) for p in p1])
            x = ((p1-p1[0])/(p1[-1]-p1[0]))[:, None, None]
            temperatures = (base[:, None, :]
                            + (1-x)*edge_delta(p1[0], p2, left_measured)
                            + x*edge_delta(p1[-1], p2, right_measured))
            loads = np.stack(np.meshgrid(p1, p2, indexing="ij"), axis=-1)
            return _TemperatureGrid(loads, temperatures), temperatures

        left, temperatures = patch(left_p1, left_p2, False, True)
        right, _ = patch(right_p1, right_p2, True, False)
        self.patches = (left, right)
        self.edges = tuple(np.vstack((edge, temperatures[i, 1:]))
                           for i, edge in enumerate(self.edges))
        self.p2 = np.r_[self.p2, left_p2[1:]]
        if any(np.any(np.diff(edge[:, 1]) <= 0) for edge in self.edges):
            raise ValueError("Тёплая граница должна монотонно расти по T2")

    def sample(self, t1, t2):
        try:
            b1, b2 = self.strict.power(t1, t2)
            return b1, b2, 0, b1
        except OutsideMap:
            for patch in self.patches:
                powers = patch.power(t1, t2)
                if powers is not None:
                    return *powers, 2, powers[0]
            # Preserve the same low-stage1 continuation using the expanded rows.
            t0, p0, t_at_1, p_at_1 = self.edge_at(t2)
            if not np.isfinite(t1) or not t_at_1 > t0 or t1 > t0 + 1e-10:
                raise
            b1 = min(0., (t1-t0)/(t_at_1-t0))
            b2 = p0 + b1*(p_at_1-p0)
            if b1 < -EXTENSION_LIMIT_W or not 0. <= b2 <= self.p2[-1]:
                raise OutsideMap(f"Продолжение вне коридора: B1={b1:.6g}, B2={b2:.6g} Вт")
            return b1, b2, 3 if p0 > 50. or p_at_1 > 50. else 1, b1


class ContactVariation(EqualContacts):
    """Vary the physical interface only; the virtual one retains the same law."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def contact(self, stage2_k, fixture_k):
        preload, resistance, flow = super().contact(stage2_k, fixture_k)
        return preload, resistance/self.factor, flow*self.factor


HORIZON_S = 168 * 3600
CADENCE_S = 6
VARIANTS = [(m, name, slope, factor) for m in MASSES_KG for name, slope, factor in
            (("ideal", 40., 1.), ("fine", 40., 1.), ("warm30", 30., 1.))]
VARIANTS += [(10, "contact-half", 40., .5), (10, "contact-double", 40., 2.)]
OBS = ("time_s", "stage1_k", "stage2_k", "fixture_k", "heater_energy_j")


def case_run(calibration, mass, name, slope, factor, output):
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    masses[2:] = FIXTURE_KG, mass
    copper = ContactVariation(factor)
    strict = CoupledMap()
    cooling = WarmMap(strict, slope)
    case = calibration["cases"]["loaded"]
    storage = continued_storage(copper, masses[1], calibration["stage2_extra_capacity_j_k"])
    equilibrium = thermal_equilibrium(strict, case)
    options = (30., 1e-7, 1e-9) if name == "ideal" else (15., 1e-8, 1e-10)
    result = simulate(copper, storage, masses, cooling, case, *options, heater_ceiling_w=None,
                      horizon_s=HORIZON_S, cadence_s=CADENCE_S)
    data, summary = summarize(result, copper, storage, masses, equilibrium)
    intervals = np.diff(data["time_s"])
    mask = data["map_extended"][1:].astype(int)
    summary["warm_extension_s"] = int(intervals[mask & 2 != 0].sum())
    summary["low_stage1_extension_s"] = int(intervals[mask & 1 != 0].sum())
    summary["equilibrium_k"] = dict(zip(NODES, equilibrium.tolist(), strict=True))
    for f, cols in (("trace", COLUMNS), ("observations", OBS)):
        with (output / f"{mass}-{name}-{f}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(cols)
            writer.writerows(zip(*(data[k] for k in cols), strict=True))
    write_json(output/f"{mass}-{name}.json", summary)
    print(mass, name, summary["status"], summary["stop_time_s"], summary["stop_detail"], flush=True)


def trajectories(calibration, output):
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(case_run, calibration, *variant, output) for variant in VARIANTS]
        for job in futures:
            job.result()


def read_case(output, mass, name):
    path = output/f"{mass}-{name}"
    data = np.genfromtxt(str(path)+"-trace.csv", names=True, delimiter=",")
    return data, json.loads(path.with_suffix(".json").read_text())


def checks(ideal, fine, summary, refined):
    a = np.column_stack([ideal[k] for k in COLUMNS])
    b = np.column_stack([fine[k] for k in COLUMNS])
    result = refinement((a, summary["status"], None, None), (b, refined["status"], None, None))
    result["passed"] = (result["same_status"] and result["temperature_k"] <= .01
                        and result["balance_w"] <= .02 and result["energy_j"] <= 10
                        and result["stop_time_s"] <= 12)
    return result


def budget_windows(obs, copper, storage, masses, area):
    """Estimate Q2 from public observations only, on disjoint full 12 s windows."""
    time = obs["time_s"]
    if len(time) < 2:
        raise ValueError("Нужно не менее двух отсчётов для оконной оценки")
    cadence = float(time[1] - time[0])
    if cadence <= 0 or not np.isfinite(cadence):
        raise ValueError("Шаг наблюдения должен быть положительным")
    steps = round(12. / cadence)
    if steps < 1 or not np.isclose(steps * cadence, 12.):
        raise ValueError("Шаг наблюдения должен делить окно 12 с")
    np.testing.assert_allclose(np.diff(time), cadence, atol=1e-8, rtol=0)
    left = np.arange(0, len(time) - steps, steps)
    if not len(left):
        raise ValueError("Нет полных окон 12 с")
    index = left[:, None] + np.arange(steps + 1)
    begin, end = time[left], time[left + steps]
    elapsed = end - begin
    t1, t2, tf = (obs[name][index] for name in ("stage1_k", "stage2_k", "fixture_k"))
    heater_energy = obs["heater_energy_j"]
    heater = (heater_energy[left + steps] - heater_energy[left]) / elapsed

    def average(values, mask=slice(None)):
        return np.trapezoid(values, time[index[mask]], axis=1) / elapsed[mask]

    def storage_release(temperature, material, mass, mask=slice(None)):
        endpoints = temperature[:, [0, -1]]
        return -mass * np.diff(material.specific_enthalpy(endpoints), axis=1)[:, 0] / elapsed[mask]

    h2 = storage_release(t2, storage, masses[1])
    hf = storage_release(tf, copper, masses[2])
    rad = average(radiation(t2, area))
    nominal = heater + rad + h2 + hf

    def offset_shifts(temperature, material, mass, include_radiation=False):
        """Treat a channel bias as one constant over the entire window."""
        extremes = []
        for offset in (-.010, .010):
            shifted = temperature + offset
            valid = ((shifted.min(axis=1) >= material.grid_k[0])
                     & (shifted.max(axis=1) <= material.grid_k[-1]))
            delta = np.full(len(left), np.nan)
            base = h2 if include_radiation else hf
            delta[valid] = storage_release(shifted[valid], material, mass, valid) - base[valid]
            if include_radiation:
                delta[valid] += average(radiation(shifted[valid], area), valid) - rad[valid]
            extremes.append(delta)
        return extremes

    def timing_shift(offset):
        """Move the heater energy endpoints relative to the temperature timestamps."""
        valid = (begin + offset >= time[0]) & (end + offset <= time[-1])
        delta = np.full(len(left), np.nan)
        delta[valid] = ((np.interp(end[valid] + offset, time, heater_energy)
                         - np.interp(begin[valid] + offset, time, heater_energy))
                        / elapsed[valid] - heater[valid])
        return delta

    sources = {
        "stage2_enthalpy": (-.1 * h2, .1 * h2),
        "fixture_enthalpy": (-.1 * hf, .1 * hf),
        "radiation": (-rad, rad),
        "heater": (-.005 * heater, .005 * heater),
        "stage2_offset": offset_shifts(t2, storage, masses[1], include_radiation=True),
        "fixture_offset": offset_shifts(tf, copper, masses[2]),
        "timing": (timing_shift(-.373), timing_shift(.373)),
    }
    # One-factor corner excursions are added for a scenario budget. This is
    # neither a probability interval nor a bound on interactions between errors.
    shifts = {name: (np.minimum(np.minimum(a, b), 0.), np.maximum(np.maximum(a, b), 0.))
              for name, (a, b) in sources.items()}
    lower = sum(a for a, _ in shifts.values())
    upper = sum(b for _, b in shifts.values())
    width = upper - lower
    complete = np.isfinite(width)

    # For a separate single-stage estimate use the assumed contact law and
    # temperature observations, not the hidden generator's contact telemetry.
    contact_trace = np.fromiter(
        (copper.bridge(t_fixture, t_stage2)
         for t_fixture, t_stage2 in zip(obs["fixture_k"], obs["stage2_k"], strict=True)),
        dtype=float, count=len(obs),
    )
    contact = average(contact_trace[index])
    contact_lo = np.minimum(-.5 * contact, contact)
    contact_hi = np.maximum(-.5 * contact, contact)
    result = {
        "begin_s": begin,
        "end_s": end,
        "mid_stage1_k": average(t1),
        "mid_stage2_k": average(t2),
        "min_stage2_k": t2.min(axis=1),
        "max_stage2_k": t2.max(axis=1),
        "nominal_w": nominal,
        "heater_w": heater,
        "radiation_w": rad,
        "stage2_release_w": h2,
        "fixture_release_w": hf,
        "scenario_lower_w": nominal + lower,
        "scenario_upper_w": nominal + upper,
        "scenario_width_w": width,
        "scenario_complete": complete,
        "other_heat_per_0p1w_w": np.full(len(left), .1),
        "contact_combined_width_w": np.zeros(len(left)),
        "contact_nominal_w": contact,
        "stage2_only_nominal_w": rad + h2 + contact,
        "contact_stage2_only_lower_shift_w": contact_lo,
        "contact_stage2_only_upper_shift_w": contact_hi,
        "contact_stage2_only_width_w": contact_hi - contact_lo,
    }
    for name, (a, b) in shifts.items():
        source_width = b - a
        result[f"{name}_lower_shift_w"] = a
        result[f"{name}_upper_shift_w"] = b
        result[f"{name}_halfwidth_w"] = .5 * source_width
        result[f"{name}_share"] = np.divide(source_width, width, out=np.full(len(left), np.nan),
                                             where=complete & (width > 0))
    return result


SOURCES = (
    "stage2_enthalpy", "fixture_enthalpy", "radiation", "heater",
    "stage2_offset", "fixture_offset", "timing",
)
CHECKPOINTS = (150, 50, 20, 6)


def select_windows(budget):
    complete = np.flatnonzero(budget["scenario_complete"])
    if not len(complete):
        raise ValueError("Нет окон с полным бюджетом")
    windows = {}
    for target in CHECKPOINTS:
        i = complete[np.argmin(np.abs(budget["mid_stage2_k"][complete] - target))]
        if abs(budget["mid_stage2_k"][i] - target) <= max(.1, .05*target):
            windows[str(target)] = {key: values[i].item() for key, values in budget.items()}
    return windows


def evaluate_budget(output, obs, truth, label, copper, storage, masses, area):
    estimate = budget_windows(obs, copper, storage, masses, area)
    path = output / f"{label}-estimate.csv"

    def save(file, data):
        with file.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(data)
            writer.writerows(zip(*data.values(), strict=True))

    save(path, estimate)
    digest = sha256(path.read_bytes()).hexdigest()
    # Truth is joined only after writing the independent estimate.
    np.testing.assert_array_equal(obs["time_s"], truth["time_s"])
    begin = np.searchsorted(truth["time_s"], estimate["begin_s"])
    end = np.searchsorted(truth["time_s"], estimate["end_s"])
    elapsed = estimate["end_s"]-estimate["begin_s"]
    exact = (truth["cooling_energy_j"][end] - truth["cooling_energy_j"][begin])/elapsed
    changes = np.cumsum(truth["map_extended"] != 0)
    estimate["truth_w"] = exact
    estimate["error_w"] = estimate["nominal_w"]-exact
    estimate["map_extended"] = changes[end]-changes[begin] + (truth["map_extended"][begin] != 0) > 0
    save(output/f"{label}-score.csv", estimate)
    error = estimate["error_w"]
    result = dict(estimate_sha256=digest, windows=len(error), rmse_w=float(np.sqrt(np.mean(error**2))),
                  max_abs_error_w=float(np.max(np.abs(error))), checkpoints=select_windows(estimate))
    return estimate, result


def plateau_close(result):
    return (result["status"] == "steady" and result["final_distance_k"] <= .025
            and max(abs(result["energy"][key]) for key in
                    ("stage2_fixture_residual_j", "virtual_residual_j")) <= .1)


def old_comparison(old, mass, traces):
    reference = json.loads((old/"summary.json").read_text())["cases"][str(mass)]
    assert traces["time_s"][0] == 0.
    assert traces["time_s"][-1] == reference["stop_time_s"]
    assert np.all(traces["heater_w"] <= 6.)
    assert traces["heater_w"].max() == reference["peak_applied_w"]
    np.testing.assert_allclose(traces["heater_energy_j"][-1], reference["heater_energy_j"], atol=1e-10)
    return {key: reference[key] for key in
            ("stop_time_s", "crossings_s", "peak_applied_w", "heater_energy_j")}


def evaluate(base, old_dir, output):
    calibration = json.loads((base/"calibration.json").read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Нужна калибровка test_only")
    copper = EqualContacts()
    masses = np.array([calibration["mass_kg"][node] for node in NODES])
    masses[2] = FIXTURE_KG
    storage = continued_storage(copper, masses[1], calibration["stage2_extra_capacity_j_k"])
    area = calibration["cases"]["loaded"]["stage2_area_m2"]
    old, new, budgets, summaries = {}, {}, {}, {}
    strict = CoupledMap()
    for mass in MASSES_KG:
        masses[-1] = mass
        old[mass] = np.genfromtxt(old_dir/f"mass-{mass}-signed.csv", names=True, delimiter=",")
        # Exercise the unchanged default path against a held-out part of the archive.
        for row in old[mass][::251]:
            t1,t2,tf,tv = (row[f"{node}_k"] for node in NODES)
            state = np.r_[copper.specific_enthalpy(t1), storage.specific_enthalpy(t2),
                          copper.specific_enthalpy([tf,tv]), np.zeros(3)]
            if row["map_extended"] == 0:
                derived = rates(state, copper, strict, masses, calibration["cases"]["loaded"], storage)
                np.testing.assert_allclose(derived[2][:7], [row[name] for name in COLUMNS[8:15]],
                                           rtol=0, atol=1e-8)
        new[mass], ideal = read_case(output, mass, "ideal")
        fine_data, fine = read_case(output, mass, "fine")
        _, alternate = read_case(output, mass, "warm30")
        obs = np.genfromtxt(output/f"{mass}-ideal-observations.csv", names=True, delimiter=",")
        budgets[mass], nominal_budget = evaluate_budget(
            output, obs, new[mass], f"{mass}-ideal", copper, storage, masses, area,
        )
        _, old_budget = evaluate_budget(
            output, old[mass][list(OBS)], old[mass], f"{mass}-6w", copper, storage, masses, area,
        )
        summaries[mass] = dict(
            ideal=ideal, refined=fine, warm30=alternate,
            old=old_comparison(old_dir, mass, old[mass]),
            convergence=checks(new[mass], fine_data, ideal, fine),
            budget=nominal_budget, old_budget=old_budget,
        )

    masses[-1] = 10
    for factor in ("contact-half", "contact-double"):
        trace, summary = read_case(output, 10, factor)
        obs = np.genfromtxt(output/f"10-{factor}-observations.csv", names=True, delimiter=",")
        _, budget = evaluate_budget(output, obs, trace, f"10-{factor}", copper, storage, masses, area)
        summaries[10][factor] = dict(result=summary, checkpoints=budget["checkpoints"])
    write_json(output/"summary.json", summaries)
    plot_comparison(output, old, new, summaries)
    plot_budget(output, budgets)
    return (all(s["convergence"]["passed"] and all(plateau_close(s[k]) for k in
                ("ideal", "refined", "warm30")) for s in summaries.values())
            and all(plateau_close(summaries[10][k]["result"])
                    for k in ("contact-half", "contact-double")))


def plot_comparison(output, old, new, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ("stage1_k", "stage2_k", "fixture_k", "vtn_k")
    colors = ("#566e85", "#1867a4", "#bc591b", "#8851a7")
    labels = ("stage1", "stage2", "Насадка", "ВТН")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8))
    fig.subplots_adjust(left=.07, right=.98, bottom=.13, top=.79, wspace=.30, hspace=.52)
    fig.text(.07,.94,"ВТН 1, 10 и 100 кг · эффект полной подачи",fontsize=24,weight="bold")
    fig.text(.07,.887,"Сплошные линии — идеальная подача · пунктир — архив с пределом 6 Вт · ось времени в часах",
             color="#465b70",fontsize=11)
    for j, mass in enumerate(MASSES_KG):
        summary = summaries[mass]["ideal"]
        time = new[mass]["time_s"]/3600
        for ax in axes[:,j]:
            extended = new[mass]["map_extended"] != 0
            ax.fill_between(time, 0, 1, where=extended, transform=ax.get_xaxis_transform(),
                            color="#f5e5ed", lw=0)
            ax.grid(color="#dce5ee",lw=.7)
            ax.set_axisbelow(True)
            ax.set_xlim(0, max(time[-1], old[mass]["time_s"][-1]/3600)*1.02)
            ax.set_xlabel("Время от старта, ч")
        t,p = axes[:,j]
        t.set_title(f"{mass} кг · стационар {summary['stop_time_s']/3600:.2f} ч",loc="left",weight="bold")
        for field,color,label in zip(fields,colors,labels,strict=True):
            t.plot(time,new[mass][field],color=color,label=label,lw=1.6)
            t.plot(old[mass]["time_s"]/3600,old[mass][field],color=color,ls="--",lw=1.05,alpha=.75)
        t.set_yscale("log")
        t.set_yticks((3,10,30,100,300),labels=("3","10","30","100","300"))
        t.set_ylim(2.75,330)
        p.plot(time,new[mass]["heater_w"],color=colors[2],lw=2,label="Нагрев без потолка")
        p.plot(time,new[mass]["stage2_cooling_w"],color=colors[1],lw=1.35,label="Отвод stage2")
        p.plot(old[mass]["time_s"]/3600,old[mass]["heater_w"],color=colors[2],ls="--",lw=1.3,
               label="Нагрев с пределом")
        p.set_ylim(-.5,66)
    axes[0,0].set_ylabel("Температура, К")
    axes[1,0].set_ylabel("Мощность, Вт")
    axes[0,0].legend(frameon=False,fontsize=8,ncol=2)
    axes[1,0].legend(frameon=False,fontsize=8)
    fig.text(.07,.041,"Розовая область — сценарное продолжение карты. Масштаб времени свой для каждой массы.",
             fontsize=9,color="#465b70")
    fig.savefig(output/"unlimited-comparison.png",dpi=155)
    fig.savefig(output/"unlimited-comparison.pdf")
    plt.close(fig)


def plot_budget(output, budgets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("Энтальпия stage2", "Энтальпия насадки", "Излучение",
             "Энергия нагрева", "Смещение T₂", "Смещение Tф", "Синхронизация")
    fig, axes = plt.subplots(2,3,figsize=(14,7.8))
    fig.subplots_adjust(left=.08,right=.98,bottom=.16,top=.80,hspace=.55,wspace=.30)
    fig.text(.08,.94,"Откуда берётся неопределённость отвода stage2",fontsize=22,weight="bold")
    fig.text(.08,.883,"Без потолка · 12-секундные окна · ширины по сценарным отклонениям входов",
             fontsize=11,color="#465b70")
    for j,(mass,d) in enumerate(budgets.items()):
        mask = d["scenario_complete"] & (d["mid_stage2_k"] >= 3.)
        idx = np.flatnonzero(mask)
        idx = idx[np.argsort(d["mid_stage2_k"][idx])]
        t = d["mid_stage2_k"][idx]
        stack = [2*d[f"{name}_halfwidth_w"][idx] for name in SOURCES]
        a,b=axes[:,j]
        a.stackplot(t,*stack,labels=names,colors=("#2675ad","#a34b88","#d18b27","#6784a2","#299582","#96b755","#b6a8c4"))
        a.set_title(f"{mass} кг",loc="left",weight="bold")
        b.plot(t,d["contact_stage2_only_width_w"][idx],color="#80449d",label="Баланс одной stage2")
        b.axhline(0,color="#117b69",lw=2,label="Баланс с насадкой")
        for ax in (a,b):
            ax.set_xscale("log")
            ax.set_xlim(300,3)
            ax.set_xlabel("Средняя T₂ окна, К")
            ax.grid(color="#dce5ee",lw=.7,alpha=.8)
            ax.set_axisbelow(True)
    axes[0,0].set_ylabel("Ширина бюджета, Вт")
    axes[1,0].set_ylabel("Вклад КТС, Вт")
    axes[0,0].legend(frameon=False,fontsize=7,ncol=2,loc="upper center")
    axes[1,0].legend(frameon=False,fontsize=8)
    fig.text(.08,.048,"КТС ×0,5–2 показан отдельно. Доли описывают сумму сценарных ширин, уровень доверия им не назначен.",
             fontsize=9,color="#465b70")
    fig.savefig(output/"uncertainty.png",dpi=155)
    fig.savefig(output/"uncertainty.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    calibration = json.loads((args.base/"calibration.json").read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Нужна калибровка test_only")
    args.output.mkdir(parents=True)
    trajectories(calibration,args.output)
    raise SystemExit(0 if evaluate(args.base,args.old,args.output) else 1)
