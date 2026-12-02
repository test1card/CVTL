"""Offline protocol pilot on the coupled Wirths cooldown model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from math import hypot
import multiprocessing
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import scipy
from scipy.integrate import solve_ivp

from mass_steady import FIXTURE_KG, EqualContacts
from model import HeatDomainError, _integral, cold_balance, cold_storage_weight, radiation
from run import applied_heater
from steady_tail import BALANCE_LIMIT_W, RATE_LIMIT_K_MIN, RANGE_LIMIT_K, WINDOW_S, continued_storage
from unlimited import WarmMap
from wirths import CoupledMap, OutsideMap


TICK_S = 2.
OBS_STEP_S = .4
APERTURE_S = .10
IV_APERTURE_S = .021
HORIZON_S = 12 * 3600
COMMON_S = 150 * 60
GUARD_K = 3 * hypot(.005, .009) + 4 * .002 + .005
ZONES = (
    (300., 150., 10.), (150., 50., 5.), (50., 30., 2.), (30., 20., 2.),
    (20., 10., 1.), (10., 6., .5), (6., 4.2, .2), (4.2, 4., .1), (4., 2.8, .1),
)
PACE_CENTERS = [(high + low) / 2 for high, low, _ in reversed(ZONES)]
PACE_WIDTHS = [width - 2 * GUARD_K for _, _, width in reversed(ZONES)]
PHYSICAL = ("stage1", "stage2", "fixture")
FLOW_KEYS = (
    "stage1_cooling_energy_j", "cooling_energy_j", "contact_energy_j",
    "stage1_radiation_energy_j", "stage2_radiation_energy_j", "fixture_radiation_energy_j",
    "virtual_bridge_energy_j", "hidden_exchange_energy_j",
)
APERTURE_NODES, APERTURE_WEIGHTS = np.polynomial.legendre.leggauss(3)
# Recover the cubic Radau interpolant from the endpoint and two interior samples.
CUBIC_COEFFICIENTS = np.linalg.inv(np.vander([0., 1/3, 2/3, 1.], 4))


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    contact: float = 1.
    radiation: float = 1.
    missing: bool = False
    storage: float = 1.
    fixture_area: float = 0.


@dataclass(frozen=True)
class Protocol:
    name: str
    family: str
    amplitude: float = 0.
    mass: float = 0.
    conductance: float = 0.


class PilotModel:
    def __init__(self, calibration, scenario, protocol, hidden=(0., 0.), *, cooling=None):
        if calibration["profile"] != "test_only":
            raise ValueError("Нужна калибровка test_only")
        if protocol.family not in ("free", "profile", "rate", "vtn"):
            raise ValueError(f"Неизвестный протокол {protocol.family}")
        self.copper = EqualContacts()
        self.cooling = WarmMap(CoupledMap()) if cooling is None else cooling
        masses = calibration["mass_kg"]
        self.nodes = list(PHYSICAL)
        self.masses = [masses["stage1"], masses["stage2"], FIXTURE_KG]
        self.virtual = protocol.family == "vtn"
        self.hidden = bool(hidden[0])
        self.tau = hidden[1]
        self.contact = scenario.contact
        self.bridge_scale = protocol.conductance / self.copper.conductance(293.)
        amplitude = calibration["stage2_extra_capacity_j_k"] * scenario.storage
        self.storage = continued_storage(self.copper, self.masses[1], amplitude * (1 - hidden[0]))
        loaded = calibration["cases"]["loaded"]
        self.areas = np.array([
            loaded["stage1_area_m2"] * scenario.radiation,
            loaded["stage2_area_m2"] * scenario.radiation,
            scenario.fixture_area,
        ])
        grid = self.copper.grid_k
        self.grid = grid
        enthalpy = [self.copper.enthalpy, self.storage.enthalpy, self.copper.enthalpy]
        capacity = [self.copper.heat_capacity, self.storage.heat_capacity, self.copper.heat_capacity]
        if self.virtual:
            self.nodes.append("vtn")
            self.masses.append(protocol.mass)
            enthalpy.append(self.copper.enthalpy)
            capacity.append(self.copper.heat_capacity)
        if self.hidden:
            self.nodes.append("hidden")
            self.masses.append(1.)
            self.hidden_capacity = amplitude * hidden[0] * cold_storage_weight(grid)
            enthalpy.append(_integral(grid, self.hidden_capacity))
            capacity.append(self.hidden_capacity)
        self.masses = np.asarray(self.masses)
        if (np.any(self.masses <= 0.) or (self.virtual and self.bridge_scale <= 0.)
                or (self.hidden and self.tau <= 0.) or self.contact <= 0.):
            raise ValueError("Неположительный параметр синтетической модели")
        self.enthalpies = [mass * (h - h[0]) for mass, h in zip(self.masses, enthalpy, strict=True)]
        self.capacities = np.asarray(capacity) * self.masses[:, None]

    def temperatures(self, enthalpy, *, check=True):
        if check and any((not np.isfinite(h) or h < -1e-9 or h > table[-1] + 1e-9)
                         for h, table in zip(enthalpy, self.enthalpies, strict=True)):
            raise HeatDomainError("Энтальпия вне области свойств пилота")
        return np.array([np.interp(h, table, self.grid)
                         for h, table in zip(enthalpy, self.enthalpies, strict=True)])

    def bridge(self, vtn_k, fixture_k):
        return self.bridge_scale * self.copper.bridge(vtn_k, fixture_k)

    def powers(self, state, heater, observed_fixture):
        t1, t2, tf, *extra = self.temperatures(state[:len(self.nodes)])
        q1, q2 = self.cooling.power(t1, t2)
        contact = self.contact * self.copper.contact(t2, tf)[2]
        r1, r2, rf = radiation(np.array([t1, t2, tf]), self.areas)
        virtual_flow = self.bridge(extra[0], observed_fixture) if self.virtual else 0.
        hidden_flow = 0.
        if self.hidden:
            hidden_k = extra[-1]
            conductance = np.interp((t2 + hidden_k) / 2, self.grid, self.hidden_capacity) / self.tau
            hidden_flow = conductance * (hidden_k - t2)
        stage2, fixture = cold_balance(q2, contact, heater, r2)
        changes = [r1 - q1, stage2 + hidden_flow, fixture + rf]
        if self.virtual:
            changes.append(-virtual_flow)
        if self.hidden:
            changes.append(-hidden_flow)
        return np.asarray([*changes, q1, q2, contact, r1, r2, rf, virtual_flow, hidden_flow])

    def net_energy(self, integrals, heater_energy):
        q1, q2, contact, r1, r2, rf, virtual, hidden = integrals
        values = [r1 - q1, contact + r2 + hidden - q2, heater_energy + rf - contact]
        if self.virtual:
            values.append(-virtual)
        if self.hidden:
            values.append(-hidden)
        return np.asarray(values)


def plateau_metrics(temperatures, min_k, max_k, net_energy_j):
    time_min = (np.arange(WINDOW_S + 1) - WINDOW_S / 2) / 60.
    slope = time_min @ temperatures / (time_min @ time_min)
    span = max_k - min_k
    mean = net_energy_j / WINDOW_S
    passed = ((np.abs(slope) <= RATE_LIMIT_K_MIN) & (span <= RANGE_LIMIT_K)
              & (np.abs(mean) <= BALANCE_LIMIT_W))
    return dict(slope_k_min=slope, range_k=span, mean_balance_w=mean, passed=passed)


def delivered_temperature(time_s, obs):
    times, delivery = obs["time_s"], obs["temperature_delivery_s"]
    available = (delivery <= time_s + 1e-10) & (times >= time_s - 6.)
    indices = np.flatnonzero(available & np.isfinite(obs["stage2_k"]) & np.isfinite(obs["fixture_k"]))
    if not len(indices) or time_s - times[indices[-1]] > 2.:
        return np.empty(0, dtype=int)
    return indices


def command_request(time_s, obs, protocol, model, vtn_k):
    if protocol.family == "free":
        return 0.
    indices = delivered_temperature(time_s, obs)
    if not len(indices):
        return 0.
    t2 = obs["stage2_k"][indices[-1]]
    if protocol.family == "profile":
        return float(protocol.amplitude * np.interp(
            t2, [2.8, 4., 6., 10., 20., 30., 50., 150., 300.],
            [0., .02, .06, .15, .5, 1., 1., .25, 0.], left=0., right=0.))
    if protocol.family == "rate":
        if len(indices) < 3:
            return 0.
        times = obs["time_s"][indices]
        centered = times - times.mean()
        rate = -(centered @ obs["stage2_k"][indices]) / (centered @ centered)
        reference = .72 * np.interp(t2, PACE_CENTERS, PACE_WIDTHS) / 12.
        return float(protocol.amplitude * max(0., rate / reference - 1.))
    fixture = obs["fixture_k"][indices[-1]]
    if not model.grid[0] <= fixture <= model.grid[-1]:
        return 0.
    return float(model.bridge(vtn_k, fixture))


def heater_command(request_w, previous_w):
    target = applied_heater(request_w, 30.)
    return float(min(previous_w + 4., max(previous_w - 4., target)))


def observation_grid(scenario, horizon_s):
    count = round(horizon_s / OBS_STEP_S) + 1
    time = np.arange(count) * OBS_STEP_S
    index = np.arange(count)
    offsets, temperature_noise, electrical_noise = np.random.SeedSequence(scenario.seed).spawn(3)
    rng = np.random.default_rng(offsets)
    biases = rng.normal(0., .005) + rng.normal(0., .009, size=3)
    drift = rng.uniform(-.005, .005) * np.minimum(time / COMMON_S, 1.)
    iv_bias = rng.uniform(-.0025, .0025, size=2)
    noise_t = np.random.default_rng(temperature_noise).normal(0., .002, size=(count, 3))
    noise_t += biases + drift[:, None]
    noise_iv = np.random.default_rng(electrical_noise).normal(0., .0005, size=(count, 2))
    noise_iv += 1. + iv_bias
    missing = scenario.missing & ((index + 1) % 97 == 0)
    temp_delay = np.where(scenario.missing & ((index + 1) % 20 == 0), .373, .207)
    obs = dict(time_s=time, temperature_delivery_s=time + temp_delay, iv_delivery_s=time + .021)
    obs.update({key: np.full(count, np.nan) for key in
                ("stage1_k", "stage2_k", "fixture_k", "voltage_v", "current_a")})
    return obs, noise_t, noise_iv, missing


def temperature_samples(model, values):
    return np.column_stack([np.interp(column, table, model.grid)
                            for column, table in zip(values, model.enthalpies, strict=True)])


def interval_samples(solution, model):
    """Get exact extrema of the cubic dense enthalpies, plus an independent grid."""
    start, end = solution.t[0], solution.t[-1]
    knots = solution.t[:-1]
    steps = np.diff(solution.t)
    sample = knots[:, None] + steps[:, None] * np.array([0., 1/3, 2/3, 1.])
    enthalpy = solution.sol(sample.ravel())[:len(model.nodes)].T
    coeff = np.einsum("ab,ibn->ian", CUBIC_COEFFICIENTS, enthalpy.reshape(len(steps), 4, -1))
    a, b, c = 3 * coeff[:, 0], 2 * coeff[:, 1], coeff[:, 2]
    disc = b * b - 4 * a * c
    valid_disc = disc >= 0.
    root_disc = np.sqrt(np.maximum(disc, 0.))
    numerator = -.5 * (b + np.copysign(root_disc, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where((a != 0.) & valid_disc, numerator / a, -c / b)
        r2 = np.where((a != 0.) & valid_disc, c / numerator, np.nan)
        vertex = -b / (2 * a)
    roots = np.concatenate([r1, r2, vertex], axis=1)
    locations = knots[:, None] + roots * steps[:, None]
    extrema = locations[(roots > 0.) & (roots < 1.)]
    grid = np.arange(round(start * 10), round(end * 10) + 1, dtype=float) / 10.
    # Keep exact decimal observation-grid points even when a nearby knot differs by roundoff.
    special = np.r_[sample.ravel(), extrema]
    special = special[(special > start) & (special < end)]
    special = special[np.abs(special - np.round(special * 10.) / 10.) > 1e-10]
    time = np.unique(np.r_[grid, special])
    values = solution.sol(time)
    temperatures = temperature_samples(model, values[:len(model.nodes)])
    if (np.any(values[:len(model.nodes)] < -1e-8)
            or np.any(values[:len(model.nodes)].T > np.asarray([h[-1] for h in model.enthalpies]) + 1e-8)):
        raise HeatDomainError("Плотная траектория покинула область свойств")
    # Use both polynomials' one-sided derivatives at step boundaries.
    locations = np.concatenate([np.zeros_like(vertex), np.ones_like(vertex),
                                np.where((vertex > 0.) & (vertex < 1.), vertex, 0.)], axis=1)
    fractions = locations.reshape(len(steps), 3, len(model.nodes))
    rates = ((a[:, None] * fractions + b[:, None]) * fractions + c[:, None]) / steps[:, None, None]
    h = ((coeff[:, 0, None] * fractions + coeff[:, 1, None]) * fractions
         + coeff[:, 2, None]) * fractions + coeff[:, 3, None]
    local_temp = temperature_samples(model, h.reshape(-1, len(model.nodes)).T)
    cap = np.column_stack([np.interp(column, model.grid, table)
                           for column, table in zip(local_temp.T, model.capacities, strict=True)])
    peak_power = np.max(np.abs(rates), axis=(0, 1))
    peak_rate = np.max(np.abs(rates.reshape(-1, len(model.nodes)) / cap), axis=0) * 60.
    return time, values, temperatures, peak_rate, peak_power


def map_codes(cooling, t1, t2):
    result = np.full(len(t1), -1, dtype=np.int8)
    for grid in (cooling.strict.core, cooling.strict.upper):
        result[grid.find(t1, t2) >= 0] = 0
    for patch in cooling.patches:
        result[(result < 0) & (patch.find(t1, t2) >= 0)] = 2
    for i in np.flatnonzero(result < 0):
        _, _, result[i], _ = cooling.sample(t1[i], t2[i])
    return result


def solve_interval(model, start, end, state, heater, fixture, max_step, rtol, atol):
    def derivative(_time, values):
        return model.powers(values, heater, fixture)

    def jacobian(time, values):
        matrix = np.zeros((len(values), len(values)))
        reference = derivative(time, values)
        for i, table in enumerate(model.enthalpies):
            step = 1e-7 * max(1., abs(values[i]))
            for direction in (1., -1.):
                probe = values.copy()
                probe[i] += direction * step
                if not 0. <= probe[i] <= table[-1]:
                    continue
                try:
                    matrix[:, i] = (derivative(time, probe) - reference) / (direction * step)
                    break
                except OutsideMap:
                    continue
        return matrix

    for fraction in (1., .25, .0625, .015625):
        try:
            step = min(max_step * fraction, end - start)
            return solve_ivp(derivative, (start, end), state, method="Radau", jac=jacobian,
                             dense_output=True, first_step=step, max_step=step, rtol=rtol, atol=atol)
        except (HeatDomainError, OutsideMap) as error:
            failure = error
    raise failure


def fill_observations(obs, noise_t, noise_iv, missing, solution, model, heater, indices):
    times = obs["time_s"][indices]
    # Boundary measurements use the interval just ending there. Apertures
    # are shorter than the sampling period and do not cross a command tick.
    if not len(times):
        return
    for aperture, names, noise in (
        (APERTURE_S, ("stage1_k", "stage2_k", "fixture_k"), noise_t),
        (IV_APERTURE_S, ("voltage_v", "current_a"), noise_iv),
    ):
        start = np.maximum(times - aperture, 0.)
        samples = (times[:, None] + start[:, None]) / 2 + (times - start)[:, None] / 2 * APERTURE_NODES
        states = solution(samples.ravel())[:len(model.nodes)]
        temperatures = temperature_samples(model, states)
        if aperture == IV_APERTURE_S:
            resistance = np.interp(temperatures[:, 2], [4., 300.], [8., 10.])
            values = np.column_stack([np.sqrt(heater * resistance), np.sqrt(heater / resistance)])
        else:
            values = temperatures[:, :3]
        values = np.einsum("imn,m->in", values.reshape(len(times), 3, -1), APERTURE_WEIGHTS / 2)
        if aperture == IV_APERTURE_S:
            values *= noise[indices]
        else:
            values += noise[indices]
        values[missing[indices]] = np.nan
        for key, column in zip(names, values.T, strict=True):
            obs[key][indices] = column


def simulate_trajectory(calibration, scenario, protocol, *, hidden=(0., 0.), replay=None,
                        horizon_s=HORIZON_S, max_step=2., rtol=1e-7, atol=1e-9):
    if horizon_s < TICK_S or horizon_s % TICK_S:
        raise ValueError("Горизонт должен состоять из целого числа двухсекундных тиков")
    model = PilotModel(calibration, scenario, protocol, hidden)
    node_count = len(model.nodes)
    state = np.r_[[table[-1] for table in model.enthalpies], np.zeros(len(FLOW_KEYS))]
    initial_enthalpy = state[:node_count].copy()
    obs, noise_t, noise_iv, missing = observation_grid(scenario, horizon_s)
    for i, key in enumerate(("stage1_k", "stage2_k", "fixture_k")):
        obs[key][0] = 300. + noise_t[0, i]
    obs["voltage_v"][0] = obs["current_a"][0] = 0.
    truth_time, truth_state, truth_temp, truth_codes, truth_power, truth_request, truth_energy = (
        [np.array([0.])], [state[:, None]], [np.full((1, node_count), 300.)],
        [map_codes(model.cooling, np.array([300.]), np.array([300.]))],
        [np.zeros(1)], [np.zeros(1)], [np.zeros(1)])
    command_time, command_power, command_requests = [], [], []
    maximum_rates, maximum_balances = np.zeros(node_count), np.zeros(node_count)
    mean_history = [np.full((1, node_count), 300.)]
    min_history, max_history = [], []
    net_history = [np.zeros(node_count)]
    physical_plateau = full_plateau = None
    status, detail = "horizon", None
    heater, energy, peak_deficit, absolute_deficit, signed_deficit = 0., 0., 0., 0., 0.
    ceiling_s, negative_s, slew_s, stale_s = 0., 0., 0., 0.

    for tick in range(round(horizon_s / TICK_S)):
        start, end = tick * TICK_S, (tick + 1) * TICK_S
        last_index = int(round(start / OBS_STEP_S))
        current_obs = {key: values[max(0, last_index - 15):last_index + 1] for key, values in obs.items()}
        available = delivered_temperature(start, current_obs)
        vtn = model.temperatures(state[:node_count])[3] if model.virtual else None
        fixture = current_obs["fixture_k"][available[-1]] if len(available) else None
        if fixture is None or not model.grid[0] <= fixture <= model.grid[-1]:
            # With no usable measurement, freeze the virtual exchange and ramp down.
            fixture = vtn
        request = command_request(start, current_obs, protocol, model, vtn)
        previous = heater
        if replay is None:
            heater = heater_command(request, heater)
        else:
            times, powers = replay
            index = np.searchsorted(times, start, side="right") - 1
            if index < 0:
                raise ValueError("Повтор программы мощности должен начинаться при t=0")
            request = heater = float(powers[index])
        try:
            solution = solve_interval(model, start, end, state, heater, fixture, max_step, rtol, atol)
            if not solution.success:
                status, detail = "solver_failure", solution.message
                break
            time, values, temperatures, max_rate, max_balance = interval_samples(solution, model)
            codes = map_codes(model.cooling, temperatures[:, 0], temperatures[:, 1])
        except OutsideMap as error:
            status, detail = "map_boundary", str(error)
            break
        except HeatDomainError as error:
            status, detail = "thermal_domain", str(error)
            break
        command_time.append(start)
        command_power.append(heater)
        command_requests.append(request)
        interval_energy = energy + heater * (time - start)
        truth_time.append(time[1:])
        truth_state.append(values[:, 1:])
        truth_temp.append(temperatures[1:])
        truth_codes.append(codes[1:])
        truth_power.append(np.full(len(time) - 1, heater))
        truth_request.append(np.full(len(time) - 1, request))
        truth_energy.append(interval_energy[1:])
        energy = float(interval_energy[-1])
        maximum_rates = np.maximum(maximum_rates, max_rate)
        maximum_balances = np.maximum(maximum_balances, max_balance)
        state = values[:, -1]
        net_history.append(model.net_energy(state[node_count:], energy))
        mean_history.append(temperature_samples(model, solution.sol([start + 1., end])[:node_count]))
        min_history.append(temperatures.min(axis=0))
        max_history.append(temperatures.max(axis=0))
        ceiling_s += TICK_S * (request > 30.)
        negative_s += TICK_S * (request < 0.)
        slew_s += TICK_S * (abs(applied_heater(request, 30.) - previous) > 4.)
        stale_s += TICK_S * (not len(available) and protocol.family != "free")
        signed_deficit += TICK_S * (request - heater)
        absolute_deficit += TICK_S * abs(request - heater)
        peak_deficit = max(peak_deficit, abs(signed_deficit))
        last_index_end = round(end / OBS_STEP_S)
        fill_observations(obs, noise_t, noise_iv, missing, solution.sol, model, heater,
                          np.arange(last_index + 1, last_index_end + 1))
        if end >= WINDOW_S and (physical_plateau is None or full_plateau is None):
            ticks = int(WINDOW_S / TICK_S)
            # Temperature grid includes both endpoints with one sample per second.
            samples = np.vstack([mean_history[-ticks - 1][-1:], *mean_history[-ticks:]])
            energy_delta = net_history[-1] - net_history[-ticks - 1]
            enthalpy_delta = state[:node_count] - truth_state[-ticks - 1][:node_count, -1]
            metrics = plateau_metrics(samples, np.min(min_history[-ticks:], axis=0),
                                      np.max(max_history[-ticks:], axis=0), energy_delta)
            entry = dict(start_s=end-WINDOW_S, end_s=end, final_k=dict(zip(
                model.nodes, temperatures[-1].tolist(), strict=True)), average_heater_w=float(
                    np.mean(command_power[-ticks:])), final_heater_w=heater,
                energy_check_j=(enthalpy_delta - energy_delta).tolist(),
                **{key: value.tolist() for key, value in metrics.items()})
            if physical_plateau is None and np.all(metrics["passed"][:3]):
                physical_plateau = entry
            if full_plateau is None and np.all(metrics["passed"]):
                full_plateau = entry
                if replay is None:
                    status = "steady"
                    break

    time = np.concatenate(truth_time)
    temperatures = np.vstack(truth_temp)
    states = np.column_stack(truth_state)
    truth = dict(time_s=time, heater_energy_j=np.concatenate(truth_energy),
                 heater_w=np.concatenate(truth_power), requested_heat_w=np.concatenate(truth_request),
                 map_extended=np.concatenate(truth_codes), command_time_s=np.asarray(command_time),
                 command_w=np.asarray(command_power), command_requested_w=np.asarray(command_requests))
    for key in (*PHYSICAL, "vtn", "hidden"):
        truth[f"{key}_k"] = (temperatures[:, model.nodes.index(key)] if key in model.nodes
                            else np.full(len(time), np.nan))
    truth.update(zip(FLOW_KEYS, states[node_count:], strict=True))
    stop = float(time[-1])
    obs = {key: values[:round(stop / OBS_STEP_S) + 1] for key, values in obs.items()}
    crossings = {}
    for _, low, _ in ZONES:
        level = low
        matches = np.flatnonzero((temperatures[:-1, 1] > level) & (temperatures[1:, 1] <= level))
        if len(matches):
            i = matches[0]
            crossings[f"{level:g}"] = float(np.interp(
                level, temperatures[i:i+2, 1][::-1], time[i:i+2][::-1]))
        else:
            crossings[f"{level:g}"] = None
    summary = dict(status=status, stop_detail=detail, stop_time_s=stop, crossings_s=crossings,
                   physical_plateau=physical_plateau, full_plateau=full_plateau,
                   final_k=dict(zip(model.nodes, temperatures[-1].tolist(), strict=True)),
                   peak_applied_w=max(command_power, default=0.), final_heater_w=command_power[-1] if command_power else 0.,
                   peak_applied_common_w=max((power for start, power in zip(command_time, command_power)
                                              if start < COMMON_S), default=0.),
                   command_ceiling_s=ceiling_s, command_negative_s=negative_s,
                   command_slew_s=slew_s, command_stale_s=stale_s,
                   absolute_deficit_j=absolute_deficit, peak_accumulated_deficit_j=peak_deficit,
                   energy_check_j=(state[:node_count] - initial_enthalpy -
                                   model.net_energy(state[node_count:], energy)).tolist(),
                   peak_rate_k_min=maximum_rates.tolist(), peak_net_power_w=maximum_balances.tolist())
    return obs, truth, summary

FLOW_NAMES = ("q_c", "Q2")
COVERAGE_NAMES = ("synthetic", "supported")
DURATIONS = (6, 12, 24)
CUT_S = 9000
LOSS_NAMES = ("not_visited", "window", "observations", "temperature_guard",
              "map_support", "uncertainty", "false_claim", "confirmed")
BANDS = tuple(tuple(round(value * 10) for value in zone) for zone in ZONES)
ZONE_LABELS = tuple(f"{hi / 10:g}–{lo / 10:g}" for hi, lo, _ in BANDS)
EDGES = np.array(sorted({v for hi, lo, d in BANDS for v in range(lo, hi + 1, d)})) / 10
CELL_ZONE = np.array([next(i for i, (hi, lo, _) in enumerate(BANDS)
                           if lo / 10 <= x < hi / 10) for x in EDGES[:-1]])


def guarded_cells(low, high, guard=GUARD_K):
    low, high = np.asarray(low) - guard, np.asarray(high) + guard
    idx = np.searchsorted(EDGES, low, side="right") - 1
    idx = np.where(low == EDGES[-1], len(CELL_ZONE) - 1, idx)
    top = EDGES[np.clip(idx + 1, 0, len(EDGES) - 1)]
    fit = (idx >= 0) & (idx < len(CELL_ZONE)) & ((high < top) | ((top == 300) & (high == top)))
    return np.where(fit & (high >= low), idx, -1)


def first_windows(delivery, durations, cells, eligible):
    selected = np.flatnonzero(eligible & (cells >= 0))
    order = selected[np.lexsort((durations[selected], delivery[selected]))]
    return order[np.sort(np.unique(cells[order], return_index=True)[1])]


def rank_candidate(cases, ordinal):
    times = [row["last_goal_s"] for row in cases if row["last_goal_s"] is not None]
    return (-min(row["zones_reached"] for row in cases),
            -sum(row["confirmed_cells"] for row in cases),
            max(times, default=float("inf")),
            max(row["peak_w"] for row in cases), ordinal)


def file_hash(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(content)
    temp.replace(path)


def json_file(path, value):
    write_atomic(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                        + "\n").encode())


def save_freeze(output, manifest):
    if set(manifest["tuning_ids"]) & set(manifest["control_ids"]):
        raise ValueError("Настроечные и контрольные случаи пересекаются")
    path = output / "freeze.json"
    if path.exists() or (output / "freeze.sha256").exists():
        raise FileExistsError("Манифест уже заморожен")
    json_file(path, manifest)
    digest = file_hash(path)
    write_atomic(output / "freeze.sha256", (digest + "\n").encode())
    return digest


def load_freeze(output):
    path = output / "freeze.json"
    if file_hash(path) != (output / "freeze.sha256").read_text().strip():
        raise ValueError("Хэш манифеста не совпадает")
    manifest = json.loads(path.read_text())
    if set(manifest["tuning_ids"]) & set(manifest["control_ids"]):
        raise ValueError("Настроечные и контрольные случаи пересекаются")
    return manifest


def strict_samples(cooling, t1, t2):
    finite = np.isfinite(t1) & np.isfinite(t2)
    result = np.zeros(len(t1), bool)
    result[finite] = ((cooling.strict.core.find(t1[finite], t2[finite]) >= 0)
                      | (cooling.strict.upper.find(t1[finite], t2[finite]) >= 0))
    return result


def integrate_observed(time, values, present):
    # A single missing sample can be bridged by its delivered neighbours.
    indexes = np.flatnonzero(present)
    if len(indexes) == 0:
        return np.zeros_like(time)
    integral = np.r_[0., np.cumsum(np.diff(time[indexes])
                                  * (values[indexes[:-1]] + values[indexes[1:]]) / 2)]
    return np.interp(time, time[indexes], integral)


def estimate_windows(obs, model, *, known_thermal=False):
    """Build candidate intervals from the public journal only."""
    time = obs["time_s"]
    t1, t2, tf = (obs[n] for n in ("stage1_k", "stage2_k", "fixture_k"))
    td, ivd = (obs[n] for n in ("temperature_delivery_s", "iv_delivery_s"))
    power = obs["voltage_v"] * obs["current_a"]
    present = np.isfinite(t1) & np.isfinite(t2) & np.isfinite(tf) & np.isfinite(power)
    delivery = np.maximum(td, ivd)
    sampled = np.where(present, time, -np.inf)
    since_previous = time - np.r_[-np.inf, np.maximum.accumulate(sampled)[:-1]]
    gaps = np.where(present, since_previous, 0)
    strict = strict_samples(model.cooling, t1, t2) | ~present
    heater_j = integrate_observed(time, power, present)
    af = model.areas[2]
    a2 = model.areas[1]
    fixture_j = integrate_observed(time, radiation(tf, af), present)
    cold_j = integrate_observed(time, radiation(t2, a2), present)
    t1_domain = (t1 >= model.copper.grid_k[0]) & (t1 <= model.copper.grid_k[-1])
    rows = []
    for seconds in DURATIONS:
        count = round(seconds / .4)
        if len(time) <= count:
            continue
        begin = np.arange(len(time) - count)
        end = begin + count
        duration = time[end] - time[begin]
        window = lambda values: sliding_window_view(values, count + 1)
        lo = window(np.where(present, t2, np.inf)).min(axis=1)
        hi = window(np.where(present, t2, -np.inf)).max(axis=1)
        cells = guarded_cells(lo, hi, 0.)
        guarded = guarded_cells(lo, hi)
        ready = window(np.where(present, delivery, -np.inf)).max(axis=1)
        quality = (present[begin] & present[end] & (window(gaps)[..., 1:].max(axis=1) <= .80000001)
                   & window(t1_domain | ~present).all(axis=1))
        # Held output is estimated from actual I/V samples, including its time alignment.
        heat = (heater_j[end] - heater_j[begin]) / duration
        f_rad = (fixture_j[end] - fixture_j[begin]) / duration
        s_rad = (cold_j[end] - cold_j[begin]) / duration

        def release_and_error(temp, material, mass):
            left, right = temp[begin], temp[end]
            grid = material.grid_k
            enthalpy = material.enthalpy
            interp = lambda values: np.interp(values, grid, enthalpy, left=np.nan, right=np.nan)
            h0, h1 = interp(left), interp(right)
            release = (h0 - h1) * mass / duration
            # One shared offset at both ends; independent noise and a shared drift slope.
            shift = [((interp(left + delta) - interp(right + delta)) * mass / duration
                      - release) for delta in (-.010, .010)]
            c0 = np.interp(left, grid, material.heat_capacity)
            c1 = np.interp(right, grid, material.heat_capacity)
            noise = .002 * mass * np.hypot(c0, c1) / duration
            drift = .005 * mass * (np.abs(c0 - c1)
                                  + c1 * np.minimum(duration / CUT_S, 1)) / duration
            return release, np.maximum(abs(shift[0]), abs(shift[1])) + noise + drift

        f_storage, f_temp = release_and_error(tf, model.copper, model.masses[2])
        s_storage, s_temp = release_and_error(t2, model.storage, model.masses[1])
        quality &= (window(((tf >= model.copper.grid_k[0]) & (tf <= model.copper.grid_k[-1])
                           & (t2 >= model.storage.grid_k[0]) & (t2 <= model.storage.grid_k[-1]))
                           | ~present).all(axis=1))
        # A common time shift changes the two endpoint integrals with opposite signs.
        # Use local delivered endpoint power, including one neighbouring sample on the inside.
        p = np.where(present, power, np.nan)
        p_start = np.where(np.isfinite(p[begin + 1]), p[begin + 1], p[begin])
        p_end = np.where(np.isfinite(p[end - 1]), p[end - 1], p[end])
        timing = .373 * np.maximum(abs(p[begin] - p[end]), abs(p_start - p_end)) / duration
        energy_error = (.005 + .0005 * np.sqrt(2)) * abs(heat) + timing
        # Bound the radiation change from the same thermal offsets without double-counting its nominal term.
        f_temp += 4 * 5.670374419e-8 * af * 300**3 * .017
        s_temp += 4 * 5.670374419e-8 * a2 * 300**3 * .017
        f_physics = .10 * abs(f_storage) + abs(f_rad)
        s_physics = .10 * abs(s_storage) + abs(s_rad)
        q_c = heat + f_rad + f_storage
        q2 = q_c + s_rad + s_storage
        qc_radius = energy_error + f_temp + (0 if known_thermal else f_physics)
        q2_radius = qc_radius + s_temp + (0 if known_thermal else s_physics)
        rows.append(dict(begin_s=time[begin], end_s=time[end], delivery_s=ready,
                         duration_s=duration, cell=cells, guarded=guarded, quality=quality,
                         strict=window(strict).all(axis=1), heat_w=heat, fixture_bg_w=f_rad,
                         stage2_bg_w=s_rad, fixture_release_w=f_storage, stage2_release_w=s_storage,
                         q_c=q_c, Q2=q2, q_c_radius=qc_radius, Q2_radius=q2_radius,
                         energy_radius_w=energy_error, fixture_temperature_radius_w=f_temp,
                         stage2_temperature_radius_w=s_temp, fixture_physics_radius_w=f_physics,
                         stage2_physics_radius_w=s_physics))
    if not rows:
        return {}
    result = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    for flow in FLOW_NAMES:
        for scope in COVERAGE_NAMES:
            eligible = (result["quality"] & (result["guarded"] >= 0)
                        & (result[flow + "_radius"] <= tolerance(result[flow])))
            if scope == "supported":
                eligible &= result["strict"]
            result[f"{flow}_{scope}_eligible"] = eligible
            result[f"{flow}_{scope}_first"] = first_windows(result["delivery_s"], result["duration_s"],
                                                            result["cell"], eligible)
    return result


def tolerance(flow):
    return np.maximum(.20, .05 * np.abs(flow))


def truth_windows(truth, est):
    time = truth["time_s"]
    begin, end = est["begin_s"], est["end_s"]
    left = np.searchsorted(time, begin - 1e-8)
    right = np.searchsorted(time, end + 1e-8)
    lo, hi = np.empty(len(begin)), np.empty(len(begin))
    strict = np.empty(len(begin), bool)
    map_code = np.empty(len(begin), dtype=np.uint8)
    t2, support = truth["stage2_k"], truth["map_extended"].astype(np.uint8)
    # Intervals share dense solver samples. Group by size to avoid one Python loop per window.
    sizes = right - left
    for size in np.unique(sizes):
        group = np.flatnonzero(sizes == size)
        for k in range(0, len(group), 2048):
            ids = group[k:k + 2048]
            index = left[ids, None] + np.arange(size)
            lo[ids], hi[ids] = t2[index].min(axis=1), t2[index].max(axis=1)
            strict[ids] = (support[index] == 0).all(axis=1)
            map_code[ids] = np.bitwise_or.reduce(support[index], axis=1)
    result = {"cell": guarded_cells(lo, hi, 0.), "strict": strict, "extension_code": map_code}
    for flow, key in zip(FLOW_NAMES, ("contact_energy_j", "cooling_energy_j")):
        energies = truth[key]
        result[flow] = (np.interp(end, time, energies) - np.interp(begin, time, energies)) / est["duration_s"]
    return result


def validate_windows(est, truth, stop_time, status="unknown"):
    t2, t1 = truth["stage2_k"], truth["stage1_k"]
    exact = truth_windows(truth, est) if est else {}
    all_results, cell_rows = {}, []
    for label, cap in (("cut", min(stop_time, CUT_S)), ("end", stop_time)):
        use = truth["time_s"] <= cap + 1e-8
        lo, hi = t2[use].min(), t2[use].max()
        visited = (EDGES[1:] > lo) & (EDGES[:-1] <= hi)
        if "command_time_s" in truth:
            commands = truth["command_w"][truth["command_time_s"] < cap]
            peak = float(commands.max(initial=0.))
        else:
            peak = float(truth["heater_w"][use].max())
        by_scope = {}
        for flow in FLOW_NAMES:
            for scope in COVERAGE_NAMES:
                name = f"{flow}_{scope}"
                first = np.full(len(CELL_ZONE), np.nan)
                cause = np.where(visited, "window", "not_visited").astype("<U22")
                claims = np.empty(0, dtype=int)
                error = np.empty(0)
                valid = np.zeros(0, bool)
                diagnostic_false = 0
                diagnostic_n = 0
                flags = {key: np.zeros(len(CELL_ZONE), bool) for key in
                         ("any_window", "bad_observations", "guard_rejection", "outside_support",
                          "uncertainty_rejection", "false_window")}
                if est:
                    on_time = est["delivery_s"] <= cap + 1e-8
                    candidate = on_time & (est["cell"] >= 0)
                    qualified = candidate & est["quality"]
                    guarded = qualified & (est["guarded"] >= 0)
                    supported = guarded & (est["strict"] if scope == "supported" else True)
                    accepted = on_time & est[name + "_eligible"]
                    for mask, flag in ((candidate, "any_window"),
                                       (candidate & ~est["quality"], "bad_observations"),
                                       (qualified & ~guarded, "guard_rejection"),
                                       (guarded & ~est["strict"], "outside_support"),
                                       (supported & ~accepted, "uncertainty_rejection")):
                        flags[flag][np.unique(est["cell"][mask])] = True
                    for mask, reason in ((candidate, "observations"), (qualified, "temperature_guard"),
                                         (guarded, "map_support" if scope == "supported" else "uncertainty"),
                                         (supported, "uncertainty")):
                        indexes = np.unique(est["cell"][mask])
                        cause[indexes[visited[indexes]]] = reason
                    error_all = est[flow] - exact[flow]
                    correct = ((est["cell"] == exact["cell"])
                               & (abs(error_all) <= tolerance(exact[flow])))
                    if scope == "supported":
                        correct &= exact["strict"]
                    diagnostic_false = int(np.sum(accepted & ~correct))
                    diagnostic_n = int(np.sum(accepted))
                    flags["false_window"][np.unique(est["cell"][accepted & ~correct])] = True
                    picks = est[name + "_first"]
                    claims = picks[on_time[picks]]
                    valid = correct[claims]
                    error = error_all[claims]
                    cause[est["cell"][claims]] = np.where(valid, "confirmed", "false_claim")
                    first[est["cell"][claims[valid]]] = est["delivery_s"][claims[valid]]
                zones = []
                for i, zone in enumerate(ZONE_LABELS):
                    indexes = np.flatnonzero(CELL_ZONE == i)
                    arrivals = sorted(first[indexes][np.isfinite(first[indexes])].tolist())
                    goal = int(np.ceil(.70 * len(indexes)))
                    zone_reached = arrivals[goal - 1] if len(arrivals) >= goal else None
                    zones.append(dict(zone=zone, total=len(indexes), visited=int(visited[indexes].sum()),
                                      confirmed=len(arrivals), goal_s=zone_reached,
                                      confirmed_delivery_s=arrivals,
                                      losses={why: int(np.sum(cause[indexes] == why)) for why in LOSS_NAMES}))
                    for cell in indexes:
                        nonvisit = ""
                        if not visited[cell]:
                            nonvisit = (status if stop_time <= cap else "after_common_cut")
                        cell_rows.append(dict(at=label, flow=flow, scope=scope, zone=zone,
                                              lower_k=EDGES[cell], upper_k=EDGES[cell + 1],
                                              visited=bool(visited[cell]), cause=cause[cell],
                                              nonvisit=nonvisit,
                                              confirmation_s=float(first[cell]) if np.isfinite(first[cell]) else "",
                                              **{key: bool(values[cell]) for key, values in flags.items()}))
                reached = [z["goal_s"] for z in zones if z["goal_s"] is not None]
                by_scope[name] = dict(zones=zones, zones_reached=len(reached),
                                      last_goal_s=max(reached, default=None), confirmed_cells=int(valid.sum()),
                                      claims=len(claims), false_claims=int((~valid).sum()),
                                      false_rate=float((~valid).mean()) if len(valid) else None,
                                      window_claims=diagnostic_n, window_false=diagnostic_false,
                                      mae_w=float(np.mean(abs(error))) if len(error) else None,
                                      max_error_w=float(np.max(abs(error))) if len(error) else None,
                                      peak_w=peak)
        all_results[label] = by_scope
    all_results["t1_range_k"] = [float(t1.min()), float(t1.max())]
    return all_results, cell_rows, exact


PROTOCOLS = (
    Protocol("free", "free"),
    *(Protocol(f"profile-{a}", "profile", amplitude=a) for a in (6, 12, 24)),
    *(Protocol(f"rate-{a}", "rate", amplitude=a) for a in (6, 12, 24)),
    *(Protocol(f"vtn-{m}kg", "vtn", mass=m, conductance=g) for m, g in ((1, 80), (5, 40), (10, 80))),
)
TUNING = (Scenario("tune-nominal", 2026111301),
          Scenario("tune-stress", 2026111302, contact=.8, radiation=1.1, missing=True))
CONTROL = (Scenario("control-nominal", 2026111311),
           Scenario("control-contact", 2026111312, contact=1.25, radiation=.9, missing=True),
           Scenario("control-storage", 2026111313, contact=.8, radiation=1.1, missing=True,
                    storage=1.2, fixture_area=.000109))
SCOPE = {"q_c": "q_c_synthetic", "Q2": "Q2_supported"}
HIDDEN_OPTIONS = ((.10, 10.), (.25, 30.))
LEVELS = (150, 50, 30, 20, 10, 6, 4.2, 4)


def save_arrays(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def csv_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def data_ids(path, names):
    return {name: file_hash(path / name) for name in names}


def score_job(args):
    calibration, scenario, protocol, hidden, fine, path, digest = args
    path = Path(path)
    if digest is not None:
        if file_hash(path.parents[1] / "freeze.json") != digest:
            raise ValueError("Манифест изменён после заморозки")
        manifest = load_freeze(path.parents[1])
        if scenario.name not in manifest["control_ids"] or protocol.name not in manifest["selected_ids"]:
            raise ValueError("Контрольный случай отсутствует в замороженном манифесте")
    path.mkdir(parents=True, exist_ok=False)
    options = dict(max_step=1., rtol=5e-8, atol=5e-10) if fine else {}
    obs, truth, meta = simulate_trajectory(calibration, scenario, protocol, hidden=hidden, **options)
    save_arrays(path / "observations.npz", obs)
    save_arrays(path / "truth.npz", truth)
    nominal = PilotModel(calibration, Scenario("nominal", 0, fixture_area=scenario.fixture_area),
                         Protocol("free", "free"))
    est = estimate_windows(load_arrays(path / "observations.npz"), nominal)
    save_arrays(path / "estimates.npz", est)
    est_digest = file_hash(path / "estimates.npz")
    write_atomic(path / "estimates.sha256", (est_digest + "\n").encode())
    if file_hash(path / "estimates.npz") != est_digest:
        raise ValueError("Оценки изменены перед проверкой")
    scores, cells, exact = validate_windows(load_arrays(path / "estimates.npz"),
                                            load_arrays(path / "truth.npz"), meta["stop_time_s"],
                                            meta["status"])
    save_arrays(path / "window_reference.npz", exact)
    csv_rows(path / "cells.csv", cells)
    if not hidden[0] and digest is not None and not fine:
        actual = PilotModel(calibration, scenario, Protocol("free", "free"))
        known = estimate_windows(obs, actual, known_thermal=True)
        known_scores, known_cells, _ = validate_windows(known, truth, meta["stop_time_s"],
                                                       meta["status"])
        scores["known_thermal"] = known_scores
        csv_rows(path / "cells-known-thermal.csv", known_cells)
    meta.update(scenario=scenario.name, protocol=protocol.name, family=protocol.family,
                generator="hidden" if hidden[0] else "nominal", fine=fine,
                observations_sha256=file_hash(path / "observations.npz"),
                estimates_sha256=est_digest, truth_sha256=file_hash(path / "truth.npz"))
    result = {"trajectory": meta, "coverage": scores}
    json_file(path / "result.json", result)
    print(f"{path.parent.name}/{path.name}: {meta['status']} "
          f"{meta['stop_time_s'] / 60:.2f} model min", flush=True)
    return result


def compare_replay(args):
    calibration, scenario, protocol, hidden, reference_dir = args
    ref = load_arrays(reference_dir / "truth.npz")
    duration = float(ref["time_s"][-1])
    if duration <= 0:
        return dict(compatible=False, reason="empty_reference", scenario=scenario.name,
                    protocol=protocol.name, hidden=list(hidden))
    _, trial, meta = simulate_trajectory(calibration, scenario, protocol, hidden=hidden,
                                        replay=(ref["command_time_s"], ref["command_w"]),
                                        horizon_s=duration)
    assessment_time = np.arange(0, duration + 1e-9, 1.)
    assessment_time = np.unique(np.r_[assessment_time, duration])
    complete = (abs(float(trial["time_s"][-1]) - duration) < 1e-8
                and meta["status"] in ("steady", "horizon"))
    temp = lambda a, name: np.interp(assessment_time, a["time_s"], a[name])
    ref_t2 = temp(ref, "stage2_k")
    trial_t2 = temp(trial, "stage2_k")
    events = []
    for level in LEVELS:
        crossings = []
        for trace in (ref_t2, trial_t2):
            ix = np.flatnonzero(trace <= level)
            if not len(ix):
                crossings.append(None)
                continue
            i = ix[0]
            if i:
                when = (assessment_time[i - 1] + (assessment_time[i] - assessment_time[i - 1])
                        * (trace[i - 1] - level) / (trace[i - 1] - trace[i]))
            else:
                when = assessment_time[i]
            crossings.append(float(when))
        first, second = crossings
        ok = ((first is None and second is None)
              or (first is not None and second is not None and abs(first - second) <= max(5., .02 * first)))
        events.append(dict(level_k=level, reference_s=first, alternative_s=second, compatible=ok))
    groups = {zone: (ref_t2 > lo / 10) & (ref_t2 <= hi / 10)
              for zone, (hi, lo, _) in zip(ZONE_LABELS, BANDS)}
    groups["tail"] = assessment_time >= max(0, duration - 600)
    temp_names = ("stage1_k", "stage2_k", "fixture_k")
    residuals = {name: temp(trial, name) - temp(ref, name) for name in temp_names}
    rmse = {zone: {name: float(np.sqrt(np.mean(delta[mask]**2)))
                   for name, delta in residuals.items()}
            for zone, mask in groups.items() if mask.any()}
    modes = []
    for path in (ref, trial):
        ix = np.searchsorted(path["time_s"], assessment_time, side="right") - 1
        modes.append(path["map_extended"][ix])
    # Compare availability of each support region in each reference zone.
    same_support = all(set(modes[0][m]) == set(modes[1][m]) for m in groups.values())
    compatible = (complete and same_support and all(row["compatible"] for row in events)
                  and all(error <= .10 for row in rmse.values() for error in row.values()))
    return dict(compatible=compatible, complete=bool(complete), support_compatible=same_support,
                scenario=scenario.name, protocol=protocol.name, hidden=list(hidden),
                rmse_k=rmse, events=events)


def pick_protocols(tuning):
    chosen = {}
    for flow, key in SCOPE.items():
        def rank(protocol):
            cases = [tuning[scenario.name, protocol.name]["coverage"]["cut"][key]
                     for scenario in TUNING]
            return rank_candidate(cases, PROTOCOLS.index(protocol))
        groups = ("free", "profile", "rate", "vtn")
        choices = {family: min((p for p in PROTOCOLS if p.family == family), key=rank)
                   for family in groups}
        choices["simple"] = min((choices[family] for family in groups[:3]), key=rank)
        chosen[flow] = {name: p.name for name, p in choices.items()}
    return chosen


def end_cells(row, key, moment="end"):
    return np.array([zone["confirmed"] for zone in row["coverage"][moment][key]["zones"]])


def timed_cells(row, key, elapsed):
    # Compare cell counts at the same clock time, using saved first confirmed delivery times.
    return np.array([sum(t <= elapsed + 1e-8 for t in zone.get("confirmed_delivery_s", []))
                     for zone in row["coverage"]["end"][key]["zones"]])


def outcome(vtn, simple, key):
    left, right = (row["coverage"]["cut"][key] for row in (vtn, simple))
    delta = end_cells(vtn, key, "cut") - end_cells(simple, key, "cut")
    end_delta = end_cells(vtn, key) - end_cells(simple, key)
    zones_a, zones_b = ({i for i, zone in enumerate(row["zones"]) if zone["goal_s"] is not None}
                        for row in (left, right))
    loss_a, loss_b = left["false_rate"], right["false_rate"]
    both_clean = left["false_claims"] == right["false_claims"] == 0
    comparable_rates = loss_a is not None and loss_b is not None
    false_ok = both_clean or (comparable_rates and loss_a <= loss_b)
    simple_false_ok = both_clean or (comparable_rates and loss_b <= loss_a)
    time_gain = None
    same_goals = bool(zones_a) and zones_a == zones_b
    time_win = False
    if same_goals:
        ta, tb = left["last_goal_s"], right["last_goal_s"]
        time_gain = tb - ta
        time_win = time_gain >= 300 and bool(np.all(timed_cells(vtn, key, max(ta, tb))
                                                     >= timed_cells(simple, key, max(ta, tb))))
    complete = all(row["trajectory"]["status"] == "steady" for row in (vtn, simple))
    win = ((bool(np.all(delta >= 0) and np.any(delta > 0)) or time_win)
           and false_ok and (not complete or bool(np.all(end_delta >= 0))))
    if win:
        result = "vtn"
    elif (simple_false_ok and np.all(delta <= 0) and right["confirmed_cells"] and
          (not complete or np.all(end_delta <= 0)) and not time_win):
        result = "simple"
    else:
        result = "inconclusive"
    return dict(result=result, complete=complete, cut_delta=delta.tolist(), end_delta=end_delta.tolist(),
                goal_time_gain_s=time_gain, false_rate_compatible=false_ok)


def available_files(base):
    here = Path(__file__).resolve().parent
    inputs = [*sorted(here.glob("*.py")), here / "wirths-table-3.csv",
              here.parent / "uncertainty.json",
              here.parents[2] / "data/materials/nist.csv", base / "calibration.json"]
    return {str(path.relative_to(here.parents[2])) if path.is_relative_to(here.parents[2])
            else path.name: file_hash(path) for path in inputs}


def run_pilot(base, output, workers):
    """Execute the approved, fixed training and control design."""
    calibration = json.loads((base / "calibration.json").read_text())
    if calibration["profile"] != "test_only":
        raise ValueError("Требуется калибровка test_only")
    output.mkdir(parents=True, exist_ok=False)
    os_path = output.resolve()
    workers = max(1, min(workers, 128))
    source = available_files(base.resolve())
    print(f"Настройка: {len(TUNING) * len(PROTOCOLS)} траекторий; максимум {workers} CPU-процессов",
          flush=True)
    json_file(output / "run-inputs.json", dict(profile="test_only", inputs=source, workers=workers,
                                               numpy=np.__version__, scipy=scipy.__version__))
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        tune_pairs = [(s, p) for s in TUNING for p in PROTOCOLS]
        tune_args = [(calibration, s, p, (0., 0.), False,
                      os_path / "tuning" / f"{s.name}-{p.name}", None) for s, p in tune_pairs]
        tune = dict(zip(((s.name, p.name) for s, p in tune_pairs), pool.map(score_job, tune_args)))
        selected = pick_protocols(tune)
        selected_ids = {p for group in selected.values() for p in group.values()}
        selected_protocols = [p for p in PROTOCOLS if p.name in selected_ids]
        replay_cases = [(calibration, s, p, hidden, os_path / "tuning" / f"{s.name}-{p.name}")
                        for hidden in HIDDEN_OPTIONS for s, p in tune_pairs]
        print(f"Совместимость скрытого запаса: {len(replay_cases)} повторов с записанной подачей",
              flush=True)
        replay_results = list(pool.map(compare_replay, replay_cases))
        json_file(output / "alternative.json", replay_results)
        hidden_ok = [hidden for hidden in HIDDEN_OPTIONS
                     if all(r["compatible"] for r in replay_results if tuple(r["hidden"]) == hidden)]
        hidden = max(hidden_ok, key=lambda pair: pair[1], default=None)
        manifest = dict(profile="test_only", tuning_ids=[s.name for s in TUNING],
                        control_ids=[s.name for s in CONTROL],
                        tuning_scenarios=[vars(s) for s in TUNING],
                        control_scenarios=[vars(s) for s in CONTROL],
                        selected_ids=[p.name for p in selected_protocols], selection=selected,
                        protocols=[vars(p) for p in PROTOCOLS], hidden=hidden, inputs=source,
                        tuning_estimates={s.name + "-" + p.name: tune[s.name, p.name]["trajectory"]["estimates_sha256"]
                                          for s, p in tune_pairs},
                        alternative_sha256=file_hash(output / "alternative.json"),
                        config=dict(cut_s=CUT_S, max_step_s=2., rtol=1e-7, atol=1e-9,
                                    durations_s=DURATIONS, cell_edges_k=EDGES.tolist(),
                                    temperature_guard_k=GUARD_K, fraction=.70,
                                    min_tolerance_w=.20, relative_tolerance=.05))
        digest = save_freeze(output, manifest)
        verify = load_freeze(output)
        if file_hash(output / "freeze.json") != digest or verify["inputs"] != available_files(base.resolve()):
            raise ValueError("Входы или манифест изменились перед контролем")
        variants = {"nominal": (0., 0.)}
        if hidden is not None:
            variants["hidden"] = hidden
        cases = [(variant, s, p) for variant in variants for s in CONTROL for p in selected_protocols]
        jobs = [(calibration, s, p, variants[v], False,
                 os_path / "control" / f"{v}-{s.name}-{p.name}", digest) for v, s, p in cases]
        print(f"Контроль: {len(jobs)} траекторий, манифест {digest}", flush=True)
        ctrl = dict(zip(((v, s.name, p.name) for v, s, p in cases), pool.map(score_job, jobs)))

        comparisons = []
        for flow, key in SCOPE.items():
            for v in variants:
                for s in CONTROL:
                    a, b = selected[flow]["vtn"], selected[flow]["simple"]
                    result = outcome(ctrl[v, s.name, a], ctrl[v, s.name, b], key)
                    comparisons.append(dict(flow=flow, key=key, variant=v, scenario=s.name,
                                            vtn=a, simple=b, **result))
        # Refine every controlling pair so a one-cell or timing decision cannot escape scrutiny.
        fine_ids = sorted({(c["variant"], c["scenario"], p)
                           for c in comparisons for p in (c["vtn"], c["simple"])})
        fine_jobs = [(calibration, next(s for s in CONTROL if s.name == sid),
                      next(p for p in selected_protocols if p.name == pid), variants[v], True,
                      os_path / "refined" / f"{v}-{sid}-{pid}", digest) for v, sid, pid in fine_ids]
        print(f"Численное уточнение: {len(fine_jobs)} уникальных траекторий", flush=True)
        fine = dict(zip(fine_ids, pool.map(score_job, fine_jobs)))
        for c in comparisons:
            va, sa, key = c["variant"], c["scenario"], c["key"]
            a, b = c["vtn"], c["simple"]
            after = outcome(fine[va, sa, a], fine[va, sa, b], key)
            c["refined"] = after
            c["changed"] = any(c[k] != after[k] for k in ("result", "complete"))
            c["refinement_detail"] = {}
            for p in (a, b):
                main, adjusted = ctrl[va, sa, p], fine[va, sa, p]
                mt, at = main["trajectory"], adjusted["trajectory"]
                zone_delta = end_cells(adjusted, key) - end_cells(main, key)
                errors = [x["coverage"]["end"][key]["mae_w"] for x in (main, adjusted)]
                c["refinement_detail"][p] = dict(
                    stop_time_delta_s=at["stop_time_s"] - mt["stop_time_s"],
                    final_temperature_delta_k={n: at["final_k"][n] - t for n, t in mt["final_k"].items()},
                    cell_delta=zone_delta.tolist(), mae_w=errors)
    decision = {}
    for flow in FLOW_NAMES:
        relevant = [c for c in comparisons if c["flow"] == flow]
        all_outcomes = {c["result"] for c in relevant}
        stable = not any(c["changed"] for c in relevant) and hidden is not None
        decision[flow] = dict(
            fixed_time=next(iter(all_outcomes)) if stable and len(all_outcomes) == 1 else "inconclusive",
            complete_route=stable and all(c["complete"] for c in relevant),
            reasons={"alternative_compatible": hidden is not None,
                     "numerical_decision_changed": any(c["changed"] for c in relevant),
                     "paired_outcomes": sorted(all_outcomes)})
    final = dict(profile="test_only", freeze_sha256=digest, selection=selected,
                 alternative=hidden, counts=dict(tuning=len(tune), compatibility=len(replay_results),
                                                 control=len(ctrl), refined=len(fine)),
                 decision=decision, comparisons=comparisons,
                 control=list(ctrl.values()))
    json_file(output / "summary.json", final)
    print(f"Пилот завершён: {output / 'summary.json'}", flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description="Сравнительный офлайн-пилот ВТН до стационара")
    parser.add_argument("base", type=Path, help="Каталог с calibration.json")
    parser.add_argument("output", type=Path, help="Новый каталог результатов")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_pilot(args.base, args.output, args.workers)


if __name__ == "__main__":
    main()
