"""Continue a saved CVTL pilot trajectory with its original clock and controller."""

from collections import deque

import numpy as np

import protocol_pilot as pilot


def _same(actual, expected, *, atol, label):
    if not np.allclose(actual, expected, rtol=0., atol=atol, equal_nan=True):
        error = np.nanmax(np.abs(np.asarray(actual) - np.asarray(expected)))
        raise ValueError(f"Не совпадает контрольная точка {label}, отклонение {error:g}")


def _checkpoint(model, archive, indexes):
    temperatures = np.column_stack([archive[f"{node}_k"][indexes] for node in model.nodes])
    if (not np.isfinite(temperatures).all()
            or np.any((temperatures < model.grid[0]) | (temperatures > model.grid[-1]))):
        raise ValueError("Температура контрольной точки вне таблицы свойств")
    enthalpies = np.column_stack([
        np.interp(column, model.grid, table)
        for column, table in zip(temperatures.T, model.enthalpies, strict=True)
    ])
    flows = np.column_stack([archive[key][indexes] for key in pilot.FLOW_KEYS])
    return temperatures, np.column_stack((enthalpies, flows)), archive["heater_energy_j"][indexes]


def _plateau(model, history):
    """Evaluate the same 600 s criterion on exact dense-output extrema."""
    start, *ticks = history
    finish = ticks[-1]
    time = finish[0]
    samples = np.vstack([start[1][-1:], *(row[1] for row in ticks)])
    minimum = np.min([row[2] for row in ticks], axis=0)
    maximum = np.max([row[3] for row in ticks], axis=0)
    energy_delta = finish[4] - start[4]
    enthalpy_delta = finish[5] - start[5]
    metrics = pilot.plateau_metrics(samples, minimum, maximum, energy_delta)
    return dict(start_s=time - pilot.WINDOW_S, end_s=time,
                final_k=dict(zip(model.nodes, finish[1][-1].tolist(), strict=True)),
                average_heater_w=float(np.mean([row[6] for row in ticks])),
                final_heater_w=finish[6], energy_check_j=(enthalpy_delta - energy_delta).tolist(),
                **{key: value.tolist() for key, value in metrics.items()})



def _observation_range(scenario, start_index, end_index):
    """Regenerate the pilot's random streams over an absolute index range."""
    if start_index == 0:
        return pilot.observation_grid(scenario, end_index * pilot.OBS_STEP_S)
    indexes = np.arange(start_index, end_index + 1)
    time = indexes * pilot.OBS_STEP_S
    offsets, temperatures, electrical = np.random.SeedSequence(scenario.seed).spawn(3)
    rng = np.random.default_rng(offsets)
    biases = rng.normal(0., .005) + rng.normal(0., .009, size=3)
    drift = rng.uniform(-.005, .005) * np.minimum(time / pilot.COMMON_S, 1.)
    iv_bias = rng.uniform(-.0025, .0025, size=2)

    def noise(seed, sigma, width):
        stream = np.random.default_rng(seed)
        for start in range(0, start_index, 65536):
            stream.normal(0., sigma, size=(min(65536, start_index - start), width))
        return stream.normal(0., sigma, size=(len(indexes), width))

    noise_t = noise(temperatures, .002, 3)
    noise_t += biases + drift[:, None]
    noise_iv = noise(electrical, .0005, 2)
    noise_iv += 1. + iv_bias
    missing = scenario.missing & ((indexes + 1) % 97 == 0)
    temp_delay = np.where(scenario.missing & ((indexes + 1) % 20 == 0), .373, .207)
    obs = dict(time_s=time, temperature_delivery_s=time + temp_delay, iv_delivery_s=time + .021)
    obs.update({key: np.full(len(indexes), np.nan) for key in
                ("stage1_k", "stage2_k", "fixture_k", "voltage_v", "current_a")})
    return obs, noise_t, noise_iv, missing

def continue_segment(calibration, scenario, protocol, hidden, source_truth_path,
                     source_obs_path, source_result, end_s):
    """Replay the last plateau window, verify its seam, then advance from the saved state.

    The returned observations start at the first archived sample. Dense truth
    starts at the replay boundary, with absolute time and cumulative integrals
    restored from the archive.
    """
    prior = source_result.get("trajectory", source_result)
    seam = float(prior["stop_time_s"])
    if (prior["status"] != "horizon" or not np.isfinite(end_s)
            or not 0 < seam < end_s or seam % pilot.TICK_S or end_s % pilot.TICK_S):
        raise ValueError("Продолжение требует статуса horizon и целых двухсекундных тактов")
    model = pilot.PilotModel(calibration, scenario, protocol, hidden)
    node_count = len(model.nodes)
    replay_start = max(0., seam - pilot.WINDOW_S)
    seam_index = round(seam / pilot.OBS_STEP_S)
    replay_tick = round(replay_start / pilot.TICK_S)
    seam_tick = round(seam / pilot.TICK_S)
    with np.load(source_truth_path, allow_pickle=False) as archive:
        time = archive["time_s"]
        indexes = np.searchsorted(time, [replay_start, seam])
        if indexes[-1] >= len(time) or not np.array_equal(time[indexes], [replay_start, seam]):
            raise ValueError("Архив не содержит точные границы окна перед продолжением")
        if float(time[-1]) != seam:
            raise ValueError("Конец архивной траектории не совпадает со временем остановки")
        endpoints, states, energies = _checkpoint(model, archive, indexes)
        archived_time = archive["command_time_s"]
        archived_power = archive["command_w"]
        archived_request = archive["command_requested_w"]
        start_code, seam_code = archive["map_extended"][indexes]
    del time
    if not (np.array_equal(archived_time, np.arange(seam_tick) * pilot.TICK_S)
            and len(archived_power) == len(archived_request) == seam_tick
            and np.isfinite(archived_power).all() and np.isfinite(archived_request).all()):
        raise ValueError("Не совпадают такты архивных команд")
    _same(endpoints[-1], [prior["final_k"][node] for node in model.nodes],
          atol=1e-9, label="конечная температура")
    _same(archived_power[-1], prior["final_heater_w"], atol=1e-9, label="последняя мощность")

    with np.load(source_obs_path, allow_pickle=False) as archive:
        times = archive["time_s"]
        if times.ndim != 1 or len(times) == 0 or not 0 <= times[0] <= max(0., replay_start - 6.) + 1e-9:
            raise ValueError("Нужно сохранить наблюдения за 6 с перед началом окна воспроизведения")
        source_start_index = round(times[0] / pilot.OBS_STEP_S)
        source_length = seam_index - source_start_index + 1
        obs, noise_t, noise_iv, missing = _observation_range(
            scenario, source_start_index, round(end_s / pilot.OBS_STEP_S))
        for key, output in obs.items():
            values = archive[key]
            if values.shape != (source_length,):
                raise ValueError(f"Не совпадает длина архивного ряда {key}")
            if key == "time_s" or key.endswith("_delivery_s"):
                if not np.array_equal(output[:source_length], values):
                    raise ValueError(f"Не совпадает календарь наблюдений {key}")
            output[:source_length] = values

    state = states[0].copy()
    energy = float(energies[0])
    heater = float(archived_power[replay_tick - 1]) if replay_tick else 0.
    start_request = float(archived_request[replay_tick - 1]) if replay_tick else 0.
    history = deque(maxlen=round(pilot.WINDOW_S / pilot.TICK_S) + 1)
    history.append((replay_start, endpoints[:1], endpoints[0], endpoints[0],
                    model.net_energy(state[node_count:], energy), state[:node_count].copy(), heater))
    # Each part stores only the dense values exported to truth; rolling plateau
    # state is bounded independently of the duration of the continuation.
    parts = [(np.array([replay_start]), endpoints[:1], states[:1, node_count:],
              np.array([start_code]), np.array([heater]), np.array([start_request]), np.array([energy]))]
    commands, powers, requests = [], [], []
    physical_plateau = prior["physical_plateau"]
    full_plateau = None
    status, detail = "horizon", None
    maximum_rates = np.asarray(prior["peak_rate_k_min"])
    maximum_balances = np.asarray(prior["peak_net_power_w"])
    signed_deficit = pilot.TICK_S * float(np.sum(archived_request - archived_power))
    absolute_deficit = prior["absolute_deficit_j"]
    peak_deficit = prior["peak_accumulated_deficit_j"]
    ceiling_s, negative_s, slew_s, stale_s = (
        prior[key] for key in ("command_ceiling_s", "command_negative_s", "command_slew_s", "command_stale_s")
    )
    stop = replay_start
    history_length = history.maxlen

    for tick in range(replay_tick, round(end_s / pilot.TICK_S)):
        start = tick * pilot.TICK_S
        end = start + pilot.TICK_S
        last_index = round(start / pilot.OBS_STEP_S) - source_start_index
        current_obs = {key: values[max(0, last_index - 15):last_index + 1] for key, values in obs.items()}
        available = pilot.delivered_temperature(start, current_obs)
        vtn = model.temperatures(state[:node_count])[3] if model.virtual else None
        fixture = current_obs["fixture_k"][available[-1]] if len(available) else None
        if fixture is None or not model.grid[0] <= fixture <= model.grid[-1]:
            fixture = vtn
        request = pilot.command_request(start, current_obs, protocol, model, vtn)
        previous = heater
        heater = pilot.heater_command(request, previous)
        in_replay = tick < seam_tick
        if in_replay:
            if abs(heater - archived_power[tick]) > 2e-6:
                raise ValueError(f"Не воспроизводится архивная команда при t={start:g} с")
            request, heater = float(archived_request[tick]), float(archived_power[tick])
        try:
            solution = pilot.solve_interval(model, start, end, state, heater, fixture, 2., 1e-7, 1e-9)
            if not solution.success:
                status, detail = "solver_failure", solution.message
                break
            time, values, temperatures, max_rate, max_balance = pilot.interval_samples(solution, model)
            codes = pilot.map_codes(model.cooling, temperatures[:, 0], temperatures[:, 1])
        except pilot.OutsideMap as error:
            status, detail = "map_boundary", str(error)
            break
        except pilot.HeatDomainError as error:
            status, detail = "thermal_domain", str(error)
            break
        interval_energy = energy + heater * (time - start)
        state = values[:, -1].copy()
        energy = float(interval_energy[-1])
        samples = pilot.temperature_samples(model, solution.sol([start + 1., end])[:node_count])
        if end == seam:
            _same(temperatures[-1], endpoints[-1], atol=1e-6, label="стык температур")
            _same(state[node_count:], states[-1, node_count:], atol=1e-3, label="стык энергий")
            _same(energy, energies[-1], atol=1e-6, label="стык энергии нагревателя")
            if codes[-1] != seam_code:
                raise ValueError("Область карты на стыке не воспроизводится")
            # Restore exact saved values rather than passing replay roundoff on.
            state, energy = states[-1].copy(), float(energies[-1])
            values[:, -1] = state
            temperatures[-1] = samples[-1] = endpoints[-1]
            interval_energy[-1] = energy
        parts.append((time[1:], temperatures[1:], values[node_count:, 1:].T, codes[1:],
                      np.full(len(time) - 1, heater), np.full(len(time) - 1, request), interval_energy[1:]))
        history.append((end, samples, temperatures.min(axis=0), temperatures.max(axis=0),
                        model.net_energy(state[node_count:], energy), state[:node_count].copy(), heater))
        stop = end
        if in_replay:
            continue

        commands.append(start)
        powers.append(heater)
        requests.append(request)
        maximum_rates = np.maximum(maximum_rates, max_rate)
        maximum_balances = np.maximum(maximum_balances, max_balance)
        ceiling_s += pilot.TICK_S * (request > 30.)
        negative_s += pilot.TICK_S * (request < 0.)
        slew_s += pilot.TICK_S * (abs(pilot.applied_heater(request, 30.) - previous) > 4.)
        stale_s += pilot.TICK_S * (not len(available) and protocol.family != "free")
        signed_deficit += pilot.TICK_S * (request - heater)
        absolute_deficit += pilot.TICK_S * abs(request - heater)
        peak_deficit = max(peak_deficit, abs(signed_deficit))
        end_index = round(end / pilot.OBS_STEP_S) - source_start_index
        pilot.fill_observations(obs, noise_t, noise_iv, missing, solution.sol, model, heater,
                                np.arange(last_index + 1, end_index + 1))
        if len(history) == history_length:
            metrics = _plateau(model, history)
            if physical_plateau is None and all(metrics["passed"][:3]):
                physical_plateau = metrics
            if all(metrics["passed"]):
                full_plateau, status = metrics, "steady"
                break
    if stop < seam:
        raise ValueError(f"Не удалось восстановить историю до стыка: {status} {detail}")

    time, temperatures, flows, codes, heater_trace, requests_trace, energy_trace = (
        np.concatenate(values, axis=0) for values in zip(*parts, strict=True)
    )
    truth = dict(time_s=time, heater_energy_j=energy_trace, heater_w=heater_trace,
                 requested_heat_w=requests_trace, map_extended=codes,
                 command_time_s=np.r_[archived_time, commands],
                 command_w=np.r_[archived_power, powers],
                 command_requested_w=np.r_[archived_request, requests])
    for node in (*pilot.PHYSICAL, "vtn", "hidden"):
        truth[f"{node}_k"] = (temperatures[:, model.nodes.index(node)] if node in model.nodes
                              else np.full(len(time), np.nan))
    truth.update(zip(pilot.FLOW_KEYS, flows.T, strict=True))
    obs = {key: values[:round(stop / pilot.OBS_STEP_S) - source_start_index + 1] for key, values in obs.items()}
    crossings = dict(prior["crossings_s"])
    for _, low, _ in pilot.ZONES:
        key = f"{low:g}"
        if crossings[key] is not None:
            continue
        matches = np.flatnonzero((time[1:] > seam) & (temperatures[:-1, 1] > low)
                                 & (temperatures[1:, 1] <= low))
        if len(matches):
            i = matches[0]
            crossings[key] = float(np.interp(low, temperatures[i:i + 2, 1][::-1], time[i:i + 2][::-1]))
    summary = dict(status=status, stop_detail=detail, stop_time_s=stop, crossings_s=crossings,
                   source_stop_time_s=seam, replay_start_s=replay_start,
                   physical_plateau=physical_plateau, full_plateau=full_plateau,
                   final_k=dict(zip(model.nodes, temperatures[-1].tolist(), strict=True)),
                   peak_applied_w=float(np.max(truth["command_w"])),
                   final_heater_w=float(truth["command_w"][-1]),
                   peak_applied_common_w=prior["peak_applied_common_w"],
                   command_ceiling_s=ceiling_s, command_slew_s=slew_s, command_stale_s=stale_s,
                   command_negative_s=negative_s, absolute_deficit_j=absolute_deficit,
                   peak_accumulated_deficit_j=peak_deficit,
                   energy_check_j=(state[:node_count] - [table[-1] for table in model.enthalpies]
                                   - model.net_energy(state[node_count:], energy)).tolist(),
                   peak_rate_k_min=maximum_rates.tolist(), peak_net_power_w=maximum_balances.tolist())
    return obs, truth, summary
