"""Offline v3 dynamics using the existing synthetic Wirths pilot primitives."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

# The historical scripts use sibling imports. Keep new files outside the
# directory hashed as input by their resumable queues.
_LEGACY = str(Path(__file__).resolve().parents[1] / "coupled_cooldown")
sys.path.insert(0, _LEGACY)
try:
    import protocol_pilot as pilot
finally:
    sys.path.pop(0)


STAGES = pilot.PHYSICAL
FLOW_KEYS = pilot.FLOW_KEYS
TICK_S = pilot.TICK_S
OBS_STEP_S = pilot.OBS_STEP_S
LEVELS_K = pilot.LEVELS
RNG_SCHEME = "o0-pcg64-seedsequence-offsets-T1-T2-Tf-U-I-v1"
STARTUP, NEGATIVE, CEILING, SLEW, FIXED_REPLAY = 1, 2, 4, 8, 16

OBS_CHANNELS = ("stage1_k", "stage2_k", "fixture_k", "voltage_v", "current_a")
POWER_LEDGERS = ("virtual_energy_j", "request_energy_j", "limited_energy_j", "heater_energy_j")
LOSS_LEDGERS = ("sampling", "limits", "delivery")
COMMAND_FIELDS = (
    "command_time_s", "tick_id", "used_sample_id", "used_sample_delivery_s",
    "held_stage2_k", "held_fixture_k", "held_gain_w_k",
    "virtual_enthalpy_j", "virtual_k", "request_w", "limited_w",
    "applied_w", "true_heater_w", "reason_bits", *POWER_LEDGERS,
)
QUADRATURE_NODES, QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(3)


@lru_cache(maxsize=1)
def _material():
    return pilot.EqualContacts()


def subdivide_temperature_grid(grid, refinements):
    """Keep the original knots and insert midpoints at each refinement."""
    for _ in range(refinements):
        grid = np.sort(np.r_[grid, (grid[1:] + grid[:-1]) / 2.])
    return grid


@dataclass(frozen=True)
class Law:
    law_id: str
    reference_mass_kg: float | None = None
    reference_gain_w_k: float | None = None
    gain_interval_k: tuple[float, float] | None = None
    gain_multiplier: float = 1.
    temperature_k: np.ndarray | None = None
    capacity_j_k: np.ndarray | None = None
    enthalpy_j: np.ndarray | None = None

    @property
    def active(self):
        return self.enthalpy_j is not None

    @property
    def needs_port(self):
        return self.active

    def feedback(self, obs, tick_s, port):
        return 0., np.nan, np.nan

    def gain(self, stage2_k):
        if not 2.8 <= stage2_k <= 300.:
            raise pilot.HeatDomainError("Наблюдаемая T₂ вне области расписания связи")
        if self.gain_interval_k is None:
            return self.reference_gain_w_k
        low, high = self.gain_interval_k
        if not low < stage2_k < high:
            return self.reference_gain_w_k
        coordinate = (np.log(stage2_k) - np.log(low)) / (np.log(high) - np.log(low))
        ramp = min(1., coordinate * 10., (1. - coordinate) * 10.)
        bump = (1. - np.cos(np.pi * ramp)) / 2.
        return float(self.reference_gain_w_k * self.gain_multiplier ** bump)

    def table(self):
        if not self.active:
            return {}
        return dict(temperature_k=self.temperature_k, capacity_j_k=self.capacity_j_k,
                    enthalpy_j=self.enthalpy_j)


def resolve_law(law, *, refined=False, table_refinements=None):
    """Resolve one frozen mechanism row to a complete J/K and J table."""
    law_id = law["law_id"]
    if law_id == "F":
        return Law(law_id)
    if law["tail_policy"] != "natural":
        raise ValueError("Для v3 MECHANISM нужен естественный хвост")
    mass = float(law["reference_mass_kg"])
    gain = float(law["reference_G293_w_k"])
    if not (np.isfinite(mass) and mass > 0. and .05 <= gain <= 100.):
        raise ValueError("Масса или базовая связь вне области закона")
    copper = _material()
    refinements = int(refined) if table_refinements is None else table_refinements
    grid = subdivide_temperature_grid(copper.grid_k, refinements)
    cp = copper.specific_heat_capacity(grid)
    capacity = mass * cp
    modifier = law["modifier"]
    interval = None
    multiplier = 1.
    if modifier == "local_bridge_bump":
        low, high = (float(law[key]) for key in ("observed_T2_low_k", "observed_T2_high_k"))
        multiplier = float(law["bridge_multiplier"])
        if not (4. <= low < high <= 300. and .05 <= gain * multiplier <= 100.):
            raise ValueError("Локальный множитель моста вне области закона")
        interval = (low, high)
    elif modifier == "constant_energy_capacity_mix":
        fraction = float(law["energy_transfer_fraction"])
        target = law["capacity_target"]
        if not (0. <= fraction <= 1. and target in ("mid", "cold")):
            raise ValueError("Неверная доля или целевой базис запаса")
        cold = 1. / (1. + (grid / 10.) ** 8)
        warm = 1. / (1. + (30. / grid) ** 8)
        basis = (cold if target == "cold" else 1. - cold - warm) * cp
        i4 = np.searchsorted(grid, 4.)
        energy = pilot._integral(grid[i4:], capacity[i4:])[-1]
        normalization = pilot._integral(grid[i4:], basis[i4:])[-1]
        capacity = (1. - fraction) * capacity + fraction * energy * basis / normalization
    elif modifier != "none":
        raise ValueError(f"Неизвестное изменение закона {modifier}")
    enthalpy = pilot._integral(grid, capacity)
    if not (np.isfinite(capacity).all() and np.all(capacity > 0.) and np.all(np.diff(enthalpy) > 0.)):
        raise ValueError("Таблица виртуальной энтальпии должна строго возрастать")
    return Law(law_id, mass, gain, interval, multiplier, grid, capacity, enthalpy)


@dataclass(frozen=True)
class Port:
    sample_id: int
    delivery_s: float
    stage2_k: float
    fixture_k: float
    gain_w_k: float


class ForwardModel(pilot.PilotModel):
    flow_keys = FLOW_KEYS

    def __init__(self, calibration, scenario, law, *, hidden=(0., 0.), storage=1., cooling=None):
        config = pilot.Scenario(
            scenario.get("scenario_id", "N"), 0, contact=float(scenario.get("Gc_factor", 1.)),
            fixture_area=float(scenario.get("Af_m2", 0.)), storage=storage,
        )
        massless_vtn = law.active and law.reference_mass_kg is None
        protocol = pilot.Protocol(law.law_id, "vtn" if law.active and not massless_vtn else "free",
                                  mass=law.reference_mass_kg or 0.,
                                  conductance=law.reference_gain_w_k or 0.)
        super().__init__(calibration, config, protocol, hidden, cooling=cooling)
        self.mass_kg = dict(zip(self.nodes, self.masses.tolist(), strict=True))
        self.mass_kg.pop("hidden", None)  # The hidden table is effective storage, with no identified mass.
        self.areas[:2] *= [float(scenario.get(key, 1.)) for key in ("A1_factor", "A2_factor")]
        for node, key in ((1, "H2_scale"), (2, "Hf_scale")):
            factor = float(scenario.get(key, 1.))
            if not np.isfinite(factor) or factor <= 0.:
                raise ValueError(f"Недопустимый масштаб {key}")
            self.enthalpies[node] *= factor
            self.capacities[node] *= factor
            if node == 1 and self.hidden:
                self.enthalpies[-1] *= factor
                self.capacities[-1] *= factor
                self.hidden_capacity *= factor
        if law.active:
            if not np.array_equal(self.grid, law.temperature_k):
                self.enthalpies = [np.interp(law.temperature_k, self.grid, table)
                                   for table in self.enthalpies]
                self.capacities = np.array([np.interp(law.temperature_k, self.grid, table)
                                            for table in self.capacities])
                if self.hidden:
                    self.hidden_capacity = np.interp(law.temperature_k, self.grid, self.hidden_capacity)
                self.grid = law.temperature_k
            if massless_vtn:
                self.virtual = True
                self.nodes.insert(3, "vtn")
                self.enthalpies.insert(3, law.enthalpy_j)
                self.capacities = np.insert(self.capacities, 3, law.capacity_j_k, axis=0)
            else:
                i = self.nodes.index("vtn")
                self.enthalpies[i] = law.enthalpy_j
                self.capacities[i] = law.capacity_j_k
        self.reference_bridge = self.copper.conductance(293.)

    def bridge(self, vtn_k, port):
        return port.gain_w_k / self.reference_bridge * self.copper.bridge(vtn_k, port.fixture_k)

    def metadata(self, calibration, scenario):
        return dict(nodes=self.nodes, mass_kg=self.mass_kg,
                    radiation_areas_m2=dict(zip(STAGES, self.areas.tolist())), Gc_factor=self.contact,
                    stage2_extra_capacity_j_k=calibration["stage2_extra_capacity_j_k"],
                    H2_scale=float(scenario.get("H2_scale", 1.)), Hf_scale=float(scenario.get("Hf_scale", 1.)))


def observation_frame(seed, horizon_s):
    """O0 random values are keyed by channel and absolute sample index."""
    count = round(horizon_s / OBS_STEP_S) + 1
    indexes = np.arange(count)
    time_s = indexes * OBS_STEP_S
    streams = [np.random.default_rng(state) for state in np.random.SeedSequence(seed).spawn(6)]
    offsets, *channels = streams
    common = offsets.normal(0., .005)
    bias_t = offsets.normal(0., .009, size=3) + common
    drift = offsets.uniform(-.005, .005) * np.minimum(time_s / pilot.COMMON_S, 1.)
    bias_iv = offsets.uniform(-.0025, .0025, size=2)
    noise_t = np.column_stack([channel.normal(0., .002, count) for channel in channels[:3]])
    noise_t += bias_t + drift[:, None]
    noise_iv = np.column_stack([channel.normal(0., .0005, count) for channel in channels[3:]])
    noise_iv += 1. + bias_iv
    temp_delay = np.where((indexes + 1) % 20 == 0, .373, .207)
    obs = dict(time_s=time_s, sample_id=indexes, temperature_delivery_s=time_s + temp_delay,
               iv_delivery_s=time_s + pilot.IV_APERTURE_S)
    obs.update({name: np.full(count, np.nan) for name in OBS_CHANNELS})
    # O0 inherits the co-acquired missing row of the pilot, including U/I.
    missing = (indexes + 1) % 97 == 0
    return obs, noise_t, noise_iv, missing


def select_port(obs, tick_s, law, last_id):
    """Find the newest usable delivered input within two seconds."""
    hi = round(tick_s / OBS_STEP_S) + 1
    lo = max(0, hi - round(TICK_S / OBS_STEP_S) - 1)
    t2 = obs["stage2_k"][lo:hi]
    tf = obs["fixture_k"][lo:hi]
    delivery = obs["temperature_delivery_s"][lo:hi]
    usable = ((delivery <= tick_s) & (obs["time_s"][lo:hi] >= tick_s - TICK_S - 1e-10)
              & (t2 >= 2.8) & (t2 <= 300.))
    if law.active:
        usable &= (tf >= 2.8) & (tf <= 300.)
    indexes = np.flatnonzero(usable)
    if len(indexes):
        i = int(indexes[-1])
        return Port(lo + i, float(delivery[i]), float(t2[i]),
                    float(tf[i]) if law.active else np.nan,
                    law.gain(t2[i]) if law.active else np.nan)
    if last_id < 0:
        return Port(-1, np.nan, 300., 300. if law.active else np.nan,
                    law.gain(300.) if law.active else np.nan)
    return None


def _continuous_stats(solution, model, edges, dense_time, dense_temperature, dense_codes):
    """Integrate temperatures over dense Radau steps and preserve per-bin extrema."""
    # The sample boundaries also split the quadrature, so each integral can
    # be differenced directly at the exact estimator endpoints.
    time = np.unique(np.r_[edges, solution.t])
    mid = (time[:-1] + time[1:]) / 2.
    half_width = np.diff(time) / 2.
    points = mid[:, None] + half_width[:, None] * QUADRATURE_NODES
    samples = pilot.temperature_samples(model, solution.sol(points.ravel())[:len(model.nodes)])
    integrals = half_width[:, None] * np.einsum(
        "ijk,j->ik", samples.reshape(len(mid), -1, len(model.nodes)), QUADRATURE_WEIGHTS,
    )
    boundary_indexes = np.searchsorted(time, edges)
    integrated = np.diff(np.vstack((np.zeros(len(model.nodes)), np.cumsum(integrals, axis=0)))[
        boundary_indexes], axis=0)

    left = np.searchsorted(dense_time, edges[:-1] - 1e-10)
    right = np.searchsorted(dense_time, edges[1:] + 1e-10)
    minimum = np.array([dense_temperature[a:b].min(axis=0) for a, b in zip(left, right)])
    maximum = np.array([dense_temperature[a:b].max(axis=0) for a, b in zip(left, right)])
    bin_codes = np.array([np.bitwise_or.reduce(dense_codes[a:b]) for a, b in zip(left, right)])
    support = (dense_codes == 0).astype(float)
    original = np.r_[0., np.cumsum(np.diff(dense_time) * (support[1:] + support[:-1]) / 2.)]
    original = np.diff(np.interp(edges, dense_time, original))
    return integrated, minimum, maximum, bin_codes, original


def _plateau(model, history, end_s):
    first, *rows = history
    temperatures = np.vstack([first[0][-1:], *(row[0] for row in rows)])
    minimum = np.min([row[1] for row in rows], axis=0)
    maximum = np.max([row[2] for row in rows], axis=0)
    net = rows[-1][3] - first[3]
    metrics = pilot.plateau_metrics(temperatures, minimum, maximum, net)
    return dict(begin_s=end_s - pilot.WINDOW_S, end_s=end_s,
                **{key: value.tolist() for key, value in metrics.items()})


def _crossings(times, temperatures, delivery=None):
    valid = np.isfinite(temperatures)
    times, temperatures = times[valid], temperatures[valid]
    if delivery is not None:
        delivery = delivery[valid]
    crossings, availability = {}, {}
    for level in LEVELS_K:
        hits = np.flatnonzero((temperatures[:-1] > level) & (temperatures[1:] <= level))
        crossing = ready = None
        if len(hits):
            i = hits[0]
            crossing = float(np.interp(level, temperatures[i:i+2][::-1], times[i:i+2][::-1]))
            if delivery is not None:
                ready = float(max(delivery[i:i+2]))
        crossings[f"{level:g}"] = crossing
        availability[f"{level:g}"] = ready
    return crossings, availability


def _truth_arrays(time, nodes=STAGES, flow_keys=FLOW_KEYS):
    truth = {"time_s": time}
    for node in dict.fromkeys((*STAGES, "vtn", *nodes)):
        for suffix in ("k", "enthalpy_j", "integral_k_s", "bin_min_k", "bin_max_k"):
            truth[f"{node}_{suffix}"] = np.full(len(time), np.nan)
    for key in (*flow_keys, *(key.removesuffix("_energy_j") + "_w" for key in flow_keys),
                "heater_energy_j", "true_heater_w", "map_original_time_s"):
        truth[key] = np.zeros(len(time))
    for key in ("map_extended", "map_bin_extension_codes", "command_transition_count"):
        truth[key] = np.zeros(len(time), dtype=np.int32)
    return truth


def _finish_observations(obs, last, missing, apertures=(pilot.APERTURE_S, pilot.IV_APERTURE_S)):
    obs = {key: values[:last + 1] for key, values in obs.items()}
    for key in OBS_CHANNELS:
        values = obs[key]
        valid = np.isfinite(values)
        if key in ("voltage_v", "current_a"):
            valid &= values >= 0.
        obs[f"{key.removesuffix('_k')}_valid" if key in OBS_CHANNELS[:3] else f"{key}_valid"] = valid
        obs[f"{key}_reason_code"] = np.where(valid, 0, np.where(missing[:last + 1], 1, 2)).astype(np.uint8)
    obs["iv_valid"] = obs["voltage_v_valid"] & obs["current_a_valid"]
    for stream, aperture in zip(("temperature", "iv"), apertures, strict=True):
        obs[f"{stream}_measurement_start_s"] = np.maximum(obs["time_s"] - aperture, 0.)
        obs[f"{stream}_measurement_end_s"] = obs["time_s"]
        obs[f"{stream}_read_start_s"] = obs["time_s"]
        obs[f"{stream}_read_end_s"] = obs[f"{stream}_delivery_s"]
    return obs


def _validate_replay(replay):
    if replay is None:
        return None
    times, powers = (np.asarray(value, dtype=float) for value in replay)
    if (times.ndim != 1 or not len(times) or times.shape != powers.shape
            or not np.array_equal(times, np.arange(len(times)) * TICK_S)
            or not np.all(np.isfinite(powers) & (powers >= 0.) & (powers <= 30.))
            or np.any(np.abs(np.diff(np.r_[0., powers])) > 4. + 1e-10)):
        raise ValueError("Для реплея требуется полная программа допустимых команд с t=0")
    return powers


def simulate(calibration, scenario, law, seed, *, horizon_s=pilot.HORIZON_S, refined=False, replay=None,
             model_factory=ForwardModel, observation_model=None, stop_at_plateau=True,
             max_horizon_s=pilot.HORIZON_S, numerical_settings=None):
    """Execute a single synthetic segment and return its committed tick prefix."""
    if (not np.isfinite(horizon_s) or not TICK_S <= horizon_s <= max_horizon_s
            or horizon_s % TICK_S):
        raise ValueError(f"Горизонт должен содержать целые тики и не превышать {max_horizon_s / 3600:g} ч")
    if calibration.get("hardware_enabled", False) is not False:
        raise ValueError("Сценарий запрещает аппаратное подключение")
    law = law if isinstance(law, Law) else resolve_law(law, refined=refined)
    model = model_factory(calibration, scenario, law)
    node_count = len(model.nodes)
    flow_keys = model.flow_keys
    initial_enthalpy = np.array([table[-1] for table in model.enthalpies])
    state = np.r_[initial_enthalpy, np.zeros(len(flow_keys))]
    frame = observation_frame if observation_model is None else observation_model.frame
    fill = pilot.fill_observations if observation_model is None else observation_model.fill
    obs, noise_t, noise_iv, missing = frame(seed, horizon_s)
    for key, bias in zip(OBS_CHANNELS[:3], noise_t[0], strict=True):
        obs[key][0] = 300. + bias
    obs["voltage_v"][0] = obs["current_a"][0] = 0.
    truth = _truth_arrays(obs["time_s"], model.nodes, flow_keys)
    for i, node in enumerate(model.nodes):
        truth[f"{node}_k"][0] = truth[f"{node}_bin_min_k"][0] = truth[f"{node}_bin_max_k"][0] = 300.
        truth[f"{node}_enthalpy_j"][0] = initial_enthalpy[i]
        truth[f"{node}_integral_k_s"][0] = 0.
    start_port = select_port(obs, 0., law, -1) if law.needs_port else None
    initial_powers = model.powers(state, 0., start_port)[node_count:]
    for key, power in zip(flow_keys, initial_powers, strict=True):
        truth[key.removesuffix("_energy_j") + "_w"][0] = power
    truth["map_extended"][0] = truth["map_bin_extension_codes"][0] = pilot.map_codes(
        model.cooling, np.array([300.]), np.array([300.]),
    )[0]
    commands = []
    speed_diagnostics = []
    midpoints = []
    events = []
    history = deque(maxlen=round(pilot.WINDOW_S / TICK_S) + 1)
    history.append((np.full((1, node_count), 300.), None, None, np.zeros(node_count)))
    physical_plateau = full_plateau = None
    previous_physical_pass = False
    terminal_reason, stop_detail, attempted_end = "horizon", None, None
    max_step, rtol, atol = (1., 1e-8, 1e-10) if refined else (2., 1e-7, 1e-9)
    if numerical_settings is not None:
        max_step, rtol, atol = numerical_settings
    ledgers = np.zeros(4)
    abs_losses = np.zeros(3)
    peak_losses = np.zeros(3)
    reason_counts = np.zeros(5, dtype=int)
    replay_powers = _validate_replay(replay)
    previous = 0.
    last_sample_id = -1
    transitions = last = 0

    for tick in range(round(horizon_s / TICK_S)):
        start = tick * TICK_S
        end = start + TICK_S
        i = round(start / OBS_STEP_S)
        j = round(end / OBS_STEP_S)
        port = select_port(obs, start, law, last_sample_id) if law.needs_port else None
        if law.needs_port and port is None:
            terminal_reason, stop_detail = "stale_input", "Нет пригодного доставленного входа не старше 2 с"
            break
        virtual_h = float(state[3]) if law.active else np.nan
        virtual_k = model.temperatures(state[:node_count])[3] if law.active else np.nan
        request, rate, rate_error = ((model.bridge(virtual_k, port), np.nan, np.nan) if law.active
                                     else law.feedback(obs, start, port))
        clipped = pilot.applied_heater(request, 30.)
        limited = pilot.heater_command(request, previous)
        heater = limited
        reason = ((STARTUP if port is not None and port.sample_id < 0 else 0)
                  | (NEGATIVE if request < 0. else 0) | (CEILING if request > 30. else 0)
                  | (SLEW if abs(clipped - previous) > 4. else 0))
        if replay_powers is not None:
            if tick >= len(replay_powers):
                terminal_reason, stop_detail = "horizon", "Конец заданной программы мощности"
                break
            heater = float(replay_powers[tick])
            reason |= FIXED_REPLAY
        try:
            solution = pilot.solve_interval(model, start, end, state, heater, port, max_step, rtol, atol)
            if not solution.success:
                terminal_reason, stop_detail, attempted_end = "solver_failure", solution.message, end
                break
            dense_time, _, dense_temperature, _, _ = pilot.interval_samples(solution, model)
            dense_codes = pilot.map_codes(model.cooling, dense_temperature[:, 0], dense_temperature[:, 1])
            edges = truth["time_s"][i:j + 1].copy()
            edges[0], edges[-1] = start, end
            resolved = solution.sol(edges[1:])
            temperatures = pilot.temperature_samples(model, resolved[:node_count])
            codes = pilot.map_codes(model.cooling, temperatures[:, 0], temperatures[:, 1])
            integrated, minimum, maximum, bin_codes, original = _continuous_stats(
                solution, model, edges, dense_time, dense_temperature, dense_codes,
            )
            powers = np.array([model.powers(values, heater, port)[node_count:]
                               for values in resolved.T])
        except pilot.OutsideMap as error:
            terminal_reason, stop_detail, attempted_end = "map_boundary", str(error), end
            break
        except pilot.HeatDomainError as error:
            terminal_reason, stop_detail, attempted_end = "thermal_domain", str(error), end
            break

        sample_ids = np.arange(i + 1, j + 1)
        fill(obs, noise_t, noise_iv, missing, solution.sol, model, heater, sample_ids)

        for n, node in enumerate(model.nodes):
            truth[f"{node}_k"][i + 1:j + 1] = temperatures[:, n]
            truth[f"{node}_enthalpy_j"][i + 1:j + 1] = resolved[n]
            integral = truth[f"{node}_integral_k_s"]
            integral[i + 1:j + 1] = integral[i] + np.cumsum(integrated[:, n])
            truth[f"{node}_bin_min_k"][i + 1:j + 1] = minimum[:, n]
            truth[f"{node}_bin_max_k"][i + 1:j + 1] = maximum[:, n]
        for key, energy_row, power_row in zip(flow_keys, resolved[node_count:], powers.T, strict=True):
            truth[key][i + 1:j + 1] = energy_row
            truth[key.removesuffix("_energy_j") + "_w"][i + 1:j + 1] = power_row
        truth["true_heater_w"][i + 1:j + 1] = heater
        truth["heater_energy_j"][i + 1:j + 1] = ledgers[3] + heater * (edges[1:] - start)
        truth["map_extended"][i + 1:j + 1] = codes
        truth["map_bin_extension_codes"][i + 1:j + 1] = bin_codes
        truth["map_original_time_s"][i + 1:j + 1] = truth["map_original_time_s"][i] + np.cumsum(original)
        transitions += int(heater != previous)
        truth["command_transition_count"][i + 1:j + 1] = transitions
        if port is not None:
            last_sample_id = port.sample_id
        commands.append((start, tick, last_sample_id, port.delivery_s if port else np.nan,
                         port.stage2_k if port else np.nan, port.fixture_k if port else np.nan,
                         port.gain_w_k if port else np.nan, virtual_h, virtual_k, request,
                         limited, heater, heater, reason, *ledgers))
        if law.needs_port and not law.active:
            speed_diagnostics.append((rate, rate_error))

        energy_qv = truth["virtual_bridge_energy_j"][j] - truth["virtual_bridge_energy_j"][i]
        increments = np.r_[energy_qv, TICK_S * np.array([request, limited, heater])]
        # At a held port qv moves monotonically toward zero, so qv-P_req
        # has a constant sign on the interval. The other powers are held.
        abs_losses += np.abs(increments[:-1] - increments[1:])
        ledgers += increments
        peak_losses = np.maximum(peak_losses, np.abs(ledgers[:-1] - ledgers[1:]))
        reason_counts += [(reason & bit) != 0 for bit in (STARTUP, NEGATIVE, CEILING, SLEW, FIXED_REPLAY)]
        state = resolved[:, -1].copy()
        samples = pilot.temperature_samples(model, solution.sol([start + 1., end])[:node_count])
        midpoints.append(samples[0])
        net = model.net_energy(state[node_count:], ledgers[3])
        history.append((samples, minimum.min(axis=0), maximum.max(axis=0), net))
        previous, last = heater, j

        if len(history) == history.maxlen:
            entry = _plateau(model, history, end)
            physical_pass = all(entry["passed"][:3])
            if physical_pass != previous_physical_pass:
                events.append(dict(kind="physical_plateau", passed=physical_pass, time_s=end))
            if physical_pass and physical_plateau is None:
                physical_plateau = entry
            previous_physical_pass = physical_pass
            if full_plateau is None and all(entry["passed"]):
                full_plateau = entry
                events.append(dict(kind="full_plateau", passed=True, time_s=end))
                if stop_at_plateau:
                    terminal_reason = "steady"
                    break

    stop = last * OBS_STEP_S
    apertures = (pilot.APERTURE_S, pilot.IV_APERTURE_S) if observation_model is None else observation_model.apertures
    obs = _finish_observations(obs, last, missing, apertures)
    truth = {key: values[:last + 1] for key, values in truth.items()}
    command_fields = {}
    for key, column in zip(COMMAND_FIELDS, zip(*commands) if commands else [()] * len(COMMAND_FIELDS)):
        dtype = np.int64 if key in ("tick_id", "used_sample_id", "reason_bits") else np.float64
        command_fields[key] = np.asarray(column, dtype=dtype)
    if law.needs_port and not law.active:
        rates = np.asarray(speed_diagnostics).reshape(-1, 2)
        command_fields["estimated_rate_k_s"], command_fields["estimated_rate_std_error_k_s"] = rates.T
    for key in ("request_time_s", "send_time_s", "apply_time_s", "ack_time_s"):
        command_fields[key] = command_fields["command_time_s"]
    for node, column in zip(model.nodes, np.asarray(midpoints).reshape(-1, node_count).T, strict=True):
        command_fields[f"{node}_midpoint_k"] = column

    crossings, _ = _crossings(truth["time_s"], truth["stage2_k"])
    observed_crossings, observed_available = _crossings(
        obs["time_s"], obs["stage2_k"], obs["temperature_delivery_s"],
    )
    history_start = max(0., stop - pilot.WINDOW_S)
    last_port = None
    if law.needs_port and commands:
        keys = ("held_stage2_k", "held_fixture_k", "held_gain_w_k") if law.active else ("held_stage2_k",)
        last_port = {key: float(command_fields[key][-1]) for key in keys}
    summary = dict(
        terminal_reason=terminal_reason, stop_time_s=stop, stop_detail=stop_detail,
        attempted_end_s=attempted_end, crossings_s=crossings, observed_crossings_s=observed_crossings,
        observed_crossing_delivery_s=observed_available, target4_reached=crossings["4"] is not None,
        target4_observed=observed_crossings["4"] is not None, physical_plateau=physical_plateau,
        full_plateau=full_plateau, final_k=dict(zip(model.nodes, model.temperatures(state[:node_count]).tolist())),
        final_enthalpy_j=dict(zip(model.nodes, state[:node_count].tolist())),
        final_heater_w=previous, electrical_topology="lumped_equivalent", events=events,
        energy_check_j=(state[:node_count] - initial_enthalpy - model.net_energy(
            state[node_count:], ledgers[3])).tolist(),
        energy_counters_j=dict(zip(POWER_LEDGERS, ledgers.tolist())),
        energy_losses_j={key: dict(signed=float(signed), absolute=float(absolute), peak_absolute=float(peak))
                         for key, signed, absolute, peak in zip(
                             LOSS_LEDGERS, ledgers[:-1] - ledgers[1:], abs_losses, peak_losses, strict=True)},
        command_reason_duration_s=dict(zip(
            ("startup", "negative", "ceiling", "slew", "fixed_replay"), (reason_counts * TICK_S).tolist())),
        resolved_model=model.metadata(calibration, scenario),
        observation_profile=dict(id="O0", rng_scheme=RNG_SCHEME, seed=int(seed),
                                 sample_period_s=OBS_STEP_S, temperature_aperture_s=pilot.APERTURE_S,
                                 temperature_delays_s=[.207, .373], long_delay_period=20,
                                 electrical_aperture_s=pilot.IV_APERTURE_S, electrical_delay_s=pilot.IV_APERTURE_S,
                                 missing_period=97, missing_scope="coacquired_temperature_and_electrical",
                                 common_offset_std_k=.005, channel_offset_std_k=.009,
                                 temperature_noise_std_k=.002, drift_range_k=[-.005, .005],
                                 drift_s=pilot.COMMON_S, electrical_bias_range=[-.0025, .0025],
                                 electrical_noise_std=.0005, filter_lag_s=0., quantization=0.,
                                 sense="synthetic_fixture_lumped", resistance_endpoints_ohm=[8., 10.]),
        numerics=dict(method="Radau", rtol=rtol, atol=atol, max_step_s=max_step,
                      temperature_integral="three_point_gauss_per_dense_step_split_at_observation_grid",
                      original_map_fraction="dense_support_trapezoid"),
        checkpoint=dict(time_s=stop, tick_id=len(commands), sample_id=last,
                        history_begin_s=history_start, history_begin_sample_id=round(history_start / OBS_STEP_S),
                        previous_heater_w=previous, last_used_sample_id=last_sample_id,
                        enthalpies_j=state[:node_count].tolist(),
                        integrals_j=dict(zip(flow_keys, state[node_count:].tolist())),
                        ledgers_j=dict(zip(POWER_LEDGERS, ledgers.tolist())),
                        rng_scheme=RNG_SCHEME, seed=int(seed), controller_state="no_filter",
                        last_port=last_port),
    )
    if numerical_settings is not None:
        summary["numerics"]["enthalpy_grid_points"] = len(model.grid)
    if observation_model is not None:
        summary["observation_profile"].update(observation_model.metadata())
    if law.needs_port and not law.active:
        summary["energy_losses_j"]["sampling"] = dict(signed=None, absolute=None, peak_absolute=None)
    return obs, command_fields, truth, summary


def replay_controller(obs, law, *, refined=False):
    """Reconstruct causal virtual state and commands from observations alone."""
    law = law if isinstance(law, Law) else resolve_law(law, refined=refined)
    count = round(obs["time_s"][-1] / TICK_S)
    times = np.arange(count) * TICK_S
    result = {"command_time_s": times, "used_sample_id": np.full(count, -1),
              "virtual_enthalpy_j": np.full(count, np.nan), "request_w": np.zeros(count),
              "applied_w": np.zeros(count)}
    if not law.needs_port:
        return result
    copper = _material()
    reference = copper.conductance(293.)
    max_step, rtol, atol = (1., 1e-8, 1e-10) if refined else (2., 1e-7, 1e-9)
    enthalpy = law.enthalpy_j[-1] if law.active else np.nan
    if not law.active:
        result["estimated_rate_k_s"] = np.full(count, np.nan)
        result["estimated_rate_std_error_k_s"] = np.full(count, np.nan)
    sample = -1
    previous = 0.
    for tick, time_s in enumerate(times):
        port = select_port(obs, time_s, law, sample)
        if port is None:
            raise ValueError("Журнал содержит завершённый такт после потери наблюдения")
        sample = port.sample_id
        result["used_sample_id"][tick] = sample
        if not law.active:
            request, rate, rate_error = law.feedback(obs, time_s, port)
            previous = pilot.heater_command(request, previous)
            result["request_w"][tick] = request
            result["applied_w"][tick] = previous
            result["estimated_rate_k_s"][tick] = rate
            result["estimated_rate_std_error_k_s"][tick] = rate_error
            continue

        def flow(_t, state):
            if not -1e-9 <= state[0] <= law.enthalpy_j[-1] + 1e-9:
                raise pilot.HeatDomainError("Энтальпия реплея вне таблицы")
            temperature = np.interp(state[0], law.enthalpy_j, law.temperature_k)
            return [-port.gain_w_k / reference * copper.bridge(temperature, port.fixture_k)]

        def jacobian(_t, state):
            temperature = np.interp(state[0], law.enthalpy_j, law.temperature_k)
            capacity = np.interp(temperature, law.temperature_k, law.capacity_j_k)
            return [[-port.gain_w_k / reference * copper.conductance(temperature) / capacity]]

        request = -flow(time_s, (enthalpy,))[0]
        applied = pilot.heater_command(request, previous)
        result["virtual_enthalpy_j"][tick] = enthalpy
        result["request_w"][tick] = request
        result["applied_w"][tick] = applied
        solution = pilot.solve_ivp(flow, (time_s, time_s + TICK_S), [enthalpy], method="Radau",
                                   jac=jacobian, max_step=max_step, rtol=rtol, atol=atol)
        if not solution.success:
            raise ValueError(f"Сбой реплея виртуальной энтальпии: {solution.message}")
        enthalpy = float(solution.y[0, -1])
        previous = applied
    return result
