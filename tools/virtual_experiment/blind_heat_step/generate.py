"""Generate the offline baseline and a trial with a private heat step."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from thermal import Enthalpy, OBSERVATION_FIELDS, SAMPLE_S, TEMPERATURE_RESOLUTION_K


SOURCE = Path(__file__).with_name("kde420_reference.csv")
SOURCE_SHA256 = "49f9b94cb5240de7ea2257ac40658ed4ef8e291f3cacd00305dd2c72ce63dff9"
START_K = (300.0, 300.0)
END_S = 2000.0
STEP = {"start_s": 1842.25, "end_s": 1890.25, "power_w": 1.0}
COARSE_STEP_S = 4.0
FINE_STEP_S = 2.0
CONVERGENCE_LIMIT_K = 0.01


class Reference:
    def __init__(self):
        digest = sha256(SOURCE.read_bytes()).hexdigest()
        if digest != SOURCE_SHA256:
            raise ValueError("Исходная оцифровка KDE420 изменилась")
        source = np.loadtxt(SOURCE, delimiter=",", skiprows=1)
        time_min = source[:, 0] * 60
        selected = source[(time_min >= 15 - 0.001) & (time_min <= 42 + 0.001)]
        self.time_s = np.r_[0.0, selected[:, 0] * 3600 - 480]
        self.temperature_k = np.vstack((START_K, selected[:, 1:]))
        if not (np.all(np.diff(self.time_s) > 0)
                and np.all(np.diff(self.temperature_k, axis=0) < 0)):
            raise ValueError("Опорная траектория должна строго захолаживаться")
        self.curve = tuple(
            PchipInterpolator(self.time_s, self.temperature_k[:, stage], extrapolate=False)
            for stage in range(2)
        )
        self.derivative = tuple(curve.derivative() for curve in self.curve)
        self.source_points = len(source)

    def at_temperature(self, stage, temperature_k):
        temperatures = self.temperature_k[:, stage]
        if not temperatures[-1] <= temperature_k <= temperatures[0]:
            raise ValueError("Температура вышла за опору KDE420")
        index = np.searchsorted(-temperatures, -temperature_k)
        if temperatures[index] == temperature_k:
            time_s = self.time_s[index]
        else:
            time_s = brentq(
                lambda t: float(self.curve[stage](t)) - temperature_k,
                self.time_s[index - 1], self.time_s[index],
            )
        return float(self.derivative[stage](time_s)), float(self.curve[1 - stage](time_s))

    def net_cooling(self, temperature_k, enthalpy):
        warm, cold = temperature_k
        slopes = (0.08 * warm / 120, -0.05 * cold / 100)
        cooling_w = []
        for stage in range(2):
            temperature = temperature_k[stage]
            rate_k_s, other_reference_k = self.at_temperature(stage, temperature)
            correction_w = slopes[stage] * (temperature_k[1 - stage] - other_reference_k)
            cooling_w.append(-enthalpy.capacity(stage, temperature) * rate_k_s + correction_w)
        return np.asarray(cooling_w)


def simulate(reference, enthalpy, time_s, segments, max_step_s):
    energy = [enthalpy.energy(stage, temperature) for stage, temperature in enumerate(START_K)]
    sampled_j = np.empty((2, len(time_s)))
    begin_s, first = 0.0, 0
    for end_s, input_w in segments:
        def derivative(_time_s, energy_j):
            temperature_k = [
                enthalpy.temperature(stage, value) for stage, value in enumerate(energy_j)
            ]
            return np.asarray([0.0, input_w]) - reference.net_cooling(temperature_k, enthalpy)

        integration = solve_ivp(
            derivative, (begin_s, end_s), energy, dense_output=True,
            rtol=1e-8, atol=1e-8, max_step=max_step_s,
        )
        if not integration.success:
            raise RuntimeError(integration.message)
        last = np.searchsorted(time_s, end_s, side="right")
        if last > first:
            sampled_j[:, first:last] = integration.sol(time_s[first:last])
        energy = integration.y[:, -1]
        begin_s, first = end_s, last
    if first != len(time_s):
        raise ValueError("Интегрирование не охватило все метки наблюдений")
    return np.column_stack([
        enthalpy.temperature(stage, sampled_j[stage]) for stage in range(2)
    ])


def write_observations(path, time_s, temperatures_k):
    reported_k = np.round(temperatures_k / TEMPERATURE_RESOLUTION_K) * TEMPERATURE_RESOLUTION_K
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(OBSERVATION_FIELDS)
        writer.writerows(
            (f"{time:.1f}", f"{warm:.3f}", f"{cold:.3f}")
            for time, (warm, cold) in zip(time_s, reported_k, strict=True)
        )


def generate(output, catalog):
    reference = Reference()
    enthalpy = Enthalpy(catalog)
    time_s = np.arange(round(END_S / SAMPLE_S) + 1) * SAMPLE_S
    baseline_segments = ((END_S, 0.0),)
    trial_segments = ((STEP["start_s"], 0.0), (STEP["end_s"], STEP["power_w"]), (END_S, 0.0))
    baseline = simulate(reference, enthalpy, time_s, baseline_segments, FINE_STEP_S)
    trial = simulate(reference, enthalpy, time_s, trial_segments, FINE_STEP_S)
    baseline_coarse = simulate(reference, enthalpy, time_s, baseline_segments, COARSE_STEP_S)
    trial_coarse = simulate(reference, enthalpy, time_s, trial_segments, COARSE_STEP_S)
    baseline_delta_k = float(np.max(np.abs(baseline - baseline_coarse)))
    trial_delta_k = float(np.max(np.abs(trial - trial_coarse)))
    max_delta_k = max(baseline_delta_k, trial_delta_k)
    if max_delta_k > CONVERGENCE_LIMIT_K:
        raise ValueError("Уточнение шага изменило температуры более чем на 0,01 К")
    reference_k = np.column_stack([curve(time_s) for curve in reference.curve])
    truth = {
        "step": STEP,
        "convergence": {
            "coarse_max_step_s": COARSE_STEP_S,
            "fine_max_step_s": FINE_STEP_S,
            "baseline_max_abs_k": baseline_delta_k,
            "trial_max_abs_k": trial_delta_k,
            "max_abs_k": max_delta_k,
            "limit_k": CONVERGENCE_LIMIT_K,
        },
        "source_sha256": SOURCE_SHA256,
        "source_points": reference.source_points,
        "reference_points": len(reference.time_s),
        "start_k": START_K,
        "end_s": END_S,
        "observation_interval_s": SAMPLE_S,
        "temperature_resolution_k": TEMPERATURE_RESOLUTION_K,
        "synthetic_reference_until_s": float(reference.time_s[1]),
        "baseline_reference_max_abs_k": float(np.max(np.abs(baseline - reference_k))),
    }
    output.mkdir()
    observations = output / "observations"
    private = output / "private"
    observations.mkdir()
    private.mkdir()
    write_observations(observations / "baseline.csv", time_s, baseline)
    write_observations(observations / "trial.csv", time_s, trial)
    with (private / "truth.json").open("x") as file:
        json.dump(truth, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Записаны две серии по {len(time_s)} наблюдений. Уточнение шага: {max_delta_k:.6g} К.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    generate(args.output, args.catalog)


if __name__ == "__main__":
    main()
