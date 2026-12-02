"""Recover a hidden heat input using temperatures and a separate baseline trace."""

import argparse
import csv
from dataclasses import astuple, dataclass, fields
from hashlib import sha256
from pathlib import Path

import numpy as np

from thermal import Enthalpy, OBSERVATION_FIELDS, SAMPLE_S


WINDOW_S = 12.0
WINDOW_STEPS = round(WINDOW_S / SAMPLE_S)
STAGE2_REGION_K = (90.0, 115.0)
STAGE1_GATE_K = 0.50


@dataclass(frozen=True)
class Estimate:
    begin_s: float
    end_s: float
    center_s: float
    stage1_k: float
    stage2_k: float
    max_stage1_delta_k: float | None
    power_w: float | None
    status: str


def read_observations(path: Path):
    with path.open(newline="") as file:
        rows = csv.DictReader(file)
        if tuple(rows.fieldnames or ()) != OBSERVATION_FIELDS:
            raise ValueError("Вход оценивателя должен содержать только время и две температуры")
        values = []
        for row in rows:
            if None in row:
                raise ValueError("Лишние поля в наблюдениях")
            values.append([float(row[key]) for key in OBSERVATION_FIELDS])
    trace = np.asarray(values, dtype=float)
    if (len(trace) <= WINDOW_STEPS or not np.isfinite(trace).all()
            or trace[0, 0] != 0 or not np.allclose(np.diff(trace[:, 0]), SAMPLE_S, rtol=0, atol=1e-8)
            or np.any(trace[:, 1:] <= 0)):
        raise ValueError("Неисправные метки времени или температуры")
    return trace


def cooling_reference(trace, enthalpy):
    time, warm, cold = trace.T
    energy = enthalpy.energy(1, cold)
    center = slice(WINDOW_STEPS // 2, -WINDOW_STEPS // 2)
    temperature = cold[center]
    if not np.all(np.diff(temperature) < 0):
        raise ValueError("Температурные опоры должны строго убывать")
    loss = (energy[:-WINDOW_STEPS] - energy[WINDOW_STEPS:]) / (
        time[WINDOW_STEPS:] - time[:-WINDOW_STEPS]
    )
    return temperature[::-1], warm[center][::-1], loss[::-1]


def estimate_windows(baseline, trial, enthalpy):
    support, warm_reference, loss_reference = cooling_reference(baseline, enthalpy)
    time, warm, cold = trial.T
    stored = enthalpy.energy(1, cold)
    # NaNs preserve the support boundary and propagate to the entire affected window.
    warm_at_cold = np.interp(cold, support, warm_reference, left=np.nan, right=np.nan)
    loss_at_cold = np.interp(cold, support, loss_reference, left=np.nan, right=np.nan)
    delta_warm = np.abs(warm_at_cold - warm)
    estimates = []
    for left in range(len(time) - WINDOW_STEPS):
        right = left + WINDOW_STEPS
        center = (left + right) // 2
        if not STAGE2_REGION_K[0] <= cold[center] <= STAGE2_REGION_K[1]:
            continue
        span = slice(left, right + 1)
        delta = float(np.max(delta_warm[span]))
        power = None
        if not np.isfinite(delta):
            delta, status = None, "outside_reference"
        elif delta > STAGE1_GATE_K:
            status = "state_mismatch"
        else:
            elapsed = time[right] - time[left]
            removed = np.trapezoid(loss_at_cold[span], time[span])
            power = (stored[right] - stored[left] + removed) / elapsed
            status = "ok"
        estimates.append(Estimate(time[left], time[right], time[center],
                                  warm[center], cold[center], delta, power, status))
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    model = Enthalpy(args.catalog)
    baseline = read_observations(args.observations / "baseline.csv")
    trial = read_observations(args.observations / "trial.csv")
    estimates = estimate_windows(baseline, trial, model)
    if not estimates:
        raise ValueError("Нет окон в заявленном температурном диапазоне")
    with args.output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([field.name for field in fields(Estimate)])
        writer.writerows(astuple(row) for row in estimates)
    digest = sha256(args.output.read_bytes()).hexdigest()
    with args.output.with_suffix(".sha256").open("x") as file:
        file.write(digest + "\n")
    print(f"Окон: {len(estimates)}. SHA-256: {digest}")


if __name__ == "__main__":
    main()
