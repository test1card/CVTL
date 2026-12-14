"""Reproduce the paired synthetic diagnostic from the repository root with -m."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from formal.adaptive_oed.plant import (
    CoupledCryoPlant,
    PlantConfig,
    make_benchmark_scenarios,
)
from formal.adaptive_oed.pride import PridePair

# Sensitivity probes, not parameter estimates or physical operating limits.
BASE = PridePair(1.0, 0.0)
CASES = {
    "map": BASE,
    "split": BASE,
    "redistribute": BASE,
    "memory": BASE,
    "fixed": replace(BASE, fixed_t1_for_q2=50.0),
    "light": replace(BASE, equivalent_cu_kg=0.5),
    "heavy": replace(BASE, equivalent_cu_kg=3.0),
    "background": replace(BASE, excess1_w=30.0),
    "join": replace(BASE, full_k=15.0, warm_k=19.0),
    "fast": replace(BASE, warm_tau_s=550.0),
    "slow": replace(BASE, warm_tau_s=950.0),
    "hot": replace(BASE, warm_tau_s=1300.0, excess1_w=30.0),
    "legacy": None,
    "fine": replace(BASE, max_cold_step_s=0.01),
}


def policy(t, scale):
    if t is None:
        return 0.0
    z = min(1.0, max(0.0, (255 - t) / 30))
    return scale * 7.5 * z * z * (3 - 2 * z) * math.tanh(max(t - 4.5, 0.0) / 35.0)


def simulate(case, scale, folder, dt=0.2):
    if case == "redistribute" and scale != 1:
        raise ValueError("Redistribution is a single fixed policy")
    if case == "split" and scale not in (1, 2):
        raise ValueError("Split policies swap P and 2P")
    cfg = PlantConfig(
        t_init_k=300.0, dt_control_s=dt, p_max_w=20.0, max_horizon_s=9000.0
    )
    sc = replace(
        make_benchmark_scenarios()[0],
        seed=1001,
        t1_coupling_w_per_k=0.018 if case == "legacy" else 0.0,
        memory_strength_w=0.25 if case in ("memory", "legacy") else 0.0,
        memory_tau_s=65.0,
    )
    plant = CoupledCryoPlant(config=cfg, pride=CASES[case])
    s = plant.reset(sc)
    states = []

    def record(req):
        # Offline only. No hidden state is used by policy or stopping.
        states.append(
            (
                s.now_s,
                plant._temps[4],
                plant._t1_k,
                plant._z_mem,
                plant._t_screen_k,
                req,
                s.last_applied_power_w,
                s.energy_delivered_j,
                *plant._temps[:4],
            )
        )

    record(0.0)
    while not s.done:
        factor = scale
        if case in ("split", "redistribute") and s.t2_latest_k is not None:
            z = min(1.0, max(0.0, (80.0 - s.t2_latest_k) / 45.0))
            warm, cold = (scale, 3 - scale) if case == "split" else (0.5, 2.0)
            factor = warm + (cold - warm) * z * z * (3.0 - 2.0 * z)
        req = policy(s.t2_latest_k, factor)
        s = plant.advance(req)
        record(req)
        if s.tripped:
            raise RuntimeError("TRIP")
        if s.t2_latest_k is not None and s.t2_latest_k <= 4.2:
            break
    a = np.asarray(states)
    ref = plant.truth_for_evaluator()
    err = ref.energy_ledger_max_residual_w
    print(
        case,
        scale,
        dt,
        len(a),
        s.now_s,
        a[-1, 1],
        s.energy_delivered_j,
        np.max(a[:, 6]),
        np.sum(abs(a[:, 5] - a[:, 6]) > 1e-8),
        err,
        flush=True,
    )
    if not np.isfinite(a).all() or not err <= 1e-6 or a[:, 1].min() > 4.5:
        raise ArithmeticError("Incomplete or inaccurate descent")
    np.savez_compressed(
        folder / f"{case}-{scale}-{dt}.npz",
        states=a,
        residual_w=err,
        history=np.array(
            [
                ref.history_t_s,
                ref.history_t2_k,
                ref.history_q2_w,
                ref.history_background_w,
            ]
        ).T,
    )


if __name__ == "__main__":
    simulate(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
