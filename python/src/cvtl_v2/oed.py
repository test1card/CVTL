"""Frozen test-only comparison of four-node mounting positions and measurements."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ._oed_parity import NODES

LAYOUTS = {"cu_top": ("cu_top",), "cu_mid": ("cu_mid",), "cu_bot": ("cu_bot",),
           "cu_top+cu_bot": ("cu_top", "cu_bot"), "cu_top+cu_mid": ("cu_top", "cu_mid"),
           "cu_mid+cu_bot": ("cu_mid", "cu_bot"),
           "cu_top+cu_mid+cu_bot": ("cu_top", "cu_mid", "cu_bot"), "heater": ("heater",),
           "heater+cu_bot": ("heater", "cu_bot"),
           "heater+cu_top+cu_bot": ("heater", "cu_top", "cu_bot"), "all_4": NODES}
EXTERNAL = {"none": (), "screen_only": ("screen",), "intercept_only": ("intercept",),
            "both": ("screen", "intercept")}
OBSERVATIONS = (*NODES, "screen", "intercept")
NOISE = {"white": {"white_k": 0.002, "corr_k": 0.0, "tau_s": 20.0},
         "ar1": {"white_k": 0.002, "corr_k": 0.005, "tau_s": 20.0},
         "ar1_long": {"white_k": 0.002, "corr_k": 0.010, "tau_s": 60.0}}
PARAMETERS = (*(f"alpha_{x}" for x in (4, 15, 60, 300)),
              *(f"beta_{x}" for x in (4, 15, 60, 300)), "ln_G_hf", "ln_k_Cu",
              "ln_emissivity_area", "ln_G_wire", "B0_W", "dT_screen_K", "dT_intercept_K",
              "dT2_K", "dP_relative", "dT_common_K", *(f"bias_{x}_K" for x in OBSERVATIONS))
PRIOR_SD = (0.25, 0.25, 0.25, 0.25, 0.6, 0.6, 0.6, 0.6, 0.55, 0.40,
            0.85, 0.70, 0.12, 4.0, 5.0, 0.015, 0.02, 0.010, *(0.015 for _ in NODES),
            0.25, 0.25)
BLOCKS: Mapping = {"capacity": tuple(range(4)), "contact": tuple(range(4, 8)),
                   "internal_transport": (8, 9), "background": tuple(range(10, 15)),
                   "boundary_and_power": (15, 16), "sensor_calibration": tuple(range(17, 24))}
BANDS = ("4–10", "10–30", "30–100", "100–300")
BOUNDARIES = (4.0, 10.0, 30.0, 100.0, 300.0)
TIMES_S = np.arange(1201, dtype=np.float64)
PULSES = ((96, 114, 2.0), (252, 270, 6.0), (408, 426, 4.5),
          (588, 606, 1.8), (1056, 1074, 0.65))
JUMPS_S = tuple(float(t) for a, b, _ in PULSES for t in (a, b))
WINDOWS = np.array([(a, a + length) for length in (6, 12, 24)
                    for a in range(0, len(TIMES_S) - length, 12)])
OBS_IDX = np.arange(0, len(TIMES_S), 3)
SPEEDS = {"fast": 630.0, "slow": 900.0}
EXCITATIONS = ("E0_free", "E1_probe_steps")
GEOMETRIES = {
    "compact": (0.320, 0.332, 0.320, 0.017, 0.018),
    "nominal": (0.242, 0.437, 0.293, 0.010, 0.012),
    "slender": (0.208, 0.520, 0.244, 0.0045, 0.0060),
}
CONTRASTS = {
    "low_contact_high_background": (0.78, 0.38, 2.2, 0.012, 0.0014, 0.095),
    "high_contact_low_background": (1.55, 1.2, 1.5, 0.004, 0.0004, 0.022),
}


@dataclass(frozen=True)
class Assembly:
    name: str
    geometry: str
    contrast: str
    nodes: tuple[float, ...]
    center: tuple[float, ...]


def assemblies():
    for geometry, (top, mid, bot, l1, l2) in GEOMETRIES.items():
        for contrast, (gc, gh, ch, eps_a, gw, b0) in CONTRASTS.items():
            center = (0.0,) * 4 + (float(np.log(gc)),) * 4
            center += (float(np.log(gh)), 0.0, float(np.log(eps_a)), float(np.log(gw)), b0)
            center += (0.0,) * (len(PARAMETERS) - len(center))
            yield Assembly(f"{geometry}_{contrast}", geometry, contrast,
                           (top, mid, bot, ch, l1, l2), center)


def forcing_for(speed, excitation):
    t = TIMES_S
    # These are exogenous, test-only histories, not curves of a cooler.
    x = np.minimum(t / SPEEDS[speed], 1.0)
    log_t2 = np.interp(x, [0.0, 0.26, 0.48, 0.72, 1.0], np.log([300, 137, 40, 11, 4]))
    t2 = np.exp(log_t2)
    t2[0] = 300.0
    t2[x == 1] = 4.0
    screen = 43.0 + 92.0 * np.exp(-2.7 * x)
    intercept = 13.0 + 164.0 * np.exp(-4.3 * x)
    power = np.zeros_like(t)
    if excitation == "E1_probe_steps":
        for a, b, value in PULSES:
            power[(t >= a) & (t < b)] = value
    elif excitation != "E0_free":
        raise ValueError(f"unknown excitation: {excitation}")
    return np.column_stack((t2, screen, intercept, power))


def temperature_band(mean_k):
    if not BOUNDARIES[0] <= mean_k <= BOUNDARIES[-1]:
        raise ValueError(f"window boundary temperature outside design support: {mean_k}")
    return BANDS[min(np.searchsorted(BOUNDARIES, mean_k, side="right") - 1, len(BANDS) - 1)]


def window_bands(t2, windows=WINDOWS, times=TIMES_S):
    cumulative = np.r_[0.0, np.cumsum(np.diff(times) * (t2[1:] + t2[:-1]) / 2)]
    i, j = np.searchsorted(times, windows).T
    means = (cumulative[j] - cumulative[i]) / (windows[:, 1] - windows[:, 0])
    # Stable classification for an exactly constant 4 K piece after prefix subtraction.
    means = np.clip(means, 4, 300)
    return np.array([temperature_band(x) for x in means])


def design_outputs(forward, theta, nodes, forcing):
    """Return observations and two window functionals in SI, plus primal diagnostics."""
    physical = theta[:17].at[15].add(-theta[17])  # shared readout offset enters T2 once
    run = forward(physical, nodes, forcing)
    outside = forcing[:, 1:3] + theta[13:15]
    obs = jnp.concatenate((run.temperatures_k, outside), axis=1)
    obs = (obs + theta[17] + theta[18:])[OBS_IDX].T
    a, b = WINDOWS.T
    change = run.states_j[b, -2:] - run.states_j[a, -2:]
    b_f, qc = (change / (b - a)[:, None]).T
    targets = jnp.stack((qc - b_f, qc), axis=-1)
    return (obs, targets), run
