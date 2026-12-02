"""Frozen v3 N1 laws, in the same units as the shared trajectory engine."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import sqrt

import numpy as np

from tools.virtual_experiment.vtn_v3 import dynamics


GAIN_KNOTS_K = np.array([4, 6, 10, 20, 30, 50, 150, 300])
GAIN_FIELDS = [f"G293_at_T2_{k}K_w_k" for k in GAIN_KNOTS_K]
LOG_GAIN_KNOTS = np.log(GAIN_KNOTS_K)
PROFILE_KNOTS_K = np.array([2.8, 4., 6., 10., 20., 30., 50., 150., 300.])
PROFILE_WEIGHTS = np.array([0., .02, .06, .15, .5, 1., 1., .25, 0.])
PACE_KNOTS_K = np.array([3.4, 4.1, 5.1, 8., 15., 25., 40., 100., 225.])
PACE_REFERENCE_K_S = .06 * (np.array([.1, .1, .2, .5, 1., 2., 2., 5., 10.]) - 2*.0438868904)
P_KNOTS_K = np.array([4., 6., 10., 20., 30., 50., 300.])
P_A_W = np.array([0., 1., 4., 8., 8., 4., 0.])
CONTROL_IDS = ("F", "T06", "T24", "R06", "R24", "P_A", "P_B")


def build_laws(functional_rows):
    """Keep the frozen functional rows intact and append the 32 controls."""
    rows = list(functional_rows)
    if [row["law_id"] for row in rows] != [f"F{i:03d}" for i in range(256)]:
        raise ValueError("Expected the frozen functional law rows F000–F255 in order")
    base_ids = {(1, 1): "U0-base", (10, 1): "U1-base", (10, 20): "U2-base"}
    rows.extend({"law_id": base_ids.get((m, g), f"OFHC-{m}kg-G{g}"),
                 "reference_mass_kg": m, "reference_G293_w_k": g, "modifier": "none",
                 "tail_policy": "natural"}
                for m, g in product((1, 2, 10, 30, 100), (1, 5, 20, 50, 100)))
    rows.extend({"law_id": law_id, "tail_policy": "natural"} for law_id in CONTROL_IDS)
    return rows


@dataclass(frozen=True)
class FunctionalLaw(dynamics.Law):
    log_gains: np.ndarray | None = None

    def gain(self, stage2_k):
        if not 2.8 <= stage2_k <= 300.:
            raise dynamics.pilot.HeatDomainError("Наблюдаемая T₂ вне области расписания связи")
        return float(np.exp(np.interp(np.log(stage2_k), LOG_GAIN_KNOTS, self.log_gains)))

    def table(self):
        return dict(super().table(), gain_stage2_k=GAIN_KNOTS_K,
                    G293_w_k=np.exp(self.log_gains))


@dataclass(frozen=True)
class FeedbackLaw(dynamics.Law):
    knots_k: np.ndarray | None = None
    power_w: np.ndarray | None = None
    amplitude_w: float | None = None

    @property
    def needs_port(self):
        return True

    def table(self):
        if self.power_w is not None:
            return dict(control_temperature_k=self.knots_k, control_power_w=self.power_w)
        return dict(control_temperature_k=self.knots_k, reference_rate_k_s=PACE_REFERENCE_K_S)

    def feedback(self, obs, tick_s, port):
        if port.sample_id < 0:
            return 0., np.nan, np.nan
        if self.power_w is not None:
            return float(np.interp(port.stage2_k, self.knots_k, self.power_w)), np.nan, np.nan

        # The six seconds are measurement time, not delivery time. Observation
        # delivery only determines which measurements that window can use.
        time = obs["time_s"]
        lo = np.searchsorted(time, tick_s - 6. - 1e-10)
        hi = port.sample_id + 1
        local_t = time[lo:hi]
        temperature = obs["stage2_k"][lo:hi]
        eligible = ((obs["temperature_delivery_s"][lo:hi] <= tick_s)
                    & (temperature >= 2.8) & (temperature <= 300.))
        t = local_t[eligible]
        y = temperature[eligible]
        if len(t) < 3:
            return 0., np.nan, np.nan
        t = t - t.mean()
        y = y - y.mean()
        sum_sq_t = t @ t
        slope = (t @ y) / sum_sq_t
        residual = y - slope*t
        standard_error = sqrt((residual @ residual) / ((len(t) - 2) * sum_sq_t))
        reference = np.interp(port.stage2_k, self.knots_k, PACE_REFERENCE_K_S)
        return float(self.amplitude_w * max(0., -slope/reference - 1.)), float(-slope), standard_error


@lru_cache(maxsize=3)
def _capacity_bases(refinements):
    copper = dynamics._material()
    grid = dynamics.subdivide_temperature_grid(copper.grid_k, refinements)
    warm = 1. / (1. + (30. / grid) ** 8)
    cold = 1. / (1. + (grid / 10.) ** 8)
    capacity = copper.specific_heat_capacity(grid) * np.array([warm, 1. - warm - cold, cold])
    at_4 = np.searchsorted(grid, 4.)
    norm = np.trapezoid(capacity[:, at_4:], grid[at_4:], axis=1)
    return grid, capacity / norm[:, None]


def _functional(row, refinements):
    energy = float(row["energy_300_to_4_j"])
    warm, mid, cold = fractions = np.array([float(row[f"fraction_{name}"])
                                            for name in ("warm", "mid", "cold")])
    gains = np.array([float(row[key]) for key in GAIN_FIELDS])
    if (not 1e4 <= energy <= 1e6 or not 0. <= cold <= .6
            or not .1 - 1e-12 <= mid/(1. - cold) <= .9 + 1e-12
            or not warm >= 0. or not np.isclose(fractions.sum(), 1., rtol=0., atol=1e-12)
            or not ((.05 <= gains) & (gains <= 100.)).all()
            or row["gain_interp"] != "linear_logG_log_observed_T2"):
        raise ValueError("Functional law is outside the frozen v3 design")
    grid, capacity_bases = _capacity_bases(refinements)
    capacity = energy * np.sum(fractions[:, None] * capacity_bases, axis=0)
    enthalpy = dynamics.pilot._integral(grid, capacity)
    if not (np.all(capacity > 0.) and np.all(np.diff(enthalpy) > 0.)):
        raise ValueError("Functional law requires positive Cᵥ and strictly increasing Hᵥ")
    return FunctionalLaw(row["law_id"], temperature_k=grid, capacity_j_k=capacity,
                         enthalpy_j=enthalpy, log_gains=np.log(gains))


def resolve_law(row, *, refined=False, table_refinements=None):
    if isinstance(row, dynamics.Law):
        return row
    if row.get("tail_policy", "natural") != "natural":
        raise ValueError("N1 uses the natural tail")
    law_id = row["law_id"]
    refinements = int(refined) if table_refinements is None else table_refinements
    if "energy_300_to_4_j" in row:
        return _functional(row, refinements)
    if law_id in ("T06", "T24"):
        return FeedbackLaw(law_id, knots_k=PROFILE_KNOTS_K,
                           power_w=float(law_id[1:]) * PROFILE_WEIGHTS)
    if law_id in ("R06", "R24"):
        return FeedbackLaw(law_id, knots_k=PACE_KNOTS_K, amplitude_w=float(law_id[1:]))
    if law_id in ("P_A", "P_B"):
        return FeedbackLaw(law_id, knots_k=P_KNOTS_K,
                           power_w=P_A_W if law_id == "P_A" else 2. * P_A_W)
    return dynamics.resolve_law(row, table_refinements=refinements)


def simulate(calibration, scenario, law, seed, **kwargs):
    resolved = resolve_law(law, refined=kwargs.get("refined", False))
    return dynamics.simulate(calibration, scenario, resolved, seed, **kwargs)
