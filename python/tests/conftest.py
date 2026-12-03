"""Frozen deterministic numerical cases; no hardware or held-out data."""

from dataclasses import dataclass

import numpy as np
import pytest

from cvtl_v2.materials import from_passport, load_nist
from cvtl_v2.thermal import (
    COUPLED_STAGE2,
    STAGE2_BOUNDARY,
    BackgroundPath,
    Link,
    Model,
    Signal,
    solve,
)


@dataclass(frozen=True)
class Bench:
    model: Model
    parameters: np.ndarray
    initial_k: tuple[float, ...]
    times_s: np.ndarray
    windows_s: np.ndarray

    def solve(self, **options):
        return solve(self.model, self.parameters, self.initial_k, self.times_s, **options)


def case(model, params, initial, end, *, std_step=6.0, samples=None):
    windows = [(a, a + length) for length in (6, 12, 24)
               for a in np.arange(0, end - length + 1e-12, std_step)]
    windows += [(j - length / 2, j + length / 2) for j in model.heater_w.jump_ts
                for length in (6, 12, 24) if 0 <= j - length / 2 < j + length / 2 <= end]
    windows = np.asarray(sorted(set(windows)) + [(0, end)])
    points = np.unique(np.concatenate((windows.ravel(), model.heater_w.jump_ts,
                                       np.arange(end + 1) if samples is None else samples)))
    return Bench(model, np.asarray(params), initial, points, windows)


def constant_cp(cp):
    return from_passport({"kind": "constant_cp", "cp_J_kg_K": cp, "T_min_K": 4, "T_max_K": 300})


@pytest.fixture(scope="session")
def bench_a():
    model = Model((constant_cp(10.0),), (1.0,), (),
                  Signal((0, 11, 29, 48), (0, 2, 0, 0), True), STAGE2_BOUNDARY,
                  stage2_k=Signal((0,), (15,)))
    return case(model, (1.0, 0.6, 1.0, 0.2), (22.0,), 48)


@pytest.fixture(scope="session")
def bench_b():
    cu = load_nist("ofhc_rrr100")
    model = Model((cu,) * 3, (0.22, 0.48, 0.30), (Link(cu, 0.018), Link(cu, 0.025)),
                  Signal((0, 12, 58, 165, 245, 275, 450), (0, 9, 1, 5, 4, 0, 0), True),
                  STAGE2_BOUNDARY, stage2_k=Signal((0,), (4,)),
                  background_fractions=(0.0, 0.0, 1.0))
    return case(model, (0.972, 3.0, 1.0, 0.015), (300.0, 299.9, 299.8), 450)


@pytest.fixture(scope="session")
def bench_c():
    cu = load_nist("ofhc_rrr100")
    model = Model((cu,) * 3, (0.22, 0.48, 0.30), (Link(cu, 0.001), Link(cu, 0.002)),
                  Signal((0, 12, 30, 54), (0.2, 6.2, 0, 0), True), COUPLED_STAGE2,
                  stage2_material=constant_cp(18), stage2_mass_kg=0.8,
                  stage1_k=Signal((0,), (51,)), stage2_background_w=0.14,
                  cooling_w=lambda warm, cold: 0.44 * (cold - 4) + 0.012 * (warm - 50),
                  contact_shape=lambda avg: 1.0 + 0.01 * (avg - 4),
                  background_fractions=(0.25, 0.50, 0.25),
                  background_paths=(BackgroundPath(1, Signal((0,), (77,)),
                                                  emissivity_area_m2=0.008),
                                    BackgroundPath(2, Signal((0,), (45,)),
                                                   conductance_w_k=0.002)))
    return case(model, (0.972, 0.73, 1.0, 0.12), (11, 10, 9, 8), 54)


@pytest.fixture(scope="session")
def a_tight(bench_a):
    return bench_a.solve(rtol=1e-11, atol=1e-13)


@pytest.fixture(scope="session")
def b_tight(bench_b):
    return bench_b.solve(rtol=1e-11, atol=1e-13)


@pytest.fixture(scope="session")
def c_tight(bench_c):
    return bench_c.solve(rtol=1e-11, atol=1e-13)
