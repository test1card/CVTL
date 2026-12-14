"""Experimental, test-only inverse of the KDE420SA / KDC6000V 50 Hz load map.

PRIDE reply, figure 1. Temperatures rounded from marker centroids, not a
calibration. Row = applied P2, column = applied P1. No extrapolation.
"""

from __future__ import annotations

import csv
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

from .physics import specific_enthalpy_j_kg, specific_heat_j_kg_k


def _cells():
    with Path(__file__).with_name("pride_map.csv").open(encoding="utf-8") as f:
        nodes = {
            (float(r["P1_W"]), float(r["P2_W"])): (float(r["T1_K"]), float(r["T2_K"]))
            for r in csv.DictReader(f)
        }
    levels = (0, 2.5, 5, 10, 15, 20)
    for lo, hi in itertools.pairwise(levels):
        for p in (0, 20, 40, 60):
            a, b, c, d = (
                nodes[k] for k in ((p, lo), (p + 20, lo), (p, hi), (p + 20, hi))
            )
            x, y = zip(a, b, c, d)
            yield (
                min(x),
                max(x),
                min(y),
                max(y),
                p,
                lo,
                hi,
                *a,
                b[0] - a[0],
                b[1] - a[1],
                c[0] - a[0],
                c[1] - a[1],
                d[0] - c[0] - b[0] + a[0],
                d[1] - c[1] - b[1] + a[1],
            )


_CELLS = tuple(_cells())


def loads(t1: float, t2: float) -> tuple[float, float]:
    """Invert the common bilinear temperature patch for both loads (W)."""
    for xmin, xmax, ymin, ymax, p, lo, hi, x, y, bx, by, cx, cy, dx, dy in _CELLS:
        if not (xmin <= t1 <= xmax and ymin <= t2 <= ymax):
            continue
        u = v = 0.5
        for _ in range(12):
            rx = x + bx * u + cx * v + dx * u * v - t1
            ry = y + by * u + cy * v + dy * u * v - t2
            if max(abs(rx), abs(ry)) < 1e-11:
                if -1e-10 <= u <= 1 + 1e-10 and -1e-10 <= v <= 1 + 1e-10:
                    return p + 20 * min(1, max(0, u)), lo + (hi - lo) * min(
                        1, max(0, v)
                    )
                break
            a, b, c, d = bx + dx * v, cx + dx * u, by + dy * v, cy + dy * u
            det = a * d - b * c
            if det <= 0:
                break
            u -= (d * rx - b * ry) / det
            v -= (a * ry - c * rx) / det
    raise ValueError(f"Outside PRIDE map: T1={t1}, T2={t2}")


_WARM_OFFSET_W = loads(50.0, 20.0)[1] - 16.0


@dataclass(frozen=True)
class PridePair:
    """Conditional dynamic closure. Neither C1 nor excess background is measured."""

    equivalent_cu_kg: float
    excess1_w: float
    full_k: float = 18.0
    warm_k: float = 21.0
    warm_tau_s: float = 750.0
    max_cold_step_s: float = 0.02
    fixed_t1_for_q2: float | None = None  # ablation only

    def __post_init__(self):
        if not (
            0 < self.equivalent_cu_kg < math.inf
            and math.isfinite(self.excess1_w)
            and 0 < self.warm_tau_s < math.inf
            and 0 < self.max_cold_step_s <= 0.02
            and 4.5 <= self.full_k < self.warm_k <= 21
        ):
            raise ValueError("Invalid PRIDE scenario")
        if self.fixed_t1_for_q2 is not None and not 35 <= self.fixed_t1_for_q2 <= 70:
            raise ValueError("Invalid T1 ablation")

    def weight(self, t2: float) -> float:
        u = min(1.0, max(0.0, (self.warm_k - t2) / (self.warm_k - self.full_k)))
        return u * u * (3 - 2 * u)

    def enthalpy(self, t1: float) -> float:
        return self.equivalent_cu_kg * specific_enthalpy_j_kg("copper_ofhc", t1)

    def capacity(self, t1: float) -> float:
        return self.equivalent_cu_kg * specific_heat_j_kg_k("copper_ofhc", t1)

    def balance(self, t1: float, t2: float) -> float:
        """First-stage dH/dt, external heater off. Warm continuation is synthetic."""
        w = self.weight(t2)
        warm = (
            self.capacity(t1)
            * (48.0 + 0.04 * max(0.0, t2 - 4.2) - t1)
            / self.warm_tau_s
        )
        if w == 0:
            return warm
        p1, _ = loads(t1, t2)
        return w * (self.excess1_w - p1) + (1 - w) * warm

    def cooling(self, t1: float, t2: float, synthetic: float) -> float:
        w = self.weight(t2)
        # Align the synthetic warm branch with the map at (50 K, 20 K)
        # for the nominal benchmark curve (16 W there). Fade the offset by 40 K.
        if t2 < 40:
            v = min(1.0, (40.0 - t2) / 19.0)
            synthetic += _WARM_OFFSET_W * v * v * (3 - 2 * v)
        if w == 0:
            return synthetic
        _, p2 = loads(
            self.fixed_t1_for_q2 if self.fixed_t1_for_q2 is not None else t1, t2
        )
        return w * p2 + (1 - w) * synthetic
