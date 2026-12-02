"""Coupled net-load map from Wirths et al., Table 3, DOI 10.1088/1757-899X/755/1/012042."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from matplotlib.tri import Triangulation

HERE = Path(__file__).resolve().parent
DATA = HERE / "wirths-table-3.csv"
CORE_P2 = np.array([0, 20, 30, 40, 50], dtype=float)


def load_measurements():
    groups = defaultdict(list)
    with DATA.open(newline="") as source:
        for row in csv.DictReader(source):
            p1, p2, t1, t2 = (
                float(row[name])
                for name in ("heater_stage1_w", "heater_stage2_w", "stage1_k", "stage2_k")
            )
            groups[p1, p2].append((t1, t2))
    return dict(groups)


def hermite(x, y, smooth_turning_points=False):
    x, y = np.asarray(x), np.asarray(y)
    slopes = PchipInterpolator(x, y, axis=0).derivative()(x)
    secants = np.diff(y, axis=0) / np.diff(x)[:, None]
    if smooth_turning_points:
        # As a family crosses a neighboring family, taper the inner derivative
        # to zero with zero slope. The fitted temperatures at knots are unchanged.
        weight = np.clip(np.abs(secants) / 0.05, 0, 1)
        weight = weight**2 * (3 - 2*weight)
        slopes[1:-1] *= weight[:-1] * weight[1:]
    # Endpoint secants avoid stationary or reversed tangents on the outer edges.
    slopes[0], slopes[-1] = secants[0], secants[-1]
    return CubicHermiteSpline(x, y, slopes, axis=0, extrapolate=False)


class CoupledMap:
    def __init__(self):
        self.measurements = load_measurements()
        self.knots = {load: np.mean(values, axis=0) for load, values in self.measurements.items()}
        self.rows = []
        for p2 in CORE_P2:
            p1_grid = sorted(p1 for p1, q in self.knots if p2 == q)
            self.rows.append(hermite(p1_grid, [self.knots[p1, p2] for p1 in p1_grid]))
        self.top_slope = (self.knots[70, 70] - self.knots[70, 60]) / 10
        self.core, self.upper = self.inverse_grids()

    def core_curve(self, p1):
        """P2 curve at one P1 inside the common five measured families."""
        return hermite(CORE_P2, np.array([row(p1) for row in self.rows]),
                       smooth_turning_points=True)

    def upper_curve(self, p1, core_curve):
        t60 = self.knots[70, 60] + (p1 - 70) / 30 * (
            self.knots[100, 60] - self.knots[70, 60]
        )
        band = CubicHermiteSpline(
            [50, 60], [core_curve(50), t60],
            [core_curve.derivative()(50), self.top_slope], axis=0,
        )
        return band, t60

    @staticmethod
    def max_supported_p2(p1):
        if 70 <= p1 <= 100:
            return 70 - (p1 - 70) / 3
        return 50.0

    def forward(self, p1, p2):
        if not 0 <= p1 <= 200 or not 0 <= p2 <= self.max_supported_p2(p1):
            raise ValueError("Load pair outside the tabulated interpolation region")
        knot = self.knots.get((p1, p2))
        if knot is not None:
            return knot.copy()
        curve = self.core_curve(p1)
        if p2 <= 50:
            return curve(p2)
        band, t60 = self.upper_curve(p1, curve)
        return band(p2) if p2 < 60 else t60 + (p2 - 60) * self.top_slope

    def inverse_grids(self):
        """Map adjacent load cells into temperature space without filling gaps."""
        p1 = np.arange(201, dtype=float)
        p2 = np.linspace(0, 50, 201)
        loads = np.stack(np.meshgrid(p1, p2, indexing="ij"), axis=-1)
        temperatures = np.array([self.core_curve(x)(p2) for x in p1])
        for (x, y), knot in self.knots.items():
            if y <= 50:
                temperatures[int(x), int(4*y)] = knot
        shared_edge = temperatures[70:101, -1].copy()
        core = _TemperatureGrid(loads, temperatures)

        p1 = np.arange(70, 101, dtype=float)
        p2 = np.linspace(0, 1, 81)[None, :] * (20 - (p1[:, None] - 70) / 3) + 50
        loads = np.stack([np.broadcast_to(p1[:, None], p2.shape), p2], axis=-1)
        temperatures = np.empty_like(loads)
        for i, x in enumerate(p1):
            band, t60 = self.upper_curve(x, self.core_curve(x))
            low = p2[i] < 60
            temperatures[i, low] = band(p2[i, low])
            temperatures[i, ~low] = t60 + (p2[i, ~low] - 60)[:, None] * self.top_slope
        temperatures[:, 0] = shared_edge
        for (x, y), knot in self.knots.items():
            if y > 50:
                i = int(x) - 70
                j = int(np.argmin(abs(p2[i] - y)))
                temperatures[i, j] = knot
        return core, _TemperatureGrid(loads, temperatures)

    def power(self, t1, t2):
        """Return both net powers, or reject a state outside the grid."""
        if not np.isfinite(t1) or not np.isfinite(t2):
            raise OutsideMap("Температуры карты должны быть конечными")
        for grid in (self.core, self.upper):
            result = grid.power(t1, t2)
            if result is not None:
                return result
        raise OutsideMap(f"({t1:.6g}, {t2:.6g}) К вне опоры карты Виртса")


class OutsideMap(ValueError):
    """The coupled temperatures have no measured-support interpolation."""


class _TemperatureGrid:
    def __init__(self, loads, temperatures):
        # Indices follow the load grid, so a geometric search cannot bridge a gap.
        points = temperatures.reshape(-1, 2)
        node = np.arange(len(points)).reshape(temperatures.shape[:2])
        a = node[:-1, :-1].ravel()
        b = node[1:, :-1].ravel()
        c = node[1:, 1:].ravel()
        d = node[:-1, 1:].ravel()
        triangles = np.column_stack((
            np.r_[a, a], np.r_[b, c], np.r_[c, d],
        ))
        corners = points[triangles]
        edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        if np.any(np.linalg.det(edges) <= 0):
            raise ValueError("Инверсия карты Виртса содержит вырожденные ячейки")
        self.find = Triangulation(*points.T, triangles=triangles).get_trifinder()
        self.origin = corners[:, 0]
        self.inverse = np.linalg.inv(edges)
        self.loads = loads.reshape(-1, 2)[triangles]

    def power(self, t1, t2):
        index = int(self.find(t1, t2))
        if index < 0:
            return None
        w1, w2 = self.inverse[index] @ ([t1, t2] - self.origin[index])
        # Finder has already checked support. Limit only roundoff at shared edges.
        weights = np.maximum((1 - w1 - w2, w1, w2), 0)
        p1, p2 = (weights @ self.loads[index]) / np.sum(weights)
        return float(p1), float(p2)
