"""Specific enthalpy and thermal conductivity curves in SI units (offline)."""

import csv
import math
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_NIST_CATALOG = Path(__file__).resolve().parents[3] / "data" / "materials" / "nist.csv"
_NIST_STEP_K = 0.01


def _segment(knots, x, step=None):
    """Right-hand segment at knots, except for the final (left-hand) segment."""
    x = jax.lax.stop_gradient(x)
    last = len(knots) - 2
    if last == 0:
        return 0
    if step is None:
        return jnp.clip(
            jnp.searchsorted(knots, x, side="right", method="scan") - 1, 0, last
        )

    i = jnp.clip(jnp.floor((x - knots[0]) / step).astype(jnp.int32), 0, last)
    # Compare against stored knots to fix roundoff in the grid coordinate.
    i = i - (x < knots[i]) + (x >= knots[i + 1])
    return jnp.clip(i, 0, last)


@dataclass(frozen=True, eq=False, repr=False)
class _Curve:
    t: np.ndarray
    y: np.ndarray  # endpoint values if linear; otherwise one value per segment
    area: np.ndarray
    linear: bool
    step: float | None = None
    constant_from_zero: bool = False

    def _at(self, t):
        knots = jnp.asarray(self.t)
        i = _segment(knots, t, self.step)
        return i, t - knots[i], knots[i + 1] - t, knots[i + 1] - knots[i]

    def value(self, t):
        i, dx, _, width = self._at(t)
        y = jnp.asarray(self.y)
        if not self.linear:
            return jnp.broadcast_to(y[i], t.shape)
        f = dx / width
        return (1.0 - f) * y[i] + f * y[i + 1]

    def primitive(self, t):
        if self.constant_from_zero:
            return t * float(self.y[0])
        i, dx, right_dx, width = self._at(t)
        y, area = jnp.asarray(self.y), jnp.asarray(self.area)
        left = right = y[i]
        if self.linear:
            f = dx / width
            yt = (1.0 - f) * y[i] + f * y[i + 1]
            left = 0.5 * y[i] + 0.5 * yt
            right = 0.5 * y[i + 1] + 0.5 * yt
        # Integrate from a nearby knot, including exactly at the upper endpoint.
        return jnp.where(
            dx <= right_dx, area[i] + dx * left, area[i + 1] - right_dx * right
        )

    def inverse(self, h):
        if self.constant_from_zero:
            return jnp.where(
                h == self.area[0],
                self.t[0],
                jnp.where(h == self.area[-1], self.t[-1], h / float(self.y[0])),
            )
        area, t = jnp.asarray(self.area), jnp.asarray(self.t)
        i = _segment(area, h)
        left, right = h - area[i], area[i + 1] - h
        from_left = left <= right
        q = jnp.where(from_left, left, right) / (area[i + 1] - area[i])
        f = q
        if self.linear:
            y = jnp.asarray(self.y)
            scale = jnp.maximum(y[i], y[i + 1])
            a = jnp.where(from_left, y[i], y[i + 1]) / scale
            b = jnp.where(from_left, y[i + 1], y[i]) / scale
            # Working inward from the nearer enthalpy knot, the fractional
            # distance f satisfies q = [2*a*f + (b-a)*f**2] / (a+b).
            # Rationalize the positive root and avoid subtraction under the radical.
            denominator = a + jnp.sqrt((1.0 - q) * a**2 + q * b**2)
            f = q * (a + b) / jnp.where(denominator > 0.0, denominator, 1.0)
        dx = (t[i + 1] - t[i]) * f
        return jnp.where(from_left, t[i] + dx, t[i + 1] - dx)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _inverse_enthalpy(curve, h):
    return curve.inverse(h)


@_inverse_enthalpy.defjvp
def _inverse_enthalpy_jvp(curve, primals, tangents):
    (h,), (dh,) = primals, tangents
    t = _inverse_enthalpy(curve, h)
    return t, dh / curve.value(t)


def _checked(function, x, curve, quantity, *, inverse=False):
    x = jnp.asarray(x, dtype=jnp.float64)
    traced = isinstance(x, jax.core.Tracer)
    if curve is None:
        if not traced:
            raise ValueError(f"unverified {quantity}")
        return jnp.full_like(x, jnp.nan)

    bounds = curve.area if inverse else curve.t
    lo, hi = float(bounds[0]), float(bounds[-1])
    if not traced:
        concrete = np.asarray(x)
        if not np.all((concrete >= lo) & (concrete <= hi)):
            raise ValueError(f"{quantity} input outside [{lo}, {hi}]")
        return function(curve, x)

    valid = (x >= lo) & (x <= hi)
    safe = jnp.where(valid, x, lo)
    return jnp.where(valid, function(curve, safe), jnp.nan)


@dataclass(frozen=True, eq=False)
class Material:
    """Static material curves; ``t_min`` and ``t_max`` bound the heat-capacity model.

    For conductivity-only material they bound the conductivity curve instead.
    Each property checks against its own validated domain. Inputs may be scalars
    or arrays; an invalid concrete input raises, while a traced point yields NaN.
    """

    t_min: float
    t_max: float
    _cp: _Curve | None = field(repr=False)
    _k: _Curve | None = field(repr=False)

    def specific_enthalpy(self, T):
        """Return h(T) in J/kg for T in K, using the source's reference."""
        return _checked(_Curve.primitive, T, self._cp, "specific enthalpy")

    def temperature_from_specific_enthalpy(self, h):
        """Return T in K from h in J/kg; dT/dh is exactly 1/cp(T)."""
        return _checked(
            _inverse_enthalpy, h, self._cp, "specific enthalpy", inverse=True
        )

    def specific_heat(self, T):
        """Return cp(T) in J/(kg K) for T in K."""
        return _checked(_Curve.value, T, self._cp, "specific heat capacity")

    def conductivity(self, T):
        """Return k(T) in W/(m K) for T in K."""
        return _checked(_Curve.value, T, self._k, "thermal conductivity")

    def conductivity_integral(self, T):
        """Return the primitive of k in W/m, zero at its lowest valid knot."""
        return _checked(_Curve.primitive, T, self._k, "thermal conductivity")

    @property
    def conductivity_bounds(self):
        if self._k is None:
            raise ValueError("unverified thermal conductivity")
        return float(self._k.t[0]), float(self._k.t[-1])

    def conductivity_difference(self, a, b):
        """K(a) - K(b), without cancellation for points in the same grid cell."""
        a, b = jnp.stack((a, b)).astype(jnp.float64)
        points = jnp.stack((a, b))
        fa, fb = self.conductivity_integral(points)
        if self._k is None:  # traced request of an unverified property
            return fa - fb
        ia, ib = _segment(jnp.asarray(self._k.t), points, self._k.step)
        ya, yb = self.conductivity(points)
        return jnp.where(ia == ib, (a - b) * (0.5 * ya + 0.5 * yb), fa - fb)

    @property
    def specific_enthalpy_bounds(self):
        if self._cp is None:
            raise ValueError("unverified specific enthalpy")
        return float(self._cp.area[0]), float(self._cp.area[-1])


def _immutable(x):
    x.setflags(write=False)
    return x


def _validate_knots(t, y):
    if t.ndim != 1 or len(t) < 2 or t.shape != y.shape:
        raise ValueError(
            "expected matching one-dimensional tables with at least two knots"
        )
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError("table values must be finite")
    with np.errstate(over="ignore"):
        width = np.diff(t)
    if not np.all(np.isfinite(width) & (width > 0.0)):
        raise ValueError(
            "temperature knots must be strictly increasing with finite widths"
        )
    return width


def _linear_curve(t, y, step=None):
    width = _validate_knots(t, y)
    if np.any(y <= 0.0):
        raise ValueError("thermal property values must be positive")
    with np.errstate(over="ignore", invalid="ignore"):
        area = np.r_[0.0, np.cumsum(width * (0.5 * y[:-1] + 0.5 * y[1:]))]
    if not np.all(np.isfinite(area)) or not np.all(np.diff(area) > 0.0):
        raise ValueError("cumulative integral must be finite and strictly increasing")
    return _Curve(_immutable(t), _immutable(y), _immutable(area), True, step)


def _material(cp, k):
    t = (cp if cp is not None else k).t
    return Material(float(t[0]), float(t[-1]), cp, k)


@lru_cache(maxsize=32)
def _nist_grid(lo, hi):
    count = round((hi - lo) / _NIST_STEP_K)
    if not count or not math.isclose(
        lo + count * _NIST_STEP_K, hi, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("NIST fit bounds must span a whole number of 0.01 K steps")
    t = lo + _NIST_STEP_K * np.arange(count + 1, dtype=np.float64)
    t[-1] = hi
    return _immutable(t)


@lru_cache(maxsize=32)
def _load_nist(material, catalog):
    curves = {}
    for row in csv.reader(catalog.splitlines()):
        if not row or row[0] != material:
            continue
        if len(row) != 14 or row[1] not in {"cp", "k"} or row[1] in curves:
            raise ValueError(f"invalid or duplicate NIST row for {material!r}")
        prop = row[1]
        lo, hi = map(float, row[2:4])
        coefficients = np.asarray(row[5:], dtype=np.float64)
        if (
            not math.isfinite(lo)
            or not math.isfinite(hi)
            or not (0.0 < lo < hi and hi - lo <= 1000.0)
            or not np.all(np.isfinite(coefficients))
        ):
            raise ValueError(f"invalid NIST fit for {material!r} {prop}")
        t = _nist_grid(lo, hi)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            if material == "ofhc_rrr100" and prop == "k":
                a, b, c, d, e, f, g, h, i = coefficients
                s = np.sqrt(t)
                log_y = (a + c * s + e * t + g * t * s + i * t * t) / (
                    1.0 + b * s + d * t + f * t * s + h * t * t
                )
            else:
                log_y = np.polynomial.polynomial.polyval(np.log10(t), coefficients)
            y = np.power(10.0, log_y)
        curves[prop] = _linear_curve(t, y, _NIST_STEP_K)
    if not curves:
        raise ValueError(f"unknown NIST material {material!r}")
    return _material(curves.get("cp"), curves.get("k"))


def load_nist(material: str, path: str | Path = _NIST_CATALOG) -> Material:
    """Load the Rust catalog's 0.01 K piecewise-linear model (4–300 K for OFHC).

    Fits are sampled once per material/catalog contents and shared on reuse.
    Missing properties are unavailable; in particular al1100 has no verified cp.
    """
    return _load_nist(material, Path(path).read_text(encoding="utf-8"))


def from_passport(model: dict) -> Material:
    """Load a contact_flow v1 enthalpy model (``part['model']``).

    ``constant_cp`` takes ``cp_J_kg_K`` and optional ``T_min_K`` / ``T_max_K``
    (defaults 4 / 300 K), and preserves the oracle's h=cp*T convention.
    ``cp_table`` takes ``T_K`` and ``cp_J_kg_K`` vectors and sets h(T_min)=0.
    ``H_table`` takes ``T_K`` and ``H_J_kg`` vectors, preserving the supplied
    enthalpy offset; cp is the right-hand slope (left-hand at T_max).
    None of these passport models supplies verified conductivity.
    """
    if model is None:
        raise ValueError("unverified passport enthalpy model")
    if not isinstance(model, dict):
        raise TypeError("passport enthalpy model must be a dictionary")
    kind = model.get("kind")
    try:
        if kind == "constant_cp":
            t = np.array(
                [model.get("T_min_K", 4.0), model.get("T_max_K", 300.0)], dtype=float
            )
            cp = float(model["cp_J_kg_K"])
            if not math.isfinite(cp) or cp <= 0.0:
                raise ValueError("constant heat capacity must be finite and positive")
            with np.errstate(over="ignore", invalid="ignore"):
                area = cp * t
            _validate_knots(t, area)
            if area[0] >= area[1]:
                raise ValueError("enthalpy must be strictly increasing")
            curve = _Curve(
                _immutable(t),
                _immutable(np.array([cp])),
                _immutable(area),
                False,
                constant_from_zero=True,
            )
        elif kind in ("cp_table", "H_table"):
            t = np.array(model["T_K"], dtype=float, copy=True)
            key = "cp_J_kg_K" if kind == "cp_table" else "H_J_kg"
            y = np.array(model[key], dtype=float, copy=True)
            if kind == "cp_table":
                curve = _linear_curve(t, y)
            else:
                width = _validate_knots(t, y)
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    slope = np.diff(y) / width
                if not np.all(np.isfinite(slope) & (slope > 0.0)):
                    raise ValueError("enthalpy table must have finite, positive slopes")
                curve = _Curve(_immutable(t), _immutable(slope), _immutable(y), False)
        else:
            raise ValueError(f"unverified or unknown passport model kind {kind!r}")
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"invalid passport {kind!r} model") from error
    return _material(curve, None)
