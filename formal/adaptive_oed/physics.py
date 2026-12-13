"""Deterministic cryogenic physics primitives for OED2 (M1).

Pure Python/NumPy implementation matching `CryoDAQ2` Rust `physics.rs`:
- Exact NIST Cryogenic Technologies Group log-polynomial specific heat for OFHC Cu, SS304, Al6061
  with smooth Debye T^3 continuation below 4 K and flat clamp above 300 K.
- Piecewise 8-point Gauss-Legendre enthalpy quadrature `effective_enthalpy_j` with exact crossover
  knot splitting for `C_eff(T) = max(m * c_p(T), C_min)` and high-accuracy inverse
  `temperature_from_enthalpy_j`.
- Keithley 2604B continuous DC envelope equal-current A/B allocator (`allocate_ab_equal_current`).
- Unconditionally stable implicit backward-Euler `VirtualBody` (`step_bounded`).
- Canonical evaluation temperature grid `DEFAULT_T_GRID_K`, smooth nominal KDE420SA prior curve
  `prior_q2_curve_w`, and parametric + out-of-model truth generator `true_q2_curve_w`.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np

from .contracts import BenchmarkScenario

MaterialName = Literal["copper_ofhc", "ss304", "aluminum_6061"]

# NIST Cryogenic Technologies Group log10(cp) = sum_k a_k * (log10(T))^k coefficients (J/(kg*K), 4..300 K)
# Exact match to integrations/cryodaq2-cvtl-plugin/plugin/src/physics.rs.
_CU_OFHC_COEFFS: tuple[float, ...] = (
    -1.91844,
    -0.15973,
    8.61013,
    -18.996,
    21.9661,
    -12.7328,
    3.54322,
    -0.3797,
    0.0,
)
_SS304_COEFFS: tuple[float, ...] = (
    22.0061,
    -127.5528,
    303.647,
    -381.0098,
    274.0328,
    -112.9212,
    24.7593,
    -2.239153,
    0.0,
)
_AL6061_COEFFS: tuple[float, ...] = (
    46.6467,
    -314.292,
    866.662,
    -1298.3,
    1162.27,
    -637.795,
    210.351,
    -38.3094,
    2.96344,
)

_MATERIAL_ALIASES: dict[str, MaterialName] = {
    "copper_ofhc": "copper_ofhc",
    "cu": "copper_ofhc",
    "cu_ofhc": "copper_ofhc",
    "ofhc_cu": "copper_ofhc",
    "ss304": "ss304",
    "stainless_304": "ss304",
    "aluminum_6061": "aluminum_6061",
    "al6061": "aluminum_6061",
    "al_6061": "aluminum_6061",
}

_MATERIAL_COEFFS: dict[MaterialName, tuple[float, ...]] = {
    "copper_ofhc": _CU_OFHC_COEFFS,
    "ss304": _SS304_COEFFS,
    "aluminum_6061": _AL6061_COEFFS,
}

# 8-point Gauss-Legendre nodes/weights on [0, 1] matching Rust physics.rs
_GL8_X: tuple[float, ...] = (
    0.019_855_071_751_231_884,
    0.101_666_761_293_186_63,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_825,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_1,
)
_GL8_W: tuple[float, ...] = (
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_24,
    0.156_853_322_938_943_64,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_64,
    0.111_190_517_226_687_24,
    0.050_614_268_145_188_13,
)

# Piecewise log-spaced temperature knots (K) for 8-point Gauss-Legendre enthalpy quadrature
# Includes exact 4.0 K and 300.0 K knots so sub-4 K continuations and >300 K clamp are kink-free.
_ENTHALPY_SEGMENTS: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 140.0, 300.0, 320.0)
T_MIN_K: float = 2.0
T_MAX_K: float = 320.0

# Electronic Sommerfeld coefficient for OFHC Cu below 4 K [J/(kg*K^2)]
# (0.695 mJ/(mol*K^2) / 0.063546 kg/mol = 0.010937 -> 0.01094 J/(kg*K^2))
_CU_SOMMERFELD_GAMMA_J_KG_K2: float = 0.01094

# Canonical 3-term Hust-Lankford / NIST Monograph 177 OFHC Cu conductivity constants
# (matches python/src/cvtl_v2/sciml/physics.py; omits the small residual W_c term)
_MONO177_P1: float = 1.754e-8
_MONO177_P2: float = 2.763
_MONO177_P3: float = 1102.0
_MONO177_P4: float = -0.165
_MONO177_P5: float = 70.0
_MONO177_P6: float = 1.756
_MONO177_P7_NUM: float = 0.838
_MONO177_BETA_SCALE: float = 0.634
_MONO177_P7_EXP: float = 0.1661
_MONO177_RRR_MIN: float = 10.0

# Stefan-Boltzmann constant (W / (m^2 K^4))
SIGMA_SB: float = 5.670374419e-8

# Minimum per-branch power (W) required to actively drive BOTH Keithley A/B branches.
MIN_BRANCH_DRIVE_W: float = 1e-6

# Shared canonical evaluation grid (K) — 13 knots (unchanged for backward compatibility)
DEFAULT_T_GRID_K: tuple[float, ...] = (
    4.5,
    6.0,
    8.0,
    10.0,
    14.0,
    20.0,
    30.0,
    45.0,
    70.0,
    110.0,
    170.0,
    240.0,
    280.0,
)

# E1b canonical 17-knot natural cubic spline grid in ln(T) (`B2a_nat17_mid`, W0 above 280 K):
# inserts mid-range knots at 56, 88, 137, and 202 K into DEFAULT_T_GRID_K.
B2A_NAT17_MID_T_GRID_K: tuple[float, ...] = (
    4.5,
    6.0,
    8.0,
    10.0,
    14.0,
    20.0,
    30.0,
    45.0,
    56.0,
    70.0,
    88.0,
    110.0,
    137.0,
    170.0,
    202.0,
    240.0,
    280.0,
)


def validate_t_grid_k(t_grid_k: Sequence[float]) -> tuple[float, ...]:
    """Validate a spline temperature knot grid: >= 2 finite, strictly positive, strictly increasing K."""
    raw_items: list[Any] | None
    if isinstance(t_grid_k, (str, bytes)):
        raw_items = None
    else:
        try:
            raw_items = list(t_grid_k)
        except TypeError:
            raw_items = None
    if raw_items is None or len(raw_items) < 2:
        raise ValueError(
            "invalid_t_grid_k: expected sequence of >= 2 finite positive temperatures"
        )
    out: list[float] = []
    prev: float | None = None
    for idx, item in enumerate(raw_items):
        if (
            isinstance(item, (bool, np.bool_))
            or not isinstance(item, (int, float, np.integer, np.floating))
            or not math.isfinite(float(item))
            or float(item) <= 0.0
        ):
            raise ValueError(
                f"invalid_t_grid_k: knot[{idx}] must be a finite positive non-bool number, got {item!r}"
            )
        val = float(item)
        if prev is not None and val <= prev:
            raise ValueError(
                f"invalid_t_grid_k: knots must be strictly increasing (knot[{idx - 1}]={prev}, knot[{idx}]={val})"
            )
        out.append(val)
        prev = val
    return tuple(out)


def normalize_material(material: str) -> MaterialName:
    key = material.strip().lower()
    if key not in _MATERIAL_ALIASES:
        raise ValueError(f"unsupported material {material!r}; expected one of {sorted(_MATERIAL_COEFFS)}")
    return _MATERIAL_ALIASES[key]


def _eval_nist_log10_poly(t_k: float, coeffs: tuple[float, ...]) -> float:
    t = 4.0 if t_k < 4.0 else (min(t_k, 300.0))
    lt = math.log10(t)
    acc = 0.0
    for c in reversed(coeffs):
        acc = acc * lt + c
    return 10.0**acc


def _cp_for_material(mat: MaterialName, temp_k: float) -> float:
    coeffs = _MATERIAL_COEFFS[mat]
    t = T_MIN_K if temp_k < T_MIN_K else (min(temp_k, T_MAX_K))
    if t < 4.0:
        cp4 = _eval_nist_log10_poly(4.0, coeffs)
        if mat == "copper_ofhc":
            # Continuous Sommerfeld + Debye continuation matched at 4.0 K:
            # cp(T) = gamma * T + beta * T^3
            gamma = _CU_SOMMERFELD_GAMMA_J_KG_K2
            beta = (cp4 - 4.0 * gamma) / 64.0
            return gamma * t + beta * (t * t * t)
        if mat == "ss304":
            # Documented linear continuation below 4.0 K (modeling assumption outside NIST [4, 300] K,
            # matching docs/bench/c1-fixture-passport.template.json)
            return cp4 * (t * 0.25)
        ratio = t * 0.25
        return cp4 * ratio * ratio * ratio
    if t > 300.0:
        return _eval_nist_log10_poly(300.0, coeffs)
    return _eval_nist_log10_poly(t, coeffs)


def specific_heat_j_kg_k(material: str, temp_k: float) -> float:
    """Smooth specific heat capacity cp(T) in J/(kg*K) across 2..320 K.

    Uses exact NIST log-polynomial in [4, 300] K, flat clamp above 300 K, and continuous
    material-specific continuations below 4 K:
    - `copper_ofhc`: Sommerfeld + Debye ``gamma*T + beta*T^3`` matched continuously at 4.0 K.
    - `ss304`: documented linear continuation ``cp(4)*(T/4)`` (modeling assumption outside
      the NIST [4, 300] K polynomial domain, matching `c1-fixture-passport.template.json`).
    - `aluminum_6061`: Debye ``T^3`` continuation matched continuously at 4.0 K.
    """
    mat = normalize_material(material)
    return _cp_for_material(mat, float(temp_k))


def _sanitize_min_c(min_c: float) -> float:
    if math.isfinite(min_c) and min_c > 0.0:
        return float(min_c)
    return 0.0


def _gl8_integrate_pure(mat: MaterialName, a: float, b: float) -> float:
    if b <= a:
        return 0.0
    span = b - a
    seg = 0.0
    for x, w in zip(_GL8_X, _GL8_W):
        seg += w * _cp_for_material(mat, a + span * x)
    return span * seg


def _build_pure_enthalpy_caches() -> tuple[
    dict[MaterialName, tuple[float, ...]],
    dict[MaterialName, tuple[list[float], list[float]]],
]:
    knot_cum: dict[MaterialName, tuple[float, ...]] = {}
    inv_tables: dict[MaterialName, tuple[list[float], list[float]]] = {}
    # 512 log-spaced temperatures on [2.0, 320.0] K give sub-0.01 K bracketing near 4 K
    n_pts = 512
    log_lo = math.log(T_MIN_K)
    log_hi = math.log(T_MAX_K)
    t_grid = [
        T_MIN_K if i == 0 else (T_MAX_K if i == n_pts - 1 else math.exp(log_lo + (log_hi - log_lo) * i / (n_pts - 1)))
        for i in range(n_pts)
    ]
    for mat in _MATERIAL_COEFFS:
        cum = [0.0]
        total = 0.0
        for idx in range(len(_ENTHALPY_SEGMENTS) - 1):
            a = _ENTHALPY_SEGMENTS[idx]
            b = _ENTHALPY_SEGMENTS[idx + 1]
            total += _gl8_integrate_pure(mat, a, b)
            cum.append(total)
        knot_cum[mat] = tuple(cum)

        h_grid: list[float] = []
        for t in t_grid:
            if t <= T_MIN_K:
                h_grid.append(0.0)
                continue
            seg_idx = bisect_right(_ENTHALPY_SEGMENTS, t) - 1
            if seg_idx >= len(_ENTHALPY_SEGMENTS) - 1:
                seg_idx = len(_ENTHALPY_SEGMENTS) - 2
            a = _ENTHALPY_SEGMENTS[seg_idx]
            h_grid.append(cum[seg_idx] + _gl8_integrate_pure(mat, a, t))
        inv_tables[mat] = (t_grid, h_grid)
    return knot_cum, inv_tables


_PURE_KNOT_CUM, _PURE_INV_TABLES = _build_pure_enthalpy_caches()


def specific_enthalpy_j_kg(material: str, temp_k: float) -> float:
    """Specific enthalpy H(T) - H(2 K) in J/kg via piecewise 8-point Gauss-Legendre quadrature."""
    mat = normalize_material(material)
    t_hi = T_MIN_K if temp_k < T_MIN_K else (T_MAX_K if temp_k > T_MAX_K else float(temp_k))
    if t_hi <= T_MIN_K:
        return 0.0
    if t_hi >= T_MAX_K:
        return _PURE_KNOT_CUM[mat][-1]
    seg_idx = bisect_right(_ENTHALPY_SEGMENTS, t_hi) - 1
    if seg_idx >= len(_ENTHALPY_SEGMENTS) - 1:
        seg_idx = len(_ENTHALPY_SEGMENTS) - 2
    a = _ENTHALPY_SEGMENTS[seg_idx]
    return _PURE_KNOT_CUM[mat][seg_idx] + _gl8_integrate_pure(mat, a, t_hi)


def effective_heat_capacity_j_per_k(
    material: str,
    mass_kg: float,
    min_c: float,
    temp_k: float,
) -> float:
    """Effective heat capacity C_eff(T) = max(m * c_p(T), min_c) in J/K."""
    c_phys = max(0.0, float(mass_kg)) * specific_heat_j_kg_k(material, temp_k)
    c_min = _sanitize_min_c(min_c)
    return max(c_phys, c_min)


def _gl8_integrate_effective_c(
    mat: MaterialName,
    mass_kg: float,
    min_c: float,
    a: float,
    b: float,
) -> float:
    if b <= a:
        return 0.0
    span = b - a
    seg = 0.0
    for x, w in zip(_GL8_X, _GL8_W):
        c_val = mass_kg * _cp_for_material(mat, a + span * x)
        seg += w * (max(c_val, min_c))
    return span * seg


def effective_enthalpy_j(
    material: str,
    mass_kg: float,
    min_c: float,
    temp_k: float,
) -> float:
    """Exact strictly-monotone effective enthalpy H_eff(T) = int_{2 K}^{T} max(m*cp(tau), C_min) dtau (J).

    Splits any quadrature segment where `m * cp(T)` crosses `min_c` at the exact crossover knot
    so `H_eff(T)` remains C^1-smooth, strictly increasing, and free of kink quadrature error.
    """
    mat = normalize_material(material)
    mass = max(0.0, float(mass_kg))
    c_min = _sanitize_min_c(min_c)
    if c_min <= 0.0:
        return mass * specific_enthalpy_j_kg(mat, temp_k)

    t_hi = T_MIN_K if temp_k < T_MIN_K else (T_MAX_K if temp_k > T_MAX_K else float(temp_k))
    if t_hi <= T_MIN_K:
        return 0.0

    total = 0.0
    for idx in range(len(_ENTHALPY_SEGMENTS) - 1):
        a = _ENTHALPY_SEGMENTS[idx]
        seg_end = _ENTHALPY_SEGMENTS[idx + 1]
        b = min(t_hi, seg_end)
        if b <= a:
            break
        ca = mass * _cp_for_material(mat, a)
        cb = mass * _cp_for_material(mat, seg_end)
        if (ca < c_min < cb) or (ca > c_min > cb):
            rising = cb > ca
            lo = a
            hi = seg_end
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                cm = mass * _cp_for_material(mat, mid)
                if (rising and cm < c_min) or ((not rising) and cm > c_min):
                    lo = mid
                else:
                    hi = mid
            knot = 0.5 * (lo + hi)
            if b <= knot:
                total += _gl8_integrate_effective_c(mat, mass, c_min, a, b)
            else:
                total += _gl8_integrate_effective_c(mat, mass, c_min, a, knot)
                total += _gl8_integrate_effective_c(mat, mass, c_min, knot, b)
        else:
            total += _gl8_integrate_effective_c(mat, mass, c_min, a, b)
    return total


def temperature_from_specific_enthalpy_k(material: str, enthalpy_j_kg: float) -> float:
    """Invert H(T) to T in K.

    Round-trip error was < 1e-9 K for Cu, SS304 and Al6061 on 1200 log-spaced
    test temperatures from 2.1 to 300 K.
    """
    mat = normalize_material(material)
    t_grid, h_grid = _PURE_INV_TABLES[mat]
    h_max = h_grid[-1]
    target = float(enthalpy_j_kg)
    if target <= 0.0:
        return T_MIN_K
    if target >= h_max:
        return T_MAX_K

    idx = bisect_right(h_grid, target) - 1
    if idx < 0:
        idx = 0
    elif idx >= len(h_grid) - 1:
        idx = len(h_grid) - 2

    lo = t_grid[idx]
    hi = t_grid[idx + 1]
    h_lo = h_grid[idx]
    h_hi = h_grid[idx + 1]
    frac = (target - h_lo) / max(h_hi - h_lo, 1e-30)
    t = lo + frac * (hi - lo)

    for _ in range(16):
        h_val = specific_enthalpy_j_kg(mat, t)
        err = h_val - target
        if err < 0.0:
            lo = t
        else:
            hi = t
        if abs(err) <= 1e-13 * max(1.0, target):
            return t
        cp = max(_cp_for_material(mat, t), 1e-12)
        step = err / cp
        t_next = t - step
        if not (lo < t_next < hi):
            t_next = 0.5 * (lo + hi)
        if abs(t_next - t) <= 1e-13 * max(1.0, t):
            return t_next
        t = t_next
    return 0.5 * (lo + hi)


def temperature_from_enthalpy_j(
    material: str,
    mass_kg: float,
    min_c: float,
    enthalpy_j: float,
) -> float:
    """Invert effective enthalpy H_eff(T) -> T in K to < 1e-10 K accuracy."""
    mat = normalize_material(material)
    mass = max(0.0, float(mass_kg))
    c_min = _sanitize_min_c(min_c)
    if c_min <= 0.0:
        if mass <= 0.0:
            return T_MIN_K
        return temperature_from_specific_enthalpy_k(mat, float(enthalpy_j) / mass)

    h_max = effective_enthalpy_j(mat, mass, c_min, T_MAX_K)
    target = float(enthalpy_j)
    if target <= 0.0:
        return T_MIN_K
    if target >= h_max:
        return T_MAX_K

    lo = T_MIN_K
    hi = T_MAX_K
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if effective_enthalpy_j(mat, mass, c_min, mid) < target:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    for _ in range(5):
        err = effective_enthalpy_j(mat, mass, c_min, t) - target
        if err < 0.0:
            lo = t
        else:
            hi = t
        c_eff = max(effective_heat_capacity_j_per_k(mat, mass, c_min, t), 1e-12)
        t_next = t - err / c_eff
        if not (lo < t_next < hi):
            t_next = 0.5 * (lo + hi)
        if abs(t_next - t) <= 1e-12 * max(1.0, t):
            return t_next
        t = t_next
    return t


def max_2604b_branch_power_w(resistance_ohm: float, k_v: float = 0.9, k_i: float = 0.9) -> float:
    """Keithley 2604B continuous DC envelope (6 V / 3 A and 40 V / 1 A) with margins k_v, k_i."""
    if (
        not math.isfinite(resistance_ohm)
        or resistance_ohm <= 0.0
        or not math.isfinite(k_v)
        or not (0.0 <= k_v <= 1.0)
        or not math.isfinite(k_i)
        or not (0.0 <= k_i <= 1.0)
    ):
        return 0.0
    r = float(resistance_ohm)
    # Region 1: 6 V / 3 A
    i1 = min(3.0 * k_i, (6.0 * k_v) / r)
    p1 = i1 * i1 * r
    # Region 2: 40 V / 1 A
    i2 = min(1.0 * k_i, (40.0 * k_v) / r)
    p2 = i2 * i2 * r
    return max(p1, p2)


def max_ab_equal_current_power_w(
    r_a: float = 50.0,
    r_b: float = 25.0,
    k_v: float = 0.9,
    k_i: float = 0.9,
) -> float:
    """Maximum total A+B power (W) deliverable at equal current I_A == I_B inside Keithley 2604B DC envelope."""
    if (
        not math.isfinite(r_a)
        or r_a <= 0.0
        or not math.isfinite(r_b)
        or r_b <= 0.0
        or not math.isfinite(k_v)
        or not (0.0 < k_v <= 1.0)
        or not math.isfinite(k_i)
        or not (0.0 < k_i <= 1.0)
    ):
        return 0.0
    p_a_max = max_2604b_branch_power_w(r_a, k_v, k_i)
    p_b_max = max_2604b_branch_power_w(r_b, k_v, k_i)
    frac_a = r_a / (r_a + r_b)
    frac_b = r_b / (r_a + r_b)
    return min(p_a_max / frac_a, p_b_max / frac_b)


def allocate_ab_equal_current(
    p_total_w: float,
    r_a: float = 50.0,
    r_b: float = 25.0,
    k_v: float = 0.9,
    k_i: float = 0.9,
) -> tuple[float, float]:
    """Split requested total heater power across Branch A (50 Ohm) and Branch B (25 Ohm) at I_A == I_B.

    Clamps strictly inside Keithley 2604B DC envelope (38.88 W at 50/25 Ohm, k_v=k_i=0.9, 2:1 split)
    and enforces joint minimum drive threshold (`MIN_BRANCH_DRIVE_W`).
    """
    if not math.isfinite(p_total_w) or p_total_w <= 0.0:
        return (0.0, 0.0)
    p_max_eq = max_ab_equal_current_power_w(r_a, r_b, k_v, k_i)
    if p_max_eq <= 0.0:
        return (0.0, 0.0)
    frac_a = r_a / (r_a + r_b)
    frac_b = r_b / (r_a + r_b)
    p_clamped = min(max(float(p_total_w), 0.0), p_max_eq)
    p_a = p_clamped * frac_a
    p_b = p_clamped * frac_b
    if p_a <= MIN_BRANCH_DRIVE_W or p_b <= MIN_BRANCH_DRIVE_W:
        return (0.0, 0.0)
    return (p_a, p_b)


@dataclass(frozen=True)
class BridgeModel:
    """Thermal bridge conductance model connecting VirtualBody to live port temperature."""

    kind: Literal["constant", "cryogenic_contact"] = "constant"
    conductance_w_per_k: float = 2.0
    exponent: float = 0.0

    @classmethod
    def constant(cls, conductance_w_per_k: float) -> BridgeModel:
        return cls(kind="constant", conductance_w_per_k=max(0.0, float(conductance_w_per_k)), exponent=0.0)

    @classmethod
    def cryogenic_contact(cls, g_at_20k_w_per_k: float, exponent: float = 0.35) -> BridgeModel:
        return cls(
            kind="cryogenic_contact",
            conductance_w_per_k=max(0.0, float(g_at_20k_w_per_k)),
            exponent=float(exponent),
        )

    def conductance_w_per_k_at(self, t_body_k: float, t_port_k: float) -> float:
        if self.kind == "constant":
            return max(0.0, self.conductance_w_per_k)
        t_mid = min(max(0.5 * (t_body_k + t_port_k), T_MIN_K), T_MAX_K)
        return max(0.0, self.conductance_w_per_k) * ((t_mid / 20.0) ** self.exponent)

    def flow_w(self, t_body_k: float, t_port_k: float) -> float:
        return self.conductance_w_per_k_at(t_body_k, t_port_k) * (t_body_k - t_port_k)


class VirtualBody:
    """Stateful implicit backward-Euler VirtualBody (CVTL / КВТН) matching Rust `physics.rs`.

    Uses `C_eff(T) = max(m * c_p(T), min_heat_capacity_j_per_k)` and strictly conserves
    virtual enthalpy across bounded actuator steps.
    """

    def __init__(
        self,
        material: str = "copper_ofhc",
        mass_kg: float = 1.5,
        body_heat_w: float = 0.0,
        bridge: BridgeModel | float = 2.0,
        initial_temp_k: float = 210.0,
        min_heat_capacity_j_per_k: float = 0.0,
    ) -> None:
        self.material: MaterialName = normalize_material(material)
        self.mass_kg: float = max(float(mass_kg), 1e-6)
        self.body_heat_w: float = float(body_heat_w)
        self.bridge: BridgeModel = (
            bridge if isinstance(bridge, BridgeModel) else BridgeModel.constant(float(bridge))
        )
        self.min_heat_capacity_j_per_k: float = _sanitize_min_c(min_heat_capacity_j_per_k)
        self._temp_k: float = min(max(float(initial_temp_k), T_MIN_K), T_MAX_K)
        self._enthalpy_j: float = effective_enthalpy_j(
            self.material, self.mass_kg, self.min_heat_capacity_j_per_k, self._temp_k
        )

    @property
    def temperature_k(self) -> float:
        return self._temp_k

    @property
    def enthalpy_j(self) -> float:
        return self._enthalpy_j

    def heat_capacity_j_per_k(self) -> float:
        return effective_heat_capacity_j_per_k(
            self.material, self.mass_kg, self.min_heat_capacity_j_per_k, self._temp_k
        )

    def step(self, t_port_k: float, dt_s: float) -> float:
        return self.step_bounded(t_port_k, dt_s, -math.inf, math.inf)

    def step_capped(self, t_port_k: float, dt_s: float, p_max_w: float) -> float:
        p_cap = float(p_max_w) if (math.isfinite(p_max_w) and p_max_w >= 0.0) else math.inf
        return self.step_bounded(t_port_k, dt_s, -math.inf, p_cap)

    def step_bounded(
        self,
        t_port_k: float,
        dt_s: float,
        q_min_w: float = 0.0,
        q_max_w: float = math.inf,
    ) -> float:
        """Advance across dt_s with implicit backward-Euler enthalpy step under [q_min_w, q_max_w]."""
        t_port = min(max(float(t_port_k), T_MIN_K), T_MAX_K) if math.isfinite(t_port_k) else self._temp_k
        q_hi = math.inf if math.isnan(q_max_w) else float(q_max_w)
        q_lo = -math.inf if math.isnan(q_min_w) else min(float(q_min_w), q_hi)

        def q_eval(t: float) -> float:
            q = self.bridge.flow_w(t, t_port)
            if q < q_lo:
                return q_lo
            if q > q_hi:
                return q_hi
            return q

        q_now = q_eval(self._temp_k)
        if (
            not math.isfinite(dt_s)
            or dt_s <= 0.0
            or not math.isfinite(t_port_k)
            or (q_lo == 0.0 and q_hi == 0.0 and self.body_heat_w == 0.0)
        ):
            return q_now

        min_c = _sanitize_min_c(self.min_heat_capacity_j_per_k)
        h_max = effective_enthalpy_j(self.material, self.mass_kg, min_c, T_MAX_K)
        h_old = self._enthalpy_j

        def resid(t: float) -> float:
            h_t = effective_enthalpy_j(self.material, self.mass_kg, min_c, t)
            return h_t - h_old - dt_s * (self.body_heat_w - q_eval(t))

        if resid(T_MIN_K) >= 0.0:
            t_new = T_MIN_K
        elif resid(T_MAX_K) <= 0.0:
            t_new = T_MAX_K
        else:
            # Tight initial bracket around current temperature for fast O(1) convergence
            r_cur = resid(self._temp_k)
            if abs(r_cur) <= 1e-13:
                t_new = self._temp_k
            else:
                if r_cur > 0.0:
                    hi = self._temp_k
                    span = max(0.5, 0.05 * self._temp_k)
                    lo = max(T_MIN_K, hi - span)
                    while lo > T_MIN_K and resid(lo) > 0.0:
                        hi = lo
                        span *= 2.0
                        lo = max(T_MIN_K, hi - span)
                else:
                    lo = self._temp_k
                    span = max(0.5, 0.05 * self._temp_k)
                    hi = min(T_MAX_K, lo + span)
                    while hi < T_MAX_K and resid(hi) < 0.0:
                        lo = hi
                        span *= 2.0
                        hi = min(T_MAX_K, lo + span)
                for _ in range(56):
                    mid = 0.5 * (lo + hi)
                    if resid(mid) < 0.0:
                        lo = mid
                    else:
                        hi = mid
                    if hi - lo <= 1e-14 * max(1.0, mid):
                        break
                t_new = 0.5 * (lo + hi)

        h_new = min(max(effective_enthalpy_j(self.material, self.mass_kg, min_c, t_new), 0.0), h_max)
        q_avg = self.body_heat_w - (h_new - h_old) / dt_s
        self._enthalpy_j = h_new
        self._temp_k = t_new
        return q_avg


def _validate_nonnegative_mass_kg(name: str, val: Any) -> float:
    if (
        isinstance(val, (bool, np.bool_))
        or not isinstance(val, (int, float, np.number))
        or not math.isfinite(float(val))
        or float(val) < 0.0
    ):
        raise ValueError(f"{name} must be a non-negative finite number, got {val!r}")
    return float(val)


@dataclass(frozen=True)
class C1FixtureMasses:
    """3-zone C1 fixture mass inventory for enthalpy balance."""

    cu_hot_kg: float = 0.172
    cu_mid_kg: float = 0.620
    cu_tail_kg: float = 0.180
    ss304_fasteners_kg: float = 0.020
    ss304_mid_kg: float = 0.0

    def __post_init__(self) -> None:
        for fname in (
            "cu_hot_kg",
            "cu_mid_kg",
            "cu_tail_kg",
            "ss304_fasteners_kg",
            "ss304_mid_kg",
        ):
            _validate_nonnegative_mass_kg(fname, getattr(self, fname))

    @classmethod
    def scaled_to_cu_mass(
        cls,
        total_cu_kg: float,
        ss304_kg: float = 0.020,
        *,
        ss304_mid_kg: float = 0.0,
    ) -> C1FixtureMasses:
        cu_val = _validate_nonnegative_mass_kg("total_cu_kg", total_cu_kg)
        ss_node0_val = _validate_nonnegative_mass_kg("ss304_kg", ss304_kg)
        ss_mid_val = _validate_nonnegative_mass_kg("ss304_mid_kg", ss304_mid_kg)
        nom = cls()
        nom_cu = nom.cu_hot_kg + nom.cu_mid_kg + nom.cu_tail_kg
        scale = max(cu_val, 1e-6) / nom_cu
        return cls(
            cu_hot_kg=nom.cu_hot_kg * scale,
            cu_mid_kg=nom.cu_mid_kg * scale,
            cu_tail_kg=nom.cu_tail_kg * scale,
            ss304_fasteners_kg=ss_node0_val,
            ss304_mid_kg=ss_mid_val,
        )

    @classmethod
    def from_zone_masses(
        cls,
        *,
        cu_hot_kg: float,
        cu_mid_kg: float,
        cu_tail_kg: float,
        ss304_kg: float = 0.020,
        ss304_mid_kg: float = 0.0,
    ) -> C1FixtureMasses:
        """Construct C1FixtureMasses directly from explicit as-built per-zone Cu and SS304 masses."""
        return cls(
            cu_hot_kg=cu_hot_kg,
            cu_mid_kg=cu_mid_kg,
            cu_tail_kg=cu_tail_kg,
            ss304_fasteners_kg=ss304_kg,
            ss304_mid_kg=ss304_mid_kg,
        )

    def enthalpy_j(self, tf_hot_k: float | None, tf_mid_k: float, tf_tail_k: float | None) -> float:
        th = tf_mid_k if tf_hot_k is None else tf_hot_k
        tt = tf_mid_k if tf_tail_k is None else tf_tail_k
        return (
            self.cu_hot_kg * specific_enthalpy_j_kg("copper_ofhc", th)
            + self.cu_mid_kg * specific_enthalpy_j_kg("copper_ofhc", tf_mid_k)
            + self.cu_tail_kg * specific_enthalpy_j_kg("copper_ofhc", tt)
            + self.ss304_fasteners_kg * specific_enthalpy_j_kg("ss304", th)
            + (
                self.ss304_mid_kg * specific_enthalpy_j_kg("ss304", tf_mid_k)
                if self.ss304_mid_kg > 0.0
                else 0.0
            )
        )

    def heat_capacity_j_per_k(self, tf_mid_k: float) -> float:
        cu_tot = self.cu_hot_kg + self.cu_mid_kg + self.cu_tail_kg
        ss_tot = self.ss304_fasteners_kg + self.ss304_mid_kg
        return cu_tot * specific_heat_j_kg_k("copper_ofhc", tf_mid_k) + (
            ss_tot * specific_heat_j_kg_k("ss304", tf_mid_k)
        )


@overload
def copper_conductivity_and_drrr(temp_k: float, rrr: float = 100.0) -> tuple[float, float]: ...


@overload
def copper_conductivity_and_drrr(
    temp_k: np.ndarray, rrr: float = 100.0
) -> tuple[np.ndarray, np.ndarray]: ...


def copper_conductivity_and_drrr(
    temp_k: float | np.ndarray,
    rrr: float = 100.0,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Canonical 3-term Hust-Lankford / NIST Monograph 177 OFHC Cu conductivity and dk/dRRR.

    Implements ``k(T; RRR) = 1 / (W_0 + W_i + W_i0)`` matching
    `python/src/cvtl_v2/sciml/physics.py:_k_cu_matthiessen` (< 2.14% vs NIST `ofhc_rrr100`
    on [4, 300] K; explicitly omits the small residual ``W_c(T)`` correction of the full
    Monograph 177 correlation). Supports both scalar and vectorized `np.ndarray` inputs so
    all callers share one single source of truth with exact analytical `dk/dRRR`.
    """
    rrr_f = float(rrr)
    r_clamped = max(rrr_f, _MONO177_RRR_MIN)
    deriv_active = rrr_f > _MONO177_RRR_MIN
    beta = _MONO177_BETA_SCALE / r_clamped
    p7 = _MONO177_P7_NUM / ((beta / 3.0e-4) ** _MONO177_P7_EXP)

    if isinstance(temp_k, (int, float, np.floating)):
        t = min(max(float(temp_k), T_MIN_K), T_MAX_K)
        w0 = beta / t
        wi = (_MONO177_P1 * (t**_MONO177_P2)) / (
            1.0
            + _MONO177_P1
            * _MONO177_P3
            * (t ** (_MONO177_P2 + _MONO177_P4))
            * math.exp(-((_MONO177_P5 / t) ** _MONO177_P6))
        )
        wi0 = p7 * wi * w0 / (wi + w0)
        k = 1.0 / (w0 + wi + wi0)
        if not deriv_active:
            return k, 0.0
        dw0_dr = -w0 / r_clamped
        dwi0_dr = wi0 * (_MONO177_P7_EXP - wi / (wi + w0)) / r_clamped
        dk_dr = -(k * k) * (dw0_dr + dwi0_dr)
        return k, dk_dr

    arr = np.asarray(temp_k, dtype=np.float64)
    t_arr = np.clip(arr, T_MIN_K, T_MAX_K)
    w0_arr = beta / t_arr
    wi_arr = (_MONO177_P1 * np.power(t_arr, _MONO177_P2)) / (
        1.0
        + _MONO177_P1
        * _MONO177_P3
        * np.power(t_arr, _MONO177_P2 + _MONO177_P4)
        * np.exp(-np.power(_MONO177_P5 / t_arr, _MONO177_P6))
    )
    wi0_arr = p7 * wi_arr * w0_arr / (wi_arr + w0_arr)
    k_arr = 1.0 / (w0_arr + wi_arr + wi0_arr)
    if not deriv_active:
        return k_arr, np.zeros_like(k_arr, dtype=np.float64)
    dw0_dr_arr = -w0_arr / r_clamped
    dwi0_dr_arr = wi0_arr * (_MONO177_P7_EXP - wi_arr / (wi_arr + w0_arr)) / r_clamped
    dk_dr_arr = -(k_arr * k_arr) * (dw0_dr_arr + dwi0_dr_arr)
    return k_arr, dk_dr_arr


@overload
def copper_conductivity_w_m_k(temp_k: float, rrr: float = 100.0) -> float: ...


@overload
def copper_conductivity_w_m_k(temp_k: np.ndarray, rrr: float = 100.0) -> np.ndarray: ...


def copper_conductivity_w_m_k(
    temp_k: float | np.ndarray,
    rrr: float = 100.0,
) -> float | np.ndarray:
    """3-term Hust-Lankford / NIST Monograph 177 OFHC Cu thermal conductivity k(T) in W/(m*K).

    Omits the small residual ``W_c(T)`` correction of the full Monograph 177 table; agrees with
    NIST `ofhc_rrr100` to < 2.14% on [4, 300] K.
    """
    k, _ = copper_conductivity_and_drrr(temp_k, rrr)
    return k


# ---------------------------------------------------------------------------
# Nominal KDE420SA prior Q2(T2) curve and parametric/out-of-model truth curve
# ---------------------------------------------------------------------------

# Anchor points: exact prompt specification (2.0 W @ 4.2 K .. 62.0 W @ 300 K)
# plus smooth cold-end continuation reaching 0 W at no-load base ~2.8 K.
_PRIOR_T_ANCHORS: tuple[float, ...] = (
    2.8,
    3.4,
    4.2,
    6.0,
    10.0,
    20.0,
    40.0,
    80.0,
    150.0,
    300.0,
)
_PRIOR_Q_ANCHORS: tuple[float, ...] = (
    0.0,
    0.75,
    2.0,
    4.2,
    8.5,
    16.0,
    28.0,
    40.0,
    52.0,
    62.0,
)
_PRIOR_LOGT: tuple[float, ...] = tuple(math.log(t) for t in _PRIOR_T_ANCHORS)


def _compute_pchip_slopes(xs: tuple[float, ...], ys: tuple[float, ...]) -> tuple[float, ...]:
    """Fritsch-Carlson monotone piecewise cubic Hermite slopes on strictly increasing knots."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    d = [0.0] * n
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            d[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    # One-sided shape-preserving endpoints
    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d0 * delta[0] <= 0.0:
        d0 = 0.0
    elif abs(d0) > 3.0 * abs(delta[0]):
        d0 = 3.0 * delta[0]
    d[0] = d0

    dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if dn * delta[-1] <= 0.0:
        dn = 0.0
    elif abs(dn) > 3.0 * abs(delta[-1]):
        dn = 3.0 * delta[-1]
    d[-1] = dn
    return tuple(d)


_PRIOR_SLOPES: tuple[float, ...] = _compute_pchip_slopes(_PRIOR_LOGT, _PRIOR_Q_ANCHORS)


def _eval_prior_q2_scalar(t2_k: float) -> float:
    t = float(t2_k)
    if t <= _PRIOR_T_ANCHORS[0]:
        return 0.0
    if t >= _PRIOR_T_ANCHORS[-1]:
        # Gentle linear-in-logT continuation above 300 K
        return _PRIOR_Q_ANCHORS[-1] + _PRIOR_SLOPES[-1] * (math.log(t) - _PRIOR_LOGT[-1])
    x = math.log(t)
    idx = bisect_right(_PRIOR_LOGT, x) - 1
    if idx < 0:
        idx = 0
    elif idx >= len(_PRIOR_LOGT) - 1:
        idx = len(_PRIOR_LOGT) - 2
    x0 = _PRIOR_LOGT[idx]
    x1 = _PRIOR_LOGT[idx + 1]
    h = x1 - x0
    s = (x - x0) / h
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    val = (
        h00 * _PRIOR_Q_ANCHORS[idx]
        + h10 * h * _PRIOR_SLOPES[idx]
        + h01 * _PRIOR_Q_ANCHORS[idx + 1]
        + h11 * h * _PRIOR_SLOPES[idx + 1]
    )
    return max(0.0, val)


@overload
def prior_q2_curve_w(t2_k: float) -> float: ...


@overload
def prior_q2_curve_w(t2_k: np.ndarray) -> np.ndarray: ...


def prior_q2_curve_w(t2_k: float | np.ndarray) -> float | np.ndarray:
    """Nominal KDE420SA prior cooling capacity curve Q2_prior(T2) in W.

    Passes smoothly and monotonically through:
    2.0 W @ 4.2 K, 4.2 W @ 6 K, 8.5 W @ 10 K, 16 W @ 20 K, 28 W @ 40 K,
    40 W @ 80 K, 52 W @ 150 K, 62 W @ 300 K.
    """
    if isinstance(t2_k, (int, float, np.floating)):
        return _eval_prior_q2_scalar(float(t2_k))
    arr = np.asarray(t2_k, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    flat_in = arr.ravel()
    flat_out = out.ravel()
    for i in range(flat_in.size):
        flat_out[i] = _eval_prior_q2_scalar(float(flat_in[i]))
    return out


_LOG_REF_T = math.log(30.0)
_LOG_SPAN_T = math.log(300.0) - math.log(4.2)


def _eval_true_q2_scalar(t2_k: float, scenario: BenchmarkScenario) -> float:
    q_nom = _eval_prior_q2_scalar(t2_k)
    if q_nom <= 0.0:
        return 0.0
    t_clamped = min(max(float(t2_k), 2.8), 320.0)
    u = (math.log(t_clamped) - _LOG_REF_T) / _LOG_SPAN_T
    mult = scenario.cooler_scale * (1.0 + scenario.cooler_tilt * u)
    q = q_nom * max(0.25, mult)
    distort = (
        bool(scenario.is_out_of_model)
        if scenario.q2_shape_distortion is None
        else bool(scenario.q2_shape_distortion)
    )
    if distort:
        # Smooth unmodeled mid-T regenerator efficiency distortion (non-parametric relative to scale+tilt)
        lt = math.log(t_clamped)
        bump_cold = 0.065 * math.exp(-(((lt - math.log(16.0)) / 0.50) ** 2))
        dip_mid = -0.055 * math.exp(-(((lt - math.log(75.0)) / 0.55) ** 2))
        ripple_wave = 0.025 * math.sin(2.0 * math.pi * u)
        q *= 1.0 + bump_cold + dip_mid + ripple_wave
    return max(0.0, q)


@overload
def true_q2_curve_w(t2_k: float, scenario: BenchmarkScenario) -> float: ...


@overload
def true_q2_curve_w(t2_k: np.ndarray, scenario: BenchmarkScenario) -> np.ndarray: ...


def true_q2_curve_w(
    t2_k: float | np.ndarray,
    scenario: BenchmarkScenario,
) -> float | np.ndarray:
    """Ground-truth reference cooling capacity Q2_true(T2; scenario) in W.

    Applies `scenario.cooler_scale` and `scenario.cooler_tilt` smoothly over log(T2), and adds
    realistic unmodeled curvature when `scenario.is_out_of_model` is True.
    """
    if isinstance(t2_k, (int, float, np.floating)):
        return _eval_true_q2_scalar(float(t2_k), scenario)
    arr = np.asarray(t2_k, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    flat_in = arr.ravel()
    flat_out = out.ravel()
    for i in range(flat_in.size):
        flat_out[i] = _eval_true_q2_scalar(float(flat_in[i]), scenario)
    return out


__all__ = [
    "B2A_NAT17_MID_T_GRID_K",
    "DEFAULT_T_GRID_K",
    "MIN_BRANCH_DRIVE_W",
    "SIGMA_SB",
    "T_MAX_K",
    "T_MIN_K",
    "BridgeModel",
    "C1FixtureMasses",
    "MaterialName",
    "VirtualBody",
    "allocate_ab_equal_current",
    "copper_conductivity_and_drrr",
    "copper_conductivity_w_m_k",
    "effective_enthalpy_j",
    "effective_heat_capacity_j_per_k",
    "max_2604b_branch_power_w",
    "max_ab_equal_current_power_w",
    "normalize_material",
    "prior_q2_curve_w",
    "specific_enthalpy_j_kg",
    "specific_heat_j_kg_k",
    "temperature_from_enthalpy_j",
    "temperature_from_specific_enthalpy_k",
    "true_q2_curve_w",
    "validate_t_grid_k",
]
