"""Offline C1 observational plateau selection and nominal object balance.

A thermal plateau is a diagnostic on recorded channels, not a physical steady
state certificate. Means and population SDs are time-weighted over the window,
not standard errors or calibration uncertainties. Temperature slope is the
continuous-time least-squares slope of the declared reconstruction (K/min).
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from ._c1_cryodaq_v1 import normalize_aperture_assumption

_EPS_S = 1e-10  # contact_flow measurement-gap tolerance
_ZERO_POWER_NOISE_TOL_W = 5e-4  # 0.5 mW ADC zero-offset floor on OFF / 0 W Keithley 2604B ranges
_HF_MAX_LAG_S = 10.0  # maximum median/75th-pct cadence eligible for HF GM-ripple separation
_HF_HALF_BIN_S = 20.0  # slow-drift block-averaging width for half-window checks
_HF_SUB_BIN_S = 10.0  # short-subwindow block-averaging width (even sample count cancels alternating ripple)
_LOCAL_SLOPE_HALF_Z = 3.0  # half-window block-mean OLS slope SE factor
_LOCAL_SLOPE_SUB_Z = 3.5  # third/quarter-window block-mean OLS slope SE factor
_LOCAL_SLOPE_HALF_CAP_MULT = 2.5  # strict ceiling on half-window slow-drift allowance (never masks 4x slow turns)
_LOCAL_SLOPE_THIRD_CAP_MULT = 4.0  # ceiling on third-window allowance
_LOCAL_SLOPE_QUARTER_CAP_MULT = 6.5  # ceiling on quarter-window allowance
_SHORT_DWELL_MIN_FRAC = 0.5  # report observed constant-power dwells in [0.5*L_min, L_min) as rejected
_GAUSS_X = np.array([0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)])
_GAUSS_W = np.array([5 / 18, 4 / 9, 5 / 18])


@cache
def _oracle():
    path = Path(__file__).resolve().parents[3] / "tools" / "contact_flow" / "analyze.py"
    spec = importlib.util.spec_from_file_location("_cvtl_c1_contact_flow", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def channel_trace(journal, name):
    """Return sorted sample times and values, with bad measurements as NaN."""
    rows = sorted((r for r in journal["records"] if r["channel"] == name), key=lambda r: r["t_s"])
    return (np.asarray([r["t_s"] for r in rows], dtype=float),
            np.asarray([r["value"] if r["quality"] == "good" else np.nan for r in rows], dtype=float))


@dataclass
class _Trace:
    name: str
    t: np.ndarray
    y: np.ndarray
    previous: bool
    point_ok: np.ndarray
    gap: np.ndarray
    fault: str | None
    aperture_limitations: tuple[str, ...] = ()
    max_gap_s: float = math.inf
    strict_gap_limit_s: float = math.inf
    gap_policy_relaxed: bool = False

    @property
    def aperture_limitation(self) -> str | None:
        return self.aperture_limitations[0] if self.aperture_limitations else None

    def cell_values(self, knots, *, ignore_fault=False):
        """One-sided reconstructions of the left and right sides of each cell."""
        if (self.fault and not ignore_fault) or len(self.t) < 2:
            return np.zeros((2, len(knots) - 1)), np.zeros(len(knots) - 1, dtype=bool)
        i = np.clip(np.searchsorted(self.t, knots[:-1], side="right") - 1, 0, len(self.t) - 2)
        ok = (knots[:-1] >= self.t[i]) & (knots[1:] <= self.t[i + 1])
        ok &= self.point_ok[i] & self.point_ok[i + 1] & ~self.gap[i]
        left, right = self.y[i], self.y[i + 1]
        if self.previous:
            return np.array([left, left]), ok
        fraction = (np.array([knots[:-1], knots[1:]]) - self.t[i]) / (self.t[i + 1] - self.t[i])
        return left + fraction * (right - left), ok

    def at(self, t):
        if self.previous:
            return self.y[np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1)]
        return np.interp(t, self.t, self.y)

    def issue_spans(self, a, b):
        """Return actual unbridged raw gap spans, stale previous endpoints, and bad records."""
        if len(self.t) == 0:
            return []
        lo = max(0, int(np.searchsorted(self.t, a, side="right")) - 1)
        hi = min(len(self.t) - 1, int(np.searchsorted(self.t, b, side="left")))
        gaps = []
        if self.previous and a >= self.t[0] and a - self.t[lo] > self.max_gap_s:
            gaps.append({"channel": self.name, "a_s": float(self.t[lo]), "b_s": float(a),
                         "reason": "measurement_gap"})
        gaps += [{"channel": self.name, "a_s": float(self.t[i]), "b_s": float(self.t[i + 1]),
                  "reason": "measurement_gap"} for i in np.flatnonzero(self.gap[lo:hi]) + lo]
        gaps += [{"channel": self.name, "a_s": float(self.t[i]), "b_s": float(self.t[i]),
                  "reason": "bad_quality_or_aperture"}
                 for i in np.flatnonzero(~self.point_ok[lo:hi + 1]) + lo]
        if self.previous and b > self.t[-1] + self.max_gap_s:
            gaps.append({"channel": self.name, "a_s": float(max(a, self.t[-1])), "b_s": float(b),
                         "reason": "measurement_gap"})
        return gaps

    def relaxed_gap_spans(self, a, b):
        """Return intervals inside [a, b] bridged only because gap policy was explicitly relaxed."""
        if not self.gap_policy_relaxed or len(self.t) == 0:
            return []
        lo = max(0, int(np.searchsorted(self.t, a, side="right")) - 1)
        hi = min(len(self.t) - 1, int(np.searchsorted(self.t, b, side="left")))
        bridged: list[dict] = []
        if self.previous and a >= self.t[0]:
            dt_left = float(a - self.t[lo])
            if self.strict_gap_limit_s < dt_left <= self.max_gap_s:
                bridged.append({
                    "rule": "respect_declared_max_gap",
                    "channel": self.name,
                    "a_s": float(self.t[lo]),
                    "b_s": float(a),
                    "gap_s": dt_left,
                    "strict_limit_s": float(self.strict_gap_limit_s),
                    "declared_max_gap_s": float(self.max_gap_s),
                })
        if hi > lo:
            dts = np.diff(self.t[lo:hi + 1])
            mask = (dts > self.strict_gap_limit_s) & (dts <= self.max_gap_s)
            for idx in np.flatnonzero(mask) + lo:
                dt_val = float(self.t[idx + 1] - self.t[idx])
                bridged.append({
                    "rule": "respect_declared_max_gap",
                    "channel": self.name,
                    "a_s": float(self.t[idx]),
                    "b_s": float(self.t[idx + 1]),
                    "gap_s": dt_val,
                    "strict_limit_s": float(self.strict_gap_limit_s),
                    "declared_max_gap_s": float(self.max_gap_s),
                })
        if self.previous and b > self.t[-1]:
            dt_right = float(b - self.t[-1])
            if self.strict_gap_limit_s < dt_right <= self.max_gap_s:
                bridged.append({
                    "rule": "respect_declared_max_gap",
                    "channel": self.name,
                    "a_s": float(max(a, self.t[-1])),
                    "b_s": float(b),
                    "gap_s": dt_right,
                    "strict_limit_s": float(self.strict_gap_limit_s),
                    "declared_max_gap_s": float(self.max_gap_s),
                })
        return bridged


def channel_gap_limit_s(journal, name, times_s, *, respect_declared_max_gap=False):
    """Use recorded cadence only when strict cadence enforcement is requested."""
    limit = journal["channels"][name]["max_gap_s"]
    if respect_declared_max_gap:
        return limit + _EPS_S
    steps = np.diff(times_s)
    if len(steps) >= 5:
        # Catch a missing raw row even when max_gap_s allows several ticks.
        cadence = float(np.median(steps))
        if cadence > 0 and np.count_nonzero(np.abs(steps - cadence) <= 0.1 * cadence) >= 0.8 * len(steps):
            limit = min(limit, 1.5 * cadence)
    return limit + _EPS_S


def _trace(journal, name, unit, rows, *, allow_unvalidated_aperture=False, respect_declared_max_gap=False):
    c = journal["channels"].get(name)
    fault = None
    aperture_notes: list[str] = []
    model = c["aperture_model"] if c else None
    if c is None:
        fault = "missing_channel"
    elif c["unit"] != unit:
        fault = "channel_unit_mismatch"
    elif model not in {"point", "effective_midpoint"}:
        fault = "unknown_aperture"
    elif model == "effective_midpoint":
        cal = journal["snapshot"].get("calibration", {})
        has_assumption = bool(cal.get("aperture_assumption"))
        if not has_assumption:
            if allow_unvalidated_aperture:
                aperture_notes.append(f"unqualified_effective_aperture:{name}")
                if journal["origin"]["kind"] != "test_only":
                    aperture_notes.append(f"finite_aperture_response_and_timing_not_validated:{name}")
            else:
                fault = "unqualified_effective_aperture"
        elif journal["origin"]["kind"] != "test_only":
            if allow_unvalidated_aperture:
                aperture_notes.append(f"finite_aperture_response_and_timing_not_validated:{name}")
            else:
                fault = "finite_aperture_response_and_timing_not_validated"
    t = np.asarray([r["t_s"] for r in rows], dtype=float)
    y = np.asarray([r["value"] if r["quality"] == "good" else np.nan for r in rows], dtype=float)
    good = np.isfinite(y)
    if model == "point":
        good &= np.fromiter((r["aperture_start_s"] == r["t_s"] == r["aperture_end_s"] for r in rows), bool)
    # Strictly decouple aperture validation policy from cadence/gap validation policy:
    # allow_unvalidated_aperture must NEVER relax cadence/gap checks for point or effective_midpoint channels.
    strict_gap = channel_gap_limit_s(journal, name, t, respect_declared_max_gap=False) if c else 0.0
    max_gap = channel_gap_limit_s(
        journal, name, t, respect_declared_max_gap=bool(respect_declared_max_gap)
    ) if c else 0.0
    gap_relaxed = bool(c and respect_declared_max_gap and max_gap > strict_gap + _EPS_S)
    return _Trace(name, t, y, bool(c and c["reconstruction"] == "previous"), good,
                  np.diff(t) > max_gap, fault, tuple(aperture_notes), max_gap, strict_gap, gap_relaxed)


def _forward_jumps(journal) -> list[dict]:
    anom = journal.get("snapshot", {}).get("clock_anomalies")
    if not isinstance(anom, dict):
        return []
    jumps = anom.get("forward_jumps")
    if isinstance(jumps, list):
        return jumps
    sample = anom.get("forward_jumps_sample")
    return sample if isinstance(sample, list) else []


def _overlapping_forward_jumps(jumps: list[dict], a: float, b: float) -> list[dict]:
    return [j for j in jumps if a < float(j["t_to_s"]) - _EPS_S and b > float(j["t_from_s"]) + _EPS_S]


def _window_series(journal, trace, a, b):
    oracle = _oracle()
    if trace.fault:
        raise oracle.NotDetermined(f"{trace.fault}:{trace.name}")
    if not trace.aperture_limitations:
        t, y, previous, _ = oracle.series(journal, trace.name, a, b, math.inf)
    else:
        if len(trace.t) == 0 or a < trace.t[0] or (not trace.previous and b > trace.t[-1]):
            raise oracle.NotDetermined(f"missing_endpoint:{trace.name}")
        lo = max(0, int(np.searchsorted(trace.t, a, side="right")) - 1)
        hi = min(len(trace.t) - 1, int(np.searchsorted(trace.t, b, side="left")))
        if trace.previous and (a - trace.t[lo] > trace.max_gap_s or b > trace.t[-1] + trace.max_gap_s):
            raise oracle.NotDetermined(f"measurement_gap:{trace.name}")
        if not trace.point_ok[lo:hi + 1].all():
            raise oracle.NotDetermined(f"bad_quality_or_aperture:{trace.name}")
        if trace.gap[lo:hi].any():
            raise oracle.NotDetermined(f"measurement_gap:{trace.name}")
        mid = (trace.t > a) & (trace.t < b)
        t = np.concatenate(([a], trace.t[mid], [b]))
        y = np.concatenate(([trace.at(a)], trace.y[mid], [trace.at(b)]))
        previous = "previous" if trace.previous else "linear"
    spans = trace.issue_spans(a, b)
    if spans:
        raise oracle.NotDetermined(f"{spans[0]['reason']}:{trace.name}")
    return _Trace(trace.name, t, y, previous == "previous", np.ones(len(t), dtype=bool),
                  np.zeros(len(t) - 1, dtype=bool), None, trace.aperture_limitations,
                  trace.max_gap_s, trace.strict_gap_limit_s, trace.gap_policy_relaxed)


def _knots(traces, a, b):
    return np.unique(np.concatenate([
        [a, b], *(x.t[np.searchsorted(x.t, a, side="right"):np.searchsorted(x.t, b)] for x in traces)
    ]))


def _power(cells, branches):
    """Total power at Gauss nodes and exact extrema on each reconstruction cell."""
    total = np.zeros_like(cells[branches[0][0]][0])
    c0, c1, c2 = np.zeros((3, len(total)))
    physical = np.ones(len(total), dtype=bool)
    for v_name, i_name, sign in branches:
        v0, v1 = cells[v_name]
        i0, i1 = cells[i_name]
        physical &= (np.minimum(v0 * i0 * sign, v1 * i1 * sign) >= -_ZERO_POWER_NOISE_TOL_W)
        # A polarity reversal inside one cell can make the product negative
        # even when its values at both endpoints are positive.
        d_v, d_i = v1 - v0, (i1 - i0) * sign
        p0, p1, p2 = v0 * i0 * sign, d_v * i0 * sign + v0 * d_i, d_v * d_i
        physical &= _quadratic_extrema(p0, p1, p2)[0] >= -_ZERO_POWER_NOISE_TOL_W
        c0 += p0
        c1 += p1
        c2 += p2
    nodes = c0[:, None] + _GAUSS_X * (c1[:, None] + _GAUSS_X * c2[:, None])
    low, high = _quadratic_extrema(c0, c1, c2)
    return nodes, low, high, physical


def _quadratic_extrema(c0, c1, c2):
    # This is algebra on measured linear/previous U and I, not a window fit.
    x = np.divide(-0.5 * c1, c2, out=np.zeros_like(c2), where=c2 != 0.).clip(0., 1.)
    end, turn = c0 + c1 + c2, c0 + x * (c1 + x * c2)
    return np.minimum(np.minimum(c0, end), turn), np.maximum(np.maximum(c0, end), turn)


class _Ranges:
    """Linear-size dyadic min/max index; batched interval queries, O(log N)."""

    def __init__(self, lo, hi):
        self.levels = [(lo, hi)]
        while len(lo) > 1:
            lo = np.minimum.reduceat(lo, np.arange(0, len(lo), 2), axis=0)
            hi = np.maximum.reduceat(hi, np.arange(0, len(hi), 2), axis=0)
            self.levels.append((lo, hi))

    def spans(self, start, end, end_values):
        left, right = start.copy(), end.copy()
        lo, hi = end_values.copy(), end_values.copy()
        # Power uses [a,b), so put neutral extrema in its last column.
        lo[:, -1], hi[:, -1] = np.inf, -np.inf
        for low, high in self.levels:
            active = left < right
            take_left = active & ((left & 1) != 0)
            take_right = active & ((right & 1) != 0)
            for mask, indexes in ((take_left, left), (take_right, right - 1)):
                lo[mask] = np.minimum(lo[mask], low[indexes[mask]])
                hi[mask] = np.maximum(hi[mask], high[indexes[mask]])
            left = (left + 1) // 2
            right //= 2
            if not np.any(left < right):
                break
        return hi - lo


def _hf_noise_scale(trace: _Trace, a: float, b: float, *, target_bin_s: float = _HF_SUB_BIN_S) -> tuple[float, float]:
    """Estimate residual slow-band noise scale (K) and block width (s) after HF ripple averaging.

    Averages the continuous-time trace into contiguous equal blocks spanning an even number of
    median cadence steps (annihilating alternating +/- HF ripple and linear drift), then measures
    robust linear-annihilating second-difference residuals across blocks. Rejects coarse or
    sparse-pair sampling (> 10 s cadence or 75th-percentile step).
    """
    lo = int(np.searchsorted(trace.t, a - _EPS_S, side="left"))
    hi = int(np.searchsorted(trace.t, b + _EPS_S, side="right"))
    t = trace.t[lo:hi]
    y = trace.y[lo:hi]
    mask = trace.point_ok[lo:hi] & np.isfinite(y)
    t, y = t[mask], y[mask]
    if len(y) < 8:
        return 0.0, 0.0
    dts = np.diff(t)
    dt_med = float(np.median(dts))
    if dt_med <= 0.0 or dt_med > _HF_MAX_LAG_S + _EPS_S:
        return 0.0, 0.0
    if float(np.quantile(dts, 0.75)) > _HF_MAX_LAG_S + _EPS_S:
        return 0.0, 0.0
    k_samp = max(2, round(target_bin_s / dt_med))
    if k_samp % 2 == 1:
        k_samp += 1
    block_dt = k_samp * dt_med
    n_bins = int((b - a + _EPS_S) // block_dt)
    if n_bins < 5:
        return 0.0, 0.0
    edges = np.linspace(a, a + n_bins * block_dt, n_bins + 1)
    inner = t[(t > edges[0] + _EPS_S) & (t < edges[-1] - _EPS_S)]
    k_all = np.unique(np.concatenate([edges, inner]))
    if trace.previous:
        idx_p = np.clip(np.searchsorted(t, k_all[:-1], side="right") - 1, 0, len(t) - 1)
        seg_int = y[idx_p] * np.diff(k_all)
    else:
        vals = np.interp(k_all, t, y)
        seg_int = 0.5 * (vals[:-1] + vals[1:]) * np.diff(k_all)
    cum = np.concatenate(([0.0], np.cumsum(seg_int)))
    edge_idx = np.searchsorted(k_all, edges)
    means = np.diff(cum[edge_idx]) / np.diff(edges)
    z = (means[1:-1] - 0.5 * (means[:-2] + means[2:])) / math.sqrt(1.5)
    mad = float(np.median(np.abs(z))) / 0.67448975
    rms = float(np.sqrt(np.mean(z * z)))
    sig = min(rms, 1.5 * mad)
    return (sig, block_dt) if sig > 0.0 else (0.0, 0.0)


def _local_slope_tolerance(
    limit: float,
    sigma_hf: float,
    block_dt: float,
    sub_duration_s: float,
    *,
    parent_duration_s: float | None = None,
) -> float:
    """Bounded noise-adjusted local sub-window slope threshold (K/min).

    Never relaxes the full-window OLS slope gate and caps sub-window relaxation strictly
    so genuine slow drift reversals (e.g., +/-0.020 K/min vs 0.005 K/min limit) are
    always rejected even in the presence of large +/-75 mK GM cryohead ripple.
    """
    if sigma_hf <= 0.0 or block_dt <= 0.0 or sub_duration_s <= _EPS_S or limit <= 0.0:
        return limit
    frac = 0.5 if parent_duration_s is None or parent_duration_s <= _EPS_S else (sub_duration_s / parent_duration_s)
    if frac >= 0.45:
        z_mult, cap_mult = _LOCAL_SLOPE_HALF_Z, _LOCAL_SLOPE_HALF_CAP_MULT
    elif frac >= 0.30:
        z_mult, cap_mult = _LOCAL_SLOPE_SUB_Z, _LOCAL_SLOPE_THIRD_CAP_MULT
    else:
        z_mult, cap_mult = _LOCAL_SLOPE_SUB_Z, _LOCAL_SLOPE_QUARTER_CAP_MULT
    se_k_min = 60.0 * sigma_hf * math.sqrt(12.0 * block_dt) / (sub_duration_s ** 1.5)
    return min(limit + z_mult * se_k_min, cap_mult * limit)


def _auto_windows(traces, temp, branches, start, end, duration, slope_limits, range_limits, *, forward_jumps=()):
    if end - start + _EPS_S < duration:
        return []
    slope_limits = np.asarray(slope_limits, dtype=float)
    range_limits = np.asarray(range_limits, dtype=float)
    k = _knots(traces.values(), start, end)
    if forward_jumps:
        extra = [v for j in forward_jumps for v in (float(j["t_from_s"]), float(j["t_to_s"]))
                 if start < v < end]
        if extra:
            k = np.unique(np.concatenate([k, extra]))
    cells, good = {}, np.ones(len(k) - 1, dtype=bool)
    for n, trace in traces.items():
        cells[n], cell_ok = trace.cell_values(k)
        good &= cell_ok
    power, plow, phigh, physical = _power(cells, branches)
    good &= physical
    for j in forward_jumps:
        jf, jt = float(j["t_from_s"]), float(j["t_to_s"])
        good &= ~((k[:-1] < jt - _EPS_S) & (k[1:] > jf + _EPS_S))
    # Work in contiguous channels' joint support. No sums bridge a bad row/gap/clock jump.
    edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
    answer = []
    for lo, hi in edges.reshape(-1, 2):
        t = k[lo:hi + 1] - k[lo]
        if t[-1] + _EPS_S < duration:
            continue
        dt = np.diff(t)
        ends = np.searchsorted(t, t + duration - _EPS_S)
        starts = np.flatnonzero((ends < len(t)) & (ends > np.arange(len(t))))
        y = np.array([cells[n][:, lo:hi] for n in temp]).transpose(2, 0, 1)
        right_values = np.column_stack([traces[n].at(k[lo:hi + 1]) for n in temp])
        ranges = _Ranges(np.column_stack([y.min(axis=2), plow[lo:hi]]),
                         np.column_stack([y.max(axis=2), phigh[lo:hi]]))
        y -= y[0, :, 0].copy()[None, :, None]
        temp_integral = y.mean(axis=2) * dt[:, None]
        temp_first = ((t[:-1] + dt / 2)[:, None] * temp_integral
                      + (y[:, :, 1] - y[:, :, 0]) * dt[:, None] ** 2 / 12)
        moments = np.cumsum(np.vstack([np.zeros((1, 2 * len(temp) + 1)),
            np.column_stack([temp_integral, temp_first, (power[lo:hi] @ _GAUSS_W) * dt])]), axis=0)
        hf_cache: dict[tuple[int, int, int, float], tuple[float, float]] = {}

        def _get_hf(ch_idx: int, pa: int, pb: int, target_bin_s: float, lo=lo, k=k, hf_cache=hf_cache):
            key = (ch_idx, pa, pb, target_bin_s)
            val = hf_cache.get(key)
            if val is None:
                val = _hf_noise_scale(
                    traces[temp[ch_idx]], float(k[lo + pa]), float(k[lo + pb]), target_bin_s=target_bin_s
                )
                hf_cache[key] = val
            return val

        def _sub_slopes_ok(idx_a, idx_b, parent_a, parent_b, t=t, moments=moments):
            dt_sub = t[idx_b] - t[idx_a]
            ok = np.ones(len(idx_a), dtype=bool)
            pos = dt_sub > _EPS_S
            if np.any(pos):
                pos_idx = np.flatnonzero(pos)
                w_sub = dt_sub[pos, None]
                s_sub = moments[idx_b[pos]] - moments[idx_a[pos]]
                mt_sub = (t[idx_b[pos]] + t[idx_a[pos]])[:, None] / 2
                sl_sub = (s_sub[:, len(temp):-1] - mt_sub * s_sub[:, :len(temp)]) * 720 / w_sub**3
                strict = np.abs(sl_sub) <= slope_limits[None, :] + 1e-10
                row_ok = strict.all(axis=1)
                if not np.all(row_ok):
                    for rel_i in np.flatnonzero(~row_ok):
                        pa, pb = int(parent_a[pos_idx[rel_i]]), int(parent_b[pos_idx[rel_i]])
                        parent_w = float(t[pb] - t[pa])
                        sub_w = float(dt_sub[pos_idx[rel_i]])
                        bin_s = _HF_HALF_BIN_S if sub_w >= 0.45 * parent_w else _HF_SUB_BIN_S
                        passed = True
                        for ch_i in np.flatnonzero(~strict[rel_i]):
                            sig, blk_dt = _get_hf(int(ch_i), pa, pb, bin_s)
                            tol = _local_slope_tolerance(
                                float(slope_limits[ch_i]), sig, blk_dt, sub_w, parent_duration_s=parent_w
                            )
                            if abs(float(sl_sub[rel_i, ch_i])) > tol + 1e-10:
                                passed = False
                                break
                        row_ok[rel_i] = passed
                ok[pos] = row_ok
            return ok

        def passes(a, b, t=t, moments=moments, ranges=ranges, right_values=right_values):
            width = (t[b] - t[a])[:, None]
            sums = moments[b] - moments[a]
            mean_t = (t[b] + t[a])[:, None] / 2
            slopes = (sums[:, len(temp):-1] - mean_t * sums[:, :len(temp)]) * 720 / width**3
            spans = ranges.spans(a, b, np.column_stack([right_values[b], np.zeros(len(b))]))
            ok = ((np.abs(slopes) <= slope_limits[None, :] + 1e-10).all(axis=1)
                  & (spans[:, :-1] <= range_limits[None, :] + 1e-12).all(axis=1)
                  & (spans[:, -1] <= np.maximum(0.02 * sums[:, -1] / width[:, 0], 0.01) + 1e-12))
            if np.any(ok):
                idx = np.flatnonzero(ok)
                aa, bb = a[idx], b[idx]
                w0 = t[bb] - t[aa]
                mid = np.clip(np.searchsorted(t, t[aa] + 0.5 * w0), aa, bb)
                q1 = np.clip(np.searchsorted(t, t[aa] + 0.25 * w0), aa, bb)
                q3 = np.clip(np.searchsorted(t, t[aa] + 0.75 * w0), aa, bb)
                sub_ok = (
                    _sub_slopes_ok(aa, mid, aa, bb)
                    & _sub_slopes_ok(mid, bb, aa, bb)
                    & _sub_slopes_ok(q1, q3, aa, bb)
                )
                ok[idx] = sub_ok
                long_w = ok & (t[b] - t[a] >= 180.0 - _EPS_S)
                if np.any(long_w):
                    la, lb = a[long_w], b[long_w]
                    lw = t[lb] - t[la]
                    p1 = np.clip(np.searchsorted(t, t[la] + lw / 3.0), la, lb)
                    p2 = np.clip(np.searchsorted(t, t[la] + 2.0 * lw / 3.0), la, lb)
                    ok[long_w] &= (
                        _sub_slopes_ok(la, p1, la, lb)
                        & _sub_slopes_ok(p1, p2, la, lb)
                        & _sub_slopes_ok(p2, lb, la, lb)
                    )
                q_w = ok & (t[b] - t[a] >= 240.0 - _EPS_S)
                if np.any(q_w):
                    qa, qb = a[q_w], b[q_w]
                    qw = t[qb] - t[qa]
                    q1_ = np.clip(np.searchsorted(t, t[qa] + 0.25 * qw), qa, qb)
                    q2_ = np.clip(np.searchsorted(t, t[qa] + 0.50 * qw), qa, qb)
                    q3_ = np.clip(np.searchsorted(t, t[qa] + 0.75 * qw), qa, qb)
                    ok[q_w] &= (
                        _sub_slopes_ok(qa, q1_, qa, qb)
                        & _sub_slopes_ok(q1_, q2_, qa, qb)
                        & _sub_slopes_ok(q2_, q3_, qa, qb)
                        & _sub_slopes_ok(q3_, qb, qa, qb)
                    )
            return ok

        valid = passes(starts, ends[starts])
        candidates = starts[valid]
        # Consecutive passing seeds can extend each other. Never merge across
        # a failed minimum-duration seed, and retest every aggregate interval.
        next_bad = np.minimum.accumulate(np.r_[np.where(valid, len(valid), np.arange(len(valid))),
                                               len(valid)][::-1])[::-1]
        cursor = 0
        while (pos := np.searchsorted(candidates, cursor)) < len(candidates):
            a = candidates[pos]
            b, top = ends[a], ends[next_bad[a] - 1]
            if top > b:
                left, right = b + 1, top
                while left <= right:
                    mid = (left + right) // 2
                    if passes(np.array([a]), np.array([mid]))[0]:
                        b, left = mid, mid + 1
                    else:
                        right = mid - 1
            answer.append((float(k[lo + a]), float(k[lo + b])))
            cursor = b
    return answer


def _temp_stats(trace, a, b, *, include_local_slope=True):
    k = _knots([trace], a, b)
    (left, right), _ = trace.cell_values(k)
    dt = np.diff(k)
    duration = b - a
    center = (k[:-1] - a) + dt / 2 - duration / 2
    # Center temperature before the dot product; exactly flat traces give zero.
    midpoint = (left - left[0] + right - left[0]) / 2
    mean_centered = float(dt @ midpoint / duration)
    variance = dt @ ((midpoint - mean_centered)**2 + (right - left)**2 / 12) / duration
    slope = (dt @ (center * midpoint + dt * (right - left) / 12)) * 720 / duration**3
    low = float(min(left.min(), right.min(), trace.at(b)))
    high = float(max(left.max(), right.max(), trace.at(b)))
    out = {"mean_K": float(left[0] + mean_centered), "std_K": math.sqrt(variance),
           "slope_K_min": float(slope), "span_K": high - low, "min_K": low, "max_K": high}
    if include_local_slope:
        sub_bounds = [
            (a, a + 0.5 * duration),
            (a + 0.25 * duration, a + 0.75 * duration),
            (a + 0.5 * duration, b),
        ]
        if duration >= 180.0 - _EPS_S:
            sub_bounds.extend([
                (a, a + duration / 3.0),
                (a + duration / 3.0, a + 2.0 * duration / 3.0),
                (a + 2.0 * duration / 3.0, b),
            ])
        max_local = abs(float(slope))
        for sa, sb in sub_bounds:
            if sb - sa > _EPS_S:
                sub_s = _temp_stats(trace, sa, sb, include_local_slope=False)["slope_K_min"]
                max_local = max(max_local, abs(sub_s))
        out["max_local_slope_K_min"] = max_local
    return out


def _local_sub_bounds(a: float, b: float, *, include_quarters: bool = False) -> list[tuple[float, float]]:
    duration = b - a
    bounds = [
        (a, a + 0.5 * duration),
        (a + 0.25 * duration, a + 0.75 * duration),
        (a + 0.5 * duration, b),
    ]
    if duration >= 180.0 - _EPS_S:
        bounds.extend([
            (a, a + duration / 3.0),
            (a + duration / 3.0, a + 2.0 * duration / 3.0),
            (a + 2.0 * duration / 3.0, b),
        ])
    if include_quarters and duration >= 240.0 - _EPS_S:
        bounds.extend([
            (a, a + 0.25 * duration),
            (a + 0.25 * duration, a + 0.50 * duration),
            (a + 0.50 * duration, a + 0.75 * duration),
            (a + 0.75 * duration, b),
        ])
    return bounds


def _local_slope_exceeds(trace: _Trace, a: float, b: float, limit: float,
                         *, sigma_hf: float = 0.0, dt_med: float = 0.0,
                         sigma_half: float | None = None, dt_half: float | None = None,
                         parent_duration_s: float | None = None,
                         include_self: bool = False, include_quarters: bool = False) -> bool:
    """Return True if any sub-window slope exceeds the bounded noise-adjusted local slope tolerance."""
    parent_dur = (b - a) if parent_duration_s is None else parent_duration_s
    bounds = _local_sub_bounds(a, b, include_quarters=include_quarters)
    if include_self:
        bounds = [(a, b), *bounds]
    for sa, sb in bounds:
        sub_dur = sb - sa
        if sub_dur <= _EPS_S:
            continue
        sub_s = abs(_temp_stats(trace, sa, sb, include_local_slope=False)["slope_K_min"])
        use_half = sub_dur >= 0.45 * parent_dur and sigma_half is not None and dt_half is not None
        sig = sigma_half if use_half else sigma_hf
        blk = dt_half if use_half else dt_med
        tol = _local_slope_tolerance(limit, sig, blk, sub_dur, parent_duration_s=parent_dur)
        if sub_s > tol + 1e-10:
            return True
    return False


def _local_slope_satisfied_s(trace, a, b, limit, *, raw_trace=None):
    """Longest contiguous span of equal sub-windows inside [a, b] meeting local slope gate."""
    duration = b - a
    n_seg = 4 if duration >= 240.0 - _EPS_S else 2
    seg_len = duration / n_seg
    src = raw_trace if raw_trace is not None else trace
    sigma_sub, dt_sub = _hf_noise_scale(src, a, b, target_bin_s=_HF_SUB_BIN_S)
    sigma_half, dt_half = _hf_noise_scale(src, a, b, target_bin_s=_HF_HALF_BIN_S)
    best = cur = 0.0
    for idx in range(n_seg):
        sa = a + idx * seg_len
        sb = b if idx == n_seg - 1 else a + (idx + 1) * seg_len
        if not _local_slope_exceeds(
            trace, sa, sb, limit,
            sigma_hf=sigma_sub, dt_med=dt_sub,
            sigma_half=sigma_half, dt_half=dt_half,
            parent_duration_s=duration, include_self=True,
        ):
            cur += sb - sa
            best = max(best, cur)
        else:
            cur = 0.0
    return best


def _power_dwell_segments(traces, branches, start, end, min_duration_s):
    """Find maximal constant-power dwell segments [a, b] of length >= min_duration_s.

    Uses a fault-ignoring view of recorded electrical channels so operators still see
    rejected shelf candidates when aperture validation or thermal gates fail.
    """
    if end - start + _EPS_S < min_duration_s:
        return []
    elec_names = list(dict.fromkeys(n for v, i, _ in branches for n in (v, i)))
    elec_traces = [traces[n] for n in elec_names if n in traces]
    if len(elec_traces) != len(elec_names):
        return []
    k = _knots(elec_traces, start, end)
    if len(k) < 2:
        return []
    cells, good = {}, np.ones(len(k) - 1, dtype=bool)
    for n in elec_names:
        cells[n], cell_ok = traces[n].cell_values(k, ignore_fault=True)
        good &= cell_ok
    power, plow, phigh, physical = _power(cells, branches)
    good &= physical
    p_cell_mean = power @ _GAUSS_W
    dt = np.diff(k)
    edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
    segments: list[tuple[float, float, float]] = []
    for lo, hi in edges.reshape(-1, 2):
        run_start = lo
        run_lo = float(plow[lo])
        run_hi = float(phigh[lo])
        run_energy = float(p_cell_mean[lo] * dt[lo])
        run_dt = float(dt[lo])
        for idx in range(lo + 1, hi):
            cand_lo = min(run_lo, float(plow[idx]))
            cand_hi = max(run_hi, float(phigh[idx]))
            cand_energy = run_energy + float(p_cell_mean[idx] * dt[idx])
            cand_dt = run_dt + float(dt[idx])
            cand_mean = cand_energy / cand_dt
            if cand_hi - cand_lo <= max(0.02 * cand_mean, 0.01) + 1e-12:
                run_lo, run_hi, run_energy, run_dt = cand_lo, cand_hi, cand_energy, cand_dt
            else:
                if run_dt + _EPS_S >= min_duration_s:
                    segments.append((float(k[run_start]), float(k[idx]), run_energy / run_dt))
                run_start = idx
                run_lo = float(plow[idx])
                run_hi = float(phigh[idx])
                run_energy = float(p_cell_mean[idx] * dt[idx])
                run_dt = float(dt[idx])
        if run_dt + _EPS_S >= min_duration_s:
            segments.append((float(k[run_start]), float(k[hi]), run_energy / run_dt))
    return segments


def _pick_rejected_shelf_window(t2_trace: _Trace | None, seg_a: float, seg_b: float, min_duration_s: float,
                                seg_power_w: float, slope_limit_k_min: float, t2_span_cap: float):
    """Select the quietest min_duration_s sub-window of a failed power dwell, skipping cooldown sweeps."""
    tail = (max(seg_a, seg_b - min_duration_s), seg_b)
    if t2_trace is None or len(t2_trace.t) < 2:
        return tail
    lo = int(np.searchsorted(t2_trace.t, seg_a - _EPS_S, side="left"))
    hi = int(np.searchsorted(t2_trace.t, seg_b + _EPS_S, side="right"))
    t = t2_trace.t[lo:hi]
    y = t2_trace.y[lo:hi]
    ok = t2_trace.point_ok[lo:hi] & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < 2:
        return tail
    step = max(min_duration_s / 10.0, float(np.median(np.diff(t))) if len(t) > 1 else min_duration_s)
    starts = list(np.arange(seg_a, seg_b - min_duration_s + _EPS_S, step))
    if not starts or abs(starts[-1] - (seg_b - min_duration_s)) > 1e-6:
        starts.append(max(seg_a, seg_b - min_duration_s))
    best_bound = tail
    best_span = math.inf
    best_slope = math.inf
    for sa in starts:
        sb = min(seg_b, sa + min_duration_s)
        if sb - sa + _EPS_S < min_duration_s:
            continue
        i0 = int(np.searchsorted(t, sa, side="left"))
        i1 = int(np.searchsorted(t, sb, side="right"))
        if i1 - i0 < 2:
            continue
        tw, yw = t[i0:i1], y[i0:i1]
        span = float(yw.max() - yw.min())
        tc = tw - float(tw.mean())
        denom = float(tc @ tc)
        slope = abs(float((tc @ (yw - float(yw.mean()))) / denom) * 60.0) if denom > 0.0 else 0.0
        # Prefer smaller span; break ties in favor of the later (more settled) tail window.
        if span <= best_span + 1e-12:
            best_span, best_slope, best_bound = span, slope, (float(sa), float(sb))
    if (
        seg_power_w <= 0.01
        and best_span < math.inf
        and best_span > max(5.0, 10.0 * t2_span_cap)
        and best_slope > max(0.5, 10.0 * slope_limit_k_min)
    ):
        return None
    return best_bound


def _is_zero_power_cooldown_sweep(t2_trace: _Trace | None, sa: float, sb: float,
                                  seg_power_w: float, slope_limit_k_min: float, t2_span_cap: float) -> bool:
    """Return True when a zero-power segment is a steep cooldown sweep rather than a shelf candidate."""
    if seg_power_w > 0.01 or t2_trace is None or len(t2_trace.t) < 2:
        return False
    lo = int(np.searchsorted(t2_trace.t, sa - _EPS_S, side="left"))
    hi = int(np.searchsorted(t2_trace.t, sb + _EPS_S, side="right"))
    t = t2_trace.t[lo:hi]
    y = t2_trace.y[lo:hi]
    ok = t2_trace.point_ok[lo:hi] & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < 2:
        return False
    span = float(y.max() - y.min())
    tc = t - float(t.mean())
    denom = float(tc @ tc)
    slope = abs(float((tc @ (y - float(y.mean()))) / denom) * 60.0) if denom > 0.0 else 0.0
    return span > max(5.0, 10.0 * t2_span_cap) and slope > max(0.5, 10.0 * slope_limit_k_min)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Return finite Pearson correlation in [-1, 1], or None when variance is zero or < 2 points."""
    if x.size < 2 or y.size < 2:
        return None
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx <= 1e-15 or ny <= 1e-15:
        return None
    val = float((xc @ yc) / (nx * ny))
    return max(-1.0, min(1.0, val))


def _t2_regime_tags(
    t2_k: float | np.ndarray | None,
    *,
    excess_cooling_t2_max_k: float = 5.0,
    hocu2_t2_min_k: float = 6.0,
    hocu2_t2_max_k: float = 8.5,
) -> list[str] | None:
    """Return exploratory, non-gating regime tags for T2 values in low-T GM bands, or None if not estimated.

    Strictly exploratory informational markers — never used as acceptance/rejection gates:
    - ``excess_cooling_lt_5K``: ``T2 < 5.0 K`` (inspired by Wei et al. 2025, where 4.8 K is
      the local regenerator heat-extraction temperature rather than a universal T2 sensor gate).
    - ``hocu2_inversion_6_to_8p5K``: ``6.0 <= T2 <= 8.5 K`` (inspired by Snodgrass et al. 2022
      on pulse-tube regenerators, where asymmetry onset near ~8 K depends on material, warm-end
      temperature, and mass flow).
    """
    if t2_k is None:
        return None
    arr = np.asarray(t2_k, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    tags: list[str] = []
    if bool(np.any(finite < excess_cooling_t2_max_k)):
        tags.append("excess_cooling_lt_5K")
    if bool(np.any((finite >= hocu2_t2_min_k) & (finite <= hocu2_t2_max_k))):
        tags.append("hocu2_inversion_6_to_8p5K")
    return tags


_PLAMBECK_SCOPE_NOTE = (
    "Exploratory non-gating diagnostic inspired by Plambeck, Thatte & Sykes (1992), BIMA Memo 28 "
    "Fig. 10 (3rd/2nd stages at 15 s cadence); +/-0.05 K on T1/T2 is unverified as a causal fault gate."
)


def _not_estimated_anticorrelation(
    *,
    reason: str,
    t2_k: np.ndarray | None = None,
    t2_mean_k: float | None = None,
    n_samples: int = 0,
    excess_cooling_t2_max_k: float = 5.0,
    hocu2_t2_min_k: float = 6.0,
    hocu2_t2_max_k: float = 8.5,
) -> dict:
    """Build a canonical non-estimated stage-anticorrelation diagnostic record."""
    if t2_mean_k is None and t2_k is not None:
        finite = np.asarray(t2_k, dtype=float)
        finite = finite[np.isfinite(finite)]
        t2_mean_k = float(np.mean(finite)) if finite.size else None
    return {
        "schema_version": 2,
        "n_samples": int(n_samples),
        "status": "not_estimated",
        "not_estimated_reason": reason,
        "outcome": "not_estimated",
        "diagnostic_role": "non_admission_diagnostic_tag_only",
        "gating": False,
        "detector_basis": "sustained_physical_time_anticorrelation",
        "plambeck_scope": _PLAMBECK_SCOPE_NOTE,
        "window_s": None,
        "slow_block_samples": None,
        "corr_t1_t2": None,
        "corr_dt1_dt2": None,
        "corr_t1_t2_slow": None,
        "corr_dt1_dt2_slow": None,
        "anticorrelation_detected": None,
        "anticorrelation_event_count": None,
        "anticorrelation_events": None,
        "anticorrelation_tag": "not_estimated",
        "t2_mean_K": t2_mean_k,
        "regime_tags_exploratory": True,
        "regime_tags_gating": False,
        "regime_tags_scope": "non_admission_diagnostic_tag_only",
        "regime_tags": _t2_regime_tags(
            t2_k,
            excess_cooling_t2_max_k=excess_cooling_t2_max_k,
            hocu2_t2_min_k=hocu2_t2_min_k,
            hocu2_t2_max_k=hocu2_t2_max_k,
        ),
        "mean_regime_tags": _t2_regime_tags(
            t2_mean_k,
            excess_cooling_t2_max_k=excess_cooling_t2_max_k,
            hocu2_t2_min_k=hocu2_t2_min_k,
            hocu2_t2_max_k=hocu2_t2_max_k,
        ),
    }


def _coalesce_duplicate_times(
    times_s: np.ndarray, t1_k: np.ndarray, t2_k: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort by time and average any exact duplicate timestamps so step dt > 0 strictly."""
    if times_s.size < 2:
        return times_s, t1_k, t2_k
    if np.any(np.diff(times_s) < 0.0):
        order = np.argsort(times_s, kind="mergesort")
        times_s = times_s[order]
        t1_k = t1_k[order]
        t2_k = t2_k[order]
    if not np.any(np.diff(times_s) <= 0.0):
        return times_s, t1_k, t2_k
    uniq_t, inv = np.unique(times_s, return_inverse=True)
    counts = np.bincount(inv).astype(float)
    t1_avg = np.bincount(inv, weights=t1_k) / counts
    t2_avg = np.bincount(inv, weights=t2_k) / counts
    return uniq_t, t1_avg, t2_avg


def _coalesce_single_series(times_s: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort a single channel trace by timestamp and average exact duplicates."""
    if times_s.size < 2:
        return times_s, vals
    if np.any(np.diff(times_s) < 0.0):
        order = np.argsort(times_s, kind="mergesort")
        times_s = times_s[order]
        vals = vals[order]
    if not np.any(np.diff(times_s) <= 0.0):
        return times_s, vals
    uniq_t, inv = np.unique(times_s, return_inverse=True)
    counts = np.bincount(inv).astype(float)
    return uniq_t, np.bincount(inv, weights=vals) / counts


def _pair_synchronous_t1_t2(
    t1_times: np.ndarray,
    t1_vals: np.ndarray,
    t2_times: np.ndarray,
    t2_vals: np.ndarray,
    *,
    sync_tol_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Pair synchronous T1 and T2 samples within strict cadence and timestamp skew bounds."""
    if t1_times.size < 4 or t2_times.size < 4:
        return None
    dt1 = np.diff(t1_times)
    dt2 = np.diff(t2_times)
    dt1_med = float(np.median(dt1))
    dt2_med = float(np.median(dt2))
    if dt1_med <= 0.0 or dt2_med <= 0.0:
        return None
    if max(dt1_med, dt2_med) / min(dt1_med, dt2_med) > 1.25:
        return None
    eff_tol = min(float(sync_tol_s), 0.15 * min(dt1_med, dt2_med))
    a_ov = max(float(t1_times[0]), float(t2_times[0])) - eff_tol
    b_ov = min(float(t1_times[-1]), float(t2_times[-1])) + eff_tol
    m1 = (t1_times >= a_ov) & (t1_times <= b_ov)
    m2 = (t2_times >= a_ov) & (t2_times <= b_ov)
    t1_ov, y1_ov = t1_times[m1], t1_vals[m1]
    t2_ov, y2_ov = t2_times[m2], t2_vals[m2]
    if t1_ov.size < 4 or t2_ov.size < 4 or t1_ov.size != t2_ov.size:
        return None
    if not np.all(np.abs(t1_ov - t2_ov) <= eff_tol + 1e-12):
        return None
    return 0.5 * (t1_ov + t2_ov), y1_ov, y2_ov


def _trap_mean(t: np.ndarray, y: np.ndarray, a: float, b: float) -> float:
    """Exact time-weighted mean of piecewise-linear interpolant of (t, y) on [a, b]."""
    if b <= a + 1e-12:
        return float(np.interp(a, t, y))
    inner = t[(t > a + 1e-12) & (t < b - 1e-12)]
    ks = np.concatenate(([a], inner, [b]))
    ys = np.interp(ks, t, y)
    return float(np.sum(0.5 * (ys[:-1] + ys[1:]) * np.diff(ks)) / (b - a))


def _time_weighted_median(t: np.ndarray, y: np.ndarray, a: float, b: float) -> float:
    """Time-weighted median of piecewise-linear segment midpoints on [a, b]."""
    if b <= a + 1e-12:
        return float(np.interp(a, t, y))
    inner = t[(t > a + 1e-12) & (t < b - 1e-12)]
    ks = np.concatenate(([a], inner, [b]))
    ys = np.interp(ks, t, y)
    mids = 0.5 * (ys[:-1] + ys[1:])
    ws = np.diff(ks)
    total_w = float(np.sum(ws))
    if total_w <= 0.0:
        return float(np.median(ys))
    order = np.argsort(mids, kind="mergesort")
    mids_s = mids[order]
    cw = np.cumsum(ws[order]) / total_w
    idx = min(int(np.searchsorted(cw, 0.5, side="left")), len(mids_s) - 1)
    return float(mids_s[idx])


def _physical_window_width_s(times_s: np.ndarray) -> float:
    """Choose physical pre/post persistence window width [s] covering multiple ripple cycles."""
    dur = float(times_s[-1] - times_s[0])
    if dur >= 16.0:
        return min(60.0, 0.25 * dur)
    return max(2.0, 0.20 * dur)


def _contiguous_runs(n: int, step_ok: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive [lo, hi] index ranges where every interior step satisfies step_ok."""
    if n <= 0:
        return []
    if n == 1:
        return [(0, 0)]
    runs: list[tuple[int, int]] = []
    start = 0
    for idx, ok in enumerate(step_ok):
        if not bool(ok):
            runs.append((start, idx))
            start = idx + 1
    runs.append((start, n - 1))
    return runs


def diagnose_stage_anticorrelation(
    t1_k: np.ndarray | list[float],
    t2_k: np.ndarray | list[float],
    times_s: np.ndarray | list[float] | None = None,
    *,
    t1_times_s: np.ndarray | list[float] | None = None,
    t2_times_s: np.ndarray | list[float] | None = None,
    sync_tol_s: float = 0.15,
    dt2_threshold_k: float = 0.05,
    dt1_threshold_k: float = -0.05,
    excess_cooling_t2_max_k: float = 5.0,
    hocu2_t2_min_k: float = 6.0,
    hocu2_t2_max_k: float = 8.5,
    max_gap_s: float | None = None,
) -> dict:
    """Diagnose sustained Stage-1/Stage-2 anticorrelation and exploratory low-T GM regime tags.

    Motivated by Plambeck, Thatte & Sykes (1992), BIMA Memo 28, Fig. 10 (3rd/2nd stages, 15 s
    cadence: "Often the 2nd stage temperature decreases at the moment the 3rd stage temperature
    increases"), and Plambeck (1994) distinguishing ~0.3 K GM cyclic ripple from sustained drifts.
    This diagnostic is strictly exploratory and non-gating; +/-0.05 K on T1/T2 is NOT verified
    as a causal fault or seal-leak attribution.

    Requires synchronous T1/T2 timestamps (when separate timestamps are supplied) and continuous
    gap-free physical-seconds coverage across the entire pre/event/post evaluation window. Uses
    time-weighted trapezoidal means, time-weighted medians, and sub-window persistence checks
    to reject 1 Hz GM ripple with arbitrary initial phase and sampling jitter.
    Uses ``None`` (never ``NaN``) for undefined/not-estimated values so JSON/CSV stay strict.
    """
    if max_gap_s is not None:
        max_gap_val = float(max_gap_s)
        if not math.isfinite(max_gap_val) or max_gap_val <= 0.0:
            raise ValueError("max_gap_s must be finite and strictly positive")
    else:
        max_gap_val = None
    if not math.isfinite(float(sync_tol_s)) or float(sync_tol_s) <= 0.0:
        raise ValueError("sync_tol_s must be finite and strictly positive")

    t1_arr = np.asarray(t1_k, dtype=float)
    t2_arr = np.asarray(t2_k, dtype=float)
    if t1_arr.ndim != 1 or t2_arr.ndim != 1:
        raise ValueError("t1_k and t2_k must be 1D arrays")

    has_sep_times = t1_times_s is not None or t2_times_s is not None
    raw_valid_mask: np.ndarray | None = None
    if has_sep_times:
        t1_t_in = np.asarray(times_s if t1_times_s is None else t1_times_s, dtype=float) if (t1_times_s is not None or times_s is not None) else None
        t2_t_in = np.asarray(times_s if t2_times_s is None else t2_times_s, dtype=float) if (t2_times_s is not None or times_s is not None) else None
        if t1_t_in is None or t2_t_in is None:
            raise ValueError("both t1_times_s and t2_times_s (or times_s) are required when using separate timestamps")
        if t1_t_in.ndim != 1 or t1_t_in.shape != t1_arr.shape:
            raise ValueError("t1_times_s must be a 1D array matching t1_k shape")
        if t2_t_in.ndim != 1 or t2_t_in.shape != t2_arr.shape:
            raise ValueError("t2_times_s must be a 1D array matching t2_k shape")
        m1 = np.isfinite(t1_arr) & np.isfinite(t1_t_in)
        m2 = np.isfinite(t2_arr) & np.isfinite(t2_t_in)
        t1_c, y1_c = _coalesce_single_series(t1_t_in[m1], t1_arr[m1])
        t2_c, y2_c = _coalesce_single_series(t2_t_in[m2], t2_arr[m2])
        paired = _pair_synchronous_t1_t2(t1_c, y1_c, t2_c, y2_c, sync_tol_s=float(sync_tol_s))
        if paired is None:
            return _not_estimated_anticorrelation(
                reason="asynchronous_t1_t2_cadence",
                t2_k=y2_c,
                n_samples=min(int(t1_c.size), int(t2_c.size)),
                excess_cooling_t2_max_k=excess_cooling_t2_max_k,
                hocu2_t2_min_k=hocu2_t2_min_k,
                hocu2_t2_max_k=hocu2_t2_max_k,
            )
        times_valid, t1_v, t2_v = paired
    else:
        if t1_arr.shape != t2_arr.shape:
            raise ValueError("t1_k and t2_k must be 1D arrays with identical shape")
        valid = np.isfinite(t1_arr) & np.isfinite(t2_arr)
        times_valid = None
        if times_s is not None:
            times_arr = np.asarray(times_s, dtype=float)
            if times_arr.ndim != 1 or times_arr.shape != t1_arr.shape:
                raise ValueError("times_s must be a 1D array matching t1_k/t2_k shape")
            valid &= np.isfinite(times_arr)
            times_valid = times_arr[valid]
        else:
            raw_valid_mask = valid
        t1_v = t1_arr[valid]
        t2_v = t2_arr[valid]
        if times_valid is not None:
            times_valid, t1_v, t2_v = _coalesce_duplicate_times(times_valid, t1_v, t2_v)

    n = int(t1_v.size)
    if n < 4:
        return _not_estimated_anticorrelation(
            reason="insufficient_samples",
            t2_k=t2_v,
            n_samples=n,
            excess_cooling_t2_max_k=excess_cooling_t2_max_k,
            hocu2_t2_min_k=hocu2_t2_min_k,
            hocu2_t2_max_k=hocu2_t2_max_k,
        )

    eff_max_gap_s: float | None = max_gap_val
    dts: np.ndarray | None = None
    if times_valid is not None:
        dts = np.diff(times_valid)
        if eff_max_gap_s is None:
            pos_dts = dts[dts > 0.0]
            dt_med = float(np.median(pos_dts)) if pos_dts.size else 0.0
            eff_max_gap_s = 1.5 * dt_med if dt_med > 0.0 else None
        step_ok = dts > 0.0
        if eff_max_gap_s is not None:
            step_ok &= dts <= eff_max_gap_s + 1e-10
    else:
        assert raw_valid_mask is not None
        valid_orig_idx = np.flatnonzero(raw_valid_mask)
        step_ok = np.diff(valid_orig_idx) == 1

    runs = _contiguous_runs(n, step_ok)
    if times_valid is not None:
        w_s = _physical_window_width_s(times_valid)
        # Ensure at least one contiguous run supports a pre + step + post window in physical seconds
        evaluable_runs = [
            (lo, hi) for lo, hi in runs if (hi - lo + 1) >= 4 and float(times_valid[hi] - times_valid[lo]) > 0.0
        ]
        # Require at least one interior step in a contiguous run whose [t_a - w_s, t_b + w_s] stays inside [t_lo, t_hi]
        has_full_window = False
        for lo, hi in evaluable_runs:
            t_lo, t_hi = float(times_valid[lo]), float(times_valid[hi])
            for idx in range(lo, hi):
                if float(times_valid[idx]) - w_s >= t_lo - 1e-9 and float(times_valid[idx + 1]) + w_s <= t_hi + 1e-9:
                    has_full_window = True
                    break
            if has_full_window:
                break
        if not has_full_window:
            return _not_estimated_anticorrelation(
                reason="insufficient_continuous_physical_window",
                t2_k=t2_v,
                n_samples=n,
                excess_cooling_t2_max_k=excess_cooling_t2_max_k,
                hocu2_t2_min_k=hocu2_t2_min_k,
                hocu2_t2_max_k=hocu2_t2_max_k,
            )
    else:
        w_s = None
        if not any((hi - lo + 1) >= 4 for lo, hi in runs):
            return _not_estimated_anticorrelation(
                reason="insufficient_contiguous_samples",
                t2_k=t2_v,
                n_samples=n,
                excess_cooling_t2_max_k=excess_cooling_t2_max_k,
                hocu2_t2_min_k=hocu2_t2_min_k,
                hocu2_t2_max_k=hocu2_t2_max_k,
            )

    dt1 = np.diff(t1_v)
    dt2 = np.diff(t2_v)
    corr_t1_t2 = _pearson_corr(t1_v, t2_v)
    # Compute step correlation only over contiguous gap-free steps
    cont_step_idx = np.flatnonzero(step_ok)
    corr_dt1_dt2 = _pearson_corr(dt1[cont_step_idx], dt2[cont_step_idx]) if cont_step_idx.size >= 2 else None

    # Slow-band block correlation computed ONLY inside contiguous gap-free segments (never bridging gaps)
    k_win = 2 if n < 8 else min(max(2, round(15.0 / float(np.median(dts[step_ok])))) if (times_valid is not None and np.any(step_ok) and float(np.median(dts[step_ok])) > 0.0) else 4, max(2, n // 4))
    if k_win > 2 and k_win % 2 == 1:
        k_win -= 1
    blk_t1_parts: list[np.ndarray] = []
    blk_t2_parts: list[np.ndarray] = []
    blk_dt1_parts: list[np.ndarray] = []
    blk_dt2_parts: list[np.ndarray] = []
    for lo, hi in runs:
        seg_n = hi - lo + 1
        seg_blocks = seg_n // k_win if seg_n >= 2 * k_win else 0
        if seg_blocks >= 2:
            b1 = np.mean(t1_v[lo : lo + seg_blocks * k_win].reshape(seg_blocks, k_win), axis=1)
            b2 = np.mean(t2_v[lo : lo + seg_blocks * k_win].reshape(seg_blocks, k_win), axis=1)
            blk_t1_parts.append(b1)
            blk_t2_parts.append(b2)
            blk_dt1_parts.append(np.diff(b1))
            blk_dt2_parts.append(np.diff(b2))
    if blk_t1_parts:
        all_b1 = np.concatenate(blk_t1_parts)
        all_b2 = np.concatenate(blk_t2_parts)
        all_db1 = np.concatenate(blk_dt1_parts)
        all_db2 = np.concatenate(blk_dt2_parts)
        corr_t1_t2_slow = _pearson_corr(all_b1, all_b2)
        corr_dt1_dt2_slow = _pearson_corr(all_db1, all_db2)
    else:
        corr_t1_t2_slow = None
        corr_dt1_dt2_slow = None

    events: list[dict] = []
    run_of_idx = np.empty(n, dtype=int)
    for r_i, (lo, hi) in enumerate(runs):
        run_of_idx[lo : hi + 1] = r_i

    raw_mask = (dt2 > float(dt2_threshold_k)) & (dt1 < float(dt1_threshold_k)) & step_ok
    for idx in np.flatnonzero(raw_mask):
        r_lo, r_hi = runs[run_of_idx[idx]]
        if times_valid is not None:
            assert w_s is not None
            t_a = float(times_valid[idx])
            t_b = float(times_valid[idx + 1])
            t_pre_start = t_a - w_s
            t_post_end = t_b + w_s
            # Continuous coverage check across the ENTIRE [t_pre_start, t_post_end] window in physical seconds
            if t_pre_start < float(times_valid[r_lo]) - 1e-9 or t_post_end > float(times_valid[r_hi]) + 1e-9:
                continue
            seg_t = times_valid[r_lo : r_hi + 1]
            seg_t1 = t1_v[r_lo : r_hi + 1]
            seg_t2 = t2_v[r_lo : r_hi + 1]
            shift_t2_mean = _trap_mean(seg_t, seg_t2, t_b, t_post_end) - _trap_mean(seg_t, seg_t2, t_pre_start, t_a)
            shift_t1_mean = _trap_mean(seg_t, seg_t1, t_b, t_post_end) - _trap_mean(seg_t, seg_t1, t_pre_start, t_a)
            shift_t2_med = _time_weighted_median(seg_t, seg_t2, t_b, t_post_end) - _time_weighted_median(seg_t, seg_t2, t_pre_start, t_a)
            shift_t1_med = _time_weighted_median(seg_t, seg_t1, t_b, t_post_end) - _time_weighted_median(seg_t, seg_t1, t_pre_start, t_a)
            if not (
                shift_t2_mean > float(dt2_threshold_k)
                and shift_t1_mean < float(dt1_threshold_k)
                and shift_t2_med > float(dt2_threshold_k)
                and shift_t1_med < float(dt1_threshold_k)
            ):
                continue
            if w_s >= 16.0:
                # Require persistence across both half-windows AND immediate pre/post quarters
                # to eliminate phase-locked jitter aliasing and off-front ripple false triggers.
                h2_near = _trap_mean(seg_t, seg_t2, t_b, t_b + 0.5 * w_s) - _trap_mean(seg_t, seg_t2, t_a - 0.5 * w_s, t_a)
                h2_far = _trap_mean(seg_t, seg_t2, t_b + 0.5 * w_s, t_post_end) - _trap_mean(seg_t, seg_t2, t_pre_start, t_a - 0.5 * w_s)
                h1_near = _trap_mean(seg_t, seg_t1, t_b, t_b + 0.5 * w_s) - _trap_mean(seg_t, seg_t1, t_a - 0.5 * w_s, t_a)
                h1_far = _trap_mean(seg_t, seg_t1, t_b + 0.5 * w_s, t_post_end) - _trap_mean(seg_t, seg_t1, t_pre_start, t_a - 0.5 * w_s)
                q2_imm = _trap_mean(seg_t, seg_t2, t_b, t_b + 0.25 * w_s) - _trap_mean(seg_t, seg_t2, t_a - 0.25 * w_s, t_a)
                q1_imm = _trap_mean(seg_t, seg_t1, t_b, t_b + 0.25 * w_s) - _trap_mean(seg_t, seg_t1, t_a - 0.25 * w_s, t_a)
                if not (
                    h2_near > float(dt2_threshold_k)
                    and h2_far > float(dt2_threshold_k)
                    and q2_imm > float(dt2_threshold_k)
                    and h1_near < float(dt1_threshold_k)
                    and h1_far < float(dt1_threshold_k)
                    and q1_imm < float(dt1_threshold_k)
                ):
                    continue
        else:
            if idx - (k_win - 1) < r_lo or idx + k_win > r_hi:
                continue
            pre_sl = slice(idx - k_win + 1, idx + 1)
            post_sl = slice(idx + 1, idx + 1 + k_win)
            shift_t2_mean = float(np.mean(t2_v[post_sl]) - np.mean(t2_v[pre_sl]))
            shift_t1_mean = float(np.mean(t1_v[post_sl]) - np.mean(t1_v[pre_sl]))
            shift_t2_med = float(np.median(t2_v[post_sl]) - np.median(t2_v[pre_sl]))
            shift_t1_med = float(np.median(t1_v[post_sl]) - np.median(t1_v[pre_sl]))
            if not (
                shift_t2_mean > float(dt2_threshold_k)
                and shift_t1_mean < float(dt1_threshold_k)
                and shift_t2_med > float(dt2_threshold_k)
                and shift_t1_med < float(dt1_threshold_k)
            ):
                continue

        ev = {
            "index": int(idx),
            "dT1_K": float(dt1[idx]),
            "dT2_K": float(dt2[idx]),
            "slow_shift_T1_K": float(shift_t1_mean),
            "slow_shift_T2_K": float(shift_t2_mean),
            "T1_after_K": float(t1_v[idx + 1]),
            "T2_after_K": float(t2_v[idx + 1]),
        }
        if times_valid is not None:
            ev["t_from_s"] = float(times_valid[idx])
            ev["t_to_s"] = float(times_valid[idx + 1])
        events.append(ev)

    t2_mean = float(np.mean(t2_v)) if n else None
    detected = bool(events)
    return {
        "schema_version": 2,
        "n_samples": n,
        "status": "ok",
        "not_estimated_reason": None,
        "outcome": "stage_anticorrelation_observed" if detected else "no_event_observed",
        "diagnostic_role": "non_admission_diagnostic_tag_only",
        "gating": False,
        "detector_basis": "sustained_physical_time_anticorrelation",
        "plambeck_scope": _PLAMBECK_SCOPE_NOTE,
        "window_s": float(w_s) if w_s is not None else None,
        "slow_block_samples": int(k_win),
        "corr_t1_t2": corr_t1_t2,
        "corr_dt1_dt2": corr_dt1_dt2,
        "corr_t1_t2_slow": corr_t1_t2_slow,
        "corr_dt1_dt2_slow": corr_dt1_dt2_slow,
        "anticorrelation_detected": detected,
        "anticorrelation_event_count": len(events),
        "anticorrelation_events": events,
        "anticorrelation_tag": "stage_anticorrelation_event" if detected else "no_event_observed",
        "t2_mean_K": t2_mean,
        "regime_tags_exploratory": True,
        "regime_tags_gating": False,
        "regime_tags_scope": "non_admission_diagnostic_tag_only",
        "regime_tags": _t2_regime_tags(
            t2_v,
            excess_cooling_t2_max_k=excess_cooling_t2_max_k,
            hocu2_t2_min_k=hocu2_t2_min_k,
            hocu2_t2_max_k=hocu2_t2_max_k,
        ),
        "mean_regime_tags": _t2_regime_tags(
            t2_mean,
            excess_cooling_t2_max_k=excess_cooling_t2_max_k,
            hocu2_t2_min_k=hocu2_t2_min_k,
            hocu2_t2_max_k=hocu2_t2_max_k,
        ),
    }


def _summarize(journal, passport, traces, sources, required, objects, branches, a, b,
               duration, slope_limit, range_limit, source, *, t1_slope_limit=None, t2_range_limit=None,
               vacuum_trace=None, forward_jumps=(), evidence=None, wiring_reasons=(), nominal_id=None):
    oracle = _oracle()
    length = b - a
    reasons, issues, data, temperature = [], {}, {}, {}
    if length + _EPS_S < duration:
        reasons.append("shorter_than_minimum_duration" if source == "manual" else "duration_below_min")
    if a < passport["start_s"] or b > passport["end_s"]:
        reasons.append("outside_passport_bounds")
    hit_jumps = _overlapping_forward_jumps(list(forward_jumps), a, b)
    if hit_jumps:
        hit_chs = ",".join(sorted({str(j["channel"]) for j in hit_jumps}))
        reasons.append(f"utc_forward_jump_in_window:{hit_chs}")
    for name, trace in traces.items():
        try:
            data[name] = _window_series(journal, trace, a, b)
        except oracle.NotDetermined as exc:
            issues[name] = str(exc)
            if name in required:
                reasons.append(str(exc))
    tmap = passport["temperatures"]
    t2_span_cap = range_limit if t2_range_limit is None else t2_range_limit
    for n in sources:
        temperature[n] = _temp_stats(data[n], a, b) if n in data else None
        stats = temperature[n]
        if (n in objects or n == tmap["T2"]) and stats is not None:
            span_cap = t2_span_cap if n == tmap["T2"] else range_limit
            global_slope_bad = abs(stats["slope_K_min"]) > slope_limit + 1e-10
            span_bad = stats["span_K"] > span_cap + 1e-12
            if global_slope_bad:
                reasons.append(f"temperature_slope_exceeds_limit:{n}")
            if span_bad:
                reasons.append(f"temperature_span_exceeds_limit:{n}")
            if not global_slope_bad and not span_bad:
                sigma_sub, dt_sub = _hf_noise_scale(traces[n], a, b, target_bin_s=_HF_SUB_BIN_S)
                sigma_half, dt_half = _hf_noise_scale(traces[n], a, b, target_bin_s=_HF_HALF_BIN_S)
                if _local_slope_exceeds(
                    data[n], a, b, slope_limit,
                    sigma_hf=sigma_sub, dt_med=dt_sub,
                    sigma_half=sigma_half, dt_half=dt_half,
                    parent_duration_s=length, include_quarters=True,
                ):
                    reasons.append(f"temperature_local_slope_exceeds_limit:{n}")
    t1_satisfied_s = None
    if t1_slope_limit is not None:
        t1_name = tmap["T1"]
        t1_stats = temperature.get(t1_name)
        if t1_stats is None:
            if not any(r.endswith(f":{t1_name}") for r in reasons):
                reasons.append(f"missing_t1_for_gate:{t1_name}")
        else:
            t1_sigma_sub, t1_dt_sub = _hf_noise_scale(traces[t1_name], a, b, target_bin_s=_HF_SUB_BIN_S)
            t1_sigma_half, t1_dt_half = _hf_noise_scale(traces[t1_name], a, b, target_bin_s=_HF_HALF_BIN_S)
            t1_satisfied_s = _local_slope_satisfied_s(
                data[t1_name], a, b, t1_slope_limit, raw_trace=traces[t1_name]
            )
            if abs(t1_stats["slope_K_min"]) > t1_slope_limit + 1e-10:
                reasons.append(f"temperature_slope_exceeds_limit:{t1_name}")
            elif (
                _local_slope_exceeds(
                    data[t1_name], a, b, t1_slope_limit,
                    sigma_hf=t1_sigma_sub, dt_med=t1_dt_sub,
                    sigma_half=t1_sigma_half, dt_half=t1_dt_half,
                    parent_duration_s=length, include_quarters=True,
                )
                or t1_satisfied_s + _EPS_S < length
            ):
                reasons.append(f"temperature_local_slope_exceeds_limit:{t1_name}")
    electrical = {n for v, i, _ in branches for n in (v, i)}
    mean = std = span = None
    if electrical <= data.keys():
        k = _knots([data[n] for n in electrical], a, b)
        dt = np.diff(k)
        power, low, high, physical = _power({n: data[n].cell_values(k)[0] for n in electrical}, branches)
        if physical.all():
            mean = float(dt @ (power @ _GAUSS_W) / length)
            std = math.sqrt(dt @ (((power - mean)**2) @ _GAUSS_W) / length)
            span = float(high.max() - low.min())
            if span > max(0.02 * mean, 0.01) + 1e-12:
                reasons.append("measured_heater_power_not_stable")
        else:
            reasons.append("negative_dissipative_heater_power_check_polarity")
    budget = _budget(passport, journal["origin"]["kind"], data, mean, a, b)
    copper = {n: (temperature.get(n) or {}).get("mean_K") for n in ("Tf_hot", "Tf_mid", "Tf_tail")}
    hot, tail = copper["Tf_hot"], copper["Tf_tail"]
    t2, t1 = temperature[tmap["T2"]], temperature[tmap["T1"]]
    screens = {n: (temperature[n] or {}).get("mean_K") for n in tmap["screens"]}
    measured_residual = budget["dH_dt_W"] if budget["dH_status"] == "complete" else budget["dH_known_parts_dt_W"]
    aperture_notes = sorted({note for tr in data.values() for note in tr.aperture_limitations})
    policy_relaxations: list[dict] = []
    for ch_name in sorted(data):
        tr_data = data[ch_name]
        for note in tr_data.aperture_limitations:
            policy_relaxations.append({
                "rule": "allow_unvalidated_aperture",
                "channel": ch_name,
                "limitation": note,
            })
        tr_raw = traces.get(ch_name)
        if tr_raw is not None and tr_raw.gap_policy_relaxed:
            bridged = tr_raw.relaxed_gap_spans(a, b)
            if bridged:
                policy_relaxations.extend(bridged)
            else:
                policy_relaxations.append({
                    "rule": "respect_declared_max_gap",
                    "channel": ch_name,
                    "a_s": None,
                    "b_s": None,
                    "gap_s": None,
                    "strict_limit_s": float(tr_raw.strict_gap_limit_s),
                    "declared_max_gap_s": float(tr_raw.max_gap_s),
                })
    p_vac_mean = p_vac_max = None
    if vacuum_trace is not None:
        vt, vy = vacuum_trace
        if vt.size:
            lo_v = int(np.searchsorted(vt, a, side="left"))
            hi_v = int(np.searchsorted(vt, b, side="right"))
            seg = vy[lo_v:hi_v]
            finite_seg = seg[np.isfinite(seg)]
            if finite_seg.size:
                p_vac_mean = float(np.mean(finite_seg))
                p_vac_max = float(np.max(finite_seg))
    t2_mean_k = (t2 or {}).get("mean_K")
    t2_regime_tags = _t2_regime_tags(t2_mean_k)
    t1_name, t2_name = tmap["T1"], tmap["T2"]
    if t1_name in data and t2_name in data:
        t1_s, t2_s = data[t1_name], data[t2_name]
        pair_gap = max(float(t1_s.max_gap_s), float(t2_s.max_gap_s))
        stage_anticorr = diagnose_stage_anticorrelation(
            t1_s.y,
            t2_s.y,
            t1_times_s=t1_s.t,
            t2_times_s=t2_s.t,
            max_gap_s=pair_gap if math.isfinite(pair_gap) else None,
        )
    else:
        missing_parts = [
            f"{ch}:{issues[ch]}" if ch in issues else f"{ch}:missing"
            for ch in (t1_name, t2_name)
            if ch not in data
        ]
        stage_anticorr = _not_estimated_anticorrelation(
            reason=";".join(missing_parts) or "missing_t1_or_t2_series",
            t2_mean_k=t2_mean_k,
        )
    evidence_reasons = ["missing_stationary_evidence"]
    uncertainty = {}
    if evidence is not None:
        evidence_reasons = list(wiring_reasons)
        if t1_slope_limit is None:
            evidence_reasons.append("missing_t1_slope_limit")
        for name in sorted({*tmap["screens"], "T_screen"} - data.keys()):
            evidence_reasons.append(f"missing_screen_support:{name}")
        vacuum = _section(evidence, "vacuum")
        if not _vacuum_covers(vacuum, a, b, p_vac_max):
            evidence_reasons.append("vacuum_conditions_unverified")
        if not reasons and not evidence_reasons and mean is not None and t2_name in data:
            uncertainty, failures = _stationary_uncertainty(
                journal, passport, evidence, data, budget, std, t2, a, b
            )
            evidence_reasons.extend(failures)
        reasons.extend(evidence_reasons)
    out = {"plateau_id": None, "direction": None, "start_s": a, "end_s": b, "duration_s": length,
           "T2_mean_K": (t2 or {}).get("mean_K"), "T2_sd_K": (t2 or {}).get("std_K"),
           "T1_mean_K": (t1 or {}).get("mean_K"), **{f"{n}_mean_K": v for n, v in copper.items()},
           "delta_T_cu_K": hot - tail if hot is not None and tail is not None else None,
           "P_heater_mean_W": mean, "P_heater_sd_W": std,
           "P_vac_mean_Pa": p_vac_mean, "P_vac_max_Pa": p_vac_max,
           "dH_residual_mW": 1000 * abs(measured_residual) if measured_residual is not None else None,
           "dH_status": budget["dH_status"], "qc_window_mean_W": budget["qc_window_mean_W"],
           "screens_mean_K": screens, "source": source, "status": "rejected" if reasons else "accepted",
           "rejection_reasons": list(reasons),
           "t2_slope_k_min": (t2 or {}).get("slope_K_min"),
           "t1_slope_k_min": (t1 or {}).get("slope_K_min"),
           "t2_range_k": (t2 or {}).get("span_K"),
           "mean_power_w": mean,
           "mean_t2_k": (t2 or {}).get("mean_K"),
           "aperture_limitations": aperture_notes,
           "policy_relaxations": policy_relaxations,
           "run_id": journal["run_id"], "a_s": a, "b_s": b, "L_s": length,
           "is_stationary_candidate": not reasons, "reasons": reasons, "origin_kind": journal["origin"]["kind"],
           "P_heater_ptp_W": span, "power_mean_W": mean, "power_std_W": std, "power_ptp_W": span,
           "object_temperatures": {n: temperature[n] for n in objects},
           "screen_conditions": screens,
           "screen_statistics": {n: temperature[n] for n in tmap["screens"]},
           "channel_issues": issues, "gap_spans": sorted(
               [*(span for trace in traces.values() for span in trace.issue_spans(a, b)),
                *({"channel": str(j["channel"]), "a_s": float(j["t_from_s"]), "b_s": float(j["t_to_s"]),
                   "reason": "utc_forward_jump"} for j in hit_jumps)],
               key=lambda span: (span["a_s"], span["b_s"], span["channel"])),
           "T1_local_slope_satisfied_s": t1_satisfied_s,
           "T2_regime_tags": t2_regime_tags,
           "T2_regime_tags_gating": False,
           "T2_regime_tags_scope": "non_admission_diagnostic_tag_only",
           "stage_anticorrelation_status": stage_anticorr["status"],
           "stage_anticorrelation_outcome": stage_anticorr["outcome"],
           "stage_anticorrelation_detected": stage_anticorr["anticorrelation_detected"],
           "stage_anticorrelation_event_count": stage_anticorr["anticorrelation_event_count"],
           "stage_anticorrelation_gating": stage_anticorr["gating"],
           "stage_anticorrelation_scope": stage_anticorr["diagnostic_role"],
           "stage_anticorrelation": stage_anticorr,
           "nominal_id": nominal_id,
           "stationary_evidence_status": "qualified" if not reasons and not evidence_reasons else "diagnostic_only",
           "stationary_evidence_reasons": evidence_reasons,
           **uncertainty,
           **budget}
    for role in ("Tf", "T2", "T1"):
        for key in ("mean_K", "std_K", "slope_K_min", "max_local_slope_K_min", "span_K", "min_K", "max_K"):
            out[f"{role}_{key}"] = (temperature[tmap[role]] or {}).get(key)
    return out


def _finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _nonnegative(value):
    return _finite_number(value) and value >= 0


def _source(meta):
    return meta.get("instrument_id"), meta.get("source_channel")


def _section(data, key):
    child = data.get(key, {})
    if not isinstance(child, dict):
        raise TypeError(f"stationary evidence {key} must be an object")
    return child


def _wiring_reasons(journal, passport, names, wiring):
    channels = journal["channels"]
    temperatures = passport["temperatures"]
    expected_locations = {temperatures["T2"]: "T2_primary", temperatures["T1"]: "T1",
                          "T2_opp": "T2_opp", "T_screen": "T_screen"}
    for branch in passport["branches"]:
        branch_id = branch["id"]
        expected_locations[branch["voltage_channel"]] = f"heater_sense_{branch_id}"
        expected_locations[branch["current_channel"]] = f"heater_branch_{branch_id}"
    reasons, used = [], set()
    if len({temperatures["Tf"], temperatures["T2"], temperatures["T1"], "T2_opp", "T_screen"}) != 5:
        reasons.append("physical_temperature_role_collision")
    if {b["id"] for b in passport["branches"]} != {"A", "B"}:
        reasons.append("missing_dual_branch_inventory")
    if journal["origin"]["kind"] != "test_only" and passport["status"] != "owner_accepted":
        reasons.append("assembly_passport_not_owner_accepted")
    quarantine = _source(channels.get("Tf_check", {}))
    for name in sorted(names | expected_locations.keys()):
        meta = channels.get(name, {})
        binding = _section(wiring, name)
        key = _source(meta)
        location = meta.get("location")
        if (not all(isinstance(part, str) and part for part in key) or key != _source(binding)
                or not location or location != binding.get("location")
                or location != expected_locations.get(name, location) or key in used or key == quarantine):
            reasons.append(f"physical_wiring_unverified:{name}")
        used.add(key)
    return reasons


def _vacuum_covers(vacuum, a, b, observed_max):
    lo, hi = vacuum.get("start_s"), vacuum.get("end_s")
    maximum, limit = vacuum.get("max_pa"), vacuum.get("max_allowed_pa")
    return (
        isinstance(vacuum.get("source"), str) and bool(vacuum["source"].strip())
        and _finite_number(lo) and _finite_number(hi) and lo <= a < b <= hi
        and _nonnegative(maximum) and _nonnegative(limit) and maximum <= limit
        and (observed_max is None or 0 <= observed_max <= limit)
    )


def _output_readbacks(journal, electrical, branch):
    channel = electrical["source_channel"].removesuffix("_V") + "_output"
    expected = electrical["instrument_id"], channel
    wal = [(r, _source(r) == expected) for r in journal["snapshot"].get("output_readbacks", ())
           if r.get("source_channel") == channel]
    independent = [(r, _source(r) == expected and isinstance(r.get("source"), str) and bool(r["source"].strip()))
                   for r in branch.get("off_readbacks", ())]
    wal_primary = any(source_ok for _, source_ok in wal)
    return channel, [(r, source_ok, wal_primary) for r, source_ok in wal] + [
        (r, source_ok, not wal_primary) for r, source_ok in independent
    ]


def _off_readback(row):
    value = row.get("value")
    return row.get("quality") == "good" and row.get("unit") == "1" and _finite_number(value) and value == 0


def _off_bound(channel, rows, branch, a, b):
    """A zero export is usable only with independent readback and residual bound."""
    bound, max_age = branch.get("off_residual_bound_W"), branch.get("off_max_age_s")
    if not (_nonnegative(bound) and _nonnegative(max_age) and max_age > 0
            and channel == branch.get("output_channel")):
        return None
    usable, contradictions = [], []
    for row, source_ok, primary in rows:
        sample, available = row.get("t_s"), row.get("available_at_s")
        start, end = row.get("aperture_start_s", sample), row.get("aperture_end_s", sample)
        if not (all(_finite_number(t) for t in (start, sample, end, available))
                and start <= sample <= end <= available):
            return None
        if not source_ok or not _off_readback(row):
            contradictions.append((start, sample, end))
        if source_ok and primary and available < b:
            usable.append((available, sample, row))
    usable.sort(key=lambda r: r[0])
    start = int(np.searchsorted([r[0] for r in usable], a, side="right")) - 1
    if start < 0:
        return None
    initial_sample = usable[start][1]
    # A primary readback establishes coverage by availability. Either source
    # can refute it by physical time, starting with the readback that covers a.
    if any(initial_sample <= sample < b or (lo < b and hi > initial_sample)
           for lo, sample, hi in contradictions):
        return None
    if any(sample > initial_sample for _, sample, _ in usable[:start]):
        return None
    previous_sample = initial_sample
    for index in range(start, len(usable)):
        _, sample, row = usable[index]
        until = usable[index + 1][0] if index + 1 < len(usable) else b
        if sample < previous_sample or not _off_readback(row) or sample + max_age < until:
            return None
        previous_sample = sample
    return bound


def _iv_samples(journal, name, a, b, data):
    rows, times = journal["_series_index"][name]
    lo = max(0, np.searchsorted(times, a, side="right") - 1)
    hi = np.searchsorted(times, b, side="left")
    if not data[name].previous:
        hi += 1
    return rows[lo:hi]


def _stationary_uncertainty(journal, passport, evidence, data, budget, std, t2, a, b):
    calibration = _section(evidence, "calibration")
    u_t2, time_t2, time_power = (calibration.get(key) for key in ("u_T2_K", "timing_T2_K", "timing_P_W"))
    failures, vi, off_bounds = [], {}, {}
    midpoint = (a + b) / 2
    length = b - a
    half_power = np.zeros(2)
    for branch in passport["branches"]:
        branch_id, v, i = (branch[key] for key in ("id", "voltage_channel", "current_channel"))
        declared = _section(_section(evidence, "branches"), branch_id)
        voltage, current = (_iv_samples(journal, name, a, b, data) for name in (v, i))
        timing = ("t_s", "aperture_start_s", "aperture_end_s")
        if len(voltage) != len(current) or not voltage or any(
            any(ur[key] != ir[key] for key in timing) for ur, ir in zip(voltage, current, strict=True)
        ):
            failures.append(f"unpaired_voltage_current:{branch_id}")
            continue
        output_channel, output_rows = _output_readbacks(journal, journal["channels"][v], declared)
        if all(r["value"] == 0 for r in (*voltage, *current)):
            bound = _off_bound(output_channel, output_rows, declared, a, b)
            if bound is None:
                failures.append(f"off_readback_or_residual_unverified:{branch_id}")
            else:
                off_bounds[branch_id] = bound
            continue
        if any(r["value"] == 0 for r in (*voltage, *current)) or declared.get("iv_measured") is not True:
            failures.append(f"primary_iv_unverified:{branch_id}")
            continue
        if any(source_ok and _off_readback(row) and _finite_number(row.get("t_s")) and a <= row["t_s"] < b
               for row, source_ok, _ in output_rows):
            failures.append(f"primary_iv_conflicts_with_off:{branch_id}")
            continue
        curve = [data[v], data[i]]
        k = _knots(curve, a, b)
        k = np.unique(np.append(k, midpoint))
        dt = np.diff(k)
        cells = {trace.name: trace.cell_values(k)[0] for trace in curve}
        nodes, _, _, _ = _power(cells, [(v, i, branch["current_sign"])])
        weighted = dt * (nodes @ _GAUSS_W) / (length / 2)
        half_power += [float(weighted[k[:-1] < midpoint].sum()), float(weighted[k[:-1] >= midpoint].sum())]
        branch_cal = _section(_section(calibration, "branches"), branch_id)
        u_v, u_i, cov = (branch_cal.get(key) for key in ("u_U_V", "u_I_A", "VI_cov_VA"))
        if not (_nonnegative(u_v) and _nonnegative(u_i) and _finite_number(cov) and abs(cov) <= u_v * u_i):
            failures.append(f"invalid_vi_calibration:{branch_id}")
            continue
        mean_v, mean_i = (float(dt @ np.mean(cells[n], axis=0) / length) for n in (v, i))
        variance = (mean_v * u_i)**2 + (mean_i * u_v)**2 + 2 * mean_v * mean_i * cov
        vi[branch_id] = {
            "u_U_V": u_v, "u_I_A": u_i, "VI_cov_VA": cov,
            "u_P_W": math.sqrt(max(0, variance)),
        }
    if not all(_nonnegative(value) for value in (u_t2, time_t2, time_power)):
        failures.append("missing_temperature_or_timing_uncertainty")
    if len(budget["delta_H_parts_J"]) != len(passport["parts"]):
        failures.append("fixture_storage_residual_unverified")
    if failures:
        return {}, failures
    t2_trace = data[passport["temperatures"]["T2"]]
    temperature_halves = [_temp_stats(t2_trace, lo, hi, include_local_slope=False)["mean_K"]
                          for lo, hi in ((a, midpoint), (midpoint, b))]
    temperature_shift = abs(temperature_halves[1] - temperature_halves[0])
    power_shift = abs(half_power[1] - half_power[0])
    off_residual = math.fsum(off_bounds.values()) if off_bounds else None
    # Remove the between-half variance before adding the separate drift term.
    # Cross-branch VI covariance is assumed zero; signed within-branch covariances above are explicit.
    return {
        "uncertainty_budget_kind": "conditional_quadrature_no_coverage_guarantee",
        "T2_uncertainty_components_K": {
            "calibration": u_t2, "timing_envelope": time_t2,
            "within_window": math.sqrt(max(0, t2["std_K"]**2 - temperature_shift**2 / 4)),
            "drift": temperature_shift / math.sqrt(3),
            "repeat_envelope": None,
        },
        "P_uncertainty_components_W": {
            "VI_calibration": math.hypot(*(value["u_P_W"] for value in vi.values())),
            "within_window": math.sqrt(max(0, std**2 - power_shift**2 / 4)),
            "timing_envelope": time_power,
            "drift": power_shift / math.sqrt(3),
            "fixture_storage_envelope": abs(budget["dH_known_parts_dt_W"]),
            "off_residual_envelope": off_residual,
            "repeat_envelope": None,
        },
        "VI_branch_uncertainty": vi,
        "off_residual_bound_W": off_residual,
    }, []


def _include_repeatability(rows):
    qualified = [r for r in rows if r["stationary_evidence_status"] == "qualified"]
    for row in qualified:
        repeats = [r for r in qualified if row["nominal_id"] is not None and r["nominal_id"] == row["nominal_id"]
                   and (r["start_s"] >= row["end_s"] or r["end_s"] <= row["start_s"])]
        row["repeat_differences"] = [{
            "plateau_id": repeat["plateau_id"],
            "delta_P_W": repeat["P_heater_mean_W"] - row["P_heater_mean_W"],
            "delta_T2_K": repeat["T2_mean_K"] - row["T2_mean_K"],
        } for repeat in repeats]
        for observed, components, combined in (
            ("T2_mean_K", "T2_uncertainty_components_K", "T2_u_combined_K"),
            ("P_heater_mean_W", "P_uncertainty_components_W", "P_heater_u_combined_W"),
        ):
            if repeats:
                values = [row[observed], *(r[observed] for r in repeats)]
                row[components]["repeat_envelope"] = (max(values) - min(values)) / 2
            row[combined] = math.hypot(*(v for v in row[components].values() if v is not None))


def _budget(passport, origin, data, power_mean, a, b):
    oracle = _oracle()
    residuals, reasons = {}, []
    length = b - a
    for part in passport["parts"]:
        part_id, n = part["id"], part["temperature_channel"]
        try:
            if part.get("mass_kg") is None:
                raise oracle.NotDetermined("unknown_object_mass")
            if part.get("model") is None:
                raise oracle.NotDetermined("unknown_object_enthalpy_model")
            if n not in data or n == "Tf_check":
                raise oracle.NotDetermined("unsupported_object_temperature")
            h = oracle.enthalpy(part["model"], data[n].at(np.array([a, b])))
            residuals[part_id] = float(part["mass_kg"] * (h[1] - h[0]))
        except oracle.NotDetermined as exc:
            reasons.append(f"{exc}:{part_id}")
    partial = math.fsum(residuals.values()) if residuals else None
    field = passport["field_correction"]
    dh = None
    if field["status"] not in {"test_only", "validated"} or field.get("constant_W") is None:
        reasons.append("unknown_transient_field_correction")
    elif len(residuals) == len(passport["parts"]):
        dh = partial + field["constant_W"] * length
    combination = power_mean - dh / length if power_mean is not None and dh is not None else None
    bg = passport["background"]
    background = None
    if bg["status"] == "known" and bg.get("constant_W") is not None:
        terms = _background_terms(passport)
        tf = passport["temperatures"]["Tf"]
        needed = {n for n, _, _ in terms} | ({tf} if terms else set())
        if needed <= data.keys():
            background = float(bg["constant_W"])
            if terms:
                k = _knots([data[n] for n in needed], a, b)
                dt = np.diff(k)
                nodes = (k[:-1, None] + dt[:, None] * _GAUSS_X).ravel()
                f = data[tf].at(nodes)
                for n, coefficient, exponent in terms:
                    density = coefficient * (data[n].at(nodes)**exponent - f**exponent)
                    background += float(dt @ (density.reshape(-1, 3) @ _GAUSS_W) / length)
        else:
            reasons.extend(f"unsupported_background_temperature:{n}" for n in sorted(needed - data.keys()))
    else:
        reasons.append("unknown_object_background")
    accepted = origin == "test_only" or passport["status"] == "owner_accepted"
    uncertainty_known = passport["uncertainty"]["kind"] != "unknown"
    if not accepted:
        reasons.append("assembly_passport_not_owner_accepted")
    if not uncertainty_known:
        reasons.append("unknown_uncertainty_model")
    qc = (combination + background
          if combination is not None and background is not None and accepted and uncertainty_known else None)
    dH_status = "complete" if dh is not None else "partial_or_unknown"
    return {"dH_status": dH_status, "enthalpy_residual_status": dH_status,
            "delta_H_object_J": dh, "dH_dt_W": dh / length if dh is not None else None,
            "delta_H_known_parts_J": partial, "dH_known_parts_dt_W": partial / length if partial is not None else None,
            "delta_H_parts_J": residuals, "E_h_J": power_mean * length if power_mean is not None else None,
            "E_B_J": background * length if background is not None else None,
            "background_mean_W": background, "qc_minus_background_W": combination,
            "qc_window_mean_W": qc, "balance_reasons": reasons,
            "physical_stationarity_status": "not_established" if dh is not None else "partial_or_unknown"}


def _background_terms(passport):
    bg = passport["background"]
    return [(v["screen"], v["coefficient_W_K4"], 4) for v in bg.get("radiation", []) if v["coefficient_W_K4"]] + [
        (v["warm_channel"], v["conductance_W_K"], 1) for v in bg.get("conduction", []) if v["conductance_W_K"]]


def detect_stationary_plateaus(journal, passport, *, min_duration_s=300., slope_limit_k_min=.005,
                               range_limit_k=.05, plateaus=None, t1_slope_limit_k_min=None,
                               t2_range_limit_k=None, allow_unvalidated_aperture=False,
                               respect_declared_max_gap=False, include_rejected=False):
    """Return ascending plateau rows from public journal/passport v1 inputs.

    Automatic rows are nonoverlapping observational candidates. Supplying a
    list of (a_s,b_s) pairs bypasses selection but not validation; rejected
    candidates are returned with reasons. The same intervals can be declared
    objects with start_s, end_s and nominal_id in an envelope containing
    windows and independent stationary_evidence. Without evidence, legacy
    ``status=accepted`` refers only to the observable cuts.
    ``delta_T_cu_K`` is the hot-minus-tail mean difference;
    ``dH_residual_mW`` is the magnitude of the signed complete or known-parts
    storage rate. Ranges are closed for temperatures and right-open for power,
    so an electrical step at b starts the next window.
    """
    oracle = _oracle()
    journal = normalize_aperture_assumption(journal)
    evidence = {} if "cryodaq2_import" in journal["snapshot"] else None
    if isinstance(plateaus, dict):
        if "windows" not in plateaus or not isinstance(plateaus["windows"], list):
            raise ValueError("stationary evidence envelope requires a windows list")
        evidence = _section(plateaus, "stationary_evidence")
        plateaus = plateaus["windows"]
    # The canonical schema also allows an explicitly unvalidated correction.
    # Its physical meaning is unknown; normalize only the copy sent to validate.
    if passport["field_correction"]["status"] == "unvalidated":
        passport = {**passport, "field_correction": {**passport["field_correction"], "status": "unknown"}}
    oracle.validate(journal, passport)
    if oracle.finite(min_duration_s, "min_duration_s") <= 0.:
        raise ValueError("min_duration_s must be positive")
    for label, value in (("slope_limit_k_min", slope_limit_k_min), ("range_limit_k", range_limit_k)):
        if oracle.finite(value, label) < 0.:
            raise ValueError(f"{label} must be nonnegative")
    if t1_slope_limit_k_min is not None and oracle.finite(t1_slope_limit_k_min, "t1_slope_limit_k_min") < 0.:
        raise ValueError("t1_slope_limit_k_min must be nonnegative")
    if t2_range_limit_k is not None and oracle.finite(t2_range_limit_k, "t2_range_limit_k") < 0.:
        raise ValueError("t2_range_limit_k must be nonnegative")
    tmap = passport["temperatures"]
    if "Tf_check" in {tmap["Tf"], tmap["T2"], tmap["T1"], *tmap["screens"],
                      *(p["temperature_channel"] for p in passport["parts"]),
                      *(n for n, _, _ in _background_terms(passport))}:
        raise ValueError("Tf_check is reserved for diagnostics")
    objects = list(dict.fromkeys([tmap["Tf"], *(p["temperature_channel"] for p in passport["parts"]),
                                 *(n for n in ("Tf", "Tf_hot", "Tf_mid", "Tf_tail") if n in journal["channels"])]))
    core = list(dict.fromkeys([*objects, tmap["T2"]]))
    auto_temp = list(dict.fromkeys([*core, tmap["T1"]])) if t1_slope_limit_k_min is not None else list(core)
    bg_names = [n for n, _, _ in _background_terms(passport)]
    branches = [(b["voltage_channel"], b["current_channel"], b["current_sign"]) for b in passport["branches"]]
    screens = [*tmap["screens"], *(("T_screen",) if evidence is not None else ())]
    sources = list(dict.fromkeys([*core, tmap["Tf"], tmap["T1"], *screens, *bg_names]))
    units = {n: "K" for n in sources}
    required = set(core)
    if t1_slope_limit_k_min is not None or evidence is not None:
        required.add(tmap["T1"])
    if evidence is not None:
        required.update(screens)
    if passport["background"]["status"] == "known":
        required.update(bg_names)
    for v, i, _ in branches:
        location = journal["channels"].get(v, {}).get("location", "")
        if any("force" in n.lower().replace("-", "_").split("_") or n.lower() == "uforce" for n in (v, location)):
            raise ValueError(f"force voltage cannot be a heater-sense input:{v}")
        if location.lower() == "heater_source":
            raise ValueError(f"source voltage cannot be a heater-sense input:{v}")
        units.update({v: "V", i: "A"})
        required.update((v, i))
    wiring_reasons = (
        _wiring_reasons(journal, passport, required, _section(evidence, "wiring"))
        if evidence is not None else ()
    )
    grouped = {n: [] for n in units}
    for row in journal["records"]:
        if row["channel"] in grouped:
            grouped[row["channel"]].append(row)
    traces = {n: _trace(journal, n, unit, grouped[n],
                        allow_unvalidated_aperture=allow_unvalidated_aperture,
                        respect_declared_max_gap=respect_declared_max_gap)
              for n, unit in units.items()}
    indexed = {**journal, "_series_index": {n: (grouped[n], trace.t) for n, trace in traces.items()}}
    forward_jumps = [
        j for j in _forward_jumps(journal)
        if j.get("channel") in required and j.get("channel") != "Tf_check"
    ]
    if plateaus is None:
        t2_span_cap = range_limit_k if t2_range_limit_k is None else t2_range_limit_k
        slope_limits = [t1_slope_limit_k_min if (n == tmap["T1"] and n not in core) else slope_limit_k_min
                        for n in auto_temp]
        range_limits = [math.inf if (n == tmap["T1"] and n not in core)
                        else (t2_span_cap if n == tmap["T2"] else range_limit_k)
                        for n in auto_temp]
        bounds = _auto_windows({n: traces[n] for n in units if n in required}, auto_temp, branches,
                               passport["start_s"], passport["end_s"], min_duration_s,
                               slope_limits, range_limits, forward_jumps=forward_jumps)
        source = "automatic"
        bounds = [(a, b, None) for a, b in bounds]
    else:
        bounds = []
        for pair in plateaus:
            nominal_id = None
            if isinstance(pair, dict):
                nominal_id = pair.get("nominal_id")
                if nominal_id is not None and (not isinstance(nominal_id, str) or not nominal_id.strip()):
                    raise ValueError("nominal_id must be a nonempty string")
                pair = (pair.get("start_s"), pair.get("end_s"))
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each manual plateau must be an (a_s, b_s) pair")
            a, b = (oracle.finite(value, "manual_plateau_time_s") for value in pair)
            if b <= a:
                raise ValueError("manual plateau requires a_s < b_s")
            bounds.append((a, b, nominal_id))
        bounds.sort(key=lambda pair: pair[:2])
        source = "manual"
    vac_name = ("P_vac" if journal["channels"].get("P_vac", {}).get("unit") == "Pa"
                else next((n for n, meta in journal["channels"].items() if meta.get("unit") == "Pa"), None))
    vacuum_trace = channel_trace(journal, vac_name) if vac_name is not None else None
    rows = [_summarize(indexed, passport, traces, sources, required, objects, branches, a, b,
                       min_duration_s, slope_limit_k_min, range_limit_k, source,
                       t1_slope_limit=t1_slope_limit_k_min, t2_range_limit=t2_range_limit_k,
                       vacuum_trace=vacuum_trace, forward_jumps=forward_jumps, evidence=evidence,
                       wiring_reasons=wiring_reasons, nominal_id=nominal_id) for a, b, nominal_id in bounds]
    if source != "manual":
        if not include_rejected:
            rows = [row for row in rows if row["is_stationary_candidate"]]
        else:
            t2_span_cap = range_limit_k if t2_range_limit_k is None else t2_range_limit_k
            t2_trace = traces.get(tmap["T2"])
            short_min_s = _SHORT_DWELL_MIN_FRAC * min_duration_s
            dwells = _power_dwell_segments(
                traces, branches, passport["start_s"], passport["end_s"], short_min_s
            )
            extra_rows = []
            for seg_a, seg_b, seg_power_w in dwells:
                if any(min(seg_b, r["end_s"]) - max(seg_a, r["start_s"]) > _EPS_S for r in rows):
                    continue
                if seg_b - seg_a + _EPS_S >= min_duration_s:
                    cand = _pick_rejected_shelf_window(
                        t2_trace, seg_a, seg_b, min_duration_s, seg_power_w, slope_limit_k_min, t2_span_cap
                    )
                    if cand is None:
                        continue
                    ca, cb = cand
                else:
                    if _is_zero_power_cooldown_sweep(
                        t2_trace, seg_a, seg_b, seg_power_w, slope_limit_k_min, t2_span_cap
                    ):
                        continue
                    ca, cb = seg_a, seg_b
                extra_rows.append(_summarize(
                    indexed, passport, traces, sources, required, objects, branches, ca, cb,
                    min_duration_s, slope_limit_k_min, range_limit_k, source,
                    t1_slope_limit=t1_slope_limit_k_min, t2_range_limit=t2_range_limit_k,
                    vacuum_trace=vacuum_trace, forward_jumps=forward_jumps, evidence=evidence,
                    wiring_reasons=wiring_reasons,
                ))
            rows.extend(extra_rows)
            rows.sort(key=lambda row: (row["start_s"], row["end_s"]))
    prev_power = None
    for index, row in enumerate(rows, start=1):
        row["plateau_id"] = f"plateau-{index:03d}"
        if row["status"] == "accepted" and row["P_heater_mean_W"] is not None:
            power = row["P_heater_mean_W"]
            if prev_power is None:
                row["direction"] = "initial"
            elif abs(power - prev_power) <= max(0.02 * max(abs(power), abs(prev_power)), 0.02):
                row["direction"] = "repeat"
            else:
                row["direction"] = "up" if power > prev_power else "down"
            prev_power = power
    _include_repeatability(rows)
    return rows


def sensor_window_balance(journal, passport, windows, *, allow_unvalidated_aperture=False,
                          respect_declared_max_gap=False):
    """Diagnostic sensor-only (E_h - dH_parts)/L on windows when field_correction/aperture blocks oracle.

    Never claims validated q_c or replaces tools/contact_flow/analyze.py. Returns
    ``{window_id: value_W}`` only when all parts have confirmed masses and models.
    """
    oracle = _oracle()
    journal = normalize_aperture_assumption(journal)
    parts = passport["parts"]
    if not parts or any(p.get("mass_kg") is None or p.get("model") is None or p["temperature_channel"] == "Tf_check"
                        for p in parts):
        return {}, []
    branches = [(b["voltage_channel"], b["current_channel"], b["current_sign"]) for b in passport["branches"]]
    temp_names = list(dict.fromkeys([*(p["temperature_channel"] for p in parts), passport["temperatures"]["T2"]]))
    units = {n: "K" for n in temp_names}
    for v, i, _ in branches:
        units[v], units[i] = "V", "A"
    grouped = {n: [] for n in units}
    for row in journal["records"]:
        if row["channel"] in grouped:
            grouped[row["channel"]].append(row)
    traces = {n: _trace(journal, n, unit, grouped[n],
                        allow_unvalidated_aperture=allow_unvalidated_aperture,
                        respect_declared_max_gap=respect_declared_max_gap)
              for n, unit in units.items()}
    indexed = {**journal, "_series_index": {n: (grouped[n], trace.t) for n, trace in traces.items()}}
    limitations = sorted({
        *(note for tr in traces.values() for note in tr.aperture_limitations),
        *(f"cadence_gap_policy_relaxed:{tr.name}" for tr in traces.values() if tr.gap_policy_relaxed),
    })
    forward_jumps = [
        j for j in _forward_jumps(journal)
        if j.get("channel") in units and j.get("channel") != "Tf_check"
    ]
    electrical = [n for v, i, _ in branches for n in (v, i)]
    values = {}
    for row in windows:
        a, b = row["a_s"], row["b_s"]
        length = b - a
        if length <= 0 or _overlapping_forward_jumps(forward_jumps, a, b):
            continue
        try:
            data = {n: _window_series(indexed, traces[n], a, b) for n in units}
            k = _knots([data[n] for n in electrical], a, b)
            dt = np.diff(k)
            power, _, _, physical = _power({n: data[n].cell_values(k)[0] for n in electrical}, branches)
            if not physical.all():
                continue
            eh = float(dt @ (power @ _GAUSS_W))
            dh = 0.0
            for part in parts:
                h = oracle.enthalpy(part["model"], data[part["temperature_channel"]].at(np.array([a, b])))
                dh += float(part["mass_kg"] * (h[1] - h[0]))
            t2_mean = _temp_stats(data[passport["temperatures"]["T2"]], a, b)["mean_K"]
            values[row["window_id"]] = ((eh - dh) / length, t2_mean)
        except (oracle.NotDetermined, ValueError, FloatingPointError):
            continue
    return values, limitations
