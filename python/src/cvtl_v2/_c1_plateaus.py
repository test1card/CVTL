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

_EPS_S = 1e-10  # contact_flow measurement-gap tolerance
_ZERO_POWER_NOISE_TOL_W = 1e-4  # 0.1 mW ADC zero-offset floor on OFF / 0 W heater branches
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
    aperture_limitation: str | None = None

    def cell_values(self, knots):
        """One-sided reconstructions of the left and right sides of each cell."""
        if self.fault or len(self.t) < 2:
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
        """Return actual unbridged raw gap spans, and timestamped bad records."""
        lo = max(0, np.searchsorted(self.t, a, side="right") - 1)
        hi = min(len(self.t) - 1, np.searchsorted(self.t, b, side="left"))
        gaps = [{"channel": self.name, "a_s": float(self.t[i]), "b_s": float(self.t[i + 1]),
                 "reason": "measurement_gap"} for i in np.flatnonzero(self.gap[lo:hi]) + lo]
        gaps += [{"channel": self.name, "a_s": float(self.t[i]), "b_s": float(self.t[i]),
                  "reason": "bad_quality_or_aperture"}
                 for i in np.flatnonzero(~self.point_ok[lo:hi + 1]) + lo]
        return gaps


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


def _trace(journal, name, unit, rows, *, allow_unvalidated_aperture=False):
    c = journal["channels"].get(name)
    fault = None
    limitation = None
    model = c["aperture_model"] if c else None
    if c is None:
        fault = "missing_channel"
    elif c["unit"] != unit:
        fault = "channel_unit_mismatch"
    elif model not in {"point", "effective_midpoint"}:
        fault = "unknown_aperture"
    elif model == "effective_midpoint":
        cal = journal["snapshot"].get("calibration", {})
        ap = cal.get("aperture")
        has_assumption = bool(
            cal.get("aperture_assumption")
            or (isinstance(ap, dict) and ap.get("aperture_assumption"))
        )
        if not has_assumption:
            fault = "unqualified_effective_aperture"
        elif journal["origin"]["kind"] != "test_only":
            if allow_unvalidated_aperture:
                limitation = f"finite_aperture_response_and_timing_not_validated:{name}"
            else:
                fault = "finite_aperture_response_and_timing_not_validated"
    t = np.asarray([r["t_s"] for r in rows], dtype=float)
    y = np.asarray([r["value"] if r["quality"] == "good" else np.nan for r in rows], dtype=float)
    good = np.isfinite(y)
    if model == "point":
        good &= np.fromiter((r["aperture_start_s"] == r["t_s"] == r["aperture_end_s"] for r in rows), bool)
    respect_max_gap = bool(allow_unvalidated_aperture and journal["origin"]["kind"] != "test_only")
    max_gap = channel_gap_limit_s(journal, name, t, respect_declared_max_gap=respect_max_gap) if c else 0.
    return _Trace(name, t, y, bool(c and c["reconstruction"] == "previous"), good,
                  np.diff(t) > max_gap, fault, limitation)


def _window_series(journal, trace, a, b):
    oracle = _oracle()
    if trace.fault:
        raise oracle.NotDetermined(f"{trace.fault}:{trace.name}")
    if trace.aperture_limitation is None:
        t, y, previous, _ = oracle.series(journal, trace.name, a, b, math.inf)
    else:
        if len(trace.t) == 0 or a < trace.t[0] or (not trace.previous and b > trace.t[-1]):
            raise oracle.NotDetermined(f"missing_endpoint:{trace.name}")
        lo = max(0, int(np.searchsorted(trace.t, a, side="right")) - 1)
        hi = min(len(trace.t) - 1, int(np.searchsorted(trace.t, b, side="left")))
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
                  np.zeros(len(t) - 1, dtype=bool), None, trace.aperture_limitation)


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


def _auto_windows(traces, temp, branches, start, end, duration, slope_limits, range_limits):
    if end - start + _EPS_S < duration:
        return []
    slope_limits = np.asarray(slope_limits, dtype=float)
    range_limits = np.asarray(range_limits, dtype=float)
    k = _knots(traces.values(), start, end)
    cells, good = {}, np.ones(len(k) - 1, dtype=bool)
    for n, trace in traces.items():
        cells[n], cell_ok = trace.cell_values(k)
        good &= cell_ok
    power, plow, phigh, physical = _power(cells, branches)
    good &= physical
    # Work in contiguous channels' joint support. No sums bridge a bad row/gap.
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

        def passes(a, b, t=t, moments=moments, ranges=ranges, right_values=right_values):
            width = (t[b] - t[a])[:, None]
            sums = moments[b] - moments[a]
            mean_t = (t[b] + t[a])[:, None] / 2
            slopes = (sums[:, len(temp):-1] - mean_t * sums[:, :len(temp)]) * 720 / width**3
            spans = ranges.spans(a, b, np.column_stack([right_values[b], np.zeros(len(b))]))
            return ((np.abs(slopes) <= slope_limits[None, :] + 1e-10).all(axis=1)
                    & (spans[:, :-1] <= range_limits[None, :] + 1e-12).all(axis=1)
                    & (spans[:, -1] <= np.maximum(0.02 * sums[:, -1] / width[:, 0], 0.01) + 1e-12))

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


def _temp_stats(trace, a, b):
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
    return {"mean_K": float(left[0] + mean_centered), "std_K": math.sqrt(variance),
            "slope_K_min": float(slope), "span_K": high - low, "min_K": low, "max_K": high}


def _summarize(journal, passport, traces, sources, required, objects, branches, a, b,
               duration, slope_limit, range_limit, source, *, t1_slope_limit=None, t2_range_limit=None,
               vacuum_trace=None):
    oracle = _oracle()
    length = b - a
    reasons, issues, data, temperature = [], {}, {}, {}
    if length + _EPS_S < duration:
        reasons.append("shorter_than_minimum_duration")
    if a < passport["start_s"] or b > passport["end_s"]:
        reasons.append("outside_passport_bounds")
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
            if abs(stats["slope_K_min"]) > slope_limit + 1e-10:
                reasons.append(f"temperature_slope_exceeds_limit:{n}")
            if stats["span_K"] > span_cap + 1e-12:
                reasons.append(f"temperature_span_exceeds_limit:{n}")
    if t1_slope_limit is not None:
        t1_stats = temperature.get(tmap["T1"])
        if t1_stats is None:
            if not any(r.endswith(f":{tmap['T1']}") for r in reasons):
                reasons.append(f"missing_t1_for_gate:{tmap['T1']}")
        elif abs(t1_stats["slope_K_min"]) > t1_slope_limit + 1e-10:
            reasons.append(f"temperature_slope_exceeds_limit:{tmap['T1']}")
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
    aperture_notes = sorted({tr.aperture_limitation for tr in data.values() if tr.aperture_limitation})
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
    out = {"plateau_id": None, "direction": None, "start_s": a, "end_s": b, "duration_s": length,
           "T2_mean_K": (t2 or {}).get("mean_K"), "T2_sd_K": (t2 or {}).get("std_K"),
           "T1_mean_K": (t1 or {}).get("mean_K"), **{f"{n}_mean_K": v for n, v in copper.items()},
           "delta_T_cu_K": hot - tail if hot is not None and tail is not None else None,
           "P_heater_mean_W": mean, "P_heater_sd_W": std,
           "P_vac_mean_Pa": p_vac_mean, "P_vac_max_Pa": p_vac_max,
           "dH_residual_mW": 1000 * abs(measured_residual) if measured_residual is not None else None,
           "dH_status": budget["dH_status"], "qc_window_mean_W": budget["qc_window_mean_W"],
           "screens_mean_K": screens, "source": source, "status": "rejected" if reasons else "accepted",
           "aperture_limitations": aperture_notes,
           "run_id": journal["run_id"], "a_s": a, "b_s": b, "L_s": length,
           "is_stationary_candidate": not reasons, "reasons": reasons, "origin_kind": journal["origin"]["kind"],
           "P_heater_ptp_W": span, "power_mean_W": mean, "power_std_W": std, "power_ptp_W": span,
           "object_temperatures": {n: temperature[n] for n in objects},
           "screen_conditions": screens,
           "screen_statistics": {n: temperature[n] for n in tmap["screens"]},
           "channel_issues": issues, "gap_spans": sorted(
               (span for trace in traces.values() for span in trace.issue_spans(a, b)),
               key=lambda span: (span["a_s"], span["b_s"], span["channel"])),
           **budget}
    for role in ("Tf", "T2", "T1"):
        for key in ("mean_K", "std_K", "slope_K_min", "span_K", "min_K", "max_K"):
            out[f"{role}_{key}"] = (temperature[tmap[role]] or {}).get(key)
    return out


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
                               t2_range_limit_k=None, allow_unvalidated_aperture=False):
    """Return ascending plateau rows from public journal/passport v1 inputs.

    Automatic rows are nonoverlapping observational candidates. Supplying a
    list of (a_s,b_s) pairs bypasses selection but not validation; rejected
    candidates are returned with reasons. ``status=accepted`` refers only to the
    observable cuts. ``delta_T_cu_K`` is the hot-minus-tail mean difference;
    ``dH_residual_mW`` is the magnitude of the signed complete or known-parts
    storage rate. Ranges are closed for temperatures and right-open for power,
    so an electrical step at b starts the next window.
    """
    oracle = _oracle()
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
    sources = list(dict.fromkeys([*core, tmap["Tf"], tmap["T1"], *tmap["screens"], *bg_names]))
    units = {n: "K" for n in sources}
    required = set(core)
    if t1_slope_limit_k_min is not None:
        required.add(tmap["T1"])
    if passport["background"]["status"] == "known":
        required.update(bg_names)
    for v, i, _ in branches:
        location = journal["channels"].get(v, {}).get("location", "")
        if any("force" in n.lower().replace("-", "_").split("_") or n.lower() == "uforce" for n in (v, location)):
            raise ValueError(f"force voltage cannot be a heater-sense input:{v}")
        units.update({v: "V", i: "A"})
        required.update((v, i))
    grouped = {n: [] for n in units}
    for row in journal["records"]:
        if row["channel"] in grouped:
            grouped[row["channel"]].append(row)
    traces = {n: _trace(journal, n, unit, grouped[n], allow_unvalidated_aperture=allow_unvalidated_aperture)
              for n, unit in units.items()}
    indexed = {**journal, "_series_index": {n: (grouped[n], trace.t) for n, trace in traces.items()}}
    if plateaus is None:
        t2_span_cap = range_limit_k if t2_range_limit_k is None else t2_range_limit_k
        slope_limits = [t1_slope_limit_k_min if (n == tmap["T1"] and n not in core) else slope_limit_k_min
                        for n in auto_temp]
        range_limits = [math.inf if (n == tmap["T1"] and n not in core)
                        else (t2_span_cap if n == tmap["T2"] else range_limit_k)
                        for n in auto_temp]
        bounds = _auto_windows({n: traces[n] for n in units if n in required}, auto_temp, branches,
                               passport["start_s"], passport["end_s"], min_duration_s,
                               slope_limits, range_limits)
        source = "automatic"
    else:
        bounds = []
        for pair in plateaus:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each manual plateau must be an (a_s, b_s) pair")
            a, b = (oracle.finite(value, "manual_plateau_time_s") for value in pair)
            if b <= a:
                raise ValueError("manual plateau requires a_s < b_s")
            bounds.append((a, b))
        bounds.sort()
        source = "manual"
    vac_name = ("P_vac" if journal["channels"].get("P_vac", {}).get("unit") == "Pa"
                else next((n for n, meta in journal["channels"].items() if meta.get("unit") == "Pa"), None))
    vacuum_trace = channel_trace(journal, vac_name) if vac_name is not None else None
    rows = [_summarize(indexed, passport, traces, sources, required, objects, branches, a, b,
                       min_duration_s, slope_limit_k_min, range_limit_k, source,
                       t1_slope_limit=t1_slope_limit_k_min, t2_range_limit=t2_range_limit_k,
                       vacuum_trace=vacuum_trace) for a, b in bounds]
    if source != "manual":
        rows = [row for row in rows if row["is_stationary_candidate"]]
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
    return rows


def sensor_window_balance(journal, passport, windows, *, allow_unvalidated_aperture=False):
    """Diagnostic sensor-only (E_h - dH_parts)/L on windows when field_correction/aperture blocks oracle.

    Never claims validated q_c or replaces tools/contact_flow/analyze.py. Returns
    ``{window_id: value_W}`` only when all parts have confirmed masses and models.
    """
    oracle = _oracle()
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
    traces = {n: _trace(journal, n, unit, grouped[n], allow_unvalidated_aperture=allow_unvalidated_aperture)
              for n, unit in units.items()}
    indexed = {**journal, "_series_index": {n: (grouped[n], trace.t) for n, trace in traces.items()}}
    limitations = sorted({tr.aperture_limitation for tr in traces.values() if tr.aperture_limitation})
    electrical = [n for v, i, _ in branches for n in (v, i)]
    values = {}
    for row in windows:
        a, b = row["a_s"], row["b_s"]
        length = b - a
        if length <= 0:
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
