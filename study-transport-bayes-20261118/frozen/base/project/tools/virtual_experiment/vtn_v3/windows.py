"""Blind all-window calorimetry and separate comparison against sealed estimates."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tools.virtual_experiment.vtn_v3.dynamics import pilot
from model import STEFAN_BOLTZMANN


NODES = ("stage1", "stage2", "fixture")
STEP_S = pilot.OBS_STEP_S
DURATIONS = pilot.DURATIONS
TIME_EPS_S = 1e-9
MAX_GAP_S = .8
MAX_ENDPOINT_DISTANCE_S = .4
FIXTURE_AREA_MAX_M2 = 1.09e-4
UNCERTAINTY_METHOD = "linear_O0_instrument_plus_independent_physical_box"
REASON_BITS = {
    "temperature_no_bracket": 1,
    "temperature_too_few_samples": 2,
    "temperature_gap": 4,
    "temperature_endpoint_distance": 8,
    "electrical_no_bracket": 16,
    "electrical_too_few_samples": 32,
    "electrical_gap": 64,
    "electrical_endpoint_distance": 128,
    "storage_domain": 256,
}


def _linear_integral(a, b, dt):
    return (a + b) * dt / 2


def _radiation_integral(a, b, dt):
    """Exactly integrate background radiation per square metre on a linear T segment."""
    fourth_mean = (a**4 + a**3*b + a*a*b*b + a*b**3 + b**4) / 5
    return STEFAN_BOLTZMANN * (300.**4 - fourth_mean) * dt


def _radiation_derivative_integral(a, b, dt):
    return -STEFAN_BOLTZMANN * (a**3 + a*a*b + a*b*b + b**3) * dt


@dataclass
class _Trace:
    time: np.ndarray
    value: np.ndarray
    delivery: np.ndarray

    @classmethod
    def from_samples(cls, time, value, delivery, valid):
        valid = valid & np.isfinite(value) & np.isfinite(delivery) & (delivery >= time)
        return cls(time[valid], value[valid], delivery[valid])

    def integral(self, at, segment):
        left = np.searchsorted(self.time, at, side="right") - 1
        left = left.clip(min=0)
        integral = segment(self.value[:-1], self.value[1:], np.diff(self.time))
        cumulative = np.r_[0., np.cumsum(integral)]
        return cumulative[left] + segment(self.value[left], np.interp(at, self.time, self.value),
                                          at - self.time[left])

    def stats(self, begin, end, *, thermal=False):
        n = len(begin)
        result = {key: np.full(n, np.nan) for key in (
            "begin", "end", "mean", "min", "max", "delivery", "oldest", "gap", "integral",
            "radiation", "radiation_derivative", "noise_begin", "noise_end",
        )}
        if not len(self.time):
            return result, np.full(n, 3, dtype=np.uint8)
        time = self.time
        first = np.searchsorted(time, begin - TIME_EPS_S)
        last = np.searchsorted(time, end + TIME_EPS_S, side="right") - 1
        left = np.searchsorted(time, begin + TIME_EPS_S, side="right") - 1
        right = np.searchsorted(time, end - TIME_EPS_S)
        bracketed = (left >= 0) & (right < len(time))
        count = last - first + 1
        reason = (~bracketed).astype(np.uint8) | (2 * (count < 3)).astype(np.uint8)
        positions = np.flatnonzero(bracketed)
        if not len(positions):
            return result, reason
        left, right = left[positions], right[positions]
        begin, end = begin[positions], end[positions]
        # The only candidate interior knots are the recorded usable samples inside the span.
        # Grouping by sample count bounds memory even when large stretches are missing.
        for size in np.unique(right - left):
            group = np.flatnonzero(right - left == size)
            for offset in range(0, len(group), 4096):
                part = group[offset:offset + 4096]
                rows = positions[part]
                indexes = left[part, None] + np.arange(size + 1)
                largest_gap = np.max(np.diff(time[indexes], axis=1), axis=1, initial=0.)
                reason[rows] |= (4 * (largest_gap > MAX_GAP_S + TIME_EPS_S)).astype(np.uint8)
                lp = indexes[:, 0]
                rp = indexes[:, -1]
                # At exact boundary knots only that one sample is required for the endpoint.
                exact_a = np.abs(time[lp] - begin[part]) <= TIME_EPS_S
                exact_b = np.abs(time[rp] - end[part]) <= TIME_EPS_S
                ap = np.where(exact_a, lp, lp + 1).clip(max=len(time)-1)
                bp = np.where(exact_b, rp, rp - 1).clip(min=0)
                endpoint_distance = np.maximum.reduce((begin[part] - time[lp],
                                                       time[ap] - begin[part],
                                                       end[part] - time[bp],
                                                       time[rp] - end[part]))
                reason[rows] |= (8 * (endpoint_distance > MAX_ENDPOINT_DISTANCE_S
                                       + TIME_EPS_S)).astype(np.uint8)
                result["gap"][rows] = largest_gap
                result["delivery"][rows] = self.delivery[indexes].max(axis=1)
                result["oldest"][rows] = time[lp]
                usable = reason[rows] == 0
                good = rows[usable]
                if not len(good):
                    continue
                knots = indexes[usable]
                starts, ends = begin[part][usable], end[part][usable]
                value_a = np.interp(starts, time, self.value)
                value_b = np.interp(ends, time, self.value)
                interior = (time[knots] >= starts[:, None]) & (time[knots] <= ends[:, None])
                result["begin"][good], result["end"][good] = value_a, value_b
                result["min"][good] = np.minimum(np.minimum(value_a, value_b),
                    np.min(self.value[knots], where=interior, initial=np.inf, axis=1))
                result["max"][good] = np.maximum(np.maximum(value_a, value_b),
                    np.max(self.value[knots], where=interior, initial=-np.inf, axis=1))
                for key, positions_, before, after, exact in (
                    ("noise_begin", starts, lp, ap, exact_a),
                    ("noise_end", ends, bp, rp, exact_b),
                ):
                    lo, hi = time[before[usable]], time[after[usable]]
                    frac = (positions_ - lo) / np.where(lo == hi, 1., hi - lo)
                    result[key][good] = np.where(exact[usable], 1., (1-frac)**2 + frac**2)
        good = reason[positions] == 0
        rows = positions[good]
        starts, ends = begin[good], end[good]
        segments = {"integral": _linear_integral}
        if thermal:
            segments.update(radiation=_radiation_integral,
                            radiation_derivative=_radiation_derivative_integral)
        for key, segment in segments.items():
            right, left = np.split(self.integral(np.r_[ends, starts], segment), 2)
            result[key][rows] = right - left
        result["mean"][rows] = result["integral"][rows] / (ends - starts)
        return result, reason


def _grid(values):
    time = np.asarray(values, dtype=np.float64)
    if time.ndim != 1 or not np.allclose(time, np.arange(len(time))*STEP_S,
                                        atol=TIME_EPS_S, rtol=0.):
        raise ValueError("Window endpoints require the absolute 0.4 s observation grid")
    return time


def _storage(stats, grid, table, capacity, begin, end):
    a, b = stats["begin"], stats["end"]
    h = np.interp(b, grid, table, left=np.nan, right=np.nan) - np.interp(
        a, grid, table, left=np.nan, right=np.nan)
    ca, cb = np.interp(a, grid, capacity), np.interp(b, grid, capacity)
    wb = np.minimum(end / pilot.COMMON_S, 1.)
    wa = np.minimum(begin / pilot.COMMON_S, 1.)
    return h, ca - cb, ca * wa - cb * wb, ca**2*stats["noise_begin"] + cb**2*stats["noise_end"]


def _balances(stats, electrical, copper, storage, calibration, begin, end):
    mass2 = calibration["mass_kg"]["stage2"]
    area2 = calibration["cases"]["loaded"]["stage2_area_m2"]
    h2, s2, d2, n2 = _storage(stats["stage2"], storage.grid_k, mass2*storage.enthalpy,
                             mass2*storage.heat_capacity, begin, end)
    hf, sf, df, nf = _storage(stats["fixture"], copper.grid_k, pilot.FIXTURE_KG*copper.enthalpy,
                             pilot.FIXTURE_KG*copper.heat_capacity, begin, end)
    heater = electrical["integral"]
    stage2_bg = area2 * stats["stage2"]["radiation"]
    fixture_bg = np.where(np.isfinite(stats["fixture"]["radiation"]), 0., np.nan)
    fixture_bg_max = FIXTURE_AREA_MAX_M2 * stats["fixture"]["radiation"]
    q_contact_j = heater + fixture_bg - hf
    q2_j = q_contact_j + stage2_bg - h2
    # Fixed-record physical budgets are linear and independent in the declared parameters.
    fixture_storage = .10 * np.abs(hf)
    stage2_storage = .10 * np.abs(h2)
    stage2_area = np.abs(stage2_bg)
    fixture_area_low = np.minimum(fixture_bg_max, 0.)
    fixture_area_high = np.maximum(fixture_bg_max, 0.)
    # Common T bias and drift are shared across nodes and both window endpoints.
    # Bound the small radiation drift/noise terms separately using their maximum response.
    radiation_sensitivity = area2*stats["stage2"]["radiation_derivative"]
    stage2_sensitivity = s2 + radiation_sensitivity
    electrical_scale = np.abs(heater) * ((1.0025**2 - 1.) + 2*np.sqrt(2)*.0005)
    qc_instrument = (electrical_scale + .005*np.abs(df)
                     + 2*np.sqrt((.005**2+.009**2)*sf**2 + .002**2*nf))
    q2_instrument = (electrical_scale + .005*(np.abs(df+d2)+np.abs(radiation_sensitivity))
                      + .004*np.abs(radiation_sensitivity)
                      + 2*np.sqrt(.005**2*(sf+stage2_sensitivity)**2
                                  + .009**2*(sf**2+stage2_sensitivity**2) + .002**2*(nf+n2)))
    duration = end - begin
    return {
        "Q2_est_w": q2_j / duration, "qc_est_w": q_contact_j / duration,
        "Q2_lower_w": (q2_j - q2_instrument - fixture_storage - stage2_storage
                       - stage2_area + fixture_area_low) / duration,
        "Q2_upper_w": (q2_j + q2_instrument + fixture_storage + stage2_storage
                       + stage2_area + fixture_area_high) / duration,
        "qc_lower_w": (q_contact_j - qc_instrument - fixture_storage + fixture_area_low) / duration,
        "qc_upper_w": (q_contact_j + qc_instrument + fixture_storage + fixture_area_high) / duration,
        "heater_observed_energy_j": heater, "delta_Hstage2_est_j": h2, "delta_Hfixture_est_j": hf,
        "fixture_bg_est_energy_j": fixture_bg, "stage2_delta_bg_est_energy_j": stage2_bg,
        "Q2_instrument_radius_w": q2_instrument / duration,
        "qc_instrument_radius_w": qc_instrument / duration,
        "stage2_storage_radius_j": stage2_storage, "fixture_storage_radius_j": fixture_storage,
        "stage2_bg_radius_j": stage2_area, "fixture_bg_deviation_low_j": fixture_area_low,
        "fixture_bg_deviation_high_j": fixture_area_high,
    }


def estimate(observations, calibration):
    """Every complete time window, with one public nominal calibration and no truth input."""
    if calibration["profile"] != "test_only":
        raise ValueError("The v3 estimator requires the test_only calibration")
    time = _grid(observations["time_s"])
    copper = pilot.EqualContacts()
    storage = pilot.continued_storage(copper, calibration["mass_kg"]["stage2"],
                                      calibration["stage2_extra_capacity_j_k"])
    temperature = {node: _Trace.from_samples(time, observations[f"{node}_k"],
                   observations["temperature_delivery_s"], observations.get(f"{node}_valid", True))
                   for node in NODES}
    voltage, current = observations["voltage_v"], observations["current_a"]
    power = _Trace.from_samples(time, voltage*current, observations["iv_delivery_s"],
                                (voltage >= 0.) & (current >= 0.) & observations.get("iv_valid", True))
    tables = []
    for seconds in DURATIONS:
        ticks = round(seconds / STEP_S)
        end_tick = np.arange(ticks, len(time), dtype=np.int64)
        begin, end = time[end_tick-ticks], time[end_tick]
        measured = {node: trace.stats(begin, end, thermal=(node != "stage1"))
                    for node, trace in temperature.items()}
        stats = {node: entry[0] for node, entry in measured.items()}
        electrical, electrical_reason = power.stats(begin, end)
        temp_reason = np.bitwise_or.reduce([entry[1] for entry in measured.values()])
        reason = temp_reason.astype(np.uint16) | (electrical_reason.astype(np.uint16) << 4)
        balances = _balances(stats, electrical, copper, storage, calibration, begin, end)
        storage_bad = ((temp_reason == 0) & (~np.isfinite(balances["delta_Hstage2_est_j"])
                                            | ~np.isfinite(balances["delta_Hfixture_est_j"])))
        reason[storage_bad] |= REASON_BITS["storage_domain"]
        valid = reason == 0
        t_ready = np.maximum.reduce([entry["delivery"] for entry in stats.values()])
        ready = np.maximum(t_ready, electrical["delivery"])
        t_oldest = np.minimum.reduce([entry["oldest"] for entry in stats.values()])
        table = dict(duration_tick=np.full(len(end), ticks, dtype=np.uint8), end_tick=end_tick,
                     begin_s=begin, end_s=end, duration_s=end-begin, delivery_s=ready,
                     quality_valid=valid, quality_reason_bits=reason,
                     temperature_aperture_valid=temp_reason == 0,
                     electrical_aperture_valid=electrical_reason == 0,
                     max_temperature_age_s=ready-t_oldest,
                     max_electrical_age_s=ready-electrical["oldest"],
                     max_temperature_gap_s=np.maximum.reduce([entry["gap"] for entry in stats.values()]),
                     max_electrical_gap_s=electrical["gap"])
        # Preserve defined partial components even when the combined result is invalid.
        for key, value in balances.items():
            combined = key.startswith(("Q2_", "qc_"))
            table[key] = np.where(valid, value, np.nan) if combined else value
        for node, values in stats.items():
            for stat in ("begin", "end", "mean", "min", "max"):
                table[f"{node}_observed_{stat}_k"] = values[stat]
        tables.append(table)
    return {key: np.concatenate([table[key] for table in tables]) for key in tables[0]}


def comparison(estimated, truth):
    """Use exact shared boundaries for the truth join after the caller verifies the seal."""
    end, ticks = estimated["end_tick"], estimated["duration_tick"]
    start = end - ticks
    time = _grid(truth["time_s"])
    if (np.any(start < 0) or np.any(end >= len(time))
            or not np.array_equal(time[start], estimated["begin_s"])
            or not np.array_equal(time[end], estimated["end_s"])):
        raise ValueError("Truth grid and estimated-window boundaries differ")
    result = {key: estimated[key] for key in ("duration_tick", "end_tick", "begin_s",
                                              "end_s", "duration_s")}
    duration = estimated["duration_s"]
    for public, source in (
        ("Q2_true_window_w", "cooling_energy_j"), ("qc_true_window_w", "contact_energy_j"),
        ("true_heater_energy_j", "heater_energy_j"),
        ("true_stage2_delta_bg_energy_j", "stage2_radiation_energy_j"),
        ("true_fixture_bg_energy_j", "fixture_radiation_energy_j"),
        ("original_map_fraction", "map_original_time_s"),
    ):
        delta = truth[source][end] - truth[source][start]
        result[public] = delta / duration if public.endswith(("_w", "_fraction")) else delta
    nodes = [node for node in (*NODES, "vtn", "hidden") if f"{node}_integral_k_s" in truth]
    for node in nodes:
        temperature, integral = truth[f"{node}_k"], truth[f"{node}_integral_k_s"]
        for stat, values in (("begin", temperature[start]), ("end", temperature[end]),
                             ("mean", (integral[end]-integral[start])/duration)):
            result[f"{node}_true_{stat}_k"] = values
    map_codes = truth["map_bin_extension_codes"]
    map_result = np.zeros(len(end), dtype=np.uint8)
    for width in map(int, np.unique(ticks)):
        selected = ticks == width
        begin = start[selected]
        map_result[selected] = np.bitwise_or.reduce(sliding_window_view(map_codes[1:], width)[begin], axis=1)
        for node in nodes:
            for stat, reduce in (("min", np.min), ("max", np.max)):
                name = f"{node}_true_{stat}_k"
                if name not in result:
                    result[name] = np.full(len(end), np.nan)
                bins = truth[f"{node}_bin_{stat}_k"][1:]
                result[name][selected] = reduce(sliding_window_view(bins, width)[begin], axis=1)
    result["map_extension_codes"] = map_result
    if "command_transition_count" in truth:
        cumulative = truth["command_transition_count"]
        result["command_transition_count"] = cumulative[end] - cumulative[start]
    if "vtn_enthalpy_j" in truth:
        result["virtual_energy_begin_j"] = truth["vtn_enthalpy_j"][start]
        result["virtual_energy_end_j"] = truth["vtn_enthalpy_j"][end]
    if "vtn_true_mean_k" in result:
        result["virtual_mean_k"] = result["vtn_true_mean_k"]
    result.update(error_Q2_w=estimated["Q2_est_w"]-result["Q2_true_window_w"],
                  error_qc_w=estimated["qc_est_w"]-result["qc_true_window_w"],
                  temperature_coordinate_error_k=(estimated["stage2_observed_mean_k"]
                                                   - result["stage2_true_mean_k"]))
    for seconds in DURATIONS:
        selected = ticks == round(seconds / STEP_S)
        t2 = result["stage2_true_mean_k"][selected]
        if "first_pass_cooling" not in result:
            result["first_pass_cooling"] = np.zeros(len(end), dtype=bool)
        result["first_pass_cooling"][selected] = np.r_[True, np.diff(np.minimum.accumulate(t2)) < 0.] if len(t2) else []
    return result


def _temperature_gaps(record, valid):
    missing = []
    high = 300.
    for low, usable in zip(np.r_[record, 4.], np.r_[valid, False], strict=True):
        if low < high and not usable:
            if missing and missing[-1][1] == high:
                missing[-1][1] = float(low)
            else:
                missing.append([float(high), float(low)])
        high = low
    return missing


def _weighted_metrics(errors, weights):
    if not len(errors):
        return dict(mae_w=None, rms_w=None, bias_w=None, p95_abs_w=None, max_abs_w=None)
    absolute = np.abs(errors)
    order = np.argsort(absolute, kind="stable")
    cdf = np.cumsum(weights[order])
    return dict(mae_w=float(np.average(absolute, weights=weights)),
                rms_w=float(np.sqrt(np.average(errors**2, weights=weights))),
                bias_w=float(np.average(errors, weights=weights)),
                p95_abs_w=float(absolute[order[np.searchsorted(cdf, .95*cdf[-1])]]),
                max_abs_w=float(absolute.max()))


def trajectory_metrics(estimated, compared):
    """First-passage weights in K; omit invalid measure intervals without crossing their gaps."""
    results = {}
    for seconds in DURATIONS:
        rows = estimated["duration_tick"] == round(seconds / STEP_S)
        valid = estimated["quality_valid"][rows]
        t2 = compared["stage2_true_mean_k"][rows]
        record = np.clip(np.minimum.accumulate(t2), 4., 300.)
        # The initial segment and the interval beside an invalid row lack both endpoints.
        covered = valid & np.r_[False, valid[:-1]][:len(valid)]
        widths = -np.diff(np.r_[300., record])
        use = (widths > 0.) & covered
        weights = widths[use]
        gaps = _temperature_gaps(record, covered)
        q2 = _weighted_metrics(compared["error_Q2_w"][rows][use], weights)
        qc = _weighted_metrics(compared["error_qc_w"][rows][use], weights)
        error_t2 = np.abs(compared["temperature_coordinate_error_k"][rows][use])
        results[str(seconds)] = {
            **{f"Q2_{key}": value for key, value in q2.items()},
            **{f"qc_{key}": value for key, value in qc.items()},
            "temperature_mae_k": float(np.average(error_t2, weights=weights)) if len(weights) else None,
            "evaluated_temperature_span_k": float(weights.sum()),
            "missing_temperature_span_k": float(sum(high-low for high, low in gaps)),
            "missing_temperature_intervals_k": gaps,
            "window_count": int(rows.sum()), "valid_window_count": int(valid.sum()),
        }
    return results
