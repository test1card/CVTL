"""Independent truth-side evaluation for the VTN Bayesian heating study.

Only the external scorer imports this module.  Candidates never see truth or
anything computed from it (PROTOCOL.md §5, §9.7-§9.9).

Contract
--------
``evaluate_case(estimates, truth, summary, include_curves=True) -> dict``
    estimates : dict of 1-D arrays on the decision/availability grid (every
        2 s, ``time_s[0] == 0``): ``q_mean_W`` (Q2 posterior median),
        ``q_sd_W``, ``n_mean_W``, ``t1_K``, ``t2_K``, ``tf_K``,
        ``source_code`` (0 = prior, 1 = posterior).
    truth : dict of dense 0.4 s arrays from the frozen old engine:
        ``time_s``, ``stage2_k``, ``cooling_w`` (Q2 truth), plus
        ``stage1_k``, ``fixture_k``, optional ``hidden_k``, per-node
        enthalpy ``<node>_enthalpy_j`` and optional ``heater_energy_j``,
        ``heater_w``.
    summary : ``stop_time_s``, ``terminal_reason`` (``'observed_steady'`` or a
        failure string), ``zero_time_s`` (end of the zero-load ramp),
        ``observer_steady`` record.

    Returns a JSON-friendly dict (scalars/lists/bools only outside the optional
    ``curves`` block, which holds numpy arrays for the caller to serialise).
    Phase grids: cool = 3201 geomspace points 300->4 K; start = 0.4 s grid over
    [0, 60] s (151 points); tail = 10 s grid over [stop-1200, stop] (121 points).
    ``status`` is ``"complete"`` only when valid; ``A_cooldown`` aliases
    ``A_cool`` for callers that use the protocol's other spelling.

``aggregate_cases(case_results, baseline=None) -> dict``
    Requires exactly the 8 dev cases, all valid, before any score.  Computes
    ``t_median``, ``A_phase = sqrt(mean_case A_case_phase**2)``,
    ``A = max(A_cool, A_start, A_tail)`` and, with a baseline,
    ``joint = max(t_median/t_base, A/A_base)``.  Without a baseline the call is
    the baseline itself and returns ``score = 1.0`` only when valid.  Any
    invalid case yields the finite scheduler code ``1e6 + 1000*n_failed``
    labelled ``scheduler_failure`` (never an accuracy number).

``pareto_dominance`` / ``pareto_front``
    Dominance on time and all three phase errors; no candidate is dropped
    because its scalar is worse.

``paired_ci(best, baseline, ...)``
    Paired per-case confidence interval of ``best - baseline`` (upper bound
    below zero is evidence of improvement, PROTOCOL.md §9.15).

``optimality_assessment``
    Assembles the honest §9.15 fields; the global certificate is always False.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

SCHEMA_CASE = "evaluate_case/1"
SCHEMA_AGG = "aggregate_cases/1"
SCHEMA_PARETO = "pareto/1"

GRID_N, T_HIGH_K, T_LOW_K = 3201, 300.0, 4.0
T_GRID_K = np.geomspace(T_HIGH_K, T_LOW_K, GRID_N)
OBS_STEP_S, DECISION_S = 0.4, 2.0
START_S, TAIL_S, TAIL_STEP_S = 60.0, 1200.0, 10.0
ZERO_LOAD_MIN_S = 1200.0
BLOCK_S, BALANCE_SPAN_S = 10.0, 590.0
SLOPE_LIMIT_K_MIN, SPAN_LIMIT_K, BALANCE_LIMIT_W = 1e-3, 1e-2, 5e-3
DENOM_FLOOR_W, Z95 = 0.1, 1.959963984540054
DEV_CASES, FAILURE_BASE, FAILURE_PER_FAILED = 8, 1_000_000, 1000
PHYSICAL = ("stage1", "stage2", "fixture")
PARETO_KEYS = ("t_median_s", "A_cool", "A_start", "A_tail")
EST_SENSOR = {"stage1": "t1_K", "stage2": "t2_K", "fixture": "tf_K"}
PHASES = ("cool", "start", "tail")
ERROR_FORM = "mixed_scale: e=(qhat-Q_true)/max(|Q_true|,0.1 W)"


def _f(x):
    """numpy scalar -> float or None (JSON-friendly; never a fabricated value)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _reason(code, **detail):
    return {"code": code, **detail}


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _take(d, keys, reasons, tag):
    """Fetch equal-length required arrays; append reasons and return None on failure."""
    out = {}
    for k in keys:
        if k not in (d or {}) or d[k] is None:
            reasons.append(_reason(f"{tag}_missing", field=k))
            return None
        a = np.asarray(d[k], dtype=float).ravel()
        if a.size == 0:
            reasons.append(_reason(f"{tag}_empty", field=k))
            return None
        out[k] = a
    if len({a.size for a in out.values()}) != 1:
        reasons.append(_reason(f"{tag}_length_mismatch",
                               lengths=sorted({a.size for a in out.values()})))
        return None
    return out


def _optional(d, key, n, tag, reasons):
    if key not in (d or {}) or d[key] is None:
        return None
    a = np.asarray(d[key], dtype=float).ravel()
    if a.size != n:
        reasons.append(_reason(f"{tag}_length_mismatch", field=key, expected=int(n),
                               actual=int(a.size)))
        return None
    return a


def _estimates(estimates, reasons):
    keys = ("time_s", "q_mean_W", "q_sd_W", "n_mean_W", "t1_K", "t2_K", "tf_K", "source_code")
    a = _take(estimates, keys, reasons, "estimate")
    if a is None:
        return None
    t = a["time_s"]
    if abs(t[0]) > 1e-9:
        reasons.append(_reason("estimate_time_start", first_s=float(t[0])))
    if np.any(np.diff(t) <= 0):
        reasons.append(_reason("estimate_time_order"))
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(a["q_mean_W"])):
        reasons.append(_reason("estimate_nonfinite", field="q_mean_W"))
    return a


def _truth_arrays(truth, reasons):
    a = _take(truth, ("time_s", "stage2_k", "cooling_w"), reasons, "truth")
    if a is None:
        return None
    t = a["time_s"]
    if np.any(np.diff(t) <= 0):
        reasons.append(_reason("truth_time_order"))
    if not np.all(np.isfinite(a["stage2_k"])) or not np.all(np.isfinite(a["cooling_w"])):
        reasons.append(_reason("truth_nonfinite"))
    for k in ("stage1_k", "fixture_k", "hidden_k", "heater_energy_j", "heater_w", "command_w"):
        a[k] = _optional(truth, k, t.size, "truth", reasons)
    return a


def _summary_fields(summary, reasons):
    stop, zero = summary.get("stop_time_s"), summary.get("zero_time_s")
    terminal = summary.get("terminal_reason")
    try:
        stop = None if stop is None else float(stop)
        zero = None if zero is None else float(zero)
    except (TypeError, ValueError):
        reasons.append(_reason("summary_not_numeric"))
        stop = zero = None
    if stop is None or not math.isfinite(stop):
        reasons.append(_reason("summary_missing", field="stop_time_s"))
        stop = None
    if zero is None or not math.isfinite(zero):
        reasons.append(_reason("summary_missing", field="zero_time_s"))
        zero = None
    if not isinstance(terminal, str):
        reasons.append(_reason("summary_missing", field="terminal_reason"))
        terminal = None
    return stop, zero, terminal, summary.get("observer_steady")


def _crossing_indices(times_s, values_k):
    """First descending crossing index for every T_GRID_K level (no smoothing)."""
    running_min = np.minimum.accumulate(values_k)
    idx = np.searchsorted(-running_min, -T_GRID_K, side="left")
    return idx, idx < values_k.size


def _first_at_or_below(times_s, values, level):
    if not np.any(values <= level):
        return None
    running_min = np.minimum.accumulate(values)
    return float(times_s[int(np.searchsorted(-running_min, -level, side="left"))])


def _exact_index(times_s, wanted_s, tol=1e-6):
    """Index of an exact timestamp, else None (window boundaries must exist)."""
    j = int(np.searchsorted(times_s, wanted_s, side="left"))
    if j >= times_s.size or abs(float(times_s[j]) - wanted_s) > tol:
        return None
    return j


def _block_means(times_s, values, lo_s, hi_s):
    """Means over 10 s blocks of [lo_s, hi_s); returns means and per-block counts."""
    edges = lo_s + BLOCK_S * np.arange(61)
    means, counts = np.empty(60), np.empty(60, dtype=int)
    for b, (x, y) in enumerate(zip(edges[:-1], edges[1:])):
        m = (times_s >= x - 1e-9) & (times_s < y - 1e-9)
        counts[b] = int(np.count_nonzero(m))
        means[b] = float(values[m].mean()) if counts[b] else np.nan
    return means, counts


def _enthalpy(truth, node):
    """Per-node enthalpy series [J] from the frozen engine truth dict, else None.

    Accepted spellings: <node>_enthalpy_j, <node>_enthalpy, <node>_h_j,
    h_<node>_j, <node>_h, or a dict/2-D array under ``enthalpy_j``.
    """
    for key in (f"{node}_enthalpy_j", f"{node}_enthalpy", f"{node}_h_j",
                f"h_{node}_j", f"{node}_h"):
        if isinstance(truth.get(key), (list, tuple, np.ndarray)):
            return np.asarray(truth[key], dtype=float).ravel()
    ent = truth.get("enthalpy_j")
    if isinstance(ent, dict) and node in ent:
        return np.asarray(ent[node], dtype=float).ravel()
    if isinstance(ent, (list, tuple, np.ndarray)):
        nodes = list(truth.get("enthalpy_nodes") or PHYSICAL)
        arr = np.asarray(ent, dtype=float)
        if node in nodes and arr.ndim == 2:
            return arr[:, nodes.index(node)]
    return None


def _slope_per_min(means):
    x = np.arange(means.size) * (BLOCK_S / 60.0)
    return float(np.polyfit(x, means, 1)[0])


def _steady(truth, t_end, stop, terminal, observer):
    """True physical steady verification over the last two 600 s windows (§9.7)."""
    t = np.asarray(truth["time_s"], dtype=float).ravel()
    info = {"checked": False, "passed": None, "status": "unverified", "t_end_s": _f(t_end),
            "stop_time_s": stop, "end_floored": abs(t_end - stop) > 1e-9,
            "windows": [], "window_length_s": [], "boundaries_exact": False,
            "limits": {"slope_k_min": SLOPE_LIMIT_K_MIN, "span_k": SPAN_LIMIT_K,
                       "mean_delta_h_w": BALANCE_LIMIT_W, "balance_span_s": BALANCE_SPAN_S,
                       "blocks_per_window": 60, "samples_per_block": 25},
            "nodes": {}, "physical_balance_w": None, "physical_balance_ok": None,
            "observer_claim": bool(terminal == "observed_steady"
                                   or (observer.get("passed") if isinstance(observer, dict)
                                       else observer)),
            "marginal": [], "reasons": [], "notes": []}
    if info["end_floored"]:
        info["notes"].append("stop_time_s is not an exact truth timestamp; the end was "
                             "floored to the last truth sample at or before it")
    bounds = [t_end - TAIL_S, t_end - TAIL_S / 2.0, t_end]
    idx = [_exact_index(t, b) for b in bounds]
    if any(i is None for i in idx):
        info["reasons"].append(_reason("steady_window_boundary",
                                       boundaries_s=[float(b) for b in bounds]))
        return info
    info["boundaries_exact"] = True
    info["windows"] = [[float(bounds[0]), float(bounds[1])], [float(bounds[1]), float(bounds[2])]]
    info["window_length_s"] = [float(bounds[1] - bounds[0]), float(bounds[2] - bounds[1])]
    if any(abs(x - 600.0) > 1e-9 for x in info["window_length_s"]):
        info["reasons"].append(_reason("steady_window_length", lengths_s=info["window_length_s"]))
        return info

    hidden = truth.get("hidden_k")
    nodes = list(PHYSICAL) + (["hidden"] if hidden is not None
                              and np.any(np.isfinite(np.asarray(hidden, dtype=float))) else [])
    missing = [n for n in nodes if truth.get(f"{n}_k") is None]
    if missing:
        info["reasons"].append(_reason("steady_temperature_missing", nodes=missing))
        return info

    checked_all, failed = True, False
    window_h = {0: [], 1: []}
    for node in nodes:
        temps = np.asarray(truth[f"{node}_k"], dtype=float).ravel()
        if temps.size != t.size:
            info["reasons"].append(_reason("steady_temperature_length", node=node))
            return info
        enth = _enthalpy(truth, node)
        rec = {"windows": [], "slope_k_min": 0.0, "span_k": 0.0, "mean_delta_h_w": 0.0,
               "raw_span_k": None, "block_counts_ok": True, "enthalpy_available": enth is not None}
        if enth is None:
            info["reasons"].append(_reason("steady_enthalpy_missing", node=node))
            checked_all = False
        for w, (lo, hi) in enumerate(info["windows"]):
            means, counts = _block_means(t, temps, lo, hi)
            ok_counts = bool(np.all(counts == 25))
            rec["block_counts_ok"] &= ok_counts
            if not ok_counts:
                info["reasons"].append(_reason("steady_block_samples", node=node, window=w,
                                               counts=[int(c) for c in counts]))
            finite = bool(np.all(np.isfinite(means)))
            if not finite:
                info["reasons"].append(_reason("steady_block_nan", node=node, window=w))
            slope = _slope_per_min(means) if finite else float("inf")
            span = float(np.max(means) - np.min(means)) if finite else float("inf")
            rec["windows"].append({"start_s": lo, "end_s": hi, "slope_k_min": _f(slope),
                                   "span_k": _f(span), "blocks": 60,
                                   "samples": [int(counts.min()), int(counts.max())]})
            rec["slope_k_min"] = max(rec["slope_k_min"], abs(slope))
            rec["span_k"] = max(rec["span_k"], span)
            if enth is not None:
                h_means, h_counts = _block_means(t, enth, lo, hi)
                dh = (float((h_means[-1] - h_means[0]) / BALANCE_SPAN_S)
                      if np.all(np.isfinite(h_means)) else float("inf"))
                rec["windows"][w]["mean_delta_h_w"] = _f(dh)
                rec["mean_delta_h_w"] = max(rec["mean_delta_h_w"], abs(dh))
                if node in PHYSICAL:
                    window_h[w].append(abs(dh))
        lo_i, hi_i = idx[0], idx[2]
        seg = temps[lo_i:hi_i + 1]
        rec["raw_span_k"] = _f(float(np.max(seg) - np.min(seg)))
        rec["slope_ok"] = bool(rec["slope_k_min"] <= SLOPE_LIMIT_K_MIN)
        rec["span_ok"] = bool(rec["span_k"] <= SPAN_LIMIT_K)
        rec["enthalpy_ok"] = bool(rec["mean_delta_h_w"] <= BALANCE_LIMIT_W)
        rec["ok"] = bool(rec["slope_ok"] and rec["span_ok"] and rec["enthalpy_ok"]
                         and rec["block_counts_ok"])
        failed |= not rec["ok"]
        for key, lim in (("slope_k_min", SLOPE_LIMIT_K_MIN), ("span_k", SPAN_LIMIT_K),
                         ("mean_delta_h_w", BALANCE_LIMIT_W)):
            if rec[key] >= 0.9 * lim:
                info["marginal"].append({"node": node, "quantity": key, "value": rec[key],
                                         "limit": lim, "passed": rec[key] <= lim})
        info["nodes"][node] = rec

    if checked_all:
        sums = [float(sum(window_h[w])) for w in range(2)]
        info["physical_balance_w"] = sums
        info["physical_balance_ok"] = bool(all(s <= BALANCE_LIMIT_W for s in sums))
        failed |= not info["physical_balance_ok"]
        if max(sums) >= 0.9 * BALANCE_LIMIT_W:
            info["marginal"].append({"node": "physical_sum", "quantity": "balance_w",
                                     "value": max(sums), "limit": BALANCE_LIMIT_W,
                                     "passed": info["physical_balance_ok"]})
        info["checked"] = True
        info["passed"] = not failed
        if info["passed"]:
            info["status"] = "pass"
        else:
            info["status"] = "false_positive" if info["observer_claim"] else "fail"
    else:
        info["status"] = "unverified"
    return info


def _phase_stats(q_hat, q_true):
    err = q_hat - q_true
    e = err / np.maximum(np.abs(q_true), DENOM_FLOOR_W)
    stats_ = {"n": int(e.size), "rms_mixed": _rms(e), "rmse_w": _rms(err),
              "bias_w": float(np.mean(err)),
              "p95_abs_w": float(np.quantile(np.abs(err), 0.95)),
              "max_abs_w": float(np.max(np.abs(err)))}
    return stats_, e, err


def evaluate_case(estimates, truth, summary, include_curves=True):
    """Evaluate one case against truth. See the module docstring for the contract."""
    reasons = []
    estimates, truth, summary = estimates or {}, truth or {}, summary or {}
    est = _estimates(estimates, reasons)
    tru = _truth_arrays(truth, reasons)
    stop, zero, terminal, observer = _summary_fields(summary, reasons)

    out = {"schema": SCHEMA_CASE, "case_id": estimates.get("case_id"), "valid": False,
           "status": "invalid", "reasons": reasons, "error_form": ERROR_FORM,
           "terminal_reason": terminal, "stop_time_s": stop, "zero_time_s": zero,
           "time_4k_s": None, "time_4k2_s": None, "t_case_s": stop,
           "A": None, "A_cool": None,
           "A_cooldown": None, "A_start": None,
           "A_tail": None, "phases": {}, "coverage": None, "sensor_coord": None,
           "energy": None, "steady": None, "prior_gauge": None,
           "prior_gauge_cool": None, "prior_gauge_start": None, "prior_gauge_tail": None,
           "flags": {}, "curves": None}
    if est is None or tru is None or stop is None or zero is None:
        return out
    if terminal != "observed_steady":
        reasons.append(_reason("terminal_not_observed_steady", terminal_reason=terminal))
    t_all = tru["time_s"]
    keep = t_all <= stop + 1e-9
    if not np.any(keep):
        reasons.append(_reason("truth_short", last_truth_s=_f(t_all[-1])))
        return out
    t_end = float(t_all[keep][-1])
    if stop - t_end > OBS_STEP_S + 1e-9:
        reasons.append(_reason("truth_short", last_truth_s=_f(t_end), stop_time_s=stop))
    if t_end - zero < ZERO_LOAD_MIN_S - 1e-9:
        reasons.append(_reason("tail_not_zero_load", zero_time_s=zero, stop_time_s=t_end,
                               zero_load_s=t_end - zero))
    t, t2, q = t_all[keep], tru["stage2_k"][keep], tru["cooling_w"][keep]
    est_t, q_hat_all = est["time_s"], est["q_mean_W"]
    steady = _steady(truth, t_end, stop, terminal, observer)
    out["steady"] = steady

    codes = {"false_positive": "steady_false_positive", "unverified": "steady_unverified",
             "fail": "steady_true_failure", "false_negative": "steady_false_negative"}

    def stop_partial(idx_used, detail):
        """Keep computable partial errors but never present them as the score."""
        tc = t[idx_used]
        inside = (tc <= est_t[-1] + 1e-9) & (tc >= est_t[0] - 1e-9)
        if np.any(inside):
            stats_, _, _ = _phase_stats(np.interp(tc[inside], est_t, q_hat_all),
                                        q[idx_used][inside])
            out["partial_metrics"] = {"cool": stats_}
            out["phases"]["cool_partial"] = stats_
        if steady["status"] in codes:
            reasons.append(_reason(codes[steady["status"]], detail=detail))
        return out

    idx, hit = _crossing_indices(t, t2)
    if not bool(np.all(hit)):
        reasons.append(_reason("not_full_range", missing_levels=int((~hit).sum()),
                               min_stage2_k=_f(np.min(t2)), grid_last_k=T_LOW_K))
        return stop_partial(idx[hit], "partial case, not scored")
    previous = np.maximum(idx-1,0)
    denom_t = t2[previous]-t2[idx]
    fraction = np.divide(t2[previous]-T_GRID_K,denom_t,out=np.zeros_like(denom_t),where=denom_t>0)
    t_cross = t[previous]+np.clip(fraction,0.,1.)*(t[idx]-t[previous])
    if float(np.max(t_cross)) > float(est_t[-1]) + 1e-9 or float(np.min(t_cross)) < float(est_t[0]) - 1e-9:
        reasons.append(_reason("estimate_coverage", phase="cool",
                               worst_crossing_s=_f(np.max(t_cross)),
                               estimate_last_s=_f(est_t[-1])))
        return stop_partial(idx, "partial case, not scored")

    t_start = np.arange(0.0, START_S + START_S * 1e-9, OBS_STEP_S)
    t_tail = t_end - TAIL_S + TAIL_STEP_S * np.arange(int(TAIL_S / TAIL_STEP_S) + 1)
    grid, covered = {}, True
    for name, times in (("start", t_start), ("tail", t_tail)):
        indices = [_exact_index(t, x) for x in times]
        bad = [k for k, i in enumerate(indices) if i is None]
        if bad:
            reasons.append(_reason("truth_timestamp_missing", phase=name,
                                   example_s=_f(times[bad[0]]), count=len(bad)))
        if np.max(times) > est_t[-1] + 1e-9 or np.min(times) < est_t[0] - 1e-9:
            reasons.append(_reason("estimate_coverage", phase=name, first_s=_f(times[0]),
                                   last_s=_f(times[-1]), estimate_last_s=_f(est_t[-1])))
            covered = False
        grid[name] = None if bad else np.array([int(i) for i in indices])
    if grid["start"] is None or grid["tail"] is None:
        return out
    if not covered:
        return stop_partial(idx, "estimate support does not cover start/tail")

    q_hat_start = np.interp(t_start, est_t, q_hat_all)
    q_hat_tail = np.interp(t_tail, est_t, q_hat_all)
    q_true_start, q_true_tail = q[grid["start"]], q[grid["tail"]]
    q_hat = np.interp(t_cross, est_t, q_hat_all)
    q_true = np.interp(t_cross,t,q)
    stats_cool, e_cool, err_cool = _phase_stats(q_hat, q_true)
    stats_start, e_start, err_start = _phase_stats(q_hat_start, q_true_start)
    stats_tail, e_tail, err_tail = _phase_stats(q_hat_tail, q_true_tail)
    for name, stats_ in (("cool", stats_cool), ("start", stats_start), ("tail", stats_tail)):
        out["phases"][name] = stats_
    out["A_cool"] = stats_cool["rms_mixed"]
    out["A_cooldown"] = out["A_cool"]
    out["A_start"] = stats_start["rms_mixed"]
    out["A_tail"] = stats_tail["rms_mixed"]
    out["A"] = max(out["A_cool"], out["A_start"], out["A_tail"])

    sd = np.interp(t_cross, est_t, est["q_sd_W"])
    usable = np.isfinite(sd) & (sd >= 0.0)
    coverage = None
    if np.any(usable):
        coverage = float(np.mean(np.abs(q_hat[usable] - q_true[usable]) <= Z95 * sd[usable]))
    out["coverage"] = {"nominal": 0.95, "z": Z95, "coverage": _f(coverage),
                       "n": int(np.count_nonzero(usable)), "role": "diagnostic only"}

    sensor, mask = {}, est_t <= stop + 1e-9
    for node, key in EST_SENSOR.items():
        truth_k = tru.get(f"{node}_k")
        if truth_k is None:
            sensor[node] = None
            continue
        ref = np.interp(est_t[mask], t, truth_k[keep])
        x = est[key][mask]
        fin = np.isfinite(x) & np.isfinite(ref)
        if not np.any(fin):
            sensor[node] = None
            continue
        d = x[fin] - ref[fin]
        sensor[node] = {"rmse_k": _rms(d), "bias_k": float(np.mean(d)), "n": int(d.size)}
    out["sensor_coord"] = sensor

    j_end = int(np.searchsorted(t_all, stop, side="right")) - 1
    energy_j = peak_w = None
    if j_end >= 0:
        if tru.get("heater_energy_j") is not None:
            energy_j = float(tru["heater_energy_j"][j_end])
        power = tru.get("heater_w") if tru.get("heater_w") is not None else tru.get("command_w")
        if power is not None:
            peak_w = float(np.max(power[:j_end + 1]))
    out["energy"] = {"heater_energy_j": _f(energy_j), "peak_heater_w": _f(peak_w),
                     "source": "truth heater_energy_j / heater_w" if energy_j is not None else None}

    out["time_4k_s"] = _f(_first_at_or_below(t, t2, 4.0))
    out["time_4k2_s"] = _f(_first_at_or_below(t, t2, 4.2))
    if steady["status"] in codes:
        reasons.append(_reason(codes[steady["status"]],
                               detail="observer stop is a true-steady false positive"
                               if steady["status"] == "false_positive"
                               else "not silently passed"))

    q0 = float(q_hat_all[0])
    gauges = {}
    for name, q_t, q_h in (("cool", q_true, q_hat), ("start", q_true_start, q_hat_start),
                           ("tail", q_true_tail, q_hat_tail)):
        gauges[name] = _rms((q0 - q_t) / np.maximum(np.abs(q_t), DENOM_FLOOR_W))
        out[f"prior_gauge_{name}"] = gauges[name]
    out["prior_gauge"] = {"q_prior_at_zero_W": q0, "rms_mixed": gauges,
                          "role": "prior-only constant prediction diagnostic; NOT the irreducible background gauge"}
    gauge_var = estimates.get('gauge_variance_W2')
    if gauge_var is not None:
        gv=np.asarray(gauge_var,float)
        if gv.shape==est_t.shape and np.all(np.isfinite(gv)) and np.all(gv>=0):
            out['external_gauge']={}
            for name,times,qt in [('cool',t_cross,q_true),('start',t_start,q_true_start),('tail',t_tail,q_true_tail)]:
                g=np.interp(times,est_t,gv)
                out['external_gauge'][name]={'mean_posterior_variance_W2':float(g.mean()),
                    'RMS_posterior_sd_mixed':float(np.sqrt(np.mean(g/np.maximum(abs(qt),DENOM_FLOOR_W)**2))),
                    'interpretation':'independent external-prior Bayes-risk component, not empirical lower bound on every trial'}
    if 'B2_mean_W' in estimates and 'stage2_radiation_w' in truth:
        out['gauge_bias_component']={}
        for name,times,qt in [('cool',t_cross,q_true),('start',t_start,q_true_start),('tail',t_tail,q_true_tail)]:
            b_est=np.interp(times,est_t,np.asarray(estimates['B2_mean_W'],float))
            b_true=np.interp(times,np.asarray(truth['time_s'],float),np.asarray(truth['stage2_radiation_w'],float))
            out['gauge_bias_component'][name]=_rms((b_est-b_true)/np.maximum(abs(qt),DENOM_FLOOR_W))
    src = est["source_code"]
    out["flags"] = {"start_source_code": int(src[0]) if src.size else None,
                    "n_prior": int(np.count_nonzero(src == 0)),
                    "n_posterior": int(np.count_nonzero(src == 1)),
                    "estimate_last_s": _f(est_t[-1]), "truth_last_s": _f(t_all[-1]),
                    "tail_end_s": _f(t_end), "end_floored": bool(abs(t_end - stop) > 1e-9),
                    "tail_grid_points": int(t_tail.size),
                    "start_grid_points": int(t_start.size),
                    "estimate_step_s": _f(float(np.median(np.diff(est_t))) if est_t.size > 1 else None),
                    "ignored_summary_plateau": "full_plateau/virtual node is not used"}
    out["valid"] = not reasons
    out["status"] = "complete" if out["valid"] else "invalid"
    if include_curves:
        out["curves"] = {"T_grid_K": T_GRID_K.copy(), "t_cross_s": t_cross, "q_true_W": q_true,
                         "q_hat_W": q_hat, "e_cool": e_cool, "err_cool_W": err_cool,
                         "t_start_s": t_start, "e_start": e_start, "err_start_W": err_start,
                         "t_tail_s": t_tail, "e_tail": e_tail, "err_tail_W": err_tail}
    return out


def _case_valid(case):
    return bool(isinstance(case, dict) and case.get("valid") is True)


def _scorable(case):
    """A valid case must also carry every number the aggregate needs."""
    return _case_valid(case) and all(case.get(k) is not None for k in
                                     ("t_case_s", "A_cool", "A_start", "A_tail"))


def _case_row(case, i):
    return {"case_id": case.get("case_id", f"case_{i:02d}"), "valid": _case_valid(case),
            "status": case.get("status"), "t_case_s": case.get("t_case_s"),
            "A_cool": case.get("A_cool"), "A_start": case.get("A_start"),
            "A_tail": case.get("A_tail"), "A_case": case.get("A"),
            "steady_status": (case.get("steady") or {}).get("status"),
            "reasons": [r.get("code") for r in case.get("reasons", [])]}


def _phase_mean(cases, key):
    vals = [float(c[key]) for c in cases if _scorable(c) and c.get(key) is not None]
    return None if not vals else float(np.sqrt(np.mean(np.square(vals))))


def _finish(out):
    """Add the caller-facing aliases used by train.py without changing semantics."""
    out["A_cooldown"] = out.get("A_cool")
    out["joint_time_accuracy_ratio"] = out.get("score")
    return out


def aggregate_cases(case_results, baseline=None, n_expected=DEV_CASES):
    """Aggregate the declared dev cases; see the module docstring for the contract."""
    cases = list(case_results or [])
    rows = [_case_row(c, i) for i, c in enumerate(cases)]
    n_valid = sum(1 for c in cases if _scorable(c))
    n_missing = max(0, n_expected - len(cases))
    n_extra = max(0, len(cases) - n_expected)
    n_failed = max(0, n_expected - n_valid)
    ids = [c.get("case_id") for c in cases if isinstance(c, dict) and c.get("case_id") is not None]
    n_duplicate = len(ids) - len(set(ids))
    reasons = []
    if len(cases) != n_expected:
        reasons.append(_reason("case_count", expected=n_expected, actual=len(cases)))
    if n_failed:
        reasons.append(_reason("case_invalid", n_failed=n_failed))
    if n_valid < sum(1 for c in cases if _case_valid(c)):
        reasons.append(_reason("case_incomplete_metrics"))
    if n_duplicate:
        reasons.append(_reason("case_duplicate", duplicate_ids=n_duplicate))
    valid = bool(len(cases) == n_expected and n_valid == n_expected and not reasons)
    out = {"schema": SCHEMA_AGG, "role": "baseline" if baseline is None else "candidate",
           "valid": valid, "status": "complete" if valid else "invalid", "reasons": reasons,
           "n_expected": int(n_expected), "n_cases": len(cases), "n_valid": int(n_valid),
           "n_failed": int(n_failed), "n_missing": int(n_missing), "n_extra": int(n_extra),
           "n_duplicate": int(n_duplicate),
           "failure_units": int(max(n_failed, n_extra, 1)), "score": None, "label": None,
           "not_accuracy": False, "t_median_s": None, "A_cool": None, "A_start": None,
           "A_tail": None, "A": None,
           "prior_gauge": {p: None for p in PHASES}, "floor_limited": None,
           "baseline": None, "cases": rows}

    partial = {"t_median_s": None, **{f"A_{p}": None for p in PHASES}, "A": None}
    if n_valid:
        t = sorted(float(c["t_case_s"]) for c in cases if _scorable(c))
        partial["t_median_s"] = float(np.median(t)) if t else None
        for p in PHASES:
            partial[f"A_{p}"] = _phase_mean(cases, f"A_{p}")
        if all(partial[f"A_{p}"] is not None for p in PHASES):
            partial["A"] = max(partial[f"A_{p}"] for p in PHASES)
    if not valid:
        out["partial_metrics"] = partial
        out["score"] = float(FAILURE_BASE + FAILURE_PER_FAILED * out["failure_units"])
        out["label"] = "scheduler_failure"
        out["not_accuracy"] = True
        if baseline is not None:
            base = baseline if isinstance(baseline, dict) else aggregate_cases(
                baseline, n_expected=n_expected)
            out["baseline"] = {"valid": bool(base.get("valid")),
                               "t_base_s": base.get("t_median_s"),
                               "A_base": base.get("A")}
            if not base.get("valid"):
                out["reasons"].append(_reason("baseline_invalid"))
        return _finish(out)

    out.update(partial)
    out["prior_gauge"] = {p: _phase_mean(cases, f"prior_gauge_{p}") for p in PHASES}
    out['external_gauge_risk']={};out['gauge_bias_component']={}
    for p in PHASES:
        values=[c.get('external_gauge',{}).get(p,{}).get('RMS_posterior_sd_mixed') for c in cases]
        out['external_gauge_risk'][p]=float(np.sqrt(np.mean(np.square(values)))) if all(v is not None for v in values) else None
        biases=[c.get('gauge_bias_component',{}).get(p) for c in cases]
        out['gauge_bias_component'][p]=float(np.sqrt(np.mean(np.square(biases)))) if all(v is not None for v in biases) else None
    out['gauge_component_is_not_pointwise_error_bound']=True
    out['floor_limited']={p:bool(out['gauge_bias_component'][p] is not None and out.get(f'A_{p}')
                              and out['gauge_bias_component'][p]/out[f'A_{p}']>=.8) for p in PHASES}
    if baseline is None:
        out["score"] = 1.0
        out["label"] = "baseline_self_reference"
        out["baseline"] = {"valid": True, "t_ratio": 1.0, "A_ratio": 1.0, "joint": 1.0,
                           "t_base_s": out["t_median_s"], "A_base": out["A"]}
        return _finish(out)

    base = baseline if isinstance(baseline, dict) else aggregate_cases(
        baseline, n_expected=n_expected)
    if not base.get("valid") or base.get("t_median_s") is None or base.get("A") is None:
        out["valid"], out["status"] = False, "invalid"
        out["label"], out["not_accuracy"] = "baseline_invalid", True
        out["reasons"].append(_reason("baseline_invalid"))
        out["baseline"] = {"valid": bool(base.get("valid")),
                           "t_base_s": base.get("t_median_s"), "A_base": base.get("A")}
        return _finish(out)
    t_base, a_base = float(base["t_median_s"]), float(base["A"])
    t_ratio = out["t_median_s"] / t_base if t_base > 0 else None
    a_ratio = out["A"] / a_base if a_base > 0 else None
    joint = max(t_ratio, a_ratio) if t_ratio is not None and a_ratio is not None else None
    out["baseline"] = {"valid": True, "t_base_s": t_base, "A_base": a_base,
                       "A_base_cool": base.get("A_cool"), "A_base_start": base.get("A_start"),
                       "A_base_tail": base.get("A_tail"), "t_ratio": _f(t_ratio),
                       "A_ratio": _f(a_ratio), "joint": _f(joint),
                       "phase_ratios": {p: (_f(out[f"A_{p}"] / base[f"A_{p}"])
                                            if base.get(f"A_{p}") else None)
                                        for p in PHASES}}
    if joint is None:
        out["valid"], out["status"] = False, "invalid"
        out["label"], out["not_accuracy"] = "undefined_ratio", True
        out["reasons"].append(_reason("zero_baseline"))
        return _finish(out)
    out["score"] = _f(joint)
    out["label"] = "joint_time_accuracy_ratio"
    return _finish(out)


def _objectives(row):
    vals = [row.get(k) for k in PARETO_KEYS]
    return None if any(v is None for v in vals) else tuple(float(v) for v in vals)


def pareto_dominance(a, b):
    """True when a <= b on time and all three phase errors and < on at least one."""
    va, vb = _objectives(a), _objectives(b)
    if va is None or vb is None:
        raise ValueError("Pareto objectives require t_median_s, A_cool, A_start, A_tail")
    return all(x <= y for x, y in zip(va, vb)) and any(x < y for x, y in zip(va, vb))


def pareto_front(rows, id_key="id"):
    """Non-dominated set on time and the three phase errors; invalid rows excluded."""
    usable = [r for r in rows if r.get("valid", True) and _objectives(r) is not None]
    excluded = [{"id": r.get(id_key), "reason": "invalid_or_missing_objective"}
                for r in rows if not (r.get("valid", True) and _objectives(r) is not None)]
    front, dominated = [], {}
    for r in usable:
        dom = [q.get(id_key) for q in usable if q is not r and pareto_dominance(q, r)]
        if dom:
            dominated[r.get(id_key)] = dom
        else:
            front.append(r.get(id_key))
    return {"schema": SCHEMA_PARETO, "objectives": list(PARETO_KEYS), "direction": "minimize",
            "front": front, "dominated": dominated, "excluded": excluded,
            "note": "a Pareto candidate is never dropped because its scalar is worse"}


def paired_ci(best, baseline, level=0.95, n_boot=4000, seed=20261118):
    """Paired confidence interval of best - baseline over the same cases (§9.15)."""
    if isinstance(best, dict) and isinstance(baseline, dict):
        ids = sorted(set(best) & set(baseline))
        if len(ids) < 2:
            raise ValueError("paired CI needs at least two paired cases")
        x = np.array([float(best[i]) for i in ids])
        y = np.array([float(baseline[i]) for i in ids])
    else:
        x, y = np.asarray(best, float).ravel(), np.asarray(baseline, float).ravel()
        ids = list(range(x.size))
        if x.size != y.size or x.size < 2:
            raise ValueError("paired CI needs equal-length samples with n >= 2")
    d = x - y
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    alpha = 1.0 - level
    lo, hi = (float(v) for v in np.quantile(boot, [alpha / 2, 1 - alpha / 2]))
    mean = float(d.mean())
    se = float(np.std(d, ddof=1) / math.sqrt(d.size))
    tcrit = float(stats.t.ppf(1 - alpha / 2, d.size - 1))
    return {"n": int(d.size), "case_ids": [str(i) for i in ids], "mean_diff": mean,
            "ci_low": lo, "ci_high": hi, "level": level,
            "method": "paired bootstrap percentile", "n_boot": int(n_boot), "seed": seed,
            "t_ci": [mean - tcrit * se, mean + tcrit * se], "improved": bool(hi < 0.0),
            "note": "an upper bound below zero is evidence of improvement over the baseline"}


def optimality_assessment(tested_class, parameter_bounds, attempts, neighbourhood,
                          refinement, comparisons=(), fresh_paired_ci=None):
    """Honest §9.15 fields; never a global optimality certificate."""
    comps = list(comparisons or [])
    no_improvement = None if not comps else all(not c.get("improved", False) for c in comps)
    return {"tested_class": tested_class, "parameter_bounds": parameter_bounds,
            "attempts": attempts, "neighbourhood": neighbourhood, "refinement": refinement,
            "fresh_paired_ci": fresh_paired_ci, "global_optimality_certificate": False,
            "reason": "a finite search over a declared class and budget proves no global "
                      "optimality over the continuous class; absence of improvement is "
                      "reported only for the tested neighbourhood",
            "no_improvement_in_tested_neighbourhood": no_improvement,
            "claim": "maximum of the measured finite set under the frozen criterion"}
