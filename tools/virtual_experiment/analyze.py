"""Offline, test-only inverse analysis of verified CVTL cooldown projections."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np


NS = 1_000_000_000
STARTS_S = tuple(range(2, 123, 12))
ANCHORS = (1, 2, 5, 10, 20, 50, 100)
PARAMETERS = ("a", "b", "c", "p", "G12", "wire", "C2", "Cf")
INVARIANT_NAMES = ("a-p-10G12", "b+G12", "c-G12", "wire", "C2", "Cf")
NULLS = np.array([[1, 10], [0, -1], [0, 1], [1, 0], [0, 1], [0, 0], [0, 0], [0, 0]])
INVARIANTS = np.array([
    [1, 0, 0, -1, -10, 0, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, -1, 0, 0, 0],
    *np.eye(8)[5:],
])
Z95 = 1.959963984540054


@dataclass
class Trace:
    id: str
    mass_kg: float
    other_w: float
    raw_sha256: str
    observation_sha256: str
    time_ns: np.ndarray
    temperature_k: np.ndarray
    body_k: np.ndarray
    energy_j: np.ndarray
    wire_w: np.ndarray
    wire_gradient: np.ndarray
    contact_k: np.ndarray
    contact_gradient: np.ndarray
    capacity: np.ndarray
    stage_link: float

    @property
    def known(self):
        return np.array([self.other_w, self.stage_link, 1.0, *self.capacity[1:]])


@dataclass
class Posterior:
    mean: np.ndarray
    covariance: np.ndarray
    singular_values: np.ndarray
    structural_rank: int
    practical_rank: int


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, default=lambda x: x.tolist(), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def array(rows, name, shape):
    result = np.asarray([r[name] for r in rows], dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Неверное поле {name}")
    return result


def read_trace(path):
    projection = path / "observations.json"
    obs = read_json(projection)
    rows = obs["rows"]
    replay = read_json(path / "replay.json")
    receipt = read_json(path / "run-01" / "completed.json")["receipt"]
    raw_sha256 = sha256(path / "run-01" / "raw.ndjson.zst")
    n = len(rows)
    if (
        obs["schema_version"] != 1 or n != 355 or raw_sha256 != obs["raw_sha256"]
        or replay["status"] != "matched" or replay["replayed_ticks"] != n
        or replay["output_state_at_boundary"] != "off_verified"
        or replay["raw_tail"] != "frame_boundary" or receipt["output_state"] != "off_verified"
        or replay["raw_verified_records"] != receipt["last_seq"]
        or replay["generation"] != receipt["generation"] or replay["run"] != receipt["run"]
    ):
        raise ValueError(f"{path.name}: проекция, архив, OFF или квитанция не совпадают")
    begin = np.asarray([r["begin_ns"] for r in rows], dtype=np.int64)
    end = np.asarray([r["end_ns"] for r in rows], dtype=np.int64)
    left = array(rows, "left_k", (n, 3))
    right = array(rows, "right_k", (n, 3))
    energy = array(rows, "heater_energy_j", (n, 2))
    capacity = np.asarray(obs["head_capacity_j_per_k"], dtype=float)
    if (
        np.any(end <= begin) or np.any(end - begin > NS // 2)
        or not np.array_equal(begin[1:], end[:-1]) or not np.array_equal(left[1:], right[:-1])
        or np.any(left <= 0) or np.any(right <= 0) or np.any(energy < 0)
        or capacity.shape != (3,) or not np.isfinite(capacity).all() or np.any(capacity <= 0)
        or not 1 <= obs["mass_kg"] <= 100 or obs["scale"] != 1
        or not 0 <= obs["other_w"] <= 0.4 or not 0 < obs["stage_link_w_per_k"] < 1
        or obs["initial_body_k"] != 300
    ):
        raise ValueError(f"{path.name}: неверная область или разрыв ряда наблюдений")
    return Trace(
        path.name, obs["mass_kg"], obs["other_w"], raw_sha256, sha256(projection),
        np.r_[begin[0], end], np.vstack((left[0], right)),
        np.r_[obs["initial_body_k"], array(rows, "body_end_k", (n,))], energy,
        array(rows, "wire_w", (n,)), array(rows, "wire_dleft_w_per_k", (n, 2)),
        array(rows, "contact_scaled_k", (n,)), array(rows, "contact_scaled_dleft", (n, 2)),
        capacity, obs["stage_link_w_per_k"],
    )


def intervals_for(time_ns):
    relative = time_ns - time_ns[0]
    windows = []
    for start_s in STARTS_S:
        start = start_s * NS
        end = start + 12 * NS
        lo = int(np.searchsorted(relative, start))
        hi = int(np.searchsorted(relative, end, side="right") - 1)
        if (
            not 1 <= lo < hi < len(relative) or hi - lo < 4
            or relative[hi] - relative[lo] < 10 * NS
            or relative[lo] - start > NS // 2 or end - relative[hi] > NS // 2
        ):
            raise ValueError(f"Нет полного окна для {start_s} с")
        windows.append((lo, hi))
    return windows


def measurement_features(time_s, temperature_k, energy_j, wire_w, contact_k, windows):
    """Window averaging and endpoint storage use the same realized node times."""
    design, heating, contact = [], [], []
    for lo, hi in windows:
        durations = np.diff(time_s[..., lo:hi + 1], axis=-1)
        dt = np.sum(durations, axis=-1)
        weight = durations / dt[..., None]
        t1, t2, _ = np.moveaxis(
            np.sum(temperature_k[..., lo:hi, :] * weight[..., None], axis=-2), -1, 0
        )
        endpoint_rate = (
            temperature_k[..., hi, 1:] - temperature_k[..., lo, 1:]
        ) / dt[..., None]
        ones = np.ones_like(t1)
        design.append(np.stack((
            ones, t2 - 20, t1 - 30, -ones, -(t1 - t2),
            -np.sum(wire_w[..., lo:hi] * weight, axis=-1),
            endpoint_rate[..., 0], endpoint_rate[..., 1],
        ), axis=-1))
        heating.append(np.sum(energy_j[..., lo:hi, :], axis=(-2, -1)) / dt)
        contact.append(np.sum(contact_k[..., lo:hi] * weight, axis=-1))
    return np.stack(design, axis=-2), np.stack(heating, axis=-1), np.stack(contact, axis=-1)


def observed_features(trace, windows):
    time = (trace.time_ns - trace.time_ns[0]) / NS
    return measurement_features(
        time, trace.temperature_k, trace.energy_j, trace.wire_w, trace.contact_k, windows
    )


def common_errors(seed, draws, metrology):
    rng = np.random.default_rng(seed)
    temperature = (
        rng.normal(0, metrology["temperature_common_k"], (draws, 1, 1))
        + rng.normal(0, metrology["temperature_channel_k"], (draws, 1, 3))
    )
    clock = rng.normal(0, metrology["time_scale"], (draws, 1))
    heater = rng.normal(0, metrology["energy_gain"], (draws, 1, 2))
    return temperature, clock, heater


def draw_features(trace, windows, metrology, shared, seed):
    temperature_bias, clock, heater_gain = shared
    draws = len(clock)
    rng = np.random.default_rng(seed)
    nodes = len(trace.time_ns)
    time = (trace.time_ns - trace.time_ns[0]) / NS
    jitter = rng.normal(0, metrology["time_node_s"], (draws, nodes))
    time = time * (1 + clock) + jitter
    if np.any(np.diff(time, axis=-1) <= 0):
        raise ValueError("Возмущение нарушило монотонность временных отсчётов")
    shift = temperature_bias + rng.normal(0, metrology["temperature_read_k"], (draws, nodes, 3))
    temperature = trace.temperature_k + shift
    wire = trace.wire_w + np.sum(shift[:, :-1, :2] * trace.wire_gradient, axis=-1)
    contact = trace.contact_k + np.sum(shift[:, :-1, 1:] * trace.contact_gradient, axis=-1)
    energy = trace.energy_j * (
        1 + heater_gain + rng.normal(0, metrology["energy_interval"], (draws, nodes - 1, 2))
    )
    features = measurement_features(time, temperature, energy, wire, contact, windows)
    return (*features, time, temperature[..., 1].copy())


def covariance_for(x, y, x_draw, y_draw, reference):
    residual = (y_draw - y) - (x_draw - x) @ reference
    return np.atleast_2d(np.cov(residual, rowvar=False, ddof=1))


def fit_gaussian(x, y, noise, prior_mean, prior_sigma):
    cholesky = np.linalg.cholesky(noise)
    scaled_x = np.linalg.solve(cholesky, x * prior_sigma)
    scaled_y = np.linalg.solve(cholesky, y - x @ prior_mean)
    u, values, right = np.linalg.svd(scaled_x, full_matrices=len(y) < len(prior_mean))
    weights = 1 / (1 + values**2)
    informative_vectors = right[:len(values)]
    mean = prior_mean + prior_sigma * (informative_vectors.T @ (
        values * weights * (u[:, :len(values)].T @ scaled_y)
    ))
    rotated = right * prior_sigma
    variances = np.r_[weights, np.ones(len(prior_mean) - len(values))]
    covariance = (rotated.T * variances) @ rotated
    cutoff = np.finfo(float).eps * max(scaled_x.shape) * values[0]
    return Posterior(mean, covariance, np.pad(values, (0, len(prior_mean) - len(values))),
                     int(np.sum(values > cutoff)), int(np.sum(values > 1)))


def heldout_prediction(train_x, hold_x, y, joint_noise, fit):
    n = len(y)
    train_noise = joint_noise[:n, :n]
    cross = joint_noise[n:, :n]
    correction = np.linalg.solve(train_noise, cross.T).T
    predictive_x = hold_x - correction @ train_x
    predictive_noise = joint_noise[n:, n:] - correction @ cross.T
    return (
        correction @ y + predictive_x @ fit.mean,
        predictive_noise + predictive_x @ fit.covariance @ predictive_x.T,
    )


def gaussian_interval(mean, covariance):
    standard = np.sqrt(np.maximum(0.0, np.diag(covariance)))
    return {"mean": mean, "sd": standard, "lower": mean - Z95 * standard, "upper": mean + Z95 * standard}


def diagnostics(fit):
    values = fit.singular_values
    rank = fit.structural_rank
    return {
        "structural_rank": rank, "practical_rank": fit.practical_rank, "singular_values": values,
        "condition_number_nonzero": values[0] / values[rank - 1] if rank else None,
    }


def interval(draws):
    lo, median, hi = np.quantile(draws, [0.025, 0.5, 0.975], axis=0)
    return {"lower": lo, "median": median, "upper": hi, "half_width": (hi - lo) / 2}


def held_threshold(time, signal):
    """Earliest downward crossing of 35 K held through five seconds."""
    below = signal <= 35
    crossings = np.flatnonzero(below & ~np.r_[False, below[:-1]])
    exits = np.flatnonzero(~below & np.r_[False, below[:-1]])

    def interpolate(i):
        if i == 0:
            return time[0]
        fraction = (35 - signal[i - 1]) / (signal[i] - signal[i - 1])
        return time[i - 1] + fraction * (time[i] - time[i - 1])

    for index in crossings:
        after = exits[exits > index]
        end = interpolate(after[0]) if len(after) else time[-1]
        begin = interpolate(index)
        if end - begin >= 5:
            return float(begin)
    return None


def censored_interval(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {
        "draws": len(values), "finite_draws": len(finite),
        "censored_fraction": (len(values) - len(finite)) / len(values),
        "finite_interval": interval(finite) if len(finite) else None,
    }


def conditional_timing(time, stage2, windows, q2, window_half_widths):
    elapsed = time - time[:, :1]
    crossing = [held_threshold(t, signal) for t, signal in zip(elapsed, stage2, strict=True)]
    accuracy = np.full(len(elapsed), np.nan)
    tolerance_w = np.maximum(0.05, 0.01 * np.abs(q2))
    for i, (lo, hi) in enumerate(windows):
        cold = np.max(stage2[:, lo:hi + 1], axis=1) <= 35
        eligible = np.isnan(accuracy) & cold & (window_half_widths[i] <= tolerance_w[:, i])
        accuracy[eligible] = elapsed[eligible, hi]
    return {
        "stage2_35_s": censored_interval(crossing), "accuracy_s": censored_interval(accuracy),
        "final_stage2_k": interval(stage2[:, -1]),
    }


def tolerance(q2_w):
    return max(0.05, 0.01 * abs(q2_w))


def parasite_sensitivities(q2_w, measurement_error_w, wire_w):
    factor_step = 0.02
    plus = wire_w * ((1 + factor_step) - 1)
    length = wire_w * (1 / (1 + factor_step) - 1)
    available = max(0.0, tolerance(q2_w) - measurement_error_w)
    return {
        "tolerance_w": tolerance(q2_w),
        "measurement_bound_w": measurement_error_w,
        "available_systematic_w": available,
        "one_source_limit": {"other_absolute_w": available,
                             "wire_relative_first_order": available / abs(wire_w) if wire_w else None},
        "derivatives": {"other": 1.0, "area": wire_w, "length": -wire_w, "k": wire_w},
        "other_shift_w": [-0.2, 0.0, 0.2],
        "other_shift_q2_w": [(q2_w + delta) - q2_w for delta in (-0.2, 0.0, 0.2)],
        "factor_step": factor_step,
        "wire_shift_q2_w": {"area": plus, "length": length, "k": plus},
    }


def wilson(count, total):
    fraction = count / total
    square = Z95**2
    norm = 1 + square / total
    center = (fraction + square / (2 * total)) / norm
    spread = Z95 * np.sqrt(fraction * (1 - fraction) / total + square / (4 * total**2)) / norm
    return np.maximum(0, center - spread), np.minimum(1, center + spread)


@dataclass
class Processed:
    trace: Trace
    windows: list
    x: np.ndarray
    y: np.ndarray
    x_draw: np.ndarray
    y_draw: np.ndarray
    result: dict


def parameter_draws(config, draws, seed):
    rng = np.random.default_rng(seed)
    mean = np.array(config["inversion"]["mean"])
    sigma = np.array(config["inversion"]["sigma"])
    plan = config["joint_budget"]
    area, length, conductivity = (
        rng.normal(1.0, plan[f"wire_{name}_relative_sigma"], draws)
        for name in ("area", "length", "k")
    )
    if np.any(np.minimum(np.minimum(area, length), conductivity) <= 0):
        raise ValueError("Неположительный множитель провода")
    resistance = rng.uniform(*plan["contact_r300_uniform_k_per_w"], draws)
    thermal = rng.normal(mean[3:], sigma[3:], (draws, 5))
    # The inverse wire prior represents an aggregate; geometry replaces it here.
    thermal[:, 2] = area * conductivity / length
    return thermal, resistance


def window_intervals(draw_x, draw_y, contact, trace, thermal, resistance):
    measurement = draw_y - draw_x[..., 3:] @ trace.known
    joint = draw_y - np.einsum("dwi,di->dw", draw_x[..., 3:], thermal)
    contact_w = contact / resistance[:, None]
    stage2_only = joint - draw_y + draw_x[..., 7] * thermal[:, 4, None] + contact_w
    return measurement, joint, contact_w, stage2_only


def per_window(items, i):
    return {key: float(value[i]) for key, value in items.items()}


def seed_for(seed, identifier):
    digest = hashlib.sha256(identifier.encode("utf-8")).digest()
    return seed + int.from_bytes(digest[:8], "big")


def process(trace, config, draws):
    metrology = config["metrology"]
    seed = config["seed"]
    windows = intervals_for(trace.time_ns)
    x, y, contact = observed_features(trace, windows)
    observed_q2 = y - x[:, 3:] @ trace.known
    x_draw, y_draw, contact_draw, time_draw, stage2_draw = draw_features(
        trace, windows, metrology, common_errors(seed, draws, metrology), seed_for(seed, trace.id)
    )
    thermal, resistance = parameter_draws(config, draws, seed + 1)
    measurement, joint, contact_w, stage2_only = window_intervals(
        x_draw, y_draw, contact_draw, trace, thermal, resistance
    )
    measurement_i, joint_i, contact_i, stage2_i = map(
        interval, (measurement, joint, contact_w, stage2_only)
    )
    thermal_only = interval(y - thermal @ x[:, 3:].T)
    contact_only = interval(contact / resistance[:, None])
    measurement_delta = np.abs(
        measurement_i["half_width"] - interval(measurement[:draws // 2])["half_width"]
    )
    joint_delta = np.abs(joint_i["half_width"] - interval(joint[:draws // 2])["half_width"])
    time_s = (trace.time_ns - trace.time_ns[0]) / NS
    rows = []
    first_accuracy = None
    for i, (lo, hi) in enumerate(windows):
        width = measurement_i["half_width"][i]
        max_t2 = float(np.max(trace.temperature_k[lo:hi + 1, 1]))
        cold = max_t2 <= 35
        numerically_resolved = bool(
            measurement_delta[i] <= max(0.002, 0.1 * width)
            and joint_delta[i] <= max(0.002, 0.1 * joint_i["half_width"][i])
        )
        meets_accuracy = bool(width <= tolerance(observed_q2[i]))
        if cold and meets_accuracy and first_accuracy is None:
            first_accuracy = i
        rows.append({
            "request_s": STARTS_S[i], "start_s": time_s[lo], "end_s": time_s[hi],
            "begin_ns": trace.time_ns[lo], "end_ns": trace.time_ns[hi],
            "intervals": hi - lo, "stage2_max_k": max_t2,
            "stage2_mean_k": x[i, 1] + 20, "stage1_mean_k": x[i, 2] + 30,
            "q2_w": observed_q2[i], "heating_w": y[i], "wire_w": -x[i, 5],
            "design_row": x[i], "measurement_only": per_window(measurement_i, i),
            "measurement_numerical_delta_w": measurement_delta[i],
            "joint_numerical_delta_w": joint_delta[i],
            "cold_widths_converged": numerically_resolved if cold else None,
            "joint": {
                "q2": per_window(joint_i, i), "contact": per_window(contact_i, i),
                "stage2_only": per_window(stage2_i, i),
                "group_half_widths_w": {
                    "instrument_q2": width, "thermal_parameters_q2": thermal_only["half_width"][i],
                    "contact_resistance_contact": contact_only["half_width"][i],
                },
            },
        })

    metrics = {
        "stage2_35_s": held_threshold(time_s, trace.temperature_k[:, 1]),
        "body_35_s": held_threshold(time_s, trace.body_k),
        "horizon_s": float(time_s[-1]),
        "final_stage2_k": float(trace.temperature_k[-1, 1]),
        "final_body_k": float(trace.body_k[-1]),
        "accuracy_window": first_accuracy,
        "accuracy_s": None, "accuracy_half_width_w": None, "accuracy_numerical_delta_w": None,
        "accuracy_decision_resolved": True,
    }
    # A numerical half-width error can leave a cold window's threshold decision unresolved.
    decision_rows = rows if first_accuracy is None else rows[:first_accuracy + 1]
    for row in decision_rows:
        if row["stage2_max_k"] <= 35 and (
            not row["cold_widths_converged"]
            or abs(row["measurement_only"]["half_width"] - tolerance(row["q2_w"]))
            <= row["measurement_numerical_delta_w"]
        ):
            metrics["accuracy_decision_resolved"] = False
    if first_accuracy is not None:
        selected = rows[first_accuracy]
        metrics.update(
            accuracy_s=selected["end_s"], accuracy_half_width_w=selected["measurement_only"]["half_width"],
            accuracy_numerical_delta_w=selected["measurement_numerical_delta_w"],
        )
    timing = conditional_timing(time_draw, stage2_draw, windows, measurement, measurement_i["half_width"])
    timing["body_35_s"] = {
        "deterministic_s": metrics["body_35_s"], "censored": metrics["body_35_s"] is None,
        "horizon_s": metrics["horizon_s"],
    }
    timing["final_body_k"] = {"deterministic_k": metrics["final_body_k"]}
    metrics["time_uncertainty"] = timing
    result = {
        "id": trace.id, "mass_kg": trace.mass_kg, "other_w": trace.other_w,
        "raw_sha256": trace.raw_sha256, "observations_sha256": trace.observation_sha256,
        "trajectory": {"time_s": time_s, "stage2_k": trace.temperature_k[:, 1], "body_k": trace.body_k},
        "windows": rows, "metrics": metrics,
    }
    # The doubled draw count is for numerical convergence; primary covariance uses 2048.
    return Processed(trace, windows, x, y, x_draw[:2048].copy(), y_draw[:2048].copy(), result)


def posterior_model(processed, config, conditional, include_holdout=False):
    train = processed[:-1] if include_holdout else processed
    x = np.concatenate([p.x for p in processed])
    y = np.concatenate([p.y for p in processed])
    x_draw = np.concatenate([p.x_draw for p in processed], axis=1)
    y_draw = np.concatenate([p.y_draw for p in processed], axis=1)
    mean = np.array(config["inversion"]["mean"])
    sigma = np.array(config["inversion"]["sigma"])
    if conditional:
        known = np.vstack([np.tile(p.trace.known, (len(p.y), 1)) for p in processed])
        y = y - np.sum(x[:, 3:] * known, axis=-1)
        y_draw = y_draw - np.sum(x_draw[..., 3:] * known, axis=-1)
        x, x_draw, mean, sigma = x[:, :3], x_draw[..., :3], mean[:3], sigma[:3]
    n = sum(len(p.y) for p in train)
    # Learn the residual covariance against the predeclared reference; the held-out
    # block is used for prediction and does not alter the training covariance block.
    noise = covariance_for(x, y, x_draw, y_draw, mean)
    fit = fit_gaussian(x[:n], y[:n], noise[:n, :n], mean, sigma)
    return fit, (x, y, x_draw, y_draw, mean, sigma, n, noise)


def posterior_summary(fit, model, conditional, holdout=None):
    x, y, x_draw, y_draw, mean, sigma, n, noise = model
    alternative = fit_gaussian(x[:n], y[:n], noise[:n, :n], mean, 2 * sigma)
    control_noise = covariance_for(x[:n], y[:n], x_draw[:, :n], y_draw[:, :n], fit.mean)
    control = fit_gaussian(x[:n], y[:n], control_noise, mean, sigma)
    q_design = x.copy()
    q_design[:, 3:] = 0
    primary_width = Z95 * np.sqrt(np.maximum(0, np.einsum("ni,ij,nj->n", q_design, fit.covariance, q_design)))
    control_width = Z95 * np.sqrt(np.maximum(0, np.einsum("ni,ij,nj->n", q_design, control.covariance, q_design)))
    width_change = np.abs(control_width - primary_width)
    thresholds = np.maximum(0.02, 0.2 * primary_width)
    summary = {
        "parameters": PARAMETERS[:3] if conditional else PARAMETERS,
        "prior": {"mean": mean, "sigma": sigma},
        "estimate": gaussian_interval(fit.mean, fit.covariance), "covariance": fit.covariance,
        "doubled_prior_sigma": gaussian_interval(alternative.mean, alternative.covariance),
        "diagnostics": diagnostics(fit),
        "covariance_recalculation": {
            "primary_q2_half_width_w": primary_width, "recalculated_q2_half_width_w": control_width,
            "threshold_w": thresholds, "exceeds_threshold": width_change > thresholds,
            "recalculated_estimate": gaussian_interval(control.mean, control.covariance),
        },
    }
    if not conditional:
        basis, _ = np.linalg.qr(NULLS / sigma[:, None], mode="reduced")
        normalized_mean = (fit.mean - mean) / sigma
        normalized_covariance = fit.covariance / np.outer(sigma, sigma)
        shift = np.array([0.3, -0.021])
        changed_response = x @ (fit.mean + NULLS @ shift) - x @ fit.mean
        if np.max(np.abs(changed_response)) > 1e-9:
            raise ValueError("Негативный контроль не сохранил холодный баланс")
        summary["prior_whitened_nulls"] = {
            "directions": basis, "mean": basis.T @ normalized_mean,
            "sd": np.sqrt(np.diag(basis.T @ normalized_covariance @ basis)),
            "max_response_change_w": np.max(np.abs(x @ NULLS), axis=0),
            "negative_control_shift": shift,
            "negative_control_max_delta_w": np.max(np.abs(changed_response)),
        }
        summary["invariants"] = {
            "names": INVARIANT_NAMES,
            "estimate": gaussian_interval(INVARIANTS @ fit.mean, INVARIANTS @ fit.covariance @ INVARIANTS.T),
        }
    if holdout is not None:
        latent_x = q_design[n:]
        held_mean, held_cov = heldout_prediction(x[:n], x[n:], y[:n], noise, fit)
        summary["holdout"] = {
            "mass_kg": holdout.trace.mass_kg,
            "windows_s": [r["request_s"] for r in holdout.result["windows"]],
            "latent_q2_w": gaussian_interval(latent_x @ fit.mean, latent_x @ fit.covariance @ latent_x.T),
            "measured_balance_prediction_w": gaussian_interval(held_mean, held_cov),
            "measured_balance_observed_w": y[n:],
            "measurement_note": "Мощность нагрева с условными поправками" if conditional else "Мощность нагрева",
        }
    return summary


def coverage_table(samples, estimate, std, transform, names):
    reference = samples @ transform.T
    reconstructed = estimate @ transform.T
    hits = np.count_nonzero(np.abs(reference - reconstructed) <= Z95 * std, axis=0)
    lower, upper = wilson(hits, len(samples))
    return {
        "names": names, "hits": hits, "trials": len(samples),
        "fraction": hits / len(samples), "wilson_lower": lower, "wilson_upper": upper,
        "wilson_contains_0p95": (lower <= 0.95) & (upper >= 0.95),
    }


def fixed_x_coverage(x, noise, mean, sigma, transform, names, q_design, draws, rng):
    n, k = x.shape
    truth = rng.normal(mean, sigma, (draws, k))
    errors = rng.normal(size=(draws, n)) @ np.linalg.cholesky(noise).T
    y = truth @ x.T + errors
    fit = fit_gaussian(x, x @ mean, noise, mean, sigma)
    gain = np.linalg.solve(noise, x @ fit.covariance)
    estimates = mean + (y - x @ mean) @ gain

    def check(matrix, labels):
        std = np.sqrt(np.maximum(0, np.einsum("ni,ij,nj->n", matrix, fit.covariance, matrix)))
        return coverage_table(truth, estimates, std, matrix, labels)

    return {"combinations": check(transform, names), "q2_w": check(q_design, None)}


def noisy_x_coverage(reference_x, reference_y, sampled_x, sampled_y, theta, noise,
                     mean, sigma, transform, names, rng):
    draws, _, k = sampled_x.shape
    random_theta = rng.normal(mean, sigma, (draws, k))
    scenarios = (
        ("fixed_truth", np.broadcast_to(theta, random_theta.shape), sampled_y),
        ("prior_predictive", random_theta,
         random_theta @ reference_x.T + sampled_y - reference_y),
    )
    q_design = reference_x.copy()
    q_design[:, 3:] = 0
    combined = np.vstack((transform, q_design))
    result = {}
    for key, truth, responses in scenarios:
        fits = [fit_gaussian(a, b, noise, mean, sigma) for a, b in zip(sampled_x, responses, strict=True)]
        estimates = np.array([fit.mean for fit in fits])
        covariances = np.array([fit.covariance for fit in fits])
        std = np.sqrt(np.maximum(0, np.einsum("ni,dij,nj->dn", combined, covariances, combined)))
        m = len(transform)
        result[key] = {
            "combinations": coverage_table(truth, estimates, std[:, :m], transform, names),
            "q2_w": coverage_table(truth, estimates, std[:, m:], q_design, None),
        }
    return result


def read_reference(path, observed):
    truth_file = path / "truth.json"
    rows = read_json(truth_file)
    trace = observed.trace
    n = len(trace.energy_j)
    if len(rows) != n or any(
        r["begin_ns"] != trace.time_ns[i] or r["end_ns"] != trace.time_ns[i + 1]
        or not math.isclose(r["other_w"], trace.other_w, abs_tol=1e-12)
        for i, r in enumerate(rows)
    ):
        raise ValueError(f"{trace.id}: эталон и наблюдения относятся к разным интервалам")
    q2 = array(rows, "gross_removal_w", (n, 2))[:, 1]
    contact = array(rows, "contact_w", (n,))
    durations = np.diff(trace.time_ns)
    observed.result["truth_sha256"] = sha256(truth_file)
    for row, (lo, hi) in zip(observed.result["windows"], observed.windows, strict=True):
        weights = durations[lo:hi]
        row["truth_q2_w"] = float(np.average(q2[lo:hi], weights=weights))
        row["truth_contact_w"] = float(np.average(contact[lo:hi], weights=weights))
        row["error_w"] = float(row["q2_w"] - row["truth_q2_w"])
        row["measurement_truth_covered"] = bool(
            row["measurement_only"]["lower"] <= row["truth_q2_w"] <= row["measurement_only"]["upper"]
        )
        row["joint_truth_covered"] = {}
        for name, target in (("q2", row["truth_q2_w"]), ("contact", row["truth_contact_w"]),
                             ("stage2_only", row["truth_q2_w"])):
            band = row["joint"][name]
            row["joint_truth_covered"][name] = band["lower"] <= target <= band["upper"]
    metrics = observed.result["metrics"]
    choice = metrics["accuracy_window"]
    metrics["accuracy_abs_error_w"] = None if choice is None else abs(observed.result["windows"][choice]["error_w"])
    left = array(rows, "start_temperatures_k", (n, 4))
    right = array(rows, "end_temperatures_k", (n, 4))
    if not np.array_equal(left[1:], right[:-1]):
        raise ValueError(f"{trace.id}: разрыв ряда эталона")
    return replace(
        trace, temperature_k=np.vstack((left[0], right))[:, :3],
        body_k=np.r_[rows[0]["body_start_k"], array(rows, "body_end_k", (n,))],
        energy_j=array(rows, "heater_energy_j", (n, 2)), wire_w=array(rows, "wire_w", (n,)),
    )


def campaign_coverage(training, references, models, config):
    draws = config["coverage_trials"]
    seed = config["seed"] + 10
    metrology = config["metrology"]
    shared = common_errors(seed, draws, metrology)
    reference_features = [observed_features(t, p.windows) for t, p in zip(references, training, strict=True)]
    perturbed = [
        draw_features(t, p.windows, metrology, shared, seed_for(seed, t.id))[:2]
        for t, p in zip(references, training, strict=True)
    ]
    truth_x = np.concatenate([v[0] for v in reference_features])
    truth_y = np.concatenate([v[1] for v in reference_features])
    noisy_x = np.concatenate([v[0] for v in perturbed], axis=1)
    noisy_y = np.concatenate([v[1] for v in perturbed], axis=1)
    # These synthetic coefficients document a validation target. This pass follows the
    # saved estimates and does not alter any chosen window, prior, or fitted covariance.
    theta = np.r_[4.0, 0.79, -0.005, references[0].known]
    diagnostics_result = {}
    for name, (x, _, _, _, mean, sigma, n, noise) in models.items():
        conditional = name == "conditional"
        if conditional:
            ref_y = truth_y - truth_x[:, 3:] @ theta[3:]
            measured_y = noisy_y - noisy_x[..., 3:] @ theta[3:]
            ref_x = truth_x[:, :3]
            measured_x = noisy_x[..., :3]
            actual = theta[:3]
            transform, names = np.eye(3), PARAMETERS[:3]
        else:
            ref_x, ref_y, measured_x, measured_y, actual = truth_x, truth_y, noisy_x, noisy_y, theta
            transform, names = INVARIANTS, INVARIANT_NAMES
        q_design = x[:n].copy()
        q_design[:, 3:] = 0
        rng = np.random.default_rng(seed + 1 + conditional)
        training_noise = noise[:n, :n]
        diagnostics_result[name] = {
            "fixed_x_prior_predictive": fixed_x_coverage(
                x[:n], training_noise, mean, sigma, transform, names, q_design, draws, rng
            ),
            "noisy_x": noisy_x_coverage(
                ref_x, ref_y, measured_x, measured_y, actual, training_noise, mean, sigma, transform, names, rng
            ),
            "reference_theta": actual,
            "reference_balance_max_residual_w": float(np.max(np.abs(ref_x @ actual - ref_y))),
        }
    return diagnostics_result


def mass_selection(runs):
    points = sorted((r for r in runs if r["other_w"] == 0.2), key=lambda r: r["mass_kg"])
    pending = []
    ambiguities = []
    for left, right in zip(points, points[1:]):
        a, b = left["metrics"], right["metrics"]
        reasons = []
        for key in ("stage2_35_s", "body_35_s", "accuracy_s"):
            if (a[key] is None) != (b[key] is None):
                reasons.append(f"{key}: достижимость")
            elif key != "body_35_s" and a[key] is not None and abs(a[key] - b[key]) > 1:
                reasons.append(f"{key}: разность более 1 с")
        for model in ("conditional", "joint"):
            if left["identifiability"][model]["practical_rank"] != right["identifiability"][model]["practical_rank"]:
                reasons.append(f"{model}: практический ранг")
        for key in ("accuracy_abs_error_w", "accuracy_half_width_w"):
            if a.get(key) is None or b.get(key) is None:
                continue
            difference = abs(a[key] - b[key])
            uncertainty = 0.0
            if key == "accuracy_half_width_w":
                uncertainty = sum(m.get("accuracy_numerical_delta_w") or 0 for m in (a, b))
                if uncertainty and abs(difference - 0.005) <= uncertainty:
                    ambiguities.append([left["mass_kg"], right["mass_kg"]])
            if difference > 0.005 + uncertainty:
                reasons.append(f"{key}: разность более 5 мВт")
        if reasons:
            pending.append({
                "between_mass_kg": [left["mass_kg"], right["mass_kg"]],
                "mass_kg": math.sqrt(left["mass_kg"] * right["mass_kg"]), "reasons": reasons,
            })

    feasible = [p for p in points if p["metrics"]["accuracy_s"] is not None]

    def dominates(other, point):
        a, b = other["metrics"], point["metrics"]
        t = a["accuracy_s"] - b["accuracy_s"]
        w = a["accuracy_half_width_w"] - b["accuracy_half_width_w"]
        resolution_w = 0.005 + sum(m.get("accuracy_numerical_delta_w") or 0 for m in (a, b))
        return t <= 1 and w <= resolution_w and (t < -1 or w < -resolution_w)

    pareto = [p["mass_kg"] for p in feasible if not any(dominates(o, p) for o in feasible)]
    unresolved = bool(ambiguities or any(not p["metrics"].get("accuracy_decision_resolved", True) for p in points))
    remaining = max(0, 100 - len(points))
    status = (
        "unresolved" if unresolved or (pending and len(pending) > remaining)
        else "refine" if pending
        else "no_feasible_mass" if not pareto
        else "single_resolved_measured_mass" if len(pareto) == 1
        else "equivalent_measured_masses"
    )
    return {
        "measured_mass_kg": [p["mass_kg"] for p in points], "status": status,
        "pending_mass_kg": [item["mass_kg"] for item in pending[:remaining]],
        "adjacent_refinement": pending, "numerically_ambiguous_pairs_kg": ambiguities,
        "pareto_mass_kg": pareto, "decision_resolution_s": 1, "decision_resolution_w": 0.005,
        "scope": "Только измеренные массы. Между соседними массами возможны неизмеренные экстремумы.",
    }


def physical_parasitics(nominal_ten, controls):
    cases = sorted([nominal_ten, *controls], key=lambda p: p.trace.other_w)
    window_rows = nominal_ten.result["windows"]
    fixed = []
    for row in window_rows:
        measurement = row["measurement_only"]
        measurement_bound = max(abs(measurement[edge] - row["q2_w"]) for edge in ("lower", "upper"))
        fixed.append({
            "request_s": row["request_s"], "q2_w": row["q2_w"],
            **parasite_sensitivities(row["q2_w"], measurement_bound, row["wire_w"]),
        })
    return {
        "fixed_observation": fixed,
        "physical_cases": [
            {"id": p.trace.id, "other_w": p.trace.other_w,
             "stage2_35_s": p.result["metrics"]["stage2_35_s"],
             "final_stage2_k": p.result["metrics"]["final_stage2_k"],
             "q2_truth_w": [w["truth_q2_w"] for w in p.result["windows"]]}
            for p in cases
        ],
    }


def campaign(root, config):
    input_root = root / "runs" if (root / "runs").is_dir() else root
    sources = sorted(path.parent for path in input_root.glob("*/observations.json"))
    traces = [read_trace(path) for path in sources]
    nominal = [t for t in traces if t.other_w == 0.2]
    if (
        not set(ANCHORS).issubset(t.mass_kg for t in nominal)
        or len(traces) != len({(t.mass_kg, t.other_w) for t in traces})
        or {(t.mass_kg, t.other_w) for t in traces if t.other_w != 0.2} != {(10, 0), (10, 0.4)}
        or len(nominal) > 100
    ):
        raise ValueError("Нужны все семь опорных масс, два контроля паразитики и уникальные условия")
    for draws in config["draw_counts"][1::2]:
        processed = [process(trace, config, draws) for trace in traces]
        if not any(row["cold_widths_converged"] is False for p in processed for row in p.result["windows"]):
            break
    for p in processed:
        p.result["identifiability"] = {
            name: diagnostics(posterior_model([p], config, conditional)[0])
            for name, conditional in (("conditional", True), ("joint", False))
        }
    by_mass = {p.trace.mass_kg: p for p in processed if p.trace.other_w == 0.2}
    training = [by_mass[m] for m in ANCHORS if m != 50]
    holdout = by_mass[50]
    posterior = {}
    models = {}
    for name, conditional in (("conditional", True), ("joint", False)):
        fit, model = posterior_model([*training, holdout], config, conditional, include_holdout=True)
        posterior[name] = posterior_summary(fit, model, conditional, holdout)
        posterior[name]["covariance_recalculation"]["windows"] = [
            {"mass_kg": p.trace.mass_kg, "request_s": row["request_s"]}
            for p in [*training, holdout] for row in p.result["windows"]
        ]
        models[name] = model

    design = {
        "parameters": PARAMETERS, "null_vectors": NULLS.T, "invariant_names": INVARIANT_NAMES,
        "request_times_s": STARTS_S, "requested_duration_s": 12,
        "minimum_duration_s": 10, "training_mass_kg": [p.trace.mass_kg for p in training],
        "holdout_mass_kg": 50, "basis": "[1,T2-20,T1-30,-1,-(T1-T2),-qwire,dT2/dt,dTf/dt]",
        "additional_anchor": (
            "Независимая поправка p снимает сдвиг a/p. Известный G12 или отдельный "
            "баланс stage1 с независимо известным Q1 может снять второй алиас."
        ),
    }
    results = {
        "schema_version": 1, "profile": "test_only", "seed": config["seed"],
        "uncertainty": config, "design": design,
        "convergence": {
            "nested_draws": [draws // 2, draws],
            "all_cold_widths": not any(
                row["cold_widths_converged"] is False for p in processed for row in p.result["windows"]
            ),
        },
        "runs": [p.result for p in processed], "posterior": posterior,
    }
    estimate_path = root / "series-estimates.json"
    write_json(estimate_path, results)
    results["estimates_sha256"] = sha256(estimate_path)
    # The estimator's immutable output is already on disk. Only validation opens truth.
    reference = {p.trace.id: read_reference(path, p) for path, p in zip(sources, processed, strict=True)}
    results["coverage"] = campaign_coverage(training, [reference[p.trace.id] for p in training], models, config)
    for fit in posterior.values():
        held = fit["holdout"]
        held["truth_q2_w"] = [r["truth_q2_w"] for r in holdout.result["windows"]]
        held["latent_q2_truth_covered"] = (
            (held["latent_q2_w"]["lower"] <= held["truth_q2_w"])
            & (held["latent_q2_w"]["upper"] >= held["truth_q2_w"])
        )
        measured = held["measured_balance_observed_w"]
        prediction = held["measured_balance_prediction_w"]
        held["measurement_covered"] = (prediction["lower"] <= measured) & (prediction["upper"] >= measured)
    results["mass_selection"] = mass_selection(results["runs"])
    results["parasitics"] = physical_parasitics(
        by_mass[10], [p for p in processed if p.trace.other_w != 0.2]
    )
    write_json(root / "series-results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Анализ локальной серии виртуальных прогонов CVTL")
    parser.add_argument("catalog", type=Path, help="Каталог серии с записями и отдельными эталонами")
    args = parser.parse_args()
    config = read_json(Path(__file__).with_name("uncertainty.json"))
    try:
        result = campaign(args.catalog, config)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Ошибка анализа: {error}\n")
    status = result["mass_selection"]["status"]
    print(f"{len(result['runs'])} прогонов. Решение по массам: {status}.")
    print(args.catalog / "series-results.json")


if __name__ == "__main__":
    main()
