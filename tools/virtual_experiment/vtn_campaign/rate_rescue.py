"""Qualify and run separately versioned, low-gain causal rate controllers."""

import argparse
import fcntl
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.virtual_experiment.vtn_campaign import compact, laws, n1
from tools.virtual_experiment.vtn_v3 import dynamics, run

LOOKBACK_S = 24.
MIN_SAMPLES = 30
MIN_SPAN_S = 20.
DEADBAND_K_S = .00012
CONTROLLERS = {"R06-OLS24-K32": (6., 32.), "R24-OLS24-K64": (24., 64.)}
QUALIFY = (("N", 6201), ("N", 6202), ("J04", 6201))


@dataclass(frozen=True)
class RateLaw(dynamics.Law):
    amplitude_w: float = 0.
    cap_w_per_k_s: float = 0.

    @property
    def needs_port(self):
        return True

    def table(self):
        return dict(control_temperature_k=laws.PACE_KNOTS_K, reference_rate_k_s=laws.PACE_REFERENCE_K_S,
                    amplitude_w=self.amplitude_w, cap_w_per_k_s=self.cap_w_per_k_s,
                    lookback_s=LOOKBACK_S, min_samples=MIN_SAMPLES, min_span_s=MIN_SPAN_S,
                    deadband_k_s=DEADBAND_K_S)

    def feedback(self, obs, tick_s, port):
        if port.sample_id < 0:
            return 0., np.nan, np.nan
        time = obs["time_s"]
        start = np.searchsorted(time, tick_s - LOOKBACK_S - 1e-10)
        span = slice(start, port.sample_id + 1)
        temp = obs["stage2_k"][span]
        valid = ((obs["temperature_delivery_s"][span] <= tick_s)
                 & (temp >= 2.8) & (temp <= 300.) & (time[span] <= tick_s))
        x, y = time[span][valid], temp[valid]
        if len(x) < MIN_SAMPLES or x[-1] - x[0] < MIN_SPAN_S - 1e-10:
            return 0., np.nan, np.nan
        x -= x.mean()
        y -= y.mean()
        ssx = float(x @ x)
        slope = float((x @ y) / ssx)
        residual = y - slope * x
        stderr = float(np.sqrt((residual @ residual) / ((len(x) - 2) * ssx)))
        target = float(np.interp(port.stage2_k, laws.PACE_KNOTS_K, laws.PACE_REFERENCE_K_S))
        gain = min(self.amplitude_w / target, self.cap_w_per_k_s)
        return gain * max(0., -slope - target - DEADBAND_K_S), -slope, stderr


def resolve_law(row, *, refined=False):
    law_id = row["law_id"]
    a, cap = CONTROLLERS[law_id]
    return RateLaw(law_id, amplitude_w=a, cap_w_per_k_s=cap)


def make_jobs(physics, stage):
    cases = QUALIFY if stage in ("smoke", "preflight") else tuple(
        (name, seed) for name in ("N", *(k for k in physics if k != "N")) for seed in run.SEEDS)
    refinements = (False, True) if stage == "preflight" else (False,)
    return [
        {"run_id": f"{case}-{seed}-{law_id}-{'fine' if fine else 'base'}",
         "law": {"law_id": law_id, "amplitude_w": params[0], "gain_cap_w_per_k_s": params[1]},
         "scenario_private": physics[case], "seed": seed, "refined": fine, "plot": True}
        for case, seed in cases for law_id, params in CONTROLLERS.items() for fine in refinements
    ]


def execute(output, calibration, source_hash, job, horizon, series_hash):
    return run.archive_run(output, calibration, source_hash, job, horizon, series_hash,
                           resolve=resolve_law, simulate_run=dynamics.simulate,
                           window_writer=compact.write_windows, selection_metrics=n1.metrics_for_selection)


def pair_result(first, second, calibration):
    (a_path, a), (b_path, b) = first, second
    est_a, cmp_a = compact.restore_windows(a_path, calibration)
    est_b, cmp_b = compact.restore_windows(b_path, calibration)
    true_a, true_b = (run.pilot.load_arrays(p / "truth-private/states.npz") for p in (a_path, b_path))
    length = min(len(true_a["time_s"]), len(true_b["time_s"]))
    if not np.array_equal(true_a["time_s"][:length], true_b["time_s"][:length]):
        raise ValueError("Не совпала сетка времени")
    delta_t = max(float(np.max(np.abs(true_a[f"{node}_k"][:length] - true_b[f"{node}_k"][:length])))
                  for node in dynamics.STAGES)
    delta_truth, delta_estimate, compared, valid = 0., 0., 0, 0
    for width in (15, 30, 60):
        left, right = est_a["duration_tick"] == width, est_b["duration_tick"] == width
        count = min(int(left.sum()), int(right.sum()))
        if not count:
            continue
        if not np.array_equal(est_a["end_tick"][left][:count], est_b["end_tick"][right][:count]):
            raise ValueError("Не совпали номера окон")
        x, y = est_a["Q2_est_w"][left][:count], est_b["Q2_est_w"][right][:count]
        shared = np.isfinite(x) & np.isfinite(y)
        valid += int(shared.sum())
        compared += count
        delta_truth = max(delta_truth, float(np.max(np.abs(
            cmp_a["Q2_true_window_w"][left][:count] - cmp_b["Q2_true_window_w"][right][:count]))))
        if shared.any():
            delta_estimate = max(delta_estimate, float(np.max(np.abs(x[shared] - y[shared]))))
    crossings_a, crossings_b = a["crossings_s"], b["crossings_s"]
    unmatched = [k for k in crossings_a if (crossings_a[k] is None) != (crossings_b[k] is None)]
    cross_delta = max((abs(t - crossings_b[k]) for k, t in crossings_a.items()
                       if t is not None and crossings_b[k] is not None), default=0.)
    end_delta = abs(a["stop_time_s"] - b["stop_time_s"])
    reasons = [a["terminal_reason"], b["terminal_reason"]]
    passed = (valid > 0 and not unmatched and reasons[0] == reasons[1]
              and reasons[0] in {"steady", "horizon", "map_boundary", "thermal_domain"}
              and delta_t <= run.BUDGET["max_temperature_change_k"]
              and max(delta_truth, delta_estimate) <= run.BUDGET["max_q2_change_w"]
              and max(end_delta, cross_delta) <= run.BUDGET["max_crossing_change_s"])
    return {
        "case": a["theta_true_id"], "seed": a["seed"], "law_id": a["law_id"], "passed": passed,
        "terminal_reasons": reasons, "stop_times_s": [a["stop_time_s"], b["stop_time_s"]],
        "max_temperature_change_k": delta_t, "max_true_window_change_w": delta_truth,
        "max_estimate_window_change_w": delta_estimate, "max_crossing_change_s": cross_delta,
        "stop_change_s": end_delta, "unmatched_crossings": unmatched,
        "paired_windows": compared, "paired_valid_windows": valid,
        "base_crossings_s": crossings_a, "fine_crossings_s": crossings_b,
        "base_final_stage2_k": a["final_k"]["stage2"], "fine_final_stage2_k": b["final_k"]["stage2"],
        "base_target4_reached": a["target4_reached"], "fine_target4_reached": b["target4_reached"],
    }


def qualify(output, calibration, package):
    manifest_path = output / "series-manifest.json"
    manifest = run.read_json(manifest_path)
    if manifest["stage"] != "preflight" or manifest["identity"] != package or len(manifest["jobs"]) != 12:
        raise ValueError("Нужна исходная квалификация регуляторов с 12 траекториями")
    digest = run.digest(manifest_path)
    groups, sizes = {}, []
    for job in manifest["jobs"]:
        path = output / "runs" / job["run_id"]
        saved = run.checked_result(path, run.digest_value({"series_hash": digest, "job": job}))
        if saved is None:
            raise ValueError(f"Нет результата {job['run_id']}")
        key = (saved["theta_true_id"], saved["seed"], saved["law_id"])
        groups.setdefault(key, {})[saved["refined"]] = (path, saved)
        sizes.append(saved["resources"]["export_bytes"])
    rows = [pair_result(pair[False], pair[True], calibration) for pair in groups.values()]
    result = {"passed": len(rows) == 6 and all(row["passed"] for row in rows),
              "pairs": rows, "identity": package, "acceptance": run.BUDGET,
              "manifest_sha256": digest, "max_export_bytes": max(sizes)}
    run.pilot.json_file(output / "qualification.json", result)
    print(f"PASS {sum(r['passed'] for r in rows)}/{len(rows)}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "preflight", "qualify", "production"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--functional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    calibration, physics, _, functional_sha = n1.read_design(args.inputs, args.functional)
    package = dict(n1.identity(args.inputs, functional_sha), rate_rescue_sha256=run.digest(Path(__file__)))
    if args.stage == "qualify":
        return 0 if qualify(args.output, calibration, package)["passed"] else 2
    evidence_sha = None
    per_disk = run.GIB // 4
    if args.stage == "production":
        if args.qualification is None:
            parser.error("Укажите отчёт --qualification")
        evidence = run.read_json(args.qualification)
        expected = {(case, seed, law_id) for case, seed in QUALIFY for law_id in CONTROLLERS}
        actual = {(row["case"], row["seed"], row["law_id"]) for row in evidence["pairs"]}
        if (not evidence["passed"] or evidence["identity"] != package or evidence["acceptance"] != run.BUDGET
                or len(evidence["pairs"]) != 6 or actual != expected or not all(r["passed"] for r in evidence["pairs"])):
            parser.error("Нужен PASS всех шести пар той же версии")
        evidence_sha = run.digest(args.qualification)
        per_disk = max(run.GIB // 32, 2 * evidence["max_export_bytes"])
    jobs = make_jobs(physics, args.stage)
    groups = run.blocks(jobs)
    if args.stage == "production" and (len(jobs) != 60 or len(groups) != 30):
        raise ValueError("Требуется матрица 15×2×2")
    horizon = 40 if args.stage == "smoke" else 43200
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "runs").mkdir(exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        series_hash = run.lock_manifest(args.output, {
            "schema": n1.SCHEMA, "profile": "test_only", "hardware_enabled": False,
            "stage": args.stage, "horizon_s": horizon, "identity": package,
            "qualification_sha256": evidence_sha, "estimator_hash": run.digest_value(run.ESTIMATOR),
            "intended_blocks": {name: len(group) for name, group in groups.items()}, "jobs": jobs,
        })
        workers = min(len(jobs), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                      else (os.cpu_count() or 1))
        return run.run_queue(args.output, jobs, calibration, run.digest(args.inputs / "calibration.json"),
                             horizon, series_hash, workers, per_disk, execute=execute, publish=n1.publish)


if __name__ == "__main__":
    raise SystemExit(main())
