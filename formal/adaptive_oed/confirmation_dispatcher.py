"""Offline OED2 qualification with an explicit Stage Review gate for sealed panels.

Open runs use synthetic plant telemetry. The logged Blackman verdict concerns
rebound in T2. Curve accuracy and localized feature response are separate metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import stat
import subprocess
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, replace
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from formal.adaptive_oed.physics import DEFAULT_T_GRID_K

LOG_T_POINTS = 2049
TEMPERATURE_BANDS = {
    "3_6K": (4.5, 6.0),
    "6_20K": (6.0, 20.0),
    "20_80K": (20.0, 80.0),
    "80_280K": (80.0, 280.0),
}
# E_inf and E_2 targets in watts, separately for trajectory and stationary estimates.
_BAND_TARGETS_W = {
    "path": ((0.150, 0.110), (0.200, 0.150), (0.400, 0.300), (0.700, 0.550)),
    "ref": ((0.190, 0.150), (0.240, 0.190), (0.440, 0.340), (0.780, 0.630)),
}
_SEALED_PANELS = frozenset({"panel-b", "panel-c", "panel-d"})
_REVIEW_ALLOWED_SIGNERS = Path("/etc/cvtl/oed2-stage-review.allowed_signers")
_REVIEW_SIGNER = "stage-review@oed2"
_REVIEW_SIGNATURE_NAMESPACE = "cvtl-oed2-stage-review"
_REVIEW_SCHEMA = "oed2_stage_review_unlock_v1"
_REPO_ROOT = Path(__file__).resolve().parents[2]


class ConfirmationLockError(RuntimeError):
    """A dispatch request falls outside the approved review scope."""


def _sealed_panel(seed: int) -> str | None:
    if seed >= 20261001:
        return "panel-d"
    if 820000 <= seed < 830000:
        return "panel-c"
    if 810000 <= seed < 820000:
        return "panel-b"
    return "reserved" if seed >= 810000 else None


def _canonical_panel(panel: str) -> str:
    name = panel.lower().replace("_", "-").strip()
    return {"panel-c-v2": "panel-c", "panel-d-v2": "panel-d", "dry-run": "open"}.get(name, name)


def _unique_json_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate review field: {key}")
        result[key] = value
    return result


def _verify_review_signature(receipt: bytes, signature: Path) -> None:
    # The release authority provisions this file outside the source tree. No CLI
    # override is supplied. Inspect both components to reject writable trust roots.
    directory = _REVIEW_ALLOWED_SIGNERS.parent.lstat()
    signers = _REVIEW_ALLOWED_SIGNERS.lstat()
    if (
        not stat.S_ISDIR(directory.st_mode) or not stat.S_ISREG(signers.st_mode)
        or any(item.st_uid != 0 or item.st_mode & 0o022 for item in (directory, signers))
    ):
        raise ConfirmationLockError("Stage Review trust root must be protected by the release authority")
    subprocess.run(
        [
            "/usr/bin/ssh-keygen", "-Y", "verify", "-f", str(_REVIEW_ALLOWED_SIGNERS),
            "-I", _REVIEW_SIGNER, "-n", _REVIEW_SIGNATURE_NAMESPACE, "-s", str(signature),
        ],
        input=receipt, capture_output=True, check=True,
    )


def enforce_confirmation_lock(
    *,
    panel: str,
    planned_seeds: Iterable[int],
    scenario_id: str | None = None,
    unlock_confirmation_panels: bool = False,
    stage_review_receipt: Path | None = None,
    stage_review_receipt_sha256: str | None = None,
    stage_review_signature: Path | None = None,
    qualification_request: dict[str, Any] | None = None,
) -> tuple[int, ...]:
    """Validate all requested seeds before constructing or executing any job.

    The release authority provisions a root-owned OpenSSH allowed-signers file
    at /etc/cvtl/oed2-stage-review.allowed_signers. The invocation supplies the
    approved receipt, its SHA-256, and the detached signature. The signed
    receipt binds the panel, literal seed set, job configuration and clean HEAD.
    """
    if not isinstance(panel, str):
        raise ConfirmationLockError("panel must be a string")
    if scenario_id is not None and not isinstance(scenario_id, str):
        raise ConfirmationLockError("scenario_id must be a string when supplied")
    if stage_review_receipt_sha256 is not None and not isinstance(stage_review_receipt_sha256, str):
        raise ConfirmationLockError("stage_review_receipt_sha256 must be a string when supplied")

    selected = _canonical_panel(panel)
    if any(re.search(r"(?<![a-z0-9])c2(?![a-z0-9])", name) for name in (selected, (scenario_id or "").lower())):
        raise ConfirmationLockError("C2 is outside this research dispatcher")
    if selected != "open" and selected not in _SEALED_PANELS:
        raise ConfirmationLockError(f"unknown confirmation panel: {panel!r}")

    seeds = tuple(planned_seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(seeds) != len(set(seeds)):
        raise ConfirmationLockError("a nonempty set of distinct nonnegative integer seeds is required")
    if any(_sealed_panel(seed) != (None if selected == "open" else selected) for seed in seeds):
        raise ConfirmationLockError("requested seeds do not belong to the selected panel")
    if selected == "open":
        return seeds
    if unlock_confirmation_panels is not True:
        raise ConfirmationLockError("sealed panels require --unlock-confirmation-panels")

    supplied_sha = stage_review_receipt_sha256 or ""
    if (
        stage_review_receipt is None or qualification_request is None or stage_review_signature is None
        or not re.fullmatch(r"[a-fA-F0-9]{64}", supplied_sha)
    ):
        raise ConfirmationLockError("a signed Stage Review receipt and its exact SHA-256 are required")

    try:
        raw = stage_review_receipt.read_bytes()
        if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), supplied_sha.lower()):
            raise ConfirmationLockError("Stage Review receipt hash mismatch")
        _verify_review_signature(raw, stage_review_signature)
        review = json.loads(raw, object_pairs_hook=_unique_json_object)
        git = ["/usr/bin/git", "--no-optional-locks", "-C", str(_REPO_ROOT)]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output([*git, "status", "--porcelain"], text=True)
    except (OSError, ValueError, UnicodeError, subprocess.SubprocessError) as exc:
        raise ConfirmationLockError("could not validate the Stage Review receipt and checkout") from exc
    if (
        status or not isinstance(review, dict)
        or review.get("schema_version") != _REVIEW_SCHEMA or review.get("stage_review") != 4
        or review.get("verdict") != "PASS" or review.get("simplicity") != "PASS"
        or review.get("git_head") != head or review.get("panel") != selected
        or review.get("seeds") != sorted(seeds)
        or review.get("qualification_request") != qualification_request
    ):
        raise ConfirmationLockError("Stage Review receipt does not approve this exact panel, run and clean HEAD")
    return seeds


def classify_resources(
    energy_j: float | None,
    elapsed_s: float | None,
    reference_energy_j: float | None,
    reference_elapsed_s: float | None,
) -> dict[str, float | str | None]:
    """Classify unrounded total applied energy and elapsed RUN_COMPLETE time."""
    undefined = {"status": "UNDEFINED", "r_E": None, "r_t": None}
    values = (energy_j, elapsed_s, reference_energy_j, reference_elapsed_s)
    if any(not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) for value in values):
        return undefined
    if energy_j < 0 or elapsed_s < 0 or reference_energy_j <= 0 or reference_elapsed_s <= 0:
        return undefined
    r_e = float(energy_j) / float(reference_energy_j)
    r_t = float(elapsed_s) / float(reference_elapsed_s)
    if not (math.isfinite(r_e) and math.isfinite(r_t)):
        return undefined
    status = "RESOURCE_UNMATCHED"
    if 0.98 <= r_t <= 1.02:
        if 0.98 <= r_e <= 1.02:
            status = "MATCHED_RESOURCES"
        elif 0.90 <= r_e <= 1.10:
            status = "NEAR_BUDGET_UNMATCHED"
    return {"status": status, "r_E": r_e, "r_t": r_t}


def log_temperature_grid(low_k: float, high_k: float) -> np.ndarray:
    """Return one 2049-point uniform ln(T) grid including exact band endpoints."""
    if not (math.isfinite(low_k) and math.isfinite(high_k) and 0 < low_k < high_k):
        raise ValueError("temperature band must have finite, positive, increasing endpoints")
    return np.geomspace(low_k, high_k, LOG_T_POINTS)


def evaluate_temperature_bands(
    temperature_k: Sequence[float] | np.ndarray,
    estimate_w: Sequence[float] | np.ndarray | Callable[[np.ndarray], np.ndarray],
    reference_w: Sequence[float] | np.ndarray,
    *,
    product: str = "path",
) -> dict[str, dict[str, Any]]:
    """Score the first downward crossing of each temperature on four ln(T) grids.

    The input is chronological. A band is unsupported unless its entire scored
    interval was traversed. The cold continuation below 4.5 K is always excluded.
    """
    if product not in _BAND_TARGETS_W:
        raise ValueError(f"unknown curve product: {product!r}")
    temps = np.asarray(temperature_k, dtype=float)
    reference = np.asarray(reference_w, dtype=float)
    estimate = None if callable(estimate_w) else np.asarray(estimate_w, dtype=float)
    if (
        temps.ndim != 1 or reference.shape != temps.shape or (estimate is not None and estimate.shape != temps.shape)
        or not np.all(np.isfinite(temps) & (temps > 0) & np.isfinite(reference))
        or (estimate is not None and not np.all(np.isfinite(estimate)))
    ):
        raise ValueError("curve score requires aligned finite vectors and positive temperatures")

    results = {}
    first_min = np.minimum.accumulate(temps)
    log_t = np.log(temps)
    for (band, (lo, hi)), (target_inf, target_2) in zip(
        TEMPERATURE_BANDS.items(), _BAND_TARGETS_W[product], strict=True,
    ):
        score = {
            "status": "UNSUPPORTED", "support_k": [lo, hi], "n_points": LOG_T_POINTS,
            "e_inf_w": None, "e_2_w": None, "targets_met": False,
            "target_e_inf_w": target_inf, "target_e_2_w": target_2,
        }
        results[band] = score
        if band == "3_6K":
            score["unsupported_cold_continuation_k"] = [3.0, 4.5]
        if first_min.size < 2 or first_min[0] < hi or first_min[-1] > lo:
            continue
        grid = log_temperature_grid(lo, hi)
        right = np.searchsorted(-first_min, -grid, side="left")
        left = np.maximum(0, right - 1)
        span = log_t[left] - log_t[right]
        frac = np.divide(log_t[left] - np.log(grid), span, out=np.zeros_like(grid), where=span > 0)
        q_ref = reference[left] + frac * (reference[right] - reference[left])
        if callable(estimate_w):
            q_est = np.asarray(estimate_w(grid), dtype=float)
        else:
            q_est = estimate[left] + frac * (estimate[right] - estimate[left])
        if q_est.shape != grid.shape or not np.all(np.isfinite(q_est)):
            raise ValueError("curve estimate must be finite at every temperature-grid point")
        error = q_est - q_ref
        e_inf = float(np.max(np.abs(error)))
        e_2 = float(np.sqrt(np.trapezoid(error**2, dx=1 / (LOG_T_POINTS - 1))))
        score.update(
            status="SCORED", e_inf_w=e_inf, e_2_w=e_2, targets_met=e_inf <= target_inf and e_2 <= target_2,
        )
    return results


def check_localized_feature_response(t_grid_k: Sequence[float] = DEFAULT_T_GRID_K) -> dict[str, float]:
    """Project a 5 K FWHM unit Gaussian at 137 K onto the native spline in equal K."""
    from formal.adaptive_oed.inference import q2_basis_weights, validate_t_grid_k

    knots = validate_t_grid_k(t_grid_k)
    center_k, fwhm_k = 137.0, 5.0
    if not knots[0] < center_k < knots[-1]:
        raise ValueError("the spline domain must contain the feature center")
    temps = np.linspace(knots[0], knots[-1], LOG_T_POINTS)
    basis = np.vstack([q2_basis_weights(temp, knots) for temp in temps])
    feature = np.exp(-4.0 * math.log(2.0) * ((temps - center_k) / fwhm_k) ** 2)
    weights = np.linalg.lstsq(basis, feature, rcond=None)[0]
    fitted = basis @ weights
    peak = int(np.argmax(fitted))
    return {
        "center_k": center_k, "fwhm_k": fwhm_k, "retained_peak": float(fitted[peak]),
        "peak_temperature_k": float(temps[peak]), "response_at_center": float(q2_basis_weights(center_k, knots) @ weights),
    }


class _RecordAppliedEnergy:
    """Read the plant's interval-integrated energy at each evaluator step."""

    def __init__(self, controller: Any):
        self.controller = controller
        self.energy_j = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.controller, name)

    def step(self, state: Any, new_events: Any, ledger: Any) -> Any:
        self.energy_j = state.energy_delivered_j
        return self.controller.step(state, new_events, ledger)


def _run_descent(scenario: Any, arm: str, horizon_s: float) -> dict[str, Any]:
    from formal.adaptive_oed.benchmark import build_controller
    from formal.adaptive_oed.certify_trace import (
        RationalEvent,
        has_cooling_direction,
        to_rational,
    )
    from formal.adaptive_oed.contracts import PlantConfig
    from formal.adaptive_oed.evaluator import _execute_closed_loop_core
    from formal.adaptive_oed.inference import q2_basis_weights
    from formal.adaptive_oed.rmax_blackman import evaluate_rmax_blackman_v2
    from formal.adaptive_oed.settlement_v2 import (
        R4_SAMPLE_INTERVAL_S,
        build_sequential_r4_planner_class,
    )

    config = PlantConfig(max_horizon_s=horizon_s, ls218_poll_interval_s=R4_SAMPLE_INTERVAL_S)
    if arm == "B3_oed2":
        controller = build_sequential_r4_planner_class()(clock_fn=lambda: 0.0)
    else:
        controller = build_controller(arm, config, enable_terminal_settle=True)
    recorder = _RecordAppliedEnergy(controller)
    outcome, _, ledger, truth, _, _ = _execute_closed_loop_core(scenario, config, recorder)
    lifecycle = outcome.extra["protocol_adherence"]["lifecycle_events"]
    start_s, end_s = lifecycle["engage_time_s"], lifecycle["zero_confirmed_s"]
    settled_s = lifecycle["base_settled_s"]
    looks = getattr(controller, "sequential_looks", ())
    legacy_settlement_status = outcome.extra["settlement_status"]
    nominal_completion = (
        "RUN_COMPLETE" in lifecycle["phases_seen"] and lifecycle["trip_time_s"] is None
        and start_s is not None and end_s is not None and settled_s is not None
        and start_s < end_s < settled_s < outcome.total_time_s
    )
    run_complete = nominal_completion and legacy_settlement_status == "settled"
    if arm == "B3_oed2":
        # The base evaluator retains its legacy window witness. Its distinct
        # certification result cannot substitute for or veto the R4 verdict.
        witness = controller.settlement_witness
        run_complete = (
            nominal_completion and bool(looks) and looks[-1].settled_accepted
            and witness is not None and witness.settled
            and witness.branch_a_off_confirmed and witness.branch_b_off_confirmed
        )
    observations = sorted(ledger.channel_series("T2"), key=lambda event: event.sample_time_s)
    rmax = {"verdict_full": "UNRESOLVED", "reason": "missing_engagement_or_zero_load"}
    direction_ok = False
    bands = evaluate_temperature_bands([], [], [])
    # This accessor provides the frozen descent posterior only after settlement.
    frozen = getattr(controller, "settlement_belief", None)
    if start_s is not None and end_s is not None:
        times = np.asarray([event.sample_time_s for event in observations])
        temperatures = np.asarray([event.value for event in observations])
        good = np.asarray([event.quality == "good" for event in observations], dtype=bool) & np.isfinite(temperatures)
        t_truth = np.asarray(truth.history_t_s)
        t2_truth = np.asarray(truth.history_t2_k)
        rmax = evaluate_rmax_blackman_v2(
            times, temperatures, good_mask=good,
            t_eval_start_s=start_s, t_eval_end_s=end_s, truth_times_s=t_truth, truth_vals_k=t2_truth,
        )
        direction_ok, _ = has_cooling_direction([
            SimpleNamespace(events=[
                RationalEvent(
                    channel="T2", conversion_id=event.conversion_id,
                    sample_time_s=to_rational(event.sample_time_s), available_time_s=to_rational(event.available_time_s),
                    value=to_rational(event.value), aperture_s=to_rational(event.aperture_s), is_good=True,
                )
                for event, keep in zip(observations, good, strict=True) if keep and event.sample_time_s <= end_s
            ]),
        ])
        if run_complete and frozen is not None:
            # Score the retrospective descent from launch through the initial
            # freeze, including the early unheated segment and excluding shelves.
            during = t_truth <= settled_s
            bands = evaluate_temperature_bands(
                t2_truth[during],
                lambda grid: np.asarray([q2_basis_weights(t, frozen.t_grid_k) @ frozen.q2_mean_w for t in grid]),
                np.asarray(truth.history_q2_w)[during],
            )
    return {
        "scenario": scenario.scenario_id, "seed": scenario.seed, "arm": arm, "origin": "test_only",
        "elapsed_s": outcome.total_time_s, "energy_j": recorder.energy_j,
        "run_complete": run_complete, "legacy_settlement_status": legacy_settlement_status,
        "settlement_rule": "R4_seq1500" if arm == "B3_oed2" else "legacy",
        "descent_quality_ok": direction_ok and rmax["verdict_full"].lower() == "pass",
        "rmax": rmax, "settlement_looks": [asdict(look) for look in looks],
        "temperature_bands": bands,
        "temperature_band_scope": "first_downward_crossings_from_launch_through_initial_base_settlement",
        "localized_feature_response": check_localized_feature_response(controller.belief().t_grid_k),
    }


def _json_safe(value: Any) -> Any:
    """Render unresolved nonfinite statistics as null."""
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv: list[str] | None = None) -> int:
    from formal.adaptive_oed.settlement_v2 import R4_HORIZON_S

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default="open")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--scenario", default="dev_01_nominal")
    parser.add_argument("--arm", action="append")
    parser.add_argument("--horizon-s", type=float, default=R4_HORIZON_S)
    parser.add_argument("--sbc-mode", choices=("matched", "production"), default="matched")
    parser.add_argument("--output-dir", type=Path, help="Fresh artifact directory for Panel D")
    parser.add_argument("--unlock-confirmation-panels", action="store_true")
    parser.add_argument("--stage-review-receipt", type=Path)
    parser.add_argument("--stage-review-receipt-sha256")
    parser.add_argument("--stage-review-signature", type=Path)
    args = parser.parse_args(argv)
    panel = _canonical_panel(args.panel)
    arms = args.arm or (["b3_oed2"] if panel == "panel-d" else ["B3_oed2"])
    request = {"scenario": args.scenario, "arms": arms, "horizon_s": args.horizon_s, "sbc_mode": args.sbc_mode}
    try:
        seeds = enforce_confirmation_lock(
            panel=panel, planned_seeds=args.seed or ([1001] if panel == "open" else []), scenario_id=args.scenario,
            unlock_confirmation_panels=args.unlock_confirmation_panels,
            stage_review_receipt=args.stage_review_receipt,
            stage_review_receipt_sha256=args.stage_review_receipt_sha256,
            stage_review_signature=args.stage_review_signature, qualification_request=request,
        )
        if not math.isfinite(args.horizon_s) or args.horizon_s <= 0:
            raise ValueError("horizon must be finite and positive")
        if panel == "panel-d":
            if len(arms) != 1 or sorted(seeds) != list(range(min(seeds), min(seeds) + len(seeds))):
                raise ValueError("Panel D requires one SBC policy and an exact contiguous series of seeds")
        else:
            from formal.adaptive_oed.plant import make_benchmark_scenarios

            scenario = next((item for item in make_benchmark_scenarios() if item.scenario_id == args.scenario), None)
            if scenario is None or scenario.origin != "test_only" or (panel == "open" and scenario.split != "dev"):
                raise ValueError("unknown or non-development scenario for this panel")
        if args.dry_run or args.panel.lower().strip() == "dry-run":
            result = {"panel": panel, "seeds": seeds, **request, "dry_run": True}
        elif panel == "panel-d":
            from formal.adaptive_oed.sbc_coupled import run_sbc_campaign

            if args.output_dir is None or args.output_dir.exists():
                raise ValueError("Panel D requires a fresh --output-dir")
            result = run_sbc_campaign(
                n_trials=len(seeds), workers=1, policy=arms[0], seed_base=min(seeds),
                output_dir=args.output_dir, max_horizon_s=args.horizon_s, mode=args.sbc_mode,
            )
        else:
            runs = []
            for seed in seeds:
                paired = [_run_descent(replace(scenario, seed=seed), arm, args.horizon_s) for arm in arms]
                for run in paired:
                    ref = paired[0]
                    run["resources_vs_first_arm"] = classify_resources(
                        run["energy_j"], run["elapsed_s"] if run["run_complete"] else None,
                        ref["energy_j"], ref["elapsed_s"] if ref["run_complete"] else None,
                    )
                runs.extend(paired)
            result = {"panel": panel, **request, "runs": runs}
    except (ConfirmationLockError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(_json_safe(result), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
