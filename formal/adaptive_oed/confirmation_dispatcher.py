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
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, replace
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from formal.adaptive_oed.contracts import (
    REPLAY_CONFLICT_CHANNELS,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    _observation_channel,
    check_claim_eligibility,
)
from formal.adaptive_oed.physics import DEFAULT_T_GRID_K
from formal.adaptive_oed.rmax_blackman import (
    DEFAULT_PROTOCOL,
    RMAX_RULE_ID,
    rmax_protocol_manifest,
)
from formal.adaptive_oed.settlement_v2 import (
    DEFAULT_TAIL_ENVELOPE_CLASS,
    R4_STOPPING_RULE_ID,
    R4_TAIL_ENVELOPE_RULE_ID,
    R4_TAIL_ORIGIN_RULE,
    TAIL_ENVELOPE_CLASSES,
    SequentialSettlementConfig,
    r4_bound_k,
    r4_drift_budget_k,
    r4_protocol_manifest,
    r4_proximity_verified,
    replay_r4_ols_tail_ratios,
)

LOG_T_POINTS = 2049
DEFAULT_T_INIT_K = 300.0
_MIN_INTERIOR_OBSERVATIONS = 3
_MAX_LOG_GAP_FRACTION = 0.25
_MIN_SUPPORTED_KNOTS = 2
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
_UNSET = object()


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
    scenario_id: str = "dev_01_nominal",
    unlock_confirmation_panels: bool = False,
    stage_review_receipt: Path | None = None,
    stage_review_receipt_sha256: str | object = _UNSET,
    stage_review_signature: Path | None = None,
    qualification_request: dict[str, Any] | None = None,
) -> tuple[int, ...]:
    """Validate all requested seeds before constructing or executing any job.

    The release authority provisions a root-owned OpenSSH allowed-signers file
    at /etc/cvtl/oed2-stage-review.allowed_signers. The invocation supplies the
    approved receipt, its SHA-256, and the detached signature. The signed
    receipt binds the panel, literal seed set, job configuration and clean HEAD.
    The scenario is a nonempty string, defaulting to the nominal open scenario.
    Only open requests may omit the SHA-256. An explicit value must be a string.
    """
    if not isinstance(panel, str):
        raise ConfirmationLockError("panel must be a string")
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ConfirmationLockError("scenario_id must be a nonempty string")
    if stage_review_receipt_sha256 is _UNSET:
        supplied_sha = ""
    elif not isinstance(stage_review_receipt_sha256, str):
        raise ConfirmationLockError("stage_review_receipt_sha256 must be a string when supplied")
    elif not re.fullmatch(r"[a-fA-F0-9]{64}", stage_review_receipt_sha256):
        raise ConfirmationLockError("stage_review_receipt_sha256 must contain exactly 64 hexadecimal digits")
    else:
        supplied_sha = stage_review_receipt_sha256

    selected = _canonical_panel(panel)
    if any(re.search(r"(?<![a-z0-9])c2(?![a-z0-9])", name) for name in (selected, scenario_id.lower())):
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
    *,
    stopping_rule_id: str | None = None,
    reference_stopping_rule_id: str | None = None,
    cadence_hz: float | None = None,
    reference_cadence_hz: float | None = None,
    protocol_digest: str | None = None,
    reference_protocol_digest: str | None = None,
    completed: bool = False,
    reference_completed: bool = False,
) -> dict[str, float | str | None]:
    """Check protocol equivalence before comparing unrounded resources at RUN_COMPLETE."""
    for field, measured, reference in (
        ("stopping_rule_id", stopping_rule_id, reference_stopping_rule_id),
        ("cadence_hz", cadence_hz, reference_cadence_hz),
        ("protocol_digest", protocol_digest, reference_protocol_digest),
    ):
        for side, value in (("run", measured), ("reference", reference)):
            if field == "cadence_hz":
                valid = _finite_resource(value) and value > 0
            else:
                valid = isinstance(value, str) and bool(value.strip())
            if not valid:
                return {
                    "status": "PROTOCOL_INCOMPARABLE", "reason": f"{side}_{field}_missing_or_invalid",
                    "r_E": None, "r_t": None,
                }
        if measured != reference:
            return {
                "status": "PROTOCOL_INCOMPARABLE", "reason": f"{field}_mismatch",
                "r_E": None, "r_t": None,
            }

    undefined = {"status": "UNDEFINED", "r_E": None, "r_t": None}
    if completed is not True:
        return {**undefined, "reason": "run_incomplete"}
    if reference_completed is not True:
        return {**undefined, "reason": "reference_incomplete"}

    values = (energy_j, elapsed_s, reference_energy_j, reference_elapsed_s)
    if not all(map(_finite_resource, values)):
        return {**undefined, "reason": "resources_missing_or_nonfinite"}
    if energy_j < 0 or elapsed_s <= 0 or reference_energy_j <= 0 or reference_elapsed_s <= 0:
        return {**undefined, "reason": "invalid_energy_or_duration"}
    r_e = float(energy_j) / float(reference_energy_j)
    r_t = float(elapsed_s) / float(reference_elapsed_s)
    if not (math.isfinite(r_e) and math.isfinite(r_t)):
        return {**undefined, "reason": "nonfinite_resource_ratio"}
    status = "RESOURCE_UNMATCHED"
    if 0.98 <= r_t <= 1.02:
        if 0.98 <= r_e <= 1.02:
            status = "MATCHED_RESOURCES"
        elif 0.90 <= r_e <= 1.10:
            status = "NEAR_BUDGET_UNMATCHED"
    return {"status": status, "reason": None, "r_E": r_e, "r_t": r_t}


def _finite_resource(value: Any) -> bool:
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def log_temperature_grid(low_k: float, high_k: float) -> np.ndarray:
    """Return one 2049-point uniform ln(T) grid including exact band endpoints."""
    if not (math.isfinite(low_k) and math.isfinite(high_k) and 0 < low_k < high_k):
        raise ValueError("temperature band must have finite, positive, increasing endpoints")
    return np.geomspace(low_k, high_k, LOG_T_POINTS)


def _interpolate_first_crossings(
    temperatures: np.ndarray,
    first_minimum: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    right = np.searchsorted(-first_minimum, -grid, side="left")
    left = np.maximum(0, right - 1)
    log_t = np.log(temperatures)
    span = log_t[left] - log_t[right]
    fraction = np.divide(log_t[left] - np.log(grid), span, out=np.zeros_like(grid), where=span > 0)
    return values[left] + fraction * (values[right] - values[left])


def _log_band_errors(estimate: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    error = estimate - reference
    e_inf = float(np.max(np.abs(error)))
    if e_inf == 0.0 or not math.isfinite(e_inf):
        return e_inf, e_inf
    # Normalize first so the weighted RMS stays bounded by the maximum.
    return e_inf, e_inf * float(np.sqrt(np.trapezoid((error / e_inf)**2, dx=1 / (error.size - 1))))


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
        q_ref = _interpolate_first_crossings(temps, first_min, reference, grid)
        if callable(estimate_w):
            q_est = np.asarray(estimate_w(grid), dtype=float)
        else:
            q_est = _interpolate_first_crossings(temps, first_min, estimate, grid)
        if q_est.shape != grid.shape or not np.all(np.isfinite(q_est)):
            raise ValueError("curve estimate must be finite at every temperature-grid point")
        e_inf, e_2 = _log_band_errors(q_est, q_ref)
        score.update(
            status="SCORED", e_inf_w=e_inf, e_2_w=e_2, targets_met=e_inf <= target_inf and e_2 <= target_2,
        )
    return results


def _snapshot_json(value: Any) -> Any:
    """Produce detached, JSON-stable data, preserving nonfinite values explicitly."""
    from dataclasses import is_dataclass

    if is_dataclass(value):
        return _snapshot_json(asdict(value))
    if isinstance(value, np.generic):
        return _snapshot_json(value.item())
    if isinstance(value, np.ndarray):
        return _snapshot_json(value.tolist())
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("snapshot mapping keys must be strings")
        if "nonfinite_number" in value:
            raise ValueError("nonfinite_number is reserved in snapshot data")
        return {key: _snapshot_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_snapshot_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_number": str(value)}
    return value


def descent_snapshot_bindings(
    *,
    run_id: str,
    arm: str,
    scenario_id: str,
    seed: int,
    tick_index: int,
    t_s: float,
    ledger: ObservationLedger,
    configuration: Any,
) -> dict[str, Any]:
    """Compute the freeze coordinates and hashes of the configuration and causal ledger slice."""
    from formal.adaptive_oed.evaluator import _sha256_json

    frozen_configuration = _snapshot_json(configuration)
    return {
        "run_id": run_id, "arm": arm, "scenario_id": scenario_id, "seed": seed,
        "tick_index": tick_index, "t_s": t_s,
        **_descent_journal_binding(ledger, t_s),
        "configuration": frozen_configuration,
        "configuration_sha256": _sha256_json(frozen_configuration),
    }


def _descent_journal_binding(ledger: ObservationLedger, t_s: float) -> dict[str, Any]:
    digest, accepted, bad, conflicts = ledger.canonical_prefix_digest(t_s)
    return {
        "journal_prefix_schema_version": 2,
        "journal_prefix_count": accepted,
        "journal_prefix_bad_count": bad,
        "journal_prefix_conflict_count": conflicts,
        "journal_prefix_sha256": digest,
    }


def capture_descent_snapshot(
    controller: Any,
    *,
    run_id: str,
    arm: str,
    scenario_id: str,
    seed: int,
    tick_index: int,
    t_s: float,
    ledger: ObservationLedger,
    configuration: Any,
) -> dict[str, Any]:
    """Freeze the live estimator belief as a JSON receipt on the first BASE_SETTLED tick."""
    from dataclasses import is_dataclass

    from formal.adaptive_oed.evaluator import _sha256_json

    belief = deepcopy(controller.belief())
    if not is_dataclass(belief) and not isinstance(belief, dict):
        belief = vars(belief)
    payload = {
        "schema_version": 3,
        **descent_snapshot_bindings(
            run_id=run_id, arm=arm, scenario_id=scenario_id, seed=seed, tick_index=tick_index,
            t_s=t_s, ledger=ledger, configuration=configuration,
        ),
        "belief": _snapshot_json(belief),
    }
    return {"snapshot_sha256": _sha256_json(payload), "payload": payload}


def _is_finite_snapshot_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_descent_snapshot(
    snapshot: dict[str, Any],
    *,
    expected_bindings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify digest and freeze identity and return the validated payload."""
    from formal.adaptive_oed.evaluator import _sha256_json
    from formal.adaptive_oed.physics import validate_t_grid_k

    if not isinstance(snapshot, dict) or set(snapshot) != {"snapshot_sha256", "payload"}:
        raise ValueError("invalid descent snapshot envelope")
    payload = snapshot["payload"]
    if not isinstance(payload, dict) or any(
        type(payload.get(key)) is not int or payload[key] != version
        for key, version in (("schema_version", 3), ("journal_prefix_schema_version", 2))
    ):
        raise ValueError("invalid descent snapshot schema")
    try:
        expected_digest = _sha256_json(payload)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid snapshot JSON payload") from exc
    if snapshot["snapshot_sha256"] != expected_digest:
        raise ValueError("descent snapshot digest mismatch")
    for key in ("run_id", "arm", "scenario_id"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise ValueError(f"invalid descent snapshot {key}")
    for key in ("seed", "tick_index", "journal_prefix_count", "journal_prefix_bad_count", "journal_prefix_conflict_count"):
        if type(payload.get(key)) is not int or payload[key] < 0:
            raise ValueError(f"invalid descent snapshot {key}")
    time_s = payload.get("t_s")
    if not _is_finite_snapshot_number(time_s) or time_s < 0:
        raise ValueError("invalid descent snapshot t_s")
    for key in ("journal_prefix_sha256", "configuration_sha256"):
        if not isinstance(payload.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", payload[key]):
            raise ValueError(f"invalid descent snapshot {key}")
    if "configuration" not in payload or _sha256_json(payload["configuration"]) != payload["configuration_sha256"]:
        raise ValueError("descent snapshot configuration digest mismatch")
    if expected_bindings is not None:
        for key, value in expected_bindings.items():
            if key not in payload or _sha256_json(payload[key]) != _sha256_json(value):
                raise ValueError(f"descent snapshot binding mismatch: {key}")
    belief = payload.get("belief")
    if not isinstance(belief, dict) or not {"t_grid_k", "q2_mean_w", "q2_sd_w", "visited_mask"} <= belief.keys():
        raise ValueError("invalid descent snapshot belief")
    try:
        knots = validate_t_grid_k(belief["t_grid_k"])
    except OverflowError as exc:
        raise ValueError("invalid descent snapshot knot") from exc
    means = belief["q2_mean_w"]
    visited = belief["visited_mask"]
    if (
        not isinstance(means, list) or len(means) != len(knots)
        or not isinstance(visited, list) or len(visited) != len(knots)
        or any(type(value) is not bool for value in visited)
    ):
        raise ValueError("invalid descent snapshot belief dimensions")
    sds = belief["q2_sd_w"]
    if not isinstance(sds, list) or len(sds) != len(knots) or any(
        not _is_finite_snapshot_number(value) or value <= 0 for value in sds
    ):
        raise ValueError("invalid descent snapshot q2_sd_w")
    return payload


def _observation_support(n_interior: Any, max_log_gap: Any, lo: float, hi: float) -> bool:
    return (
        type(n_interior) is int and n_interior >= _MIN_INTERIOR_OBSERVATIONS
        and _is_finite_snapshot_number(max_log_gap)
        and 0 < max_log_gap <= _MAX_LOG_GAP_FRACTION * math.log(hi / lo) + 1e-12
        and max_log_gap + 1e-9 >= math.log(hi / lo) * (1 / (n_interior + 1))
    )


def _descent_timing_mask(
    times_s: Sequence[float] | np.ndarray | None, shape: tuple[int, ...], freeze_time_s: float | None,
) -> np.ndarray:
    if times_s is None:
        return np.ones(shape, dtype=bool)
    times = np.asarray(times_s, dtype=float)
    if times.shape != shape or times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("descent timestamps must be finite, chronological and aligned")
    if freeze_time_s is None:
        return np.ones(shape, dtype=bool)
    return times <= freeze_time_s


def _evaluate_from_snapshot(
    knots: Sequence[float], means: np.ndarray, grid: np.ndarray, reference: np.ndarray,
) -> tuple[float, float]:
    from formal.adaptive_oed.inference import q2_basis_weights

    predictions = np.asarray([q2_basis_weights(t, knots) @ means for t in grid], dtype=float)
    return _log_band_errors(predictions, reference)


def score_frozen_descent(
    snapshot: dict[str, Any] | None,
    temperature_k: Sequence[float] | np.ndarray,
    reference_w: Sequence[float] | np.ndarray,
    *,
    tripped_or_inhibited: bool,
    completed: bool,
    expected_bindings: dict[str, Any] | None = None,
    claim_eligibility: str | None = None,
    observed_temperature_k: Sequence[float] | np.ndarray | None = None,
    time_s: Sequence[float] | np.ndarray | None = None,
    observed_times_s: Sequence[float] | np.ndarray | None = None,
    observed_available_s: Sequence[float] | np.ndarray | None = None,
    product: str = "path",
) -> dict[str, dict[str, Any]]:
    """Score only the first descent and report observed coverage independently of scoring.

    With timestamps, history is clipped at the validated freeze. An untimed
    series must already be the prefix to be scored. Window-supported knots
    are reported separately from the native spline domain.
    """
    if product not in _BAND_TARGETS_W:
        raise ValueError(f"unknown curve product: {product!r}")
    payload = None
    invalid_reason = None
    if tripped_or_inhibited:
        run_status = "TRIP_OR_INHIBITED"
    elif claim_eligibility in ("CONFLICTING_CONVERSION", "POST_FREEZE_CONFLICT"):
        run_status = "SNAPSHOT_INVALID"
        invalid_reason = claim_eligibility
    elif not completed:
        run_status = "RUN_INCOMPLETE"
    elif snapshot is None:
        run_status = "SNAPSHOT_MISSING"
    else:
        try:
            payload = validate_descent_snapshot(snapshot, expected_bindings=expected_bindings)
        except ValueError as exc:
            run_status = "SNAPSHOT_INVALID"
            invalid_reason = str(exc)
        else:
            run_status = None if claim_eligibility in (None, "ELIGIBLE") else "SNAPSHOT_INVALID"
            invalid_reason = claim_eligibility if run_status is not None else None

    freeze_time = payload["t_s"] if payload is not None else (expected_bindings or {}).get("t_s")
    temps = np.asarray(temperature_k, dtype=float)
    observed = temps if observed_temperature_k is None else np.asarray(observed_temperature_k, dtype=float)
    if observed.ndim != 1:
        raise ValueError("observed temperatures must be a chronological vector")
    obs_times = time_s if observed_temperature_k is None else observed_times_s
    obs_mask = _descent_timing_mask(obs_times, observed.shape, freeze_time)
    if freeze_time is not None and observed_available_s is not None:
        arrival = np.asarray(observed_available_s, dtype=float)
        if arrival.shape != observed.shape:
            raise ValueError("observation availability timestamps must align with temperatures")
        obs_mask &= np.isfinite(arrival) & (arrival <= freeze_time)
    observed = observed[obs_mask & np.isfinite(observed) & (observed > 0)]
    obs_start = float(observed[0]) if observed.size else None
    obs_min = float(np.min(observed)) if observed.size else None
    # Later rebounds must not fill gaps in the first descent.
    observed_minima = np.unique(np.minimum.accumulate(observed))

    if payload is not None and run_status is None:
        belief = payload["belief"]
        knots = tuple(belief["t_grid_k"])
        wire_means = belief["q2_mean_w"]
        means = np.asarray(wire_means, dtype=float) if all(map(_is_finite_snapshot_number, wire_means)) else None
        visited = [float(t) for t, supported in zip(knots, belief["visited_mask"], strict=True) if supported]
        reference = np.asarray(reference_w, dtype=float)
        if temps.ndim != 1 or reference.shape != temps.shape:
            raise ValueError("reference temperature and power must be aligned vectors")
        mask = _descent_timing_mask(time_s, temps.shape, freeze_time)
        temps, reference = temps[mask], reference[mask]
        trace_valid = bool(temps.size >= 2 and np.all(np.isfinite(temps) & (temps > 0)))
        first_min = np.minimum.accumulate(temps) if trace_valid else None

    results = {}
    for (band, (lo, hi)), (target_inf, target_2) in zip(
        TEMPERATURE_BANDS.items(), _BAND_TARGETS_W[product], strict=True,
    ):
        coverage = None
        covered = False
        n_interior = 0
        max_log_gap = None
        if obs_min is not None and obs_start is not None:
            lower, upper = max(lo, obs_min), min(hi, obs_start)
            coverage = [lower, upper] if lower <= upper else None
            interior = observed_minima[(lo < observed_minima) & (observed_minima < hi)]
            n_interior = int(interior.size)
            max_log_gap = float(np.max(np.diff(np.log(np.r_[lo, interior, hi]))))
            covered = obs_min <= lo and obs_start >= hi and _observation_support(n_interior, max_log_gap, lo, hi)
        score = {
            "status": run_status, "support_k": [lo, hi], "n_points": LOG_T_POINTS,
            "e_inf_w": None, "e_2_w": None, "rmse_w": None, "targets_met": None, "n_scored": 0,
            "target_e_inf_w": target_inf, "target_e_2_w": target_2,
            "observed_temperature_coverage_k": coverage, "observed_temperature_band_fully_covered": covered,
            "observed_interior_count": n_interior, "observed_max_log_gap": max_log_gap,
        }
        results[band] = score
        if band == "3_6K":
            score["unsupported_cold_continuation_k"] = [3.0, 4.5]
        if run_status is not None:
            if run_status == "SNAPSHOT_INVALID":
                score["reason"] = invalid_reason
            continue
        score["window_supported_knots_k"] = [t for t in visited if lo <= t <= hi]
        if not covered or first_min is None or first_min[0] < hi or first_min[-1] > lo:
            score["status"] = "NO_TEMPERATURE_SUPPORT"
        elif means is None or lo < knots[0] or hi > knots[-1]:
            score["status"] = "NO_ESTIMATE_SUPPORT"
        else:
            if len(score["window_supported_knots_k"]) < _MIN_SUPPORTED_KNOTS:
                score.update(status="NO_ESTIMATE_SUPPORT", reason="too_few_window_supported_knots_in_band")
                continue
            grid = log_temperature_grid(lo, hi)
            q_ref = _interpolate_first_crossings(temps, first_min, reference, grid)
            if not np.all(np.isfinite(q_ref)):
                score.update(status="NO_ESTIMATE_SUPPORT", reason="nonfinite_reference_at_crossing")
                continue
            e_inf, e_2 = _evaluate_from_snapshot(knots, means, grid, q_ref)
            if not (math.isfinite(e_inf) and math.isfinite(e_2)):
                score["status"] = "NO_ESTIMATE_SUPPORT"
                continue
            score.update(
                status="EVALUATED", e_inf_w=e_inf, e_2_w=e_2, rmse_w=e_2,
                targets_met=e_inf <= target_inf and e_2 <= target_2, n_scored=grid.size, reference_w=q_ref.tolist(),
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


def _build_classic_feedback_controller(config: Any) -> Any:
    """Build the frozen pareto_L2_24p5kj PI comparator on the current safety lifecycle."""
    from collections import deque

    from formal.adaptive_oed.contracts import ActionMode
    from formal.adaptive_oed.inference import PredictedGain
    from formal.adaptive_oed.planner import (
        GuardResult,
        Oed2Planner,
        _interp_q2_and_sd,
        _MenuCandidateEval,
    )

    def sigmoid(value: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))

    class ClassicFeedbackController(Oed2Planner):
        """Causal feed-forward plus PI control. Live M2 remains available for scoring."""

        name = "ClassicFeedback"
        protocol_profile = "continuous_six_phase"
        profile_id = "pareto_L2_24p5kj"

        def reset(self, config: Any) -> None:
            super().reset(replace(config, p_max_w=min(config.p_max_w, 20.0)))

        def _reset_internal(self) -> None:
            super()._reset_internal()
            self._classic_t2: deque[tuple[float, float]] = deque(maxlen=400)
            self._classic_rate_k_per_s = 0.0
            self._classic_integral_k = 0.0
            self._classic_prior_mean = self.estimator.prior.mean.copy()
            self._classic_prior_cov = self.estimator.prior.cov.copy()

        def _ingest_lifecycle_samples(self, state: Any, new_events: Any) -> bool:
            fresh: dict[tuple[str, int], tuple[float, float]] = {}
            for event in new_events:
                key = (event.source_id, event.conversion_id)
                if (
                    _observation_channel(event.channel) == "T2"
                    and event.quality == "good" and math.isfinite(event.value)
                    and math.isfinite(event.sample_time_s) and math.isfinite(event.available_time_s)
                    and event.available_time_s <= state.now_s
                    and key not in self._seen_t2_conv_ids
                ):
                    fresh.setdefault(key, (event.sample_time_s, event.value))
            self._classic_t2.extend(fresh.values())
            self._classic_rate_k_per_s = self._raw_classic_rate(state)
            return super()._ingest_lifecycle_samples(state, new_events)

        def _raw_classic_rate(self, state: Any) -> float:
            temp = self._classic_temp(state)
            cold = sigmoid((25.0 - temp) / 4.0)
            oldest = state.now_s - (10.0 - 4.0 * cold)
            points = sorted({t: value for t, value in self._classic_t2 if t >= oldest - 1e-9}.items())
            if len(points) < 3 or points[-1][0] - points[0][0] < 0.8:
                return 0.0
            times, values = np.asarray(points, dtype=float).T
            centered_times = times - np.mean(times)
            return float(-np.dot(centered_times, values - np.mean(values)) / np.dot(centered_times, centered_times))

        def _classic_temp(self, state: Any) -> float:
            temp = state.t2_latest_k
            return float(temp) if temp is not None and math.isfinite(temp) else self._config.t_init_k

        def _design_belief_and_posterior(self, live_belief: Any) -> tuple[Any, np.ndarray, np.ndarray]:
            return self._frozen_prior_snapshot, self._classic_prior_mean, self._classic_prior_cov

        def _update_engagement_state(self, state: Any, t2_cur: float, obs_cool_rate: float) -> None:
            super()._update_engagement_state(state, t2_cur, self._classic_rate_k_per_s)

        def _evaluate_terminal_ramp_onset(
            self, state: Any, design_belief: Any, design_cov: Any, obs_cool_rate: float,
        ) -> tuple[bool, float]:
            t2 = self._classic_temp(state)
            predicted = t2 - 2.0 * max(self._classic_rate_k_per_s, 0.0)
            return (
                self._emitted_active_tick and state.last_applied_power_w > 0.0
                and state.power_a_w > 0.0 and state.power_b_w > 0.0
                and (t2 <= 5.4 or predicted <= 4.75),
                120.0,
            )

        def _build_admissible_menu(
            self, state: Any, belief: Any, posterior_cov: Any, vb_power_w: float, obs_cool_rate: float,
        ) -> list[tuple[str, ActionMode, GuardResult]]:
            name, mode = ("classic_pareto_L2_24p5kj", "hold_pace") if self._engaged else ("pre_engage_free", "free")
            target = self._classic_demand(state, self._config.dt_control_s)[0] if self._engaged else 0.0
            return [(name, mode, GuardResult(target, False, False, False, False, "classic_single_policy"))]

        def _evaluate_menu(self, state: Any, live_belief: Any, admissible: Any) -> list[_MenuCandidateEval]:
            menu_id, mode, guard = admissible[0]
            prior = self._frozen_prior_snapshot
            window = self._certifiable_active_window(
                state=state, belief=prior, cooling_rate_k_per_s=self._classic_rate_k_per_s,
            )
            gain = PredictedGain(
                predicted_q2_sd_w=prior.q2_sd_w,
                predicted_rms_sd_w=float(np.sqrt(np.mean(np.square(prior.q2_sd_w)))),
                predicted_max_sd_w=max(prior.q2_sd_w),
                sd_reduction_rms_w=0.0,
                sd_reduction_max_w=0.0,
                predicted_cooling_rate_k_per_s=window.cooling_rate_k_per_s,
                predicted_t2_end_k=self._classic_temp(state),
                predicted_span_k=0.0,
                predicted_visited_mask=prior.visited_mask,
                predicted_window_s=window.duration_s,
            )
            return [_MenuCandidateEval(menu_id, mode, guard.power_w, guard.power_w, guard, window, gain, 0.0, 0.0)]

        def _certifiable_active_window(self, *, state: Any, belief: Any, cooling_rate_k_per_s: float) -> Any:
            return super()._certifiable_active_window(
                state=state, belief=self._frozen_prior_snapshot, cooling_rate_k_per_s=self._classic_rate_k_per_s,
            )

        def _live_best_marginal_gain(self, state: Any, live_belief: Any, evals: Any) -> float:
            return 0.0

        def _deadline_fallback(
            self, state: Any, belief: Any, dt_s: float, obs_cool_rate: float, ledger: Any,
            t0: float, applied_interval_s: tuple[float, float],
        ) -> Any:
            return super()._deadline_fallback(
                state, belief, dt_s, self._classic_rate_k_per_s, ledger, t0, applied_interval_s,
            )

        def _classic_demand(self, state: Any, elapsed: float) -> tuple[float, float, float, float]:
            temp = self._classic_temp(state)
            rate = self._classic_rate_k_per_s
            previous = max(0.0, state.last_applied_power_w)

            lead_s = 4.0 - sigmoid((25.0 - temp) / 5.0)
            predicted = max(3.0, temp - lead_s * max(rate, 0.0))
            warm = sigmoid((predicted - 115.0) / 20.0)
            cold = sigmoid((20.0 - predicted) / 4.0)
            if warm + cold > 1.0:
                warm, cold = warm / (warm + cold), cold / (warm + cold)
            mid = max(0.0, 1.0 - warm - cold)
            alpha = 0.138 * warm + 0.190 * mid + 0.80 * cold
            target_rate = 0.087 * warm + 0.066 * mid + 0.030 * cold
            kp = 6.0 * warm + 8.0 * mid + 7.0 * cold
            ki = 0.08 * warm + 0.15 * mid + 0.38 * cold
            q2_w, _ = _interp_q2_and_sd(max(predicted, 4.5), self._frozen_prior_snapshot, self._classic_prior_cov)
            net = max(0.0, q2_w - max(0.0, self._frozen_prior_snapshot.background_mean_w))
            net *= min(1.0, max(0.0, predicted - 2.9) / (4.5 - 2.9))
            error = rate - target_rate
            desired = alpha * net + kp * error + ki * self._classic_integral_k
            floor = self._p_min_active_w(net, temp)
            target = min(self._config.p_max_w, 1.28 * max(net, 0.15), max(floor, desired))
            if rate < 0.006:
                backoff = min(1.0, 50.0 * (0.006 - rate))
                target = min(target, max(floor, previous - backoff * elapsed))
            return target, desired, error, ki

        def _compute_smooth_command(
            self, *, target_power_w: float, state: Any, live_belief: Any, mode: ActionMode, dt_s: float,
            obs_cool_rate: float, mutate: bool = True,
        ) -> GuardResult:
            rate = self._classic_rate_k_per_s
            elapsed = max(dt_s, 1e-3)
            active = self._lifecycle_phase == "ACTIVE_CONTINUOUS_HEATING"
            if active:
                target_power_w, desired, error, ki = self._classic_demand(state, elapsed)
            elif self._lifecycle_phase == "TERMINAL_RAMP_DOWN" and rate < 0.008:
                previous = max(0.0, state.last_applied_power_w)
                backoff = min(1.8, 0.4 + 140.0 * (0.008 - rate))
                target_power_w = min(target_power_w, max(0.0, previous - backoff * elapsed))
            guard = super()._compute_smooth_command(
                target_power_w=target_power_w, state=state, live_belief=live_belief, mode=mode,
                dt_s=dt_s, obs_cool_rate=rate, mutate=mutate,
            )
            if active and mutate and not self._tripped:
                if self._engagement_ramp_factor(state.now_s) >= 0.99:
                    saturation = guard.power_w - desired
                    integrate_error = (saturation >= -1e-6 or error < 0.0) and (saturation <= 1e-6 or error > 0.0)
                    rate_i = saturation / (ki * 4.0) + (error if integrate_error else 0.0)
                    self._classic_integral_k = max(-3.0, min(3.0, self._classic_integral_k + elapsed * rate_i))
                else:
                    self._classic_integral_k *= math.exp(-elapsed / 4.0)
            return guard

    controller = ClassicFeedbackController(clock_fn=lambda: 0.0)
    controller.reset(config)
    return controller


COMPARISON_ARMS = (
    "B3_oed2", "B3_frozen", "B2_preopt", "Snodgrass_deriv_with_m2_bayes", "ClassicFeedback",
)
DEFAULT_REFERENCE_ARM = "B3_oed2"
_LEGACY_METHODS = {
    "B0": "B0_stationary", "B1": "B1_free", "B2": "B2_cvtl",
    "B0_stationary": "B0_stationary", "B1_free": "B1_free", "B2_cvtl": "B2_cvtl",
    "B0_stationary_with_m2_bayes": "B0_stationary_with_m2_bayes",
    "B1_free_with_m2_bayes": "B1_free_with_m2_bayes",
    "B2_cvtl_with_m2_bayes": "B2_cvtl_with_m2_bayes",
}


def build_dispatcher_controller(
    arm: str, config: Any, *, rmax_mode: Literal["E1", "E2"] = DEFAULT_PROTOCOL,
    settlement_cfg: SequentialSettlementConfig | None = None,
) -> Any:
    """Build an offline arm with the common R4 rule, or a labelled legacy diagnostic."""
    from formal.adaptive_oed.benchmark import build_controller
    from formal.adaptive_oed.settlement_v2 import wrap_r4_controller

    if arm not in COMPARISON_ARMS:
        if arm not in _LEGACY_METHODS:
            raise ValueError(f"unknown dispatcher arm: {arm!r}")
        return build_controller(_LEGACY_METHODS[arm], config)

    if arm == "ClassicFeedback":
        controller = _build_classic_feedback_controller(config)
    else:
        controller = build_controller(arm, config, enable_terminal_settle=True)
    if hasattr(controller, "set_clock_fn"):
        # Open comparisons use the same deterministic virtual compute clock.
        controller.set_clock_fn(lambda: 0.0)
    return wrap_r4_controller(
        controller, config, rmax_mode=rmax_mode, settlement_cfg=settlement_cfg,
    )


def _comparison_group(arm: str, horizon_s: float) -> str:
    from formal.adaptive_oed.settlement_v2 import R4_HORIZON_S

    if arm not in COMPARISON_ARMS:
        return "legacy_diagnostic"
    return "common_r4" if horizon_s == R4_HORIZON_S else "open_diagnostic_r4"


class _RecordDescent:
    """Observe the evaluator's actions and freeze one posterior at BASE_SETTLED."""

    def __init__(
        self, controller: Any, *, run_id: str, arm: str, scenario_id: str, seed: int,
        configuration: dict[str, Any],
    ) -> None:
        self.controller = controller
        self.identity = {"run_id": run_id, "arm": arm, "scenario_id": scenario_id, "seed": seed}
        self.configuration = configuration
        self._reset_record()

    def _reset_record(self) -> None:
        self.energy_j = 0.0
        self.tick_index = -1
        self.freeze_tick_index: int | None = None
        self.freeze_configuration: dict[str, Any] | None = None
        self.snapshot: dict[str, Any] | None = None
        self.frozen_t2: list[InputEvent] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.controller, name)

    def reset(self, config: Any) -> None:
        self._reset_record()
        self.controller.reset(config)

    def step(self, state: Any, new_events: Any, ledger: ObservationLedger) -> Any:
        self.tick_index += 1
        self.energy_j = state.energy_delivered_j
        action = self.controller.step(state, new_events, ledger)
        if action.lifecycle_phase == "BASE_SETTLED" and self.freeze_tick_index is None:
            self.freeze_tick_index = self.tick_index
            self.frozen_t2 = ledger.channel_series("T2")
            try:
                self.freeze_configuration = deepcopy(self.configuration)
                if getattr(self.controller, "stopping_rule_id", None) == R4_STOPPING_RULE_ID:
                    self.freeze_configuration["r4_origin"] = {
                        "off_time_s": self.controller.off_time_s,
                        "off_tick_idx": self.controller.off_tick_idx,
                        "off_candidate_since_s": self.controller._zero_candidate_since_s,
                    }
                self.snapshot = capture_descent_snapshot(
                    self.controller, **self.identity, tick_index=self.tick_index,
                    t_s=state.now_s, ledger=ledger, configuration=self.freeze_configuration,
                )
            except (TypeError, ValueError) as exc:
                self.snapshot = {"capture_error": str(exc)}
        return action


def _tripped_or_inhibited(lifecycle: dict[str, Any]) -> bool:
    return lifecycle.get("trip_time_s") is not None or bool(
        lifecycle.get("trip_count") or lifecycle.get("external_inhibit_count")
    )


def _completed_lifecycle(lifecycle: dict[str, Any], elapsed_s: Any) -> bool:
    phases = lifecycle.get("phases_seen")
    engage, off, settled = (
        lifecycle.get(key) for key in ("engage_time_s", "zero_confirmed_s", "base_settled_s")
    )
    return (
        isinstance(phases, (list, tuple)) and "RUN_COMPLETE" in phases and not _tripped_or_inhibited(lifecycle)
        and all(_is_finite_snapshot_number(t) for t in (engage, off, settled, elapsed_s))
        and 0 <= engage < off < settled < elapsed_s
    )


def _descent_claim_status(
    ledger: ObservationLedger, freeze_s: float, off_s: float, release_s: float,
) -> str:
    """Recheck the fitted prefix, then the confirmation tick's OFF support."""
    review_s = ledger.latest_ingest_s
    status = check_claim_eligibility(
        True, {"channels": REPLAY_CONFLICT_CHANNELS, "intervals": ((0.0, freeze_s),)},
        freeze_s, review_s, ledger, off_intervals=((off_s, freeze_s),),
    )
    if status != "ELIGIBLE":
        return status
    if review_s < release_s:
        return "UNVERIFIED"
    release_interval = ((freeze_s, release_s),)
    return check_claim_eligibility(
        True, {"channels": ("P_a", "P_b"), "intervals": release_interval},
        freeze_s, review_s, ledger, off_intervals=release_interval,
    )


def _blackman_claim_status(ledger: ObservationLedger, report: dict[str, Any], freeze_s: float) -> str:
    support = report.get("observation_support_s")
    if not (
        isinstance(support, (list, tuple)) and len(support) == 2
        and all(map(_is_finite_snapshot_number, support)) and support[0] <= support[1]
    ):
        return "UNVERIFIED"
    return check_claim_eligibility(
        True, {"channels": ("T2",), "intervals": (tuple(support),)}, freeze_s, ledger.latest_ingest_s, ledger,
    )


def _run_descent(
    scenario: Any, arm: str, horizon_s: float, *,
    t_init_k: float = DEFAULT_T_INIT_K, rmax_mode: Literal["E1", "E2"] = DEFAULT_PROTOCOL,
    settlement_cfg: SequentialSettlementConfig | None = None,
) -> dict[str, Any]:
    from formal.adaptive_oed.certify_trace import (
        RationalEvent,
        has_cooling_direction,
        to_rational,
    )
    from formal.adaptive_oed.evaluator import _execute_closed_loop_core, _sha256_json
    from formal.adaptive_oed.planner import PlannerConfig
    from formal.adaptive_oed.rmax_blackman import evaluate_rmax_blackman_v2
    from formal.adaptive_oed.settlement_v2 import R4_SAMPLE_INTERVAL_S

    config = PlantConfig(
        t_init_k=t_init_k, max_horizon_s=horizon_s, ls218_poll_interval_s=R4_SAMPLE_INTERVAL_S,
    )
    controller = build_dispatcher_controller(
        arm, config, rmax_mode=rmax_mode, settlement_cfg=settlement_cfg,
    )
    common = arm in COMPARISON_ARMS
    group = _comparison_group(arm, horizon_s)
    protocol = controller.protocol if common else {
        "stopping_rule_id": f"legacy:{arm}", "simulator": asdict(config),
    }
    planner_config = getattr(controller, "_planner_cfg", getattr(controller, "planner_cfg", None))
    configuration = {
        "protocol": protocol,
        # Commit to generator settings without publishing the simulation truth.
        "scenario_sha256": _sha256_json(_snapshot_json(scenario)),
        "planner": asdict(planner_config) if planner_config is not None else None,
    }
    if arm == "ClassicFeedback":
        configuration["classic_feedback"] = {
            "profile_id": controller.profile_id,
            "p_max_w": controller._config.p_max_w,
        }
    run_key = json.dumps(
        [scenario.scenario_id, scenario.seed, arm, configuration], sort_keys=True, separators=(",", ":"),
    ).encode()
    run_id = hashlib.sha256(run_key).hexdigest()
    recorder = _RecordDescent(
        controller, run_id=run_id, arm=arm, scenario_id=scenario.scenario_id,
        seed=scenario.seed, configuration=configuration,
    )
    outcome, _, ledger, truth, _, _ = _execute_closed_loop_core(scenario, config, recorder)
    adherence = outcome.extra["protocol_adherence"]
    lifecycle = adherence["lifecycle_events"]
    start_s, end_s = lifecycle["engage_time_s"], lifecycle["zero_confirmed_s"]
    settled_s = lifecycle["base_settled_s"]
    looks = getattr(controller, "sequential_looks", ())
    legacy_settlement_status = outcome.extra["settlement_status"]
    tripped_or_inhibited = _tripped_or_inhibited(lifecycle)
    nominal_completion = _completed_lifecycle(lifecycle, outcome.total_time_s)
    run_complete = nominal_completion and legacy_settlement_status == "settled"
    witness = getattr(controller, "settlement_witness", None)
    r4_accepted = common and bool(looks) and looks[-1].settled_accepted
    off_ab_confirmed = (
        witness is not None and witness.branch_a_off_confirmed is True and witness.branch_b_off_confirmed is True
    )
    if common:
        # The base evaluator retains its legacy window witness. Its distinct
        # certification result cannot substitute for or veto the R4 verdict.
        run_complete = (
            nominal_completion and controller.r4_completed and r4_accepted
            and witness is not None and witness.settled
            and off_ab_confirmed
        )
    observations = ledger.channel_series("T2")
    times = np.asarray([event.sample_time_s for event in observations])
    temperatures = np.asarray([event.value for event in observations])
    good = np.asarray([event.quality == "good" for event in observations], dtype=bool) & np.isfinite(temperatures)
    t_truth = np.asarray(truth.history_t_s)
    t2_truth = np.asarray(truth.history_t2_k)
    rmax = {"verdict_full": "UNRESOLVED", "reason": "missing_engagement_or_zero_load", "protocol": rmax_mode}
    rmax_claim = "UNVERIFIED"
    direction_ok = False
    if start_s is not None and end_s is not None:
        rmax = evaluate_rmax_blackman_v2(
            times, temperatures, good_mask=good,
            t_eval_start_s=start_s, t_eval_end_s=end_s, truth_times_s=t_truth, truth_vals_k=t2_truth,
            protocol=rmax_mode,
        )
        rmax_claim = _blackman_claim_status(ledger, rmax, outcome.total_time_s)
        if rmax_claim != "ELIGIBLE" and rmax.get("observation_support_s") is not None:
            rmax.update(
                verdict="UNRESOLVED", verdict_full="UNRESOLVED", verdict_interior="UNRESOLVED",
                rmax_full_status="UNRESOLVED", rmax_interior_status="UNRESOLVED",
                full_qualified=False, interior_qualified=False,
                reason=rmax_claim, full_unqualified_reason=rmax_claim,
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
    expected_bindings = None
    descent_claim = "UNVERIFIED"
    if settled_s is not None and recorder.freeze_tick_index is not None:
        expected_bindings = descent_snapshot_bindings(
            **recorder.identity, tick_index=recorder.freeze_tick_index, t_s=settled_s,
            ledger=ledger, configuration=recorder.freeze_configuration,
        )
        if end_s is not None:
            descent_claim = _descent_claim_status(ledger, settled_s, end_s, outcome.total_time_s)
    run_complete = run_complete and descent_claim == "ELIGIBLE"
    frozen_t2 = recorder.frozen_t2 if recorder.freeze_tick_index is not None else observations
    bands = score_frozen_descent(
        recorder.snapshot, t2_truth, np.asarray(truth.history_q2_w),
        tripped_or_inhibited=tripped_or_inhibited, completed=run_complete, expected_bindings=expected_bindings,
        claim_eligibility=descent_claim, time_s=t_truth,
        observed_temperature_k=[event.value for event in frozen_t2],
        observed_times_s=[event.sample_time_s for event in frozen_t2],
        observed_available_s=[event.available_time_s for event in frozen_t2],
    )
    localized_response = None
    if run_complete and recorder.snapshot is not None:
        try:
            payload = validate_descent_snapshot(recorder.snapshot, expected_bindings=expected_bindings)
        except ValueError:
            pass
        else:
            localized_response = check_localized_feature_response(payload["belief"]["t_grid_k"])
    stopping_rule_id = protocol["stopping_rule_id"]
    cadence_hz = getattr(controller, "cadence_hz", None)
    protocol_digest = getattr(controller, "protocol_digest", None)
    snapshot = _bind_band_evidence(recorder.snapshot, bands)
    snapshot_sha256 = snapshot.get("snapshot_sha256") if snapshot else None
    return {
        "run_id": run_id, "scenario": scenario.scenario_id, "seed": scenario.seed, "arm": arm, "origin": "test_only",
        "elapsed_s": outcome.total_time_s, "energy_j": recorder.energy_j, "t_init_k": config.t_init_k,
        "off_ab_confirmed": off_ab_confirmed,
        "run_complete": run_complete, "legacy_settlement_status": legacy_settlement_status,
        "legacy_settlement_failure_reason": adherence["settlement_failure_reason"],
        "legacy_evaluator_settlement_check": {
            "witness_source": R4_STOPPING_RULE_ID if common else "native",
            "status": legacy_settlement_status,
            "verified": adherence["settlement_verified"],
            "failure_reason": adherence["settlement_failure_reason"],
            "env_displacement_upper_k": witness.env_displacement_upper_k if witness else None,
            "env_displacement_limit_k": (planner_config or PlannerConfig()).settle_env_tol_k,
        },
        "r4_settlement": {
            "accepted": r4_accepted,
            "run_complete": run_complete,
            "accepted_look_after_off_s": looks[-1].scheduled_s_k if r4_accepted else None,
            "bound_a_1200_k": looks[-1].eq_bounds.r_eq_upper_t2_1200_k if r4_accepted else None,
        } if common else None,
        "comparison_group": group, "tripped_or_inhibited": tripped_or_inhibited,
        "stopping_rule_id": stopping_rule_id, "cadence_hz": cadence_hz, "protocol_digest": protocol_digest,
        "r4_decision": protocol.get("decision"),
        "common_protocol": protocol if common else None,
        "snapshot": snapshot,
        "snapshot_sha256": snapshot_sha256,
        "lifecycle": lifecycle,
        "descent_claim_eligibility": descent_claim,
        "rmax_claim_eligibility": rmax_claim,
        "descent_quality_ok": direction_ok and rmax["verdict_full"].lower() == "pass",
        "rmax": rmax, "settlement_looks": [asdict(look) for look in looks],
        "temperature_bands": bands,
        "band_results_sha256": _band_results_sha256(snapshot_sha256, bands),
        "temperature_band_scope": "first_downward_crossings_from_launch_through_initial_base_settlement",
        "localized_feature_response": localized_response,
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


def _band_results_sha256(snapshot_sha256: Any, bands: Any) -> str:
    from formal.adaptive_oed.evaluator import _sha256_json

    return _sha256_json({"snapshot_sha256": snapshot_sha256, "temperature_bands": bands})


def _band_evidence_sha256(bands: dict[str, Any]) -> str:
    from formal.adaptive_oed.evaluator import _sha256_json

    return _sha256_json({
        name: {key: band.get(key) for key in ("reference_w", "observed_interior_count", "observed_max_log_gap")}
        for name, band in bands.items() if band["status"] == "EVALUATED"
    })


def _bind_band_evidence(snapshot: dict[str, Any] | None, bands: dict[str, Any]) -> dict[str, Any] | None:
    """Bind the reference grid and coverage to a publication of the frozen belief.

    Only the publication is extended. The causal belief and its freeze coordinates
    are unchanged. These hashes are consistency checks, not signatures.
    """
    from formal.adaptive_oed.evaluator import _sha256_json

    if snapshot is None or not any(band["status"] == "EVALUATED" for band in bands.values()):
        return snapshot
    payload = {**snapshot["payload"], "band_evidence_sha256": _band_evidence_sha256(bands)}
    return {"payload": payload, "snapshot_sha256": _sha256_json(payload)}


def _verified_evaluated_bands(run: dict[str, Any], *, qualified: bool) -> set[str]:
    bands = run.get("temperature_bands")
    snapshot_sha256 = run.get("snapshot_sha256")
    if not isinstance(bands, dict) or bands.keys() != TEMPERATURE_BANDS.keys():
        raise ValueError("invalid_band_record")
    try:
        expected_digest = _band_results_sha256(snapshot_sha256, bands)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid_band_record") from exc
    if run.get("band_results_sha256") != expected_digest:
        raise ValueError("band_results_digest_mismatch")

    evaluated = set()
    for (band, (lo, hi)), (target_inf, target_2) in zip(
        TEMPERATURE_BANDS.items(), _BAND_TARGETS_W["path"], strict=True,
    ):
        result = bands[band]
        if not isinstance(result, dict):
            raise TypeError(f"invalid_band_metrics:{band}")
        status, n_scored = result.get("status"), result.get("n_scored")
        metrics = (result.get("rmse_w"), result.get("e_inf_w"), result.get("e_2_w"))
        targets_met = result.get("targets_met")
        if status == "EVALUATED":
            valid = (
                type(n_scored) is int and n_scored == LOG_T_POINTS
                and type(result.get("n_points")) is int and result["n_points"] == LOG_T_POINTS
                and result.get("support_k") == [lo, hi]
                and type(targets_met) is bool
                and all(_is_finite_snapshot_number(value) and value >= 0.0 for value in metrics)
                and metrics[0] == metrics[2] <= metrics[1]
                and result.get("target_e_inf_w") == target_inf and result.get("target_e_2_w") == target_2
                and targets_met == (metrics[1] <= target_inf and metrics[2] <= target_2)
                and _observation_support(result.get("observed_interior_count"), result.get("observed_max_log_gap"), lo, hi)
                and result.get("observed_temperature_band_fully_covered") is True
                and result.get("observed_temperature_coverage_k") == [lo, hi]
            )
            evaluated.add(band)
        else:
            valid = (
                status in (
                    "TRIP_OR_INHIBITED", "RUN_INCOMPLETE", "SNAPSHOT_MISSING", "SNAPSHOT_INVALID",
                    "NO_TEMPERATURE_SUPPORT", "NO_ESTIMATE_SUPPORT",
                )
                and type(n_scored) is int and n_scored == 0
                and all(value is None for value in (*metrics, targets_met))
            )
        if not valid:
            raise ValueError(f"invalid_band_metrics:{band}")

    if evaluated:
        if not qualified:
            raise ValueError("evaluated_bands_without_qualified_descent")
        payload = _validated_run_snapshot(
            run, settled=run["lifecycle"]["base_settled_s"],
            eval_tick=run["settlement_looks"][-1].get("eval_tick_idx"),
        )
        belief = payload["belief"]
        if not all(map(_is_finite_snapshot_number, belief["q2_mean_w"])):
            raise ValueError("band_snapshot_estimate_nonfinite")
        if payload.get("band_evidence_sha256") != _band_evidence_sha256(bands):
            raise ValueError("band_snapshot_evidence_mismatch")
        means = np.asarray(belief["q2_mean_w"], dtype=float)
        supported_knots = [k for k, seen in zip(belief["t_grid_k"], belief["visited_mask"], strict=True) if seen]
        for band in sorted(evaluated):
            lo, hi = TEMPERATURE_BANDS[band]
            knots = [k for k in supported_knots if lo <= k <= hi]
            record = bands[band]
            reference = record.get("reference_w")
            if (
                len(knots) < _MIN_SUPPORTED_KNOTS or record.get("window_supported_knots_k") != knots
                or not isinstance(reference, list) or len(reference) != LOG_T_POINTS
                or not all(map(_is_finite_snapshot_number, reference))
            ):
                raise ValueError(f"invalid_band_metrics:{band}")
            e_inf, e_2 = _evaluate_from_snapshot(
                belief["t_grid_k"], means, log_temperature_grid(lo, hi), np.asarray(reference, dtype=float),
            )
            if (e_inf, e_2) != (record["e_inf_w"], record["e_2_w"]):
                raise ValueError(f"band_snapshot_score_mismatch:{band}")
    return evaluated


def _validated_run_snapshot(run: dict[str, Any], *, settled: float, eval_tick: int) -> dict[str, Any]:
    snapshot = run.get("snapshot")
    if not isinstance(snapshot, dict) or snapshot.get("snapshot_sha256") != run.get("snapshot_sha256"):
        raise ValueError("band_snapshot_binding_mismatch")
    return validate_descent_snapshot(snapshot, expected_bindings={
        "run_id": run.get("run_id"), "arm": run.get("arm"), "scenario_id": run.get("scenario"),
        "seed": run.get("seed"), "t_s": settled, "tick_index": eval_tick,
    })


def _verified_protocol_digest(run: dict[str, Any]) -> str | None:
    from formal.adaptive_oed.evaluator import _sha256_json

    protocol = run.get("common_protocol")
    rmax = run.get("rmax")
    if not isinstance(protocol, dict) or not isinstance(rmax, dict):
        return None
    rule = protocol.get("rmax")
    simulator = protocol.get("simulator")
    t_init = run.get("t_init_k")
    if (
        not isinstance(simulator, dict) or not _is_finite_snapshot_number(t_init) or t_init <= 0
        or not _is_finite_snapshot_number(simulator.get("t_init_k")) or simulator["t_init_k"] != t_init
        or not isinstance(rule, dict) or rule.get("mode") not in ("E1", "E2")
        or protocol.get("rmax_rule_id") != RMAX_RULE_ID
        or protocol.get("stopping_rule_id") != run.get("stopping_rule_id")
    ):
        return None
    try:
        rule_digest = _sha256_json(rule)
        if (
            rule_digest != _sha256_json(rmax_protocol_manifest(rule["mode"]))
            or rule_digest != _sha256_json(rmax.get("operator_parameters"))
            or not _rmax_audits_match_rule(rmax, rule)
        ):
            return None
        expected = _sha256_json(protocol)
    except (TypeError, ValueError, OverflowError):
        return None
    return expected if run.get("protocol_digest") == expected else None


def _rmax_audits_match_rule(report: dict[str, Any], rule: dict[str, Any]) -> bool:
    from formal.adaptive_oed.evaluator import _sha256_json

    rejected = "operator_parameters_outside_calibrated_passport"
    if report.get("reason") == rejected or report.get("full_unqualified_reason") == rejected:
        return False
    expected = {
        "standard": rule["rmax_rule_id"], "protocol": rule["mode"], "tol_k": rule["tol_k"],
        "alpha": rule["alpha"], "q_interior_k": rule["q_k"], "uses_oracle_noise": False,
    }
    if _sha256_json({key: report.get(key) for key in expected}) != _sha256_json(expected):
        return False
    # An early unresolved report has no rows to audit. Any recorded audit must
    # agree with the invocation. Observed gaps and buffers are measurements.
    early_unresolved = (
        isinstance(report.get("reason"), str) and report["reason"] == report.get("full_unqualified_reason")
        and all(report.get(key) == "UNRESOLVED" for key in ("verdict", "verdict_full", "verdict_interior"))
    )
    for section, keys in (
        ("operator_audit", ("fs_hz", "window_dur_s", "max_qualified_gap_s")),
        ("harmonic_bound_meta", ("f_band_hz", "harmonics", "a_gm_sum_k")),
        ("eval_endpoint_audit", ("required_buffer_s",)),
    ):
        if section not in report:
            if early_unresolved:
                continue
            return False
        audit = report[section]
        if not isinstance(audit, dict):
            return False
        if _sha256_json({key: audit.get(key) for key in keys}) != _sha256_json({key: rule[key] for key in keys}):
            return False
        if section == "eval_endpoint_audit" and rule["mode"] == "E1" and report.get("verdict_full") == "PASS":
            window = report.get("eval_window_s")
            support = report.get("observation_support_s")
            buffer_s, gap_s = rule["required_buffer_s"], rule["max_qualified_gap_s"]
            if (
                not isinstance(window, list) or len(window) != 2
                or not all(map(_is_finite_snapshot_number, window))
                or not isinstance(support, list) or len(support) != 2
                or not all(map(_is_finite_snapshot_number, support))
                or not -1e-9 <= window[0] - buffer_s - support[0] <= gap_s + 1e-9
                or not -1e-9 <= support[1] - window[1] - buffer_s <= gap_s + 1e-9
                or any(
                    not _is_finite_snapshot_number(audit.get(f"requested_{edge}_s"))
                    or audit[f"requested_{edge}_s"] != endpoint
                    or audit.get(f"{side}_buffer_ok") is not True
                    or not _is_finite_snapshot_number(audit.get(f"{side}_buffer_s"))
                    or audit[f"{side}_buffer_s"] + 1e-12 < rule["required_buffer_s"]
                    for edge, side, endpoint in zip(("start", "end"), ("left", "right"), window, strict=True)
                )
                or audit.get("explicit_right_endpoint_evaluated") is not True
                or type(report.get("n_truncated_edge_rows")) is not int or report["n_truncated_edge_rows"] != 0
                or not _is_finite_snapshot_number(report.get("max_qualified_support_gap_s"))
                or not 0 < report["max_qualified_support_gap_s"] <= rule["max_qualified_gap_s"]
            ):
                return False
        if section == "harmonic_bound_meta":
            step = audit.get("df_hz")
            if not _is_finite_snapshot_number(step) or not math.isclose(
                step, rule["f_grid_step_hz"], rel_tol=0.0, abs_tol=1e-12,
            ):
                return False
    return True


def _verified_r4_passport(protocol: dict[str, Any]) -> SequentialSettlementConfig | None:
    """Rebuild the physical passport from its declared qualification inputs."""
    from formal.adaptive_oed.evaluator import _sha256_json

    raw = protocol.get("settlement")
    if not isinstance(raw, dict):
        return None
    bounds = raw.get("tail_remainder_bounds_k")
    if not (
        raw.get("tail_origin_rule") == R4_TAIL_ORIGIN_RULE
        and isinstance(bounds, (list, tuple)) and len(bounds) == 3
        and all(_is_finite_snapshot_number(value) and value >= 0 for value in bounds)
    ):
        return None
    passport = SequentialSettlementConfig(
        tail_envelope_class=raw.get("tail_envelope_class"), tail_remainder_bounds_k=tuple(bounds),
        eq_tol_primary_k=raw.get("eq_tol_primary_k"),
    )
    try:
        expected = r4_protocol_manifest(
            PlantConfig(**protocol["simulator"]), rmax_mode=protocol["rmax"]["mode"], settlement_cfg=passport,
        )
        return passport if _sha256_json(protocol) == _sha256_json(expected) else None
    except (TypeError, ValueError, OverflowError, KeyError):
        return None


def _qualified_descent(run: dict[str, Any], *, ledger: ObservationLedger | None = None) -> bool:
    from formal.adaptive_oed.evaluator import _sha256_json
    from formal.adaptive_oed.rmax_blackman import PASSPORT_TOL_K
    from formal.adaptive_oed.settlement_v2 import (
        R4_SAMPLE_INTERVAL_S,
        verify_r4_ledger_claim,
    )

    if (
        run.get("run_complete") is not True or run.get("tripped_or_inhibited") is not False
        or run.get("off_ab_confirmed") is not True or run.get("descent_quality_ok") is not True
        or run.get("descent_claim_eligibility") != "ELIGIBLE" or run.get("rmax_claim_eligibility") != "ELIGIBLE"
        or run.get("cadence_hz") != 1 / R4_SAMPLE_INTERVAL_S
    ):
        return False
    r4, looks, rmax, lifecycle, protocol = (
        run.get(key) for key in ("r4_settlement", "settlement_looks", "rmax", "lifecycle", "common_protocol")
    )
    if not (
        isinstance(lifecycle, dict) and _completed_lifecycle(lifecycle, run.get("elapsed_s"))
        and isinstance(r4, dict) and r4.get("accepted") is True and r4.get("run_complete") is True
        and isinstance(looks, list) and looks and isinstance(looks[-1], dict)
        and isinstance(protocol, dict) and isinstance(protocol.get("settlement"), dict)
        and isinstance(protocol.get("decision"), dict)
        and isinstance(rmax, dict) and rmax.get("full_qualified") is True
        and rmax.get("interior_qualified") is True
        and all(rmax.get(field) == "PASS" for field in ("verdict", "verdict_full", "verdict_interior"))
    ):
        return False

    engage, off, settled = (lifecycle[key] for key in ("engage_time_s", "zero_confirmed_s", "base_settled_s"))
    look = looks[-1]
    passport = _verified_r4_passport(protocol)
    if passport is None:
        return False
    schedule = passport.look_times_s
    index, scheduled, actual = (look.get(key) for key in ("look_index", "scheduled_s_k", "actual_elapsed_s"))
    eval_tick, off_tick = look.get("eval_tick_idx"), look.get("off_tick_idx")
    dt = protocol["simulator"].get("dt_control_s")
    horizon_s = protocol["simulator"].get("max_horizon_s")
    if not (
        look.get("settled_accepted") is True and look.get("status") == "passed" and look.get("schedule_ok") is True
        and _is_finite_snapshot_number(look.get("off_time_s")) and look["off_time_s"] == off
        and _is_finite_snapshot_number(look.get("eval_time_s")) and look["eval_time_s"] == settled
        and type(index) is int and 0 <= index < len(schedule)
        and _is_finite_snapshot_number(scheduled) and scheduled == schedule[index] == r4.get("accepted_look_after_off_s")
        and type(eval_tick) is int and type(off_tick) is int and 0 <= off_tick < eval_tick
        and _is_finite_snapshot_number(eval_tick)
        and _is_finite_snapshot_number(dt) and dt > 0
        and abs((eval_tick - off_tick) * dt - scheduled) <= 1e-5
        and _is_finite_snapshot_number(horizon_s) and 0 < horizon_s and run["elapsed_s"] <= horizon_s
        and abs(run["elapsed_s"] - settled - dt) <= 1e-5
        and _is_finite_snapshot_number(actual)
        and abs(actual - scheduled) <= 1e-5 and abs(actual - (settled - off)) <= 1e-5
        and not any(isinstance(prior, dict) and prior.get("settled_accepted") is True for prior in looks[:-1])
    ):
        return False

    try:
        configuration = _validated_run_snapshot(run, settled=settled, eval_tick=eval_tick)["configuration"]
    except ValueError:
        return False
    origin = configuration.get("r4_origin") if isinstance(configuration, dict) else None
    if not (
        isinstance(origin, dict)
        and _is_finite_snapshot_number(origin.get("off_time_s")) and origin["off_time_s"] == off
        and type(origin.get("off_tick_idx")) is int and origin["off_tick_idx"] == off_tick
        and _is_finite_snapshot_number(origin.get("off_candidate_since_s"))
        and engage <= origin["off_candidate_since_s"] <= off
        and _sha256_json(configuration.get("protocol")) == _sha256_json(protocol)
    ):
        return False

    terms = {key: look.get(key) for key in ("d_hat_full_k", "se_full_k", "b_gm_k", "b_init_k", "b_shape_k")}
    two_block_diff, two_block_abs = look.get("two_block_diff_k"), look.get("two_block_abs_k")
    if (
        not all(map(_is_finite_snapshot_number, (*terms.values(), two_block_diff, two_block_abs)))
        or any(terms[key] < 0 for key in ("se_full_k", "b_gm_k", "b_init_k", "b_shape_k"))
        or abs(two_block_diff) != two_block_abs or two_block_abs > passport.two_block_tol_k
    ):
        return False
    drift_base, drift = r4_drift_budget_k(passport, **terms)
    if look.get("u_seq_base_k") != drift_base or look.get("u_seq_guarded_k") != drift or drift > passport.drift_tol_k:
        return False

    eq_bounds = look.get("eq_bounds")
    if not isinstance(eq_bounds, dict):
        return False
    rho = eq_bounds.get("rho_disc_t2_1200")
    checks = eq_bounds.get("eq_verified_by_tol")
    primary = checks.get(f"{1000 * passport.eq_tol_primary_k:g}mK") if isinstance(checks, dict) else None
    bound_a, decision, rmax_upper = r4.get("bound_a_1200_k"), protocol["decision"], rmax.get("u_full_k")
    budgets = eq_bounds.get("tail_remainder_bounds_k")
    times = look.get("t2_post_off_sample_times_s")
    n_samples_ols = look.get("n_samples_ols")
    if not (
        isinstance(budgets, (list, tuple)) and all(map(_is_finite_snapshot_number, budgets))
        and tuple(budgets) == passport.tail_remainder_bounds_k
        and isinstance(times, (list, tuple)) and type(n_samples_ols) is int
        and all(map(_is_finite_snapshot_number, times))
    ):
        return False
    tail_cfg = replace(passport, tail_origin_s=off)
    expected_rho, expected_mean = replay_r4_ols_tail_ratios(
        np.asarray(times, dtype=float), off_s=off, look_s=settled, scheduled_s=scheduled, cfg=tail_cfg,
        n_samples_ols=n_samples_ols,
    )
    rho_mean = eq_bounds.get("rho_mean600_t2_1200")
    b_d, b_end, b_mean = budgets
    publication_valid = (
        eq_bounds.get("channels_complete") is True
        and isinstance(primary, dict) and primary.get("t2_1200") is True
        and all(look.get(key) is True for key in (
            "channels_complete", "cold_domain_ok", "shape_sign_ok", "two_block_ok",
            "drift_verified_5mK", "proximity_verified",
        ))
        and eq_bounds.get("tail_envelope_class") == passport.tail_envelope_class
        and _is_finite_snapshot_number(eq_bounds.get("tail_origin_s")) and eq_bounds["tail_origin_s"] == off
        and type(eq_bounds.get("off_tick_idx")) is int and eq_bounds["off_tick_idx"] == off_tick
        and decision.get("tail_envelope_rule_id") == R4_TAIL_ENVELOPE_RULE_ID
        and _is_finite_snapshot_number(bound_a) and r4_proximity_verified(bound_a, passport.eq_tol_primary_k)
        and _is_finite_snapshot_number(rho) and rho > 0 and math.isclose(rho, expected_rho, rel_tol=1e-11)
        and _is_finite_snapshot_number(rho_mean) and rho_mean > 0
        and math.isclose(rho_mean, expected_mean, rel_tol=1e-11)
        and bound_a == eq_bounds.get("r_eq_upper_t2_1200_k") == r4_bound_k(rho, drift, b_d, b_end)
        and eq_bounds.get("r_eq_upper_t2_mean600_1200_k") == r4_bound_k(rho_mean, drift, b_d, b_mean)
        and rmax.get("eval_window_s") == [engage, off]
        and rmax.get("tol_k") == PASSPORT_TOL_K
        and _is_finite_snapshot_number(rmax_upper) and 0 <= rmax_upper <= PASSPORT_TOL_K
    )
    if not publication_valid or ledger is None:
        return publication_valid
    return verify_r4_ledger_claim(
        ledger, cfg=passport, dt_control_s=dt, horizon_s=horizon_s,
        max_off_gap_s=protocol["dual_branch_off"]["max_gap_s"],
        off_s=off, off_tick_idx=off_tick, off_candidate_since_s=origin["off_candidate_since_s"],
        release_s=run["elapsed_s"], looks=looks,
    )


def _review_dispatcher_claims(run: dict[str, Any], ledger: ObservationLedger | None) -> None:
    """Re-review a published row against an independently supplied current journal."""
    snapshot, lifecycle = run.get("snapshot"), run.get("lifecycle")
    descent = blackman = "UNVERIFIED"
    retryable = ("ELIGIBLE", "UNVERIFIED")
    if ledger is not None and isinstance(lifecycle, dict) and _completed_lifecycle(lifecycle, run.get("elapsed_s")):
        off, freeze, release = lifecycle["zero_confirmed_s"], lifecycle["base_settled_s"], run["elapsed_s"]
        if run.get("descent_claim_eligibility") in retryable:
            descent = _descent_claim_status(ledger, freeze, off, release)
            if descent == "ELIGIBLE":
                try:
                    validate_descent_snapshot(
                        snapshot, expected_bindings={"t_s": freeze, **_descent_journal_binding(ledger, freeze)},
                    )
                except ValueError:
                    descent = "UNVERIFIED"
        rmax = run.get("rmax")
        if isinstance(rmax, dict) and run.get("rmax_claim_eligibility") in retryable:
            blackman = _blackman_claim_status(ledger, rmax, release)
    if run.get("descent_claim_eligibility") in retryable:
        run["descent_claim_eligibility"] = descent
    if run.get("rmax_claim_eligibility") in retryable:
        run["rmax_claim_eligibility"] = blackman


def compare_dispatcher_runs(
    runs: list[dict[str, Any]], *, reference_arm: str,
    planned_jobs: Mapping[tuple[str, str, int], str] | None = None,
    review_ledgers: Mapping[tuple[str, str, int], ObservationLedger] | None = None,
    expected_protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Count by the predeclared (arm, scenario, seed) jobs and their comparison groups.

    Without a plan, rows define the denominator for ad hoc open analyses.
    Without review journals, the claim statuses apply at publication time.
    An expected protocol must be supplied independently of the reports.
    """
    from formal.adaptive_oed.evaluator import _sha256_json

    expected_digest = _sha256_json(dict(expected_protocol)) if expected_protocol is not None else None
    denominators = {
        group: {
            "launched": 0, "completed_qualified": 0, "matched_resources": 0, "evaluated_valid": 0,
            "evaluated_by_band": dict.fromkeys(TEMPERATURE_BANDS, 0),
        }
        for group in ("common_r4", "open_diagnostic_r4", "legacy_diagnostic")
    }
    by_job = {}
    for run in runs:
        job = (run["arm"], run["scenario"], run["seed"])
        if job in by_job:
            raise ValueError(f"duplicate dispatcher job: {job!r}")
        by_job[job] = run
    if planned_jobs is None:
        planned_jobs = {job: run["comparison_group"] for job, run in by_job.items()}
    if any(group not in denominators for group in planned_jobs.values()):
        raise ValueError("unknown dispatcher comparison group")
    for job, run in by_job.items():
        if planned_jobs.get(job) != run["comparison_group"]:
            raise ValueError(f"unplanned dispatcher job or comparison group mismatch: {job!r}")

    evaluated_bands = {}
    protocol_digests = {}
    qualified = {}
    for job, run in by_job.items():
        ledger = None
        if review_ledgers is not None:
            ledger = review_ledgers.get(job)
            if not isinstance(ledger, ObservationLedger):
                ledger = None
            _review_dispatcher_claims(run, ledger)
        digest = _verified_protocol_digest(run)
        protocol_digests[job] = digest if expected_digest is None or digest == expected_digest else None
        qualified[job] = protocol_digests[job] is not None and _qualified_descent(run, ledger=ledger)
        try:
            evaluated_bands[job] = _verified_evaluated_bands(run, qualified=qualified[job])
        except (TypeError, ValueError) as exc:
            evaluated_bands[job] = set()
            run["band_results_integrity"] = {"status": "INVALID", "reason": str(exc)}
        else:
            run["band_results_integrity"] = {"status": "VALID", "reason": None}

    for job, group in planned_jobs.items():
        arm, scenario, seed = job
        if arm != reference_arm:
            denominators[group]["launched"] += 1
        run = by_job.get(job)
        if run is None:
            continue
        ref_job = (reference_arm, scenario, seed)
        ref = by_job.get(ref_job)
        if ref is None or group != ref["comparison_group"]:
            run["resources_vs_reference"] = {
                "status": "PROTOCOL_INCOMPARABLE", "r_E": None, "r_t": None,
                "reason": (
                    "reference_group_mismatch" if ref is not None else
                    "reference_result_missing" if ref_job in planned_jobs else "reference_arm_not_launched"
                ),
            }
            continue
        comparison = classify_resources(
            run["energy_j"], run["elapsed_s"], ref["energy_j"], ref["elapsed_s"],
            stopping_rule_id=run["stopping_rule_id"], reference_stopping_rule_id=ref["stopping_rule_id"],
            cadence_hz=run["cadence_hz"], reference_cadence_hz=ref["cadence_hz"],
            protocol_digest=protocol_digests[job], reference_protocol_digest=protocol_digests[ref_job],
            completed=qualified[job], reference_completed=qualified[ref_job],
        )
        run["resources_vs_reference"] = comparison
        if job == ref_job or not (qualified[job] and qualified[ref_job]):
            continue
        counts = denominators[group]
        counts["completed_qualified"] += 1
        counts["matched_resources"] += comparison["status"] == "MATCHED_RESOURCES"
        if comparison["status"] in ("PROTOCOL_INCOMPARABLE", "UNDEFINED"):
            continue
        evaluated = evaluated_bands[job] & evaluated_bands[ref_job]
        counts["evaluated_valid"] += bool(evaluated)
        for band in evaluated:
            counts["evaluated_by_band"][band] += 1
    return denominators


def main(argv: list[str] | None = None) -> int:
    from formal.adaptive_oed.settlement_v2 import R4_HORIZON_S

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default="open")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--scenario", default="dev_01_nominal")
    parser.add_argument("--arm", action="append")
    parser.add_argument("--reference-arm", default=DEFAULT_REFERENCE_ARM)
    parser.add_argument("--horizon-s", type=float, default=R4_HORIZON_S)
    parser.add_argument("--tail-envelope-class", choices=TAIL_ENVELOPE_CLASSES, default=DEFAULT_TAIL_ENVELOPE_CLASS)
    parser.add_argument(
        "--tail-remainder-bounds-k", type=float, nargs=3, metavar=("B_D", "B_END", "B_600"),
        help="Independently justified deterministic tail remainder bounds in kelvin",
    )
    parser.add_argument("--eq-tol-primary-k", type=float, choices=(0.005, 0.010), default=0.005)
    parser.add_argument("--sbc-mode", choices=("matched", "production"), default="matched")
    parser.add_argument("--output-dir", type=Path, help="Fresh artifact directory for Panel D")
    parser.add_argument("--unlock-confirmation-panels", action="store_true")
    parser.add_argument("--stage-review-receipt", type=Path)
    parser.add_argument("--stage-review-receipt-sha256", default=_UNSET)
    parser.add_argument("--stage-review-signature", type=Path)
    args = parser.parse_args(argv)
    panel = _canonical_panel(args.panel)
    arms = args.arm or (["b3_oed2"] if panel == "panel-d" else ["B3_oed2"])
    request = {
        "scenario": args.scenario, "arms": arms, "reference_arm": args.reference_arm,
        "horizon_s": args.horizon_s, "sbc_mode": args.sbc_mode,
    }
    tail = {
        "tail_envelope_class": args.tail_envelope_class, "tail_remainder_bounds_k": args.tail_remainder_bounds_k,
        "eq_tol_primary_k": args.eq_tol_primary_k,
    }
    if panel != "panel-d":
        request.update(tail)
    try:
        if args.tail_remainder_bounds_k is not None and any(
            not math.isfinite(value) or value < 0 for value in args.tail_remainder_bounds_k
        ):
            raise ValueError("tail remainder bounds must be finite and nonnegative")
        settlement_cfg = SequentialSettlementConfig(
            tail_envelope_class=args.tail_envelope_class, eq_tol_primary_k=args.eq_tol_primary_k,
            tail_remainder_bounds_k=tuple(args.tail_remainder_bounds_k) if args.tail_remainder_bounds_k is not None else None,
        )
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

            if len(arms) != len(set(arms)) or any(arm not in COMPARISON_ARMS and arm not in _LEGACY_METHODS for arm in arms):
                raise ValueError("use distinct registered dispatcher arms")
            if args.reference_arm not in COMPARISON_ARMS and args.reference_arm not in _LEGACY_METHODS:
                raise ValueError("use a registered reference arm")
            if panel != "open" and (
                args.horizon_s != R4_HORIZON_S or args.reference_arm not in arms
            ):
                raise ValueError("confirmation requires the full R4 horizon and a declared reference in the run")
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
            planned_jobs = {
                (arm, args.scenario, seed): _comparison_group(arm, args.horizon_s)
                for seed in seeds for arm in arms
            }
            runs = [
                _run_descent(replace(scenario, seed=seed), arm, args.horizon_s, settlement_cfg=settlement_cfg)
                for arm, _, seed in planned_jobs
            ]
            denominators = compare_dispatcher_runs(
                runs, reference_arm=args.reference_arm, planned_jobs=planned_jobs,
            )
            result = {"panel": panel, **request, "runs": runs, "pair_denominators": denominators}
    except (ConfirmationLockError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(_json_safe(result), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
