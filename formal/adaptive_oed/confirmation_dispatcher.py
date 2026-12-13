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
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from formal.adaptive_oed.contracts import (
    REPLAY_CONFLICT_CHANNELS,
    ObservationLedger,
    PlantConfig,
    _conversion_payload,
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
FULL_PATH_BAND = "4p5_280K"
SCORING_BANDS = {**TEMPERATURE_BANDS, FULL_PATH_BAND: (4.5, 280.0)}
M2_PUBLICATION_VERSION = "m2_map_laplace_freeze_v1"
# E_inf and E_2 targets in watts, separately for trajectory and stationary estimates.
_BAND_TARGETS_W = {
    "path": ((0.150, 0.110), (0.200, 0.150), (0.400, 0.300), (0.700, 0.550), (0.700, 0.360)),
    "ref": ((0.190, 0.150), (0.240, 0.190), (0.440, 0.340), (0.780, 0.630), (0.780, 0.415)),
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
    if any(value <= 0 for value in values):
        return {**undefined, "reason": "invalid_energy_or_duration"}
    r_e = float(energy_j) / float(reference_energy_j)
    r_t = float(elapsed_s) / float(reference_elapsed_s)
    if not (math.isfinite(r_e) and math.isfinite(r_t) and r_e > 0 and r_t > 0):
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
    """Score first downward crossings on four band grids and the full ln(T) grid.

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
        SCORING_BANDS.items(), _BAND_TARGETS_W[product], strict=True,
    ):
        score = {
            "status": "UNSUPPORTED", "support_k": [lo, hi], "n_points": LOG_T_POINTS,
            "e_inf_w": None, "e_2_w": None, "targets_met": False,
            "target_e_inf_w": target_inf, "target_e_2_w": target_2,
        }
        results[band] = score
        if band == "3_6K":
            score["unsupported_cold_continuation_k"] = [3.0, 4.5]
        if first_min.size < 2 or first_min[0] <= hi or first_min[-1] > lo:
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
    role: str = "online_decision",
    slice_id: str = "terminal",
    support: Mapping[str, Any] | None = None,
    posterior_version: str = "online_m2_v1",
    belief: Any = _UNSET,
    distribution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze the assigned posterior before reference data can enter scoring."""
    bindings = descent_snapshot_bindings(
        run_id=run_id, arm=arm, scenario_id=scenario_id, seed=seed, tick_index=tick_index,
        t_s=t_s, ledger=ledger, configuration=configuration,
    )
    return _seal_descent_payload(
        bindings, controller.belief() if belief is _UNSET else belief, role=role, slice_id=slice_id,
        support=support, posterior_version=posterior_version, distribution=distribution,
    )


def _seal_descent_payload(
    bindings: Mapping[str, Any], belief: Any, *, role: str, slice_id: str,
    support: Mapping[str, Any] | None, posterior_version: str,
    distribution: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from dataclasses import is_dataclass

    from formal.adaptive_oed.evaluator import _sha256_json

    belief = deepcopy(belief)
    if not is_dataclass(belief) and not isinstance(belief, dict):
        belief = vars(belief)
    payload = {
        "schema_version": 4,
        **bindings,
        "role": role, "slice": slice_id, "posterior_version": posterior_version,
        "support": _snapshot_json(dict(support or {})),
        "belief": _snapshot_json(belief),
    }
    if distribution is not None:
        payload["distribution"] = _snapshot_json(dict(distribution))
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
    expected_snapshot_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify digest and freeze identity and return the validated payload."""
    from formal.adaptive_oed.evaluator import _sha256_json
    from formal.adaptive_oed.physics import validate_t_grid_k

    if not isinstance(snapshot, dict) or set(snapshot) != {"snapshot_sha256", "payload"}:
        raise ValueError("invalid descent snapshot envelope")
    payload = snapshot["payload"]
    if not isinstance(payload, dict) or any(
        type(payload.get(key)) is not int or payload[key] != version
        for key, version in (("schema_version", 4), ("journal_prefix_schema_version", 2))
    ):
        raise ValueError("invalid descent snapshot schema")
    try:
        expected_digest = _sha256_json(payload)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid snapshot JSON payload") from exc
    if snapshot["snapshot_sha256"] != expected_digest:
        raise ValueError("descent snapshot digest mismatch")
    if expected_snapshot_sha256 is not None and snapshot["snapshot_sha256"] != expected_snapshot_sha256:
        raise ValueError("original publication digest mismatch")
    role = payload.get("role")
    if (
        role not in ("online_decision", "scientific_release", "legacy_diagnostic")
        or payload.get("slice") not in ("2400s", "terminal")
        or not isinstance(payload.get("support"), dict)
        or not isinstance(payload.get("posterior_version"), str) or not payload["posterior_version"].strip()
    ):
        raise ValueError("invalid descent publication identity")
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
    if role == "scientific_release":
        if (
            payload["posterior_version"] != M2_PUBLICATION_VERSION or payload["slice"] != "terminal"
            or not payload["support"] or not all(map(_is_finite_snapshot_number, means))
        ):
            raise ValueError("unqualified scientific publication")
        _validate_publication_mixture(payload.get("distribution"), len(knots))
    return payload


def _validate_publication_mixture(distribution: Any, n_knots: int) -> None:
    from formal.adaptive_oed.inference import IDX_BG_FIX_FRAC, N_ASSEMBLY_PARAMS

    dimension = n_knots + N_ASSEMBLY_PARAMS - 1
    if not isinstance(distribution, dict) or distribution.get("grid_profile") != "freeze":
        raise ValueError("missing qualified publication mixture")
    f_idx, eta_idx = distribution.get("f_idx"), distribution.get("eta_idx")
    if (
        type(f_idx) is not int or f_idx != n_knots + IDX_BG_FIX_FRAC
        or not isinstance(eta_idx, list) or not all(type(i) is int for i in eta_idx)
        or eta_idx != [i for i in range(dimension + 1) if i != f_idx]
    ):
        raise ValueError("invalid publication mixture coordinates")

    def numeric(key: str) -> np.ndarray:
        def all_numbers(value: Any) -> bool:
            return all(map(all_numbers, value)) if isinstance(value, list) else _is_finite_snapshot_number(value)

        values = distribution.get(key)
        if not isinstance(values, list) or not all_numbers(values):
            raise ValueError(f"invalid publication mixture {key}")
        return np.asarray(values, dtype=float)

    nodes, weights, means, cov = map(numeric, ("f_nodes", "w_norm", "mu_mat", "cov_eta_batch"))
    n_nodes = nodes.size
    if (
        n_nodes < 2 or nodes.shape != (n_nodes,) or weights.shape != nodes.shape
        or np.any(np.diff(nodes) <= 0)
        or np.any(weights < 0) or not math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=1e-12)
        or means.shape != (dimension + 1, n_nodes) or not np.array_equal(means[f_idx], nodes)
        or cov.shape != (n_nodes, dimension, dimension)
        or not np.allclose(cov, cov.swapaxes(1, 2), rtol=0.0, atol=1e-12)
    ):
        raise ValueError("invalid publication mixture shape or normalization")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("non-SPD publication mixture") from exc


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


def _observed_crossings(
    temperatures: np.ndarray, times_s: np.ndarray, grid: np.ndarray, *, max_gap_s: float,
) -> tuple[float, float] | None:
    if temperatures.size < 2 or temperatures[0] <= grid[-1] or np.min(temperatures) > grid[0]:
        return None
    indices = np.searchsorted(-np.minimum.accumulate(temperatures), -grid, side="left")
    left, right = indices - 1, indices
    gaps = np.diff(times_s[left[-1]:right[0] + 1])
    if not (
        np.all((temperatures[left] > grid) & (grid >= temperatures[right])) and np.all((gaps > 0) & (gaps <= max_gap_s))
    ):
        return None
    times = _interpolate_first_crossings(temperatures, np.minimum.accumulate(temperatures), times_s, grid[[0, -1]])
    return float(times[1]), float(times[0])


def _first_descent_window_support(
    support: Mapping[str, Any], knots: Sequence[float], temperatures: np.ndarray, observation_times: np.ndarray | None,
    *, freeze_s: float, max_gap_s: float, target_resolution_k: float,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Use the independently reconstructed builder's windows at freeze for every band's brackets."""
    from formal.adaptive_oed.inference import _compute_visited_mask

    if observation_times is None:
        return [], np.zeros(len(knots), dtype=bool)
    causal = observation_times <= freeze_s
    temperatures, observation_times = temperatures[causal], observation_times[causal]
    if temperatures.size < 2:
        return [], np.zeros(len(knots), dtype=bool)
    descending_keys = -np.minimum.accumulate(temperatures)
    windows = []
    for row in support["windows"]:
        start, stop = row["t_raw_start_s"], row["t_raw_end_s"]
        if not start <= row["t_eff_start_s"] < row["t_eff_end_s"] <= stop <= freeze_s:
            continue
        level, variance = row["t2_mid_k"], row["var_tot_w2"]
        phi = np.asarray(row["phi_bar"], dtype=float)
        if not (
            row["in_q2_domain"] and row["power_covered_frac"] == 1.0
            and math.isfinite(variance) and variance > 0.0 and phi.shape == (len(knots),) and np.all(np.isfinite(phi))
            and row["t2_end_k"] < row["t2_start_k"] and knots[0] <= level <= min(280.0, knots[-1])
        ):
            continue
        j = int(np.searchsorted(descending_keys, -level, side="left"))
        if not 0 < j < temperatures.size:
            continue
        left, right = observation_times[j - 1:j + 1]
        upper, lower = temperatures[j - 1:j + 1]
        if not (upper > level >= lower and 0.0 < right - left <= max_gap_s):
            continue
        crossing = right if level == lower else left + (right - left) * math.log(upper / level) / math.log(upper / lower)
        if start <= crossing <= stop:
            windows.append(row)
    supported = np.asarray(_compute_visited_mask(
        knots, [SimpleNamespace(**row) for row in windows], temperatures.tolist(), target_resolution_k,
    ), dtype=bool)
    native_knots = np.asarray(knots)
    return windows, supported & (np.min(temperatures) <= native_knots) & (native_knots <= np.max(temperatures))


def _window_band_support(
    windows: Sequence[dict[str, Any]], supported: np.ndarray, knots: Sequence[float], grid: np.ndarray,
    crossing_s: tuple[float, float],
) -> bool:
    """Check the spline brackets and require independent information within the band."""
    start, stop = crossing_s
    knot_array = np.asarray(knots, dtype=float)
    hi = np.searchsorted(knot_array, grid, side="left")
    if np.any(hi == len(knot_array)) or grid[0] < knot_array[0]:
        return False
    lo = np.where(knot_array[hi] == grid, hi, np.maximum(0, hi - 1))
    if not np.all(supported[lo] & supported[hi]):
        return False
    rows = [
        row for row in windows if grid[0] <= row["t2_mid_k"] <= grid[-1]
        and start <= row["t_eff_start_s"] < row["t_eff_end_s"] <= stop
    ]
    if (
        len(rows) < 2 or len({row["window_idx"] for row in rows}) != len(rows)
        or any(a["t_eff_end_s"] > b["t_eff_start_s"] for a, b in pairwise(rows))
    ):
        return False
    columns = supported & (knot_array >= grid[0]) & (knot_array <= grid[-1])
    information_rows = np.asarray([np.asarray(row["phi_bar"]) / math.sqrt(row["var_tot_w2"]) for row in rows])[:, columns]
    return information_rows.shape[1] >= 2 and int(np.linalg.matrix_rank(information_rows)) >= 2


def _evaluate_from_snapshot(
    knots: Sequence[float], means: np.ndarray, grid: np.ndarray, reference: np.ndarray,
) -> tuple[float, float]:
    from formal.adaptive_oed.inference import q2_basis_weights

    predictions = np.asarray([q2_basis_weights(t, knots) @ means for t in grid], dtype=float)
    return _log_band_errors(predictions, reference)


def _unscored_band(band: str, targets: tuple[float, float], status: str | None) -> dict[str, Any]:
    result = {
        "status": status, "support_k": list(SCORING_BANDS[band]), "n_points": LOG_T_POINTS,
        "e_inf_w": None, "e_2_w": None, "rmse_w": None, "targets_met": None, "n_scored": 0,
        "target_e_inf_w": targets[0], "target_e_2_w": targets[1],
        "observed_temperature_coverage_k": None, "observed_temperature_band_fully_covered": False,
        "observed_interior_count": 0, "observed_max_log_gap": None,
    }
    if band == "3_6K":
        result["unsupported_cold_continuation_k"] = [3.0, 4.5]
    return result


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
    expected_snapshot_sha256: str | None = None,
    verified_window_support: Mapping[str, Any] | None = None,
    missing_active_descent: bool = False,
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
    elif missing_active_descent:
        run_status = "MISSING_ACTIVE_DESCENT"
    elif claim_eligibility in ("CONFLICTING_CONVERSION", "POST_FREEZE_CONFLICT"):
        run_status = "SNAPSHOT_INVALID"
        invalid_reason = claim_eligibility
    elif not completed:
        run_status = "RUN_INCOMPLETE"
    elif snapshot is None:
        run_status = "SNAPSHOT_MISSING"
    else:
        try:
            payload = validate_descent_snapshot(
                snapshot, expected_bindings=expected_bindings, expected_snapshot_sha256=expected_snapshot_sha256,
            )
        except ValueError as exc:
            run_status = "SNAPSHOT_INVALID"
            invalid_reason = str(exc)
        else:
            run_status = None if claim_eligibility in (None, "ELIGIBLE") else "SNAPSHOT_INVALID"
            invalid_reason = claim_eligibility if run_status is not None else None

    scientific = payload is not None and payload["role"] == "scientific_release"
    if scientific and not (expected_snapshot_sha256 and verified_window_support is not None):
        run_status = "SNAPSHOT_INVALID"
        invalid_reason = "missing_independent_publication_or_window_inputs"
    freeze_time = payload["t_s"] if payload is not None else (expected_bindings or {}).get("t_s")
    temps = np.asarray(temperature_k, dtype=float)
    observed = (
        np.array([]) if scientific and observed_temperature_k is None else
        temps if observed_temperature_k is None else np.asarray(observed_temperature_k, dtype=float)
    )
    if observed.ndim != 1:
        raise ValueError("observed temperatures must be a chronological vector")
    obs_times = (None if scientific else time_s) if observed_temperature_k is None else observed_times_s
    obs_mask = _descent_timing_mask(obs_times, observed.shape, freeze_time)
    if freeze_time is not None and observed_available_s is not None:
        arrival = np.asarray(observed_available_s, dtype=float)
        if arrival.shape != observed.shape:
            raise ValueError("observation availability timestamps must align with temperatures")
        obs_mask &= np.isfinite(arrival) & (arrival <= freeze_time)
    obs_mask &= np.isfinite(observed) & (observed > 0)
    observed = observed[obs_mask]
    observation_times = np.asarray(obs_times, dtype=float)[obs_mask] if obs_times is not None else None
    obs_start = float(observed[0]) if observed.size else None
    obs_min = float(np.min(observed)) if observed.size else None
    # Later rebounds must not fill gaps in the first descent.
    observed_minima = np.unique(np.minimum.accumulate(observed))

    if payload is not None and run_status is None:
        belief = payload["belief"]
        knots = tuple(belief["t_grid_k"])
        wire_means = belief["q2_mean_w"]
        means = np.asarray(wire_means, dtype=float) if all(map(_is_finite_snapshot_number, wire_means)) else None
        visited_mask = belief["visited_mask"]
        if scientific:
            simulator = payload["configuration"]["protocol"]["simulator"]
            max_gap_s = simulator["ls218_poll_interval_s"] + 1e-8
            first_descent_windows, visited_mask = _first_descent_window_support(
                verified_window_support, knots, observed, observation_times, freeze_s=freeze_time,
                max_gap_s=max_gap_s, target_resolution_k=simulator["target_resolution_k"],
            )
        visited = [float(t) for t, supported in zip(knots, visited_mask, strict=True) if supported]
        reference = np.asarray(reference_w, dtype=float)
        if temps.ndim != 1 or reference.shape != temps.shape:
            raise ValueError("reference temperature and power must be aligned vectors")
        mask = _descent_timing_mask(time_s, temps.shape, freeze_time)
        temps, reference = temps[mask], reference[mask]
        trace_valid = bool(temps.size >= 2 and np.all(np.isfinite(temps) & (temps > 0)))
        first_min = np.minimum.accumulate(temps) if trace_valid else None

    results = {}
    for (band, (lo, hi)), (target_inf, target_2) in zip(
        SCORING_BANDS.items(), _BAND_TARGETS_W[product], strict=True,
    ):
        coverage = None
        covered = False
        n_interior = 0
        max_log_gap = None
        crossings = None
        if obs_min is not None and obs_start is not None:
            lower, upper = max(lo, obs_min), min(hi, obs_start)
            coverage = [lower, upper] if lower <= upper else None
            interior = observed_minima[(lo < observed_minima) & (observed_minima < hi)]
            n_interior = int(interior.size)
            max_log_gap = float(np.max(np.diff(np.log(np.r_[lo, interior, hi]))))
            covered = obs_min <= lo and obs_start >= hi and _observation_support(n_interior, max_log_gap, lo, hi)
            if covered and scientific:
                crossings = None if observation_times is None else _observed_crossings(
                    observed, observation_times, log_temperature_grid(lo, hi),
                    max_gap_s=payload["configuration"]["protocol"]["simulator"]["ls218_poll_interval_s"] + 1e-8,
                )
                covered = crossings is not None
        score = _unscored_band(band, (target_inf, target_2), run_status)
        score.update(
            observed_temperature_coverage_k=coverage, observed_temperature_band_fully_covered=covered,
            observed_interior_count=n_interior, observed_max_log_gap=max_log_gap,
        )
        results[band] = score
        if run_status is not None:
            if run_status == "SNAPSHOT_INVALID":
                score["reason"] = invalid_reason
            continue
        score["window_supported_knots_k"] = [t for t in visited if lo <= t <= hi]
        if not covered or first_min is None or first_min[0] < hi or first_min[-1] > lo:
            score["status"] = "NO_TEMPERATURE_SUPPORT"
        elif means is None or lo < knots[0] or hi > knots[-1] or (scientific and product == "ref"):
            score["status"] = "NO_ESTIMATE_SUPPORT"
        else:
            if len(score["window_supported_knots_k"]) < _MIN_SUPPORTED_KNOTS:
                score.update(status="NO_ESTIMATE_SUPPORT", reason="too_few_window_supported_knots_in_band")
                continue
            grid = log_temperature_grid(lo, hi)
            if scientific and (not _window_band_support(
                first_descent_windows, visited_mask, knots, grid, crossings,
            ) or (
                band == FULL_PATH_BAND and any(results[name]["status"] != "EVALUATED" for name in TEMPERATURE_BANDS)
            )):
                score.update(status="NO_ESTIMATE_SUPPORT", reason="missing_independent_window_support")
                continue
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
VETO_OFF_ARM = "current_planner_veto_off"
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

    if arm not in (*COMPARISON_ARMS, VETO_OFF_ARM):
        if arm not in _LEGACY_METHODS:
            raise ValueError(f"unknown dispatcher arm: {arm!r}")
        return build_controller(_LEGACY_METHODS[arm], config)

    if arm == "ClassicFeedback":
        controller = _build_classic_feedback_controller(config)
    else:
        controller = build_controller(
            "B3_oed2" if arm == VETO_OFF_ARM else arm, config, enable_terminal_settle=True,
        )
        if arm == VETO_OFF_ARM:
            controller._planner_cfg = replace(controller._planner_cfg, terminal_ramp_veto_mode=VETO_OFF_ARM)
            controller.name = arm
    if hasattr(controller, "set_clock_fn"):
        # Open comparisons use the same deterministic virtual compute clock.
        controller.set_clock_fn(lambda: 0.0)
    return wrap_r4_controller(
        controller, config, rmax_mode=rmax_mode, settlement_cfg=settlement_cfg,
    )


def _comparison_group(arm: str, horizon_s: float) -> str:
    from formal.adaptive_oed.settlement_v2 import R4_HORIZON_S

    if arm not in (*COMPARISON_ARMS, VETO_OFF_ARM):
        return "legacy_diagnostic"
    return "common_r4" if horizon_s == R4_HORIZON_S else "open_diagnostic_r4"


@dataclass(frozen=True)
class DispatcherReviewSource:
    """Original simulator inputs retained independently of the mutable result row."""

    run_id: str
    config: PlantConfig
    trace: Sequence[Mapping[str, Any]]
    ledger: ObservationLedger
    snapshot_sha256: str | None
    configuration: Mapping[str, Any]
    panel: str
    truth_times_s: tuple[float, ...]
    truth_t2_k: tuple[float, ...]
    truth_q2_w: tuple[float, ...]


class _RecordDescent:
    """Observe the evaluator's actions and freeze one posterior at BASE_SETTLED."""

    def __init__(
        self, controller: Any, *, run_id: str, arm: str, scenario_id: str, seed: int,
        configuration: dict[str, Any], publication_assignment: Mapping[str, Any] | None = None,
    ) -> None:
        self.controller = controller
        self.identity = {"run_id": run_id, "arm": arm, "scenario_id": scenario_id, "seed": seed}
        self.configuration = configuration
        self.publication_assignment = publication_assignment
        self._reset_record()

    def _reset_record(self) -> None:
        self.energy_j = 0.0
        self.tick_index = -1
        self.freeze_tick_index: int | None = None
        self.freeze_configuration: dict[str, Any] | None = None
        self.snapshot: dict[str, Any] | None = None
        self._applied_prefix = hashlib.sha256()
        self.first_veto_tick: int | None = None
        self._pending_publication = None
        self.publication_fit_wall_s: float | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.controller, name)

    def reset(self, config: Any) -> None:
        self._reset_record()
        self.controller.reset(config)

    def step(self, state: Any, new_events: Any, ledger: ObservationLedger) -> Any:
        self.tick_index += 1
        self.energy_j = state.energy_delivered_j
        action = self.controller.step(state, new_events, ledger)
        if self.first_veto_tick is None and getattr(self.controller, "_ramp_veto_count", 0) > 0:
            self.first_veto_tick = self.tick_index
        if self.publication_assignment is not None:
            from formal.adaptive_oed.evaluator import update_confirmation_applied_digest

            update_confirmation_applied_digest(
                self._applied_prefix, self.tick_index, state.now_s, state.power_a_w, state.power_b_w,
                state.energy_delivered_j,
            )
        if action.lifecycle_phase == "BASE_SETTLED" and self.freeze_tick_index is None:
            self.freeze_tick_index = self.tick_index
            try:
                self.freeze_configuration = deepcopy(self.configuration)
                if getattr(self.controller, "stopping_rule_id", None) == R4_STOPPING_RULE_ID:
                    self.freeze_configuration["r4_origin"] = {
                        "off_time_s": self.controller.off_time_s,
                        "off_tick_idx": self.controller.off_tick_idx,
                        "off_candidate_since_s": self.controller._zero_candidate_since_s,
                    }
                coordinates = {
                    **self.identity, "tick_index": self.tick_index, "t_s": state.now_s,
                    "ledger": ledger, "configuration": self.freeze_configuration,
                }
                if self.publication_assignment is None:
                    self.snapshot = capture_descent_snapshot(self.controller, **coordinates)
                else:
                    bindings = descent_snapshot_bindings(**coordinates)
                    inputs, support = self._freeze_fit_inputs(state, ledger)
                    self._pending_publication = (bindings, inputs, support)
            except (TypeError, ValueError) as exc:
                self.snapshot = {"capture_error": str(exc)}
        return action

    def _freeze_fit_inputs(self, state: Any, ledger: ObservationLedger) -> tuple[dict[str, Any], dict[str, Any]]:
        from formal.adaptive_oed.evaluator import (
            confirmation_observations,
            confirmation_release_fit_inputs,
            confirmation_window_support,
        )

        estimator = getattr(self.controller, "estimator", getattr(self.controller, "_estimator", None))
        if estimator is None or not estimator.windows:
            raise ValueError("scientific_release_window_inputs_missing")
        if ledger.relevant_conflicts(REPLAY_CONFLICT_CHANNELS, ((0.0, state.now_s),), cutoff_s=state.now_s):
            raise ValueError("CONFLICTING_CONVERSION")
        observed = confirmation_observations(ledger, "T2", state.now_s)
        windows = confirmation_window_support(estimator)
        fit_inputs = confirmation_release_fit_inputs(estimator, state.now_s)
        prior = fit_inputs["prior"]
        return fit_inputs, {
            "assignment": {**self.publication_assignment, "t_grid_k": windows["t_grid_k"]}, "windows": windows,
            "applied_prefix_sha256": self._applied_prefix.hexdigest(), "applied_accumulator_j": self.energy_j,
            "last_t2_available_s": max((event.available_time_s for event in observed), default=None),
            "prior": {"mean": prior.mean, "cov": prior.cov, "sha256": windows["prior_sha256"]},
        }

    def finalize_publication(self) -> None:
        from formal.adaptive_oed.evaluator import fit_confirmation_release

        if self._pending_publication is None:
            return
        bindings, inputs, support = self._pending_publication
        self._pending_publication = None
        start = time.monotonic()
        try:
            fit = fit_confirmation_release(inputs)
            mixture = fit.mixture_components
            if mixture is None:
                raise ValueError("scientific_release_mixture_missing")
            distribution = {
                key: getattr(mixture, key) for key in (
                    "grid_profile", "f_nodes", "w_norm", "mu_mat", "cov_eta_batch", "eta_idx", "f_idx",
                )
            }
            self.snapshot = _seal_descent_payload(
                bindings, fit.snapshot, role="scientific_release", slice_id="terminal", support=support,
                posterior_version=M2_PUBLICATION_VERSION, distribution=distribution,
            )
            validate_descent_snapshot(self.snapshot)
        except (ArithmeticError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            self.snapshot = {"capture_error": str(exc)}
        self.publication_fit_wall_s = time.monotonic() - start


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


def _descent_direction(observations: Sequence[Any], end_s: float) -> bool:
    from formal.adaptive_oed.certify_trace import (
        RationalEvent,
        has_cooling_direction,
        to_rational,
    )

    verdict, _ = has_cooling_direction([
        SimpleNamespace(events=[
            RationalEvent(
                channel="T2", conversion_id=event.conversion_id,
                sample_time_s=to_rational(event.sample_time_s), available_time_s=to_rational(event.available_time_s),
                value=to_rational(event.value), aperture_s=to_rational(event.aperture_s), is_good=True,
            )
            for event in observations if event.sample_time_s <= end_s
        ]),
    ])
    return verdict


def _run_descent(
    scenario: Any, arm: str, horizon_s: float, *,
    t_init_k: float = DEFAULT_T_INIT_K, rmax_mode: Literal["E1", "E2"] = DEFAULT_PROTOCOL,
    settlement_cfg: SequentialSettlementConfig | None = None,
    panel: str = "open",
    review_sources: dict[tuple[str, str, int], DispatcherReviewSource] | None = None,
) -> dict[str, Any]:
    from formal.adaptive_oed.evaluator import (
        _execute_closed_loop_core,
        _sha256_json,
        confirmation_observations,
        verify_confirmation_trace,
    )
    from formal.adaptive_oed.planner import PlannerConfig
    from formal.adaptive_oed.rmax_blackman import evaluate_rmax_blackman_v2
    from formal.adaptive_oed.settlement_v2 import R4_SAMPLE_INTERVAL_S

    config = PlantConfig(
        t_init_k=t_init_k, max_horizon_s=horizon_s, ls218_poll_interval_s=R4_SAMPLE_INTERVAL_S,
    )
    controller = build_dispatcher_controller(
        arm, config, rmax_mode=rmax_mode, settlement_cfg=settlement_cfg,
    )
    common = arm in (*COMPARISON_ARMS, VETO_OFF_ARM)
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
        [panel, scenario.scenario_id, scenario.seed, arm, configuration], sort_keys=True, separators=(",", ":"),
    ).encode()
    run_id = hashlib.sha256(run_key).hexdigest()
    assignment = {
        "panel": panel, "scenario": scenario.scenario_id, "seed": scenario.seed, "policy": arm,
        "role": "scientific_release", "slice": "terminal", "posterior_version": M2_PUBLICATION_VERSION,
        "mode": "production", "gain_status": "unknown",
    } if review_sources is not None and group == "common_r4" else None
    recorder = _RecordDescent(
        controller, run_id=run_id, arm=arm, scenario_id=scenario.scenario_id,
        seed=scenario.seed, configuration=configuration, publication_assignment=assignment,
    )
    outcome, trace, ledger, truth, _, _ = _execute_closed_loop_core(
        scenario, config, recorder, record_trace=review_sources is not None, trace_run_id=run_id,
        before_truth=recorder.finalize_publication if assignment is not None else None,
    )
    primary = verify_confirmation_trace(trace, ledger, run_id=run_id, config=config) if review_sources is not None else None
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
    observations = confirmation_observations(ledger, "T2", outcome.total_time_s)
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
            t_eval_start_s=start_s, t_eval_end_s=end_s,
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
        direction_ok = _descent_direction(observations, end_s)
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
    frozen_t2 = confirmation_observations(ledger, "T2", settled_s) if settled_s is not None else observations
    snapshot = recorder.snapshot
    snapshot_sha256 = snapshot.get("snapshot_sha256") if snapshot else None
    review = None
    if review_sources is not None:
        review = DispatcherReviewSource(
            run_id, config, trace, ledger, snapshot_sha256, deepcopy(configuration), panel,
            tuple(truth.history_t_s), tuple(truth.history_t2_k), tuple(truth.history_q2_w),
        )
        review_sources[(arm, scenario.scenario_id, scenario.seed)] = review
    bands = score_frozen_descent(
        recorder.snapshot, t2_truth, np.asarray(truth.history_q2_w),
        tripped_or_inhibited=tripped_or_inhibited,
        completed=run_complete and (primary is None or primary["status"] == "VERIFIED"),
        expected_bindings=expected_bindings,
        claim_eligibility=descent_claim, time_s=t_truth,
        observed_temperature_k=[event.value for event in frozen_t2],
        observed_times_s=[event.sample_time_s for event in frozen_t2],
        observed_available_s=[event.available_time_s for event in frozen_t2],
        expected_snapshot_sha256=snapshot_sha256 if review is not None else None,
        verified_window_support=primary.get("window_support") if primary is not None else None,
        missing_active_descent=assignment is not None and primary["status"] == "MISSING_ACTIVE_DESCENT",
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
    applied_energy = primary.get("applied_energy_j") if primary is not None else recorder.energy_j
    elapsed = primary.get("elapsed_s") if primary is not None and primary.get("physical_complete") else outcome.total_time_s
    return {
        "run_id": run_id, "scenario": scenario.scenario_id, "seed": scenario.seed, "arm": arm, "origin": "test_only",
        "panel": panel, "elapsed_s": elapsed, "energy_j": applied_energy, "applied_energy_j": applied_energy,
        "first_veto_tick": recorder.first_veto_tick, "t_init_k": config.t_init_k,
        "publication_fit_wall_s": recorder.publication_fit_wall_s,
        "measured_ab_energy_j": primary.get("measured_ab_energy_j") if primary is not None else None,
        "branch_measurements": primary.get("branch_measurements") if primary is not None else None,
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


def _publish_reviewed_bands(run: dict[str, Any], submitted: dict[str, Any], review: dict[str, Any]) -> None:
    bands, digest = submitted.get("temperature_bands"), submitted.get("band_results_sha256")
    if not review["qualified"] and (
        run["band_results_integrity"]["status"] == "INVALID" or review["status"] != "UNVERIFIED"
        or any(band["status"] == "EVALUATED" for band in bands.values())
    ):
        run["submitted_temperature_bands"], run["submitted_band_results_sha256"] = bands, digest
        bands = {
            name: _unscored_band(name, targets, review["status"])
            for name, targets in zip(SCORING_BANDS, _BAND_TARGETS_W["path"], strict=True)
        }
        digest = _band_results_sha256(run.get("snapshot_sha256"), bands)
    run["temperature_bands"], run["band_results_sha256"] = bands, digest


def _verified_evaluated_bands(run: dict[str, Any], *, qualified: bool) -> set[str]:
    bands = run.get("temperature_bands")
    snapshot_sha256 = run.get("snapshot_sha256")
    if not isinstance(bands, dict) or bands.keys() != SCORING_BANDS.keys():
        raise ValueError("invalid_band_record")
    try:
        expected_digest = _band_results_sha256(snapshot_sha256, bands)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid_band_record") from exc
    if run.get("band_results_sha256") != expected_digest:
        raise ValueError("band_results_digest_mismatch")

    evaluated = set()
    for (band, (lo, hi)), (target_inf, target_2) in zip(
        SCORING_BANDS.items(), _BAND_TARGETS_W["path"], strict=True,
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
                    "TRIP_OR_INHIBITED", "RUN_INCOMPLETE", "SNAPSHOT_MISSING", "SNAPSHOT_INVALID", "MISSING_ACTIVE_DESCENT",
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
        means = np.asarray(belief["q2_mean_w"], dtype=float)
        supported_knots = [k for k, seen in zip(belief["t_grid_k"], belief["visited_mask"], strict=True) if seen]
        for band in sorted(evaluated):
            lo, hi = SCORING_BANDS[band]
            knots = [k for k in supported_knots if lo <= k <= hi]
            record = bands[band]
            reported_knots = record.get("window_supported_knots_k")
            if payload["role"] == "scientific_release" and isinstance(reported_knots, list):
                # The independent scorer already rechecked the first-descent
                # subset. The builder's original mask may include return windows.
                knots = [k for k in knots if k in reported_knots]
            reference = record.get("reference_w")
            if (
                len(knots) < _MIN_SUPPORTED_KNOTS or reported_knots != knots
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


def _review_dispatcher_row(
    run: dict[str, Any], source: DispatcherReviewSource, ledger: ObservationLedger,
) -> dict[str, Any]:
    from formal.adaptive_oed.evaluator import (
        _sha256_json,
        confirmation_observations,
        verify_confirmation_trace,
    )
    from formal.adaptive_oed.rmax_blackman import evaluate_rmax_blackman_v2

    verified = verify_confirmation_trace(source.trace, source.ledger, run_id=source.run_id, config=source.config)
    publication_sha = source.snapshot_sha256
    result = {**verified, "snapshot_sha256": publication_sha, "qualified": False, "evaluated": set()}
    if verified["status"] != "VERIFIED":
        if verified["status"] == "UNVERIFIED" and source.trace:
            t2 = confirmation_observations(ledger, "T2", ledger.latest_ingest_s)
            if t2 and t2[0].sample_time_s > source.config.dt_control_s and not any(
                ev.value > 1e-3 for branch in ("P_a", "P_b")
                for ev in confirmation_observations(ledger, branch, ledger.latest_ingest_s)
            ):
                result["status"] = "MISSING_ACTIVE_DESCENT"
        return result

    def reject(reason: str) -> dict[str, Any]:
        return {**result, "status": reason, "reasons": [reason]}

    stop, freeze, off, engage = (verified[k] for k in ("stop_s", "freeze_s", "off_s", "engage_s"))
    if run["arm"] in ("B2_preopt", "Snodgrass_deriv_with_m2_bayes"):
        at_engagement = confirmation_observations(ledger, "T2", engage)
        if not at_engagement or at_engagement[-1].value > 160.0:
            return reject("ARM_ENGAGEMENT_TEMPERATURE_EXCEEDED")
    if any(not _finite_resource(run.get(key)) or value != run[key] or value <= 0.0 for key, value in (
        ("energy_j", verified["applied_energy_j"]), ("applied_energy_j", verified["applied_energy_j"]),
        ("elapsed_s", verified["elapsed_s"]), ("measured_ab_energy_j", verified["measured_ab_energy_j"]),
    )) or _sha256_json(run.get("branch_measurements")) != _sha256_json(verified["branch_measurements"]):
        return reject("PRIMARY_RESOURCES_MISMATCH")
    configuration = {
        **source.configuration,
        "r4_origin": {
            "off_time_s": off, "off_tick_idx": verified["off_tick"],
            "off_candidate_since_s": verified["off_candidate_since_s"],
        },
    }
    lifecycle = run.get("lifecycle")
    if not isinstance(lifecycle, dict) or any(lifecycle.get(key) != v for key, v in (
        ("engage_time_s", engage), ("ramp_begin_s", verified["ramp_s"]),
        ("zero_confirmed_s", off), ("base_settled_s", freeze), ("stop_time_s", stop),
    )):
        return reject("PRIMARY_LIFECYCLE_MISMATCH")
    claim = run.get("descent_claim_eligibility")
    if claim in ("CONFLICTING_CONVERSION", "POST_FREEZE_CONFLICT"):
        return reject(claim)
    claim = _descent_claim_status(ledger, freeze, off, stop)
    if claim != "ELIGIBLE":
        return reject(claim)
    if not publication_sha or run.get("snapshot_sha256") != publication_sha:
        return reject("SNAPSHOT_INVALID")
    bindings = descent_snapshot_bindings(
        run_id=source.run_id, arm=run["arm"], scenario_id=run["scenario"], seed=run["seed"],
        tick_index=verified["freeze_tick"], t_s=freeze, ledger=ledger, configuration=configuration,
    )
    try:
        payload = validate_descent_snapshot(
            run.get("snapshot"), expected_bindings=bindings | {"role": "scientific_release", "slice": "terminal"},
            expected_snapshot_sha256=publication_sha,
        )
    except ValueError:
        return reject("SNAPSHOT_INVALID")
    support = payload["support"]
    windows = verified.get("window_support")
    observations = confirmation_observations(ledger, "T2", freeze)
    assignment = {
        "panel": source.panel, "scenario": run["scenario"], "seed": run["seed"], "policy": run["arm"],
        "role": "scientific_release", "slice": "terminal", "posterior_version": M2_PUBLICATION_VERSION,
        "mode": "production", "gain_status": "unknown", "t_grid_k": payload["belief"]["t_grid_k"],
    }
    if (
        not windows or _sha256_json(support.get("windows")) != _sha256_json(windows)
        or support.get("prior", {}).get("sha256") != windows["prior_sha256"]
        or payload["belief"]["t_grid_k"] != windows["t_grid_k"]
        or support.get("applied_prefix_sha256") != verified.get("applied_prefix_sha256")
        or support.get("applied_accumulator_j") != verified.get("applied_accumulator_j")
        or support.get("assignment") != assignment or run.get("panel") != source.panel
        or run.get("run_id") != source.run_id
        or not observations or support.get("last_t2_available_s") != max(ev.available_time_s for ev in observations)
    ):
        return reject("PUBLICATION_SUPPORT_MISMATCH")
    if not _qualified_descent(run, ledger=ledger):
        return reject("R4_OR_DESCENT_CLAIM_UNVERIFIED")
    mode = source.configuration["protocol"]["rmax"]["mode"]
    if mode != "E1":
        return reject("BLACKMAN_E1_REQUIRED")
    measured = confirmation_observations(ledger, "T2", stop)
    if not _descent_direction(measured, off):
        return reject("DESCENT_DIRECTION_UNVERIFIED")
    blackman = evaluate_rmax_blackman_v2(
        np.asarray([ev.sample_time_s for ev in measured]), np.asarray([ev.value for ev in measured]),
        t_eval_start_s=engage, t_eval_end_s=off, protocol=mode,
    )
    if blackman.get("verdict_full") != "PASS" or _sha256_json(blackman) != _sha256_json(run.get("rmax")):
        return reject("BLACKMAN_E1_UNVERIFIED")
    blackman_claim = _blackman_claim_status(ledger, blackman, stop)
    if blackman_claim != "ELIGIBLE":
        return reject(blackman_claim)
    recomputed = score_frozen_descent(
        run["snapshot"], source.truth_t2_k, source.truth_q2_w, tripped_or_inhibited=False, completed=True,
        expected_bindings=bindings, expected_snapshot_sha256=publication_sha, verified_window_support=windows,
        time_s=source.truth_times_s, observed_temperature_k=[ev.value for ev in observations],
        observed_times_s=[ev.sample_time_s for ev in observations],
        observed_available_s=[ev.available_time_s for ev in observations],
    )
    if _sha256_json(run.get("temperature_bands")) != _sha256_json(recomputed):
        return reject("INDEPENDENT_BAND_SCORE_MISMATCH")
    evaluated = {key for key, band in recomputed.items() if band["status"] == "EVALUATED"}
    return {
        **result, "qualified": True, "evaluated": evaluated,
        "scientific_status": "HOLD_UNREGISTERED_SUPPORT_LIMITS", "scientific_eligible": False,
    }


def _pareto_outcome(run: Sequence[float] | None, reference: Sequence[float] | None) -> str:
    if run is None or reference is None:
        return "REFUSAL"
    better = any(left < right for left, right in zip(run, reference, strict=True))
    worse = any(left > right for left, right in zip(run, reference, strict=True))
    if better and worse:
        return "INCOMPARABLE"
    if better:
        return "DOMINATES"
    return "DOMINATED" if worse else "EQUAL"


def _review_veto_pair(on: DispatcherReviewSource, off: DispatcherReviewSource) -> dict[str, Any]:
    from formal.adaptive_oed.evaluator import _sha256_json

    failure = {"status": "UNVERIFIED", "first_effective_veto_tick": None}
    on_config = dict(on.configuration)
    on_planner = on_config.get("planner")
    if not isinstance(on_planner, dict) or on_planner.get("terminal_ramp_veto_mode") != "current_planner":
        return failure
    on_config["planner"] = {**on_planner, "terminal_ramp_veto_mode": VETO_OFF_ARM}
    if _sha256_json(on_config) != _sha256_json(off.configuration):
        return failure
    for source in (on, off):
        if not source.trace or "trace_metadata" not in source.trace[0]:
            return failure
        for row in source.trace:
            if "trace_metadata" not in row:
                continue
            metadata = row["trace_metadata"]
            if not isinstance(metadata, Mapping) or _sha256_json(metadata.get("planner_config")) != _sha256_json(
                source.configuration.get("planner"),
            ):
                return failure
    previous_veto_count = 0
    for i, (left, right) in enumerate(zip(on.trace, off.trace, strict=False)):
        veto_count = left.get("ramp_veto_count")
        fields = ("tick_index", "now_s", "state", "raw_events")
        if (
            type(veto_count) is not int or veto_count < previous_veto_count
            or _sha256_json([left.get(k) for k in fields]) != _sha256_json([right.get(k) for k in fields])
        ):
            return failure
        if _sha256_json(left.get("action")) != _sha256_json(right.get("action")):
            if veto_count == previous_veto_count:
                return failure
            return {"status": "PARITY_BEFORE_VETO", "first_effective_veto_tick": i}
        previous_veto_count = veto_count
    if not on.trace or len(on.trace) != len(off.trace):
        return failure
    return {"status": "IDENTICAL_WITHOUT_EFFECTIVE_VETO", "first_effective_veto_tick": None}


def _review_ledger_matches_freeze(
    run: Mapping[str, Any], archived: ObservationLedger, current: ObservationLedger,
) -> bool:
    from formal.adaptive_oed.evaluator import _confirmation_conflict_arrivals

    lifecycle = run.get("lifecycle")
    freeze = lifecycle.get("base_settled_s") if isinstance(lifecycle, dict) else None
    if not _is_finite_snapshot_number(freeze):
        freeze = max(0.0, archived.latest_ingest_s)
    if archived.canonical_prefix_digest(freeze) != current.canonical_prefix_digest(freeze):
        return False
    # The canonical digest does not include each record's actual arrival tick.
    return (
        all(
            t_expected == t_actual and _conversion_payload(expected) == _conversion_payload(actual)
            for (t_expected, expected), (t_actual, actual) in zip(
                archived._scientific_prefix_records(freeze), current._scientific_prefix_records(freeze), strict=True,
            )
        )
        and _confirmation_conflict_arrivals(archived, freeze) == _confirmation_conflict_arrivals(current, freeze)
    )


def compare_dispatcher_runs(
    runs: list[dict[str, Any]], *, reference_arm: str,
    planned_jobs: Mapping[tuple[str, str, int], str] | None = None,
    review_ledgers: Mapping[tuple[str, str, int], ObservationLedger] | None = None,
    expected_protocol: Mapping[str, Any] | None = None,
    review_sources: Mapping[tuple[str, str, int], DispatcherReviewSource] | None = None,
    success_budgets: Sequence[tuple[float, float]] = (),
) -> dict[str, Any]:
    """Count by the predeclared (arm, scenario, seed) jobs and their comparison groups.

    Ad hoc inputs support diagnostics. Scientific rows require the assigned
    plan, protocol, primary evidence, and original publication root.
    """
    from formal.adaptive_oed.evaluator import _sha256_json

    expected_digest = _sha256_json(dict(expected_protocol)) if expected_protocol is not None else None
    assigned = planned_jobs is not None and expected_digest is not None and review_sources is not None
    denominators = {
        group: {
            "assigned": 0, "launched": 0, "completed_qualified": 0, "matched_resources": 0, "evaluated_valid": 0,
            "evaluated_by_band": dict.fromkeys(TEMPERATURE_BANDS, 0),
        }
        for group in ("common_r4", "open_diagnostic_r4", "legacy_diagnostic")
    }
    by_job = {}
    for run in runs:
        job = (run["arm"], run["scenario"], run["seed"])
        if not (all(isinstance(value, str) and value for value in job[:2]) and type(job[2]) is int and job[2] >= 0):
            raise ValueError(f"invalid dispatcher job: {job!r}")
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
        if job[0] in _LEGACY_METHODS and planned_jobs[job] != "legacy_diagnostic":
            raise ValueError(f"legacy dispatcher arm requires diagnostic group: {job!r}")
    if review_sources is not None and review_sources.keys() - planned_jobs.keys():
        raise ValueError("unplanned dispatcher review evidence")
    if review_sources is not None and len({source.panel for source in review_sources.values()}) > 1:
        raise ValueError("dispatcher review cannot mix panel assignments")
    if any(not all(_finite_resource(v) and v > 0.0 for v in budget) for budget in success_budgets):
        raise ValueError("success budgets must be finite and positive")

    reviews, protocol_digests, vectors = {}, {}, {}
    for job, run in by_job.items():
        source = review_sources.get(job) if assigned else None
        ledger = review_ledgers.get(job) if review_ledgers is not None else (source.ledger if source is not None else None)
        if not isinstance(ledger, ObservationLedger):
            ledger = None
        agrees_with_source = source is None or review_ledgers is None or (
            ledger is not None and _review_ledger_matches_freeze(run, source.ledger, ledger)
        )
        if source is not None and review_ledgers is not None:
            # A separately loaded journal can add evidence. It cannot revoke
            # an adverse finding already established by the original journal.
            _review_dispatcher_claims(run, source.ledger)
        if review_ledgers is not None or source is not None:
            _review_dispatcher_claims(run, ledger if agrees_with_source else None)
        submitted = run
        if "submitted_temperature_bands" in run:
            submitted = {
                **run, "temperature_bands": run["submitted_temperature_bands"],
                "band_results_sha256": run.get("submitted_band_results_sha256"),
            }
        digest = _verified_protocol_digest(run)
        protocol_digests[job] = digest if expected_digest is None or digest == expected_digest else None
        review = {"status": "UNVERIFIED", "qualified": False, "evaluated": set(), "physical_complete": False}
        if not agrees_with_source:
            review["status"] = "REVIEW_LEDGER_SOURCE_MISMATCH"
        if source is not None and ledger is not None and agrees_with_source and planned_jobs[job] == "common_r4" and protocol_digests[job]:
            try:
                review = _review_dispatcher_row(submitted, source, ledger)
            except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as exc:
                review["reasons"] = [str(exc)]
        try:
            _verified_evaluated_bands(
                submitted, qualified=review["qualified"] or (
                    source is None and protocol_digests[job] is not None and _qualified_descent(run, ledger=ledger)
                ),
            )
        except (TypeError, ValueError) as exc:
            review["evaluated"] = set()
            if review["qualified"]:
                review.update(qualified=False, status="SNAPSHOT_INVALID", reasons=[str(exc)])
            run["band_results_integrity"] = {"status": "INVALID", "reason": str(exc)}
        else:
            run["band_results_integrity"] = {"status": "VALID", "reason": None}
        reviews[job] = review
        _publish_reviewed_bands(run, submitted, review)
        run["independent_review"] = {
            **review, "evaluated": sorted(review["evaluated"]),
            "band_statuses": {name: band["status"] for name, band in run["temperature_bands"].items()},
        }
        if FULL_PATH_BAND in review["evaluated"]:
            norm = run["temperature_bands"][FULL_PATH_BAND]
            vectors[job] = (review["applied_energy_j"], review["elapsed_s"], norm["e_inf_w"], norm["e_2_w"])

    pair_outcomes = []
    for job, group in planned_jobs.items():
        arm, scenario, seed = job
        run = by_job.get(job)
        ref_job = (reference_arm, scenario, seed)
        ref = by_job.get(ref_job)
        review, reference_review = reviews.get(job, {}), reviews.get(ref_job, {})
        source = review_sources.get(job) if assigned else None
        ref_source = review_sources.get(ref_job) if assigned else None
        matching_scenarios = (
            source is None or ref_source is None
            or source.configuration.get("scenario_sha256") == ref_source.configuration.get("scenario_sha256")
        )
        if run is None or ref is None or group != ref["comparison_group"] or not matching_scenarios:
            comparison = {
                "status": "PROTOCOL_INCOMPARABLE", "r_E": None, "r_t": None,
                "reason": (
                    "run_result_missing" if run is None else "scenario_configuration_mismatch" if not matching_scenarios else
                    "reference_group_mismatch" if ref is not None else
                    "reference_result_missing" if ref_job in planned_jobs else "reference_arm_not_launched"
                ),
            }
        else:
            comparison = classify_resources(
                review.get("applied_energy_j"), review.get("elapsed_s"),
                reference_review.get("applied_energy_j"), reference_review.get("elapsed_s"),
                stopping_rule_id=run.get("stopping_rule_id"), reference_stopping_rule_id=ref.get("stopping_rule_id"),
                cadence_hz=run.get("cadence_hz"), reference_cadence_hz=ref.get("cadence_hz"),
                protocol_digest=protocol_digests[job], reference_protocol_digest=protocol_digests[ref_job],
                completed=review["qualified"], reference_completed=reference_review["qualified"],
            )
            if comparison["status"] == "UNDEFINED":
                incomplete = review if not review["qualified"] else reference_review
                if not incomplete["qualified"]:
                    comparison["reason"] = incomplete["status"]
        if run is not None:
            run["resources_vs_reference"] = comparison
        if job == ref_job:
            continue
        veto_comparison = None
        if {arm, reference_arm} == {DEFAULT_REFERENCE_ARM, VETO_OFF_ARM} and source is not None and ref_source is not None:
            on, off = (ref_source, source) if arm == VETO_OFF_ARM else (source, ref_source)
            veto_comparison = _review_veto_pair(on, off)
            if veto_comparison["status"] == "UNVERIFIED" and comparison["status"] != "PROTOCOL_INCOMPARABLE":
                comparison.update(status="UNDEFINED", r_E=None, r_t=None, reason="VETO_PARITY_UNVERIFIED")
        counts = denominators[group]
        counts["assigned"] += 1
        counts["launched"] += run is not None or source is not None
        left, right = vectors.get(job), vectors.get(ref_job)
        pareto = (
            "PROTOCOL_INCOMPARABLE" if comparison["status"] == "PROTOCOL_INCOMPARABLE" else
            "REFUSAL" if comparison["status"] == "UNDEFINED" else _pareto_outcome(left, right)
        )
        pair_outcomes.append({
            "job": job, "reference_job": ref_job, "comparison_group": group, "resources": comparison,
            "pareto": pareto, "coordinates": left, "reference_coordinates": right,
            "veto_comparison": veto_comparison,
            "primary_path_difference_w": (
                0.9 * left[3] - right[3] if left is not None and right is not None
                and pareto not in ("PROTOCOL_INCOMPARABLE", "REFUSAL") and reference_arm == DEFAULT_REFERENCE_ARM else None
            ),
        })
        if not (review.get("qualified") and reference_review.get("qualified")) or comparison["status"] in (
            "PROTOCOL_INCOMPARABLE", "UNDEFINED",
        ):
            continue
        counts["completed_qualified"] += 1
        counts["matched_resources"] += comparison["status"] == "MATCHED_RESOURCES"
        evaluated = review["evaluated"] & reference_review["evaluated"]
        counts["evaluated_valid"] += FULL_PATH_BAND in evaluated
        for band in evaluated:
            if band != FULL_PATH_BAND:
                counts["evaluated_by_band"][band] += 1
    success_by_arm = {}
    for arm in sorted({job[0] for job in planned_jobs}):
        jobs = [job for job in planned_jobs if job[0] == arm]
        eligible_protocol = any(reviews.get(job, {}).get("scientific_eligible") is True for job in jobs)
        eligible = {
            job: vectors[job] for job in jobs if job in vectors and reviews[job].get("scientific_eligible") is True and all(
                by_job[job]["temperature_bands"][band]["targets_met"] is True for band in SCORING_BANDS
            )
        }
        trials = []
        for deadline, budget in success_budgets:
            times = {job: eligible[job][1] if job in eligible and eligible[job][0] <= budget else math.inf for job in jobs}
            n_success = sum(value <= deadline for value in times.values())
            trials.append({
                "deadline_s": deadline, "budget_j": budget,
                "F": n_success / len(jobs) if eligible_protocol else None,
                "n_success": n_success if eligible_protocol else None,
                "time_at_budget": [{"job": job, "t_s": time_s} for job, time_s in times.items()],
            })
        success_by_arm[arm] = {
            "n_assigned": len(jobs), "status": "EVALUATED" if eligible_protocol else "HOLD",
            "points": [{"job": job, "energy_j": row[0], "elapsed_s": row[1]} for job, row in eligible.items()],
            "budgets": trials,
        }
    return {**denominators, "pair_outcomes": pair_outcomes, "success_by_arm": success_by_arm}


def main(argv: list[str] | None = None) -> int:
    from formal.adaptive_oed.settlement_v2 import R4_HORIZON_S, R4_SAMPLE_INTERVAL_S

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
    parser.add_argument("--sbc-mode", choices=("matched", "matched/free", "matched/heated", "production"), default="matched")
    parser.add_argument("--sbc-grid", type=int, choices=(13, 17), default=13)
    parser.add_argument("--sbc-gain-status", choices=("known", "unknown"), default="unknown")
    parser.add_argument("--success-budget", type=float, nargs=2, action="append", metavar=("DEADLINE_S", "ENERGY_J"))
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
    if panel == "panel-d":
        request.update(sbc_grid=args.sbc_grid, sbc_gain_status=args.sbc_gain_status)
    if args.success_budget:
        request["success_budgets"] = args.success_budget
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

            allowed = (*COMPARISON_ARMS, *(_LEGACY_METHODS if panel == "open" else ()))
            if panel in ("open", "panel-b"):
                allowed += (VETO_OFF_ARM,)
            if len(arms) != len(set(arms)) or any(arm not in allowed for arm in arms):
                raise ValueError("use distinct registered dispatcher arms")
            if args.reference_arm not in allowed:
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
            from formal.adaptive_oed.sbc_coupled import (
                B2A_NAT17_MID_T_GRID_K,
                panel_d_hold,
            )

            result = panel_d_hold(
                seeds=seeds, policy=arms[0], mode=args.sbc_mode, gain_status=args.sbc_gain_status,
                t_grid_k=DEFAULT_T_GRID_K if args.sbc_grid == 13 else B2A_NAT17_MID_T_GRID_K,
            )
            if args.output_dir is not None:
                if args.output_dir.exists():
                    raise ValueError("Panel D requires a fresh --output-dir when supplied")
                args.output_dir.mkdir(parents=True, exist_ok=False)
                (args.output_dir / "sbc_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        else:
            planned_jobs = {
                (arm, args.scenario, seed): _comparison_group(arm, args.horizon_s)
                for seed in seeds for arm in arms
            }
            sources = {}
            expected_config = PlantConfig(
                t_init_k=DEFAULT_T_INIT_K, max_horizon_s=args.horizon_s, ls218_poll_interval_s=R4_SAMPLE_INTERVAL_S,
            )
            expected_controller = build_dispatcher_controller(args.reference_arm, expected_config, settlement_cfg=settlement_cfg)
            runs = [
                _run_descent(
                    replace(scenario, seed=seed), arm, args.horizon_s, settlement_cfg=settlement_cfg,
                    panel=panel, review_sources=sources,
                )
                for arm, _, seed in planned_jobs
            ]
            denominators = compare_dispatcher_runs(
                runs, reference_arm=args.reference_arm, planned_jobs=planned_jobs, review_sources=sources,
                expected_protocol=getattr(expected_controller, "protocol", None), success_budgets=args.success_budget or (),
            )
            result = {"panel": panel, **request, "runs": runs, "pair_denominators": denominators}
    except (ConfirmationLockError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(_json_safe(result), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
