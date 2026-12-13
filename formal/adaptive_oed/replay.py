"""M6 — Deterministic Trace Replay Verifier & `journal v1` Shadow-Mode Runner for OED2.

Supports TWO strictly offline, zero-hardware modes:
1. M6 Trace Replay (`--trace <trace.json>`):
   Replays a recorded `ObservationLedger` event stream and `PlantState` sequence through
   a fresh `Oed2Planner` instance and asserts exact bit-for-bit reproducibility of
   `power_w`, `menu_id`, `stopping_status`, and `window_duration_s` on every tick.
2. C1 / `journal v1` + `passport v1` Shadow-Mode Replay (`--journal ... --passport ... --output <new_dir>`):
   Validates public CVTL `journal v1` + `passport v1` (or adapts CryoDAQ v1 / tabular / Rust
   formats via canonical CVTL adapters), enforces strict anti-leakage (`Tf_check` quarantine,
   recursive forbidden-key check, `--cooldown-end-s` and `--exclude-intervals` holdout isolation),
   reconstructs causal branch electrical power (`P_b = s_b * U_b * I_b` with `previous` hold and
   `bad` propagation), refuses unconfirmed `mass_kg: null` unless `--provisional-prior-masses` is
   explicitly passed, runs both online `SequentialBayesianEstimator` and `retrospective_map()`,
   cross-checks read-only `tools.contact_flow.analyze`, and writes atomic write-once outputs:
   `shadow_summary.json`, `shadow_report.md`, `window_residuals.csv`, `receipt.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

from .clock_witness import (
    DEFAULT_DEFER_BUDGET_FRAC,
    compute_clock_config_digest,
    compute_tick_publication_digest,
    validate_clock_witnesses,
)
from .contracts import (
    ACTIVE_TEMPERATURE_CHANNELS,
    DIAGNOSTIC_TEMPERATURE_CHANNELS,
    REPLAY_CONFLICT_CHANNELS,
    TEMPERATURE_ROLES,
    AssemblyPriorSpec,
    ControllerProtocol,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    QualityFlag,
    _observation_channel,
    check_claim_eligibility,
)
from .evaluator import (
    DEFAULT_BASIS_KIND,
    _trace_tick_time,
    _validate_trace_tick_index,
    compute_prior_spec_digest,
    extract_assembly_parameter_summary,
    serialize_control_action,
)
from .evaluator import (
    _coerce_input_event_for_replay as _deserialize_input_event,
)
from .evaluator import (
    _coerce_plant_state_for_replay as _deserialize_plant_state,
)
from .inference import (
    IDX_LN_HEATER_G,
    CartridgeWindowInput,
    FastNode0EnthalpyTable,
    NoiseModelConfig,
    PriorSpec,
    SequentialBayesianEstimator,
    WindowSummary,
    _cartridge_window_input,
    _CausalWindowBuilder,
    _interval_overlaps_exclusion,
    _normalize_channel,
    _validate_exclude_intervals,
    build_default_prior,
    build_prior_from_assembly,
    propagate_cartridge_trajectory,
    resolve_fixture_cu_masses,
    solve_map_laplace,
)
from .physics import (
    DEFAULT_T_GRID_K,
    specific_enthalpy_j_kg,
    specific_heat_j_kg_k,
    validate_t_grid_k,
)
from .planner import Oed2Planner, PlannerConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_SRC = _REPO_ROOT / "python" / "src"
_OFF_AB_STATUS = "Unknown (offline shadow-mode replay only; zero hardware access)"
T_MIN_ADMISSIBLE_K: float = 1.0
T_MAX_ADMISSIBLE_K: float = 500.0
_SUPPORT_TOL_S: float = 1e-9
DEFAULT_CONTACT_FLOW_AGREEMENT_TOL_W: float = 1e-2


def _summarize_contact_flow_agreement(
    abs_diffs_meas: Sequence[float],
    *,
    cf_paired: bool,
    cf_tol_w: float,
    inventory_unsupported_or_unconfirmed: bool,
    n_unresolved: int,
    has_sealed_windows: bool,
) -> tuple[str, str | None, bool | None, float | None, float | None, int]:
    """Evaluate fail-closed contact_flow pairing & numeric agreement (guards non-finite diffs)."""
    all_diffs_finite = all(
        (not isinstance(d, (bool, np.bool_))) and math.isfinite(float(d)) for d in abs_diffs_meas
    )
    if abs_diffs_meas and all_diffs_finite:
        finite_diffs = [float(d) for d in abs_diffs_meas]
        med_diff: float | None = float(np.median(finite_diffs))
        max_diff: float | None = float(max(finite_diffs))
    else:
        med_diff = None
        max_diff = None

    n_exceeding_tol = (
        sum(
            1
            for d in abs_diffs_meas
            if isinstance(d, (bool, np.bool_))
            or (not math.isfinite(float(d)))
            or float(d) > cf_tol_w
        )
        if cf_paired
        else 0
    )

    if not cf_paired:
        numeric_agreement_passed: bool | None = None
    elif not all_diffs_finite or max_diff is None:
        numeric_agreement_passed = False
    else:
        numeric_agreement_passed = bool(max_diff <= cf_tol_w)

    if inventory_unsupported_or_unconfirmed:
        cf_status = "unresolved"
        cf_unresolved_reason: str | None = "unsupported_or_unconfirmed_inventory"
    elif cf_paired:
        if numeric_agreement_passed:
            cf_status = "resolved"
            cf_unresolved_reason = None
        elif not all_diffs_finite or max_diff is None:
            cf_status = "numeric_mismatch"
            cf_unresolved_reason = "nonfinite_abs_diff"
        else:
            cf_status = "numeric_mismatch"
            cf_unresolved_reason = f"max_abs_diff_exceeds_tol:{max_diff:.6g}>{cf_tol_w:.6g}"
    elif n_unresolved > 0:
        cf_status = "unresolved"
        cf_unresolved_reason = "stale_or_bad_inputs"
    elif not has_sealed_windows:
        cf_status = "no_windows"
        cf_unresolved_reason = None
    else:
        cf_status = "unresolved"
        cf_unresolved_reason = "no_exact_determined_contact_flow_windows"

    return (
        cf_status,
        cf_unresolved_reason,
        numeric_agreement_passed,
        med_diff,
        max_diff,
        n_exceeding_tol,
    )


def _ensure_cvtl_import_paths() -> None:
    """Ensure repo root and `python/src` are importable for canonical CVTL adapters/analyzers."""
    for p in (str(_REPO_ROOT), str(_PYTHON_SRC)):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Mode 1: M6 Bit-for-Bit Trace Replay (`--trace`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayResult:
    """Result of deterministic M6 trace replay verification."""

    passed: bool
    total_ticks: int
    mismatches: tuple[dict[str, Any], ...]
    unique_conversions: int
    duplicate_polls_ignored: int
    controller_name: str
    journal_prefix_schema_version: int | None = None
    journal_prefix_cutoff_s: float | None = None
    journal_prefix_sha256: str | None = None
    journal_prefix_count: int = 0
    journal_prefix_bad_count: int = 0
    journal_prefix_conflict_count: int = 0


def _deserialize_plant_config(raw: dict[str, Any] | None) -> PlantConfig:
    if not raw:
        return PlantConfig()
    valid_names = {f.name for f in fields(PlantConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    ap_raw = filtered.get("assembly_prior")
    if isinstance(ap_raw, dict):
        ap_valid = {f.name for f in fields(AssemblyPriorSpec)}
        filtered["assembly_prior"] = AssemblyPriorSpec(
            **{k: v for k, v in ap_raw.items() if k in ap_valid}
        )
    return PlantConfig(**filtered)


def _grids_equal(
    a: Sequence[float],
    b: Sequence[float],
    *,
    tol_k: float = 1e-9,
) -> bool:
    return len(a) == len(b) and all(
        abs(float(x) - float(y)) <= tol_k for x, y in zip(a, b)
    )


def _validate_basis_kind(raw: Any) -> str:
    if not isinstance(raw, str) or raw != DEFAULT_BASIS_KIND:
        raise ValueError(
            f"unsupported_basis_kind:{raw!r}; supported={(DEFAULT_BASIS_KIND,)}"
        )
    return raw


_PLANNER_ALLOWED_LITERALS: dict[str, tuple[str, ...]] = {
    "engagement_mode": ("190K", "causal_cooling_onset"),
}
_NOISE_ALLOWED_LITERALS: dict[str, tuple[str, ...]] = {
    "power_reconstruction": ("trapezoidal", "zoh"),
}


def _is_strict_real_number(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError, OverflowError):
        return False


def _is_strict_int_number(val: Any) -> bool:
    return not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer))


def _deserialize_strict_dataclass(
    raw: Any,
    cls: type[Any],
    *,
    config_name: str,
    allowed_literals: Mapping[str, tuple[str, ...]] = (),  # type: ignore[assignment]
) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, dict) or any(not isinstance(k, str) for k in raw):
        raise ValueError(
            f"invalid_{config_name}: expected dict[str, Any] or None, got {type(raw).__name__}"
        )
    defaults = cls()
    valid_names = {f.name for f in fields(cls)}
    unknown = sorted(set(raw.keys()) - valid_names)
    if unknown:
        raise ValueError(f"invalid_{config_name}: unknown keys {unknown!r}")
    coerced: dict[str, Any] = {}
    lit_map = dict(allowed_literals)
    for key, val in raw.items():
        default_val = getattr(defaults, key)
        if isinstance(default_val, bool):
            if type(val) is not bool:
                raise ValueError(
                    f"invalid_{config_name}: field {key!r} must be bool, got {val!r}"
                )
            coerced[key] = val
        elif isinstance(default_val, int):
            if not _is_strict_int_number(val):
                raise ValueError(
                    f"invalid_{config_name}: field {key!r} must be strict int, got {val!r}"
                )
            coerced[key] = int(val)
        elif isinstance(default_val, float):
            if not _is_strict_real_number(val):
                raise ValueError(
                    f"invalid_{config_name}: field {key!r} must be finite non-bool float, got {val!r}"
                )
            coerced[key] = float(val)
        elif isinstance(default_val, tuple):
            if not isinstance(val, (list, tuple)) or any(
                not _is_strict_real_number(elem) for elem in val
            ):
                raise ValueError(
                    f"invalid_{config_name}: field {key!r} must be sequence of finite non-bool floats, got {val!r}"
                )
            coerced[key] = tuple(float(elem) for elem in val)
        elif isinstance(default_val, str):
            allowed = lit_map.get(key)
            if not isinstance(val, str) or (allowed is not None and val not in allowed):
                raise ValueError(
                    f"invalid_{config_name}: field {key!r} has invalid string value {val!r}"
                )
            coerced[key] = str(val)
        else:
            coerced[key] = val
    return cls(**coerced)


def _deserialize_planner_config(raw: Any) -> PlannerConfig | None:
    return _deserialize_strict_dataclass(
        raw,
        PlannerConfig,
        config_name="planner_config",
        allowed_literals=_PLANNER_ALLOWED_LITERALS,
    )


def _deserialize_noise_config(raw: Any) -> NoiseModelConfig | None:
    return _deserialize_strict_dataclass(
        raw,
        NoiseModelConfig,
        config_name="noise_config",
        allowed_literals=_NOISE_ALLOWED_LITERALS,
    )


def _validate_prior_digest(raw: Any) -> str | None:
    if raw is None:
        return None
    if (
        not isinstance(raw, str)
        or len(raw) != 64
        or any(ch not in "0123456789abcdef" for ch in raw)
    ):
        raise ValueError(
            f"invalid_prior_digest: expected 64-char lowercase hex SHA-256 or None, got {raw!r}"
        )
    return raw


def _validate_uses_default_prior(raw: Any) -> bool | None:
    if raw is None:
        return None
    if type(raw) is not bool:
        raise ValueError(
            f"invalid_uses_default_prior: expected bool or None, got {raw!r}"
        )
    return raw


def _extract_trace_metadata(trace: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not trace or not isinstance(trace[0], dict) or "trace_metadata" not in trace[0]:
        return None
    meta = trace[0]["trace_metadata"]
    if meta is None:
        return None
    if not isinstance(meta, dict) or any(not isinstance(k, str) for k in meta):
        raise ValueError(
            f"invalid_trace_metadata: expected dict, got {type(meta).__name__}"
        )
    return meta


def save_trace_bundle(
    path: str | Path,
    *,
    config: PlantConfig,
    trace: list[dict[str, Any]],
    scenario_id: str = "",
    controller_name: str = "B3_oed2",
    planner_config: PlannerConfig | None = None,
    t_grid_k: Sequence[float] | None = None,
    basis_kind: str | None = None,
    noise_config: NoiseModelConfig | None = None,
) -> Path:
    """Write a self-contained replayable JSON trace bundle preserving grid/basis/prior/noise metadata."""
    meta = _extract_trace_metadata(trace)
    arg_grid = None if t_grid_k is None else validate_t_grid_k(t_grid_k)
    meta_grid = (
        validate_t_grid_k(meta["t_grid_k"])
        if meta is not None and "t_grid_k" in meta
        else None
    )
    if arg_grid is not None and meta_grid is not None and not _grids_equal(arg_grid, meta_grid):
        raise ValueError(
            "conflicting_t_grid_k: explicit t_grid_k disagrees with trace_metadata.t_grid_k"
        )
    eff_grid = arg_grid if arg_grid is not None else (meta_grid if meta_grid is not None else DEFAULT_T_GRID_K)

    arg_basis = None if basis_kind is None else _validate_basis_kind(basis_kind)
    meta_basis = (
        _validate_basis_kind(meta["basis_kind"])
        if meta is not None and "basis_kind" in meta
        else None
    )
    if arg_basis is not None and meta_basis is not None and arg_basis != meta_basis:
        raise ValueError(
            f"conflicting_basis_kind: explicit {arg_basis!r} vs trace_metadata {meta_basis!r}"
        )
    eff_basis = arg_basis if arg_basis is not None else (meta_basis if meta_basis is not None else DEFAULT_BASIS_KIND)

    meta_pcfg = (
        _deserialize_planner_config(meta.get("planner_config"))
        if meta is not None and "planner_config" in meta
        else None
    )
    if planner_config is not None:
        if not isinstance(planner_config, PlannerConfig):
            raise ValueError(
                f"invalid_planner_config: expected PlannerConfig or None, got {type(planner_config).__name__}"
            )
        if meta_pcfg is not None and planner_config != meta_pcfg:
            raise ValueError(
                "conflicting_planner_config: explicit planner_config disagrees with trace_metadata.planner_config"
            )
        planner_cfg_payload: dict[str, Any] | None = asdict(planner_config)
    elif meta_pcfg is not None:
        planner_cfg_payload = asdict(meta_pcfg)
    else:
        planner_cfg_payload = None

    meta_ncfg = (
        _deserialize_noise_config(meta.get("noise_config"))
        if meta is not None and "noise_config" in meta
        else None
    )
    if noise_config is not None:
        if not isinstance(noise_config, NoiseModelConfig):
            raise ValueError(
                f"invalid_noise_config: expected NoiseModelConfig or None, got {type(noise_config).__name__}"
            )
        if meta_ncfg is not None and noise_config != meta_ncfg:
            raise ValueError(
                "conflicting_noise_config: explicit noise_config disagrees with trace_metadata.noise_config"
            )
        noise_cfg_payload: dict[str, Any] | None = asdict(noise_config)
    elif meta_ncfg is not None:
        noise_cfg_payload = asdict(meta_ncfg)
    else:
        noise_cfg_payload = None

    meta_prior_digest = (
        _validate_prior_digest(meta.get("prior_digest"))
        if meta is not None and "prior_digest" in meta
        else None
    )
    meta_uses_default_prior = (
        _validate_uses_default_prior(meta.get("uses_default_prior"))
        if meta is not None and "uses_default_prior" in meta
        else None
    )
    default_prior_digest = compute_prior_spec_digest(
        build_prior_from_assembly(config.assembly_prior, t_grid_k=eff_grid)
    )
    if meta_prior_digest is not None:
        eff_prior_digest = meta_prior_digest
        eff_uses_default_prior = (
            meta_uses_default_prior
            if meta_uses_default_prior is not None
            else bool(meta_prior_digest == default_prior_digest)
        )
    else:
        eff_prior_digest = default_prior_digest
        eff_uses_default_prior = True

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "schema_version": "oed2_trace_v1",
        "scenario_id": str(scenario_id),
        "controller_name": str(controller_name),
        "t_grid_k": [float(t) for t in eff_grid],
        "basis_kind": str(eff_basis),
        "prior_digest": eff_prior_digest,
        "uses_default_prior": bool(eff_uses_default_prior),
        "config": asdict(config),
        "planner_config": planner_cfg_payload,
        "noise_config": noise_cfg_payload,
        "ticks": trace,
    }
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return out_path


def load_trace_bundle(path: str | Path) -> dict[str, Any]:
    """Load and strictly validate a trace JSON bundle (or legacy bare tick list) from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        if len(raw) == 0:
            raise ValueError(f"empty_trace_bundle: trace in {path} must contain at least 1 tick")
        return {
            "schema_version": "oed2_trace_v1",
            "scenario_id": "",
            "controller_name": "B3_oed2",
            "config": asdict(PlantConfig()),
            "planner_config": None,
            "noise_config": None,
            "ticks": raw,
        }
    if not isinstance(raw, dict) or "ticks" not in raw or not isinstance(raw["ticks"], list):
        raise ValueError(f"Invalid trace bundle format in {path}: expected dict with 'ticks' list or list")
    if len(raw["ticks"]) == 0:
        raise ValueError(f"empty_trace_bundle: trace in {path} must contain at least 1 tick")
    if "schema_version" in raw and raw["schema_version"] != "oed2_trace_v1":
        raise ValueError(
            f"invalid_schema_version: expected 'oed2_trace_v1', got {raw['schema_version']!r}"
        )

    bundle_grid: tuple[float, ...] | None = None
    if "t_grid_k" in raw:
        bundle_grid = validate_t_grid_k(raw["t_grid_k"])
    if "basis_kind" in raw:
        _validate_basis_kind(raw["basis_kind"])
    bundle_pcfg = (
        _deserialize_planner_config(raw["planner_config"])
        if "planner_config" in raw
        else None
    )
    bundle_ncfg = (
        _deserialize_noise_config(raw["noise_config"])
        if "noise_config" in raw
        else None
    )
    bundle_pd = (
        _validate_prior_digest(raw["prior_digest"])
        if "prior_digest" in raw
        else None
    )
    bundle_udp = (
        _validate_uses_default_prior(raw["uses_default_prior"])
        if "uses_default_prior" in raw
        else None
    )

    meta = _extract_trace_metadata(raw["ticks"])
    if meta is not None:
        if "basis_kind" in meta:
            _validate_basis_kind(meta["basis_kind"])
        if "t_grid_k" in meta:
            meta_grid = validate_t_grid_k(meta["t_grid_k"])
            if bundle_grid is not None and not _grids_equal(bundle_grid, meta_grid):
                raise ValueError(
                    "conflicting_t_grid_k: bundle t_grid_k disagrees with trace_metadata.t_grid_k"
                )
        meta_pcfg = (
            _deserialize_planner_config(meta["planner_config"])
            if "planner_config" in meta
            else None
        )
        if bundle_pcfg is not None and meta_pcfg is not None and bundle_pcfg != meta_pcfg:
            raise ValueError(
                "conflicting_planner_config: bundle planner_config disagrees with trace_metadata.planner_config"
            )
        meta_ncfg = (
            _deserialize_noise_config(meta["noise_config"])
            if "noise_config" in meta
            else None
        )
        if bundle_ncfg is not None and meta_ncfg is not None and bundle_ncfg != meta_ncfg:
            raise ValueError(
                "conflicting_noise_config: bundle noise_config disagrees with trace_metadata.noise_config"
            )
        meta_pd = (
            _validate_prior_digest(meta["prior_digest"])
            if "prior_digest" in meta
            else None
        )
        if bundle_pd is not None and meta_pd is not None and bundle_pd != meta_pd:
            raise ValueError(
                "conflicting_prior_digest: bundle prior_digest disagrees with trace_metadata.prior_digest"
            )
        meta_udp = (
            _validate_uses_default_prior(meta["uses_default_prior"])
            if "uses_default_prior" in meta
            else None
        )
        if bundle_udp is not None and meta_udp is not None and bundle_udp != meta_udp:
            raise ValueError(
                "conflicting_uses_default_prior: bundle uses_default_prior disagrees with trace_metadata.uses_default_prior"
            )
    return raw


def _exact_float_eq(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    fa = float(a)
    fb = float(b)
    if math.isnan(fa) and math.isnan(fb):
        return True
    return fa == fb


def _verify_controller_prior_binding(
    controller: ControllerProtocol,
    *,
    explicit_controller: bool,
    expected_prior_digest: str | None,
    expected_uses_default_prior: bool | None,
) -> None:
    """Fail closed when recorded custom `PriorSpec` or `prior_digest` disagrees with replay controller."""
    if not explicit_controller and expected_uses_default_prior is False:
        raise ValueError(
            "custom_prior_requires_explicit_controller: trace was recorded with a non-default "
            "PriorSpec; pass controller= explicitly to replay_trace/replay_trace_file"
        )
    if expected_prior_digest is None:
        return
    est_obj = getattr(controller, "estimator", getattr(controller, "_estimator", None))
    prior_obj = getattr(est_obj, "_prior", None) if est_obj is not None else None
    if isinstance(prior_obj, PriorSpec):
        actual_digest = compute_prior_spec_digest(prior_obj)
        if actual_digest != expected_prior_digest:
            raise ValueError(
                "prior_digest_mismatch: controller PriorSpec digest "
                f"{actual_digest[:12]} disagrees with recorded {expected_prior_digest[:12]}"
            )


def _verify_controller_config_binding(
    controller: ControllerProtocol,
    *,
    expected_planner_config: PlannerConfig | None,
    expected_noise_config: NoiseModelConfig | None,
) -> None:
    """Fail closed when controller's actual `PlannerConfig` or `NoiseModelConfig` disagrees with trace."""
    if expected_planner_config is not None:
        ctrl_pcfg = getattr(controller, "_planner_cfg", getattr(controller, "planner_cfg", None))
        if isinstance(ctrl_pcfg, PlannerConfig) and ctrl_pcfg != expected_planner_config:
            raise ValueError(
                "conflicting_planner_config: controller PlannerConfig disagrees with recorded planner_config"
            )
    if expected_noise_config is not None:
        est_obj = getattr(controller, "estimator", getattr(controller, "_estimator", None))
        ctrl_ncfg = (
            getattr(est_obj, "noise", getattr(est_obj, "_noise", None))
            if est_obj is not None
            else None
        )
        if isinstance(ctrl_ncfg, NoiseModelConfig) and ctrl_ncfg != expected_noise_config:
            raise ValueError(
                "conflicting_noise_config: controller estimator NoiseModelConfig disagrees with recorded noise_config"
            )


def replay_trace(
    trace: list[dict[str, Any]],
    config: PlantConfig,
    *,
    controller: ControllerProtocol | None = None,
    planner_config: PlannerConfig | None = None,
    noise_config: NoiseModelConfig | None = None,
    t_grid_k: Sequence[float] | None = None,
    basis_kind: str | None = None,
    expected_prior_digest: str | None = None,
    expected_uses_default_prior: bool | None = None,
    max_mismatches: int = 20,
) -> ReplayResult:
    """Replay recorded per-tick `ObservationLedger` stream and verify bit-for-bit action equality.

    Asserts exact equality of `power_w`, `menu_id`, `stopping_status`, and
    `window_duration_s` on every tick (wall-clock `tick_ms` is excluded).
    Any recorded clock witnesses must match the replay configuration and publications.
    A conflicting conversion in the scientific prefix disqualifies the replay even
    when the decisions match. `max_mismatches` caps the returned diagnostics.
    """
    if type(max_mismatches) is not int or max_mismatches < 0:
        raise ValueError("max_mismatches must be a non-negative integer")
    validated_grid = None if t_grid_k is None else validate_t_grid_k(t_grid_k)
    if basis_kind is not None:
        _validate_basis_kind(basis_kind)
    exp_pd = _validate_prior_digest(expected_prior_digest)
    exp_udp = _validate_uses_default_prior(expected_uses_default_prior)
    meta = _extract_trace_metadata(trace)
    meta_grid: tuple[float, ...] | None = None
    meta_pcfg: PlannerConfig | None = None
    meta_ncfg: NoiseModelConfig | None = None
    meta_pd: str | None = None
    meta_udp: bool | None = None
    if meta is not None:
        if "basis_kind" in meta:
            _validate_basis_kind(meta["basis_kind"])
        if "t_grid_k" in meta:
            meta_grid = validate_t_grid_k(meta["t_grid_k"])
        if "planner_config" in meta:
            meta_pcfg = _deserialize_planner_config(meta["planner_config"])
        if "noise_config" in meta:
            meta_ncfg = _deserialize_noise_config(meta["noise_config"])
        if "prior_digest" in meta:
            meta_pd = _validate_prior_digest(meta["prior_digest"])
        if "uses_default_prior" in meta:
            meta_udp = _validate_uses_default_prior(meta["uses_default_prior"])
    if validated_grid is not None and meta_grid is not None and not _grids_equal(validated_grid, meta_grid):
        raise ValueError(
            "conflicting_t_grid_k: explicit t_grid_k disagrees with trace_metadata.t_grid_k"
        )
    if planner_config is not None and meta_pcfg is not None and planner_config != meta_pcfg:
        raise ValueError(
            "conflicting_planner_config: explicit planner_config disagrees with trace_metadata.planner_config"
        )
    if noise_config is not None and meta_ncfg is not None and noise_config != meta_ncfg:
        raise ValueError(
            "conflicting_noise_config: explicit noise_config disagrees with trace_metadata.noise_config"
        )
    if exp_pd is not None and meta_pd is not None and exp_pd != meta_pd:
        raise ValueError(
            "conflicting_prior_digest: explicit prior_digest disagrees with trace_metadata.prior_digest"
        )
    if exp_udp is not None and meta_udp is not None and exp_udp != meta_udp:
        raise ValueError(
            "conflicting_uses_default_prior: explicit uses_default_prior disagrees with trace_metadata.uses_default_prior"
        )
    eff_pd = exp_pd if exp_pd is not None else meta_pd
    eff_udp = exp_udp if exp_udp is not None else meta_udp
    eff_planner_cfg = planner_config if planner_config is not None else meta_pcfg
    eff_noise_cfg = noise_config if noise_config is not None else meta_ncfg

    explicit_controller = controller is not None
    if controller is not None and validated_grid is not None:
        raise ValueError("replay_trace: pass either controller or t_grid_k, not both")
    if controller is None:
        eff_grid = validated_grid if validated_grid is not None else meta_grid
        controller = Oed2Planner(
            planner_config=eff_planner_cfg,
            noise_config=eff_noise_cfg,
            t_grid_k=eff_grid,
            clock_fn=lambda: 0.0,
        )

    ledger = ObservationLedger()
    controller.reset(config)
    if meta_grid is not None and not _grids_equal(controller.belief().t_grid_k, meta_grid):
        raise ValueError(
            "conflicting_t_grid_k: controller belief grid disagrees with trace_metadata.t_grid_k"
        )
    _verify_controller_config_binding(
        controller,
        expected_planner_config=eff_planner_cfg,
        expected_noise_config=eff_noise_cfg,
    )
    _verify_controller_prior_binding(
        controller,
        explicit_controller=explicit_controller,
        expected_prior_digest=eff_pd,
        expected_uses_default_prior=eff_udp,
    )
    mismatches: list[dict[str, Any]] = []
    if len(trace) == 0:
        return ReplayResult(
            passed=False,
            total_ticks=0,
            mismatches=(
                {
                    "tick_index": None,
                    "now_s": None,
                    "diffs": {"ticks": {"reason": "empty_trace"}},
                },
            )[:max_mismatches],
            unique_conversions=0,
            duplicate_polls_ignored=0,
            controller_name=str(getattr(controller, "name", controller.__class__.__name__)),
        )

    previous_now = None
    latest_ingest_s = None
    now_sequence: list[float] = []
    has_clock_witness = any("clock_witness" in row for row in trace)
    publication_digests: list[str] = []
    for idx, row in enumerate(trace):
        diffs: dict[str, dict[str, Any]] = {}
        try:
            _validate_trace_tick_index(row.get("tick_index", idx), idx)
            now_s = _trace_tick_time(row, previous_now)
            previous_now = now_s
            now_sequence.append(now_s)
            state = _deserialize_plant_state(row["state"])
            raw_events = [_deserialize_input_event(ev) for ev in row["raw_events"]]
            new_events = ledger.ingest(raw_events, now_s)
            latest_ingest_s = now_s
            if has_clock_witness:
                publication_digests.append(
                    compute_tick_publication_digest(
                        tick_index=idx,
                        state=state,
                        new_events=new_events,
                        ledger_unique_count=ledger.unique_count,
                    )
                )
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            mismatches.append(
                {"tick_index": idx, "now_s": previous_now, "diffs": {"input": {"reason": str(exc)}}}
            )
            break

        action = controller.step(state, new_events, ledger)

        rec_act = row.get("action")
        if not isinstance(rec_act, dict):
            diffs["action"] = {"reason": "invalid_recorded_action"}
            mismatches.append(
                {
                    "tick_index": int(row.get("tick_index", idx)),
                    "now_s": float(state.now_s),
                    "diffs": diffs,
                }
            )
            if len(mismatches) >= max_mismatches:
                break
            continue

        rep_power = float(action.power_w)
        rep_menu = str(action.menu_id)
        rep_mode = str(action.mode)
        rep_act_mode = str(action.actuator_mode)
        rep_phase = str(action.lifecycle_phase)
        rep_stop = (
            str(action.stopping_decision.status)
            if action.stopping_decision is not None
            else "continue"
        )
        rep_win_dur = (
            float(action.window_decision.duration_s)
            if action.window_decision is not None
            else None
        )

        rec_power_raw = rec_act.get("power_w")
        if not _is_strict_real_number(rec_power_raw) or float(rec_power_raw) < -1e-12:
            diffs["power_w"] = {"reason": "invalid_recorded_power_w", "recorded": rec_power_raw}
            rec_power = float("nan")
        else:
            rec_power = float(rec_power_raw)

        rec_menu = str(rec_act.get("menu_id", ""))
        rec_stop = str(rec_act.get("stopping_status", ""))
        raw_window_duration = rec_act.get("window_duration_s")
        if raw_window_duration is None or _is_strict_real_number(raw_window_duration):
            rec_win_dur = None if raw_window_duration is None else float(raw_window_duration)
            if not _exact_float_eq(rep_win_dur, rec_win_dur):
                diffs["window_duration_s"] = {"recorded": rec_win_dur, "replayed": rep_win_dur}
        else:
            diffs["window_duration_s"] = {
                "reason": "invalid_recorded_window_duration_s", "recorded": raw_window_duration,
            }

        if math.isfinite(rec_power) and not _exact_float_eq(rep_power, rec_power):
            diffs["power_w"] = {"recorded": rec_power, "replayed": rep_power}
        if rep_menu != rec_menu:
            diffs["menu_id"] = {"recorded": rec_menu, "replayed": rep_menu}
        if rep_stop != rec_stop:
            diffs["stopping_status"] = {"recorded": rec_stop, "replayed": rep_stop}

        if "mode" in rec_act and str(rec_act["mode"]) != rep_mode:
            diffs["mode"] = {"recorded": rec_act["mode"], "replayed": rep_mode}

        rec_act_mode = str(rec_act["actuator_mode"]) if "actuator_mode" in rec_act else None
        if rec_act_mode is not None and rec_act_mode != rep_act_mode:
            diffs["actuator_mode"] = {"recorded": rec_act_mode, "replayed": rep_act_mode}

        rec_phase = str(rec_act["lifecycle_phase"]) if "lifecycle_phase" in rec_act else None
        if rec_phase is not None and rec_phase != rep_phase:
            diffs["lifecycle_phase"] = {"recorded": rec_phase, "replayed": rep_phase}

        rep_act = serialize_control_action(action)
        for key in ("settled", "settlement_status", "branch_a_off_confirmed", "branch_b_off_confirmed"):
            if key in rec_act and (type(rec_act[key]) is not type(rep_act[key]) or rec_act[key] != rep_act[key]):
                diffs[key] = {"recorded": rec_act[key], "replayed": rep_act[key]}

        # Verify settlement_witness parity when recorded on action
        if "settlement_witness" in rec_act:
            rec_sw = rec_act["settlement_witness"]
            rep_sw = action.settlement_witness
            if rec_sw is None and rep_sw is not None:
                diffs["settlement_witness"] = {"recorded": None, "replayed": rep_sw.status}
            elif rec_sw is not None and rep_sw is None:
                diffs["settlement_witness"] = {"recorded": rec_sw, "replayed": None}
            elif isinstance(rec_sw, dict) and rep_sw is not None:
                if bool(rec_sw.get("settled")) is not bool(rep_sw.settled) or str(
                    rec_sw.get("status")
                ) != str(rep_sw.status):
                    diffs["settlement_witness"] = {
                        "recorded": {"settled": rec_sw.get("settled"), "status": rec_sw.get("status")},
                        "replayed": {"settled": rep_sw.settled, "status": rep_sw.status},
                    }
            elif rec_sw is not None:
                diffs["settlement_witness"] = {"reason": "invalid_settlement_witness_type", "recorded": rec_sw}

        # Fail-closed self-consistency checks on contradictory recorded actions
        if math.isfinite(rec_power) and abs(rec_power) > 1e-12:
            if rec_act_mode == "TRIP":
                diffs["contradictory_action"] = {
                    "reason": "trip_with_positive_power",
                    "power_w": rec_power,
                    "actuator_mode": rec_act_mode,
                }
            elif rec_phase in ("ZERO_LOAD_COOLDOWN_SETTLE", "BASE_SETTLED", "RUN_COMPLETE"):
                diffs["contradictory_action"] = {
                    "reason": "zero_load_phase_with_positive_power",
                    "power_w": rec_power,
                    "lifecycle_phase": rec_phase,
                }
        rec_sw_raw = rec_act.get("settlement_witness")
        if (
            (rec_act.get("settled") is True or (isinstance(rec_sw_raw, dict) and rec_sw_raw.get("settled") is True))
            and (
                (math.isfinite(rec_power) and abs(rec_power) > 1e-12)
                or rec_act_mode == "TRIP"
                or (rec_phase is not None and rec_phase not in ("BASE_SETTLED", "RUN_COMPLETE"))
            )
        ):
            diffs["contradictory_settlement"] = {
                "reason": "settled_with_trip_or_positive_power_or_bad_phase",
                "power_w": rec_power,
                "actuator_mode": rec_act_mode,
                "lifecycle_phase": rec_phase,
            }

        rec_uniq = row.get("ledger_unique_count")
        if rec_uniq is not None and int(rec_uniq) != ledger.unique_count:
            diffs["ledger_unique_count"] = {
                "recorded": int(rec_uniq),
                "replayed": ledger.unique_count,
            }
        rec_dup = row.get("ledger_duplicate_count")
        prefix_version = row.get("ledger_prefix_schema_version")
        # A legacy aggregate includes quarantined polls when any Tf_check is present.
        if (
            rec_dup is not None
            and (prefix_version == 2 or not ledger.quarantined_holdout_count)
            and int(rec_dup) != ledger.duplicate_count
        ):
            diffs["ledger_duplicate_count"] = {
                "recorded": int(rec_dup),
                "replayed": ledger.duplicate_count,
            }

        if diffs:
            mismatches.append(
                {
                    "tick_index": int(row.get("tick_index", idx)),
                    "now_s": float(state.now_s),
                    "diffs": diffs,
                }
            )
            if len(mismatches) >= max_mismatches:
                break

    if not mismatches and has_clock_witness:
        planner_cfg = getattr(controller, "_planner_cfg", getattr(controller, "planner_cfg", None))
        deadline_ms = getattr(planner_cfg, "deadline_ms", PlannerConfig().deadline_ms)
        audit = validate_clock_witnesses(
            [row.get("clock_witness") for row in trace],
            expected_deadline_budget_ms=deadline_ms,
            expected_defer_budget_frac=DEFAULT_DEFER_BUDGET_FRAC,
            expected_tick_count=len(trace),
            expected_now_s_seq=now_sequence,
            expected_config_digest=compute_clock_config_digest(config, planner_cfg),
            expected_publication_digests=publication_digests,
        )
        for failure in audit["structural_failures"][:max(1, max_mismatches)]:
            mismatches.append(
                {"tick_index": failure.get("tick_index"), "now_s": None, "diffs": {"clock_witness": failure}}
            )

    prefix = {}
    if latest_ingest_s is not None:
        digest, n_accepted, n_bad, n_conflicts = ledger.canonical_prefix_digest(latest_ingest_s)
        prefix = {
            "journal_prefix_schema_version": 2,
            "journal_prefix_cutoff_s": latest_ingest_s,
            "journal_prefix_sha256": digest,
            "journal_prefix_count": n_accepted,
            "journal_prefix_bad_count": n_bad,
            "journal_prefix_conflict_count": n_conflicts,
        }
        if not mismatches and n_accepted != ledger.unique_count:
            mismatches.append({
                "tick_index": None,
                "now_s": latest_ingest_s,
                "diffs": {"journal_prefix": {"reason": "accepted_records_outside_causal_prefix"}},
            })
        if not mismatches and n_conflicts:
            start_s = min(
                now_sequence[0],
                min((event.sample_time_s for event in ledger.events), default=now_sequence[0]),
                min((sample_s for _, sample_s, _ in ledger.bad_event_records), default=now_sequence[0]),
            )
            eligibility = check_claim_eligibility(
                True,
                {"channels": REPLAY_CONFLICT_CHANNELS, "intervals": ((start_s, latest_ingest_s),)},
                latest_ingest_s,
                latest_ingest_s,
                ledger,
            )
            if eligibility != "ELIGIBLE":
                mismatches.append({
                    "tick_index": None,
                    "now_s": latest_ingest_s,
                    "diffs": {"journal_conflict": {"reason": eligibility}},
                })

    return ReplayResult(
        passed=not mismatches,
        total_ticks=len(trace),
        mismatches=tuple(mismatches[:max_mismatches]),
        unique_conversions=ledger.unique_count,
        duplicate_polls_ignored=ledger.duplicate_count,
        controller_name=str(getattr(controller, "name", controller.__class__.__name__)),
        **prefix,
    )


def replay_trace_file(
    path: str | Path,
    *,
    t_grid_k: Sequence[float] | None = None,
    basis_kind: str | None = None,
    controller: ControllerProtocol | None = None,
    max_mismatches: int = 20,
) -> ReplayResult:
    """Load a trace JSON bundle and verify exact bit-for-bit replay through `Oed2Planner`."""
    bundle = load_trace_bundle(path)
    arg_grid = None if t_grid_k is None else validate_t_grid_k(t_grid_k)
    arg_basis = None if basis_kind is None else _validate_basis_kind(basis_kind)
    bundle_grid = validate_t_grid_k(bundle["t_grid_k"]) if "t_grid_k" in bundle else None
    if arg_grid is not None and bundle_grid is not None and not _grids_equal(arg_grid, bundle_grid):
        raise ValueError(
            "conflicting_t_grid_k: explicit t_grid_k disagrees with bundle t_grid_k"
        )
    if controller is not None and arg_grid is not None:
        raise ValueError("replay_trace_file: pass either controller or t_grid_k, not both")

    eff_grid = arg_grid if arg_grid is not None else bundle_grid
    config = _deserialize_plant_config(bundle.get("config"))
    planner_cfg = _deserialize_planner_config(bundle.get("planner_config"))
    noise_cfg = _deserialize_noise_config(bundle.get("noise_config"))
    bundle_pd = _validate_prior_digest(bundle.get("prior_digest")) if "prior_digest" in bundle else None
    bundle_udp = (
        _validate_uses_default_prior(bundle.get("uses_default_prior"))
        if "uses_default_prior" in bundle
        else None
    )
    if controller is not None and bundle_grid is not None:
        controller.reset(config)
        if not _grids_equal(controller.belief().t_grid_k, bundle_grid):
            raise ValueError(
                "conflicting_t_grid_k: controller belief grid disagrees with bundle t_grid_k"
            )
    return replay_trace(
        bundle["ticks"],
        config,
        controller=controller,
        planner_config=planner_cfg,
        noise_config=noise_cfg,
        t_grid_k=(None if controller is not None else eff_grid),
        basis_kind=arg_basis,
        expected_prior_digest=bundle_pd,
        expected_uses_default_prior=bundle_udp,
        max_mismatches=max_mismatches,
    )


# ---------------------------------------------------------------------------
# Mode 2: Real `journal v1` + `passport v1` Shadow-Mode Replay (Zero Hardware)
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _parse_exclude_intervals(raw: str | list[list[float]] | list[tuple[float, float]] | None) -> list[tuple[float, float]]:
    """Parse holdout exclusion intervals from JSON string, JSON file path, or Python sequence."""
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            p = Path(text)
            if not p.is_file():
                raise ValueError(f"Invalid --exclude-intervals value (not JSON or file): {raw!r}") from None
            parsed = json.loads(p.read_text(encoding="utf-8"))
    else:
        parsed = raw

    if not isinstance(parsed, list):
        raise TypeError("exclude_intervals must be a list of [start_s, end_s] pairs")
    out: list[tuple[float, float]] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Each exclude interval must be [start_s, end_s], got {item!r}")
        lo, hi = float(item[0]), float(item[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
            raise ValueError(f"Invalid exclude interval [{lo}, {hi}]")
        out.append((lo, hi))
    return sorted(out)


_IMPORT_ROLE_TOKENS: dict[str, str] = {
    "fixture_hot": "Tf_top",
    "fixture_top": "Tf_top",
    "hot": "Tf_top",
    "fixture_mid": "Tf_mid",
    "mid": "Tf_mid",
    "fixture_tail": "Tf_bot",
    "fixture_bot": "Tf_bot",
    "tail": "Tf_bot",
    "bot": "Tf_bot",
    "quarantined_check": "Tf_check",
    "fixture_check": "Tf_check",
    "check": "Tf_check",
    "stage2_opp": "T2_opp",
    "ln2_screen": "T_screen",
    "heater": "T_heater",
    "p_vac": "_NON_THERMAL",
    "smua_u": "_NON_THERMAL",
    "smua_i": "_NON_THERMAL",
    "smub_u": "_NON_THERMAL",
    "smub_i": "_NON_THERMAL",
    "smua_p": "_NON_THERMAL",
    "smub_p": "_NON_THERMAL",
    "u_sense": "_NON_THERMAL",
    "i_sense": "_NON_THERMAL",
    "aux": "_NON_THERMAL",
    "ignored": "_NON_THERMAL",
}

_JOURNAL_LOCATION_TO_ROLE: dict[str, str] = {
    "fixture_hot": "Tf_top",
    "fixture_top": "Tf_top",
    "cu_top": "Tf_top",
    "tf_hot": "Tf_top",
    "tf_top": "Tf_top",
    "fixture_mid": "Tf_mid",
    "cu_mid": "Tf_mid",
    "tf_mid": "Tf_mid",
    "fixture_tail": "Tf_bot",
    "fixture_bot": "Tf_bot",
    "cu_bot": "Tf_bot",
    "tf_tail": "Tf_bot",
    "tf_bot": "Tf_bot",
    "fixture_check": "Tf_check",
    "tf_check": "Tf_check",
    "quarantined_check": "Tf_check",
    "check": "Tf_check",
}

_UNIQUE_THERMAL_ROLES = TEMPERATURE_ROLES - {"Tf_check"}
_ACTIVE_CMAP_ROLES = ACTIVE_TEMPERATURE_CHANNELS | {"T_heater"}
_FIXTURE_ZONE_ROLES: tuple[str, str, str] = ("Tf_top", "Tf_mid", "Tf_bot")
_OED2_PASSPORT_ROLE_EXTENSION_TOP_KEYS: frozenset[str] = frozenset(
    {
        "channel_role_map",
        "channel_roles",
        "sensor_wiring",
        "conduction",
        "tf_check_channel",
        "quarantined_channels",
    }
)
_OED2_PASSPORT_ROLE_EXTENSION_TEMP_KEYS: frozenset[str] = frozenset(
    {
        "Tf_hot",
        "Tf_top",
        "Tf_mid",
        "Tf_tail",
        "Tf_bot",
        "Tf_check",
    }
)


def _project_canonical_passport_v1(passport: Any) -> Any:
    """Return a non-mutating projection stripping ONLY known OED2 role-extension fields.

    Preserves every unknown/unexpected key so `passport.schema.json`'s strict
    `additionalProperties: false` still rejects any unrecognized fields.
    """
    if not isinstance(passport, Mapping):
        return passport
    projected: dict[str, Any] = {
        k: v for k, v in passport.items() if k not in _OED2_PASSPORT_ROLE_EXTENSION_TOP_KEYS
    }
    raw_temps = projected.get("temperatures")
    if isinstance(raw_temps, Mapping):
        projected["temperatures"] = {
            k: v
            for k, v in raw_temps.items()
            if k not in _OED2_PASSPORT_ROLE_EXTENSION_TEMP_KEYS
        }
    return projected


def _normalize_role_token(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower()
    if not key:
        return None
    canonical = _observation_channel(raw)
    return canonical if canonical in TEMPERATURE_ROLES else _IMPORT_ROLE_TOKENS.get(key)


def _is_c1_profile(journal: dict[str, Any]) -> bool:
    snapshot = journal.get("snapshot") or {}
    return snapshot.get("scheme") == "new_50_25_ln2" or bool({"c1_ports", "c1_setup_sha256"} & snapshot.keys())


def _infer_zone_from_part_id(part_id: str) -> str | None:
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", part_id.strip().lower()) if tok}
    has_hot = bool(tokens & {"hot", "top"})
    has_mid = "mid" in tokens
    has_tail = bool(tokens & {"tail", "bot"})
    if sum((has_hot, has_mid, has_tail)) != 1:
        return None
    if has_hot:
        return "Tf_top"
    if has_mid:
        return "Tf_mid"
    return "Tf_bot"


def _parse_role_mapping(
    mapping: Any,
    *,
    source_name: str,
    default_orientation: str,
) -> list[tuple[str, str, str]]:
    """Parse a channel<->role mapping strictly, supporting raw->role or role->raw without ambiguity."""
    if not hasattr(mapping, "items") or not isinstance(mapping, Mapping):
        raise ValueError(
            f"invalid_channel_role_mapping:{source_name}:expected mapping, got {type(mapping).__name__}"
        )
    seen_keys_low: dict[str, str] = {}
    pairs: list[tuple[str, str, str | None, str | None]] = []
    raw_to_role_votes = 0
    role_to_raw_votes = 0

    for raw_k, raw_v in mapping.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise ValueError(f"invalid_channel_role_mapping:{source_name}:invalid key {raw_k!r}")
        if not isinstance(raw_v, str) or not raw_v.strip():
            raise ValueError(
                f"invalid_channel_role_mapping:{source_name}:invalid value for {raw_k!r}: {raw_v!r}"
            )
        k_clean = raw_k.strip()
        v_clean = raw_v.strip()
        k_low = k_clean.lower()
        if k_low in seen_keys_low:
            raise ValueError(
                f"channel_role_collision:{source_name}:duplicate key differing only in case: "
                f"{seen_keys_low[k_low]!r} vs {k_clean!r}"
            )
        seen_keys_low[k_low] = k_clean

        k_role = _normalize_role_token(k_clean)
        v_role = _normalize_role_token(v_clean)
        if k_role is None and v_role is None:
            raise ValueError(
                f"unknown_channel_role:{source_name}:{k_clean!r}={v_clean!r}"
            )
        if k_role is None and v_role is not None:
            raw_to_role_votes += 1
        elif k_role is not None and v_role is None:
            role_to_raw_votes += 1
        pairs.append((k_clean, v_clean, k_role, v_role))

    if raw_to_role_votes > 0 and role_to_raw_votes > 0:
        raise ValueError(
            f"ambiguous_channel_role_mapping:{source_name}:mixes raw->role and role->raw entries"
        )
    if raw_to_role_votes > 0:
        orientation = "raw_to_role"
    elif role_to_raw_votes > 0:
        orientation = "role_to_raw"
    else:
        orientation = default_orientation

    out: list[tuple[str, str, str]] = []
    for k_clean, v_clean, k_role, v_role in pairs:
        if orientation == "raw_to_role":
            if v_role is None:
                raise ValueError(
                    f"unknown_channel_role:{source_name}:{k_clean!r}={v_clean!r}"
                )
            out.append((k_clean, v_role, f"{source_name}[{k_clean}]"))
        else:
            if k_role is None:
                raise ValueError(
                    f"unknown_channel_role:{source_name}:{k_clean!r}={v_clean!r}"
                )
            out.append((v_clean, k_role, f"{source_name}.{k_clean}"))
    return out


def _collect_declared_role_entries(
    passport: dict[str, Any],
    *,
    journal: dict[str, Any] | None = None,
    channel_role_map: Mapping[str, str] | None = None,
) -> tuple[list[tuple[str, str, str]], bool]:
    """Collect explicit channel->canonical_role declarations from argument, passport, and journal metadata.

    Returns `(entries, has_explicit_role_declaration)` where each entry is
    `(raw_channel, canonical_role, source_tag)`.
    """
    entries: list[tuple[str, str, str]] = []
    has_explicit_role_source = False

    if channel_role_map is not None:
        has_explicit_role_source = True
        entries.extend(
            _parse_role_mapping(
                channel_role_map,
                source_name="channel_role_map",
                default_orientation="raw_to_role",
            )
        )

    for key, default_ori in (
        ("channel_role_map", "raw_to_role"),
        ("channel_roles", "raw_to_role"),
        ("sensor_wiring", "role_to_raw"),
    ):
        if key in passport and passport[key] is not None:
            has_explicit_role_source = True
            entries.extend(
                _parse_role_mapping(
                    passport[key],
                    source_name=f"passport.{key}",
                    default_orientation=default_ori,
                )
            )

    if "conduction" in passport and isinstance(passport["conduction"], Mapping):
        has_explicit_role_source = True
        entries.extend(
            _parse_role_mapping(
                passport["conduction"],
                source_name="passport.conduction",
                default_orientation="role_to_raw",
            )
        )

    temps = passport.get("temperatures", {}) or {}
    if isinstance(temps, Mapping):
        for role_key, raw_ch in temps.items():
            if role_key == "screens":
                continue
            if raw_ch is None or (isinstance(raw_ch, str) and not raw_ch.strip()):
                continue
            canon = _normalize_role_token(role_key)
            if canon is None:
                continue
            if not isinstance(raw_ch, str) or not raw_ch.strip():
                raise ValueError(
                    f"invalid_passport_temperature_channel:temperatures.{role_key}={raw_ch!r}"
                )
            raw_clean = raw_ch.strip()
            rk_low = str(role_key).strip().lower()
            if rk_low == "tf":
                literal_role = _observation_channel(raw_clean)
                canon_eff = literal_role if literal_role in ("Tf_top", "Tf_bot") else "_TF_PRIMARY"
                entries.append((raw_clean, canon_eff, f"passport.temperatures.{role_key}"))
            else:
                if canon in ("Tf_top", "Tf_bot", "Tf_check") or rk_low == "tf_mid":
                    has_explicit_role_source = True
                entries.append((raw_clean, canon, f"passport.temperatures.{role_key}"))

    if journal is not None and isinstance(journal.get("channels"), Mapping):
        c1_profile = _is_c1_profile(journal)
        for ch_name, ch_meta in journal["channels"].items():
            if not isinstance(ch_meta, Mapping):
                continue
            raw_role = ch_meta.get("role")
            if raw_role is not None:
                canon_r = _normalize_role_token(raw_role)
                if canon_r is None:
                    raise ValueError(
                        f"unknown_channel_role:journal.channels.{ch_name}.role={raw_role!r}"
                    )
                if canon_r in ("Tf_top", "Tf_mid", "Tf_bot", "Tf_check"):
                    has_explicit_role_source = True
                entries.append((str(ch_name).strip(), canon_r, f"journal.channels.{ch_name}.role"))
            raw_loc = ch_meta.get("location")
            if isinstance(raw_loc, str):
                location = raw_loc.strip().lower()
                loc_role = "T_screen" if c1_profile and location == "ln2_screen" else _JOURNAL_LOCATION_TO_ROLE.get(location)
                if loc_role is not None:
                    has_explicit_role_source = True
                    entries.append(
                        (str(ch_name).strip(), loc_role, f"journal.channels.{ch_name}.location")
                    )

    return entries, has_explicit_role_source


def _collect_quarantined_check_channels(
    passport: dict[str, Any],
    *,
    journal: dict[str, Any] | None = None,
    channel_role_map: Mapping[str, str] | None = None,
) -> set[str]:
    """Return lowercase normalized channel IDs quarantined as `Tf_check` (never hardcodes `T6`)."""
    quarantined: set[str] = {"tf_check"}
    if journal is not None:
        quarantined.update(
            ch.strip().lower() for ch in journal.get("channels", {}) if _normalize_role_token(ch) == "Tf_check"
        )

    if "tf_check_channel" in passport and passport["tf_check_channel"] is not None:
        raw_tc = passport["tf_check_channel"]
        if not isinstance(raw_tc, str) or not raw_tc.strip():
            raise ValueError(
                f"invalid_tf_check_channel: expected non-empty string, got {raw_tc!r}"
            )
        quarantined.add(raw_tc.strip().lower())

    if "quarantined_channels" in passport and passport["quarantined_channels"] is not None:
        raw_qc = passport["quarantined_channels"]
        if isinstance(raw_qc, (str, bytes)) or not isinstance(raw_qc, (list, tuple, set, frozenset)):
            raise ValueError(
                f"invalid_quarantined_channels: expected sequence of strings, got {type(raw_qc).__name__}"
            )
        for item in raw_qc:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"invalid_quarantined_channels: expected non-empty string entry, got {item!r}"
                )
            quarantined.add(item.strip().lower())

    entries, _ = _collect_declared_role_entries(
        passport,
        journal=journal,
        channel_role_map=channel_role_map,
    )
    for raw_ch, canon_role, _ in entries:
        if canon_role == "Tf_check":
            quarantined.add(raw_ch.strip().lower())

    return quarantined


def _check_passport_forbids_tf_check(
    passport: dict[str, Any],
    *,
    journal: dict[str, Any] | None = None,
    channel_role_map: Mapping[str, str] | None = None,
) -> set[str]:
    """Refuse any passport that assigns reserved `Tf_check` (literal OR role-aliased) to estimation."""
    quarantined = _collect_quarantined_check_channels(
        passport,
        journal=journal,
        channel_role_map=channel_role_map,
    )
    bad_refs: list[str] = []

    def _is_quarantined(ch: Any) -> bool:
        return isinstance(ch, str) and (
            ch.strip().lower() in quarantined or _normalize_role_token(ch) == "Tf_check"
        )

    for part in passport.get("parts", []) or []:
        if _is_quarantined(part.get("temperature_channel")):
            bad_refs.append(
                f"parts.{part.get('id')}.temperature_channel={part.get('temperature_channel')!r}"
            )

    temps = passport.get("temperatures", {}) or {}
    if isinstance(temps, Mapping):
        for role_key, ch_val in temps.items():
            if role_key == "screens":
                continue
            if _normalize_role_token(role_key) == "Tf_check":
                continue
            if _is_quarantined(ch_val):
                bad_refs.append(f"temperatures.{role_key}={ch_val!r}")
        for scr in temps.get("screens", []) or []:
            if _is_quarantined(scr):
                bad_refs.append(f"temperatures.screens={scr!r}")

    for br in passport.get("branches", []) or []:
        for fld in ("voltage_channel", "current_channel"):
            if _is_quarantined(br.get(fld)):
                bad_refs.append(f"branches.{br.get('id')}.{fld}={br.get(fld)!r}")

    bg = passport.get("background", {}) or {}
    for idx, term in enumerate(bg.get("radiation", []) or []):
        if _is_quarantined(term.get("screen")):
            bad_refs.append(f"background.radiation[{idx}].screen={term.get('screen')!r}")
    for idx, term in enumerate(bg.get("conduction", []) or []):
        if _is_quarantined(term.get("warm_channel")):
            bad_refs.append(
                f"background.conduction[{idx}].warm_channel={term.get('warm_channel')!r}"
            )

    top_cond = passport.get("conduction")
    if isinstance(top_cond, list):
        for idx, term in enumerate(top_cond):
            if isinstance(term, Mapping):
                for fld in ("warm_channel", "cold_channel", "channel"):
                    if _is_quarantined(term.get(fld)):
                        bad_refs.append(f"conduction[{idx}].{fld}={term.get(fld)!r}")
    elif isinstance(top_cond, Mapping):
        for k, v in top_cond.items():
            if _normalize_role_token(k) != "Tf_check" and _is_quarantined(v):
                bad_refs.append(f"conduction.{k}={v!r}")

    unc = passport.get("uncertainty", {}) or {}
    for par in unc.get("parameters", []) or []:
        targets = par.get("targets") or ([par["target"]] if "target" in par else [])
        for t in targets:
            if isinstance(t, str):
                t_low = t.strip().lower()
                tokens = {tok for tok in re.split(r"[^a-z0-9_]+", t_low) if tok}
                tokens.update(tok.strip() for tok in t_low.split(":") if tok.strip())
                tokens.add(t_low)
                if "tf_check" in t_low or any(tok in quarantined for tok in tokens):
                    bad_refs.append(f"uncertainty.{par.get('name')}:{t}")

    entries, _ = _collect_declared_role_entries(
        passport,
        journal=journal,
        channel_role_map=channel_role_map,
    )
    for raw_ch, canon_role, src_tag in entries:
        if (
            canon_role != "Tf_check"
            and _is_quarantined(raw_ch)
            and not src_tag.startswith("passport.temperatures.")
        ):
            bad_refs.append(f"{src_tag}={raw_ch!r}(role={canon_role})")

    if bad_refs:
        raise ValueError(
            "Tf_check_forbidden_in_passport: reserved diagnostic channel referenced in "
            + ", ".join(bad_refs)
        )
    return quarantined


_DEFAULT_POWER_MAX_GAP_S = 15.0
_DEFAULT_OED2_SS304_MASS_KG = 0.020
_C1_NOMINAL_CU_ZONE_FRACS: dict[str, float] = {
    "Tf_top": (0.052 + 0.120) / 0.972,
    "Tf_mid": 0.620 / 0.972,
    "Tf_bot": 0.180 / 0.972,
}


def _gap_expiry_sample_times(
    t_prev: float,
    t_next: float,
    max_gap_s: float,
    avail_prev: float,
) -> list[tuple[float, float]]:
    """Return strictly causal `(sample_time_s, available_time_s)` bad markers covering `(t_prev, t_next)`.

    Every marker lies strictly inside `(t_prev, t_next)` (so clean windows ending at `t_prev` or
    starting at `t_next` remain valid) and becomes causally available only at or after
    `t_prev + max_gap_s`, preventing any window of length >= 1 s from bridging the gap.
    """
    gap = t_next - t_prev
    if gap <= max_gap_s + 1e-9:
        return []
    eps = min(1e-3, 0.1 * gap)
    t_lo = t_prev + eps
    t_hi = t_next - eps
    t_causal_min = max(t_prev + max_gap_s, avail_prev)
    if t_hi <= t_lo + 1e-9:
        t_mid = 0.5 * (t_prev + t_next)
        return [(t_mid, max(t_mid, t_causal_min))]
    step = min(max(0.5 * max_gap_s, 0.5), 1.0)
    n_interior = max(1, min(64, math.ceil((t_hi - t_lo) / step)))
    times = [t_lo + (t_hi - t_lo) * (k / n_interior) for k in range(n_interior + 1)]
    return [(t_m, max(t_m, t_causal_min)) for t_m in times]


def _reconstruct_branch_power_events(
    *,
    journal: dict[str, Any],
    passport: dict[str, Any],
    filtered_records: list[dict[str, Any]],
    exclude_intervals: Sequence[tuple[float, float]] = (),
) -> tuple[list[InputEvent], dict[str, list[float]]]:
    """Causally reconstruct `P_b = s_b * U_b * I_b` with `previous` hold, expiry, and `bad` propagation.

    Enforces `max_gap_s` freshness on BOTH sense operands (`U` and `I`) whenever a power sample is
    emitted: if either operand is expired (`|t_now - t_operand| > max_gap_s`), missing, or has
    `quality != "good"`, emits `quality="bad"` so stale/unknown heater power never enters clean
    inference windows. Hard-resets held `U`/`I` ZOH operands across explicit `exclude_intervals`
    so pre-exclusion voltage/current never leaks across a quarantined gap. Returns
    `(power_events, branch_bad_times_by_out_channel)`.
    Rejects negative dissipative heater power (`P < -1e-6 W`).
    """
    excl_intervals = _validate_exclude_intervals(exclude_intervals)
    channels_meta = journal["channels"]
    branches = passport["branches"]
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for rec in filtered_records:
        by_ch.setdefault(rec["channel"], []).append(rec)
    for recs in by_ch.values():
        recs.sort(key=lambda r: float(r["t_s"]))

    per_branch_series: list[tuple[str, float, list[tuple[float, float, float, float, QualityFlag]]]] = []
    for br in branches:
        u_ch = str(br["voltage_channel"])
        i_ch = str(br["current_channel"])
        sign = int(br["current_sign"])
        if sign not in (-1, 1):
            raise ValueError(f"Invalid current_sign={sign} on branch {br['id']}")
        for ch_name in (u_ch, i_ch):
            if ch_name not in channels_meta:
                raise ValueError(f"Branch {br['id']} references missing channel {ch_name!r}")
            if channels_meta[ch_name].get("reconstruction") != "previous":
                raise ValueError(
                    f"Branch {br['id']} channel {ch_name!r} must use 'previous' reconstruction"
                )

        u_max_gap_s = float(channels_meta[u_ch].get("max_gap_s", _DEFAULT_POWER_MAX_GAP_S))
        i_max_gap_s = float(channels_meta[i_ch].get("max_gap_s", _DEFAULT_POWER_MAX_GAP_S))
        branch_max_gap_s = min(u_max_gap_s, i_max_gap_s)

        u_recs = by_ch.get(u_ch, [])
        i_recs = by_ch.get(i_ch, [])
        u_idx = 0
        i_idx = 0
        cur_u: dict[str, Any] | None = None
        cur_i: dict[str, Any] | None = None
        first_seen_t: float | None = None
        last_good_t: float | None = None
        last_good_avail: float | None = None
        had_bad_since_good: bool = False
        series: list[tuple[float, float, float, float, QualityFlag]] = []

        while u_idx < len(u_recs) or i_idx < len(i_recs):
            t_u = float(u_recs[u_idx]["t_s"]) if u_idx < len(u_recs) else math.inf
            t_i = float(i_recs[i_idx]["t_s"]) if i_idx < len(i_recs) else math.inf
            t_now = min(t_u, t_i)
            if excl_intervals:
                crossed_u = cur_u is not None and _interval_overlaps_exclusion(
                    float(cur_u["t_s"]), t_now, excl_intervals, _SUPPORT_TOL_S
                )
                crossed_i = cur_i is not None and _interval_overlaps_exclusion(
                    float(cur_i["t_s"]), t_now, excl_intervals, _SUPPORT_TOL_S
                )
                crossed_last = last_good_t is not None and _interval_overlaps_exclusion(
                    last_good_t, t_now, excl_intervals, _SUPPORT_TOL_S
                )
                if crossed_u:
                    cur_u = None
                if crossed_i:
                    cur_i = None
                if crossed_last or crossed_u or crossed_i:
                    last_good_t = None
                    last_good_avail = None
                    had_bad_since_good = False
                    if cur_u is None and cur_i is None:
                        first_seen_t = t_now
            if first_seen_t is None:
                first_seen_t = t_now
            if t_u <= t_now + 1e-12:
                cur_u = u_recs[u_idx]
                u_idx += 1
            if t_i <= t_now + 1e-12:
                cur_i = i_recs[i_idx]
                i_idx += 1
            if cur_u is None or cur_i is None:
                # Tolerate brief startup stagger within max_gap_s; emit bad once partner is overdue
                if (t_now - first_seen_t) > branch_max_gap_s + 1e-9:
                    present = cur_u if cur_u is not None else cur_i
                    assert present is not None
                    avail_miss = max(t_now, float(present["available_at_s"]))
                    ap_miss = max(0.0, float(present["aperture_end_s"]) - float(present["aperture_start_s"]))
                    series.append((t_now, avail_miss, ap_miss, float("nan"), "bad"))
                    had_bad_since_good = True
                continue

            u_sample_t = float(cur_u["t_s"])
            i_sample_t = float(cur_i["t_s"])
            avail_t = max(
                t_now,
                float(cur_u["available_at_s"]),
                float(cur_i["available_at_s"]),
            )
            ap_u = max(0.0, float(cur_u["aperture_end_s"]) - float(cur_u["aperture_start_s"]))
            ap_i = max(0.0, float(cur_i["aperture_end_s"]) - float(cur_i["aperture_start_s"]))
            ap_s = max(ap_u, ap_i)

            # Simultaneous U+I pause exceeding branch_max_gap_s: emit causal expiry marker strictly
            # inside (last_good_t, t_now) so no window bridges the missing power support.
            if (
                last_good_t is not None
                and last_good_avail is not None
                and not had_bad_since_good
                and (t_now - last_good_t) > branch_max_gap_s + 1e-9
            ):
                for t_exp, avail_exp in _gap_expiry_sample_times(
                    last_good_t, t_now, branch_max_gap_s, last_good_avail
                ):
                    series.append((t_exp, avail_exp, 0.0, float("nan"), "bad"))
                had_bad_since_good = True

            u_fresh = abs(t_now - u_sample_t) <= u_max_gap_s + 1e-9
            i_fresh = abs(t_now - i_sample_t) <= i_max_gap_s + 1e-9
            u_ok = (
                u_fresh
                and cur_u.get("quality") == "good"
                and cur_u.get("value") is not None
                and math.isfinite(float(cur_u["value"]))
            )
            i_ok = (
                i_fresh
                and cur_i.get("quality") == "good"
                and cur_i.get("value") is not None
                and math.isfinite(float(cur_i["value"]))
            )
            if not (u_ok and i_ok):
                series.append((t_now, avail_t, ap_s, float("nan"), "bad"))
                had_bad_since_good = True
                continue

            p_w = float(sign) * float(cur_u["value"]) * float(cur_i["value"])
            if p_w < -1e-6:
                raise ValueError(
                    f"negative_dissipative_heater_power_check_polarity: "
                    f"branch={br['id']} P={p_w:.6f} W at t={t_now:.3f} s"
                )
            p_w = max(0.0, p_w)
            series.append((t_now, avail_t, ap_s, p_w, "good"))
            last_good_t = t_now
            last_good_avail = avail_t
            had_bad_since_good = False

        per_branch_series.append((str(br["id"]), branch_max_gap_s, series))

    events: list[InputEvent] = []
    bad_times: dict[str, list[float]] = {}

    if len(per_branch_series) <= 2:
        out_names = ("P_a", "P_b")
        for b_idx, (br_id, _b_gap, series) in enumerate(per_branch_series):
            out_ch = out_names[b_idx]
            bad_times[out_ch] = []
            for conv_id, (t_s, avail_t, ap_s, val, qual) in enumerate(series):
                if qual != "good":
                    bad_times[out_ch].append(t_s)
                events.append(
                    InputEvent(
                        channel=out_ch,
                        conversion_id=conv_id,
                        sample_time_s=t_s,
                        available_time_s=avail_t,
                        aperture_s=ap_s,
                        value=val,
                        unit="W",
                        quality=qual,
                        calibration_id=f"branch:{br_id}",
                        source_id=f"journal_branch:{br_id}",
                    )
                )
    else:
        # >2 branches: causally combine into P_total with right-held values, expiry, and bad propagation
        out_ch = "P_total"
        bad_times[out_ch] = []
        cursors = [0] * len(per_branch_series)
        cur_vals: list[tuple[float, float, float, float, QualityFlag] | None] = [None] * len(per_branch_series)
        conv_id = 0
        while any(cursors[i] < len(per_branch_series[i][2]) for i in range(len(per_branch_series))):
            next_t = min(
                per_branch_series[i][2][cursors[i]][0]
                for i in range(len(per_branch_series))
                if cursors[i] < len(per_branch_series[i][2])
            )
            for i in range(len(per_branch_series)):
                if (
                    excl_intervals
                    and cur_vals[i] is not None
                    and _interval_overlaps_exclusion(
                        cur_vals[i][0], next_t, excl_intervals, _SUPPORT_TOL_S
                    )
                ):
                    cur_vals[i] = None
                ser = per_branch_series[i][2]
                if cursors[i] < len(ser) and ser[cursors[i]][0] <= next_t + 1e-12:
                    cur_vals[i] = ser[cursors[i]]
                    cursors[i] += 1
            if any(v is None for v in cur_vals):
                continue
            avail_t = max(next_t, *(v[1] for v in cur_vals if v is not None))
            ap_s = max(v[2] for v in cur_vals if v is not None)
            stale_branch = any(
                v is None or abs(next_t - v[0]) > per_branch_series[i][1] + 1e-9
                for i, v in enumerate(cur_vals)
            )
            if stale_branch or any(v[4] != "good" for v in cur_vals if v is not None):
                bad_times[out_ch].append(next_t)
                val, qual = float("nan"), "bad"
            else:
                val = float(sum(v[3] for v in cur_vals if v is not None))
                qual = "good"
            events.append(
                InputEvent(
                    channel=out_ch,
                    conversion_id=conv_id,
                    sample_time_s=next_t,
                    available_time_s=avail_t,
                    aperture_s=ap_s,
                    value=val,
                    unit="W",
                    quality=qual,
                    calibration_id="branches_sum",
                    source_id="journal_branches_sum",
                )
            )
            conv_id += 1

    return events, bad_times


def _build_channel_map(
    passport: dict[str, Any],
    journal: dict[str, Any],
    *,
    channel_role_map: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Map public `journal v1` temperature channel names onto canonical OED2 channels.

    Supports both legacy literal fixture names (`Tf_hot`/`Tf_mid`/`Tf_tail`, `Tf`) and
    explicit role-mapped aliases (e.g. `cryodaq2` `T1..T6` via `channel_role_map`,
    `passport.sensor_wiring`, `passport.channel_roles`, `passport.temperatures`,
    `passport.conduction`, or `journal.channels[*].location/role`). Fails closed on
    `Tf_check` alias leakage, case-insensitive channel/role collisions, partial 3-zone
    loss, swapped zone wiring, or missing mapped channels in a non-empty journal.
    """
    quarantined = _check_passport_forbids_tf_check(
        passport,
        journal=journal,
        channel_role_map=channel_role_map,
    )
    journal_channels = journal.get("channels", {}) or {}
    jch_by_low: dict[str, str] = {}
    for ch in journal_channels:
        ch_str = str(ch)
        low = ch_str.strip().lower()
        if low in jch_by_low:
            raise ValueError(
                f"channel_case_collision_in_journal:{jch_by_low[low]!r}_vs_{ch_str!r}"
            )
        jch_by_low[low] = ch_str

    def _canonical_journal_key(raw_ch: str) -> str:
        clean = raw_ch.strip()
        return jch_by_low.get(clean.lower(), clean)

    entries, _ = _collect_declared_role_entries(
        passport,
        journal=journal,
        channel_role_map=channel_role_map,
    )

    temps = passport.get("temperatures", {}) or {}
    screens = temps.get("screens") or []
    if screens:
        scr0 = str(screens[0]).strip()
        if scr0:
            entries.append((scr0, "T_screen", "passport.temperatures.screens[0]"))

    c1_profile = _is_c1_profile(journal)
    if c1_profile and len(screens) != 1:
        raise ValueError("c1_requires_one_passport_screen")
    explicit_channels = {
        raw.strip().lower()
        for raw, role, source in entries
        if not source.startswith("passport.temperatures.") or role in _FIXTURE_ZONE_ROLES
    }

    raw_low_to_role: dict[str, tuple[str, str, str]] = {}
    role_to_raw_low: dict[str, tuple[str, str]] = {}
    explicit_required_in_journal: list[tuple[str, str, str]] = []
    tf_primary_entries: list[tuple[str, str]] = []

    for raw_ch, canon_role, src_tag in entries:
        raw_low = raw_ch.strip().lower()
        if c1_profile:
            known_role = _normalize_role_token(raw_ch)
            # A map can resolve an opaque input ID, but cannot override a
            # semantic temperature name or promote an unregistered screen label.
            if (
                (known_role in TEMPERATURE_ROLES and canon_role not in (known_role, "_TF_PRIMARY"))
                or (known_role is None and canon_role != "_NON_THERMAL" and re.match(r"t_screen_", raw_low))
                or (
                    raw_low not in explicit_channels
                    and canon_role in ACTIVE_TEMPERATURE_CHANNELS
                    and _observation_channel(raw_ch) != canon_role
                )
            ):
                raise ValueError(f"c1_temperature_role_mismatch:{raw_ch!r}:{known_role}->{canon_role}({src_tag})")
        if canon_role in ("Tf_check", "_NON_THERMAL"):
            continue
        if canon_role == "_TF_PRIMARY":
            tf_primary_entries.append((raw_ch, src_tag))
            continue
        if raw_low in quarantined:
            raise ValueError(
                f"Tf_check_forbidden_in_passport: reserved diagnostic channel {raw_ch!r} "
                f"referenced via {src_tag}"
            )
        if raw_low in raw_low_to_role:
            prev_role, _prev_ch, prev_src = raw_low_to_role[raw_low]
            if prev_role != canon_role:
                raise ValueError(
                    f"channel_role_collision:raw_channel={raw_ch!r}:roles={prev_role}({prev_src}),"
                    f"{canon_role}({src_tag})"
                )
        else:
            raw_low_to_role[raw_low] = (canon_role, raw_ch, src_tag)

        if canon_role in _UNIQUE_THERMAL_ROLES:
            if canon_role in role_to_raw_low:
                prev_low, prev_src = role_to_raw_low[canon_role]
                if prev_low != raw_low:
                    raise ValueError(
                        f"channel_role_conflict:role={canon_role}:channels="
                        f"{raw_low_to_role[prev_low][1]!r}({prev_src}),{raw_ch!r}({src_tag})"
                    )
            else:
                role_to_raw_low[canon_role] = (raw_low, src_tag)

        if canon_role in _ACTIVE_CMAP_ROLES and not src_tag.startswith("journal.channels."):
            explicit_required_in_journal.append((raw_ch, canon_role, src_tag))

    # Resolve representative `passport.temperatures.Tf` after explicit zone bindings:
    # - compatible if already bound to any fixture zone (`Tf_top`/`Tf_mid`/`Tf_bot`),
    # - collision if bound to a non-fixture role (`T2`/`T1`/`T_screen`/`T_heater`),
    # - defaults to `Tf_mid` if not yet bound (conflict if another channel owns `Tf_mid`).
    for raw_ch, src_tag in tf_primary_entries:
        raw_low = raw_ch.strip().lower()
        if raw_low in quarantined:
            raise ValueError(
                f"Tf_check_forbidden_in_passport: reserved diagnostic channel {raw_ch!r} "
                f"referenced via {src_tag}"
            )
        if raw_low in raw_low_to_role:
            prev_role, _prev_ch, prev_src = raw_low_to_role[raw_low]
            if prev_role not in _FIXTURE_ZONE_ROLES:
                raise ValueError(
                    f"channel_role_collision:raw_channel={raw_ch!r}:roles={prev_role}({prev_src}),"
                    f"Tf_mid({src_tag})"
                )
            resolved_role = prev_role
        else:
            resolved_role = "Tf_mid"
            if resolved_role in role_to_raw_low:
                prev_low, prev_src = role_to_raw_low[resolved_role]
                if prev_low != raw_low:
                    raise ValueError(
                        f"channel_role_conflict:role={resolved_role}:channels="
                        f"{raw_low_to_role[prev_low][1]!r}({prev_src}),{raw_ch!r}({src_tag})"
                    )
            raw_low_to_role[raw_low] = (resolved_role, raw_ch, src_tag)
            role_to_raw_low[resolved_role] = (raw_low, src_tag)
        explicit_required_in_journal.append((raw_ch, resolved_role, src_tag))

    # Build active cmap from explicit/declared entries
    cmap: dict[str, str] = {}
    for raw_low, (canon_role, raw_ch, _) in raw_low_to_role.items():
        if canon_role in _ACTIVE_CMAP_ROLES:
            cmap[_canonical_journal_key(raw_ch)] = canon_role

    # Legacy literal journal channel name matching (only for roles not already bound explicitly)
    mapped_roles = set(cmap.values())
    for ch in journal_channels:
        ch_str = str(ch)
        low = ch_str.strip().lower()
        if low in quarantined or low in raw_low_to_role or low in explicit_channels:
            continue
        literal_role = _observation_channel(ch_str)
        if c1_profile and literal_role in _ACTIVE_CMAP_ROLES and literal_role in mapped_roles:
            raise ValueError(f"channel_role_conflict:role={literal_role}:channel={ch_str!r}")
        if literal_role in _ACTIVE_CMAP_ROLES and literal_role not in mapped_roles:
            cmap[ch_str] = literal_role
            mapped_roles.add(literal_role)

    # Verify every explicitly role-mapped thermal channel exists in a non-empty journal
    if journal_channels:
        for raw_ch, canon_role, src_tag in explicit_required_in_journal:
            if raw_ch.strip().lower() not in jch_by_low:
                # Preserve backward compatibility for optional passport.temperatures.T1/T_screen
                # in partial unit-test journals when not coming from an explicit role map.
                if src_tag in (
                    "passport.temperatures.T1",
                    "passport.temperatures.screens[0]",
                ):
                    continue
                raise ValueError(
                    f"missing_mapped_channel_in_journal:role={canon_role}:channel={raw_ch!r}({src_tag})"
                )

    # Fail-closed 3-zone completeness: if hot or tail zone is present, all 3 zones must be mapped
    present_zones = {role for role in cmap.values() if role in _FIXTURE_ZONE_ROLES}
    if ("Tf_top" in present_zones or "Tf_bot" in present_zones) and len(present_zones) < 3:
        missing_zones = [z for z in _FIXTURE_ZONE_ROLES if z not in present_zones]
        raise ValueError(
            f"missing_fixture_zone_roles:missing={','.join(missing_zones)}:present={sorted(present_zones)}"
        )

    if c1_profile:
        def assigned_role(name: str) -> str:
            bound = raw_low_to_role.get(name.strip().lower())
            return bound[0] if bound is not None else _observation_channel(name)

        background = passport.get("background", {}) or {}
        screen_name = str(screens[0]).strip().lower()
        for term in background.get("radiation", []) or []:
            if str(term.get("screen", "")).strip().lower() != screen_name:
                raise ValueError("c1_radiation_requires_passport_screen")
        for term in background.get("conduction", []) or []:
            if assigned_role(str(term.get("warm_channel", ""))) in DIAGNOSTIC_TEMPERATURE_CHANNELS:
                raise ValueError("c1_diagnostic_temperature_reference:background.conduction.warm_channel")
        for part in passport.get("parts", []) or []:
            if assigned_role(str(part.get("temperature_channel", ""))) in DIAGNOSTIC_TEMPERATURE_CHANNELS - {"T_heater"}:
                raise ValueError("c1_diagnostic_temperature_reference:parts.temperature_channel")

    # Fail-closed passport part zone consistency & silent zone-loss guard
    cmap_by_low = {k.strip().lower(): v for k, v in cmap.items()}
    for part in passport.get("parts", []) or []:
        part_id = str(part.get("id", ""))
        pch = str(part.get("temperature_channel", "")).strip()
        if not pch:
            continue
        zone_hint = _infer_zone_from_part_id(part_id)
        if zone_hint is None:
            continue
        pch_low = pch.lower()
        if pch_low not in cmap_by_low:
            raise ValueError(
                f"unmapped_fixture_zone_channel:part={part_id!r}:expected_role={zone_hint}:channel={pch!r}"
            )
        mapped_role = cmap_by_low[pch_low]
        if mapped_role != zone_hint:
            raise ValueError(
                f"channel_role_swap_mismatch:part={part_id!r}:expected_role={zone_hint}:"
                f"mapped_role={mapped_role}:channel={pch!r}"
            )
        # A representative Tf may use a raw ID backed by the named zone part.
        explicit_channels.add(pch_low)

    if c1_profile:
        for raw_ch, src_tag in tf_primary_entries:
            raw_low = raw_ch.strip().lower()
            known_role = _normalize_role_token(raw_ch)
            if (
                (known_role in TEMPERATURE_ROLES and cmap_by_low.get(raw_low) != known_role)
                or (known_role not in TEMPERATURE_ROLES and raw_low not in explicit_channels)
            ):
                raise ValueError(f"c1_temperature_role_mismatch:{raw_ch!r}:unmapped fixture reference ({src_tag})")
        present = {role for name, role in cmap.items() if name.strip().lower() in jch_by_low}
        missing = ACTIVE_TEMPERATURE_CHANNELS - present
        if missing:
            raise ValueError(f"missing_c1_temperature_roles:{','.join(sorted(missing))}")

    return cmap


def _load_or_adapt_journal(
    journal_path: Path,
    *,
    input_format: str,
    mapping_path: Path | None,
) -> dict[str, Any]:
    _ensure_cvtl_import_paths()
    from cvtl_v2.contracts import load_journal, validate_journal

    if input_format == "journal":
        return load_journal(journal_path)
    if mapping_path is None:
        raise ValueError(f"--mapping is required when --format={input_format!r}")
    if input_format == "cryodaq-v1":
        from cvtl_v2._c1_cryodaq_v1 import adapt_cryodaq_v1_to_journal

        j = adapt_cryodaq_v1_to_journal(journal_path, mapping_path)
        validate_journal(j)
        return j
    if input_format == "tabular":
        from cvtl_v2._c1_tabular import adapt_tabular_to_journal

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "adapted-journal.json"
            j = adapt_tabular_to_journal(journal_path, mapping_path, tmp_out)
        validate_journal(j)
        return j
    if input_format == "rust":
        from tools.contact_flow.adapters import adapt_rust

        j = adapt_rust(str(journal_path), str(mapping_path))
        snap = j.get("snapshot")
        if isinstance(snap, dict) and isinstance(snap.get("software"), dict):
            snap["software"] = json.dumps(snap["software"], sort_keys=True)
        validate_journal(j)
        return j
    raise ValueError(f"Unsupported --format {input_format!r}")


def _classify_passport_part_model(part: dict[str, Any]) -> tuple[str, str]:
    """Classify a passport part's enthalpy/cp model as `copper_ofhc`, `ss304`, `null`, or `unsupported`.

    Uses quantitative agreement against NIST `copper_ofhc` and `ss304` tables on [4, 300] K so
    non-copper/non-SS304 materials (constant_cp, Al6061, G10, ceramic heaters, etc.) are never
    silently collapsed into OFHC copper mass.
    """
    model = part.get("model")
    if model is None:
        return "null", "model is null"
    if not isinstance(model, dict):
        return "unsupported", f"non-dict model {type(model).__name__}"

    kind = str(model.get("kind", "")).strip()
    if kind == "constant_cp":
        cp_val = model.get("cp_J_kg_K")
        return (
            "unsupported",
            f"constant_cp({cp_val} J/(kg*K)) does not match cryogenic NIST copper_ofhc or ss304",
        )

    if kind == "cp_table":
        t_arr = np.asarray(model.get("T_K", []), dtype=np.float64)
        cp_arr = np.asarray(model.get("cp_J_kg_K", []), dtype=np.float64)
        mask = (t_arr >= 4.0) & (t_arr <= 300.0)
        t_ov = t_arr[mask]
        cp_ov = cp_arr[mask]
        if t_ov.size < 2:
            return "unsupported", "cp_table has insufficient overlap with NIST [4, 300] K domain"
        if t_ov.size > 48:
            idx = np.linspace(0, t_ov.size - 1, 48, dtype=int)
            t_ov = t_ov[idx]
            cp_ov = cp_ov[idx]
        cu_ref = np.array([specific_heat_j_kg_k("copper_ofhc", float(t)) for t in t_ov], dtype=np.float64)
        ss_ref = np.array([specific_heat_j_kg_k("ss304", float(t)) for t in t_ov], dtype=np.float64)
        cu_rel = np.abs(cp_ov - cu_ref) / np.maximum(cu_ref, 1e-12)
        ss_rel = np.abs(cp_ov - ss_ref) / np.maximum(ss_ref, 1e-12)
        cu_max, cu_med = float(np.max(cu_rel)), float(np.median(cu_rel))
        ss_max, ss_med = float(np.max(ss_rel)), float(np.median(ss_rel))
        cu_ok = cu_max <= 0.12 and cu_med <= 0.05
        ss_ok = ss_max <= 0.12 and ss_med <= 0.05
        if cu_ok and (not ss_ok or cu_med <= ss_med):
            return "copper_ofhc", f"cp_table matches NIST copper_ofhc (med_rel={cu_med:.2%}, max_rel={cu_max:.2%})"
        if ss_ok:
            return "ss304", f"cp_table matches NIST ss304 (med_rel={ss_med:.2%}, max_rel={ss_max:.2%})"
        return (
            "unsupported",
            f"cp_table diverges from both NIST copper_ofhc (max={cu_max:.1%}) and ss304 (max={ss_max:.1%})",
        )

    if kind == "H_table":
        t_arr = np.asarray(model.get("T_K", []), dtype=np.float64)
        h_arr = np.asarray(model.get("H_J_kg", []), dtype=np.float64)
        mask = (t_arr >= 4.0) & (t_arr <= 300.0)
        t_ov = t_arr[mask]
        h_ov = h_arr[mask]
        if t_ov.size < 2:
            return "unsupported", "H_table has insufficient overlap with NIST [4, 300] K domain"
        if t_ov.size > 48:
            idx = np.linspace(0, t_ov.size - 1, 48, dtype=int)
            t_ov = t_ov[idx]
            h_ov = h_ov[idx]
        dh_tab = np.diff(h_ov)
        cu_h = np.array([specific_enthalpy_j_kg("copper_ofhc", float(t)) for t in t_ov], dtype=np.float64)
        ss_h = np.array([specific_enthalpy_j_kg("ss304", float(t)) for t in t_ov], dtype=np.float64)
        dh_cu = np.diff(cu_h)
        dh_ss = np.diff(ss_h)
        cu_rel = np.abs(dh_tab - dh_cu) / np.maximum(np.abs(dh_cu), 1e-12)
        ss_rel = np.abs(dh_tab - dh_ss) / np.maximum(np.abs(dh_ss), 1e-12)
        cu_max, cu_med = float(np.max(cu_rel)), float(np.median(cu_rel))
        ss_max, ss_med = float(np.max(ss_rel)), float(np.median(ss_rel))
        cu_ok = cu_max <= 0.12 and cu_med <= 0.05
        ss_ok = ss_max <= 0.12 and ss_med <= 0.05
        if cu_ok and (not ss_ok or cu_med <= ss_med):
            return "copper_ofhc", f"H_table matches NIST copper_ofhc (med_rel={cu_med:.2%}, max_rel={cu_max:.2%})"
        if ss_ok:
            return "ss304", f"H_table matches NIST ss304 (med_rel={ss_med:.2%}, max_rel={ss_max:.2%})"
        return (
            "unsupported",
            f"H_table diverges from both NIST copper_ofhc (max={cu_max:.1%}) and ss304 (max={ss_max:.1%})",
        )

    return "unsupported", f"unsupported model kind {kind!r}"


def _resolve_fixture_zone_attachment(temp_ch: str, mapped_ch: str | None) -> str | None:
    """Resolve a fixture passport part's temperature channel onto Node0 or (Tf_top, Tf_mid, Tf_bot).

    Explicit `mapped_ch` from `channel_map` takes precedence over raw `temp_ch`.
    Returns `"Node0"`, `"Tf_top"`, `"Tf_mid"`, `"Tf_bot"`, or `None` if unmapped.
    """
    cand_mapped = (mapped_ch or "").strip().lower()
    if cand_mapped:
        if cand_mapped in ("t_heater", "heater", "t_htr", "node0"):
            return "Node0"
        if cand_mapped in ("tf_top", "tf_hot"):
            return "Tf_top"
        if cand_mapped in ("tf_mid", "tf"):
            return "Tf_mid"
        if cand_mapped in ("tf_bot", "tf_tail"):
            return "Tf_bot"
        return None
    cand_raw = temp_ch.strip().lower()
    if cand_raw in ("t_heater", "heater", "t_htr", "node0"):
        return "Node0"
    if cand_raw in ("tf_top", "tf_hot"):
        return "Tf_top"
    if cand_raw in ("tf_mid", "tf"):
        return "Tf_mid"
    if cand_raw in ("tf_bot", "tf_tail"):
        return "Tf_bot"
    return None


def _resolve_ss304_attachment(temp_ch: str, mapped_ch: str | None) -> str | None:
    """Resolve an SS304 passport part's temperature channel onto Node0 or (Tf_top, Tf_mid, Tf_bot)."""
    return _resolve_fixture_zone_attachment(temp_ch, mapped_ch)


def _translate_passport_inventory(
    *,
    passport: dict[str, Any],
    channel_map: dict[str, str],
    provisional_prior_masses: bool,
) -> dict[str, Any]:
    """Validate and translate `passport['parts']` into OED2 fixture Cu/SS304 masses with audit trail."""
    parts = passport.get("parts", []) or []
    missing_mass_parts: list[str] = []
    missing_model_parts: list[str] = []
    unsupported_parts: list[dict[str, Any]] = []
    unmapped_cu_parts: list[dict[str, Any]] = []
    unmapped_ss304_parts: list[dict[str, Any]] = []
    part_translations: list[dict[str, Any]] = []
    warnings: list[str] = []

    cu_mass_kg = 0.0
    cu_node0_kg = 0.0
    cu_mass_by_zone: dict[str, float] = {"Tf_top": 0.0, "Tf_mid": 0.0, "Tf_bot": 0.0}
    ss304_mass_kg = 0.0
    ss304_node0_kg = 0.0
    ss304_mass_by_zone: dict[str, float] = {"Tf_top": 0.0, "Tf_mid": 0.0, "Tf_bot": 0.0}
    known_other_mass_kg = 0.0

    cmap_by_low = {k.strip().lower(): v for k, v in channel_map.items()}
    for part in parts:
        pid = str(part.get("id", "<unnamed>"))
        mass_raw = part.get("mass_kg")
        temp_ch = str(part.get("temperature_channel", ""))
        mapped_ch = channel_map.get(temp_ch)
        if mapped_ch is None and temp_ch:
            mapped_ch = cmap_by_low.get(temp_ch.strip().lower())
        mat_class, mat_detail = _classify_passport_part_model(part)
        model_obj = part.get("model")
        model_kind = str(model_obj.get("kind")) if isinstance(model_obj, dict) else None

        if mass_raw is None:
            missing_mass_parts.append(pid)
        if mat_class == "null":
            missing_model_parts.append(pid)

        mass_val = None if mass_raw is None else float(mass_raw)
        if mat_class == "copper_ofhc":
            cu_target = _resolve_fixture_zone_attachment(temp_ch, mapped_ch)
            mapped_role = f"fixture_copper:{cu_target or mapped_ch or temp_ch or 'unmapped'}"
            if mass_val is not None:
                cu_mass_kg += mass_val
                if cu_target == "Node0":
                    cu_node0_kg += mass_val
                elif cu_target in cu_mass_by_zone:
                    cu_mass_by_zone[cu_target] += mass_val
                elif mass_val > 0.0:
                    unmapped_cu_parts.append(
                        {
                            "id": pid,
                            "temperature_channel": temp_ch,
                            "mapped_channel": mapped_ch,
                            "mass_kg": mass_val,
                        }
                    )
        elif mat_class == "ss304":
            ss_target = _resolve_ss304_attachment(temp_ch, mapped_ch)
            mapped_role = f"fixture_ss304:{ss_target or mapped_ch or temp_ch or 'unmapped'}"
            if mass_val is not None:
                ss304_mass_kg += mass_val
                if ss_target == "Node0":
                    ss304_node0_kg += mass_val
                elif ss_target in ss304_mass_by_zone:
                    ss304_mass_by_zone[ss_target] += mass_val
                elif mass_val > 0.0:
                    unmapped_ss304_parts.append(
                        {
                            "id": pid,
                            "temperature_channel": temp_ch,
                            "mapped_channel": mapped_ch,
                            "mass_kg": mass_val,
                        }
                    )
        elif mat_class == "unsupported":
            mapped_role = "unsupported_material_provisional"
            unsupported_parts.append(
                {
                    "id": pid,
                    "model_kind": model_kind,
                    "temperature_channel": temp_ch,
                    "mass_kg": mass_val,
                    "detail": mat_detail,
                }
            )
            if mass_val is not None:
                known_other_mass_kg += mass_val
        else:
            mapped_role = "unconfirmed_null_model"

        part_translations.append(
            {
                "id": pid,
                "model_kind": model_kind,
                "material_class": mat_class,
                "material_detail": mat_detail,
                "mass_kg": mass_val,
                "temperature_channel": temp_ch,
                "mapped_channel": mapped_ch,
                "mapped_role": mapped_role,
            }
        )

    if (missing_mass_parts or missing_model_parts) and not provisional_prior_masses:
        raise ValueError(
            "unconfirmed_passport_masses_or_models: parts with null mass_kg="
            f"{missing_mass_parts}, null model={missing_model_parts}. "
            "Supply weighed passport masses or pass --provisional-prior-masses explicitly."
        )

    if unsupported_parts and not provisional_prior_masses:
        desc = ", ".join(
            f"{u['id']}({u['model_kind']}: {u['detail']})" for u in unsupported_parts
        )
        raise ValueError(
            f"unsupported_passport_material_model: OED2 fixture prior supports NIST copper_ofhc "
            f"and ss304 only; found unsupported part(s): {desc}. "
            "Supply NIST Cu/SS304 passport models or pass --provisional-prior-masses explicitly."
        )

    if unmapped_cu_parts and not provisional_prior_masses:
        desc = ", ".join(
            f"{u['id']}(channel={u['temperature_channel']!r}, mass_kg={u['mass_kg']:.4f})"
            for u in unmapped_cu_parts
        )
        raise ValueError(
            "unmapped_cu_temperature_channel: confirmed copper_ofhc part(s) attached to unmapped "
            f"temperature channel outside (T_heater, Tf_top/Tf_hot, Tf_mid/Tf, Tf_bot/Tf_tail): "
            f"{desc}. Map to a supported fixture channel or pass --provisional-prior-masses explicitly."
        )

    if unmapped_ss304_parts and not provisional_prior_masses:
        desc = ", ".join(
            f"{u['id']}(channel={u['temperature_channel']!r}, mass_kg={u['mass_kg']:.4f})"
            for u in unmapped_ss304_parts
        )
        raise ValueError(
            "unmapped_ss304_temperature_channel: confirmed ss304 part(s) attached to unmapped "
            f"temperature channel outside (T_heater, Tf_top/Tf_hot, Tf_mid/Tf, Tf_bot/Tf_tail): "
            f"{desc}. Map to a supported fixture channel or pass --provisional-prior-masses explicitly."
        )

    stamps: list[str] = []
    if missing_mass_parts or missing_model_parts:
        stamps.append("PROVISIONAL_UNCONFIRMED_MASSES")
    if unsupported_parts:
        stamps.append("PROVISIONAL_UNSUPPORTED_MATERIAL_MODEL")
        warnings.append(
            "Unsupported material model(s) provisionally overridden via --provisional-prior-masses: "
            + ", ".join(f"{u['id']} ({u['detail']})" for u in unsupported_parts)
        )
    if unmapped_cu_parts:
        stamps.append("PROVISIONAL_UNMAPPED_CU_CHANNEL")
        warnings.append(
            "Unmapped copper_ofhc part(s) provisionally overridden via --provisional-prior-masses: "
            + ", ".join(
                f"{u['id']} (channel={u['temperature_channel']!r}, mass_kg={u['mass_kg']:.4f})"
                for u in unmapped_cu_parts
            )
        )
    if unmapped_ss304_parts:
        stamps.append("PROVISIONAL_UNMAPPED_SS304_CHANNEL")
        warnings.append(
            "Unmapped ss304 part(s) provisionally overridden via --provisional-prior-masses: "
            + ", ".join(
                f"{u['id']} (channel={u['temperature_channel']!r}, mass_kg={u['mass_kg']:.4f})"
                for u in unmapped_ss304_parts
            )
        )
    provisional_stamp = "+".join(stamps) if stamps else None

    # Determine copper mass passed into OED2's copper fixture prior
    if cu_mass_kg > 0.0:
        m_fix_cu_kg = cu_mass_kg
    elif provisional_prior_masses:
        m_fix_cu_kg = known_other_mass_kg if known_other_mass_kg > 0.0 else 0.972
        warnings.append(
            f"No confirmed copper_ofhc parts in passport; provisionally assigning "
            f"{m_fix_cu_kg:.4f} kg to OED2 copper fixture prior."
        )
    else:
        raise ValueError(
            "no_copper_parts_in_passport: passport contains zero confirmed copper_ofhc mass "
            f"(ss304_mass_kg={ss304_mass_kg:.4f} kg). Pass --provisional-prior-masses explicitly "
            "to override."
        )

    # Flag SS304 mass discrepancy vs OED2's fixed 0.020 kg heater-sheath assumption
    if ss304_mass_kg > 0.0 and abs(ss304_mass_kg - _DEFAULT_OED2_SS304_MASS_KG) > 0.005:
        warnings.append(
            f"Passport contains {ss304_mass_kg:.4f} kg confirmed ss304 vs OED2 default "
            f"{_DEFAULT_OED2_SS304_MASS_KG:.4f} kg SS304 heater sheath; sub-10 K fixture heat "
            f"capacity may be understated by OED2's default C1 SS304 assumption."
        )

    # Flag non-C1 copper zone distribution when zone channels are mapped
    zoned_cu = cu_node0_kg + sum(cu_mass_by_zone.values())
    if cu_mass_kg > 0.0 and zoned_cu > 0.0:
        unmapped_cu = cu_mass_kg - zoned_cu
        if unmapped_cu > 1e-6:
            warnings.append(
                f"{unmapped_cu:.4f} kg of copper_ofhc sits on non-C1 temperature channel(s) "
                "outside (T_heater, Tf_top, Tf_mid, Tf_bot)."
            )
        for z_ch, nom_frac in _C1_NOMINAL_CU_ZONE_FRACS.items():
            actual_frac = (
                (cu_node0_kg + cu_mass_by_zone[z_ch]) / cu_mass_kg
                if z_ch == "Tf_top"
                else cu_mass_by_zone[z_ch] / cu_mass_kg
            )
            if abs(actual_frac - nom_frac) > 0.12:
                warnings.append(
                    f"Non-C1 copper zone fraction on {z_ch}: passport={actual_frac:.3f} vs "
                    f"OED2 C1 default={nom_frac:.3f}."
                )

    return {
        "provisional_stamp": provisional_stamp,
        "fixture_mass_cu_kg": float(m_fix_cu_kg),
        "confirmed_cu_mass_kg": float(cu_mass_kg),
        "cu_node0_kg": float(cu_node0_kg),
        "cu_mass_by_zone": {k: float(v) for k, v in cu_mass_by_zone.items()},
        "unmapped_cu_parts": unmapped_cu_parts,
        "fixture_mass_ss304_kg": float(ss304_mass_kg),
        "ss304_node0_kg": float(ss304_node0_kg),
        "ss304_mass_by_zone": {k: float(v) for k, v in ss304_mass_by_zone.items()},
        "unmapped_ss304_parts": unmapped_ss304_parts,
        "default_oed2_ss304_kg": _DEFAULT_OED2_SS304_MASS_KG,
        "missing_mass_parts": missing_mass_parts,
        "missing_model_parts": missing_model_parts,
        "unsupported_material_parts": unsupported_parts,
        "parts": part_translations,
        "warnings": warnings,
    }


def _evaluate_contact_flow_exact_window(
    *,
    cf_indexed_journal: dict[str, Any],
    cf_passport: dict[str, Any],
    a_s: float,
    b_s: float,
) -> dict[str, Any]:
    """Evaluate `tools.contact_flow.analyze` directly on the exact OED2 window `[a_s, b_s]`."""
    from tools.contact_flow.analyze import NotDetermined, evaluate, prepare

    a = float(a_s)
    b = float(b_s)
    length_s = b - a
    if length_s <= 0.0:
        return {
            "window_id": f"exact:{a:.3f}-{b:.3f}",
            "a_s": a,
            "b_s": b,
            "L_s": length_s,
            "status": "not_determined",
            "reasons": ["nonpositive_window_length"],
            "measurable_combination_W": None,
            "qc_W": None,
        }

    base, weights, reasons, _available = prepare(cf_indexed_journal, cf_passport, a, b, math.inf)
    measurement_ok = not reasons
    u_pars = (cf_passport.get("uncertainty") or {}).get("parameters", []) or []
    d = len(u_pars)
    bg_known = cf_passport["background"]["status"] == "known"
    field_ok = cf_passport["field_correction"]["status"] in ("validated", "test_only")
    owner_ok = (
        cf_indexed_journal["origin"]["kind"] == "test_only"
        or cf_passport["status"] == "owner_accepted"
    )
    unc_ok = (cf_passport.get("uncertainty") or {}).get("kind") != "unknown"

    all_reasons = list(reasons)
    if not bg_known:
        all_reasons.append("unknown_object_background")
    if not field_ok:
        all_reasons.append("unknown_transient_field_correction")
    if not owner_ok:
        all_reasons.append("assembly_passport_not_owner_accepted")
    if not unc_ok:
        all_reasons.append("unknown_uncertainty_model")

    meas_comb: float | None = None
    qc_w: float | None = None
    status = "not_determined"
    if measurement_ok:
        try:
            nominal = evaluate(base, weights, cf_passport, length_s, np.zeros((1, d)))[0]
            eh, eb, dh, _dur = nominal
            if field_ok:
                meas_comb = float((eh - dh) / length_s)
            if not all_reasons:
                qc_w = float((eh + eb - dh) / length_s)
                status = "conditional_estimate"
        except (NotDetermined, FloatingPointError, ValueError) as exc:
            all_reasons.append(str(exc))
            meas_comb = None
            qc_w = None
            status = "not_determined"

    return {
        "window_id": f"exact:{a:.3f}-{b:.3f}",
        "a_s": a,
        "b_s": b,
        "L_s": length_s,
        "status": status,
        "reasons": all_reasons,
        "measurable_combination_W": meas_comb,
        "qc_W": qc_w,
    }


def _match_exact_cf_row(
    cf_rows: list[dict[str, Any]],
    a_s: float,
    b_s: float,
    *,
    tol_s: float = 1e-6,
) -> dict[str, Any] | None:
    """Return a `contact_flow` grid row ONLY when both endpoints `[a_s, b_s]` match within `tol_s`."""
    for cr in cf_rows:
        if abs(float(cr["a_s"]) - a_s) <= tol_s and abs(float(cr["b_s"]) - b_s) <= tol_s:
            return cr
    return None


def _audit_channel_gaps_and_bads(
    journal: dict[str, Any],
    passport: dict[str, Any],
    filtered_records: list[dict[str, Any]],
    channel_map: dict[str, str],
    power_bad_times: dict[str, list[float]],
) -> tuple[list[tuple[str, float, float]], list[tuple[str, float]]]:
    """Identify inter-sample gaps > `max_gap_s` and `bad` timestamps on mapped temp & sense channels."""
    channels_meta = journal["channels"]
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for rec in filtered_records:
        by_ch.setdefault(rec["channel"], []).append(rec)

    gaps: list[tuple[str, float, float]] = []
    bads: list[tuple[str, float]] = []
    checked_channels: list[str] = [
        orig_ch
        for orig_ch, canon_ch in channel_map.items()
        if canon_ch in ("T2", "Tf_top", "Tf_mid", "Tf_bot", "T_screen")
    ]
    for br in passport.get("branches", []) or []:
        for sense_ch in (str(br["voltage_channel"]), str(br["current_channel"])):
            if sense_ch not in checked_channels and sense_ch in channels_meta:
                checked_channels.append(sense_ch)

    for orig_ch in checked_channels:
        recs = sorted(by_ch.get(orig_ch, []), key=lambda r: float(r["t_s"]))
        max_gap = float(channels_meta[orig_ch]["max_gap_s"])
        prev_good_t: float | None = None
        for rec in recs:
            t_s = float(rec["t_s"])
            if rec.get("quality") != "good" or rec.get("value") is None:
                bads.append((orig_ch, t_s))
                continue
            if prev_good_t is not None and (t_s - prev_good_t) > max_gap + 1e-9:
                gaps.append((orig_ch, prev_good_t, t_s))
            prev_good_t = t_s

    for p_ch, ts in power_bad_times.items():
        for t_s in ts:
            bads.append((p_ch, float(t_s)))
    return gaps, bads


def _collect_consumed_thermal_channels(
    journal: dict[str, Any],
    passport: dict[str, Any],
    channel_map: dict[str, str],
    *,
    quarantined_channels: set[str] | frozenset[str] = frozenset({"tf_check"}),
) -> set[str]:
    """Return every journal thermal channel consumed by replay/inference (excluding quarantined checks)."""
    qset = {str(ch).strip().lower() for ch in quarantined_channels} | {"tf_check"}
    consumed: set[str] = set()
    channels_meta = journal.get("channels", {}) or {}

    for orig_ch in channel_map:
        consumed.add(str(orig_ch))

    temps = passport.get("temperatures", {}) or {}
    for role in ("T2", "Tf", "T1"):
        ch = temps.get(role)
        if isinstance(ch, str) and ch:
            consumed.add(ch)
    for scr in temps.get("screens", []) or []:
        if isinstance(scr, str) and scr:
            consumed.add(scr)

    for part in passport.get("parts", []) or []:
        ch = part.get("temperature_channel")
        if isinstance(ch, str) and ch:
            consumed.add(ch)

    bg = passport.get("background", {}) or {}
    for term in bg.get("radiation", []) or []:
        ch = term.get("screen")
        if isinstance(ch, str) and ch:
            consumed.add(ch)
    for term in bg.get("conduction", []) or []:
        ch = term.get("warm_channel")
        if isinstance(ch, str) and ch:
            consumed.add(ch)

    for ch in channels_meta:
        if _observation_channel(str(ch)) == "T_heater":
            consumed.add(str(ch))

    return {ch for ch in consumed if ch.strip().lower() not in qset}


def validate_consumed_thermal_and_sense_channels(
    journal: dict[str, Any],
    passport: dict[str, Any],
    channel_map: dict[str, str],
    filtered_records: Sequence[dict[str, Any]],
    *,
    quarantined_channels: set[str] | frozenset[str] = frozenset({"tf_check"}),
    t_min_k: float = T_MIN_ADMISSIBLE_K,
    t_max_k: float = T_MAX_ADMISSIBLE_K,
) -> dict[str, Any]:
    """Fail closed on non-Kelvin thermal channels, wrong sense units, or non-physical T.

    Must run AFTER `Tf_check` quarantine so poisoned `Tf_check` never enters validation
    or inference, while any invalid unit or non-physical `quality == "good"` temperature
    on a consumed thermal channel immediately raises `ValueError`.
    """
    qset = {str(ch).strip().lower() for ch in quarantined_channels} | {"tf_check"}
    channels_meta = journal.get("channels", {}) or {}
    consumed_thermal = _collect_consumed_thermal_channels(
        journal,
        passport,
        channel_map,
        quarantined_channels=qset,
    )

    for ch in sorted(consumed_thermal):
        if ch in channels_meta:
            unit = str(channels_meta[ch].get("unit", ""))
            if unit != "K":
                raise ValueError(
                    f"consumed_thermal_channel_non_kelvin_unit:{ch}:expected='K':got={unit!r}"
                )

    consumed_sense: set[str] = set()
    for br in passport.get("branches", []) or []:
        br_id = br.get("id", "unknown")
        u_raw = br.get("voltage_channel")
        i_raw = br.get("current_channel")
        if not isinstance(u_raw, str) or not u_raw or u_raw not in channels_meta:
            raise ValueError(f"branch_missing_voltage_channel:{br_id}:{u_raw!r}")
        if not isinstance(i_raw, str) or not i_raw or i_raw not in channels_meta:
            raise ValueError(f"branch_missing_current_channel:{br_id}:{i_raw!r}")
        u_unit = str(channels_meta[u_raw].get("unit", ""))
        if u_unit != "V":
            raise ValueError(
                f"branch_voltage_channel_wrong_unit:{u_raw}:expected='V':got={u_unit!r}"
            )
        i_unit = str(channels_meta[i_raw].get("unit", ""))
        if i_unit != "A":
            raise ValueError(
                f"branch_current_channel_wrong_unit:{i_raw}:expected='A':got={i_unit!r}"
            )
        consumed_sense.add(u_raw)
        consumed_sense.add(i_raw)

    checked_records = 0
    checked_sense_records = 0
    for rec in filtered_records:
        ch = str(rec["channel"])
        if ch.strip().lower() in qset:
            continue
        if rec.get("quality") != "good":
            continue
        if ch in consumed_thermal:
            raw_val = rec.get("value")
            t_s = float(rec["t_s"])
            if raw_val is None or isinstance(raw_val, bool):
                raise ValueError(
                    f"nonphysical_thermal_value:{ch}@{t_s:.3f}s:value={raw_val!r}:not_numeric"
                )
            try:
                val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"nonphysical_thermal_value:{ch}@{t_s:.3f}s:value={raw_val!r}:not_float"
                ) from exc
            if not math.isfinite(val):
                raise ValueError(
                    f"nonphysical_thermal_value:{ch}@{t_s:.3f}s:value={val!r}:nonfinite"
                )
            if val < t_min_k or val > t_max_k:
                raise ValueError(
                    f"nonphysical_thermal_value:{ch}@{t_s:.3f}s:value={val:.6g}K:"
                    f"admissible=[{t_min_k:.3g},{t_max_k:.3g}]K"
                )
            checked_records += 1
        elif ch in consumed_sense:
            raw_val = rec.get("value")
            t_s = float(rec["t_s"])
            if raw_val is None or isinstance(raw_val, bool):
                raise ValueError(
                    f"nonphysical_sense_value:{ch}@{t_s:.3f}s:value={raw_val!r}:not_numeric"
                )
            try:
                val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"nonphysical_sense_value:{ch}@{t_s:.3f}s:value={raw_val!r}:not_float"
                ) from exc
            if not math.isfinite(val):
                raise ValueError(
                    f"nonphysical_sense_value:{ch}@{t_s:.3f}s:value={val!r}:nonfinite"
                )
            checked_sense_records += 1

    return {
        "consumed_thermal_channels": sorted(consumed_thermal),
        "consumed_sense_channels": sorted(consumed_sense),
        "checked_good_thermal_records": checked_records,
        "checked_good_sense_records": checked_sense_records,
        "admissible_range_k": [float(t_min_k), float(t_max_k)],
    }


@dataclass(frozen=True)
class SupportVerdict:
    """Retrospective support decision for a candidate interval `[a, b]`."""

    supported: bool
    reasons: tuple[str, ...]
    segment_id: int | None


def _intersect_interval_lists(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    tol: float = _SUPPORT_TOL_S,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    i = 0
    j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo + tol:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _subtract_exclusions(
    intervals: list[tuple[float, float]],
    exclusions: Sequence[tuple[float, float]],
    tol: float = _SUPPORT_TOL_S,
) -> list[tuple[float, float]]:
    excl_clean = _validate_exclude_intervals(exclusions)
    cur = list(intervals)
    for ex_lo, ex_hi in excl_clean:
        nxt: list[tuple[float, float]] = []
        is_point = ex_hi <= ex_lo + tol
        for lo, hi in cur:
            if is_point:
                if ex_lo < lo - tol or ex_lo > hi + tol:
                    nxt.append((lo, hi))
                    continue
            elif ex_hi <= lo + tol or ex_lo >= hi - tol:
                nxt.append((lo, hi))
                continue
            if ex_lo > lo + tol:
                nxt.append((lo, min(hi, ex_lo)))
            if ex_hi < hi - tol:
                nxt.append((max(lo, ex_hi), hi))
        cur = nxt
    return cur


class JournalSupportValidator:
    """Single source of truth for required channel support, gaps, bads, and exclusions.

    Enforces strict `[t_first_good, t_last_good]` bracketing across all required thermal
    and declared electrical branch sense channels (matching `tools/contact_flow/analyze.py`),
    so missing/late electrical evidence, trailing dropouts, gaps > `max_gap_s`, `bad`
    records, and explicit `exclude_intervals` never become measured `0 W` or leak into
    retrospective MAP inference.
    """

    def __init__(
        self,
        *,
        journal: dict[str, Any],
        passport: dict[str, Any],
        channel_map: dict[str, str],
        filtered_records: Sequence[dict[str, Any]],
        exclude_intervals: Sequence[tuple[float, float]] = (),
        cooldown_end_s: float | None = None,
        strict_previous_trailing_bracket: bool = True,
        quarantined_channels: set[str] | frozenset[str] = frozenset({"tf_check"}),
    ) -> None:
        self._exclude_intervals = _validate_exclude_intervals(exclude_intervals)
        self._cooldown_end_s = None if cooldown_end_s is None else float(cooldown_end_s)
        self._strict_prev_tail = bool(strict_previous_trailing_bracket)
        qset = {str(ch).strip().lower() for ch in quarantined_channels} | {"tf_check"}

        channels_meta = journal.get("channels", {}) or {}
        by_ch: dict[str, list[dict[str, Any]]] = {}
        for rec in filtered_records:
            ch = str(rec["channel"])
            if ch.strip().lower() in qset:
                continue
            by_ch.setdefault(ch, []).append(rec)
        for recs_ch in by_ch.values():
            recs_ch.sort(key=lambda r: float(r["t_s"]))

        required_channels: list[str] = []
        seen_req: set[str] = set()

        def _add_req(ch_name: str) -> None:
            if ch_name not in seen_req and ch_name.strip().lower() not in qset:
                seen_req.add(ch_name)
                required_channels.append(ch_name)

        for orig_ch, canon_ch in channel_map.items():
            if canon_ch in ("T2", "Tf_top", "Tf_mid", "Tf_bot", "T_screen"):
                _add_req(orig_ch)

        temps = passport.get("temperatures", {}) or {}
        for role in ("T2", "Tf"):
            ch = temps.get(role)
            if isinstance(ch, str) and ch:
                _add_req(ch)

        sense_channels = [
            str(br[key]) for br in (passport.get("branches", []) or [])
            for key in ("voltage_channel", "current_channel")
        ]
        for sense_ch in sense_channels:
            _add_req(sense_ch)
        top_channels = [name for name, role in channel_map.items() if role == "Tf_top" and name in seen_req]
        self._cartridge_channels = (
            (*top_channels, *sense_channels)
            if len(top_channels) == 1 and sense_channels and all(ch in seen_req for ch in sense_channels)
            else ()
        )

        self._required_channels: tuple[str, ...] = tuple(required_channels)
        tracked_channels: list[str] = list(required_channels)
        for orig_ch in channel_map:
            if orig_ch not in seen_req and orig_ch.strip().lower() not in qset:
                tracked_channels.append(orig_ch)

        self._channel_segments: dict[str, list[tuple[float, float]]] = {}
        self._channel_gaps: dict[str, list[tuple[float, float]]] = {}
        self._channel_bads: dict[str, list[float]] = {}
        self._channel_first_good: dict[str, float | None] = {}

        for ch in tracked_channels:
            meta = channels_meta.get(ch)
            if meta is None:
                self._channel_segments[ch] = []
                self._channel_gaps[ch] = []
                self._channel_bads[ch] = []
                self._channel_first_good[ch] = None
                continue

            max_gap = float(meta["max_gap_s"])
            recon = str(meta.get("reconstruction", "linear"))
            recs = by_ch.get(ch, [])

            segs: list[tuple[float, float]] = []
            gaps_ch: list[tuple[float, float]] = []
            bads_ch: list[float] = []

            seg_start: float | None = None
            prev_good_t: float | None = None
            first_good: float | None = None
            had_trailing_bad = False

            for rec in recs:
                t_s = float(rec["t_s"])
                if self._exclude_intervals and _interval_overlaps_exclusion(
                    t_s, t_s, self._exclude_intervals, _SUPPORT_TOL_S
                ):
                    if seg_start is not None and prev_good_t is not None:
                        segs.append((seg_start, prev_good_t))
                    seg_start = None
                    prev_good_t = None
                    continue
                is_good = (
                    rec.get("quality") == "good"
                    and rec.get("value") is not None
                    and not isinstance(rec.get("value"), bool)
                    and math.isfinite(float(rec["value"]))
                )
                if not is_good:
                    bads_ch.append(t_s)
                    if seg_start is not None and prev_good_t is not None:
                        segs.append((seg_start, prev_good_t))
                    seg_start = None
                    prev_good_t = None
                    had_trailing_bad = True
                    continue

                had_trailing_bad = False
                if first_good is None:
                    first_good = t_s
                if prev_good_t is None:
                    seg_start = t_s
                    prev_good_t = t_s
                else:
                    crossed_excl = bool(
                        self._exclude_intervals
                        and _interval_overlaps_exclusion(
                            prev_good_t, t_s, self._exclude_intervals, _SUPPORT_TOL_S
                        )
                    )
                    if crossed_excl or (t_s - prev_good_t) > max_gap + _SUPPORT_TOL_S:
                        if not crossed_excl:
                            gaps_ch.append((prev_good_t, t_s))
                        assert seg_start is not None
                        segs.append((seg_start, prev_good_t))
                        seg_start = t_s
                    prev_good_t = t_s

            if seg_start is not None and prev_good_t is not None:
                seg_end = prev_good_t
                if recon == "previous" and not self._strict_prev_tail and not had_trailing_bad:
                    seg_end = prev_good_t + max_gap
                    if self._cooldown_end_s is not None:
                        seg_end = min(seg_end, self._cooldown_end_s)
                segs.append((seg_start, seg_end))

            if self._cooldown_end_s is not None:
                clipped: list[tuple[float, float]] = []
                for lo, hi in segs:
                    if lo <= self._cooldown_end_s + _SUPPORT_TOL_S:
                        clipped.append((lo, min(hi, self._cooldown_end_s)))
                segs = clipped

            segs = _subtract_exclusions(segs, self._exclude_intervals)
            self._channel_segments[ch] = segs
            self._channel_gaps[ch] = gaps_ch
            self._channel_bads[ch] = bads_ch
            self._channel_first_good[ch] = first_good

        self._supported_segments = self._intersect_channel_support(self._required_channels)

    def _intersect_channel_support(self, channels: Sequence[str]) -> tuple[tuple[float, float], ...]:
        if not channels:
            return ()
        segments = list(self._channel_segments[channels[0]])
        for channel in channels[1:]:
            segments = _intersect_interval_lists(segments, self._channel_segments[channel])
        return tuple(_subtract_exclusions(segments, self._exclude_intervals))

    def cartridge_segments(self) -> tuple[tuple[float, float], ...]:
        """Recorded top-fixture temperature and power sense support for Node 0."""
        return self._intersect_channel_support(self._cartridge_channels)

    @property
    def required_channels(self) -> tuple[str, ...]:
        return self._required_channels

    @property
    def exclude_intervals(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._exclude_intervals)

    @property
    def strict_previous_trailing_bracket(self) -> bool:
        return self._strict_prev_tail

    def supported_segments(self) -> tuple[tuple[float, float], ...]:
        return self._supported_segments

    def channel_segment_containing(
        self, orig_ch: str, a: float, b: float
    ) -> tuple[float, float] | None:
        """Return the continuous valid segment `(lo, hi)` of `orig_ch` containing `[a, b]`."""
        a_f = float(a)
        b_f = float(b)
        for lo, hi in self._channel_segments.get(orig_ch, ()):
            if lo - _SUPPORT_TOL_S <= a_f and b_f <= hi + _SUPPORT_TOL_S:
                return (lo, hi)
        return None

    def check_window(self, a: float, b: float) -> SupportVerdict:
        """Return exact support verdict and reasons for candidate interval `[a, b]`."""
        a_f = float(a)
        b_f = float(b)
        reasons: list[str] = []

        if b_f <= a_f + _SUPPORT_TOL_S:
            return SupportVerdict(False, ("nonpositive_window_duration",), None)

        if self._cooldown_end_s is not None and b_f > self._cooldown_end_s + _SUPPORT_TOL_S:
            reasons.append(f"exceeds_cooldown_end:{self._cooldown_end_s:.1f}")

        for ex_lo, ex_hi in self._exclude_intervals:
            if _interval_overlaps_exclusion(a_f, b_f, ((ex_lo, ex_hi),), _SUPPORT_TOL_S):
                reasons.append(f"excluded_interval:[{ex_lo:.3f},{ex_hi:.3f}]")

        for ch in self._required_channels:
            segs = self._channel_segments.get(ch, [])
            first_g = self._channel_first_good.get(ch)
            if first_g is None or not segs:
                reasons.append(f"missing_channel_support:{ch}")
                continue
            if a_f < first_g - _SUPPORT_TOL_S:
                reasons.append(f"before_first_good:{ch}@{first_g:.1f}")
            for g_a, g_b in self._channel_gaps.get(ch, []):
                if g_a < b_f - _SUPPORT_TOL_S and g_b > a_f + _SUPPORT_TOL_S:
                    reasons.append(f"gap:{ch}[{g_a:.1f},{g_b:.1f}]")
            for b_t in self._channel_bads.get(ch, []):
                if a_f - _SUPPORT_TOL_S <= b_t <= b_f + _SUPPORT_TOL_S:
                    reasons.append(f"bad:{ch}@{b_t:.1f}")
            covered_ch = any(
                lo - _SUPPORT_TOL_S <= a_f and b_f <= hi + _SUPPORT_TOL_S for lo, hi in segs
            )
            if not covered_ch and not any(
                r.startswith((f"before_first_good:{ch}", f"gap:{ch}", f"bad:{ch}")) for r in reasons
            ):
                reasons.append(f"unsupported_interval:{ch}")

        seg_id: int | None = None
        for idx, (s_lo, s_hi) in enumerate(self._supported_segments):
            if s_lo - _SUPPORT_TOL_S <= a_f and b_f <= s_hi + _SUPPORT_TOL_S:
                seg_id = idx
                break

        if seg_id is None and not reasons:
            reasons.append("outside_supported_segments")

        return SupportVerdict(
            supported=(len(reasons) == 0 and seg_id is not None),
            reasons=tuple(reasons),
            segment_id=seg_id if not reasons else None,
        )


def _declared_power_channels_for_passport(passport: dict[str, Any]) -> tuple[str, ...]:
    branches = passport.get("branches", []) or []
    n_br = len(branches)
    if n_br == 0:
        return ()
    if n_br == 1:
        return ("power_a",)
    if n_br == 2:
        return ("power_a", "power_b")
    return ("power_total",)


def _rebuild_retrospective_from_supported_segments(
    *,
    validator: JournalSupportValidator,
    temp_events: Sequence[InputEvent],
    power_events: Sequence[InputEvent],
    config: PlantConfig,
    noise: NoiseModelConfig,
    prior: PriorSpec,
    target_window_s: float,
    declared_power_channels: Sequence[str],
    power_max_gap_s: float,
    power_max_gap_by_channel: Mapping[str, float] | None = None,
) -> tuple[list[WindowSummary], list[WindowSummary], list[float]]:
    """Rebuild clean segmented windows strictly inside each validated supported segment.

    Returns:
        (retro_sealed_windows, retro_all_windows_with_segment_tails, retro_t2_samples_k)
    """
    segments = validator.supported_segments()
    if not segments:
        return [], [], []

    good_temps = [ev for ev in temp_events if ev.quality == "good" and math.isfinite(ev.value)]
    good_powers = [ev for ev in power_events if ev.quality == "good" and math.isfinite(ev.value)]
    bad_powers_by_ch: dict[str, list[float]] = {}
    for ev in power_events:
        if ev.quality != "good" or not math.isfinite(ev.value):
            bad_powers_by_ch.setdefault(str(ev.channel), []).append(float(ev.sample_time_s))
    good_temps.sort(key=lambda e: (float(e.sample_time_s), str(e.channel), int(e.conversion_id)))
    good_powers.sort(key=lambda e: (float(e.sample_time_s), str(e.channel), int(e.conversion_id)))

    temps_by_series: dict[tuple[str, str], list[InputEvent]] = {}
    for ev in good_temps:
        temps_by_series.setdefault((str(ev.channel), str(ev.calibration_id)), []).append(ev)

    powers_by_ch: dict[str, list[InputEvent]] = {}
    for ev in good_powers:
        powers_by_ch.setdefault(str(ev.channel), []).append(ev)

    gap_by_canon: dict[str, float] = {
        _normalize_channel(ch): float(g)
        for ch, g in (power_max_gap_by_channel or {}).items()
    }

    retro_sealed: list[WindowSummary] = []
    retro_all: list[WindowSummary] = []
    retro_t2_vals: list[float] = []
    win_counter = 0

    for seg_id, (seg_a, seg_b) in enumerate(segments):
        wb = _CausalWindowBuilder(
            config,
            noise,
            prior.t_grid_k,
            declared_power_channels=declared_power_channels,
            exclude_intervals=validator.exclude_intervals,
            power_max_gap_s=power_max_gap_s,
            power_max_gap_by_channel=power_max_gap_by_channel,
        )

        seg_events: list[InputEvent] = []
        for (canon_ch, cal_id), evs in temps_by_series.items():
            is_t2 = _normalize_channel(canon_ch) == "t2"
            has_at_start = False
            has_at_end = False
            last_before_t: InputEvent | None = None
            first_after_t: InputEvent | None = None
            for ev in evs:
                t_s = float(ev.sample_time_s)
                if t_s < seg_a - _SUPPORT_TOL_S:
                    last_before_t = ev
                elif t_s <= seg_b + _SUPPORT_TOL_S:
                    if abs(t_s - seg_a) <= _SUPPORT_TOL_S:
                        has_at_start = True
                    if abs(t_s - seg_b) <= _SUPPORT_TOL_S:
                        has_at_end = True
                    seg_events.append(ev)
                    if is_t2:
                        retro_t2_vals.append(float(ev.value))
                elif first_after_t is None:
                    first_after_t = ev

            if not is_t2:
                orig_ch = cal_id.removeprefix("journal:")
                ch_seg = validator.channel_segment_containing(orig_ch, seg_a, seg_b)
                if ch_seg is not None:
                    ch_lo, ch_hi = ch_seg
                    if not has_at_start and last_before_t is not None:
                        t_lb = float(last_before_t.sample_time_s)
                        if t_lb >= ch_lo - _SUPPORT_TOL_S and not _interval_overlaps_exclusion(
                            t_lb, seg_a, validator.exclude_intervals, _SUPPORT_TOL_S
                        ):
                            seg_events.append(last_before_t)
                    if not has_at_end and first_after_t is not None:
                        t_fa = float(first_after_t.sample_time_s)
                        if t_fa <= ch_hi + _SUPPORT_TOL_S and not _interval_overlaps_exclusion(
                            seg_b, t_fa, validator.exclude_intervals, _SUPPORT_TOL_S
                        ):
                            seg_events.append(first_after_t)

        for p_ch, evs in powers_by_ch.items():
            has_at_start = False
            last_before: InputEvent | None = None
            for ev in evs:
                t_s = float(ev.sample_time_s)
                if t_s < seg_a - _SUPPORT_TOL_S:
                    last_before = ev
                elif t_s <= seg_b + _SUPPORT_TOL_S:
                    if abs(t_s - seg_a) <= _SUPPORT_TOL_S:
                        has_at_start = True
                    seg_events.append(ev)
            ch_gap = gap_by_canon.get(_normalize_channel(p_ch), power_max_gap_s)
            if not has_at_start and last_before is not None:
                t_lb = float(last_before.sample_time_s)
                has_bad_between = any(
                    t_lb - _SUPPORT_TOL_S <= tb <= seg_a + _SUPPORT_TOL_S
                    for tb in bad_powers_by_ch.get(p_ch, ())
                )
                if (
                    (seg_a - t_lb) <= ch_gap + _SUPPORT_TOL_S
                    and not has_bad_between
                    and not _interval_overlaps_exclusion(
                        t_lb, seg_a, validator.exclude_intervals, _SUPPORT_TOL_S
                    )
                ):
                    seg_events.append(last_before)

        seg_events.sort(
            key=lambda e: (float(e.sample_time_s), str(e.channel), int(e.conversion_id))
        )
        for ev in seg_events:
            wb.ingest_event(ev)

        seg_sealed_raw = wb.try_seal_windows(
            target_duration_s=float(target_window_s), flush_final=False
        )
        seg_tail_raw = wb.try_seal_windows(
            target_duration_s=float(target_window_s), flush_final=True
        )

        seg_sealed_count = 0
        for w in seg_sealed_raw:
            verdict = validator.check_window(w.t_start_s, w.t_end_s)
            if not verdict.supported:
                continue
            is_first_sealed = seg_sealed_count == 0
            w_clean = replace(
                w,
                window_idx=win_counter,
                segment_id=seg_id,
                gap_profile=None if is_first_sealed else w.gap_profile,
                gap_power_w=None if is_first_sealed else w.gap_power_w,
            )
            win_counter += 1
            seg_sealed_count += 1
            retro_sealed.append(w_clean)
            retro_all.append(w_clean)

        seg_any_count = seg_sealed_count
        for w in seg_tail_raw:
            verdict = validator.check_window(w.t_start_s, w.t_end_s)
            if not verdict.supported:
                continue
            is_first_tail = seg_any_count == 0
            w_clean = replace(
                w,
                window_idx=win_counter,
                segment_id=seg_id,
                gap_profile=None if is_first_tail else w.gap_profile,
                gap_power_w=None if is_first_tail else w.gap_power_w,
            )
            win_counter += 1
            seg_any_count += 1
            retro_all.append(w_clean)

    return retro_sealed, retro_all, retro_t2_vals


def _retrospective_cartridge_history(
    fit_windows: Sequence[WindowSummary],
    *,
    validator: JournalSupportValidator,
    temp_events: Sequence[InputEvent],
    power_events: Sequence[InputEvent],
    history_start_s: float,
    config: PlantConfig,
    noise: NoiseModelConfig,
    prior: PriorSpec,
    declared_power_channels: Sequence[str],
    power_max_gap_s: float,
    power_max_gap_by_channel: Mapping[str, float] | None,
) -> list[CartridgeWindowInput] | None:
    """Bridge rejected likelihood windows with independently supported state inputs."""
    windows = [window for window in fit_windows if window.has_fixture_sensor]
    segments = validator.cartridge_segments()
    if not windows or not segments:
        return None

    builder = _CausalWindowBuilder(
        config, noise, prior.t_grid_k,
        declared_power_channels=declared_power_channels,
        exclude_intervals=validator.exclude_intervals,
        power_max_gap_s=power_max_gap_s,
        power_max_gap_by_channel=power_max_gap_by_channel,
    )
    top_events = sorted(
        (ev for ev in temp_events if ev.channel == "Tf_top" and ev.quality == "good" and math.isfinite(ev.value)),
        key=lambda ev: ev.sample_time_s,
    )
    if not top_events:
        return None
    bad_power_times = [
        ev.sample_time_s for ev in power_events if ev.quality != "good" or not math.isfinite(ev.value)
    ]
    for ev in top_events:
        builder.ingest_event(ev)
    for ev in power_events:
        if ev.quality == "good" and math.isfinite(ev.value):
            builder.ingest_event(ev)

    top_t = [ev.sample_time_s for ev in top_events]
    top_v = [ev.value for ev in top_events]
    history: list[CartridgeWindowInput] = []
    state_segment = -1
    previous_support = None
    for window in windows:
        start, end = window.t_start_s, window.t_end_s
        support = next(((a, b) for a, b in segments if a <= start + _SUPPORT_TOL_S and end <= b + _SUPPORT_TOL_S), None)
        same_support = support is not None and support == previous_support
        begin = history[-1].t_end_s if same_support else (support[0] if support else start)
        gap = start - begin
        bridge = None
        keep_gap_profile = False
        if gap > _SUPPORT_TOL_S:
            power = builder._window_power(begin, start)
            if (
                top_t[0] <= begin and start <= top_t[-1]
                and power.covered_frac >= 1.0 - 1e-9 and power.unknown_duration_s <= _SUPPORT_TOL_S
                and not any(begin <= stamp <= start for stamp in bad_power_times)
            ):
                keep_gap_profile = (
                    same_support and bool(window.gap_profile)
                    and abs(sum(row[0] for row in window.gap_profile) - gap) <= _SUPPORT_TOL_S
                )
                if not keep_gap_profile:
                    # Reconstruct the drive on the same heater and top-temperature streams.
                    top_a, top_b = np.interp([begin, start], top_t, top_v)
                    max_step_s = 0.5 if min(top_a, top_b) < 40.0 else 2.0
                    profile, _, _ = builder._build_cartridge_profile(begin, start, max_step_s, top_a, top_b)
                    bridge = CartridgeWindowInput(begin, start, top_a, top_b, power.power_avg_w, substep_profile=profile)
            else:
                same_support = False

        if not same_support:
            state_segment += 1
            if state_segment == 0:
                first_start = bridge.t_start_s if bridge is not None else start
                first_end = bridge.t_end_s if bridge is not None else end
                lead = builder._window_power(first_start, min(first_end, first_start + config.keithley_poll_interval_s))
                if (
                    support is None or support[0] > history_start_s + _SUPPORT_TOL_S
                    or any(lo < first_start - _SUPPORT_TOL_S for lo, _ in validator.exclude_intervals)
                    or (bridge is None and gap > _SUPPORT_TOL_S)
                    or lead.covered_frac < 1.0 - 1e-9 or abs(lead.power_avg_w) > noise.power_noise_w
                ):
                    # An already powered or unobserved start has no cold-start evidence.
                    state_segment = 1
        if bridge is not None:
            history.append(replace(bridge, segment_id=state_segment))
        drive = _cartridge_window_input(window, clear_gap=not keep_gap_profile)
        history.append(replace(drive, segment_id=state_segment))
        previous_support = support

    return history


def _interp_linear_channel_with_gap(
    times: list[float],
    vals: list[float],
    t_target: float,
    max_gap_s: float,
) -> tuple[float, tuple[int, ...]] | None:
    """Interpolate and identify the samples used for that exact result."""
    if not times or t_target < times[0] - 1e-9 or t_target > times[-1] + 1e-9:
        return None
    idx = bisect_left(times, t_target)
    if idx < len(times) and abs(times[idx] - t_target) <= 1e-9:
        return float(vals[idx]), (idx,)
    if idx == 0 or idx >= len(times):
        return None
    t0, t1 = times[idx - 1], times[idx]
    dt = t1 - t0
    if dt <= 0.0 or dt > max_gap_s + 1e-9:
        return None
    frac = (t_target - t0) / dt
    return float(vals[idx - 1] + frac * (vals[idx] - vals[idx - 1])), (idx - 1, idx)


def _record_arrivals(
    records: Sequence[dict[str, Any]], record_arrival_times_s: Sequence[float] | None,
) -> dict[tuple[str, float], float]:
    # Journal v1 has no independent arrival clock. A caller can supply the recorded
    # arrivals, aligned with the validated journal rows, without changing that schema.
    if record_arrival_times_s is None:
        return {}
    if len(record_arrival_times_s) != len(records):
        raise ValueError("record_arrival_times_s must have one entry per journal record")
    arrivals = {}
    for row, arrival in zip(records, record_arrival_times_s, strict=True):
        if not _is_strict_real_number(arrival) or arrival < row["aperture_end_s"]:
            raise ValueError("record_arrival_times_s must be finite and at or after the aperture")
        arrivals[row["channel"], float(row["t_s"])] = float(arrival)
    return arrivals


def _calorimetry_digest(
    *,
    journal: dict[str, Any],
    passport: dict[str, Any],
    records: Sequence[dict[str, Any]],
    channel_names: set[str],
    arrivals: Mapping[tuple[str, float], float],
    cutoff_s: float | None,
    exclude_intervals: Sequence[tuple[float, float]],
    window_inputs: Sequence[dict[str, Any]],
    enthalpy_model: dict[str, Any],
) -> str:
    """Bind the raw projected inputs and realized inputs of the replay-side balance."""
    header = {
        "schema_version": "oed2_calorimetry_inputs_v1",
        "snapshot": journal["snapshot"],
        "origin_kind": journal["origin"]["kind"],
        "channels": {n: journal["channels"][n] for n in channel_names if n in journal["channels"]},
        "passport": passport,
        "cutoff_s": cutoff_s,
        "exclude_intervals": exclude_intervals,
        "enthalpy_model": enthalpy_model,
        "windows": window_inputs,
    }

    def line(value: Any) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"

    digest = hashlib.sha256(line(header))
    for row in sorted(records, key=lambda row: (row["channel"], float(row["t_s"]))):
        digest.update(line(
            {**row, "arrived_at_s": arrivals.get((row["channel"], float(row["t_s"])))},
        ))
    return digest.hexdigest()


def _render_shadow_markdown(summary: dict[str, Any]) -> str:
    """Render concise researcher shadow-mode Markdown report."""
    lines: list[str] = [
        f"# OED2 Shadow-Mode Replay Report — `{summary['run_id']}`",
        "",
    ]
    if summary.get("provisional_stamp"):
        lines.append(
            f"> **WARNING: `{summary['provisional_stamp']}`** — Passport had unconfirmed "
            "`mass_kg: null`, `model: null`, or unsupported non-Cu/non-SS304 material model(s); "
            "run used explicit provisional prior override."
        )
        lines.append("")

    lines.extend(
        [
            f"- **Assembly ID:** `{summary['assembly_id']}`",
            f"- **Origin Kind:** `{summary['origin_kind']}` | **Passport Status:** `{summary['passport_status']}`",
            f"- **Background Status:** `{summary['background_status']}` | **Field Correction:** `{summary['field_correction_status']}`",
            f"- **Q2 / q_c Qualification:** `{summary['q2_qualification']}` / `{summary['qc_qualification']}`",
            f"- **Unvalidated Aperture:** `{summary['unvalidated_aperture']}`",
            f"- **Calorimetry Inputs SHA-256:** `{summary['calorimetry_inputs_digest']}`",
            f"- **Calorimetry Arrival Basis:** `{summary['calorimetry_arrival_basis']}`",
            f"- **Hardware Enabled:** `False` | **OFF A/B Status:** `{summary['off_ab_status']}`",
            "",
            "## 1. Anti-Leakage, Holdout Isolation & Real Denominators",
            f"- Quarantined `Tf_check` records (dropped BEFORE `ObservationLedger`): **{summary['quarantined_tf_check_records']}**",
            f"- Excluded post-cooldown records (`cooldown_end_s={summary['cooldown_end_s']}`): **{summary['excluded_cooldown_records']}**",
            f"- Excluded holdout-interval records (`intervals={summary['exclude_intervals']}`): **{summary['excluded_interval_records']}**",
            f"- Ledger unique conversions ingested: **{summary['ledger_unique_conversions']}** (bad rejected: {summary['ledger_rejected_bad']})",
            f"- OED2 windows sealed: **{summary['windows_sealed']}** (clean: {summary['windows_clean']}, spanning gap/bad: {summary['windows_spanning_gap_or_bad']})",
            f"- `T1` regime summary: `{summary['t1_summary']}`",
            f"- `P_vac` summary: `{summary['p_vac_summary']}`",
            "",
            "## 2. Online vs Retrospective Posterior Summary",
            f"- **Online `NIS chi2`:** `{summary['online']['nis_chi2']:.3f}` | **Miscalibration Flag:** `{summary['online']['miscalibration_flag']}`",
            f"- **Online Gauge-Invariant `N` (latest):** `{summary['online']['net_latest_mean_w']:.4f} ± {summary['online']['net_latest_sd_w']:.4f} W`",
            f"- **Online `q_c` (latest, {summary['qc_qualification']}):** `{summary['online']['qc_latest_mean_w']:.4f} ± {summary['online']['qc_latest_sd_w']:.4f} W`",
            f"- **Retrospective `NIS chi2`:** `{summary['retrospective']['nis_chi2']:.3f}` | **Discrepancy SD:** `{summary['retrospective']['discrepancy_sd_w']:.4f} W`",
            "",
            "### Q2(T) Grid Estimates (Retrospective MAP + Laplace)",
            "| T2 (K) | Visited | Q2 Mean (W) | Q2 SD (W) | Qualification |",
            "|---:|:---:|---:|---:|---|",
        ]
    )
    retro = summary["retrospective"]
    for t_k, vis, qm, qs in zip(
        retro["t_grid_k"],
        retro["visited_mask"],
        retro["q2_mean_w"],
        retro["q2_sd_w"],
    ):
        lines.append(
            f"| {t_k:.1f} | {'yes' if vis else 'no'} | {qm:.4f} | {qs:.4f} | {summary['q2_qualification']} |"
        )

    asm = summary.get("prior_vs_posterior_assembly", {}) or {}
    lines.extend(
        [
            "",
            "## 3. Prior vs Posterior: Physical Assembly Parameters & Identifiability",
            "| Parameter | Prior (mean ± SD) | Posterior (mean ± SD) | Compression (σ_post/σ_prior) | Q2 Sens (W/SD) | Status |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for row in asm.get("parameters", []):
        pr = (
            f"{row['prior_mean']:.4g} ± {row['prior_sd']:.4g}"
            if row.get("prior_mean") is not None
            else "—"
        )
        po = (
            f"{row['post_mean']:.4g} ± {row['post_sd']:.4g}"
            if row.get("post_mean") is not None
            else "—"
        )
        rat = f"{row['sd_ratio']:.3f}" if row.get("sd_ratio") is not None else "—"
        sens = (
            f"{row['q2_sensitivity_w_per_sd']:.4f}"
            if row.get("q2_sensitivity_w_per_sd") is not None
            else "—"
        )
        st = "Unidentifiable/Prior-dominated" if row.get("unidentifiable") else "Data-informed"
        lines.append(f"| `{row['name']}` | {pr} | {po} | {rat} | {sens} | {st} |")

    lines.extend(
        [
            "",
            "### Schur Conditional Q2 SD Gain by Group (mW — Non-Additive!)",
            f"> {asm.get('schur_gain_non_additive_note', 'Correlated groups overlap and are NOT additive.')}",
            "",
            "| Parameter Group | Conditional Q2 SD Gain (mW) |",
            "|---|---:|",
        ]
    )
    for gname, gval in sorted(
        (asm.get("q2_conditional_sd_gain_by_group_mw") or {}).items(),
        key=lambda kv: -(float(kv[1]) if kv[1] is not None else -1.0),
    ):
        val_s = f"{float(gval):.2f}" if gval is not None else "—"
        lines.append(f"| `{gname}` | {val_s} |")

    lines.append("")
    lines.append("### Unidentifiable / Prior-Dominated Parameters")
    unident = asm.get("unidentifiable_params", [])
    if unident:
        for p in unident:
            lines.append(f"- `{p}`")
    else:
        lines.append("- None flagged.")

    inv = summary.get("inventory_translation", {}) or {}
    if inv:
        lines.extend(
            [
                "",
                "## 3b. Passport Inventory & Material Model Translation",
                f"- Confirmed copper OFHC mass: **{inv.get('confirmed_cu_mass_kg', 0.0):.4f} kg** (prior Cu mass used: `{inv.get('fixture_mass_cu_kg', 0.0):.4f} kg`)",
                f"- Confirmed SS304 mass: **{inv.get('fixture_mass_ss304_kg', 0.0):.4f} kg** (OED2 default SS304 sheath: `{inv.get('default_oed2_ss304_kg', 0.02):.4f} kg`)",
            ]
        )
        for warn in inv.get("warnings", []) or []:
            lines.append(f"- **Warning:** {warn}")
        lines.extend(
            [
                "",
                "| Part ID | Model Kind | Material Class | Mass (kg) | Passport Channel | Mapped Role |",
                "|---|---|---|---:|---|---|",
            ]
        )
        for pr in inv.get("parts", []) or []:
            ms = f"{float(pr['mass_kg']):.4f}" if pr.get("mass_kg") is not None else "null"
            lines.append(
                f"| `{pr['id']}` | `{pr.get('model_kind')}` | `{pr.get('material_class')}` | {ms} | `{pr.get('temperature_channel')}` | `{pr.get('mapped_role')}` |"
            )

    cf = summary.get("contact_flow_comparison", {}) or {}
    lines.extend(
        [
            "",
            "## 4. Side-by-Side `tools.contact_flow.analyze` Cross-Check (Exact Same-Window Only)",
            f"- Comparison status: **`{cf.get('status', 'unknown')}`** | `paired`: `{cf.get('paired')}` | `numeric_agreement_passed`: `{cf.get('numeric_agreement_passed')}` (tol: `{cf.get('agreement_tol_w')}` W) | Boundary model: `{cf.get('boundary_model', '4node_full_fixture_E_minus_dH0_minus_dH123')}` | `model_assisted_node0`: `{cf.get('model_assisted_node0')}`",
            f"- `contact_flow` fixed-grid windows: **{cf.get('total_windows', 0)}** (determined: {cf.get('determined_windows', 0)}, with measurable combination `(E_h - dH_obj)/L`: {cf.get('measurable_combination_windows', 0)})",
            f"- Exact same-window paired OED2 vs `contact_flow` windows: **{cf.get('n_exact_paired_windows', cf.get('paired_windows', 0))}** (unpaired: {cf.get('n_unpaired_windows', 0)}, unresolved: {cf.get('n_unresolved_windows', 0)})",
            f"- Median `|(q_c - B_obj)_OED2 - (E_h - dH_obj)/L_cf|` (exact resolved windows only): **{cf.get('median_abs_diff_measurable_comb_w')}** W",
            f"- Max `|(q_c - B_obj)_OED2 - (E_h - dH_obj)/L_cf|` (exact resolved windows only): **{cf.get('max_abs_diff_measurable_comb_w')}** W",
            "",
        ]
    )
    return "\n".join(lines)


class MonotonicLatestGoodTracker:
    """Track `latest_good[channel]` monotonically by `(sample_time_s, conversion_id)`.

    Rejects non-finite/None timestamps and values without crashing, enforces order-independent
    `bad`-dominance on power channels at equal `(channel, sample_time_s)`, and breaks equal-time
    ties on `good` events identically to `ObservationLedger` (ignoring duplicates with
    `conversion_id <= prev_cid`).
    """

    def __init__(self) -> None:
        self.latest_good: dict[str, float] = {}
        self.latest_sample_time_s: dict[str, float] = {}
        self.latest_key: dict[str, tuple[float, int]] = {}
        self._bad_at_sample_time: dict[str, float] = {}
        self.stale_ignored_count: int = 0
        self.invalid_ignored_count: int = 0

    def ingest_event(self, ev: Any) -> bool:
        """Process one event; returns True if `latest_good` state was updated."""
        raw_t = getattr(ev, "sample_time_s", None)
        if raw_t is None or isinstance(raw_t, bool):
            self.invalid_ignored_count += 1
            return False
        try:
            t_s = float(raw_t)
        except (TypeError, ValueError):
            self.invalid_ignored_count += 1
            return False
        if not math.isfinite(t_s):
            self.invalid_ignored_count += 1
            return False

        raw_cid = getattr(ev, "conversion_id", 0)
        if raw_cid is None or isinstance(raw_cid, bool):
            cid = 0
        else:
            try:
                cid = int(raw_cid)
            except (TypeError, ValueError):
                self.invalid_ignored_count += 1
                return False

        ch = str(ev.channel)
        prev_t, prev_cid = self.latest_key.get(ch, (-math.inf, -1))
        if math.isfinite(prev_t) and t_s < prev_t - 1e-12:
            self.stale_ignored_count += 1
            return False

        equal_t = math.isfinite(prev_t) and abs(t_s - prev_t) <= 1e-12
        val_f: float | None = None
        raw_val = getattr(ev, "value", None)
        if raw_val is not None and not isinstance(raw_val, bool):
            try:
                cand_v = float(raw_val)
            except (TypeError, ValueError):
                cand_v = float("nan")
            if math.isfinite(cand_v):
                val_f = cand_v
        quality = getattr(ev, "quality", None)
        is_good = quality == "good" and val_f is not None
        is_power = ch in ("P_a", "P_b", "P_total")

        if not is_good:
            if quality == "good" and val_f is None:
                self.invalid_ignored_count += 1
            if is_power:
                # Bad power dominates at equal (channel, sample_time_s) regardless of delivery order
                prev_bad_t = self._bad_at_sample_time.get(ch, -math.inf)
                if not math.isfinite(prev_bad_t) or t_s >= prev_bad_t - 1e-12:
                    self._bad_at_sample_time[ch] = (
                        max(t_s, prev_bad_t) if math.isfinite(prev_bad_t) else t_s
                    )
                self.latest_good.pop(ch, None)
                self.latest_sample_time_s[ch] = max(t_s, prev_t) if equal_t else t_s
                self.latest_key[ch] = (
                    self.latest_sample_time_s[ch],
                    max(prev_cid, cid) if equal_t else cid,
                )
                return True
            return False

        # Good event: reject if a bad event already poisoned this exact timestamp (for power channels)
        prev_bad_t = self._bad_at_sample_time.get(ch, -math.inf)
        if is_power and math.isfinite(prev_bad_t) and abs(t_s - prev_bad_t) <= 1e-12:
            self.stale_ignored_count += 1
            return False
        # At equal sample_time_s, match ObservationLedger tie-break and ignore duplicate cids
        if equal_t and cid <= prev_cid:
            self.stale_ignored_count += 1
            return False

        assert val_f is not None
        self.latest_good[ch] = val_f
        self.latest_sample_time_s[ch] = t_s
        self.latest_key[ch] = (t_s, cid)
        return True


def run_journal_shadow_replay_objects(
    journal: dict[str, Any],
    passport: dict[str, Any],
    output_dir: str | Path,
    *,
    cooldown_end_s: float | None = None,
    record_arrival_times_s: Sequence[float] | None = None,
    exclude_intervals: str | list[list[float]] | list[tuple[float, float]] | None = None,
    target_window_s: float = 12.0,
    provisional_prior_masses: bool = False,
    t_grid_k: Sequence[float] | None = None,
    channel_role_map: Mapping[str, str] | None = None,
    contact_flow_agreement_tol_w: float = DEFAULT_CONTACT_FLOW_AGREEMENT_TOL_W,
    input_hashes: dict[str, str] | None = None,
    cli_command: str = "",
) -> dict[str, Any]:
    """Run offline replay, optionally bounding its prefix by independent journal arrival timestamps."""
    if (
        isinstance(contact_flow_agreement_tol_w, (bool, np.bool_))
        or not isinstance(contact_flow_agreement_tol_w, (int, float, np.number))
        or not math.isfinite(float(contact_flow_agreement_tol_w))
        or float(contact_flow_agreement_tol_w) <= 0.0
    ):
        raise ValueError(
            "contact_flow_agreement_tol_w must be a strictly positive finite number, "
            f"got {contact_flow_agreement_tol_w!r}"
        )
    cf_tol_w = float(contact_flow_agreement_tol_w)
    grid_eff = None if t_grid_k is None else validate_t_grid_k(t_grid_k)
    _ensure_cvtl_import_paths()
    from tools.contact_flow.analyze import InputError as CfInputError
    from tools.contact_flow.analyze import analyze as cf_analyze

    from cvtl_v2.contracts import (
        _check_json,
        validate_journal,
        validate_pair,
        validate_passport,
    )

    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Write-once output directory already exists and is non-empty: {out}"
        )

    # 1. Canonical contract & recursive anti-leakage validation
    validate_journal(journal)
    if cooldown_end_s is not None and not _is_strict_real_number(cooldown_end_s):
        raise ValueError("cooldown_end_s must be finite")
    arrivals = _record_arrivals(journal["records"], record_arrival_times_s)
    _check_json(passport, public=True)
    canonical_passport = _project_canonical_passport_v1(passport)
    validate_passport(canonical_passport)
    validate_pair(journal, canonical_passport)
    quarantined_channels = _check_passport_forbids_tf_check(
        passport,
        journal=journal,
        channel_role_map=channel_role_map,
    )

    # 2. Validate passport part masses, material models, and temperature channels explicitly
    channel_map = _build_channel_map(
        passport,
        journal,
        channel_role_map=channel_role_map,
    )
    inventory_translation = _translate_passport_inventory(
        passport=passport,
        channel_map=channel_map,
        provisional_prior_masses=provisional_prior_masses,
    )
    provisional_stamp: str | None = inventory_translation["provisional_stamp"]
    m_fix_kg: float = float(inventory_translation["fixture_mass_cu_kg"])

    # 3. Quarantine Tf_check (literal & role-aliased) & enforce exclusions BEFORE ObservationLedger
    excl_intervals = _parse_exclude_intervals(exclude_intervals)
    quarantined_tf_check = 0
    excluded_cooldown = 0
    excluded_interval = 0
    filtered_records: list[dict[str, Any]] = []

    for rec in journal["records"]:
        ch = str(rec["channel"])
        if ch.strip().lower() in quarantined_channels:
            quarantined_tf_check += 1
            continue
        t_s = float(rec["t_s"])
        avail_s = float(rec["available_at_s"])
        arrived_s = arrivals.get((ch, t_s))
        ap_lo = min(float(rec["aperture_start_s"]), float(rec["aperture_end_s"]))
        ap_hi = max(float(rec["aperture_start_s"]), float(rec["aperture_end_s"]))
        if cooldown_end_s is not None and (
            avail_s > cooldown_end_s
            or (arrived_s is not None and arrived_s > cooldown_end_s)
        ):
            excluded_cooldown += 1
            continue
        if excl_intervals and (
            any(
                (lo - 1e-12 <= t_s <= hi + 1e-12) or (lo - 1e-12 <= avail_s <= hi + 1e-12)
                for lo, hi in excl_intervals
            )
            or _interval_overlaps_exclusion(ap_lo, ap_hi, excl_intervals, tol=1e-12)
        ):
            excluded_interval += 1
            continue
        filtered_records.append(rec)

    # 3b. Validate Kelvin units & physically admissible temperatures on EVERY consumed thermal
    #     channel (and V/A on branch sense channels) AFTER `Tf_check` quarantine & exclusions.
    thermal_validation = validate_consumed_thermal_and_sense_channels(
        journal=journal,
        passport=passport,
        channel_map=channel_map,
        filtered_records=filtered_records,
        quarantined_channels=quarantined_channels,
    )

    # 3c. Unified retrospective support validator (single source of truth for gaps/bads/endpoints/exclusions)
    validator = JournalSupportValidator(
        journal=journal,
        passport=passport,
        channel_map=channel_map,
        filtered_records=filtered_records,
        exclude_intervals=excl_intervals,
        cooldown_end_s=cooldown_end_s,
        strict_previous_trailing_bracket=True,
        quarantined_channels=quarantined_channels,
    )

    # Keep the declared and observed clocks in the digest. Online reconstruction
    # sees each retained record only once both clocks say it could have arrived.
    delivered_records = filtered_records
    if arrivals:
        delivered_records = [
            {**rec, "available_at_s": max(float(rec["available_at_s"]), arrivals[(rec["channel"], float(rec["t_s"]))])}
            for rec in filtered_records
        ]

    # 4. Passport-driven electrical power reconstruction & canonical channel mapping
    power_events, _power_bad_times = _reconstruct_branch_power_events(
        journal=journal,
        passport=passport,
        filtered_records=delivered_records,
        exclude_intervals=excl_intervals,
    )

    # T1, P_vac, and optional measured T_heater diagnostics (without mutating theta)
    t1_ch_name = str(passport["temperatures"]["T1"])
    t1_vals: list[float] = []
    pvac_vals: list[float] = []
    t_heater_good_records: list[dict[str, Any]] = []
    heater_channel = next((name for name, role in channel_map.items() if role == "T_heater"), None)
    t_heater_max_gap_s: float = _DEFAULT_POWER_MAX_GAP_S
    channels_meta = journal["channels"]

    # Record per-channel max_gap_s for temperature & power sense channels
    channel_max_gap_s: dict[str, float] = {}
    req_temp_max_gaps: list[float] = []
    for orig_ch, canon_ch in channel_map.items():
        ch_info = channels_meta.get(orig_ch)
        if ch_info is not None and ch_info.get("max_gap_s") is not None:
            mg = float(ch_info["max_gap_s"])
            channel_max_gap_s[orig_ch] = mg
            if canon_ch in ("T2", "Tf_top", "Tf_mid", "Tf_bot"):
                req_temp_max_gaps.append(mg)
    branch_max_gaps: list[float] = []
    for br in passport.get("branches", []) or []:
        br_gaps: list[float] = []
        for sense_ch in (str(br["voltage_channel"]), str(br["current_channel"])):
            ch_info = channels_meta.get(sense_ch)
            if ch_info is not None and ch_info.get("max_gap_s") is not None:
                mg = float(ch_info["max_gap_s"])
                channel_max_gap_s[sense_ch] = mg
                br_gaps.append(mg)
        branch_max_gaps.append(min(br_gaps) if br_gaps else _DEFAULT_POWER_MAX_GAP_S)
    power_max_gap_s = min(branch_max_gaps) if branch_max_gaps else _DEFAULT_POWER_MAX_GAP_S
    power_max_gap_by_channel: dict[str, float] = {}
    if len(branch_max_gaps) == 1:
        power_max_gap_by_channel["power_a"] = branch_max_gaps[0]
    elif len(branch_max_gaps) == 2:
        power_max_gap_by_channel["power_a"] = branch_max_gaps[0]
        power_max_gap_by_channel["power_b"] = branch_max_gaps[1]
    elif len(branch_max_gaps) > 2:
        power_max_gap_by_channel["power_total"] = power_max_gap_s

    # Per-channel tracking for causal pre-sealing gap-expiry markers on required temp channels
    last_good_temp: dict[str, tuple[float, float]] = {}
    had_bad_temp_since_good: dict[str, bool] = {}
    temp_events: list[InputEvent] = []
    conv_counter: dict[str, int] = {}

    for rec in sorted(filtered_records, key=lambda r: (float(r["t_s"]), str(r["channel"]))):
        orig_ch = str(rec["channel"])
        t_s = float(rec["t_s"])
        avail_s = max(t_s, float(rec["available_at_s"]), arrivals.get((orig_ch, t_s), -math.inf))
        ap_s = max(0.0, float(rec["aperture_end_s"]) - float(rec["aperture_start_s"]))
        qual: QualityFlag = "good" if rec.get("quality") == "good" else "bad"
        raw_val = rec.get("value")
        val = float(raw_val) if (qual == "good" and raw_val is not None) else float("nan")
        if orig_ch == t1_ch_name and qual == "good" and math.isfinite(val):
            t1_vals.append(val)
        if orig_ch.strip().lower() == "p_vac" and qual == "good" and math.isfinite(val):
            pvac_vals.append(val)
        canon_ch = channel_map.get(orig_ch)
        if canon_ch == "T_heater":
            ch_info = channels_meta.get(orig_ch)
            if ch_info is not None and ch_info.get("max_gap_s") is not None:
                t_heater_max_gap_s = float(ch_info["max_gap_s"])
            if qual == "good" and math.isfinite(val):
                t_heater_good_records.append(rec)

        if canon_ch is None or canon_ch == "T_heater":
            continue

        # Enforce channel-specific max_gap_s BEFORE window sealing on required temperature channels:
        # if a gap exceeds this channel's declared max_gap_s, emit a causal `bad` expiry marker
        # strictly inside (prev_good_t, t_s) so `_CausalWindowBuilder` never bridges the gap.
        ch_mg = channel_max_gap_s.get(orig_ch)
        if (
            canon_ch in ("T2", "Tf_top", "Tf_mid", "Tf_bot")
            and ch_mg is not None
            and orig_ch in last_good_temp
            and not had_bad_temp_since_good.get(orig_ch, False)
        ):
            prev_t, prev_avail = last_good_temp[orig_ch]
            if (t_s - prev_t) > ch_mg + 1e-9:
                for t_exp, avail_exp in _gap_expiry_sample_times(prev_t, t_s, ch_mg, prev_avail):
                    cid_exp = conv_counter.get(canon_ch, 0)
                    conv_counter[canon_ch] = cid_exp + 1
                    temp_events.append(
                        InputEvent(
                            channel=canon_ch,
                            conversion_id=cid_exp,
                            sample_time_s=t_exp,
                            available_time_s=avail_exp,
                            aperture_s=0.0,
                            value=float("nan"),
                            unit=str(journal["channels"][orig_ch]["unit"]),
                            quality="bad",
                            calibration_id=f"journal:{orig_ch}",
                            source_id=f"gap_expiry:{orig_ch}",
                        )
                    )
                had_bad_temp_since_good[orig_ch] = True

        cid = conv_counter.get(canon_ch, 0)
        conv_counter[canon_ch] = cid + 1
        temp_events.append(
            InputEvent(
                channel=canon_ch,
                conversion_id=cid,
                sample_time_s=t_s,
                available_time_s=avail_s,
                aperture_s=ap_s,
                value=val,
                unit=str(journal["channels"][orig_ch]["unit"]),
                quality=qual,
                calibration_id=f"journal:{orig_ch}",
                source_id=f"journal:{journal['run_id']}",
            )
        )
        if qual == "good" and math.isfinite(val):
            last_good_temp[orig_ch] = (t_s, avail_s)
            had_bad_temp_since_good[orig_ch] = False
        else:
            had_bad_temp_since_good[orig_ch] = True

    t_heater_times = [float(rec["t_s"]) for rec in t_heater_good_records]
    t_heater_vals = [float(rec["value"]) for rec in t_heater_good_records]

    # 5. Causal streaming through ObservationLedger + SequentialBayesianEstimator + retrospective_map
    bg_status = str(passport["background"]["status"])
    field_status = str(passport["field_correction"]["status"])
    origin_kind = str(journal["origin"]["kind"])
    science_inputs = set(thermal_validation["consumed_thermal_channels"] + thermal_validation["consumed_sense_channels"])
    unvalidated_aperture = bool(
        origin_kind != "test_only"
        and any(
            ch.get("aperture_model") == "effective_midpoint"
            for name, ch in journal["channels"].items()
            if name in science_inputs and channel_map.get(name) != "T_heater"
        )
    )
    q2_qual = "prior_conditional_only" if bg_status == "unknown" else "conditional_on_passport_background"
    qc_qual = "prior_conditional_only" if bg_status == "unknown" else "conditional_on_passport_background"

    bg_prior_mean = (
        float(passport["background"]["constant_W"])
        if bg_status == "known" and passport["background"].get("constant_W") is not None
        else AssemblyPriorSpec().background_b0_w_mean
    )
    ap_spec = AssemblyPriorSpec(
        origin=f"shadow_passport:{passport['assembly_id']}",
        fixture_mass_cu_kg_mean=m_fix_kg,
        background_b0_w_mean=bg_prior_mean,
    )
    config = PlantConfig(
        nominal_fixture_mass_cu_kg=m_fix_kg,
        assembly_prior=ap_spec,
    )
    prior = build_default_prior(t_grid_k=grid_eff, assembly_prior=ap_spec)
    default_noise_cfg = NoiseModelConfig()
    # Forward tighter journal max_gap_s into NoiseModelConfig (using max across required temp
    # channels so a tighter channel never falsely breaks a looser channel's cadence, while every
    # tighter channel is also gated pre-sealing via causal gap-expiry events above).
    effective_temp_max_gap_s = (
        min(float(default_noise_cfg.max_gap_s), max(req_temp_max_gaps))
        if req_temp_max_gaps
        else float(default_noise_cfg.max_gap_s)
    )
    inv_ss_node0_kg = float(inventory_translation["ss304_node0_kg"])
    inv_ss_zones = {
        z: float(inventory_translation["ss304_mass_by_zone"].get(z, 0.0))
        for z in ("Tf_top", "Tf_mid", "Tf_bot")
    }
    has_confirmed_mapped_ss304 = (inv_ss_node0_kg > 0.0) or (sum(inv_ss_zones.values()) > 0.0)
    if provisional_stamp is None or has_confirmed_mapped_ss304:
        ss304_node0_cfg_kg = inv_ss_node0_kg
        ss304_zone_cfg = inv_ss_zones
    else:
        ss304_node0_cfg_kg = float(default_noise_cfg.ss304_fixture_kg)
        ss304_zone_cfg = {"Tf_top": 0.0, "Tf_mid": 0.0, "Tf_bot": 0.0}

    inv_cu_node0_kg = float(inventory_translation["cu_node0_kg"])
    inv_cu_zones = {
        z: float(inventory_translation["cu_mass_by_zone"].get(z, 0.0))
        for z in ("Tf_top", "Tf_mid", "Tf_bot")
    }
    inv_confirmed_cu_kg = float(inventory_translation["confirmed_cu_mass_kg"])
    inv_mapped_cu_tot = inv_cu_node0_kg + sum(inv_cu_zones.values())
    has_complete_mapped_cu = (
        inv_confirmed_cu_kg > 0.0
        and inv_mapped_cu_tot > 0.0
        and not inventory_translation["unmapped_cu_parts"]
        and abs(inv_mapped_cu_tot - inv_confirmed_cu_kg) <= 1e-9
    )
    if has_complete_mapped_cu:
        cu_node0_cfg_kg: float | None = inv_cu_node0_kg
        cu_tf_top_cfg_kg: float | None = inv_cu_zones["Tf_top"]
        cu_tf_mid_cfg_kg: float | None = inv_cu_zones["Tf_mid"]
        cu_tf_bot_cfg_kg: float | None = inv_cu_zones["Tf_bot"]
    else:
        cu_node0_cfg_kg = None
        cu_tf_top_cfg_kg = None
        cu_tf_mid_cfg_kg = None
        cu_tf_bot_cfg_kg = None

    # `_reconstruct_branch_power_events` requires both U and I sense channels to use
    # `reconstruction == "previous"`, so the estimator MUST integrate right-held ZOH power
    # to match `journal v1` and `tools/contact_flow/analyze.py`.
    noise = NoiseModelConfig(
        target_window_span_k=config.target_resolution_k,
        max_gap_s=effective_temp_max_gap_s,
        ss304_fixture_kg=ss304_node0_cfg_kg,
        ss304_tf_top_kg=ss304_zone_cfg["Tf_top"],
        ss304_tf_mid_kg=ss304_zone_cfg["Tf_mid"],
        ss304_tf_bot_kg=ss304_zone_cfg["Tf_bot"],
        cu_node0_kg=cu_node0_cfg_kg,
        cu_tf_top_kg=cu_tf_top_cfg_kg,
        cu_tf_mid_kg=cu_tf_mid_cfg_kg,
        cu_tf_bot_kg=cu_tf_bot_cfg_kg,
        power_reconstruction="zoh",
    )
    eff_cu_n0, eff_cu_top, eff_cu_mid, eff_cu_bot = resolve_fixture_cu_masses(m_fix_kg, noise)
    declared_p_chs = _declared_power_channels_for_passport(passport)
    estimator = SequentialBayesianEstimator(
        config,
        prior=prior,
        noise=noise,
        target_window_s=float(target_window_s),
        declared_power_channels=declared_p_chs,
        exclude_intervals=excl_intervals,
        power_max_gap_s=power_max_gap_s,
        power_max_gap_by_channel=power_max_gap_by_channel,
    )
    ledger = ObservationLedger()

    all_events = sorted(
        [*temp_events, *power_events],
        key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id),
    )
    latest_tracker = MonotonicLatestGoodTracker()
    latest_good = latest_tracker.latest_good
    last_avail_s = 0.0
    idx = 0
    n_ev = len(all_events)
    while idx < n_ev:
        t_avail = float(all_events[idx].available_time_s)
        batch: list[InputEvent] = []
        while idx < n_ev and abs(float(all_events[idx].available_time_s) - t_avail) <= 1e-12:
            batch.append(all_events[idx])
            idx += 1

        accepted = ledger.ingest(batch, t_avail)
        for ev in accepted:
            latest_tracker.ingest_event(ev)
        for ev in batch:
            if ev.channel in ("P_a", "P_b", "P_total") and (
                ev.quality != "good" or not math.isfinite(ev.value)
            ):
                latest_tracker.ingest_event(ev)
        p_a = latest_good.get("P_a", 0.0)
        p_b = latest_good.get("P_b", 0.0)
        p_tot = latest_good.get("P_total", p_a + p_b)
        st = PlantState(
            now_s=t_avail,
            last_applied_power_w=p_tot,
            power_a_w=p_a,
            power_b_w=p_b,
            t2_latest_k=latest_good.get("T2"),
            t1_latest_k=latest_good.get("T1"),
            tf_top_latest_k=latest_good.get("Tf_top"),
            tf_mid_latest_k=latest_good.get("Tf_mid"),
            tf_bot_latest_k=latest_good.get("Tf_bot"),
            t_screen_latest_k=latest_good.get("T_screen"),
            heater_temp_est_k=None,
            done=False,
        )
        estimator.update(st, accepted, ledger, target_window_s=float(target_window_s))
        last_avail_s = t_avail

    # Preserve causal online estimate as historical diagnostic and audit online windows
    online_belief = estimator.snapshot()
    online_flagged_windows: list[dict[str, Any]] = []
    online_supported_count = 0
    for w in estimator.windows:
        vd = validator.check_window(w.t_start_s, w.t_end_s)
        if vd.supported:
            online_supported_count += 1
        else:
            online_flagged_windows.append(
                {
                    "window_idx": int(w.window_idx),
                    "t_start_s": float(w.t_start_s),
                    "t_end_s": float(w.t_end_s),
                    "reasons": list(vd.reasons),
                }
            )

    # Keep the existing fit support and OU segments. Heater dynamics have a smaller
    # set of required observations and can cross a gap in T2 or another fit input.
    retro_sealed_wins, retro_all_wins, retro_t2_vals = _rebuild_retrospective_from_supported_segments(
        validator=validator,
        temp_events=temp_events,
        power_events=power_events,
        config=config,
        noise=noise,
        prior=prior,
        target_window_s=float(target_window_s),
        declared_power_channels=declared_p_chs,
        power_max_gap_s=power_max_gap_s,
        power_max_gap_by_channel=power_max_gap_by_channel,
    )
    # The retained samples can begin late, even if every retained channel
    # starts together. Keep the passport start as a lower bound on history.
    passport_start_s = float(canonical_passport["start_s"])
    history_start_s = min(
        passport_start_s,
        min((ev.sample_time_s for ev in chain(temp_events, power_events)), default=passport_start_s),
    )
    state_history_windows = _retrospective_cartridge_history(
        retro_all_wins, validator=validator, temp_events=temp_events, power_events=power_events,
        history_start_s=history_start_s,
        config=config, noise=noise, prior=prior, declared_power_channels=declared_p_chs,
        power_max_gap_s=power_max_gap_s, power_max_gap_by_channel=power_max_gap_by_channel,
    )
    retro_res = solve_map_laplace(
        windows=retro_all_wins,
        state_history_windows=state_history_windows,
        prior=prior,
        noise=noise,
        t2_samples_k=retro_t2_vals,
        target_resolution_k=config.target_resolution_k,
        now_s=last_avail_s,
        unique_conversions=ledger.unique_count,
        theta_init=None,
        relin_count=1 if retro_all_wins else 0,
    )
    retro_belief = retro_res.snapshot
    asm_summary = extract_assembly_parameter_summary(retro_belief, posterior_cov=retro_res.cov)
    seg_ids = {int(w.segment_id) for w in retro_all_wins}
    if state_history_windows is None:
        cartridge_resets = len(seg_ids - {0})
    else:
        state_segments = {w.segment_id for w in state_history_windows}
        first_drive = state_history_windows[0]
        missing_prehistory = (
            history_start_s < first_drive.t_start_s - _SUPPORT_TOL_S
            or any(lo < first_drive.t_start_s - _SUPPORT_TOL_S for lo, _ in validator.exclude_intervals)
        )
        cartridge_resets = len(state_segments) - 1 + int(first_drive.segment_id != 0 and missing_prehistory)

    # 6. Side-by-side read-only `tools.contact_flow.analyze` on filtered journal
    cf_journal = {**journal, "records": filtered_records}
    cf_passport = dict(canonical_passport)
    if cooldown_end_s is not None and float(cooldown_end_s) < float(cf_passport["end_s"]):
        cf_passport["end_s"] = max(float(cf_passport["start_s"]) + float(cf_passport["step_s"]), float(cooldown_end_s))

    cf_rows: list[dict[str, Any]] = []
    cf_error: str | None = None
    cf_indexed_journal: dict[str, Any] | None = None
    try:
        cf_res = cf_analyze(cf_journal, cf_passport, mode="offline")
        cf_rows = list(cf_res.get("windows", [])) if isinstance(cf_res, dict) else list(cf_res)
        grouped_cf: dict[str, list[dict[str, Any]]] = {name: [] for name in cf_journal["channels"]}
        for rec in cf_journal["records"]:
            grouped_cf[rec["channel"]].append(rec)
        cf_indexed_journal = {
            **cf_journal,
            "_series_index": {
                name: (recs, np.asarray([float(r["t_s"]) for r in recs], dtype=np.float64))
                for name, recs in grouped_cf.items()
            },
        }
    except (CfInputError, ValueError) as exc:
        cf_error = str(exc)

    # 7. Audit each OED2 sealed window for gaps/bads & cross-check contact_flow on IDENTICAL [a, b]
    #    using the matched 4-node fixture boundary (E_abs - dH_0 - dH_123) / L.
    m_cu_node0 = float(eff_cu_n0)
    m_ss_node0 = float(noise.ss304_fixture_kg)
    node0_table = FastNode0EnthalpyTable(
        m_cu_kg=round(m_cu_node0, 8),
        m_ss_kg=round(m_ss_node0, 8),
    )
    ln_gh_post = (
        float(retro_res.theta_map[prior.n_knots + IDX_LN_HEATER_G])
        if retro_res.theta_map.size > prior.n_knots + IDX_LN_HEATER_G
        else math.log(max(float(ap_spec.heater_contact_w_per_k_mean), 1e-3))
    )
    cart_outputs = propagate_cartridge_trajectory(
        retro_sealed_wins if state_history_windows is None else state_history_windows,
        s_cp=1.0, ln_gh=ln_gh_post, ln_pg=0.0, table=node0_table,
    )
    if state_history_windows is not None:
        outputs_by_window = {
            (w.t_start_s, w.t_end_s): output
            for w, output in zip(state_history_windows, cart_outputs, strict=True)
        }
        cart_outputs = [outputs_by_window.get((w.t_start_s, w.t_end_s)) for w in retro_sealed_wins]
    inventory_unsupported_or_unconfirmed = provisional_stamp is not None

    win_csv_rows: list[dict[str, Any]] = []
    abs_diffs_meas: list[float] = []
    clean_count = 0
    bad_or_gap_count = 0
    n_exact_paired = 0
    n_unpaired = 0
    n_unresolved = 0
    direct_measured_node0_windows = 0
    model_assisted_node0_windows = 0
    calorimetry_windows: list[dict[str, Any]] = []
    heater_endpoint_indices: set[int] = set()

    for w_idx, w in enumerate(retro_sealed_wins):
        verdict = validator.check_window(w.t_start_s, w.t_end_s)
        reasons: list[str] = list(verdict.reasons)
        spans_issue = not verdict.supported
        if spans_issue:
            bad_or_gap_count += 1
        else:
            clean_count += 1

        # Compute Node-0 enthalpy rate dH_0 / L for full 4-node boundary parity (E_abs - dH_0 - dH_123)/L
        dh_node0_inferred_w: float | None = None
        dh_node0_measured_w: float | None = None
        measured_heater_times: list[float] = []
        if not w.has_fixture_sensor:
            # Single-node fallback already integrates all 4 nodes lumped at T2 inside w.dh_fixture_rate_w
            dh_node0_used_w = 0.0
            model_assisted_node0 = False
            node0_source = "lumped_in_single_node_fixture"
        else:
            dh_node0_inferred_w = float(w.power_avg_w - cart_outputs[w_idx].q01_bar_w)
            heater_supported = (
                heater_channel is not None
                and validator.channel_segment_containing(heater_channel, w.t_start_s, w.t_end_s) is not None
            )
            if heater_supported and w.duration_s > 0.0:
                start = _interp_linear_channel_with_gap(
                    t_heater_times, t_heater_vals, float(w.t_start_s), t_heater_max_gap_s
                )
                end = _interp_linear_channel_with_gap(
                    t_heater_times, t_heater_vals, float(w.t_end_s), t_heater_max_gap_s
                )
                if start is not None and end is not None:
                    # Apply the same aperture qualification as the calorimetry cross-check.
                    assert heater_channel is not None
                    aperture_mode = channels_meta[heater_channel]["aperture_model"]
                    th_a, a_indices = start
                    th_b, b_indices = end
                    endpoint_indices = a_indices + b_indices
                    point_apertures = aperture_mode == "point" and all(
                        t_heater_good_records[i]["aperture_start_s"] == t_heater_times[i]
                        == t_heater_good_records[i]["aperture_end_s"] for i in endpoint_indices
                    )
                    test_midpoint = (
                        aperture_mode == "effective_midpoint" and origin_kind == "test_only"
                        and bool(journal["snapshot"]["calibration"].get("aperture_assumption"))
                    )
                    if point_apertures or test_midpoint:
                        dh0_j = m_cu_node0 * (
                            specific_enthalpy_j_kg("copper_ofhc", th_b)
                            - specific_enthalpy_j_kg("copper_ofhc", th_a)
                        ) + (
                            m_ss_node0
                            * (
                                specific_enthalpy_j_kg("ss304", th_b)
                                - specific_enthalpy_j_kg("ss304", th_a)
                            )
                            if m_ss_node0 > 0.0
                            else 0.0
                        )
                        dh_node0_measured_w = float(dh0_j / float(w.duration_s))
                        heater_endpoint_indices.update(endpoint_indices)
                        measured_heater_times = [t_heater_times[i] for i in endpoint_indices]

            if dh_node0_measured_w is not None:
                dh_node0_used_w = dh_node0_measured_w
                model_assisted_node0 = False
                node0_source = "measured_t_heater"
            else:
                dh_node0_used_w = dh_node0_inferred_w
                model_assisted_node0 = True
                node0_source = "inferred_unified_cartridge"

        oed2_meas_comb = float(w.power_avg_w - dh_node0_used_w - w.dh_fixture_rate_w)
        calorimetry_windows.append({
            "window_idx": int(w.window_idx),
            "segment_id": int(w.segment_id),
            "start_s": float(w.t_start_s),
            "end_s": float(w.t_end_s),
            "duration_s": float(w.duration_s),
            "node0_source": node0_source,
            "measured_node0_sample_times_s": measured_heater_times,
            "power_avg_w": float(w.power_avg_w),
            "dh_node0_rate_w": float(dh_node0_used_w),
            "dh_fixture_rate_w": float(w.dh_fixture_rate_w),
            "dh_stage2_rate_w": float(w.dh_stage2_rate_w),
        })

        # Strict identical-window cross-check: use exact-endpoint grid row if present, else evaluate
        # contact_flow directly on the exact OED2 endpoints [w.t_start_s, w.t_end_s]. Never subtract
        # averages across mismatched overlapping intervals, and never mix unsupported inventories.
        exact_cf: dict[str, Any] | None = _match_exact_cf_row(
            cf_rows, float(w.t_start_s), float(w.t_end_s), tol_s=1e-6
        )
        if exact_cf is None and cf_indexed_journal is not None:
            exact_cf = _evaluate_contact_flow_exact_window(
                cf_indexed_journal=cf_indexed_journal,
                cf_passport=cf_passport,
                a_s=float(w.t_start_s),
                b_s=float(w.t_end_s),
            )

        cf_meas = exact_cf.get("measurable_combination_W") if exact_cf is not None else None
        cf_qc = exact_cf.get("qc_W") if exact_cf is not None else None
        endpoints_exact = (
            exact_cf is not None
            and abs(float(exact_cf["a_s"]) - float(w.t_start_s)) <= 1e-6
            and abs(float(exact_cf["b_s"]) - float(w.t_end_s)) <= 1e-6
        )
        if inventory_unsupported_or_unconfirmed:
            pairing_status = "unresolved_unsupported_inventory"
            resid_meas: float | None = None
            n_unresolved += 1
        elif spans_issue:
            pairing_status = "unresolved_stale_inputs"
            resid_meas = None
            n_unresolved += 1
        elif endpoints_exact and cf_meas is not None and math.isfinite(float(cf_meas)):
            pairing_status = "exact_same_window"
            resid_meas = float(oed2_meas_comb - float(cf_meas))
            abs_diffs_meas.append(abs(resid_meas))
            n_exact_paired += 1
            if model_assisted_node0:
                model_assisted_node0_windows += 1
            elif node0_source == "measured_t_heater":
                direct_measured_node0_windows += 1
        elif exact_cf is not None and endpoints_exact:
            pairing_status = "unpaired_contact_flow_not_determined"
            resid_meas = None
            n_unpaired += 1
        else:
            pairing_status = "unpaired_window_mismatch"
            resid_meas = None
            n_unpaired += 1

        win_csv_rows.append(
            {
                "window_idx": int(w.window_idx),
                "segment_id": int(w.segment_id),
                "t_start_s": float(w.t_start_s),
                "t_end_s": float(w.t_end_s),
                "duration_s": float(w.duration_s),
                "t2_mid_k": float(w.t2_mid_k),
                "power_avg_w": float(w.power_avg_w),
                "dh_node0_rate_w": float(dh_node0_used_w),
                "dh_node0_measured_rate_w": dh_node0_measured_w,
                "dh_node0_inferred_rate_w": dh_node0_inferred_w,
                "model_assisted_node0": model_assisted_node0,
                "node0_source": node0_source,
                "dh_fixture_rate_w": float(w.dh_fixture_rate_w),
                "dh_stage2_rate_w": float(w.dh_stage2_rate_w),
                "oed2_qc_minus_b_obj_w": oed2_meas_comb,
                "contact_flow_pairing_status": pairing_status,
                "contact_flow_window_id": exact_cf["window_id"] if exact_cf is not None else "",
                "contact_flow_a_s": float(exact_cf["a_s"]) if exact_cf is not None else None,
                "contact_flow_b_s": float(exact_cf["b_s"]) if exact_cf is not None else None,
                "contact_flow_status": exact_cf["status"] if exact_cf is not None else "",
                "contact_flow_measurable_comb_w": cf_meas,
                "contact_flow_qc_w": cf_qc,
                "residual_vs_measurable_comb_w": resid_meas,
                "spans_gap_or_bad": spans_issue,
                "gap_or_bad_reasons": ";".join(reasons),
                "provisional_stamp": provisional_stamp or "",
            }
        )

    t1_summary = {
        "count": len(t1_vals),
        "min_k": min(t1_vals) if t1_vals else None,
        "max_k": max(t1_vals) if t1_vals else None,
        "mean_k": float(sum(t1_vals) / len(t1_vals)) if t1_vals else None,
    }
    p_vac_summary = {
        "count": len(pvac_vals),
        "min_pa": min(pvac_vals) if pvac_vals else None,
        "max_pa": max(pvac_vals) if pvac_vals else None,
        "mean_pa": float(sum(pvac_vals) / len(pvac_vals)) if pvac_vals else None,
        "exceeds_5e_4_pa": bool(pvac_vals and max(pvac_vals) > 5e-4),
    }

    cf_paired = bool(n_exact_paired > 0 and not inventory_unsupported_or_unconfirmed)
    (
        cf_status,
        cf_unresolved_reason,
        numeric_agreement_passed,
        med_diff,
        max_diff,
        n_exceeding_tol,
    ) = _summarize_contact_flow_agreement(
        abs_diffs_meas,
        cf_paired=cf_paired,
        cf_tol_w=cf_tol_w,
        inventory_unsupported_or_unconfirmed=inventory_unsupported_or_unconfirmed,
        n_unresolved=n_unresolved,
        has_sealed_windows=bool(retro_sealed_wins),
    )

    cf_summary = {
        "status": cf_status,
        "paired": cf_paired,
        "numeric_agreement_passed": numeric_agreement_passed,
        "agreement_tol_w": cf_tol_w,
        "n_windows_exceeding_agreement_tol": n_exceeding_tol,
        "unresolved_reason": cf_unresolved_reason,
        "boundary_model": "4node_full_fixture_E_minus_dH0_minus_dH123",
        "model_assisted_node0": bool(model_assisted_node0_windows > 0),
        "direct_measured_node0_windows": direct_measured_node0_windows,
        "model_assisted_node0_windows": model_assisted_node0_windows,
        "error": cf_error,
        "window_pairing_mode": "exact_same_window_only",
        "total_windows": len(cf_rows),
        "determined_windows": sum(1 for r in cf_rows if r.get("status") == "conditional_estimate"),
        "measurable_combination_windows": sum(
            1 for r in cf_rows if r.get("measurable_combination_W") is not None
        ),
        "paired_windows": n_exact_paired,
        "n_exact_paired_windows": n_exact_paired,
        "n_unpaired_windows": n_unpaired,
        "n_unresolved_windows": n_unresolved,
        "median_abs_diff_measurable_comb_w": med_diff,
        "max_abs_diff_measurable_comb_w": max_diff,
        "max_abs_diff_w": max_diff,
    }

    # Bind the actual replay-side balance. Independent contact_flow outputs remain
    # a cross-check; optional direct Node-0 evidence enters only if used here.
    calorimetry_names = set(validator.required_channels)
    calorimetry_records = [rec for rec in filtered_records if rec["channel"] in calorimetry_names]
    if heater_endpoint_indices:
        assert heater_channel is not None
        calorimetry_names.add(heater_channel)
        calorimetry_records.extend(t_heater_good_records[i] for i in sorted(heater_endpoint_indices))
    calorimetry_arrival_basis = (
        "caller_arrival_timestamps" if record_arrival_times_s is not None
        else "journal_v1_declared_availability_only"
    )
    calorimetry_digest = _calorimetry_digest(
        journal=journal,
        passport=passport,
        records=calorimetry_records,
        channel_names=calorimetry_names,
        arrivals=arrivals,
        cutoff_s=cooldown_end_s,
        exclude_intervals=excl_intervals,
        window_inputs=calorimetry_windows,
        enthalpy_model={
            "physics_sha256": _sha256_file(Path(__file__).with_name("physics.py")),
            "cu_node0_kg": m_cu_node0,
            "ss304_node0_kg": m_ss_node0,
            "fixture_cu_zone_kg": [eff_cu_top, eff_cu_mid, eff_cu_bot],
            "fixture_ss304_zone_kg": ss304_zone_cfg,
            "stage2_cu_kg": config.nominal_stage2_mass_cu_kg,
            "stage2_ss304_kg": noise.ss304_stage2_kg,
            "cartridge_ln_gh": ln_gh_post,
        },
    )

    summary: dict[str, Any] = {
        "schema_version": "oed2_shadow_replay_v1",
        "run_id": str(journal["run_id"]),
        "assembly_id": str(journal["assembly_id"]),
        "origin_kind": origin_kind,
        "passport_status": str(passport["status"]),
        "background_status": bg_status,
        "field_correction_status": field_status,
        "q2_qualification": q2_qual,
        "qc_qualification": qc_qual,
        "unvalidated_aperture": unvalidated_aperture,
        "provisional_stamp": provisional_stamp,
        "fixture_mass_used_kg": m_fix_kg,
        "fixture_mass_cu_kg": float(inventory_translation["fixture_mass_cu_kg"]),
        "cu_node0_kg": float(inventory_translation["cu_node0_kg"]),
        "cu_mass_by_zone": dict(inventory_translation["cu_mass_by_zone"]),
        "effective_cu_node0_kg": float(eff_cu_n0),
        "effective_cu_mass_by_zone": {
            "Tf_top": float(eff_cu_top),
            "Tf_mid": float(eff_cu_mid),
            "Tf_bot": float(eff_cu_bot),
        },
        "fixture_mass_ss304_kg": float(inventory_translation["fixture_mass_ss304_kg"]),
        "ss304_node0_kg": float(inventory_translation["ss304_node0_kg"]),
        "ss304_mass_by_zone": dict(inventory_translation["ss304_mass_by_zone"]),
        "effective_ss304_node0_kg": float(ss304_node0_cfg_kg),
        "effective_ss304_mass_by_zone": dict(ss304_zone_cfg),
        "effective_max_gap_s": float(effective_temp_max_gap_s),
        "channel_max_gap_s": channel_max_gap_s,
        "inventory_translation": inventory_translation,
        "warnings": list(inventory_translation["warnings"]),
        "hardware_enabled": False,
        "off_ab_status": _OFF_AB_STATUS,
        "channel_map": dict(channel_map),
        "quarantined_channels": sorted(quarantined_channels),
        "quarantined_tf_check_records": quarantined_tf_check,
        "cooldown_end_s": cooldown_end_s,
        "excluded_cooldown_records": excluded_cooldown,
        "exclude_intervals": [[a, b] for a, b in excl_intervals],
        "excluded_interval_records": excluded_interval,
        "thermal_validation": thermal_validation,
        "support_validation": {
            "required_channels": list(validator.required_channels),
            "strict_previous_trailing_bracket": validator.strict_previous_trailing_bracket,
            "supported_segments": [[a, b] for a, b in validator.supported_segments()],
            "retrospective_windows_sealed": len(retro_sealed_wins),
            "retrospective_windows_used_in_map": len(retro_all_wins),
            "cartridge_state_resets": cartridge_resets,
            "online_windows_sealed": len(estimator.windows),
            "online_windows_supported": online_supported_count,
            "online_windows_flagged": len(online_flagged_windows),
            "online_flagged_windows": online_flagged_windows,
        },
        "ledger_unique_conversions": ledger.unique_count,
        "ledger_duplicate_polls_ignored": ledger.duplicate_count,
        "ledger_rejected_bad": ledger.rejected_bad_count,
        "journal_prefix_sha256": ledger.canonical_prefix_digest(last_avail_s)[0],
        "calorimetry_inputs_digest": calorimetry_digest,
        "calorimetry_arrival_basis": calorimetry_arrival_basis,
        "acquisition_sealing": {
            "late_after_seal_count": estimator.late_after_seal_count,
            "late_after_seal_t2_count": estimator.late_after_seal_t2_count,
            "late_after_seal_aux_count": estimator.late_after_seal_aux_count,
            "late_sample_order_count": estimator.late_sample_order_count,
            "stale_latest_good_ignored": latest_tracker.stale_ignored_count,
            "invalid_latest_good_ignored": latest_tracker.invalid_ignored_count,
        },
        "windows_sealed": len(retro_sealed_wins),
        "windows_clean": clean_count,
        "windows_spanning_gap_or_bad": bad_or_gap_count,
        "t1_summary": t1_summary,
        "p_vac_summary": p_vac_summary,
        "online": {
            "now_s": float(online_belief.now_s),
            "unique_conversions": int(online_belief.unique_conversions),
            "t_grid_k": list(online_belief.t_grid_k),
            "q2_mean_w": list(online_belief.q2_mean_w),
            "q2_sd_w": list(online_belief.q2_sd_w),
            "visited_mask": list(online_belief.visited_mask),
            "net_latest_mean_w": float(online_belief.net_latest_mean_w),
            "net_latest_sd_w": float(online_belief.net_latest_sd_w),
            "qc_latest_mean_w": float(online_belief.qc_latest_mean_w),
            "qc_latest_sd_w": float(online_belief.qc_latest_sd_w),
            "nis_chi2": float(online_belief.nis_chi2),
            "miscalibration_flag": bool(online_belief.miscalibration_flag),
        },
        "retrospective": {
            "now_s": float(retro_belief.now_s),
            "unique_conversions": int(retro_belief.unique_conversions),
            "t_grid_k": list(retro_belief.t_grid_k),
            "q2_mean_w": list(retro_belief.q2_mean_w),
            "q2_sd_w": list(retro_belief.q2_sd_w),
            "visited_mask": list(retro_belief.visited_mask),
            "net_latest_mean_w": float(retro_belief.net_latest_mean_w),
            "net_latest_sd_w": float(retro_belief.net_latest_sd_w),
            "qc_latest_mean_w": float(retro_belief.qc_latest_mean_w),
            "qc_latest_sd_w": float(retro_belief.qc_latest_sd_w),
            "nis_chi2": float(retro_res.nis_chi2),
            "discrepancy_sd_w": float(retro_res.discrepancy_sd_w),
            "miscalibration_flag": bool(retro_res.miscalibration_flag),
            "n_windows": int(retro_res.n_windows),
            "relin_iters": int(retro_res.relin_iters),
            "cartridge_state_resets": cartridge_resets,
        },
        "prior_vs_posterior_assembly": asm_summary,
        "contact_flow_comparison": cf_summary,
    }

    # 8. Write-once atomic directory creation & artifact emission
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "shadow_summary.json"
    report_path = out / "shadow_report.md"
    residuals_path = out / "window_residuals.csv"
    receipt_path = out / "receipt.json"

    summary_bytes = json.dumps(summary, indent=2).encode("utf-8")
    summary_path.write_bytes(summary_bytes)

    report_bytes = _render_shadow_markdown(summary).encode("utf-8")
    report_path.write_bytes(report_bytes)

    csv_headers = [
        "window_idx",
        "segment_id",
        "t_start_s",
        "t_end_s",
        "duration_s",
        "t2_mid_k",
        "power_avg_w",
        "dh_node0_rate_w",
        "dh_node0_measured_rate_w",
        "dh_node0_inferred_rate_w",
        "model_assisted_node0",
        "node0_source",
        "dh_fixture_rate_w",
        "dh_stage2_rate_w",
        "oed2_qc_minus_b_obj_w",
        "contact_flow_pairing_status",
        "contact_flow_window_id",
        "contact_flow_a_s",
        "contact_flow_b_s",
        "contact_flow_status",
        "contact_flow_measurable_comb_w",
        "contact_flow_qc_w",
        "residual_vs_measurable_comb_w",
        "spans_gap_or_bad",
        "gap_or_bad_reasons",
        "provisional_stamp",
    ]
    with residuals_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        writer.writerows(win_csv_rows)

    receipt: dict[str, Any] = {
        "schema_version": "oed2_shadow_receipt_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "cli_command": cli_command,
        "run_id": summary["run_id"],
        "assembly_id": summary["assembly_id"],
        "provisional_stamp": provisional_stamp,
        "hardware_enabled": False,
        "off_ab_status": _OFF_AB_STATUS,
        "input_sha256": input_hashes or {},
        "journal_prefix_sha256": summary["journal_prefix_sha256"],
        "calorimetry_inputs_digest": calorimetry_digest,
        "calorimetry_arrival_basis": calorimetry_arrival_basis,
        "output_sha256": {
            "shadow_summary.json": _sha256_file(summary_path),
            "shadow_report.md": _sha256_file(report_path),
            "window_residuals.csv": _sha256_file(residuals_path),
        },
        "prior_vs_posterior_assembly": asm_summary,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return summary


def run_journal_shadow_replay(
    journal_path: str | Path,
    passport_path: str | Path,
    output_dir: str | Path,
    *,
    input_format: str = "journal",
    mapping_path: str | Path | None = None,
    cooldown_end_s: float | None = None,
    record_arrival_times_s: Sequence[float] | None = None,
    exclude_intervals: str | list[list[float]] | list[tuple[float, float]] | None = None,
    target_window_s: float = 12.0,
    provisional_prior_masses: bool = False,
    t_grid_k: Sequence[float] | None = None,
    channel_role_map: Mapping[str, str] | None = None,
    contact_flow_agreement_tol_w: float = DEFAULT_CONTACT_FLOW_AGREEMENT_TOL_W,
    cli_command: str = "",
) -> dict[str, Any]:
    """Load/adapt public CVTL `journal v1` + `passport v1` from disk and run offline shadow replay."""
    _ensure_cvtl_import_paths()
    from cvtl_v2.contracts import _decode

    j_path = Path(journal_path)
    p_path = Path(passport_path)
    m_path = Path(mapping_path) if mapping_path is not None else None

    journal = _load_or_adapt_journal(j_path, input_format=input_format, mapping_path=m_path)
    passport = _decode(p_path.read_bytes(), p_path)

    hashes: dict[str, str] = {"passport": _sha256_file(p_path)}
    if j_path.is_file():
        hashes["journal"] = _sha256_file(j_path)
    if m_path is not None and m_path.is_file():
        hashes["mapping"] = _sha256_file(m_path)

    return run_journal_shadow_replay_objects(
        journal,
        passport,
        output_dir,
        cooldown_end_s=cooldown_end_s,
        record_arrival_times_s=record_arrival_times_s,
        exclude_intervals=exclude_intervals,
        target_window_s=target_window_s,
        provisional_prior_masses=provisional_prior_masses,
        t_grid_k=t_grid_k,
        channel_role_map=channel_role_map,
        contact_flow_agreement_tol_w=contact_flow_agreement_tol_w,
        input_hashes=hashes,
        cli_command=cli_command,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay an OED2 M6 trace (--trace) OR run offline C1 shadow-mode replay "
            "on public CVTL journal v1 + passport v1 (--journal --passport --output)."
        )
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Path to recorded M6 JSON trace bundle (bit-for-bit verification mode)",
    )
    parser.add_argument(
        "--journal",
        type=Path,
        default=None,
        help="Path to public journal v1 JSON (or CryoDAQ v1 / tabular / Rust input with --format)",
    )
    parser.add_argument(
        "--passport",
        type=Path,
        default=None,
        help="Path to public passport v1 JSON",
    )
    parser.add_argument(
        "--format",
        choices=("journal", "cryodaq-v1", "tabular", "rust"),
        default="journal",
        help="Input journal format (default: journal)",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="Channel mapping JSON/YAML (required when --format != journal)",
    )
    parser.add_argument(
        "--cooldown-end-s",
        type=float,
        default=None,
        help="Exclude records after this cooldown cutoff [s] to isolate held-out plateaus",
    )
    parser.add_argument(
        "--exclude-intervals",
        type=str,
        default=None,
        help="JSON list of [start_s, end_s] holdout intervals (or path to JSON file)",
    )
    parser.add_argument(
        "--target-window-s",
        type=float,
        default=12.0,
        help="Target enthalpy-balance readout window duration [s] (default: 12.0)",
    )
    parser.add_argument(
        "--provisional-prior-masses",
        action="store_true",
        help="Explicitly allow provisional prior masses when passport has null mass_kg/model",
    )
    parser.add_argument(
        "--channel-role-map",
        type=str,
        default=None,
        help="Optional JSON object (or path to JSON file) mapping raw journal channels <-> OED2 thermal roles",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write-once output directory for shadow-mode replay artifacts",
    )
    args = parser.parse_args(argv)

    if args.trace is not None:
        result = replay_trace_file(args.trace)
        print(json.dumps(asdict(result), indent=2))
        return 0 if result.passed else 1

    if args.journal is not None or args.passport is not None:
        if args.journal is None or args.passport is None or args.output is None:
            parser.error("--journal, --passport, and --output are all required in shadow-replay mode")
        cli_cmd = " ".join(["python -m formal.adaptive_oed.replay", *(argv or sys.argv[1:])])
        cli_role_map: dict[str, str] | None = None
        if args.channel_role_map is not None:
            raw_crm = str(args.channel_role_map).strip()
            try:
                parsed_crm = json.loads(raw_crm)
            except json.JSONDecodeError:
                crm_path = Path(raw_crm)
                try:
                    is_crm_file = crm_path.is_file()
                except OSError:
                    is_crm_file = False
                if not is_crm_file:
                    raise ValueError(
                        f"invalid_channel_role_map_cli: not valid JSON or readable file: {args.channel_role_map!r}"
                    ) from None
                parsed_crm = json.loads(crm_path.read_text(encoding="utf-8"))
            if not hasattr(parsed_crm, "items") or not isinstance(parsed_crm, Mapping):
                raise ValueError(
                    f"invalid_channel_role_map_cli: expected JSON object, got {type(parsed_crm).__name__}"
                )
            cli_role_map = dict(parsed_crm)
        summary = run_journal_shadow_replay(
            args.journal,
            args.passport,
            args.output,
            input_format=args.format,
            mapping_path=args.mapping,
            cooldown_end_s=args.cooldown_end_s,
            exclude_intervals=args.exclude_intervals,
            target_window_s=args.target_window_s,
            provisional_prior_masses=bool(args.provisional_prior_masses),
            channel_role_map=cli_role_map,
            cli_command=cli_cmd,
        )
        print(
            json.dumps(
                {
                    "run_id": summary["run_id"],
                    "windows_sealed": summary["windows_sealed"],
                    "quarantined_tf_check_records": summary["quarantined_tf_check_records"],
                    "output_dir": str(args.output),
                },
                indent=2,
            )
        )
        return 0

    parser.error("Provide either --trace <trace.json> OR --journal <path> --passport <path> --output <dir>")
    return 2


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "ReplayResult",
    "load_trace_bundle",
    "main",
    "replay_trace",
    "replay_trace_file",
    "run_journal_shadow_replay",
    "run_journal_shadow_replay_objects",
    "save_trace_bundle",
]
