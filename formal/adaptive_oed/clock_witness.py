"""Structured per-tick monotonic clock witness and deterministic `RecordedClock` replay.

Implements Follow-Up PR B2 per GPT-6.3 Astra Consultation #17 §1:
- Preserves ALL THREE planner wall-clock branches independently:
    1. `t_post_infer_s`   — post-estimator deadline check (`planner.py:2487`)
    2. `t_budget_check_s` — 0.55 * deadline_ms budget-deferral check (`planner.py:2863`)
    3. `t_post_plan_s`    — post-menu-evaluation deadline check (`planner.py:2894`)
  NEVER merges `t_post_infer_s` and `t_budget_check_s`.
- Strictly separates three distinct timing/control quantities:
    1. `deadline_fallback_triggered`     — internal planner fallback predicate
    2. `deferred_for_budget`             — actual `defer_for_budget` branch (requiring `had_prior_decision`)
    3. `controller_wall_deadline_exceeded` — external `tick_ms > deadline_ms` measurement in `evaluator.py`
- Closes all 4 prototype defects identified in Astra Consultation #17:
    1. Exact `had_prior_decision` (`_last_decision_t2_k is not None`) in branch predicate derivation
    2. Exact separation of `deferred_for_budget` vs `deadline_fallback_triggered` vs external latency
    3. Single witness per tick bound to `(tick_index, state.now_s, config_digest, publication_digest)`
       plus exact ordered `stage_labels` consumption during replay (fails immediately on wrong labels,
       forged `now_s`, missing/extra reads, or tampered digests)
    4. Exact witness count & full consumption check (fails immediately on unused trailing witnesses)
- Explicit trust boundary: `external_wall_clock_authenticity = "unverified_offline"`.
  Fallback/defer rate caps are operational diagnostics only, NEVER proofs of external clock authenticity.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, fields, is_dataclass
from typing import Any, Literal

import numpy as np

from .contracts import InputEvent, PlantConfig, PlantState

ClockStageName = Literal["t_start", "t_post_infer", "t_budget_check", "t_post_plan", "t_end"]

CLOCK_STAGE_ORDER: tuple[ClockStageName, ...] = (
    "t_start",
    "t_post_infer",
    "t_budget_check",
    "t_post_plan",
    "t_end",
)
CLOCK_STAGE_RANK: dict[str, int] = {stage: idx for idx, stage in enumerate(CLOCK_STAGE_ORDER)}

EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE: Literal["unverified_offline"] = "unverified_offline"
DEFAULT_DEFER_BUDGET_FRAC: float = 0.55
CLOCK_DIGEST_SCHEMA_VERSION: str = "oed2_clock_digest_v2"
CLOCK_CONFIG_DIGEST_SCHEMA_VERSION: str = "oed2_clock_config_digest_v2"
CLOCK_PUBLICATION_DIGEST_SCHEMA_VERSION: str = "oed2_tick_publication_digest_v2"


class ClockWitnessError(ValueError):
    """Fail-closed exception raised on any clock-witness structural or consumption violation."""


def _finite_float_or_raise(val: Any, field: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ClockWitnessError(f"invalid_type:{field}:{type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ClockWitnessError(f"nonfinite_value:{field}:{val!r}")
    return out


def _opt_finite_float_or_raise(val: Any, field: str) -> float | None:
    if val is None:
        return None
    return _finite_float_or_raise(val, field)


def _strict_bool_or_raise(val: Any, field: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise ClockWitnessError(f"invalid_bool:{field}:{type(val).__name__}")
    return bool(val)


def _opt_strict_bool_or_raise(val: Any, field: str) -> bool | None:
    if val is None:
        return None
    return _strict_bool_or_raise(val, field)


def _strict_int_or_raise(val: Any, field: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ClockWitnessError(f"invalid_int:{field}:{type(val).__name__}")
    return int(val)


def _strict_nonempty_str_or_raise(val: Any, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ClockWitnessError(f"invalid_str:{field}:{val!r}")
    return val


def _canonical_float(
    x: Any,
    *,
    field: str = "value",
    allow_none: bool = True,
) -> str | None:
    """Lossless IEEE-754 binary64 canonical representation via `float.hex()` (rejects bool/NaN/Inf)."""
    if x is None:
        if allow_none:
            return None
        raise ClockWitnessError(f"missing_required_float:{field}")
    fx = _finite_float_or_raise(x, field)
    if fx == 0.0:
        fx = 0.0  # normalize -0.0 -> +0.0 deterministically
    return fx.hex()


def _canonicalize_for_digest(val: Any, *, field: str) -> Any:
    """Recursively encode arbitrary config/state values using lossless binary64 hex."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return _canonical_float(val, field=field, allow_none=False)
    if isinstance(val, str):
        return val
    if is_dataclass(val) and not isinstance(val, type):
        encoded_fields: dict[str, Any] = {}
        for f in fields(val):
            if f.name == "__nonfinite__":
                raise ClockWitnessError("reserved_sentinel_key:__nonfinite__")
            fv = getattr(val, f.name)
            if isinstance(fv, (bool, np.bool_)):
                default_is_numeric = (
                    f.default is not MISSING
                    and isinstance(f.default, (int, float, np.integer, np.floating))
                    and not isinstance(f.default, (bool, np.bool_))
                )
                type_hint_str = str(f.type) if f.type is not None else ""
                hint_is_numeric_only = (
                    ("float" in type_hint_str or "int" in type_hint_str)
                    and ("bool" not in type_hint_str)
                )
                if default_is_numeric or hint_is_numeric_only:
                    raise ClockWitnessError(
                        f"bool_not_allowed_for_numeric_field:{field}.{f.name}"
                    )
            field_path = f"{field}.{f.name}"
            if field == "planner_config" and f.name == "terminal_ramp_veto_v_guard_k_per_s":
                # Reject values that could serialize to the same payload as the sentinel.
                if not isinstance(fv, (int, float, np.integer, np.floating)):
                    raise ClockWitnessError(f"invalid_type:{field_path}:{type(fv).__name__}")
                if isinstance(fv, (float, np.floating)) and fv == math.inf:
                    # Import lazily because planner imports the witness machinery.
                    from .planner import PlannerConfig

                    if isinstance(val, PlannerConfig):
                        encoded_fields[f.name] = {"__nonfinite__": "+inf"}
                        continue
            encoded_fields[f.name] = _canonicalize_for_digest(fv, field=field_path)
        return encoded_fields
    if isinstance(val, Mapping):
        encoded_mapping: dict[str, Any] = {}
        for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
            key = str(k)
            if key == "__nonfinite__":
                raise ClockWitnessError("reserved_sentinel_key:__nonfinite__")
            encoded_mapping[key] = _canonicalize_for_digest(v, field=f"{field}.{key}")
        return encoded_mapping
    if isinstance(val, (list, tuple)):
        return [
            _canonicalize_for_digest(item, field=f"{field}[{idx}]")
            for idx, item in enumerate(val)
        ]
    raise ClockWitnessError(f"unsupported_digest_type:{field}:{type(val).__name__}")


def compute_clock_config_digest(
    config: PlantConfig,
    planner_cfg: Any,
    *,
    defer_budget_frac: float = DEFAULT_DEFER_BUDGET_FRAC,
    journal_id: str | None = None,
    extra_config: Mapping[str, Any] | None = None,
) -> str:
    """Compute a versioned lossless SHA-256 hex digest binding witnesses to full config & journal."""
    if is_dataclass(config) and not isinstance(config, type):
        plant_cfg_payload = _canonicalize_for_digest(config, field="plant_config")
    else:
        plant_cfg_payload = {
            "dt_control_s": _canonical_float(config.dt_control_s, field="dt_control_s", allow_none=False),
            "max_horizon_s": _canonical_float(config.max_horizon_s, field="max_horizon_s", allow_none=False),
            "p_max_w": _canonical_float(config.p_max_w, field="p_max_w", allow_none=False),
            "slew_up_w_per_s": _canonical_float(config.slew_up_w_per_s, field="slew_up_w_per_s", allow_none=False),
            "slew_down_w_per_s": _canonical_float(config.slew_down_w_per_s, field="slew_down_w_per_s", allow_none=False),
        }

    if is_dataclass(planner_cfg) and not isinstance(planner_cfg, type):
        planner_cfg_payload: dict[str, Any] = _canonicalize_for_digest(
            planner_cfg, field="planner_config"
        )
    else:
        planner_cfg_payload = {
            "deadline_ms": _canonical_float(
                getattr(planner_cfg, "deadline_ms", 180.0),
                field="planner_cfg.deadline_ms",
                allow_none=False,
            ),
            "decision_period_s": _canonical_float(
                getattr(planner_cfg, "decision_period_s", 5.0),
                field="planner_cfg.decision_period_s",
                allow_none=False,
            ),
            "cold_replan_t2_k": _canonical_float(
                getattr(planner_cfg, "cold_replan_t2_k", 18.0),
                field="planner_cfg.cold_replan_t2_k",
                allow_none=False,
            ),
            "cold_brake_entry_k": _canonical_float(
                getattr(planner_cfg, "cold_brake_entry_k", 24.0),
                field="planner_cfg.cold_brake_entry_k",
                allow_none=False,
            ),
            "engagement_mode": _strict_nonempty_str_or_raise(
                getattr(planner_cfg, "engagement_mode", "causal_cooling_onset"),
                "planner_cfg.engagement_mode",
            ),
        }

    payload: dict[str, Any] = {
        "schema_version": CLOCK_CONFIG_DIGEST_SCHEMA_VERSION,
        "digest_version": CLOCK_DIGEST_SCHEMA_VERSION,
        "plant_config": plant_cfg_payload,
        "planner_config": planner_cfg_payload,
        "defer_budget_frac": _canonical_float(
            defer_budget_frac, field="defer_budget_frac", allow_none=False
        ),
    }
    if journal_id is not None:
        payload["journal_id"] = _strict_nonempty_str_or_raise(journal_id, "journal_id")
    if extra_config is not None:
        if not isinstance(extra_config, Mapping):
            raise ClockWitnessError(f"invalid_extra_config_type:{type(extra_config).__name__}")
        payload["extra_config"] = _canonicalize_for_digest(extra_config, field="extra_config")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_tick_publication_digest(
    *,
    tick_index: int,
    state: PlantState,
    new_events: Sequence[InputEvent],
    ledger_unique_count: int,
    journal_id: str | None = None,
    strict: bool = True,
) -> str:
    """Compute a versioned lossless SHA-256 hex digest binding EVERY semantic state & event field.

    Binds all IEEE-754 binary64 values via `float.hex()` (rejecting bool/NaN/Inf), plus:
    - `PlantState`: `actuator_mode`, `tripped`, `done`, and all thermal/power/energy channels;
    - `InputEvent`: `channel`, `conversion_id`, `sample_time_s` (measurement time), `available_time_s`,
      `aperture_s`, `value`, `unit`, `quality` (validity), `calibration_id`, and `source_id` (`source`).
    """
    tick_idx = _strict_int_or_raise(tick_index, "tick_index")
    if tick_idx < 0:
        raise ClockWitnessError(f"negative_tick_index:{tick_idx}")
    uniq_cnt = _strict_int_or_raise(ledger_unique_count, "ledger_unique_count")
    if uniq_cnt < 0:
        raise ClockWitnessError(f"negative_ledger_unique_count:{uniq_cnt}")

    if strict:
        raw_act_mode = getattr(state, "actuator_mode", None)
        act_mode = _strict_nonempty_str_or_raise(raw_act_mode, "state.actuator_mode")
        tripped_val = _opt_strict_bool_or_raise(getattr(state, "tripped", None), "state.tripped")
    else:
        raw_act_mode = getattr(state, "actuator_mode", "UNKNOWN")
        act_mode = str(raw_act_mode) if raw_act_mode is not None else "UNKNOWN"
        raw_trip = getattr(state, "tripped", None)
        tripped_val = _opt_strict_bool_or_raise(raw_trip, "state.tripped")

    ev_rows: list[dict[str, Any]] = []
    for idx, ev in enumerate(new_events):
        prefix = f"new_events[{idx}]"
        ch = _strict_nonempty_str_or_raise(ev.channel, f"{prefix}.channel")
        cid = _strict_int_or_raise(ev.conversion_id, f"{prefix}.conversion_id")
        if cid < 0:
            raise ClockWitnessError(f"negative_conversion_id:{prefix}:{cid}")
        samp_t = _canonical_float(ev.sample_time_s, field=f"{prefix}.sample_time_s", allow_none=False)
        avail_t = _canonical_float(
            ev.available_time_s, field=f"{prefix}.available_time_s", allow_none=False
        )
        ap_f = _finite_float_or_raise(ev.aperture_s, f"{prefix}.aperture_s")
        if ap_f < 0.0:
            raise ClockWitnessError(f"negative_aperture_s:{prefix}:{ap_f}")
        ap_hex = _canonical_float(ap_f, field=f"{prefix}.aperture_s", allow_none=False)
        raw_unit = getattr(ev, "unit", None)
        raw_qual = getattr(ev, "quality", None)
        raw_cal = getattr(ev, "calibration_id", None)
        raw_src = getattr(ev, "source_id", None)
        if raw_src is None and hasattr(ev, "source"):
            raw_src = ev.source

        if strict:
            unit_s = _strict_nonempty_str_or_raise(raw_unit, f"{prefix}.unit")
            qual_s = _strict_nonempty_str_or_raise(raw_qual, f"{prefix}.quality")
            cal_s = _strict_nonempty_str_or_raise(raw_cal, f"{prefix}.calibration_id")
            src_s = _strict_nonempty_str_or_raise(raw_src, f"{prefix}.source_id")
        else:
            unit_s = "" if raw_unit is None else str(raw_unit)
            qual_s = "" if raw_qual is None else str(raw_qual)
            cal_s = "" if raw_cal is None else str(raw_cal)
            src_s = "" if raw_src is None else str(raw_src)

        if qual_s == "good":
            val_encoded: Any = _canonical_float(
                ev.value, field=f"{prefix}.value", allow_none=False
            )
        else:
            # Dropout / bad-quality sensor records (e.g. stress_05_high_ripple_dropout) legitimately
            # carry NaN values while still rejecting bool-as-number and preserving exact tags.
            if isinstance(ev.value, (bool, np.bool_)) or not isinstance(
                ev.value, (int, float, np.integer, np.floating)
            ):
                raise ClockWitnessError(f"invalid_type:{prefix}.value:{type(ev.value).__name__}")
            fv = float(ev.value)
            if math.isfinite(fv):
                val_encoded = _canonical_float(fv, field=f"{prefix}.value", allow_none=False)
            elif math.isnan(fv):
                val_encoded = {"__nonfinite__": "nan"}
            elif fv > 0.0:
                val_encoded = {"__nonfinite__": "+inf"}
            else:
                val_encoded = {"__nonfinite__": "-inf"}

        row: dict[str, Any] = {
            "channel": ch,
            "conversion_id": cid,
            "measurement_time_s": samp_t,
            "available_time_s": avail_t,
            "aperture_s": ap_hex,
            "value": val_encoded,
            "unit": unit_s,
            "quality": qual_s,
            "calibration_id": cal_s,
            "source_id": src_s,
        }
        if hasattr(ev, "valid"):
            row["valid"] = _strict_bool_or_raise(ev.valid, f"{prefix}.valid")
        ev_rows.append(row)

    payload: dict[str, Any] = {
        "schema_version": CLOCK_PUBLICATION_DIGEST_SCHEMA_VERSION,
        "digest_version": CLOCK_DIGEST_SCHEMA_VERSION,
        "tick_index": tick_idx,
        "state": {
            "now_s": _canonical_float(state.now_s, field="state.now_s", allow_none=False),
            "last_applied_power_w": _canonical_float(
                state.last_applied_power_w, field="state.last_applied_power_w", allow_none=False
            ),
            "power_a_w": _canonical_float(
                state.power_a_w, field="state.power_a_w", allow_none=False
            ),
            "power_b_w": _canonical_float(
                state.power_b_w, field="state.power_b_w", allow_none=False
            ),
            "t2_latest_k": _canonical_float(state.t2_latest_k, field="state.t2_latest_k"),
            "t1_latest_k": _canonical_float(state.t1_latest_k, field="state.t1_latest_k"),
            "tf_top_latest_k": _canonical_float(
                state.tf_top_latest_k, field="state.tf_top_latest_k"
            ),
            "tf_mid_latest_k": _canonical_float(
                state.tf_mid_latest_k, field="state.tf_mid_latest_k"
            ),
            "tf_bot_latest_k": _canonical_float(
                state.tf_bot_latest_k, field="state.tf_bot_latest_k"
            ),
            "t_screen_latest_k": _canonical_float(
                state.t_screen_latest_k, field="state.t_screen_latest_k"
            ),
            "heater_temp_est_k": _canonical_float(
                state.heater_temp_est_k, field="state.heater_temp_est_k"
            ),
            "virtual_body_t_k": _canonical_float(
                state.virtual_body_t_k, field="state.virtual_body_t_k"
            ),
            "energy_delivered_j": _canonical_float(
                state.energy_delivered_j, field="state.energy_delivered_j", allow_none=False
            ),
            "done": _strict_bool_or_raise(state.done, "state.done"),
            "actuator_mode": act_mode,
            "tripped": tripped_val,
        },
        "ledger_unique_count": uniq_cnt,
        "new_events": ev_rows,
    }
    if journal_id is not None:
        payload["journal_id"] = _strict_nonempty_str_or_raise(journal_id, "journal_id")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def derive_clock_branch_predicates(
    *,
    t_start_monotonic_s: float,
    t_post_infer_s: float | None,
    t_budget_check_s: float | None,
    t_post_plan_s: float | None,
    deadline_budget_ms: float,
    defer_budget_frac: float,
    had_prior_decision: bool,
) -> tuple[bool, bool, bool, bool]:
    """Derive exact planner clock-branch predicates using identical arithmetic as `Oed2Planner.step()`.

    Returns `(post_infer_miss, deferred_for_budget, post_plan_miss, deadline_fallback_triggered)`.
    """
    post_infer_miss = (
        t_post_infer_s is not None
        and (float(t_post_infer_s) - float(t_start_monotonic_s)) * 1000.0 > float(deadline_budget_ms)
    )
    deferred_for_budget = (
        t_budget_check_s is not None
        and not post_infer_miss
        and bool(had_prior_decision)
        and (float(t_budget_check_s) - float(t_start_monotonic_s)) * 1000.0
        > float(defer_budget_frac) * float(deadline_budget_ms)
    )
    post_plan_miss = (
        t_post_plan_s is not None
        and not post_infer_miss
        and not deferred_for_budget
        and (float(t_post_plan_s) - float(t_start_monotonic_s)) * 1000.0 > float(deadline_budget_ms)
    )
    deadline_fallback_triggered = bool(post_infer_miss or post_plan_miss)
    return (
        bool(post_infer_miss),
        bool(deferred_for_budget),
        bool(post_plan_miss),
        deadline_fallback_triggered,
    )


@dataclass(frozen=True)
class TickClockWitness:
    """Structured per-tick monotonic clock witness for deterministic offline replay."""

    tick_index: int
    now_s: float
    config_digest: str
    publication_digest: str
    t_start_monotonic_s: float
    t_post_infer_s: float | None
    t_budget_check_s: float | None
    t_post_plan_s: float | None
    t_end_monotonic_s: float
    stage_labels: tuple[str, ...]
    deadline_budget_ms: float
    defer_budget_frac: float
    had_prior_decision: bool
    deadline_fallback_triggered: bool
    deferred_for_budget: bool
    clock_call_count: int
    external_wall_clock_authenticity: str = EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE

    def expected_stage_reads(self) -> tuple[tuple[str, float], ...]:
        """Return ordered `(stage, timestamp_s)` pairs implied by the non-None timestamp fields."""
        reads: list[tuple[str, float]] = [("t_start", float(self.t_start_monotonic_s))]
        if self.t_post_infer_s is not None:
            reads.append(("t_post_infer", float(self.t_post_infer_s)))
        if self.t_budget_check_s is not None:
            reads.append(("t_budget_check", float(self.t_budget_check_s)))
        if self.t_post_plan_s is not None:
            reads.append(("t_post_plan", float(self.t_post_plan_s)))
        reads.append(("t_end", float(self.t_end_monotonic_s)))
        return tuple(reads)

    def replay_stage_reads(self) -> tuple[tuple[str, float], ...]:
        """Return validated `(stage, timestamp_s)` pairs matching `stage_labels` 1-to-1."""
        implied = self.expected_stage_reads()
        implied_labels = tuple(s for s, _ in implied)
        if tuple(self.stage_labels) != implied_labels:
            raise ClockWitnessError(
                f"stage_labels_mismatch:tick={self.tick_index}:"
                f"recorded={self.stage_labels!r}:implied={implied_labels!r}"
            )
        if len(implied) != int(self.clock_call_count):
            raise ClockWitnessError(
                f"clock_call_count_mismatch:tick={self.tick_index}:"
                f"recorded={self.clock_call_count}:implied={len(implied)}"
            )
        return implied

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick_index": int(self.tick_index),
            "now_s": float(self.now_s),
            "config_digest": str(self.config_digest),
            "publication_digest": str(self.publication_digest),
            "t_start_monotonic_s": float(self.t_start_monotonic_s),
            "t_post_infer_s": (
                float(self.t_post_infer_s) if self.t_post_infer_s is not None else None
            ),
            "t_budget_check_s": (
                float(self.t_budget_check_s) if self.t_budget_check_s is not None else None
            ),
            "t_post_plan_s": (
                float(self.t_post_plan_s) if self.t_post_plan_s is not None else None
            ),
            "t_end_monotonic_s": float(self.t_end_monotonic_s),
            "stage_labels": list(self.stage_labels),
            "deadline_budget_ms": float(self.deadline_budget_ms),
            "defer_budget_frac": float(self.defer_budget_frac),
            "had_prior_decision": bool(self.had_prior_decision),
            "deadline_fallback_triggered": bool(self.deadline_fallback_triggered),
            "deferred_for_budget": bool(self.deferred_for_budget),
            "clock_call_count": int(self.clock_call_count),
            "external_wall_clock_authenticity": str(self.external_wall_clock_authenticity),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TickClockWitness:
        if not isinstance(raw, dict):
            raise ClockWitnessError(f"invalid_clock_witness_type:{type(raw).__name__}")
        required = {
            "tick_index",
            "now_s",
            "config_digest",
            "publication_digest",
            "t_start_monotonic_s",
            "t_post_infer_s",
            "t_budget_check_s",
            "t_post_plan_s",
            "t_end_monotonic_s",
            "stage_labels",
            "deadline_budget_ms",
            "defer_budget_frac",
            "had_prior_decision",
            "deadline_fallback_triggered",
            "deferred_for_budget",
            "clock_call_count",
            "external_wall_clock_authenticity",
        }
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise ClockWitnessError(f"missing_clock_witness_keys:{','.join(missing)}")
        extra = sorted(set(raw.keys()) - required)
        if extra:
            raise ClockWitnessError(f"unexpected_clock_witness_keys:{','.join(extra)}")

        raw_stages = raw["stage_labels"]
        if not isinstance(raw_stages, (list, tuple)) or not all(
            isinstance(s, str) for s in raw_stages
        ):
            raise ClockWitnessError("invalid_stage_labels_type")
        stage_labels = tuple(str(s) for s in raw_stages)
        for s in stage_labels:
            if s not in CLOCK_STAGE_RANK:
                raise ClockWitnessError(f"unknown_stage_label:{s}")

        cfg_d = raw["config_digest"]
        pub_d = raw["publication_digest"]
        auth = raw["external_wall_clock_authenticity"]
        if not isinstance(cfg_d, str) or not cfg_d:
            raise ClockWitnessError("invalid_config_digest")
        if not isinstance(pub_d, str) or not pub_d:
            raise ClockWitnessError("invalid_publication_digest")
        if auth != EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE:
            raise ClockWitnessError(f"invalid_external_wall_clock_authenticity:{auth!r}")

        return cls(
            tick_index=_strict_int_or_raise(raw["tick_index"], "tick_index"),
            now_s=_finite_float_or_raise(raw["now_s"], "now_s"),
            config_digest=cfg_d,
            publication_digest=pub_d,
            t_start_monotonic_s=_finite_float_or_raise(
                raw["t_start_monotonic_s"], "t_start_monotonic_s"
            ),
            t_post_infer_s=_opt_finite_float_or_raise(raw["t_post_infer_s"], "t_post_infer_s"),
            t_budget_check_s=_opt_finite_float_or_raise(
                raw["t_budget_check_s"], "t_budget_check_s"
            ),
            t_post_plan_s=_opt_finite_float_or_raise(raw["t_post_plan_s"], "t_post_plan_s"),
            t_end_monotonic_s=_finite_float_or_raise(raw["t_end_monotonic_s"], "t_end_monotonic_s"),
            stage_labels=stage_labels,
            deadline_budget_ms=_finite_float_or_raise(
                raw["deadline_budget_ms"], "deadline_budget_ms"
            ),
            defer_budget_frac=_finite_float_or_raise(
                raw["defer_budget_frac"], "defer_budget_frac"
            ),
            had_prior_decision=_strict_bool_or_raise(
                raw["had_prior_decision"], "had_prior_decision"
            ),
            deadline_fallback_triggered=_strict_bool_or_raise(
                raw["deadline_fallback_triggered"], "deadline_fallback_triggered"
            ),
            deferred_for_budget=_strict_bool_or_raise(
                raw["deferred_for_budget"], "deferred_for_budget"
            ),
            clock_call_count=_strict_int_or_raise(raw["clock_call_count"], "clock_call_count"),
            external_wall_clock_authenticity=auth,
        )


def build_tick_clock_witness(
    *,
    tick_index: int,
    now_s: float,
    config_digest: str,
    publication_digest: str,
    t_start_monotonic_s: float,
    t_post_infer_s: float | None,
    t_budget_check_s: float | None,
    t_post_plan_s: float | None,
    t_end_monotonic_s: float,
    stage_labels: Sequence[str],
    deadline_budget_ms: float,
    defer_budget_frac: float = DEFAULT_DEFER_BUDGET_FRAC,
    had_prior_decision: bool = False,
) -> TickClockWitness:
    """Build a canonical `TickClockWitness` with branch predicates derived identically to `step()`."""
    _, deferred, _, fb_triggered = derive_clock_branch_predicates(
        t_start_monotonic_s=t_start_monotonic_s,
        t_post_infer_s=t_post_infer_s,
        t_budget_check_s=t_budget_check_s,
        t_post_plan_s=t_post_plan_s,
        deadline_budget_ms=deadline_budget_ms,
        defer_budget_frac=defer_budget_frac,
        had_prior_decision=had_prior_decision,
    )
    labels = tuple(str(s) for s in stage_labels)
    return TickClockWitness(
        tick_index=int(tick_index),
        now_s=float(now_s),
        config_digest=str(config_digest),
        publication_digest=str(publication_digest),
        t_start_monotonic_s=float(t_start_monotonic_s),
        t_post_infer_s=float(t_post_infer_s) if t_post_infer_s is not None else None,
        t_budget_check_s=float(t_budget_check_s) if t_budget_check_s is not None else None,
        t_post_plan_s=float(t_post_plan_s) if t_post_plan_s is not None else None,
        t_end_monotonic_s=float(t_end_monotonic_s),
        stage_labels=labels,
        deadline_budget_ms=float(deadline_budget_ms),
        defer_budget_frac=float(defer_budget_frac),
        had_prior_decision=bool(had_prior_decision),
        deadline_fallback_triggered=bool(fb_triggered),
        deferred_for_budget=bool(deferred),
        clock_call_count=len(labels),
        external_wall_clock_authenticity=EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE,
    )


class RecordedClock:
    """Fail-closed staged monotonic clock replayer bound to per-tick `TickClockWitness` records.

    Enforces:
    - Exact 1-to-1 tick alignment (`tick_index`, `now_s`, `config_digest`, `publication_digest`).
    - Exact ordered stage matching (`read_stage(stage)` fails on wrong/swapped/missing/extra reads).
    - Exact full consumption per tick (`end_tick`) and across the entire run (`assert_fully_consumed`),
      immediately rejecting unused trailing witnesses.
    """

    def __init__(
        self,
        witnesses: Sequence[TickClockWitness],
        *,
        expected_config_digest: str | None = None,
        now_tol_s: float = 1e-9,
    ) -> None:
        self._witnesses: tuple[TickClockWitness, ...] = tuple(witnesses)
        self._expected_config_digest = expected_config_digest
        self._now_tol_s = float(now_tol_s)
        self._tick_cursor: int = 0
        self._active_witness: TickClockWitness | None = None
        self._active_reads: tuple[tuple[str, float], ...] = ()
        self._stage_cursor: int = 0
        self.total_reads_consumed: int = 0

    @property
    def consumed_ticks(self) -> int:
        return self._tick_cursor

    @property
    def total_witnesses(self) -> int:
        return len(self._witnesses)

    def reset(self) -> None:
        self._tick_cursor = 0
        self._active_witness = None
        self._active_reads = ()
        self._stage_cursor = 0
        self.total_reads_consumed = 0

    def begin_tick(
        self,
        *,
        tick_index: int,
        now_s: float,
        config_digest: str | None = None,
        publication_digest: str | None = None,
    ) -> None:
        if self._active_witness is not None:
            raise ClockWitnessError(
                f"unclosed_previous_tick:{self._active_witness.tick_index}"
            )
        if self._tick_cursor >= len(self._witnesses):
            raise ClockWitnessError(
                f"clock_witness_exhausted:tick={tick_index}:available={len(self._witnesses)}"
            )
        w = self._witnesses[self._tick_cursor]
        if w.tick_index != int(tick_index):
            raise ClockWitnessError(
                f"tick_index_mismatch:expected={tick_index}:recorded={w.tick_index}"
            )
        if not math.isfinite(now_s) or abs(w.now_s - float(now_s)) > self._now_tol_s:
            raise ClockWitnessError(
                f"tick_now_s_mismatch:tick={tick_index}:expected={now_s}:recorded={w.now_s}"
            )
        if (
            self._expected_config_digest is not None
            and w.config_digest != self._expected_config_digest
        ):
            raise ClockWitnessError(
                f"config_digest_mismatch:tick={tick_index}:"
                f"expected={self._expected_config_digest}:recorded={w.config_digest}"
            )
        if config_digest is not None and w.config_digest != config_digest:
            raise ClockWitnessError(
                f"runtime_config_digest_mismatch:tick={tick_index}:"
                f"expected={config_digest}:recorded={w.config_digest}"
            )
        if publication_digest is not None and w.publication_digest != publication_digest:
            raise ClockWitnessError(
                f"publication_digest_mismatch:tick={tick_index}:"
                f"expected={publication_digest}:recorded={w.publication_digest}"
            )

        reads = w.replay_stage_reads()
        self._active_witness = w
        self._active_reads = reads
        self._stage_cursor = 0

    def read_stage(self, stage: str) -> float:
        if self._active_witness is None:
            raise ClockWitnessError(f"clock_read_outside_tick:stage={stage}")
        if self._stage_cursor >= len(self._active_reads):
            raise ClockWitnessError(
                f"excess_clock_read:tick={self._active_witness.tick_index}:stage={stage}"
            )
        expected_stage, val = self._active_reads[self._stage_cursor]
        if expected_stage != stage:
            raise ClockWitnessError(
                f"clock_stage_mismatch:tick={self._active_witness.tick_index}:"
                f"expected_recorded={expected_stage}:requested={stage}"
            )
        self._stage_cursor += 1
        self.total_reads_consumed += 1
        return float(val)

    def end_tick(self) -> None:
        if self._active_witness is None:
            raise ClockWitnessError("end_tick_without_active_tick")
        if self._stage_cursor != len(self._active_reads):
            remaining = [s for s, _ in self._active_reads[self._stage_cursor :]]
            raise ClockWitnessError(
                f"unconsumed_clock_stages:tick={self._active_witness.tick_index}:"
                f"remaining={remaining!r}"
            )
        self._active_witness = None
        self._active_reads = ()
        self._stage_cursor = 0
        self._tick_cursor += 1

    def assert_fully_consumed(self, *, expected_tick_count: int | None = None) -> None:
        if self._active_witness is not None:
            raise ClockWitnessError(f"unclosed_tick_at_end:{self._active_witness.tick_index}")
        if self._tick_cursor != len(self._witnesses):
            raise ClockWitnessError(
                f"unused_trailing_clock_witnesses:"
                f"consumed={self._tick_cursor}:total={len(self._witnesses)}"
            )
        if expected_tick_count is not None and self._tick_cursor != int(expected_tick_count):
            raise ClockWitnessError(
                f"tick_count_mismatch:consumed={self._tick_cursor}:expected={expected_tick_count}"
            )

    def __call__(self) -> float:
        raise ClockWitnessError(
            "RecordedClock forbids unstaged calls; planner must invoke read_stage(stage)"
        )


def validate_clock_witnesses(
    witnesses: Sequence[TickClockWitness | dict[str, Any]],
    *,
    expected_deadline_budget_ms: float,
    expected_defer_budget_frac: float = DEFAULT_DEFER_BUDGET_FRAC,
    expected_tick_count: int | None = None,
    expected_now_s_seq: Sequence[float] | None = None,
    expected_config_digest: str | None = None,
    expected_publication_digests: Sequence[str] | None = None,
    decision_records: Sequence[dict[str, Any]] | None = None,
    max_fallback_rate: float = 0.01,
    max_consecutive_fallbacks: int = 3,
    max_defer_rate: float = 0.02,
) -> dict[str, Any]:
    """Audit structural integrity, stage validity, predicate parity, and operational diagnostics.

    Explicitly separates:
    - `structural_valid`: exact count, tick/time/digest binding, monotonicity, stage order,
      and identical branch-predicate parity.
    - `policy_diagnostics_ok`: operational fallback/defer rate diagnostics ONLY (never an
      authenticity proof!).
    - `external_wall_clock_authenticity`: always `"unverified_offline"`.
    """
    structural_failures: list[dict[str, Any]] = []
    policy_warnings: list[dict[str, Any]] = []
    parsed: list[TickClockWitness] = []

    if expected_tick_count is not None and len(witnesses) != int(expected_tick_count):
        structural_failures.append(
            {
                "tick_index": None,
                "reason": "clock_witness_count_mismatch",
                "recorded": len(witnesses),
                "expected": int(expected_tick_count),
            }
        )
    if expected_now_s_seq is not None and len(witnesses) != len(expected_now_s_seq):
        structural_failures.append(
            {
                "tick_index": None,
                "reason": "expected_now_s_seq_length_mismatch",
                "recorded": len(witnesses),
                "expected": len(expected_now_s_seq),
            }
        )
    if (
        expected_publication_digests is not None
        and len(witnesses) != len(expected_publication_digests)
    ):
        structural_failures.append(
            {
                "tick_index": None,
                "reason": "expected_publication_digests_length_mismatch",
                "recorded": len(witnesses),
                "expected": len(expected_publication_digests),
            }
        )
    if decision_records is not None and len(witnesses) != len(decision_records):
        structural_failures.append(
            {
                "tick_index": None,
                "reason": "decision_records_length_mismatch",
                "recorded": len(witnesses),
                "expected": len(decision_records),
            }
        )

    for idx, raw in enumerate(witnesses):
        raw_payload: Any = (
            {f.name: getattr(raw, f.name) for f in fields(raw)}
            if isinstance(raw, TickClockWitness)
            else raw
        )
        try:
            parsed.append(TickClockWitness.from_dict(raw_payload))
        except ClockWitnessError as exc:
            structural_failures.append(
                {
                    "tick_index": idx,
                    "reason": str(exc),
                }
            )

    prev_end = -math.inf
    n_fallbacks = 0
    n_defers = 0
    cur_consec = 0
    max_consec = 0

    for i, w in enumerate(parsed):
        if w.tick_index != i:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "non_sequential_tick_index",
                    "recorded": w.tick_index,
                }
            )
        if expected_now_s_seq is not None and i < len(expected_now_s_seq):
            exp_now = float(expected_now_s_seq[i])
            if abs(w.now_s - exp_now) > 1e-9:
                structural_failures.append(
                    {
                        "tick_index": i,
                        "reason": "witness_now_s_mismatch",
                        "recorded": w.now_s,
                        "expected": exp_now,
                    }
                )
        if expected_config_digest is not None and w.config_digest != expected_config_digest:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "witness_config_digest_mismatch",
                    "recorded": w.config_digest,
                    "expected": expected_config_digest,
                }
            )
        if expected_publication_digests is not None and i < len(expected_publication_digests):
            exp_pub = str(expected_publication_digests[i])
            if w.publication_digest != exp_pub:
                structural_failures.append(
                    {
                        "tick_index": i,
                        "reason": "witness_publication_digest_mismatch",
                        "recorded": w.publication_digest,
                        "expected": exp_pub,
                    }
                )
        if abs(w.deadline_budget_ms - float(expected_deadline_budget_ms)) > 1e-9:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "deadline_budget_ms_mismatch",
                    "recorded": w.deadline_budget_ms,
                    "expected": float(expected_deadline_budget_ms),
                }
            )
        if abs(w.defer_budget_frac - float(expected_defer_budget_frac)) > 1e-9:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "defer_budget_frac_mismatch",
                    "recorded": w.defer_budget_frac,
                    "expected": float(expected_defer_budget_frac),
                }
            )
        if w.external_wall_clock_authenticity != EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "invalid_external_wall_clock_authenticity",
                    "recorded": w.external_wall_clock_authenticity,
                }
            )

        if (i == 0 or w.tick_index == 0) and w.had_prior_decision:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "had_prior_decision_true_on_first_tick",
                }
            )

        # Stage-presence & strict ordering invariants
        if w.t_budget_check_s is not None and w.t_post_infer_s is None:
            structural_failures.append(
                {"tick_index": i, "reason": "budget_check_without_post_infer"}
            )
        if w.t_post_plan_s is not None and (
            w.t_post_infer_s is None or w.t_budget_check_s is None
        ):
            structural_failures.append(
                {"tick_index": i, "reason": "post_plan_without_prior_stages"}
            )

        try:
            reads = w.replay_stage_reads()
        except ClockWitnessError as exc:
            structural_failures.append({"tick_index": i, "reason": str(exc)})
            continue

        ts_seq = [ts for _, ts in reads]
        if ts_seq[0] < prev_end - 1e-12:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "cross_tick_clock_regression",
                    "t_start": ts_seq[0],
                    "prev_t_end": prev_end,
                }
            )
        for j in range(1, len(ts_seq)):
            if ts_seq[j] < ts_seq[j - 1] - 1e-12:
                structural_failures.append(
                    {
                        "tick_index": i,
                        "reason": "intra_tick_clock_regression",
                        "stage": reads[j][0],
                        "prev": ts_seq[j - 1],
                        "cur": ts_seq[j],
                    }
                )
        prev_end = ts_seq[-1]

        # Exact branch-predicate parity using shared helper
        post_infer_miss, exp_defer, _, exp_fb = derive_clock_branch_predicates(
            t_start_monotonic_s=w.t_start_monotonic_s,
            t_post_infer_s=w.t_post_infer_s,
            t_budget_check_s=w.t_budget_check_s,
            t_post_plan_s=w.t_post_plan_s,
            deadline_budget_ms=w.deadline_budget_ms,
            defer_budget_frac=w.defer_budget_frac,
            had_prior_decision=w.had_prior_decision,
        )
        if post_infer_miss and (w.t_budget_check_s is not None or w.t_post_plan_s is not None):
            structural_failures.append(
                {"tick_index": i, "reason": "extra_stages_after_post_infer_deadline_miss"}
            )
        if exp_defer and w.t_post_plan_s is not None:
            structural_failures.append(
                {"tick_index": i, "reason": "post_plan_present_after_budget_deferral"}
            )
        if w.deadline_fallback_triggered != exp_fb:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "deadline_fallback_flag_inconsistent_with_timestamps",
                    "recorded": w.deadline_fallback_triggered,
                    "timestamp_implied": exp_fb,
                }
            )
        if w.deferred_for_budget != exp_defer:
            structural_failures.append(
                {
                    "tick_index": i,
                    "reason": "deferred_for_budget_flag_inconsistent_with_timestamps",
                    "recorded": w.deferred_for_budget,
                    "timestamp_implied": exp_defer,
                }
            )

        if decision_records is not None and i < len(decision_records):
            dr = decision_records[i]
            if not isinstance(dr, dict):
                structural_failures.append(
                    {
                        "tick_index": i,
                        "reason": "invalid_decision_record_entry",
                    }
                )
            else:
                rec_fb = bool(dr.get("fallback_used", False))
                if rec_fb != w.deadline_fallback_triggered:
                    structural_failures.append(
                        {
                            "tick_index": i,
                            "reason": "decision_record_fallback_mismatch_with_clock_witness",
                            "decision_record_fallback_used": rec_fb,
                            "witness_deadline_fallback_triggered": w.deadline_fallback_triggered,
                        }
                    )
                if "deadline_fallback_triggered" in dr:
                    dr_dfb = dr["deadline_fallback_triggered"]
                    if not isinstance(dr_dfb, bool) or dr_dfb != w.deadline_fallback_triggered:
                        structural_failures.append(
                            {
                                "tick_index": i,
                                "reason": "decision_record_deadline_fallback_triggered_mismatch",
                                "decision_record_deadline_fallback_triggered": dr_dfb,
                                "witness_deadline_fallback_triggered": w.deadline_fallback_triggered,
                            }
                        )
                if "deferred_for_budget" in dr:
                    dr_def = dr["deferred_for_budget"]
                    if not isinstance(dr_def, bool) or dr_def != w.deferred_for_budget:
                        structural_failures.append(
                            {
                                "tick_index": i,
                                "reason": "decision_record_deferred_for_budget_mismatch",
                                "decision_record_deferred_for_budget": dr_def,
                                "witness_deferred_for_budget": w.deferred_for_budget,
                            }
                        )
                if w.deferred_for_budget and bool(dr.get("replanned", False)):
                    structural_failures.append(
                        {
                            "tick_index": i,
                            "reason": "decision_record_replanned_despite_budget_deferral",
                        }
                    )

        if w.deadline_fallback_triggered:
            n_fallbacks += 1
            cur_consec += 1
            max_consec = max(max_consec, cur_consec)
        else:
            cur_consec = 0
        if w.deferred_for_budget:
            n_defers += 1

    n_total = max(len(parsed), 1)
    fb_rate = n_fallbacks / n_total
    defer_rate = n_defers / n_total
    if fb_rate > max_fallback_rate:
        policy_warnings.append(
            {
                "reason": "fallback_rate_exceeded",
                "fallback_count": n_fallbacks,
                "ticks": len(parsed),
                "fallback_rate": fb_rate,
                "max_fallback_rate": max_fallback_rate,
            }
        )
    if max_consec > max_consecutive_fallbacks:
        policy_warnings.append(
            {
                "reason": "consecutive_fallbacks_exceeded",
                "max_consecutive_fallbacks": max_consec,
                "limit": max_consecutive_fallbacks,
            }
        )
    if defer_rate > max_defer_rate:
        policy_warnings.append(
            {
                "reason": "defer_rate_exceeded",
                "defer_count": n_defers,
                "ticks": len(parsed),
                "defer_rate": defer_rate,
                "max_defer_rate": max_defer_rate,
            }
        )

    return {
        "structural_valid": len(structural_failures) == 0,
        "structural_failures": structural_failures,
        "policy_diagnostics_ok": len(policy_warnings) == 0,
        "policy_diagnostic_warnings": policy_warnings,
        "external_wall_clock_authenticity": EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE,
        "authenticity_note": (
            "Offline replay verifies deterministic decision consequence given recorded timestamps; "
            "external wall-clock authenticity is unverified_offline. Rate/consecutive caps are "
            "operational diagnostics only, never authenticity proofs."
        ),
        "ticks_audited": len(parsed),
        "fallback_count": n_fallbacks,
        "defer_count": n_defers,
        "fallback_rate": fb_rate,
        "defer_rate": defer_rate,
        "max_consecutive_fallbacks": max_consec,
    }


__all__ = [
    "CLOCK_CONFIG_DIGEST_SCHEMA_VERSION",
    "CLOCK_DIGEST_SCHEMA_VERSION",
    "CLOCK_PUBLICATION_DIGEST_SCHEMA_VERSION",
    "CLOCK_STAGE_ORDER",
    "CLOCK_STAGE_RANK",
    "DEFAULT_DEFER_BUDGET_FRAC",
    "EXTERNAL_WALL_CLOCK_AUTHENTICITY_OFFLINE",
    "ClockStageName",
    "ClockWitnessError",
    "RecordedClock",
    "TickClockWitness",
    "build_tick_clock_witness",
    "compute_clock_config_digest",
    "compute_tick_publication_digest",
    "derive_clock_branch_predicates",
    "validate_clock_witnesses",
]
