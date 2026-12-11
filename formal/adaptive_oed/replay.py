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
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .contracts import (
    AssemblyPriorSpec,
    ControllerProtocol,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    QualityFlag,
)
from .evaluator import extract_assembly_parameter_summary
from .inference import (
    NoiseModelConfig,
    SequentialBayesianEstimator,
    build_default_prior,
)
from .planner import Oed2Planner, PlannerConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_SRC = _REPO_ROOT / "python" / "src"
_OFF_AB_STATUS = "Unknown (offline shadow-mode replay only; zero hardware access)"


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


def _deserialize_plant_state(raw: dict[str, Any]) -> PlantState:
    return PlantState(
        now_s=float(raw["now_s"]),
        last_applied_power_w=float(raw["last_applied_power_w"]),
        power_a_w=float(raw["power_a_w"]),
        power_b_w=float(raw["power_b_w"]),
        t2_latest_k=None if raw.get("t2_latest_k") is None else float(raw["t2_latest_k"]),
        t1_latest_k=None if raw.get("t1_latest_k") is None else float(raw["t1_latest_k"]),
        tf_top_latest_k=None if raw.get("tf_top_latest_k") is None else float(raw["tf_top_latest_k"]),
        tf_mid_latest_k=None if raw.get("tf_mid_latest_k") is None else float(raw["tf_mid_latest_k"]),
        tf_bot_latest_k=None if raw.get("tf_bot_latest_k") is None else float(raw["tf_bot_latest_k"]),
        t_screen_latest_k=None if raw.get("t_screen_latest_k") is None else float(raw["t_screen_latest_k"]),
        heater_temp_est_k=None if raw.get("heater_temp_est_k") is None else float(raw["heater_temp_est_k"]),
        virtual_body_t_k=None if raw.get("virtual_body_t_k") is None else float(raw["virtual_body_t_k"]),
        energy_delivered_j=float(raw.get("energy_delivered_j", 0.0)),
        done=bool(raw.get("done", False)),
    )


def _deserialize_input_event(raw: dict[str, Any]) -> InputEvent:
    val_raw = raw.get("value")
    val = float("nan") if val_raw is None else float(val_raw)
    quality_raw = str(raw.get("quality", "good"))
    quality: QualityFlag = (
        quality_raw if quality_raw in ("good", "suspect", "bad") else "bad"  # type: ignore[assignment]
    )
    return InputEvent(
        channel=str(raw["channel"]),
        conversion_id=int(raw["conversion_id"]),
        sample_time_s=float(raw["sample_time_s"]),
        available_time_s=float(raw["available_time_s"]),
        aperture_s=float(raw["aperture_s"]),
        value=val,
        unit=str(raw["unit"]),
        quality=quality,
        calibration_id=str(raw.get("calibration_id", "nominal_dt670")),
        source_id=str(raw.get("source_id", "sim_plant")),
    )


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


def _deserialize_planner_config(raw: dict[str, Any] | None) -> PlannerConfig | None:
    if not raw:
        return None
    valid_names = {f.name for f in fields(PlannerConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    return PlannerConfig(**filtered)


def save_trace_bundle(
    path: str | Path,
    *,
    config: PlantConfig,
    trace: list[dict[str, Any]],
    scenario_id: str = "",
    controller_name: str = "B3_oed2",
    planner_config: PlannerConfig | None = None,
) -> Path:
    """Write a self-contained replayable JSON trace bundle."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "schema_version": "oed2_trace_v1",
        "scenario_id": str(scenario_id),
        "controller_name": str(controller_name),
        "config": asdict(config),
        "planner_config": asdict(planner_config) if planner_config is not None else None,
        "ticks": trace,
    }
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return out_path


def load_trace_bundle(path: str | Path) -> dict[str, Any]:
    """Load a trace JSON bundle (or bare tick list) from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {
            "schema_version": "oed2_trace_v1",
            "scenario_id": "",
            "controller_name": "B3_oed2",
            "config": asdict(PlantConfig()),
            "planner_config": None,
            "ticks": raw,
        }
    if not isinstance(raw, dict) or "ticks" not in raw:
        raise ValueError(f"Invalid trace bundle format in {path}: expected dict with 'ticks' or list")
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


def replay_trace(
    trace: list[dict[str, Any]],
    config: PlantConfig,
    *,
    controller: ControllerProtocol | None = None,
    planner_config: PlannerConfig | None = None,
    max_mismatches: int = 20,
) -> ReplayResult:
    """Replay recorded per-tick `ObservationLedger` stream and verify bit-for-bit action equality.

    Asserts exact equality of `power_w`, `menu_id`, `stopping_status`, and
    `window_duration_s` on every tick (wall-clock `tick_ms` is excluded).
    """
    if controller is None:
        controller = Oed2Planner(
            planner_config=planner_config,
            clock_fn=lambda: 0.0,
        )

    ledger = ObservationLedger()
    controller.reset(config)
    mismatches: list[dict[str, Any]] = []

    for idx, row in enumerate(trace):
        state = _deserialize_plant_state(row["state"])
        raw_events = [_deserialize_input_event(ev) for ev in row.get("raw_events", [])]
        new_events = ledger.ingest(raw_events, state.now_s)
        action = controller.step(state, new_events, ledger)

        rec_act = row["action"]
        rep_power = float(action.power_w)
        rep_menu = str(action.menu_id)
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

        rec_power = float(rec_act["power_w"])
        rec_menu = str(rec_act["menu_id"])
        rec_stop = str(rec_act["stopping_status"])
        rec_win_dur = (
            None
            if rec_act.get("window_duration_s") is None
            else float(rec_act["window_duration_s"])
        )

        diffs: dict[str, dict[str, Any]] = {}
        if not _exact_float_eq(rep_power, rec_power):
            diffs["power_w"] = {"recorded": rec_power, "replayed": rep_power}
        if rep_menu != rec_menu:
            diffs["menu_id"] = {"recorded": rec_menu, "replayed": rep_menu}
        if rep_stop != rec_stop:
            diffs["stopping_status"] = {"recorded": rec_stop, "replayed": rep_stop}
        if not _exact_float_eq(rep_win_dur, rec_win_dur):
            diffs["window_duration_s"] = {"recorded": rec_win_dur, "replayed": rep_win_dur}

        rec_uniq = row.get("ledger_unique_count")
        if rec_uniq is not None and int(rec_uniq) != ledger.unique_count:
            diffs["ledger_unique_count"] = {
                "recorded": int(rec_uniq),
                "replayed": ledger.unique_count,
            }
        rec_dup = row.get("ledger_duplicate_count")
        if rec_dup is not None and int(rec_dup) != ledger.duplicate_count:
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

    return ReplayResult(
        passed=len(mismatches) == 0,
        total_ticks=len(trace),
        mismatches=tuple(mismatches),
        unique_conversions=ledger.unique_count,
        duplicate_polls_ignored=ledger.duplicate_count,
        controller_name=str(getattr(controller, "name", controller.__class__.__name__)),
    )


def replay_trace_file(path: str | Path) -> ReplayResult:
    """Load a trace JSON bundle and verify exact bit-for-bit replay through `Oed2Planner`."""
    bundle = load_trace_bundle(path)
    config = _deserialize_plant_config(bundle.get("config"))
    planner_cfg = _deserialize_planner_config(bundle.get("planner_config"))
    return replay_trace(
        bundle["ticks"],
        config,
        planner_config=planner_cfg,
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


def _check_passport_forbids_tf_check(passport: dict[str, Any]) -> None:
    """Refuse any passport that assigns reserved diagnostic channel `Tf_check` to estimation."""
    bad_refs: list[str] = []

    def _is_tf_check(ch: Any) -> bool:
        return isinstance(ch, str) and ch.strip().lower() == "tf_check"

    for part in passport.get("parts", []):
        if _is_tf_check(part.get("temperature_channel")):
            bad_refs.append(f"parts.{part.get('id')}.temperature_channel")

    temps = passport.get("temperatures", {}) or {}
    for role in ("Tf", "T2", "T1"):
        if _is_tf_check(temps.get(role)):
            bad_refs.append(f"temperatures.{role}")
    for scr in temps.get("screens", []) or []:
        if _is_tf_check(scr):
            bad_refs.append("temperatures.screens")

    bg = passport.get("background", {}) or {}
    for idx, term in enumerate(bg.get("radiation", []) or []):
        if _is_tf_check(term.get("screen")):
            bad_refs.append(f"background.radiation[{idx}].screen")
    for idx, term in enumerate(bg.get("conduction", []) or []):
        if _is_tf_check(term.get("warm_channel")):
            bad_refs.append(f"background.conduction[{idx}].warm_channel")

    unc = passport.get("uncertainty", {}) or {}
    for par in unc.get("parameters", []) or []:
        targets = par.get("targets") or ([par["target"]] if "target" in par else [])
        for t in targets:
            if isinstance(t, str) and "tf_check" in t.lower():
                bad_refs.append(f"uncertainty.{par.get('name')}:{t}")

    if bad_refs:
        raise ValueError(
            "Tf_check_forbidden_in_passport: reserved diagnostic channel referenced in "
            + ", ".join(bad_refs)
        )


def _reconstruct_branch_power_events(
    *,
    journal: dict[str, Any],
    passport: dict[str, Any],
    filtered_records: list[dict[str, Any]],
) -> tuple[list[InputEvent], dict[str, list[float]]]:
    """Causally reconstruct `P_b = s_b * U_b * I_b` with `previous` hold and `bad` propagation.

    Returns `(power_events, branch_bad_times_by_out_channel)`.
    Rejects negative dissipative heater power (`P < -1e-6 W`).
    """
    channels_meta = journal["channels"]
    branches = passport["branches"]
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for rec in filtered_records:
        by_ch.setdefault(rec["channel"], []).append(rec)
    for recs in by_ch.values():
        recs.sort(key=lambda r: float(r["t_s"]))

    per_branch_series: list[tuple[str, list[tuple[float, float, float, float, QualityFlag]]]] = []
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

        u_recs = by_ch.get(u_ch, [])
        i_recs = by_ch.get(i_ch, [])
        u_idx = 0
        i_idx = 0
        cur_u: dict[str, Any] | None = None
        cur_i: dict[str, Any] | None = None
        series: list[tuple[float, float, float, float, QualityFlag]] = []

        while u_idx < len(u_recs) or i_idx < len(i_recs):
            t_u = float(u_recs[u_idx]["t_s"]) if u_idx < len(u_recs) else math.inf
            t_i = float(i_recs[i_idx]["t_s"]) if i_idx < len(i_recs) else math.inf
            t_now = min(t_u, t_i)
            if t_u <= t_now + 1e-12:
                cur_u = u_recs[u_idx]
                u_idx += 1
            if t_i <= t_now + 1e-12:
                cur_i = i_recs[i_idx]
                i_idx += 1
            if cur_u is None or cur_i is None:
                continue

            avail_t = max(
                t_now,
                float(cur_u["available_at_s"]),
                float(cur_i["available_at_s"]),
            )
            ap_u = max(0.0, float(cur_u["aperture_end_s"]) - float(cur_u["aperture_start_s"]))
            ap_i = max(0.0, float(cur_i["aperture_end_s"]) - float(cur_i["aperture_start_s"]))
            ap_s = max(ap_u, ap_i)

            u_ok = (
                cur_u.get("quality") == "good"
                and cur_u.get("value") is not None
                and math.isfinite(float(cur_u["value"]))
            )
            i_ok = (
                cur_i.get("quality") == "good"
                and cur_i.get("value") is not None
                and math.isfinite(float(cur_i["value"]))
            )
            if not (u_ok and i_ok):
                series.append((t_now, avail_t, ap_s, float("nan"), "bad"))
                continue

            p_w = float(sign) * float(cur_u["value"]) * float(cur_i["value"])
            if p_w < -1e-6:
                raise ValueError(
                    f"negative_dissipative_heater_power_check_polarity: "
                    f"branch={br['id']} P={p_w:.6f} W at t={t_now:.3f} s"
                )
            p_w = max(0.0, p_w)
            series.append((t_now, avail_t, ap_s, p_w, "good"))

        per_branch_series.append((str(br["id"]), series))

    events: list[InputEvent] = []
    bad_times: dict[str, list[float]] = {}

    if len(per_branch_series) <= 2:
        out_names = ("P_a", "P_b")
        for b_idx, (br_id, series) in enumerate(per_branch_series):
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
        # >2 branches: causally combine into P_total with right-held values and bad propagation
        out_ch = "P_total"
        bad_times[out_ch] = []
        cursors = [0] * len(per_branch_series)
        cur_vals: list[tuple[float, float, float, float, QualityFlag] | None] = [None] * len(per_branch_series)
        conv_id = 0
        while any(cursors[i] < len(per_branch_series[i][1]) for i in range(len(per_branch_series))):
            next_t = min(
                per_branch_series[i][1][cursors[i]][0]
                for i in range(len(per_branch_series))
                if cursors[i] < len(per_branch_series[i][1])
            )
            for i in range(len(per_branch_series)):
                ser = per_branch_series[i][1]
                if cursors[i] < len(ser) and ser[cursors[i]][0] <= next_t + 1e-12:
                    cur_vals[i] = ser[cursors[i]]
                    cursors[i] += 1
            if any(v is None for v in cur_vals):
                continue
            avail_t = max(next_t, *(v[1] for v in cur_vals if v is not None))
            ap_s = max(v[2] for v in cur_vals if v is not None)
            if any(v[4] != "good" for v in cur_vals if v is not None):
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


def _build_channel_map(passport: dict[str, Any], journal: dict[str, Any]) -> dict[str, str]:
    """Map public `journal v1` temperature channel names onto canonical OED2 channels."""
    cmap: dict[str, str] = {}
    temps = passport.get("temperatures", {}) or {}
    if temps.get("T2"):
        cmap[str(temps["T2"])] = "T2"
    if temps.get("T1"):
        cmap[str(temps["T1"])] = "T1"
    screens = temps.get("screens") or []
    if screens:
        cmap[str(screens[0])] = "T_screen"

    # Fixture channels from passport parts & nominal Tf
    tf_ref = temps.get("Tf")
    for ch in journal.get("channels", {}):
        low = ch.strip().lower()
        if low == "tf_check":
            continue
        if ch in cmap:
            continue
        if low in ("tf_hot", "tf_top"):
            cmap[ch] = "Tf_top"
        elif low in ("tf_mid", "tf"):
            cmap[ch] = "Tf_mid"
        elif low in ("tf_tail", "tf_bot"):
            cmap[ch] = "Tf_bot"
        elif low in ("t_screen", "screen", "t_screen_1") and "T_screen" not in cmap.values():
            cmap[ch] = "T_screen"

    if tf_ref and str(tf_ref) not in cmap and str(tf_ref).strip().lower() != "tf_check":
        cmap[str(tf_ref)] = "Tf_mid"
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


def _audit_channel_gaps_and_bads(
    journal: dict[str, Any],
    filtered_records: list[dict[str, Any]],
    channel_map: dict[str, str],
    power_bad_times: dict[str, list[float]],
) -> tuple[list[tuple[str, float, float]], list[tuple[str, float]]]:
    """Identify inter-sample gaps > `max_gap_s` and `bad` record timestamps on mapped channels."""
    channels_meta = journal["channels"]
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for rec in filtered_records:
        by_ch.setdefault(rec["channel"], []).append(rec)

    gaps: list[tuple[str, float, float]] = []
    bads: list[tuple[str, float]] = []
    for orig_ch, canon_ch in channel_map.items():
        if canon_ch not in ("T2", "Tf_top", "Tf_mid", "Tf_bot", "T_screen"):
            continue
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


def _render_shadow_markdown(summary: dict[str, Any]) -> str:
    """Render concise researcher shadow-mode Markdown report."""
    lines: list[str] = [
        f"# OED2 Shadow-Mode Replay Report — `{summary['run_id']}`",
        "",
    ]
    if summary.get("provisional_stamp"):
        lines.append(f"> **WARNING: `{summary['provisional_stamp']}`** — Passport had unconfirmed `mass_kg: null` or `model: null` parts; run used provisional prior masses only.")
        lines.append("")

    lines.extend(
        [
            f"- **Assembly ID:** `{summary['assembly_id']}`",
            f"- **Origin Kind:** `{summary['origin_kind']}` | **Passport Status:** `{summary['passport_status']}`",
            f"- **Background Status:** `{summary['background_status']}` | **Field Correction:** `{summary['field_correction_status']}`",
            f"- **Q2 / q_c Qualification:** `{summary['q2_qualification']}` / `{summary['qc_qualification']}`",
            f"- **Unvalidated Aperture:** `{summary['unvalidated_aperture']}`",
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

    cf = summary.get("contact_flow_comparison", {}) or {}
    lines.extend(
        [
            "",
            "## 4. Side-by-Side `tools.contact_flow.analyze` Cross-Check",
            f"- `contact_flow` total windows: **{cf.get('total_windows', 0)}** (determined: {cf.get('determined_windows', 0)}, with measurable combination `(E_h - dH_obj)/L`: {cf.get('measurable_combination_windows', 0)})",
            f"- Paired OED2 vs `contact_flow` windows: **{cf.get('paired_windows', 0)}**",
            f"- Median `|(q_c - B_obj)_OED2 - (E_h - dH_obj)/L_cf|`: **{cf.get('median_abs_diff_measurable_comb_w')}** W",
            f"- Max `|(q_c - B_obj)_OED2 - (E_h - dH_obj)/L_cf|`: **{cf.get('max_abs_diff_measurable_comb_w')}** W",
            "",
        ]
    )
    return "\n".join(lines)


def run_journal_shadow_replay_objects(
    journal: dict[str, Any],
    passport: dict[str, Any],
    output_dir: str | Path,
    *,
    cooldown_end_s: float | None = None,
    exclude_intervals: str | list[list[float]] | list[tuple[float, float]] | None = None,
    target_window_s: float = 12.0,
    provisional_prior_masses: bool = False,
    input_hashes: dict[str, str] | None = None,
    cli_command: str = "",
) -> dict[str, Any]:
    """Run strictly offline, write-once OED2 shadow-mode replay on validated `journal v1` + `passport v1`."""
    _ensure_cvtl_import_paths()
    from tools.contact_flow.analyze import InputError as CfInputError
    from tools.contact_flow.analyze import analyze as cf_analyze

    from cvtl_v2.contracts import validate_journal, validate_pair, validate_passport

    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Write-once output directory already exists and is non-empty: {out}"
        )

    # 1. Canonical contract & recursive anti-leakage validation
    validate_journal(journal)
    validate_passport(passport)
    validate_pair(journal, passport)
    _check_passport_forbids_tf_check(passport)

    # 2. Check passport part masses / models (refuse silent fallback to 0.972 kg!)
    parts = passport.get("parts", [])
    missing_mass_parts = [str(p["id"]) for p in parts if p.get("mass_kg") is None]
    missing_model_parts = [str(p["id"]) for p in parts if p.get("model") is None]
    provisional_stamp: str | None = None
    if missing_mass_parts or missing_model_parts:
        if not provisional_prior_masses:
            raise ValueError(
                "unconfirmed_passport_masses_or_models: parts with null mass_kg="
                f"{missing_mass_parts}, null model={missing_model_parts}. "
                "Supply weighed passport masses or pass --provisional-prior-masses explicitly."
            )
        provisional_stamp = "PROVISIONAL_UNCONFIRMED_MASSES"
        m_fix_kg = 0.972
    else:
        m_fix_kg = float(sum(float(p["mass_kg"]) for p in parts))

    # 3. Quarantine Tf_check & enforce cooldown / holdout exclusion intervals BEFORE ObservationLedger
    excl_intervals = _parse_exclude_intervals(exclude_intervals)
    quarantined_tf_check = 0
    excluded_cooldown = 0
    excluded_interval = 0
    filtered_records: list[dict[str, Any]] = []

    for rec in journal["records"]:
        ch = str(rec["channel"])
        if ch.strip().lower() == "tf_check":
            quarantined_tf_check += 1
            continue
        t_s = float(rec["t_s"])
        avail_s = float(rec["available_at_s"])
        if cooldown_end_s is not None and (t_s > float(cooldown_end_s) + 1e-12 or avail_s > float(cooldown_end_s) + 1e-12):
            excluded_cooldown += 1
            continue
        if any((lo - 1e-12 <= t_s <= hi + 1e-12) or (lo - 1e-12 <= avail_s <= hi + 1e-12) for lo, hi in excl_intervals):
            excluded_interval += 1
            continue
        filtered_records.append(rec)

    # 4. Passport-driven electrical power reconstruction & canonical channel mapping
    power_events, power_bad_times = _reconstruct_branch_power_events(
        journal=journal,
        passport=passport,
        filtered_records=filtered_records,
    )
    channel_map = _build_channel_map(passport, journal)
    gaps, bads = _audit_channel_gaps_and_bads(
        journal, filtered_records, channel_map, power_bad_times
    )

    # T1 and P_vac regime diagnostics (without mutating theta)
    t1_ch_name = str(passport["temperatures"]["T1"])
    t1_vals: list[float] = []
    pvac_vals: list[float] = []
    temp_events: list[InputEvent] = []
    conv_counter: dict[str, int] = {}

    for rec in filtered_records:
        orig_ch = str(rec["channel"])
        t_s = float(rec["t_s"])
        avail_s = max(t_s, float(rec["available_at_s"]))
        ap_s = max(0.0, float(rec["aperture_end_s"]) - float(rec["aperture_start_s"]))
        qual: QualityFlag = "good" if rec.get("quality") == "good" else "bad"
        raw_val = rec.get("value")
        val = float(raw_val) if (qual == "good" and raw_val is not None) else float("nan")
        if orig_ch == t1_ch_name and qual == "good" and math.isfinite(val):
            t1_vals.append(val)
        if orig_ch.strip().lower() == "p_vac" and qual == "good" and math.isfinite(val):
            pvac_vals.append(val)

        canon_ch = channel_map.get(orig_ch)
        if canon_ch is None:
            continue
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

    # 5. Causal streaming through ObservationLedger + SequentialBayesianEstimator + retrospective_map
    bg_status = str(passport["background"]["status"])
    field_status = str(passport["field_correction"]["status"])
    origin_kind = str(journal["origin"]["kind"])
    unvalidated_aperture = bool(
        origin_kind != "test_only"
        and any(ch.get("aperture_model") == "effective_midpoint" for ch in journal["channels"].values())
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
    prior = build_default_prior(assembly_prior=ap_spec)
    noise = NoiseModelConfig(target_window_span_k=config.target_resolution_k)
    estimator = SequentialBayesianEstimator(
        config,
        prior=prior,
        noise=noise,
        target_window_s=float(target_window_s),
    )
    ledger = ObservationLedger()

    all_events = sorted(
        [*temp_events, *power_events],
        key=lambda e: (e.available_time_s, e.sample_time_s, e.channel, e.conversion_id),
    )
    latest_good: dict[str, float] = {}
    last_avail_s = 0.0
    idx = 0
    n_ev = len(all_events)
    while idx < n_ev:
        t_avail = float(all_events[idx].available_time_s)
        batch: list[InputEvent] = []
        while idx < n_ev and abs(float(all_events[idx].available_time_s) - t_avail) <= 1e-12:
            ev = all_events[idx]
            batch.append(ev)
            if ev.quality == "good" and math.isfinite(ev.value):
                latest_good[ev.channel] = float(ev.value)
            idx += 1

        accepted = ledger.ingest(batch, t_avail)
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

    online_belief = estimator.snapshot()
    retro_res = estimator.retrospective_map(now_s=last_avail_s)
    retro_belief = retro_res.snapshot
    asm_summary = extract_assembly_parameter_summary(retro_belief, posterior_cov=retro_res.cov)

    # 6. Side-by-side read-only `tools.contact_flow.analyze` on filtered journal
    cf_journal = {**journal, "records": filtered_records}
    cf_passport = dict(passport)
    if cooldown_end_s is not None and float(cooldown_end_s) < float(cf_passport["end_s"]):
        cf_passport["end_s"] = max(float(cf_passport["start_s"]) + float(cf_passport["step_s"]), float(cooldown_end_s))

    cf_rows: list[dict[str, Any]] = []
    cf_error: str | None = None
    try:
        cf_res = cf_analyze(cf_journal, cf_passport, mode="offline")
        cf_rows = list(cf_res.get("windows", [])) if isinstance(cf_res, dict) else list(cf_res)
    except (CfInputError, ValueError) as exc:
        cf_error = str(exc)

    # 7. Audit each OED2 sealed window for gaps/bads & pair with overlapping contact_flow window
    win_csv_rows: list[dict[str, Any]] = []
    abs_diffs_meas: list[float] = []
    clean_count = 0
    bad_or_gap_count = 0

    for w in estimator.windows:
        reasons: list[str] = []
        for ch_name, g_a, g_b in gaps:
            if g_a < w.t_end_s and g_b > w.t_start_s:
                reasons.append(f"gap:{ch_name}[{g_a:.1f},{g_b:.1f}]")
        for ch_name, b_t in bads:
            if w.t_start_s - 1e-9 <= b_t <= w.t_end_s + 1e-9:
                reasons.append(f"bad:{ch_name}@{b_t:.1f}")
        spans_issue = bool(reasons)
        if spans_issue:
            bad_or_gap_count += 1
        else:
            clean_count += 1

        oed2_meas_comb = float(w.power_avg_w - w.dh_fixture_rate_w)
        # Match nearest overlapping contact_flow window by midpoint distance
        best_cf: dict[str, Any] | None = None
        best_dist = math.inf
        for cr in cf_rows:
            if float(cr["b_s"]) <= w.t_start_s or float(cr["a_s"]) >= w.t_end_s:
                continue
            c_mid = 0.5 * (float(cr["a_s"]) + float(cr["b_s"]))
            dist = abs(c_mid - w.t_mid_s) + 0.25 * abs(float(cr["L_s"]) - w.duration_s)
            if dist < best_dist:
                best_dist = dist
                best_cf = cr

        cf_meas = best_cf.get("measurable_combination_W") if best_cf is not None else None
        cf_qc = best_cf.get("qc_W") if best_cf is not None else None
        resid_meas = (
            float(oed2_meas_comb - float(cf_meas))
            if cf_meas is not None and math.isfinite(float(cf_meas))
            else None
        )
        if resid_meas is not None:
            abs_diffs_meas.append(abs(resid_meas))

        win_csv_rows.append(
            {
                "window_idx": int(w.window_idx),
                "t_start_s": float(w.t_start_s),
                "t_end_s": float(w.t_end_s),
                "duration_s": float(w.duration_s),
                "t2_mid_k": float(w.t2_mid_k),
                "power_avg_w": float(w.power_avg_w),
                "dh_fixture_rate_w": float(w.dh_fixture_rate_w),
                "dh_stage2_rate_w": float(w.dh_stage2_rate_w),
                "oed2_qc_minus_b_obj_w": oed2_meas_comb,
                "contact_flow_window_id": best_cf["window_id"] if best_cf is not None else "",
                "contact_flow_status": best_cf["status"] if best_cf is not None else "",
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

    abs_diffs_sorted = sorted(abs_diffs_meas)
    med_diff = (
        abs_diffs_sorted[len(abs_diffs_sorted) // 2]
        if abs_diffs_sorted
        else None
    )
    cf_summary = {
        "error": cf_error,
        "total_windows": len(cf_rows),
        "determined_windows": sum(1 for r in cf_rows if r.get("status") == "conditional_estimate"),
        "measurable_combination_windows": sum(
            1 for r in cf_rows if r.get("measurable_combination_W") is not None
        ),
        "paired_windows": len(abs_diffs_meas),
        "median_abs_diff_measurable_comb_w": med_diff,
        "max_abs_diff_measurable_comb_w": max(abs_diffs_meas) if abs_diffs_meas else None,
    }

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
        "hardware_enabled": False,
        "off_ab_status": _OFF_AB_STATUS,
        "quarantined_tf_check_records": quarantined_tf_check,
        "cooldown_end_s": cooldown_end_s,
        "excluded_cooldown_records": excluded_cooldown,
        "exclude_intervals": [[a, b] for a, b in excl_intervals],
        "excluded_interval_records": excluded_interval,
        "ledger_unique_conversions": ledger.unique_count,
        "ledger_duplicate_polls_ignored": ledger.duplicate_count,
        "ledger_rejected_bad": ledger.rejected_bad_count,
        "windows_sealed": len(estimator.windows),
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
        "t_start_s",
        "t_end_s",
        "duration_s",
        "t2_mid_k",
        "power_avg_w",
        "dh_fixture_rate_w",
        "dh_stage2_rate_w",
        "oed2_qc_minus_b_obj_w",
        "contact_flow_window_id",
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
    exclude_intervals: str | list[list[float]] | list[tuple[float, float]] | None = None,
    target_window_s: float = 12.0,
    provisional_prior_masses: bool = False,
    cli_command: str = "",
) -> dict[str, Any]:
    """Load/adapt public CVTL `journal v1` + `passport v1` from disk and run offline shadow replay."""
    _ensure_cvtl_import_paths()
    from cvtl_v2.contracts import load_passport

    j_path = Path(journal_path)
    p_path = Path(passport_path)
    m_path = Path(mapping_path) if mapping_path is not None else None

    journal = _load_or_adapt_journal(j_path, input_format=input_format, mapping_path=m_path)
    passport = load_passport(p_path)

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
        exclude_intervals=exclude_intervals,
        target_window_s=target_window_s,
        provisional_prior_masses=provisional_prior_masses,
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
