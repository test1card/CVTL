"""Direct offline normalization of CryoDAQ v1 long CSV or SQLite exports into canonical journal v1."""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from .contracts import (
    ContractError,
    _check_json,
    _decode,
    _validate_journal,
)

_MAPPING_REQUIRED = {"run_id", "assembly_id", "origin", "snapshot", "channels"}
_MAPPING_OPTIONAL = {"delimiter", "t0_iso"}
_CHANNEL_REQUIRED = ("source_channel", "unit", "location", "reconstruction", "aperture_model", "aperture_s", "max_gap_s")
_CHANNEL_OPTIONAL = ("instrument_id", "source_unit", "scale")
_UNIT_SCALES = {
    ("K", "K"): 1.0,
    ("V", "V"): 1.0,
    ("A", "A"): 1.0,
    ("Pa", "Pa"): 1.0,
    ("mbar", "Pa"): 100.0,
    ("bar", "Pa"): 1e5,
    ("Torr", "Pa"): 133.32236842105263,
}
_MISSING = {"", "nan", "na", "n/a", "null", "none", "missing"}
_LONG_REQUIRED = {"timestamp", "instrument_id", "channel", "value", "unit", "status"}
_SQLITE_MAGIC = b"SQLite format 3\x00"
_SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")


def _text(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where} must be nonempty text")
    return value


def _check_public_names(names, where: str) -> None:
    try:
        _check_json(dict.fromkeys(names), public=True)
    except ContractError:
        raise ContractError(f"private_or_truth_field in {where}") from None


def _parse_iso(raw: str, where: str) -> datetime:
    text = raw.strip()
    if not text:
        raise ContractError(f"missing ISO-8601 timestamp at {where}")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError(f"invalid ISO-8601 timestamp at {where}: {raw!r}") from exc
    return dt


def _parse_timestamp_s(raw, where: str) -> float:
    """Return Unix epoch seconds from float/int epoch or ISO-8601 string."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val):
            raise ContractError(f"non-finite numeric timestamp at {where}")
        return val
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ContractError(f"missing timestamp at {where}")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            try:
                val = float(text)
            except ValueError as exc:
                raise ContractError(f"invalid timestamp at {where}: {raw!r}") from exc
            if not math.isfinite(val):
                raise ContractError(f"non-finite timestamp at {where}: {raw!r}")
            return val
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    raise ContractError(f"unsupported timestamp type at {where}: {type(raw).__name__}")


def _is_sqlite_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            return handle.read(len(_SQLITE_MAGIC)) == _SQLITE_MAGIC
    except OSError:
        return False


def _sqlite_min_timestamp_s(db_path: Path) -> float:
    """Return earliest parsed timestamp in SQLite ``readings`` table for chronological DB ordering."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "readings" not in tables:
            return math.inf
        row = cur.execute("SELECT MIN(timestamp) FROM readings").fetchone()
        if row is None or row[0] is None:
            return math.inf
        return _parse_timestamp_s(row[0], f"{db_path.name}:MIN(timestamp)")
    except (sqlite3.Error, ContractError):
        return math.inf
    finally:
        con.close()


def resolve_cryodaq_v1_inputs(source_path: str | Path) -> list[Path]:
    """Resolve a CryoDAQ v1 CSV file, SQLite database, or directory of daily SQLite/CSV exports."""
    path = Path(source_path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ContractError(f"CryoDAQ v1 input path not found: {path}")
    dbs = [
        p for p in path.iterdir()
        if p.is_file() and (p.suffix.lower() in _SQLITE_SUFFIXES or _is_sqlite_file(p))
    ]
    if dbs:
        dbs.sort(key=lambda p: (_sqlite_min_timestamp_s(p), p.name))
        return dbs
    for rel in ("archive/tables/measured_values.csv", "tables/measured_values.csv", "measured_values.csv"):
        candidate = path / rel
        if candidate.is_file():
            return [candidate]
    raise ContractError(f"CryoDAQ v1 directory contains no SQLite databases or measured_values.csv: {path}")


def _parse_specs(mapping: dict):
    specs = mapping["channels"]
    if not isinstance(specs, dict) or not specs:
        raise ContractError("mapping.channels must be a nonempty object")
    channels = {}
    lookup: dict[tuple[str | None, str], list[tuple[str, dict, Fraction, float | None]]] = {}
    allowed_keys = set(_CHANNEL_REQUIRED) | set(_CHANNEL_OPTIONAL)
    for name, spec in specs.items():
        _text(name, "channel ID")
        where = f"mapping.channels[{name!r}]"
        if not isinstance(spec, dict) or not set(_CHANNEL_REQUIRED) <= spec.keys() <= allowed_keys:
            raise ContractError(f"invalid {where} fields")
        src_ch = _text(spec["source_channel"], f"{where}.source_channel")
        inst = _text(spec["instrument_id"], f"{where}.instrument_id") if "instrument_id" in spec else None
        model, duration = spec["aperture_model"], spec["aperture_s"]
        if type(duration) not in (int, float):
            raise ContractError(f"{where}.aperture_s must be numeric")
        if not ((model == "point" and duration == 0) or (model == "effective_midpoint" and duration > 0)):
            raise ContractError(f"{where} needs zero width for point or positive width for effective_midpoint")
        half_width = Fraction(Decimal(str(duration))) / 2
        scale = float(spec["scale"]) if "scale" in spec else None
        if scale is not None and (not math.isfinite(scale) or scale <= 0):
            raise ContractError(f"{where}.scale must be finite and positive")
        channels[name] = {
            "unit": spec["unit"],
            "location": spec["location"],
            "reconstruction": spec["reconstruction"],
            "aperture_model": model,
            "max_gap_s": spec["max_gap_s"],
            "availability_basis": "aperture_end_not_observed",
        }
        key = (inst, src_ch)
        if key in lookup:
            existing = lookup[key][0][0]
            raise ContractError(
                f"duplicate physical source channel {key!r} mapped to both {existing!r} and {name!r}"
            )
        for (other_inst, other_src), entries in lookup.items():
            if other_src == src_ch and (inst is None or other_inst is None):
                existing = entries[0][0]
                raise ContractError(
                    f"ambiguous wildcard physical source channel {src_ch!r} mapped to both {existing!r} and {name!r}"
                )
        lookup[key] = [(name, spec, half_width, scale)]
    return channels, lookup


def _iter_csv_rows(csv_path: Path, delimiter: str, lookup: dict):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None or not _LONG_REQUIRED <= set(reader.fieldnames):
            missing = sorted(_LONG_REQUIRED - set(reader.fieldnames or ()))
            raise ContractError(f"CryoDAQ v1 CSV missing required columns: {', '.join(missing)}")
        _check_public_names(reader.fieldnames, "cryodaq-v1 header")
        for line_num, row in enumerate(reader, start=2):
            src_ch = (row.get("channel") or "").strip()
            inst = (row.get("instrument_id") or "").strip()
            matches = lookup.get((inst, src_ch)) or lookup.get((None, src_ch))
            if not matches:
                continue
            where = f"{csv_path.name}:{line_num} ({inst}/{src_ch})"
            ts_s = _parse_timestamp_s(row.get("timestamp") or "", where)
            raw_val = (row.get("value") or "").strip()
            raw_unit = (row.get("unit") or "").strip()
            raw_status = (row.get("status") or "").strip().lower()
            for name, spec, half_width, scale in matches:
                yield (ts_s, name, spec, half_width, scale, raw_val, raw_unit, raw_status)


def _iter_sqlite_rows(db_path: Path, lookup: dict):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "readings" not in tables:
            return
        cols = [r[1] for r in cur.execute("PRAGMA table_info(readings)")]
        if not _LONG_REQUIRED <= set(cols):
            missing = sorted(_LONG_REQUIRED - set(cols))
            raise ContractError(f"CryoDAQ v1 SQLite {db_path.name} missing readings columns: {', '.join(missing)}")
        _check_public_names(cols, f"cryodaq-v1 sqlite {db_path.name}")
        order_col = "id" if "id" in cols else "rowid"
        wanted_channels = sorted({src_ch for (_, src_ch) in lookup})
        placeholders = ",".join("?" for _ in wanted_channels)
        query = (
            f"SELECT timestamp, instrument_id, channel, value, unit, status "
            f"FROM readings WHERE channel IN ({placeholders}) ORDER BY {order_col} ASC"
        )
        for row_idx, (raw_ts, raw_inst, raw_ch, raw_val, raw_unit, raw_status) in enumerate(
            cur.execute(query, wanted_channels), start=1
        ):
            src_ch = str(raw_ch or "").strip()
            inst = str(raw_inst or "").strip()
            matches = lookup.get((inst, src_ch)) or lookup.get((None, src_ch))
            if not matches:
                continue
            where = f"{db_path.name}:readings#{row_idx} ({inst}/{src_ch})"
            ts_s = _parse_timestamp_s(raw_ts, where)
            val_obj = "" if raw_val is None else raw_val
            unit_str = str(raw_unit or "").strip()
            status_str = str(raw_status or "").strip().lower()
            for name, spec, half_width, scale in matches:
                yield (ts_s, name, spec, half_width, scale, val_obj, unit_str, status_str)
    finally:
        con.close()


def _parse_value(raw_val, raw_status: str, factor: float, name: str):
    if raw_status != "ok":
        return None, "bad"
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        num = float(raw_val) * factor
        return (num, "good") if math.isfinite(num) else (None, "bad")
    text = str(raw_val).strip()
    if text.lower() in _MISSING:
        return None, "bad"
    try:
        num = float(text) * factor
    except ValueError as exc:
        raise ContractError(f"nonnumeric value {raw_val!r} on channel {name}") from exc
    return (num, "good") if math.isfinite(num) else (None, "bad")


def adapt_cryodaq_v1_to_journal(
    source_path: str | Path,
    mapping_path: str | Path,
    output_path: str | Path | None = None,
    *,
    max_clock_rollback_s: float = 1.0,
):
    """Normalize CryoDAQ v1 long CSV or SQLite database(s) into canonical journal v1.

    Small UTC clock rollbacks or duplicate host timestamps (<= ``max_clock_rollback_s``)
    are dropped per channel and recorded under ``snapshot.clock_anomalies`` rather than
    aborting a multi-day cryorun; larger regressions still fail with ``ContractError``.
    Suspicious forward UTC jumps are also diagnosed and recorded in ``snapshot.clock_anomalies``.
    """
    source_path, mapping_path = Path(source_path), Path(mapping_path)
    if not math.isfinite(max_clock_rollback_s) or max_clock_rollback_s < 0:
        raise ContractError("max_clock_rollback_s must be finite and nonnegative")
    mapping = _decode(mapping_path.read_bytes(), mapping_path, allow_yaml=True)
    if not isinstance(mapping, dict) or not _MAPPING_REQUIRED <= mapping.keys() <= (_MAPPING_REQUIRED | _MAPPING_OPTIONAL):
        raise ContractError("invalid cryodaq-v1 mapping top-level fields")
    _check_json(mapping, public=True)
    delimiter = mapping.get("delimiter", ",")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ContractError("mapping.delimiter must be a single character")
    t0_override_s = None
    if "t0_iso" in mapping:
        dt0 = _parse_iso(mapping["t0_iso"], "mapping.t0_iso")
        if dt0.tzinfo is None:
            dt0 = dt0.replace(tzinfo=UTC)
        t0_override_s = dt0.timestamp()
    channels, lookup = _parse_specs(mapping)
    input_files = resolve_cryodaq_v1_inputs(source_path)

    # Read in source order so small NTP rollbacks per channel are detected faithfully.
    raw_rows: list[tuple[float, str, dict, Fraction, float | None, object, str, str]] = []
    for file_path in input_files:
        iterator = (
            _iter_sqlite_rows(file_path, lookup)
            if _is_sqlite_file(file_path)
            else _iter_csv_rows(file_path, delimiter, lookup)
        )
        raw_rows.extend(iterator)

    if not raw_rows:
        raise ContractError("CryoDAQ v1 input contained no records matching mapped channels")

    t0_s = t0_override_s if t0_override_s is not None else min(r[0] for r in raw_rows)
    prev_t: dict[str, float] = {}
    channel_times: dict[str, list[float]] = {}
    dropped_nonmonotonic = 0
    max_observed_rollback_s = 0.0
    rollback_channels: set[str] = set()
    rollback_power_records = 0
    per_channel_records: list[tuple[float, str, dict]] = []

    for ts_s, name, spec, half_width, scale, raw_val, raw_unit, raw_status in raw_rows:
        rel_s = ts_s - t0_s
        if rel_s < -1e-9:
            if t0_override_s is None and -rel_s <= max_clock_rollback_s:
                dropped_nonmonotonic += 1
                max_observed_rollback_s = max(max_observed_rollback_s, -rel_s)
                rollback_channels.add(name)
                if spec["unit"] in {"V", "A"}:
                    rollback_power_records += 1
                continue
            raise ContractError(f"timestamp before t0 on channel {name}: rel_s={rel_s:.6f}")
        rel_s = max(0.0, rel_s)

        if name in prev_t and rel_s <= prev_t[name]:
            rollback = prev_t[name] - rel_s
            if rollback <= max_clock_rollback_s:
                dropped_nonmonotonic += 1
                max_observed_rollback_s = max(max_observed_rollback_s, rollback)
                rollback_channels.add(name)
                if spec["unit"] in {"V", "A"}:
                    rollback_power_records += 1
                continue
            raise ContractError(
                f"non-increasing timestamp on channel {name}: {rel_s} <= {prev_t[name]} "
                f"(rollback {rollback:.3f}s > {max_clock_rollback_s:.3f}s)"
            )
        prev_t[name] = rel_s
        hw = float(half_width)
        # Causal ADC integration window ending at host read completion rel_s:
        # [rel_s - 2*hw, rel_s] with effective midpoint t_s = rel_s - hw <= available_at_s = rel_s.
        t_mid = rel_s - hw
        channel_times.setdefault(name, []).append(t_mid)

        target_unit = spec["unit"]
        expected_src_unit = spec.get("source_unit")
        if expected_src_unit is not None:
            if raw_unit and raw_unit != expected_src_unit:
                raise ContractError(f"unexpected unit {raw_unit!r} on {name} (expected {expected_src_unit!r})")
            if not raw_unit and raw_status == "ok":
                raise ContractError(
                    f"missing unit on ok record for {name} (expected {expected_src_unit!r})"
                )

        factor = scale
        if factor is None:
            eff_unit = raw_unit or expected_src_unit or ""
            if not eff_unit or eff_unit == target_unit:
                factor = 1.0
            elif (eff_unit, target_unit) in _UNIT_SCALES:
                factor = _UNIT_SCALES[(eff_unit, target_unit)]
            else:
                raise ContractError(
                    f"no automatic unit conversion {eff_unit!r} -> {target_unit!r} for {name}; specify scale"
                )

        value, quality = _parse_value(raw_val, raw_status, factor, name)
        per_channel_records.append((
            t_mid,
            name,
            {
                "channel": name,
                "t_s": t_mid,
                "value": value,
                "quality": quality,
                "aperture_start_s": rel_s - 2.0 * hw,
                "aperture_end_s": rel_s,
                "available_at_s": rel_s,
            },
        ))

    per_channel_records.sort(key=lambda item: (item[0], item[1]))
    records = [item[2] for item in per_channel_records]

    # Detect suspicious forward UTC jumps (e.g. NTP step forward < max_gap_s) per channel
    forward_jumps: list[dict] = []
    for ch_name, ts_list in channel_times.items():
        if len(ts_list) < 6:
            continue
        dts = [ts_list[i + 1] - ts_list[i] for i in range(len(ts_list) - 1)]
        sorted_dts = sorted(dts)
        med_dt = sorted_dts[len(sorted_dts) // 2]
        if med_dt <= 0:
            continue
        jump_thresh = max(3.5 * med_dt, med_dt + 2.5)
        for i, dt_val in enumerate(dts):
            if dt_val > jump_thresh:
                forward_jumps.append({
                    "channel": ch_name,
                    "t_from_s": round(ts_list[i], 6),
                    "t_to_s": round(ts_list[i + 1], 6),
                    "dt_s": round(dt_val, 6),
                    "median_cadence_s": round(med_dt, 6),
                })

    snapshot = dict(mapping["snapshot"])
    if dropped_nonmonotonic > 0 or forward_jumps:
        anomalies: dict[str, object] = {
            "dropped_nonmonotonic_records": dropped_nonmonotonic,
            "max_rollback_s": round(max_observed_rollback_s, 6),
            "tolerance_s": max_clock_rollback_s,
            "rollback_channels": sorted(rollback_channels),
            "rollback_power_records": rollback_power_records,
        }
        if forward_jumps:
            anomalies["forward_jump_count"] = len(forward_jumps)
            anomalies["max_forward_jump_s"] = max(j["dt_s"] for j in forward_jumps)
            anomalies["forward_jumps"] = forward_jumps
            anomalies["forward_jumps_sample"] = forward_jumps[:10]
        snapshot["clock_anomalies"] = anomalies

    journal = {
        "schema_version": 1,
        "run_id": mapping["run_id"],
        "assembly_id": mapping["assembly_id"],
        "origin": mapping["origin"],
        "snapshot": snapshot,
        "channels": channels,
        "records": records,
        "commands": [],
    }
    _validate_journal(journal)
    if output_path is not None:
        # Compact deterministic JSON keeps multi-day (~1M record) normalized journals fast and ~2.5x smaller.
        Path(output_path).write_text(
            json.dumps(journal, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    return journal
