"""Offline projection of CryoDAQ captures into the canonical C1 journal."""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from collections import Counter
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
    ("hPa", "Pa"): 100.0,
    ("kPa", "Pa"): 1000.0,
    ("bar", "Pa"): 1e5,
    ("Torr", "Pa"): 133.32236842105263,
}
_MISSING = {"", "nan", "na", "n/a", "null", "none", "missing"}
_LONG_REQUIRED = {"timestamp", "instrument_id", "channel", "value", "unit", "status"}
_SQLITE_MAGIC = b"SQLite format 3\x00"
_SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_TIMING = ("t_s", "aperture_start_s", "aperture_end_s", "available_at_s")
_NATIVE_UNITS = {
    **dict.fromkeys(("T1", "T2", "T2_primary", "T2_opp", "T2_60", "T_heater",
                     "Tf_hot", "Tf_mid", "Tf_tail", "Tf_check", "T_screen",
                     "T_screen_1", "T_screen_flange", "T_tank_plate"), "K"),
    **dict.fromkeys(("U_A", "U_B", "U_sense_A", "U_sense_B"), "V"),
    **dict.fromkeys(("I_A", "I_B"), "A"),
    "P_vac": "Pa",
}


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
            "instrument_id": inst,
            "source_channel": src_ch,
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


def normalize_aperture_assumption(journal):
    """Canonicalize the declaration used by both C1 and contact_flow."""
    snapshot = journal["snapshot"]
    calibration = snapshot.get("calibration", {})
    aperture = calibration.get("aperture")
    if not isinstance(aperture, dict) or "aperture_assumption" not in aperture:
        return journal
    assumption = aperture["aperture_assumption"]
    if "aperture_assumption" in calibration and calibration["aperture_assumption"] != assumption:
        raise ValueError("conflicting_aperture_assumption")
    calibration = {
        **calibration,
        "aperture": {key: value for key, value in aperture.items() if key != "aperture_assumption"},
        "aperture_assumption": assumption,
    }
    return {**journal, "snapshot": {**snapshot, "calibration": calibration}}


def _read_mapping(path):
    mapping = _decode(path.read_bytes(), path, allow_yaml=True)
    if (not isinstance(mapping, dict)
            or not _MAPPING_REQUIRED <= mapping.keys() <= (_MAPPING_REQUIRED | _MAPPING_OPTIONAL)
            or not isinstance(mapping["snapshot"], dict)):
        raise ContractError("invalid CryoDAQ mapping top-level fields")
    _check_json(mapping, public=True)
    return mapping


def _repeat(seen, key, observation):
    if key not in seen:
        seen[key] = observation
        return False
    if observation != seen[key]:
        raise ContractError(f"conflicting measurement for {key!r}")
    return True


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

    Small UTC clock rollbacks (<= ``max_clock_rollback_s``) are dropped per channel.
    Exact copies have a separate count. Conflicting duplicate times and larger
    regressions fail with ``ContractError``.
    Suspicious forward UTC jumps are also diagnosed and recorded in ``snapshot.clock_anomalies``.
    """
    source_path, mapping_path = Path(source_path), Path(mapping_path)
    if not math.isfinite(max_clock_rollback_s) or max_clock_rollback_s < 0:
        raise ContractError("max_clock_rollback_s must be finite and nonnegative")
    mapping = _read_mapping(mapping_path)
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
    exact_duplicates = 0
    seen = {}
    per_channel_records: list[tuple[float, str, dict]] = []

    for ts_s, name, spec, half_width, scale, raw_val, raw_unit, raw_status in raw_rows:
        if _repeat(seen, (name, ts_s), (raw_val, raw_unit, raw_status, half_width)):
            exact_duplicates += 1
            continue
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
        # Declared effective window ending at host read completion, not an ADC conversion timestamp.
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
    if dropped_nonmonotonic or exact_duplicates or forward_jumps:
        anomalies: dict[str, object] = {
            "dropped_nonmonotonic_records": dropped_nonmonotonic,
            "max_rollback_s": round(max_observed_rollback_s, 6),
            "tolerance_s": max_clock_rollback_s,
            "rollback_channels": sorted(rollback_channels),
            "rollback_power_records": rollback_power_records,
        }
        if exact_duplicates:
            anomalies["exact_duplicate_records"] = exact_duplicates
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
    journal = normalize_aperture_assumption(journal)
    _validate_journal(journal)
    if output_path is not None:
        # Compact deterministic JSON keeps multi-day (~1M record) normalized journals fast and ~2.5x smaller.
        Path(output_path).write_text(
            json.dumps(journal, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    return journal


def resolve_cryodaq2_inputs(source_path: str | Path, input_format: str) -> list[Path]:
    path = Path(source_path)
    if input_format not in {"cryodaq2-wal", "cryodaq2-journal"}:
        raise ContractError(f"unsupported CryoDAQ2 input format: {input_format}")
    if path.is_file():
        return [path]
    if input_format == "cryodaq2-wal" and path.is_dir():
        files = sorted(p for p in path.iterdir()
                       if p.is_file() and (p.match("events-*.ndjson") or p.name == "events.ndjson"))
        if files:
            return files
    raise ContractError(f"no {input_format} input files at {path}")


def _origin_ns(mapping):
    if "t0_iso" not in mapping:
        return None
    dt = _parse_iso(_text(mapping["t0_iso"], "mapping.t0_iso"), "mapping.t0_iso")
    delta = (dt if dt.tzinfo else dt.replace(tzinfo=UTC)) - _EPOCH
    return ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000


def _wal_rows(paths, origin_ns, receipt):
    anchors = {}
    seen = {}
    seen_times = {}
    clock_mode = None
    receipt["wal_epoch_offsets"] = []
    for path in paths:
        with path.open("rb") as handle:
            for line in handle:
                record = _decode(line, path)
                if not isinstance(record, dict) or not isinstance(record.get("message"), dict):
                    raise ContractError("invalid CryoDAQ2 WAL record")
                message = record["message"]
                if message.get("kind") != "measurement":
                    continue
                receipt["source_records"] += 1
                producer = _text(message.get("producer_id"), "WAL producer_id")
                epoch = _text(message.get("epoch"), "WAL epoch")
                sequence = message.get("sequence")
                if type(sequence) is not int or sequence < 1:
                    raise ContractError("invalid CryoDAQ2 WAL sequence")
                key = (producer, epoch, sequence)
                durable = record.get("durable_utc_us")
                start, end, mono, utc = (message.get(k) for k in (
                    "aperture_start_ns", "aperture_end_ns", "monotonic_ns", "utc_us"
                ))
                if (any(type(x) is not int for x in (start, end, mono, utc, durable))
                        or not 0 <= start <= end <= mono < 1 << 64
                        or not all(-(1 << 63) <= x < (1 << 63) for x in (utc, durable))):
                    raise ContractError(f"invalid CryoDAQ2 WAL aperture/clock for {key!r}")
                instrument = _text(message.get("instrument_id"), "CryoDAQ2 instrument_id")
                channel = _text(message.get("channel"), "CryoDAQ2 source channel")
                value = message.get("value")
                if message.get("quality") == "good" or value is not None:
                    _native_number(value, "measurement value")
                mode = message.get("clock_mode", "real_utc")
                if mode not in ("real_utc", "virtual_utc") or (clock_mode is not None and clock_mode != mode):
                    raise ContractError("invalid or mixed CryoDAQ2 WAL clock modes")
                if clock_mode is None:
                    clock_mode = receipt["clock_mode"] = mode
                if _repeat(seen, key, (message, durable)):
                    receipt["duplicates"] += 1
                    continue
                observation = (message.get("unit"), value, message.get("quality"), start, end, mono, durable)
                if _repeat(seen_times, (instrument, channel, utc), observation):
                    receipt["duplicates"] += 1
                    continue
                # Translate producer aperture bounds as a unit. UTC anchors each monotonic
                # epoch, while persistence may occur later than acquisition.
                epoch_key = producer, epoch
                if epoch_key not in anchors:
                    anchors[epoch_key] = utc * 1000 - mono
                    receipt["wal_epoch_offsets"].append({
                        "producer_id": producer, "epoch": epoch, "utc_minus_monotonic_ns": str(anchors[epoch_key]),
                    })
                offset_ns = anchors[epoch_key]
                if origin_ns is None:
                    origin_ns = offset_ns + start
                receipt["time_origin_utc_ns"] = str(origin_ns)
                clock_offset_ns = offset_ns - origin_ns
                yield {
                    "instrument_id": instrument,
                    "channel": channel,
                    "unit": message.get("unit"),
                    "value": message.get("value"),
                    "quality": message.get("quality"),
                    "t_s": (start + end + 2 * clock_offset_ns) / 2e9,
                    "aperture_start_s": (start + clock_offset_ns) / 1e9,
                    "aperture_end_s": (end + clock_offset_ns) / 1e9,
                    "available_at_s": max(mono + clock_offset_ns, max(utc, durable) * 1000 - origin_ns) / 1e9,
                }, key


def _journal_clock_shift(native, origin_ns, receipt):
    source_clock = native["snapshot"].get("clock")
    epoch = source_clock.get("epoch") if isinstance(source_clock, dict) else None
    if isinstance(epoch, str) and epoch.startswith("core_origin_utc_ns:"):
        try:
            native_origin_ns = int(epoch.split(":", 1)[1])
        except ValueError:
            raise ContractError("invalid CryoDAQ2 Journal clock epoch") from None
        if not -(1 << 74) < native_origin_ns < (1 << 74):
            raise ContractError("out-of-range CryoDAQ2 Journal clock epoch")
    else:
        raise ContractError("missing CryoDAQ2 Journal clock epoch")
    if origin_ns is None:
        origin_ns = native_origin_ns
    receipt["time_origin_utc_ns"] = str(origin_ns)
    return (native_origin_ns - origin_ns) / 1e9


def _journal_rows(native, clock_shift_s, receipt):
    for row in native["records"]:
        receipt["source_records"] += 1
        if not isinstance(row, dict) or not isinstance(row.get("channel"), str):
            raise ContractError("invalid CryoDAQ2 Journal record")
        metadata = native["channels"].get(row["channel"])
        if not isinstance(metadata, dict):
            raise ContractError(f"unknown CryoDAQ2 Journal source channel: {row['channel']!r}")
        yield {
            **row,
            "instrument_id": metadata.get("instrument_id"),
            "unit": metadata.get("unit"),
            **{name: _native_number(row.get(name), name) + clock_shift_s for name in _TIMING},
        }, None


def _native_number(value, name):
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ContractError(f"invalid CryoDAQ2 {name}")


def adapt_cryodaq2_to_journal(source_path: str | Path, mapping_path: str | Path, *, input_format: str):
    """Project native CryoDAQ2 WAL or Journal v1 directly, retaining acquisition timing."""
    paths = resolve_cryodaq2_inputs(source_path, input_format)
    mapping = _read_mapping(Path(mapping_path))
    channels, lookup = _parse_specs(mapping)
    native_specs = {}
    instruments = set()
    for (instrument, source_channel), [(name, spec, _, scale)] in lookup.items():
        if name not in _NATIVE_UNITS or spec["unit"] != _NATIVE_UNITS[name]:
            raise ContractError(f"unknown CryoDAQ2 role or incompatible target unit: {name!r}")
        if instrument is None or scale is not None:
            raise ContractError(f"CryoDAQ2 role {name!r} requires instrument_id and native units")
        instruments.add(instrument)
        if input_format == "cryodaq2-journal":
            if source_channel in native_specs:
                raise ContractError(f"ambiguous CryoDAQ2 Journal source channel: {source_channel!r}")
            native_specs[source_channel] = (name, spec)
        else:
            native_specs[instrument, source_channel] = (name, spec)

    receipt = {"format": input_format, "source_records": 0, "duplicates": 0}
    origin_ns = _origin_ns(mapping)
    source_commands = []
    source_metadata = {}
    if input_format == "cryodaq2-wal":
        rows = _wal_rows(paths, origin_ns, receipt)
    else:
        native = _decode(paths[0].read_bytes(), paths[0])
        if (not isinstance(native, dict) or type(native.get("schema_version")) is not int
                or native["schema_version"] != 1
                or native.get("assembly_id") != mapping["assembly_id"]
                or any(not isinstance(native.get(k), cls) for k, cls in (
                    ("origin", dict), ("snapshot", dict), ("channels", dict),
                    ("records", list), ("commands", list),
                ))):
            raise ContractError("invalid CryoDAQ2 Journal v1 header or assembly")
        # Check the declaration without changing the source snapshot in the receipt.
        normalize_aperture_assumption(native)
        receipt["source_origin"] = native["origin"]
        receipt["source_snapshot"] = native["snapshot"]
        receipt["source_run_id"] = native.get("run_id")
        clock_shift_s = _journal_clock_shift(native, origin_ns, receipt)
        for command in native["commands"]:
            if not isinstance(command, dict):
                raise ContractError("invalid CryoDAQ2 Journal command")
            source_commands.append({
                **command,
                **{key: _native_number(command.get(key), key) + clock_shift_s
                   for key in ("t_s", "available_at_s") if key in command},
            })
        source_metadata = native["channels"]
        rows = _journal_rows(native, clock_shift_s, receipt)

    seen = {}
    excluded = Counter()
    outputs = []
    records = []
    observed_units = {}
    observed_instruments = {}
    missing_wal_keys = []
    for row, wal_key in rows:
        source_channel = _text(row["channel"], "CryoDAQ2 source channel")
        instrument = row["instrument_id"]
        if wal_key is None:
            location = source_metadata[source_channel].get("location")
            if instrument is None and isinstance(location, str) and location in instruments:
                instrument = location
        if wal_key is not None or instrument is not None:
            _text(instrument, "CryoDAQ2 instrument_id")
        unit = _text(row["unit"], "CryoDAQ2 unit")
        quality = row.get("quality")
        if quality not in ("good", "bad", "missing"):
            raise ContractError("invalid CryoDAQ2 quality")
        value = row.get("value")
        if quality == "good" or value is not None:
            _native_number(value, "measurement value")
        times = {key: row[key] for key in _TIMING}
        t, start, end, available = times.values()
        if not start <= t <= end <= available:
            raise ContractError(f"invalid CryoDAQ2 measurement timing for {source_channel!r}")
        if _repeat(seen, (instrument, source_channel, t), (unit, value, quality, start, end, available)):
            receipt["duplicates"] += 1
            continue
        mapped = native_specs.get((instrument, source_channel) if wal_key is not None else source_channel)
        if mapped is None:
            reason = "unmapped"
            if source_channel.endswith("_output"):
                reason = "output_readback" if unit == "1" else "invalid_output_readback_unit"
                if wal_key is not None:
                    outputs.append({
                        **times, "instrument_id": instrument, "source_channel": source_channel, "unit": unit,
                        "value": value, "quality": quality, "wal_key": list(wal_key),
                    })
            elif unit == "Ohm":
                reason = "resistance_diagnostic"
            excluded[instrument, source_channel, unit, reason] += 1
            continue
        name, spec = mapped
        if instrument is not None and instrument != spec["instrument_id"]:
            raise ContractError(f"CryoDAQ2 instrument_id conflicts with mapping for {name!r}")
        factor = _UNIT_SCALES.get((unit, spec["unit"]))
        if factor is None or unit != spec.get("source_unit", unit):
            raise ContractError(f"unexpected unit {unit!r} for CryoDAQ2 role {name!r}")
        if observed_units.setdefault(name, unit) != unit:
            raise ContractError(f"changing CryoDAQ2 source unit for {name!r}")
        observed_instruments[name] = instrument
        if spec["aperture_model"] == "point" and start != end:
            raise ContractError(f"CryoDAQ2 aperture disagrees with point model for {name!r}")
        if quality == "missing" and wal_key is not None:
            missing_wal_keys.append(list(wal_key))
        records.append(({
            **times, "channel": name, "value": value * factor if quality == "good" else None,
            "quality": "good" if quality == "good" else "bad",
        }, wal_key))

    missing = channels.keys() - observed_units.keys()
    if missing:
        raise ContractError(f"missing mapped CryoDAQ2 roles: {', '.join(sorted(missing))}")
    records.sort(key=lambda item: (item[0]["t_s"], item[0]["channel"]))
    for name, metadata in channels.items():
        metadata["source_unit"] = observed_units[name]
        metadata["instrument_id"] = observed_instruments[name]
        metadata["availability_basis"] = "native_journal" if source_metadata else "wal_durable_or_producer"
        if source_metadata:
            metadata["source_location"] = source_metadata[metadata["source_channel"]].get("location")
    receipt["projected_records"] = len(records)
    receipt["excluded_channels"] = [
        {"instrument_id": instrument, "source_channel": source_channel, "unit": unit,
         "reason": reason, "count": count}
        for (instrument, source_channel, unit, reason), count in excluded.items()
    ]
    clock = {"epoch": f"utc_ns:{receipt['time_origin_utc_ns']}", "unit": "s", "monotonic": True}
    snapshot = {**mapping["snapshot"], "clock": clock, "cryodaq2_import": receipt, "output_readbacks": outputs}
    if input_format == "cryodaq2-wal":
        snapshot["record_wal_keys"] = {name: [] for name in channels}
        for record, key in records:
            snapshot["record_wal_keys"][record["channel"]].append(list(key))
        if missing_wal_keys:
            snapshot["missing_wal_keys"] = missing_wal_keys

    journal = {
        "schema_version": 1,
        "run_id": mapping["run_id"],
        "assembly_id": mapping["assembly_id"],
        "origin": mapping["origin"],
        "snapshot": snapshot,
        "channels": channels,
        "records": [row for row, _ in records],
        "commands": source_commands,
    }
    journal = normalize_aperture_assumption(journal)
    _validate_journal(journal)
    return journal
