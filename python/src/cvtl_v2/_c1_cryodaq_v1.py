"""Direct offline normalization of CryoDAQ v1 long CSV exports into canonical journal v1."""

from __future__ import annotations

import csv
import math
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from .contracts import (
    ContractError,
    _check_json,
    _decode,
    _encode_json,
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


def _parse_specs(mapping: dict):
    specs = mapping["channels"]
    if not isinstance(specs, dict) or not specs:
        raise ContractError("mapping.channels must be a nonempty object")
    channels = {}
    lookup: dict[tuple[str | None, str], list[tuple[str, dict, Fraction, float]]] = {}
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
        lookup.setdefault((inst, src_ch), []).append((name, spec, half_width, scale))
    return channels, lookup


def adapt_cryodaq_v1_to_journal(csv_path: str | Path, mapping_path: str | Path, output_path: str | Path | None = None):
    """Normalize a CryoDAQ v1 long CSV export (timestamp,instrument_id,channel,value,unit,status) to journal v1."""
    csv_path, mapping_path = Path(csv_path), Path(mapping_path)
    mapping = _decode(mapping_path.read_bytes(), mapping_path, allow_yaml=True)
    if not isinstance(mapping, dict) or not _MAPPING_REQUIRED <= mapping.keys() <= (_MAPPING_REQUIRED | _MAPPING_OPTIONAL):
        raise ContractError("invalid cryodaq-v1 mapping top-level fields")
    _check_json(mapping, public=True)
    delimiter = mapping.get("delimiter", ",")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ContractError("mapping.delimiter must be a single character")
    t0_override = _parse_iso(mapping["t0_iso"], "mapping.t0_iso") if "t0_iso" in mapping else None
    channels, lookup = _parse_specs(mapping)

    raw_rows: list[tuple[datetime, str, dict, Fraction, float | None, str, str, str]] = []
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
            where = f"line {line_num} ({inst}/{src_ch})"
            ts = _parse_iso(row.get("timestamp") or "", where)
            raw_val = (row.get("value") or "").strip()
            raw_unit = (row.get("unit") or "").strip()
            raw_status = (row.get("status") or "").strip().lower()
            for name, spec, half_width, scale in matches:
                raw_rows.append((ts, name, spec, half_width, scale, raw_val, raw_unit, raw_status))

    if not raw_rows:
        raise ContractError("CryoDAQ v1 CSV contained no records matching mapped channels")

    t0 = t0_override if t0_override is not None else min(r[0] for r in raw_rows)
    # Preserve exact per-channel timestamps without rounding onto a synthetic grid.
    prev_t: dict[str, float] = {}
    records = []
    for ts, name, spec, half_width, scale, raw_val, raw_unit, raw_status in sorted(
        raw_rows, key=lambda item: (item[0], item[1])
    ):
        t_s = (ts - t0).total_seconds()
        if t_s < -1e-9:
            raise ContractError(f"timestamp before t0 on channel {name}: {ts.isoformat()}")
        t_s = max(0.0, t_s)
        if name in prev_t and t_s <= prev_t[name]:
            raise ContractError(f"non-increasing timestamp on channel {name}: {t_s} <= {prev_t[name]}")
        prev_t[name] = t_s

        target_unit = spec["unit"]
        expected_src_unit = spec.get("source_unit")
        if expected_src_unit is not None and raw_unit and raw_unit != expected_src_unit:
            raise ContractError(f"unexpected unit {raw_unit!r} on {name} (expected {expected_src_unit!r})")

        factor = scale
        if factor is None:
            if not raw_unit or raw_unit == target_unit:
                factor = 1.0
            elif (raw_unit, target_unit) in _UNIT_SCALES:
                factor = _UNIT_SCALES[(raw_unit, target_unit)]
            else:
                raise ContractError(
                    f"no automatic unit conversion {raw_unit!r} -> {target_unit!r} for {name}; specify scale"
                )

        if raw_status != "ok" or raw_val.lower() in _MISSING:
            value, quality = None, "bad"
        else:
            try:
                num = float(raw_val) * factor
            except ValueError as exc:
                raise ContractError(f"nonnumeric value {raw_val!r} on channel {name}") from exc
            if math.isfinite(num):
                value, quality = num, "good"
            else:
                value, quality = None, "bad"

        hw = float(half_width)
        records.append({
            "channel": name,
            "t_s": t_s,
            "value": value,
            "quality": quality,
            "aperture_start_s": t_s - hw,
            "aperture_end_s": t_s + hw,
            "available_at_s": t_s + hw,
        })

    journal = {
        "schema_version": 1,
        "run_id": mapping["run_id"],
        "assembly_id": mapping["assembly_id"],
        "origin": mapping["origin"],
        "snapshot": mapping["snapshot"],
        "channels": channels,
        "records": records,
        "commands": [],
    }
    _validate_journal(journal)
    if output_path is not None:
        Path(output_path).write_text(_encode_json(journal), encoding="utf-8")
    return journal
