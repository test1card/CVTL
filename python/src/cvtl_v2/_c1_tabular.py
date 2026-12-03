"""Offline normalization of mapped C1 acquisition tables."""

from __future__ import annotations

import csv
import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from .contracts import (
    ContractError,
    _check_json,
    _decode,
    _encode_json,
    _validate_journal,
)

_MAPPING = {"time_column", "time_unit", "run_id", "assembly_id", "origin", "snapshot", "channels"}
_CHANNEL_META = ("unit", "location", "reconstruction", "aperture_model", "max_gap_s")
_CHANNEL = {"column", "aperture_s", *_CHANNEL_META}
_OPTIONAL_COLUMNS = ("quality_column", "sample_time_column", "availability_time_column")
_TIME_EXPONENT = {"s": 0, "ms": -3, "ns": -9}
_MISSING = {"", "nan", "na", "n/a", "null", "none", "missing"}


def _check_public_names(names, where):
    # Apply the same reserved-name rule used by canonical journals, also to
    # source headers and string values that won't necessarily become JSON keys.
    try:
        _check_json(dict.fromkeys(names), public=True)
    except ContractError:
        raise ContractError(f"private_or_truth_field in {where}") from None


def _mapping_strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _mapping_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _mapping_strings(item)
    elif isinstance(value, str):
        yield value


def _object_keys(value, required, optional, where):
    if not isinstance(value, dict) or not required <= value.keys() <= required | set(optional):
        raise ContractError(f"invalid {where} fields")


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where} must be nonempty text")
    return value


def _seconds(value, where):
    try:
        seconds = float(value)
    except OverflowError:
        raise ContractError(f"{where} is outside the journal's seconds range") from None
    if not math.isfinite(seconds) or (seconds == 0 and value != 0):
        raise ContractError(f"{where} is outside the journal's seconds range")
    return seconds


def _read_time(cell, exponent, where):
    try:
        value = Decimal(cell.strip())
        if not value.is_finite():
            raise InvalidOperation
        sign, digits, scale = value.as_tuple()
        value = Decimal((sign, digits, scale + exponent))
    except (InvalidOperation, ValueError):
        raise ContractError(f"missing or invalid acquisition clock value at {where}") from None
    _seconds(value, where)
    # Check the range before forming the ratio; zero needs no decimal exponent.
    return Fraction(value) if value else Fraction(0)


def _measurement(cell, flag, where):
    token = cell.strip()
    if flag is not None:
        flag = flag.strip().lower()
        if flag in _MISSING or flag == "bad":
            return None, "bad"
        if flag != "good":
            raise ContractError(f"invalid quality flag at {where}")
    if token.lower() in _MISSING:
        return None, "bad"
    try:
        value = float(token)
    except ValueError:
        raise ContractError(f"nonnumeric measurement at {where}") from None
    return (value, "good") if math.isfinite(value) else (None, "bad")


def _channel_specs(mapping):
    specs = mapping["channels"]
    if not isinstance(specs, dict) or not specs:
        raise ContractError("mapping.channels must be a nonempty object")
    channels, half_width = {}, {}
    time_columns = {mapping["time_column"]}
    quality_columns = set()
    value_columns = set()
    for name, spec in specs.items():
        _text(name, "channel ID")
        where = f"mapping.channels[{name!r}]"
        _object_keys(spec, _CHANNEL, _OPTIONAL_COLUMNS, where)
        column = _text(spec["column"], f"{where}.column")
        if column in value_columns:
            raise ContractError("duplicate mapped value column")
        value_columns.add(column)
        for key in _OPTIONAL_COLUMNS:
            if key in spec:
                names = quality_columns if key == "quality_column" else time_columns
                names.add(_text(spec[key], f"{where}.{key}"))
        model, duration = spec["aperture_model"], spec["aperture_s"]
        if type(duration) not in (int, float):
            raise ContractError(f"{where}.aperture_s must be numeric")
        if not (
            (model == "point" and duration == 0)
            or (model == "effective_midpoint" and duration > 0)
        ):
            raise ContractError(
                f"{where} needs zero width for point or positive width for effective_midpoint"
            )
        half_width[name] = Fraction(Decimal(str(duration))) / 2
        channels[name] = {key: spec[key] for key in _CHANNEL_META}
        if "availability_time_column" not in spec:
            channels[name]["availability_basis"] = "aperture_end_not_observed"
    if value_columns & (time_columns | quality_columns) or time_columns & quality_columns:
        raise ContractError("value, time and quality columns must have distinct roles")
    return channels, half_width, value_columns | time_columns | quality_columns


def _tabular_records(rows, specs, columns, time_column, exponent, half_width):
    header = next(rows, [])
    _check_public_names(header, "raw header")
    if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
        raise ContractError("raw header is empty or has blank or duplicate names")
    if not columns <= set(header):
        raise ContractError("mapped column is absent from raw header")
    indices = {name: index for index, name in enumerate(header)}
    previous_shared = None
    previous = {}
    for row in rows:
        line = f"table line {rows.line_num}"
        if len(row) > len(header):
            raise ContractError(f"extra cells at {line}")
        # A short row can leave trailing fields absent. Never fill timestamps.
        row += [""] * (len(header) - len(row))
        shared = _read_time(row[indices[time_column]], exponent, f"{line} shared time")
        if previous_shared is not None and shared <= previous_shared:
            raise ContractError(f"shared time must be strictly increasing at {line}")
        previous_shared = shared
        for name, spec in specs.items():
            where = f"{line}, channel {name!r}"
            sample_column = spec.get("sample_time_column")
            sample = (
                shared
                if sample_column is None
                else _read_time(row[indices[sample_column]], exponent, f"{where} sample time")
            )
            half = half_width[name]
            start, end = sample - half, sample + half
            delivery_column = spec.get("availability_time_column")
            available = (
                end
                if delivery_column is None
                else _read_time(row[indices[delivery_column]], exponent, f"{where} availability time")
            )
            if available < end:
                raise ContractError(f"availability precedes aperture end at {where}")
            ts, a, b, d = (_seconds(value, where) for value in (sample, start, end, available))
            if name in previous:
                last_sample, last_ts = previous[name]
                if sample <= last_sample:
                    raise ContractError(f"sample time must be strictly increasing at {where}")
                if ts <= last_ts:
                    raise ContractError(
                        f"sample times collapse in journal seconds at {where}; "
                        "supply times relative to a documented clock epoch"
                    )
            if (half and not a < ts < b) or (available > end and d == b):
                raise ContractError(f"aperture or availability collapses in journal seconds at {where}")
            previous[name] = sample, ts
            flag_column = spec.get("quality_column")
            flag = None if flag_column is None else row[indices[flag_column]]
            value, quality = _measurement(row[indices[spec["column"]]], flag, where)
            yield {
                "channel": name,
                "t_s": ts,
                "aperture_start_s": a,
                "aperture_end_s": b,
                "available_at_s": d,
                "value": value,
                "quality": quality,
            }


def adapt_tabular_to_journal(
    csv_path: str | Path, mapping_path: str | Path, output_journal_path: str | Path
) -> dict:
    """Normalize a public UTF-8 table to journal v1 and write a new JSON file.

    The JSON or YAML mapping declares a comma, tab or semicolon delimiter
    (default tab for .tsv/.tab, comma otherwise), ``time_column``, ``time_unit``
    (s/ms/ns), run and assembly IDs, origin (external/test_only), canonical
    snapshot, and channel mappings. A channel can declare ``quality_column``
    (good/bad), ``sample_time_column`` and ``availability_time_column``.

    Shared time, or a channel's explicit sample time, is acquisition time:
    the observation instant for ``point`` (``aperture_s=0``) and the midpoint
    for ``effective_midpoint`` (a positive full width in seconds, split equally
    around the sample). It must never be a host read timestamp. Clock columns
    use the same mapping time unit and epoch; there is no implicit rebasing.
    Without a delivery column, ``available_at_s`` is the aperture end by
    offline convention, marked ``aperture_end_not_observed`` on the channel.
    This lower bound does not establish delivery latency or freshness. A mapped
    clock value must be present. If significant clock distinctions would be
    lost in journal seconds, supply times relative to a documented clock epoch.

    Missing measurements and bad quality flags produce explicit bad/null
    records at their acquisition times. The adapter does not fill gaps, infer
    commands or confirm OFF. Existing output paths are not overwritten.
    """
    source, mapping_path = Path(csv_path), Path(mapping_path)
    mapping = _decode(mapping_path.read_bytes(), mapping_path, allow_yaml=True)
    _check_json(mapping, public=True)
    _check_public_names(_mapping_strings(mapping), "mapping text")
    _object_keys(mapping, _MAPPING, ("delimiter",), "mapping")
    time_column = _text(mapping["time_column"], "mapping.time_column")
    time_unit = _text(mapping["time_unit"], "mapping.time_unit")
    if time_unit not in _TIME_EXPONENT:
        raise ContractError("mapping.time_unit must be s, ms or ns")
    default_delimiter = "\t" if source.suffix.lower() in (".tsv", ".tab") else ","
    delimiter = mapping.get("delimiter", default_delimiter)
    if delimiter not in (",", "\t", ";"):
        raise ContractError("mapping.delimiter must be a comma, tab or semicolon")
    origin = mapping["origin"]
    if not isinstance(origin, dict) or origin.get("kind") not in ("external", "test_only"):
        raise ContractError("tabular origin.kind must be external or test_only")
    channels, half_width, columns = _channel_specs(mapping)
    try:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            records = list(
                _tabular_records(
                    csv.reader(stream, delimiter=delimiter, strict=True),
                    mapping["channels"],
                    columns,
                    time_column,
                    _TIME_EXPONENT[time_unit],
                    half_width,
                )
            )
    except (csv.Error, UnicodeError):
        raise ContractError("invalid UTF-8 delimited table") from None
    journal = {
        "schema_version": 1,
        "run_id": _text(mapping["run_id"], "mapping.run_id"),
        "assembly_id": _text(mapping["assembly_id"], "mapping.assembly_id"),
        "origin": origin,
        "snapshot": mapping["snapshot"],
        "channels": channels,
        "records": records,
        "commands": [],
    }
    _validate_journal(journal)
    encoded = _encode_json(journal).encode("utf-8")
    with Path(output_journal_path).open("xb") as stream:
        stream.write(encoded)
    return journal
