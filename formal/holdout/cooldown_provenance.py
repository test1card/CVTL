"""Replay saved physical acquisition bytes and bind their clocks to a cooldown plan."""

import csv
import hashlib
import json
import math
import shutil
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from formal.holdout.assess_family import (
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
)
from formal.holdout.cooldown_schedule import _utc
from formal.holdout.reference_watts import MissingReference, required


def mapped_clock_policy(clock):
    if not isinstance(clock, dict):
        return clock
    return {
        key: value
        for key, value in clock.items()
        if key not in {"epoch_utc", "acquisition_started_utc"}
    }


def normalization_recipe_sha256(
    mapping, input_format, *, rollback=None, source_suffix=None
):
    """Freeze replay settings, leaving capture identity and epoch for the acquisition."""
    origin = {
        key: value
        for key, value in mapping["origin"].items()
        if key
        not in {
            "physical_acquisition_id",
            "capture_id",
            "acquisition_id",
            "raw_sha256",
            "export_sha256",
        }
    }
    snapshot = dict(mapping["snapshot"])
    snapshot["clock"] = mapped_clock_policy(snapshot["clock"])
    policy = dict(mapping, origin=origin, snapshot=snapshot)
    if input_format == "tabular":
        if "delimiter" not in policy:
            if source_suffix is None:
                raise ValueError(
                    "tabular mapping needs an explicit delimiter or planned source suffix"
                )
            policy["delimiter"] = (
                "\t" if source_suffix.lower() in {".tsv", ".tab"} else ","
            )
        if rollback is not None:
            raise ValueError(
                "tabular normalization does not have a clock rollback parameter"
            )
    elif input_format == "cryodaq-v1":
        policy.setdefault("delimiter", ",")
        if any(
            type(spec.get("scale")) is bool for spec in mapping["channels"].values()
        ):
            raise TypeError("CryoDAQ channel scale must be numeric, not boolean")
        if rollback is None or rational(rollback) < 0:
            raise ValueError(
                "CryoDAQ normalization needs a nonnegative clock rollback tolerance"
            )
        rollback = str(rational(rollback))
    else:
        raise ValueError("unsupported physical normalization format")
    encoded = json.dumps(
        {
            "input_format": input_format,
            "mapping": policy,
            "max_clock_rollback_s": rollback,
        },
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _descriptor(base, descriptor):
    return base / name(required(descriptor, "path")), digest_text(
        required(descriptor, "sha256")
    )


def _checked(path, digest):
    if _sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def _snapshot_capture(source, directory, input_format, expected):
    from cvtl_v2._c1_cryodaq_v1 import (
        _SQLITE_SUFFIXES,
        _is_sqlite_file,
        resolve_cryodaq_v1_inputs,
    )

    snapshot = directory / "capture" / source.name
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir():
        if input_format != "cryodaq-v1":
            raise ValueError("only CryoDAQ v1 accepts a capture directory")
        snapshot.mkdir(parents=True)
        # Discover and order the actual input on the private copy. Opening an
        # original SQLite database, even read-only, can create a shared-memory file.
        candidates = [
            path
            for path in source.iterdir()
            if path.is_file()
            and (path.suffix.lower() in _SQLITE_SUFFIXES or _is_sqlite_file(path))
        ]
        for relative in (
            "archive/tables/measured_values.csv",
            "tables/measured_values.csv",
            "measured_values.csv",
        ):
            path = source / relative
            if path.is_file():
                candidates.append(path)
    else:
        candidates = [source]
    for path in set(candidates):
        if _is_sqlite_file(path):
            for suffix in ("-wal", "-journal"):
                sidecar = Path(str(path) + suffix)
                if sidecar.exists() and sidecar.stat().st_size:
                    raise MissingReference(
                        "SQLite capture needs a sealed, checkpointed database"
                    )
        dest = snapshot / path.relative_to(source) if source.is_dir() else snapshot
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    if not source.is_dir():
        _checked(snapshot, expected)
        return snapshot, {source.name: expected}, set()
    selected = resolve_cryodaq_v1_inputs(snapshot)
    members = {str(path.relative_to(snapshot)): _sha(path) for path in selected}
    manifest = "\n".join(f"{relative}:{digest}" for relative, digest in members.items())
    if hashlib.sha256(manifest.encode("utf-8")).hexdigest() != expected:
        raise ValueError("CryoDAQ directory SHA-256 mismatch")
    other_exports = {
        _sha(snapshot / path.relative_to(source))
        for path in candidates
        if str(path.relative_to(source)) not in members
    }
    return snapshot, members, other_exports


def fixed_cryodaq_epoch(mapping):
    """Use the native ISO reader's precision and interpretation of naive times."""
    if "t0_iso" not in mapping:
        return None
    epoch = datetime.fromisoformat(mapping["t0_iso"].strip())
    return (
        epoch.replace(tzinfo=UTC) if epoch.tzinfo is None else epoch.astimezone(UTC)
    ).isoformat()


def _cryodaq_epoch(staged_raw, mapping):
    """Recover the same UTC origin the native adapter subtracts from raw UTC."""
    from cvtl_v2._c1_cryodaq_v1 import (
        _is_sqlite_file,
        _iter_csv_rows,
        _iter_sqlite_rows,
        _parse_specs,
        resolve_cryodaq_v1_inputs,
    )

    fixed = fixed_cryodaq_epoch(mapping)
    if fixed is not None:
        return fixed
    _, lookup = _parse_specs(mapping)
    first = min(
        row[0]
        for path in resolve_cryodaq_v1_inputs(staged_raw)
        for row in (
            _iter_sqlite_rows(path, lookup)
            if _is_sqlite_file(path)
            else _iter_csv_rows(path, mapping.get("delimiter", ","), lookup)
        )
    )
    # Preserve the numeric UTC instant used by the adapter. datetime.fromtimestamp
    # alone rounds to microseconds and can conflate distinct SQLite epochs.
    whole = math.floor(first)
    stamp = datetime.fromtimestamp(whole, UTC).strftime("%Y-%m-%dT%H:%M:%S")
    fraction = format(Decimal.from_float(first - whole), "f")
    return stamp + (fraction[1:] if "." in fraction else "") + "+00:00"


def _last_tabular_delivery(source, mapping):
    """Keep the original decimal clock for the anchor cutoff comparison."""
    from cvtl_v2._c1_tabular import _TIME_EXPONENT, _channel_specs, _read_time

    _, half_widths, _ = _channel_specs(mapping)
    offsets = {}
    for channel, spec in mapping["channels"].items():
        if "availability_time_column" in spec:
            column, offset = spec["availability_time_column"], 0
        else:
            column = spec.get("sample_time_column", mapping["time_column"])
            offset = half_widths[channel]
        offsets[column] = max(offset, offsets.get(column, 0))
    default_delimiter = "\t" if source.suffix.lower() in {".tsv", ".tab"} else ","
    exponent = _TIME_EXPONENT[mapping["time_unit"]]
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(
            stream, delimiter=mapping.get("delimiter", default_delimiter), strict=True
        )
        indexed = [
            (index, offsets[col])
            for index, col in enumerate(next(rows))
            if col in offsets
        ]
        return max(
            _read_time(row[index], exponent, "anchor acquisition clock") + offset
            for row in rows
            for index, offset in indexed
        )


def read_replayed_acquisition(
    base,
    entry,
    normalized_path,
    *,
    expected_origin="physical",
    passport_sha256=None,
    track_availability=False,
):
    """Return verified source digests and the exact journal replayed by the C1 adapter."""
    try:
        return _replay(
            base,
            entry,
            normalized_path,
            expected_origin,
            passport_sha256,
            track_availability,
        )
    except FileNotFoundError as error:
        raise MissingReference(
            f"missing acquisition file: {error.filename or error}"
        ) from error


def _replay(
    base, entry, normalized_path, expected_origin, passport_sha256, track_availability
):
    from cvtl_v2._c1_cryodaq_v1 import adapt_cryodaq_v1_to_journal
    from cvtl_v2._c1_tabular import adapt_tabular_to_journal
    from cvtl_v2.contracts import _decode

    if expected_origin != "physical":
        raise ValueError("physical acquisition replay requires physical origin")
    journal_sha = digest_text(required(entry, "journal_sha256"))
    raw_path, raw_sha = _descriptor(base, required(entry, "raw"))
    map_path, map_sha = _descriptor(base, required(entry, "mapping"))
    receipt_path, receipt_sha = _descriptor(base, required(entry, "receipt"))
    receipt, _ = read(receipt_path, receipt_sha)
    input_format = required(receipt, "input_format")
    if input_format not in {"cryodaq-v1", "tabular"}:
        raise MissingReference(
            "physical replay requires a CryoDAQ v1 or tabular acquisition"
        )
    inputs = required(receipt, "input_sha256")
    receipt_passport = digest_text(required(inputs, "passport"))
    if (
        required(inputs, "input") != raw_sha
        or required(inputs, "mapping") != map_sha
        or required(required(receipt, "output_sha256"), "normalized-journal.json")
        != journal_sha
        or (
            passport_sha256 is not None
            and receipt_passport != digest_text(passport_sha256)
        )
    ):
        raise ValueError(
            "C1 receipt differs from acquisition input, mapping, passport or journal"
        )
    settings = required(receipt, "settings")
    with TemporaryDirectory(prefix="cvtl-cooldown-replay-") as directory:
        root = Path(directory)
        staged_raw, raw_files, extra = _snapshot_capture(
            raw_path, root, input_format, raw_sha
        )
        mapping_path = root / ("mapping" + map_path.suffix)
        shutil.copyfile(map_path, mapping_path)
        _checked(mapping_path, map_sha)
        mapping = _decode(mapping_path.read_bytes(), mapping_path, allow_yaml=True)
        rollback = (
            required(settings, "max_clock_rollback_s")
            if input_format == "cryodaq-v1"
            else None
        )
        recipe = normalization_recipe_sha256(
            mapping, input_format, rollback=rollback, source_suffix=staged_raw.suffix
        )
        replayed = root / "normalized.json"
        epoch = None
        last_delivery = None
        if input_format == "cryodaq-v1":
            adapt_cryodaq_v1_to_journal(
                staged_raw,
                mapping_path,
                replayed,
                max_clock_rollback_s=float(rational(rollback)),
            )
            epoch = _cryodaq_epoch(staged_raw, mapping)
        else:
            adapt_tabular_to_journal(staged_raw, mapping_path, replayed)
            if track_availability:
                last_delivery = _last_tabular_delivery(staged_raw, mapping)
        _checked(replayed, journal_sha)
    journal, _ = read(Path(normalized_path), journal_sha)
    origin = journal["origin"]
    if origin["kind"] not in {"external", "cvtl"}:
        raise ValueError("physical replay received a nonphysical journal")
    clock = journal["snapshot"]["clock"]
    if isinstance(clock, dict) and "epoch_utc" in clock:
        declared = name(clock["epoch_utc"])
        if epoch is not None and _utc(declared) != _utc(epoch):
            raise ValueError(
                "declared journal epoch differs from the native UTC origin"
            )
        _utc(declared)
        epoch = declared
    for descriptor in entry.get("related_captures", []):
        path, digest = _descriptor(base, descriptor)
        _checked(path, digest)
        extra.add(digest)
    captures = {raw_sha, *raw_files.values(), *extra}
    for key in ("raw_sha256", "export_sha256"):
        if key in origin and digest_text(origin[key]) not in captures:
            raise ValueError(f"normalized journal {key} has no verified capture bytes")
    ids = {
        name(record[key])
        for record in (entry, origin)
        for key in ("physical_acquisition_id", "capture_id", "acquisition_id")
        if key in record
    }
    aliases = {
        channel: (
            spec.get("instrument_id"),
            spec.get("source_channel", spec.get("column")),
        )
        for channel, spec in mapping["channels"].items()
    }
    observed_delivery_channels = []
    if input_format == "tabular":
        acquisition_columns = {mapping["time_column"]} | {
            spec["sample_time_column"]
            for spec in mapping["channels"].values()
            if "sample_time_column" in spec
        }
        observed_delivery_channels = sorted(
            channel
            for channel, spec in mapping["channels"].items()
            if "availability_time_column" in spec
            and spec["availability_time_column"] not in acquisition_columns
        )
    return captures | {journal_sha, map_sha, receipt_sha}, {
        "journal": journal,
        "input_format": input_format,
        "normalization_recipe_sha256": recipe,
        "capture_ids": sorted(ids),
        "raw_sha256": raw_sha,
        "raw_files": raw_files,
        "mapping_sha256": map_sha,
        "receipt_sha256": receipt_sha,
        "passport_sha256": receipt_passport,
        "related_capture_sha256": sorted(extra),
        "aliases": aliases,
        "observed_delivery_channels": observed_delivery_channels,
        "exact_tabular_last_available_s": last_delivery,
        "t0_iso": mapping.get("t0_iso"),
        "effective_t0_utc": epoch,
    }


def _alignment(base, plan, spec, entry, primary, external):
    descriptor = required(entry, "alignment")
    path, digest = _descriptor(base, descriptor)
    if digest != digest_text(required(spec, "alignment_sha256")):
        raise ValueError("external alignment differs from the frozen digest")
    doc, _ = read(path, digest)
    scope = {
        "model": "shared_acquisition_clock",
        "primary_journal_sha256": plan["journal_sha256"],
        "external_journal_sha256": spec["sha256"],
        "run_id": plan["run_id"],
        "assembly_id": primary["journal"]["assembly_id"],
        "alignment_evidence_id": name(required(spec, "alignment_evidence_id")),
    }
    for key, expected in scope.items():
        if required(doc, key) != expected:
            raise ValueError(f"external alignment differs from planned {key}")
    if (
        primary["journal"]["snapshot"]["clock"]
        != external["journal"]["snapshot"]["clock"]
    ):
        raise ValueError("external acquisition uses an unconverted timebase")
    epochs = [
        _utc(src["effective_t0_utc"]) if src["effective_t0_utc"] is not None else None
        for src in (primary, external)
    ]
    if None in epochs and primary["input_format"] != external["input_format"]:
        raise MissingReference("mixed acquisition formats require a common UTC epoch")
    if epochs[0] != epochs[1]:
        raise ValueError("external mapping resets the acquisition epoch")
    window = interval(required(doc, "window_s"), strict=True)
    lo, hi = interval(required(plan, "window_s"), strict=True)
    if window[0] > lo or window[1] < hi:
        raise MissingReference("shared clock alignment does not cover the cooldown")
    offset = rational(required(doc, "offset_bound_s"))
    drift = rational(required(doc, "drift_bound_s_per_s"))
    maximum = rational(required(spec, "maximum_alignment_uncertainty_s"))
    if min(offset, drift, maximum) < 0:
        raise ValueError("negative shared clock uncertainty")
    # offset bounds the discrepancy at the left endpoint of the attested span.
    bound = offset + (window[1] - window[0]) * drift
    if bound > maximum:
        raise MissingReference(
            "external alignment exceeds its frozen timing uncertainty"
        )
    return digest, window, bound


def physical_provenance(base, plan, evidence, passport, journal_paths):
    """Replay the primary acquisition and each supplied, frozen external journal."""
    from cvtl_v2.contracts import validate_pair, validate_passport

    if plan["origin"] == "test_only":
        return set(journal_paths), {}
    if plan["origin"] != "physical":
        raise ValueError("unknown planned origin")
    try:
        path, passport_sha = _descriptor(base, required(evidence, "passport"))
        if passport_sha != digest_text(required(plan, "passport_sha256")):
            raise ValueError("passport differs from the frozen digest")
        exact_passport, _ = read(path, passport_sha)
        if exact_passport != passport:
            raise ValueError("supplied passport differs from its verified bytes")
        # Canonical schema validation accepts native numbers. Both representations
        # derive from the same hashed document (the holdout side preserves decimals).
        passport_bytes = path.read_bytes()
        if hashlib.sha256(passport_bytes).hexdigest() != passport_sha:
            raise ValueError("passport bytes changed during verification")
        canonical = json.loads(passport_bytes)
        validate_passport(canonical)
        if canonical["status"] != "owner_accepted":
            raise MissingReference(
                "physical cooldown requires an owner_accepted passport"
            )
        rows = keyed(
            required(evidence, "acquisition_sources"),
            lambda row: digest_text(required(row, "journal_sha256")),
        )
        primary = digest_text(required(plan, "journal_sha256"))
        externals = keyed(
            plan.get("external_journals", []),
            lambda row: digest_text(required(row, "sha256")),
        )
        if (
            rows.keys() - {primary, *externals}
            or set(journal_paths) - {primary, *externals}
            or primary in externals
        ):
            raise ValueError("unplanned acquisition journal")
        if rows.keys() != journal_paths.keys() or rows.keys() != {primary, *externals}:
            raise MissingReference(
                "missing physical acquisition replay or normalized journal"
            )
        digests, sources = set(), {}
        for sha, row in rows.items():
            verified, meta = read_replayed_acquisition(
                base, row, journal_paths[sha], passport_sha256=passport_sha
            )
            journal = meta["journal"]
            validate_pair(journal, canonical)
            if journal["run_id"] != plan["run_id"]:
                raise ValueError("acquisition journal differs from the frozen run")
            sources[sha] = meta
            digests.update(verified)
        for sha in externals:
            digest, window, bound = _alignment(
                base, plan, externals[sha], rows[sha], sources[primary], sources[sha]
            )
            sources[sha].update(
                alignment_sha256=digest,
                alignment_window_s=window,
                alignment_uncertainty_s=bound,
            )
            digests.add(digest)
        return digests, sources
    except FileNotFoundError as error:
        raise MissingReference(
            f"missing physical provenance file: {error.filename or error}"
        ) from error
