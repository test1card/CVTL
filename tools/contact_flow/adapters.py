"""Read existing CVTL artifacts into the contact-flow journal v1.

Two read-only adapters, no hardware, no Rust build, no new instrument service:

  adapt_rust(run_directory, mapping)          -> journal dict
  adapt_phase_b(meta_path, csv_path, mapping) -> journal dict

CLI (write-once, output must not exist; a receipt is written next to it):

  python3 -B -m tools.contact_flow.adapters rust RUN_DIR MAPPING.json --output NEW.json
  python3 -B -m tools.contact_flow.adapters phase-b META.json TICKS.csv MAPPING.json --output NEW.json

Mapping (all keys optional except assembly_id and origin):

  {
    "assembly_id": "A1-loop-test-only",
    "run_id": "run-01",
    "origin": {"kind": "test_only", "description": "A1 cooldown raw, adapter re-read"},
    "snapshot": {"scheme": "...", "software": "...", "clock": "..."},
    "channels": {"U_A": {"location": "branch:a", "reconstruction": "previous", "max_gap_s": 1.0}},
    "aperture": {"kind": "point", "point": "read_finished", "source": "NPLC 1 at 10 us/PLC", "test_only": true},
    "screens": [],
    "epoch_ns": 0
  }

`aperture` is an explicit, sourced assumption applied to EVERY channel.  Without
it the measured read interval (read_started_ns..read_finished_ns) is kept as a
finite aperture, t_s is its midpoint, and snapshot.calibration marks the real
instrument aperture as missing.  The adapter never invents values, channels,
screens or a truth reference: a1_step_v1, truth/estimates/observations and every
private field are not read at all.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCHEMA_VERSION = 1
ADAPTER_ID = "tools.contact_flow.adapters"
ADAPTER_VERSION = 1
MAX_LINE = 4 << 20
MAX_FRAMES = 1_000_000

STANDARD = ("T1", "T2", "Tf", "U_A", "I_A", "U_B", "I_B")
RANK = {name: index for index, name in enumerate(STANDARD)}
TEMP_POINTS = {"stage1": "T1", "stage2": "T2", "tf": "Tf"}
FLAGS = ("source_connected", "thermometer_connected", "missed_tick", "queue_fault", "journal_ok")
APERTURE_MODELS = ("point", "effective_midpoint")
ELECTRICAL = {"U_A": ("a", "voltage_v"), "I_A": ("a", "current_a"),
              "U_B": ("b", "voltage_v"), "I_B": ("b", "current_a")}
FORBIDDEN = ("truth", "private", "qc_true", "contact_energy")
UNITS = {"K", "V", "A", "Pa", "W"}
ALLOWED_MAPPING = {"assembly_id", "run_id", "origin", "snapshot", "channels",
                   "aperture", "screens", "epoch_ns"}
ALLOWED_SNAPSHOT = {"assembly", "scheme", "calibration", "software", "clock"}
ALLOWED_CHANNEL = {"unit", "location", "reconstruction", "max_gap_s", "aperture_model"}
PB_COLUMNS = ("tick", "scheduled_ns", "started_ns", "a_sample_ns", "b_sample_ns",
              "a_read_started_ns", "a_read_finished_ns", "b_read_started_ns",
              "b_read_finished_ns", "command_sent_ns", "command_ack_ns",
              "a_voltage_v", "a_current_a", "b_voltage_v", "b_current_a",
              "target_w", "reference_w")
PB_INT = ("tick", "scheduled_ns", "started_ns", "a_sample_ns", "b_sample_ns",
          "a_read_started_ns", "a_read_finished_ns", "b_read_started_ns",
          "b_read_finished_ns", "command_sent_ns", "command_ack_ns")


class AdapterError(ValueError):
    """A structural or contractual input problem (CLI exit code 2)."""


# ---------------------------------------------------------------- small helpers

def _sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_json(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _finite(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdapterError(f"{where}: expected a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise AdapterError(f"{where}: non-finite value")
    return result


def _us(value, where, optional=True):
    if value is None:
        if optional:
            return None
        raise AdapterError(f"{where}: required integer timestamp is missing")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AdapterError(f"{where}: expected a non-negative integer ns, got {value!r}")
    return value


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise AdapterError(f"{where}: expected non-empty text")
    return value


def _reject_forbidden(value, path="mapping"):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and any(word in key.lower() for word in FORBIDDEN):
                raise AdapterError(f"{path}.{key}: truth/private fields are not allowed in adapter input")
            _reject_forbidden(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_forbidden(item, f"{path}[{index}]")


def _load_mapping(source):
    text = source
    candidate = Path(source)
    if candidate.is_file():
        text = candidate.read_text(encoding="utf-8")
    try:
        mapping = json.loads(text)
    except json.JSONDecodeError as error:
        raise AdapterError(f"mapping is not valid JSON: {error}") from None
    if not isinstance(mapping, dict):
        raise AdapterError("mapping must be a JSON object")
    _reject_forbidden(mapping)
    unknown = set(mapping) - ALLOWED_MAPPING
    if unknown:
        raise AdapterError(f"mapping: unsupported keys {sorted(unknown)}")
    assembly = _text(mapping.get("assembly_id"), "mapping.assembly_id")
    origin = mapping.get("origin")
    if not isinstance(origin, dict):
        raise AdapterError("mapping.origin object is required (kind, description)")
    kind = origin.get("kind")
    if kind not in ("test_only", "external", "cvtl"):
        raise AdapterError("mapping.origin.kind must be test_only, external or cvtl")
    description = origin.get("description")
    if description is not None:
        description = _text(description, "mapping.origin.description")
    snapshot = mapping.get("snapshot") or {}
    if not isinstance(snapshot, dict):
        raise AdapterError("mapping.snapshot must be an object")
    unknown = set(snapshot) - ALLOWED_SNAPSHOT
    if unknown:
        raise AdapterError(f"mapping.snapshot: unsupported keys {sorted(unknown)}")
    if mapping.get("screens"):
        raise AdapterError("mapping.screens: no screen channel exists in this source; the adapter does not invent one")
    aperture = _aperture_spec(mapping.get("aperture"))
    channels = _channel_specs(mapping.get("channels") or {}, aperture)
    return {
        "assembly_id": assembly,
        "run_id": mapping.get("run_id"),
        "origin_kind": kind,
        "origin_description": description,
        "snapshot": snapshot,
        "channels": channels,
        "aperture": aperture,
        "epoch_ns": _us(mapping.get("epoch_ns"), "mapping.epoch_ns"),
    }


def _aperture_spec(spec):
    if spec is None:
        raise AdapterError(
            "mapping.aperture is required: a recorded read interval is not an instrument aperture. "
            'Declare {"kind":"point","point":"read_finished","source":"...","test_only":true} or '
            '{"kind":"effective_midpoint","aperture_s":0.1,"source":"...","test_only":false}')
    if not isinstance(spec, dict):
        raise AdapterError("mapping.aperture must be an object")
    unknown = set(spec) - {"kind", "source", "test_only", "point", "aperture_s"}
    if unknown:
        raise AdapterError(f"mapping.aperture: unsupported keys {sorted(unknown)}")
    kind = spec.get("kind")
    if kind not in ("point", "effective_midpoint"):
        raise AdapterError("mapping.aperture.kind must be point or effective_midpoint")
    source = _text(spec.get("source"), "mapping.aperture.source")
    if not isinstance(spec.get("test_only"), bool):
        raise AdapterError("mapping.aperture.test_only must be explicit true or false")
    point, aperture_s = spec.get("point"), spec.get("aperture_s")
    if kind == "point":
        if spec["test_only"] is not True:
            raise AdapterError("mapping.aperture: collapsing a read interval to a point is an assumption; "
                               "test_only must be true")
        if point not in ("read_started", "read_finished", "read_midpoint", "sample"):
            raise AdapterError("mapping.aperture.point must be read_started, read_finished, read_midpoint or sample")
    else:
        if aperture_s is None:
            raise AdapterError("mapping.aperture: effective_midpoint needs an explicit aperture_s assumption")
        aperture_s = _finite(aperture_s, "mapping.aperture.aperture_s")
        if aperture_s <= 0:
            raise AdapterError("mapping.aperture.aperture_s must be positive")
        if spec["test_only"] is not False:
            raise AdapterError("mapping.aperture: an assumed effective aperture must be test_only:false and sourced")
    assumption = (f"{kind} aperture assumed from source '{source}'"
                  + (f", point={point}" if kind == "point" else f", aperture_s={aperture_s}")
                  + ("; TEST-ONLY approximation of the unrecorded instrument aperture" if spec["test_only"]
                     else "; declared reconstruction, not a recorded aperture"))
    return {
        "kind": kind, "status": "declared_test_only" if spec["test_only"] else "declared",
        "model": kind, "source": source, "test_only": spec["test_only"],
        "aperture_s": aperture_s, "point": point, "assumption": assumption,
    }


def _channel_specs(overrides, aperture):
    if not isinstance(overrides, dict):
        raise AdapterError("mapping.channels must be an object")
    unknown = set(overrides) - set(STANDARD)
    if unknown:
        raise AdapterError(f"mapping.channels: unsupported channel names {sorted(unknown)}")
    model = "point" if aperture["kind"] == "point" else "effective_midpoint"
    default = {
        "T1": ("K", "stage1", "linear"), "T2": ("K", "stage2", "linear"), "Tf": ("K", "tf", "linear"),
        "U_A": ("V", "branch:a", "previous"), "I_A": ("A", "branch:a", "previous"),
        "U_B": ("V", "branch:b", "previous"), "I_B": ("A", "branch:b", "previous"),
    }
    result = {}
    for name in STANDARD:
        unit, location, reconstruction = default[name]
        entry = {"unit": unit, "location": location, "reconstruction": reconstruction,
                 "max_gap_s": 1.0, "aperture_model": model}
        extra = overrides.get(name) or {}
        if not isinstance(extra, dict):
            raise AdapterError(f"mapping.channels.{name} must be an object")
        unknown = set(extra) - ALLOWED_CHANNEL
        if unknown:
            raise AdapterError(f"mapping.channels.{name}: unsupported keys {sorted(unknown)}")
        entry.update(extra)
        if entry["unit"] not in UNITS:
            raise AdapterError(f"mapping.channels.{name}.unit must be one of {sorted(UNITS)}")
        _text(entry["location"], f"mapping.channels.{name}.location")
        if entry["reconstruction"] not in ("linear", "previous"):
            raise AdapterError(f"mapping.channels.{name}.reconstruction must be linear or previous")
        if entry["aperture_model"] not in ("point", "effective_midpoint"):
            raise AdapterError(f"mapping.channels.{name}.aperture_model must be point or effective_midpoint")
        entry["max_gap_s"] = _finite(entry["max_gap_s"], f"mapping.channels.{name}.max_gap_s")
        if entry["max_gap_s"] <= 0:
            raise AdapterError(f"mapping.channels.{name}.max_gap_s must be positive")
        result[name] = entry
    return result


def _window(sample, aperture, epoch_ns, sample_ns=None):
    """Return (t_s, start_s, end_s) for one sample, or None when it has no time."""
    start = _us(sample.get("read_started_ns"), "read_started_ns")
    end = _us(sample.get("read_finished_ns"), "read_finished_ns")
    if start is None and end is None:
        if sample_ns is None:
            return None
        start = end = sample_ns
    elif start is None:
        start = end
    elif end is None:
        end = start
    if end < start:
        raise AdapterError(f"inverted read interval {start}..{end}")
    middle = t_ns = (start + end) / 2.0
    if aperture["kind"] == "point":
        choice = aperture["point"]
        if choice == "sample":
            if sample_ns is None:
                raise AdapterError("mapping.aperture.point=sample but no sample time exists")
            instant = float(sample_ns)
        else:
            instant = {"read_started": float(start), "read_finished": float(end),
                       "read_midpoint": middle}[choice]
        start = end = t_ns = instant
    elif aperture["aperture_s"]:
        half = aperture["aperture_s"] * 0.5e9
        start, end = middle - half, middle + half
    return ((t_ns - epoch_ns) / 1e9, (start - epoch_ns) / 1e9, (end - epoch_ns) / 1e9)


def _quality(value):
    if value is None:
        return "bad"
    if value == "measured":
        return "good"
    if value in ("missing", "invalid"):
        return "bad"
    raise AdapterError(f"unknown sample quality {value!r}")


def _quality_from_flags(quality, kind, flags):
    if quality != "good" or not flags:
        return quality
    if kind == "power" and flags.get("source_connected") is False:
        return "bad"
    if kind == "temp" and flags.get("thermometer_connected") is False:
        return "bad"
    if flags.get("missed_tick") is True or flags.get("queue_fault") is True or flags.get("journal_ok") is False:
        return "bad"
    return quality


def _record(channel, window, value, quality, available_s=None):
    t_s, start_s, end_s = window
    if available_s is None or available_s < end_s:
        available_s = end_s
    return {"channel": channel, "t_s": t_s, "aperture_start_s": start_s,
            "aperture_end_s": end_s, "available_at_s": available_s,
            "value": None if value is None else float(value), "quality": quality}


def _monotonic(records):
    previous = {}
    for item in records:
        name, t_s = item["channel"], item["t_s"]
        if name in previous and t_s <= previous[name]:
            raise AdapterError(f"two samples of {name} share the measurement time {t_s}; "
                               "the journal needs strictly increasing per-channel time")
        previous[name] = t_s


def _origin(mapping, raw_sha, extra=None):
    description = mapping["origin_description"] or (
        f"read-only adapter pass ({mapping['origin_kind']}, source digest {hashlib.sha256(str(raw_sha).encode()).hexdigest()[:16]})")
    origin = {"kind": mapping["origin_kind"], "description": description}
    if raw_sha:
        origin["raw_sha256"] = str(raw_sha).lower()
    if extra:
        origin.update(extra)
    if origin["kind"] == "cvtl" and not re.fullmatch(r"[0-9a-f]{64}", origin.get("raw_sha256") or ""):
        raise AdapterError("origin.kind=cvtl requires origin.raw_sha256")
    return origin


def _snapshot(mapping, aperture, clock, source_format):
    user = mapping["snapshot"]
    statement = {
        "status": aperture["status"], "model": aperture["model"],
        "source": aperture["source"], "test_only": aperture["test_only"],
        "aperture_assumption": aperture["assumption"],
        "statement": (
            "t_s is the mapping-declared instant or midpoint; the recorded read interval was "
            "read_started_ns..read_finished_ns and the true instrument aperture is not recorded, "
            "so every aperture here is a declared assumption, not a measurement"
        ),
    }
    calibration = user.get("calibration")
    if calibration is None:
        calibration = {"aperture": statement}
        calibration["aperture_assumption"] = aperture["assumption"]
    elif isinstance(calibration, str):
        calibration = {"note": calibration, "aperture": statement}
    elif isinstance(calibration, dict):
        calibration = dict(calibration)
        calibration["aperture"] = statement
        calibration.setdefault("aperture_assumption", aperture["assumption"])
    else:
        raise AdapterError("mapping.snapshot.calibration must be text or an object")
    result = {
        "assembly": user.get("assembly", mapping["assembly_id"]),
        "scheme": user.get("scheme", "contact_flow_journal_v1: one record per channel per acquisition frame"),
        "calibration": calibration,
        "software": user.get("software", {"adapter": ADAPTER_ID, "adapter_version": ADAPTER_VERSION,
                                          "source_format": source_format}),
        "clock": user.get("clock", clock),
    }
    _reject_forbidden(result, "snapshot")
    return result


def _journal(mapping, origin, snapshot, records, commands):
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": mapping["run_id"],
        "assembly_id": mapping["assembly_id"],
        "origin": origin,
        "snapshot": snapshot,
        "channels": mapping["channels"],
        "records": records,
        "commands": commands,
    }


# ---------------------------------------------------------------- raw.ndjson.zst

def _raw_path(run_directory):
    path = Path(run_directory)
    if path.is_dir():
        for name in ("raw.ndjson.zst", "raw.ndjson"):
            if (path / name).is_file():
                return path / name
        raise AdapterError(f"{path}: no raw.ndjson.zst or raw.ndjson in run directory")
    if path.is_file():
        return path
    raise AdapterError(f"{path}: not a run directory or raw journal file")


def _iter_lines(path):
    if path.suffix != ".zst":
        with open(path, "rb") as handle:
            yield from _bounded(handle)
        return
    zstd = shutil.which("zstd")
    if not zstd:
        raise AdapterError("zstd CLI not found on PATH (needed to read raw.ndjson.zst)")
    process = subprocess.Popen([zstd, "-dcq", "--", str(path)], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        yield from _bounded(process.stdout)
    finally:
        if process.poll() is None:
            process.kill()
        error = process.stderr.read().decode("utf-8", "replace").strip()
        code = process.wait()
        process.stdout.close()
        process.stderr.close()
        if code != 0:
            raise AdapterError(f"zstd failed on {path} (exit {code}): {error}")


def _bounded(stream):
    buffer = b""
    while True:
        chunk = stream.read(1 << 20)
        if not chunk:
            break
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if len(line) > MAX_LINE:
                raise AdapterError("raw record exceeds the line bound")
            yield line
    if buffer.strip():
        yield buffer


def _hash_decoded(path):
    if path.suffix != ".zst":
        return _sha_file(path)
    zstd = shutil.which("zstd")
    if not zstd:
        raise AdapterError("zstd CLI not found on PATH")
    digest = hashlib.sha256()
    process = subprocess.Popen([zstd, "-dcq", "--", str(path)], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert process.stdout is not None
    try:
        for chunk in iter(lambda: process.stdout.read(1 << 20), b""):
            digest.update(chunk)
    finally:
        process.stdout.close()
        code = process.wait()
    if code != 0:
        raise AdapterError(f"zstd failed while hashing {path} (exit {code})")
    return digest.hexdigest()


def _prune_input(record, index):
    frame = record.get("frame")
    if not isinstance(frame, dict):
        raise AdapterError(f"inputs record {index} has no frame object")
    power = frame.get("power") or []
    temps = frame.get("temperatures") or []
    if not isinstance(power, list) or not isinstance(temps, list):
        raise AdapterError(f"inputs record {index}: power/temperatures must be arrays")
    return {
        "correlation": record.get("correlation") or {},
        "generation": record.get("generation"),
        "scheduled_ns": _us(frame.get("scheduled_ns"), "frame.scheduled_ns"),
        "measured_ns": _us(frame.get("measured_ns"), "frame.measured_ns"),
        "power": [{key: sample.get(key) for key in
                   ("channel", "quality", "voltage_v", "current_a",
                    "read_started_ns", "read_finished_ns")} for sample in power],
        "flags": {key: frame.get(key) for key in FLAGS},
        "temps": [{key: sample.get(key) for key in
                   ("point", "quality", "temperature_k",
                    "read_started_ns", "read_finished_ns")} for sample in temps],
    }


def _prune_control(record, index):
    keys = ("requested_w", "limited_w", "measured_w", "targets_w",
            "slew_limited", "power_limited", "current_limited")
    return {"correlation": record.get("correlation") or {},
            "generation": record.get("generation"), "at_ns": _us(record.get("at_ns"), "control.at_ns"),
            **{key: record.get(key) for key in keys}}


def _adapt_rust(run_directory, mapping_source):
    mapping = _load_mapping(mapping_source)
    path = _raw_path(run_directory)
    source_sha = _sha_file(path)
    inputs, controls, runs, skipped_generation = [], [], set(), 0
    for index, line in enumerate(_iter_lines(path), 1):
        if index > MAX_FRAMES:
            raise AdapterError(f"raw journal exceeds {MAX_FRAMES} records")
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise AdapterError(f"raw record {index}: {error}") from None
        if not isinstance(record, dict) or record.get("schema") != SCHEMA_VERSION:
            raise AdapterError(f"raw record {index}: only schema {SCHEMA_VERSION} is supported")
        run = record.get("run")
        if run is not None:
            runs.add(run)
        if record.get("kind") == "inputs":
            inputs.append(_prune_input(record, index))
        elif record.get("kind") == "control":
            controls.append(_prune_control(record, index))
    if len(runs) > 1:
        raise AdapterError(f"raw journal mixes runs: {sorted(map(str, runs))}")
    if not inputs:
        raise AdapterError("raw journal contains no inputs frames")
    generations = sorted({item["generation"] for item in inputs if isinstance(item["generation"], int)})
    used_generation = generations[-1] if generations else None
    if used_generation is not None:
        kept = [item for item in inputs if item["generation"] == used_generation]
        skipped_generation = len(inputs) - len(kept)
        inputs = kept
        controls = [item for item in controls if item["generation"] in (None, used_generation)]
    epoch_ns = mapping["epoch_ns"]
    if epoch_ns is None:
        first = inputs[0]
        starts = [_us(sample.get("read_started_ns"), "read_started_ns")
                  for sample in first["power"] + first["temps"]]
        starts = [value for value in starts if value is not None]
        if not starts:
            raise AdapterError("first inputs frame has no read_started_ns; pass mapping.epoch_ns")
        epoch_ns = min(starts)
    run_id = mapping["run_id"] or (sorted(runs)[0] if runs else path.parent.name)
    records, skipped_time, seen = [], 0, set()
    for item in inputs:
        correlation = item["correlation"]
        key = (correlation.get("type"), correlation.get("id"))
        if key in seen:
            raise AdapterError(f"duplicate inputs correlation {key}")
        seen.add(key)
        finishes = [value for value in
                    [_us(sample.get("read_finished_ns"), "read_finished_ns")
                     for sample in item["power"] + item["temps"]] if value is not None]
        candidates = finishes + ([item["measured_ns"]] if item["measured_ns"] is not None else [])
        available_s = ((max(candidates) if candidates else epoch_ns) - epoch_ns) / 1e9
        for sample in item["power"]:
            branch = sample.get("channel")
            if branch not in ("a", "b"):
                raise AdapterError(f"unexpected power channel {branch!r}")
            window = _window(sample, mapping["aperture"], epoch_ns)
            if window is None:
                skipped_time += 1
                continue
            quality = _quality_from_flags(_quality(sample.get("quality")), "power", item["flags"])
            for name, (wanted, key_name) in ELECTRICAL.items():
                if wanted != branch:
                    continue
                value = sample.get(key_name)
                value = None if value is None else _finite(value, f"power.{branch}.{key_name}")
                if quality == "good" and value is None:
                    raise AdapterError(f"measured power channel {branch} lacks {key_name}")
                records.append(_record(name, window, value, quality, available_s))
        for sample in item["temps"]:
            point = sample.get("point")
            name = TEMP_POINTS.get(point)
            if name is None:
                continue  # jacket is a boundary, not a screen; never exported as one
            window = _window(sample, mapping["aperture"], epoch_ns)
            if window is None:
                skipped_time += 1
                continue
            quality = _quality_from_flags(_quality(sample.get("quality")), "temp", item["flags"])
            value = sample.get("temperature_k")
            value = None if value is None else _finite(value, f"temperature.{point}")
            if quality == "good" and value is None:
                raise AdapterError(f"measured temperature {point} lacks temperature_k")
            records.append(_record(name, window, value, quality, available_s))
    commands = []
    for control in controls:
        at_ns = control["at_ns"]
        if at_ns is None:
            continue
        targets = control.get("targets_w")
        if targets is not None:
            if not isinstance(targets, list) or len(targets) != 2:
                raise AdapterError("control.targets_w must hold two numbers")
            targets = [_finite(value, "control.targets_w") for value in targets]
        command = {"t_s": (at_ns - epoch_ns) / 1e9, "available_at_s": (at_ns - epoch_ns) / 1e9,
                   "tick_id": control["correlation"].get("id"), "targets_w": targets,
                   "source": "control",
                   "field_source": {"requested_w": "control.requested_w", "limited_w": "control.limited_w",
                                    "measured_w": "control.measured_w"}}
        for key in ("requested_w", "limited_w", "measured_w"):
            value = control.get(key)
            command[key] = None if value is None else _finite(value, f"control.{key}")
        for key in ("slew_limited", "power_limited", "current_limited"):
            value = control.get(key)
            if value is not None and not isinstance(value, bool):
                raise AdapterError(f"control.{key} must be boolean or null")
            command[key] = value
        commands.append(command)
    records.sort(key=lambda item: (item["t_s"], RANK[item["channel"]]))
    _monotonic(records)
    clock = (f"monotonic_ns_since_run_epoch/1e9; epoch_ns={epoch_ns} "
             "(minimum read_started_ns of the first inputs frame); wall_time_s never used")
    journal = _journal(mapping, _origin(mapping, source_sha),
                       _snapshot(mapping, mapping["aperture"], clock, "cvtl raw.ndjson schema 1"),
                       records, commands)
    counts = {name: sum(1 for item in records if item["channel"] == name) for name in STANDARD}
    receipt = {
        "mode": "rust", "source": {"path": str(path.resolve()), "sha256": source_sha,
                                   "decoded_sha256": _hash_decoded(path), "bytes": path.stat().st_size},
        "epoch_ns": epoch_ns, "run_id": run_id, "generation": used_generation,
        "frames": {"inputs": len(inputs), "controls": len(controls),
                   "skipped_previous_generation": skipped_generation},
        "records": len(records), "records_by_channel": counts,
        "records_skipped_no_time": skipped_time, "commands": len(commands),
        "channels_missing_data": [name for name in STANDARD if counts[name] == 0],
        "aperture": {key: mapping["aperture"][key]
                     for key in ("kind", "status", "model", "source", "test_only", "assumption")},
        "ignored": ["frame.a1_step_v1", "frame.temperatures[jacket]", "truth/estimates/observations files"],
        "limitations": [
            "read_started_ns..read_finished_ns is an acquisition read interval, not an instrument aperture",
            "no screen channel exists in this raw schema; radiation/background cannot be closed from it",
            "A and B are read asynchronously; their recorded times are kept per branch, never merged",
        ],
    }
    return journal, receipt


# ---------------------------------------------------------------- Phase B table

def _pb_int(cell, field, line):
    text = (cell or "").strip()
    if not text:
        return None
    if not re.fullmatch(r"[0-9]+", text):
        raise AdapterError(f"CSV line {line}: unusable integer in {field}")
    return int(text)


def _pb_float(cell, field, line):
    text = (cell or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        raise AdapterError(f"CSV line {line}: unusable number in {field}") from None
    if not math.isfinite(value):
        raise AdapterError(f"CSV line {line}: non-finite number in {field}")
    return value


def _adapt_phase_b(meta_path, csv_path, mapping_source):
    mapping = _load_mapping(mapping_source)
    meta_file, table_file = Path(meta_path), Path(csv_path)
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AdapterError(f"meta file: {error}") from None
    if not isinstance(meta, dict) or meta.get("schema_version") != SCHEMA_VERSION:
        raise AdapterError("meta: only schema_version 1 is supported")
    meta_origin = meta.get("origin")
    if not isinstance(meta_origin, dict) or meta_origin.get("kind") not in ("test_only", "external", "cvtl"):
        raise AdapterError("meta.origin.kind must be test_only, external or cvtl")
    if not _text(meta_origin.get("description"), "meta.origin.description"):
        raise AdapterError("meta.origin.description is required")
    declared_raw = meta_origin.get("raw_sha256")
    if declared_raw is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", str(declared_raw)):
        raise AdapterError("meta.origin.raw_sha256 must be a SHA-256 hex digest")
    csv_sha = _sha_file(table_file)
    with open(table_file, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = [cell.strip() for cell in next(reader, [])]
        except csv.Error as error:
            raise AdapterError(f"CSV line 1: {error}") from None
        unknown = [name for name in header if name not in PB_COLUMNS]
        missing = [name for name in ("tick", "scheduled_ns", "started_ns") if name not in header]
        if missing:
            raise AdapterError(f"CSV header lacks required columns {missing}")
        if not any(name in header for name in ("a_voltage_v", "a_current_a", "b_voltage_v", "b_current_a")):
            raise AdapterError("CSV header has no voltage/current columns; nothing to journal")
        index = {name: position for position, name in enumerate(header)}
        rows = []
        try:
            for cells in reader:
                line = reader.line_num
                if not cells:
                    continue
                if len(cells) != len(header):
                    raise AdapterError(f"CSV line {line}: expected {len(header)} columns, got {len(cells)}")
                row = {}
                for name in PB_COLUMNS:
                    position = index.get(name)
                    cell = cells[position] if position is not None else ""
                    row[name] = (_pb_int(cell, name, line) if name in PB_INT
                                 else _pb_float(cell, name, line))
                for name in ("tick", "scheduled_ns", "started_ns"):
                    if row[name] is None:
                        raise AdapterError(f"CSV line {line}: required column {name} is empty")
                if row["tick"] <= 0:
                    raise AdapterError(f"CSV line {line}: tick must be positive")
                if rows and row["tick"] <= rows[-1]["tick"]:
                    raise AdapterError(f"CSV line {line}: tick does not increase")
                rows.append(row)
        except csv.Error as error:
            raise AdapterError(f"CSV: {error}") from None
    if not rows:
        raise AdapterError("CSV table has no data rows")
    epoch_ns = mapping["epoch_ns"]
    if epoch_ns is None:
        epoch_ns = min(rows[0]["scheduled_ns"], rows[0]["started_ns"])
    records, skipped_time, skipped_value, commands = [], 0, 0, []
    for row in rows:
        finishes = [row[name] for name in
                    ("a_read_finished_ns", "b_read_finished_ns", "command_ack_ns",
                     "a_sample_ns", "b_sample_ns") if row[name] is not None]
        row_available_ns = max(finishes) if finishes else None
        for branch in ("a", "b"):
            voltage = row[f"{branch}_voltage_v"]
            current = row[f"{branch}_current_a"]
            sample_ns = row[f"{branch}_sample_ns"]
            sample = {"read_started_ns": row[f"{branch}_read_started_ns"],
                      "read_finished_ns": row[f"{branch}_read_finished_ns"]}
            window = _window(sample, mapping["aperture"], epoch_ns, sample_ns)
            if window is None:
                if voltage is not None or current is not None:
                    skipped_time += 1
                continue
            available_s = None if row_available_ns is None else (row_available_ns - epoch_ns) / 1e9
            for name, value in ((f"U_{branch.upper()}", voltage), (f"I_{branch.upper()}", current)):
                if value is None:
                    skipped_value += 1
                    continue
                records.append(_record(name, window, value, "good", available_s))
        target = row["target_w"]
        sent = row["command_sent_ns"]
        if sent is None:
            sent = row["started_ns"]
        measured = None
        if all(row[name] is not None for name in ("a_voltage_v", "a_current_a", "b_voltage_v", "b_current_a")):
            measured = row["a_voltage_v"] * row["a_current_a"] + row["b_voltage_v"] * row["b_current_a"]
            measured = _finite(measured, "derived measured power")
        commands.append({
            "t_s": (sent - epoch_ns) / 1e9,
            "available_at_s": ((row["command_ack_ns"] if row["command_ack_ns"] is not None else sent) - epoch_ns) / 1e9,
            "tick_id": row["tick"], "requested_w": None, "limited_w": target, "measured_w": measured,
            "targets_w": None, "slew_limited": None, "power_limited": None, "current_limited": None,
            "source": "phase_b_row",
            "field_source": {"requested_w": None, "limited_w": "target_w",
                             "measured_w": "derived from U*I columns" if measured is not None else None},
        })
    records.sort(key=lambda item: (item["t_s"], RANK[item["channel"]]))
    _monotonic(records)
    run_id = mapping["run_id"] or (meta.get("passport") or {}).get("run_id") or meta.get("run") or table_file.stem
    mapping = dict(mapping, run_id=run_id)
    origin_extra = {}
    if declared_raw:
        origin_extra["raw_sha256"] = str(declared_raw).lower()
    origin_extra["export_sha256"] = csv_sha
    clock = (f"monotonic_ns_since_table_epoch/1e9; epoch_ns={epoch_ns} "
             "(min scheduled_ns/started_ns of the first row); no wall clock in the table")
    journal = _journal(mapping, _origin(mapping, declared_raw, origin_extra),
                       _snapshot(mapping, mapping["aperture"], clock, "phase_b ticks.csv schema 1"),
                       records, commands)
    counts = {name: sum(1 for item in records if item["channel"] == name) for name in STANDARD}
    receipt = {
        "mode": "phase-b",
        "source": {"meta": {"path": str(meta_file.resolve()), "sha256": _sha_file(meta_file)},
                   "csv": {"path": str(table_file.resolve()), "sha256": csv_sha,
                           "bytes": table_file.stat().st_size}},
        "epoch_ns": epoch_ns, "run_id": run_id,
        "declared_raw_sha256": str(declared_raw).lower() if declared_raw else None,
        "frames": {"rows": len(rows), "period_ns": meta.get("period_ns"),
                   "unknown_columns": unknown},
        "records": len(records), "records_by_channel": counts,
        "records_skipped_no_time": skipped_time, "values_skipped_missing": skipped_value,
        "commands": len(commands),
        "channels_missing_data": [name for name in STANDARD if counts[name] == 0],
        "aperture": {key: mapping["aperture"][key]
                     for key in ("kind", "status", "model", "source", "test_only", "assumption")},
        "ignored": ["reference_w (external reference is not estimator input)"] +
                   [f"column {name}" for name in unknown],
        "limitations": [
            "Phase B table has no T1/T2/Tf or screen columns; those channels carry no records",
            "target_w is the post-limit setpoint; requested_w is not in the table",
            "measured_w in commands is derived from U*I, not a recorded command field",
            "meta.origin.raw_sha256 is copied, not re-verified: the raw file is not supplied here",
        ],
    }
    return journal, receipt


# ---------------------------------------------------------------- public API + CLI

def adapt_rust(run_directory, mapping):
    """Read run_directory/raw.ndjson.zst into a journal dict (no writes)."""
    return _adapt_rust(run_directory, mapping)[0]


def adapt_phase_b(meta_path, csv_path, mapping):
    """Read a Phase B meta+CSV pair into a journal dict (no writes)."""
    return _adapt_phase_b(meta_path, csv_path, mapping)[0]


def write_once(journal, receipt, output):
    """Write journal and its receipt once; refuse to touch an existing path."""
    target = Path(output)
    sidecar = Path(str(target) + ".receipt.json")
    if target.exists() or sidecar.exists():
        raise AdapterError(f"{target} or its receipt already exists; outputs are write-once")
    if not target.parent.is_dir():
        raise AdapterError(f"{target.parent}: output directory does not exist")
    payload = (json.dumps(journal, ensure_ascii=False, sort_keys=True, allow_nan=False,
                          separators=(",", ":")) + "\n").encode("utf-8")
    try:
        with open(target, "xb") as handle:
            handle.write(payload)
    except FileExistsError:
        raise AdapterError(f"{target} already exists; outputs are write-once") from None
    receipt = dict(receipt, output={"path": str(target.resolve()), "sha256": hashlib.sha256(payload).hexdigest(),
                                   "bytes": len(payload)})
    try:
        with open(sidecar, "xb") as handle:
            handle.write((json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))
    except FileExistsError:
        raise AdapterError(f"{sidecar} already exists; outputs are write-once") from None
    return target, sidecar


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m tools.contact_flow.adapters",
                                     description="Existing CVTL raw / Phase B table -> journal v1")
    sub = parser.add_subparsers(dest="mode", required=True)
    raw = sub.add_parser("rust", help="read run_directory/raw.ndjson.zst")
    raw.add_argument("run_directory")
    raw.add_argument("mapping", help="mapping JSON file or inline JSON object")
    raw.add_argument("--output", required=True)
    table = sub.add_parser("phase-b", help="read Phase B meta + ticks CSV")
    table.add_argument("meta_path")
    table.add_argument("csv_path")
    table.add_argument("mapping", help="mapping JSON file or inline JSON object")
    table.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.mode == "rust":
            journal, receipt = _adapt_rust(args.run_directory, args.mapping)
        else:
            journal, receipt = _adapt_phase_b(args.meta_path, args.csv_path, args.mapping)
        target, sidecar = write_once(journal, receipt, args.output)
    except (AdapterError, OSError) as error:
        print(f"adapter error: {error}", file=sys.stderr)
        return 2
    print(f"{target}\n{sidecar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
