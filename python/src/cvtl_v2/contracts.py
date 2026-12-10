"""Offline contracts for recorded inputs, physical inventory and estimator settings."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import yaml
from jsonschema import Draft202012Validator

_PYTHON_DIR = Path(__file__).resolve().parents[2]
_CONTACT_FLOW = _PYTHON_DIR.parent / "tools" / "contact_flow"
_SCHEMAS = {
    "journal": _CONTACT_FLOW / "journal.schema.json",
    "passport": _CONTACT_FLOW / "passport.schema.json",
    "config": _PYTHON_DIR / "schemas" / "inference-config.schema.json",
}
_FORBIDDEN = ("truth", "private", "qc_true", "contact_energy")


class ContractError(ValueError):
    """An input violates its offline contract."""


def _pairs_to_dict(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ContractError("JSON object keys must be strings")
        if key in result:
            raise ContractError(f"duplicate key: {key!r}")
        result[key] = value
    return result


class _ConfigLoader(yaml.SafeLoader):
    # PyYAML defaults to YAML 1.1 (yes/on are booleans). Require true/false.
    yaml_implicit_resolvers: ClassVar = {
        key: [
            (tag, pattern) for tag, pattern in rules if tag != "tag:yaml.org,2002:bool"
        ]
        for key, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }

    def construct_mapping(self, node, deep=False):
        # Iterating pairs also rejects YAML merge keys rather than hiding overrides.
        return _pairs_to_dict(self.construct_pairs(node, deep=deep))


_ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    "tTfF",
)


def _check_json(value, *, public=False, config_root=False, policy=False, ancestors=None):
    """Enforce the JSON data model, including within legacy extension fields."""
    if isinstance(value, (dict, list)):
        if ancestors is None:
            ancestors = set()
        if id(value) in ancestors:
            raise ContractError("recursive data is not JSON")
        ancestors.add(id(value))
        if isinstance(value, dict):
            for key, subvalue in value.items():
                if not isinstance(key, str):
                    raise ContractError("JSON object keys must be strings")
                allowed_policy = config_root and key == "holdout_policy"
                if public and not (allowed_policy or (policy and key == "exclude_holdout_sections")):
                    lower = key.lower()
                    compact = lower.replace("_", "").replace("-", "")
                    if any(word in lower for word in _FORBIDDEN) or any(
                        word in compact for word in ("holdout", "heldout")
                    ):
                        raise ContractError(f"private_or_truth_field: {key!r}")
                _check_json(subvalue, public=public, policy=allowed_policy, ancestors=ancestors)
        else:
            for item in value:
                _check_json(item, public=public, ancestors=ancestors)
        ancestors.remove(id(value))
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError("nonfinite number is not JSON")
    elif value is not None and not isinstance(value, (str, bool, int)):
        raise ContractError(f"{type(value).__name__} is not a JSON value")


def _decode(raw: bytes, path: Path, *, allow_yaml=False):
    try:
        text = raw.decode("utf-8")
        if allow_yaml and path.suffix.lower() in {".yaml", ".yml"}:
            return yaml.load(text, Loader=_ConfigLoader)
        return json.loads(text, object_pairs_hook=_pairs_to_dict)
    except (UnicodeError, json.JSONDecodeError, yaml.YAMLError):
        # Parser excerpts may contain rejected private data.
        syntax = "YAML/JSON" if allow_yaml else "JSON"
        raise ContractError(f"invalid {syntax} document") from None


@cache
def _validator(kind: str) -> Draft202012Validator:
    schema = json.loads(_SCHEMAS[kind].read_bytes())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _validate(kind: str, data, *, config=False) -> None:
    _check_json(data, public=True, config_root=config)
    error = next(_validator(kind).iter_errors(data), None)
    if error is not None:
        raise ContractError(f"invalid {kind} at {error.json_path} ({error.validator})")


def _validate_journal(journal: dict) -> None:
    _validate("journal", journal)
    previous = {}
    for row in journal["records"]:
        name, t = row["channel"], row["t_s"]
        if name not in journal["channels"]:
            raise ContractError(f"unknown journal channel: {name!r}")
        if t <= previous.get(name, -math.inf):
            raise ContractError(
                f"record t_s must be strictly increasing for channel {name!r}"
            )
        if (
            not row["aperture_start_s"]
            <= t
            <= row["aperture_end_s"]
            <= row["available_at_s"]
        ):
            raise ContractError(f"invalid measurement timing for channel {name!r}")
        if row["quality"] == "good" and row["value"] is None:
            raise ContractError(
                f"good measurement must have a value for channel {name!r}"
            )
        previous[name] = t


def _validate_config(config: dict) -> None:
    _validate("config", config, config=True)
    nodes = config["model"].get("spline_nodes", [])
    if any(a >= b for a, b in pairwise(nodes)):
        raise ContractError("spline_nodes must be strictly increasing")


def _validate_pair(journal: dict, passport: dict) -> None:
    if journal["assembly_id"] != passport["assembly_id"]:
        raise ContractError("journal and passport assembly_id do not match")
    if journal["origin"]["kind"] != "test_only" and (
        passport["status"] == "test_only"
        or passport["field_correction"]["status"] == "test_only"
    ):
        raise ContractError(
            "test_only passport or field correction cannot describe a physical journal"
        )


def _read_journal(raw: bytes, path: Path) -> dict:
    journal = _decode(raw, path)
    _validate_journal(journal)
    return journal


def _read_passport(raw: bytes, path: Path) -> dict:
    passport = _decode(raw, path)
    _validate("passport", passport)
    return passport


def validate_journal(journal: dict) -> None:
    """Validate an in-memory journal v1 dict against the canonical schema and timing rules."""
    _validate_journal(journal)


def validate_passport(passport: dict) -> None:
    """Validate an in-memory passport v1 dict against the canonical schema."""
    _validate("passport", passport)


def validate_pair(journal: dict, passport: dict) -> None:
    """Validate cross-document compatibility between a journal v1 and passport v1."""
    _validate_pair(journal, passport)


def load_journal(path: str | Path) -> dict:
    """Load the canonical JSON journal; never accept oracle or holdout fields."""
    path = Path(path)
    return _read_journal(path.read_bytes(), path)


def load_passport(path: str | Path) -> dict:
    """Load the canonical JSON passport, preserving structural unknowns as None."""
    path = Path(path)
    return _read_passport(path.read_bytes(), path)


def _check_refs(config: dict, config_path: Path, inputs: dict | None = None) -> None:
    readers = {"journal": _read_journal, "passport": _read_passport}
    referenced = {}
    for kind, read in readers.items():
        ref = config.get(f"{kind}_ref")
        if ref is None:
            continue
        path = (config_path.parent / ref["path"]).resolve()
        if inputs is None:
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise ContractError(f"cannot read {kind}_ref") from exc
        else:
            actual_path, raw = inputs[kind]
            if path != actual_path.resolve():
                raise ContractError(f"{kind}_ref does not name the supplied {kind}")
        if hashlib.sha256(raw).hexdigest() != ref["sha256"].lower():
            raise ContractError(f"SHA-256 mismatch for {kind}_ref")
        if inputs is None:
            referenced[kind] = read(raw, path)
    if len(referenced) == 2:
        _validate_pair(referenced["journal"], referenced["passport"])


def load_inference_config(path: str | Path) -> dict:
    """Load inference v1 (YAML or JSON) and verify declared public input references."""
    path = Path(path)
    config = _decode(path.read_bytes(), path, allow_yaml=True)
    _validate_config(config)
    _check_refs(config, path)
    return config


def _encode_json(data) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def prepare_receipt_inputs(
    journal_path: str | Path,
    passport_path: str | Path,
    config_path: str | Path,
    code_version: str,
) -> tuple[dict, dict, dict, dict]:
    """Read, validate, and hash a single immutable copy of journal, passport, and config."""
    if not isinstance(code_version, str) or not code_version.strip():
        raise ContractError("code_version must be a nonempty string")
    paths = {
        "journal": Path(journal_path),
        "passport": Path(passport_path),
        "config": Path(config_path),
    }
    raw = {kind: path.read_bytes() for kind, path in paths.items()}
    journal = _read_journal(raw["journal"], paths["journal"])
    passport = _read_passport(raw["passport"], paths["passport"])
    config = _decode(raw["config"], paths["config"], allow_yaml=True)
    _validate_config(config)
    _validate_pair(journal, passport)
    _check_refs(
        config,
        paths["config"],
        {kind: (path, raw[kind]) for kind, path in paths.items()},
    )

    receipt = {"schema_version": 1, "code_version": code_version}
    for kind, data in (
        ("journal", journal),
        ("passport", passport),
        ("config", config),
    ):
        receipt[kind] = {
            "schema_version": data["schema_version"],
            "sha256": hashlib.sha256(raw[kind]).hexdigest(),
        }
    return journal, passport, config, receipt


def write_receipt(receipt: dict, output_dir: str | Path) -> None:
    """Persist receipt.json exclusively without overwriting an existing receipt."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "receipt.json").open("x", encoding="utf-8") as stream:
        stream.write(_encode_json(receipt))


def build_receipt(
    journal_path: str | Path,
    passport_path: str | Path,
    config_path: str | Path,
    code_version: str,
    *,
    output_dir: str | Path | None = None,
) -> dict:
    """Bind the exact validated input bytes; optionally create output_dir/receipt.json."""
    _, _, _, receipt = prepare_receipt_inputs(
        journal_path,
        passport_path,
        config_path,
        code_version,
    )
    if output_dir is not None:
        write_receipt(receipt, output_dir)
    return receipt


def _check_electrical_jumps(
    journal: dict, passport: dict, jump_ts: Iterable[float]
) -> None:
    try:
        jumps = list(jump_ts)
    except TypeError:
        raise ContractError("jump_ts must be a sequence of numeric seconds") from None
    _check_json(jumps)
    if any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in jumps):
        raise ContractError("jump_ts must contain numeric seconds")
    if any(a >= b for a, b in pairwise(jumps)):
        raise ContractError("jump_ts must be strictly increasing")

    electrical = set()
    for branch in passport["branches"]:
        for role, unit in (("voltage_channel", "V"), ("current_channel", "A")):
            name = branch[role]
            channel = journal["channels"].get(name)
            if (
                channel is None
                or channel["unit"] != unit
                or channel["reconstruction"] != "previous"
            ):
                raise ContractError(
                    f"heater sense {name!r} must have unit {unit} and previous reconstruction"
                )
            electrical.add(name)

    last_good = {}
    bad_since_good = set()
    observed = set()
    for row in journal["records"]:
        name = row["channel"]
        if name not in electrical:
            continue
        if row["quality"] != "good":
            bad_since_good.add(name)
            continue
        value = row["value"]
        if name in last_good and last_good[name] != value:
            if name in bad_since_good:
                raise ContractError(
                    f"cannot resolve exact jump across bad records for {name!r}"
                )
            observed.add(row["t_s"])
        last_good[name] = value
        bad_since_good.discard(name)
    if electrical != last_good.keys():
        raise ContractError("each heater sense channel must have a good record")
    if observed != set(jumps):
        raise ContractError("jump_ts must equal the exact observed U/I change times")


def export_synthetic_run(
    public_dir: str | Path,
    private_dir: str | Path,
    *,
    journal: dict,
    passport: dict,
    truth,
    jump_ts: Iterable[float],
) -> dict[str, Path]:
    """Export a caller-built controlled fixture into disjoint public and checker paths."""
    public, private = Path(public_dir).resolve(), Path(private_dir).resolve()
    if public.is_relative_to(private) or private.is_relative_to(public):
        raise ContractError("public_dir and private_dir must be disjoint")

    _validate_journal(journal)
    _validate("passport", passport)
    _validate_pair(journal, passport)
    if journal["origin"]["kind"] != "test_only" or passport["status"] != "test_only":
        raise ContractError(
            "synthetic export requires journal origin.kind and passport status test_only"
        )
    _check_json(truth)
    _check_electrical_jumps(journal, passport, jump_ts)

    paths = {
        "journal": public / "normalized-journal.json",
        "passport": public / "assembly-passport.json",
        "truth": private / "truth-reference.json",
    }
    encoded = {
        kind: _encode_json(data).encode("utf-8")
        for kind, data in (
            ("journal", journal),
            ("passport", passport),
            ("truth", truth),
        )
    }
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Path comparisons alone miss differently cased aliases on some filesystems.
    if any(public.samefile(p) for p in (private, *private.parents)) or any(
        private.samefile(p) for p in public.parents
    ):
        raise ContractError("public_dir and private_dir must be disjoint")
    for kind, path in paths.items():
        with path.open("xb") as stream:
            stream.write(encoded[kind])
    return paths
