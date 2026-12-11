"""Audit frozen SciML intervals and references against a planned cycle family."""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from formal.holdout.cycle_coverage import assess

SCIML_BOUNDARY = "object_to_stage2"
SCIML_COLUMNS = {"q_c": "q_c", "q_c_minus_B_object": "q_c_minus_B"}
TARGETS = {"N", "Q_2", *SCIML_COLUMNS}
STATUS = {"suitable", "rejected", "diagnostic_only"}


def keyed(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f"duplicate key: {identity}")
        result[identity] = row
    return result


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return dict(pairs)


def invalid_constant(token):
    raise ValueError(f"nonfinite JSON value: {token}")


def read_json(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    document = json.loads(
        raw,
        parse_float=Decimal,
        parse_constant=invalid_constant,
        object_pairs_hook=unique_object,
    )
    return document, digest


def read(path, expected=None):
    document, digest = read_json(path, expected)
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError(f"unsupported schema: {path.name}")
    return document, digest


def digest_text(value):
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValueError("expected lowercase SHA-256")
    return value


def name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty identifier")
    return value


def rational(value):
    if type(value) not in (int, Decimal, str):
        raise ValueError("expected a finite number or exact rational string")
    return Fraction(value)


def interval(values, *, strict=False):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("expected two interval endpoints")
    lo, hi = map(rational, values)
    if lo > hi or (strict and lo == hi):
        raise ValueError("invalid interval endpoint order")
    return lo, hi


@dataclass(frozen=True)
class Row:
    target: str
    boundary: str
    band: tuple
    window: tuple

    @classmethod
    def read(cls, row):
        target = name(row["target"])
        if target not in TARGETS:
            raise ValueError(f"unknown target: {target}")
        band = interval(row["temperature_band_K"], strict=True)
        if band[0] < 0:
            raise ValueError("temperature band must be in kelvin")
        return cls(
            target,
            name(row["boundary"]),
            band,
            interval(row["window_s"], strict=True),
        )

    def report(self):
        return {
            "target": self.target,
            "boundary": self.boundary,
            "temperature_band_K": self.band,
            "window_s": self.window,
        }


def window_key(row):
    return interval((row["a_s"], row["b_s"]), strict=True)


def load_sciml_report(manifest_path, cycle_id, entry, profile):
    record = entry["report"]
    if record is None:
        return None, {}
    path = manifest_path.parent / name(record["path"])
    report, _ = read(path, digest_text(record["sha256"]))
    if (
        report["kind"] != "cvtl_v2_sciml_offline_report"
        or report["target_quantity"] != "q_c"
        or report["boundary"] != SCIML_BOUNDARY
    ):
        raise ValueError(
            f"{cycle_id}: unsupported SciML report kind, target or boundary"
        )
    expected = {
        "journal": digest_text(entry["journal_sha256"]),
        "passport": digest_text(record["passport_sha256"]),
        "config": digest_text(record["config_sha256"]),
    }
    receipt = report["receipt"]
    if any(receipt[k]["sha256"] != digest for k, digest in expected.items()):
        raise ValueError(f"{cycle_id}: report receipt disagrees with frozen inputs")
    suitability = report["suitability"]
    status = suitability["overall_status"]
    if status not in STATUS or suitability["profile"] != profile:
        raise ValueError(f"{cycle_id}: unknown status or different suitability profile")
    return status, keyed(report["windows"], window_key)


def load_reports(manifest_path, manifest, profile):
    reports = {}
    for cycle_id, entry in manifest.items():
        status, rows = load_sciml_report(manifest_path, cycle_id, entry, profile)
        windows = {}
        for key, row in rows.items():
            outputs = {}
            for target, prefix in SCIML_COLUMNS.items():
                endpoints = (row[f"{prefix}_q05_W"], row[f"{prefix}_q95_W"])
                if None not in endpoints:
                    outputs[target] = interval(endpoints)
            windows[key] = outputs
        reports[cycle_id] = (status, windows)
    return reports


def decide_row(row, report, reference):
    status, windows = report
    if status is None:
        return "fail", "no_report", None
    if status != "suitable":
        return "fail", f"report_{status}", None
    if row.target not in SCIML_COLUMNS or row.boundary != SCIML_BOUNDARY:
        return "fail", "target_or_boundary_unavailable", None
    if row.window not in windows:
        return "fail", "window_unavailable", None
    if row.target not in windows[row.window]:
        return "fail", "interval_unavailable", None
    lo, hi = estimate = windows[row.window][row.target]
    if reference is None:
        return "unresolved", "no_reference", estimate
    a, b = reference
    if lo <= a and b <= hi:
        return "pass", "reference_contained", estimate
    if b < lo or hi < a:
        return "fail", "reference_disjoint", estimate
    return "unresolved", "reference_partly_overlaps", estimate


@dataclass(frozen=True)
class FrozenPlan:
    plan: dict
    receipt: dict
    manifest: dict
    families: dict
    passports: dict[str, str | None] = field(default_factory=dict, kw_only=True)


@dataclass(frozen=True)
class FrozenFamily(FrozenPlan):
    references: dict


def reconcile_passport(cycle, estimate, verified):
    planned = cycle.get("passport_sha256")
    report = estimate["report"]
    declared = []
    if planned is not None:
        declared.append(digest_text(planned))
    if report is not None:
        declared.append(digest_text(report["passport_sha256"]))
    if verified is not None:
        declared.append(verified)
    if not declared:
        return None
    passport, *other = declared
    if any(digest != passport for digest in other):
        raise ValueError(f"{cycle['id']}: conflicting passport SHA-256 declarations")
    return passport


def read_frozen_plan(plan_path, estimates_path, *, passport_sha256=None):
    plan, plan_digest = read(plan_path)
    estimates, estimates_digest = read(estimates_path)
    if estimates["plan_sha256"] != plan_digest:
        raise ValueError(
            "plan, estimate freeze and reference document bindings disagree"
        )
    coordinate = name(plan["temperature_coordinate"])
    profile = name(plan["suitability_profile"])
    cycles = keyed(plan["cycles"], lambda row: name(row["id"]))
    manifest = keyed(estimates["cycles"], lambda row: name(row["id"]))
    if not cycles or manifest.keys() != cycles.keys():
        raise ValueError("estimate freeze must account for each named planned cycle")
    verified = digest_text(passport_sha256) if passport_sha256 is not None else None
    passports = {
        cycle_id: reconcile_passport(cycle, manifest[cycle_id], verified)
        for cycle_id, cycle in cycles.items()
    }
    journals = [
        digest_text(entry["journal_sha256"])
        for entry in manifest.values()
        if entry["journal_sha256"] is not None
    ]
    if len(set(journals)) != len(journals):
        raise ValueError("same journal assigned to more than one planned cycle")
    families = {}
    for cycle_id, cycle in cycles.items():
        rows = [Row.read(row) for row in cycle["rows"]]
        if not rows:
            raise ValueError(f"{cycle_id}: empty required family")
        keyed(rows, lambda row: (row.target, row.boundary, row.window))
        families[cycle_id] = rows
    receipt = {
        "schema_version": 1,
        "plan_sha256": plan_digest,
        "estimates_sha256": estimates_digest,
        "temperature_coordinate": coordinate,
        "suitability_profile": profile,
    }
    return FrozenPlan(plan, receipt, manifest, families, passports=passports)


def read_frozen_family(
    plan_path, estimates_path, references_path, *, passport_sha256=None
):
    frozen = read_frozen_plan(
        plan_path, estimates_path, passport_sha256=passport_sha256
    )
    references, references_digest = read(references_path)
    if any(
        references[k] != frozen.receipt[k] for k in ("plan_sha256", "estimates_sha256")
    ):
        raise ValueError(
            "plan, estimate freeze and reference document bindings disagree"
        )
    origin = frozen.plan.get("reference_origin")
    if origin is not None and references.get("origin") != origin:
        raise ValueError("reference origin disagrees with frozen plan")
    entries = keyed(references["rows"], lambda row: (name(row["cycle"]), Row.read(row)))
    bands = {}
    for key, entry in entries.items():
        cycle_id, row = key
        if row not in frozen.families.get(cycle_id, ()):
            raise ValueError(f"{cycle_id}: reference does not match a planned row")
        bands[key] = interval(entry["interval_W"])
    receipt = frozen.receipt | {"references_sha256": references_digest}
    return FrozenFamily(
        frozen.plan,
        receipt,
        frozen.manifest,
        frozen.families,
        bands,
        passports=frozen.passports,
    )


def audit(plan_path, estimates_path, references_path):
    frozen = read_frozen_family(plan_path, estimates_path, references_path)
    return audit_frozen(frozen, estimates_path)


def audit_frozen(frozen, estimates_path):
    reports = load_reports(
        estimates_path, frozen.manifest, frozen.receipt["suitability_profile"]
    )
    results = []
    for cycle_id, rows in frozen.families.items():
        scored = []
        for row in rows:
            reference = frozen.references.get((cycle_id, row))
            state, reason, estimate = decide_row(row, reports[cycle_id], reference)
            scored.append(
                dict(
                    row.report(),
                    status=state,
                    reason=reason,
                    estimate_W=estimate,
                    reference_W=reference,
                )
            )
        states = {row["status"] for row in scored}
        state = (
            "fail"
            if "fail" in states
            else "unresolved"
            if "unresolved" in states
            else "pass"
        )
        results.append({"id": cycle_id, "status": state, "rows": scored})
    passed = sum(cycle["status"] == "pass" for cycle in results)
    failed = sum(cycle["status"] == "fail" for cycle in results)
    probabilities = [
        rational(frozen.plan["coverage"][k])
        for k in ("target", "risk_above", "risk_below", "reference_risk")
    ]
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("coverage probabilities must be in [0, 1]")
    return {
        **frozen.receipt,
        "cycles": results,
        "definite_fail": failed,
        "conditional_assessment": assess(len(results), passed, failed, *probabilities),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "estimates", "references"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.plan, args.estimates, args.references)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
