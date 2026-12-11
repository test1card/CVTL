"""Audit one prespecified second-mass control and its acquisition separation."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations, pairwise
from pathlib import Path

from cvtl_v2.contracts import load_inference_config, load_journal, load_passport

from formal.holdout.assess_family import (
    Row,
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
)
from formal.holdout.programme_comparison import (
    compare_group,
    evaluate_frozen_arm,
    read_arm,
    read_recipe,
)
from formal.holdout.reference_watts import build_references, read_frozen_measurements

SCORER_FILES = (
    "absolute_accuracy.py",
    "assess_family.py",
    "c2_transfer.py",
    "cycle_coverage.py",
    "heater_energy.py",
    "joint_offset.py",
    "programme_comparison.py",
    "reference_background.py",
    "reference_watts.py",
    "temperature_coverage.py",
    "thermometer_support.py",
)
MASS_ROLES = {
    "cu_hot_zone": "top",
    "cu_top": "top",
    "cu_mid_zone": "mid",
    "cu_mid": "mid",
    "cu_tail_zone": "bottom",
    "cu_bot": "bottom",
}
EVENTS = (
    "protocol_frozen",
    "control_started",
    "control_completed",
    "estimates_frozen",
    "references_released",
)


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def scorer_sha256():
    base = Path(__file__).parent
    contracts = Path(load_inference_config.__code__.co_filename).resolve()
    install = contracts.parents[3]
    files = [(f"formal/holdout/{file}", base / file) for file in SCORER_FILES]
    files.extend(
        (file, install / file)
        for file in (
            "python/src/cvtl_v2/contracts.py",
            "python/schemas/inference-config.schema.json",
            "tools/contact_flow/journal.schema.json",
            "tools/contact_flow/passport.schema.json",
        )
    )
    manifest = "".join(f"{file}:{file_sha256(path)}\n" for file, path in sorted(files))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def read_descriptor(base, descriptor):
    path = base / name(descriptor["path"])
    return read(path, digest_text(descriptor["sha256"]))


def checked_file(base, descriptor):
    path = base / name(descriptor["path"])
    expected = digest_text(descriptor["sha256"])
    if file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return expected


def estimator_channels(passport):
    temperatures = passport["temperatures"]
    channels = {temperatures["T1"], temperatures["T2"], *temperatures["screens"]}
    channels.update(
        part["temperature_channel"]
        for part in passport["parts"]
        if part["temperature_channel"] != "Tf_check"
    )
    channels.update(
        branch[k]
        for branch in passport["branches"]
        for k in ("voltage_channel", "current_channel")
    )
    background = passport["background"]
    channels.update(term["screen"] for term in background.get("radiation", []))
    channels.update(term["warm_channel"] for term in background.get("conduction", []))
    for parameter in passport.get("uncertainty", {}).get("parameters", []):
        for target in parameter.get("targets", [parameter.get("target")]):
            if isinstance(target, str) and target.partition(":")[0] in {
                "gain",
                "offset",
            }:
                channels.add(target.partition(":")[2])
    if temperatures.get("Tf") != "Tf_check":
        channels.add(temperatures.get("Tf"))
    return channels - {None}


def traces(journal, channels):
    """Detect exact good-sample copies after channel rename and clock offset."""
    series = defaultdict(list)
    for row in journal["records"]:
        channel = row["channel"]
        if (
            channel in channels
            and row["quality"] == "good"
            and row["value"] is not None
        ):
            series[channel].append((rational(row["t_s"]), rational(row["value"])))
    signatures = {}
    for channel, samples in series.items():
        if len(samples) < 2:
            continue
        samples.sort()
        first = samples[0][0]
        payload = [
            journal["channels"][channel]["unit"],
            [[str(t - first), str(v)] for t, v in samples],
        ]
        digest = hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode()
        ).hexdigest()
        signatures[channel] = (digest, len({v for _, v in samples}) > 1)
    return signatures


def provenance(base, entry, protected=False):
    journal, journal_digest = read_descriptor(base, entry["journal"])
    load_journal(base / name(entry["journal"]["path"]))
    if not protected:
        passport, passport_digest = read_descriptor(base, entry["passport"])
        load_passport(base / name(entry["passport"]["path"]))
        if journal["assembly_id"] != passport["assembly_id"]:
            raise ValueError(
                "acquisition journal and passport identify different assemblies"
            )
        channels = estimator_channels(passport)
    else:
        passport_digest = None
        channels = {name(channel) for channel in entry["channels"]}
        if not channels or channels - journal["channels"].keys():
            raise ValueError("protected source has no valid named channels")
    captures = {checked_file(base, file) for file in entry["capture_files"]}
    if not captures:
        raise ValueError("each source needs its original capture file or files")
    origin = journal["origin"]
    for field in ("raw_sha256", "export_sha256"):
        if field in origin and digest_text(origin[field]) not in captures:
            raise ValueError(
                "journal's declared raw/export digest is absent from the verified capture files"
            )
    linked = any(field in origin for field in ("raw_sha256", "export_sha256"))
    if entry.get("normalization_receipt") is not None:
        receipt, _ = read_descriptor(base, entry["normalization_receipt"])
        if (
            receipt["input_sha256"]["input"] not in captures
            or receipt["output_sha256"]["normalized-journal.json"] != journal_digest
        ):
            raise ValueError(
                "normalization receipt does not bind source bytes and normalized journal"
            )
        linked = True
    return {
        "id": name(entry["id"]),
        "physical_acquisition_id": name(entry["physical_acquisition_id"]),
        "journal_sha256": journal_digest,
        "passport_sha256": passport_digest,
        "origin_kind": name(origin["kind"]),
        "capture_sha256": sorted(captures),
        "capture_link_recorded": linked,
        "traces": traces(journal, channels),
    }


def read_inventory(base, descriptor, protected=False, include_exposed=False):
    path = base / name(descriptor["path"])
    data, digest = read_descriptor(base, descriptor)
    entries = keyed(data["acquisitions"], lambda item: name(item["id"]))
    sources = {
        i: provenance(path.parent, entry, protected) for i, entry in entries.items()
    }
    if include_exposed:
        exposed = keyed(
            data.get("exposed_references", []), lambda item: name(item["id"])
        )
        if exposed.keys() & entries.keys():
            raise ValueError(
                "a development source and exposed reference share an inventory ID"
            )
        sources.update(
            {
                i: provenance(path.parent, entry, protected=True)
                for i, entry in exposed.items()
            }
        )
    mapped = defaultdict(set)
    if protected:
        for i, entry in entries.items():
            if sources[i]["capture_link_recorded"] and sources[i][
                "traces"
            ].keys() >= set(entry["channels"]):
                for evidence_id in entry["independent_evidence_ids"]:
                    mapped[name(evidence_id)].add(sources[i]["journal_sha256"])
    return sources, digest, entries, mapped


def mass_plan(base, spec, evidence, origin):
    path = base / name(evidence["passport"])
    passport, digest = read(path, digest_text(spec["passport_sha256"]))
    load_passport(path)
    if passport["assembly_id"] != spec["assembly_id"]:
        raise ValueError("assembly passport differs from the frozen transfer plan")
    if passport["status"] != (
        "test_only" if origin == "test_only" else "owner_accepted"
    ):
        raise ValueError("transfer assembly passport lacks the planned qualification")
    part_id = name(spec["mass_part_id"])
    if part_id not in MASS_ROLES:
        raise ValueError("mass contrast must refer to a public SciML copper zone")
    part = keyed(passport["parts"], lambda item: name(item["id"]))[part_id]
    mass = rational(part["mass_kg"])
    lo, hi = interval(spec["mass_band_kg"])
    if not 0 < lo <= mass <= hi:
        raise ValueError(
            "planned positive mass band does not contain the passport value"
        )
    return {
        "assembly_id": name(spec["assembly_id"]),
        "passport_sha256": digest,
        "mass_part_id": part["id"],
        "mass_role": MASS_ROLES[part_id],
        "passport_mass_kg": mass,
        "mass_band_kg": (lo, hi),
        "physical_mass_id": name(spec["physical_mass_id"]),
        "mass_evidence_id": name(spec["mass_evidence_id"]),
    }


def validate_arm_inventory(frozen, sources, passport_digest, origins, exhaustive):
    declarations = {
        i: entry
        for i, entry in frozen.manifest.items()
        if entry["journal_sha256"] is not None
    }
    if exhaustive and declarations.keys() != sources.keys():
        raise ValueError("C2 inventory must account for every recorded planned cycle")
    by_journal = keyed(sources.values(), lambda source: source["journal_sha256"])
    for cycle, entry in declarations.items():
        journal = digest_text(entry["journal_sha256"])
        source = sources.get(cycle) if exhaustive else by_journal.get(journal)
        if (
            source is None
            or source["journal_sha256"] != journal
            or source["passport_sha256"] != passport_digest
        ):
            raise ValueError(
                "frozen cycle does not match an inventory journal and the planned passport"
            )
        if source["origin_kind"] not in origins:
            raise ValueError(
                "matched acquisition origin differs from the transfer protocol"
            )


def same_acquisition(first, second):
    return (
        first["physical_acquisition_id"] == second["physical_acquisition_id"]
        or first["journal_sha256"] == second["journal_sha256"]
        or not set(first["capture_sha256"]).isdisjoint(second["capture_sha256"])
    )


def trace_match_kind(first, second):
    left = sorted(sig for sig, _ in first["traces"].values())
    if left and left == sorted(sig for sig, _ in second["traces"].values()):
        return "identical_estimator_trace_multiset"
    if {sig for sig, informative in first["traces"].values() if informative} & {
        sig for sig, informative in second["traces"].values() if informative
    }:
        return "identical_informative_estimator_trace"
    return None


def copy_screen(development, control, protected, scored_development):
    reused = []
    exact_traces = []
    for holdout in control.values():
        for item in development.values():
            if same_acquisition(item, holdout):
                reused.append({"development": item["id"], "control": holdout["id"]})
            kind = trace_match_kind(item, holdout)
            if kind is not None:
                exact_traces.append(
                    {
                        "development": item["id"],
                        "control": holdout["id"],
                        "kind": kind,
                    }
                )
    disclosed = []
    for item in protected.values():
        for arm, sources in (("development", development), ("control", control)):
            for source in sources.values():
                if same_acquisition(item, source):
                    disclosed.append(
                        {"reference": item["id"], "estimator": source["id"], "arm": arm}
                    )
                for channel, (sig, informative) in item["traces"].items():
                    if informative and any(
                        sig == other for other, _ in source["traces"].values()
                    ):
                        exact_traces.append(
                            {
                                "reference": item["id"],
                                "protected_channel": channel,
                                "estimator": source["id"],
                                "arm": arm,
                                "kind": "identical_protected_trace",
                            }
                        )
    within_arm_reuse = []
    for arm, sources in (
        ("development", scored_development),
        ("control", control.values()),
    ):
        for first, second in combinations(sources, 2):
            pair = {"arm": arm, "first": first["id"], "second": second["id"]}
            if same_acquisition(first, second):
                within_arm_reuse.append(pair)
            kind = trace_match_kind(first, second)
            if kind is not None:
                exact_traces.append(pair | {"kind": kind})
    return {
        "reused_acquisitions": reused,
        "within_arm_reuse": within_arm_reuse,
        "protected_source_overlap": disclosed,
        "exact_trace_matches": exact_traces,
    }


def chronology(base, descriptor, bindings):
    if descriptor is None:
        return {"status": "unresolved", "reason": "commitment_timing_missing"}
    record, digest = read_descriptor(base, descriptor)
    if any(record[key] != value for key, value in bindings.items()):
        raise ValueError(
            "chronology does not bind the protocol, control acquisitions and released references"
        )
    events = record["events_s"]
    bands = {
        event: interval(events[event])
        for event in EVENTS
        if events.get(event) is not None
    }
    strict = all(
        a in bands and b in bands and bands[a][1] < bands[b][0]
        for a, b in pairwise(EVENTS)
    )
    return {
        "status": "ordered" if strict else "unresolved",
        "sha256": digest,
        "clock_evidence_id": name(record["clock_evidence_id"]),
        "events_s": bands,
    }


def reference_reconstruction(plan_path, frozen, paths, passport):
    estimates_path, _, measurements_path = paths
    rebuilt = build_references(
        plan_path, estimates_path, measurements_path, passport_sha256=passport
    )
    rows = {
        (
            row["cycle"],
            Row(
                row["target"],
                row["boundary"],
                row["temperature_band_K"],
                row["window_s"],
            ),
        ): row["interval_W"]
        for row in rebuilt["rows"]
    }
    return (
        all(
            rebuilt[k] == frozen.receipt[k] for k in ("plan_sha256", "estimates_sha256")
        )
        and rows == frozen.references
    )


def declared_journals(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "source_journal_sha256":
                yield digest_text(child)
            elif isinstance(child, (dict, list)):
                yield from declared_journals(child)
    elif isinstance(value, list):
        for child in value:
            yield from declared_journals(child)


def joint_offset_journals(base, measurement):
    """Calibration journals for the shared offset and exactly its named members."""
    groups = measurement.get("joint_temperature_offset_groups", [])
    if not groups:
        return
    nodes = {
        role: keyed(
            measurement.get(f"{role}_storage", []), lambda node: name(node["id"])
        )
        for role in ("object", "stage")
    }
    for descriptor in groups:
        group, _ = read_descriptor(base, descriptor)
        yield digest_text(descriptor["source_journal_sha256"])
        for member in group["members"]:
            node = nodes[member["storage_role"]][member["node_id"]]
            yield digest_text(
                node["common_temperature_offset"]["source_journal_sha256"]
            )


def reference_protection(frozen, measurements, protected_by_id, measurements_base):
    for key in frozen.references:
        measurement = measurements.get(key)
        if measurement is None:
            return False
        independent = {
            digest_text(sha)
            for sha in measurement.get("independent_source_journal_sha256", [])
        }
        if (
            not independent
            or not independent
            <= protected_by_id[name(measurement["independent_evidence_id"])]
        ):
            return False
        estimator = measurement["estimation_journal_sha256"]
        if not set(declared_journals(measurement)) <= independent | {estimator}:
            return False
        calibrations = set(joint_offset_journals(measurements_base, measurement))
        if not calibrations <= independent - {estimator}:
            return False
    return bool(frozen.references)


def audit(protocol_path, evidence_path):
    protocol, protocol_sha = read(protocol_path)
    evidence, evidence_sha = read(evidence_path)
    if protocol_sha != evidence["protocol_sha256"]:
        raise ValueError("evidence does not bind the frozen transfer protocol")
    if digest_text(protocol["scorer_sha256"]) != scorer_sha256():
        raise ValueError("active checker differs from the frozen scorer")
    preprocessing = checked_file(protocol_path.parent, protocol["preprocessing"])
    base = evidence_path.parent
    origin = protocol["origin"]
    if origin not in {"physical", "test_only"}:
        raise ValueError("transfer origin must be physical or test_only")
    c1, c2 = (protocol[k] for k in ("development", "control"))
    e1, e2 = (evidence[k] for k in ("development", "control"))
    mass1, mass2 = (
        mass_plan(base, planned, observed, origin)
        for planned, observed in ((c1, e1), (c2, e2))
    )
    if (
        any(mass1[key] == mass2[key] for key in ("assembly_id", "physical_mass_id"))
        or c1["campaign_id"] == c2["campaign_id"]
    ):
        raise ValueError(
            "second-mass transfer requires distinct assemblies, physical masses and campaigns"
        )
    if mass1["mass_role"] != mass2["mass_role"]:
        raise ValueError("transfer mass contrast must use the same copper zone role")
    p1, p2 = (mass["mass_band_kg"] for mass in (mass1, mass2))
    gap = max(0, p2[0] - p1[1], p1[0] - p2[1])
    mass_threshold = rational(protocol["minimum_mass_separation_kg"])
    if mass_threshold < 0:
        raise ValueError("minimum mass separation must be nonnegative")
    dev, dev_sha, dev_entries, _ = read_inventory(
        base, evidence["development_inventory"], include_exposed=True
    )
    if dev_sha != digest_text(protocol["development_inventory_sha256"]):
        raise ValueError("development inventory differs from the freeze")
    ctl, ctl_sha, ctl_entries, _ = read_inventory(base, evidence["control_inventory"])
    keyed(ctl.values(), lambda source: source["physical_acquisition_id"])
    if any(
        entry["preprocessing_sha256"] != preprocessing for entry in ctl_entries.values()
    ):
        raise ValueError("C2 acquisition does not declare the frozen preprocessing")
    protected, protected_sha, _, protected_ids = read_inventory(
        base, evidence["protected_inventory"], protected=True
    )
    if origin == "test_only":
        admissible_origins = {"test_only"}
    else:
        admissible_origins = {"external", "cvtl"}
    if any(
        item["origin_kind"] not in admissible_origins
        for item in (*ctl.values(), *protected.values())
    ):
        raise ValueError(
            "declared transfer origin differs from the acquisition journals"
        )
    frozen1, *paths1 = read_arm(base, c1, e1, passport_sha256=mass1["passport_sha256"])
    frozen2, *paths2 = read_arm(base, c2, e2, passport_sha256=mass2["passport_sha256"])
    validate_arm_inventory(
        frozen1, dev, mass1["passport_sha256"], admissible_origins, exhaustive=False
    )
    validate_arm_inventory(
        frozen2, ctl, mass2["passport_sha256"], admissible_origins, exhaustive=True
    )
    c1_journals = {
        entry["journal_sha256"]
        for entry in frozen1.manifest.values()
        if entry["journal_sha256"] is not None
    }
    if any(
        entry["preprocessing_sha256"] != preprocessing
        for entry in dev_entries.values()
        if entry["journal"]["sha256"] in c1_journals
    ):
        raise ValueError(
            "C1 comparison acquisition does not declare the frozen preprocessing"
        )
    recipe = read_recipe(protocol["estimator_recipe"])
    config = protocol["estimator_config"]
    if checked_file(protocol_path.parent, config) != recipe["config_sha256"]:
        raise ValueError("estimator config bytes differ from the frozen recipe")
    load_inference_config(protocol_path.parent / name(config["path"]))
    a, b = (
        evaluate_frozen_arm(frozen, *paths, planned, recipe)
        for frozen, paths, planned in ((frozen2, paths2, c2), (frozen1, paths1, c1))
    )
    if any(arm["report"]["reference_origin"] != origin for arm in (a, b)):
        raise ValueError("declared origin differs from reference evidence")
    for key in ("estimates_sha256", "references_sha256", "measurements_sha256"):
        if b["report"][key] != digest_text(c1[key]):
            raise ValueError(
                "C1 comparison outputs differ from the original protocol freeze"
            )
    for key in ("temperature_coordinate", "suitability_profile"):
        if a["report"][key] != b["report"][key]:
            raise ValueError(f"control and development require common {key}")
    for key, arm in (("candidate_group", a), ("comparator_group", b)):
        if (
            keyed(protocol["matched_groups"], lambda p, key=key: name(p[key])).keys()
            != arm["accuracy"].keys()
        ):
            raise ValueError(
                "transfer must account for every frozen group exactly once"
            )
    groups = [compare_group(pair, a, b) for pair in protocol["matched_groups"]]
    _, measurements, measurement_sha = read_frozen_measurements(
        paths2[2], frozen2.receipt, origin
    )
    released, _ = read(paths2[1], frozen2.receipt["references_sha256"])
    protection_complete = released.get(
        "measurements_sha256"
    ) == measurement_sha and reference_protection(
        frozen2, measurements, protected_ids, paths2[2].parent
    )
    references_rebuilt = all(
        reference_reconstruction(
            base / name(observed["plan"]), frozen, paths, mass["passport_sha256"]
        )
        for observed, frozen, paths, mass in (
            (e1, frozen1, paths1, mass1),
            (e2, frozen2, paths2, mass2),
        )
    )
    timeline = chronology(
        base,
        evidence.get("chronology"),
        {
            "protocol_sha256": protocol_sha,
            "control_inventory_sha256": ctl_sha,
            "protected_inventory_sha256": protected_sha,
            "estimates_sha256": frozen2.receipt["estimates_sha256"],
            "references_sha256": frozen2.receipt["references_sha256"],
            "measurements_sha256": measurement_sha,
        },
    )
    screen = copy_screen(
        dev,
        ctl,
        protected,
        [source for source in dev.values() if source["journal_sha256"] in c1_journals],
    )
    gates = {
        "mass_separation": gap >= mass_threshold,
        "chronology": timeline["status"] == "ordered",
        "reference_lineage": protection_complete,
        "reference_reconstruction": references_rebuilt,
        "capture_lineage": all(
            source["capture_link_recorded"]
            for source in (*dev.values(), *ctl.values(), *protected.values())
        ),
        "estimator_recipe": all(
            arm["report"]["estimator_recipe"]["status"] == "matched" for arm in (a, b)
        ),
        "acquisition_separation": not screen["reused_acquisitions"]
        and not screen["within_arm_reuse"]
        and not screen["protected_source_overlap"],
        "exact_copy_screen": not screen["exact_trace_matches"],
    }
    decisions = {group["decision"] for group in groups}
    if not all(gates.values()):
        result = "evidence_unresolved"
    elif "fail" in decisions:
        result = "fail"
    elif "unresolved" in decisions:
        result = "unresolved"
    else:
        result = "pass"
    return {
        "schema_version": 1,
        "protocol_sha256": protocol_sha,
        "evidence_sha256": evidence_sha,
        "origin": origin,
        "development_inventory_sha256": dev_sha,
        "control_inventory_sha256": ctl_sha,
        "protected_inventory_sha256": protected_sha,
        "development": b["report"] | {"assembly": mass1},
        "control": a["report"] | {"assembly": mass2},
        "minimum_observed_mass_separation_kg": gap,
        "chronology": timeline,
        "reuse_screen": screen,
        "gates": gates,
        "groups": groups,
        "observed_second_mass_transfer": result,
        "conditional_on": [
            "complete_development_inventory_and_distinct_physical_acquisition",
            "qualified_mass_identity_and_calibrations",
            "trusted_commitment_chronology_and_preprocessing",
            "independent_protected_references_and_no_upstream_disclosure",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.protocol, args.evidence)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
