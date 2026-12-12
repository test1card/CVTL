"""Verify the scope and bytes of externally qualified cooldown conditions."""

import hashlib

from formal.holdout.assess_family import digest_text, interval, name, read
from formal.holdout.reference_watts import MissingReference, required


def checked_source(base, descriptor):
    """Verify an evidence artifact without interpreting its physical claims."""
    path = base / name(required(descriptor, "path"))
    expected = digest_text(required(descriptor, "sha256"))
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    if actual == hashlib.sha256(b"").hexdigest():
        raise MissingReference("empty physical witness")
    return actual


def window_conditions(base, plan, observation, window, scope):
    """Bind the reviewer assertions to the exact physical analysis inputs."""
    descriptor = required(observation, "physical_conditions")
    path = base / name(descriptor["path"])
    evidence, digest = read(path, digest_text(descriptor["sha256"]))
    expected = {
        **scope,
        "id": observation["id"],
        "thermometer_sha256": digest_text(
            required(observation, "band_thermometer")["sha256"]
        ),
        "heater_sha256": (observation.get("heater_energy") or {}).get("sha256"),
        "object_storage": observation.get("object_storage"),
        "stage_storage": observation.get("stage_storage"),
    }
    if (
        any(evidence.get(key) != value for key, value in expected.items())
        or interval(evidence["window_s"], strict=True) != window
    ):
        raise ValueError(
            "physical conditions do not bind this run, window and certificates"
        )
    authority = name(required(evidence, "authority"))
    witnesses = required(evidence, "witnesses")
    expected_ids = {
        "unloaded_stage1": "stage1_unloaded_evidence_id",
        "storage_inventory": "storage_inventory_evidence_id",
        "calibration_and_acquisition": "calibration_and_acquisition_evidence_id",
    }
    if plan.get("maximum_residual_heater_W") is not None:
        expected_ids["heater_off"] = "heater_off_evidence_id"
    if observation.get("reference_background") is not None:
        expected_ids["background_applicability"] = (
            "background_applicability_evidence_id"
        )
        if (
            evidence.get("reference_background_sha256")
            != observation["reference_background"]["sha256"]
        ):
            raise ValueError(
                "physical conditions do not bind this background integration"
            )
    sources, missing = {}, {}
    for role, key in expected_ids.items():
        try:
            identifier = name(required(observation, key))
            item = required(witnesses, role)
            if name(required(item, "evidence_id")) != identifier:
                raise ValueError(
                    f"{role}: cooldown witness does not bind the evidence ID"
                )
            sources[role] = checked_source(path.parent, required(item, "source"))
        except (MissingReference, FileNotFoundError) as error:
            missing[role] = (
                str(error)
                if isinstance(error, MissingReference)
                else "missing witness file"
            )
    branches = {}
    if "heater_off" in sources:
        try:
            entries = required(witnesses["heater_off"], "branches")
            if entries.keys() != plan["heater_branches"].keys():
                raise MissingReference(
                    "physical OFF evidence must cover both declared branches"
                )
            identifiers = set()
            for branch, item in entries.items():
                identifiers.add(name(required(item, "evidence_id")))
                branches[branch] = checked_source(path.parent, required(item, "source"))
            if len(identifiers) != len(branches):
                raise ValueError(
                    "physical OFF evidence must distinguish the two branches"
                )
        except (MissingReference, FileNotFoundError) as error:
            missing["heater_off"] = (
                str(error)
                if isinstance(error, MissingReference)
                else "missing branch witness file"
            )
    return {
        "sha256": digest,
        "authority": authority,
        "witness_sha256": sources,
        "branch_off_witness_sha256": branches,
        "authority_authentication": "external_requirement",
        "missing": missing,
    }
