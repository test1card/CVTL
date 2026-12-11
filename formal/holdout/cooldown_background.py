"""Bind a cooldown window's reference correction to independent calibration evidence."""

import hashlib
from dataclasses import dataclass

from formal.holdout.assess_family import (
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
)
from formal.holdout.c2_transfer import traces
from formal.holdout.cooldown_conditions import checked_source
from formal.holdout.cooldown_provenance import read_replayed_acquisition
from formal.holdout.cooldown_schedule import _utc
from formal.holdout.reference_background import background_anchors
from formal.holdout.reference_watts import (
    MissingReference,
    reference_correction,
    required,
)

CORRECTION_MODEL = "object_background_plus_actual_minus_reference_stage2_background"


@dataclass(frozen=True)
class _UnavailableCalibration:
    reason: str


def _archive_availability(base, item, raw_sha, acquisition_digests):
    """Match the custodian's separately hashed receipt to the replayed archive."""
    claims = {
        "raw_sha256": digest_text(required(item, "raw_sha256")),
        "available_by_utc": name(required(item, "available_by_utc")),
        "authority": name(required(item, "authority")),
        "record_id": name(required(item, "record_id")),
    }
    if claims["raw_sha256"] != raw_sha:
        raise ValueError(
            "archive availability names a different independent raw archive"
        )
    source = required(item, "source")
    receipt_sha = digest_text(required(source, "sha256"))
    if receipt_sha in acquisition_digests:
        raise ValueError("archive availability receipt reuses acquisition bytes")
    receipt, _ = read(base / name(required(source, "path")), receipt_sha)
    if any(receipt.get(key) != value for key, value in claims.items()):
        raise ValueError(
            "external archive availability receipt differs from the qualification"
        )
    return claims | {"source_sha256": receipt_sha}


def _anchor_chronology(meta, registered_utc, attestation=None):
    """Bound delivery of every archived record as of registration."""
    epoch = meta["effective_t0_utc"]
    if epoch is None:
        raise MissingReference("independent anchor capture has no replayed UTC epoch")
    if registered_utc is None:
        raise MissingReference("no registration UTC for the independent anchor cutoff")
    journal = meta["journal"]
    last_delivery = meta.get("exact_tabular_last_available_s")
    if last_delivery is None:
        last_delivery = max(
            rational(row["available_at_s"]) for row in journal["records"]
        )
    last_unix = _utc(epoch) + last_delivery
    cutoff = _utc(registered_utc)
    lateness = last_unix - cutoff
    if lateness > 0:
        raise MissingReference(
            f"independent anchor archive availability is at least {lateness} s after "
            f"registration ({registered_utc})"
        )
    result = {
        "independent_effective_t0_utc": epoch,
        "registered_utc": registered_utc,
    }
    channels = {row["channel"] for row in journal["records"]}
    observed = (
        meta["input_format"] == "tabular"
        and channels.issubset(meta.get("observed_delivery_channels", []))
        and all("availability_basis" not in journal["channels"][ch] for ch in channels)
    )
    if attestation is not None:
        by = _utc(attestation["available_by_utc"])
        if by < last_unix:
            raise MissingReference(
                "attested availability precedes the last anchor record's lower bound"
            )
        if by > cutoff:
            raise MissingReference(
                "attested archive availability exceeds the registration cutoff"
            )
        result["archive_availability"] = attestation
        result["independent_available_by_unix_s"] = by
    if observed:
        return result | {
            "archive_availability_basis": "observed_delivery",
            "independent_last_available_unix_s": last_unix,
        }
    if attestation is None:
        raise MissingReference(
            "independent anchor archive has unobserved delivery times and no external "
            "archive availability receipt"
        )
    return result | {
        "archive_availability_basis": "external_receipt",
        "independent_availability_lower_bound_unix_s": last_unix,
    }


def calibration_samples(journal, sample_refs, anchors, coordinate):
    """Confirm each anchor refers to paired readings in the independent acquisition."""
    if len(anchors) != len(sample_refs):
        raise ValueError("background qualification does not cover every anchor")
    readings = keyed(
        (row for row in journal["records"] if row["quality"] == "good"),
        lambda row: (row["channel"], rational(row["t_s"])),
    )
    for anchor, pair in zip(anchors, sample_refs, strict=True):
        time = rational(pair["time_s"])
        power_channel = name(pair["background_channel"])
        if journal["channels"].get(coordinate, {}).get("unit") != "K" or (
            journal["channels"].get(power_channel, {}).get("unit") != "W"
        ):
            raise ValueError("background anchor channel units differ from K and W")
        observed_temperature = readings.get((coordinate, time))
        observed_power = readings.get((power_channel, time))
        if observed_temperature is None or observed_power is None:
            raise ValueError(
                "background anchor has no paired good readings in the independent journal"
            )
        estimated = rational(observed_power["value"])
        bound = rational(pair["background_error_W"])
        lo, hi = interval(anchor["reference_background_W"])
        if (
            rational(observed_temperature["value"]) != rational(anchor["temperature_K"])
            or bound < 0
            or not lo <= estimated - bound <= estimated + bound <= hi
        ):
            raise ValueError(
                "background anchor disagrees with its independent paired readings"
            )


def independent_acquisition(
    base, source, document, plan, acquired, acquisition_digests, *, registered_utc=None
):
    """Check capture lineage and detectable copies, with metrology reviewed externally."""
    entry = required(document, "source_acquisition")
    if digest_text(entry["journal_sha256"]) != digest_text(source["sha256"]):
        raise ValueError(
            "background source differs from its replayed normalized journal"
        )
    independent_digests, meta = read_replayed_acquisition(
        base,
        entry,
        base / name(source["path"]),
        passport_sha256=plan["passport_sha256"],
        track_availability=True,
    )
    if independent_digests & acquisition_digests:
        raise ValueError(
            "background calibration reuses raw or normalized cooldown acquisition bytes"
        )
    journal = meta["journal"]
    if (
        journal["assembly_id"]
        != acquired[plan["journal_sha256"]]["journal"]["assembly_id"]
    ):
        raise ValueError("background acquisition belongs to a different assembly")
    capture_ids = set(meta["capture_ids"])
    if not capture_ids:
        raise MissingReference("no background physical acquisition identity")
    independent_traces = {
        digest
        for digest, varied in traces(journal, journal["channels"]).values()
        if varied
    }
    for candidate in acquired.values():
        other = candidate["journal"]
        if not candidate["capture_ids"]:
            raise MissingReference(
                "no physical acquisition identity for a cooldown source"
            )
        if journal["run_id"] == other["run_id"] or capture_ids.intersection(
            candidate["capture_ids"]
        ):
            raise ValueError(
                "background source and cooldown share an acquisition identity"
            )
        if independent_traces.intersection(
            signature
            for signature, varied in traces(other, other["channels"]).values()
            if varied
        ):
            raise ValueError("background source reuses a cooldown measurement series")
    descriptor = required(document, "anchor_qualification")
    qualification_path = base / name(descriptor["path"])
    qualification, qualification_sha = read(
        qualification_path, digest_text(descriptor["sha256"])
    )
    expected = {
        "origin": "physical",
        "journal_sha256": source["sha256"],
        "passport_sha256": plan["passport_sha256"],
        "reference_regime": document["reference_regime"],
        "independent_evidence_id": document["independent_evidence_id"],
        "calibration": document["calibration"],
    }
    if any(qualification[key] != value for key, value in expected.items()):
        raise ValueError(
            "background witness does not bind the independent anchors and regime"
        )
    name(qualification["authority"])
    witness = checked_source(
        qualification_path.parent, required(qualification, "source")
    )
    if witness in acquisition_digests:
        raise ValueError("background anchor witness reuses a cooldown acquisition")
    calibration_samples(
        journal,
        required(qualification, "anchor_records"),
        document["calibration"]["anchors"],
        plan["temperature_coordinate"],
    )
    attestation = qualification.get("archive_availability")
    if attestation is not None:
        attestation = _archive_availability(
            qualification_path.parent,
            attestation,
            meta["raw_sha256"],
            independent_digests | acquisition_digests,
        )
    return {
        "anchor_qualification_sha256": qualification_sha,
        "anchor_witness_sha256": witness,
        "independent_run_id": journal["run_id"],
        "independent_raw_sha256": meta["raw_sha256"],
        **_anchor_chronology(meta, registered_utc, attestation),
    }


def read_calibration(
    base, plan, evidence, acquisition_digests, acquired=None, *, registered_utc=None
):
    """Read the frozen calibration once. A missing input leaves Q2 unresolved."""
    target = plan.get("Q2")
    descriptor = evidence.get("background_calibration")
    if target is None or descriptor is None:
        return None
    expected = digest_text(target["calibration_sha256"])
    try:
        if digest_text(required(descriptor, "sha256")) != expected:
            raise ValueError("background calibration differs from the frozen digest")
        path = base / name(required(descriptor, "path"))
        document, _ = read(path, expected)
        scope = {
            "origin": plan["origin"],
            "passport_sha256": digest_text(plan["passport_sha256"]),
            "operating_regime": name(plan["operating_regime"]),
            "reference_regime": name(target["reference_regime"]),
            "correction_model": CORRECTION_MODEL,
        }
        if any(document.get(key) != value for key, value in scope.items()):
            raise ValueError(
                "background calibration differs from the frozen cooldown scope"
            )
        name(required(document, "independent_evidence_id"))
        anchors = required(document, "calibration")
        if (
            name(required(anchors, "temperature_coordinate"))
            != plan["temperature_coordinate"]
        ):
            raise ValueError(
                "background calibration uses a different temperature coordinate"
            )
        name(required(anchors, "id"))
        domain = interval(required(anchors, "domain_K"), strict=True)
        slope = rational(required(anchors, "slope_W_per_K"))
        if slope < 0:
            raise ValueError("background temperature slope must be nonnegative")
        points = required(anchors, "anchors")
        if not isinstance(points, list) or not all(
            isinstance(point, dict) for point in points
        ):
            raise ValueError("background calibration needs a list of anchors")
        if any(
            row.get(key) is None
            for row in points
            for key in (
                "temperature_K",
                "temperature_error_K",
                "reference_background_W",
            )
        ):
            return None
        # Validate the frozen numbers as well as the window inputs. JSON booleans
        # compare equal to 0/1 in Python but cannot represent physical quantities.
        if not tuple(background_anchors(anchors, domain, slope)):
            return None
        source = required(document, "source")
        source_sha = digest_text(required(source, "sha256"))
        if source_sha in acquisition_digests:
            raise ValueError(
                "background calibration source reuses a cooldown acquisition"
            )
        with (path.parent / name(required(source, "path"))).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != source_sha:
            raise ValueError("background calibration source SHA-256 mismatch")
        if actual == hashlib.sha256(b"").hexdigest():
            return None
        if plan["origin"] == "physical":
            document["physical_basis"] = independent_acquisition(
                path.parent,
                source,
                document,
                plan,
                acquired or {},
                acquisition_digests,
                registered_utc=registered_utc,
            )
    except MissingReference as error:
        return _UnavailableCalibration(str(error))
    except FileNotFoundError:
        return None
    return document


def correction(base, plan, observation, window, reports, calibration):
    """Integrate the signed correction in joules on this window's T2 trajectory."""
    if calibration is None:
        raise MissingReference("no independent frozen background calibration")
    if isinstance(calibration, _UnavailableCalibration):
        raise MissingReference(calibration.reason)
    background = required(observation, "reference_background")
    if observation.get("reference_correction_J") is not None:
        raise ValueError("provide only the anchored cooldown background correction")
    applicability = name(required(observation, "background_applicability_evidence_id"))
    thermometer = required(observation, "band_thermometer")
    regime = plan["Q2"]["reference_regime"]
    try:
        integration, _ = read(
            base / name(required(background, "path")),
            digest_text(required(background, "sha256")),
        )
        if required(integration, "calibration") != calibration["calibration"]:
            raise ValueError(
                "window background anchors differ from the frozen calibration"
            )
        receipt = reference_correction(
            base,
            {
                "reference_regime": regime,
                "reference_background": background,
                "reference_thermometer": thermometer,
            },
            window,
            {
                "origin": plan["origin"],
                "reference_regime": regime,
                "reference_temperature_coordinate": plan["temperature_coordinate"],
            },
            reports,
        )
    except FileNotFoundError as error:
        raise MissingReference(
            "missing cooldown window background or thermometer file"
        ) from error
    return receipt | {
        "reference_regime": regime,
        "correction_model": CORRECTION_MODEL,
        "calibration_sha256": plan["Q2"]["calibration_sha256"],
        "source_sha256": calibration["source"]["sha256"],
        "temperature_journal_sha256": thermometer["source_journal_sha256"],
        "independent_evidence_id": calibration["independent_evidence_id"],
        "background_applicability_evidence_id": applicability,
        **calibration.get("physical_basis", {}),
    }
