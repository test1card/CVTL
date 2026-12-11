"""Bind a cooldown window's reference correction to independent calibration evidence."""

import hashlib

from formal.holdout.assess_family import digest_text, interval, name, rational, read
from formal.holdout.reference_background import background_anchors
from formal.holdout.reference_watts import (
    MissingReference,
    reference_correction,
    required,
)

CORRECTION_MODEL = "object_background_plus_actual_minus_reference_stage2_background"


def read_calibration(base, plan, evidence, acquisition_digests):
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
    except (MissingReference, FileNotFoundError):
        return None
    return document


def correction(base, plan, observation, window, reports, calibration):
    """Integrate the signed correction in joules on this window's T2 trajectory."""
    if calibration is None:
        raise MissingReference("no independent frozen background calibration")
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
    }
