"""Check a pre-acquisition physical cooldown protocol against the complete T2 record."""

import re
from datetime import datetime
from fractions import Fraction
from math import ceil

from formal.holdout.assess_family import digest_text, interval, name, rational, read
from formal.holdout.cooldown_adaptive import adaptive_plan, parse_policy

PLAN_SETTINGS = (
    "operating_regime",
    "passport_sha256",
    "temperature_domain_K",
    "start_goal_K",
    "minimum_goal_K",
    "end_goal_K",
    "maximum_end_above_minimum_K",
    "heater_branches",
    "object_storage_nodes",
    "stage_storage_nodes",
    "cadence_limits_s",
)
OPTIONAL_SETTINGS = ("maximum_residual_heater_W", "maximum_branch_residual_W", "Q2")
WINDOW_LIMITS = (
    "maximum_span_K",
    "maximum_T2_mean_half_width_K",
    "maximum_capacity_half_width_W",
)


def _artifact(base, evidence, key, expected=None):
    descriptor = evidence.get(key)
    if descriptor is None:
        raise ValueError(f"missing physical cooldown {key}")
    if not isinstance(descriptor, dict):
        raise TypeError(f"invalid physical cooldown descriptor for {key}")
    digest = digest_text(descriptor["sha256"])
    if expected is not None and digest != expected:
        raise ValueError(f"{key} differs from its frozen SHA-256")
    return read(base / name(descriptor["path"]), digest)


def _utc(value):
    """Absolute time as exact Unix seconds, preserving fractional seconds."""
    match = re.fullmatch(
        r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
        name(value),
    )
    if not match or match[3] == "-00:00":
        raise ValueError("cooldown timeline needs an ISO 8601 timestamp with timezone")
    instant = datetime.fromisoformat(match[1] + match[3].replace("Z", "+00:00"))
    epoch = datetime.fromisoformat("1970-01-01T00:00:00+00:00")
    delta = instant - epoch
    return delta.days * 86400 + delta.seconds + Fraction(match[2] or 0)


def _same_settings(left, right):
    # Python otherwise treats JSON `true` and the number 1 as equal.
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_settings(value, right[k]) for k, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same_settings(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right and type(left) is type(right)


def _window_settings(spec):
    band = interval(spec["temperature_band_K"], strict=True)
    limits = tuple(rational(spec[key]) for key in WINDOW_LIMITS)
    if band[0] < 0 or min(limits) < 0:
        raise ValueError(
            "cooldown limits and absolute temperatures must be nonnegative"
        )
    return band, *limits


def _window_policy(protocol):
    defaults = protocol.get("window_defaults", {})
    overrides = protocol.get("window_overrides", {})
    fields = {"temperature_band_K", *WINDOW_LIMITS}
    if not isinstance(defaults, dict) or not isinstance(overrides, dict):
        raise TypeError("cooldown window defaults and overrides must be objects")
    if defaults.keys() - fields:
        raise ValueError("unknown cooldown window default")
    if "adaptive_window_policy" in protocol:
        if "window_size_s" in protocol or overrides:
            raise ValueError("adaptive cooldown cannot use a fixed grid or per-index overrides")
        if defaults.keys() != fields:
            raise ValueError("adaptive cooldown needs complete window defaults")
        if _window_settings(defaults)[1] <= 0:
            raise ValueError("adaptive cooldown needs a positive default span")
        domain = interval(protocol["plan_settings"]["temperature_domain_K"], strict=True)
        parse_policy(protocol["adaptive_window_policy"], domain)
        return None, defaults, overrides
    size = rational(protocol["window_size_s"])
    if size <= 0:
        raise ValueError("cooldown window grid must have a positive step")
    if fields <= defaults.keys():
        _window_settings(defaults)
    for index, values in overrides.items():
        if not isinstance(values, dict):
            raise TypeError("cooldown window override must be an object")
        if not re.fullmatch(r"0|[1-9][0-9]*", index) or values.keys() - (
            fields | {"id"}
        ):
            raise ValueError("invalid cooldown per-index override")
        settings = defaults | values
        if fields <= settings.keys():
            _window_settings(settings)
        if "id" in values:
            name(values["id"])
    return size, defaults, overrides


def _check_windows(protocol, plan, first, last, journal):
    size, defaults, overrides = _window_policy(protocol)
    if first >= last or interval(plan["window_s"], strict=True) != (first, last):
        raise ValueError(
            "cooldown plan must cover first through last primary T2 record"
        )
    windows = plan["windows"]
    if size is None:
        derived, forecast = adaptive_plan(protocol, journal)
        if len(windows) != len(derived["windows"]):
            raise ValueError("cooldown window count differs from adaptive replay")
        for i, (window, expected) in enumerate(zip(windows, derived["windows"], strict=True)):
            if (
                window["id"] != expected["id"]
                or interval(window["window_s"], strict=True) != interval(expected["window_s"], strict=True)
                or _window_settings(window) != _window_settings(expected)
            ):
                raise ValueError(f"cooldown window {i} differs from adaptive replay")
        return {"window_policy": "adaptive", "window_forecast": forecast}
    count = ceil((last - first) / size)
    if len(windows) != count:
        raise ValueError("cooldown window count differs from the declared grid")
    for i, window in enumerate(windows):
        settings = defaults | overrides.get(str(i), {})
        if not {"temperature_band_K", *WINDOW_LIMITS} <= settings.keys():
            raise ValueError(f"incomplete predeclared settings for cooldown window {i}")
        left = first + i * size
        if (
            window["id"] != settings.get("id", f"window-{i}")
            or interval(window["window_s"], strict=True)
            != (left, min(left + size, last))
            or _window_settings(window) != _window_settings(settings)
        ):
            raise ValueError(
                f"cooldown window {i} differs from predeclared grid or limits"
            )
    return {"window_size_s": size}


def normalization_recipes(document):
    recipes = document["normalization_recipes"]
    if not isinstance(recipes, dict) or recipes.keys() != {"primary", "external"}:
        raise ValueError(
            "cooldown protocol needs primary and external normalization recipes"
        )
    if not isinstance(recipes["external"], list):
        raise TypeError("cooldown external normalization recipes must be a list")
    return digest_text(recipes["primary"]), tuple(
        sorted(map(digest_text, recipes["external"]))
    )


def validate_physical_settings(settings):
    """Validate the numerical criteria before a run and again during replay."""
    digest_text(settings["passport_sha256"])
    name(settings["operating_regime"])
    for channel, limit in settings["cadence_limits_s"].items():
        name(channel)
        if rational(limit) <= 0:
            raise ValueError(f"{channel}: a positive frozen cadence limit is required")
    total = settings.get("maximum_residual_heater_W")
    branches = settings.get("maximum_branch_residual_W")
    if (total is None) != (branches is None):
        raise ValueError(
            "free cooldown requires both total and per-branch residual limits"
        )
    if total is not None and (
        rational(total) < 0
        or branches.keys() != settings["heater_branches"].keys()
        or any(rational(value) < 0 for value in branches.values())
    ):
        raise ValueError(
            "free-cooling branch power limits must cover both declared branches"
        )
    if "Q2" in settings:
        target = settings["Q2"]
        name(target["reference_regime"])
        digest_text(target["calibration_sha256"])
        if rational(target["maximum_half_width_W"]) < 0:
            raise ValueError("negative reference capacity half-width limit")
    start = interval(settings["start_goal_K"])
    cold = interval(settings["minimum_goal_K"])
    end = interval(settings["end_goal_K"])
    domain = interval(settings["temperature_domain_K"], strict=True)
    if not (
        4 < start[0] <= 300 <= start[1]
        and 3 <= cold[0] <= cold[1] <= 4
        and 3 <= end[0] <= end[1] <= 4
        and 0 <= domain[0] <= cold[0]
        and domain[1] >= 300
        and rational(settings["maximum_end_above_minimum_K"]) >= 0
    ):
        raise ValueError(
            "physical cooldown requires a 300 K start, 3–4 K minimum/end goals and coverage of the planned descent"
        )


def physical_schedule(
    base,
    plan,
    evidence,
    primary_journal,
    *,
    effective_t0_utc=None,
    replayed_recipes=None,
):
    """Verify the acquisition-bound replay; external registry authenticity is a premise.

    Call with the unmodified plan and the validated, exact-decimal primary journal.
    The declaration is an independent registry record for the protocol; the dated
    acquisition receipt identifies the journal bytes from that run. Supply the
    verified replay's absolute epoch for journal time zero. The artifacts' archive
    provenance and the UTC clock calibration are checked outside this function.
    """
    if plan["origin"] == "test_only":
        return None
    if plan["origin"] != "physical":
        raise ValueError("unknown physical cooldown origin")
    protocol, protocol_sha = _artifact(
        base,
        evidence,
        "schedule_protocol",
        digest_text(plan["schedule_protocol_sha256"]),
    )
    declaration, declaration_sha = _artifact(
        base,
        evidence,
        "schedule_declaration",
        digest_text(plan["schedule_declaration_sha256"]),
    )
    acquisition, acquisition_sha = _artifact(base, evidence, "acquisition_receipt")
    if len({protocol_sha, declaration_sha, acquisition_sha}) != 3:
        raise ValueError(
            "cooldown protocol, declaration and acquisition receipt must be separate artifacts"
        )
    if normalization_recipes(protocol) != replayed_recipes:
        raise ValueError(
            "replayed normalization recipes differ from the pre-acquisition protocol"
        )
    run, assembly = name(plan["run_id"]), name(primary_journal["assembly_id"])
    channel = name(plan["temperature_coordinate"])
    if (
        primary_journal["run_id"] != run
        or protocol["origin"] != "physical"
        or protocol["temperature_coordinate"] != channel
        or any(
            doc["run_id"] != run or doc["assembly_id"] != assembly
            for doc in (protocol, declaration, acquisition)
        )
    ):
        raise ValueError(
            "cooldown protocol or timeline differs from the journal run, assembly or coordinate"
        )
    if digest_text(declaration["protocol_sha256"]) != protocol_sha or digest_text(
        acquisition["journal_sha256"]
    ) != digest_text(plan["journal_sha256"]):
        raise ValueError(
            "cooldown timeline receipt does not bind the protocol or journal"
        )
    for doc in (declaration, acquisition):
        name(doc["record_id"])
        name(doc["authority"])
    registered = _utc(declaration["registered_utc"])
    started = _utc(acquisition["acquisition_started_utc"])
    if registered >= started:
        raise ValueError(
            "cooldown protocol must be registered strictly before acquisition"
        )
    if effective_t0_utc is None:
        raise ValueError("physical cooldown requires an absolute UTC epoch from replay")
    epoch = _utc(effective_t0_utc)
    clock = primary_journal["snapshot"]["clock"]
    if isinstance(clock, dict):
        if (
            "acquisition_started_utc" in clock
            and _utc(clock["acquisition_started_utc"]) != started
        ):
            raise ValueError(
                "cooldown acquisition start differs from the journal clock"
            )
        if "epoch_utc" in clock and _utc(clock["epoch_utc"]) != epoch:
            raise ValueError(
                "primary journal UTC epoch differs from the verified replay"
            )
    if any(
        epoch + rational(row["aperture_start_s"]) < started
        for row in primary_journal["records"]
    ):
        raise ValueError(
            "primary journal acquisition aperture precedes the attested start"
        )
    frozen = {key: plan[key] for key in PLAN_SETTINGS}
    frozen.update((key, plan[key]) for key in OPTIONAL_SETTINGS if key in plan)
    if not _same_settings(frozen, protocol["plan_settings"]):
        raise ValueError(
            "cooldown plan settings differ from the pre-acquisition protocol"
        )
    validate_physical_settings(frozen)
    times = [
        rational(row["t_s"])
        for row in primary_journal["records"]
        if row["channel"] == channel
    ]
    if len(times) < 2:
        raise ValueError("physical cooldown needs at least two primary T2 records")
    first, last = min(times), max(times)
    window_policy = _check_windows(protocol, plan, first, last, primary_journal)
    declared_end = acquisition.get("cooldown_ended_utc")
    attested_end_matches = (
        declared_end is not None and _utc(declared_end) == epoch + last
    )
    return {
        "protocol_sha256": protocol_sha,
        "declaration_sha256": declaration_sha,
        "acquisition_receipt_sha256": acquisition_sha,
        "registered_utc": declaration["registered_utc"],
        "acquisition_started_utc": acquisition["acquisition_started_utc"],
        "declaration_authority": declaration["authority"],
        "declaration_record_id": declaration["record_id"],
        "acquisition_authority": acquisition["authority"],
        "acquisition_record_id": acquisition["record_id"],
        "timeline_trust": "external_registry_authenticity_and_acquisition_clock_required",
        "primary_T2_records": len(times),
        "primary_T2_span_s": (first, last),
        "effective_t0_utc": effective_t0_utc,
        "primary_T2_span_unix_s": (epoch + first, epoch + last),
        "cooldown_ended_utc": declared_end,
        "attested_end_matches_primary_T2": attested_end_matches,
        **window_policy,
    }
