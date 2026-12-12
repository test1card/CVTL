"""Qualified plot bands for a stationary load and its return point."""

from functools import partial
from pathlib import Path

from formal.holdout.assess_family import (
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
)
from formal.holdout.reference_watts import (
    MissingReference,
    required,
    storage_inventory,
    storage_node,
    subtract,
    sum_storage,
    temperature_window,
)
from formal.holdout.stationary_plot_sources import PlotSources


def plot_plan(config, conditions, pairs):
    if len(pairs) != 1:
        raise ValueError("stationary plot requires one planned forward/return pair")
    limits = {
        name(key): interval(band) for key, band in config["condition_limits"].items()
    }
    if (
        limits.keys() != conditions.keys()
        or not {"T1_K", "vacuum_Pa", "screen_K"} <= limits.keys()
    ):
        raise ValueError(
            "plot conditions require matching limits and tolerances including T1, vacuum and screen"
        )
    if any(
        band[0] < 0
        for key, band in limits.items()
        if key in {"T1_K", "vacuum_Pa", "screen_K"}
    ):
        raise ValueError("plot temperature and vacuum limits must be nonnegative")
    duration = rational(config["minimum_window_s"])
    temperature = rational(config["maximum_T2_mean_half_width_K"])
    capacity = rational(config["maximum_capacity_half_width_W"])
    if duration <= 0 or min(temperature, capacity) < 0:
        raise ValueError(
            "plot duration must be positive and half-width limits nonnegative"
        )
    return {
        "minimum_window_s": duration,
        "maximum_T2_mean_half_width_K": temperature,
        "maximum_capacity_half_width_W": capacity,
        "condition_limits": limits,
        **plot_inventory(config),
    }


def plot_inventory(config):
    branches = {
        name(key): tuple(map(name, channels))
        for key, channels in config["heater_branches"].items()
    }
    if len(branches) != 2 or any(len(channels) != 2 for channels in branches.values()):
        raise ValueError(
            "plot heater inventory requires voltage/current channels for A and B"
        )
    storage = {
        role: {
            name(identifier): name(coordinate)
            for identifier, coordinate in config[f"{role}_storage_nodes"].items()
        }
        for role in ("object", "stage")
    }
    if not all(storage.values()) or storage["object"].keys() & storage["stage"].keys():
        raise ValueError(
            "plot storage requires a disjoint nonempty inventory for object and stage"
        )
    return {"heater_branches": branches, "storage_nodes": storage}


def passport_polarity(passport, config):
    branches = keyed(passport["branches"], lambda item: name(item["id"]))
    channels = {
        identifier: (name(branch["voltage_channel"]), name(branch["current_channel"]))
        for identifier, branch in branches.items()
    }
    if channels != config["heater_branches"] or any(
        branch["physical_boundary"] != "heater_sense"
        or type(branch["current_sign"]) is not int
        or branch["current_sign"] not in {-1, 1}
        for branch in branches.values()
    ):
        raise ValueError(
            "plot heater inventory differs from the frozen assembly passport"
        )
    parts = keyed(passport["parts"], lambda part: name(part["id"]))
    if {
        identifier: name(part["temperature_channel"])
        for identifier, part in parts.items()
    } != (config["storage_nodes"]["object"]):
        raise ValueError(
            "plot object inventory differs from the frozen assembly passport"
        )
    return {
        identifier: branch["current_sign"] for identifier, branch in branches.items()
    }


def qualification(base, spec, role, source, plan, plan_digest, selection_digest):
    descriptor = required(spec, "plot_qualification")
    document, digest = read(
        base / name(descriptor["path"]), digest_text(descriptor["sha256"])
    )
    expected = {
        "origin": plan["origin"],
        "plan_sha256": plan_digest,
        "role_freeze_sha256": selection_digest,
        "normalized_journal_sha256": source["normalized_journal_sha256"],
        "passport_sha256": source["passport_sha256"],
        "operating_regime": plan["operating_regime"],
        "role_id": role["id"],
        "plateau_id": role["plateau_id"],
        "role_evidence_id": role["role_evidence_id"],
    }
    if any(document[key] != value for key, value in expected.items()) or interval(
        document["window_s"], strict=True
    ) != interval(role["window_s"], strict=True):
        raise ValueError("plot qualification differs from the frozen plateau scope")
    for key in (
        "stage1_unloaded_evidence_id",
        "steady_conditions_evidence_id",
        "storage_inventory_evidence_id",
    ):
        name(required(document, key))
    for input_key, digest_key in (
        ("band_thermometer", "thermometer_sha256"),
        ("heater_energy", "heater_energy_sha256"),
    ):
        if digest_text(document[digest_key]) != digest_text(
            required(spec, input_key)["sha256"]
        ):
            raise ValueError(
                "plot qualification binds a different measurement certificate"
            )
    if document["condition_evidence_id"] != spec.get("condition_evidence_id"):
        raise ValueError(
            "plot qualification binds different operating condition evidence"
        )
    return document, digest


def qualified_storage(base, document, role, plan, config, window, reports, sources):
    nodes = storage_inventory(required(document, f"{role}_storage"))
    coordinates = config["storage_nodes"][role]
    if nodes.keys() != coordinates.keys():
        raise ValueError(
            f"{role}: qualified storage differs from the frozen node inventory"
        )
    energies, receipts = {}, []
    for identifier, node in nodes.items():
        thermometer = required(node, "thermometer")
        if thermometer["temperature_coordinate"] != coordinates[identifier]:
            raise ValueError(
                f"{role}/{identifier}: plot storage uses a different temperature coordinate"
            )
        sources.thermometer(thermometer, window)
        band, details = storage_node(
            base, identifier, node, window, reports, role, plan
        )
        energies[identifier] = band
        receipts.append(details | {"node_id": identifier, "storage_J": band})
    return sum_storage(energies), receipts


def point_bands(
    base,
    spec,
    qualification_record,
    role,
    observation,
    pair,
    plan,
    reports,
    sources,
    polarities,
    passport_accepted,
):
    config = plan["plot_bands"]
    window = observation["window_s"]
    duration = window[1] - window[0]
    missing = list(observation["missing"])
    point = {
        "role": role,
        "id": spec["id"],
        "plateau_id": observation["plateau_id"],
        "window_s": window,
        "status": "unresolved",
        "condition_bands": observation["condition_bands"],
        "missing": missing,
    }
    if "stationary_plateau_rejected" in missing:
        return point
    if not passport_accepted:
        missing.append("plot_assembly_passport_not_owner_accepted")
    if duration < config["minimum_window_s"]:
        missing.append("plot_window_shorter_than_frozen_minimum")
    applied = observation["applied_power_W"]
    nominal, tolerance = pair["nominal_applied_power_W"], pair["nominal_tolerance_W"]
    if applied is None or max(abs(bound - nominal) for bound in applied) > tolerance:
        missing.append("plot_nominal_applied_power_not_confirmed")
    for key, (lo, hi) in config["condition_limits"].items():
        band = observation["condition_bands"].get(key)
        if band is None or band[0] < lo or hi < band[1]:
            missing.append(f"plot_condition_not_qualified:{key}")
    try:
        thermometer = required(spec, "band_thermometer")
        sources.thermometer(thermometer, window)
        support = temperature_window(base, thermometer, window, reports)
        t2 = required(support, "mean_temperature_K")
        point.update(T2_mean_K=t2, T2_support_K=observation["temperature_support_K"])
        if (t2[1] - t2[0]) / 2 > config["maximum_T2_mean_half_width_K"]:
            missing.append("plot_T2_mean_half_width_exceeds_limit")
    except MissingReference as error:
        missing.append(str(error))
    try:
        document, digest = qualification_record()
        point["qualification_sha256"] = digest
        if any(
            interval(required(document["condition_bands"], key)) != band
            for key, band in observation["condition_bands"].items()
        ):
            raise ValueError("plot qualification binds different condition bands")
        heater = required(observation, "heater")
        if heater["evidence_id"] != spec["applied_power_evidence_id"]:
            raise ValueError(
                "heater certificate differs from the declared power evidence"
            )
        sources.heater(
            required(spec, "heater_energy"),
            config["heater_branches"],
            polarities=polarities,
        )
        bands, details = {}, {}
        for boundary in ("object", "stage"):
            try:
                bands[boundary], details[boundary] = qualified_storage(
                    base, document, boundary, plan, config, window, reports, sources
                )
            except MissingReference as error:
                missing.append(f"{boundary}: {error}")
            except FileNotFoundError as error:
                missing.append(
                    f"{boundary}: missing calibration file {Path(error.filename).name}"
                )
        point.update(
            applied_power_W=observation["applied_power_W"],
            storage_J=bands,
            storage_calibrations=details,
        )
        if len(bands) == 2:
            energy = subtract(
                subtract(heater["heater_J"], bands["object"]), bands["stage"]
            )
            capacity = tuple(bound / duration for bound in energy)
            point["cooling_capacity_W"] = capacity
            if (capacity[1] - capacity[0]) / 2 > config[
                "maximum_capacity_half_width_W"
            ]:
                missing.append("plot_capacity_half_width_exceeds_limit")
    except MissingReference as error:
        missing.append(str(error))
    except FileNotFoundError as error:
        missing.append(f"missing plot qualification file {Path(error.filename).name}")
    if not missing:
        point["status"] = "qualified"
    return point


def audit_plot(
    base,
    evidence,
    plan,
    plan_digest,
    source,
    selection_digest,
    roles,
    observations,
    results,
    compared,
    allowed,
    reports,
    passport,
):
    normalized = (
        base / name(evidence["c1_receipt"]["path"])
    ).parent / "normalized-journal.json"
    paths = {
        digest_text(item["sha256"]): base / name(item["path"])
        for item in keyed(
            evidence.get("plot_journals", []), lambda item: digest_text(item["sha256"])
        ).values()
    }
    if paths.keys() - allowed or source["normalized_journal_sha256"] in paths:
        raise ValueError(
            "plot journals must be external journals in the frozen alignment"
        )
    paths[source["normalized_journal_sha256"]] = normalized
    polarities = passport_polarity(passport, plan["plot_bands"])
    sources = PlotSources(
        base,
        paths,
        allowed,
        origin=plan["origin"],
        assembly_id=name(passport["assembly_id"]),
        primary=(source["normalized_journal_sha256"], source["run_id"]),
    )
    (pair,) = compared
    first, last = roles.get(pair["before"]), roles.get(pair["after"])
    if (
        first
        and last
        and interval(first["window_s"])[1] > interval(last["window_s"])[0]
    ):
        raise ValueError(
            "plot forward and return windows must be chronological and disjoint"
        )
    points = []
    for label, identifier in (("forward", pair["before"]), ("return", pair["after"])):
        if identifier not in observations:
            points.append(
                {
                    "role": label,
                    "id": identifier,
                    "status": "unresolved",
                    "missing": [
                        "missing_plot_observation"
                        if identifier in roles
                        else "missing_frozen_plot_role"
                    ],
                }
            )
            continue
        spec = observations[identifier]
        role = roles[identifier]
        points.append(
            point_bands(
                base,
                spec,
                partial(
                    qualification,
                    base,
                    spec,
                    role,
                    source,
                    plan,
                    plan_digest,
                    selection_digest,
                ),
                label,
                results[identifier],
                pair,
                plan,
                reports,
                sources,
                polarities,
                plan["origin"] == "test_only" or passport["status"] == "owner_accepted",
            )
        )
    rows = [point for point in points if point["status"] == "qualified"]
    comparison = None
    if len(rows) == 2 and pair["status"] == "matched":
        forward, back = rows
        comparison = {
            "return_minus_forward_T2_mean_K": subtract(
                back["T2_mean_K"], forward["T2_mean_K"]
            ),
            "return_minus_forward_capacity_W": subtract(
                back["cooling_capacity_W"], forward["cooling_capacity_W"]
            ),
        }
    return {
        "origin": plan["origin"],
        "quantity": "installed_applied_load_cooling_capacity",
        "criteria": plan["plot_bands"],
        "repeat_status": pair["status"],
        "conditional_on": [
            "qualified_unloaded_warm_stage_and_steady_operating_conditions",
            "complete_thermal_inventory_and_calibrated_representative_temperatures",
            "qualified_calibration_aperture_time_alignment_and_between_sample_rate_bounds",
        ],
        "points": points,
        "rows": rows,
        "comparison": comparison,
    }
