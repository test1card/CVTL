"""Build planned reference bands from separately qualified energy inputs."""

import argparse
import json
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from formal.holdout.assess_family import (
    SCIML_BOUNDARY,
    Row,
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
    read_frozen_plan,
)
from formal.holdout.heater_energy import audit as electrical_audit
from formal.holdout.joint_offset import (
    ShiftedStorage,
    capacity_cells,
    corner_extremum,
    signed_trapezoids,
)
from formal.holdout.reference_background import audit as background_audit
from formal.holdout.thermometer_support import frozen_temperature

BOUNDARIES = {
    "q_c": SCIML_BOUNDARY,
    "N": "coupled_stage2",
    "Q_2": "coupled_stage2",
}


class MissingReference(ValueError):
    """A physical premise is absent or leaves a planned criterion unresolved."""


def required(record, key):
    value = record.get(key)
    if value is None:
        raise MissingReference(f"missing {key}")
    return value


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def product(a, b):
    corners = [x * y for x in a for y in b]
    return min(corners), max(corners)


def temperature_window(base, descriptor, window, reports, *, allow_inconsistent=False):
    evidence = frozen_temperature(base, descriptor, reports)
    for certified in evidence["windows"]:
        if certified["window_s"] == window:
            if certified["status"] == "inconsistent" and not allow_inconsistent:
                raise MissingReference("inconsistent thermometer bands")
            return certified
    raise ValueError("thermometer input has no exact requested window")


def band_temperature(
    base,
    descriptor,
    row,
    coordinate,
    maximum_span,
    reports,
    *,
    allow_inconsistent=False,
):
    if descriptor["temperature_coordinate"] != coordinate:
        raise ValueError(
            "band thermometer does not match planned temperature coordinate"
        )
    support = temperature_window(
        base, descriptor, row.window, reports, allow_inconsistent=allow_inconsistent
    )
    if (
        support["temperature_band_K"] != row.band
        or support["maximum_span_K"] != maximum_span
    ):
        raise ValueError(
            "thermometer band or span criterion differs from the frozen row"
        )
    return support


def compatible_offset(offset, start, end, observed):
    """Project the endpoint boxes and their signed change onto the shared shift."""
    (a_lo, a_hi), (b_lo, b_hi) = start, end
    (s_lo, s_hi), (t_lo, t_hi) = observed["endpoint_temperature_K"]
    change_lo, change_hi = observed["signed_temperature_change_K"]
    if max(change_lo, b_lo - a_hi, t_lo - s_hi) > min(
        change_hi, b_hi - a_lo, t_hi - s_lo
    ):
        raise MissingReference(
            "shared offset model contradicts signed temperature change"
        )
    lo = max(
        offset[0],
        s_lo - a_hi,
        t_lo - b_hi,
        t_lo - a_hi - change_hi,
        change_lo + s_lo - b_hi,
    )
    hi = min(
        offset[1],
        s_hi - a_lo,
        t_hi - b_lo,
        change_hi + s_hi - b_lo,
        t_hi - change_lo - a_lo,
    )
    if lo > hi:
        raise MissingReference("shared offset model contradicts window thermometry")
    return lo, hi


def offset_storage(base, descriptor, scope, knots, observed, shifted_nodes=None):
    evidence, digest = read(
        base / name(descriptor["path"]), digest_text(descriptor["sha256"])
    )
    source = digest_text(descriptor["source_journal_sha256"])
    if (
        evidence["model"] != "common_additive_at_endpoints"
        or digest_text(evidence["source_journal_sha256"]) != source
        or any(evidence[key] != value for key, value in scope.items())
        or interval(evidence["window_s"]) != observed["window_s"]
    ):
        raise ValueError(
            "shared offset calibration differs from the frozen storage scope"
        )

    nominal = evidence["endpoint_nominal_K"]
    if not isinstance(nominal, list) or len(nominal) != 2:
        raise ValueError("shared offset needs two nominal temperatures in time order")
    nominal_start, nominal_end = map(rational, nominal)
    start_residual, end_residual = map(interval, evidence["endpoint_residual_K"])
    start = add((nominal_start, nominal_start), start_residual)
    end = add((nominal_end, nominal_end), end_residual)
    offset = compatible_offset(interval(evidence["offset_K"]), start, end, observed)
    domain_start = min(start[0], end[0]) + offset[0]
    domain_end = max(start[1], end[1]) + offset[1]
    if domain_start < knots[0][0] or knots[-1][0] < domain_end:
        raise MissingReference("shared offset envelope outside storage calibration")
    if shifted_nodes is not None:
        shifted_nodes[scope["storage_role"], scope["node_id"]] = ShiftedStorage(
            knots, start, end, offset
        )

    slope = max(
        (
            abs(y - x) / width
            for width, starts, ends in capacity_cells(knots, domain_start, domain_end)
            if width > 0
            for x, y in zip(starts, ends, strict=True)
        ),
        default=Fraction(0),
    )
    middle = sum(offset) / 2
    radius = (offset[1] - offset[0]) / 2
    a_lo, a_hi = add(start, (middle, middle))
    b_lo, b_hi = add(end, (middle, middle))
    lower_shift_error = slope * abs(b_lo - a_hi) * radius
    upper_shift_error = slope * abs(b_hi - a_lo) * radius
    return {
        "input_sha256": digest,
        "source_journal_sha256": source,
        "compatible_offset_K": offset,
        "envelope_slope_J_per_K2": slope,
        "shift_error_J": (lower_shift_error, upper_shift_error),
        "storage_J": (
            signed_trapezoids(knots, a_hi, b_lo)[0] - lower_shift_error,
            signed_trapezoids(knots, a_lo, b_hi)[1] + upper_shift_error,
        ),
    }


def curve_storage(base, node, observed, role, plan_row, shifted_nodes=None):
    descriptor = node["capacity_curve"]
    curve, digest = read(
        base / name(descriptor["path"]), digest_text(descriptor["sha256"])
    )
    identifier = node["id"]
    thermometer = node["thermometer"]
    calibration = node["capacity_calibration_id"]
    expected_passport = plan_row.get("passport_sha256")
    if expected_passport is None:
        raise MissingReference(
            f"{identifier}: no frozen passport for the capacity curve"
        )
    passport = digest_text(curve["passport_sha256"])
    if (
        curve["origin"] != plan_row["origin"]
        or curve["storage_role"] != role
        or curve["node_id"] != identifier
        or curve["capacity_calibration_id"] != calibration
        or curve["temperature_coordinate"] != thermometer["temperature_coordinate"]
        or digest_text(expected_passport) != passport
    ):
        raise ValueError(
            f"{identifier}: capacity curve scope differs from the storage node"
        )
    if curve.get("coverage") != "pointwise":
        raise MissingReference(f"{identifier}: capacity between knots is not qualified")
    journal = descriptor.get("source_journal_sha256")
    if journal != curve.get("source_journal_sha256"):
        raise ValueError(
            f"{identifier}: capacity curve source journal differs from the descriptor"
        )
    if journal is not None:
        digest_text(journal)
    knots = [
        (rational(knot["temperature_K"]), interval(knot["capacity_J_per_K"]))
        for knot in curve["knots"]
    ]
    if (
        len(knots) < 2
        or knots[0][0] < 0
        or any(a >= b for (a, _), (b, _) in pairwise(knots))
        or any(band[0] <= 0 for _, band in knots)
    ):
        raise ValueError(
            f"{identifier}: capacity curve needs increasing knots and positive bands"
        )
    domain = knots[0][0], knots[-1][0]
    check_calibration_domain(identifier, domain, observed)
    (a_lo, a_hi), (b_lo, b_hi) = observed["endpoint_temperature_K"]
    direct = (
        signed_trapezoids(knots, a_hi, b_lo)[0],
        signed_trapezoids(knots, a_lo, b_hi)[1],
    )
    capacities = [
        end
        for _, left, right in capacity_cells(knots, min(a_lo, b_lo), max(a_hi, b_hi))
        for end in (left, right)
    ]
    change = observed["signed_temperature_change_K"]
    change_bound = product(
        (min(band[0] for band in capacities), max(band[1] for band in capacities)),
        change,
    )
    storage = max(direct[0], change_bound[0]), min(direct[1], change_bound[1])
    offset = None
    if node.get("common_temperature_offset") is not None:
        scope = {
            "origin": plan_row["origin"],
            "passport_sha256": passport,
            "node_id": identifier,
            "storage_role": role,
            "temperature_coordinate": thermometer["temperature_coordinate"],
            "temperature_input_sha256": thermometer["sha256"],
            "temperature_journal_sha256": thermometer["source_journal_sha256"],
        }
        offset = offset_storage(
            base,
            node["common_temperature_offset"],
            scope,
            knots,
            observed,
            shifted_nodes,
        )
        lo, hi = offset["storage_J"]
        storage = max(storage[0], lo), min(storage[1], hi)
    if storage[0] > storage[1]:
        raise MissingReference(
            f"{identifier}: incompatible capacity and temperature bounds"
        )
    return {
        "node_id": identifier,
        "storage_role": role,
        "capacity_calibration_id": calibration,
        "capacity_input_sha256": digest,
        "passport_sha256": passport,
        "calibration_temperature_K": domain,
        "temperature_input_sha256": thermometer["sha256"],
        "temperature_journal_sha256": thermometer["source_journal_sha256"],
        "source_journal_sha256": journal,
        "endpoint_temperature_K": observed["endpoint_temperature_K"],
        "signed_temperature_change_K": change,
        "endpoint_storage_J": direct,
        "change_storage_J": change_bound,
        **({"common_temperature_offset": offset} if offset is not None else {}),
        "storage_J": storage,
    }


def check_calibration_domain(identifier, domain, observed):
    lo, hi = observed["extremal_temperature_K"]
    if domain[0] > lo or hi > domain[1]:
        raise MissingReference(
            f"{identifier}: temperature support outside storage calibration"
        )


def storage_inventory(nodes):
    if not nodes:
        raise MissingReference("unqualified storage inventory")
    return keyed(nodes, lambda node: name(node["id"]))


def storage_node(
    base, identifier, node, window, reports, role, plan_row, shifted_nodes=None
):
    calibration = name(required(node, "capacity_calibration_id"))
    curve = node.get("capacity_curve")
    if curve is None and node.get("common_temperature_offset") is not None:
        raise ValueError(f"{identifier}: shared offset requires a capacity curve")
    if curve is not None and any(
        node.get(key) is not None
        for key in ("capacity_J_per_K", "calibration_temperature_K")
    ):
        raise ValueError(f"{identifier}: provide a single storage calibration")
    thermometer = required(node, "thermometer")
    observed = temperature_window(base, thermometer, window, reports)
    if curve is not None:
        details = curve_storage(base, node, observed, role, plan_row, shifted_nodes)
        return details["storage_J"], details
    domain = interval(required(node, "calibration_temperature_K"), strict=True)
    capacity = interval(required(node, "capacity_J_per_K"))
    if capacity[0] <= 0:
        raise ValueError(f"{identifier}: whole-node heat capacity must be positive")
    check_calibration_domain(identifier, domain, observed)
    return product(capacity, observed["signed_temperature_change_K"]), {
        "capacity_calibration_id": calibration,
        "calibration_temperature_K": domain,
        "capacity_J_per_K": capacity,
        "temperature_input_sha256": thermometer["sha256"],
        "temperature_journal_sha256": thermometer["source_journal_sha256"],
        "endpoint_temperature_K": observed["endpoint_temperature_K"],
        "signed_temperature_change_K": observed["signed_temperature_change_K"],
    }


def storage_nodes(
    base, nodes, window, reports, role, plan_row, storage_details, shifted_nodes=None
):
    result = {}
    for identifier, node in nodes.items():
        band, details = storage_node(
            base, identifier, node, window, reports, role, plan_row, shifted_nodes
        )
        if storage_details is not None and node.get("capacity_curve") is not None:
            storage_details.append(details)
        result[identifier] = band
    return result


def sum_storage(nodes):
    return tuple(map(sum, zip(*nodes.values(), strict=True)))


class JointOffsetGroup(NamedTuple):
    digest: str
    source: str
    offsets: tuple[Fraction, Fraction]
    members: dict[tuple[str, str], dict]


def joint_groups(base, row, plan_row, measurement):
    descriptors = measurement.get("joint_temperature_offset_groups", [])
    if not isinstance(descriptors, list):
        raise TypeError("joint_temperature_offset_groups must be a list")
    if descriptors and row.target not in {"N", "Q_2"}:
        raise ValueError("joint storage requires the coupled boundary")
    groups, used = [], set()
    for descriptor in descriptors:
        evidence, digest = read(
            base / name(descriptor["path"]), digest_text(descriptor["sha256"])
        )
        source = digest_text(descriptor["source_journal_sha256"])
        targets = evidence["targets"]
        if (
            evidence["model"] != "one_additive_offset_for_all_listed_endpoints"
            or evidence["origin"] != plan_row["origin"]
            or evidence["cycle"] != measurement["cycle"]
            or digest_text(evidence["estimation_journal_sha256"])
            != measurement["estimation_journal_sha256"]
            or digest_text(evidence["source_journal_sha256"]) != source
            or evidence["boundary"] != row.boundary
            or interval(evidence["window_s"]) != row.window
            or not isinstance(targets, list)
            or row.target not in targets
            or not set(targets) <= {"N", "Q_2"}
            or len(set(targets)) != len(targets)
        ):
            raise ValueError(
                "joint offset calibration differs from the frozen reference scope"
            )
        passport = plan_row.get("passport_sha256")
        if passport is None:
            raise MissingReference("no frozen passport for joint storage")
        if digest_text(evidence["passport_sha256"]) != passport:
            raise ValueError(
                "joint offset calibration differs from the frozen passport"
            )
        members = keyed(
            evidence["members"],
            lambda item: (name(item["storage_role"]), name(item["node_id"])),
        )
        if {role for role, _ in members} != {"object", "stage"}:
            raise ValueError("joint storage must include object and stage members")
        if used.intersection(members):
            raise ValueError("joint storage groups overlap")
        used.update(members)
        groups.append(
            JointOffsetGroup(digest, source, interval(evidence["offset_K"]), members)
        )
    return groups


def joint_storage(group, inventories, individuals, shifted_nodes, calibration_sources):
    digest, source, scope_offset, members = group
    if source not in calibration_sources:
        raise MissingReference("no independent source for joint offset calibration")
    bounds = {}
    member_details = []
    for (role, identifier), binding in members.items():
        if role not in inventories:
            raise MissingReference(f"missing {role} inventory for joint storage")
        node = inventories[role].get(identifier)
        if node is None:
            raise ValueError(
                f"{role}/{identifier}: joint storage member absent from inventory"
            )
        for field, key in (
            ("capacity_curve", "capacity_input_sha256"),
            ("common_temperature_offset", "offset_input_sha256"),
        ):
            if digest_text(binding[key]) != digest_text(
                required(node, field)["sha256"]
            ):
                raise ValueError(
                    f"{role}/{identifier}: joint storage member digest mismatch"
                )
        offset_source = digest_text(
            node["common_temperature_offset"]["source_journal_sha256"]
        )
        if offset_source not in calibration_sources:
            raise MissingReference(
                f"{role}/{identifier}: no independent source for offset calibration"
            )
        member = role, identifier
        if member not in individuals or member not in shifted_nodes:
            raise MissingReference(
                f"{role}/{identifier}: unqualified joint storage member"
            )
        bounds[member] = individuals[member]
        member_details.append(
            {
                "storage_role": role,
                "node_id": identifier,
                "capacity_input_sha256": binding["capacity_input_sha256"],
                "offset_input_sha256": binding["offset_input_sha256"],
                "storage_J": bounds[member],
                "compatible_offset_K": shifted_nodes[member].offset_K,
            }
        )

    nodes = [shifted_nodes[key] for key in members]
    offsets = [scope_offset, *(node.offset_K for node in nodes)]
    lower, upper = max(x[0] for x in offsets), min(x[1] for x in offsets)
    if lower > upper:
        raise MissingReference("no common offset compatible with joint storage members")
    minimum, argmin = corner_extremum(nodes, (lower, upper), 0)
    maximum, argmax = corner_extremum(nodes, (lower, upper), 1)
    individual = sum_storage(bounds)
    result = max(individual[0], minimum), min(individual[1], maximum)
    if result[0] > result[1]:
        raise MissingReference("joint and individual storage bands are incompatible")
    return result, {
        "input_sha256": digest,
        "source_journal_sha256": source,
        "members": member_details,
        "compatible_offset_K": (lower, upper),
        "individual_subtotal_J": individual,
        "joint_corner_J": (minimum, maximum),
        "corner_argmin_K": argmin,
        "corner_argmax_K": argmax,
        "storage_J": result,
    }


def independent_calibration_sources(measurement):
    return {
        digest_text(source)
        for source in measurement.get("independent_source_journal_sha256", [])
    } - {digest_text(measurement["estimation_journal_sha256"])}


def heater_energy(base, measurement, window, origin, *, include_branches=False):
    frozen = measurement.get("heater_energy")
    if frozen is None:
        return {
            "method": "qualified_energy_band",
            "heater_J": interval(required(measurement, "heater_J")),
        }
    if measurement.get("heater_J") is not None:
        raise ValueError("provide a single heater energy source")
    report = electrical_audit(
        base / name(frozen["path"]), digest_text(frozen["sha256"])
    )
    if (
        report["origin"] != origin
        or report["window_s"] != window
        or report["source_journal_sha256"]
        != digest_text(frozen["source_journal_sha256"])
    ):
        raise ValueError(
            "heater energy does not bind the same origin, window and electrical journal"
        )
    if report["status"] != "available":
        raise MissingReference(report["reason"])
    result = {
        "method": "terminal_voltage_current",
        "heater_input_sha256": report["input_sha256"],
        "source_journal_sha256": report["source_journal_sha256"],
        "evidence_id": report["evidence_id"],
        "heater_J": report["heater_J"],
    }
    if include_branches:
        result["branches"] = report["branches"]
    return result


def reference_correction(base, measurement, window, plan_row, reports):
    if name(required(measurement, "reference_regime")) != plan_row["reference_regime"]:
        raise ValueError(
            "background correction belongs to a different reference regime"
        )
    frozen = measurement.get("reference_background")
    if frozen is None:
        return {
            "method": "qualified_energy_band",
            "correction_J": interval(required(measurement, "reference_correction_J")),
        }
    if measurement.get("reference_correction_J") is not None:
        raise ValueError("provide a single reference correction source")
    coordinate = plan_row.get("reference_temperature_coordinate")
    if coordinate is None:
        raise ValueError(
            "anchored reference temperature coordinate was not predeclared"
        )
    thermometer = required(measurement, "reference_thermometer")
    if thermometer["temperature_coordinate"] != coordinate:
        raise ValueError(
            "reference thermometer differs from the planned stage-2 coordinate"
        )
    expected_temperature = frozen_temperature(base, thermometer, reports)
    path = base / name(frozen["path"])
    background = background_audit(path, digest_text(frozen["sha256"]), reports)
    if (
        background["origin"] != plan_row["origin"]
        or background["reference_regime"] != plan_row["reference_regime"]
        or background["window_s"] != window
        or background["temperature_input_sha256"]
        != expected_temperature["input_sha256"]
        or background["temperature_journal_sha256"]
        != expected_temperature["journal_sha256"]
        or background["temperature_coordinate"] != coordinate
    ):
        raise ValueError(
            "background calibration does not bind the same origin, regime, window and thermometer"
        )
    if background["status"] != "available":
        raise MissingReference(background["reason"])
    return {
        "method": "temperature_anchors",
        "background_input_sha256": background["input_sha256"],
        "temperature_input_sha256": background["temperature_input_sha256"],
        "calibration_id": background["calibration_id"],
        "correction_J": background["correction_J"],
    }


def interval_for_row(
    base,
    row,
    plan_row,
    coordinate,
    measurement,
    reports,
    *,
    resolved_heater=None,
    storage_details=None,
    joint_details=None,
):
    descriptor = required(measurement, "band_thermometer")
    support = band_temperature(
        base, descriptor, row, coordinate, plan_row["maximum_span"], reports
    )
    if support["status"] != "guaranteed":
        raise MissingReference("planned temperature band or span not certified")
    energy = (
        heater_energy(base, measurement, row.window, plan_row["origin"])
        if resolved_heater is None
        else resolved_heater
    )
    groups = joint_groups(base, row, plan_row, measurement)
    shifted_nodes = {} if groups else None
    object_inventory = storage_inventory(required(measurement, "object_storage"))
    object_nodes = storage_nodes(
        base,
        object_inventory,
        row.window,
        reports,
        "object",
        plan_row,
        storage_details,
        shifted_nodes,
    )
    total = subtract(energy["heater_J"], sum_storage(object_nodes))
    correction = None
    if row.target == "q_c":
        background = interval(required(measurement, "object_background_J"))
        total = add(total, background)
    else:
        stage_inventory = storage_inventory(required(measurement, "stage_storage"))
        stage_nodes = storage_nodes(
            base,
            stage_inventory,
            row.window,
            reports,
            "stage",
            plan_row,
            storage_details,
            shifted_nodes,
        )
        if object_nodes.keys() & stage_nodes.keys():
            raise ValueError("object and stage storage inventories overlap")
        if groups:
            inventories = {"object": object_inventory, "stage": stage_inventory}
            individuals = {
                (role, identifier): band
                for role, dataset in (("object", object_nodes), ("stage", stage_nodes))
                for identifier, band in dataset.items()
            }
            terms = []
            sources = independent_calibration_sources(measurement)
            for group in groups:
                band, receipt = joint_storage(
                    group, inventories, individuals, shifted_nodes, sources
                )
                terms.append(band)
                for member in group.members:
                    del individuals[member]
                if joint_details is not None:
                    joint_details.append(receipt)
            terms.extend(individuals.values())
            total = subtract(
                energy["heater_J"], tuple(map(sum, zip(*terms, strict=True)))
            )
        else:
            total = subtract(total, sum_storage(stage_nodes))
        if row.target == "Q_2":
            correction = reference_correction(
                base, measurement, row.window, plan_row, reports
            )
            total = add(total, correction["correction_J"])
    duration = row.window[1] - row.window[0]
    return (total[0] / duration, total[1] / duration), energy, correction


def diagnose_row(base, row, plan_row, coordinate, measurement, reports, limit):
    """Keep qualified energy contributions even if the complete reference is unavailable."""
    duration = row.window[1] - row.window[0]
    missing, terms = [], []

    def collect(term, resolve, *args, sign=1, **identity):
        try:
            band, evidence = resolve(*args)
        except MissingReference as error:
            missing.append({"term": term, **identity, "reason": str(error)})
            return
        energy = band if sign == 1 else (-band[1], -band[0])
        terms.append(
            {
                "term": term,
                **identity,
                "signed_energy_J": energy,
                "half_width_W": (band[1] - band[0]) / (2 * duration),
                "evidence": evidence,
            }
        )
        return band

    try:
        descriptor = required(measurement, "band_thermometer")
        support = band_temperature(
            base,
            descriptor,
            row,
            coordinate,
            plan_row["maximum_span"],
            reports,
            allow_inconsistent=True,
        ) | {
            "input_sha256": descriptor["sha256"],
            "journal_sha256": descriptor["source_journal_sha256"],
        }
    except MissingReference as error:
        support = {"status": "unavailable", "reason": str(error)}

    inventories = {}
    for role in ("object",) if row.target == "q_c" else ("object", "stage"):
        key = f"{role}_storage"
        try:
            inventories[role] = storage_inventory(required(measurement, key))
        except MissingReference as error:
            missing.append({"term": key, "reason": str(error)})
    if inventories.get("object", {}).keys() & inventories.get("stage", {}).keys():
        raise ValueError("object and stage storage inventories overlap")

    try:
        groups = joint_groups(base, row, plan_row, measurement)
    except MissingReference as error:
        groups = []
        missing.append({"term": "joint_storage", "reason": str(error)})
    shifted_nodes = {} if groups else None
    individuals = {}

    def heater():
        report = heater_energy(base, measurement, row.window, plan_row["origin"])
        return report["heater_J"], report

    def correction():
        report = reference_correction(base, measurement, row.window, plan_row, reports)
        return report["correction_J"], report

    collect("heater_energy", heater)
    for role, nodes in inventories.items():
        for identifier, node in nodes.items():
            band = collect(
                f"{role}_storage",
                storage_node,
                base,
                identifier,
                node,
                row.window,
                reports,
                role,
                plan_row,
                shifted_nodes,
                sign=-1,
                node_id=identifier,
            )
            if groups and band is not None:
                individuals[role, identifier] = band
    if row.target == "q_c":
        collect(
            "object_background",
            lambda: (
                interval(required(measurement, "object_background_J")),
                {"method": "qualified_energy_band"},
            ),
        )
    elif row.target == "Q_2":
        collect("reference_correction", correction)

    grouped = set()
    sources = independent_calibration_sources(measurement) if groups else set()
    for group in groups:
        band = collect(
            "joint_storage",
            joint_storage,
            group,
            inventories,
            individuals,
            shifted_nodes,
            sources,
            sign=-1,
            group_sha256=group.digest,
        )
        if band is not None:
            grouped.update(
                (f"{role}_storage", identifier) for role, identifier in group.members
            )
    if grouped:
        terms = [
            item for item in terms if (item["term"], item.get("node_id")) not in grouped
        ]

    total = Fraction(0), Fraction(0)
    for item in terms:
        total = add(total, item["signed_energy_J"])
    low, high = total
    known_width = (high - low) / 2
    available = limit * duration - known_width
    eligible = support["status"] == "guaranteed" and not missing and available >= 0
    report = {
        "temperature_support": support,
        "qualified_terms": terms,
        "missing_terms": missing,
        "known_signed_sum_J": (low, high) if terms else None,
        "known_half_width_J": known_width,
        "reference_half_width_limit_W": limit,
        "remaining_half_width_J": available,
        "remaining_half_width_W": available / duration,
        "known_terms_fit_width_limit": available >= 0,
        "meets_reference_conditions": eligible,
    }
    if support["status"] == "guaranteed" and not missing:
        report["candidate_interval_W"] = low / duration, high / duration
    return report


def read_frozen_measurements(measurements_path, receipt, origin):
    measurements, measurement_digest = read(measurements_path)
    bindings = {k: receipt[k] for k in ("plan_sha256", "estimates_sha256")}
    if any(measurements[k] != value for k, value in bindings.items()):
        raise ValueError(
            "measurements do not bind the frozen plan and estimator reports"
        )
    if origin not in {"test_only", "physical"} or measurements["origin"] != origin:
        raise ValueError("unknown or different planned reference origin")
    inputs = keyed(
        measurements["rows"], lambda row: (name(row["cycle"]), Row.read(row))
    )
    return bindings, inputs, measurement_digest


def build_references(
    plan_path,
    estimates_path,
    measurements_path,
    *,
    passport_sha256=None,
    diagnostic=False,
):
    frozen = read_frozen_plan(
        plan_path, estimates_path, passport_sha256=passport_sha256
    )
    origin = frozen.plan["reference_origin"]
    bindings, inputs, measurement_digest = read_frozen_measurements(
        measurements_path, frozen.receipt, origin
    )
    planned = {
        (cycle["id"], Row.read(row)): row
        for cycle in frozen.plan["cycles"]
        for row in cycle["rows"]
    }
    if inputs.keys() - planned.keys():
        raise ValueError("measurement row is absent from the frozen plan")

    details, bands = [], []
    reports = {}
    for (cycle, row), specification in planned.items():
        details_row = {"cycle": cycle, **row.report()}
        details.append(details_row)
        measurement = inputs.get((cycle, row))
        if row.target not in BOUNDARIES:
            details_row.update(status="unavailable", reason="unsupported target")
            continue
        if row.boundary != BOUNDARIES[row.target]:
            raise ValueError(f"{row.target}: boundary differs from the energy balance")
        maximum_width = rational(specification["reference_half_width_limit_W"])
        maximum_span = rational(specification["maximum_span_K"])
        if min(maximum_width, maximum_span) < 0:
            raise ValueError("reference budget and allowed span must be nonnegative")
        limits = {
            "maximum_span": maximum_span,
            "origin": origin,
            "passport_sha256": frozen.passports[cycle],
        }
        if row.target == "Q_2":
            limits["reference_regime"] = name(specification["reference_regime"])
            if "reference_temperature_coordinate" in specification:
                limits["reference_temperature_coordinate"] = name(
                    specification["reference_temperature_coordinate"]
                )
        if measurement is None and not diagnostic:
            details_row.update(
                status="unavailable", reason="no independent measurement row"
            )
            continue
        if measurement is not None:
            expected = frozen.manifest[cycle]["journal_sha256"]
            if (
                expected is None
                or digest_text(measurement["estimation_journal_sha256"]) != expected
            ):
                raise ValueError(
                    f"{cycle}: reference was matched to a different estimator journal"
                )
            details_row["independent_evidence_id"] = name(
                measurement["independent_evidence_id"]
            )
        if diagnostic:
            details_row["measurement_row_supplied"] = measurement is not None
            details_row.update(
                diagnose_row(
                    measurements_path.parent,
                    row,
                    limits,
                    frozen.receipt["temperature_coordinate"],
                    {} if measurement is None else measurement,
                    reports,
                    maximum_width,
                )
            )
            continue
        storage_details, joint_details = [], []
        try:
            watts, energy, correction = interval_for_row(
                measurements_path.parent,
                row,
                limits,
                frozen.receipt["temperature_coordinate"],
                measurement,
                reports,
                storage_details=storage_details,
                joint_details=joint_details,
            )
        except MissingReference as error:
            details_row.update(status="unavailable", reason=str(error))
            continue
        half_width = (watts[1] - watts[0]) / 2
        details_row.update(
            interval_W=watts, half_width_W=half_width, heater_energy=energy
        )
        if correction is not None:
            details_row["reference_correction"] = correction
        if storage_details:
            details_row["storage_calibrations"] = storage_details
        if joint_details:
            details_row["joint_storage_groups"] = joint_details
        if half_width > maximum_width:
            details_row.update(
                status="unavailable", reason="reference exceeds the planned half-width"
            )
            continue
        details_row.update(status="available")
        bands.append({"cycle": cycle, **row.report(), "interval_W": watts})
    metadata = {
        "schema_version": 1,
        **bindings,
        "origin": origin,
        "measurements_sha256": measurement_digest,
    }
    if diagnostic:
        return metadata | {
            "kind": "reference_budget_diagnostic",
            "diagnostics": details,
        }
    return metadata | {"rows": bands, "reference_details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "estimates", "measurements"):
        parser.add_argument(argument, type=Path)
    parser.add_argument(
        "--diagnostic-ledger",
        action="store_true",
        help="report qualified terms and remaining reference budget for every planned window",
    )
    args = parser.parse_args()
    try:
        report = build_references(
            args.plan,
            args.estimates,
            args.measurements,
            diagnostic=args.diagnostic_ledger,
        )
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
