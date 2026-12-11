"""Verify windowed temperature and net cooling over one frozen cooldown."""

import argparse
import json
from pathlib import Path

from formal.holdout.assess_family import (
    Row,
    digest_text,
    interval,
    keyed,
    name,
    rational,
    read,
)
from formal.holdout.cooldown_background import correction, read_calibration
from formal.holdout.cooldown_coverage import coverage
from formal.holdout.reference_watts import (
    BOUNDARIES,
    MissingReference,
    add,
    band_temperature,
    heater_energy,
    required,
    subtract,
)
from formal.holdout.stationary_plot import (
    passport_polarity,
    plot_inventory,
    qualified_storage,
)
from formal.holdout.stationary_plot_sources import PlotSources


def width(band):
    return (band[1] - band[0]) / 2


def minimum_report(points, covered, goal):
    reachable = None
    for point in points:
        endpoints = point.get("endpoint_T2_K")
        if endpoints is None:
            reachable = None
            continue
        left, right = endpoints
        if reachable is not None:
            left = max(left[0], reachable[0]), min(left[1], reachable[1])
        propagated = add(left, point["signed_T2_change_K"])
        reachable = max(right[0], propagated[0]), min(right[1], propagated[1])
        if left[0] > left[1] or reachable[0] > reachable[1]:
            raise ValueError(
                "certified cooldown windows do not share a compatible T2 path"
            )
    minimum = None
    status = "not_declared" if goal is None else "unresolved"
    if not covered["thermometry"]["time_gaps_s"]:
        minimum = tuple(
            min(point["minimum_T2_K"][side] for point in points) for side in (0, 1)
        )
        if goal is not None:
            if goal[0] <= minimum[0] <= minimum[1] <= goal[1]:
                status = "within"
            elif minimum[1] < goal[0] or goal[1] < minimum[0]:
                status = "outside"
    return {
        "start_T2_K": points[0].get("endpoint_T2_K", (None, None))[0],
        "end_T2_K": points[-1].get("endpoint_T2_K", (None, None))[1],
        "minimum_T2_K": minimum,
        "minimum_goal_K": goal,
        "minimum_goal_status": status,
    }


def plan_windows(plan, span):
    windows = keyed(plan["windows"], lambda item: name(item["id"]))
    last = span[0]
    for spec in windows.values():
        window = interval(spec["window_s"], strict=True)
        if window[0] != last:
            raise ValueError(
                "cooldown windows must exactly partition the frozen time span in order"
            )
        last = window[1]
        band = interval(spec["temperature_band_K"], strict=True)
        limits = (
            rational(spec["maximum_span_K"]),
            rational(spec["maximum_T2_mean_half_width_K"]),
            rational(spec["maximum_capacity_half_width_W"]),
        )
        if band[0] < 0 or min(limits) < 0:
            raise ValueError(
                "cooldown limits and absolute temperatures must be nonnegative"
            )
    if not windows or last != span[1]:
        raise ValueError(
            "cooldown windows must exactly partition the frozen time span in order"
        )
    return windows


def read_observation(base, descriptor, scope, window):
    document, digest = read(
        base / name(descriptor["path"]), digest_text(descriptor["sha256"])
    )
    if (
        any(document[key] != value for key, value in scope.items())
        or interval(document["window_s"], strict=True) != window
    ):
        raise ValueError(
            "cooldown qualification differs from the frozen run, window or passport"
        )
    return document, digest


def collect(missing, field, resolve, *args):
    try:
        return resolve(*args)
    except MissingReference as error:
        missing.append({"field": field, "reason": str(error)})
    except FileNotFoundError as error:
        missing.append(
            {"field": field, "reason": f"missing file {Path(error.filename).name}"}
        )
    return None


def thermometry(base, observation, row, plan, spec, reports, sources):
    thermometer = required(observation, "band_thermometer")
    sources.thermometer(thermometer, row.window)
    support = band_temperature(
        base,
        thermometer,
        row,
        plan["temperature_coordinate"],
        rational(spec["maximum_span_K"]),
        reports,
    )
    if support["status"] != "guaranteed":
        raise MissingReference("temperature band or window span not certified")
    mean = required(support, "mean_temperature_K")
    if width(mean) > rational(spec["maximum_T2_mean_half_width_K"]):
        raise MissingReference("mean T2 half-width exceeds the frozen limit")
    lo, _ = support["extremal_temperature_K"]
    min_upper, _ = support["inward_extrema_K"]
    return {
        "T2_mean_K": mean,
        "T2_support_K": support["extremal_temperature_K"],
        "T2_visited_K": support["guaranteed_visited_temperature_K"],
        "minimum_T2_K": (lo, min_upper),
        "endpoint_T2_K": support["endpoint_temperature_K"],
        "signed_T2_change_K": support["signed_temperature_change_K"],
        "T2_span_upper_K": support["span_upper_K"],
    }


def power(base, observation, window, plan, sources, polarities):
    residual_limit = plan.get("maximum_residual_heater_W")
    if residual_limit is not None:
        name(required(observation, "heater_off_evidence_id"))
    descriptor = required(observation, "heater_energy")
    sources.heater(descriptor, plan["heater_branches"], polarities=polarities)
    heater = heater_energy(base, observation, window, plan["origin"])
    duration = window[1] - window[0]
    if residual_limit is not None and (
        heater["heater_J"][0] < 0
        or heater["heater_J"][1] / duration > rational(residual_limit)
    ):
        raise MissingReference(
            "measured residual heater power exceeds the frozen free-cooling limit"
        )
    return heater


def point_bands(
    base, observation, spec, point, plan, reports, sources, polarities, calibration
):
    missing = point["missing"]
    window = point["window_s"]
    duration = window[1] - window[0]
    row = Row(
        "N", BOUNDARIES["N"], interval(spec["temperature_band_K"], strict=True), window
    )
    temperature = collect(
        missing, "T2", thermometry, base, observation, row, plan, spec, reports, sources
    )
    if temperature is not None:
        if any(issue["field"] == "passport" for issue in missing):
            point["T2_candidate"] = temperature
        else:
            point.update(temperature)
    for field in ("stage1_unloaded_evidence_id", "storage_inventory_evidence_id"):
        collect(missing, field, required, observation, field)
        if observation.get(field) is not None:
            name(observation[field])
    heater = collect(
        missing,
        "heater_energy",
        power,
        base,
        observation,
        window,
        plan,
        sources,
        polarities,
    )
    storage, calibrations = {}, {}
    for role in ("object", "stage"):
        qualified = collect(
            missing,
            f"{role}_storage",
            qualified_storage,
            base,
            observation,
            role,
            plan,
            plan,
            window,
            reports,
            sources,
        )
        if qualified is not None:
            storage[role], calibrations[role] = qualified
    point.update(storage_J=storage, storage_calibrations=calibrations)
    if heater is not None:
        point["heater"] = heater
    inputs_qualified = not missing
    if heater is not None and len(storage) == 2:
        energy = subtract(
            subtract(heater["heater_J"], storage["object"]), storage["stage"]
        )
        point["N_W"] = tuple(bound / duration for bound in energy)
        if width(point["N_W"]) > rational(spec["maximum_capacity_half_width_W"]):
            missing.append(
                {
                    "field": "N_W",
                    "reason": "net cooling half-width exceeds the frozen limit",
                }
            )
    if not missing:
        point["status"] = "qualified"
    if "Q2" in plan:
        q2_missing = point["Q2_missing"]
        if not inputs_qualified:
            q2_missing.append(
                {"field": "N_W", "reason": "base cooldown window not qualified"}
            )
        else:
            ref = collect(
                q2_missing,
                "reference_background",
                correction,
                base,
                plan,
                observation,
                window,
                reports,
                calibration,
            )
            if ref is not None:
                delta = tuple(bound / duration for bound in ref["correction_J"])
                point["Q2_reference_correction"] = ref
                point["Q2_W"] = add(point["N_W"], delta)
                if width(point["Q2_W"]) > rational(plan["Q2"]["maximum_half_width_W"]):
                    q2_missing.append(
                        {
                            "field": "Q2_W",
                            "reason": "reference capacity half-width exceeds the frozen limit",
                        }
                    )
                else:
                    point["Q2_status"] = "qualified"


def audit(plan_path, evidence_path):
    plan, plan_digest = read(plan_path)
    evidence, evidence_digest = read(evidence_path)
    if plan["origin"] not in {"test_only", "physical"}:
        raise ValueError("unknown cooldown origin")
    if evidence["plan_sha256"] != plan_digest or evidence["origin"] != plan["origin"]:
        raise ValueError("cooldown evidence does not bind the frozen plan and origin")
    if (
        plan.get("maximum_residual_heater_W") is not None
        and rational(plan["maximum_residual_heater_W"]) < 0
    ):
        raise ValueError("negative residual heater limit")
    if "Q2" in plan and rational(plan["Q2"]["maximum_half_width_W"]) < 0:
        raise ValueError("negative reference capacity half-width limit")
    span = interval(plan["window_s"], strict=True)
    domain = interval(plan["temperature_domain_K"], strict=True)
    if domain[0] < 0:
        raise ValueError("cooldown temperature domain must be in kelvin")
    goal = interval(plan["minimum_goal_K"]) if "minimum_goal_K" in plan else None
    if goal is not None and goal[0] < 0:
        raise ValueError("minimum temperature criterion must be in kelvin")
    windows = plan_windows(plan, span)
    base = evidence_path.parent
    passport_sha = digest_text(plan["passport_sha256"])
    journal_sha = digest_text(plan["journal_sha256"])
    if (evidence["passport"]["sha256"], evidence["journal"]["sha256"]) != (
        passport_sha,
        journal_sha,
    ):
        raise ValueError("cooldown evidence names a different passport or journal")
    passport, _ = read(base / name(evidence["passport"]["path"]), passport_sha)
    if passport["temperatures"]["T2"] != name(plan["temperature_coordinate"]):
        raise ValueError(
            "cooldown temperature coordinate differs from the passport's cold stage"
        )
    plan.update(plot_inventory(plan))
    polarities = passport_polarity(passport, plan)

    alignments = keyed(
        plan.get("external_journals", []), lambda item: digest_text(item["sha256"])
    )
    external = keyed(
        evidence.get("external_journals", []), lambda item: digest_text(item["sha256"])
    )
    if external.keys() - alignments.keys() or journal_sha in alignments:
        raise ValueError(
            "external cooldown journals must have a frozen, distinct alignment"
        )
    for item in alignments.values():
        name(item["alignment_evidence_id"])
    sources = PlotSources(
        base,
        {journal_sha: base / name(evidence["journal"]["path"])}
        | {sha: base / name(item["path"]) for sha, item in external.items()},
        {journal_sha, *alignments},
        origin=plan["origin"],
        assembly_id=name(passport["assembly_id"]),
        primary=(journal_sha, name(plan["run_id"])),
    )
    calibration = read_calibration(base, plan, evidence, {journal_sha, *alignments})
    observations = keyed(evidence["observations"], lambda item: name(item["id"]))
    if observations.keys() - windows.keys():
        raise ValueError("cooldown evidence has an unplanned window")
    points, reports = [], {}
    scope = {
        "origin": plan["origin"],
        "plan_sha256": plan_digest,
        "passport_sha256": passport_sha,
        "journal_sha256": journal_sha,
        "operating_regime": name(plan["operating_regime"]),
    }
    for identifier, spec in windows.items():
        window = interval(spec["window_s"], strict=True)
        point = {
            "id": identifier,
            "window_s": window,
            "status": "unresolved",
            "missing": [],
        }
        points.append(point)
        if "Q2" in plan:
            point.update(Q2_status="unresolved", Q2_missing=[])
        if identifier not in observations:
            point["missing"].append(
                {
                    "field": "qualification",
                    "reason": "no observation for the planned window",
                }
            )
            continue
        if plan["origin"] == "physical" and passport.get("status") != "owner_accepted":
            point["missing"].append(
                {
                    "field": "passport",
                    "reason": "assembly passport has not been accepted",
                }
            )
        descriptor = collect(
            point["missing"],
            "qualification",
            required,
            observations[identifier],
            "qualification",
        )
        if descriptor is not None:
            checked = collect(
                point["missing"],
                "qualification",
                read_observation,
                base,
                descriptor,
                scope | {"id": identifier},
                window,
            )
            if checked is not None:
                observation, point["qualification_sha256"] = checked
                point_bands(
                    base,
                    observation,
                    spec,
                    point,
                    plan,
                    reports,
                    sources,
                    polarities,
                    calibration,
                )

    covered = coverage(span, domain, points)
    return {
        "schema_version": 1,
        **scope,
        "evidence_sha256": evidence_digest,
        "quantity": "window_mean_transient_net_cooling",
        "heating_regime": "free_cooling"
        if plan.get("maximum_residual_heater_W") is not None
        else "measured_heating",
        "temperature_coordinate": plan["temperature_coordinate"],
        "conditional_on": [
            "qualified_operating_regime_and_unloaded_warm_stage",
            "qualified_thermal_inventory_and_pointwise_storage_properties",
            "qualified_raw_sample_calibration_timing_and_rate_bounds",
            "independent_reference_background_valid_along_the_actual_cooldown_for_Q2",
        ],
        **minimum_report(points, covered, goal),
        "coverage": covered,
        "points": points,
        "rows": [point for point in points if point["status"] == "qualified"],
        "Q2_rows": [point for point in points if point.get("Q2_status") == "qualified"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.plan, args.evidence)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
