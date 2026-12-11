"""Build planned reference bands from separately qualified energy inputs."""

import argparse
import json
from pathlib import Path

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


def temperature_window(base, descriptor, window, reports):
    evidence = frozen_temperature(base, descriptor, reports)
    for certified in evidence["windows"]:
        if certified["window_s"] == window:
            if certified["status"] == "inconsistent":
                raise MissingReference("inconsistent thermometer bands")
            return certified
    raise ValueError("thermometer input has no exact requested window")


def band_temperature(base, descriptor, row, coordinate, maximum_span, reports):
    if descriptor["temperature_coordinate"] != coordinate:
        raise ValueError(
            "band thermometer does not match planned temperature coordinate"
        )
    support = temperature_window(base, descriptor, row.window, reports)
    if (
        support["temperature_band_K"] != row.band
        or support["maximum_span_K"] != maximum_span
    ):
        raise ValueError(
            "thermometer band or span criterion differs from the frozen row"
        )
    return support


def storage_nodes(base, nodes, window, reports):
    if not nodes:
        raise MissingReference("unqualified storage inventory")
    inventory = keyed(nodes, lambda node: name(node["id"]))
    result = {}
    for identifier, node in inventory.items():
        name(node["capacity_calibration_id"])
        domain_lo, domain_hi = interval(node["calibration_temperature_K"], strict=True)
        capacity = interval(node["capacity_J_per_K"])
        if capacity[0] <= 0:
            raise ValueError(f"{identifier}: whole-node heat capacity must be positive")
        observed = temperature_window(base, node["thermometer"], window, reports)
        lo, hi = observed["extremal_temperature_K"]
        if domain_lo > lo or hi > domain_hi:
            raise MissingReference(
                f"{identifier}: temperature support outside storage calibration"
            )
        result[identifier] = product(capacity, observed["signed_temperature_change_K"])
    return result


def sum_storage(nodes):
    return tuple(map(sum, zip(*nodes.values(), strict=True)))


def heater_energy(base, measurement, window, origin):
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
    return {
        "method": "terminal_voltage_current",
        "heater_input_sha256": report["input_sha256"],
        "source_journal_sha256": report["source_journal_sha256"],
        "evidence_id": report["evidence_id"],
        "heater_J": report["heater_J"],
    }


def reference_correction(base, measurement, window, plan_row, reports):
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
    base, row, plan_row, coordinate, measurement, reports, *, resolved_heater=None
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
    object_nodes = storage_nodes(
        base, required(measurement, "object_storage"), row.window, reports
    )
    object_store = sum_storage(object_nodes)
    total = subtract(energy["heater_J"], object_store)
    correction = None
    if row.target == "q_c":
        background = interval(required(measurement, "object_background_J"))
        total = add(total, background)
    else:
        stage_nodes = storage_nodes(
            base, required(measurement, "stage_storage"), row.window, reports
        )
        if object_nodes.keys() & stage_nodes.keys():
            raise ValueError("object and stage storage inventories overlap")
        total = subtract(total, sum_storage(stage_nodes))
        if row.target == "Q_2":
            regime = name(required(measurement, "reference_regime"))
            if regime != plan_row["reference_regime"]:
                raise ValueError(
                    "background correction belongs to a different reference regime"
                )
            correction = reference_correction(
                base, measurement, row.window, plan_row, reports
            )
            total = add(total, correction["correction_J"])
    duration = row.window[1] - row.window[0]
    return (total[0] / duration, total[1] / duration), energy, correction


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


def build_references(plan_path, estimates_path, measurements_path):
    frozen = read_frozen_plan(plan_path, estimates_path)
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
        limits = {"maximum_span": maximum_span, "origin": origin}
        if row.target == "Q_2":
            limits["reference_regime"] = name(specification["reference_regime"])
            if "reference_temperature_coordinate" in specification:
                limits["reference_temperature_coordinate"] = name(
                    specification["reference_temperature_coordinate"]
                )
        if measurement is None:
            details_row.update(
                status="unavailable", reason="no independent measurement row"
            )
            continue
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
        try:
            watts, energy, correction = interval_for_row(
                measurements_path.parent,
                row,
                limits,
                frozen.receipt["temperature_coordinate"],
                measurement,
                reports,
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
        if half_width > maximum_width:
            details_row.update(
                status="unavailable", reason="reference exceeds the planned half-width"
            )
            continue
        details_row.update(status="available")
        bands.append({"cycle": cycle, **row.report(), "interval_W": watts})
    return {
        "schema_version": 1,
        **bindings,
        "origin": origin,
        "measurements_sha256": measurement_digest,
        "rows": bands,
        "reference_details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "estimates", "measurements"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    try:
        report = build_references(args.plan, args.estimates, args.measurements)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
